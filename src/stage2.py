"""第二阶段：选股范围、因子预处理、合成、选股、期货对冲与绩效。

流程（每个月末 t）：
    1. 样本 = 第一阶段股票池（in_pool）∩ 指数近似成分股（rank_members：总市值排名区间，半年调整）；
    2. 每个因子在这个截面上：1%/99% 缩尾 → 标准化 → 对 size 做回归取残差 → 再标准化（列名 <因子>_n）；
    3. 合成得分 = 入选因子 × 方向 的等权平均（至少 COMPOSITE_MIN_FACTORS 个不缺失）；
    4. 选合成得分最高的 TOP_N 只，等权持有到下个月，交易与成本沿用第一阶段的 backtest.run_portfolio；
    5. 对冲：卖出等市值的股指期货，按中金所真实合约价格计算空头收益（含基差收敛和每月换合约）。

全部截面运算都只用 t 这一个月的数据（不用全样本均值、标准差），所以不会把未来信息带进来。
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
import backtest  # noqa: E402
import evaluate  # noqa: E402


# ---------------------------------------------------------------------------
# 1. 数据：成分股、指数收益
# ---------------------------------------------------------------------------
def load_members(raw_dir: Path) -> pd.DataFrame:
    """月末中证500 成分股（download_index.py 产出）：date、code。date 是查询日 = 月末调仓日。"""
    m = pd.read_parquet(raw_dir / "zz500.parquet", columns=["date", "code", "updateDate"])
    m["date"] = pd.to_datetime(m["date"])
    m["code"] = m["code"].astype("str")
    bad = pd.to_datetime(m["updateDate"]) > m["date"]
    if bad.any():
        raise ValueError(f"成分股名单的 updateDate 晚于查询日 {int(bad.sum())} 行，名单含未来信息")
    return m[["date", "code"]].drop_duplicates()


def load_index(raw_dir: Path, code: str) -> pd.DataFrame:
    """指数日线（download_akshare.py 或 download_index.py 产出）：date、open、high、low、close。"""
    idx = pd.read_parquet(raw_dir / "index" / f"{code}.parquet")
    idx["date"] = pd.to_datetime(idx["date"])
    for c in ("open", "high", "low", "close"):
        idx[c] = pd.to_numeric(idx[c], errors="coerce")
    return idx.sort_values("date", ignore_index=True)


def rank_members(pool: pd.DataFrame, lo: int, hi: int) -> pd.DataFrame:
    """用总市值排名近似指数成分股，返回 date、code（每个月末一份名单）。

    每年 UNIVERSE_REBALANCE_MONTHS（6 月、12 月）的月末，以及样本第一个月末：
      合格 = 非 ST、上市满一年、非 CDR、有总市值；
      排名依据 = 过去 UNIVERSE_CAP_AVG_MONTHS 个月末总市值的平均值（中证指数用过去一年日均市值，这里用月末近似）；
      取第 lo~hi 名。名单一直用到下一次调整，中间不变（和真实指数一样半年调一次）。
    只用 t 及以前的数据。真实指数还考虑成交额、有缓冲区规则，所以只是近似。
    """
    p = pool[["date", "code", "ex_st", "ex_new", "ex_cdr", "mktcap"]].sort_values(["code", "date"])
    p["cap_avg"] = p.groupby("code")["mktcap"].transform(
        lambda x: x.rolling(config.UNIVERSE_CAP_AVG_MONTHS, min_periods=1).mean())
    dates = sorted(p["date"].unique())
    rebal = [d for d in dates if pd.Timestamp(d).month in config.UNIVERSE_REBALANCE_MONTHS]
    rebal = sorted(set(rebal) | {dates[0]})
    out, current = [], None
    by_date = dict(tuple(p.groupby("date")))
    for d in dates:
        if d in rebal:
            g = by_date[d]
            ok = ~g["ex_st"] & ~g["ex_new"] & ~g["ex_cdr"] & g["cap_avg"].notna()
            r = g.loc[ok, "cap_avg"].rank(ascending=False, method="first")
            current = g.loc[r[(r >= lo) & (r <= hi)].index, "code"].tolist()
        out.append(pd.DataFrame({"date": d, "code": current}))
    return pd.concat(out, ignore_index=True)


def load_futures(raw_dir: Path, variety: str) -> pd.DataFrame:
    """中金所某品种全部合约的日线（download_akshare.py 产出）。"""
    path = raw_dir / "futures.parquet"
    if not path.exists():
        return pd.DataFrame(columns=["date", "symbol", "open", "high", "low", "close"])
    f = pd.read_parquet(path)
    f = f[f["variety"] == variety].copy()
    f["date"] = pd.to_datetime(f["date"])
    return f[["date", "symbol", "open", "high", "low", "close"]].sort_values(["symbol", "date"])


def futures_period_returns(fut: pd.DataFrame, cal: pd.DatetimeIndex, month_ends,
                           quarter_only: bool = False) -> pd.DataFrame:
    """每个月末 t：期货空头在持有期内实际持有的合约和它的收益，两种口径与组合对齐。

    均价口径：t 次日 b 开仓、t1 次日 s 平仓，价格用当天 (开+高+低+收)/4；
    收盘口径：t 收盘开仓、t1 收盘平仓。
    合约选择：b 当天有行情、且最后交易日 >= s 的合约里，最后交易日最早的那个
    （通常是下月合约）。整个持有期只持有这一个合约，到期前不用移仓；下个月重新选，
    所以"换月"就是每月平旧开新，基差收敛（贴水）自然体现在价格变化里。
    期货还没上市的月份为缺失，由调用方用"指数 + 固定贴水"代替。
    quarter_only=True（第三轮的 H1）：只在季月合约（3、6、9、12 月）里选，其余规则相同。
    """
    if quarter_only:
        fut = fut[fut["symbol"].astype("str").str[-2:].isin(("03", "06", "09", "12"))]
    cols = ["fut_vwap", "contract_vwap", "fut_close", "contract_close"]
    me = pd.DatetimeIndex(pd.to_datetime(sorted(month_ends)))
    if fut.empty:
        return pd.DataFrame(np.nan, index=me[:-1], columns=cols)
    last_day = fut.groupby("symbol")["date"].max()
    px = fut.assign(ohlc4=fut[["open", "high", "low", "close"]].mean(axis=1)) \
        .set_index(["date", "symbol"])
    rows = []

    def pick(open_day, close_day):
        if open_day is None or close_day is None:
            return None
        live = px.xs(open_day, level="date").index if open_day in px.index.get_level_values(0) else []
        cand = [c for c in live if last_day[c] >= close_day]
        return min(cand, key=lambda c: last_day[c]) if cand else None

    def nxt(day):
        i = cal.searchsorted(day, side="right")
        return cal[i] if i < len(cal) else None

    for t, t1 in zip(me[:-1], me[1:]):
        row = {"date": t}
        b, s = nxt(t), nxt(t1)
        c = pick(b, s)
        ok = c is not None and (s, c) in px.index
        row["contract_vwap"] = c
        row["fut_vwap"] = px.loc[(s, c), "ohlc4"] / px.loc[(b, c), "ohlc4"] - 1 if ok else np.nan
        c2 = pick(t, t1)
        ok2 = c2 is not None and (t1, c2) in px.index
        row["contract_close"] = c2
        row["fut_close"] = px.loc[(t1, c2), "close"] / px.loc[(t, c2), "close"] - 1 if ok2 else np.nan
        rows.append(row)
    return pd.DataFrame(rows).set_index("date")[cols]


def index_period_returns(idx: pd.DataFrame, month_ends) -> pd.DataFrame:
    """每个月末 t 对应的指数持有期收益，两种口径，和组合的两种成交口径对齐：

    idx_close：t 收盘 → 下个月末 t1 收盘（对应 ret_close）。
    idx_vwap ：t 的次日 b 的"日均价" → t1 的次日 s 的"日均价"（对应 ret_vwap）。
               指数没有成交均价，用当天 (开+高+低+收)/4 近似，相当于期货空头和股票在同一天、
               同样分散在全天里调仓。s 超出样本（最后一期）时为缺失，与组合收益一致。
    """
    idx = idx.set_index("date")
    cal = idx.index
    ohlc4 = idx[["open", "high", "low", "close"]].mean(axis=1)
    me = pd.DatetimeIndex(pd.to_datetime(sorted(month_ends)))
    rows = []
    for t, t1 in zip(me[:-1], me[1:]):
        it, it1 = cal.get_loc(t), cal.get_loc(t1)
        r_close = idx["close"].iloc[it1] / idx["close"].iloc[it] - 1
        r_vwap = (ohlc4.iloc[it1 + 1] / ohlc4.iloc[it + 1] - 1) if it1 + 1 < len(cal) else np.nan
        rows.append({"date": t, "idx_close": r_close, "idx_vwap": r_vwap})
    return pd.DataFrame(rows).set_index("date")


def add_membership(panel: pd.DataFrame, members: pd.DataFrame) -> pd.DataFrame:
    """panel 加一列 in_universe：t 当天是否在选股范围（成分股名单）里。"""
    key = pd.MultiIndex.from_frame(members[["date", "code"]])
    p = panel.copy()
    p["in_universe"] = pd.MultiIndex.from_frame(p[["date", "code"]]).isin(key)
    return p


# ---------------------------------------------------------------------------
# 2. 截面预处理
# ---------------------------------------------------------------------------
def _standardize(s: pd.Series) -> pd.Series:
    sd = s.std(ddof=1)
    return (s - s.mean()) / sd if sd and sd > 0 else s * np.nan


def neutralize_one(x: pd.Series, size: pd.Series) -> pd.Series:
    """一个月的截面：缩尾 → 标准化 → 对 size 回归取残差 → 再标准化。

    x 或 size 缺失的股票结果为缺失。size 也先缩尾、标准化（只影响回归系数的尺度，不影响残差）。
    回归：z = a + b × size_z + e，用最小二乘，取 e。残差和 size 的相关系数严格为 0。
    """
    ok = x.notna() & size.notna()
    out = pd.Series(np.nan, index=x.index)
    if ok.sum() < 10:
        return out
    z = _standardize(evaluate.winsorize(x[ok], config.PRE_WINSOR))
    s = _standardize(evaluate.winsorize(size[ok], config.PRE_WINSOR))
    X = np.column_stack([np.ones(ok.sum()), s.to_numpy()])
    beta, *_ = np.linalg.lstsq(X, z.to_numpy(), rcond=None)
    resid = z.to_numpy() - X @ beta
    out[ok] = _standardize(pd.Series(resid, index=z.index))
    return out


def preprocess(panel: pd.DataFrame, factor_names, size_col: str = config.SIZE_VAR) -> pd.DataFrame:
    """对样本里每个月、每个因子做 neutralize_one，结果放在 <因子>_n 列（未乘方向）。

    panel 应当已经只含样本股票（in_pool 且在成分股内）：截面统计量只在样本内计算。
    """
    p = panel.copy()
    for f in factor_names:
        p[f + "_n"] = np.nan
        for _, g in p.groupby("date", sort=False):
            p.loc[g.index, f + "_n"] = neutralize_one(g[f], g[size_col])
    return p


# ---------------------------------------------------------------------------
# 3. 因子取舍、合成、选股
# ---------------------------------------------------------------------------
def select_factors(ic_rows: pd.DataFrame) -> list[str]:
    """取舍规则（只用样本内）：方向调整后的 RankIC Newey-West t >= SELECT_MIN_NW_T 才入选。

    ic_rows：每个因子一行，列 因子、方向、RankIC_NW_t（中性化后因子、未乘方向的值）。
    """
    keep = ic_rows[ic_rows["方向"] * ic_rows["RankIC_NW_t"] >= config.SELECT_MIN_NW_T]
    return [f for f in config.STAGE2_FACTORS if f in set(keep["因子"])]


def composite(panel: pd.DataFrame, selected, min_factors: int | None = None) -> pd.Series:
    """合成得分 = Σ(方向 × <因子>_n) / 不缺失个数；不缺失个数 < min_factors 的记缺失。"""
    if not selected:
        raise ValueError("没有入选因子，无法合成")
    k = min(min_factors or config.COMPOSITE_MIN_FACTORS, len(selected))
    m = pd.concat([config.STAGE2_DIRECTION[f] * panel[f + "_n"] for f in selected], axis=1)
    cnt = m.notna().sum(axis=1)
    return m.mean(axis=1).where(cnt >= k)


def select_top(panel: pd.DataFrame, score: pd.Series, n: int) -> pd.Series:
    """每个月得分最高的 n 只（并列按出现顺序），返回与 panel 同索引的布尔序列。

    只按 t 时刻的得分选，不看次日买不买得进（那是 t+1 才知道的）；买不进的由
    backtest.run_portfolio 处理（不买，资金在其余股票间等分），和第一阶段一致。
    """
    r = score.groupby(panel["date"]).rank(ascending=False, method="first")
    return (r <= n).reindex(panel.index).fillna(False).astype(bool)


# ---------------------------------------------------------------------------
# 4. 组合、对冲、绩效
# ---------------------------------------------------------------------------
def stock_betas(d: pd.DataFrame, idx: pd.DataFrame, month_ends) -> pd.DataFrame:
    """每个月末 t、每只股票：过去 BETA_WINDOW 个交易日日收益对指数日收益的 beta。

    只用有成交的日子（停牌日收益记 0，会把 beta 压低），有效天数不足 BETA_MIN_OBS 记缺失。
    窗口以 t 为最后一天，只用 t 及以前的数据。
    beta = Σ(x−x̄)(m−m̄) / Σ(m−m̄)²，x 是个股收益，m 是同一天的指数收益（只取个股有成交的日子）。
    """
    import factors
    W, k = config.BETA_WINDOW, config.BETA_MIN_OBS
    x = factors.to_wide(d, d["ret"].where(d["tradable"]))
    m = idx.set_index("date")["close"].pct_change().reindex(x.index)
    valid = x.notna() & m.notna().to_numpy()[:, None]
    xv = x.where(valid)
    mv = pd.DataFrame(np.where(valid, m.to_numpy()[:, None], np.nan), index=x.index, columns=x.columns)
    roll = lambda z: z.rolling(W, min_periods=1).sum()  # noqa: E731
    n = valid.astype("float64").rolling(W, min_periods=1).sum()
    sx, sm = roll(xv), roll(mv)
    sxm, smm = roll(xv * mv), roll(mv * mv)
    beta = (sxm - sx * sm / n) / (smm - sm * sm / n)
    beta = beta.where(n >= k)
    me = pd.DatetimeIndex(pd.to_datetime(month_ends))
    out = beta.loc[me].stack().rename("beta").reset_index()
    out.columns = ["date", "code", "beta"]
    out["code"] = out["code"].astype("str")
    return out


def proxy_basis(idx_ret: pd.DataFrame, fut_ret: pd.DataFrame) -> pd.DataFrame:
    """代理品种每月的基差成本 = 期货收益 − 指数收益（两种口径）。"""
    return pd.DataFrame({"basis_vwap": fut_ret["fut_vwap"] - idx_ret["idx_vwap"],
                         "basis_close": fut_ret["fut_close"] - idx_ret["idx_close"]})


def strategy_returns(panel: pd.DataFrame, members: pd.Series, ret_col: str,
                     idx_ret: pd.DataFrame, fut_ret: pd.DataFrame | None = None,
                     cost_mult: float = 1.0, proxy: pd.DataFrame | None = None) -> pd.DataFrame:
    """每月：组合毛/净收益、换手、成本、持股数、指数收益、超额、对冲收益。

    hedge     主结果：组合净收益 − h ×（实际期货合约收益 + 期货开平仓成本），h = 持仓平均 beta。
    hedge_1to1  同上但 h = 1。
              期货未上市的月份用 指数收益 + 代理品种同期基差成本（proxy_basis）代替，
              代理也没有时用 指数收益 + MAIN_DISCOUNT/12（hedge_src 标明每月用的是哪种）。
    hedge_d%  敏感性：组合净收益 − 指数收益 − d/12（固定年化贴水 d，不扣期货成本）。
    basis_cost = 期货收益 − 指数收益：对冲实际多付（贴水收敛）或少付的部分。
    """
    port = backtest.run_portfolio(panel, members, ret_col, cost_mult).set_index("date")
    close_mode = ret_col.startswith("ret_close")
    port["index"] = idx_ret["idx_close" if close_mode else "idx_vwap"].reindex(port.index)
    port["excess"] = port["net"] - port["index"]
    for d in config.HEDGE_DISCOUNTS:
        port[f"hedge_{d:.0%}"] = port["excess"] - d / 12
    if fut_ret is None:
        fut_ret = pd.DataFrame(index=port.index, columns=["fut_vwap", "fut_close"], dtype=float)
    f = fut_ret["fut_close" if close_mode else "fut_vwap"].reindex(port.index).astype(float)
    has_fut = f.notna()
    pb = (proxy["basis_close" if close_mode else "basis_vwap"].reindex(port.index)
          if proxy is not None else pd.Series(np.nan, index=port.index))
    has_proxy = ~has_fut & pb.notna()
    port["hedge_src"] = np.select([has_fut, has_proxy], ["期货", "指数+代理期货基差"], "指数+固定贴水")
    port["fut"] = f.where(has_fut, port["index"] + pb.where(has_proxy, config.MAIN_DISCOUNT / 12))
    port["basis_cost"] = port["fut"] - port["index"]
    port["fut_cost"] = 2 * config.FUTURES_COST_PER_SIDE * cost_mult
    # 对冲比例 h：持仓股票 beta 的等权平均（beta 缺失的股票不参与平均；整月都缺失则按 1）
    if config.HEDGE_RATIO == "beta" and "beta" in panel.columns:
        held = panel.loc[members.fillna(False).astype(bool), ["date", "beta"]]
        h = held.groupby("date")["beta"].mean().reindex(port.index).fillna(1.0)
    else:
        h = pd.Series(float(config.HEDGE_RATIO) if config.HEDGE_RATIO != "beta" else 1.0,
                      index=port.index)
    port["hedge_ratio"] = h
    port["hedge"] = port["net"] - h * (port["fut"] + port["fut_cost"])
    port["hedge_1to1"] = port["net"] - port["fut"] - port["fut_cost"]
    port["hedge_cap80"] = config.STOCK_WEIGHT * port["hedge"]
    return port


def perf(r: pd.Series) -> dict:
    """第一阶段的绩效指标 + Calmar（年化收益 / |最大回撤|）。"""
    s = backtest.perf_stats(r)
    s["Calmar"] = s["年化收益"] / abs(s["最大回撤"]) if s["最大回撤"] < 0 else np.nan
    return s


def strategy_table(port: pd.DataFrame, index_name: str = "指数") -> pd.DataFrame:
    rows = [("组合（净）", port["net"]), (index_name, port["index"]),
            ("指数增强超额", port["excess"]),
            ("对冲（期货，按 beta 定比例）", port["hedge"]),
            ("对冲（期货，1:1）", port["hedge_1to1"]),
            (f"对冲（期货，{config.STOCK_WEIGHT:.0%} 仓位折算）", port["hedge_cap80"])]
    rows += [(f"对冲（指数 + 贴水 {d:.0%}）", port[f"hedge_{d:.0%}"]) for d in config.HEDGE_DISCOUNTS]
    out = pd.DataFrame([{"序列": name, **perf(r)} for name, r in rows])
    is_port = out["序列"] != index_name
    out.loc[is_port, "月均单边换手"] = float(port["sell"].iloc[1:].mean())
    out.loc[is_port, "平均持股数"] = float(port["n"].mean())
    return out
