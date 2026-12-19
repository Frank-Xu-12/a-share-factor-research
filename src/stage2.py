"""第二阶段：成分股样本、因子预处理、合成、选股、对冲收益与绩效。

流程（每个月末 t）：
    1. 样本 = 第一阶段股票池（in_pool）∩ t 当天的中证500 成分股；
    2. 每个因子在这个截面上：1%/99% 缩尾 → 标准化 → 对 size 做回归取残差 → 再标准化（列名 <因子>_n）；
    3. 合成得分 = 入选因子 × 方向 的等权平均（至少 COMPOSITE_MIN_FACTORS 个不缺失）；
    4. 选合成得分最高的 TOP_N 只，等权持有到下个月，交易与成本沿用第一阶段的 backtest.run_portfolio；
    5. 指数增强超额 = 组合净收益 − 中证500 同期收益；对冲收益 = 超额 − 年化贴水 / 12。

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


def load_index(raw_dir: Path) -> pd.DataFrame:
    idx = pd.read_parquet(raw_dir / "index" / f"{config.BENCH_INDEX}.parquet")
    idx["date"] = pd.to_datetime(idx["date"])
    for c in ("open", "high", "low", "close", "preclose"):
        idx[c] = pd.to_numeric(idx[c], errors="coerce")
    return idx.sort_values("date", ignore_index=True)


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
    """panel 加一列 in_zz500：t 当天是否在中证500 成分股名单里。"""
    key = pd.MultiIndex.from_frame(members[["date", "code"]])
    p = panel.copy()
    p["in_zz500"] = pd.MultiIndex.from_frame(p[["date", "code"]]).isin(key)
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
def strategy_returns(panel: pd.DataFrame, members: pd.Series, ret_col: str,
                     idx_ret: pd.DataFrame, cost_mult: float = 1.0) -> pd.DataFrame:
    """每月：组合毛/净收益、换手、成本、持股数、指数收益、超额、各档贴水下的对冲收益。"""
    port = backtest.run_portfolio(panel, members, ret_col, cost_mult).set_index("date")
    icol = "idx_close" if ret_col.startswith("ret_close") else "idx_vwap"
    port["index"] = idx_ret[icol].reindex(port.index)
    port["excess"] = port["net"] - port["index"]
    for d in config.HEDGE_DISCOUNTS:
        port[f"hedge_{d:.0%}"] = port["excess"] - d / 12
    port["hedge_main_cap80"] = config.STOCK_WEIGHT * port[f"hedge_{config.MAIN_DISCOUNT:.0%}"]
    return port


def perf(r: pd.Series) -> dict:
    """第一阶段的绩效指标 + Calmar（年化收益 / |最大回撤|）。"""
    s = backtest.perf_stats(r)
    s["Calmar"] = s["年化收益"] / abs(s["最大回撤"]) if s["最大回撤"] < 0 else np.nan
    return s


def strategy_table(port: pd.DataFrame) -> pd.DataFrame:
    rows = [("组合（净）", port["net"]), ("中证500", port["index"]),
            ("指数增强超额", port["excess"])]
    rows += [(f"对冲（贴水 {d:.0%}）", port[f"hedge_{d:.0%}"]) for d in config.HEDGE_DISCOUNTS]
    rows.append((f"对冲（贴水 {config.MAIN_DISCOUNT:.0%}，{config.STOCK_WEIGHT:.0%} 仓位折算）",
                 port["hedge_main_cap80"]))
    out = pd.DataFrame([{"序列": name, **perf(r)} for name, r in rows])
    is_port = out["序列"] != "中证500"
    out.loc[is_port, "月均单边换手"] = float(port["sell"].iloc[1:].mean())
    out.loc[is_port, "平均持股数"] = float(port["n"].mean())
    return out
