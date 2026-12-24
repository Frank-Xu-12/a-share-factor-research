"""第五轮策略 A：多资产风险平价。规则见 docs/stage5_preregistration.md。

时间线：月末 t 收盘后算权重 → t 的次日 b 调仓 → 持有到下个月末 t1 的次日 s。
协方差只用截至 t 的日收益；商品期货换月看前一天收盘的持仓量，次日收盘才换。
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
import backtest  # noqa: E402

ASSETS = ["equity", "bond", "gold", "commodity"]


# ---------------------------------------------------------------------------
# 1. 商品期货拼接
# ---------------------------------------------------------------------------
def roll_schedule(oi: pd.DataFrame) -> pd.Series:
    """oi：交易日 × 合约（列名如 M2105）的持仓量。返回每天收盘后选中的合约。

    只在交割月晚于当前月份的合约里选持仓量最大的；只往后换，不往回换。
    """
    ym = pd.Series({c: 2000 * 12 + int(c[-4:-2]) * 12 + int(c[-2:]) for c in oi.columns})
    cur, out = None, {}
    for day, row in oi.iterrows():
        now = day.year * 12 + day.month
        ok = row[(ym > now) & (row > 0)]
        if cur is not None:
            ok = ok[ym[ok.index] >= ym[cur]]
        if len(ok):
            cur = ok.idxmax()
        elif cur is not None and ym[cur] <= now:
            raise ValueError(f"{day:%Y-%m-%d} 没有可以换过去的合约，当前 {cur}")
        out[day] = cur
    return pd.Series(out, dtype=object)


def commodity_returns(raw: pd.DataFrame, cal: pd.DatetimeIndex) -> tuple[pd.Series, pd.Series]:
    """一个品种的日收益（已扣换月成本）和每天收盘后实际持有的合约。

    raw：date、symbol、close、oi。第 d−1 天收盘后选中的合约，第 d 天收盘才换过去，
    所以第 d+1 天起才赚它的收益：第 d 天的收益算在第 d−2 天收盘选中的合约上。
    """
    raw = raw.assign(date=pd.to_datetime(raw["date"]))
    close = raw.pivot(index="date", columns="symbol", values="close").reindex(cal)
    oi = raw.pivot(index="date", columns="symbol", values="oi").reindex(cal).fillna(0.0)
    held = roll_schedule(oi).shift(1)                 # 当天收盘后实际持有
    r = close.where(close > 0).ffill().pct_change(fill_method=None)      # 个别天没有成交价时按前一价
    prev = held.shift(1)
    ret = pd.Series([r.at[d, c] if isinstance(c, str) else np.nan for d, c in prev.items()], index=cal)
    rolled = held.notna() & prev.notna() & (held != prev)
    return ret - rolled * 2 * config.S5_COST["commodity"], held


def series(path, col: str, cal: pd.DatetimeIndex) -> pd.Series:
    """读一列价格，对齐到 A 股交易日；个别缺失的日子沿用前一天，变动并入下一天。"""
    df = pd.read_parquet(path)
    s = pd.Series(pd.to_numeric(df[col], errors="coerce").to_numpy(), index=pd.to_datetime(df["date"]))
    return s.sort_index().reindex(cal, method="ffill")


def asset_daily(folder, idx: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """四类资产的日收益（列是 ASSETS）、每个商品品种的日收益、每天收盘后持有的合约。回测和模拟盘共用。"""
    cal = pd.DatetimeIndex(idx["date"])
    com = pd.read_parquet(folder / "commodity.parquet")
    v_of = com["symbol"].str[:-4]
    parts, held = {}, {}
    for v in config.S5_COMMODITIES:
        parts[v], held[v] = commodity_returns(com[v_of == v], cal)
    daily = pd.DataFrame({
        "equity": idx.set_index("date")["close"].pct_change(),
        "bond": series(folder / "bond.parquet", "total", cal).pct_change(),
        "gold": series(folder / "gold.parquet", "close", cal).pct_change(),
        "commodity": pd.DataFrame(parts).mean(axis=1, skipna=False)})
    return daily, pd.DataFrame(parts), pd.DataFrame(held)


# ---------------------------------------------------------------------------
# 2. 风险平价权重
# ---------------------------------------------------------------------------
def risk_parity(cov: np.ndarray, tol: float = 1e-12, max_iter: int = 10_000) -> np.ndarray:
    """风险贡献相等、权重为正、合计为 1 的权重（循环坐标下降，解是唯一的）。

    解 x_i (Σx)_i = 常数：逐个资产解一元二次方程 σ_ii x² + c x − 1/n = 0，直到收敛，再归一化。
    """
    n = len(cov)
    x = 1 / np.sqrt(np.diag(cov))
    for _ in range(max_iter):
        old = x.copy()
        for i in range(n):
            c = cov[i] @ x - cov[i, i] * x[i]
            x[i] = (-c + np.sqrt(c * c + 4 * cov[i, i] / n)) / (2 * cov[i, i])
        if np.max(np.abs(x / old - 1)) < tol:
            break
    else:
        raise RuntimeError("风险平价没有收敛")
    return x / x.sum()


def risk_share(w: np.ndarray, cov: np.ndarray) -> np.ndarray:
    m = cov @ w
    return w * m / (w @ m)


def weights(daily: pd.DataFrame, month_ends) -> tuple[pd.DataFrame, float]:
    """每个月末的权重，以及各月风险贡献偏离 1/n 的最大值（自检用）。"""
    out, worst = {}, 0.0
    for t in month_ends:
        x = daily.loc[:t, ASSETS].iloc[-config.S5_COV_WINDOW:]
        if len(x) < config.S5_COV_WINDOW or x.isna().any().any():
            raise ValueError(f"{t:%Y-%m-%d} 之前的日收益不足 {config.S5_COV_WINDOW} 天或有缺失")
        cov = x.cov().to_numpy()
        w = risk_parity(cov)
        worst = max(worst, float(np.abs(risk_share(w, cov) - 1 / len(w)).max()))
        out[t] = w
    return pd.DataFrame(out, index=ASSETS).T, worst


# ---------------------------------------------------------------------------
# 3. 持有期收益与组合
# ---------------------------------------------------------------------------
def next_day(cal: pd.DatetimeIndex, t) -> pd.Timestamp:
    return cal[cal.searchsorted(pd.Timestamp(t), side="right")]


def period_returns(daily: pd.DataFrame, periods: pd.DataFrame) -> pd.DataFrame:
    """periods：索引 t，列 b、s。返回每期从 b 收盘到 s 收盘的复合收益（日收益的 b+1 至 s）。"""
    log = np.log1p(daily).cumsum()
    return np.expm1(log.loc[periods["s"]].to_numpy() - log.loc[periods["b"]].set_axis(periods.index))


def combine(w: pd.DataFrame, r: pd.DataFrame, equity_cost: str) -> pd.DataFrame:
    """按月合成：毛收益、成本、净收益。r 的列是 ASSETS。

    换手 = |新权重 − 漂移后的旧权重|，第一个月从现金建仓。
    equity_cost：equity_index、equity_stock 按换手收费；future 是每月换合约，按全部股票仓位收一开一平。
    """
    rate = pd.Series({"equity": config.S5_COST[equity_cost], "bond": config.S5_COST["bond"],
                      "gold": config.S5_COST["gold"], "commodity": config.S5_COST["commodity"]})
    drift, rows = pd.Series(0.0, index=ASSETS), []
    for t in w.index:
        trade = (w.loc[t] - drift).abs()
        cost = trade * rate
        if equity_cost == "future":
            cost["equity"] = 2 * w.at[t, "equity"] * rate["equity"]
        elif equity_cost == "equity_stock" and w.at[t, "equity"] < drift["equity"]:
            cost["equity"] = trade["equity"] * backtest.sell_cost_rate(t)        # 减仓另有印花税
        gross = float((w.loc[t] * r.loc[t]).sum())
        rows.append({"date": t, "gross": gross, "cost": float(cost.sum()),
                     "net": gross - float(cost.sum()), "turnover": float(trade.sum() / 2)})
        drift = w.loc[t] * (1 + r.loc[t]) / (1 + gross)
    return pd.DataFrame(rows).set_index("date")


def daily_nav(w: pd.DataFrame, daily: pd.DataFrame, periods: pd.DataFrame,
              cost: pd.Series) -> pd.Series:
    """按日收益序列：持有期内权重自然漂移，成本记在调仓后的第一天。"""
    out = []
    for t, p in periods.iterrows():
        x = daily.loc[p["b"]:p["s"], ASSETS].iloc[1:]
        nav = (1 + x).cumprod() @ w.loc[t]
        r = nav / nav.shift(1, fill_value=1.0) - 1
        r.iloc[0] -= cost[t]
        out.append(r)
    return pd.concat(out)
