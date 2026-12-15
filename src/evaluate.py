"""因子评估：月度 IC / Rank IC、ICIR、t 值（普通与 Newey-West）、胜率。

IC（信息系数）：每个月末 t，在当月股票池的截面上，算因子值与下月收益的相关系数。
    - Pearson IC：因子先按 IC_WINSOR 分位数缩尾（防止几只极端股票主导相关系数），收益不动；
    - Rank IC：因子和收益都换成截面排名再算 Pearson，等价于 Spearman 相关，对极端值不敏感。
一共得到约 107 个月的 IC 序列，再做汇总：
    均值、标准差、ICIR = 均值 / 标准差（月度），年化 ICIR = 月度 ICIR × √12，
    t 值 = 均值 / (标准差 / √N)，Newey-West t 值（考虑 IC 序列的自相关），
    胜率 = IC 方向与预期方向一致的月份占比。

样本：只用 in_pool 为 True、因子和下月收益都不缺失的股票。
下月收益缺失 = 次日买不进（停牌或一字涨停），这种股票实际买不到，不参与评估。
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

RET_EXTRA = ["delisted", "delisted_close"]


def build_panel(pool: pd.DataFrame, fwd: pd.DataFrame, factors: pd.DataFrame) -> pd.DataFrame:
    """把股票池、下月收益、因子拼成一张表：每个月末 × 入池股票一行。

    最后一个月末没有"下个月"，所有收益都是缺失，这里直接去掉。
    """
    p = pool.loc[pool["in_pool"], ["date", "code"]].copy()
    ret_cols = [c for c in fwd.columns if c.startswith("ret_")] + \
               [c for c in RET_EXTRA if c in fwd.columns] + ["next_date"]
    p = p.merge(fwd[["date", "code"] + ret_cols], on=["date", "code"], how="left",
                validate="one_to_one")
    p = p.merge(factors, on=["date", "code"], how="left", validate="one_to_one")
    p = p[p["next_date"].notna()]
    return p.sort_values(["date", "code"], ignore_index=True)


def winsorize(s: pd.Series, q: float) -> pd.Series:
    """截面缩尾：低于 q 分位数的设成 q 分位数，高于 1-q 分位数的设成 1-q 分位数。"""
    if q <= 0 or s.notna().sum() < 3:
        return s
    lo, hi = s.quantile(q), s.quantile(1 - q)
    return s.clip(lo, hi)


def monthly_ic(panel: pd.DataFrame, factor: str, ret_col: str) -> pd.DataFrame:
    """每个月一行：date、ic、rank_ic、n（参与计算的股票数）。"""
    rows = []
    for date, g in panel.groupby("date", sort=True):
        x = g[[factor, ret_col]].dropna()
        n = len(x)
        if n < 10:
            rows.append({"date": date, "ic": np.nan, "rank_ic": np.nan, "n": n})
            continue
        f = winsorize(x[factor], config.IC_WINSOR)
        ic = np.corrcoef(f, x[ret_col])[0, 1]
        rank_ic = np.corrcoef(x[factor].rank(), x[ret_col].rank())[0, 1]
        rows.append({"date": date, "ic": ic, "rank_ic": rank_ic, "n": n})
    return pd.DataFrame(rows)


def nw_tstat(x, lags: int | None = None) -> float:
    """Newey-West t 值：检验 x 的均值是否为 0，标准误考虑最多 lags 阶自相关。

    月度 IC 序列可能有自相关（因子本身有持续性），普通 t 值会高估显著性。
    lags 默认用常见的经验公式 floor(4 × (N/100)^(2/9))，N≈107 时为 4。
    方差 = γ0 + 2 Σ_{k=1..L} (1 - k/(L+1)) γk，γk 是 k 阶自协方差（除以 N）。
    """
    x = np.asarray(x, dtype="float64")
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 3:
        return np.nan
    if lags is None:
        lags = int(np.floor(4 * (n / 100) ** (2 / 9)))
    e = x - x.mean()
    var = e @ e / n
    for k in range(1, lags + 1):
        gamma = e[k:] @ e[:-k] / n
        var += 2 * (1 - k / (lags + 1)) * gamma
    return float(x.mean() / np.sqrt(var / n))


def ic_summary(ic: pd.DataFrame, direction: int) -> dict:
    """把 IC 序列汇总成一行。direction 是预期方向（+1 / -1），只用于算胜率。"""
    out = {}
    for col, name in (("ic", "IC"), ("rank_ic", "RankIC")):
        s = ic[col].dropna()
        n = len(s)
        mean, std = s.mean(), s.std(ddof=1)
        out[f"{name}均值"] = mean
        out[f"{name}标准差"] = std
        out[f"{name}_IR"] = mean / std
        out[f"{name}_IR年化"] = mean / std * np.sqrt(12)
        out[f"{name}_t"] = mean / (std / np.sqrt(n))
        out[f"{name}_NW_t"] = nw_tstat(s)
        out[f"{name}胜率"] = float((np.sign(s) == direction).mean())
    out["月数"] = int(ic["rank_ic"].notna().sum())
    out["平均股票数"] = float(ic["n"].mean())
    return out


def factor_corr(panel: pd.DataFrame, a: str, b: str) -> float:
    """两个因子每个月截面 Rank 相关系数的平均值（看两个因子是不是在说同一件事）。"""
    vals = []
    for _, g in panel.groupby("date"):
        x = g[[a, b]].dropna()
        if len(x) >= 10:
            vals.append(np.corrcoef(x[a].rank(), x[b].rank())[0, 1])
    return float(np.mean(vals)) if vals else np.nan
