"""把很多单因子多空收益合成一个组合，并扣掉交易成本和借券费。

输入都是"月 × 因子"的宽表，行索引是 pandas 月度 Period：
    ret       因子当月多空收益（小数，做多好的一组、做空差的一组）
    turnover  单边月换手：本月初换掉的股票比例（两条腿平均，0 到 1）
关键约定：第 t 月的权重只用 t−1 月及以前的数据，代码里统一用 shift(1) 实现。
"""
import numpy as np
import pandas as pd

import config_us as C


def eligible(ret: pd.DataFrame, pub_year: pd.Series) -> pd.DataFrame:
    """第 t 月能不能用因子 i：发表年份已过完，且 t−1 月以前有足够历史，当月有收益。"""
    years = np.asarray(ret.index.year)[:, None]
    published = years > pub_year.reindex(ret.columns).to_numpy(dtype="float64")[None, :]
    history = ret.notna().cumsum().shift(1).fillna(0) >= C.MIN_HISTORY
    return history & published & ret.notna()


def weights(ret, elig, category) -> pd.DataFrame:
    """类别内按波动率倒数加权，类别之间等权。每月权重之和为 1（没有可用因子则为 0）。"""
    vol = ret.rolling(C.VOL_WINDOW, min_periods=C.VOL_WINDOW).std().shift(1)
    inv = (1 / vol.where(vol > 0)).where(elig)
    cat = category.reindex(ret.columns)
    w = inv.T.groupby(cat).transform(lambda s: s / s.sum()).T   # 类别内归一
    n_cat = w.notna().T.groupby(cat).any().T.sum(axis=1)
    return w.div(n_cat.where(n_cat > 0), axis=0).fillna(0.0)


def lever(gross: pd.Series) -> pd.Series:
    """按过去 36 个月波动率把组合调到目标波动；历史不够时不加杠杆。"""
    vol = gross.rolling(C.VOL_WINDOW, min_periods=C.VOL_WINDOW).std().shift(1) * np.sqrt(12)
    return (C.TARGET_VOL / vol.where(vol > 0)).clip(upper=C.MAX_LEVERAGE).fillna(1.0)


def run(ret, turnover, pub_year, category, version, cost=C.COST, borrow=C.BORROW) -> pd.DataFrame:
    """跑一个版本，返回每月 毛收益、成交额、成本、借券费、净收益、杠杆、因子个数。"""
    elig = eligible(ret, pub_year)
    if version in ("M2", "M3"):
        avg_to = turnover.rolling(C.VOL_WINDOW, min_periods=12).mean().shift(1)
        elig &= avg_to <= C.MAX_TURNOVER
    if version == "M3":
        elig &= ret.rolling(C.MOM_WINDOW, min_periods=C.MOM_WINDOW).sum().shift(1) > 0

    w = weights(ret, elig, category)
    raw = (w * ret.fillna(0)).sum(axis=1)
    active = w.sum(axis=1) > 0
    lev = lever(raw.where(active))
    pos = w.mul(lev, axis=0)

    # 成交额（多空两条腿合计，买和卖都算）：
    #   因子内部换股：仓位 × 单边换手 × 2（卖旧买新）× 2（两条腿）
    #   因子权重变化：|Δ仓位| × 2（两条腿）
    to = turnover.reindex_like(ret).fillna(turnover.mean())
    inner = (pos * to * 4).sum(axis=1)
    outer = pos.diff().abs().fillna(pos.abs()).sum(axis=1) * 2
    out = pd.DataFrame({"gross": raw * lev, "traded": inner + outer, "leverage": lev,
                        "short": pos.sum(axis=1), "n": (w > 0).sum(axis=1)})
    out["cost"] = out["traded"] * cost
    out["borrow"] = out["short"] * borrow / 12
    out["net"] = out["gross"] - out["cost"] - out["borrow"]
    return out[active]


def nw_t(x) -> float:
    """Newey-West t 值，滞后阶数与 A 股部分 src/evaluate.py 相同。"""
    x = np.asarray(pd.Series(x).dropna(), dtype="float64")
    n = len(x)
    e = x - x.mean()
    lags = int(np.floor(4 * (n / 100) ** (2 / 9)))
    var = e @ e / n + sum(2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
                          for k in range(1, lags + 1))
    return float(x.mean() / np.sqrt(var / n))


def perf(r: pd.Series) -> dict:
    """年化收益（几何）、波动、夏普（多空自融资，不减无风险利率）、最大回撤、NW t。"""
    r = r.dropna()
    nav = (1 + r).cumprod()
    peak = nav.cummax().clip(lower=1.0)          # 起点净值 1 也算高点
    return {"年化": nav.iloc[-1] ** (12 / len(r)) - 1, "波动": r.std() * np.sqrt(12),
            "夏普": r.mean() / r.std() * np.sqrt(12), "最大回撤": (nav / peak - 1).min(),
            "NW_t": nw_t(r), "月数": len(r)}
