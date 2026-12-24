"""第五轮策略 B：股指期货跨期价差。规则见 docs/stage5_preregistration.md。

时间线：第 d 天收盘算信号 → 第 d+1 天收盘成交 → 第 d+2 天起计收益。
收益按单边名义金额计：做多合约的日收益 − 做空合约的日收益 − 成本。
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
import stage3  # noqa: E402

QUARTERS = ("03", "06", "09", "12")


def basis_table(fut: pd.DataFrame, spot: pd.Series) -> pd.DataFrame:
    """每天每个可用合约一行：days（剩余自然日）、basis（年化基差，负数是贴水）、value（成交额）。"""
    f = fut[["date", "symbol", "close", "volume"]].copy()
    f["date"] = pd.to_datetime(f["date"])
    f = f[f["close"] > 0]
    exp = {s: stage3.expiry_of(s) for s in f["symbol"].unique()}
    f["days"] = (f["symbol"].map(exp) - f["date"]).dt.days
    f = f[f["days"] >= config.S5_MIN_DAYS]
    f["basis"] = (f["close"] / f["date"].map(spot) - 1) * 365 / f["days"]
    f["value"] = f["close"] * f["volume"]
    return f.dropna(subset=["basis"]).sort_values(["date", "days"], ignore_index=True)


def signals(tab: pd.DataFrame, rule: str) -> pd.DataFrame:
    """每天收盘后的目标：long、short 两个合约。可用合约不足两个、或两腿相同时不持仓。"""
    rows = {}
    for day, g in tab.groupby("date"):
        if rule == "B1":
            lo, sh = g.loc[g["basis"].idxmin(), "symbol"], g.loc[g["basis"].idxmax(), "symbol"]
        else:
            q = g[g["symbol"].str[-2:].isin(QUARTERS)]
            lo = g["symbol"].iloc[0]
            sh = q["symbol"].iloc[-1] if len(q) else lo
        rows[day] = (lo, sh) if lo != sh else (None, None)
    return pd.DataFrame.from_dict(rows, orient="index", columns=["long", "short"])


def backtest(fut: pd.DataFrame, sig: pd.DataFrame, cal: pd.DatetimeIndex, cost: float) -> pd.DataFrame:
    """一个品种的日收益：gross、cost、net。没有持仓的日子（未上市）为缺失。"""
    f = fut.assign(date=pd.to_datetime(fut["date"]))
    close = f.pivot(index="date", columns="symbol", values="close").reindex(cal)
    ret = close.where(close > 0).ffill().pct_change(fill_method=None)
    target = pd.DataFrame(0.0, index=cal, columns=close.columns)
    for side, v in (("long", 1.0), ("short", -1.0)):
        for d, s in sig[side].dropna().items():
            target.at[d, s] += v
    pos = target.shift(1, fill_value=0.0)              # 当天收盘后实际持有
    prev = pos.shift(1, fill_value=0.0)
    gross = (prev * ret.fillna(0.0)).sum(axis=1)
    fee = (pos - prev).abs().sum(axis=1) * cost
    live = (prev != 0).any(axis=1) | (pos != 0).any(axis=1)
    out = pd.DataFrame({"gross": gross, "cost": fee, "net": gross - fee}).where(live)
    out["trades"] = (pos - prev).abs().sum(axis=1).where(live)
    return out


def capacity(tab: pd.DataFrame, sig: pd.DataFrame, mult: int) -> pd.Series:
    """每天两条腿里成交额较小的那条（元）。"""
    v = tab.set_index(["date", "symbol"])["value"] * mult
    s = sig.dropna()
    legs = [v.reindex(pd.MultiIndex.from_arrays([s.index, s[c]])).to_numpy() for c in ("long", "short")]
    return pd.Series(np.minimum(*legs), index=s.index)
