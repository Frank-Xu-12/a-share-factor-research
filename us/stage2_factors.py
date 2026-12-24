"""美股第二轮：从日线面板算股票池、因子、beta 和持有期收益。规则见 us/preregistration2.md。

日线用"日期 × 代码"的宽表，同一行是同一天：
    close   拆股和分红都调整过的收盘价，用来算收益
    price   未调整收盘价，用来判断 5 美元门槛和市值
    volume  未调整成交量（股）
    shares  当天已经申报、投资者能看到的总股本（股），单位与未调整成交量一致
换手率 = volume / shares，两者都是未调整口径，拆股当天同时变化，所以不会跳。
"""
import numpy as np
import pandas as pd

MONTH, YEAR = 21, 252
MIN_TRADED, MIN_PRICE, MIN_DOLLAR_VOL, TOP_N = 240, 5.0, 5e6, 1000


def month_ends(dates: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """每个月最后一个交易日。最后一个月可能没走完，由调用者决定要不要去掉。"""
    s = pd.Series(dates, index=dates)
    return pd.DatetimeIndex(s.groupby(dates.to_period("M")).max())


def betas(ret: pd.DataFrame, mkt: pd.Series, window: int = YEAR) -> pd.DataFrame:
    """每只股票对市场的滚动 beta，再向 1 收缩一半。只用当天及以前的收益。"""
    m = mkt.reindex(ret.index)
    pair = ret.notna() & m.notna().to_numpy()[:, None]
    x = pair.mul(m, axis=0).where(pair)                     # 只在股票有收益的日子取市场收益
    y = ret.where(pair)
    roll = dict(window=window, min_periods=MIN_TRADED - 1)
    ex, ey = x.rolling(**roll).mean(), y.rolling(**roll).mean()
    cov = (x * y).rolling(**roll).mean() - ex * ey
    var = (x * x).rolling(**roll).mean() - ex * ex
    return 0.5 * cov / var.where(var > 0) + 0.5


def _residual(y: pd.Series, xs: pd.DataFrame) -> pd.Series:
    """截面回归 y = a + Σ b_k x_k + 残差，返回残差。"""
    d = pd.concat([y.rename("_y"), xs], axis=1).replace([np.inf, -np.inf], np.nan).dropna()
    a = np.column_stack([np.ones(len(d)), d.drop(columns="_y").to_numpy()])
    coef, *_ = np.linalg.lstsq(a, d["_y"].to_numpy(), rcond=None)
    return pd.Series(d["_y"].to_numpy() - a @ coef, index=d.index).reindex(y.index)


def build_panel(close, price, volume, shares, mkt) -> pd.DataFrame:
    """每个月末 × 入池股票一行：市值、三个因子、beta。只用月末当天及以前的数据。"""
    ret = close.pct_change(fill_method=None)
    traded = volume.fillna(0) > 0
    turn = (volume / shares).where(traded)
    t21 = turn.rolling(MONTH, min_periods=15).mean()
    t252 = turn.rolling(YEAR, min_periods=MIN_TRADED).mean()
    dvol = (price * volume).rolling(MONTH, min_periods=15).median()
    n_traded = traded.rolling(YEAR, min_periods=1).sum()
    vol = ret.rolling(YEAR, min_periods=MIN_TRADED - 1).std()
    beta = betas(ret, mkt)

    rows = []
    for t in month_ends(close.index):
        x = pd.DataFrame({"price": price.loc[t], "mcap": price.loc[t] * shares.loc[t],
                          "dvol": dvol.loc[t], "n": n_traded.loc[t], "turn21": t21.loc[t],
                          "t252": t252.loc[t], "beta": beta.loc[t], "vol": vol.loc[t],
                          "today": traded.loc[t]})
        x = x[x["today"] & (x["price"] >= MIN_PRICE) & (x["dvol"] >= MIN_DOLLAR_VOL)
              & (x["n"] >= MIN_TRADED) & x["mcap"].gt(0)
              & x[["turn21", "t252", "beta", "vol"]].notna().all(axis=1)]
        if len(x) < 50:
            continue
        x = x.nlargest(TOP_N, "mcap")
        lt = np.log(x["turn21"])
        x["turn21_res"] = _residual(lt, pd.DataFrame(
            {"beta": x["beta"], "size": np.log(x["mcap"]), "vol": x["vol"]}))
        x["abturn"] = x["turn21"] / x["t252"]
        rows.append(x.drop(columns=["today", "n"]).assign(date=t).rename_axis("code").reset_index())
    return pd.concat(rows, ignore_index=True)


def holding_returns(close: pd.DataFrame, dates) -> pd.DataFrame:
    """月末 t 的信号：t 的下一交易日收盘买入，持有到下个月末的下一交易日收盘。

    中途停止交易的股票按最后一个收盘价变现（gone = True）。买入日没有价格的记缺失（买不进）。
    """
    idx = close.index
    entry = {t: idx[idx.get_loc(t) + 1] for t in dates if idx.get_loc(t) + 1 < len(idx)}
    ts = sorted(entry)
    filled = close.ffill()
    last = close.apply(pd.Series.last_valid_index)
    out = []
    for t, u in zip(ts[:-1], ts[1:]):
        a, b = entry[t], entry[u]
        out.append(pd.DataFrame({"ret": filled.loc[b] / close.loc[a] - 1,
                                 "gone": last < b}).assign(date=t, entry=a, exit=b)
                   .rename_axis("code").reset_index())
    return pd.concat(out, ignore_index=True).dropna(subset=["ret"])
