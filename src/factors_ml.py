"""第四轮新增的价量与估值特征。定义事先登记在 docs/stage4_preregistration.md 第 3 节。

输入：data/clean/daily.parquet。输出：每个月末、每只股票一行的长表（date、code、19 个特征）。
第 20 个新特征 beta 由 stage2.stock_betas 计算，在 run_stage4.py 里合并。

和前几轮一样：摊成"交易日 × 股票"的宽表，按行滚动，再取月末那几行。停牌日占窗口里的位置，
但不算有效观测；窗口内有成交的日子不足要求的记缺失（5 天窗口 3 天、20 天 15 天、60 天 40 天、
250 天 120 天）。所有窗口都以月末 t 为最后一天，只用 t 及以前的数据。
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
import factors_stage2 as fs2  # noqa: E402

EXTRA_COLS = ["open", "high", "low", "preclose", "vwap", "psTTM", "pcfNcfTTM"]
DAILY_COLS = fs2.DAILY_COLS + EXTRA_COLS
FEATURES = [f for f in config.ML_NEW_FEATURES if f != "beta"]
MIN_OBS = {5: 3, 20: config.FACTOR_MIN_OBS, 60: 40, 250: config.ABTURN_LONG_MIN_OBS}


def load_daily(clean_dir: Path) -> pd.DataFrame:
    d = pd.read_parquet(clean_dir / "daily.parquet", columns=DAILY_COLS)
    d["date"] = pd.to_datetime(d["date"])
    d["code"] = d["code"].astype("str")
    d["tradable"] = d["tradable"].astype(bool)
    return d


class Wide:
    """把长表的列摊成宽表；行列位置只算一次，每列只占一份内存。"""

    def __init__(self, d: pd.DataFrame):
        self.d = d
        self.r, self.dates = pd.factorize(d["date"], sort=True)
        self.c, self.codes = pd.factorize(d["code"], sort=True)

    def __call__(self, values) -> pd.DataFrame:
        a = np.full((len(self.dates), len(self.codes)), np.nan)
        a[self.r, self.c] = np.asarray(values, dtype="float64")
        return pd.DataFrame(a, index=pd.DatetimeIndex(self.dates), columns=self.codes)


def compute(d: pd.DataFrame, month_ends) -> pd.DataFrame:
    if d.duplicated(["date", "code"]).any():
        raise ValueError("日线有重复的 (date, code)")
    wide = Wide(d)
    me = pd.DatetimeIndex(pd.to_datetime(month_ends))
    missing = me.difference(pd.DatetimeIndex(wide.dates))
    if len(missing):
        raise ValueError(f"这些月末在日线里没有: {list(missing[:5])}")
    trd = d["tradable"]
    n = {w: wide(trd).fillna(0.0).rolling(w, min_periods=1).sum() for w in MIN_OBS}
    out = {}

    def keep(name, w_df, window=None):
        """只留月末几行，省内存；window 给出时检查窗口内有成交的天数。"""
        x = w_df.loc[me]
        if window:
            x = x.where(n[window].loc[me] >= MIN_OBS[window])
        out[name] = x.replace([np.inf, -np.inf], np.nan)

    def mean(x, w):
        return x.rolling(w, min_periods=1).mean()

    def std(x, w):
        return x.rolling(w, min_periods=2).std(ddof=1)

    # 价格位置与动量
    adj = wide(d["adj_close"])
    keep("rev5", -(adj / adj.shift(5) - 1), 5)
    keep("mom60", adj / adj.shift(60) - 1, 60)
    keep("mom250", adj.shift(20) / adj.shift(250) - 1, 250)
    keep("high250", adj / adj.rolling(250, min_periods=1).max(), 250)
    del adj

    # 换手与成交额
    turn = wide(d["turn"].where(trd))
    m20 = mean(turn, 20)
    keep("turn5r", (mean(turn, 5) / m20.where(m20 > 0)).where(n[5] >= MIN_OBS[5]), 20)
    keep("turncv20", std(turn, 20) / m20.where(m20 > 0), 20)
    keep("amtstd20", std(np.log(wide(d["amount"].where(trd & (d["amount"] > 0)))), 20), 20)

    # 日收益的分布
    ret = wide(d["ret"].where(trd))
    keep("max20", ret.rolling(20, min_periods=1).max(), 20)
    keep("skew20", ret.rolling(20, min_periods=3).skew(), 20)
    v60 = std(ret, 60)
    keep("vol60", v60, 60)
    # ivol60：对全市场等权收益回归后残差的标准差 = 总标准差 × sqrt(1 − 相关系数²)
    mkt = pd.DataFrame(np.repeat(ret.mean(axis=1).to_numpy()[:, None], ret.shape[1], axis=1),
                       index=ret.index, columns=ret.columns).where(ret.notna())
    keep("ivol60", v60 * np.sqrt((1 - rolling_corr(ret, mkt, 60) ** 2).clip(lower=0)), 60)
    del mkt, v60
    keep("pvcorr20", rolling_corr(ret, turn, 20), 20)
    del ret, turn, m20

    # 日内形态
    hl = d["high"] - d["low"]
    keep("range20", mean(wide((hl / d["preclose"]).where(trd & (d["preclose"] > 0))), 20), 20)
    clv = (2 * d["close"] - d["high"] - d["low"]) / hl.where(hl > 0)
    keep("clv20", mean(wide(clv.where(trd)), 20), 20)
    keep("onret20", mean(wide((d["open"] / d["preclose"] - 1).where(trd & (d["preclose"] > 0))), 20), 20)
    keep("idret20", mean(wide((d["close"] / d["open"] - 1).where(trd & (d["open"] > 0))), 20), 20)
    keep("vwapdev20", mean(wide((d["close"] / d["vwap"] - 1).where(trd & (d["vwap"] > 0))), 20), 20)

    # 估值（t 当天）
    for name, col in (("sp", "psTTM"), ("cfp", "pcfNcfTTM")):
        keep(name, 1.0 / wide(d[col].where(d[col] != 0)))

    long = pd.concat({k: v.stack() for k, v in out.items()}, axis=1)
    long.index.names = ["date", "code"]
    long = long.dropna(how="all").reset_index()
    long["code"] = long["code"].astype("str")
    return long[["date", "code"] + FEATURES]


def rolling_corr(x: pd.DataFrame, y: pd.DataFrame, w: int) -> pd.DataFrame:
    """按列配对的滚动相关系数，只用两者都不缺失的日子。x 或 y 在窗口内不变时为缺失。"""
    ok = x.notna() & y.notna()
    x, y = x.where(ok), y.where(ok)
    m = lambda z: z.rolling(w, min_periods=3).mean()  # noqa: E731
    mx, my = m(x), m(y)
    cov = m(x * y) - mx * my
    vx, vy = m(x * x) - mx ** 2, m(y * y) - my ** 2
    # 平方均值减均值平方有舍入误差，方差小到这个程度就当作不变
    good = (vx > 1e-10 * m(x * x)) & (vy > 1e-10 * m(y * y))
    return (cov / np.sqrt(vx.where(good) * vy.where(good))).clip(-1, 1)
