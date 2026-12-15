"""第一阶段因子：20 日反转（rev20）和 20 日换手率（turn20）。

输入：data/clean/daily.parquet（clean.py 产出）里的 date、code、adj_close、turn、tradable。
输出：每个月末、每只股票一行的因子值（长表：date、code、rev20、turn20、n_obs_rev、n_obs_turn）。

计算方法：先把日线摊成"交易日 × 股票"的宽表，在宽表上按行滚动（rolling），
再只取月末那几行。宽表的行是全市场交易日历，所以"过去 20 个交易日"对每只股票都是同一组日子，
停牌的日子也占一个位置（停牌日有行、收益为 0、不算有效观测）。

防未来函数：rolling 窗口以月末 t 为最后一天（含 t），只用 t 及以前的数据。
信号在 t 收盘后才算得出，主结果在 t 的次日按成交均价买入，所以用到 t 的收盘价没有问题。
compute_factors 的 lead 参数只给"未来函数对照实验"用：lead=1 表示故意多看一天（用到 t+1 的数据）。
tests/test_stage1.py 里有专门的检查：改掉 t 之后的全部数据，t 的因子值必须一点不变。
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

DAILY_COLS = ["date", "code", "adj_close", "turn", "tradable"]
FACTOR_NAMES = ["rev20", "turn20"]


def load_daily(clean_dir: Path) -> pd.DataFrame:
    """只读算因子需要的几列，省内存（全表 1000 多万行、几十列）。"""
    d = pd.read_parquet(clean_dir / "daily.parquet", columns=DAILY_COLS)
    d["date"] = pd.to_datetime(d["date"])
    d["code"] = d["code"].astype("str")
    d["tradable"] = d["tradable"].astype(bool)
    return d


def to_wide(d: pd.DataFrame, values: pd.Series) -> pd.DataFrame:
    """长表的一列 → 宽表（行 = 交易日，列 = 股票）。某只股票某天没有行（未上市、已退市）就是 NaN。"""
    w = pd.DataFrame({"date": d["date"].to_numpy(), "code": d["code"].to_numpy(),
                      "v": values.to_numpy(dtype="float64")})
    return w.pivot(index="date", columns="code", values="v").sort_index()


def compute_factors(d: pd.DataFrame, month_ends, lead: int = 0) -> pd.DataFrame:
    """在每个月末算两个因子。

    rev20  = -(adj_close[t] / adj_close[t-20] - 1)：过去 20 个交易日的涨幅取负号。
             adj_close 是 clean.py 用日收益连乘出来的复权价，已包含分红送转。
             t-20 是交易日历上往前数 20 天，这天该股票必须有行（上市不满 20 天就是 NaN）。
    turn20 = 过去 20 个交易日里有成交的日子 turn 的平均值（单位 %）。
             停牌日 turn = 0，算进去会把长期停牌股的换手率压低，所以只平均有成交的日子。
    两个因子都要求窗口内有成交的日子 >= FACTOR_MIN_OBS，否则记为缺失。

    lead > 0 只用于对照实验：把宽表整体往前挪 lead 天，等于 t 的因子用到 t+lead 的数据（未来函数）。
    """
    adj = to_wide(d, d["adj_close"])
    trd = to_wide(d, d["tradable"].astype("float64")).fillna(0.0)
    turn = to_wide(d, d["turn"].where(d["tradable"]))

    wr, wt = config.REVERSAL_WINDOW, config.TURNOVER_WINDOW
    n_rev = trd.rolling(wr, min_periods=1).sum()
    n_turn = trd.rolling(wt, min_periods=1).sum()
    rev = -(adj / adj.shift(wr) - 1)
    turn20 = turn.rolling(wt, min_periods=1).mean()
    rev = rev.where(n_rev >= config.FACTOR_MIN_OBS)
    turn20 = turn20.where(n_turn >= config.FACTOR_MIN_OBS)

    out = {"rev20": rev, "turn20": turn20, "n_obs_rev": n_rev, "n_obs_turn": n_turn}
    if lead:
        out = {k: v.shift(-lead) for k, v in out.items()}

    me = pd.DatetimeIndex(pd.to_datetime(month_ends))
    missing = me.difference(adj.index)
    if len(missing):
        raise ValueError(f"这些月末在日线里没有: {list(missing[:5])}")
    long = pd.concat({k: v.loc[me].stack() for k, v in out.items()}, axis=1)
    long.index.names = ["date", "code"]
    long = long.dropna(subset=FACTOR_NAMES, how="all").reset_index()
    long["code"] = long["code"].astype("str")
    return long
