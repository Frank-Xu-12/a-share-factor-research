"""第二阶段因子：在第一阶段 rev20、turn20 的基础上，再加 abturn、vol20、illiq、ep、bp 和 size。

输入：data/clean/daily.parquet（clean.py 产出）。
输出：每个月末、每只股票一行的长表：date、code、7 个选股因子、size，以及各窗口的有效观测数。

| 因子   | 定义                                                                 | 方向 |
| turn20 | 过去 20 个交易日有成交日 turn 的均值（第一阶段）                         | -1   |
| rev20  | -(adj_close[t] / adj_close[t-20] - 1)（第一阶段）                       | +1   |
| abturn | turn20 / 过去 250 个交易日有成交日 turn 的均值                           | -1   |
| vol20  | 过去 20 个交易日有成交日的日收益标准差                                    | -1   |
| illiq  | 过去 20 个交易日 |日收益| / 成交额（亿元）的均值                        | +1   |
| ep     | 1 / peTTM（t 当天；负市盈率保留为负 EP；0 已在 clean.py 设为缺失）        | +1   |
| bp     | 1 / pbMRQ（同上）                                                      | +1   |
| size   | ln(close[t] × 过去 20 天 volume/(turn/100) 的中位数) = ln(流通市值)      | 中性化变量 |

和第一阶段一样，先摊成"交易日 × 股票"的宽表，在宽表上按行滚动，再取月末那几行。
停牌日也占窗口里的一个位置，但不算有效观测（turn、收益、成交额都只取有成交的日子）。

防未来函数：所有窗口都以月末 t 为最后一天（含 t）。信号在 t 收盘后算出、t+1 才成交，
用 t 的收盘价和 t 当天的 peTTM、pbMRQ 没有问题。lead 参数只给"未来函数对照实验"用。
peTTM / pbMRQ 是 BaoStock 每天给出的值，它们是否严格按财报公告日更新，run_stage2.py
会抽样对比 profit 数据的公告日（pubDate）来检查。

流通市值为什么不用季报股本：季报股本两期之间不更新，清洗时发现 6.4% 的入池行
日线反推的流通股本与季报偏离超过 20%。turn = volume / 流通股本，所以 volume / turn
就是交易所当天口径的流通股本，而且只用 t 及以前的数据；取 20 天中位数是为了去掉
turn 只保留 4 位小数带来的舍入噪声（成交极少的日子误差很大）。
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
import factors  # noqa: E402

DAILY_COLS = ["date", "code", "adj_close", "ret", "turn", "tradable", "amount", "close",
              "peTTM", "pbMRQ", "float_shares_est"]
NEW_FACTORS = ["abturn", "vol20", "illiq", "ep", "bp"]
ALL_FACTORS = factors.FACTOR_NAMES + NEW_FACTORS      # 7 个选股因子
OUT_COLS = ALL_FACTORS + ["size"]


def load_daily(clean_dir: Path) -> pd.DataFrame:
    d = pd.read_parquet(clean_dir / "daily.parquet", columns=DAILY_COLS)
    d["date"] = pd.to_datetime(d["date"])
    d["code"] = d["code"].astype("str")
    d["tradable"] = d["tradable"].astype(bool)
    return d


def compute_new_factors(d: pd.DataFrame, month_ends, lead: int = 0) -> pd.DataFrame:
    """abturn、vol20、illiq、ep、bp、size，返回长表（date、code、因子、观测数）。"""
    W, MIN = config.TURNOVER_WINDOW, config.FACTOR_MIN_OBS
    trd = factors.to_wide(d, d["tradable"].astype("float64")).fillna(0.0)
    tradable = trd > 0
    out = {}

    # abturn：短窗口就是第一阶段的 turn20，长窗口 250 天
    turn = factors.to_wide(d, d["turn"].where(d["tradable"]))
    n_short = trd.rolling(W, min_periods=1).sum()
    n_long = trd.rolling(config.ABTURN_LONG_WINDOW, min_periods=1).sum()
    turn20 = turn.rolling(W, min_periods=1).mean().where(n_short >= MIN)
    turn_long = turn.rolling(config.ABTURN_LONG_WINDOW, min_periods=1).mean()
    turn_long = turn_long.where((n_long >= config.ABTURN_LONG_MIN_OBS) & (turn_long > 0))
    out["abturn"] = turn20 / turn_long
    out["n_obs_long"] = n_long
    del turn, turn20, turn_long

    # vol20：只用有成交日的收益（停牌日收益记 0，放进去会压低波动率）
    ret = factors.to_wide(d, d["ret"]).where(tradable)
    n_vol = trd.rolling(config.VOL_WINDOW, min_periods=1).sum()
    out["vol20"] = ret.rolling(config.VOL_WINDOW, min_periods=2).std(ddof=1).where(n_vol >= MIN)

    # illiq：|r| / 成交额（亿元）。成交额缺失（C31 沿用前一日的 68 行已设缺失）的日子不算
    amt = factors.to_wide(d, d["amount"])
    x = (ret.abs() / (amt / 1e8)).where(tradable & (amt > 0))
    n_illiq = x.notna().astype("float64").rolling(config.ILLIQ_WINDOW, min_periods=1).sum()
    out["illiq"] = x.rolling(config.ILLIQ_WINDOW, min_periods=1).mean().where(n_illiq >= MIN)
    out["n_obs_illiq"] = n_illiq
    del ret, amt, x

    # ep、bp：t 当天的估值。负值保留（亏损股 EP 为负，排在最后，符合"越便宜越好"的含义）
    pe = factors.to_wide(d, d["peTTM"])
    pb = factors.to_wide(d, d["pbMRQ"])
    out["ep"] = 1.0 / pe.where(pe != 0)
    out["bp"] = 1.0 / pb.where(pb != 0)
    del pe, pb

    # size：ln(收盘价 × 流通股本)；流通股本取过去 20 天日线反推值的中位数
    fs = factors.to_wide(d, d["float_shares_est"])
    n_fs = fs.notna().astype("float64").rolling(config.SIZE_WINDOW, min_periods=1).sum()
    fs_med = fs.rolling(config.SIZE_WINDOW, min_periods=1).median().where(n_fs >= MIN)
    close = factors.to_wide(d, d["close"])
    out["size"] = np.log(close * fs_med)
    del fs, fs_med, close

    if lead:
        out = {k: v.shift(-lead) for k, v in out.items()}

    me = pd.DatetimeIndex(pd.to_datetime(month_ends))
    missing = me.difference(trd.index)
    if len(missing):
        raise ValueError(f"这些月末在日线里没有: {list(missing[:5])}")
    long = pd.concat({k: v.loc[me].stack() for k, v in out.items()}, axis=1)
    long.index.names = ["date", "code"]
    long = long.dropna(subset=NEW_FACTORS + ["size"], how="all").reset_index()
    long["code"] = long["code"].astype("str")
    return long


def compute_all(d: pd.DataFrame, month_ends, lead: int = 0) -> pd.DataFrame:
    """第一阶段两个因子 + 新因子，按 (date, code) 外连接。"""
    f1 = factors.compute_factors(d, month_ends, lead=lead)
    f2 = compute_new_factors(d, month_ends, lead=lead)
    f = f1.merge(f2, on=["date", "code"], how="outer", validate="one_to_one")
    return f.sort_values(["date", "code"], ignore_index=True)
