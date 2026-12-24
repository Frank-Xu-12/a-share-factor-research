"""判断口径的公共模块：涨跌停价、是否有成交、一字板等，quality.py 和 clean.py 共用。

为什么单独放一个文件：同一个概念（比如"当天能不能交易"）如果在两个脚本里各写一遍，
迟早会写得不一样，质量报告里的数字就对不上清洗后的数字。放在这里只有一份。

这里的函数都只用"当天"能看到的字段（价格、成交量、isST、日期、代码前缀），
不用 outDate 之类的事后信息，可以直接用在股票池规则里。
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

CDR_PREFIX = "sh.689"    # 科创板 CDR（存托凭证）代码段，被 "sh.68" 前缀误收进 A 股


def board_of(code: pd.Series) -> pd.Series:
    """按代码前缀分板块：star 科创板、chinext 创业板、main 主板。"""
    code = code.astype("str")
    out = pd.Series("main", index=code.index, dtype="str")
    out[code.str.startswith("sh.68")] = "star"
    out[code.str.startswith("sz.30")] = "chinext"
    return out


def price_limit(d: pd.DataFrame) -> pd.Series:
    """每行当天适用的涨跌幅限制比例（按当天的板块规则和 isST，都是当时可知的信息）。

    - 科创板：20%（ST 也是 20%）
    - 创业板：2020-08-24 起 20%（ST 也是 20%），之前 10%（ST 5%）
    - 主板：10%；ST 在 2026-07-06 之前 5%，之后也是 10%
    上市初期、退市整理期首日、恢复上市首日等不设涨跌幅的特殊日子这里不区分，
    这些日子的"涨跌停价"没有意义，用到时要另外排除。
    """
    board = board_of(d["code"])
    st = d["isST"] == 1
    reform = d["date"] >= pd.Timestamp(config.CHINEXT_REFORM_DATE)
    st_reform = d["date"] >= pd.Timestamp(config.MAIN_ST_REFORM_DATE)
    lim = np.where(st & ~(st_reform & (board == "main")),
                   config.PRICE_LIMIT["st"], config.PRICE_LIMIT["main"])
    lim = np.where(board == "star", config.PRICE_LIMIT["star"], lim)
    lim = np.where((board == "chinext") & reform, config.PRICE_LIMIT["chinext_new"], lim)
    return pd.Series(lim, index=d.index)


def round_cent(x: pd.Series) -> pd.Series:
    """四舍五入到分（交易所算涨跌停价的方式）。加 1e-9 防止 2.675 这类浮点误差舍错。"""
    return np.floor(x * 100 + 0.5 + 1e-9) / 100


def limit_prices(d: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """当天的涨停价、跌停价 = 前收盘 × (1 ± 限制比例)，四舍五入到分。"""
    lim = price_limit(d)
    return round_cent(d["preclose"] * (1 + lim)), round_cent(d["preclose"] * (1 - lim))


def tradable(d: pd.DataFrame) -> pd.Series:
    """当天确实有成交：volume > 0 且 amount > 0。

    不看 tradestatus，因为实测它两头都有例外：
    - tradestatus = 0 却有成交（C11 的 8 行，多是退市前标错，价格也确实变了，见 C13），
      如果按停牌处理，这几天的真实涨跌就丢了；
    - tradestatus = 1 却没有成交量（C12，sh.600656 2016-05-12），当天其实买不进卖不出。
    C11 里还有 2 行 volume > 0 但 amount = 0、开高低收都等于前收，同样不算成交。
    注意：要用原始 amount 判断。clean.py 会把 C31 那 68 行错误的 amount 设为缺失，
    但那些行确实有成交，所以 clean.py 在改 amount 之前先算好这一列。
    """
    return (d["volume"] > 0) & (d["amount"] > 0)


def one_word(d: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """一字涨停 / 一字跌停：有成交，开高低收四价相同，且等于涨（跌）停价（容差 0.01 元）。

    一字涨停整天没有卖单，买不进；一字跌停整天没有买单，卖不出。
    """
    flat = (tradable(d) & (d["preclose"] > 0)
            & (d["open"] == d["high"]) & (d["high"] == d["low"]) & (d["low"] == d["close"]))
    up, dn = limit_prices(d)
    tol = config.LIMIT_PRICE_TOL
    return (flat & ((d["close"] - up).abs() <= tol),
            flat & ((d["close"] - dn).abs() <= tol))


def to_date(s: pd.Series) -> pd.Series:
    """BaoStock 的日期字符串转成日期；空字符串（如未退市股票的 outDate）变成 NaT。"""
    s = s.astype("str")
    return pd.to_datetime(s.where(s.str.strip() != ""), errors="coerce")
