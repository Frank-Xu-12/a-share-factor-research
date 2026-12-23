"""第三轮的 5 个财务因子：dep、sue、roe、droe、dgpm。定义事先登记在 docs/stage3_preregistration.md。

输入：data/raw/profit/<代码>.parquet（download_shares.py，BaoStock 季报），
      每个信号日的总市值 mktcap（pool.parquet）和 pbMRQ（daily.parquet）。

| 因子 | 定义 |
| dep  | 单季净利润的同比变化额 ÷ 信号日总市值                                  |
| sue  | 单季净利润的同比变化额 ÷ 它最近 8 个季度（含当季，至少 4 个）的标准差      |
| roe  | 最近四个季度净利润之和 ÷ 账面净资产（总市值 ÷ pbMRQ）                    |
| droe | roeAvg − 上年同期 roeAvg                                            |
| dgpm | gpMargin − 上年同期 gpMargin                                        |

季报里的净利润是年初至今的累计值，所以：
    单季 = 本期累计 − 上一季累计（一季报直接用累计值）
    最近四季 = 本期累计 + 上年全年 − 上年同期累计

防未来函数：
- 只用公告日 <= 信号日的报告。信号在收盘后计算、次日成交，当天公告的可以用。
- 一个因子要用到好几期报告，只要其中一期还没公布就不能算。做法是把"可用日"定为
  该期及之前所有各期公告日的最大值，这样也顺带处理了旧报告晚于新报告公布的情况。
- 局限：BaoStock 每期只给一个数，如果公司事后更正过报表，拿到的可能是更正后的值。
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

NEW_FACTORS = list(config.STAGE3_NEW_DIRECTION)
REPORT_COLS = ["code", "pubDate", "statDate", "roeAvg", "gpMargin", "netProfit"]


def load_reports(raw_dir: Path) -> pd.DataFrame:
    """全部季报：code、pub、stat、q（季度序号 = 年×4+季−1）、roeAvg、gpMargin、netProfit。"""
    files = sorted((raw_dir / "profit").glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"没有找到 {raw_dir / 'profit'}，先运行 src/download_shares.py")
    r = pd.concat([pd.read_parquet(f, columns=REPORT_COLS) for f in files], ignore_index=True)
    r["code"] = r["code"].astype("str")
    r["pub"] = pd.to_datetime(r["pubDate"], errors="coerce")
    r["stat"] = pd.to_datetime(r["statDate"], errors="coerce")
    for c in ("roeAvg", "gpMargin", "netProfit"):
        r[c] = pd.to_numeric(r[c], errors="coerce")
    r = r.dropna(subset=["pub", "stat"])
    r["q"] = r["stat"].dt.year * 4 + r["stat"].dt.quarter - 1
    # 同一期出现两次时用先公布的那次：后一次是更正，当时还不知道
    r = r.sort_values(["code", "q", "pub"]).drop_duplicates(["code", "q"], keep="first")
    return r[["code", "pub", "stat", "q", "roeAvg", "gpMargin", "netProfit"]].reset_index(drop=True)


def report_items(r: pd.DataFrame) -> pd.DataFrame:
    """每只股票每期报告一行：可用日 avail、报告期 stat，以及不依赖信号日的各项。"""
    qs = range(int(r["q"].min()), int(r["q"].max()) + 1)

    def wide(col):
        return r.pivot(index="q", columns="code", values=col).reindex(qs)

    ytd = wide("netProfit")
    first_q = pd.Series([q % 4 == 0 for q in qs], index=ytd.index)     # 一季报
    single = ytd.where(first_q, ytd - ytd.shift(1))
    dq = single - single.shift(4)
    sd = dq.rolling(config.SUE_WINDOW, min_periods=config.SUE_MIN_OBS).std(ddof=1)
    last_fy = pd.DataFrame({q: ytd.loc[q - q % 4 - 1] if q - q % 4 - 1 in ytd.index
                            else pd.Series(np.nan, index=ytd.columns) for q in qs}).T
    last_fy.index = ytd.index
    # 年报本身就是四个季度之和
    is_fy = pd.Series([q % 4 == 3 for q in qs], index=ytd.index)
    ttm = ytd.where(is_fy, ytd + last_fy - ytd.shift(4))
    roe, gpm = wide("roeAvg"), wide("gpMargin")
    pub = wide("pub")
    ns = pub.apply(lambda s: s.astype("datetime64[ns]").astype("int64").where(s.notna()))
    avail = ns.cummax().where(pub.notna())
    out = pd.concat({
        "avail": avail, "dq": dq, "sue": (dq / sd.where(sd > 0)), "ttm": ttm,
        "droe": roe - roe.shift(4), "dgpm": gpm - gpm.shift(4)}, axis=1)
    out = out.stack(level=1, future_stack=True).reset_index()
    out = out.rename(columns={out.columns[0]: "q", out.columns[1]: "code"})
    out = out[out["avail"].notna()].copy()
    out["avail"] = pd.to_datetime(out["avail"].astype("int64"))
    out["stat"] = (pd.PeriodIndex.from_ordinals(out["q"] - 1970 * 4, freq="Q")
                   .to_timestamp(how="end").normalize())
    out["code"] = out["code"].astype("str")
    return out.reset_index(drop=True)


def compute_financial_factors(reports: pd.DataFrame, keys: pd.DataFrame) -> pd.DataFrame:
    """keys：date、code、mktcap、pbMRQ（每个月末 × 股票一行）。返回 date、code、5 个因子、stat。"""
    items = report_items(reports)
    # 同一天可用的几期，取报告期最新的
    items = (items.sort_values(["code", "avail", "q"])
             .drop_duplicates(["code", "avail"], keep="last").sort_values("avail"))
    k = keys[["date", "code", "mktcap", "pbMRQ"]].copy()
    k["date"] = pd.to_datetime(k["date"]).astype("datetime64[ns]")
    items["avail"] = items["avail"].astype("datetime64[ns]")
    k["code"] = k["code"].astype("str")
    m = pd.merge_asof(k.sort_values("date"), items, left_on="date", right_on="avail", by="code",
                      direction="backward", allow_exact_matches=True)
    fresh = (m["date"] - m["stat"]).dt.days <= config.REPORT_MAX_AGE_DAYS
    cap = m["mktcap"].where(m["mktcap"] > 0)
    book = cap / m["pbMRQ"].where(m["pbMRQ"] > 0)
    m["dep"] = m["dq"] / cap
    m["roe"] = m["ttm"] / book
    m[NEW_FACTORS] = m[NEW_FACTORS].where(fresh)
    return m[["date", "code"] + NEW_FACTORS + ["stat"]].sort_values(["date", "code"], ignore_index=True)
