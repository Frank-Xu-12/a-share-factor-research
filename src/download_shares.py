"""下载每只股票的季度股本与利润数据（BaoStock query_profit_data），用于计算总市值和 EP。

为什么要单独下：日线里没有总股本，算不出总市值；市值中性化、规模因子、LSY 都离不开它。
流通股本可以从日线 volume / turn × 100 反推，不用下载，但总股本必须另外拿。

query_profit_data(code, year, quarter) 一次只返回一只股票一个季度，一行，字段：
    code, pubDate（公告日）, statDate（报告期末）, roeAvg, npMargin, gpMargin,
    netProfit, epsTTM, MBRevenue, totalShare（总股本）, liqaShare（流通 A 股）

防未来函数：使用时一律按 pubDate 对齐（公告日之后才知道），不能按 statDate。
已知局限：股本只在季报里更新，两次季报之间的送转、增发、回购不会立刻反映出来。
送转可以在清洗时用除权日的 preclose / 前收盘 比值校正；增发和回购只能接受这个滞后。

运行（在仓库根目录）：
    python src/download_shares.py
产出：
    data/raw/profit/<代码>.parquet   每只股票一个文件，所有季度合在一起（可能 0 行）
断点续传：文件存在就跳过。某只股票有任何一个季度失败就不保存，下次运行会整只重下。
每次请求约 0.3 秒，全部约 5,400 只 × 最多 41 个季度，单线程需要十几个小时。
"""

import sys
import time
from pathlib import Path

import baostock as bs
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
import download  # noqa: E402  复用 socket 超时、send_msg 修补、重试和断点保存逻辑

PROFIT_DIR = config.RAW_DIR / "profit"
# 第一个季度：2015 年三季报（2015 年 10 月底公布），保证 2015-12-01 下载起点就有股本可用
FIRST_QUARTER = (2015, 3)
# 最后一个季度：2025 年三季报。2025 年报要到 2026 年才公布，在样本结束之后，用不上
LAST_QUARTER = (2025, 3)
PROFIT_FIELDS = ["code", "pubDate", "statDate", "roeAvg", "npMargin", "gpMargin", "netProfit",
                 "epsTTM", "MBRevenue", "totalShare", "liqaShare"]


def quarters_between(start: tuple[int, int], end: tuple[int, int]) -> list[tuple[int, int]]:
    out, (y, q) = [], start
    while (y, q) <= end:
        out.append((y, q))
        y, q = (y, q + 1) if q < 4 else (y + 1, 1)
    return out


def quarter_of(date_str: str) -> tuple[int, int]:
    ts = pd.Timestamp(date_str)
    return ts.year, (ts.month - 1) // 3 + 1


def stock_list() -> pd.DataFrame:
    """需要下载的股票：沪深 A 股，且存续期与下载区间有交集（含样本内退市的股票，避免幸存者偏差）。"""
    sb = pd.read_parquet(config.RAW_DIR / "stock_basic.parquet")
    out = sb["outDate"].fillna("").astype("str")
    keep = (sb["type"].astype("str") == "1") \
        & sb["code"].str.startswith(config.A_SHARE_PREFIXES) \
        & (sb["ipoDate"] <= config.END_DATE) \
        & ((out == "") | (out >= config.DOWNLOAD_START_DATE))
    return sb.loc[keep, ["code", "ipoDate", "outDate"]].sort_values("code", ignore_index=True)


def quarters_for(ipo: str, out: str) -> list[tuple[int, int]]:
    """只查上市期间的季度：上市前没有季报，退市后也没有。上市当季的报告可能在上市后才公布，所以包含。"""
    start = max(FIRST_QUARTER, quarter_of(ipo))
    end = LAST_QUARTER if not out else min(LAST_QUARTER, quarter_of(out))
    return quarters_between(start, end)


def download_one(code: str, quarters: list[tuple[int, int]]) -> pd.DataFrame:
    parts = []
    for y, q in quarters:
        df = download.query_with_retry(bs.query_profit_data, code=code, year=y, quarter=q)
        if not df.empty:
            parts.append(df)
    if not parts:
        return pd.DataFrame(columns=PROFIT_FIELDS)
    df = pd.concat(parts, ignore_index=True)
    if list(df.columns) != PROFIT_FIELDS:
        raise RuntimeError(f"{code} 返回的字段和预期不同：{list(df.columns)}")
    return df


def download_all() -> list[str]:
    stocks = stock_list()
    todo = stocks[~stocks["code"].map(lambda c: (PROFIT_DIR / f"{c}.parquet").exists())]
    print(f"股本：共 {len(stocks)} 只，已完成 {len(stocks) - len(todo)}，还剩 {len(todo)}")
    failed, consecutive_fail, t_start = [], 0, time.time()
    for i, r in enumerate(todo.itertuples(index=False), 1):
        if consecutive_fail >= download.MAX_CONSECUTIVE_FAIL:
            print(f"  连续 {consecutive_fail} 只失败，暂停 {download.OUTAGE_PAUSE_SECONDS // 60} 分钟等网络恢复 ...")
            time.sleep(download.OUTAGE_PAUSE_SECONDS)
            download.relogin()
            consecutive_fail = 0
        qs = quarters_for(r.ipoDate, r.outDate or "")
        try:
            df = download_one(r.code, qs)
        except Exception as e:
            print(f"  放弃 {r.code}：{e}")
            failed.append(r.code)
            consecutive_fail += 1
            continue
        consecutive_fail = 0
        download.save_parquet(df, PROFIT_DIR / f"{r.code}.parquet")
        if i % 20 == 0 or i == len(todo):
            avg = (time.time() - t_start) / i
            print(f"股本 [{i}/{len(todo)}] {r.code}：{len(qs)} 个季度、{len(df)} 行，"
                  f"预计还要 {avg * (len(todo) - i) / 3600:.1f} 小时", flush=True)
    return failed


def main() -> None:
    download.keep_awake()
    lg = bs.login()
    if lg.error_code != "0":
        raise RuntimeError(f"登录失败：{lg.error_msg}")
    try:
        failed = download_all()
        for round_no in range(1, download.RETRY_ROUNDS + 1):
            if not failed:
                break
            print(f"\n{len(failed)} 只失败，{download.OUTAGE_PAUSE_SECONDS // 60} 分钟后第 {round_no} 轮补跑 ...")
            time.sleep(download.OUTAGE_PAUSE_SECONDS)
            download.relogin()
            failed = download_all()
    finally:
        try:
            bs.logout()
        except Exception:
            pass
    if failed:
        print(f"\n共 {len(failed)} 只失败，重新运行本脚本会只补这些：{failed}")
    else:
        print("\n全部下载完成")


if __name__ == "__main__":
    main()
