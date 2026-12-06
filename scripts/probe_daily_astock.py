"""临时探测脚本：测试 bs.query_daily_history_k_AStock(date) 能否替代逐只股票下载。

运行：python scripts/probe_daily_astock.py
确认结论后这个文件会删掉。
"""

import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import download  # noqa: E402  导入它是为了用上 socket 超时和 send_msg 修补
import baostock as bs  # noqa: E402

bs.login()
try:
    # 1. 一次请求拿某天全市场：看历史能回溯多早、多快、是哪种复权
    #    从近到远测，每个日期单独捕获错误，一个失败不影响其他
    for day in ["2026-02-04", "2025-12-31", "2021-06-30", "2017-03-31", "2015-12-01"]:
        t0 = time.time()
        try:
            df = download.result_to_df(bs.query_daily_history_k_AStock(date=day))
        except Exception as e:
            print(f"{day}: 失败（{time.time() - t0:.0f} 秒）{e}")
            bs.logout()
            bs.login()  # 失败后连接可能已坏，换一条新连接
            continue
        adj = df["adjustflag"].unique().tolist() if "adjustflag" in df else None
        print(f"{day}: {len(df)} 行, 用时 {time.time() - t0:.1f} 秒, adjustflag={adj}")
        if day == "2021-06-30":
            print(df[df["code"] == "sh.600000"].T)

    # 2. 验证：不复权的 close/preclose 连乘，是否等于后复权价格的涨幅
    #    sh.600000 浦发银行每年分红，2024 全年至少有一次除息
    q = dict(start_date="2024-01-01", end_date="2024-12-31", frequency="d")
    raw = download.result_to_df(bs.query_history_k_data_plus(
        "sh.600000", "date,close,preclose", adjustflag="3", **q))
    hfq = download.result_to_df(bs.query_history_k_data_plus(
        "sh.600000", "date,close", adjustflag="1", **q))
    raw[["close", "preclose"]] = raw[["close", "preclose"]].astype(float)
    hfq["close"] = hfq["close"].astype(float)
    r_raw = (raw["close"] / raw["preclose"]).iloc[1:].prod() - 1
    r_hfq = hfq["close"].iloc[-1] / hfq["close"].iloc[0] - 1
    print(f"\n2024 年 sh.600000 收益：不复权 close/preclose 连乘 = {r_raw:.6f}，后复权 = {r_hfq:.6f}")
finally:
    bs.logout()
