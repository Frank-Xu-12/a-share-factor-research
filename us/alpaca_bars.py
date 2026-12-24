"""下载 Alpaca 日线（raw 与 all 两种口径），按代码分批、断点续传。

用法：python us/alpaca_bars.py [代码文件]
    不给代码文件：下载 Alpaca 清单里 NYSE、NASDAQ、AMEX 的全部在市和已退市代码；
    给代码文件（每行一个代码）：补下载其中还没有的代码，用来补 Alpaca 清单漏掉的退市股。
asof="-"：不做改名映射，拿到的是"当天用这个代码交易的那家公司"的行情。
密钥由网络层自动加在请求头里，代码里不出现。
"""
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config_us as C  # noqa: E402

BARS = "https://data.alpaca.markets/v2/stocks/bars"
ASSETS = "https://paper-api.alpaca.markets/v2/assets"
START, END = "2016-01-01", "2026-12-22"
DIR = C.RAW / "alpaca"
BATCH = 40
PER_MIN = 180                                  # 免费账户上限 200 次/分钟，留一点余量

_lock, _next = threading.Lock(), [0.0]


def get(url: str, params: dict) -> dict:
    for attempt in range(8):
        with _lock:                            # 所有线程共用一个节拍器
            wait = max(0.0, _next[0] - time.monotonic())
            _next[0] = max(_next[0], time.monotonic()) + 60 / PER_MIN
        time.sleep(wait)
        try:
            r = requests.get(url, params=params, timeout=90)
        except requests.RequestException:
            time.sleep(2 ** attempt)
            continue
        if r.status_code == 200:
            return r.json()
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(min(60, 5 * 2 ** attempt))
            continue
        raise RuntimeError(f"{r.status_code} {r.text[:200]}")
    raise RuntimeError("重试 8 次仍失败")


def fetch(symbols, adjustment: str) -> pd.DataFrame:
    rows, token = [], None
    while True:
        p = {"symbols": ",".join(symbols), "timeframe": "1Day", "start": START, "end": END,
             "limit": 10000, "adjustment": adjustment, "asof": "-"}
        if token:
            p["page_token"] = token
        j = get(BARS, p)
        for s, bars in (j["bars"] or {}).items():
            rows += [(s, b["t"][:10], b["c"], b["v"]) for b in bars]
        token = j["next_page_token"]
        if not token:
            break
    return pd.DataFrame(rows, columns=["code", "date", "close", "volume"])


def asset_list() -> pd.DataFrame:
    f = DIR / "assets.parquet"
    if not f.exists():
        a = [x for st in ("active", "inactive")
             for x in get(ASSETS, {"status": st, "asset_class": "us_equity"})]
        pd.DataFrame(a)[["symbol", "name", "exchange", "status", "shortable",
                         "easy_to_borrow"]].to_parquet(f)
    return pd.read_parquet(f)


def main() -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    done_f = DIR / "done.json"
    done = set(json.loads(done_f.read_text())) if done_f.exists() else set()
    if len(sys.argv) > 1:
        want = Path(sys.argv[1]).read_text().split()
    else:
        a = asset_list()
        want = a.loc[a["exchange"].isin(["NYSE", "NASDAQ", "AMEX"]), "symbol"].tolist() + ["SPY"]
    want = sorted({s for s in want if s.replace(".", "").isalpha()} - done)
    batches = [want[i:i + BATCH] for i in range(0, len(want), BATCH)]
    base = max((int(f.stem[5:]) for f in DIR.glob("bars_*.parquet")), default=-1) + 1
    print(f"待下载 {len(want)} 个代码，{len(batches)} 批", flush=True)

    def job(k):
        syms = batches[k]
        raw = fetch(syms, "raw")
        adj = fetch(syms, "all")[["code", "date", "close"]].rename(columns={"close": "adj"})
        d = raw.merge(adj, on=["code", "date"], how="left", validate="one_to_one")
        f = DIR / f"bars_{base + k:05d}.parquet"
        d.to_parquet(f.with_suffix(".part"))
        f.with_suffix(".part").rename(f)
        with _lock:
            done.update(syms)
            done_f.write_text(json.dumps(sorted(done)))
        return len(d), d["code"].nunique()

    t0, n, m = time.time(), 0, 0
    with ThreadPoolExecutor(6) as ex:
        for i, (a, b) in enumerate(ex.map(job, range(len(batches))), 1):
            n, m = n + a, m + b
            if i % 20 == 0 or i == len(batches):
                print(f"{i}/{len(batches)} 批，{m} 个代码有行情，{n / 1e6:.1f} 百万行，"
                      f"{(time.time() - t0) / 60:.1f} 分钟", flush=True)


if __name__ == "__main__":
    main()
