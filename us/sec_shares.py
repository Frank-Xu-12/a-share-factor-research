"""从美国证监会（SEC）财务报表数据集整理每家公司的总股本，以及"代码 → 公司"的历史对应表。

用法：python us/sec_shares.py
输出（data/raw/us/sec/）：
    filings.parquet  每份 10-K/10-Q 等一行：cik、名称、行业、申报日、报告期、总股本、口径、实例文件前缀
    tickers.parquet  当前代码与 cik 的对应（SEC 官方清单，只有在市公司）
为什么用实例文件名：公司提交的数据文件多以当时的股票代码开头（如 twtr-20171231.xml），
因此能还原已退市公司的代码。SEC 要求自动访问留联系方式，请求头由运行者自己在网络层配置，代码里不出现。
"""
import io
import re
import sys
import time
import zipfile
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config_us as C  # noqa: E402

DIR = C.RAW / "sec"
ZIP = "https://www.sec.gov/files/dera/data/financial-statement-data-sets/{q}.zip"
TICKERS = "https://www.sec.gov/files/company_tickers_exchange.json"
QUARTERS = [f"{y}q{k}" for y in range(2015, 2027) for k in range(1, 5)][:47]   # 2015q1–2026q3
FORMS = ("10-K", "10-Q", "10-KT", "10-QT", "20-F", "40-F", "10-K/A", "10-Q/A", "20-F/A")
# 按优先级：封面上的在外流通股数 > 资产负债表上的 > 加权平均基本股数
TAGS = ("EntityCommonStockSharesOutstanding", "CommonStockSharesOutstanding",
        "WeightedAverageNumberOfSharesOutstandingBasic")


def pick_shares(num: pd.DataFrame) -> pd.DataFrame:
    """每份申报选一个总股本：按 TAGS 优先级，取最近日期；分股份类别披露的把各类加总。"""
    d = num[num["tag"].isin(TAGS) & num["value"].gt(0)].copy()
    if "coreg" in d:
        d = d[d["coreg"].isna()]
    d["pri"] = d["tag"].map({t: i for i, t in enumerate(TAGS)})
    seg = d["segments"].fillna("") if "segments" in d else pd.Series("", index=d.index)
    d = d[seg.eq("") | seg.str.fullmatch(r"ClassOfStock=[^;]*;?")].assign(seg=seg)
    d = d[d["pri"].eq(d.groupby("adsh")["pri"].transform("min"))]
    d = d[d["ddate"].eq(d.groupby("adsh")["ddate"].transform("max"))]
    d = d[d["qtrs"].eq(d.groupby("adsh")["qtrs"].transform("min"))]
    has_total = d["seg"].eq("").groupby(d["adsh"]).transform("any")
    d = d[d["seg"].eq("") | ~has_total]              # 有合计就用合计，没有才加总各类别
    d = d.drop_duplicates(["adsh", "seg"])
    return d.groupby("adsh").agg(shares=("value", "sum"), tag=("tag", "first"),
                                 ddate=("ddate", "first")).reset_index()


def prefix(instance) -> str | None:
    """twtr-20171231.xml → TWTR；d718486d10k_htm.xml 这类代理商文件名 → None。"""
    m = re.match(r"([a-z]{1,5})-\d{8}", str(instance).lower())
    return m.group(1).upper() if m else None


def one_quarter(q: str) -> pd.DataFrame:
    f = DIR / f"q_{q}.parquet"
    if f.exists():
        return pd.read_parquet(f)
    r = requests.get(ZIP.format(q=q), timeout=300)
    r.raise_for_status()
    z = zipfile.ZipFile(io.BytesIO(r.content))
    sub = pd.read_csv(z.open("sub.txt"), sep="\t", dtype=str, usecols=lambda c: c in (
        "adsh", "cik", "name", "sic", "form", "period", "filed", "instance"))
    parts = []
    for c in pd.read_csv(z.open("num.txt"), sep="\t", chunksize=1_000_000, quoting=3,
                         dtype=str,
                         usecols=lambda c: c in ("adsh", "tag", "ddate", "qtrs", "segments",
                                                 "coreg", "value"),
                         encoding_errors="replace"):
        c = c[c["tag"].isin(TAGS)].copy()
        for k in ("ddate", "qtrs", "value"):
            c[k] = pd.to_numeric(c[k], errors="coerce")
        parts.append(c.dropna(subset=["ddate", "qtrs", "value"]))
    out = sub[sub["form"].isin(FORMS)].merge(pick_shares(pd.concat(parts)), on="adsh", how="left")
    out["ticker"] = out.pop("instance").map(prefix)
    out.to_parquet(f)
    return out


def main() -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    j = requests.get(TICKERS, timeout=60)
    j.raise_for_status()
    j = j.json()
    pd.DataFrame(j["data"], columns=j["fields"]).to_parquet(DIR / "tickers.parquet")
    parts = []
    for q in QUARTERS:
        d = one_quarter(q)
        parts.append(d)
        print(q, len(d), f"有总股本 {d['shares'].notna().mean():.0%}",
              f"有代码 {d['ticker'].notna().mean():.0%}", flush=True)
        time.sleep(0.5)
    a = pd.concat(parts, ignore_index=True)
    a["filed"] = pd.to_datetime(a["filed"], format="%Y%m%d")
    a.to_parquet(DIR / "filings.parquet")
    print("公司", a["cik"].nunique(), "历史代码", a["ticker"].nunique())


if __name__ == "__main__":
    main()
