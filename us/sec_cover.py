"""从 SEC companyfacts.zip 取财报封面上的在外流通股数（dei:EntityCommonStockSharesOutstanding）。

用法：python us/sec_cover.py   →   data/raw/us/sec/cover.parquet（adsh、封面日期、股数）
同一份申报有多个数（少数公司按类别重复披露）时加总不可靠，取最大值。
"""
import json
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config_us as C  # noqa: E402

DIR = C.RAW / "sec"
URL = "https://www.sec.gov/Archives/edgar/daily-index/xbrl/companyfacts.zip"
F = DIR / "companyfacts.zip"


def part(names: list[str]) -> list[tuple]:
    out = []
    with zipfile.ZipFile(F) as z:
        for n in names:
            raw = z.read(n)
            if b"EntityCommonStockSharesOutstanding" not in raw:
                continue
            dei = json.loads(raw)["facts"].get("dei", {})
            for u in dei.get("EntityCommonStockSharesOutstanding", {}).get("units", {}).get("shares", []):
                if u["filed"] >= "2014-10-01" and u["val"] > 0:
                    out.append((u["accn"], u["end"], float(u["val"])))
    return out


def main() -> None:
    if not F.exists():
        with requests.get(URL, stream=True, timeout=300) as r:
            r.raise_for_status()
            with open(F.with_suffix(".part"), "wb") as f:
                for c in r.iter_content(1 << 20):
                    f.write(c)
        F.with_suffix(".part").rename(F)
    ciks = pd.read_parquet(DIR / "filings.parquet", columns=["cik"])["cik"].astype(int).unique()
    with zipfile.ZipFile(F) as z:
        have = set(z.namelist())
    names = [n for n in (f"CIK{c:010d}.json" for c in ciks) if n in have]
    with ProcessPoolExecutor(4) as ex:
        rows = [r for p in ex.map(part, [names[i::40] for i in range(40)]) for r in p]
    d = pd.DataFrame(rows, columns=["adsh", "cover_date", "cover"])
    d = d.sort_values("cover").drop_duplicates("adsh", keep="last")
    d.to_parquet(DIR / "cover.parquet")
    print("公司", len(names), "申报", len(d))


if __name__ == "__main__":
    main()
