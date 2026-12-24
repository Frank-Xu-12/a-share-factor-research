"""列出 SEC 历史申报里有、Alpaca 清单里没有的代码，写到 extra.txt。用法：python us/missing_codes.py"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config_us as C  # noqa: E402
import stage2_data as S  # noqa: E402

f = pd.read_parquet(C.RAW / "sec" / "filings.parquet")
f = f[f["form"].isin(S.DOMESTIC) & ~f["sic"].isin(S.SKIP_SIC) & (f["filed"] >= "2016-01-01")]
a = pd.read_parquet(C.RAW / "alpaca" / "assets.parquet")
listed = set(a.loc[a["exchange"].isin(["NYSE", "NASDAQ", "AMEX"]), "symbol"])
codes = sorted(set(f["ticker"].dropna()) - listed)
Path("extra.txt").write_text("\n".join(codes))
print(len(codes), "个代码")
