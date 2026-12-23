"""下载并整理公开因子数据。已存在的文件跳过。用法：python us/us_data.py"""
import io
import sys
import zipfile
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config_us as C  # noqa: E402


def download() -> None:
    C.RAW.mkdir(parents=True, exist_ok=True)
    jobs = {name: C.HF_BASE + quote(path) for name, path in C.FILES.items()}
    jobs["ff.zip"] = C.FF_URL
    for name, url in jobs.items():
        dst = C.RAW / name
        if dst.exists():
            continue
        tmp = dst.with_suffix(dst.suffix + ".part")
        with requests.get(url, stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
        tmp.rename(dst)                          # 下完才改名，中断不会留下半个文件
        print(name, f"{dst.stat().st_size / 1e6:.1f} MB")


def load_doc() -> pd.DataFrame:
    d = pd.read_csv(C.RAW / "SignalDoc.csv").set_index("Acronym")
    d = d[d["Cat.Signal"].eq("Predictor") & d["Cat.Form"].eq("continuous")]
    return d[["Year", "Cat.Economic", "Sign", "SampleEndYear", "LongDescription"]]


def load_returns(doc: pd.DataFrame) -> pd.DataFrame:
    p = pd.read_parquet(C.RAW / "quintiles_vw.parquet")
    p = p[p["port"].eq("LS") & p["signalname"].isin(doc.index)]
    p = p.assign(month=pd.to_datetime(p["date"]).dt.to_period("M"))
    wide = p.pivot(index="month", columns="signalname", values="ret") / 100   # 原始单位是 %
    return wide.reindex(pd.period_range(wide.index.min(), wide.index.max(), freq="M"))


def signal_turnover(sig: pd.DataFrame, name: str) -> pd.Series:
    """五分组最高、最低两组每月换掉的股票比例（等权）。

    sig: permno, yyyymm, 因子值。yyyymm 月末的分组在下个月持有，所以换手记到下个月。
    """
    s = sig[["permno", "yyyymm", name]].dropna()
    q = np.ceil(s.groupby("yyyymm")[name].rank(pct=True, method="average") * 5)
    s = s.assign(q=q, m=(s["yyyymm"] // 100) * 12 + s["yyyymm"] % 100 - 1)
    legs = []
    for g in (1, 5):
        leg = s.loc[s["q"].eq(g), ["permno", "m"]]
        size = leg.groupby("m").size()
        prev = leg.assign(m=leg["m"] + 1)
        kept = leg.merge(prev, on=["permno", "m"]).groupby("m").size()
        t = 1 - kept.reindex(size.index, fill_value=0) / size
        legs.append(t[(size.index - 1).isin(size.index)])   # 上月也有这个组才算得出换手
    t = pd.concat(legs, axis=1).mean(axis=1)
    idx = pd.PeriodIndex([pd.Period(year=int(m + 1) // 12, month=int(m + 1) % 12 + 1, freq="M")
                          for m in t.index], freq="M")
    return pd.Series(t.to_numpy(), index=idx, name=name)


def load_turnover(names) -> pd.DataFrame:
    cache = C.RAW / "turnover.parquet"
    if cache.exists():
        t = pd.read_parquet(cache)
        t.index = pd.PeriodIndex(t.index, freq="M")
        return t
    f = pq.ParquetFile(C.RAW / "Predictors.parquet")
    have = set(f.schema_arrow.names)
    out = {}
    for n in names:                              # 一次只读一列，内存够用
        if n in have:
            out[n] = signal_turnover(f.read(columns=["permno", "yyyymm", n]).to_pandas(), n)
    t = pd.DataFrame(out)
    t.set_axis(t.index.astype(str)).to_parquet(cache)
    return t


def load_market() -> pd.DataFrame:
    z = zipfile.ZipFile(C.RAW / "ff.zip")
    text = z.read(z.namelist()[0]).decode("latin-1")
    rows = [ln.split(",") for ln in io.StringIO(text)
            if ln[:6].isdigit() and ln[6:7] == ","]
    d = pd.DataFrame(rows).iloc[:, :5].set_axis(["m", "mkt", "smb", "hml", "rf"], axis=1)
    d.index = pd.PeriodIndex(pd.to_datetime(d.pop("m"), format="%Y%m"), freq="M")
    return d.astype(float) / 100


if __name__ == "__main__":
    download()
