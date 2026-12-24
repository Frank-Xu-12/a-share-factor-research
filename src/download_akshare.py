"""第二阶段补充数据（BaoStock 没有的）：指数日线 + 股指期货各合约日线。

为什么换数据源：BaoStock 没有期货行情，也没有中证1000 成分股；而且 2026-12-19 起它把
本机 IP 列入了黑名单。成分股改为按市值排名近似（见 src/stage2.py 的 rank_members），这里只补：

1. 指数日线（开高低收）：沪深300 sh000300、中证500 sh000905、中证1000 sh000852。
   主来源东方财富（akshare.index_zh_daily_em），失败再用新浪（index_zh_daily_sina）。
   两个来源都拿到时，核对收盘价是否一致。
2. 中金所 IF / IC / IM 每个合约每天的开高低收、结算价、成交量、持仓量。
   直接下载中金所官网的月度历史数据包 http://www.cffex.com.cn/sj/historysj/YYYYMM/zip/YYYYMM.zip
   （akshare.futures_daily_cffex 用的也是它，但它每查一天就重下一次整月的包）。
   官方数据，含已到期合约，对冲时可以精确知道"那个月实际持有的是哪个合约、价格多少"。

运行（在仓库根目录；需要先 pip install akshare）：
    python src/download_akshare.py
产出（data/raw，不上传 GitHub；断点续传：文件存在就跳过）：
    index/sh.000300.parquet、sh.000905.parquet、sh.000852.parquet
    cffex/YYYYMM.parquet       每月一个文件（IF/IC/IM 全部合约）
    futures.parquet            合并后的长表：date, symbol, variety, open, high, low, close, settle, volume, oi
    akshare_check.txt          核对结果
"""

import io
import sys
import time
import zipfile
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

INDEXES = {"sh.000300": "sh000300", "sh.000905": "sh000905", "sh.000852": "sh000852"}
VARIETIES = ("IF", "IC", "IM")
INDEX_DIR = config.RAW_DIR / "index"
CFFEX_DIR = config.RAW_DIR / "cffex"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"}
# 中金所 csv 的表头（中文），按名字取列，不依赖列的顺序
CFFEX_COLS = {"合约代码": "symbol", "今开盘": "open", "最高价": "high", "最低价": "low",
              "今收盘": "close", "今结算": "settle", "成交量": "volume", "持仓量": "oi"}


def save(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)


def retry(func, *args, tries=3, **kwargs):
    for k in range(1, tries + 1):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            print(f"  第 {k} 次失败：{e}")
            if k == tries:
                raise
            time.sleep(5 * k)


# ---------------------------------------------------------------------------
# 1. 指数日线
# ---------------------------------------------------------------------------
def index_from_em(sym: str) -> pd.DataFrame:
    import akshare as ak
    df = ak.index_zh_daily_em(symbol=sym, start_date=config.DOWNLOAD_START_DATE.replace("-", ""),
                              end_date=config.END_DATE.replace("-", ""))
    return df[["date", "open", "high", "low", "close"]].assign(source="eastmoney")


def index_from_sina(sym: str) -> pd.DataFrame:
    import akshare as ak
    df = ak.index_zh_daily_sina(symbol=sym)
    return df[["date", "open", "high", "low", "close"]].assign(source="sina")


def clip_dates(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    return df[(df["date"] >= config.DOWNLOAD_START_DATE) & (df["date"] <= config.END_DATE)] \
        .sort_values("date", ignore_index=True)


def download_indexes(lines: list[str]) -> None:
    for code, sym in INDEXES.items():
        path = INDEX_DIR / f"{code}.parquet"
        got = {}
        for name, f in (("eastmoney", index_from_em), ("sina", index_from_sina)):
            try:
                got[name] = clip_dates(retry(f, sym))
            except Exception as e:
                lines.append(f"{code} {name} 失败：{e}")
        if not got:
            raise SystemExit(f"{code} 两个来源都失败")
        main = got.get("eastmoney", got.get("sina"))
        if "eastmoney" in got and "sina" in got:
            m = got["eastmoney"].merge(got["sina"], on="date", suffixes=("_em", "_sina"))
            diff = (m["close_em"] / m["close_sina"] - 1).abs()
            lines.append(f"{code}：东财 {len(got['eastmoney'])} 行、新浪 {len(got['sina'])} 行，"
                         f"共同 {len(m)} 天，收盘价最大相对差 {diff.max():.2e}")
        if not path.exists():
            save(main, path)
        lines.append(f"{code} 已保存（来源 {main['source'].iloc[0]}）：{len(main)} 行，"
                     f"{main['date'].min()} 至 {main['date'].max()}")


# ---------------------------------------------------------------------------
# 2. 中金所期货
# ---------------------------------------------------------------------------
def parse_cffex_csv(raw: bytes, date: str, varieties=VARIETIES) -> pd.DataFrame:
    text = raw.decode("gbk", errors="replace")
    df = pd.read_csv(io.StringIO(text))
    df.columns = [str(c).strip() for c in df.columns]
    missing = [c for c in CFFEX_COLS if c not in df.columns]
    if missing:
        raise RuntimeError(f"{date} 的表头里找不到 {missing}，实际表头：{list(df.columns)}")
    df = df[list(CFFEX_COLS)].rename(columns=CFFEX_COLS)
    df["symbol"] = df["symbol"].astype(str).str.strip()
    df["variety"] = df["symbol"].str.extract(r"^([A-Z]+)")[0]
    df = df[df["variety"].isin(varieties) & df["symbol"].str.fullmatch(r"[A-Z]+\d{4}")]
    for c in ("open", "high", "low", "close", "settle", "volume", "oi"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df.insert(0, "date", f"{date[:4]}-{date[4:6]}-{date[6:]}")
    return df


def download_month(ym: str, varieties=VARIETIES) -> pd.DataFrame:
    url = f"http://www.cffex.com.cn/sj/historysj/{ym}/zip/{ym}.zip"
    r = requests.get(url, headers=UA, timeout=60)
    r.raise_for_status()
    parts = []
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        for name in sorted(z.namelist()):
            base = Path(name).name
            if not base.endswith("_1.csv"):
                continue
            parts.append(parse_cffex_csv(z.read(name), base[:8], varieties))
    if not parts:
        raise RuntimeError(f"{ym} 的压缩包里没有日数据文件")
    return pd.concat(parts, ignore_index=True)


def download_futures(lines: list[str]) -> pd.DataFrame:
    months = pd.period_range(config.DOWNLOAD_START_DATE[:7], config.END_DATE[:7], freq="M")
    failed = []
    for p in months:
        ym = p.strftime("%Y%m")
        path = CFFEX_DIR / f"{ym}.parquet"
        if path.exists():
            continue
        print(f"中金所 {ym} ...", flush=True)
        try:
            save(retry(download_month, ym), path)
        except Exception as e:
            print(f"  放弃 {ym}：{e}")
            failed.append(ym)
        time.sleep(0.5)
    if failed:
        raise SystemExit(f"这些月份没下载成功：{failed}，重新运行即可补齐")
    fut = pd.concat([pd.read_parquet(f) for f in sorted(CFFEX_DIR.glob("*.parquet"))],
                    ignore_index=True)
    save(fut, config.RAW_DIR / "futures.parquet")
    for v in VARIETIES:
        s = fut[fut["variety"] == v]
        lines.append(f"{v}：{s['symbol'].nunique()} 个合约，{s['date'].nunique()} 个交易日，"
                     f"{s['date'].min()} 至 {s['date'].max()}")
    return fut


def basis_summary(fut: pd.DataFrame, lines: list[str]) -> None:
    """诊断：各年 IC、IM 当月/次月合约相对现货的平均年化贴水（只看，不参与计算）。"""
    for v, code in (("IC", "sh.000905"), ("IM", "sh.000852")):
        idx = pd.read_parquet(INDEX_DIR / f"{code}.parquet")[["date", "close"]]
        f = fut[fut["variety"] == v].merge(idx, on="date", suffixes=("", "_spot"))
        if f.empty:
            continue
        f["date"] = pd.to_datetime(f["date"])
        f["expiry"] = f["symbol"].str[-4:].map(expiry_of)
        f["days"] = (f["expiry"] - f["date"]).dt.days
        f = f[f["days"] > 5]
        near = f.sort_values("days").groupby("date").head(1)
        ann = (near["close"] / near["close_spot"] - 1) * 365 / near["days"]
        by_year = ann.groupby(near["date"].dt.year).mean()
        lines.append(f"{v} 最近月合约年化基差（负 = 贴水）：" +
                     "，".join(f"{y} {x:.1%}" for y, x in by_year.items()))


def expiry_of(yymm: str) -> pd.Timestamp:
    """股指期货到期日 = 合约月份第三个星期五（遇节假日顺延，这里不处理顺延，只差几天）。"""
    first = pd.Timestamp(year=2000 + int(yymm[:2]), month=int(yymm[2:]), day=1)
    first_fri = first + pd.Timedelta(days=(4 - first.weekday()) % 7)
    return first_fri + pd.Timedelta(days=14)


def main() -> None:
    lines = []
    download_indexes(lines)
    fut = download_futures(lines)
    basis_summary(fut, lines)
    text = "\n".join(lines)
    (config.RAW_DIR / "akshare_check.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
