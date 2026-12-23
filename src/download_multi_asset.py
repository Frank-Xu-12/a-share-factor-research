"""第五轮数据：国债指数、黄金 ETF、一年期国债利率、商品期货逐合约日线、IH 期货与上证50 指数。

运行（仓库根目录，需要 akshare）：
    python src/download_multi_asset.py
断点续传：文件存在就跳过，中途断了重新运行即可。全部截到 config.END_DATE（2025-12-31），
不下载 2026 年的数据。

产出（data/raw/multi，不上传 GitHub）：
    bond.parquet         date、total（财富指数）、clean（净价指数）、source
    gold.parquet         华安黄金 ETF 518880：date、close
    rf.parquet           一年期国债收益率：date、y1（小数，0.02 = 2%）
    dce_manual/          手动下载的大商所豆粕年度文件（官网拒绝程序访问）
    commodity_exchange/M_2016-01.parquet ...   2019-09-30 及以前，大商所、上期所、郑商所官网
    commodity_sina/M2105.parquet ...           之后，新浪逐合约（新浪没有更早到期的合约）
    commodity.parquet    两段合并：date、symbol、close、volume、oi、source
    cffex_ih/201601.parquet ...   IH 每月一个文件
    ih.parquet           IH 全部合约（列与 data/raw/futures.parquet 相同）
    check.txt            行数、起止日期、异常跳变（检查数据是否完整，不算策略收益）
以及 data/raw/index/sh.000016.parquet（上证50 指数日线）。
"""

import csv
import io
import sys
import time
import zipfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
import download_akshare as dl  # noqa: E402

OUT = config.RAW_DIR / "multi"
START, END = config.DOWNLOAD_START_DATE, config.END_DATE


def clip(df: pd.DataFrame) -> pd.DataFrame:
    df = df.assign(date=pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d"))
    return df[(df["date"] >= START) & (df["date"] <= END)].sort_values("date", ignore_index=True)


def get_bond() -> pd.DataFrame:
    """优先用 7-10 年期国债指数；历史不够早时改用新综合指数的 7-10 年分段。"""
    import akshare as ak

    def pull(source):
        if source == "中债-7-10年期国债指数":
            f = lambda k: ak.bond_treasury_index_cbond(indicator=k, period="7-10Y")  # noqa: E731
        else:
            f = lambda k: ak.bond_new_composite_index_cbond(indicator=k, period="7-10年")  # noqa: E731
        a = dl.retry(f, "财富").rename(columns={"value": "total"})
        b = dl.retry(f, "净价").rename(columns={"value": "clean"})
        return clip(a.merge(b, on="date")).assign(source=source)

    try:
        df = pull("中债-7-10年期国债指数")
        if len(df) and df["date"].min() <= "2015-12-10":
            return df
        print("  7-10 年期国债指数的历史不够早，改用新综合指数")
    except Exception as e:
        print(f"  7-10 年期国债指数失败（{e}），改用新综合指数")
    return pull("中债-新综合指数7-10年")


def get_gold() -> pd.DataFrame:
    import akshare as ak
    return clip(dl.retry(ak.fund_etf_hist_sina, symbol="sh518880")[["date", "close"]])


def get_rf() -> pd.DataFrame:
    import akshare as ak
    parts = []
    for y in range(int(START[:4]), int(END[:4]) + 1):
        for a, b in (("0101", "0630"), ("0701", "1231")):
            df = dl.retry(ak.bond_china_yield, start_date=f"{y}{a}", end_date=f"{y}{b}")
            parts.append(df.loc[df["曲线名称"] == "中债国债收益率曲线", ["日期", "1年"]])
            time.sleep(1)
    df = pd.concat(parts).rename(columns={"日期": "date", "1年": "y1"})
    df["y1"] = pd.to_numeric(df["y1"], errors="coerce") / 100
    return clip(df.dropna()).drop_duplicates("date", ignore_index=True)


def contracts() -> list[str]:
    """新浪部分：从 2019-10 交割的合约起（更早到期的合约新浪没有），到 2026 年底。"""
    return [s for s in (f"{v}{y % 100:02d}{m:02d}" for v, months in config.S5_COMMODITIES.items()
                        for y in range(2019, 2027) for m in months) if int(s[-4:]) >= 1910]


def get_contract(symbol: str) -> pd.DataFrame:
    import akshare as ak
    df = ak.futures_zh_daily_sina(symbol=symbol).rename(columns={"hold": "oi"})
    return clip(df)[["date", "close", "volume", "oi"]].assign(symbol=symbol)


def download_sina() -> None:
    failed = []
    for s in contracts():
        path = OUT / "commodity_sina" / f"{s}.parquet"
        if path.exists():
            continue
        try:
            df = dl.retry(get_contract, s, tries=2)
            if df.empty:
                raise RuntimeError("没有数据")
            dl.save(df, path)
        except Exception as e:
            print(f"  {s} 失败：{e}")
            failed.append(s)
        time.sleep(1)
    # 2026 年下半年的合约到 2025 年底可能还没上市，缺了不影响；其他缺失必须补齐
    must = [s for s in failed if int(s[-4:]) <= 2605]
    if must:
        raise SystemExit(f"新浪这些合约没有下载成功：{must}，重新运行即可补齐")


def normalize_exchange(df: pd.DataFrame, variety: str, day: str) -> pd.DataFrame:
    """交易所某一天的全部行情 → 只留一个品种，合约代码统一成 M2105 这种写法。

    郑商所只有三位数字（TA605），年份的十位按"不早于当天所在年份"补上。
    """
    d = df[df["variety"].astype(str).str.upper().str.strip() == variety]
    sym = d["symbol"].astype(str).str.upper().str.strip()
    d = d[sym.str.fullmatch(variety + r"\d{3,4}")]
    sym = sym[d.index]
    year = int(day[:4])

    def full(s):
        num = s[len(variety):]
        if len(num) == 4:
            return s
        y = next(k for k in range(year, year + 10) if k % 10 == int(num[0]))
        return f"{variety}{y % 100:02d}{num[1:]}"

    out = pd.DataFrame({"date": day, "symbol": [full(s) for s in sym]})
    for a, b in (("close", "close"), ("volume", "volume"), ("open_interest", "oi")):
        out[b] = pd.to_numeric(d[a], errors="coerce").to_numpy()
    return out


def exchange_months() -> dict[str, list[str]]:
    cal = pd.read_parquet(config.RAW_DIR / "index" / "sh.000852.parquet")["date"].astype("str")
    cal = cal[(cal >= START) & (cal <= config.S5_EXCHANGE_END)]
    return {m: g.tolist() for m, g in cal.groupby(cal.str[:7])}


def read_tables(raw: bytes) -> list[pd.DataFrame]:
    """大商所年度文件 → 表格。只看内容不看扩展名：官网 2016 年前后是 zip 里放 csv，
    之后有的叫 .csv 其实是 xlsx。"""
    if raw[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            if "xl/workbook.xml" not in z.namelist():
                return [t for n in z.namelist() if not n.endswith("/") for t in read_tables(z.read(n))]
        sheets = pd.read_excel(io.BytesIO(raw), header=None, dtype=str, engine="openpyxl", sheet_name=None)
    elif raw[:4] == b"\xd0\xcf\x11\xe0":
        sheets = pd.read_excel(io.BytesIO(raw), header=None, dtype=str, engine="xlrd", sheet_name=None)
    else:
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw.decode("gb18030")
        sheets = {0: pd.DataFrame(list(csv.reader(io.StringIO(text))), dtype=object)}
    out = []
    for t in sheets.values():
        t = t.fillna("").astype(str).apply(lambda c: c.str.strip())
        head = [i for i in range(min(10, len(t))) if {"合约", "日期"} <= set(t.iloc[i])]
        if head:
            body = t.iloc[head[0] + 1:].copy()
            body.columns = t.iloc[head[0]]
            out.append(body)
    return out


def parse_dce_yearly(raw: bytes) -> pd.DataFrame:
    """一个年度文件里的豆粕合约：date、symbol、close、volume、oi。"""
    parts = []
    for t in read_tables(raw):
        need = ["合约", "日期", "收盘价", "成交量", "持仓量"]
        if miss := [c for c in need if c not in t.columns]:
            raise ValueError(f"缺少列 {miss}，实际列名 {list(t.columns)}")
        t = t[t["合约"].str.fullmatch(r"[mM]\d{4}")]
        d = pd.DataFrame({"date": pd.to_datetime(t["日期"].str.replace(r"\D", "", regex=True).str[:8],
                                                 format="%Y%m%d").dt.strftime("%Y-%m-%d"),
                          "symbol": t["合约"].str.upper()})
        for a, b in (("收盘价", "close"), ("成交量", "volume"), ("持仓量", "oi")):
            d[b] = pd.to_numeric(t[a].str.replace(",", ""), errors="coerce")
        parts.append(d)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def import_dce() -> list[str]:
    """大商所官网拒绝程序访问，豆粕改读手动下载的年度文件（data/raw/multi/dce_manual/）。

    返回缺数据的月份。逐月要求每个交易日都有豆粕持仓，缺一天就不写这个月。
    """
    folder, parts = OUT / "dce_manual", []
    for f in sorted(folder.glob("*")) if folder.exists() else []:
        try:
            d = parse_dce_yearly(f.read_bytes())
        except Exception as e:
            raise SystemExit(f"读不懂 {f.name}：{e}")
        if d.empty:
            raise SystemExit(f"{f.name} 里没有豆粕合约，请确认品种选的是“豆粕”，不是“豆粕期权”")
        print(f"  {f.name}：{d['date'].min()} 至 {d['date'].max()}，{len(d)} 行")
        parts.append(d)
    df = pd.concat(parts).drop_duplicates() if parts else pd.DataFrame(columns=["date", "symbol", "oi"])
    if df.duplicated(["date", "symbol"]).any():
        raise SystemExit("豆粕年度文件之间有互相矛盾的行")
    missing = []
    for month, days in exchange_months().items():
        m = df[df["date"].isin(days)]
        if set(m.loc[m["oi"] > 0, "date"]) == set(days):
            dl.save(m, OUT / "commodity_exchange" / f"M_{month}.parquet")
        else:
            missing.append(f"M {month}")
    return missing


def download_exchange(variety: str) -> list[str]:
    """2019-09-30 及以前：交易所官网逐日下载，每月存一个文件。返回失败的月份。"""
    import akshare as ak
    ex = config.S5_EXCHANGE[variety]
    f = {"SHFE": ak.futures_daily_shfe, "CZCE": ak.futures_daily_czce}[ex]

    def one(day):
        df = normalize_exchange(f(date=day.replace("-", "")), variety, day)
        if df.empty or not (df["oi"] > 0).any():
            raise RuntimeError(f"{day} 没有 {variety} 的数据")
        return df

    failed = []
    for month, days in exchange_months().items():
        path = OUT / "commodity_exchange" / f"{variety}_{month}.parquet"
        if path.exists():
            continue
        try:
            parts = []
            for day in days:
                parts.append(dl.retry(one, day))
                time.sleep(0.5)
            dl.save(pd.concat(parts, ignore_index=True), path)
            print(f"  {ex} {variety} {month} 完成", flush=True)
        except Exception as e:
            print(f"  {ex} {variety} {month} 失败：{e}", flush=True)
            failed.append(f"{variety} {month}")
            if len(failed) >= 3:                      # 连着失败多半是网站拒绝访问，不要一直请求
                break
    return failed


def merge_commodities() -> pd.DataFrame:
    """2019-09-30 及以前用交易所，之后用新浪，一天只用一个来源。"""
    a = pd.concat([pd.read_parquet(f) for f in sorted((OUT / "commodity_exchange").glob("*.parquet"))])
    b = pd.concat([pd.read_parquet(f) for f in sorted((OUT / "commodity_sina").glob("*.parquet"))])
    # 交易所文件里有全部月份的合约，只留登记过的交割月份（豆粕、PTA 只用 1、5、9 月）
    use = [int(s[-2:]) in config.S5_COMMODITIES[s[:-4]] for s in a["symbol"]]
    a, b = a[use].assign(source="交易所"), b[b["date"] > config.S5_EXCHANGE_END].assign(source="新浪")
    return pd.concat([a, b], ignore_index=True).sort_values(["symbol", "date"], ignore_index=True)


def download_commodities() -> None:
    from concurrent.futures import ThreadPoolExecutor
    print(f"下载新浪商品期货 {len(contracts())} 个合约 ...", flush=True)
    download_sina()
    print("读取手动下载的大商所豆粕年度文件 ...", flush=True)
    no_dce = import_dce()
    print("下载上期所、郑商所商品期货（各一个线程，逐日请求）...", flush=True)
    with ThreadPoolExecutor(len(config.S5_EXCHANGE)) as pool:
        failed = sum(pool.map(download_exchange, config.S5_EXCHANGE), [])
    if no_dce:
        print(f"豆粕缺 {len(no_dce)} 个月：{no_dce[0]} 至 {no_dce[-1]}。请在大商所官网“历史数据”页下载这些年份的"
              f"豆粕文件，放进 {OUT / 'dce_manual'}")
    failed += no_dce
    if failed:
        raise SystemExit(f"交易所这些月份没有下载成功：{failed}，重新运行即可补齐")
    dl.save(merge_commodities(), OUT / "commodity.parquet")


def download_ih() -> None:
    failed = []
    for p in pd.period_range(START[:7], END[:7], freq="M"):
        ym = p.strftime("%Y%m")
        path = OUT / "cffex_ih" / f"{ym}.parquet"
        if path.exists():
            continue
        try:
            dl.save(dl.retry(dl.download_month, ym, varieties=("IH",)), path)
        except Exception as e:
            print(f"  放弃 {ym}：{e}")
            failed.append(ym)
        time.sleep(0.5)
    if failed:
        raise SystemExit(f"IH 这些月份没下载成功：{failed}，重新运行即可补齐")
    files = sorted((OUT / "cffex_ih").glob("*.parquet"))
    dl.save(pd.concat([pd.read_parquet(f) for f in files], ignore_index=True), OUT / "ih.parquet")


def get_sz50() -> pd.DataFrame:
    for f in (dl.index_from_em, dl.index_from_sina):
        try:
            return dl.clip_dates(dl.retry(f, "sh000016"))
        except Exception as e:
            print(f"  上证50 指数失败：{e}")
    raise SystemExit("上证50 指数两个来源都失败")


def check() -> list[str]:
    """完整性检查：和中证1000 指数的交易日比对，列出缺失天数和异常跳变。"""
    cal = pd.read_parquet(config.RAW_DIR / "index" / "sh.000852.parquet")["date"].astype("str")
    lines = []
    files = {"国债": (OUT / "bond.parquet", ["total", "clean"], 0.02),
             "黄金ETF": (OUT / "gold.parquet", ["close"], 0.08),
             "上证50": (config.RAW_DIR / "index" / "sh.000016.parquet", ["close"], 0.11)}
    for name, (path, cols, jump) in files.items():
        df = pd.read_parquet(path)
        miss = sorted(set(cal) - set(df["date"]))
        big = {c: int((df[c].pct_change().abs() > jump).sum()) for c in cols}
        src = f"，来源 {df['source'].iloc[0]}" if "source" in df else ""
        lines.append(f"{name}：{len(df)} 行，{df['date'].min()} 至 {df['date'].max()}{src}；"
                     f"缺 {len(miss)} 个交易日 {miss[:3]}；单日变动超过 {jump:.0%} 的天数 {big}")
    rf = pd.read_parquet(OUT / "rf.parquet")
    lines.append(f"一年期国债利率：{len(rf)} 行，{rf['date'].min()} 至 {rf['date'].max()}，"
                 f"范围 {rf['y1'].min():.2%} 至 {rf['y1'].max():.2%}")
    com = pd.read_parquet(OUT / "commodity.parquet")
    com["v"] = com["symbol"].str[:-4]
    # 两个来源重叠的日子（同一合约、同一天）收盘价应当一致
    sina = pd.concat([pd.read_parquet(f) for f in (OUT / "commodity_sina").glob("*.parquet")])
    both = com[com["source"] == "交易所"].merge(sina, on=["date", "symbol"], suffixes=("", "_sina"))
    both = both[(both["volume"] > 0) & (both["close"] > 0)]
    gap = (both["close"] / both["close_sina"] - 1).abs()
    lines.append(f"商品期货两个来源重叠 {len(both)} 行：收盘价一致的占 {(gap < 1e-6).mean():.2%}，"
                 f"最大相差 {gap.max():.2%}；持仓量一致的占 {(both['oi'] == both['oi_sina']).mean():.2%}")
    for v, g in com.groupby("v"):
        days = set(g.loc[g["oi"] > 0, "date"])
        lines.append(f"{v}：{g['symbol'].nunique()} 个合约，{len(g)} 行，{g['date'].min()} 至 "
                     f"{g['date'].max()}；没有任何合约有持仓的交易日 {len(set(cal) - days)} 个")
    ih = pd.read_parquet(OUT / "ih.parquet")
    lines.append(f"IH：{ih['symbol'].nunique()} 个合约，{ih['date'].nunique()} 个交易日，"
                 f"{ih['date'].min()} 至 {ih['date'].max()}；缺 {len(set(cal) - set(ih['date']))} 天")
    return lines


def main() -> None:
    for name, path, f in (("国债指数", OUT / "bond.parquet", get_bond),
                          ("黄金 ETF", OUT / "gold.parquet", get_gold),
                          ("一年期国债利率", OUT / "rf.parquet", get_rf),
                          ("上证50 指数", config.RAW_DIR / "index" / "sh.000016.parquet", get_sz50)):
        if not path.exists():
            print(f"下载{name} ...", flush=True)
            df = f()
            if df.empty:
                raise SystemExit(f"{name}没有数据")
            dl.save(df, path)
    print("下载 IH 期货 ...", flush=True)
    download_ih()
    download_commodities()
    lines = check()
    (OUT / "check.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print("全部完成")


if __name__ == "__main__":
    main()
