"""重新下载指定交易日的全市场日线，与 data/raw/daily_by_date 中已存的文件逐字段比对。

用途：quality.py 发现某几天集中出现异常（例如 C14 成交均价越界）时，判断是下载过程出错
（重新下载结果不同），还是 BaoStock 源数据本身就是这样（重新下载结果相同）。
对问题股票，还会用逐只股票接口 query_history_k_data_plus 再取一次，作为第二个来源对照。

运行（在仓库根目录）：
    python scripts/recheck_days.py 2022-07-20 2020-12-09 2020-07-21 2020-11-09

产出：
    data/raw/recheck/<日期>.parquet          重新下载的结果（不覆盖原文件）
    data/quality/recheck/<日期>_diff.csv     两次下载不一致的单元格
    data/quality/recheck/<日期>_per_stock.csv 问题股票：按日接口 vs 逐只接口
"""

import sys
from pathlib import Path

import baostock as bs
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
import config  # noqa: E402
import download  # noqa: E402  导入它是为了用上 socket 超时、send_msg 修补和重试逻辑

COMPARE_COLS = ["open", "high", "low", "close", "preclose", "volume", "amount", "turn",
                "tradestatus", "pctChg", "isST"]
PER_STOCK_FIELDS = "date,code,open,high,low,close,preclose,volume,amount,turn,tradestatus,pctChg"
VWAP_TOL = 0.01


def to_num(df: pd.DataFrame, cols) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        out[c] = pd.to_numeric(out[c].where(out[c].astype("str").str.strip() != ""),
                               errors="coerce")
    return out


def vwap_outliers(df: pd.DataFrame) -> pd.Series:
    """成交均价 amount / volume 落在 [low, high] 之外的行（口径与 quality.py C14 相同）。"""
    d = to_num(df, COMPARE_COLS)
    ok = (d["tradestatus"] == 1) & (d["volume"] > 0)
    vwap = d["amount"] / d["volume"]
    out = (vwap < d["low"] * (1 - VWAP_TOL)) | (vwap > d["high"] * (1 + VWAP_TOL))
    return df.loc[ok & out, "code"]


def recheck(day: str) -> dict:
    old_path = config.RAW_DIR / "daily_by_date" / f"{day}.parquet"
    old = pd.read_parquet(old_path)
    new_path = config.RAW_DIR / "recheck" / f"{day}.parquet"
    if new_path.exists():
        new = pd.read_parquet(new_path)
    else:
        print(f"{day}：重新下载 ...")
        new = download.query_with_retry(bs.query_daily_history_k_AStock, date=day)
        download.save_parquet(new, new_path)

    # 逐单元格比较（按字符串比，原样保存的值完全相同才算一致）
    m = old.merge(new, on=["date", "code"], how="outer", suffixes=("_old", "_new"),
                  indicator=True)
    diffs = []
    for _, r in m[m["_merge"] != "both"].iterrows():
        diffs.append({"code": r["code"], "column": "(整行)",
                      "old": "有" if r["_merge"] == "left_only" else "无",
                      "new": "有" if r["_merge"] == "right_only" else "无"})
    both = m[m["_merge"] == "both"]
    for c in COMPARE_COLS:
        ne = both[f"{c}_old"].astype("str") != both[f"{c}_new"].astype("str")
        for _, r in both[ne].iterrows():
            diffs.append({"code": r["code"], "column": c, "old": r[f"{c}_old"],
                          "new": r[f"{c}_new"]})
    out_dir = config.DATA_DIR / "quality" / "recheck"
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(diffs, columns=["code", "column", "old", "new"]).to_csv(
        out_dir / f"{day}_diff.csv", index=False, encoding="utf-8-sig")

    # 问题股票：再用逐只接口取一次当天数据
    bad_codes = vwap_outliers(old).tolist()
    rows = []
    for code in bad_codes:
        ps = download.query_with_retry(bs.query_history_k_data_plus, code, PER_STOCK_FIELDS,
                                       start_date=day, end_date=day, frequency="d",
                                       adjustflag="3")
        o = old[old["code"] == code].iloc[0]
        p = ps.iloc[0] if not ps.empty else None
        row = {"code": code}
        for c in ["low", "high", "volume", "amount", "turn"]:
            row[f"{c}_按日"] = o[c]
            row[f"{c}_逐只"] = p[c] if p is not None else ""
        for tag, src in (("按日", o), ("逐只", p)):
            try:
                row[f"vwap_{tag}"] = round(float(src["amount"]) / float(src["volume"]), 4)
            except (TypeError, ValueError, ZeroDivisionError):
                row[f"vwap_{tag}"] = ""
        rows.append(row)
    per_stock = pd.DataFrame(rows)
    per_stock.to_csv(out_dir / f"{day}_per_stock.csv", index=False, encoding="utf-8-sig")
    n_same = 0
    if not per_stock.empty:
        n_same = int((per_stock["volume_按日"].astype("str")
                      == per_stock["volume_逐只"].astype("str")).sum())
    return {"日期": day, "原行数": len(old), "重下行数": len(new),
            "不一致单元格": len(diffs), "均价越界股票": len(bad_codes),
            "重下后仍越界": len(vwap_outliers(new)),
            "逐只接口volume相同": n_same}


def main() -> None:
    days = sys.argv[1:]
    if not days:
        raise SystemExit("用法：python scripts/recheck_days.py 日期1 日期2 ...")
    lg = bs.login()
    if lg.error_code != "0":
        raise SystemExit(f"登录失败：{lg.error_msg}")
    try:
        results = [recheck(d) for d in days]
    finally:
        bs.logout()
    print(pd.DataFrame(results).to_string(index=False))
    print(f"\n明细：{config.DATA_DIR / 'quality' / 'recheck'}")


if __name__ == "__main__":
    main()
