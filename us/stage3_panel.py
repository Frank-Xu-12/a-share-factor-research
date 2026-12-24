"""美股第三轮：每月股票池 × 四个财报信号。只算信号，不碰任何收益。

用法：python us/stage3_panel.py    生成 data/raw/us/panel3.parquet 并打印规则要求的数据检查
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config_us as C  # noqa: E402
import stage2_data as S  # noqa: E402
import stage2_factors as F  # noqa: E402
import stage3_fundamentals as B  # noqa: E402

PANEL = C.RAW / "panel3.parquet"
OUT = C.ROOT.parent / "results" / "us_stage3"
SIGNS = {"cfoa": 1, "ag": -1, "iss": -1, "sue": 1}
STALE = pd.Timedelta(days=200)
YEAR = 252


def industry(sic: pd.Series) -> pd.Series:
    """SIC 前两位分成 10 组（排除金融后）。"""
    n = pd.to_numeric(sic, errors="coerce").fillna(9999).astype(int) // 100
    edges = [(1, 9, "其他"), (10, 14, "采掘能源"), (15, 17, "其他"), (20, 27, "消费制造"), (28, 28, "医药化工"),
             (29, 29, "采掘能源"), (30, 34, "材料"), (35, 36, "电子机械"), (37, 39, "运输设备仪器"),
             (40, 47, "交通运输"), (48, 49, "通信公用"), (50, 59, "批发零售"), (70, 89, "服务软件")]
    out = pd.Series("其他", index=sic.index)
    for a, b, name in edges:
        out[n.between(a, b)] = name
    return out


def attach(p: pd.DataFrame, f: pd.DataFrame) -> pd.DataFrame:
    """每个股票月配上申报日早于月末、报告期不太旧的最新一份财报。"""
    f = f.sort_values(["filed", "end"]).drop_duplicates(["cik", "filed"], keep="last")
    # 更正旧报表的申报（报告期倒退）不当作最新一期
    f = f[f["end"] >= f.groupby("cik")["end"].cummax()]
    f = f.rename(columns={"filed": "fund_filed", "end": "fund_end"}).sort_values("fund_filed")
    x = pd.merge_asof(p.sort_values("date"), f, left_on="date", right_on="fund_filed", by="cik",
                      allow_exact_matches=False)              # 月末当天申报的当天不用
    old = x["date"] - x["fund_end"] > STALE
    x.loc[old, ["cfo_ttm", "at", "at_ago", "ni_q", "sue"]] = np.nan
    ok = x["fund_filed"].isna() | (x["fund_filed"] < x["date"])
    assert ok.all(), "用到了还没申报的财报"
    x["cfoa"] = x["cfo_ttm"] / ((x["at"] + x["at_ago"]) / 2)
    x["ag"] = x["at"] / x["at_ago"] - 1
    return x


def score(x: pd.DataFrame) -> pd.DataFrame:
    """行业内排名换成 −0.5 到 0.5，方向统一成"越大越好"，再合成三个版本。"""
    g = industry(x["sic"])
    small = g.groupby([x["date"], g]).transform("size") < 10
    x = x.assign(ind=g.mask(small, "其他"))
    for k, sign in SIGNS.items():
        r = (x[k] * sign).groupby([x["date"], x["ind"]])
        n = r.transform("count")
        x["z_" + k] = ((r.rank() - 0.5) / n - 0.5).where(n >= 2)
    q, a = [f"z_{k}" for k in ("cfoa", "ag", "iss")], [f"z_{k}" for k in SIGNS]
    x["E1"] = x[q].mean(axis=1).where(x[q].notna().sum(axis=1) >= 2)
    x["E2"] = x["z_sue"]
    x["E3"] = x[a].mean(axis=1).where(x[a].notna().sum(axis=1) >= 3)
    return x.sort_values(["date", "code"], ignore_index=True)


def make() -> pd.DataFrame:
    b = S.load_all()
    d = {k: b[k].drop(columns="SPY") for k in ("close", "price", "volume", "shares", "cik", "factor")}
    mkt = b["close"]["SPY"].pct_change(fill_method=None)
    p = F.build_panel(d["close"], d["price"], d["volume"], d["shares"], mkt)
    raw_beta = (p["beta"] - 0.5) / 0.5                        # 第二轮收缩了一半，先还原
    p["beta"] = 2 / 3 * raw_beta + 1 / 3
    unit = d["shares"] / d["factor"]
    grow = np.log(unit / unit.shift(YEAR)).where(d["cik"] == d["cik"].shift(YEAR))
    long = lambda w, n: w.loc[sorted(p["date"].unique())].stack().rename(n).rename_axis(["date", "code"])  # noqa: E731
    p = p.merge(long(grow, "iss").reset_index(), on=["date", "code"], how="left")
    p = p.merge(long(d["cik"], "cik").reset_index(), on=["date", "code"], how="left")
    fil = pd.read_parquet(C.RAW / "sec" / "filings.parquet", columns=["cik", "sic", "filed"])
    fil["cik"] = fil["cik"].astype(int).astype(str)
    sic = fil.sort_values("filed").drop_duplicates("cik", keep="last").set_index("cik")["sic"]
    p["sic"] = p["cik"].map(sic)
    p = p[~pd.to_numeric(p["sic"], errors="coerce").between(6000, 6999)]
    fpath = B.DIR / "fundamentals.parquet"
    ciks = sorted(p["cik"].dropna().astype(int).unique())
    f = pd.read_parquet(fpath) if fpath.exists() else None
    if f is None or f["cik"].nunique() < 0.9 * len(ciks):
        f = B.build([int(c) for c in ciks])
    return score(attach(p, f))


def main() -> None:
    x = make()
    x.to_parquet(PANEL)
    OUT.mkdir(parents=True, exist_ok=True)
    y = x["date"].dt.year
    cov = x[list(SIGNS)].notna().groupby(x["date"]).mean()
    t = cov.groupby(cov.index.year).mean().round(3)
    t["每月股票数"] = x.groupby("date").size().groupby(lambda d: d.year).mean().round(0)
    t["财报距月末天数中位"] = (x["date"] - x["fund_filed"]).dt.days.groupby(y).median()
    print("① 覆盖率\n", t.to_string(), "\n最低单月", cov.min().round(3).to_dict())
    t.to_csv(OUT / "coverage.csv", encoding="utf-8-sig")
    print("② 抽查")
    for c, d in (("AAPL", "2020-11"), ("MSFT", "2022-08"), ("JNJ", "2019-03"), ("WMT", "2021-04"), ("TSLA", "2022-02")):
        r = x[x["code"].eq(c) & (x["date"].dt.to_period("M") == d)].iloc[0]
        print(c, d, "报告期", r["fund_end"].date(), f"TTM 经营现金流 {r.cfo_ttm / 1e9:.2f}，总资产 {r['at'] / 1e9:.2f}，"
              f"单季净利 {r.ni_q / 1e9:.2f}（十亿），sue {r.sue:.2f}，iss {r.iss:.3f}")
    print(x[list(SIGNS) + ["beta"]].describe(percentiles=[.01, .5, .99]).round(3).to_string())
    print("信号相关\n", x[[f"z_{k}" for k in SIGNS]].corr().round(2).to_string())


if __name__ == "__main__":
    main()
