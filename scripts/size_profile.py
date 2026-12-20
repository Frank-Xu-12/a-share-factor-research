"""选基准用的诊断：低换手组合落在哪个市值区间？换手率因子在哪个市值区间最有效？

只用本地已有的 data/clean（不需要 BaoStock），结果帮助决定对标沪深300、中证500 还是中证1000，
以及用 IF、IC 还是 IM 对冲。

市值区间按中证指数的编制思路近似（不是真实成分股）：每个月末，在非 ST、上市满一年、非 CDR
的在市 A 股里按总市值（clean.py 按公告日对齐的总股本 × 收盘价）从大到小排名：
    1–300 名     ≈ 沪深300
    301–800 名   ≈ 中证500
    801–1800 名  ≈ 中证1000
    1800 名以后  小微盘（三个指数都不覆盖）
真实指数按过去一年日均市值排名并考虑流动性、行业，还有缓冲区，所以只是近似。

输出 results/size_profile/size_profile.md 和 csv：
    1. 第一阶段低换手组合（turn20 最低 1/5，全市场股票池）每月有多少比例落在各区间，按年汇总；
    2. 在每个市值区间内部单独做 turn20、rev20 的 Rank IC 和五分组（组合只在区间内选、和区间等权比）。

运行（仓库根目录）：python scripts/size_profile.py
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
import config  # noqa: E402
import backtest  # noqa: E402
import evaluate  # noqa: E402
import factors  # noqa: E402
from quality import md_table  # noqa: E402
from run_all import fmt  # noqa: E402

BUCKETS = [("沪深300区间", 1, 300), ("中证500区间", 301, 800), ("中证1000区间", 801, 1800),
           ("小微盘", 1801, 10 ** 6)]


def size_buckets(pool: pd.DataFrame) -> pd.Series:
    """每个月末按总市值排名，返回区间名（不在排名范围内的为缺失）。"""
    elig = ~pool["ex_st"] & ~pool["ex_new"] & ~pool["ex_cdr"] & pool["mktcap"].notna()
    rank = pool["mktcap"].where(elig).groupby(pool["date"]).rank(ascending=False, method="first")
    out = pd.Series(pd.NA, index=pool.index, dtype="object")
    for name, lo, hi in BUCKETS:
        out[(rank >= lo) & (rank <= hi)] = name
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean-dir", type=Path, default=config.CLEAN_DIR)
    ap.add_argument("--out-dir", type=Path, default=config.RESULTS_DIR / "size_profile")
    args = ap.parse_args(argv)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    pool = pd.read_parquet(args.clean_dir / "pool.parquet")
    fwd = pd.read_parquet(args.clean_dir / "fwd_returns.parquet")
    for df in (pool, fwd):
        df["date"] = pd.to_datetime(df["date"])
        df["code"] = df["code"].astype("str")
    fwd["next_date"] = pd.to_datetime(fwd["next_date"])
    if pool["mktcap"].notna().sum() == 0:
        print("pool.parquet 没有市值（总股本没下完或 clean.py 没重跑），停止")
        return 1
    pool["bucket"] = size_buckets(pool)

    d = factors.load_daily(args.clean_dir)
    fac = factors.compute_factors(d, sorted(pool["date"].unique()))
    del d
    panel = evaluate.build_panel(pool, fwd, fac)
    panel = panel.merge(pool[["date", "code", "bucket", "mktcap"]], on=["date", "code"], how="left")
    ret = config.MAIN_RET

    # 1. 低换手组合（全市场 turn20 最低 1/5）的市值分布
    grp = backtest.assign_groups(panel, "turn20")
    low = panel[grp == 1]
    share = low.groupby(["date", "bucket"]).size().unstack(fill_value=0)
    share = share.div(low.groupby("date").size(), axis=0)
    names = [b[0] for b in BUCKETS]
    share = share.reindex(columns=names, fill_value=0.0)
    share["未排名"] = 1 - share.sum(axis=1)
    by_year = share.groupby(share.index.year).mean()
    by_year.loc["全样本"] = share.mean()
    by_year.index = by_year.index.astype(str)
    by_year.to_csv(out / "low_turnover_buckets.csv", encoding="utf-8-sig")
    med = pd.DataFrame({
        "低换手组合市值中位数(亿元)": low.groupby("date")["mktcap"].median() / 1e8,
        "股票池市值中位数(亿元)": panel.groupby("date")["mktcap"].median() / 1e8})
    med_y = med.groupby(med.index.year).mean()
    med_y.index = med_y.index.astype(str)

    # 2. 各市值区间内部的因子表现
    rows = []
    for name in names:
        sub = panel[panel["bucket"] == name].reset_index(drop=True)
        if sub.groupby("date").size().max() < 50 if len(sub) else True:
            continue
        for f in factors.FACTOR_NAMES:
            direction = config.FACTOR_DIRECTION[f]
            ic = evaluate.monthly_ic(sub, f, ret)
            s = evaluate.ic_summary(ic, direction)
            bt = backtest.group_backtest(sub, f, ret, direction)["series"]
            top = bt.attrs["top"]
            ex = backtest.perf_stats(bt["long_excess"])
            rows.append({"区间": name, "因子": f, "平均股票数": s["平均股票数"],
                         "RankIC均值": s["RankIC均值"], "RankIC_NW_t": s["RankIC_NW_t"],
                         "最好组年化(净)": backtest.perf_stats(bt[f"G{top}"])["年化收益"],
                         "区间等权年化": backtest.perf_stats(bt["bench"])["年化收益"],
                         "多头超额年化(净)": ex["年化收益"], "多头超额夏普": ex["夏普"],
                         "多头超额最大回撤": ex["最大回撤"],
                         "多空年化(净)": backtest.perf_stats(bt["LS"])["年化收益"]})
    within = pd.DataFrame(rows)
    within.to_csv(out / "factor_by_bucket.csv", index=False, encoding="utf-8-sig")

    lines = [
        "# 市值分布诊断：选沪深300、中证500 还是中证1000\n",
        "由 `python scripts/size_profile.py` 生成。市值区间按总市值排名近似，不是真实成分股（见脚本说明）。\n",
        "## 低换手组合（全市场 turn20 最低 1/5）落在各区间的比例\n",
        md_table(fmt(by_year.reset_index().rename(columns={"index": "年份", "date": "年份"}))),
        "## 市值中位数（亿元，各月平均）\n",
        md_table(med_y.reset_index().rename(columns={"date": "年份"}).round(1)),
        "## 各市值区间内部的因子表现（只在区间内选股，和区间等权比）\n",
        md_table(fmt(within)),
    ]
    (out / "size_profile.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
