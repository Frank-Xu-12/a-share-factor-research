"""第三轮一键运行（只在开发区间上跑）：盈利与质量因子 + 按组合成 + 对冲做法比较。

规则事先登记在 docs/stage3_preregistration.md。运行（仓库根目录）：
    python run_stage3.py --note "第一次运行"
每次运行都会在 results/stage3/log.csv 追加记录（包括效果不好的），不要手工删改。

输入：data/clean/{daily,pool,fwd_returns}.parquet、data/raw/index、data/raw/futures.parquet、
      data/raw/profit/。不会读取 data/holdout（2026 年留出数据）。
输出：results/stage3/ 下的 stage3_dev_report.md、selection.json、factor_ic_dev.csv、
      monthly_dev.csv、log.csv
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
import config  # noqa: E402
import backtest  # noqa: E402
import evaluate  # noqa: E402
import factors_stage2 as fs2  # noqa: E402
import factors_stage3 as fs3  # noqa: E402
import stage2  # noqa: E402
import stage3  # noqa: E402
from quality import md_table  # noqa: E402
from run_all import fmt  # noqa: E402

LAST_DEV_SIGNAL = pd.Timestamp("2025-11-30")
STAGE2_SELECTED = list(config.STAGE2_FACTORS)      # 第二阶段中证1000 版本入选的 7 个因子


def git_version() -> str:
    try:
        out = subprocess.run(["git", "describe", "--always", "--dirty"], cwd=ROOT,
                             capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "未知"


def spot_check(reports: pd.DataFrame, keys: pd.DataFrame, fac: pd.DataFrame, n: int = 40,
               seed: int = 0) -> tuple[bool, str]:
    """随机抽样，从原始季报逐只按定义重算 5 个因子，和宽表算法比对。"""
    full = fac.dropna(subset=fs3.NEW_FACTORS)
    s = full.sample(min(n, len(full)), random_state=seed).merge(keys, on=["date", "code"])
    bad = []
    for row in s.itertuples():
        g = reports[(reports["code"] == row.code) & (reports["pub"] <= row.date)].set_index("q")
        q = g.index.max()
        ytd = g["netProfit"].to_dict()

        def single(k):
            if k % 4 == 0:
                return ytd.get(k, np.nan)
            return ytd.get(k, np.nan) - ytd.get(k - 1, np.nan)

        dq = [single(k) - single(k - 4) for k in range(q - config.SUE_WINDOW + 1, q + 1)]
        ttm = sum(single(k) for k in range(q - 3, q + 1))
        exp = {"dep": dq[-1] / row.mktcap, "sue": dq[-1] / np.nanstd(dq, ddof=1),
               "roe": ttm / (row.mktcap / row.pbMRQ),
               "droe": g["roeAvg"].get(q, np.nan) - g["roeAvg"].get(q - 4, np.nan),
               "dgpm": g["gpMargin"].get(q, np.nan) - g["gpMargin"].get(q - 4, np.nan)}
        if not all(np.isclose(exp[f], getattr(row, f), rtol=1e-6, atol=1e-10) for f in exp):
            bad.append(f"{row.date:%Y-%m-%d} {row.code}")
    return not bad and len(s) > 0, f"抽样 {len(s)} 个，不一致 {len(bad)} 个 {bad[:3]}"


def factor_table(sample: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for f, direction in config.STAGE3_DIRECTION.items():
        ic = evaluate.monthly_ic(sample, f + "_n", config.MAIN_RET)
        summ = evaluate.ic_summary(ic, direction)
        s = backtest.group_backtest(sample, f + "_n", config.MAIN_RET, direction)["series"]
        rows.append({"因子": f, "方向": direction, "RankIC均值": summ["RankIC均值"],
                     "RankIC_NW_t": summ["RankIC_NW_t"], "RankIC胜率": summ["RankIC胜率"],
                     "多头超额年化(净)": backtest.perf_stats(s["long_excess"])["年化收益"],
                     "月数": summ["月数"], "平均股票数": summ["平均股票数"]})
    return pd.DataFrame(rows)


def append_log(path: Path, rows: list[dict]) -> int:
    """追加研究日志，返回到目前为止试过的不同版本数。"""
    new = pd.DataFrame(rows)
    log = pd.concat([pd.read_csv(path, encoding="utf-8-sig"), new]) if path.exists() else new
    log.to_csv(path, index=False, encoding="utf-8-sig")
    return len(log.drop_duplicates(["合成", "对冲", "入选因子"]))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="第三轮研究（开发区间）")
    p.add_argument("--clean-dir", type=Path, default=config.CLEAN_DIR)
    p.add_argument("--raw-dir", type=Path, default=config.RAW_DIR)
    p.add_argument("--out-dir", type=Path, default=config.RESULTS_DIR / "stage3")
    p.add_argument("--note", default="", help="这次运行改了什么，写进研究日志")
    args = p.parse_args(argv)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    bench = config.MAIN_BENCH
    bm = config.BENCHMARKS[bench]

    print("读取数据 ...")
    pool = pd.read_parquet(args.clean_dir / "pool.parquet")
    fwd = pd.read_parquet(args.clean_dir / "fwd_returns.parquet")
    for df in (pool, fwd):
        df["date"] = pd.to_datetime(df["date"])
        df["code"] = df["code"].astype("str")
    fwd["next_date"] = pd.to_datetime(fwd["next_date"])
    d = fs2.load_daily(args.clean_dir)
    month_ends = sorted(pool["date"].unique())
    reports = fs3.load_reports(args.raw_dir)
    idx = stage2.load_index(args.raw_dir, bm["index"])

    print("计算因子 ...")
    fac2 = fs2.compute_all(d, month_ends)
    keys = pool[["date", "code", "mktcap"]].merge(d[["date", "code", "pbMRQ"]], on=["date", "code"],
                                                 how="left")
    fac3 = fs3.compute_financial_factors(reports, keys)
    spot = spot_check(reports, keys, fac3)
    fac = fac2.merge(fac3, on=["date", "code"], how="outer", validate="one_to_one")
    betas = stage2.stock_betas(d, idx, month_ends)
    if "proxy" in bm:
        b_ic = stage2.stock_betas(d, stage2.load_index(args.raw_dir, bm["proxy"]["index"]), month_ends)
        betas = betas.merge(b_ic.rename(columns={"beta": "beta_ic"}), on=["date", "code"], how="outer")

    members = stage2.rank_members(pool, *bm["rank"])
    sample = stage2.add_membership(evaluate.build_panel(pool, fwd, fac), members)
    sample = sample.merge(betas, on=["date", "code"], how="left", validate="one_to_one")
    sample = sample[sample["in_universe"] & (sample["date"] <= LAST_DEV_SIGNAL)].reset_index(drop=True)
    sample = stage2.preprocess(sample, list(config.STAGE3_DIRECTION))

    print("因子取舍 ...")
    tab = factor_table(sample)
    tab.to_csv(out / "factor_ic_dev.csv", index=False, encoding="utf-8-sig")
    selected = stage3.select_factors(tab.set_index("因子")["RankIC_NW_t"])
    print(f"入选因子：{selected}")

    # ---------------- 组合 ----------------
    schemes = {"第二阶段原版（对照）": stage2.composite(sample, STAGE2_SELECTED)}
    if selected:
        schemes["按组等权（主结果）"] = stage3.composite_grouped(sample, selected)
        schemes["因子等权（对照）"] = stage3.composite_equal(sample, selected)
    idx_ret = stage2.index_period_returns(idx, month_ends)["idx_vwap"]
    legs = {k: stage3.hedge_leg(v, args.raw_dir, bench, month_ends)
            for k, v in config.STAGE3_HEDGES.items() if v["variety"] == "main" or "proxy" in bm}
    monthly, perf_rows, hedge_perf = {}, [], {}
    for name, score in schemes.items():
        held = stage2.select_top(sample, score, config.TOP_N)
        port = backtest.run_portfolio(sample, held, config.MAIN_RET).set_index("date")
        port = port[port["net"].notna()]
        excess = port["net"] - idx_ret.reindex(port.index)
        monthly[(name, "组合净")] = port["net"]
        monthly[(name, "超额")] = excess
        ex = stage2.perf(excess)
        h_by = {c: sample.loc[held].groupby("date")[c].mean().reindex(port.index).fillna(1.0)
                for c in ("beta", "beta_ic") if c in sample}
        for k, leg in legs.items():
            if k != "H0" and "主结果" not in name:
                continue                       # 对照合成只看 H0，不增加试验次数
            h = h_by["beta" if config.STAGE3_HEDGES[k]["variety"] == "main" else "beta_ic"]
            r = stage3.hedged_returns(port["net"], h, leg)
            monthly[(name, k)] = r
            s = stage2.perf(r)
            cut = float((leg["mult"].reindex(port.index) < 1).mean())
            perf_rows.append({"合成": name, "对冲": f"{k} {config.STAGE3_HEDGES[k]['name']}",
                              "超额年化": ex["年化收益"], "超额夏普": ex["夏普"],
                              "对冲年化": s["年化收益"], "对冲夏普": s["夏普"],
                              "对冲最大回撤": s["最大回撤"], "对冲t值": s["t值"],
                              "空单减半月份占比": cut,
                              "月均单边换手": float(port["sell"].iloc[1:].mean()), "月数": len(port)})
            if "主结果" in name:
                hedge_perf[k] = s
    perf = pd.DataFrame(perf_rows)
    mon = pd.DataFrame(monthly)
    mon.columns = [f"{a}|{b}" for a, b in mon.columns]
    mon.index.name = "date"
    mon.to_csv(out / "monthly_dev.csv", encoding="utf-8-sig")
    hedge = stage3.choose_hedge(pd.DataFrame(hedge_perf).T) if hedge_perf else None

    # ---------------- 自检、日志、报告 ----------------
    n_nan = {k: int(leg["fut"].reindex(mon.index).isna().sum()) for k, leg in legs.items()}
    cover = sample.groupby("date")[fs3.NEW_FACTORS].count().div(sample.groupby("date").size(), axis=0)
    checks = [("抽样复算财务因子", *spot),
              ("没有用到留出区间", bool(sample["date"].max() <= LAST_DEV_SIGNAL),
               f"最后信号月 {sample['date'].max():%Y-%m}（最后一个月没有下月收益，不计入绩效）"),
              ("每种对冲做法每月都有期货收益", not any(n_nan.values()), f"缺失月数 {n_nan}"),
              ("样本无重复 (date, code)", not sample.duplicated(["date", "code"]).any(), "")]
    version, now = git_version(), pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")
    n_tried = append_log(out / "log.csv", [
        {"时间": now, "代码版本": version, "说明": args.note, "合成": r["合成"], "对冲": r["对冲"],
         "入选因子": " ".join(STAGE2_SELECTED if "第二阶段" in r["合成"] else selected),
         "超额年化": round(r["超额年化"], 6), "对冲年化": round(r["对冲年化"], 6),
         "对冲夏普": round(r["对冲夏普"], 4), "对冲最大回撤": round(r["对冲最大回撤"], 6)}
        for r in perf_rows])
    (out / "selection.json").write_text(json.dumps(
        {"bench": bench, "selected": selected, "groups": config.STAGE3_GROUPS,
         "direction": {f: config.STAGE3_DIRECTION[f] for f in selected}, "top_n": config.TOP_N,
         "hedge": hedge, "hedge_spec": config.STAGE3_HEDGES.get(hedge)},
        ensure_ascii=False, indent=2), encoding="utf-8")

    shown = tab.assign(方向=tab["方向"].map(lambda v: f"{v:+d}"),
                       入选=tab["因子"].map(lambda f: "是" if f in selected else ""))
    first = {f: cover.index[cover[f] > 0.5].min() for f in fs3.NEW_FACTORS}
    lines = [
        "# 第三轮研究：开发区间结果\n",
        "由 `python run_stage3.py` 生成，请勿手改。规则见 `docs/stage3_preregistration.md`。"
        "这段数据在第二阶段已经看过，所以以下都不是样本外结果。\n",
        f"- 信号月 {mon.index.min():%Y-%m} 至 {mon.index.max():%Y-%m}，共 {len(mon)} 个月；"
        f"选股范围为{bm['name']}近似成分股，平均每月 {sample.groupby('date').size().mean():.0f} 只。",
        f"- 到目前为止一共试过 {n_tried} 个版本（见 `log.csv`）。",
        "- 财务因子从哪个月起过半数股票有值：" + "，".join(
            f"{f} {t:%Y-%m}" if pd.notna(t) else f"{f} 无" for f, t in first.items()) + "。\n",
        "## 自检\n",
        md_table(pd.DataFrame([(a, "通过" if ok else "**失败**", c) for a, ok, c in checks],
                              columns=["检查", "结果", "说明"])),
        "\n## 单因子（市值中性后）\n",
        f"入选门槛：乘方向后的 Newey-West t ≥ {config.STAGE3_MIN_NW_T:g}。\n", md_table(fmt(shown)),
        f"\n入选：**{', '.join(selected) or '无'}**。\n",
        "\n## 策略\n", md_table(fmt(perf)),
        f"\n按登记的规则选出的对冲做法：**{hedge or '无'}**。\n"]
    (out / "stage3_dev_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"用时 {time.time() - t0:.0f} 秒")
    return 0 if all(ok for _, ok, _ in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
