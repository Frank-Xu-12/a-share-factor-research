"""第四轮一键运行（只在开发区间上跑）：机器学习选股，和 7 因子等权对照。

规则事先登记在 docs/stage4_preregistration.md。先装 lightgbm：pip install -r requirements.txt
运行（仓库根目录）：
    python run_stage4.py --note "第一次运行"
每次运行都会在 results/stage4/log.csv 追加记录（包括效果不好的），不要手工删改。

输入：data/clean/{daily,pool,fwd_returns}.parquet、data/raw/index、data/raw/futures.parquet、
      data/raw/profit/。不会读取 data/holdout（2026 年留出数据）。
输出：results/stage4/ 下的 stage4_dev_report.md、selection.json、monthly_dev.csv、
      importance.csv、training.csv、log.csv
"""

import argparse
import gc
import json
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
import factors_ml  # noqa: E402
import factors_stage2 as fs2  # noqa: E402
import factors_stage3 as fs3  # noqa: E402
import ml  # noqa: E402
import stage2  # noqa: E402
import stage3  # noqa: E402
from quality import md_table  # noqa: E402
from run_all import fmt  # noqa: E402
from run_stage3 import LAST_DEV_SIGNAL, STAGE2_SELECTED, git_version  # noqa: E402

NAMES = {"base": "7 因子等权（对照）", "L": "线性回归", "G": "LightGBM", "E": "两者平均"}


def append_log(path: Path, rows: list[dict]) -> int:
    new = pd.DataFrame(rows)
    log = pd.concat([pd.read_csv(path, encoding="utf-8-sig"), new]) if path.exists() else new
    log.to_csv(path, index=False, encoding="utf-8-sig")
    return log["时间"].nunique()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="第四轮研究：机器学习选股（开发区间）")
    p.add_argument("--clean-dir", type=Path, default=config.CLEAN_DIR)
    p.add_argument("--raw-dir", type=Path, default=config.RAW_DIR)
    p.add_argument("--out-dir", type=Path, default=config.RESULTS_DIR / "stage4")
    p.add_argument("--note", default="", help="这次运行改了什么，写进研究日志")
    args = p.parse_args(argv)
    import lightgbm  # 没装就在读数据之前报错
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    bench = config.MAIN_BENCH
    bm = config.BENCHMARKS[bench]

    print("读取数据 ...", flush=True)
    pool = pd.read_parquet(args.clean_dir / "pool.parquet")
    fwd = pd.read_parquet(args.clean_dir / "fwd_returns.parquet")
    for df in (pool, fwd):
        df["date"] = pd.to_datetime(df["date"])
        df["code"] = df["code"].astype("str")
    fwd["next_date"] = pd.to_datetime(fwd["next_date"])
    fwd["sell_date"] = pd.to_datetime(fwd["sell_date"])
    month_ends = sorted(pool["date"].unique())
    idx = stage2.load_index(args.raw_dir, bm["index"])
    d = factors_ml.load_daily(args.clean_dir)

    print("计算特征 ...", flush=True)
    fac = fs2.compute_all(d, month_ends)
    keys = pool[["date", "code", "mktcap"]].merge(d[["date", "code", "pbMRQ"]], on=["date", "code"],
                                                 how="left")
    fac = fac.merge(fs3.compute_financial_factors(fs3.load_reports(args.raw_dir), keys),
                    on=["date", "code"], how="outer", validate="one_to_one")
    fac = fac.merge(factors_ml.compute(d, month_ends), on=["date", "code"], how="outer",
                    validate="one_to_one")
    fac = fac.merge(stage2.stock_betas(d, idx, month_ends), on=["date", "code"], how="outer",
                    validate="one_to_one")
    del d, keys
    gc.collect()

    panel = evaluate.build_panel(pool, fwd, fac)
    panel = panel.merge(fwd[["date", "code", "sell_date"]], on=["date", "code"], how="left",
                        validate="one_to_one")
    panel = panel[panel["date"] <= LAST_DEV_SIGNAL].reset_index(drop=True)
    panel = stage2.add_membership(panel, stage2.rank_members(pool, *bm["rank"]))

    print(f"训练（特征表 {len(panel):,} 行，用时 {time.time() - t0:.0f} 秒）...", flush=True)
    pred, info, imp = ml.walk_forward(panel, ml.rank_features(panel))
    info.to_csv(out / "training.csv", index=False, encoding="utf-8-sig")
    imp.to_csv(out / "importance.csv", index=False, encoding="utf-8-sig")
    panel[["L", "G", "E"]] = pred

    # ---------------- 选股范围内：对市值取残差、选股、回测 ----------------
    sample = panel[panel["in_universe"]
                   & (panel["date"].dt.year >= config.ML_FIRST_TEST_YEAR)].reset_index(drop=True)
    sample = stage2.preprocess(sample, STAGE2_SELECTED + ["L", "G", "E"])
    scores = {"base": stage2.composite(sample, STAGE2_SELECTED),
              **{k: sample[k + "_n"] for k in ("L", "G", "E")}}
    idx_ret = stage2.index_period_returns(idx, month_ends)["idx_vwap"]
    legs = {k: stage3.hedge_leg(config.STAGE3_HEDGES[k], args.raw_dir, bench, month_ends)
            for k in config.ML_HEDGES}
    monthly, rows = {}, []
    for k, score in scores.items():
        sample["_s"] = score
        ic = evaluate.ic_summary(evaluate.monthly_ic(sample, "_s", config.MAIN_RET), 1)
        held = stage2.select_top(sample, score, config.TOP_N)
        port = backtest.run_portfolio(sample, held, config.MAIN_RET).set_index("date")
        excess = port["net"] - idx_ret.reindex(port.index)
        monthly[(k, "组合净")], monthly[(k, "超额")] = port["net"], excess
        h = sample.loc[held].groupby("date")["beta"].mean().reindex(port.index).fillna(1.0)
        ex = stage2.perf(excess)
        row = {"版本": k, "RankIC均值": ic["RankIC均值"], "RankIC_NW_t": ic["RankIC_NW_t"],
               "超额年化": ex["年化收益"], "超额夏普": ex["夏普"], "超额最大回撤": ex["最大回撤"],
               "差值t": np.nan if k == "base" else
               evaluate.nw_tstat(excess - monthly[("base", "超额")])}
        for hk, leg in legs.items():
            r = stage3.hedged_returns(port["net"], h, leg)
            monthly[(k, hk)] = r
            s = stage2.perf(r)
            row |= {f"{hk}对冲年化": s["年化收益"], f"{hk}对冲夏普": s["夏普"],
                    f"{hk}对冲最大回撤": s["最大回撤"]}
        row |= {"月均单边换手": float(port["sell"].iloc[1:].mean()), "月数": len(port)}
        rows.append(row)
    perf = pd.DataFrame(rows)
    chosen = ml.choose(perf.set_index("版本"))
    mon = pd.DataFrame(monthly)
    mon.columns = [f"{a}|{b}" for a, b in mon.columns]
    mon.index.name = "date"
    mon.to_csv(out / "monthly_dev.csv", encoding="utf-8-sig")
    (out / "selection.json").write_text(json.dumps(
        {"chosen": chosen, "use_holdout": chosen != "base", "features": ml.FEATURES,
         "lgb_params": config.ML_LGB_PARAMS, "seeds": config.ML_SEEDS, "top_n": config.TOP_N},
        ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------------- 自检、日志、报告 ----------------
    cover = panel.groupby("date")[ml.FEATURES].count().div(panel.groupby("date").size(), axis=0)
    low = (cover.iloc[24:] < 0.5).sum()          # 2019 年起，每个特征有几个月覆盖率不足一半
    empty = [f for f in ml.FEATURES if low[f] > 1]
    checks = [
        ("训练时没有用到未来收益", bool((info["最晚卖出日"] <= info["训练日"]).all()),
         f"各年训练样本最晚的卖出日都不晚于训练日，共训练 {len(info)} 次"),
        ("没有用到留出区间", bool(panel["date"].max() <= LAST_DEV_SIGNAL),
         f"最后信号月 {panel['date'].max():%Y-%m}（最后一个月没有下月收益，不计入绩效）"),
        ("每月都有期货收益", bool(mon.notna().all().all()), f"共 {len(mon)} 个月"),
        ("特征覆盖率", not empty, "2019 年起，覆盖率不足一半的月份数（允许 1 个月）："
         + ("，".join(f"{f} {low[f]}" for f in ml.FEATURES if low[f]) or "没有")),
        ("样本无重复 (date, code)", not panel.duplicated(["date", "code"]).any(), "")]
    now = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
    n_runs = append_log(out / "log.csv", [
        {"时间": now, "代码版本": git_version(), "说明": args.note, "版本": NAMES[r["版本"]],
         "RankIC均值": round(r["RankIC均值"], 5), "超额年化": round(r["超额年化"], 6),
         "超额夏普": round(r["超额夏普"], 4), "差值t": round(r["差值t"], 3),
         "H0对冲年化": round(r["H0对冲年化"], 6), "H0对冲夏普": round(r["H0对冲夏普"], 4),
         "H0对冲最大回撤": round(r["H0对冲最大回撤"], 6)} for r in rows])

    yearly = pd.DataFrame({NAMES[k]: backtest.yearly_returns(mon[f"{k}|超额"]) for k in scores})
    yearly.index.name = "年份"
    top = (imp.groupby("特征").agg(LightGBM增益占比=("LightGBM增益占比", "mean"),
                                  线性系数=("线性系数", "mean"))
           .sort_values("LightGBM增益占比", ascending=False).head(12).reset_index())
    ti = info.copy()
    for c in ("训练日", "训练起", "训练止", "验证止", "最晚卖出日"):
        ti[c] = ti[c].dt.strftime("%Y-%m-%d")
    for c in ("测试年", "训练行数", "验证行数"):
        ti[c] = ti[c].astype(str)
    lines = [
        "# 第四轮研究：机器学习选股，开发区间结果\n",
        "由 `python run_stage4.py` 生成，请勿手改。规则见 `docs/stage4_preregistration.md`。"
        "模型每年只用当时已知的数据训练，但特征清单是看过这段历史之后定的，所以不叫样本外。\n",
        f"- 信号月 {mon.index.min():%Y-%m} 至 {mon.index.max():%Y-%m}，共 {len(mon)} 个月；"
        f"训练用全部入池股票，选股在{bm['name']}近似成分股内。",
        f"- 本轮到目前为止运行过 {n_runs} 次（见 `log.csv`），每次 3 个模型。\n",
        "## 自检\n",
        md_table(pd.DataFrame([(a, "通过" if ok else "**失败**", c) for a, ok, c in checks],
                              columns=["检查", "结果", "说明"])),
        "\n## 结果\n", md_table(fmt(perf.assign(版本=perf["版本"].map(NAMES)))),
        f"\n按登记的规则选出：**{NAMES[chosen]}**。"
        + ("机器学习没有带来可靠的改进，不动用 2026 年留出数据。\n" if chosen == "base"
           else "可以动用 2026 年留出数据，只跑一次。\n"),
        "\n## 分年度超额收益\n",
        "按信号月所在年份，复合。\n",
        md_table(yearly.map(lambda v: f"{v:.2%}").reset_index().astype(str)),
        "\n## 训练记录\n", md_table(ti.assign(平均树数=ti["平均树数"].map("{:.0f}".format))),
        "\n## 最重要的 12 个特征（各年平均）\n",
        md_table(top.assign(LightGBM增益占比=top["LightGBM增益占比"].map("{:.1%}".format),
                            线性系数=top["线性系数"].map("{:+.3f}".format)))]
    (out / "stage4_dev_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"lightgbm {lightgbm.__version__}，用时 {time.time() - t0:.0f} 秒")
    return 0 if all(ok for _, ok, _ in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
