"""第五轮一键运行（只在开发区间上跑）：多资产风险平价（A）、股指期货跨期价差（B）、合成（C）。

规则事先登记在 docs/stage5_preregistration.md。先下载数据：python src/download_multi_asset.py
运行（仓库根目录）：
    python run_stage5.py --note "第一次运行"
每次运行都会在 results/stage5/log.csv 追加记录（包括效果不好的），不要手工删改。

输入：data/raw/{index,multi}/、data/raw/futures.parquet、results/stage3/monthly_dev.csv
      （第二阶段原版选股组合的月收益，由 run_stage3.py 生成）。不使用 2026 年数据。
输出：results/stage5/ 下的 stage5_dev_report.md、selection.json、monthly_dev.csv、
      daily_dev.csv、weights.csv、log.csv
"""

import argparse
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
import multi_asset as ma  # noqa: E402
import spread  # noqa: E402
import stage2  # noqa: E402
import stage3  # noqa: E402
from quality import md_table  # noqa: E402
from run_all import fmt  # noqa: E402
from run_stage3 import LAST_DEV_SIGNAL, git_version  # noqa: E402

FIRST_SIGNAL, LAST_DAY = pd.Timestamp("2017-01-01"), pd.Timestamp("2025-12-31")
STOCK_COL = "第二阶段原版（对照）|组合净"
NAMES = {"A1": "风险平价，股票=指数", "A2": "风险平价，股票=IM 多头", "A3": "风险平价，股票=选股组合",
         "B1": "价差，按贴水深浅选", "B2": "价差，固定近多远空", "C1": "A 与 B 合成"}
ANN = np.sqrt(12)


def series(path: Path, col: str, cal: pd.DatetimeIndex) -> pd.Series:
    """读一列价格，对齐到 A 股交易日；个别缺失的日子沿用前一天，变动并入下一天。"""
    df = pd.read_parquet(path)
    s = pd.Series(pd.to_numeric(df[col], errors="coerce").to_numpy(), index=pd.to_datetime(df["date"]))
    return s.sort_index().reindex(cal, method="ffill")


def summary(key: str, r: pd.Series, excess: pd.Series) -> dict:
    """excess：用来算夏普的序列（A 扣无风险利率，B 不扣）。"""
    s = stage2.perf(r)
    return {"版本": key, "年化收益": s["年化收益"], "年化波动": float(r.std(ddof=1) * ANN),
            "夏普": float(excess.mean() / excess.std(ddof=1) * ANN), "最大回撤": s["最大回撤"],
            "NW_t": evaluate.nw_tstat(excess), "月胜率": float((r > 0).mean()), "月数": len(r)}


def choose(table: pd.DataFrame, base: str, others: list[str], check_mdd: bool) -> str:
    """others 里夏普比 base 高 S5_MIN_SHARPE_GAIN 以上（且回撤不更深）的，取夏普最高的；没有就用 base。"""
    ok = [k for k in others
          if table.at[k, "夏普"] >= table.at[base, "夏普"] + config.S5_MIN_SHARPE_GAIN
          and (not check_mdd or table.at[k, "最大回撤"] >= table.at[base, "最大回撤"])]
    return max(ok, key=lambda k: table.at[k, "夏普"]) if ok else base


def load_a(raw: Path, stage3_csv: Path):
    """A 需要的全部输入：交易日、月末、持有期、日收益、三种股票部分的月收益、国债净价、无风险利率。"""
    m = raw / "multi"
    idx = stage2.load_index(raw, config.BENCHMARKS["zz1000"]["index"])
    idx = idx[idx["date"] <= LAST_DAY]
    cal = pd.DatetimeIndex(idx["date"])
    me = cal.to_series().groupby(cal.to_period("M")).max()
    me = pd.DatetimeIndex(me[(me >= FIRST_SIGNAL) & (me <= LAST_DEV_SIGNAL)])
    periods = pd.DataFrame({"b": [ma.next_day(cal, t) for t in me[:-1]],
                            "s": [ma.next_day(cal, t) for t in me[1:]]}, index=me[:-1])
    com = pd.concat([pd.read_parquet(f) for f in sorted((m / "commodity").glob("*.parquet"))])
    com["v"] = com["symbol"].str[:-4]
    parts, held = {}, {}
    for v in config.S5_COMMODITIES:
        parts[v], held[v] = ma.commodity_returns(com[com["v"] == v].drop(columns="v"), cal)
    total, clean = series(m / "bond.parquet", "total", cal), series(m / "bond.parquet", "clean", cal)
    daily = pd.DataFrame({
        "equity": idx.set_index("date")["close"].pct_change(),
        "bond": total.pct_change(), "gold": series(m / "gold.parquet", "close", cal).pct_change(),
        "commodity": pd.DataFrame(parts).mean(axis=1, skipna=False)})
    r = ma.period_returns(daily.fillna(0.0), periods)
    clean_r = ma.period_returns(clean.pct_change().fillna(0.0).to_frame("clean"), periods)["clean"]
    csv = pd.read_csv(stage3_csv, encoding="utf-8-sig", index_col=0, parse_dates=True)
    equity = {"A1": stage2.index_period_returns(idx, me)["idx_vwap"],
              "A2": stage3.hedge_leg(config.STAGE3_HEDGES["H0"], raw, "zz1000", me)["fut"],
              "A3": csv[STOCK_COL]}
    y1 = series(m / "rf.parquet", "y1", cal)
    rf = y1.loc[periods.index] * (periods["s"] - periods["b"]).dt.days / 365
    return cal, me, periods, daily, r, equity, clean_r, rf, pd.DataFrame(held), pd.DataFrame(parts)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="第五轮研究：多资产风险平价与跨期价差（开发区间）")
    p.add_argument("--raw-dir", type=Path, default=config.RAW_DIR)
    p.add_argument("--stage3-csv", type=Path, default=config.RESULTS_DIR / "stage3" / "monthly_dev.csv")
    p.add_argument("--out-dir", type=Path, default=config.RESULTS_DIR / "stage5")
    p.add_argument("--note", default="", help="这次运行改了什么，写进研究日志")
    args = p.parse_args(argv)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # ---------------- A ----------------
    print("策略 A：风险平价 ...", flush=True)
    cal, me, periods, daily, r, equity, clean_r, rf, held, parts = load_a(args.raw_dir, args.stage3_csv)
    w, rp_err = ma.weights(daily, periods.index)
    cost_key = {"A1": "equity_index", "A2": "future", "A3": "equity_stock"}
    a = {k: ma.combine(w, r.assign(equity=equity[k].reindex(w.index)), cost_key[k]) for k in equity}
    a1_daily = ma.daily_nav(w, daily, periods, a["A1"]["cost"])
    monthly = {k: v["net"] for k, v in a.items()}
    rows = [summary(k, monthly[k], monthly[k] - rf) for k in ("A1", "A2", "A3")]

    # ---------------- B ----------------
    print("策略 B：跨期价差 ...", flush=True)
    fut = pd.concat([pd.read_parquet(args.raw_dir / "futures.parquet"),
                     pd.read_parquet(args.raw_dir / "multi" / "ih.parquet")], ignore_index=True)
    fut = fut[pd.to_datetime(fut["date"]) <= LAST_DEV_SIGNAL]
    days = cal[(cal >= FIRST_SIGNAL) & (cal <= LAST_DEV_SIGNAL)]
    legs, cap_rows, by_var = {}, [], []
    for rule in ("B1", "B2"):
        for v, code in config.S5_SPREAD_INDEX.items():
            f = fut[fut["variety"] == v]
            spot = stage2.load_index(args.raw_dir, code).set_index("date")["close"]
            tab = spread.basis_table(f, spot)
            sig = spread.signals(tab, rule)
            for c in config.S5_SPREAD_COSTS:
                legs[(rule, c, v)] = spread.backtest(f, sig, cal[cal <= LAST_DEV_SIGNAL], c).reindex(days)
            x = legs[(rule, config.S5_SPREAD_COSTS[0], v)]
            mon = (1 + x["net"].dropna()).groupby(x["net"].dropna().index.to_period("M")).prod() - 1
            s = summary(f"{rule} {v}", mon, mon)
            by_var.append({**s, "年均成交次数": float(x["trades"].mean() * 252)})
            q = spread.capacity(tab, sig, config.S5_MULTIPLIER[v])
            cap_rows.append({"版本": rule, "品种": v, "较小一腿日成交额中位数（亿元）": q.median() / 1e8,
                             "最差 10% 日子（亿元）": q.quantile(0.1) / 1e8})
    b_daily = {(rule, c): pd.DataFrame({v: legs[(rule, c, v)]["net"] for v in config.S5_SPREAD_INDEX})
               .mean(axis=1) for rule in ("B1", "B2") for c in config.S5_SPREAD_COSTS}
    main_c = config.S5_SPREAD_COSTS[0]
    sens = []
    for (rule, c), x in b_daily.items():
        mon = (1 + x).groupby(x.index.to_period("M")).prod() - 1
        s = summary(rule, mon, mon)
        s["最大回撤"] = backtest.max_drawdown(x)                # B 用日度回撤
        sens.append({"版本": rule, "单边成本": f"{c:.2%}", "年化收益": s["年化收益"], "夏普": s["夏普"]})
        if c == main_c:
            rows.append(s)
            # 和 A 对齐到同样的持有期（b 收盘到 s 收盘），供 C1 和月度表使用
            monthly[rule] = ma.period_returns(x.reindex(cal).fillna(0.0).to_frame("x"),
                                              periods[periods["s"] <= days[-1]])["x"]

    # ---------------- 取舍与 C1 ----------------
    table = pd.DataFrame(rows).set_index("版本")
    sel_a = choose(table, "A1", ["A2", "A3"], check_mdd=True)
    sel_b = choose(table, "B2", ["B1"], check_mdd=False)
    xa, xb = a1_daily, b_daily[(sel_b, main_c)]
    wa = {}
    for t in monthly[sel_b].index:
        pa, pb = xa.loc[:t].iloc[-config.S5_COV_WINDOW:], xb.loc[:t].iloc[-config.S5_COV_WINDOW:]
        if min(len(pa), len(pb)) == config.S5_COV_WINDOW:
            wa[t] = (1 / pa.std()) / (1 / pa.std() + 1 / pb.std())
    wa = pd.Series(wa)
    # 两部分之间调权重的成本：A 按 0.05%，B 两条腿各 0.02%；第一个月从零建仓
    shift = wa.diff().abs().fillna(1.0) * (config.S5_COST["equity_index"] + 2 * main_c)
    ra, rb = monthly[sel_a].reindex(wa.index), monthly[sel_b].reindex(wa.index)
    monthly["C1"] = wa * ra + (1 - wa) * rb - shift
    c_ex = wa * (ra - rf.reindex(wa.index)) + (1 - wa) * rb - shift
    table.loc["C1"] = pd.Series(summary("C1", monthly["C1"], c_ex))
    table["达标"] = np.where((table["夏普"] > config.S5_TARGET_SHARPE)
                           & (table["最大回撤"] >= -config.S5_TARGET_MDD), "是", "否")

    # ---------------- 登记要求的拆分 ----------------
    contrib = w * r.assign(equity=equity["A1"].reindex(w.index))
    split = pd.DataFrame({"股票（指数）": contrib["equity"], "国债：票息": w["bond"] * (r["bond"] - clean_r),
                          "国债：价格": w["bond"] * clean_r, "黄金": contrib["gold"],
                          "商品": contrib["commodity"], "成本": -a["A1"]["cost"]}).mean() * 12
    split = pd.DataFrame({"来源": split.index, "平均每年贡献": split.to_numpy(),
                          "平均权重": [w["equity"].mean(), w["bond"].mean(), np.nan, w["gold"].mean(),
                                    w["commodity"].mean(), np.nan]})
    bond_cut = float(r["bond"].mean() - config.S5_BOND_NOW / 12)
    scen = []
    for k in ("A1", "A2", "A3"):
        x = monthly[k] - w["bond"] * bond_cut
        s = stage2.perf(x)
        scen.append({"版本": k, "原年化收益": table.at[k, "年化收益"], "国债改 1.5% 后年化收益": s["年化收益"],
                     "原夏普（不扣无风险）": stage2.perf(monthly[k])["夏普"], "改后夏普（不扣无风险）": s["夏普"],
                     "改后最大回撤": s["最大回撤"]})
    diff = pd.DataFrame([{"比较": n, "平均每年差额": float(d.mean() * 12), "NW_t": evaluate.nw_tstat(d)}
                         for n, d in (("A2 − A1（贴水）", monthly["A2"] - monthly["A1"]),
                                      ("A3 − A1（选股）", monthly["A3"] - monthly["A1"]))])

    # ---------------- 输出 ----------------
    mon = pd.DataFrame(monthly)
    mon.index.name = "date"
    mon.to_csv(out / "monthly_dev.csv", encoding="utf-8-sig")
    w.rename_axis("date").to_csv(out / "weights.csv", encoding="utf-8-sig")
    pd.DataFrame({"A1": a1_daily, "B1": b_daily[("B1", main_c)], "B2": b_daily[("B2", main_c)]}) \
        .rename_axis("date").to_csv(out / "daily_dev.csv", encoding="utf-8-sig")
    (out / "selection.json").write_text(json.dumps(
        {"A": sel_a, "B": sel_b, "passed": [k for k in table.index if table.at[k, "达标"] == "是"]},
        ensure_ascii=False, indent=2), encoding="utf-8")
    stage3_dates = equity["A3"].index
    holes = int(parts.loc[days[0]:].isna().sum().sum())
    jumps = {v: int((parts[v].loc[days[0]:].abs() > 0.12).sum()) for v in parts}
    n_roll = {v: int((held[v] != held[v].shift(1)).loc[days[0]:].sum()) for v in held}
    checks = [
        ("各资产风险贡献相等", rp_err < 1e-6, f"偏离 1/4 的最大值 {rp_err:.1e}"),
        ("权重非负且合计 100%", bool((w > 0).all().all() and np.allclose(w.sum(axis=1), 1)), f"{len(w)} 个月"),
        ("月末与第三轮一致", bool(stage3_dates.equals(w.index)), f"{len(stage3_dates)} 个月"),
        ("各版本没有缺失月份", bool(mon[["A1", "A2", "A3"]].notna().all().all()), ""),
        ("商品日收益完整、没有异常跳变", holes == 0 and not any(jumps.values()),
         f"缺失 {holes} 天；超过 12% 的天数 {jumps}；换月次数 {n_roll}"),
        ("没有用到 2026 年数据", bool(max(periods["s"].max(), days[-1]) <= LAST_DAY),
         f"最后一天 {periods['s'].max():%Y-%m-%d}")]
    now = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
    log = table.rename(index=NAMES).rename_axis("版本").reset_index()[
        ["版本", "年化收益", "夏普", "最大回撤", "达标"]].round(6)
    log.insert(0, "时间", now)
    log.insert(1, "代码版本", git_version())
    log.insert(2, "说明", args.note)
    path = out / "log.csv"
    if path.exists():
        log = pd.concat([pd.read_csv(path, encoding="utf-8-sig"), log])
    log.to_csv(path, index=False, encoding="utf-8-sig")

    yearly = pd.DataFrame({k: backtest.yearly_returns(mon[k].dropna()) for k in mon})
    yearly.index.name = "年份"
    src = pd.read_parquet(args.raw_dir / "multi" / "bond.parquet")["source"].iloc[0]
    show = table.reset_index()
    show.insert(1, "内容", show["版本"].map(NAMES))
    pct = lambda df: df.map(lambda v: "" if pd.isna(v) else f"{v:.2%}")  # noqa: E731
    split_s, scen_d, diff_d = split.copy(), pd.DataFrame(scen), diff.copy()
    split_s[["平均每年贡献", "平均权重"]] = pct(split_s[["平均每年贡献", "平均权重"]])
    for df, keys in ((scen_d, ("收益", "回撤")), (diff_d, ("差额",))):
        for c in df.columns[1:]:
            df[c] = df[c].map(("{:.2%}" if any(k in c for k in keys) else "{:.3f}").format)
    sens_d = pd.DataFrame(sens).assign(年化收益=lambda z: z["年化收益"].map("{:.2%}".format),
                                       夏普=lambda z: z["夏普"].map("{:.3f}".format))
    lines = [
        "# 第五轮研究：多资产风险平价与跨期价差，开发区间结果\n",
        "由 `python run_stage5.py` 生成，请勿手改。规则见 `docs/stage5_preregistration.md`。"
        "这段行情已经反复看过，所以不叫样本外。\n",
        f"- A：信号月 {w.index[0]:%Y-%m} 至 {w.index[-1]:%Y-%m}，共 {len(w)} 个月；国债用{src}。",
        f"- B：{days[0]:%Y-%m-%d} 至 {days[-1]:%Y-%m-%d} 逐日计算，按自然月汇总。"
        f"C1 从 {wa.index[0]:%Y-%m} 开始。",
        f"- A1 按日计算的最大回撤：{backtest.max_drawdown(a1_daily):.2%}。",
        f"- 本轮到目前为止运行过 {log['时间'].nunique()} 次，每次 6 个版本。\n",
        "## 自检\n",
        md_table(pd.DataFrame([(x, "通过" if ok else "**失败**", c) for x, ok, c in checks],
                              columns=["检查", "结果", "说明"])),
        "\n## 结果\n",
        "夏普：A 扣除一年期国债利率，B 不扣（不占用本金）。最大回撤：A、C1 按月，B 按日。\n",
        md_table(fmt(show)),
        f"\n按登记的规则选出：A 用 **{sel_a}**，B 用 **{sel_b}**。合格标准是夏普大于 1、最大回撤不超过 15%；"
        f"达标的版本：**{'、'.join(k for k in table.index if table.at[k, '达标'] == '是') or '无'}**。\n",
        "\n## A1 的收益从哪里来\n", md_table(split_s),
        "\n## 国债平均收益改成每年 1.5% 之后\n", md_table(scen_d),
        "\n## 贴水和选股各贡献多少\n", md_table(diff_d),
        "\n## 分年度收益\n", md_table(pct(yearly).reset_index().astype(str)),
        "\n## B：分品种\n", md_table(fmt(pd.DataFrame(by_var))),
        "\n## B：成本敏感性\n", md_table(sens_d),
        "\n## B：成交额\n", md_table(pd.DataFrame(cap_rows).round(2))]
    (out / "stage5_dev_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"用时 {time.time() - t0:.0f} 秒")
    return 0 if all(ok for _, ok, _ in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
