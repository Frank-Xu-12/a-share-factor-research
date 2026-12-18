"""第一阶段一键运行：因子 → IC 评估 → 分组回测 → 稳健性 → 未来函数对照实验 → 报告。

运行（在仓库根目录，先跑完 clean.py）：
    python run_all.py
    python run_all.py --clean-dir 其他目录 --out-dir 其他目录     # 测试时用

输入：data/clean/daily.parquet、pool.parquet、fwd_returns.parquet
输出（results/stage1/，上传 GitHub，数字可复算）：
    stage1_report.md        汇总报告（README 的结果部分从这里摘）
    ic_summary.csv          IC 汇总：每个因子 × 收益口径 × 实验
    ic_monthly_<因子>.csv    每月 IC、Rank IC、股票数
    perf_<因子>.csv          五组、基准、多空、多头超额的绩效指标
    monthly_<因子>.csv       每月各组合收益（净、毛）
    yearly_<因子>.csv        多空与多头超额的分年收益
    cost_sensitivity.csv    成本 0 / 1 / 2 倍时的多空与多头超额
    experiments.csv         稳健性与未来函数对照实验汇总
    nav_<因子>.png           净值图
"""

import argparse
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
import factors  # noqa: E402
from quality import md_table  # noqa: E402

FACTOR_LABEL = {"rev20": "20 日反转", "turn20": "20 日换手率"}


# ---------------------------------------------------------------------------
# 自检：抽样复算因子
# ---------------------------------------------------------------------------
def spot_check(d: pd.DataFrame, fac: pd.DataFrame, n: int = 30, seed: int = 0) -> tuple[bool, str]:
    """随机抽 n 个（月末，股票），不用宽表、直接在长表上按定义重算两个因子，和 factors.py 的结果比对。

    两条路径写法完全不同（一个是宽表 rolling，一个是逐只股票筛日期），结果一致才说明
    窗口的起止日、停牌处理、最少观测数都没有写错。
    """
    cal = np.sort(d["date"].unique())
    pos = {pd.Timestamp(x): i for i, x in enumerate(cal)}
    sample = fac.dropna(subset=["rev20", "turn20"]).sample(min(n, len(fac)), random_state=seed)
    sub = d[d["code"].isin(set(sample["code"]))]
    by_code = dict(tuple(sub.groupby("code", sort=False)))
    bad = []
    for _, row in sample.iterrows():
        s = by_code[row["code"]].set_index("date")
        i = pos[row["date"]]
        start, prev = cal[i - config.TURNOVER_WINDOW + 1], cal[i - config.REVERSAL_WINDOW]
        win = s.loc[(s.index >= start) & (s.index <= row["date"])]
        rev = -(s.loc[row["date"], "adj_close"] / s.loc[prev, "adj_close"] - 1)
        turn = win.loc[win["tradable"], "turn"].mean()
        # 容差 1e-6：pandas 的 rolling 是在整列上滑动累加/相减，会积累 1e-7 量级的相对浮点误差
        # （真实数据上实测 6e-8 ~ 2e-7）；窗口或停牌处理写错的误差是百分之几以上，远大于这个容差
        if not (np.isclose(rev, row["rev20"], rtol=1e-6, atol=1e-12)
                and np.isclose(turn, row["turn20"], rtol=1e-6, atol=1e-12)):
            bad.append(f"{row['date']:%Y-%m-%d} {row['code']}")
    return not bad, f"抽样 {len(sample)} 个，不一致 {len(bad)} 个 {bad[:3]}"


# ---------------------------------------------------------------------------
# 一组完整的评估（一个因子 × 一个收益口径 × 一个样本）
# ---------------------------------------------------------------------------
def evaluate_one(panel: pd.DataFrame, factor: str, ret_col: str, cost_mult: float = 1.0):
    direction = config.FACTOR_DIRECTION[factor]
    ic = evaluate.monthly_ic(panel, factor, ret_col)
    summ = evaluate.ic_summary(ic, direction)
    bt = backtest.group_backtest(panel, factor, ret_col, direction, cost_mult)
    return ic, summ, bt


def compact_row(summ: dict, bt: dict) -> dict:
    s = bt["series"]
    ls_g, ls = backtest.perf_stats(s["LS_gross"]), backtest.perf_stats(s["LS"])
    ex = backtest.perf_stats(s["long_excess"])
    return {
        "IC均值": summ["IC均值"], "RankIC均值": summ["RankIC均值"],
        "RankIC_IR年化": summ["RankIC_IR年化"], "RankIC_t": summ["RankIC_t"],
        "RankIC_NW_t": summ["RankIC_NW_t"], "RankIC胜率": summ["RankIC胜率"],
        "多空年化(毛)": ls_g["年化收益"], "多空年化(净)": ls["年化收益"], "多空夏普(净)": ls["夏普"],
        "多空最大回撤(净)": ls["最大回撤"], "多头超额年化(净)": ex["年化收益"],
        "多头超额夏普(净)": ex["夏普"],
    }


# ---------------------------------------------------------------------------
# 报告格式
# ---------------------------------------------------------------------------
PCT_KEYS = ("均值", "标准差", "胜率", "年化", "回撤", "波动", "换手", "收益", "超额")
NOT_PCT = ("IR", "_t", "夏普", "倍数")


def fmt(df: pd.DataFrame) -> pd.DataFrame:
    """百分比类的列显示成 x.xx%，其他数字保留 3 位小数。"""
    out = df.copy()
    for c in out.columns:
        if not pd.api.types.is_numeric_dtype(out[c]) or pd.api.types.is_bool_dtype(out[c]):
            continue
        if c in ("月数", "持股数", "平均股票数"):
            out[c] = out[c].map(lambda v: "" if pd.isna(v) else f"{v:.0f}")
        elif any(k in str(c) for k in PCT_KEYS) and not any(k in str(c) for k in NOT_PCT):
            out[c] = out[c].map(lambda v: "" if pd.isna(v) else f"{v:.2%}")
        else:
            out[c] = out[c].map(lambda v: "" if pd.isna(v) else f"{v:.3f}")
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="第一阶段：因子、评估、回测")
    parser.add_argument("--clean-dir", type=Path, default=config.CLEAN_DIR)
    parser.add_argument("--out-dir", type=Path, default=config.RESULTS_DIR / "stage1")
    args = parser.parse_args(argv)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print(f"读取 {args.clean_dir} ...")
    pool = pd.read_parquet(args.clean_dir / "pool.parquet")
    fwd = pd.read_parquet(args.clean_dir / "fwd_returns.parquet")
    for df in (pool, fwd):
        df["date"] = pd.to_datetime(df["date"])
        df["code"] = df["code"].astype("str")
    fwd["next_date"] = pd.to_datetime(fwd["next_date"])
    d = factors.load_daily(args.clean_dir)
    month_ends = sorted(pool["date"].unique())

    print("计算因子 ...")
    fac = factors.compute_factors(d, month_ends)
    fac_lead = factors.compute_factors(d, month_ends, lead=1)   # 对照实验：多看一天
    spot_ok, spot_text = spot_check(d, fac)
    del d

    panel = evaluate.build_panel(pool, fwd, fac)
    panel_lead = evaluate.build_panel(pool, fwd, fac_lead)
    # 对照实验：幸存者偏差。只保留样本最后一天仍在市的股票（= 用"今天的股票列表"回测）
    last = pool["date"].max()
    survivors = set(pool.loc[pool["date"] == last, "code"])
    panel_surv = panel[panel["code"].isin(survivors)].copy()

    checks = [("抽样复算因子", spot_ok, spot_text)]
    dup = int(panel.duplicated(["date", "code"]).sum())
    checks.append(("评估样本无重复 (date, code)", dup == 0, f"重复 {dup} 行"))

    main_ret = config.MAIN_RET
    ic_rows, exp_rows, cost_rows, perf_tables, yearly_tables = [], [], [], {}, {}
    for fname in factors.FACTOR_NAMES:
        print(f"评估 {fname} ...")
        ic, summ, bt = evaluate_one(panel, fname, main_ret)
        ic.to_csv(out / f"ic_monthly_{fname}.csv", index=False, encoding="utf-8-sig")
        ic_rows.append({"因子": fname, "收益口径": main_ret, "样本": "主结果", **summ})

        s = bt["series"]
        s.to_csv(out / f"monthly_{fname}.csv", encoding="utf-8-sig")
        rows = []
        for k in range(1, config.N_GROUPS + 1):
            g = bt["groups"][k]
            rows.append({"组合": f"G{k}", **backtest.perf_stats(s[f"G{k}"]),
                         "毛年化收益": backtest.perf_stats(s[f"G{k}_gross"])["年化收益"],
                         "月均单边换手": float(g["sell"].iloc[1:].mean()),
                         "持股数": float(g["n"].mean())})
        rows.append({"组合": "基准(入池等权,毛)", **backtest.perf_stats(s["bench"])})
        top, bot = s.attrs["top"], s.attrs["bottom"]
        rows.append({"组合": f"多空 G{top}-G{bot}(毛)", **backtest.perf_stats(s["LS_gross"])})
        rows.append({"组合": f"多空 G{top}-G{bot}(净)", **backtest.perf_stats(s["LS"])})
        rows.append({"组合": f"多头超额 G{top}-基准(净)", **backtest.perf_stats(s["long_excess"])})
        perf = pd.DataFrame(rows)
        perf.to_csv(out / f"perf_{fname}.csv", index=False, encoding="utf-8-sig")
        perf_tables[fname] = perf
        yearly = pd.DataFrame({"多空收益(净)": backtest.yearly_returns(s["LS"]),
                               "多头超额(净)": backtest.yearly_returns(s["long_excess"]),
                               "基准收益(毛)": backtest.yearly_returns(s["bench"])})
        yearly.index.name = "年份"
        yearly.to_csv(out / f"yearly_{fname}.csv", encoding="utf-8-sig")
        yearly_tables[fname] = yearly
        backtest.plot_nav(s, fname, out / f"nav_{fname}.png")

        # 自检：多空 = 两组之差
        ls_ok = np.allclose(s["LS_gross"], s[f"G{top}_gross"] - s[f"G{bot}_gross"])
        checks.append((f"{fname} 多空 = G{top} − G{bot}", bool(ls_ok), ""))

        exp_rows.append({"因子": fname, "实验": "主结果（次日均价成交）", **compact_row(summ, bt)})
        for m in config.COST_MULTIPLIERS:
            _, _, btc = (None, None, bt) if m == 1.0 else evaluate_one(panel, fname, main_ret, m)
            sc = btc["series"]
            cost_rows.append({"因子": fname, "成本倍数": m,
                              **{f"多空{k}": v for k, v in backtest.perf_stats(sc["LS"]).items()
                                 if k in ("年化收益", "夏普", "最大回撤")},
                              **{f"多头超额{k}": v for k, v in
                                 backtest.perf_stats(sc["long_excess"]).items()
                                 if k in ("年化收益", "夏普")}})
        for rc, name in (("ret_close", "对照：月末收盘价成交"),
                         ("ret_vwap_d50", "稳健性：退市股再打五折")):
            if rc not in panel.columns:
                continue
            ic2, summ2, bt2 = evaluate_one(panel, fname, rc)
            ic_rows.append({"因子": fname, "收益口径": rc, "样本": "主结果", **summ2})
            exp_rows.append({"因子": fname, "实验": name, **compact_row(summ2, bt2)})
        for pnl, name in ((panel_lead, "未来函数：因子多看 1 天（用到 t+1 收盘）"),
                          (panel_surv, "幸存者偏差：只用样本末仍在市的股票")):
            ic3, summ3, bt3 = evaluate_one(pnl, fname, main_ret)
            ic_rows.append({"因子": fname, "收益口径": main_ret, "样本": name, **summ3})
            exp_rows.append({"因子": fname, "实验": name, **compact_row(summ3, bt3)})

    ic_sum = pd.DataFrame(ic_rows)
    exps = pd.DataFrame(exp_rows)
    costs = pd.DataFrame(cost_rows)
    ic_sum.to_csv(out / "ic_summary.csv", index=False, encoding="utf-8-sig")
    exps.to_csv(out / "experiments.csv", index=False, encoding="utf-8-sig")
    costs.to_csv(out / "cost_sensitivity.csv", index=False, encoding="utf-8-sig")
    corr = evaluate.factor_corr(panel, "rev20", "turn20")

    # ---------------- 报告 ----------------
    n_pool = panel.groupby("date").size()
    n_eval = panel.dropna(subset=[main_ret, "rev20"]).groupby("date").size()
    main_ic = ic_sum[ic_sum["样本"] == "主结果"].copy()
    main_ic = main_ic[main_ic["收益口径"] == main_ret]
    show_ic = main_ic[["因子", "IC均值", "IC_IR年化", "IC_t", "RankIC均值", "RankIC标准差",
                       "RankIC_IR", "RankIC_IR年化", "RankIC_t", "RankIC_NW_t", "RankIC胜率",
                       "月数", "平均股票数"]]
    lines = [
        "# 第一阶段结果：20 日反转与 20 日换手率\n",
        "由 `python run_all.py` 生成，请勿手改。\n",
        "## 样本\n",
        f"- 调仓：{len(n_pool)} 个月（{n_pool.index.min():%Y-%m} 至 {n_pool.index.max():%Y-%m} 的月末），"
        "每月末收盘后算因子，次日按成交均价买入，下个月末的次日按成交均价卖出。"
        f"均价口径有收益的是其中 {n_eval.size} 个月（最后一期的卖出日在样本之后，"
        "均价口径没有收益，只有收盘价口径有）。",
        f"- 股票池：每月平均入池 {n_pool.mean():.0f} 只（剔除规则见 `results/clean/clean_report.md`），"
        f"因子和下月收益都不缺失的平均 {n_eval.mean():.0f} 只。",
        f"- 两个因子截面 Rank 相关的月均值：{corr:.3f}。",
        f"- 交易成本：买卖各 {config.COST_PER_SIDE:.2%}（佣金加滑点），卖出另收印花税 "
        f"{config.STAMP_DUTY:.2%}（{config.STAMP_DUTY_CUT_DATE} 起 {config.STAMP_DUTY_NEW:.2%}）。",
        f"- 因子预期方向（事先按文献定好）：{config.FACTOR_DIRECTION}。\n",
        "## 自检\n",
        md_table(pd.DataFrame([(a, "通过" if ok else "**失败**", c) for a, ok, c in checks],
                              columns=["检查", "结果", "说明"])),
        "## IC（主结果：次日均价成交）\n",
        "IC 是因子与下月收益的截面相关系数，正值表示因子值越大下月收益越高。"
        "胜率是 IC 符号与预期方向一致的月份占比。NW_t 是 Newey-West t 值。\n",
        md_table(fmt(show_ic)),
    ]
    for fname in factors.FACTOR_NAMES:
        lines += [
            f"## {FACTOR_LABEL[fname]}（{fname}）分组回测\n",
            f"G1 因子值最小，G{config.N_GROUPS} 最大。收益已扣成本（除注明“毛”的行）。"
            "月均单边换手 = 每月卖出占组合的比例。\n",
            md_table(fmt(perf_tables[fname])),
            f"![nav_{fname}](nav_{fname}.png)\n",
            "分年收益：\n",
            md_table(fmt(yearly_tables[fname].reset_index().astype({"年份": "str"}))),
        ]
    lines += [
        "## 交易成本敏感性\n",
        md_table(fmt(costs)),
        "## 稳健性与未来函数对照实验\n",
        "同一套代码，只改一处：\n",
        "- **月末收盘价成交**：学术论文常用，但信号用的就是这个收盘价，实盘做不到；",
        "- **退市股再打五折**：持有期内退市的股票，在最后交易日价格上再打五折；",
        "- **因子多看 1 天**：因子窗口的最后一天从 t 改成 t+1，只差一天的未来函数；",
        "- **只用样本末仍在市的股票**：等于用今天的股票列表回测过去，丢掉了中途退市的股票。\n",
        md_table(fmt(exps)),
    ]
    (out / "stage1_report.md").write_text("\n".join(lines), encoding="utf-8")

    for name, ok, note in checks:
        print(f"[{'通过' if ok else '失败'}] {name}：{note}")
    print(md_table(fmt(show_ic)))
    print(md_table(fmt(exps)))
    print(f"\n报告：{out / 'stage1_report.md'}（用时 {time.time() - t0:.0f} 秒）")
    return 0 if all(ok for _, ok, _ in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
