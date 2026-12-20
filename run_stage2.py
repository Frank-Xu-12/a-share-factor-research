"""第二阶段一键运行：指数区间内的多因子选股 + 股指期货对冲。

两个版本（config.BENCHMARKS）：--bench zz1000（中证1000 区间 + IM，主版本）、--bench zz500（中证500 + IC）。
每个版本分两步运行，中间提交一次 git，提交记录就是"样本外结果出来之前方法已经定死"的证据：

    python run_stage2.py --phase is --bench zz1000    # 只用样本内（信号月 <= config.IS_END）：
                                                      #   单因子报告、按事先规则选因子、样本内策略与对照实验，
                                                      #   写 results/stage2/zz1000/selection.json
    python run_stage2.py --phase is --bench zz500
    git add results/stage2 && git commit -m "第二阶段样本内结果与因子取舍"
    python run_stage2.py --phase oos --bench zz1000   # 读 selection.json 并核对，全样本跑一次
    python run_stage2.py --phase oos --bench zz500

输入：data/clean/{daily,pool,fwd_returns}.parquet（clean.py，pool 需含总市值）、
      data/raw/index/<指数>.parquet、data/raw/futures.parquet（download_akshare.py）、
      data/raw/profit/（download_shares.py，只用于 EP 时点检查）
输出：results/stage2/<版本>/（上传 GitHub，数字可复算）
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
import factors_stage2 as fs2  # noqa: E402
import stage2  # noqa: E402
from quality import md_table  # noqa: E402
from run_all import fmt  # noqa: E402

LABEL = {"turn20": "20 日换手率", "rev20": "20 日反转", "abturn": "异常换手率",
         "vol20": "20 日波动率", "illiq": "Amihud 非流动性", "ep": "盈利收益率 EP",
         "bp": "账面市值比 BP", "size": "流通市值（对数）"}


# ---------------------------------------------------------------------------
# 自检与诊断
# ---------------------------------------------------------------------------
def spot_check(d: pd.DataFrame, fac: pd.DataFrame, n: int = 30, seed: int = 0):
    """随机抽 n 个（月末, 股票），在长表上逐只按定义重算新因子，和宽表 rolling 的结果比对。"""
    cal = np.sort(d["date"].unique())
    pos = {pd.Timestamp(x): i for i, x in enumerate(cal)}
    cols = ["abturn", "vol20", "illiq", "ep", "bp", "size"]
    sample = fac.dropna(subset=cols).sample(min(n, len(fac.dropna(subset=cols))), random_state=seed)
    by_code = dict(tuple(d[d["code"].isin(set(sample["code"]))].groupby("code", sort=False)))
    bad = []
    for _, row in sample.iterrows():
        s = by_code[row["code"]].set_index("date")
        i = pos[row["date"]]
        w20 = s.loc[(s.index >= cal[i - 19]) & (s.index <= row["date"])]
        w250 = s.loc[(s.index >= cal[max(i - config.ABTURN_LONG_WINDOW + 1, 0)])
                     & (s.index <= row["date"])]
        t20, t250 = w20[w20["tradable"]], w250[w250["tradable"]]
        ok_amt = t20[t20["amount"] > 0]
        exp = {
            "abturn": t20["turn"].mean() / t250["turn"].mean(),
            "vol20": t20["ret"].std(ddof=1),
            "illiq": (ok_amt["ret"].abs() / (ok_amt["amount"] / 1e8)).mean(),
            "ep": 1 / s.loc[row["date"], "peTTM"],
            "bp": 1 / s.loc[row["date"], "pbMRQ"],
            "size": np.log(s.loc[row["date"], "close"] * w20["float_shares_est"].dropna().median()),
        }
        if not all(np.isclose(exp[c], row[c], rtol=1e-6, atol=1e-12) for c in cols):
            bad.append(f"{row['date']:%Y-%m-%d} {row['code']}")
    return not bad, f"抽样 {len(sample)} 个，不一致 {len(bad)} 个 {bad[:3]}"


def ep_pit_check(sample: pd.DataFrame, daily: pd.DataFrame, raw_dir: Path) -> str:
    """BaoStock 的 peTTM 是否按财报公告日更新（时点正确）？

    对每个样本 (t, 股票) 找两份财报：A = 公告日 <= t 的最新一期（时点正确）；
    B = 报告期 <= t 的最新一期，不管公告没有（含未来信息）。A、B 不同的行才有区分度
    （比如 4 月底时，一季报的报告期已过但很多公司还没公布）。在这些行上比较
    1/peTTM 离 A 的 epsTTM/close 近还是离 B 的近。A 更近的比例高，说明 peTTM 时点正确。
    """
    files = sorted((raw_dir / "profit").glob("*.parquet"))
    if not files:
        return "没有 data/raw/profit，跳过。"
    pr = pd.concat([pd.read_parquet(f, columns=["code", "pubDate", "statDate", "epsTTM"])
                    for f in files], ignore_index=True)
    pr["code"] = pr["code"].astype("str")
    pr["pub"] = pd.to_datetime(pr["pubDate"], errors="coerce")
    pr["stat"] = pd.to_datetime(pr["statDate"], errors="coerce")
    pr["eps"] = pd.to_numeric(pr["epsTTM"], errors="coerce")
    pr = pr.dropna(subset=["pub", "stat", "eps"])
    px = daily[["date", "code", "close", "peTTM"]]
    s = sample[["date", "code"]].merge(px, on=["date", "code"], how="left")
    s = s[s["peTTM"].notna() & (s["close"] > 0)].sort_values("date")

    def latest(by: str) -> pd.DataFrame:
        r = pr.assign(key=pr[by])[["code", "key", "stat", "eps"]].sort_values("key")
        m = pd.merge_asof(s, r, left_on="date", right_on="key", by="code", direction="backward")
        return m[["stat", "eps"]]

    a, b = latest("pub"), latest("stat")
    disc = (a["stat"] != b["stat"]).to_numpy() & a["eps"].notna().to_numpy() & \
        b["eps"].notna().to_numpy()
    ep_bs = 1 / s["peTTM"].to_numpy()
    ep_a = a["eps"].to_numpy() / s["close"].to_numpy()
    ep_b = b["eps"].to_numpy() / s["close"].to_numpy()
    da, db = np.abs(ep_bs - ep_a)[disc], np.abs(ep_bs - ep_b)[disc]
    n = int(disc.sum())
    if n == 0:
        return "没有可区分的行。"
    return (f"样本行 {len(s):,}，两份财报不同（可区分）的 {n:,} 行：1/peTTM 更接近公告日对齐版本的占 "
            f"{(da < db).mean():.1%}，更接近报告期对齐（含未来信息）版本的占 {(db < da).mean():.1%}。")


# ---------------------------------------------------------------------------
# 单因子报告
# ---------------------------------------------------------------------------
def factor_reports(sample: pd.DataFrame, ret_col: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for f in fs2.ALL_FACTORS + ["size"]:
        direction = config.STAGE2_DIRECTION.get(f, -1)    # size 按小市值效应记 -1，只作参考
        for col, kind in ((f, "原始"), (f + "_n", "市值中性")):
            if col not in sample.columns:
                continue
            ic = evaluate.monthly_ic(sample, col, ret_col)
            summ = evaluate.ic_summary(ic, direction)
            bt = backtest.group_backtest(sample, col, ret_col, direction)
            s = bt["series"]
            rows.append({"因子": f, "处理": kind, "方向": direction,
                         "RankIC均值": summ["RankIC均值"], "RankIC_IR年化": summ["RankIC_IR年化"],
                         "RankIC_NW_t": summ["RankIC_NW_t"], "RankIC胜率": summ["RankIC胜率"],
                         "IC均值": summ["IC均值"],
                         "多空年化(净)": backtest.perf_stats(s["LS"])["年化收益"],
                         "多头超额年化(净)": backtest.perf_stats(s["long_excess"])["年化收益"],
                         "月数": summ["月数"], "平均股票数": summ["平均股票数"]})
    ic_tab = pd.DataFrame(rows)
    names = [f + "_n" for f in fs2.ALL_FACTORS]
    corr = pd.DataFrame(np.eye(len(names)), index=fs2.ALL_FACTORS, columns=fs2.ALL_FACTORS)
    for i, a in enumerate(names):
        for j in range(i + 1, len(names)):
            c = evaluate.factor_corr(sample, a, names[j])
            corr.iloc[i, j] = corr.iloc[j, i] = c
    return ic_tab, corr


def selection_from(ic_tab: pd.DataFrame) -> list[str]:
    neut = ic_tab[(ic_tab["处理"] == "市值中性") & ic_tab["因子"].isin(config.STAGE2_FACTORS)]
    return stage2.select_factors(neut)


# ---------------------------------------------------------------------------
# 策略与实验
# ---------------------------------------------------------------------------
def run_strategy(sample, selected, rets, ret_col=None, top_n=None, cost_mult=1.0):
    """rets = (指数持有期收益, 期货持有期收益, 代理品种基差成本或 None)。"""
    ret_col = ret_col or config.MAIN_RET
    score = stage2.composite(sample, selected)
    members = stage2.select_top(sample, score, top_n or config.TOP_N)
    return stage2.strategy_returns(sample, members, ret_col, rets[0], rets[1], cost_mult, rets[2])


def split_periods(port: pd.DataFrame) -> dict:
    is_end = pd.Timestamp(config.IS_END)
    out = {"样本内": port[port.index <= is_end], "样本外": port[port.index > is_end]}
    if len(out["样本外"]):
        out["全样本"] = port
    return {k: v for k, v in out.items() if len(v)}


def compact(port: pd.DataFrame) -> dict:
    h, ex = stage2.perf(port["hedge"]), stage2.perf(port["excess"])
    return {"超额年化": ex["年化收益"], "超额夏普": ex["夏普"], "超额最大回撤": ex["最大回撤"],
            "对冲年化": h["年化收益"], "对冲夏普": h["夏普"], "对冲最大回撤": h["最大回撤"],
            "1:1对冲年化": stage2.perf(port["hedge_1to1"])["年化收益"],
            "月均单边换手": float(port["sell"].iloc[1:].mean()), "月数": len(port)}


def plot_strategy(port: pd.DataFrame, path: Path, bench: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    end = (pd.DatetimeIndex(port.index).to_period("M") + 1).to_timestamp(how="end").normalize()
    x = [pd.Timestamp(port.index[0])] + list(end)

    def nav(r):
        return np.array([1.0] + list((1 + r.fillna(0)).cumprod()))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 2]})
    ax1.plot(x, nav(port["net"]), color="tab:blue", label="Portfolio (net)")
    ax1.plot(x, nav(port["index"]), color="grey", ls="--", label=bench)
    ax1.set_ylabel("NAV")
    ax1.legend(fontsize=9)
    ax1.grid(alpha=0.3)
    ax1.set_title(f"Top {config.TOP_N} in {bench} universe by composite score")
    ax2.plot(x, nav(port["hedge"]), color="black", lw=1.8, label="Hedged with futures (actual prices)")
    for d, c in zip(config.HEDGE_DISCOUNTS, ("tab:green", "tab:orange", "tab:red")):
        ax2.plot(x, nav(port[f"hedge_{d:.0%}"]), color=c, lw=0.9, ls="--",
                 label=f"Index short + {d:.0%}/yr basis")
    ax2.set_ylabel("Hedged NAV")
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.3)
    is_end = pd.Timestamp(config.IS_END)
    if port.index.max() > is_end:
        boundary = (is_end.to_period("M") + 1).to_timestamp(how="end").normalize()
        for ax in (ax1, ax2):
            ax.axvline(boundary, color="black", lw=0.8, ls=":")
        ax2.text(boundary, ax2.get_ylim()[1], " out-of-sample", va="top", fontsize=9)
    ax2.set_xlabel("End of holding month")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="第二阶段：指数区间内多因子选股 + 股指期货对冲")
    parser.add_argument("--phase", choices=("is", "oos"), required=True)
    parser.add_argument("--bench", choices=tuple(config.BENCHMARKS), default=config.MAIN_BENCH)
    parser.add_argument("--clean-dir", type=Path, default=config.CLEAN_DIR)
    parser.add_argument("--raw-dir", type=Path, default=config.RAW_DIR)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    bm = config.BENCHMARKS[args.bench]
    out = args.out_dir or config.RESULTS_DIR / "stage2" / args.bench
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    is_end = pd.Timestamp(config.IS_END)

    print("读取数据 ...")
    pool = pd.read_parquet(args.clean_dir / "pool.parquet")
    fwd = pd.read_parquet(args.clean_dir / "fwd_returns.parquet")
    for df in (pool, fwd):
        df["date"] = pd.to_datetime(df["date"])
        df["code"] = df["code"].astype("str")
    fwd["next_date"] = pd.to_datetime(fwd["next_date"])
    d = fs2.load_daily(args.clean_dir)
    month_ends = sorted(pool["date"].unique())
    members = stage2.rank_members(pool, *bm["rank"])
    idx = stage2.load_index(args.raw_dir, bm["index"])
    idx_ret = stage2.index_period_returns(idx, month_ends)
    fut_ret = stage2.futures_period_returns(stage2.load_futures(args.raw_dir, bm["future"]),
                                            pd.DatetimeIndex(idx["date"]), month_ends)
    proxy = None
    if "proxy" in bm:
        pidx = stage2.load_index(args.raw_dir, bm["proxy"]["index"])
        pidx_ret = stage2.index_period_returns(pidx, month_ends)
        pfut = stage2.futures_period_returns(stage2.load_futures(args.raw_dir, bm["proxy"]["future"]),
                                             pd.DatetimeIndex(pidx["date"]), month_ends)
        proxy = stage2.proxy_basis(pidx_ret, pfut)
        fut_ret = fut_ret.join(proxy)
    fut_ret.to_csv(out / "futures_legs.csv", encoding="utf-8-sig")
    rets = (idx_ret, fut_ret, proxy)

    print("计算因子 ...")
    fac = fs2.compute_all(d, month_ends)
    fac_lead = fs2.compute_all(d, month_ends, lead=1)
    spot_ok, spot_text = spot_check(d, fac)
    betas = stage2.stock_betas(d, idx, month_ends)

    def build(fac_, mem):
        p = stage2.add_membership(evaluate.build_panel(pool, fwd, fac_), mem)
        p = p.merge(betas, on=["date", "code"], how="left", validate="one_to_one")
        p = p[p["in_universe"]].reset_index(drop=True)
        if args.phase == "is":
            p = p[p["date"] <= is_end].reset_index(drop=True)
        return stage2.preprocess(p, fs2.ALL_FACTORS)

    print("预处理 ...")
    sample = build(fac, members)
    sample_lead = build(fac_lead, members)
    last = members["date"].max()
    surv = members[members["date"] == last]["code"]
    surv_mem = pd.DataFrame([(dt, c) for dt in members["date"].unique() for c in surv],
                            columns=["date", "code"])
    sample_surv = build(fac, surv_mem)
    pit_text = ep_pit_check(sample, d, args.raw_dir)

    # ---------------- 自检 ----------------
    checks = [("抽样复算新因子", spot_ok, spot_text)]
    nm = members.groupby("date").size()
    size = bm["rank"][1] - bm["rank"][0] + 1
    checks.append((f"每月选股范围接近 {size} 只", bool(nm.between(0.9 * size, size).all()),
                   f"最少 {nm.min()}，最多 {nm.max()}"))
    ew = fwd.merge(members, on=["date", "code"]).groupby("date")["ret_close"].mean()
    both = pd.concat([ew, idx_ret["idx_close"]], axis=1).dropna()
    rho = float(both.corr().iloc[0, 1])
    gap = float((both.iloc[:, 0] - both.iloc[:, 1]).mean())
    checks.append((f"市值排名近似的范围（等权）与{bm['name']}月收益相关 > 0.9", rho > 0.9,
                   f"相关 {rho:.4f}，月均差 {gap:.2%}（近似误差 + 等权与市值加权之差 + 分红）"))
    has_f = fut_ret["fut_vwap"].notna()
    first_f = fut_ret.index[has_f].min() if has_f.any() else None
    checks.append((f"{bm['future']} 上市后每个月都找到了持有合约",
                   bool(has_f.any() and has_f[fut_ret.index >= first_f].iloc[:-1].all()),
                   f"有期货的信号月 {int(has_f.sum())} 个，从 "
                   f"{first_f:%Y-%m} 起" if first_f is not None else "没有期货数据"))
    true_path = args.raw_dir / "zz500.parquet"
    if args.bench == "zz500" and true_path.exists():
        tm = stage2.load_members(args.raw_dir)
        ov = members.merge(tm, on=["date", "code"]).groupby("date").size() / \
            tm.groupby("date").size()
        checks.append(("（参考）市值排名近似与 BaoStock 真实中证500 名单的重合度", True,
                       f"月均 {ov.mean():.1%}，最低 {ov.min():.1%}"))
    worst = 0.0
    for f in fs2.ALL_FACTORS:
        for _, g in sample.groupby("date"):
            x = g[[f + "_n", "size"]].dropna()
            if len(x) > 10:
                sw = evaluate.winsorize(x["size"], config.PRE_WINSOR)   # 回归用的是缩尾后的 size
                worst = max(worst, abs(np.corrcoef(x[f + "_n"], sw)[0, 1]))
    checks.append(("中性化后因子与（缩尾后）size 截面相关 < 1e-8", worst < 1e-8,
                   f"最大 {worst:.1e}"))
    dup = int(sample.duplicated(["date", "code"]).sum())
    checks.append(("样本无重复 (date, code)", dup == 0, f"重复 {dup} 行"))
    if args.phase == "is":
        checks.append(("样本内阶段不含样本外月份", bool(sample["date"].max() <= is_end),
                       f"最后信号月 {sample['date'].max():%Y-%m}"))

    # ---------------- 单因子与取舍（只用样本内） ----------------
    print("单因子报告 ...")
    is_sample = sample[sample["date"] <= is_end]
    ic_tab, corr = factor_reports(is_sample, config.MAIN_RET)
    ic_tab.to_csv(out / "factor_ic_is.csv", index=False, encoding="utf-8-sig")
    corr.to_csv(out / "factor_corr_is.csv", encoding="utf-8-sig")
    selected = selection_from(ic_tab)
    sel_path = out / "selection.json"
    if args.phase == "is":
        sel = {"bench": args.bench, "is_end": config.IS_END, "rule": f"市值中性后、乘方向的 RankIC NW t >= "
               f"{config.SELECT_MIN_NW_T}", "selected": selected,
               "direction": config.STAGE2_DIRECTION, "top_n": config.TOP_N,
               "min_factors": config.COMPOSITE_MIN_FACTORS,
               "hedge_ratio": config.HEDGE_RATIO}
        sel_path.write_text(json.dumps(sel, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        if not sel_path.exists():
            print("没有 selection.json：先运行 --phase is 并提交结果")
            return 1
        saved = json.loads(sel_path.read_text(encoding="utf-8"))
        same = saved["selected"] == selected and saved["is_end"] == config.IS_END \
            and saved.get("bench") == args.bench \
            and saved["top_n"] == config.TOP_N
        checks.append(("样本外使用的因子与样本内阶段保存的一致", same,
                       f"保存 {saved['selected']}，重算 {selected}"))
        if not same:
            print("selection.json 与当前代码/参数推出的结果不一致，停止。")
            return 1
    if not selected:
        print("没有因子通过取舍规则，停止。")
        return 1
    print(f"入选因子：{selected}")

    # ---------------- 策略 ----------------
    print("组合与对冲 ...")
    port = run_strategy(sample, selected, rets)
    port.to_csv(out / f"monthly_{args.phase}.csv", encoding="utf-8-sig")
    ident = np.allclose(port["hedge"], port["net"] - port["hedge_ratio"] * (port["fut"] + port["fut_cost"]),
                        equal_nan=True)
    checks.append(("对冲收益 = 组合净 − 对冲比例 ×（期货收益 + 期货成本）", bool(ident), ""))

    def beta_of(r):
        x = pd.concat([r, port["index"]], axis=1).dropna()
        return float(np.polyfit(x.iloc[:, 1], x.iloc[:, 0], 1)[0])
    beta_text = (f"对冲比例（持仓平均 beta）月均 {port['hedge_ratio'].mean():.2f}"
                 f"（最低 {port['hedge_ratio'].min():.2f}，最高 {port['hedge_ratio'].max():.2f}）；"
                 f"事后回归 beta：组合净 {beta_of(port['net']):.2f}，按 beta 对冲后 "
                 f"{beta_of(port['hedge']):.2f}，1:1 对冲后 {beta_of(port['hedge_1to1']):.2f}。")
    src = port["hedge_src"].value_counts()
    basis_text = "；".join(
        f"{k} {n} 个月（年化基差成本 {port.loc[port['hedge_src'] == k, 'basis_cost'].mean() * 12:.2%}）"
        for k, n in src.items()) + "。"
    if "proxy" in bm:
        basis_text += (f"{bm['future']} 上市前用同期 {bm['proxy']['future']} 合约收益 − "
                       f"{bm['proxy']['index']} 收益作为基差成本。")
    checks.append(("平均持股数接近 TOP_N", bool(port["n"].mean() > 0.9 * config.TOP_N),
                   f"平均 {port['n'].mean():.1f}（买不进的不买）"))
    plot_strategy(port, out / f"nav_{args.phase}.png", bm["name"].replace("中证", "CSI "))

    periods = split_periods(port)
    perf_tabs = {k: stage2.strategy_table(v, bm["name"]) for k, v in periods.items()}
    pd.concat({k: v for k, v in perf_tabs.items()}, names=["区间"]).to_csv(
        out / f"perf_{args.phase}.csv", encoding="utf-8-sig")
    yearly = pd.DataFrame({
        "组合(净)": backtest.yearly_returns(port["net"]),
        bm["name"]: backtest.yearly_returns(port["index"]),
        "超额": backtest.yearly_returns(port["excess"]),
        "对冲(期货,beta)": backtest.yearly_returns(port["hedge"]),
        "对冲(期货,1:1)": backtest.yearly_returns(port["hedge_1to1"])})
    yearly.index.name = "年份"
    yearly.to_csv(out / f"yearly_{args.phase}.csv", encoding="utf-8-sig")

    print("对照实验 ...")
    exps = [("主结果", port)]
    for n in config.TOP_N_ALT:
        exps.append((f"持股 {n} 只", run_strategy(sample, selected, rets, top_n=n)))
    for m in config.COST_MULTIPLIERS:
        if m != 1.0:
            exps.append((f"成本 × {m:g}", run_strategy(sample, selected, rets, cost_mult=m)))
    exps.append(("月末收盘价成交", run_strategy(sample, selected, rets, ret_col="ret_close")))
    if set(selected) != set(fs2.ALL_FACTORS):
        exps.append(("不做取舍，7 个因子全用", run_strategy(sample, list(fs2.ALL_FACTORS), rets)))
    exps.append(("未来函数：因子多看 1 天", run_strategy(sample_lead, selected, rets)))
    exps.append((f"幸存者偏差：全程用 {last:%Y-%m} 的选股范围",
                 run_strategy(sample_surv, selected, rets)))
    exp_rows = []
    for name, p in exps:
        for k, v in split_periods(p).items():
            exp_rows.append({"实验": name, "区间": k, **compact(v)})
    exp_tab = pd.DataFrame(exp_rows)
    exp_tab.to_csv(out / f"experiments_{args.phase}.csv", index=False, encoding="utf-8-sig")

    # ---------------- 报告 ----------------
    title = "样本内" if args.phase == "is" else "完整（含样本外）"
    show_ic = ic_tab.copy()
    show_ic["因子"] = show_ic["因子"].map(lambda f: f"{f} {LABEL[f]}")
    show_ic["方向"] = show_ic["方向"].map(lambda v: f"{v:+d}")
    lines = [
        f"# 第二阶段结果（{title}）：{bm['name']}区间内多因子选股 + {bm['future']} 期货对冲\n",
        f"由 `python run_stage2.py --phase {args.phase} --bench {args.bench}` 生成，请勿手改。\n",
        "## 样本与口径\n",
        f"- 信号月：{sample['date'].min():%Y-%m} 至 {sample['date'].max():%Y-%m}；"
        f"样本内为信号月 <= {config.IS_END[:7]}，之后为样本外。",
        f"- 选股范围：第一阶段股票池 ∩ {bm['name']}近似成分股（每年 6、12 月末按过去 12 个月末平均总市值"
        f"排第 {bm['rank'][0]}~{bm['rank'][1]} 名，非 ST、上市满一年），平均每月 "
        f"{sample.groupby('date').size().mean():.0f} 只。",
        f"- 预处理：每月截面 {config.PRE_WINSOR:.0%}/{1 - config.PRE_WINSOR:.0%} 缩尾 → 标准化 → "
        "对 ln(流通市值) 回归取残差 → 再标准化。",
        f"- 取舍规则（事先定好，只用样本内）：市值中性后、乘方向的 RankIC Newey-West t >= "
        f"{config.SELECT_MIN_NW_T}。入选：**{', '.join(selected)}**。",
        f"- 组合：合成得分最高的 {config.TOP_N} 只等权，次日均价成交，成本同第一阶段。",
        f"- 对冲（主结果）：t 次日开空、t1 次日平仓，持有最后交易日不早于平仓日的最近 {bm['future']} 合约，"
        f"价格用中金所当天 (开+高+低+收)/4，每次开平仓成本 {config.FUTURES_COST_PER_SIDE:.2%}。"
        f"{basis_text}",
        f"- 对冲比例：每月按持仓股票过去 {config.BETA_WINDOW} 个交易日对指数的 beta 等权平均定空单比例"
        f"（看到样本内 1:1 对冲结果后加入，原因见讲解文档）。{beta_text}",
        f"- 敏感性：指数收益 + 固定年化贴水 {', '.join(f'{x:.0%}' for x in config.HEDGE_DISCOUNTS)}；"
        f"另给 {config.STOCK_WEIGHT:.0%} 股票仓位（其余作期货保证金，按收益 0）折算。",
        "- 指数收益：均价口径用次日 (开+高+低+收)/4；收盘口径用月末收盘。\n",
        "## 自检\n",
        md_table(pd.DataFrame([(a, "通过" if ok else "**失败**", c) for a, ok, c in checks],
                              columns=["检查", "结果", "说明"])),
        f"EP 时点检查：{pit_text}\n",
        f"## 单因子（样本内，{bm['name']}区间内）\n",
        "RankIC 未乘方向；多空、多头超额按预期方向取最好组与最差组。\n",
        md_table(fmt(show_ic)),
        "市值中性后因子的截面 Rank 相关（月均）：\n",
        md_table(corr.reset_index().rename(columns={"index": "因子"}).round(3)),
        "## 策略绩效\n",
    ]
    for k, tab in perf_tabs.items():
        lines += [f"### {k}\n", md_table(fmt(tab))]
    lines += [f"![nav](nav_{args.phase}.png)\n", "### 分年收益\n",
              md_table(yearly.map(lambda v: "" if pd.isna(v) else f"{v:.2%}")
                       .reset_index().astype({"年份": "str"})),
              "## 稳健性与对照实验\n", md_table(fmt(exp_tab))]
    name = "stage2_is_report.md" if args.phase == "is" else "stage2_report.md"
    (out / name).write_text("\n".join(lines), encoding="utf-8")

    for a, ok, c in checks:
        print(f"[{'通过' if ok else '失败'}] {a}：{c}")
    print(f"EP 时点检查：{pit_text}")
    print(basis_text)
    print(beta_text)
    for k, tab in perf_tabs.items():
        print(f"\n{k}\n{md_table(fmt(tab))}")
    print(f"\n报告：{out / name}（用时 {time.time() - t0:.0f} 秒）")
    return 0 if all(ok for _, ok, _ in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
