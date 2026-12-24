"""模拟盘入口。规则见 docs/paper_trading.md。

    python run_paper.py replay                      # 第一次运行前：用 2025 年数据核对和回测是否一致
    python run_paper.py plan   --date 2026-12-31    # 每月最后一个交易日收盘后（晚上 7 点以后）
    python run_paper.py settle --date 2027-02-01    # 下一个交易日收盘后
    python run_paper.py download --date 2026-12-24  # 只下载，不出计划；第一次股本要下几个小时，可以提前跑

plan 之后要在下一个交易日开盘前提交并推送 results/paper。
"""

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
import config  # noqa: E402
import paper  # noqa: E402

READY_HOUR = 19                    # 当天的数据晚上 7 点以后才齐
REPLAY = ("2025-08-29", "2025-09-30", "2025-10-31")
REPLAY_END = "2025-11-28"


def check_time(date: str) -> None:
    now = pd.Timestamp.now()
    if pd.Timestamp(date) > now.normalize() or (pd.Timestamp(date) == now.normalize() and now.hour < READY_HOUR):
        raise SystemExit(f"{date} 的数据要到当天晚上 {READY_HOUR} 点以后才齐，请到时再运行")


def panel(date: str):
    raw, hold = config.RAW_DIR, config.DATA_DIR / "holdout" / "raw"
    paper.holdout_untouched()
    start = paper.history_start(date)
    out = paper.PAPER / "raw"
    paper.merge_raw([raw, hold, paper.PAPER / "bs"], [raw / "profit", paper.PAPER / "profit"],
                    start, date, out)
    return paper.clean_panel(out, start, date)


def replay(raw: Path, results: Path) -> int:
    """用同一套程序重算 2025 年 8 至 10 月末的计划，和第五轮的权重、9 月末信号的收益比对。"""
    start = paper.history_start(REPLAY[0])
    with tempfile.TemporaryDirectory(dir=raw.parent) as tmp:
        paper.merge_raw([raw], [raw / "profit"], start, REPLAY_END, Path(tmp) / "raw")
        d, pool, days = paper.clean_panel(Path(tmp) / "raw", start, REPLAY_END)
        assets = Path(tmp) / "assets"
        (assets / "index").mkdir(parents=True)
        for f in ("bond", "gold", "rf", "commodity"):
            shutil.copy2(raw / "multi" / f"{f}.parquet", assets)
        shutil.copy2(raw / "index" / f"{paper.INDEX}.parquet", assets / "index")
        plans = [paper.make_plan(t, d[d["date"] <= t], pool[pool["date"] <= t], assets) for t in REPLAY]
        got = paper.settle(plans, d, pool, days, assets)
    want_w = pd.read_csv(results / "stage5" / "weights.csv", encoding="utf-8-sig", index_col=0)
    want = pd.read_csv(results / "stage5" / "monthly_dev.csv", encoding="utf-8-sig", index_col=0)
    ok = True
    for p in plans:
        gap = max(abs(p["weights"][k] - want_w.at[p["signal"], k]) for k in p["weights"])
        ok &= gap < 1e-6
        print(f"[{'通过' if gap < 1e-6 else '失败'}] {p['signal']} 权重最大差 {gap:.1e}")
    # 第一期在回放里从空仓建仓，成本和回测不同，所以只比第二期
    for c in ("A3", "A1"):
        gap = abs(got.at[REPLAY[1], c] - want.at[REPLAY[1], c])
        ok &= gap < 1e-6
        print(f"[{'通过' if gap < 1e-6 else '失败'}] {REPLAY[1]} 信号的 {c} 收益相差 {gap:.1e}")
    print("模拟盘程序和回测一致" if ok else "模拟盘程序和回测不一致，先不要出计划")
    return 0 if ok else 1


def report(out: Path) -> None:
    m = pd.read_csv(out / "monthly.csv", encoding="utf-8-sig", index_col=0)
    cols = [c for c in ("A3", "ETF版", "A1", "中证1000") if c in m.columns]
    nav = (1 + m[cols]).cumprod()
    print(m[["买入日", "卖出日"] + cols].to_string(float_format=lambda x: f"{x:.2%}"))
    print("累计：" + "，".join(f"{c} {nav[c].iloc[-1] - 1:.2%}" for c in cols))
    if "ETF版" in m.columns:
        gap = m["ETF版"] - m["A3"]
        print(f"执行误差（ETF 版 − 主记录）：平均每月 {gap.mean():.2%}，标准差 {np.std(gap):.2%}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="模拟盘")
    p.add_argument("action", choices=["replay", "download", "plan", "settle"])
    p.add_argument("--date", help="信号日（plan）或结算日（settle），YYYY-MM-DD")
    p.add_argument("--month-end", action="store_true", help="节假日让月末交易日提前时，用它确认这天就是月末")
    p.add_argument("--no-download", action="store_true", help="数据已经下好，不再请求网络")
    args = p.parse_args(argv)
    if args.action == "replay":
        return replay(config.RAW_DIR, config.RESULTS_DIR)
    if not args.date:
        raise SystemExit("请写明 --date")
    date = paper.iso(args.date)
    check_time(date)
    month_end = args.month_end or paper.is_month_end(date)
    plans = paper.OUT / "plans"
    if args.action == "plan":
        if not month_end:
            raise SystemExit(f"{date} 之后当月还有工作日。如果都是休市日，加上 --month-end")
        if date < config.PAPER_FIRST_SIGNAL:
            raise SystemExit(f"第一次信号日是 {config.PAPER_FIRST_SIGNAL}")
        if (plans / f"{date}.json").exists():
            raise SystemExit(f"{date} 的计划已经存在，不能覆盖")
    if not args.no_download:
        if args.action == "download":          # 提前演练：几分钟的指数和期货先跑，有问题早发现
            paper.download_assets(date)
            paper.check_assets(paper.PAPER / "assets", date, etf=False)
        paper.download_stocks(date, month_end, shares=args.action != "settle")
        if args.action != "download":
            paper.download_assets(date)
        if args.action != "plan":              # 出计划用不到 ETF，不让它的限流耽误计划
            missing = paper.download_etf(date)
            if missing:
                print(f"ETF {missing} 这次没取到，不影响出计划；结算前过一两个小时重新运行就会接着取")
    if args.action == "download":
        print("下载完成，没有计算任何因子或收益")
        return 0
    paper.check_assets(paper.PAPER / "assets", date, etf=args.action == "settle")
    d, pool, days = panel(date)
    if args.action == "plan":
        plan = paper.make_plan(date, d, pool, paper.PAPER / "assets")
        path = paper.save_plan(plan, plans)
        print("权重：" + "，".join(f"{k} {v:.2%}" for k, v in plan["weights"].items()))
        print(f"合约：{plan['contracts']}；股票 {len(plan['stocks'])} 只")
        print(f"已写入 {path}。请在下一个交易日开盘前提交并推送")
        return 0
    got = paper.settle(paper.load_plans(plans), d, pool, days, paper.PAPER / "assets")
    if got.empty:
        print("还没有可以结算的月份")
        return 0
    print(f"新结算 {paper.append_monthly(got, paper.OUT / 'monthly.csv')} 个月")
    report(paper.OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
