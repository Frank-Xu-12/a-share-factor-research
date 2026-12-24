"""模拟盘：准备数据、出计划、结算。规则见 docs/paper_trading.md，命令入口是 run_paper.py。

出计划和结算都调用回测用的同一批函数（清洗、因子、合成、风险平价、组合记账），不另写一套算法。

数据拼接（个股日线）：
    2025 年及以前    data/raw           （第一至五轮用过的）
    2026-01 至 11    data/holdout/raw   （封存的留出数据，这里只读，不改）
    2026-12 起       data/paper/bs      （本程序下载）
拼好的一份放在 data/paper/raw，优先用硬链接，不占额外空间。
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
import backtest  # noqa: E402
import clean  # noqa: E402
import factors_stage2 as fs2  # noqa: E402
import multi_asset as ma  # noqa: E402
import stage2  # noqa: E402

PAPER = config.DATA_DIR / "paper"
OUT = config.RESULTS_DIR / "paper"
INDEX = config.BENCHMARKS["zz1000"]["index"]
SELECTED = ["turn20", "rev20", "abturn", "vol20", "illiq", "ep", "bp"]     # 第二阶段定下的 7 个因子


@contextmanager
def config_as(**kw):
    """临时改 config 里的区间和目录（下载、清洗函数都从 config 读），用完恢复。"""
    old = {k: getattr(config, k) for k in kw}
    for k, v in kw.items():
        setattr(config, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(config, k, v)


def iso(x) -> str:
    return pd.Timestamp(x).strftime("%Y-%m-%d")


def history_start(date: str) -> str:
    """读多早的历史。模拟盘运行久了以后，第一次信号也要留在区间里（结算是从第一期开始连着算的）。"""
    first = min(pd.Timestamp(date) - pd.DateOffset(months=config.PAPER_HISTORY_MONTHS),
                pd.Timestamp(config.PAPER_FIRST_SIGNAL) - pd.DateOffset(months=1))
    return iso(first.replace(day=1))


# ---------------------------------------------------------------------------
# 1. 下载
# ---------------------------------------------------------------------------
def is_month_end(date: str) -> bool:
    """当月之后已经没有工作日，就认定是月末。节假日让月末提前的月份要用 --month-end 说明。"""
    d = pd.Timestamp(date)
    return len(pd.bdate_range(d + pd.Timedelta(days=1), d + pd.offsets.MonthEnd(0))) == 0


def finished_quarters(date: str) -> list[tuple[int, int]]:
    """2025 年四季报起、法定披露截止日已过的季度（年报和一季报 4 月底、半年报 8 月底、三季报 10 月底）。"""
    out = []
    for y in range(2025, pd.Timestamp(date).year + 1):
        for q, deadline in ((1, f"{y}-04-30"), (2, f"{y}-08-31"), (3, f"{y}-10-31"), (4, f"{y + 1}-04-30")):
            if (y, q) >= (2025, 4) and deadline < date:
                out.append((y, q))
    return out


def download_shares(date: str, codes: list[str], folder: Path) -> None:
    """补 2025 年四季报以来的总股本，每 100 只存一个文件，断了重新运行会接着下。"""
    import baostock as bs
    import download
    from download_shares import PROFIT_FIELDS
    for y, q in finished_quarters(date):
        have = sorted(folder.glob(f"{y}Q{q}_*.parquet"))
        done = set(pd.concat([pd.read_parquet(f, columns=["code"]) for f in have])["code"]) if have else set()
        todo = [c for c in codes if c not in done]
        print(f"股本 {y}Q{q}：已有 {len(done)} 只，还剩 {len(todo)} 只", flush=True)
        for i in range(0, len(todo), 100):
            rows = []
            for c in todo[i:i + 100]:
                df = download.query_with_retry(bs.query_profit_data, code=c, year=y, quarter=q)
                rows.append(df if len(df) else pd.DataFrame([{"code": c}]))      # 没有报告也记一行，不再重查
                time.sleep(config.PAPER_PAUSE)
            out = pd.concat(rows, ignore_index=True).reindex(columns=PROFIT_FIELDS).astype("object")
            n = max((int(f.stem.split("_")[1]) for f in folder.glob(f"{y}Q{q}_*.parquet")), default=0) + 1
            download.save_parquet(out.where(out.notna(), None), folder / f"{y}Q{q}_{n:03d}.parquet")
            print(f"  {min(i + 100, len(todo))}/{len(todo)}", flush=True)


def download_stocks(date: str, month_end: bool, shares: bool) -> None:
    """2026-12 起的个股日线、月末名单，以及 2025 年四季报以来的股本（BaoStock）。"""
    import download
    import download_holdout as dh
    raw = PAPER / "bs"
    raw.mkdir(parents=True, exist_ok=True)
    download.keep_awake()
    with config_as(START_DATE=config.PAPER_NEW_DATA, DOWNLOAD_START_DATE=config.PAPER_NEW_DATA,
                   END_DATE=date, RAW_DIR=raw):
        download.SLEEP_SECONDS, download.relogin = dh.PAUSE_SECONDS, dh.relogin      # 放慢；遇黑名单即停
        dh.drop_stale_calendar(raw, date)
        dh.check_login(download.bs.login())
        try:
            td = download.download_trade_dates()
            days = download.download_trading_days(td)
            if not days or days[-1] != date:
                raise SystemExit(f"{date} 不是交易日")
            ends = [d for d in download.month_end_trading_days(td) if month_end or d[:7] < date[:7]]
            sb = download.download_stock_basic()
            if ends:
                download.download_universe(ends)
            failed = download.download_daily_by_date(days)
            if failed:
                raise SystemExit(f"这些交易日没有下载成功：{failed}，过一会儿重新运行即可补齐")
            if shares:
                live = sb[(sb["type"].astype("str") == "1") & sb["code"].str.startswith(config.A_SHARE_PREFIXES)
                          & (sb["outDate"].fillna("").astype("str") == "")]
                download_shares(date, sorted(live["code"]), PAPER / "profit")
        finally:
            try:
                download.bs.logout()
            except Exception:
                pass


def paper_contracts(date: str) -> tuple[list[str], list[str]]:
    """商品合约：从历史起点到信号日之后一年多；其中必须成功的是未来 6 个月以内交割的。"""
    a, d = pd.Timestamp(history_start(date)), pd.Timestamp(date)
    every, must = [], []
    for v, months in config.S5_COMMODITIES.items():
        for p in pd.period_range(a, d + pd.DateOffset(months=14), freq="M"):
            if p.month in months:
                every.append(v + p.strftime("%y%m"))
                if p <= (d + pd.DateOffset(months=config.PAPER_CONTRACT_MONTHS)).to_period("M"):
                    must.append(every[-1])
    return every, must


def get_rf(date: str) -> pd.DataFrame:
    """一年期国债收益率，每次查询不超过半年，不查还没到的日期。"""
    import akshare as ak
    import download_akshare as dl
    parts, a, end = [], pd.Timestamp(history_start(date)), pd.Timestamp(date)
    while a <= end:
        b = min(a + pd.DateOffset(months=6) - pd.Timedelta(days=1), end)
        df = dl.retry(ak.bond_china_yield, start_date=f"{a:%Y%m%d}", end_date=f"{b:%Y%m%d}")
        parts.append(df.loc[df["曲线名称"] == "中债国债收益率曲线", ["日期", "1年"]])
        a = b + pd.Timedelta(days=1)
        time.sleep(1)
    df = pd.concat(parts).rename(columns={"日期": "date", "1年": "y1"})
    df["date"], df["y1"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d"), pd.to_numeric(df["y1"]) / 100
    return df.dropna().drop_duplicates("date").sort_values("date", ignore_index=True)


def get_etf(symbol: str) -> pd.DataFrame:
    """后复权收盘价：511260 从 2025 年起每季分红，不复权会低估收益。"""
    import akshare as ak
    df = ak.fund_etf_hist_em(symbol=symbol, period="daily", start_date="20250101", end_date="20500101",
                             adjust="hfq")
    return df.rename(columns={"日期": "date", "收盘": "close"})[["date", "close"]]


def last_date(path: Path) -> str:
    return str(pd.read_parquet(path, columns=["date"])["date"].max())[:10] if path.exists() else ""


def download_assets(date: str) -> None:
    """国债指数、黄金 ETF、利率、中证1000 指数和商品期货，取到 date。已经更新到 date 的不再重取。"""
    import download_akshare as dl
    import download_multi_asset as dm
    out = PAPER / "assets"
    dm.START, dm.END = history_start(date), date

    def index():
        try:
            return dl.retry(dl.index_from_sina, dl.INDEXES[INDEX])
        except Exception:
            with config_as(END_DATE=date):
                return dl.retry(dl.index_from_em, dl.INDEXES[INDEX])

    def commodity():
        every, must = paper_contracts(date)
        print(f"下载商品期货 {len(every)} 个合约 ...", flush=True)
        parts, bad = [], []
        for s in every:
            try:
                df = dl.retry(dm.get_contract, s, tries=2)
                if df.empty:
                    raise RuntimeError("没有数据")
                parts.append(df)
            except Exception as e:
                if s in must:
                    bad.append(f"{s}（{e}）")
            time.sleep(1)
        if bad:
            raise SystemExit(f"这些商品合约没有下载成功：{bad}，过一会儿重新运行")
        return pd.concat(parts, ignore_index=True)

    print("下载国债、黄金、利率、指数和商品 ...", flush=True)
    for name, get in (("bond", dm.get_bond), ("gold", dm.get_gold), ("rf", lambda: get_rf(date)),
                      (f"index/{INDEX}", lambda: dm.clip(index())), ("commodity", commodity)):
        path = out / f"{name}.parquet"
        if last_date(path) == date:
            print(f"  {name} 已经是 {date} 的，跳过")
        else:
            dl.save(get(), path)


def download_etf(date: str) -> list[str]:
    """ETF 版用的四只基金，返回没取到的代码。

    东方财富请求密了会临时限流，所以每只只试一次、间隔 30 秒，失败就停，留到下次再取。
    出计划用不到这些数据，只有结算才用，所以取不到不影响出计划。
    """
    import download_akshare as dl
    import download_multi_asset as dm
    dm.START, dm.END = "2025-01-01", date
    todo = [s for s in sum(config.PAPER_ETF.values(), ())
            if last_date(PAPER / "assets" / f"etf_{s}.parquet") != date]
    for k, s in enumerate(todo):
        if k:
            time.sleep(config.PAPER_ETF_PAUSE)
        try:
            dl.save(dm.clip(get_etf(s)), PAPER / "assets" / f"etf_{s}.parquet")
        except Exception as e:
            print(f"  ETF {s} 没有取到：{e}")
            return todo[k:]
    return []


def check_assets(folder: Path, date: str, etf: bool) -> None:
    """每份数据都必须更新到 date 当天，否则不出计划、不结算。etf=True 时也检查 ETF 版的四只基金。"""
    files = [f"index/{INDEX}", "bond", "gold", "commodity"]
    if etf:
        files += [f"etf_{s}" for s in sum(config.PAPER_ETF.values(), ())]
    late = {f: last_date(folder / f"{f}.parquet") or "没有文件" for f in files}
    if (folder / "commodity.parquet").exists():
        com = pd.read_parquet(folder / "commodity.parquet")
        late |= {v: str(g["date"].max())[:10] for v, g in com.groupby(com["symbol"].str[:-4])}
    late = {k: v for k, v in late.items() if v != date}
    if late:
        raise SystemExit(f"这些数据还没更新到 {date}：{late}。多半是网站当晚还没发布或临时限流，过一两个小时再运行")


# ---------------------------------------------------------------------------
# 2. 拼接个股原始数据并清洗
# ---------------------------------------------------------------------------
def link(src: Path, dst: Path) -> None:
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def merge_raw(sources: list[Path], profit_dirs: list[Path], start: str, date: str, out: Path) -> None:
    """按日期把几处原始数据拼成一个和 data/raw 结构相同的目录。同一天只允许来自一个来源。"""
    if out.exists():
        shutil.rmtree(out)                             # 只是链接和拼表，每次重建
    (out / "daily_by_date").mkdir(parents=True)
    cal = pd.concat([pd.read_parquet(s / "trade_dates.parquet") for s in sources], ignore_index=True)
    cal = cal.drop_duplicates("calendar_date", keep="last").sort_values("calendar_date", ignore_index=True)
    cal = cal[(cal["calendar_date"] >= start) & (cal["calendar_date"] <= date)]
    if len(cal) != (pd.Timestamp(date) - pd.Timestamp(start)).days + 1:
        raise SystemExit("交易日历中间有缺口，几处数据的日期没有接上")
    cal.to_parquet(out / "trade_dates.parquet", index=False)
    days = cal.loc[cal["is_trading_day"] == "1", "calendar_date"].tolist()
    missing = []
    for d in days:
        found = [s / "daily_by_date" / f"{d}.parquet" for s in sources
                 if (s / "daily_by_date" / f"{d}.parquet").exists()]
        if len(found) == 1:
            link(found[0], out / "daily_by_date" / f"{d}.parquet")
        else:
            missing.append(f"{d}（{len(found)} 份）")
    if missing:
        raise SystemExit(f"这些交易日的日线缺失或重复：{missing}")
    uni = pd.concat([pd.read_parquet(s / "universe.parquet") for s in sources
                     if (s / "universe.parquet").exists()], ignore_index=True)
    uni = uni[(uni["date"] >= start) & (uni["date"] <= date)].drop_duplicates(["date", "code"])
    uni.to_parquet(out / "universe.parquet", index=False)
    pd.read_parquet(sources[-1] / "stock_basic.parquet").to_parquet(out / "stock_basic.parquet", index=False)
    (out / "profit").mkdir()
    files = [f for p in profit_dirs for f in sorted(p.glob("*.parquet"))]
    keep = ["code", "pubDate", "statDate", "totalShare", "liqaShare"]
    pd.concat([pd.read_parquet(f, columns=keep).astype("object") for f in files], ignore_index=True) \
        .to_parquet(out / "profit" / "all.parquet", index=False)


def clean_panel(raw: Path, start: str, date: str) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """和 clean.py 相同的步骤，得到日线面板和月末股票池（不算任何收益）。"""
    with config_as(DOWNLOAD_START_DATE=start, START_DATE=start, END_DATE=date):
        r = clean.load_raw(raw)
        problems = [len(r.calendar_issues), len(r.file_issues), len(r.parse_issues)]
        if any(problems):
            raise SystemExit(f"原始日线有问题（日历、文件、解析各 {problems} 处），先运行 quality.py 查看")
        d, _ = clean.build_daily(r, r.trade_days)
        d["delist_flag"] = clean.delisting_signal(d)
        d["days_to_out"] = clean.days_to_out(d, r.stock_basic, r.trade_days)
        pool = clean.flag_pool(d, r.universe, r.stock_basic, r.trade_days)
        pool, text = clean.attach_shares(pool, raw)
    ok = pool[pool["in_pool"]].groupby("date")["mktcap"].apply(lambda x: x.notna().mean())
    if ok.min() < 0.98:
        raise SystemExit(f"入池股票的总市值覆盖率最低只有 {ok.min():.1%}，股本数据不全。{text}")
    return d, pool, r.trade_days


# ---------------------------------------------------------------------------
# 3. 出计划
# ---------------------------------------------------------------------------
def pick_stocks(d: pd.DataFrame, pool: pd.DataFrame, date: str) -> list[str]:
    """第二阶段原版选股：市值排名范围内，7 因子中性化后等权合成，取前 100 只。"""
    t = pd.Timestamp(date)
    x = d[["date", "code"] + [c for c in fs2.DAILY_COLS if c not in ("date", "code")]].copy()
    x["code"], x["tradable"] = x["code"].astype("str"), x["tradable"].astype(bool)
    fac = fs2.compute_all(x, [t])
    p = pool.loc[pool["in_pool"] & (pool["date"] == t), ["date", "code"]]
    p = p.merge(fac, on=["date", "code"], how="left", validate="one_to_one")
    p = stage2.add_membership(p.sort_values(["date", "code"], ignore_index=True),
                              stage2.rank_members(pool, *config.BENCHMARKS["zz1000"]["rank"]))
    p = p[p["in_universe"]].reset_index(drop=True)
    p = stage2.preprocess(p, SELECTED)
    held = stage2.select_top(p, stage2.composite(p, SELECTED), config.TOP_N)
    return p.loc[held, "code"].tolist()


def make_plan(date: str, d: pd.DataFrame, pool: pd.DataFrame, assets: Path) -> dict:
    idx = stage2.load_index(assets, INDEX)
    idx = idx[idx["date"] <= pd.Timestamp(date)]
    if iso(idx["date"].iloc[-1]) != date:
        raise SystemExit(f"指数数据没有 {date} 这一天")
    daily, _, _ = ma.asset_daily(assets, idx)
    w, err = ma.weights(daily, [pd.Timestamp(date)])
    com = pd.read_parquet(assets / "commodity.parquet")
    com = com[com["date"] <= date]
    contracts = {}
    for v in config.S5_COMMODITIES:                    # 今天收盘后选中的合约，次日收盘持有
        g = com[com["symbol"].str[:-4] == v]
        oi = g.assign(date=pd.to_datetime(g["date"])).pivot(index="date", columns="symbol", values="oi")
        contracts[v] = ma.roll_schedule(oi.fillna(0.0)).iloc[-1]
    stocks = pick_stocks(d, pool, date)
    if len(stocks) != config.TOP_N or err > 1e-6:
        raise SystemExit(f"计划不完整：选出 {len(stocks)} 只股票，风险贡献偏差 {err:.1e}")
    return {"signal": date, "weights": {k: float(v) for k, v in w.iloc[0].items()},
            "contracts": contracts, "stocks": stocks}


def git_version() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=config.ROOT_DIR, check=True,
                              capture_output=True, text=True).stdout.strip()
    except Exception:
        return "未知"


def save_plan(plan: dict, folder: Path) -> Path:
    path = folder / f"{plan['signal']}.json"
    if path.exists():
        raise SystemExit(f"{path} 已经存在，计划不能覆盖")
    path.parent.mkdir(parents=True, exist_ok=True)
    body = plan | {"created": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"), "code_version": git_version()}
    path.write_text(json.dumps(body, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def load_plans(folder: Path) -> list[dict]:
    return [json.loads(f.read_text(encoding="utf-8")) for f in sorted(folder.glob("*.json"))]


# ---------------------------------------------------------------------------
# 4. 结算
# ---------------------------------------------------------------------------
def settle(plans: list[dict], d: pd.DataFrame, pool: pd.DataFrame, trade_days: list[str],
           assets: Path) -> pd.DataFrame:
    """按计划算每一期的收益。一期 = 信号日次日到下一个信号日次日，两头都有数据才结算。"""
    sig = pd.DatetimeIndex([p["signal"] for p in plans])
    cal = pd.DatetimeIndex(trade_days)
    n = sum(1 for t1 in sig[1:] if t1 < cal[-1])       # 能结算的期数
    if n == 0:
        return pd.DataFrame()
    months = pool.loc[pool["date"].between(sig[0], sig[-1]), "date"].drop_duplicates()
    if sorted(months) != list(sig):
        raise SystemExit("计划的信号日和月末对不上：中间漏了月份，需要先在 docs/paper_trading.md 里写明怎么处理")

    # 股票部分：只用计划里的名单，收益和记账用回测的函数。只传信号日的股票池，不会算到更早的收益
    fwd = clean.forward_returns(d, pool[pool["date"].isin(sig)], trade_days)
    fwd["code"] = fwd["code"].astype("str")
    lists = pd.concat([pd.DataFrame({"date": t, "code": p["stocks"]}) for t, p in zip(sig, plans)])
    panel = lists.merge(fwd, on=["date", "code"], how="left", validate="one_to_one")
    port = backtest.run_portfolio(panel, pd.Series(True, index=panel.index), config.MAIN_RET).set_index("date")

    idx = stage2.load_index(assets, INDEX)
    idx = idx[idx["date"] <= cal[-1]]
    icol = pd.DatetimeIndex(idx["date"])
    if not cal.isin(icol).all():
        raise SystemExit("指数的交易日和个股的交易日对不上")
    t, t1 = sig[:n], sig[1:n + 1]
    periods = pd.DataFrame({"b": [ma.next_day(icol, x) for x in t], "s": [ma.next_day(icol, x) for x in t1]},
                           index=t)
    daily, _, _ = ma.asset_daily(assets, idx)
    r = ma.period_returns(daily.fillna(0.0), periods)
    w = pd.DataFrame([p["weights"] for p in plans[:n]], index=t)[ma.ASSETS]
    stock = port["net"].reindex(t)
    index = stage2.index_period_returns(idx, sig)["idx_vwap"].reindex(t)
    if stock.isna().any() or index.isna().any():
        raise SystemExit("有一期的股票或指数收益缺失")
    a3 = ma.combine(w, r.assign(equity=stock), "equity_stock")
    a1 = ma.combine(w, r.assign(equity=index), "equity_index")
    out = pd.DataFrame({"买入日": periods["b"].map(iso), "卖出日": periods["s"].map(iso),
                        "A3": a3["net"], "A1": a1["net"], "股票组合": stock, "中证1000": index,
                        "国债": r["bond"], "黄金": r["gold"], "商品": r["commodity"],
                        "换手": a3["turnover"], "持股数": port["n"].reindex(t)})
    etf = {k: [assets / f"etf_{s}.parquet" for s in v] for k, v in config.PAPER_ETF.items()}
    if all(f.exists() for v in etf.values() for f in v):
        e = {k: pd.concat([ma.series(f, "close", icol).pct_change() for f in v], axis=1).mean(axis=1, skipna=False)
             for k, v in etf.items()}
        re = ma.period_returns(pd.DataFrame(e).fillna(0.0), periods)
        out.insert(3, "ETF版", ma.combine(w, r.assign(equity=stock, **{k: re[k] for k in e}), "equity_stock")["net"])
    if (assets / "rf.parquet").exists():
        y1 = ma.series(assets / "rf.parquet", "y1", icol)
        out["无风险"] = y1.loc[t].to_numpy() * (periods["s"] - periods["b"]).dt.days / 365
    out.index = pd.Index([iso(x) for x in t], name="信号日")
    return out


def append_monthly(new: pd.DataFrame, path: Path) -> int:
    """只追加新的月份，已结算的月份保持原样。

    重算旧月份可能有极小的差别（例如停牌股复牌后才有真实卖价），打印出来；
    A3 相差超过 0.01% 说明数据或计划变了，停下来查。
    """
    if path.exists():
        old = pd.read_csv(path, encoding="utf-8-sig", index_col=0)
        gap = (old["A3"] - new["A3"].reindex(old.index)).abs().fillna(np.inf)
        if (gap > 1e-4).any():
            raise SystemExit(f"这些月份重算的结果和已有记录不一致，没有改动记录：{gap[gap > 1e-4].to_dict()}")
        if (gap > 1e-8).any():
            print(f"旧月份重算有微小差别，保留原记录：{gap[gap > 1e-8].to_dict()}")
        added = int((~new.index.isin(old.index)).sum())
        new = pd.concat([old, new.loc[~new.index.isin(old.index)]])
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        added = len(new)
    if added:
        new.to_csv(path, encoding="utf-8-sig", index_label="信号日")
    return added


def holdout_untouched() -> None:
    """留出数据必须和登记的 SHA-256 一致。"""
    man = pd.read_csv(config.RESULTS_DIR / "stage3" / "holdout_manifest.csv", dtype=str)
    folder = config.DATA_DIR / "holdout" / "raw" / "daily_by_date"
    bad = [r.date for r in man.itertuples()
           if not (folder / f"{r.date}.parquet").exists()
           or hashlib.sha256((folder / f"{r.date}.parquet").read_bytes()).hexdigest() != r.sha256]
    if bad:
        raise SystemExit(f"留出数据和登记的不一致：{bad[:5]}")
