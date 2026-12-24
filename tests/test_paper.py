"""模拟盘程序的测试：全部用随机生成的假数据，不需要网络。

核心是 test_same_as_backtest：同一份假数据，一边走模拟盘程序（三处数据拼接、出计划、结算），
一边走回测的原路（clean → 因子 → 合成 → run_portfolio → 风险平价），两边的股票名单和收益必须一致。

运行：python tests/test_paper.py
"""

import shutil
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
import config  # noqa: E402
import backtest  # noqa: E402
import clean  # noqa: E402
import download_holdout  # noqa: E402
import evaluate  # noqa: E402
import factors_stage2 as fs2  # noqa: E402
import multi_asset as ma  # noqa: E402
import paper  # noqa: E402
import run_paper  # noqa: E402
import stage2  # noqa: E402

N = 230                                      # 假股票只数
RANK = (21, 210)                             # 假的指数市值排名范围


def expect_exit(f, word: str) -> None:
    try:
        f()
    except SystemExit as e:
        assert word in str(e), e
        return
    raise AssertionError(f"应当停下并提示“{word}”")


def test_dates():
    assert paper.is_month_end("2026-12-31") and paper.is_month_end("2027-01-29")
    assert not paper.is_month_end("2027-01-28")
    assert paper.finished_quarters("2026-12-31") == [(2025, 4), (2026, 1), (2026, 2), (2026, 3)]
    assert paper.finished_quarters("2027-04-30")[-1] == (2026, 3)       # 截止日当天还不算
    assert paper.history_start("2026-12-31") == "2025-04-01"
    assert paper.history_start("2030-01-31") == "2026-11-01"            # 第一次信号始终在区间里
    every, must = paper.paper_contracts("2026-12-31")
    assert {"M2705", "TA2705", "CU2702"} <= set(must) and "M2709" in every and "M2709" not in must
    print("test_dates 通过")


def test_records():
    """计划不能覆盖；已结算的月份不改，差得多就停。"""
    with tempfile.TemporaryDirectory() as tmp:
        plan = {"signal": "2026-12-31", "weights": {}, "contracts": {}, "stocks": []}
        paper.save_plan(plan, Path(tmp))
        expect_exit(lambda: paper.save_plan(plan, Path(tmp)), "不能覆盖")
        path = Path(tmp) / "monthly.csv"
        a = pd.DataFrame({"A3": [0.01]}, index=["2026-12-31"])
        b = pd.DataFrame({"A3": [0.01000001, 0.02]}, index=["2026-12-31", "2027-01-29"])
        assert paper.append_monthly(a, path) == 1 and paper.append_monthly(b, path) == 1
        assert pd.read_csv(path, encoding="utf-8-sig", index_col=0)["A3"].tolist() == [0.01, 0.02]
        expect_exit(lambda: paper.append_monthly(b.assign(A3=[0.03, 0.02]), path), "不一致")
    print("test_records 通过")


def fake_world(seed: int = 3) -> dict:
    """2023-12 至 2027-03-01 的假市场：个股日线、名单、股本、指数和各类资产。"""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2023-12-01", "2027-03-01")
    codes = np.array([f"{'sh.600' if i % 2 else 'sz.000'}{i:03d}" for i in range(1, N + 1)])
    nd = len(days)
    ret = np.round(rng.normal(0.0002, 0.02, (nd, N)).clip(-0.09, 0.09), 4)
    close = np.round(20 * np.cumprod(1 + ret, axis=0) + 2, 2)
    pre = np.vstack([close[:1], close[:-1]])
    trad = rng.uniform(size=(nd, N)) > 0.01
    for i in range(1, nd):                    # 停牌日价格不变
        close[i] = np.where(trad[i], close[i], close[i - 1])
        pre[i] = close[i - 1]
    shares = 1e8 * rng.lognormal(0, 1, N)
    turn = np.where(trad, np.round(rng.lognormal(0, 0.6, N) * rng.lognormal(0, 0.3, (nd, N)), 4) + 0.01, 0)
    vol = np.round(turn / 100 * shares * 0.6)
    d = pd.DataFrame({"date": np.repeat(days.strftime("%Y-%m-%d"), N), "code": np.tile(codes, nd)})
    for c, v in (("open", pre), ("high", np.maximum(close, pre)), ("low", np.minimum(close, pre)),
                 ("close", close), ("preclose", pre), ("volume", vol), ("amount", np.round(vol * close, 2)),
                 ("adjustflag", np.full((nd, N), 3)), ("turn", turn), ("tradestatus", trad.astype(int)),
                 ("pctChg", (close / pre - 1) * 100), ("peTTM", rng.uniform(5, 80, (nd, N))),
                 ("pbMRQ", rng.uniform(0.5, 8, (nd, N))), ("psTTM", np.ones((nd, N))),
                 ("pcfNcfTTM", np.ones((nd, N))), ("isST", np.zeros((nd, N), int))):
        d[c] = v.ravel()
    d = d[config.DAILY_FIELDS.split(",")].astype({c: "str" for c in config.DAILY_FIELDS.split(",")})
    q = [(y, k) for y in range(2023, 2027) for k in range(1, 5) if (2023, 3) <= (y, k) <= (2026, 3)]
    lag = {1: "-04-28", 2: "-08-29", 3: "-10-30", 4: "-04-25"}
    prof = pd.concat([pd.DataFrame({
        "code": codes, "pubDate": f"{y + (k == 4)}{lag[k]}", "statDate": f"{y}-{k * 3:02d}-30",
        "totalShare": np.round(shares * (1 + 0.01 * i)), "liqaShare": np.round(shares * 0.6),
        "yq": f"{y}Q{k}"}) for i, (y, k) in enumerate(q)], ignore_index=True)
    level = 5000 * np.cumprod(1 + ret.mean(axis=1) + rng.normal(0, 0.004, nd))
    iso = days.strftime("%Y-%m-%d")
    assets = {"index": pd.DataFrame({"date": iso, "open": level, "high": level, "low": level, "close": level})}
    walk = lambda v: 100 * np.cumprod(1 + rng.normal(0.0001, v, nd))  # noqa: E731
    assets["bond"] = pd.DataFrame({"date": iso, "total": walk(0.002), "clean": 1.0})
    assets["gold"] = pd.DataFrame({"date": iso, "close": walk(0.009)})
    assets["rf"] = pd.DataFrame({"date": iso, "y1": 0.013})
    for s in sum(config.PAPER_ETF.values(), ()):
        assets[f"etf_{s}"] = pd.DataFrame({"date": iso, "close": walk(0.01)})
    com = []
    for v, months in config.S5_COMMODITIES.items():
        px = walk(0.011)
        for p in pd.period_range("2023-12", "2028-03", freq="M"):
            end = p.to_timestamp() + pd.Timedelta(days=14)
            k = (days <= end) & (days > end - pd.Timedelta(days=360))
            if p.month in months and k.any():
                left = (end - days[k]).days.to_numpy()
                com.append(pd.DataFrame({"date": iso[k], "symbol": v + p.strftime("%y%m"),
                                         "close": px[k] * (1 + left / 3000), "volume": 1.0,
                                         "oi": 1e4 / (1 + abs(left - 90))}))
    assets["commodity"] = pd.concat(com, ignore_index=True)
    return {"daily": d, "prof": prof, "codes": codes, "assets": assets, "days": days}


def write_raw(w: dict, folder: Path, a: str, b: str) -> None:
    """按 data/raw 的格式写出 a 至 b 的个股原始数据（不含股本）。"""
    (folder / "daily_by_date").mkdir(parents=True)
    d = w["daily"][(w["daily"]["date"] >= a) & (w["daily"]["date"] <= b)]
    for day, g in d.groupby("date"):
        g.to_parquet(folder / "daily_by_date" / f"{day}.parquet", index=False)
    cal = pd.date_range(a, b)
    open_days = set(d["date"])
    pd.DataFrame({"calendar_date": cal.strftime("%Y-%m-%d"),
                  "is_trading_day": ["1" if c in open_days else "0" for c in cal.strftime("%Y-%m-%d")]}
                 ).to_parquet(folder / "trade_dates.parquet", index=False)
    ends = {g.max() for _, g in pd.Series(sorted(open_days)).groupby(lambda i: sorted(open_days)[i][:7])}
    if b[:7] not in {e[:7] for e in ends if paper.is_month_end(e)}:
        ends = {e for e in ends if e[:7] != b[:7]}                 # 最后一个月没走完，不算月末
    d[d["date"].isin(ends)][["date", "code"]].to_parquet(folder / "universe.parquet", index=False)
    pd.DataFrame({"code": w["codes"], "code_name": "", "ipoDate": "2000-01-01", "outDate": "", "type": "1",
                  "status": "1"}).to_parquet(folder / "stock_basic.parquet", index=False)


def write_assets(w: dict, folder: Path, end: str, index_dir: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    index_dir.mkdir(parents=True, exist_ok=True)
    for k, df in w["assets"].items():
        path = index_dir / f"{paper.INDEX}.parquet" if k == "index" else folder / f"{k}.parquet"
        df[df["date"] <= end].to_parquet(path, index=False)


def backtest_route(d, pool, days, first: str):
    """回测的原路：全部月份一起算因子、选股、记账（和 run_stage2、run_stage3 的写法一样）。"""
    fwd = clean.forward_returns(d, pool, days)
    x = d[fs2.DAILY_COLS].copy()
    x["code"], x["tradable"] = x["code"].astype("str"), x["tradable"].astype(bool)
    fwd["code"] = fwd["code"].astype("str")
    s = evaluate.build_panel(pool, fwd, fs2.compute_all(x, sorted(pool["date"].unique())))
    s = stage2.add_membership(s, stage2.rank_members(pool, *RANK))
    s = stage2.preprocess(s[s["in_universe"]].reset_index(drop=True), paper.SELECTED)
    held = stage2.select_top(s, stage2.composite(s, paper.SELECTED), config.TOP_N)
    keep = s["date"] >= first
    port = backtest.run_portfolio(s[keep].reset_index(drop=True), held[keep].reset_index(drop=True),
                                  config.MAIN_RET).set_index("date")
    return s, held, port


@contextmanager
def sandbox():
    """把所有目录指到临时文件夹，历史只读 14 个月（够 250 日换手和 12 个月平均市值），用完恢复。"""
    bench = config.BENCHMARKS["zz1000"]
    old = (config.DATA_DIR, config.RAW_DIR, config.RESULTS_DIR, config.PAPER_HISTORY_MONTHS, paper.PAPER, paper.OUT)
    old_rank = bench["rank"]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        try:
            bench["rank"], config.PAPER_HISTORY_MONTHS = RANK, 14
            config.DATA_DIR, config.RAW_DIR, config.RESULTS_DIR = tmp, tmp / "raw", tmp / "results"
            paper.PAPER, paper.OUT = tmp / "paper", tmp / "results" / "paper"
            yield tmp
        finally:
            bench["rank"] = old_rank
            (config.DATA_DIR, config.RAW_DIR, config.RESULTS_DIR, config.PAPER_HISTORY_MONTHS,
             paper.PAPER, paper.OUT) = old


def test_same_as_backtest():
    """三处数据拼接、出计划、结算，和回测的原路逐项一致。"""
    w = fake_world()
    with sandbox() as tmp:
        raw, hold, bs = config.RAW_DIR, tmp / "holdout" / "raw", paper.PAPER / "bs"
        write_raw(w, raw, "2025-10-01", "2025-12-31")
        write_raw(w, hold, "2026-01-01", "2026-11-30")
        download_holdout.write_manifest(hold / "daily_by_date", config.RESULTS_DIR / "stage3" / "holdout_manifest.csv")
        old_p = w["prof"]["yq"] <= "2025Q3"
        for q, f in ((old_p, raw / "profit" / "a.parquet"), (~old_p, paper.PAPER / "profit" / "2025Q4_001.parquet")):
            f.parent.mkdir(parents=True)
            w["prof"][q].drop(columns="yq").to_parquet(f, index=False)

        # 按真实顺序运行：12 月末计划 → 1 月末计划 → 2 月 1 日结算 → 2 月末计划 → 3 月 1 日结算
        for act, date in (("plan", "2026-12-31"), ("plan", "2027-01-29"), ("settle", "2027-02-01"),
                          ("plan", "2027-02-26"), ("settle", "2027-03-01")):
            shutil.rmtree(bs, ignore_errors=True)
            write_raw(w, bs, "2026-12-01", date)
            write_assets(w, paper.PAPER / "assets", date, paper.PAPER / "assets" / "index")
            assert main_at(act, date) == 0
        plans = paper.load_plans(paper.OUT / "plans")
        mon = pd.read_csv(paper.OUT / "monthly.csv", encoding="utf-8-sig", index_col=0)
        assert [p["signal"] for p in plans] == ["2026-12-31", "2027-01-29", "2027-02-26"]
        assert mon.index.tolist() == ["2026-12-31", "2027-01-29"]
        assert mon["买入日"].tolist() == ["2027-01-01", "2027-02-01"]
        expect_exit(lambda: main_at("plan", "2027-01-29"), "不能覆盖")
        expect_exit(lambda: main_at("plan", "2027-01-28"), "工作日")

        # 回测的原路：同一段数据放在一个目录里
        one = tmp / "one"
        write_raw(w, one, "2025-10-01", "2027-03-01")
        (one / "profit").mkdir()
        w["prof"].drop(columns="yq").to_parquet(one / "profit" / "a.parquet", index=False)
        d, pool, days = paper.clean_panel(one, "2025-10-01", "2027-03-01")
        idx = w["assets"]["index"].assign(date=lambda x: pd.to_datetime(x["date"]))
        s, held, port = backtest_route(d, pool, days, "2026-12-31")
        for p in plans[:2]:
            want = set(s.loc[held & (s["date"] == p["signal"]), "code"])
            assert set(p["stocks"]) == want and len(want) == config.TOP_N, len(want ^ set(p["stocks"]))
        full = paper.settle(plans, d, pool, days, paper.PAPER / "assets")
        assert np.allclose(full["股票组合"], port["net"].iloc[:2], atol=1e-12)
        # 当天结算时，卖出日停牌的股票只能按最后收盘价估值，所以和事后重算有很小的差别
        assert np.allclose(mon["A3"], full["A3"], atol=1e-4)
        daily, _, held_c = ma.asset_daily(paper.PAPER / "assets", idx)
        sig = [pd.Timestamp(p["signal"]) for p in plans]
        ww, _ = ma.weights(daily, sig)
        for p in plans[:2]:
            assert np.allclose([p["weights"][k] for k in ma.ASSETS], ww.loc[p["signal"]], atol=1e-12)
            b = ma.next_day(pd.DatetimeIndex(idx["date"]), p["signal"])
            assert p["contracts"] == held_c.loc[b].to_dict()              # 今天选中的，次日收盘持有
        # 手工复算第二期：权重 × 各资产收益 − 成本
        r = mon.loc["2027-01-29"]
        gross = (ww.loc[sig[1]] * [r["股票组合"], r["国债"], r["黄金"], r["商品"]]).sum()
        assert 0 < gross - r["A3"] < 1e-3
        assert mon["ETF版"].notna().all() and (mon["ETF版"] != mon["A3"]).all()

        # 封存的 2026 年数据被改动 → 停下
        f = hold / "daily_by_date" / "2026-05-06.parquet"
        f.unlink()
        pd.DataFrame({"code": ["x"]}).to_parquet(f)
        expect_exit(lambda: main_at("settle", "2027-03-01"), "不一致")
    print("test_same_as_backtest 通过")


def test_replay():
    """回放：把"原路"的结果当作第五轮的结果，程序应当报告一致；改动一点就报告不一致。"""
    w = fake_world()
    with sandbox():
        raw, first = config.RAW_DIR, "2024-06-01"
        write_raw(w, raw, first, "2025-12-31")
        (raw / "profit").mkdir()
        w["prof"][w["prof"]["yq"] <= "2025Q3"].drop(columns="yq").to_parquet(raw / "profit" / "a.parquet", index=False)
        write_assets(w, raw / "multi", "2025-12-31", raw / "index")
        paper.merge_raw([raw], [raw / "profit"], first, "2025-11-28", paper.PAPER / "v")
        d, pool, days = paper.clean_panel(paper.PAPER / "v", first, "2025-11-28")
        _, _, port = backtest_route(d, pool, days, run_paper.REPLAY[0])
        idx = w["assets"]["index"].assign(date=lambda x: pd.to_datetime(x["date"]))
        sig, cal = pd.DatetimeIndex(run_paper.REPLAY), pd.DatetimeIndex(idx["date"])
        folder = raw / "multi"
        daily, _, _ = ma.asset_daily(folder, idx[idx["date"] <= "2025-12-31"])
        ww, _ = ma.weights(daily, sig)
        per = pd.DataFrame({"b": [ma.next_day(cal, x) for x in sig[:2]], "s": [ma.next_day(cal, x) for x in sig[1:]]},
                           index=sig[:2])
        rr = ma.period_returns(daily.fillna(0.0), per)
        ix = stage2.index_period_returns(idx, sig)["idx_vwap"]
        five = config.RESULTS_DIR / "stage5"
        five.mkdir(parents=True)
        res = pd.DataFrame({k: ma.combine(ww.loc[sig[:2]], rr.assign(equity=e.reindex(sig[:2])), c)["net"]
                            for k, e, c in (("A3", port["net"], "equity_stock"), ("A1", ix, "equity_index"))})
        ww.rename_axis("date").to_csv(five / "weights.csv", encoding="utf-8-sig")
        res.rename_axis("date").to_csv(five / "monthly_dev.csv", encoding="utf-8-sig")
        assert run_paper.replay(raw, config.RESULTS_DIR) == 0
        (res + 1e-4).rename_axis("date").to_csv(five / "monthly_dev.csv", encoding="utf-8-sig")
        assert run_paper.replay(raw, config.RESULTS_DIR) == 1
    print("test_replay 通过")


def main_at(action: str, date: str) -> int:
    old = run_paper.check_time
    run_paper.check_time = lambda d: None            # 假数据的日期在未来
    try:
        return run_paper.main([action, "--date", date, "--no-download"])
    finally:
        run_paper.check_time = old


def test_download_action():
    """提前下载：指数和期货先下并检查日期，过期就停，不再去下个股。"""
    calls = []
    old = paper.download_assets, paper.check_assets, paper.download_stocks, run_paper.check_time, paper.download_etf
    try:
        run_paper.check_time = lambda d: None
        paper.download_assets = lambda d: calls.append("assets")
        paper.check_assets = lambda f, d, etf: calls.append(("check", etf))
        paper.download_stocks = lambda d, m, shares: calls.append(("stocks", m, shares))
        paper.download_etf = lambda d: calls.append("etf") or ["159985"]       # ETF 限流也算下载完成
        assert run_paper.main(["download", "--date", "2026-12-23"]) == 0
        assert calls == ["assets", ("check", False), ("stocks", False, True), "etf"]
    finally:
        (paper.download_assets, paper.check_assets, paper.download_stocks, run_paper.check_time,
         paper.download_etf) = old
    print("test_download_action 通过")


def test_download_assets():
    """已经更新到当天的文件不重取；ETF 限流就停在那只，下次接着取；ETF 过期只挡结算、不挡计划。"""
    import download_akshare as dl
    import download_multi_asset as dm
    day, asked = "2026-12-23", []
    one = lambda name, **kw: pd.DataFrame({"date": ["2025-06-02", day], **(kw or {"close": 1.0})})  # noqa: E731

    def got(name, df):
        asked.append(name)
        return df

    def etf(s):
        asked.append(s)
        if s == "159980" and len(asked) < 60:
            raise RuntimeError("限流")
        return one(s)

    old = (dm.get_bond, dm.get_gold, dm.get_contract, dl.index_from_sina, paper.get_rf, paper.get_etf, paper.time,
           paper.PAPER, config.PAPER_ETF_PAUSE, dm.START, dm.END)
    try:
        dm.get_bond, dm.get_gold = lambda: got("bond", one("b")), lambda: got("gold", one("g"))
        dm.get_contract = lambda s: got(s, one(s, symbol=s, close=1.0))
        dl.index_from_sina = lambda s: got("index", one(s))
        paper.get_rf, paper.get_etf = lambda d: got("rf", one("rf")), etf
        paper.time, config.PAPER_ETF_PAUSE = type("T", (), {"sleep": staticmethod(lambda s: None)}), 0
        with tempfile.TemporaryDirectory() as tmp:
            paper.PAPER = Path(tmp)
            paper.download_assets(day)
            assert {"bond", "gold", "rf", "index", "M2705"} <= set(asked)
            n = len(asked)
            paper.download_assets(day)
            assert len(asked) == n                                       # 全部跳过
            asked.clear()
            assert paper.download_etf(day) == ["159980", "159981"]
            assert asked == ["511260", "159985", "159980"]               # 失败后不再请求后面的
            paper.check_assets(Path(tmp) / "assets", day, etf=False)
            expect_exit(lambda: paper.check_assets(Path(tmp) / "assets", day, etf=True), "159980")
            asked[:] = ["x"] * 60
            assert paper.download_etf(day) == [] and asked[60:] == ["159980", "159981"]
            paper.check_assets(Path(tmp) / "assets", day, etf=True)
    finally:
        (dm.get_bond, dm.get_gold, dm.get_contract, dl.index_from_sina, paper.get_rf, paper.get_etf, paper.time,
         paper.PAPER, config.PAPER_ETF_PAUSE, dm.START, dm.END) = old
    print("test_download_assets 通过")


def test_download_stocks():
    """假的 BaoStock：只下新日期；月中不存月末名单；股本断点续传，没有报告的股票不重复查。"""
    import download
    import download_holdout as dh
    from test_holdout import FakeResult, fake_bs
    asked = []

    def profit(code, year, quarter):
        asked.append((code, year, quarter))
        cols = ["code", "pubDate", "statDate", "roeAvg", "npMargin", "gpMargin", "netProfit", "epsTTM",
                "MBRevenue", "totalShare", "liqaShare"]
        rows = [] if code == "sh.600001" else [[code, "2026-10-30", "2026-09-30"] + ["1"] * 8]
        return FakeResult(pd.DataFrame(rows, columns=cols))

    def fake():
        b = fake_bs()
        b.query_stock_basic = lambda: FakeResult(pd.DataFrame(
            {"code": ["sh.600000", "sh.600001", "sh.600002"], "ipoDate": "2000-01-01",
             "outDate": ["", "", "2026-05-01"], "type": "1"}))
        b.query_profit_data = profit
        return b

    import baostock
    old = download.bs, download.SLEEP_SECONDS, download.relogin, dh.PAUSE_SECONDS, paper.PAPER, config.PAPER_PAUSE
    old_q = getattr(baostock, "query_profit_data", None)
    try:
        dh.PAUSE_SECONDS = config.PAPER_PAUSE = 0
        baostock.query_profit_data = profit
        with tempfile.TemporaryDirectory() as tmp:
            paper.PAPER = Path(tmp)
            download.bs = b = fake()
            paper.download_stocks("2026-12-24", month_end=False, shares=True)
            assert b.calls[0] == "2026-12-01" and b.calls[-1] == "2026-12-24"
            assert not (Path(tmp) / "bs" / "universe.parquet").exists()
            assert len(asked) == 8 and not any(c == "sh.600002" for c, _, _ in asked)     # 4 个季度 × 2 只在市
            download.bs = b = fake()
            paper.download_stocks("2026-12-31", month_end=True, shares=True)
            assert b.calls[0] == "2026-12-25" and len(asked) == 8                         # 股本不重复下载
            u = pd.read_parquet(Path(tmp) / "bs" / "universe.parquet")
            assert u["date"].unique().tolist() == ["2026-12-31"]
            download.bs = fake()
            paper.download_stocks("2027-01-04", month_end=False, shares=False)
            assert pd.read_parquet(Path(tmp) / "bs" / "universe.parquet")["date"].nunique() == 1
            expect_exit(lambda: paper.download_stocks("2027-01-09", month_end=False, shares=False), "不是交易日")
        assert config.END_DATE == "2025-12-31"                                            # 临时改的区间已恢复
    finally:
        download.bs, download.SLEEP_SECONDS, download.relogin, dh.PAUSE_SECONDS, paper.PAPER, config.PAPER_PAUSE = old
        if old_q is not None:
            baostock.query_profit_data = old_q
    print("test_download_stocks 通过")


if __name__ == "__main__":
    # 可以只跑其中几个，例如 python tests/test_paper.py replay
    tests = {"dates": test_dates, "records": test_records, "download": test_download_stocks, "action": test_download_action,
             "assets": test_download_assets,
             "backtest": test_same_as_backtest, "replay": test_replay}
    for name in sys.argv[1:] or tests:
        tests[name]()
    print("全部通过")
