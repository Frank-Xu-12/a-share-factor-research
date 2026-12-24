"""第二阶段（factors_stage2.py、stage2.py、run_stage2.py）的测试。

运行（在仓库根目录）：
    python tests/test_stage2.py
不需要网络和真实数据。单项测试的期望值都在测试里用 numpy 按定义直接算，不调用被测函数；
最后一项用模拟数据把 run_stage2.py 的样本内、样本外两步完整跑一遍。
"""

import json
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
import config  # noqa: E402
import factors_stage2 as fs2  # noqa: E402
import stage2  # noqa: E402


def close(a, b, tol=1e-10):
    return abs(a - b) < tol


@contextmanager
def patched(**kw):
    """临时改 config 参数（测试用小窗口），结束后恢复。"""
    old = {k: getattr(config, k) for k in kw}
    for k, v in kw.items():
        setattr(config, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(config, k, v)


# ---------------------------------------------------------------------------
# 因子
# ---------------------------------------------------------------------------
def small_daily(n_days=40):
    days = pd.bdate_range("2021-01-01", periods=n_days)
    rows = []
    rng = np.random.default_rng(0)
    for i, day in enumerate(days):
        # A：第 30 天停牌；收益、换手、成交额都已知
        susp = i == 30
        r = 0.0 if susp else 0.01 * ((i % 5) - 2)
        rows.append(dict(date=day, code="sh.600010", ret=r, turn=0.0 if susp else 1.0 + 0.1 * (i % 3),
                         tradable=not susp, amount=0.0 if susp else 1e8 * (1 + i % 4),
                         close=10.0 + 0.01 * i, peTTM=-20.0 if i == n_days - 1 else 15.0,
                         pbMRQ=2.5, float_shares_est=np.nan if susp else 1e8 + 1e6 * i))
        # B：随机数据，只用于凑截面
        rows.append(dict(date=day, code="sz.000001", ret=rng.normal(0, 0.02), turn=2.0,
                         tradable=True, amount=5e8, close=5.0, peTTM=10.0, pbMRQ=1.0,
                         float_shares_est=2e8))
    d = pd.DataFrame(rows)
    d["adj_close"] = d.groupby("code")["ret"].transform(lambda r: 10 * (1 + r).cumprod())
    return days, d


def test_new_factor_values():
    with patched(ABTURN_LONG_WINDOW=30, ABTURN_LONG_MIN_OBS=20):
        days, d = small_daily()
        t = days[-1]
        f = fs2.compute_new_factors(d, [t]).set_index("code").loc["sh.600010"]
        a = d[d["code"] == "sh.600010"].reset_index(drop=True)
        w20, w30 = a.iloc[-20:], a.iloc[-30:]
        t20, t30 = w20[w20["tradable"]], w30[w30["tradable"]]
        # 停牌的第 30 天在 20 日窗口里：有成交日只有 19 天
        assert len(t20) == 19
        assert close(f["abturn"], t20["turn"].mean() / t30["turn"].mean())
        assert close(f["vol20"], np.std(t20["ret"].to_numpy(), ddof=1))
        assert close(f["illiq"], np.mean(np.abs(t20["ret"]) / (t20["amount"] / 1e8)))
        assert close(f["ep"], 1 / -20.0)            # 负市盈率 → 负 EP
        assert close(f["bp"], 1 / 2.5)
        med = np.median(w20["float_shares_est"].dropna())
        assert close(f["size"], np.log(a["close"].iloc[-1] * med))
    print("test_new_factor_values 通过")


def test_no_lookahead():
    """把 t 之后的数据全部改掉，t 的因子不变；lead=1 的版本必须会变。"""
    with patched(ABTURN_LONG_WINDOW=30, ABTURN_LONG_MIN_OBS=20):
        rng = np.random.default_rng(3)
        days = pd.bdate_range("2021-01-01", periods=70)
        codes = [f"sz.{i:06d}" for i in range(20)]
        d = pd.DataFrame([(day, c) for c in codes for day in days], columns=["date", "code"])
        n = len(d)
        d["ret"] = rng.normal(0, 0.02, n)
        d["adj_close"] = 10 * np.exp(d["ret"].to_numpy().reshape(len(codes), -1).cumsum(1)).ravel()
        d["turn"] = rng.uniform(0.5, 5, n)
        d["tradable"] = rng.uniform(size=n) > 0.05
        d["amount"] = rng.uniform(1e7, 1e9, n)
        d["close"] = d["adj_close"]
        d["peTTM"] = rng.uniform(-30, 60, n)
        d["pbMRQ"] = rng.uniform(0.5, 6, n)
        d["float_shares_est"] = rng.uniform(1e8, 1e9, n)
        t = days[49]
        d2 = d.copy()
        after = d2["date"] > t
        for c in ("ret", "adj_close", "turn", "amount", "close", "peTTM", "pbMRQ", "float_shares_est"):
            d2.loc[after, c] = d2.loc[after, c] * 3 + 1
        d2.loc[after, "tradable"] = ~d2.loc[after, "tradable"]
        cols = fs2.OUT_COLS
        f1 = fs2.compute_all(d, [t]).set_index("code")[cols]
        f2 = fs2.compute_all(d2, [t]).set_index("code")[cols]
        assert np.allclose(f1.to_numpy(), f2.to_numpy(), equal_nan=True), "t 之后的数据影响了 t 的因子"
        g1 = fs2.compute_all(d, [t], lead=1).set_index("code")[cols]
        g2 = fs2.compute_all(d2, [t], lead=1).set_index("code")[cols]
        assert not np.allclose(g1.to_numpy(), g2.to_numpy(), equal_nan=True), "测试抓不到多看一天"
    print("test_no_lookahead 通过")


# ---------------------------------------------------------------------------
# 预处理、合成、选股
# ---------------------------------------------------------------------------
def test_neutralize():
    rng = np.random.default_rng(5)
    size = pd.Series(rng.normal(20, 1, 200))
    x = pd.Series(0.7 * size + rng.normal(0, 1, 200))
    x.iloc[3] = np.nan
    with patched(PRE_WINSOR=0.0):
        r = stage2.neutralize_one(x, size)
        ok = x.notna()
        # 手算：标准化后对 [1, size] 做最小二乘，残差再标准化
        z = (x[ok] - x[ok].mean()) / x[ok].std(ddof=1)
        s = (size[ok] - size[ok].mean()) / size[ok].std(ddof=1)
        b = np.cov(z, s, ddof=1)[0, 1] / np.var(s, ddof=1)
        e = z - z.mean() - b * (s - s.mean())
        e = (e - e.mean()) / e.std(ddof=1)
        assert np.allclose(r[ok].to_numpy(), e.to_numpy())
        assert np.isnan(r.iloc[3])
        assert abs(np.corrcoef(r[ok], size[ok])[0, 1]) < 1e-10
    # 缩尾：一个极端值不应主导结果
    x2 = x.copy()
    x2.iloc[0] = 1e6
    r2 = stage2.neutralize_one(x2, size)
    assert r2.abs().max() < 5
    print("test_neutralize 通过")


def test_composite_and_top():
    p = pd.DataFrame({"date": pd.to_datetime(["2021-01-29"] * 5),
                      "turn20_n": [1.0, -1.0, 0.0, np.nan, 2.0],
                      "rev20_n": [0.0, 1.0, np.nan, np.nan, 2.0],
                      "vol20_n": [1.0, 1.0, 1.0, np.nan, np.nan]})
    sel = ["turn20", "rev20", "vol20"]
    s = stage2.composite(p, sel, min_factors=2)
    # 方向：turn20 -1、rev20 +1、vol20 -1
    assert close(s[0], (-1 + 0 - 1) / 3)
    assert close(s[1], (1 + 1 - 1) / 3)
    assert close(s[2], (0 - 1) / 2)
    assert np.isnan(s[3])                         # 0 个因子
    assert close(s[4], (-2 + 2) / 2)
    top = stage2.select_top(p, s, 2)
    assert list(top) == [False, True, False, False, True]
    print("test_composite_and_top 通过")


def test_select_factors():
    ic = pd.DataFrame({"因子": ["turn20", "rev20", "ep", "vol20"],
                       "方向": [-1, 1, 1, -1],
                       "RankIC_NW_t": [-3.0, 1.5, 2.5, 2.2]})
    # turn20 方向对且显著；rev20 不显著；ep 显著；vol20 显著但方向反
    assert stage2.select_factors(ic) == ["turn20", "ep"]
    print("test_select_factors 通过")


def test_index_returns():
    days = pd.to_datetime(["2021-01-28", "2021-01-29", "2021-02-01", "2021-02-25", "2021-02-26",
                           "2021-03-01"])
    idx = pd.DataFrame({"date": days, "open": [1, 1, 10, 1, 1, 12.0],
                        "high": [1, 1, 12, 1, 1, 14.0], "low": [1, 1, 8, 1, 1, 10.0],
                        "close": [100, 101, 10, 103, 105, 12.0]})
    r = stage2.index_period_returns(idx, pd.to_datetime(["2021-01-29", "2021-02-26"]))
    assert close(r.loc["2021-01-29", "idx_close"], 105 / 101 - 1)
    # 次日均价：(10+12+8+10)/4 = 10 → (12+14+10+12)/4 = 12
    assert close(r.loc["2021-01-29", "idx_vwap"], 12 / 10 - 1)
    print("test_index_returns 通过")


def test_rank_members():
    dates = pd.to_datetime(["2020-05-29", "2020-06-30", "2020-07-31", "2020-12-31"])
    rows = []
    for i, d in enumerate(dates):
        for k, c in enumerate(["A", "B", "C", "D", "E"]):
            cap = {"A": 50, "B": 40, "C": 30, "D": 20, "E": 10}[c]
            if c == "E" and d >= pd.Timestamp("2020-06-30"):
                cap = 100                       # E 6 月起变成最大
            rows.append(dict(date=d, code=c, ex_st=(c == "B" and i == 3), ex_new=False,
                             ex_cdr=False, mktcap=float(cap)))
    pool = pd.DataFrame(rows)
    with patched(UNIVERSE_CAP_AVG_MONTHS=2):
        m = stage2.rank_members(pool, 2, 3)
    got = {d: sorted(g["code"]) for d, g in m.groupby("date")}
    # 5 月（第一个月）：按 50,40,30,20,10 排，第 2~3 名 = B、C
    assert got[dates[0]] == ["B", "C"]
    # 6 月调整：E 两个月平均 (10+100)/2 = 55 → 排第 1；第 2~3 名 = A、B
    assert got[dates[1]] == ["A", "B"]
    # 7 月不调整，沿用 6 月
    assert got[dates[2]] == ["A", "B"]
    # 12 月调整：B 是 ST 不合格；E 100、A 50、C 30 → 第 2~3 名 = A、C
    assert got[dates[3]] == ["A", "C"]
    print("test_rank_members 通过")


def test_futures_legs():
    cal = pd.bdate_range("2021-01-25", "2021-04-30")
    t, t1 = pd.Timestamp("2021-01-29"), pd.Timestamp("2021-02-26")
    rows = []
    for d in cal:
        # 合约 2102 在 2021-02-19 到期；2103 在 2021-03-19 到期；2104 在 4-16 到期
        for sym, last in (("IM2102", "2021-02-19"), ("IM2103", "2021-03-19"), ("IM2104", "2021-04-16")):
            if d <= pd.Timestamp(last):
                px = 100.0 + (d - cal[0]).days * 0.1 + int(sym[-1])
                rows.append(dict(date=d, symbol=sym, open=px - 1, high=px + 1, low=px - 1,
                                 close=px + 1))
    fut = pd.DataFrame(rows)
    r = stage2.futures_period_returns(fut, cal, [t, t1, pd.Timestamp("2021-03-31")])
    # b = 2-01，s = 3-01：2102 在 s 前到期，选 2103；价格 (开+高+低+收)/4 = px
    b, s_ = pd.Timestamp("2021-02-01"), pd.Timestamp("2021-03-01")
    px = lambda d, k: 100.0 + (d - cal[0]).days * 0.1 + k  # noqa: E731
    assert r.loc[t, "contract_vwap"] == "IM2103"
    assert close(r.loc[t, "fut_vwap"], px(s_, 3) / px(b, 3) - 1)
    # 收盘口径：t 开、t1 平，t1 = 2-26 时 2102 已到期 → 也是 2103，用收盘价 px + 1
    assert r.loc[t, "contract_close"] == "IM2103"
    assert close(r.loc[t, "fut_close"], (px(t1, 3) + 1) / (px(t, 3) + 1) - 1)
    print("test_futures_legs 通过")


def test_stock_betas():
    with patched(BETA_WINDOW=30, BETA_MIN_OBS=20):
        rng = np.random.default_rng(9)
        days = pd.bdate_range("2021-01-01", periods=40)
        m = rng.normal(0, 0.01, 40)
        idx = pd.DataFrame({"date": days, "close": 100 * np.cumprod(1 + m)})
        mret = idx["close"].pct_change().to_numpy()
        x = 1.5 * mret + rng.normal(0, 0.002, 40)
        trad = np.ones(40, bool)
        trad[35] = False                         # 停牌日不参与
        d = pd.DataFrame({"date": days, "code": "A", "ret": np.where(trad, x, 0.0), "tradable": trad})
        b = stage2.stock_betas(d, idx, [days[-1]]).set_index("code")["beta"]
        sel = np.zeros(40, bool)
        sel[10:40] = True                        # 最后 30 天
        sel &= trad & ~np.isnan(mret)
        xx, mm = x[sel], mret[sel]
        exp = np.sum((xx - xx.mean()) * (mm - mm.mean())) / np.sum((mm - mm.mean()) ** 2)
        assert close(b["A"], exp, 1e-9)
    print("test_stock_betas 通过")


def test_hedge_sources():
    """期货 → 代理基差 → 固定贴水 三种对冲口径按月份正确切换。"""
    dates = pd.to_datetime(["2021-01-29", "2021-02-26", "2021-03-31"])
    panel = pd.DataFrame({"date": dates, "code": "A", "ret_vwap": [0.02, 0.03, 0.01],
                          "delisted": False})
    members = pd.Series(True, index=panel.index)
    idx = pd.DataFrame({"idx_vwap": [0.01, 0.01, 0.01], "idx_close": np.nan}, index=dates)
    fut = pd.DataFrame({"fut_vwap": [np.nan, np.nan, 0.005], "fut_close": np.nan}, index=dates)
    proxy = pd.DataFrame({"basis_vwap": [np.nan, 0.004, 0.009], "basis_close": np.nan}, index=dates)
    with patched(MAIN_DISCOUNT=0.06, FUTURES_COST_PER_SIDE=0.0):
        p = stage2.strategy_returns(panel, members, "ret_vwap", idx, fut, 1.0, proxy)
    assert list(p["hedge_src"]) == ["指数+固定贴水", "指数+代理期货基差", "期货"]
    assert np.allclose(p["fut"], [0.01 + 0.005, 0.01 + 0.004, 0.005])
    assert np.allclose(p["hedge"], p["net"] - p["fut"])       # panel 没有 beta 列 → 比例 1
    # 有 beta：对冲比例 = 持仓 beta 平均
    panel["beta"] = [0.5, 0.8, np.nan]
    with patched(MAIN_DISCOUNT=0.06, FUTURES_COST_PER_SIDE=0.0):
        p = stage2.strategy_returns(panel, members, "ret_vwap", idx, fut, 1.0, proxy)
    assert np.allclose(p["hedge_ratio"], [0.5, 0.8, 1.0])
    assert np.allclose(p["hedge"], p["net"] - p["hedge_ratio"] * p["fut"])
    assert np.allclose(p["hedge_1to1"], p["net"] - p["fut"])
    print("test_hedge_sources 通过")


# ---------------------------------------------------------------------------
# 端到端：模拟数据跑 run_stage2 两步
# ---------------------------------------------------------------------------
def make_fake(tmp: Path):
    rng = np.random.default_rng(11)
    days = pd.bdate_range("2016-01-01", "2024-06-28")
    codes = [f"sz.{i:06d}" for i in range(560)]
    nd, nc = len(days), len(codes)
    level = rng.lognormal(0, 0.5, nc)
    ret = rng.normal(0, 0.02, (nd, nc))
    turn = level * rng.lognormal(0, 0.3, (nd, nc))
    trad = rng.uniform(size=(nd, nc)) > 0.02
    ret[~trad] = 0.0
    closep = 10 * np.cumprod(1 + ret, axis=0)
    d = pd.DataFrame({
        "date": np.repeat(days, nc), "code": np.tile(codes, nd),
        "ret": ret.ravel(), "adj_close": closep.ravel(), "close": closep.ravel(),
        "turn": np.where(trad, turn, 0.0).ravel(), "tradable": trad.ravel(),
        "amount": np.where(trad, turn * 1e7, 0.0).ravel(),
        "peTTM": rng.uniform(-20, 80, nd * nc), "pbMRQ": rng.uniform(0.5, 8, nd * nc),
        "float_shares_est": np.where(trad, np.tile(1e8 * level, (nd, 1)), np.nan).ravel()})
    d = d.sort_values(["code", "date"], ignore_index=True)
    clean = tmp / "clean"
    raw = tmp / "raw"
    (raw / "index").mkdir(parents=True)
    clean.mkdir()
    d.to_parquet(clean / "daily.parquet", index=False)

    s = pd.Series(days)
    me = s[s >= "2017-01-01"].groupby(s.dt.to_period("M")).max().tolist()
    pool = pd.DataFrame([(t, c) for t in me for c in codes], columns=["date", "code"])
    pool["in_pool"] = True
    pool["ex_st"] = False
    pool["ex_new"] = False
    pool["ex_cdr"] = False
    # 总市值：前 480 只大、后 80 只小，排名区间 1~480 正好选中前 480 只
    cap = {c: (1e10 if i < 480 else 1e8) * (1 + i % 7) for i, c in enumerate(codes)}
    pool["mktcap"] = pool["code"].map(cap)
    pool.to_parquet(clean / "pool.parquet", index=False)

    # 下月收益：埋入换手率和反转的信号（低换手、近期跌得多的股票下月更好）
    fac = fs2.compute_all(d, me)
    f = pool[["date", "code"]].merge(fac, on=["date", "code"], how="left")
    z = lambda c: f.groupby("date")[c].rank(pct=True).fillna(0.5) - 0.5  # noqa: E731
    ret_next = -0.03 * z("turn20") + 0.02 * z("rev20") + rng.normal(0.005, 0.06, len(f))
    nxt = dict(zip(me[:-1], me[1:]))
    fwd = f[["date", "code"]].copy()
    fwd["next_date"] = fwd["date"].map(nxt)
    fwd["ret_close"] = np.where(fwd["next_date"].notna(), ret_next, np.nan)
    fwd["ret_vwap"] = fwd["ret_close"] + rng.normal(0, 0.002, len(f))
    fwd.loc[fwd["date"] == me[-2], "ret_vwap"] = np.nan        # 和真实数据一样：最后一期均价口径无收益
    fwd["ret_vwap_d50"] = fwd["ret_vwap"]
    fwd["delisted"] = False
    fwd["delisted_close"] = False
    fwd.to_parquet(clean / "fwd_returns.parquet", index=False)

    mem = [(t.strftime("%Y-%m-%d"), "2016-12-12", c, "x") for t in me for c in codes[:480]]

    # 指数：月末收盘的月收益 = 成分股 ret_close 等权 − 0.3%（模拟市值加权的差别）
    memdf = pd.DataFrame(mem, columns=["date", "u", "code", "n"])
    memdf["date"] = pd.to_datetime(memdf["date"])
    ew = fwd.merge(memdf[["date", "code"]], on=["date", "code"]).groupby("date")["ret_close"].mean()
    lvl = pd.Series(np.nan, index=days)
    v = 5000.0
    lvl[me[0]] = v
    for t in me[:-1]:
        v *= 1 + ew[t] - 0.003
        lvl[nxt[t]] = v
    lvl = lvl.ffill().bfill()
    pd.DataFrame({"date": days.strftime("%Y-%m-%d"), "open": lvl.values, "high": lvl.values,
                  "low": lvl.values, "close": lvl.values}
                 ).to_parquet(raw / "index" / "sh.000852.parquet", index=False)

    # 期货：2020-01 起有合约，每个合约到期月第三个星期五到期，价格 = 指数 × (1 − 8% × 剩余天数/365)
    rows = []
    for p in pd.period_range("2020-01", "2024-09", freq="M"):
        first = p.to_timestamp()
        expiry = first + pd.Timedelta(days=(4 - first.weekday()) % 7 + 14)
        live = days[(days >= first - pd.DateOffset(months=2)) & (days <= expiry)
                    & (days >= pd.Timestamp("2020-01-02"))]
        for dd in live:
            px = lvl[dd] * (1 - 0.08 * (expiry - dd).days / 365)
            rows.append(dict(date=dd.strftime("%Y-%m-%d"), symbol=f"IM{p.strftime('%y%m')}",
                             variety="IM", open=px, high=px, low=px, close=px))
    pd.DataFrame(rows).to_parquet(raw / "futures.parquet", index=False)
    return clean, raw


def test_end_to_end():
    import run_stage2
    bms = {"zz1000": {"name": "中证1000", "index": "sh.000852", "future": "IM", "rank": (1, 480)}}
    with tempfile.TemporaryDirectory() as tmp, patched(IS_END="2021-12-31", BENCHMARKS=bms,
                                                       UNIVERSE_CAP_AVG_MONTHS=1):
        tmp = Path(tmp)
        clean, raw = make_fake(tmp)
        out = tmp / "out"
        args = ["--bench", "zz1000", "--clean-dir", str(clean), "--raw-dir", str(raw),
                "--out-dir", str(out)]
        assert run_stage2.main(["--phase", "is"] + args) == 0, "样本内阶段自检没有全部通过"
        sel = json.loads((out / "selection.json").read_text(encoding="utf-8"))
        assert "turn20" in sel["selected"] and "rev20" in sel["selected"], sel
        m_is = pd.read_csv(out / "monthly_is.csv", parse_dates=["date"])
        assert m_is["date"].max() <= pd.Timestamp("2021-12-31")
        assert run_stage2.main(["--phase", "oos"] + args) == 0, "样本外阶段自检没有全部通过"
        m = pd.read_csv(out / "monthly_oos.csv", parse_dates=["date"])
        assert m["date"].max() > pd.Timestamp("2021-12-31")
        # 2020 年以前没有期货，用指数 + 固定贴水；之后用期货，贴水收敛约年化 8%
        assert (m.loc[m["date"] < "2019-12-01", "hedge_src"] == "指数+固定贴水").all()
        fm = m[m["date"] >= "2020-01-31"]
        assert (fm["hedge_src"] == "期货").all()
        ann = fm["basis_cost"].mean() * 12
        assert 0.06 < ann < 0.10, ann
        # 样本内部分两次运行结果必须完全一样（截面运算只用当月数据）
        a = m_is.set_index("date")["net"]
        b = m.set_index("date")["net"].reindex(a.index)
        assert np.allclose(a, b)
        assert (out / "stage2_report.md").exists() and (out / "stage2_is_report.md").exists()
        # 篡改 selection.json，样本外阶段必须拒绝运行
        sel["selected"] = sel["selected"][:1]
        (out / "selection.json").write_text(json.dumps(sel), encoding="utf-8")
        assert run_stage2.main(["--phase", "oos"] + args) == 1
    print("test_end_to_end 通过")


if __name__ == "__main__":
    test_new_factor_values()
    test_no_lookahead()
    test_neutralize()
    test_composite_and_top()
    test_select_factors()
    test_index_returns()
    test_rank_members()
    test_futures_legs()
    test_stock_betas()
    test_hedge_sources()
    test_end_to_end()
    print("全部通过")
