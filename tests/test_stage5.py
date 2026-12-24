"""第五轮（multi_asset.py、spread.py、run_stage5.py、download_multi_asset.py）的测试。

运行（仓库根目录）：python tests/test_stage5.py
期望值手算或按定义逐日重算；重点检查改掉未来数据后信号和权重都不变。
最后一项用模拟数据把 run_stage5.py 完整跑一遍。
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
import config  # noqa: E402
import multi_asset as ma  # noqa: E402
import spread  # noqa: E402
import stage3  # noqa: E402

T = pd.Timestamp


def test_risk_parity():
    # 不相关时权重与波动率成反比
    sd = np.array([0.2, 0.04, 0.1, 0.1])
    w = ma.risk_parity(np.diag(sd ** 2))
    assert np.allclose(w, (1 / sd) / (1 / sd).sum())
    # 任意协方差：风险贡献都是 1/4
    rng = np.random.default_rng(0)
    for _ in range(20):
        a = rng.normal(size=(300, 4)) @ rng.normal(size=(4, 4)) * sd
        cov = np.cov(a.T)
        w = ma.risk_parity(cov)
        assert (w > 0).all() and np.allclose(ma.risk_share(w, cov), 0.25, atol=1e-9)
    print("test_risk_parity 通过")


def test_commodity_roll():
    cal = pd.bdate_range("2021-03-01", periods=8)
    # M2105 每天涨 1%，M2109 每天涨 2%，价位差一倍；第 3 天收盘后 M2109 持仓量反超，第 5 天又落后
    a, b = 100 * 1.01 ** np.arange(8), 200 * 1.02 ** np.arange(8)
    oi_a, oi_b = [9, 9, 9, 5, 5, 9, 9, 9], [1, 1, 1, 6, 6, 1, 1, 1]
    raw = pd.concat([pd.DataFrame({"date": cal, "symbol": "M2105", "close": a, "oi": oi_a}),
                     pd.DataFrame({"date": cal, "symbol": "M2109", "close": b, "oi": oi_b})])
    r, held = ma.commodity_returns(raw, cal)
    # 第 3 天收盘选中（下标 3）→ 第 4 天收盘换 → 第 5 天起赚新合约；之后不往回换
    assert list(held[1:]) == ["M2105"] * 3 + ["M2109"] * 4
    c = 2 * config.S5_COST["commodity"]
    assert np.isnan(r.iloc[:2]).all()
    assert np.allclose(r.iloc[2:], [0.01, 0.01, 0.01 - c, 0.02, 0.02, 0.02])   # 换月价差不计入收益
    # 不拿进交割月：2021-05 里不能持有 M2105，即使它持仓量最大
    d2 = pd.DatetimeIndex([T("2021-04-30"), T("2021-05-06")])
    s = ma.roll_schedule(pd.DataFrame({"M2105": [9.0, 9.0], "M2109": [1.0, 1.0]}, index=d2))
    assert list(s) == ["M2105", "M2109"]
    print("test_commodity_roll 通过")


def test_periods_and_combine():
    cal = pd.bdate_range("2021-01-25", "2021-04-05")
    me = [T("2021-01-29"), T("2021-02-26"), T("2021-03-31")]
    per = pd.DataFrame({"b": [ma.next_day(cal, t) for t in me[:-1]],
                        "s": [ma.next_day(cal, t) for t in me[1:]]}, index=me[:-1])
    assert per.iloc[0].tolist() == [T("2021-02-01"), T("2021-03-01")]
    rng = np.random.default_rng(1)
    d = pd.DataFrame(rng.normal(0, 0.01, (len(cal), 4)), index=cal, columns=ma.ASSETS)
    r = ma.period_returns(d, per)
    exp = (1 + d.loc["2021-02-02":"2021-03-01", "gold"]).prod() - 1
    assert np.isclose(r.loc[me[0], "gold"], exp)
    w = pd.DataFrame([[0.1, 0.6, 0.1, 0.2], [0.2, 0.5, 0.2, 0.1]], index=per.index, columns=ma.ASSETS)
    x = ma.combine(w, r, "equity_index")
    k = config.S5_COST
    assert np.isclose(x["cost"].iloc[0], 0.1 * k["equity_index"] + 0.9 * 0.0002)
    g0 = (w.iloc[0] * r.iloc[0]).sum()
    tr = (w.iloc[1] - w.iloc[0] * (1 + r.iloc[0]) / (1 + g0)).abs()
    assert np.isclose(x["cost"].iloc[1], tr["equity"] * k["equity_index"] + tr.iloc[1:].sum() * 0.0002)
    # 期货版：每月按全部股票仓位收一开一平
    y = ma.combine(w, r, "future")
    assert np.isclose(y["cost"].iloc[1], 2 * 0.2 * k["future"] + tr.iloc[1:].sum() * 0.0002)
    # 日度净值和月度结果一致
    nav = ma.daily_nav(w, d, per, x["cost"])
    m0 = (1 + nav.loc[:"2021-03-01"]).prod() - 1
    assert abs(m0 - x["net"].iloc[0]) < 1e-5 and nav.index.is_unique
    print("test_periods_and_combine 通过")


def test_weights_no_lookahead():
    cal = pd.bdate_range("2019-01-01", periods=400)
    rng = np.random.default_rng(2)
    d = pd.DataFrame(rng.normal(0, [0.015, 0.002, 0.008, 0.01], (400, 4)), index=cal, columns=ma.ASSETS)
    t = cal[300]
    w, err = ma.weights(d, [t])
    d2 = d.copy()
    d2.loc[d2.index > t] = rng.normal(0, 1, (99, 4))
    pd.testing.assert_frame_equal(w, ma.weights(d2, [t])[0])
    assert err < 1e-9 and w.loc[t, "bond"] > 0.5
    print("test_weights_no_lookahead 通过")


def fake_futures(variety, cal, level, disc, months):
    """每个合约价格 = 指数 × (1 − disc(剩余天数) × 剩余天数/365)。"""
    rows = []
    for m in pd.period_range(months[0], months[1], freq="M"):
        s = f"{variety}{m.strftime('%y%m')}"
        exp = stage3.expiry_of(s)
        # 和真实规则一样：当月、下月、随后两个季月
        q = m.month % 3 == 0
        live = cal[(cal <= exp) & (cal > exp - pd.Timedelta(days=240 if q else 62))]
        for d in live:
            n = (exp - d).days
            px = level[d] * (1 - disc(n) * n / 365)
            rows.append({"date": f"{d:%Y-%m-%d}", "symbol": s, "variety": variety, "open": px, "high": px,
                         "low": px, "close": px, "settle": px, "volume": 1000.0 + n, "oi": 1.0})
    return pd.DataFrame(rows)


def test_spread():
    cal = pd.bdate_range("2020-06-01", "2021-06-30")
    level = pd.Series(5000.0, index=cal)
    f = fake_futures("IC", cal, level, lambda n: 0.15 if n < 60 else 0.05, ("2020-06", "2021-12"))
    tab = spread.basis_table(f, level)
    assert tab["days"].min() >= config.S5_MIN_DAYS
    assert np.allclose(tab["basis"], np.where(tab["days"] < 60, -0.15, -0.05))
    b1, b2 = spread.signals(tab, "B1"), spread.signals(tab, "B2")
    day = T("2021-01-04")
    assert b2.loc[day].tolist() == ["IC2101", "IC2106"]
    n = tab[tab["date"] == day].set_index("symbol")["days"]
    assert n[b1.loc[day, "long"]] < 60 <= n[b1.loc[day, "short"]]
    # 剩余不足 10 天换到下月
    assert b2.loc[T("2021-01-06"), "long"] == "IC2102"

    # 逐日独立重算，和矩阵算法比对
    x = spread.backtest(f, b2, cal, 0.0002)
    px = f.assign(date=pd.to_datetime(f["date"])).pivot(index="date", columns="symbol", values="close")
    for i in range(3, len(cal)):
        d, d1, s0, s1 = cal[i], cal[i - 1], b2.loc[cal[i - 2]], b2.loc[cal[i - 1]]
        g = px.at[d, s0["long"]] / px.at[d1, s0["long"]] - px.at[d, s0["short"]] / px.at[d1, s0["short"]]
        n_trade = 2 * int(s0["long"] != s1["long"]) + 2 * int(s0["short"] != s1["short"])
        assert np.isclose(x.at[d, "gross"], g, atol=1e-12) and np.isclose(x.at[d, "cost"], n_trade * 0.0002)
    # 指数不动、近月贴水更深：每年大约赚两者贴水之差 10%
    assert 0.07 < x["gross"].mean() * 252 < 0.13

    # 改掉之后的价格，之前的信号不变；信号当天和次日都不计收益
    late = f.copy()
    late.loc[late["date"] > "2021-01-04", "close"] *= 0.5
    for rule, s in (("B1", b1), ("B2", b2)):
        pd.testing.assert_frame_equal(s.loc[:day], spread.signals(spread.basis_table(late, level), rule).loc[:day])
    assert np.isnan(x["net"].iloc[0]) and x["gross"].iloc[1] == 0 and np.isclose(x["cost"].iloc[1], 0.0004)
    v = spread.capacity(tab, b2, 200)
    row = f[(f["date"] == "2021-01-04") & (f["symbol"] == "IC2101")].iloc[0]
    assert np.isclose(v[day], row["close"] * row["volume"] * 200)
    print("test_spread 通过")


def test_choose():
    import run_stage5
    t = pd.DataFrame({"夏普": [1.0, 1.3, 1.25, 0.5, 0.6], "最大回撤": [-0.05, -0.06, -0.05, -0.02, -0.01]},
                     index=["A1", "A2", "A3", "B2", "B1"])
    assert run_stage5.choose(t, "A1", ["A2", "A3"], True) == "A3"          # A2 回撤更深
    assert run_stage5.choose(t, "B2", ["B1"], False) == "B2"               # 只高 0.1
    print("test_choose 通过")


def test_download_contracts():
    import download_multi_asset as dm
    c = dm.contracts()
    assert "M2101" in c and "TA2509" in c and "CU1910" in c and len(set(c)) == len(c)
    assert "M2103" not in c and "M1909" not in c
    x = dm.clip(pd.DataFrame({"date": ["2015-11-30", "2026-01-05", "2020-01-02"], "v": [1, 2, 3]}))
    assert x["v"].tolist() == [3]                                          # 不留 2026 年的数据
    # 三家交易所的合约写法统一；其他品种、期权和小计行去掉
    dce = pd.DataFrame({"variety": ["M", "M", "Y", "M"], "symbol": ["m1605", "m1609", "y1605", "m1605-C-2400"],
                        "close": [2400.0, 2500.0, 1, 1], "volume": [1, 2, 3, 4], "open_interest": [5, 6, 7, 8]})
    n = dm.normalize_exchange(dce, "M", "2016-01-04")
    assert n["symbol"].tolist() == ["M1605", "M1609"] and n["oi"].tolist() == [5, 6]
    czce = pd.DataFrame({"variety": "TA", "symbol": ["TA912", "TA001", "TA005"], "close": [1.0, 2.0, 3.0],
                         "volume": 1, "open_interest": 1})
    assert dm.normalize_exchange(czce, "TA", "2019-06-03")["symbol"].tolist() == ["TA1912", "TA2001", "TA2005"]
    shfe = pd.DataFrame({"variety": ["CU"], "symbol": ["CU1602"], "close": [""], "volume": [0], "open_interest": [9]})
    assert np.isnan(dm.normalize_exchange(shfe, "CU", "2016-01-04")["close"][0])       # 当天没成交
    print("test_download_contracts 通过")


def test_dce_yearly():
    """大商所年度文件的几种格式：zip 里的 GBK csv、叫 .csv 的 xlsx、普通 xlsx。"""
    import io
    import zipfile
    import download_multi_asset as dm
    want = [("2016-01-04", "M1605", 2400.0, 1200.0, 3000.0), ("2016-01-05", "M1609", 2410.0, 5.0, 60.0)]
    text = ("合约,日期,前收盘价,收盘价,成交量,成交金额,持仓量\r\n"
            'm1605,20160104,2390,"2,400","1,200",9,"3,000"\r\n'
            "m1609,20160105,2400,2410,5,9,60\r\n"
            "m1605-C-2400,20160105,1,1,1,1,1\r\n小计,,,,,,\r\n")
    z = io.BytesIO()
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("m.csv", text.encode("gb18030"))
    x = io.BytesIO()
    with pd.ExcelWriter(x) as w:
        pd.DataFrame([["m1605", 20160104, 2400, 1200, 3000], ["m1609", 20160105, 2410, 5, 60]],
                     columns=["合约", "日期", "收盘价", "成交量", "持仓量"]).to_excel(w, index=False, startrow=1)
    d = io.BytesIO()
    pd.DataFrame({"合约": ["m1605", "m1609"], "日期": pd.to_datetime(["2016-01-04", "2016-01-05"]),
                  "收盘价": [2400, 2410], "成交量": [1200, 5], "持仓量": [3000, 60]}).to_excel(d, index=False)
    for raw in (z, x, d):
        got = dm.parse_dce_yearly(raw.getvalue())
        assert [tuple(r) for r in got.itertuples(index=False)] == want, got
    assert dm.parse_dce_yearly(text.replace("m16", "y16").encode()).empty        # 下错品种
    print("test_dce_yearly 通过")


def test_download_flow():
    """假的下载接口：交易所逐月、新浪逐合约、合并、断点续传都走一遍。"""
    import types
    import download_multi_asset as dm
    cal = pd.bdate_range("2019-08-01", "2019-11-29")
    px = {d.strftime("%Y-%m-%d"): 100.0 + i for i, d in enumerate(cal)}
    calls = []

    def exchange(v, fmt):
        def f(date):
            calls.append((v, date))
            day = f"{date[:4]}-{date[4:6]}-{date[6:]}"
            return pd.DataFrame({"variety": v, "symbol": [fmt], "close": [px[day]], "volume": [1],
                                 "open_interest": [2]})
        return f

    def sina(symbol):
        if int(symbol[-4:]) > 2605:
            return pd.DataFrame(columns=["date", "close", "volume", "hold"])
        return pd.DataFrame({"date": list(px), "close": list(px.values()), "volume": 1, "hold": 2})

    # TA006 不是登记过的交割月份，合并时要去掉
    def czce(date):
        d = exchange("TA", "TA001")(date)
        return pd.concat([d, d.assign(symbol="TA006")], ignore_index=True)

    fake = types.SimpleNamespace(futures_daily_shfe=exchange("CU", "CU2001"),
                                 futures_daily_czce=czce, futures_zh_daily_sina=sina)
    with tempfile.TemporaryDirectory() as tmp:
        old = (config.RAW_DIR, dm.OUT, dm.time.sleep, sys.modules.get("akshare"))
        config.RAW_DIR, dm.OUT, dm.time.sleep = Path(tmp), Path(tmp) / "multi", lambda s: None
        sys.modules["akshare"] = fake
        try:
            (Path(tmp) / "index").mkdir()
            pd.DataFrame({"date": list(px)}).to_parquet(Path(tmp) / "index" / "sh.000852.parquet")
            try:
                dm.download_commodities()
                raise AssertionError("缺豆粕时应当停下")
            except SystemExit as e:
                assert "M 2019-08" in str(e) and not (dm.OUT / "commodity.parquet").exists()
            (dm.OUT / "dce_manual").mkdir()
            ds = [d for d in px if d <= "2019-09-30"]
            pd.DataFrame({"合约": "m2001", "日期": [d.replace("-", "") for d in ds], "收盘价": [px[d] for d in ds],
                          "成交量": 1, "持仓量": 2}).to_excel(dm.OUT / "dce_manual" / "豆粕.xlsx", index=False)
            dm.download_commodities()
            c = pd.read_parquet(dm.OUT / "commodity.parquet")
            assert set(c["symbol"].str[-2:]) <= {f"{m:02d}" for m in range(1, 13)} and "TA2006" not in set(
                c.loc[c["source"] == "交易所", "symbol"])
            assert not c.duplicated(["date", "symbol"]).any()
            assert c.loc[c["source"] == "交易所", "date"].max() == "2019-09-30"
            assert c.loc[c["source"] == "新浪", "date"].min() == "2019-10-01"
            for s in ("TA2001", "M2001"):
                assert c[c["symbol"] == s].set_index("date")["close"].to_dict() == px                       # 两段接起来，一天不多一天不少
            n = len(calls)
            dm.download_commodities()
            assert len(calls) == n                         # 续传不重复请求
        finally:
            config.RAW_DIR, dm.OUT, dm.time.sleep = old[:3]
            sys.modules.pop("akshare")
            if old[3] is not None:
                sys.modules["akshare"] = old[3]
    print("test_download_flow 通过")


def test_end_to_end():
    import run_stage5
    rng = np.random.default_rng(7)
    cal = pd.bdate_range("2015-12-01", "2025-12-31")
    n = len(cal)
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "raw"
        (raw / "index").mkdir(parents=True)
        (raw / "multi").mkdir(parents=True)
        ds = cal.strftime("%Y-%m-%d")
        lv = {}
        for code in ("sh.000300", "sh.000016", "sh.000905", "sh.000852"):
            x = 5000 * np.cumprod(1 + rng.normal(0.0002, 0.013, n))
            lv[code] = pd.Series(x, index=cal)
            pd.DataFrame({"date": ds, "open": x, "high": x, "low": x, "close": x}).to_parquet(
                raw / "index" / f"{code}.parquet", index=False)
        clean = 100 * np.cumprod(1 + rng.normal(0.00005, 0.002, n))
        total = 100 * np.cumprod(1 + np.r_[0, clean[1:] / clean[:-1] - 1] + 0.03 / 252)
        pd.DataFrame({"date": ds, "total": total, "clean": clean, "source": "模拟"}).to_parquet(
            raw / "multi" / "bond.parquet", index=False)
        pd.DataFrame({"date": ds, "close": 3 * np.cumprod(1 + rng.normal(0.0003, 0.008, n))}).to_parquet(
            raw / "multi" / "gold.parquet", index=False)
        pd.DataFrame({"date": ds, "y1": 0.02}).to_parquet(raw / "multi" / "rf.parquet", index=False)
        com = []
        for v, months in config.S5_COMMODITIES.items():
            px = 3000 * np.cumprod(1 + rng.normal(0, 0.011, n))
            for y in range(2016, 2027):
                for m in months:
                    s, end = f"{v}{y % 100:02d}{m:02d}", T(y, m, 15)
                    k = (cal <= end) & (cal > end - pd.Timedelta(days=360))
                    if not k.any():
                        continue
                    left = (end - cal[k]).days.to_numpy()
                    com.append(pd.DataFrame({"date": ds[k], "symbol": s, "close": px[k] * (1 + left / 3000),
                                             "volume": 1.0, "oi": 1e4 / (1 + abs(left - 90))}))
        pd.concat(com).to_parquet(raw / "multi" / "commodity.parquet", index=False)
        near = lambda d: 0.12 if d < 60 else 0.06  # noqa: E731
        parts = {v: fake_futures(v, cal[cal >= start], lv[config.S5_SPREAD_INDEX[v]], near, (start[:7], "2026-06"))
                 for v, start in (("IF", "2015-12-01"), ("IC", "2015-12-01"), ("IH", "2015-12-01"), ("IM", "2022-07-22"))}
        pd.concat([parts[v] for v in ("IF", "IC", "IM")]).to_parquet(raw / "futures.parquet", index=False)
        parts["IH"].to_parquet(raw / "multi" / "ih.parquet", index=False)
        me = cal.to_series().groupby(cal.to_period("M")).max()
        me = me[(me >= "2017-01-01") & (me <= "2025-11-30")].iloc[:-1]
        csv = Path(tmp) / "s3.csv"
        pd.DataFrame({run_stage5.STOCK_COL: rng.normal(0.01, 0.06, len(me))},
                     index=pd.DatetimeIndex(me, name="date")).to_csv(csv, encoding="utf-8-sig")
        out = Path(tmp) / "out"
        args = ["--raw-dir", str(raw), "--stage3-csv", str(csv), "--out-dir", str(out)]
        assert run_stage5.main(args + ["--note", "测试"]) == 0, "自检没有全部通过"
        log = pd.read_csv(out / "log.csv", encoding="utf-8-sig")
        assert len(log) == 6 and log["夏普"].notna().all()
        mon = pd.read_csv(out / "monthly_dev.csv", encoding="utf-8-sig", index_col=0)
        assert len(mon) == 106 and mon["C1"].notna().sum() > 80
        # 埋入的贴水：A2 每年比 A1 多大约 权重 × 12%；B2 每年大约 6%
        w = pd.read_csv(out / "weights.csv", encoding="utf-8-sig", index_col=0)
        gain = (mon["A2"] - mon["A1"]).mean() * 12
        assert abs(gain / (w["equity"].mean() * 0.12) - 1) < 0.35, gain
        assert 0.03 < mon["B2"].mean() * 12 < 0.09
        sel = json.loads((out / "selection.json").read_text(encoding="utf-8"))
        assert sel["B"] in ("B1", "B2") and "B2" in sel["passed"]
    print("test_end_to_end 通过")


if __name__ == "__main__":
    test_risk_parity()
    test_commodity_roll()
    test_periods_and_combine()
    test_weights_no_lookahead()
    test_spread()
    test_choose()
    test_download_contracts()
    test_dce_yearly()
    test_download_flow()
    test_end_to_end()
    print("全部通过")
