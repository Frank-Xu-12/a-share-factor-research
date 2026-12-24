"""第三轮（factors_stage3.py、stage3.py、run_stage3.py）的测试。

运行（仓库根目录）：python tests/test_stage3.py
期望值在测试里手算或按定义直接算；最后一项用模拟数据把 run_stage3.py 完整跑一遍。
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
import factors_stage3 as fs3  # noqa: E402
import stage2  # noqa: E402
import stage3  # noqa: E402
from test_stage2 import make_fake, patched  # noqa: E402

T = pd.Timestamp
# 各季报的公布日：一季报 4-28、中报 8-28、三季报 10-28、年报次年 4-20
PUB = {1: (0, 4, 28), 2: (0, 8, 28), 3: (0, 10, 28), 4: (1, 4, 20)}


def make_reports(code, single: dict, roe=None, gpm=None):
    """single：{(年, 季): 单季净利润}。生成累计值形式的季报。"""
    rows = []
    for (y, q), _ in sorted(single.items()):
        ytd = sum(single.get((y, k), np.nan) for k in range(1, q + 1))
        dy, m, day = PUB[q]
        rows.append({"code": code, "pub": T(y + dy, m, day), "q": y * 4 + q - 1,
                     "stat": T(y, 3 * q, 1) + pd.offsets.MonthEnd(0), "netProfit": ytd,
                     "roeAvg": (roe or {}).get((y, q), 0.1), "gpMargin": (gpm or {}).get((y, q), 0.3)})
    return pd.DataFrame(rows)


def keys_of(*dates, code="A", mktcap=1000.0, pb=2.0):
    return pd.DataFrame([{"date": T(x), "code": code, "mktcap": mktcap, "pbMRQ": pb} for x in dates])


def test_values_and_timing():
    single = {(y, q): 10.0 * (y - 2015) + q for y in range(2016, 2020) for q in range(1, 5)}
    single[(2019, 1)] = 60.0
    r = make_reports("A", single, roe={(2019, 1): 0.15, (2018, 1): 0.12},
                     gpm={(2019, 1): 0.25, (2018, 1): 0.30})
    f = fs3.compute_financial_factors(
        r, keys_of("2019-04-19", "2019-04-26", "2019-04-28", "2020-03-31")).set_index("date")

    # 4-19：年报还没公布，最新可用的是 2018 三季报；各季同比变化都是 10，标准差为 0 → sue 缺失
    a = f.loc["2019-04-19"]
    assert np.isclose(a["dep"], 10 / 1000) and np.isnan(a["sue"])
    ttm = single[(2017, 4)] + sum(single[(2018, q)] for q in (1, 2, 3))
    assert np.isclose(a["roe"], ttm / (1000 / 2))
    # 4-26：年报已公布、一季报还没有
    assert f.loc["2019-04-26", "stat"] == T("2018-12-31")
    assert np.isclose(f.loc["2019-04-26", "roe"], sum(single[(2018, q)] for q in range(1, 5)) / 500)
    # 4-28：一季报当天公布，可以用
    b = f.loc["2019-04-28"]
    dq = 60.0 - single[(2018, 1)]
    assert np.isclose(b["dep"], dq / 1000)
    assert np.isclose(b["sue"], dq / np.std([10.0] * 7 + [dq], ddof=1))
    assert np.isclose(b["roe"], (60 + sum(single[(2018, q)] for q in (2, 3, 4))) / 500)
    assert np.isclose(b["droe"], 0.03) and np.isclose(b["dgpm"], -0.05)
    print("test_values_and_timing 通过")


def test_late_report_and_stale():
    single = {(y, q): 5.0 * (y - 2015) + q for y in range(2016, 2020) for q in range(1, 5)}
    r = make_reports("A", single)
    # 2018 年报拖到 2019-06-15 才公布：一季报的四季之和要用到它，所以 6-15 之前仍停在三季报
    r.loc[r["q"] == 2018 * 4 + 3, "pub"] = T("2019-06-15")
    f = fs3.compute_financial_factors(r, keys_of("2019-05-31", "2019-06-28")).set_index("date")
    assert f.loc["2019-05-31", "stat"] == T("2018-09-30")
    assert f.loc["2019-06-28", "stat"] == T("2019-03-31")
    # 之后不再发报告：超过 REPORT_MAX_AGE_DAYS 就缺失
    r2 = r[r["q"] <= 2019 * 4]
    f2 = fs3.compute_financial_factors(r2, keys_of("2019-11-29", "2020-01-23")).set_index("date")
    assert f2.loc["2019-11-29", "dep"] > 0 and np.isnan(f2.loc["2020-01-23", "dep"])
    # 负净资产：roe 缺失，其他不受影响
    f3 = fs3.compute_financial_factors(r, keys_of("2019-06-28", pb=-1.0)).iloc[0]
    assert np.isnan(f3["roe"]) and f3["dep"] > 0
    print("test_late_report_and_stale 通过")


def test_no_lookahead():
    """把信号日之后公布的所有报告改成乱数，信号日的因子必须一点不变。"""
    rng = np.random.default_rng(1)
    r = pd.concat([make_reports(c, {(y, q): rng.normal(10, 5) for y in range(2016, 2021)
                                    for q in range(1, 5)}) for c in "ABCDE"], ignore_index=True)
    t = T("2019-08-30")
    keys = pd.concat([keys_of(t, code=c) for c in "ABCDE"])
    base = fs3.compute_financial_factors(r, keys)
    assert base[["dep", "sue", "roe"]].notna().all().all()
    r2, late = r.copy(), r["pub"] > t
    for c in ("netProfit", "roeAvg", "gpMargin"):
        r2.loc[late, c] = rng.normal(1e6, 1e5, late.sum())
    pd.testing.assert_frame_equal(base, fs3.compute_financial_factors(r2, keys))
    print("test_no_lookahead 通过")


def test_select_and_composite():
    t = pd.Series({"turn20": -5.0, "rev20": 2.9, "abturn": 4.0, "vol20": -3.0, "illiq": 3.5,
                   "ep": 3.1, "bp": 1.0, "dep": 3.2, "sue": 4.0, "roe": np.nan, "droe": 3.0, "dgpm": -4})
    # abturn 方向反、rev20 不够、dep 与 sue 只留 sue
    assert stage3.select_factors(t) == ["turn20", "vol20", "illiq", "ep", "sue", "droe"]
    p = pd.DataFrame({"turn20_n": [-1.0, 1.0], "illiq_n": [3.0, np.nan], "ep_n": [0.5, 2.0],
                      "bp_n": [1.5, np.nan], "vol20_n": [np.nan, np.nan]})
    sel = ["turn20", "illiq", "ep", "bp", "vol20"]
    g = stage3.composite_grouped(p, sel)
    assert np.isclose(g[0], ((1 + 3) / 2 + (0.5 + 1.5) / 2) / 2) and np.isnan(g[1])
    assert np.isclose(stage3.composite_equal(p, sel)[0], (1 + 3 + 0.5 + 1.5) / 4)
    print("test_select_and_composite 通过")


def test_hedge_rules():
    assert stage3.expiry_of("IM2301") == T("2023-01-20") and stage3.expiry_of("IC2409") == T("2024-09-20")
    # 贴水年化：t 收盘 期货 98、指数 100、距到期 73 天 → 2% × 5 = 10%
    t = T("2023-01-20") - pd.Timedelta(days=73)
    fut = pd.DataFrame({"date": [t], "symbol": ["IM2301"], "close": [98.0]})
    idx = pd.DataFrame({"date": [t], "close": [100.0]})
    s = stage3.annual_discount(fut, pd.Series({t: "IM2301", T("2020-01-31"): None}), idx)
    assert np.isclose(s[t], 0.10) and np.isnan(s[T("2020-01-31")])
    # 对冲收益：空单减半的月份只冲一半
    net = pd.Series([0.02, 0.02], index=[T("2023-01-31"), T("2023-02-28")])
    leg = pd.DataFrame({"fut": [0.01, 0.01], "mult": [1.0, 0.5]}, index=net.index)
    r = stage3.hedged_returns(net, pd.Series(0.8, index=net.index), leg)
    c = 2 * config.FUTURES_COST_PER_SIDE
    assert np.allclose(r, [0.02 - 0.8 * (0.01 + c), 0.02 - 0.4 * (0.01 + c)])
    # 选择规则：H1 夏普高但回撤更深；H2 达标；H3 只高 0.1
    perf = pd.DataFrame({"夏普": [0.1, 0.9, 0.4, 0.2], "最大回撤": [-0.2, -0.25, -0.2, -0.1]},
                        index=["H0", "H1", "H2", "H3"])
    assert stage3.choose_hedge(perf) == "H2"
    assert stage3.choose_hedge(perf.drop(index="H2")) == "H0"
    # 只用季月合约
    cal = pd.bdate_range("2023-01-02", "2023-04-28")
    f = pd.DataFrame([{"date": x, "symbol": k, "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0}
                      for k in ("IM2302", "IM2303", "IM2304", "IM2306") for x in cal
                      if x <= stage3.expiry_of(k)])
    me = [T("2023-01-31"), T("2023-02-28"), T("2023-03-31")]
    near = stage2.futures_period_returns(f, cal, me)["contract_vwap"].tolist()
    quarter = stage2.futures_period_returns(f, cal, me, quarter_only=True)["contract_vwap"].tolist()
    assert near == ["IM2303", "IM2304"] and quarter == ["IM2303", "IM2306"]
    print("test_hedge_rules 通过")


def test_end_to_end():
    import run_stage3
    bms = {"zz1000": {"name": "中证1000", "index": "sh.000852", "future": "IM", "rank": (1, 480),
                      "proxy": {"index": "sh.000905", "future": "IC"}}}
    with tempfile.TemporaryDirectory() as tmp, patched(BENCHMARKS=bms, UNIVERSE_CAP_AVG_MONTHS=1):
        tmp = Path(tmp)
        clean, raw = make_fake(tmp)
        # 代理品种：指数相同，IC 从 2016 年起就有合约
        idx = pd.read_parquet(raw / "index" / "sh.000852.parquet")
        idx.to_parquet(raw / "index" / "sh.000905.parquet", index=False)
        lvl = idx.assign(date=pd.to_datetime(idx["date"])).set_index("date")["close"]
        rows = []
        for m in pd.period_range("2016-02", "2024-12", freq="M"):
            sym = f"IC{m.strftime('%y%m')}"
            exp = stage3.expiry_of(sym)
            for x in lvl.index[(lvl.index <= exp) & (lvl.index > exp - pd.Timedelta(days=240))]:
                px = lvl[x] * (1 - 0.12 * (exp - x).days / 365)
                rows.append({"date": f"{x:%Y-%m-%d}", "symbol": sym, "variety": "IC", "open": px,
                             "high": px, "low": px, "close": px})
        im = pd.read_parquet(raw / "futures.parquet")
        # 模拟的 IM 只有近月合约，补上季月合约，H1 才有得选
        far = pd.DataFrame(rows)
        far = far[far["date"] >= "2020-01-02"].assign(
            symbol=lambda z: z["symbol"].str.replace("IC", "IM"), variety="IM")
        far = far[~far["symbol"].isin(im["symbol"])]
        full = im["symbol"].unique()
        im = pd.concat([im, far, pd.DataFrame(rows)[lambda z: z["date"] >= "2020-01-02"].assign(
            symbol=lambda z: z["symbol"].str.replace("IC", "IM"), variety="IM")
            [lambda z: z["symbol"].isin(full)]]).drop_duplicates(["date", "symbol"])
        pd.concat([im, pd.DataFrame(rows)]).to_parquet(raw / "futures.parquet", index=False)

        rng = np.random.default_rng(3)
        (raw / "profit").mkdir()
        for c in pd.read_parquet(clean / "pool.parquet", columns=["code"])["code"].unique():
            rep = make_reports(c, {(y, q): rng.normal(1e8, 3e7) for y in range(2015, 2024)
                                   for q in range(1, 5)},
                               roe={(y, q): rng.normal(.1, .03) for y in range(2015, 2024) for q in range(1, 5)},
                               gpm={(y, q): rng.normal(.3, .03) for y in range(2015, 2024) for q in range(1, 5)})
            pd.DataFrame({"code": c, "pubDate": rep["pub"].dt.strftime("%Y-%m-%d"),
                          "statDate": rep["stat"].dt.strftime("%Y-%m-%d"),
                          "roeAvg": rep["roeAvg"].astype(str), "gpMargin": rep["gpMargin"].astype(str),
                          "netProfit": rep["netProfit"].astype(str)}
                         ).to_parquet(raw / "profit" / f"{c}.parquet", index=False)

        out = tmp / "out"
        args = ["--clean-dir", str(clean), "--raw-dir", str(raw), "--out-dir", str(out)]
        assert run_stage3.main(args + ["--note", "测试"]) == 0, "自检没有全部通过"
        sel = json.loads((out / "selection.json").read_text(encoding="utf-8"))
        assert "turn20" in sel["selected"] and "rev20" in sel["selected"]      # 埋入的信号
        assert not set(sel["selected"]) & {"sue", "roe", "droe", "dgpm"}       # 纯噪声
        log = pd.read_csv(out / "log.csv", encoding="utf-8-sig")
        assert len(log) == 7                    # 主结果 5 种对冲 + 两个对照
        assert run_stage3.main(args) == 0
        assert len(pd.read_csv(out / "log.csv", encoding="utf-8-sig")) == 14
        mon = pd.read_csv(out / "monthly_dev.csv", encoding="utf-8-sig", index_col=0)
        assert mon.notna().all().all()
    print("test_end_to_end 通过")


if __name__ == "__main__":
    test_values_and_timing()
    test_late_report_and_stale()
    test_no_lookahead()
    test_select_and_composite()
    test_hedge_rules()
    test_end_to_end()
    print("全部通过")
