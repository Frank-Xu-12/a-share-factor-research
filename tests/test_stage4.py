"""第四轮（factors_ml.py、ml.py、run_stage4.py）的测试。

运行（仓库根目录）：python tests/test_stage4.py
特征的期望值逐只按定义直接算；重点检查改掉未来数据后特征和预测都不变。
最后一项用模拟数据把 run_stage4.py 完整跑一遍。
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
import evaluate  # noqa: E402
import factors_ml  # noqa: E402
import ml  # noqa: E402
from test_stage2 import make_fake, patched  # noqa: E402
from test_stage3 import make_reports  # noqa: E402

T = pd.Timestamp


def add_ohlc(d: pd.DataFrame, rng) -> pd.DataFrame:
    """给模拟日线补上开高低、前收盘、均价和两个估值。"""
    d = d.copy()
    d["preclose"] = d["close"] / (1 + d["ret"])
    d["open"] = d["preclose"] * (1 + rng.normal(0, 0.005, len(d)))
    hi, lo = np.maximum(d["open"], d["close"]), np.minimum(d["open"], d["close"])
    d["high"] = hi * (1 + rng.uniform(0, 0.01, len(d)))
    d["low"] = lo * (1 - rng.uniform(0, 0.01, len(d)))
    d["vwap"] = ((d["high"] + d["low"] + d["close"]) / 3).where(d["tradable"])
    d["psTTM"] = rng.uniform(0.5, 10, len(d))
    d["pcfNcfTTM"] = rng.uniform(-30, 50, len(d))
    return d


def small_daily(seed=0, n_days=330, n_codes=8):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2019-01-01", periods=n_days)
    parts = []
    for i in range(n_codes):
        ret = rng.normal(0, 0.02, n_days)
        trad = rng.uniform(size=n_days) > 0.05
        ret[~trad] = 0
        close = 10 * np.cumprod(1 + ret)
        parts.append(pd.DataFrame({
            "date": days, "code": f"sz.{i:06d}", "ret": ret, "adj_close": close, "close": close,
            "turn": np.where(trad, rng.lognormal(0, 0.4, n_days), 0.0), "tradable": trad,
            "amount": np.where(trad, rng.lognormal(18, 0.5, n_days), 0.0)}))
    return add_ohlc(pd.concat(parts, ignore_index=True), rng), days


def test_feature_values():
    d, days = small_daily()
    t = days[310]
    f = factors_ml.compute(d, [t]).set_index("code")
    mkt = d[d["tradable"]].groupby("date")["ret"].mean()
    for code, g in d.groupby("code"):
        g = g.set_index("date").loc[:t]
        ok = g["tradable"]
        w = lambda n: g.iloc[-n:][ok.iloc[-n:]]  # noqa: E731  窗口内有成交的日子
        w20, w60 = w(20), w(60)
        a = g["adj_close"]
        res = w60["ret"] - np.polyval(np.polyfit(mkt[w60.index], w60["ret"], 1), mkt[w60.index])
        exp = {
            "rev5": -(a.iloc[-1] / a.iloc[-6] - 1), "mom60": a.iloc[-1] / a.iloc[-61] - 1,
            "mom250": a.iloc[-21] / a.iloc[-251] - 1, "high250": a.iloc[-1] / a.iloc[-250:].max(),
            "turn5r": w(5)["turn"].mean() / w20["turn"].mean(),
            "turncv20": w20["turn"].std() / w20["turn"].mean(),
            "amtstd20": np.log(w20["amount"]).std(), "max20": w20["ret"].max(),
            "skew20": w20["ret"].skew(), "vol60": w60["ret"].std(),
            "ivol60": np.sqrt((res ** 2).sum() / (len(res) - 1)),
            "range20": ((w20["high"] - w20["low"]) / w20["preclose"]).mean(),
            "clv20": ((2 * w20["close"] - w20["high"] - w20["low"]) / (w20["high"] - w20["low"])).mean(),
            "onret20": (w20["open"] / w20["preclose"] - 1).mean(),
            "idret20": (w20["close"] / w20["open"] - 1).mean(),
            "vwapdev20": (w20["close"] / w20["vwap"] - 1).mean(),
            "pvcorr20": np.corrcoef(w20["ret"], w20["turn"])[0, 1],
            "sp": 1 / g["psTTM"].iloc[-1], "cfp": 1 / g["pcfNcfTTM"].iloc[-1]}
        assert set(exp) == set(factors_ml.FEATURES)
        for k, v in exp.items():
            if k == "turn5r" and len(w(5)) < 3:
                assert np.isnan(f.loc[code, k])
                continue
            assert np.isclose(f.loc[code, k], v, rtol=1e-6, atol=1e-10), (code, k, f.loc[code, k], v)
    print("test_feature_values 通过")


def test_features_no_lookahead():
    """t 之后的日线全部改成乱数，t 的特征必须一点不变。"""
    d, days = small_daily(seed=5)
    t = days[290]
    base = factors_ml.compute(d, [t])
    d2, rng = d.copy(), np.random.default_rng(9)
    late = d2["date"] > t
    for c in d2.columns.difference(["date", "code", "tradable"]):
        d2.loc[late, c] = rng.uniform(1, 100, late.sum())
    pd.testing.assert_frame_equal(base, factors_ml.compute(d2, [t]))
    # 反过来确认检查有效：改 t 当天的数据，特征会变
    d3 = d.copy()
    d3.loc[d3["date"] == t, "adj_close"] *= 1.5
    assert not base["rev5"].equals(factors_ml.compute(d3, [t])["rev5"])
    print("test_features_no_lookahead 通过")


def make_panel(n=300, start="2017-01", end="2021-12", seed=0):
    """每月 n 只股票；下月收益 = 特征 bp、turn20 的线性信号 + rev20 与 vol20 的交互 + 噪声。"""
    rng = np.random.default_rng(seed)
    me = [x + pd.offsets.BMonthEnd(0) for x in pd.period_range(start, end, freq="M").to_timestamp()]
    rows = []
    for i, t in enumerate(me[:-1]):
        z = pd.DataFrame(rng.normal(size=(n, len(ml.FEATURES))), columns=ml.FEATURES)
        z["date"], z["code"] = t, [f"c{j:04d}" for j in range(n)]
        z["sell_date"] = me[i + 1] + pd.offsets.BDay(1)
        sig = 0.03 * z["bp"] - 0.02 * z["turn20"] + 0.04 * np.sign(z["rev20"] * z["vol20"])
        z[config.MAIN_RET] = sig + rng.normal(0, 0.1, n)
        rows.append(z)
    return pd.concat(rows, ignore_index=True), me


def test_rank_and_label():
    p = pd.DataFrame({"date": [1, 1, 1, 1, 2, 2], "x": [3.0, 1.0, np.nan, 2.0, 5.0, 5.0]})
    r = ml.rank_features(p, ["x"])["x"]
    assert np.allclose(r, [1 / 3, -1 / 3, 0, 0, 0, 0])
    q = pd.DataFrame({"date": [1] * 5, config.MAIN_RET: [0.1, 0.2, np.nan, 0.3, 0.0]})
    y = ml.make_label(q)
    assert np.isnan(y[2]) and np.isclose(y.mean(), 0) and np.isclose(y.std(), 1)
    print("test_rank_and_label 通过")


def test_split():
    p, me = make_panel(n=20)
    s = T("2020-01-31")
    p.loc[(p["date"] == T("2019-11-29")) & (p["code"] == "c0003"), "sell_date"] = T("2020-03-02")
    tr, va = ml.split_months(p, s)
    # 最新可用的信号月是 2019-11（12 月底卖不出，要到 2020-01 第一个交易日卖）；12 月的信号要 2 月初才卖
    assert p.loc[va, "date"].max() == T("2019-11-29") and p.loc[va, "date"].nunique() == 12
    assert p.loc[tr, "date"].max() == T("2018-11-30") and p.loc[tr, "date"].min() == me[0]
    assert (p.loc[tr | va, "sell_date"] <= s).all() and not (tr & va).any()
    assert "c0003" not in set(p.loc[va & (p["date"] == T("2019-11-29")), "code"])   # 停牌顺延的
    print("test_split 通过")


def test_walk_forward():
    # 样本小，正则按行数缩小，否则树长不出来；真实运行用登记的参数
    light = {"lambda_l1": 5.0, "lambda_l2": 5.0, "learning_rate": 0.1}
    p, _ = make_panel()
    with patched(ML_SEEDS=(0, 1)):
        pred, info, imp = ml.walk_forward(p, ml.rank_features(p), light)
        assert list(info["测试年"]) == [2020, 2021]
        assert pred[p["date"] < "2020-01-01"].isna().all().all()
        test = p["date"] >= "2020-01-01"
        assert pred[test].notna().all().all()
        both = pred[test].assign(date=p["date"], y=p[config.MAIN_RET])
        ic = {k: evaluate.monthly_ic(both, k, "y")["rank_ic"].mean() for k in "LGE"}
        assert ic["L"] > 0.2                       # 学到线性信号
        assert ic["G"] > ic["L"] + 0.02            # 交互项只有树模型学得到
        top = imp[imp["测试年"] == 2021].nlargest(4, "LightGBM增益占比")["特征"]
        assert set(top) == {"bp", "turn20", "rev20", "vol20"}

        # 改掉 2020-01-31 训练时还不知道的所有收益：2020 年的预测必须一点不变，2021 年的会变
        q, late = p.copy(), p["sell_date"] > T("2020-01-31")
        q.loc[late, config.MAIN_RET] = np.random.default_rng(4).normal(0, 1, late.sum())
        pred2, *_ = ml.walk_forward(q, ml.rank_features(q), light)
        y20, y21 = p["date"].dt.year == 2020, p["date"].dt.year == 2021
        pd.testing.assert_frame_equal(pred[y20], pred2[y20])
        assert not np.allclose(pred.loc[y21, "G"], pred2.loc[y21, "G"])
    print(f"test_walk_forward 通过（RankIC：{ {k: round(float(v), 3) for k, v in ic.items()} }）")


def test_choose():
    def pf(**kw):
        return pd.DataFrame({k: {"超额夏普": s, "差值t": t} for k, (s, t) in kw.items()}).T
    nan = np.nan
    assert ml.choose(pf(base=(0.3, nan), L=(0.4, 3), G=(0.9, 1.5), E=(0.45, 2.5))) == "base"
    assert ml.choose(pf(base=(0.3, nan), L=(0.6, 2.1), G=(0.7, 3), E=(0.65, 3))) == "L"
    assert ml.choose(pf(base=(0.3, nan), L=(0.6, 2.1), G=(0.9, 3), E=(0.85, 3))) == "G"
    assert ml.choose(pf(base=(0.3, nan), L=(0.6, 1.0), G=(0.7, 3), E=(0.75, 3))) == "E"
    print("test_choose 通过")


def test_end_to_end():
    import run_stage4
    bms = {"zz1000": {"name": "中证1000", "index": "sh.000852", "future": "IM", "rank": (1, 480)}}
    with tempfile.TemporaryDirectory() as tmp, patched(
            BENCHMARKS=bms, UNIVERSE_CAP_AVG_MONTHS=1, ML_SEEDS=(0,), ML_LGB_PARAMS={
                **config.ML_LGB_PARAMS, "lambda_l1": 10.0, "lambda_l2": 10.0}):
        tmp = Path(tmp)
        clean, raw = make_fake(tmp)
        rng = np.random.default_rng(3)
        add_ohlc(pd.read_parquet(clean / "daily.parquet"), rng).to_parquet(
            clean / "daily.parquet", index=False)
        fwd = pd.read_parquet(clean / "fwd_returns.parquet")
        fwd["sell_date"] = (pd.to_datetime(fwd["next_date"]) + pd.offsets.BDay(1)).where(
            fwd["ret_vwap"].notna())
        fwd.to_parquet(clean / "fwd_returns.parquet", index=False)
        (raw / "profit").mkdir()
        qs = [(y, q) for y in range(2015, 2024) for q in range(1, 5)]
        for c in fwd["code"].unique():
            rep = make_reports(c, {k: rng.normal(1e8, 3e7) for k in qs},
                               roe={k: rng.normal(.1, .03) for k in qs},
                               gpm={k: rng.normal(.3, .03) for k in qs})
            pd.DataFrame({"code": c, "pubDate": rep["pub"].dt.strftime("%Y-%m-%d"),
                          "statDate": rep["stat"].dt.strftime("%Y-%m-%d"),
                          "roeAvg": rep["roeAvg"].astype(str), "gpMargin": rep["gpMargin"].astype(str),
                          "netProfit": rep["netProfit"].astype(str)}
                         ).to_parquet(raw / "profit" / f"{c}.parquet", index=False)
        out = tmp / "out"
        args = ["--clean-dir", str(clean), "--raw-dir", str(raw), "--out-dir", str(out)]
        assert run_stage4.main(args + ["--note", "测试"]) == 0, "自检没有全部通过"
        log = pd.read_csv(out / "log.csv", encoding="utf-8-sig")
        assert len(log) == 4 and (log["RankIC均值"] > 0.05).all()      # 埋入的换手、反转信号
        imp = pd.read_csv(out / "importance.csv", encoding="utf-8-sig")
        assert imp.groupby("特征")["LightGBM增益占比"].mean().idxmax() in ("turn20", "rev20")
        sel = json.loads((out / "selection.json").read_text(encoding="utf-8"))
        assert sel["use_holdout"] == (sel["chosen"] != "base") and len(sel["features"]) == 32
        mon = pd.read_csv(out / "monthly_dev.csv", encoding="utf-8-sig", index_col=0)
        assert mon.index[0].startswith("2020-01") and mon.notna().all().all()
    print("test_end_to_end 通过")


if __name__ == "__main__":
    test_feature_values()
    test_features_no_lookahead()
    test_rank_and_label()
    test_split()
    test_walk_forward()
    test_choose()
    test_end_to_end()
    print("全部通过")
