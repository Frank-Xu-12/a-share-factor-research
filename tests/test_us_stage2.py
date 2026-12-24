"""美股第二轮测试：全部用假数据。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "us"))
import stage2_backtest as B  # noqa: E402
import stage2_factors as F  # noqa: E402


@pytest.fixture(scope="module")
def fake():
    rng = np.random.default_rng(1)
    d = pd.bdate_range("2016-01-04", "2018-06-29")
    codes = [f"S{i:03d}" for i in range(80)]
    mkt = pd.Series(rng.normal(0.0004, 0.01, len(d)), d)
    true_beta = np.linspace(0.4, 1.8, 80)
    ret = pd.DataFrame(np.outer(mkt, true_beta) + rng.normal(0, 0.01, (len(d), 80)), d, codes)
    close = 50 * (1 + ret).cumprod()
    shares = pd.DataFrame(1e8, d, codes)
    volume = pd.DataFrame(rng.uniform(0.5e6, 3e6, (len(d), 80)), d, codes)
    return close, close.copy(), volume, shares, mkt, true_beta


def test_beta_close_to_truth(fake):
    close, *_, mkt, true_beta = fake
    b = F.betas(close.pct_change(fill_method=None), mkt).iloc[-1]
    assert np.abs(b.to_numpy() - (0.5 * true_beta + 0.5)).max() < 0.15


def test_panel_no_lookahead(fake):
    """把 2017-10-01 以后的所有数据改乱，之前的股票池和因子不能变。"""
    close, price, volume, shares, mkt, _ = fake
    a = F.build_panel(close, price, volume, shares, mkt)
    cut = "2017-10-01"
    c2, p2, v2, s2, m2 = (x.copy() for x in (close, price, volume, shares, mkt))
    for x in (c2, p2, v2, s2):
        x.loc[cut:] = x.loc[cut:].to_numpy()[:, ::-1] * 3
    m2.loc[cut:] = -m2.loc[cut:]
    b = F.build_panel(c2, p2, v2, s2, m2)
    f = lambda x: x[x["date"] < cut].reset_index(drop=True)  # noqa: E731
    assert len(f(a)) > 500
    pd.testing.assert_frame_equal(f(a), f(b))


def test_split_does_not_move_turnover(fake):
    """2 拆 1：未调整价格减半，成交量和总股本翻倍，因子和市值都不变。"""
    close, price, volume, shares, mkt, _ = fake
    a = F.build_panel(close, price, volume, shares, mkt)
    p2, v2, s2 = price.copy(), volume.copy(), shares.copy()
    d = "2017-06-15"
    p2.loc[d:, "S010"] /= 2
    v2.loc[d:, "S010"] *= 2
    s2.loc[d:, "S010"] *= 2
    b = F.build_panel(close, p2, v2, s2, mkt)
    cols = ["mcap", *B.FACTORS]
    np.testing.assert_allclose(a[cols], b[cols], rtol=1e-9)


def test_holding_return_and_delisting(fake):
    close = fake[0].copy()
    close.loc["2018-03-15":, "S005"] = np.nan
    ends = F.month_ends(close.index)
    h = F.holding_returns(close, ends)
    t = ends[ends.to_period("M") == pd.Period("2018-02")][0]
    x = h[h["date"].eq(t)].set_index("code")
    i = close.index.get_loc(t)
    assert x.loc["S005", "entry"] == close.index[i + 1]
    assert x.loc["S005", "gone"] and not x.loc["S006", "gone"]
    assert x.loc["S005", "ret"] == pytest.approx(
        close.loc["2018-03-14", "S005"] / close.iloc[i + 1]["S005"] - 1)
    nxt = h[h["date"].gt(t) & h["code"].eq("S005")]
    assert nxt.empty                                  # 退市后买不进


def _toy(gone=False):
    t = pd.to_datetime(["2020-01-31", "2020-02-28"])
    rows = []
    for d in t:
        for i in range(10):
            rows.append({"date": d, "code": f"c{i}", "turn21": i, "ret": 0.02 if i < 2 else 0.0,
                         "beta": 0.5 if i < 2 else 1.5, "gone": gone and i == 0})
    return pd.DataFrame(rows), pd.Series(0.03, t), pd.Series(0.001, t)


def test_backtest_by_hand():
    """多头 beta 0.5、空头 beta 1.5 → 组合 beta −1 → 买 1 元 SPY。"""
    p, spy, rf = _toy()
    x = B.run(p, "turn21", spy, rf)
    a, b = x.iloc[0], x.iloc[1]
    assert a["hedge"] == pytest.approx(1.0)
    assert a["stock"] == pytest.approx(0.02)
    assert a["gross"] == pytest.approx(0.02 + 0.029)
    assert a["cost"] == pytest.approx(2 * B.COST + 1 * B.SPY_COST)
    assert a["borrow"] == pytest.approx(B.BORROW / 12)
    # 第二个月：两只多头各从 0.51 调回 0.5，SPY 从 1.03 调回 1
    assert b["traded"] == pytest.approx(0.02)
    assert b["cost"] == pytest.approx(0.02 * B.COST + 0.03 * B.SPY_COST)


def test_gone_loss_only_hits_long():
    p, spy, rf = _toy(gone=True)
    x = B.run(p, "turn21", spy, rf, gone_loss=0.3)
    assert x["stock"].iloc[0] == pytest.approx(0.5 * (1.02 * 0.7 - 1) + 0.5 * 0.02)


def test_sec_share_choice():
    import sec_shares as S
    num = pd.DataFrame([
        # A：封面分两类披露，要加总；资产负债表数字优先级低，忽略
        ("A", S.TAGS[0], 20200401, 0, "ClassOfStock=ClassA;", 100),
        ("A", S.TAGS[0], 20200401, 0, "ClassOfStock=ClassB;", 20),
        ("A", S.TAGS[1], 20200331, 0, None, 999),
        # B：有合计用合计；旧日期不用
        ("B", S.TAGS[1], 20200331, 0, None, 50),
        ("B", S.TAGS[1], 20200331, 0, "ClassOfStock=ClassA;", 30),
        ("B", S.TAGS[1], 20191231, 0, None, 40),
        # C：只有加权平均，取单季而不是全年
        ("C", S.TAGS[2], 20200630, 1, None, 7), ("C", S.TAGS[2], 20200630, 2, None, 8),
    ], columns=["adsh", "tag", "ddate", "qtrs", "segments", "value"])
    assert S.pick_shares(num).set_index("adsh")["shares"].to_dict() == {"A": 120, "B": 50, "C": 7}
    assert S.prefix("twtr-20171231.xml") == "TWTR"
    assert S.prefix("d718486d10k_htm.xml") is None


def test_segments_and_rename():
    """AA 停用 20 天后被别家重用 → 拆开；AA 改名 BB 且价格连续 → 接上，复权价连续。"""
    import stage2_data as S
    d = pd.bdate_range("2020-01-01", periods=60)
    aa = pd.Series(10.0, d)
    aa.iloc[20:40] = np.nan
    aa.iloc[40:] = 99.0
    bb = pd.Series(np.nan, d)
    bb.iloc[20:] = 10.5
    price = pd.DataFrame({"AA": aa, "BB": bb})
    close = price.copy()
    close["BB"] /= 2                                    # BB 后来有分红或拆股，复权系数 0.5
    w = S.split_segments({"price": price, "close": close, "volume": price * 100})
    assert [c.split("#")[0] for c in w["price"].columns] == ["AA", "BB", "AA"]
    ev = pd.DataFrame({"cik": ["1", "1"], "code": ["AA", "BB"]})
    out, joined = S.stitch_renames(w, ev)
    assert joined == {"AA": "BB"}
    r = out["close"]["BB"].pct_change(fill_method=None)
    assert r.iloc[20] == pytest.approx(0.05) and out["price"]["BB"].notna().all()
    assert out["price"].filter(like="#").iloc[:, 0].first_valid_index() == d[40]


def test_merge_cover():
    import stage2_data as S
    f = pd.DataFrame({"adsh": list("abcde"), "cik": ["1"] * 5, "shares": [100.0, np.nan, 100.0, 102.0, 103.0],
                      "ddate": [20200331.0, np.nan, 20200930.0, 20201231.0, 20210331.0], "tag": ["x"] * 5,
                      "filed": pd.to_datetime(["2020-05-01", "2020-08-01", "2020-11-01", "2021-02-01", "2021-05-01"])})
    cover = pd.DataFrame({"adsh": list("abcd"), "cover_date": ["2020-04-20", "2020-07-20", "2020-10-20", "2021-01-20"],
                          "cover": [101.0, 99.0, 40.0, 102000.0]})
    m = S.merge_cover(f, cover).set_index("adsh")
    assert m["shares"].to_dict() == {"a": 101, "b": 99, "c": 100, "d": 102000, "e": 103}
    # d 单位写错：报表数对不上，screen_shares 拒绝；真的大幅增发连续两次出现则接受
    u, o = m["shares"].to_numpy(), m["other"].to_numpy(dtype="float64")
    assert list(S.screen_shares(u, o)) == [True, True, True, False, True]
    assert list(S.screen_shares(np.array([10.0, 50, 51]), np.full(3, np.nan))) == [True, False, True]
    ev = pd.DataFrame({"code": ["AXP"] * 5, "cik": ["1", "1", "2", "2", "2"],
                       "filed": pd.to_datetime(["2020-01-01", "2021-01-01", "2020-02-01", "2020-05-01", "2020-08-01"])})
    kept = S.one_company_per_code(ev, pd.DataFrame({"ticker": ["AXP"], "cik": [1]}))
    assert set(kept["cik"]) == {"1"}
    assert m.loc["a", "ddate"] == pd.Timestamp("2020-04-20") and m.loc["c", "ddate"] == pd.Timestamp("2020-09-30")


def test_adjustment_and_reuse():
    import stage2_data as S
    d = pd.bdate_range("2020-01-01", periods=6)
    raw = pd.DataFrame({"SPIN": [10, 10, 8, 8, 8, 8.0], "REV": [1, 1, 10, 10, 10, 10.0],
                        "DIV": [10, 10, 9.9, 9.9, 9.9, 9.9], "ETF": [10, 10, 180, 180, 180, 180.0]}, d)
    adj = raw.copy()
    adj.loc[d[:2], "SPIN"] = 30.0                        # 分拆被错记成并股：−73%
    adj.loc[d[:2], "REV"] = 10.0                         # 真并股 1:10
    adj.loc[d[:2], "DIV"] = 9.9                          # 分红
    w = S.fix_adjustment({"price": raw, "close": adj, "volume": raw})
    r = w["close"].pct_change(fill_method=None).iloc[2]
    assert r["SPIN"] == 0 and r["REV"] == pytest.approx(0) and r["DIV"] == pytest.approx(0)
    f = S.split_factor(raw, adj).iloc[-1]
    assert f["REV"] == pytest.approx(0.1) and f["SPIN"] == 1 and f["DIV"] == 1
    w.pop("fixed")
    assert f"ETF#{d[2].date()}" in S.split_segments(w)["price"].columns
