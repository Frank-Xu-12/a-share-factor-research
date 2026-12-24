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
