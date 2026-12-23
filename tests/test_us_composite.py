"""美股合成组合的测试：重点是没有未来函数、成本手算对得上。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "us"))
import composite as K  # noqa: E402
import config_us as C  # noqa: E402
import us_data as D  # noqa: E402


@pytest.fixture
def fake():
    rng = np.random.default_rng(0)
    idx = pd.period_range("2000-01", "2015-12", freq="M")
    cols = list("abcdef")
    ret = pd.DataFrame(rng.normal(0.003, 0.03, (len(idx), 6)), idx, cols)
    to = pd.DataFrame(rng.uniform(0.05, 0.3, (len(idx), 6)), idx, cols)
    year = pd.Series([1995, 1995, 2006, 2008, 1990, 2030], cols)
    cat = pd.Series(["x", "x", "y", "y", "z", "z"], cols)
    return ret, to, year, cat


def test_only_after_publication_and_history(fake):
    ret, _, year, _ = fake
    e = K.eligible(ret, year)
    assert not e.loc[:"2004-12"].any().any()     # 不足 60 个月历史
    assert e.loc["2005-01", "a"]
    assert not e.loc["2006-12", "c"] and e.loc["2007-01", "c"]
    assert not e["f"].any()                      # 2030 年才发表


def test_category_balanced(fake):
    ret, _, year, cat = fake
    w = K.weights(ret, K.eligible(ret, year), cat)
    m = w.loc["2010-06"]
    assert m.sum() == pytest.approx(1)
    assert m[["a", "b"]].sum() == pytest.approx(1 / 3)
    assert m["e"] == pytest.approx(1 / 3) and m["f"] == 0


@pytest.mark.parametrize("v", ["M1", "M2", "M3"])
def test_no_lookahead(fake, v):
    """把 2012-06 及以后的收益和换手全改掉，2012-06 的仓位和更早的一切都不能变。"""
    ret, to, year, cat = fake
    a = K.run(ret, to, year, cat, v)
    r2, t2 = ret.copy(), to.copy()
    r2.loc["2012-06":] = r2.loc["2012-06":] * -5 + 0.1
    t2.loc["2012-06":] = 0.9
    b = K.run(r2, t2, year, cat, v)
    pd.testing.assert_frame_equal(a.loc[:"2012-05"], b.loc[:"2012-05"])
    if "2012-06" in a.index.astype(str):
        for c in ("leverage", "short", "n"):
            assert a.loc["2012-06", c] == pytest.approx(b.loc["2012-06", c])


def test_cost_by_hand():
    """单因子、仓位恒为 1：每月成交额 = 1 × 换手 0.1 × 4 = 0.4。"""
    idx = pd.period_range("2000-01", "2012-12", freq="M")
    r = pd.DataFrame({"a": np.tile([0.02, -0.01], len(idx) // 2)}, idx)
    to = pd.DataFrame({"a": 0.1}, idx)
    x = K.run(r, to, pd.Series({"a": 1990}), pd.Series({"a": "x"}), "M1").loc["2005-02":"2007-12"]
    assert np.allclose(x["leverage"], 1)
    assert np.allclose(x["traded"], 0.4)
    assert np.allclose(x["net"], r.loc[x.index, "a"] - 0.4 * C.COST - C.BORROW / 12)


def test_drawdown_counts_start():
    assert K.perf(pd.Series([-0.1, 0.05, 0.02]))["最大回撤"] == pytest.approx(-0.1)


def test_signal_turnover():
    """10 只股票，次月最低组换掉一半、最高组不变：平均换手 25%，记在再下个月。"""
    a = pd.DataFrame({"permno": range(10), "yyyymm": 202011, "s": range(10)})
    b = a.assign(yyyymm=202012, s=[0, 2.5, 1, 3, 4, 5, 6, 7, 8, 9])
    t = D.signal_turnover(pd.concat([a, b]), "s")
    assert list(t.index.astype(str)) == ["2021-01"]
    assert t.iloc[0] == pytest.approx(0.25)
