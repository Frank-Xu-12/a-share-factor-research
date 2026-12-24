"""美股第三轮测试：手算小例子，重点查申报日对齐和 TTM、单季拆分。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "us"))
import stage3_fundamentals as S  # noqa: E402

T = pd.Timestamp


def _fact(start, end, val, filed, form="10-Q"):
    d = {"end": end, "val": val, "accn": filed, "filed": filed, "form": form}
    return {**d, "start": start} if start else d


def test_ttm_uses_annual_plus_ytd():
    f = {(T("2019-01-01"), T("2019-12-31")): 100, (T("2019-01-01"), T("2019-06-30")): 40,
         (T("2020-01-01"), T("2020-06-30")): 55, (T("2020-04-01"), T("2020-06-30")): 30}
    assert S.ttm(f, T("2020-06-30")) == 100 + 55 - 40
    assert S.ttm(f, T("2019-12-31")) == 100
    del f[(T("2019-01-01"), T("2019-06-30"))]
    assert np.isnan(S.ttm(f, T("2020-06-30")))               # 缺去年同期就不硬算


def test_fourth_quarter_from_difference():
    f = {(T("2019-01-01"), T("2019-09-30")): 60, (T("2019-01-01"), T("2019-12-31")): 100,
         (T("2019-07-01"), T("2019-09-30")): 25}
    q = S.quarters(f)
    assert q[T("2019-12-31")] == 40 and q[T("2019-09-30")] == 25


def test_sue_by_hand():
    ends = pd.date_range("2016-03-31", "2019-06-30", freq="QE")
    x = np.array([1, 2, 3, 4, 2, 3, 5, 5, 4, 4, 6, 8, 9, 9.0])
    now, s = S.sue(dict(zip(ends, x)), ends[-1])
    d = x[4:] - x[:-4]
    assert now == 9 and s == pytest.approx(d[-1] / d[-9:-1].std(ddof=1))


def test_restatement_enters_only_after_refiling():
    """2019 年报先报资产 100，2020-06 更正为 50：更正前的申报看到 100，更正后看到 50。"""
    at = [_fact(None, "2019-12-31", 100, "2020-02-20", "10-K"), _fact(None, "2020-03-31", 110, "2020-05-01"),
          _fact(None, "2019-12-31", 50, "2020-06-01", "10-K/A"), _fact(None, "2020-12-31", 120, "2021-02-20", "10-K")]
    r = pd.DataFrame(S.company(1, {"Assets": {"units": {"USD": at}}})).set_index("filed")
    assert r.loc["2020-02-20", "at"] == 100
    assert r.loc["2020-06-01", "at"] == 50
    assert r.loc["2021-02-20", "at_ago"] == 50
    # 删掉未来的申报，之前各行不变
    r2 = pd.DataFrame(S.company(1, {"Assets": {"units": {"USD": at[:2]}}})).set_index("filed")
    pd.testing.assert_frame_equal(r.loc[:"2020-05-01"], r2)


def test_attach_strictly_after_filing_and_score():
    import stage3_panel as P
    f = pd.DataFrame({"cik": ["1"] * 3, "filed": [T("2020-02-28"), T("2020-05-01"), T("2020-06-15")],
                      "end": [T("2019-12-31"), T("2020-03-31"), T("2019-12-31")],     # 第三份是更正旧年报
                      "cfo_ttm": [10.0, 20, 99], "at": [100.0, 100, 100], "at_ago": [100.0, 100, 100],
                      "ni_q": 1.0, "sue": 1.0})
    p = pd.DataFrame({"cik": "1", "code": "A", "date": [T("2020-02-28"), T("2020-03-31"), T("2020-06-30"), T("2021-01-29")]})
    x = P.attach(p, f).set_index("date")
    assert np.isnan(x.loc["2020-02-28", "cfoa"])              # 当天申报，当天不用
    assert x.loc["2020-03-31", "cfoa"] == 0.1
    assert x.loc["2020-06-30", "cfoa"] == 0.2                 # 更正旧报表不算最新一期
    assert np.isnan(x.loc["2021-01-29", "cfoa"])              # 太旧
    n = 40
    y = pd.DataFrame({"date": T("2020-01-31"), "code": range(n), "sic": ["2834"] * 20 + ["7372"] * 20,
                      "cfoa": np.arange(n), "ag": np.arange(n), "iss": -np.arange(n), "sue": np.arange(n)})
    s = P.score(y)
    assert s.groupby("ind")["z_cfoa"].mean().abs().max() < 1e-12   # 行业中性
    assert np.allclose(s["z_cfoa"], -s["z_ag"]) and np.allclose(s["z_cfoa"], s["z_iss"])
