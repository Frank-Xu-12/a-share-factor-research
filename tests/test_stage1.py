"""第一阶段（factors.py、evaluate.py、backtest.py、run_all.py）的测试。

运行（在仓库根目录）：
    python tests/test_stage1.py
不需要网络和真实数据。期望值都在测试里手算写出，不调用被测函数来算。

最重要的一条是 test_no_lookahead：把月末 t 之后的数据全部改掉，t 的因子值必须一点不变；
同样的检查放到故意多看一天的版本（lead=1）上必须失败，证明这个测试确实能抓到未来函数。
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
import backtest  # noqa: E402
import evaluate  # noqa: E402
import factors  # noqa: E402

DAYS = pd.bdate_range("2020-01-01", periods=25)   # 25 个"交易日"


def close(a, b, tol=1e-10):
    return abs(a - b) < tol


# ---------------------------------------------------------------------------
# 因子
# ---------------------------------------------------------------------------
def factor_panel() -> pd.DataFrame:
    rows = []
    for i, day in enumerate(DAYS):
        # A：复权价每天 +0.1；第 10 天停牌（turn 0）；第 20 天换手率 3%，其余 1%
        rows.append(dict(date=day, code="sh.600010", adj_close=10 + 0.1 * i,
                         turn=0.0 if i == 10 else (3.0 if i == 20 else 1.0), tradable=i != 10))
        # B：窗口内（第 5~24 天）停牌 6 天，有成交只剩 14 天 < 15 → 两个因子都缺失
        susp = i in (6, 8, 12, 14, 16, 18)
        rows.append(dict(date=day, code="sz.000001", adj_close=5.0, turn=0.0 if susp else 2.0,
                         tradable=not susp))
        # C：第 10 天才上市：t-20（第 4 天）没有价格 → rev20 缺失；有成交 15 天 → turn20 有值
        if i >= 10:
            rows.append(dict(date=day, code="sz.000002", adj_close=20.0 + i, turn=4.0,
                             tradable=True))
    return pd.DataFrame(rows)


def test_factor_values():
    d = factor_panel()
    f = factors.compute_factors(d, [DAYS[24]]).set_index("code")
    # A：rev20 = -(第 24 天价格 / 第 4 天价格 - 1) = -(12.4 / 10.4 - 1)
    assert close(f.loc["sh.600010", "rev20"], -(12.4 / 10.4 - 1))
    # A：窗口第 5~24 天，停牌 1 天，19 个有成交日：18 天 1% + 1 天 3% → 21 / 19
    assert close(f.loc["sh.600010", "turn20"], 21 / 19)
    assert f.loc["sh.600010", "n_obs_turn"] == 19
    # B：两个因子都缺失，整行被去掉
    assert "sz.000001" not in f.index
    # C：rev20 缺失，turn20 = 4
    assert np.isnan(f.loc["sz.000002", "rev20"])
    assert close(f.loc["sz.000002", "turn20"], 4.0)
    print("test_factor_values 通过")


def test_no_lookahead():
    """改掉月末 t 之后的全部数据，t 的因子不能变；lead=1 的版本必须会变。"""
    rng = np.random.default_rng(1)
    days = pd.bdate_range("2020-01-01", periods=80)
    codes = [f"sz.{i:06d}" for i in range(30)]
    d = pd.DataFrame([(day, c) for c in codes for day in days], columns=["date", "code"])
    d["adj_close"] = np.exp(rng.normal(0, 0.02, len(d))).reshape(len(codes), -1).cumprod(1).ravel()
    d["turn"] = rng.uniform(0.5, 5, len(d))
    d["tradable"] = rng.uniform(size=len(d)) > 0.05
    t = days[49]
    me = [days[29], t]

    d2 = d.copy()
    after = d2["date"] > t
    d2.loc[after, "adj_close"] *= rng.uniform(0.5, 2.0, after.sum())
    d2.loc[after, "turn"] = rng.uniform(0, 50, after.sum())
    d2.loc[after, "tradable"] = ~d2.loc[after, "tradable"]

    for lead, should_equal in ((0, True), (1, False)):
        a = factors.compute_factors(d, me, lead=lead).set_index(["date", "code"]).sort_index()
        b = factors.compute_factors(d2, me, lead=lead).set_index(["date", "code"]).sort_index()
        same = a.index.equals(b.index) and np.allclose(
            a[factors.FACTOR_NAMES], b[factors.FACTOR_NAMES], equal_nan=True)
        assert same == should_equal, f"lead={lead}: 期望 {'不变' if should_equal else '改变'}"
    print("test_no_lookahead 通过（lead=0 不受未来数据影响；lead=1 会被抓到）")


# ---------------------------------------------------------------------------
# IC
# ---------------------------------------------------------------------------
def test_ic():
    dt = pd.Timestamp("2020-01-31")
    x = np.arange(1, 21, dtype=float)
    p = pd.DataFrame({"date": dt, "code": [f"c{i}" for i in range(20)], "f": x,
                      "r_exp": np.exp(x), "r_neg": -x ** 3})
    ic = evaluate.monthly_ic(p, "f", "r_exp")
    assert close(ic["rank_ic"].iloc[0], 1.0)           # 单调递增 → Rank IC = 1
    assert 0 < ic["ic"].iloc[0] < 1                     # 非线性 → Pearson < 1
    ic = evaluate.monthly_ic(p, "f", "r_neg")
    assert close(ic["rank_ic"].iloc[0], -1.0)
    assert ic["n"].iloc[0] == 20

    # 缩尾：1..20 的 1% 分位数 = 1 + 0.01 × 19 = 1.19（线性插值），99% = 19.81
    w = evaluate.winsorize(pd.Series(x), 0.01)
    assert close(w.iloc[0], 1.19) and close(w.iloc[-1], 19.81) and close(w.iloc[5], 6.0)

    # IC 汇总：IC 序列 0.1, -0.05, 0.2, 0.05
    s = pd.DataFrame({"ic": [0.1, -0.05, 0.2, 0.05], "rank_ic": [0.1, -0.05, 0.2, 0.05],
                      "n": [100, 100, 100, 100]})
    out = evaluate.ic_summary(s, direction=1)
    # 均值 0.075；离差 0.025, -0.125, 0.125, -0.025，平方和 0.0325，样本标准差 √(0.0325/3)
    std = np.sqrt(0.0325 / 3)
    assert close(out["IC均值"], 0.075)
    assert close(out["IC标准差"], std)
    assert close(out["IC_IR年化"], 0.075 / std * np.sqrt(12))
    assert close(out["IC_t"], 0.075 / (std / 2))
    assert close(out["IC胜率"], 0.75)
    assert close(evaluate.ic_summary(s, direction=-1)["IC胜率"], 0.25)
    # Newey-West，0 阶：方差 = 0.0325 / 4 → t = 0.075 / √(0.008125 / 4)
    assert close(evaluate.nw_tstat(s["ic"], lags=0), 0.075 / np.sqrt(0.008125 / 4))
    # 1 阶：γ1 = (0.025×-0.125 + -0.125×0.125 + 0.125×-0.025) / 4 = -0.021875 / 4
    #       方差 = 0.008125 + 2 × (1 - 1/2) × γ1 = 0.00265625
    assert close(evaluate.nw_tstat(s["ic"], lags=1), 0.075 / np.sqrt(0.00265625 / 4))
    print("test_ic 通过")


# ---------------------------------------------------------------------------
# 分组与成本
# ---------------------------------------------------------------------------
def test_groups():
    dt = pd.Timestamp("2020-01-31")
    p = pd.DataFrame({"date": dt, "code": [f"c{i}" for i in range(10)],
                      "f": [5, 3, 1, 9, 7, 2, 2, 8, 6, 10]})
    g = backtest.assign_groups(p, "f", 5)
    # 排名（并列按出现顺序）：c2=1, c5=2, c6=3, c1=4, c0=5, c8=6, c4=7, c7=8, c3=9, c9=10
    expect = {"c2": 1, "c5": 1, "c6": 2, "c1": 2, "c0": 3, "c8": 3, "c4": 4, "c7": 4,
              "c3": 5, "c9": 5}
    assert dict(zip(p["code"], g)) == expect
    print("test_groups 通过")


def test_costs():
    m1, m2 = pd.Timestamp("2020-01-31"), pd.Timestamp("2020-02-28")
    p = pd.DataFrame({
        "date": [m1, m1, m1, m2, m2, m2],
        "code": ["s1", "s2", "s3", "s1", "s2", "s3"],
        "ret_vwap": [0.1, 0.3, 0.0, 0.0, 0.2, -0.1],
        "delisted": [False] * 6,
    })
    members = pd.Series([True, True, False, False, True, True])
    r = backtest.run_portfolio(p, members, "ret_vwap").set_index("date")
    # 第 1 个月：s1、s2 各 0.5，毛收益 0.2；从现金建仓，买入 1 → 成本 0.1%
    assert close(r.loc[m1, "gross"], 0.2)
    assert close(r.loc[m1, "cost"], 0.001)
    # 漂移后：s1 = 0.55 / 1.2，s2 = 0.65 / 1.2；第 2 个月目标 s2、s3 各 0.5
    # 卖出：s1 全卖 0.55/1.2，s2 减 0.65/1.2 - 0.5；买入：s3 0.5
    sells = 0.55 / 1.2 + (0.65 / 1.2 - 0.5)
    assert close(r.loc[m2, "buy"], 0.5) and close(r.loc[m2, "sell"], sells)
    # 2020 年印花税 0.1%：成本 = 0.5 × 0.1% + 卖出 × (0.1% + 0.1%)
    assert close(r.loc[m2, "cost"], 0.5 * 0.001 + sells * 0.002)
    assert close(r.loc[m2, "gross"], 0.05)
    assert close(r.loc[m2, "net"], 0.05 - (0.5 * 0.001 + sells * 0.002))

    # s1 在第 1 个月退市：漂移后它的价值已是现金，第 2 个月不算卖出 s1
    p2 = p.copy()
    p2.loc[0, "delisted"] = True
    r2 = backtest.run_portfolio(p2, members, "ret_vwap").set_index("date")
    assert close(r2.loc[m2, "sell"], 0.65 / 1.2 - 0.5)
    assert close(r2.loc[m2, "buy"], 0.5)

    # 次日买不进（收益缺失）的股票不买：第 2 个月 s3 缺失 → 只买 s2，权重 1
    p3 = p.copy()
    p3.loc[5, "ret_vwap"] = np.nan
    r3 = backtest.run_portfolio(p3, members, "ret_vwap").set_index("date")
    assert r3.loc[m2, "n"] == 1 and close(r3.loc[m2, "gross"], 0.2)
    assert close(r3.loc[m2, "buy"], 1 - 0.65 / 1.2)

    # 整月收益都缺失的月份（如均价口径最后一期）不计入：不能当成空仓、收益 0
    m3 = pd.Timestamp("2020-03-31")
    p4 = pd.concat([p, pd.DataFrame({"date": [m3, m3], "code": ["s1", "s2"],
                                     "ret_vwap": [np.nan, np.nan], "delisted": [False, False]})],
                   ignore_index=True)
    r4 = backtest.run_portfolio(p4, pd.concat([members, pd.Series([True, True])],
                                              ignore_index=True), "ret_vwap")
    assert list(r4["date"]) == [m1, m2]

    # 印花税减半之后
    assert close(backtest.sell_cost_rate("2023-08-28"), 0.001 + 0.0005)
    assert close(backtest.sell_cost_rate("2023-08-25"), 0.002)
    print("test_costs 通过")


def test_perf():
    r = pd.Series([0.1, -0.2, 0.1])
    st = backtest.perf_stats(r)
    # 净值 1.1、0.88、0.968：最大回撤 = 0.88 / 1.1 - 1 = -20%
    assert close(st["最大回撤"], 0.88 / 1.1 - 1)
    assert close(st["年化收益"], 0.968 ** 4 - 1)
    mean, std = 0.0, np.sqrt((0.01 + 0.04 + 0.01) / 2)
    assert close(st["年化波动"], std * np.sqrt(12))
    assert close(st["夏普"], mean)
    assert close(st["月胜率"], 2 / 3)
    # 第一个月就亏：回撤要从初始净值 1 算起
    assert close(backtest.max_drawdown(pd.Series([-0.1, 0.05])), -0.1)
    print("test_perf 通过")


# ---------------------------------------------------------------------------
# 端到端：构造一套假的 data/clean，跑 run_all
# ---------------------------------------------------------------------------
def make_clean(dirpath: Path, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2019-01-01", "2020-12-31")
    n = 120
    codes = [f"sz.{i:06d}" for i in range(n)]
    T = len(days)
    # 换手率高的股票日收益略低（埋一个已知方向的效应，检查端到端符号没有弄反）
    ret = rng.normal(0, 0.02, (T, n))
    turn_level = rng.uniform(0.5, 6, n)
    ret -= 0.0002 * (turn_level - turn_level.mean())
    adj = 10 * np.cumprod(1 + ret, axis=0)
    turn = turn_level * np.exp(rng.normal(0, 0.3, (T, n)))
    tradable = rng.uniform(size=(T, n)) > 0.02
    alive = np.ones((T, n), bool)
    alive[T // 2:, :10] = False           # 前 10 只在样本中途退市
    dd = pd.DataFrame({"date": np.repeat(days, n), "code": np.tile(codes, T),
                       "adj_close": adj.ravel(), "turn": np.where(tradable, turn, 0).ravel(),
                       "tradable": tradable.ravel(), "alive": alive.ravel()})
    dd = dd[dd["alive"]].drop(columns="alive")
    dd.sort_values(["code", "date"]).to_parquet(dirpath / "daily.parquet", index=False)

    me = pd.Series(days).groupby(days.to_period("M")).max().to_list()
    me = [m for m in me if m >= pd.Timestamp("2019-03-01")]
    pos = {d: i for i, d in enumerate(days)}
    pool, fwd = [], []
    for k, t in enumerate(me):
        i = pos[t]
        for j, c in enumerate(codes):
            if not alive[i, j]:
                continue
            pool.append({"date": t, "code": c, "in_pool": bool(rng.uniform() > 0.05)})
            row = {"date": t, "code": c, "next_date": me[k + 1] if k + 1 < len(me) else pd.NaT}
            if k + 1 < len(me):
                i1 = pos[me[k + 1]]
                last = i1 if alive[i1, j] else int(np.where(alive[:, j])[0].max())
                rc = adj[last, j] / adj[i, j] - 1
                sell = min(last + 1, T - 1) if alive[i1, j] else last
                rv = adj[sell, j] / adj[min(i + 1, T - 1), j] - 1
                dl = not alive[i1, j]
                row.update(ret_close=rc, ret_vwap=rv if tradable[min(i + 1, T - 1), j] else np.nan,
                           delisted=dl, delisted_close=dl)
            else:
                row.update(ret_close=np.nan, ret_vwap=np.nan, delisted=False,
                           delisted_close=False)
            row["ret_close_d50"] = (1 + row["ret_close"]) * 0.5 - 1 if row["delisted_close"] \
                else row["ret_close"]
            row["ret_vwap_d50"] = (1 + row["ret_vwap"]) * 0.5 - 1 if row["delisted"] \
                else row["ret_vwap"]
            fwd.append(row)
    pd.DataFrame(pool).to_parquet(dirpath / "pool.parquet", index=False)
    pd.DataFrame(fwd).to_parquet(dirpath / "fwd_returns.parquet", index=False)


def test_run_all():
    import run_all
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "clean").mkdir()
        make_clean(tmp / "clean")
        code = run_all.main(["--clean-dir", str(tmp / "clean"), "--out-dir", str(tmp / "out")])
        assert code == 0, "run_all 自检失败"
        for f in ["stage1_report.md", "ic_summary.csv", "experiments.csv", "cost_sensitivity.csv",
                  "nav_rev20.png", "nav_turn20.png", "perf_rev20.csv", "yearly_turn20.csv"]:
            assert (tmp / "out" / f).exists(), f"缺少 {f}"
        ic = pd.read_csv(tmp / "out" / "ic_summary.csv")
        main = ic[(ic["样本"] == "主结果") & (ic["收益口径"] == "ret_vwap")].set_index("因子")
        # 构造数据里埋了换手率效应（换手率高的股票每天少涨 0.02%×差值）：turn20 的 Rank IC 应为负
        assert main.loc["turn20", "RankIC均值"] < 0
        perf = pd.read_csv(tmp / "out" / "perf_rev20.csv").set_index("组合")
        assert perf.loc["G1", "月数"] == len(pd.read_csv(tmp / "out" / "ic_monthly_rev20.csv"))
    print("test_run_all 通过")


if __name__ == "__main__":
    test_factor_values()
    test_no_lookahead()
    test_ic()
    test_groups()
    test_costs()
    test_perf()
    test_run_all()
    print("\n全部断言通过")
