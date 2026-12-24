"""美股第二轮回测：低换手做多、高换手做空，用 SPY 对冲剩下的大盘涨跌，扣全部成本。"""
import numpy as np
import pandas as pd

FACTORS = ("turn21", "turn21_res", "abturn")       # 都是低的做多、高的做空
N_GROUPS = 5
COST, SPY_COST, BORROW = 0.0010, 0.0002, 0.005


def pick(panel: pd.DataFrame, factor: str) -> pd.DataFrame:
    """每月分五组，返回最低组（side = +1）和最高组（side = −1），组内等权。"""
    p = panel.dropna(subset=[factor, "ret"]).copy()
    r = p.groupby("date")[factor].rank(method="first")
    n = p.groupby("date")[factor].transform("size")
    p["q"] = np.ceil(r * N_GROUPS / n).astype(int)
    p = p[p["q"].isin((1, N_GROUPS))]
    p["side"] = np.where(p["q"].eq(1), 1, -1)
    p["w"] = p["side"] / p.groupby(["date", "side"])["code"].transform("size")
    return p


def run(panel, factor, spy_ret: pd.Series, rf: pd.Series,
        cost=COST, borrow=BORROW, gone_loss=0.0) -> pd.DataFrame:
    """逐月滚动。

    spy_ret、rf 以信号日为索引，是同一持有期的 SPY 收益和无风险收益。
    gone_loss：敏感性分析用，多头里中途消失的股票再额外亏这么多。
    """
    p = pick(panel, factor)
    rows, w_old, h_old = [], pd.Series(dtype=float), 0.0
    for t, g in p.groupby("date", sort=True):
        g = g.set_index("code")
        r = g["ret"].copy()
        hit = g["gone"] & g["side"].eq(1)
        r[hit] = (1 + r[hit]) * (1 - gone_loss) - 1
        w = g["w"]
        traded = w.sub(w_old, fill_value=0).abs().sum()
        hedge = -(w * g["beta"]).sum()              # 组合 beta 的相反数 = 要持有的 SPY 金额
        spy = spy_ret.loc[t] - rf.loc[t]
        stock = (w * r).sum()
        c = traded * cost + abs(hedge - h_old) * SPY_COST
        b = borrow * -w[w < 0].sum() / 12           # 只对个股空头收借券费
        rows.append({"date": t, "stock": stock, "hedge_ret": hedge * spy, "hedge": hedge,
                     "gross": stock + hedge * spy, "traded": traded, "cost": c, "borrow": b,
                     "net": stock + hedge * spy - c - b,
                     "n_long": int(g["side"].eq(1).sum()), "n_gone": int(g["gone"].sum())})
        # 漂移后的权重；消失的股票已经是现金，不再产生卖出成本
        w_old = (w * (1 + g["ret"]))[~g["gone"]]
        h_old = hedge * (1 + spy_ret.loc[t])
    return pd.DataFrame(rows).set_index("date")
