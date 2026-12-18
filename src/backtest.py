"""分组回测：五分组、多空组合、交易成本、绩效指标、净值图。

流程（每个月末 t）：
    1. 当月入池且因子不缺失的股票，按因子值从小到大排名，均分成 N_GROUPS 组（G1 最小 … G5 最大）；
    2. 每组等权持有下个月。下月收益缺失（次日买不进）的股票不买，资金在组内买得进的股票之间等分；
    3. 换仓成本：上月持仓随价格漂移后的权重 → 本月目标权重，买入部分收佣金+滑点，
       卖出部分再加印花税。持有期内退市的股票，退市后已经变成现金，不再收卖出成本；
    4. 多空组合 = 预期最好的一组 − 预期最差的一组（方向由 config.FACTOR_DIRECTION 事先定好）。
       多空净收益 = 两边毛收益之差 − 两边的换仓成本；
    5. 另算"多头超额" = 最好一组的净收益 − 全部入池股票等权的收益（基准），更贴近 A 股实际
       （融券做空很难，多空组合主要是用来检验因子的区分能力）。

绩效指标（月度收益序列 r，共 N 个月）：
    年化收益 = ∏(1+r)^(12/N) − 1；年化波动 = std(r) × √12；
    夏普 = mean(r) / std(r) × √12（无风险利率按 0，简化处理，在局限里说明）；
    最大回撤 = 净值相对此前最高点的最大跌幅；月胜率 = r > 0 的月份占比；t 值 = mean / (std/√N)。
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402


def delisted_col(ret_col: str) -> str:
    """每种收益口径对应的"持有期内退市"标记列。"""
    return "delisted_close" if ret_col.startswith("ret_close") else "delisted"


def assign_groups(panel: pd.DataFrame, factor: str, n_groups: int | None = None) -> pd.Series:
    """每个月按因子值分组，返回 1..n 的组号（因子缺失的为 NaN）。

    先 rank(method="first") 再等分：并列值按出现顺序拆开，保证每组股票数相差不超过 1。
    """
    n_groups = n_groups or config.N_GROUPS

    def cut(s: pd.Series) -> pd.Series:
        s = s.dropna()
        if len(s) < n_groups:
            return pd.Series(np.nan, index=s.index)
        r = s.rank(method="first")
        return pd.Series(np.ceil(r * n_groups / len(s)), index=s.index)

    g = panel.groupby("date", group_keys=False)[factor].apply(cut)
    return g.reindex(panel.index)


def sell_cost_rate(date, mult: float = 1.0) -> float:
    """卖出成本率 = 佣金滑点 + 印花税（按调仓日期选税率）。"""
    stamp = (config.STAMP_DUTY_NEW if pd.Timestamp(date) >= pd.Timestamp(config.STAMP_DUTY_CUT_DATE)
             else config.STAMP_DUTY)
    return mult * (config.COST_PER_SIDE + stamp)


def run_portfolio(panel: pd.DataFrame, members: pd.Series, ret_col: str,
                  cost_mult: float = 1.0) -> pd.DataFrame:
    """一个等权组合逐月滚动：返回每月 毛收益、买入比例、卖出比例、成本、净收益、持股数。

    members：布尔序列（与 panel 同索引），True = 这个月该股票属于这个组合。
    权重：组合内下月收益不缺失的股票等权。
    换手：上月末持仓按各股票收益漂移后的权重 w_old，与本月目标权重 w_new 比较，
          买入比例 = Σ max(w_new − w_old, 0)，卖出比例 = Σ max(w_old − w_new, 0)。
          第一个月从现金建仓，买入比例 = 1。退市股漂移后的价值视为现金，不计卖出。
    """
    dcol = delisted_col(ret_col)
    buy_rate = cost_mult * config.COST_PER_SIDE
    rows, w_old = [], pd.Series(dtype="float64")
    sub = panel.loc[members.fillna(False).astype(bool) & panel[ret_col].notna(),
                    ["date", "code", ret_col, dcol]]
    by_date = dict(tuple(sub.groupby("date", sort=False)))
    # 只回测有收益数据的月份：例如均价口径的最后一期（卖出日在样本之后）整月收益缺失，
    # 不能当成"空仓一个月、收益 0"算进绩效
    valid = panel.loc[panel[ret_col].notna(), "date"].unique()
    for date in sorted(valid):
        g = by_date.get(date)
        if g is None:
            # 这个月组合为空（极端情况）：持有现金，收益 0，之前的持仓全部卖出
            sells = float(w_old.sum())
            cost = sells * sell_cost_rate(date, cost_mult)
            rows.append({"date": date, "gross": 0.0, "buy": 0.0, "sell": sells, "cost": cost,
                         "net": -cost, "n": 0})
            w_old = pd.Series(dtype="float64")
            continue
        w_new = pd.Series(1.0 / len(g), index=g["code"].to_numpy())
        diff = w_new.sub(w_old, fill_value=0.0)
        buys, sells = float(diff.clip(lower=0).sum()), float((-diff).clip(lower=0).sum())
        cost = buys * buy_rate + sells * sell_cost_rate(date, cost_mult)
        r = pd.Series(g[ret_col].to_numpy(), index=w_new.index)
        gross = float((w_new * r).sum())
        rows.append({"date": date, "gross": gross, "buy": buys, "sell": sells, "cost": cost,
                     "net": gross - cost, "n": len(g)})
        # 漂移：期末每只股票的价值 w(1+r)，除以组合期末总价值；退市股的价值已是现金，不再算持仓
        end_val = w_new * (1 + r)
        alive = ~pd.Series(g[dcol].fillna(False).astype(bool).to_numpy(), index=w_new.index)
        w_old = end_val[alive] / end_val.sum()
    return pd.DataFrame(rows)


def group_backtest(panel: pd.DataFrame, factor: str, ret_col: str, direction: int,
                   cost_mult: float = 1.0) -> dict:
    """五分组 + 多空 + 基准。返回 dict：groups（每组每月明细）、series（月度收益宽表）。

    series 的列：G1..G5（净收益）、G1_gross..、bench（全部入池等权，毛收益）、
    LS_gross、LS（多空净收益）、long_excess（最好一组净收益 − 基准）。
    """
    n = config.N_GROUPS
    grp = assign_groups(panel, factor, n)
    groups = {}
    for k in range(1, n + 1):
        groups[k] = run_portfolio(panel, grp == k, ret_col, cost_mult).set_index("date")
    has_factor = panel[factor].notna()
    bench = run_portfolio(panel, has_factor, ret_col, cost_mult).set_index("date")

    s = pd.DataFrame({f"G{k}": groups[k]["net"] for k in groups})
    for k in groups:
        s[f"G{k}_gross"] = groups[k]["gross"]
    s["bench"] = bench["gross"]
    top, bot = (n, 1) if direction > 0 else (1, n)
    s["LS_gross"] = groups[top]["gross"] - groups[bot]["gross"]
    s["LS"] = s["LS_gross"] - groups[top]["cost"] - groups[bot]["cost"]
    s["long_excess"] = groups[top]["net"] - bench["gross"]
    s.attrs["top"], s.attrs["bottom"] = top, bot
    return {"groups": groups, "series": s}


def max_drawdown(r: pd.Series) -> float:
    nav = (1 + r.fillna(0)).cumprod()
    peak = np.maximum.accumulate(np.concatenate([[1.0], nav.to_numpy()]))[1:]
    return float((nav / peak - 1).min())


def perf_stats(r: pd.Series) -> dict:
    r = r.dropna()
    n = len(r)
    mean, std = r.mean(), r.std(ddof=1)
    return {
        "年化收益": float((1 + r).prod() ** (12 / n) - 1),
        "年化波动": float(std * np.sqrt(12)),
        "夏普": float(mean / std * np.sqrt(12)) if std > 0 else np.nan,
        "最大回撤": max_drawdown(r),
        "月胜率": float((r > 0).mean()),
        "t值": float(mean / (std / np.sqrt(n))) if std > 0 else np.nan,
        "月数": n,
    }


def yearly_returns(r: pd.Series) -> pd.Series:
    """按持有期所在年份（调仓日 t 的年份）复合出每年收益。"""
    return (1 + r).groupby(r.index.year).prod() - 1


def plot_nav(series: pd.DataFrame, factor: str, path: Path, title_note: str = "") -> None:
    """净值图：上图五组净值 + 基准（对数坐标），下图多空净值（扣成本前后）。

    标签用英文：Windows 上 matplotlib 默认字体没有中文，会显示成方框。
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from matplotlib.ticker import FormatStrFormatter

    n = config.N_GROUPS
    # 净值画在持有期结束的位置（调仓日 t 的下一个月末），起点 t0 净值为 1
    end = (pd.DatetimeIndex(series.index).to_period("M") + 1).to_timestamp(how="end").normalize()
    x = [pd.Timestamp(series.index[0])] + list(end)

    def nav(r):
        return [1.0] + list((1 + r.fillna(0)).cumprod())

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 2]})
    cmap = plt.get_cmap("viridis")
    for k in range(1, n + 1):
        ax1.plot(x, nav(series[f"G{k}"]), color=cmap((k - 1) / max(n - 1, 1)), label=f"G{k}")
    ax1.plot(x, nav(series["bench"]), color="grey", ls="--", label="Pool EW (gross)")
    ax1.set_yscale("log")
    for axis in (ax1.yaxis,):
        axis.set_major_formatter(FormatStrFormatter("%.1f"))
        axis.set_minor_formatter(FormatStrFormatter("%.1f"))
    ax1.set_ylabel("NAV (net of costs, log scale)")
    ax1.legend(ncol=3, fontsize=9)
    ax1.set_title(f"{factor}: quintile portfolios, G1 = lowest factor value {title_note}")
    ax1.grid(alpha=0.3, which="both")
    ax2.plot(x, nav(series["LS_gross"]), color="tab:blue", label="Long-short, gross")
    ax2.plot(x, nav(series["LS"]), color="tab:red", label="Long-short, net of costs")
    ax2.set_ylabel("NAV")
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.3)
    ax2.set_xlabel("End of holding month")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
