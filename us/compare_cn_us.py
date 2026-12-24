"""A 股与美股换手率因子的同期对比（说明见 us/COMPARE.md）。

只汇总已经跑过的结果，不产生新策略；美股只用开发段（持有月 2017-02 至 2022-12），不碰检验段。

用法：
    python us/compare_cn_us.py groups   从本地原始行情重算美股五组收益（约 2 分钟，结果已提交，一般不用跑）
    python us/compare_cn_us.py          读已提交的结果，出对比表和图
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "us"))
import composite as K  # noqa: E402

RES = ROOT / "results"
OUT = RES / "us_compare"
GROUPS = [f"G{i}" for i in range(1, 6)]            # G1 换手最低，G5 最高


def us_groups() -> None:
    """美股 turn21 五组的等权月收益（未扣费）和每月 Rank IC，口径与 stage2_backtest.pick 一致。"""
    import run_stage2 as R2
    p, _, _ = R2.prepare(*R2.DEV)
    p = p.dropna(subset=["turn21", "ret"])
    by = p.groupby("date")["turn21"]
    q = np.ceil(by.rank(method="first") * 5 / by.transform("size")).astype(int)
    g = p.groupby(["date", q.rename("q")])["ret"].mean().unstack()
    g.columns = GROUPS
    g["bench"] = p.groupby("date")["ret"].mean()
    ranks = p.groupby("date")[["turn21", "ret"]].rank()
    g["rank_ic"] = ranks.groupby(p["date"]).apply(lambda x: x["turn21"].corr(x["ret"]))
    g.to_csv(OUT / "us_turn21_groups.csv")


def read(path: str) -> pd.DataFrame:
    """按持有月（信号月的下一个月）做索引。"""
    x = pd.read_csv(RES / path, index_col=0, parse_dates=True, encoding="utf-8-sig")
    x.index = x.index.to_period("M") + 1
    return x


def main() -> None:
    us, ug, e3 = read("us_stage2/dev_turn21.csv"), read("us_compare/us_turn21_groups.csv"), read("us_stage3/dev_E3.csv")
    cn = read("stage1/monthly_turn20.csv").loc[us.index[0]:us.index[-1]]
    ic = read("stage1/ic_monthly_turn20.csv").loc[us.index[0]:us.index[-1]]
    assert cn.index.equals(us.index) and ug.index.equals(us.index) and ic.index.equals(us.index)
    # 分组文件与回测主程序必须一致
    assert np.allclose(ug["G1"] - ug["G5"], us["stock"], atol=1e-9)

    series = {"A股换手率": (cn["LS_gross"], cn["LS"]), "美股换手率": (us["gross"], us["net"]),
              "美股财报合成": (e3["gross"], e3["net"])}
    pd.DataFrame({k: {**K.perf(net), "扣费前夏普": K.perf(gross)["夏普"]}
                  for k, (gross, net) in series.items()}).T.to_csv(OUT / "summary.csv", encoding="utf-8-sig")
    pd.DataFrame({k: (1 + net).groupby(net.index.year).prod() - 1 for k, (_, net) in series.items()}
                 ).to_csv(OUT / "yearly.csv", index_label="年份", encoding="utf-8-sig")
    excess = pd.DataFrame({"A股": [(cn[f"{g}_gross"] - cn["bench"]).mean() for g in GROUPS],
                           "美股": [(ug[g] - ug["bench"]).mean() for g in GROUPS]}, index=GROUPS)
    excess.to_csv(OUT / "group_excess.csv", index_label="组", encoding="utf-8-sig")
    ics = pd.DataFrame({k: {"RankIC均值": v.mean(), "NW_t": K.nw_t(v), "为负月份占比": (v < 0).mean()}
                        for k, v in {"A股": ic["rank_ic"], "美股": ug["rank_ic"]}.items()}).T
    ics.to_csv(OUT / "rank_ic.csv", encoding="utf-8-sig")
    plot(excess, {k: net for k, (_, net) in series.items()})
    for f in ("summary", "yearly", "group_excess", "rank_ic"):
        print(pd.read_csv(OUT / f"{f}.csv", index_col=0).round(4).to_string(), "\n")


def plot(excess: pd.DataFrame, nets: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", "WenQuanYi Zen Hei"],
                         "axes.unicode_minus": False, "font.size": 10, "text.color": "#191919",
                         "axes.labelcolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666"})
    colors = {"A股": "#257de0", "美股": "#f47230"}
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1, 1.15]})
    x, w = np.arange(5), 0.36
    for i, k in enumerate(("A股", "美股")):
        v = excess[k] * 100
        bars = a.bar(x + (i - 0.5) * (w + 0.03), v, w, color=colors[k], label=k)
        for r, y in zip(bars, v):
            a.annotate("0.00" if abs(y) < 0.005 else f"{y:+.2f}", (r.get_x() + w / 2, y), (0, 3 if y >= 0 else -3), textcoords="offset points",
                       ha="center", va="bottom" if y >= 0 else "top", fontsize=8, color="#666666")
    a.axhline(0, color="#999999", lw=0.8)
    a.set_xticks(x, ["G1\n换手最低", "G2", "G3", "G4", "G5\n换手最高"])
    a.set_ylabel("每月比股票池平均多赚（%，未扣费）")
    a.set_title("A 股高换手组明显跑输，美股五组几乎一样", loc="left", fontsize=11)
    a.legend(frameon=False, loc="lower left")
    lines = {"A股换手率": "#257de0", "美股换手率": "#f47230", "美股财报合成": "#00b894"}
    for k, net in nets.items():
        nav = pd.concat([pd.Series([1.0], [net.index[0] - 1]), (1 + net).cumprod()])
        b.plot(nav.index.to_timestamp(how="end"), nav, color=lines[k], lw=2, label=k)
        off = {"美股换手率": -7, "美股财报合成": 7}.get(k, 0)
        b.annotate(f"{k} {nav.iloc[-1]:.2f}", (nav.index[-1].to_timestamp(how="end"), nav.iloc[-1]), (6, off),
                   textcoords="offset points", va="center", fontsize=9)
    b.axhline(1, color="#999999", lw=0.8)
    b.set_xlim(pd.Timestamp("2017-01-01"), pd.Timestamp("2024-08-01"))
    b.set_xticks([pd.Timestamp(f"{y}-01-01") for y in range(2017, 2024)], range(2017, 2024))
    b.set_ylabel("多空净值（扣费后，起点 = 1）")
    b.set_title("同一段时间的多空净值", loc="left", fontsize=11)
    b.legend(frameon=False, loc="upper left")
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#cccccc")
        ax.grid(axis="y", color="#eeeeee", lw=0.8)
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(OUT / "compare.png", dpi=160)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    us_groups() if "groups" in sys.argv[1:] else main()
