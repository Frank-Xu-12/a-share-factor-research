"""美股第二轮回测。规则见 us/preregistration2.md。

用法：
    python us/run_stage2.py dev     开发段 2017-02 至 2022-12，三个因子都跑，选一个
    python us/run_stage2.py test    检验段 2023-01 至 2026-11，只跑选中的一个；跑过一次后拒绝再跑
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import composite as K  # noqa: E402
import stage2_backtest as B  # noqa: E402
import stage2_data as S  # noqa: E402
import stage2_factors as F  # noqa: E402
import us_data as D  # noqa: E402

# 信号月：持有月是它的下一个月
DEV, TEST = ("2017-01", "2022-11"), ("2022-12", "2026-10")
PICK = S.OUT / "picked.json"


def prepare(a: str, b: str):
    """只算信号月在 [a, b] 内的面板；检验段的收益在 dev 模式下根本不会被算出来。"""
    d = S.load_all()
    stop = d["price"].index.searchsorted((pd.Period(b, "M") + 1).end_time, side="right") + 2
    cut = {k: d[k].iloc[:stop] for k in ("close", "price", "volume", "shares")}
    spy = cut["close"]["SPY"]
    panel = F.build_panel(cut["close"].drop(columns="SPY"), cut["price"].drop(columns="SPY"),
                          cut["volume"].drop(columns="SPY"), cut["shares"].drop(columns="SPY"),
                          spy.pct_change(fill_method=None))
    ends = F.month_ends(cut["close"].index)
    hold = F.holding_returns(cut["close"], ends)
    p = panel.merge(hold, on=["date", "code"], how="inner", validate="one_to_one")
    m = p["date"].dt.to_period("M")
    p = p[(m >= a) & (m <= b)]
    s = hold[hold["code"].eq("SPY")].set_index("date")["ret"]
    rf = D.load_market()["rf"]                                  # 月度；最近一个月缺时沿用上月
    rf = pd.Series(rf.reindex(s.index.to_period("M") + 1, method="ffill").to_numpy(), s.index)
    return p, s, rf


def report(p, s, rf, factor) -> tuple[dict, pd.DataFrame]:
    x = B.run(p, factor, s, rf)
    q = K.perf(x["net"])
    ex = (s - rf).reindex(x.index)
    q.update({"扣费前夏普": K.perf(x["gross"])["夏普"], "扣费后beta": x["net"].cov(ex) / ex.var(),
              "平均SPY仓位": x["hedge"].mean(), "月成交额": x["traded"].mean(),
              "每组股票数": x["n_long"].mean(), "中途消失": int(x["n_gone"].sum())})
    return q, x


def main() -> None:
    mode = sys.argv[1]
    S.OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220, "display.max_columns", 30)
    if mode == "dev":
        p, s, rf = prepare(*DEV)
        res = {}
        for f in B.FACTORS:
            res[f], x = report(p, s, rf, f)
            x.to_csv(S.OUT / f"dev_{f}.csv")
        t = pd.DataFrame(res).T
        t.to_csv(S.OUT / "dev_summary.csv", encoding="utf-8-sig")
        print(t.round(3).to_string())
        best = t["夏普"].idxmax()
        PICK.write_text(json.dumps({"factor": best}))
        print("开发段选中", best)
    elif mode == "test":
        f = json.loads(PICK.read_text())["factor"]
        out = S.OUT / f"test_{f}.csv"
        if out.exists():
            sys.exit("检验段已经跑过一次，按规则不再重跑。")
        p, s, rf = prepare(*TEST)
        q, x = report(p, s, rf, f)
        x.to_csv(out)
        dev = pd.read_csv(S.OUT / f"dev_{f}.csv", index_col=0, parse_dates=True)
        full = K.perf(pd.concat([dev["net"], x["net"]]))
        print(pd.DataFrame({"检验段": q, "全段": full}).round(3).to_string())
        ok = q["夏普"] >= 0.5 and full["NW_t"] >= 2 and full["最大回撤"] >= -0.20
        print("结论：", "通过" if ok else "不通过")


if __name__ == "__main__":
    main()
