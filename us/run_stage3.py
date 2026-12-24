"""美股第三轮回测。规则见 us/preregistration3.md。先跑 python us/stage3_panel.py。

用法：
    python us/run_stage3.py dev     开发段 2017-02 至 2022-12：三个版本都跑，按夏普选一个，并判断开不开门
    python us/run_stage3.py test    检验段 2023-01 至 2026-11：只有开门才能跑，只跑一次
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import composite as K  # noqa: E402
import run_stage2 as R2  # noqa: E402
import stage2_backtest as B  # noqa: E402
import stage2_data as S  # noqa: E402
import stage2_factors as F  # noqa: E402
import stage3_panel as P  # noqa: E402
import us_data as D  # noqa: E402

VERSIONS = ("E1", "E2", "E3")
PICK = P.OUT / "picked.json"
CASES = [("基准", {}), ("成本0.05%", {"cost": 0.0005}), ("成本0.20%", {"cost": 0.002}),
         ("借券0.25%", {"borrow": 0.0025}), ("借券1%", {"borrow": 0.01}), ("借券3%", {"borrow": 0.03}),
         ("消失股再亏30%", {"gone_loss": 0.3})]


def prepare(a: str, b: str):
    """配上持有期收益。行情先截断到区间末尾，开发段模式下不会算出检验段的收益。"""
    x = pd.read_parquet(P.PANEL)
    m = x["date"].dt.to_period("M")
    x = x[(m >= a) & (m <= b)]
    close = S.load_all()["close"]
    stop = close.index.searchsorted((pd.Period(b, "M") + 1).end_time, side="right") + 2
    close = close.iloc[:stop]
    hold = F.holding_returns(close, F.month_ends(close.index))
    p = x.merge(hold, on=["date", "code"], how="inner", validate="one_to_one")
    s = hold[hold["code"].eq("SPY")].set_index("date")["ret"]
    rf = D.load_market()["rf"]
    rf = pd.Series(rf.reindex(s.index.to_period("M") + 1, method="ffill").to_numpy(), s.index)
    for v in VERSIONS:
        p["low_" + v] = -p[v]                    # 回测引擎做多最低组，所以取负号
    return p, s, rf


def report(p, s, rf, v, **kw):
    x = B.run(p, "low_" + v, s, rf, **kw)
    ex = (s - rf).reindex(x.index)
    beta = x["net"].cov(ex) / ex.var()
    return {**K.perf(x["net"]), "扣费前夏普": K.perf(x["gross"])["夏普"], "剩余beta": beta,
            "剔除剩余beta后年化": (x["net"] - beta * ex).mean() * 12, "alpha_t": K.nw_t(x["net"] - beta * ex),
            "平均SPY仓位": x["hedge"].mean(), "月成交额": x["traded"].mean(),
            "年交易成本": x["cost"].mean() * 12, "每组股票数": x["n_long"].mean()}, x


def main() -> None:
    mode = sys.argv[1]
    P.OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 240, "display.max_columns", 30)
    if mode == "dev":
        p, s, rf = prepare(*R2.DEV)
        res, sens = {}, []
        for v in VERSIONS:
            res[v], x = report(p, s, rf, v)
            x.to_csv(P.OUT / f"dev_{v}.csv")
            print(v, "分年", ((1 + x["net"]).groupby((x.index.to_period("M") + 1).year).prod() - 1).round(3).to_dict())
            for name, kw in CASES:
                q = report(p, s, rf, v, **kw)[0]
                sens.append({"版本": v, "情形": name, "年化": q["年化"], "夏普": q["夏普"], "最大回撤": q["最大回撤"]})
        t = pd.DataFrame(res).T
        t.to_csv(P.OUT / "dev_summary.csv", encoding="utf-8-sig")
        pd.DataFrame(sens).to_csv(P.OUT / "dev_sensitivity.csv", index=False, encoding="utf-8-sig")
        print(t.round(3).to_string(), "\n", pd.DataFrame(sens).round(3).to_string())
        best = t["夏普"].idxmax()
        gate = bool(t.loc[best, "夏普"] >= 0.5 and t.loc[best, "最大回撤"] >= -0.20)
        PICK.write_text(json.dumps({"version": best, "open_test": gate}))
        print("开发段选中", best, "；检验段", "可以跑" if gate else "不跑")
    elif mode == "test":
        c = json.loads(PICK.read_text())
        v, out = c["version"], P.OUT / "test.csv"
        if not c["open_test"]:
            sys.exit("开发段没过线，按规则不跑检验段。")
        if out.exists():
            sys.exit("检验段已经跑过一次，按规则不再重跑。")
        p, s, rf = prepare(*R2.TEST)
        q, x = report(p, s, rf, v)
        x.to_csv(out)
        dev = pd.read_csv(P.OUT / f"dev_{v}.csv", index_col=0, parse_dates=True)
        full = K.perf(pd.concat([dev["net"], x["net"]]))
        t = pd.DataFrame({"检验段": q, "全段": full})
        t.to_csv(P.OUT / "test_summary.csv", encoding="utf-8-sig")
        print(t.round(3).to_string())
        ok = q["夏普"] >= 0.5 and full["NW_t"] >= 2 and full["最大回撤"] >= -0.20
        print("结论：", "通过" if ok else "不通过")


if __name__ == "__main__":
    main()
