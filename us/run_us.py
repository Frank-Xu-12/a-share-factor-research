"""美股第一轮：一键跑出全部结果。用法：python us/run_us.py（先自动下载缺的数据）"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import composite as K  # noqa: E402
import config_us as C  # noqa: E402
import us_data as D  # noqa: E402

VERSIONS = ("M1", "M2", "M3")


def alpha_beta(r: pd.Series, mkt: pd.Series) -> dict:
    """r = alpha + beta × 市场超额收益 + 残差；alpha 年化，t 值用 Newey-West 近似。"""
    x = pd.concat([r, mkt], axis=1, keys=["r", "m"]).dropna()
    beta = x["r"].cov(x["m"]) / x["m"].var()
    resid = x["r"] - beta * x["m"]
    return {"beta": beta, "年化alpha": resid.mean() * 12, "alpha_t": K.nw_t(resid)}


def verdict(main: dict, recent: dict) -> str:
    if main["夏普"] >= 1 and recent["夏普"] >= 0.7 and main["最大回撤"] >= -0.20:
        return "达标"
    return "有研究价值" if main["夏普"] >= 0.5 else "放弃"


def main() -> None:
    D.download()
    C.OUT.mkdir(parents=True, exist_ok=True)
    doc = D.load_doc()
    ret = D.load_returns(doc)
    to = D.load_turnover(list(ret.columns))
    use = [c for c in ret.columns if c in to.columns]
    print(f"连续型因子 {ret.shape[1]} 个，其中算得出换手的 {len(use)} 个")
    ret, to = ret[use], to[use].reindex(ret.index)
    year, cat = doc["Year"], doc["Cat.Economic"]
    mkt = D.load_market()["mkt"]

    rows, nets = [], {}
    for v in VERSIONS:
        x = K.run(ret, to, year, cat, v)
        nets[v] = x["net"]
        for label, (a, b) in (("2006-2025", C.MAIN), ("2016-2025", C.RECENT)):
            s = x.loc[a:b]
            rows.append({"版本": v, "区间": label, "口径": "扣费后", **K.perf(s["net"]),
                         **alpha_beta(s["net"], mkt), "平均因子数": s["n"].mean(),
                         "平均杠杆": s["leverage"].mean(),
                         "年成交额倍数": s["traded"].mean() * 12,
                         "年交易成本": s["cost"].mean() * 12, "年借券费": s["borrow"].mean() * 12})
            rows.append({"版本": v, "区间": label, "口径": "扣费前", **K.perf(s["gross"])})
    res = pd.DataFrame(rows)
    res.to_csv(C.OUT / "summary.csv", index=False, encoding="utf-8-sig")

    grid = []
    for v in VERSIONS:
        for c in C.COST_GRID:
            for b in C.BORROW_GRID:
                s = K.run(ret, to, year, cat, v, cost=c, borrow=b)["net"].loc[slice(*C.MAIN)]
                p = K.perf(s)
                grid.append({"版本": v, "交易成本": c, "借券费": b, "年化": p["年化"], "夏普": p["夏普"]})
    pd.DataFrame(grid).to_csv(C.OUT / "cost_sensitivity.csv", index=False, encoding="utf-8-sig")

    # 每个因子发表前后的平均收益（毛），以及换手率类因子单列
    single = []
    for f in use:
        r, y = ret[f].dropna(), int(year[f])
        pre, post = r[r.index.year <= y], r[r.index.year > y]
        rec = r.loc[C.RECENT[0]:]
        if len(post) < 24:
            continue
        single.append({"因子": f, "类别": cat[f], "发表年": y, "发表前月均": pre.mean(),
                       "发表后月均": post.mean(), "发表后_t": K.nw_t(post), "近十年月均": rec.mean(),
                       "单边月换手": to[f].mean(), "说明": doc.loc[f, "LongDescription"]})
    single = pd.DataFrame(single).sort_values("发表后_t", ascending=False)
    single.to_csv(C.OUT / "single_factors.csv", index=False, encoding="utf-8-sig")

    pd.DataFrame(nets).loc[slice(*C.MAIN)].to_csv(C.OUT / "monthly_net.csv")
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(res.round(3).to_string())
    print("\n单因子平均月收益：发表前 %.2f%%，发表后 %.2f%%，近十年 %.2f%%" % tuple(
        100 * single[c].mean() for c in ("发表前月均", "发表后月均", "近十年月均")))
    print(single[single["因子"].isin(C.TURNOVER_FACTORS)].round(4).to_string())
    net = res[res["口径"].eq("扣费后")].set_index(["版本", "区间"])
    best = max(VERSIONS, key=lambda v: net.loc[(v, "2006-2025"), "夏普"])
    print("\n选中", best, "结论：", verdict(net.loc[(best, "2006-2025")], net.loc[(best, "2016-2025")]))


if __name__ == "__main__":
    main()
