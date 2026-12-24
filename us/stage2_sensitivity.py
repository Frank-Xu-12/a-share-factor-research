"""开发段敏感性：成本、借券费、消失股票额外亏损。只用规则里登记过的档位。用法：python us/stage2_sensitivity.py"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import composite as K  # noqa: E402
import run_stage2 as R  # noqa: E402
import stage2_backtest as B  # noqa: E402
import stage2_data as S  # noqa: E402

CASES = [("基准", {}), ("成本0.05%", {"cost": 0.0005}), ("成本0.20%", {"cost": 0.002}),
         ("借券0.25%", {"borrow": 0.0025}), ("借券1%", {"borrow": 0.01}), ("借券3%", {"borrow": 0.03}),
         ("消失股再亏30%", {"gone_loss": 0.3})]


def main() -> None:
    p, s, rf = R.prepare(*R.DEV)
    ex = s - rf
    rows = []
    for f in B.FACTORS:
        for name, kw in CASES:
            r = B.run(p, f, s, rf, **kw)["net"]
            m = ex.reindex(r.index)
            beta = r.cov(m) / m.var()
            q = K.perf(r)
            rows.append({"因子": f, "情形": name, "年化": q["年化"], "夏普": q["夏普"], "最大回撤": q["最大回撤"],
                         "剩余beta": beta, "剔除剩余beta后年化": (r - beta * m).mean() * 12,
                         "alpha_t": K.nw_t(r - beta * m)})
    t = pd.DataFrame(rows)
    t.to_csv(S.OUT / "dev_sensitivity.csv", index=False, encoding="utf-8-sig")
    print(t.round(3).to_string())


if __name__ == "__main__":
    main()
