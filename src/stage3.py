"""第三轮：因子取舍、按组合成、对冲做法比较。规则事先登记在 docs/stage3_preregistration.md。

选股范围、预处理、选股、成交与成本全部沿用 stage2.py，这里只放第三轮不同的部分。
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
import stage2  # noqa: E402


# ---------------------------------------------------------------------------
# 1. 因子取舍与合成
# ---------------------------------------------------------------------------
def select_factors(nw_t: pd.Series) -> list[str]:
    """nw_t：索引为因子名，值为市值中性后 RankIC 的 Newey-West t（未乘方向）。

    乘方向后 >= STAGE3_MIN_NW_T 才入选；dep 和 sue 都过线时只留 t 大的一个。
    """
    t = nw_t * pd.Series(config.STAGE3_DIRECTION)
    keep = [f for f in config.STAGE3_DIRECTION if t.get(f, np.nan) >= config.STAGE3_MIN_NW_T]
    a, b = config.STAGE3_EITHER
    if a in keep and b in keep:
        keep.remove(b if t[a] >= t[b] else a)
    return keep


def _enough(m: pd.DataFrame) -> pd.Series:
    return m.notna().sum(axis=1) >= min(config.COMPOSITE_MIN_FACTORS, m.shape[1])


def _signed(panel: pd.DataFrame, selected) -> pd.DataFrame:
    if not selected:
        raise ValueError("没有入选因子，无法合成")
    return pd.DataFrame({f: config.STAGE3_DIRECTION[f] * panel[f + "_n"] for f in selected})


def composite_grouped(panel: pd.DataFrame, selected) -> pd.Series:
    """主结果：先组内等权平均，再对不缺失的组等权平均。"""
    m = _signed(panel, selected)
    g = pd.DataFrame({name: m[[f for f in fs if f in m]].mean(axis=1)
                      for name, fs in config.STAGE3_GROUPS.items() if any(f in m for f in fs)})
    return g.mean(axis=1).where(_enough(m))


def composite_equal(panel: pd.DataFrame, selected) -> pd.Series:
    """对照：所有入选因子直接等权。"""
    m = _signed(panel, selected)
    return m.mean(axis=1).where(_enough(m))


# ---------------------------------------------------------------------------
# 2. 对冲做法
# ---------------------------------------------------------------------------
def expiry_of(symbol: str) -> pd.Timestamp:
    """合约到期日 = 合约月份的第三个星期五（遇节假日顺延，误差几天，只用来把贴水年化）。"""
    first = pd.Timestamp(year=2000 + int(symbol[-4:-2]), month=int(symbol[-2:]), day=1)
    return first + pd.Timedelta(days=(4 - first.weekday()) % 7 + 14)


def annual_discount(fut: pd.DataFrame, contracts: pd.Series, idx: pd.DataFrame) -> pd.Series:
    """信号日 t 收盘时，下个持有期要用的那个合约的年化贴水（正数 = 期货比指数便宜）。

    contracts：索引为信号日，值为要持有的合约（次日开仓）。只用 t 当天的收盘价，
    所以"贴水是否超过门槛"在开仓前就已经知道。合约在 t 当天还没有行情时为缺失。
    """
    close = fut.set_index(["date", "symbol"])["close"]
    spot = idx.set_index("date")["close"]
    out = {}
    for t, c in contracts.items():
        days = (expiry_of(c) - t).days if isinstance(c, str) else 0
        ok = days > 0 and (t, c) in close.index and t in spot.index
        out[t] = (1 - close[(t, c)] / spot[t]) * 365 / days if ok else np.nan
    return pd.Series(out, dtype=float)


def hedge_leg(spec: dict, raw_dir: Path, bench: str, month_ends) -> pd.DataFrame:
    """某种对冲做法每个信号月的：fut（空头所用合约的收益）、src、mult（空单比例的乘数）。

    IM 上市前用"中证1000 收益 + 同期 IC 的基差成本"代替，贴水也看同期 IC 的贴水。
    """
    bm = config.BENCHMARKS[bench]

    def leg(variety, index):
        idx = stage2.load_index(raw_dir, index)
        fut = stage2.load_futures(raw_dir, variety)
        r = stage2.futures_period_returns(fut, pd.DatetimeIndex(idx["date"]), month_ends,
                                          quarter_only=spec["quarter"])
        r["disc"] = annual_discount(fut, r["contract_vwap"], idx)
        r["idx"] = stage2.index_period_returns(idx, month_ends)["idx_vwap"]
        return r

    if spec["variety"] == "main":
        main = leg(bm["future"], bm["index"])
        out = pd.DataFrame({"fut": main["fut_vwap"], "disc": main["disc"], "src": bm["future"]})
        if "proxy" in bm:
            px = leg(bm["proxy"]["future"], bm["proxy"]["index"])
            miss = out["fut"].isna() & px["fut_vwap"].notna()
            out.loc[miss, "fut"] = main["idx"] + px["fut_vwap"] - px["idx"]
            out.loc[miss, "disc"] = px["disc"]
            out.loc[miss, "src"] = "代理"
    else:
        px = leg(spec["variety"], bm["proxy"]["index"])
        out = pd.DataFrame({"fut": px["fut_vwap"], "disc": px["disc"], "src": spec["variety"]})
    out["mult"] = 1.0
    if spec["cut"] is not None:
        out.loc[out["disc"] > spec["cut"], "mult"] = config.HEDGE_CUT_MULT
    return out


def hedged_returns(net: pd.Series, h: pd.Series, leg: pd.DataFrame) -> pd.Series:
    """对冲后月收益 = 组合净收益 − 空单比例 × 乘数 ×（期货收益 + 期货开平仓成本）。"""
    x = leg.reindex(net.index)
    return net - h * x["mult"] * (x["fut"] + 2 * config.FUTURES_COST_PER_SIDE)


def choose_hedge(perf: pd.DataFrame) -> str:
    """perf：索引为 H0..H4，列含 夏普、最大回撤（负数）。按登记的规则选，不满足就用 H0。"""
    base = perf.loc["H0"]
    ok = perf[(perf["夏普"] >= base["夏普"] + config.HEDGE_MIN_SHARPE_GAIN)
              & (perf["最大回撤"] >= base["最大回撤"])].drop(index="H0", errors="ignore")
    return ok["夏普"].idxmax() if len(ok) else "H0"
