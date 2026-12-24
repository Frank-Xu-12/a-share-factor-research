"""美股第三轮：把 SEC 财报整理成"申报当天投资者能算出来的"指标。规则见 us/preregistration3.md。

用法：python us/stage3_fundamentals.py   →   data/raw/us/sec/fundamentals.parquet
每份 10-K/10-Q 一行：cik、申报日、报告期末、TTM 经营现金流、总资产、一年前总资产、单季净利、sue。
按申报日从早到晚处理，每一步只用已经申报过的数字；后来更正的数字，更正申报之后才进来。
"""
import json
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config_us as C  # noqa: E402

DIR = C.RAW / "sec"
FORMS = {"10-K", "10-Q", "10-KT", "10-QT", "10-K/A", "10-Q/A"}
# 同一项目按顺序取第一个有的标签
TAGS = {"cfo": ("NetCashProvidedByUsedInOperatingActivities",
                "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"),
        "ni": ("NetIncomeLoss", "ProfitLoss", "NetIncomeLossAvailableToCommonStockholdersBasic"),
        "at": ("Assets",)}
DAY = pd.Timedelta(days=1)


def _near(a, b, tol=10):
    return abs((a - b).days) <= tol


def ttm(flow: dict, end) -> float:
    """过去四季合计。flow: {(起, 止): 数值}，只含当时已申报的。"""
    cur = {s: v for (s, e), v in flow.items() if _near(e, end, 3)}
    for s, v in cur.items():                                  # 年报：直接有全年数
        if 345 <= (end - s).days <= 380:
            return v
    ytd = [(s, v) for s, v in cur.items() if 80 <= (end - s).days <= 290]
    if not ytd:
        return np.nan
    s0, y = min(ytd)                                          # 起点最早的就是本财年累计
    year = [(s, v) for (s, e), v in flow.items()
            if _near(e, s0 - DAY) and 345 <= (e - s).days <= 380]
    if not year:
        return np.nan
    s1, a = year[0]
    span = (end - s0).days
    prev = [v for (s, e), v in flow.items() if _near(s, s1) and abs((e - s).days - span) <= 10]
    return a + y - prev[0] if prev else np.nan


def quarters(flow: dict) -> dict:
    """{季末: 单季数值}。没有直接披露的季度（通常是第四季）用相邻两个累计数相减。"""
    q = {e: v for (s, e), v in flow.items() if 80 <= (e - s).days <= 100}
    by_start = {}
    for (s, e), v in flow.items():
        by_start.setdefault(s, []).append((e, v))
    for items in by_start.values():
        items.sort()
        for (e0, v0), (e1, v1) in zip(items[:-1], items[1:]):
            if 80 <= (e1 - e0).days <= 100 and not any(_near(e1, e) for e in q):
                q[e1] = v1 - v0
    return q


def sue(q: dict, end) -> tuple[float, float]:
    """(本季净利, SUE)。SUE = 本季同比变化 ÷ 过去 8 个季度同比变化的标准差（不含本季，至少 6 个）。"""
    ends = sorted(q)

    def at(target):
        m = [e for e in ends if _near(e, target, 15)]
        return q[m[0]] if m else np.nan
    now = at(end)
    d = [at(end - pd.Timedelta(days=round(91.31 * k))) - at(end - pd.Timedelta(days=round(91.31 * (k + 4))))
         for k in range(9)]
    past = np.array(d[1:], dtype=float)
    past = past[~np.isnan(past)]
    sd = past.std(ddof=1) if len(past) >= 6 else np.nan
    return now, d[0] / sd if sd and sd > 0 else np.nan


def company(cik: int, facts: dict) -> list[dict]:
    """逐份申报处理一家公司。"""
    rows = []
    for k, tags in TAGS.items():
        for rank, t in enumerate(tags):
            for u in facts.get(t, {}).get("units", {}).get("USD", []):
                if u["form"] in FORMS:
                    rows.append((u["filed"], u["accn"], k, rank, u.get("start"), u["end"], float(u["val"])))
    if not rows:
        return []
    d = pd.DataFrame(rows, columns=["filed", "accn", "k", "rank", "start", "end", "val"])
    for c in ("filed", "start", "end"):
        d[c] = pd.to_datetime(d[c])
    know = {"cfo": {}, "ni": {}, "at": {}}
    best = {"cfo": {}, "ni": {}, "at": {}}                    # 已知数字来自第几优先的标签
    out = []
    for (filed, accn), g in d.sort_values(["filed", "accn", "rank"], ascending=[True, True, False]).groupby(
            ["filed", "accn"], sort=True):
        for r in g.itertuples():
            key = r.end if r.k == "at" else (r.start, r.end)
            if r.rank <= best[r.k].get(key, 9):               # 低优先标签不覆盖高优先的
                know[r.k][key], best[r.k][key] = r.val, r.rank
        end = g["end"].max()
        if (filed - end).days > 200:                          # 迟交太久或只含旧数的更正
            continue
        assets = {e: v for e, v in know["at"].items() if v > 0}
        now = [v for e, v in assets.items() if _near(e, end, 3)]
        ago = [v for e, v in assets.items() if _near(e, end - pd.Timedelta(days=365), 15)]
        qn, s = sue(quarters(know["ni"]), end)
        out.append({"cik": str(cik), "filed": filed, "end": end, "cfo_ttm": ttm(know["cfo"], end),
                    "at": now[0] if now else np.nan, "at_ago": ago[0] if ago else np.nan,
                    "ni_q": qn, "sue": s})
    return out


def part(ciks: list[int]) -> list[dict]:
    out = []
    with zipfile.ZipFile(DIR / "companyfacts.zip") as z:
        have = set(z.namelist())
        for c in ciks:
            n = f"CIK{c:010d}.json"
            if n in have:
                out += company(c, json.loads(z.read(n))["facts"].get("us-gaap", {}))
    return out


def build(ciks: list[int]) -> pd.DataFrame:
    with ProcessPoolExecutor(4) as ex:
        rows = [r for p in ex.map(part, [ciks[i::64] for i in range(64)]) for r in p]
    f = pd.DataFrame(rows).sort_values(["cik", "filed", "end"], ignore_index=True)
    f.to_parquet(DIR / "fundamentals.parquet")
    return f
