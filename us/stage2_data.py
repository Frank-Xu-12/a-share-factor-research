"""把 Alpaca 日线和 SEC 总股本拼成"日期 × 代码"宽表，并做规则里要求的数据检查（不看因子收益）。

用法：python us/stage2_data.py      只打印数据检查，结果写 results/us_stage2/data_check.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config_us as C  # noqa: E402

OUT = C.ROOT.parent / "results" / "us_stage2"
MAX_CAP = 1e13
STALE_DAYS = 400                       # 总股本最多沿用多久
# 人工核对过的公司行动，只依据公告和价格跳变，与因子无关
ZERO_DAYS = (("IAC", "2020-07-01"),      # 分出 Match，行情商没有复权
             ("UHAL", "2022-11-10"))     # 每股送 9 股无投票权股，行情商没有复权
CUT_DAYS = (("DNB", "2020-07-01"), ("WOOF", "2021-01-14"), ("HCP", "2021-12-09"),
            ("SAIL", "2025-02-13"), ("FIG", "2025-07-31"), ("S", "2021-06-30"),
            ("LB", "2024-06-28"), ("CZR", "2020-07-21"), ("EVHC", "2016-12-02"),   # 新上市，旧代码另有其主
            ("BHVN", "2022-10-04"), ("RNA", "2026-02-27"),   # 被收购，代码转给分出的新公司
            ("GRUB", "2021-06-15"))                          # 换股并入外国公司，每股比例不同
FUND = r"\bETF\b|\bETN\b|iShares|SPDR|ProShares|Direxion|Invesco .*(?:Fund|Trust|Series)|Vanguard|WisdomTree"
SKIP_SIC = {"6770", "6221"}            # 空白支票公司（SPAC）、商品基金
DOMESTIC = ("10-K", "10-Q", "10-KT", "10-QT", "10-K/A", "10-Q/A")   # 不含 ADR：ADR 与普通股比例不同
# 常见拆股、并股比例，用来把拆股和大额分红、分拆区分开
_R = [a / b for a, b in ((2, 1), (3, 1), (4, 1), (5, 1), (6, 1), (7, 1), (8, 1), (10, 1), (15, 1),
                         (20, 1), (25, 1), (30, 1), (40, 1), (50, 1), (100, 1), (3, 2), (4, 3), (5, 4),
                         (5, 2), (7, 2))]
RATIOS = np.array(sorted(_R + [1 / x for x in _R] + [1 / k for k in (12, 18, 35, 60, 75, 80, 150, 200)]))


def load_bars() -> dict[str, pd.DataFrame]:
    d = pd.concat([pd.read_parquet(f) for f in sorted((C.RAW / "alpaca").glob("bars_*.parquet"))],
                  ignore_index=True).drop_duplicates(["code", "date"])
    d["date"] = pd.to_datetime(d["date"])
    w = d.set_index(["date", "code"])
    out = {k: w[c].unstack().astype("float64") for k, c in
           (("price", "close"), ("close", "adj"), ("volume", "volume"))}
    days = out["price"]["SPY"].dropna().index               # 以 SPY 有成交的日子为交易日
    return {k: v.reindex(days) for k, v in out.items()}


def _day_ratio(x: pd.DataFrame) -> pd.DataFrame:
    """今日 ÷ 上一个有成交日；中间停牌也能算。"""
    f = x.ffill()
    return (x / f.shift(1)).where(x.notna())


def fix_adjustment(w: dict) -> dict:
    """修正分拆（spin-off）日的复权错误。

    Alpaca 把 2020 年以前的一些分拆记成了并股，复权后反而多跌一大截
    （例：美铝 2016-11-01 未复权 −20%，复权后 −73%）。
    判断：复权因子 g = 复权涨幅 ÷ 未复权涨幅 < 0.985，而且复权后的波动比未复权更大。
    真的并股正相反：未复权暴涨几倍，复权后正常。这些日子真实收益未知，按 0 处理。
    """
    adj, raw = _day_ratio(w["close"]), _day_ratio(w["price"])
    bad = (adj / raw < 0.985) & (np.log(adj).abs() > np.log(raw).abs())
    for code, day in ZERO_DAYS:
        if code in bad and pd.Timestamp(day) in bad.index:
            bad.loc[day, code] = True
    r = adj.mask(bad, 1.0)
    first = w["close"].bfill().iloc[0]
    r = r.where(r.notna() | w["close"].isna(), 1.0)         # 每列第一个价格
    out = dict(w)
    out["close"] = (r.fillna(1.0).cumprod() * first).where(w["close"].notna())
    out["fixed"] = bad
    return out


def split_segments(w: dict, gap: int = 10) -> dict:
    """同一代码中断超过 gap 个交易日后再出现，多半是代码被另一家公司重新使用，拆成两列。

    例：FB 在 2022-06 改名后停用，2025 年起被一只基金使用。后一段的列名为"代码#起始日期"。
    无缝换主的（META 在 2022-06-09 从一只基金变成原 FB）靠单日涨幅超过 3.5 倍且不是拆并股来识别，
    破产重组后的新股（BTU、VAL）也会这样切开，旧股按最后成交价了结；另有人工核对过的 CUT_DAYS。
    """
    price = w["price"]
    has = price.notna().to_numpy()
    n = np.arange(len(price))
    jump = (_day_ratio(w["close"]) > 4.5).to_numpy().copy()
    for code, day in CUT_DAYS:
        if code in price and pd.Timestamp(day) in price.index:
            jump[price.index.get_loc(day), price.columns.get_loc(code)] = True
    moves = []                                     # (原列, 新列名, 起行)
    for j, c in enumerate(price.columns):
        r = n[has[:, j]]
        cut = r[1:][(np.diff(r) > gap + 1) | jump[r[1:], j]]
        moves += [(c, f"{c}#{price.index[i].date()}", i) for i in cut]
    if not moves:
        return w
    out = {}
    for k, d in w.items():
        base, new = d.copy(), {}
        for c, name, i in moves:                   # 起行递增，后一段从前一段里切走
            src = base[c]
            new[name] = src.where(n >= i)
            nxt = [m for q, _, m in moves if q == c and m > i]
            if nxt:
                new[name] = new[name].where(n < nxt[0])
        for c in {c for c, _, _ in moves}:
            first = min(i for q, _, i in moves if q == c)
            base[c] = base[c].where(n < first)
        out[k] = pd.concat([base, pd.DataFrame(new, index=d.index)], axis=1)
    return out


def stitch_renames(w: dict, ev: pd.DataFrame, gap: int = 5) -> tuple[dict, dict]:
    """公司改代码（FB → META）时把前后两段接成一列，否则改名后要等一年才有足够历史。

    条件：同一 cik；新代码第一天在旧代码最后一天之后 gap 个交易日内；衔接价格比在 0.8 到 1.25 之间。
    """
    price = w["price"]
    first = {c: i for c, i in zip(price.columns, price.notna().to_numpy().argmax(0))}
    last = {c: len(price) - 1 - i for c, i in
            zip(price.columns, price.notna().to_numpy()[::-1].argmax(0))}
    segs = {}
    for c in price.columns:
        segs.setdefault(c.split("#")[0], []).append(c)
    joined, out = {}, {k: d.copy() for k, d in w.items()}
    for _, codes in ev.groupby("cik")["code"].unique().items():
        cs = sorted({x for c in codes for x in segs.get(c, [])}, key=first.get)
        for old, new in ((o, n) for n in cs for o in cs if o != n and o not in joined):
            if old in joined or not 1 <= first[new] - last[old] <= gap:
                continue
            ratio = price[new].iloc[first[new]] / price[old].iloc[last[old]]
            if not 0.8 <= ratio <= 1.25:
                continue
            adj = out["close"][new].iloc[first[new]] / price[new].iloc[first[new]]
            for k in out:                          # 旧段的复权价按新段第一天的复权系数对齐
                part = out[k][old]
                if k == "close":
                    part = part * adj * price[old].iloc[last[old]] / out[k][old].iloc[last[old]]
                out[k][new] = out[k][new].where(out[k][new].notna(), part)
            joined[old] = new
    return {k: d.drop(columns=list(joined)) for k, d in out.items()}, joined


def assign_segments(ev: pd.DataFrame, price: pd.DataFrame) -> pd.DataFrame:
    """把每份申报对应到申报当时（允许早 90 天）仍在交易的那一段代码。"""
    has = price.notna().to_numpy()
    span = pd.DataFrame({"seg": price.columns, "code": [c.split("#")[0] for c in price.columns],
                         "a": price.index[has.argmax(0)],
                         "b": price.index[len(price) - 1 - has[::-1].argmax(0)]})
    e = ev.reset_index(drop=True).reset_index().merge(span, on="code")
    e.loc[e["a"] == price.index[0], "a"] = pd.Timestamp("2000-01-01")   # 2016 年前的申报归第一段
    e = e[(e["filed"] >= e["a"] - pd.Timedelta(days=90)) & (e["filed"] <= e["b"])]
    e = e.sort_values("a").drop_duplicates("index", keep="first")
    return e.assign(code=e["seg"]).drop(columns=["index", "seg", "a", "b"])


def split_factor(price: pd.DataFrame, close: pd.DataFrame) -> pd.DataFrame:
    """累计拆股倍数：2 拆 1 当天起乘 2。由"复权涨幅 ÷ 未复权涨幅"识别，且要接近常见比例。"""
    a, p = _day_ratio(close), _day_ratio(price)
    r = (a / p).where(np.log(a).abs() < np.log(p).abs()).to_numpy()    # 真拆股：复权后比未复权平稳
    k = np.clip(np.searchsorted(RATIOS, np.nan_to_num(r, nan=1.0)), 1, len(RATIOS) - 1)
    lo, hi = RATIOS[k - 1], RATIOS[k]
    near = np.where(np.abs(r / lo - 1) < np.abs(r / hi - 1), lo, hi)
    s = np.where(np.abs(r / near - 1) < 0.02, near, 1.0)
    return pd.DataFrame(s, price.index, price.columns).cumprod()


def merge_cover(f: pd.DataFrame, cover: pd.DataFrame) -> pd.DataFrame:
    """优先用封面上的在外流通股数；但封面明显小于报表数（<80%）时多半只报了一类股份，用报表数。

    再去掉单位写错的孤立跳变：与前后两份申报都相差 10 倍以上，且前后两份彼此一致。
    """
    f = f.merge(cover, on="adsh", how="left", validate="many_to_one")
    f["report"] = f["shares"]                      # 报表里的股数，留作交叉核对
    use = f["cover"].notna() & (f["shares"].isna() | (f["cover"] >= 0.8 * f["shares"]))
    f["shares"] = f["cover"].where(use, f["shares"])
    f["ddate"] = pd.to_datetime(f["cover_date"].where(
        use, f["ddate"].astype("Int64").astype(str)), format="mixed", errors="coerce")
    f["tag"] = f["tag"].where(~use, "cover")
    f["other"] = f["report"].where(use)            # 用了封面时，报表数是另一个来源
    return f[f["shares"].gt(0)].copy()


def one_company_per_code(ev: pd.DataFrame, current: pd.DataFrame) -> pd.DataFrame:
    """母子公司常用同一个文件名前缀（美国运通和它的信贷子公司都叫 axp）。

    同一代码下两家公司的申报期重叠时，只留 SEC 现行清单里对应的那家；清单里没有就留申报最多的。
    不重叠的（重组后换了 cik）都保留。
    """
    cur = set(zip(current["ticker"].str.replace("-", "."), current["cik"].astype(int).astype(str)))
    drop = []
    for code, g in ev.groupby("code"):
        if g["cik"].nunique() < 2:
            continue
        c = g.groupby("cik")["filed"].agg(["min", "max", "size"])
        c["cur"] = [(code.split("#")[0], k) in cur for k in c.index]
        c = c.sort_values(["cur", "size"], ascending=False)
        kept = []
        for k, r in c.iterrows():
            if any(r["min"] <= q["max"] and r["max"] >= q["min"] for q in kept):
                drop.append((code, k))
            else:
                kept.append(r)
    bad = pd.MultiIndex.from_tuples(drop, names=["code", "cik"]) if drop else []
    return ev[~pd.MultiIndex.from_frame(ev[["code", "cik"]]).isin(bad)]


def screen_shares(unit: np.ndarray, other: np.ndarray) -> np.ndarray:
    """按时间顺序检查一家公司的（拆股调整后）总股本，返回是否可信。只用当时和过去的申报。

    比上一个可信值大或小约 1000 倍、100 万倍的，是"千股""百万股"单位写错，不可能是真的增发，
    即使连续出现也不接受。

    与上一个可信值相差 3 倍以内：接受。否则要有旁证才接受：
    同一份申报的另一来源与它相差 1.5 倍以内，或者上一份被拒绝的数与它相差 1.5 倍以内（连续两次确认）。
    第一份申报没有历史，两个来源都有且对不上时先不用。
    """
    near = lambda a, b, k: a > 0 and b > 0 and 1 / k <= a / b <= k  # noqa: E731
    ok, last, rejected = np.zeros(len(unit), bool), np.nan, np.nan
    for i, (u, o) in enumerate(zip(unit, other)):
        if np.isnan(last):
            good = np.isnan(o) or near(u, o, 1.5) or near(u, rejected, 1.5)
        else:
            good = near(u, last, 3) or near(u, o, 1.5) or near(u, rejected, 1.5)
        scale = abs(np.log10(u / last)) if not np.isnan(last) else 0
        good = good and not any(abs(scale - k) < 0.3 for k in (3, 6))
        ok[i] = good
        last, rejected = (u, np.nan) if good else (last, u)
    return ok


def share_events(filings: pd.DataFrame, current: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
    """每份申报 → 当时的交易代码。优先用文件名里的代码；没有就沿用同一公司前后的代码；再没有用现在的。"""
    f = filings[filings["form"].isin(DOMESTIC) & ~filings["sic"].isin(SKIP_SIC)].sort_values(["cik", "filed"]).copy()
    traded = volume.sum()
    known = set(volume.columns)
    cur = current.assign(cik=current["cik"].astype(int).astype(str), v=current["ticker"].str.replace("-", ".")
                         .map(traded).fillna(0)).sort_values("v")
    cur = cur[cur["v"] > 0].drop_duplicates("cik", keep="last").set_index("cik")["ticker"].str.replace("-", ".")
    f["cik"] = f["cik"].astype(int).astype(str)
    f["code"] = f["ticker"].where(f["ticker"].isin(known))
    g = f.groupby("cik")["code"]
    f["code"] = g.ffill()
    f["code"] = f["code"].fillna(f.groupby("cik")["code"].bfill()).fillna(f["cik"].map(cur))
    return f.dropna(subset=["code", "ddate"])[["code", "cik", "name", "filed", "ddate", "shares", "other", "tag"]]


def factor_price(price, factor, ev, days) -> np.ndarray:
    """申报当天的 价格 × 拆股倍数，乘以调整后股数就是市值；没有价格的返回 NaN。"""
    if price is None:
        return np.full(len(ev), np.nan)
    i = np.clip(days.searchsorted(ev["filed"]), 0, len(days) - 1)
    j = factor.columns.get_indexer(ev["code"])
    return price.reindex(columns=factor.columns).to_numpy()[i, j] * factor.to_numpy()[i, j]


def daily_shares(ev: pd.DataFrame, factor: pd.DataFrame, price: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """每天每个代码：已申报的最新总股本（按之后的拆股调整）和对应公司 cik。申报次日起才可用。"""
    days = factor.index
    ev = ev[ev["code"].isin(factor.columns)].sort_values("filed").reset_index(drop=True)
    pos = days.searchsorted(ev["ddate"], side="right") - 1
    col = factor.columns.get_indexer(ev["code"])
    base = np.where(pos >= 0, factor.to_numpy()[np.maximum(pos, 0), col], 1.0)
    ev = ev.assign(unit=ev["shares"].to_numpy() / base, day=days.searchsorted(ev["filed"], side="right"))
    ev["other_unit"] = ev["other"].to_numpy(dtype="float64") / base if "other" in ev else np.nan
    # 市值超过 10 万亿美元的一定是单位写错（样本期内没有公司达到过）
    cap = ev["unit"].to_numpy() * factor_price(price, factor, ev, days)
    ev = ev[~(cap > MAX_CAP)].reset_index(drop=True)
    ok = np.concatenate([screen_shares(g["unit"].to_numpy(), g["other_unit"].to_numpy())
                         for _, g in ev.groupby("code", sort=False)]) if len(ev) else []
    order = np.concatenate([g.index.to_numpy() for _, g in ev.groupby("code", sort=False)])
    ev = ev.loc[order[ok]].sort_values("filed")
    ev = ev[ev["day"] < len(days)].drop_duplicates(["code", "day"], keep="last")
    ev["day"] = days[ev["day"]]
    wide = lambda c: ev.pivot(index="day", columns="code", values=c).reindex(days)  # noqa: E731
    limit = int(STALE_DAYS * 252 / 365)
    unit = wide("unit").ffill(limit=limit).reindex(columns=factor.columns)
    cik = wide("cik").ffill(limit=limit).reindex(columns=factor.columns)
    return (unit * factor).astype("float64"), cik


def load_all() -> dict:
    b = load_bars()
    fil = pd.read_parquet(C.RAW / "sec" / "filings.parquet")
    cur = pd.read_parquet(C.RAW / "sec" / "tickers.parquet")
    cover = pd.read_parquet(C.RAW / "sec" / "cover.parquet")
    ev = share_events(merge_cover(fil, cover), cur, b["volume"])
    b = fix_adjustment(b)
    fixed = b.pop("fixed")
    b = split_segments(b)
    ev = one_company_per_code(ev, cur)
    seg_ev = assign_segments(ev, b["price"])
    b, joined = stitch_renames(b, ev)

    def final(c):
        while c in joined:
            c = joined[c]
        return c
    ev = seg_ev.assign(code=seg_ev["code"].map(final))
    fac = split_factor(b["price"], b["close"])
    b["shares"], b["cik"] = daily_shares(ev, fac, b["price"])
    b["factor"] = fac
    turn = b["volume"] / b["shares"]
    b["shares"] = b["shares"].where(turn.rolling(21, min_periods=5).median() < 1.0)   # 月中位换手 >100%/日必为错配
    a = pd.read_parquet(C.RAW / "alpaca" / "assets.parquet").drop_duplicates("symbol")
    funds = set(a.loc[a["name"].fillna("").str.contains(FUND, regex=True), "symbol"])
    b["shares"].loc[:, [c for c in b["shares"] if c.split("#")[0] in funds]] = np.nan   # 基金不是普通股
    b["events"], b["joined"], b["fixed"] = ev, joined, fixed
    b["foreign"] = fil.loc[~fil["form"].isin(DOMESTIC), "ticker"].dropna().unique()   # 20-F、40-F 申报者
    return b
