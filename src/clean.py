"""数据清洗：把原始日线整理成三张可以直接用于因子研究和回测的表。

运行方式（在仓库根目录）：
    python src/clean.py
    python src/clean.py --raw-dir 其他目录 --out-dir 其他目录 --report-dir 其他目录   # 测试时用

总原则
    1. 只打标记，不删行。原始日线有多少行，清洗后就有多少行（自检会核对）。
       剔除 ST、停牌、新股等规则放到"月末股票池"那一步，每条规则单独一列，
       这样每个月每条规则剔掉多少只都能数出来，换规则也不用重新清洗。
    2. 只改确实错误的值（C31 的成交额、C29 的估值 0），每一处修改都记进 clean_log.csv。
    3. 股票池只用调仓日当天及以前能知道的信息，不用 outDate。outDate 只在报告的
       "退市整理期核查"里用来检验整理期规则抓得准不准。
    4. 判断口径（涨跌停价、是否有成交、一字板）来自 src/rules.py，与 quality.py 共用。

产出（config.CLEAN_DIR = data/clean，不上传 GitHub，可由代码重新生成）：
    daily.parquet        日线面板：date × code 一行，原始字段 + 日收益、成交均价、复权价、各种标记
    pool.parquet         月末股票池：每个月末、每只在市 A 股一行，每条剔除规则一列，in_pool，
                         以及按公告日对齐的总股本和总市值 mktcap（总股本下载完之后才有）
    fwd_returns.parquet  下月收益：每个月末、每只在市 A 股一行，两种成交口径 + 退市敏感性
    clean_log.csv        修改日志：每改一个值一行（日期、代码、字段、原值、新值、规则编号）
产出（results/clean，上传 GitHub，数字可复算）：
    clean_report.md      清洗报告：修改统计、每月各规则剔除数、收益口径说明、退市整理期核查、自检结果
    pool_counts.csv      每个月末各条规则命中的股票数和最终入池数
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
import rules  # noqa: E402
from quality import (ANCHOR_CODE, ANCHOR_RETURN, ANCHOR_YEAR, VALUATION_COLS,  # noqa: E402
                     load_raw, md_table)

# 日线面板保留的原始字段（pctChg 不用：收益一律用 close / preclose；adjustflag 全是 3）
RAW_KEEP = ["date", "code", "open", "high", "low", "close", "preclose", "volume", "amount",
            "turn", "tradestatus", "isST"] + VALUATION_COLS

# 股票池的剔除规则：列名 → 报告里的中文名。顺序就是报告里的顺序
POOL_RULES = {
    "ex_no_data": "当天无日线",
    "ex_cdr": "CDR",
    "ex_st": "ST",
    "ex_suspended": "停牌或无成交",
    "ex_new": f"上市不满 {config.MIN_LISTED_DAYS} 天",
    "ex_limit_up": "一字涨停",
    "ex_delisting": "退市整理期",
    "ex_penny": f"收盘价低于 {config.PENNY_PRICE:g} 元",
}

LOG_COLS = ["date", "code", "field", "old", "new", "rule", "note"]


# ---------------------------------------------------------------------------
# 1. 修正错误值（每一处都记日志）
# ---------------------------------------------------------------------------
def log_changes(d: pd.DataFrame, mask: pd.Series, field: str, new, rule: str,
                note: str) -> pd.DataFrame:
    """把 d 里 mask 为真的行的 field 改成 new，返回这些修改的日志。"""
    log = pd.DataFrame({"date": d.loc[mask, "date"], "code": d.loc[mask, "code"].astype("str"),
                        "field": field, "old": d.loc[mask, field]})
    d.loc[mask, field] = new
    log["new"] = d.loc[mask, field]
    log["rule"], log["note"] = rule, note
    return log[LOG_COLS]


def fix_values(d: pd.DataFrame) -> pd.DataFrame:
    """C31：成交额沿用前一日 → 设为缺失；C29：估值为 0 → 设为缺失。返回修改日志。

    C31 的判断与 quality.check_stale_amount 一致：有成交、amount 与同一只股票上一条记录
    完全相同、volume 却不同。已用 scripts/recheck_days.py 核实是 BaoStock 源数据错误。
    volume 和 turn 是对的，所以只动 amount。
    """
    logs = []
    g = d.groupby("code", sort=False, observed=True)
    prev_amount, prev_volume = g["amount"].shift(1), g["volume"].shift(1)
    stale = (d["tradable"] & (d["amount"] == prev_amount) & (d["volume"] != prev_volume))
    logs.append(log_changes(d, stale, "amount", np.nan, "C31", "成交额等于前一日，源数据错误"))

    for col in VALUATION_COLS:
        zero = d[col] == 0
        logs.append(log_changes(d, zero, col, np.nan, "C29", "估值恰好为 0，视为缺失"))
    return pd.concat(logs, ignore_index=True)


# ---------------------------------------------------------------------------
# 2. 日线面板：收益、成交均价、复权价、标记
# ---------------------------------------------------------------------------
def build_daily(raw, trade_days: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """在原始日线上加列。行数和顺序（code、date 升序）都不变。"""
    d = raw.daily[RAW_KEEP].copy()
    cal = pd.Index(pd.to_datetime(trade_days))
    d["cal_idx"] = cal.get_indexer(d["date"]).astype("int32")

    # 是否有成交、一字板：必须在修改 amount 之前算（C31 的行确实有成交）
    d["tradable"] = rules.tradable(d)
    d["limit_up_flat"], d["limit_down_flat"] = rules.one_word(d)
    log = fix_values(d)

    # 日收益：close / preclose - 1，已包含分红送转（preclose 是除权参考价）。
    # 没有成交的日子收益记 0：实测这些行 close 都等于 preclose，这里强制一下并记日志，
    # 防止哪天数据里冒出停牌却变价的行，悄悄带进收益
    ret = d["close"] / d["preclose"] - 1
    ret = ret.where((d["preclose"] > 0) & (d["close"] > 0))
    bad = ~d["tradable"] & (ret.abs() > 1e-12)
    if bad.any():
        log = pd.concat([log, pd.DataFrame({
            "date": d.loc[bad, "date"], "code": d.loc[bad, "code"].astype("str"),
            "field": "ret", "old": ret[bad], "new": 0.0, "rule": "SUSP",
            "note": "无成交日收益强制为 0"})[LOG_COLS]], ignore_index=True)
    d["ret"] = ret.mask(~d["tradable"], 0.0)

    # 复权价：从每只股票第一天的收盘价开始，按日收益连乘。效果等同后复权价，
    # 因子（如 20 日反转）用它算区间涨幅；adj_factor = adj_close / close
    g = d.groupby("code", sort=False, observed=True)
    first_close = g["close"].transform("first")
    d["adj_close"] = first_close * (1 + d["ret"].fillna(0)).groupby(
        d["code"], sort=False, observed=True).cumprod()
    d["adj_factor"] = d["adj_close"] / d["close"]

    # 成交均价 = amount / volume（单位：元/股）。主结果按调仓日次日的均价成交。
    # 限制在 [low, high] 内（四舍五入可能略微越界）。C31 的行 amount 已是缺失，
    # 用四价均值代替，并标出 vwap_is_proxy
    vwap = (d["amount"] / d["volume"]).where(d["tradable"])
    vwap = vwap.clip(lower=d["low"], upper=d["high"])
    proxy = d["tradable"] & vwap.isna()
    d["vwap"] = vwap.mask(proxy, d[["open", "high", "low", "close"]].mean(axis=1))
    d["vwap_is_proxy"] = proxy

    # 流通股本估计 = 成交量 / 换手率。turn 单位是 %，只保留 4 位小数，成交极少时会舍成 0，
    # 这种行不估计。用于和下载的股本数据交叉核对
    d["float_shares_est"] = (d["volume"] / (d["turn"] / 100)).where(d["tradable"] & (d["turn"] > 0))

    d["is_cdr"] = d["code"].astype("str").str.startswith(rules.CDR_PREFIX)
    return d, log


# ---------------------------------------------------------------------------
# 3. 月末股票池
# ---------------------------------------------------------------------------
def delisting_signal(d: pd.DataFrame) -> pd.Series:
    """只用当时可知的信息，标记"疑似退市整理期"的行。

    依据：整理期的日线 isST 会从 1 变回 0（简称改成"XX退"），而整理期首日不设涨跌幅、
    通常暴跌。所以：isST 由 1 变 0 之后的第一个有成交日，如果收盘价超出按 isST=0 算的
    正常涨跌停价，就认定从这天起进入整理期，标记 DELIST_FLAG_DAYS 个交易日（含当天）。
    正常摘帽（也是 1 变 0）的首日不会突破正常涨跌停，所以基本不会误判。
    这一天收盘后就能做出判断，月末当天触发也不算用到未来信息。
    """
    n = len(d)
    code = d["code"]
    g = d.groupby(code, sort=False, observed=True)
    prev_st = g["isST"].shift(1)
    event = (prev_st == 1) & (d["isST"] == 0)
    # 每行往后（含本行）第一个有成交的行号
    pos = pd.Series(np.where(d["tradable"], np.arange(n), np.nan), index=d.index)
    nxt = pos.groupby(code, sort=False, observed=True).bfill()
    start = nxt[event].dropna().astype(np.int64).unique()
    s = d.iloc[start]
    up, dn = rules.limit_prices(s)
    tol = config.LIMIT_PRICE_TOL
    breach = (s["close"] > up + tol) | (s["close"] < dn - tol)
    start = start[breach.to_numpy()]
    # 把整理期起点的 cal_idx 向后填充到同一只股票的后续行，再看距起点多少个交易日
    st_cal = pd.Series(np.nan, index=d.index)
    st_cal.iloc[start] = d["cal_idx"].iloc[start].to_numpy()
    st_cal = st_cal.groupby(code, sort=False, observed=True).ffill()
    age = d["cal_idx"] - st_cal
    return (age >= 0) & (age < config.DELIST_FLAG_DAYS)


def days_to_out(d: pd.DataFrame, stock_basic: pd.DataFrame, trade_days: list[str]) -> pd.Series:
    """每行距 outDate 还有几个交易日（outDate 当天为 0；没有 outDate 或在样本之后为 NaN）。"""
    cal = pd.Index(pd.to_datetime(trade_days))
    out = rules.to_date(d["code"].astype("str").map(stock_basic.set_index("code")["outDate"]))
    out_idx = pd.Series(cal.searchsorted(out.fillna(pd.Timestamp("2200-01-01"))), index=d.index)
    return (out_idx - d["cal_idx"]).astype("float64").where(out.notna() & (out <= cal[-1]))


def flag_pool(d: pd.DataFrame, universe: pd.DataFrame, stock_basic: pd.DataFrame,
              trade_days: list[str]) -> pd.DataFrame:
    """每个月末、每只在市 A 股一行，每条剔除规则一列（True = 被这条规则剔除）。

    在市名单来自 universe.parquet（query_all_stock 当天的结果，含后来退市的股票）。
    所有规则只用当天及以前的日线和 ipoDate，不用 outDate：
      ex_st          当天日线 isST == 1（不用名单简称：简称是下载时的快照）
      ex_suspended   当天没有成交（停牌或 volume/amount 为 0）
      ex_new         月末距 ipoDate 不满 MIN_LISTED_DAYS 个自然日
      ex_limit_up    当天一字涨停，买不进
      ex_delisting   疑似退市整理期（见 delisting_signal：isST 由 1 变 0 后首个成交日突破涨跌停）
      ex_penny       当天收盘价低于 PENNY_PRICE 元（面值退市风险，很多退市前从未 ST）
    """
    u = universe[["date", "code"]].copy()
    u["date"] = pd.to_datetime(u["date"])
    u["code"] = u["code"].astype("str")
    cols = ["date", "code", "isST", "tradable", "limit_up_flat", "close", "is_cdr",
            "delist_flag", "days_to_out", "float_shares_est"]
    me = d.loc[d["date"].isin(u["date"].unique()), cols].copy()
    me["code"] = me["code"].astype("str")
    p = u.merge(me, on=["date", "code"], how="left", indicator=True)

    ipo = rules.to_date(p["code"].map(stock_basic.set_index("code")["ipoDate"]))
    p["ex_no_data"] = p["_merge"] == "left_only"
    p["ex_cdr"] = p["is_cdr"].fillna(False).astype(bool) & config.EXCLUDE_CDR
    p["ex_st"] = (p["isST"] == 1) & config.EXCLUDE_ST
    p["ex_suspended"] = ~p["tradable"].fillna(False).astype(bool) & config.EXCLUDE_SUSPENDED
    p["ex_new"] = ipo.isna() | ((p["date"] - ipo).dt.days < config.MIN_LISTED_DAYS)
    p["ex_limit_up"] = (p["limit_up_flat"].fillna(False).astype(bool)
                        & config.EXCLUDE_LIMIT_UP_UNBUYABLE)
    p["ex_delisting"] = p["delist_flag"].fillna(False).astype(bool) & config.EXCLUDE_DELISTING
    p["ex_penny"] = (p["close"] < config.PENNY_PRICE) & config.EXCLUDE_PENNY
    # 不在 A 股前缀里的代码（名单已过滤，这里兜底）
    p = p[p["code"].str.startswith(config.A_SHARE_PREFIXES)].copy()
    p["in_pool"] = ~p[list(POOL_RULES)].any(axis=1)
    keep = (["date", "code"] + list(POOL_RULES)
            + ["in_pool", "isST", "close", "days_to_out", "float_shares_est"])
    return p[keep].sort_values(["date", "code"], ignore_index=True)


def pool_counts(p: pd.DataFrame) -> pd.DataFrame:
    """每个月末：在市股票数、各条规则命中数（一只股票可能同时命中几条）、入池数。"""
    g = p.groupby("date")
    out = pd.DataFrame({"在市": g.size()})
    for col, name in POOL_RULES.items():
        out[name] = g[col].sum()
    out["入池"] = g["in_pool"].sum()
    return out.rename_axis("月末").reset_index()


def attach_shares(pool: pd.DataFrame, raw_dir: Path) -> tuple[pd.DataFrame, str]:
    """给月末股票池接上总股本、算总市值。股本来自 download_shares.py 下载的季报
    （data/raw/profit/<代码>.parquet），还没下载完就跳过，等下完重跑 clean.py 即可。

    防未来函数：月末 t 只用公告日 pubDate <= t 的最新一期报告（不能按报告期 statDate 对齐：
    2023 年年报的 statDate 是 2023-12-31，但要到 2024 年 4 月才公布）。
    信号在 t 收盘后计算、t+1 才成交，所以 t 当天公布的报告可以用。

    已知局限：股本只在季报里更新，两期之间的送转、增发、回购会滞后反映。
    share_check = 日线反推的流通股本 / 报告的流通 A 股，偏离 1 很多的行多半是这种滞后，
    报告里统计个数，因子模块再决定要不要校正。
    """
    prof_dir = raw_dir / "profit"
    files = sorted(prof_dir.glob("*.parquet")) if prof_dir.exists() else []
    cols = ["total_share", "liqa_share", "share_pub_date", "share_stat_date", "mktcap",
            "share_check"]
    if not files:
        for c in cols:
            pool[c] = np.nan
        return pool, f"没有找到 {prof_dir}（总股本还没下载完），市值列为空。下载完成后重跑 clean.py。"
    sh = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    sh = pd.DataFrame({
        "code": sh["code"].astype("str"),
        "share_pub_date": rules.to_date(sh["pubDate"]),
        "share_stat_date": rules.to_date(sh["statDate"]),
        "total_share": pd.to_numeric(sh["totalShare"], errors="coerce"),
        "liqa_share": pd.to_numeric(sh["liqaShare"], errors="coerce"),
    }).dropna(subset=["share_pub_date", "total_share"])
    sh = sh[sh["total_share"] > 0]
    # 同一天公布了两期（如年报和一季报一起发），取报告期更晚的那期
    sh = (sh.sort_values(["code", "share_pub_date", "share_stat_date"])
          .drop_duplicates(["code", "share_pub_date"], keep="last")
          .sort_values("share_pub_date", ignore_index=True))
    order = pool.index
    left = pool.sort_values("date")
    m = pd.merge_asof(left, sh, left_on="date", right_on="share_pub_date", by="code",
                      direction="backward", allow_exact_matches=True)
    m.index = left.index
    m = m.loc[order]
    m["mktcap"] = m["close"] * m["total_share"]
    m["share_check"] = m["float_shares_est"] / m["liqa_share"]
    ip = m["in_pool"]
    off = ip & ((m["share_check"] - 1).abs() > 0.2)
    text = (f"{len(files)} 只股票的季报股本。入池股票×月 {int(ip.sum()):,} 行，"
            f"有总股本的 {int((ip & m['total_share'].notna()).sum()):,} 行；"
            f"日线反推流通股本与报告流通 A 股相差超过 20% 的 {int(off.sum()):,} 行"
            "（多为两期报告之间的送转、解禁，股本数据滞后）。")
    return m.drop(columns=["float_shares_est"]), text


# ---------------------------------------------------------------------------
# 4. 下月收益
# ---------------------------------------------------------------------------
def forward_returns(d: pd.DataFrame, pool: pd.DataFrame, trade_days: list[str]) -> pd.DataFrame:
    """每个月末 t、每只在市股票：持有到下一个月末 t1 的收益，两种成交口径。

    收盘价口径（对照，学术常用）：t 收盘买、t1 收盘卖，= 复权价 t1 / t - 1。
    均价口径（主结果，实盘可行）：t 收盘后出信号，次日 b 按成交均价买；
        t1 收盘后出下一期信号，t1 的次日 s 按成交均价卖。
        b 当天没有成交或一字涨停 → 买不进，can_buy = False，收益为缺失（回测里不持有它）。
        s 当天没有成交或一字跌停 → 卖不出，顺延到之后第一个能卖的日子，sell_delay 记顺延了几个交易日。
    两个价格之间的分红送转用复权因子调整：复权均价 = vwap × adj_factor。

    持有期内退市（最后一行早于卖出日）：收益算到最后一个交易日的收盘价，之后视为现金，
    delisted = True。敏感性：*_d50 列在退市股上再打 DELIST_HAIRCUT 的折扣。
    样本最后一天仍停牌、等不到卖出日的：按最后一天收盘价估值，censored = True。
    """
    cal = pd.to_datetime(pd.Index(trade_days))
    last_cal = len(cal) - 1
    code_cat = d["code"].astype("category")
    codes = code_cat.cat.categories
    cid = code_cat.cat.codes.to_numpy().astype(np.int64)
    ci = d["cal_idx"].to_numpy().astype(np.int64)
    big = np.int64(len(cal) + 10)
    keys = cid * big + ci                       # d 按 code、date 排序，keys 严格递增
    assert (np.diff(keys) > 0).all(), "日线必须按 code、date 排序且无重复"
    n = len(d)
    adj = d["adj_close"].to_numpy()
    adj_vwap = (d["vwap"] * d["adj_factor"]).to_numpy()
    buyable = (d["tradable"] & ~d["limit_up_flat"]).to_numpy()
    sellable = (d["tradable"] & ~d["limit_down_flat"]).to_numpy()
    # 每行往后（含本行）第一个能卖出的行号；同一只股票内部向后填充
    nxt = pd.Series(np.where(sellable, np.arange(n), np.nan)).groupby(cid).bfill().to_numpy()

    month_ends = sorted(pool["date"].unique())
    next_me = dict(zip(month_ends[:-1], month_ends[1:]))
    f = pool[["date", "code"]].copy()
    f["next_date"] = f["date"].map(next_me)
    pc = pd.Categorical(f["code"], categories=codes).codes.astype(np.int64)
    t = cal.get_indexer(f["date"]).astype(np.int64)
    has_next = f["next_date"].notna().to_numpy()
    t1 = np.where(has_next, cal.get_indexer(f["next_date"].fillna(f["date"])), -1).astype(np.int64)

    def locate(target, side):
        """返回同一只股票里 cal_idx >= target（left）或 > target（right）的第一行行号。"""
        return np.searchsorted(keys, pc * big + target, side=side)

    stock_last = locate(np.full_like(pc, big - 1), "left") - 1
    last_ci = ci[stock_last]

    # t 当天的行（在市名单里的股票当天都应有行，C23 已核对）
    r0 = locate(t, "left")
    r0_c = np.clip(r0, 0, n - 1)
    ok0 = (pc >= 0) & (r0 < n) & (cid[r0_c] == pc) & (ci[r0_c] == t)
    # t1 及之前的最后一行
    r1 = locate(t1, "right") - 1
    ok1 = ok0 & has_next & (r1 >= r0)
    delisted_close = ok1 & (last_ci < t1)
    ret_close = np.where(ok1, adj[np.clip(r1, 0, n - 1)] / adj[r0_c] - 1, np.nan)

    # 均价口径
    b, s = t + 1, t1 + 1
    rb = locate(b, "left")
    rb_c = np.clip(rb, 0, n - 1)
    in_stock_b = (rb <= stock_last) & (ci[rb_c] == b)
    can_buy = ok1 & (s <= last_cal) & in_stock_b & buyable[rb_c]
    rs = locate(s, "left")
    rs_c = np.clip(rs, 0, n - 1)
    sell_row = np.where(rs <= stock_last, nxt[rs_c], np.nan)
    sell_row = np.where(np.isnan(sell_row), stock_last, sell_row).astype(np.int64)
    found = (rs <= stock_last) & ~np.isnan(nxt[rs_c])
    delisted_vwap = ~found & (last_ci < last_cal)
    censored = ~found & (last_ci == last_cal)
    sell_px = np.where(found, adj_vwap[sell_row], adj[sell_row])   # 卖不掉就按最后收盘价
    ret_vwap = np.where(can_buy, sell_px / adj_vwap[rb_c] - 1, np.nan)

    f["ret_close"] = ret_close
    f["delisted_close"] = delisted_close
    f["can_buy"] = can_buy
    f["buy_date"] = np.where(can_buy, cal[np.clip(b, 0, last_cal)], pd.NaT)
    f["sell_date"] = np.where(can_buy, cal[ci[sell_row]], pd.NaT)
    f["sell_delay"] = np.where(can_buy & found, ci[sell_row] - s, np.nan)
    f["ret_vwap"] = ret_vwap
    f["delisted"] = can_buy & delisted_vwap
    f["censored"] = can_buy & censored
    haircut = 1 + config.DELIST_HAIRCUT
    f["ret_close_d50"] = np.where(delisted_close, (1 + ret_close) * haircut - 1, ret_close)
    f["ret_vwap_d50"] = np.where(f["delisted"], (1 + ret_vwap) * haircut - 1, ret_vwap)
    for c in ("buy_date", "sell_date"):
        f[c] = pd.to_datetime(f[c])
    return f


# ---------------------------------------------------------------------------
# 5. 核查与自检
# ---------------------------------------------------------------------------
def delisting_check(d: pd.DataFrame, pool: pd.DataFrame) -> tuple[str, pd.DataFrame]:
    """事后核查（用到 outDate，只出现在报告里，不进股票池）：

    1. 退市前 DELIST_CHECK_DAYS 个交易日内有成交的行，isST 是不是 1；
    2. 月末调仓日落在这个窗口、且 ST 规则和停牌规则都没挡住的，整理期规则和 1 元规则抓到了多少；
    3. 整理期规则标记的月末行里，有多少其实并没有在 DELIST_CHECK_DAYS 内退市（误判）。
    """
    win = d["days_to_out"] <= config.DELIST_CHECK_DAYS
    t = d.loc[win & d["tradable"], ["code", "isST"]]
    near = pool["days_to_out"] <= config.DELIST_CHECK_DAYS
    leak = near & ~pool["ex_st"] & ~pool["ex_suspended"]
    caught = leak & pool["ex_delisting"]
    caught_any = leak & (pool["ex_delisting"] | pool["ex_penny"])
    false_pos = pool["ex_delisting"] & ~near
    text = (f"距 outDate {config.DELIST_CHECK_DAYS} 个交易日之内、当天有成交的行共 {len(t):,} 行"
            f"（{t['code'].nunique()} 只股票），其中 isST = 1 的占 {t['isST'].mean():.1%}，"
            "所以 ST 规则挡不住退市整理期。"
            f"月末调仓日落在这个窗口、既不是 ST 也没停牌的有 {int(leak.sum())} 行："
            f"整理期规则抓到 {int(caught.sum())} 行，加上 1 元规则共抓到 {int(caught_any.sum())} 行，"
            f"还剩 {int((leak & ~caught_any).sum())} 行会进入股票池。"
            f"整理期规则标记的月末行里，有 {int(false_pos.sum())} 行其实没有在窗口内退市（误判）。")
    rows = pool[leak][["date", "code", "isST", "close", "days_to_out", "ex_delisting", "ex_penny",
                       "in_pool"]]
    return text, rows


def self_checks(raw_rows: int, d: pd.DataFrame, f: pd.DataFrame) -> list[tuple[str, bool, str]]:
    out = []
    out.append(("行数不变", len(d) == raw_rows, f"原始 {raw_rows:,} 行，清洗后 {len(d):,} 行"))
    dup = int(d.duplicated(["date", "code"]).sum())
    out.append(("无重复 (date, code)", dup == 0, f"重复 {dup} 行"))
    s = d[(d["code"] == ANCHOR_CODE) & (d["date"].dt.year == ANCHOR_YEAR)]
    if s.empty:
        out.append(("复现锚点", True, f"数据里没有 {ANCHOR_CODE} {ANCHOR_YEAR} 年，跳过"))
    else:
        r = float((1 + s["ret"]).prod() - 1)
        out.append(("复现锚点（日收益连乘）", abs(r - ANCHOR_RETURN) < 1e-6,
                    f"{ANCHOR_CODE} {ANCHOR_YEAR} 年 = {r:.6f}，应为 {ANCHOR_RETURN}"))
        # 用月度收盘价口径收益连乘，应得到同一个数：检查月度收益的首尾对齐
        y = f[(f["code"] == ANCHOR_CODE) & (f["next_date"].dt.year == ANCHOR_YEAR)]
        if len(y) == 12:
            r_m = float((1 + y["ret_close"]).prod() - 1)
            out.append(("复现锚点（月收益连乘）", abs(r_m - ANCHOR_RETURN) < 1e-6,
                        f"{ANCHOR_CODE} {ANCHOR_YEAR} 年 12 个月 = {r_m:.6f}"))
    nan_ret = int((d["tradable"] & d["ret"].isna()).sum())
    out.append(("有成交行都有日收益", nan_ret == 0, f"缺失 {nan_ret} 行"))
    return out


def write_report(path: Path, d, log, pool, counts, f, checks, delist_text, delist_by_day,
                 share_text) -> None:
    log_sum = (log.groupby(["rule", "field", "note"]).size().rename("修改数").reset_index()
               if not log.empty else pd.DataFrame(columns=["rule", "field", "note", "修改数"]))
    total = pool_counts(pool).drop(columns="月末").sum().to_frame("合计（股票×月）").T
    fp = f[pool["in_pool"].to_numpy() & f["next_date"].notna().to_numpy()]
    cov = pd.DataFrame([{
        "入池股票×月": len(fp),
        "买不进(次日无成交或一字涨停)": int((~fp["can_buy"]).sum()),
        "卖出顺延": int((fp["sell_delay"] > 0).sum()),
        "持有期内退市(均价口径)": int(fp["delisted"].sum()),
        "样本末仍停牌": int(fp["censored"].sum()),
        "均价与收盘口径的月收益均值差": f"{(fp['ret_vwap'] - fp['ret_close']).mean():.4%}",
    }])
    lines = [
        "# 数据清洗报告\n",
        "由 `python src/clean.py` 生成，请勿手改。\n",
        "## 自检\n",
        md_table(pd.DataFrame([(a, "通过" if ok else "**失败**", c) for a, ok, c in checks],
                              columns=["检查", "结果", "说明"])),
        "## 修改日志统计\n",
        f"全部修改见 `data/clean/clean_log.csv`（{len(log):,} 行）。\n",
        md_table(log_sum),
        "## 月末股票池\n",
        f"{pool['date'].nunique()} 个月末。一只股票可能同时命中几条规则，所以各列相加大于剔除总数。"
        "每月明细见 `results/clean/pool_counts.csv`。\n",
        md_table(total),
        "## 下月收益（入池股票）\n",
        "主结果：调仓日次日按成交均价买入，下个调仓日次日按成交均价卖出；对照：月末收盘价买卖。\n",
        md_table(cov),
        "## 总股本与市值\n",
        share_text + "\n",
        "## 退市整理期核查（事后，用到 outDate）\n",
        delist_text + "\n",
        "月末落在退市前窗口、ST 和停牌规则都没挡住的行：\n",
        md_table(delist_by_day),
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# 6. 主流程
# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="数据清洗")
    parser.add_argument("--raw-dir", type=Path, default=config.RAW_DIR)
    parser.add_argument("--out-dir", type=Path, default=config.CLEAN_DIR)
    parser.add_argument("--report-dir", type=Path, default=config.RESULTS_DIR / "clean")
    args = parser.parse_args(argv)

    print(f"读取 {args.raw_dir} ...")
    raw = load_raw(args.raw_dir)
    raw_rows = len(raw.daily)
    print(f"共 {raw_rows:,} 行，开始清洗 ...")
    d, log = build_daily(raw, raw.trade_days)
    del raw.daily
    d["delist_flag"] = delisting_signal(d)
    d["days_to_out"] = days_to_out(d, raw.stock_basic, raw.trade_days)

    pool = flag_pool(d, raw.universe, raw.stock_basic, raw.trade_days)
    pool, share_text = attach_shares(pool, args.raw_dir)
    counts = pool_counts(pool)
    f = forward_returns(d, pool, raw.trade_days)
    checks = self_checks(raw_rows, d, f)
    delist_text, delist_by_day = delisting_check(d, pool)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    d.drop(columns=["cal_idx", "days_to_out"]).to_parquet(args.out_dir / "daily.parquet", index=False)
    pool.to_parquet(args.out_dir / "pool.parquet", index=False)
    f.to_parquet(args.out_dir / "fwd_returns.parquet", index=False)
    log.to_csv(args.out_dir / "clean_log.csv", index=False, encoding="utf-8-sig")
    counts.to_csv(args.report_dir / "pool_counts.csv", index=False, encoding="utf-8-sig")
    write_report(args.report_dir / "clean_report.md", d, log, pool, counts, f, checks,
                 delist_text, delist_by_day, share_text)

    for name, ok, note in checks:
        print(f"[{'通过' if ok else '失败'}] {name}：{note}")
    print(delist_text)
    print(share_text)
    print(f"\n报告：{args.report_dir / 'clean_report.md'}")
    return 0 if all(ok for _, ok, _ in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
