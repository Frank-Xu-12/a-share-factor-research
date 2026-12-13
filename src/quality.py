"""原始数据质量检查：只读、不改数据，把问题列清楚，留给 clean.py 决定怎么处理。

运行方式（在仓库根目录）：
    python src/quality.py
    python src/quality.py --raw-dir 其他目录 --out-dir 其他目录   # 测试时用

读取（download.py 的产出，都在 config.RAW_DIR = data/raw 下）：
    trade_dates.parquet            交易日历（calendar_date, is_trading_day）
    stock_basic.parquet            证券基本信息（code, ipoDate, outDate, type, status）
    universe.parquet               每个月末在市的 A 股名单（date, code, tradeStatus, code_name）
    daily_by_date/<日期>.parquet    每个交易日全市场不复权日线，字段见 config.DAILY_FIELDS

产出：
    results/quality/quality_report.md   报告：每项检查的结论、问题数、样例，以及数据概况
    results/quality/summary.csv         检查结论表（一项检查一行）
    data/quality/issues/<检查编号>.csv   每项检查的全部问题行（可能很大，不上传 GitHub）

检查结论分四级：
    FAIL  数据本身有错（缺文件、重复、价格自相矛盾、退市后还有行情……），必须先解决
    WARN  已知的数据特征或异常，数据没错但 clean.py 必须处理（停牌有量、复牌首日等）
    INFO  统计信息，不算问题（如除权除息日的数量）
    PASS  没有发现问题
有 FAIL 时程序以退出码 1 结束，方便以后在 run_all.py 里拦住后续步骤。

关于未来函数：这里是事后检查，可以看全样本。但报告里给问题分类时用到的某些信息
（例如"距离退市日不到 15 个交易日"要用到 outDate）在当时是不知道的，
只能用来解释异常，不能原样搬到 clean.py 里当剔除条件。每项检查的说明里都标明了。
"""

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

# 估值字段：第二阶段要用（例如 EP = 1 / peTTM）
VALUATION_COLS = ["peTTM", "pbMRQ", "psTTM", "pcfNcfTTM"]
# 日线里所有字段；除 date/code 外都应该能转成数字
DAILY_COLS = config.DAILY_FIELDS.split(",")
NUMERIC_COLS = [c for c in DAILY_COLS if c not in ("date", "code")]
# 载入内存时保留的列
KEEP_COLS = ["date", "code", "open", "high", "low", "close", "preclose", "volume",
             "amount", "adjustflag", "turn", "tradestatus", "pctChg", "isST"] + VALUATION_COLS

# 省内存：取值只有 0/1/3 的标记列和不需要高精度的列用 float32（空值仍可表示为 NaN）。
# 价格、成交量、成交额保持 float64，保证收益连乘能精确复算到 1e-6
SMALL_DTYPES = {"adjustflag": "float32", "tradestatus": "float32", "isST": "float32",
                "turn": "float32", "pctChg": "float32",
                **{c: "float32" for c in VALUATION_COLS}}

# 复现锚点：sh.600000 在 2024 年的累计收益（close/preclose 连乘），已和后复权价格核对过
ANCHOR_CODE = "sh.600000"
ANCHOR_YEAR = 2024
ANCHOR_RETURN = 0.611422

# 各种比较的容差
PCTCHG_TOL = 0.01        # pctChg 与 (close/preclose-1)*100 之差，单位：百分点
VWAP_TOL = 0.01          # 成交均价 amount/volume 允许超出 [low, high] 的比例
PRECLOSE_TOL = 1e-6      # preclose 与上一条记录 close 的相对差，小于它视为相等
NEW_LISTING_DAYS = 5     # 上市后前 5 个交易日：注册制新股不设涨跌幅限制
# 退市整理期：2020 年退市新规后 15 个交易日，之前 30 个交易日；整理期结束到 outDate
# 还隔着几天，所以取 40 个交易日
DELIST_WINDOW = 40
CDR_PREFIX = "sh.689"    # 科创板 CDR（存托凭证）代码段，被 "sh.68" 前缀误收进 A 股
EXAMPLES_IN_REPORT = 8   # 报告里每项检查最多展示几行样例


# 每项检查发现问题时，clean.py 的处理建议。报告里只列出非 PASS 的项。
# 原则：能用"当时可知"的信息判断的才能写成剔除规则；用到事后信息（outDate 等）的只能解释
HANDLING = {
    "C01": "重新运行 download.py 补齐；不能带着缺失的交易日进入清洗",
    "C02": "删除问题文件后重新下载",
    "C03": "逐个核对；无法解析的值当作缺失",
    "C04": "先核对重复行是否完全相同；相同则去重，不同则重新下载当天",
    "C05": "股票池按 config.A_SHARE_PREFIXES 过滤",
    "C06": "剔除 sh.689 开头的 CDR（不是普通 A 股，交易规则和股本口径不同）",
    "C07": "股票池只保留 stock_basic 中 type == 1 的代码",
    "C08": "逐个核对；取值异常的行当作不可交易",
    "C09": "关键字段缺失的行当作不可交易，收益记为缺失",
    "C10": "逐个核对；价格自相矛盾的行当作不可交易",
    "C11": "可交易 = tradestatus == 1 且 volume > 0；该行按停牌处理",
    "C12": "同上，volume == 0 的行按停牌处理，当天不能买卖",
    "C13": "多为退市前 tradestatus 标错、其实有成交（对照 C11）；以 volume > 0 判断，"
           "确实无成交的行收益记 0",
    "C14": "已用 scripts/recheck_days.py 核实是源数据错误（见 C31）：amount 是前一日的值，"
           "volume、turn 正常；这些行的 amount 设为缺失，不影响换手率因子",
    "C15": "换手率 > 100% 多见于上市首日，新股已被'上市满 365 天'剔除；其余逐个核对",
    "C16": "收益一律用 close / preclose - 1，不用 pctChg",
    "C17": "不需要处理：close / preclose 已包含分红送转",
    "C18": "逐个核对（缩股等）；收益仍用 close / preclose",
    "C19": "不剔除行情；但复牌首日不能作为买入日（月末停牌的股票已被剔除，下个月末才可能买入）",
    "C20": "缺行期间视为停牌，收益为 0，期间不能调仓",
    "C22": "以日线为准，退市日后的行删除",
    "C23": "股票池以月末名单为准；不一致的月份重新下载名单",
    "C24": "重新下载对应月份的名单，否则会有幸存者偏差",
    "C25": "核对 outDate；股票池不用 outDate 做剔除（事后信息）",
    "C26": "锚点不符说明收益口径或数据有误，必须先查清",
    "C27": "名单简称若是下载时的快照（从不随时间变化），不能用来判断当时是否 ST，"
           "股票池只用日线的 isST；若要交叉核对，需另找历史简称或 ST 变更记录",
    "C28": "第二阶段用 EP、BP 时，缺失的股票当月不参与该因子",
    "C29": "估值为 0 当作缺失",
    "C31": "amount 设为缺失（volume、turn 不受影响）；用到成交额的因子当天跳过",
    "C30": "调仓日一字涨停的股票不买入（config.EXCLUDE_LIMIT_UP_UNBUYABLE）；"
           "一字跌停的持仓当天卖不出，回测里顺延到下一个可卖出日",
}


@dataclass
class CheckResult:
    check_id: str
    name: str
    status: str                  # FAIL / WARN / INFO / PASS
    n_issues: int
    note: str
    detail: pd.DataFrame = field(default_factory=pd.DataFrame)


def make_result(check_id, name, detail, note, bad_status="FAIL", n=None) -> CheckResult:
    """detail 为空就是 PASS，否则是 bad_status。n 默认等于 detail 的行数。"""
    n = len(detail) if n is None else n
    status = "PASS" if n == 0 else bad_status
    return CheckResult(check_id, name, status, int(n), note, detail)


# ---------------------------------------------------------------------------
# 1. 读数据
# ---------------------------------------------------------------------------
@dataclass
class RawData:
    trade_days: list[str]            # 下载区间内的交易日（字符串，升序）
    stock_basic: pd.DataFrame
    universe: pd.DataFrame
    daily: pd.DataFrame              # 全部日线，已转成数字，按 code、date 排序
    file_issues: pd.DataFrame        # 读文件阶段发现的问题（文件名与 date 不符、字段不对等）
    parse_issues: pd.DataFrame       # 非空但无法转成数字的值
    missing_counts: pd.DataFrame     # 每列空值个数，按 tradestatus 拆分
    calendar_issues: pd.DataFrame    # 交易日缺文件 / 多出非交易日文件


def load_raw(raw_dir: Path) -> RawData:
    td = pd.read_parquet(raw_dir / "trade_dates.parquet")
    trade_days = sorted(
        td.loc[(td["is_trading_day"] == "1")
               & (td["calendar_date"] >= config.DOWNLOAD_START_DATE)
               & (td["calendar_date"] <= config.END_DATE), "calendar_date"].tolist()
    )
    stock_basic = pd.read_parquet(raw_dir / "stock_basic.parquet")
    universe = pd.read_parquet(raw_dir / "universe.parquet")

    day_dir = raw_dir / "daily_by_date"
    files = {p.stem: p for p in day_dir.glob("*.parquet")}
    missing_days = [d for d in trade_days if d not in files]
    extra_files = sorted(set(files) - set(trade_days))
    calendar_issues = pd.DataFrame(
        [{"date": d, "problem": "交易日没有日线文件"} for d in missing_days]
        + [{"date": d, "problem": "非交易日或区间外多出的文件"} for d in extra_files],
        columns=["date", "problem"],
    )

    parts, file_issues, parse_issues, missing_rows = [], [], [], []
    n_files = len(trade_days)
    for i, day in enumerate(trade_days, 1):
        if day not in files:
            continue
        if i % 250 == 0 or i == n_files:
            print(f"  读取日线 {i}/{n_files}")
        df = pd.read_parquet(files[day])
        if list(df.columns) != DAILY_COLS:
            file_issues.append({"date": day, "problem": f"字段不符：{list(df.columns)}"})
            continue
        if df.empty:
            file_issues.append({"date": day, "problem": "空文件"})
            continue
        wrong_date = df["date"] != day
        if wrong_date.any():
            # 文件里出现别的日期，说明串包或存错文件：这部分行不能用
            file_issues.append({"date": day, "problem":
                                f"{int(wrong_date.sum())} 行的 date 与文件名不符，"
                                f"例如 {df.loc[wrong_date, 'date'].iloc[0]}"})
        status_raw = df["tradestatus"]
        for col in NUMERIC_COLS:
            s = df[col]
            empty = s.isna() | (s.astype("str").str.strip() == "")
            num = pd.to_numeric(s.where(~empty), errors="coerce")
            bad = num.isna() & ~empty
            if bad.any():
                for code, val in zip(df.loc[bad, "code"], s[bad]):
                    parse_issues.append({"date": day, "code": code, "column": col, "value": val})
            if empty.any():
                cnt = empty.groupby(status_raw).sum()
                for st, c in cnt.items():
                    if c:
                        missing_rows.append({"column": col, "tradestatus": st, "n": int(c)})
            df[col] = num.astype(SMALL_DTYPES.get(col, "float64"))
        parts.append(df[KEEP_COLS])

    if not parts:
        raise SystemExit(f"{day_dir} 下没有可用的日线文件")
    daily = pd.concat(parts, ignore_index=True)
    del parts
    daily["date"] = pd.to_datetime(daily["date"])
    # 1000 万行时，代码存成 category（每行 2 字节）比字符串省几百 MB
    daily["code"] = daily["code"].astype("category")
    daily = daily.sort_values(["code", "date"], kind="stable", ignore_index=True)

    missing_counts = (pd.DataFrame(missing_rows, columns=["column", "tradestatus", "n"])
                      .groupby(["column", "tradestatus"], as_index=False)["n"].sum())
    return RawData(
        trade_days=trade_days,
        stock_basic=stock_basic,
        universe=universe,
        daily=daily,
        file_issues=pd.DataFrame(file_issues, columns=["date", "problem"]),
        parse_issues=pd.DataFrame(parse_issues, columns=["date", "code", "column", "value"]),
        missing_counts=missing_counts,
        calendar_issues=calendar_issues,
    )


# ---------------------------------------------------------------------------
# 2. 辅助计算
# ---------------------------------------------------------------------------
def board_of(code: pd.Series) -> pd.Series:
    """按代码前缀分板块：star 科创板、chinext 创业板、main 主板。"""
    out = pd.Series("main", index=code.index, dtype="str")
    out[code.str.startswith("sh.68")] = "star"
    out[code.str.startswith("sz.30")] = "chinext"
    return out


def price_limit(daily: pd.DataFrame) -> pd.Series:
    """每行当天适用的涨跌幅限制比例（按当天的板块规则和 isST，都是当时可知的信息）。

    - 科创板：20%（ST 也是 20%）
    - 创业板：2020-08-24 起 20%（ST 也是 20%），之前 10%（ST 5%）
    - 主板：10%，ST 5%（主板 ST 改为 10% 发生在 2026 年，在样本区间之后）
    """
    board = board_of(daily["code"])
    st = daily["isST"] == 1
    reform = daily["date"] >= pd.Timestamp(config.CHINEXT_REFORM_DATE)
    lim = np.where(st, config.PRICE_LIMIT["st"], config.PRICE_LIMIT["main"])
    lim = np.where(board == "star", config.PRICE_LIMIT["star"], lim)
    lim = np.where((board == "chinext") & reform, config.PRICE_LIMIT["chinext_new"], lim)
    return pd.Series(lim, index=daily.index)


def round_cent(x: pd.Series) -> pd.Series:
    """四舍五入到分（交易所算涨跌停价的方式）。加 1e-9 防止 2.675 这类浮点误差舍错。"""
    return np.floor(x * 100 + 0.5 + 1e-9) / 100


def to_date(s: pd.Series) -> pd.Series:
    """BaoStock 的日期字符串转成日期；空字符串（如未退市股票的 outDate）变成 NaT。"""
    s = s.astype("str")
    return pd.to_datetime(s.where(s.str.strip() != ""), errors="coerce")


def add_context(raw: RawData) -> pd.DataFrame:
    """在日线上加几列"上下文"，用于给异常分类。只加列，不删行。

    prev_close / prev_status / prev_volume：同一只股票上一条记录的值
    gap_days：与上一条记录之间隔了几个交易日（1 表示连续）
    days_since_ipo：距上市日的交易日数（上市首日为 0）
    days_to_out：距退市日的交易日数（用到 outDate，事后信息，只能解释不能剔除）
    """
    d = raw.daily
    cal = pd.Index(pd.to_datetime(raw.trade_days))
    d["cal_idx"] = cal.get_indexer(d["date"])
    g = d.groupby("code", sort=False, observed=True)
    d["prev_close"] = g["close"].shift(1)
    d["prev_status"] = g["tradestatus"].shift(1)
    d["prev_volume"] = g["volume"].shift(1)
    d["gap_days"] = d["cal_idx"] - g["cal_idx"].shift(1)

    sb = raw.stock_basic.set_index("code")
    ipo = to_date(d["code"].map(sb["ipoDate"]))
    out = to_date(d["code"].map(sb["outDate"]))
    d["ipo_date"] = ipo
    d["out_date"] = out
    # searchsorted 得到日期在交易日历中的位置；上市日、退市日本身不一定在下载区间内
    ipo_idx = pd.Series(cal.searchsorted(ipo.fillna(pd.Timestamp("1900-01-01"))), index=d.index)
    out_idx = pd.Series(cal.searchsorted(out.fillna(pd.Timestamp("2200-01-01"))), index=d.index)
    # 上市日早于下载区间、退市日晚于下载区间时，交易日数算不出来，记为无穷大（远离边界）
    since = (d["cal_idx"] - ipo_idx).astype("float64").where(ipo >= cal[0], np.inf)
    to_out = (out_idx - d["cal_idx"]).astype("float64").where(out <= cal[-1], np.inf)
    d["days_since_ipo"] = since.where(ipo.notna())
    d["days_to_out"] = to_out.where(out.notna())
    return d


def tradable(d: pd.DataFrame) -> pd.Series:
    """当天真正有成交：tradestatus == 1 且 volume > 0（两个条件实测都有例外，取交集）。"""
    return (d["tradestatus"] == 1) & (d["volume"] > 0)


DETAIL_COLS = ["date", "code", "open", "high", "low", "close", "preclose", "volume",
               "amount", "turn", "tradestatus", "pctChg", "isST"]


# ---------------------------------------------------------------------------
# 3. 各项检查（每个函数返回一个或几个 CheckResult）
# ---------------------------------------------------------------------------
def check_files(raw: RawData) -> list[CheckResult]:
    return [
        make_result("C01", "交易日历覆盖", raw.calendar_issues,
                    f"下载区间 {config.DOWNLOAD_START_DATE}~{config.END_DATE} 共 "
                    f"{len(raw.trade_days)} 个交易日，每天应恰好一个日线文件"),
        make_result("C02", "文件格式与日期", raw.file_issues,
                    "字段顺序应等于 config.DAILY_FIELDS；文件内 date 应等于文件名（防串包）"),
        make_result("C03", "数值解析", raw.parse_issues,
                    "非空却无法转成数字的值（空值单独统计，见数据概况）"),
    ]


def check_duplicates(d: pd.DataFrame) -> CheckResult:
    dup = d[d.duplicated(["date", "code"], keep=False)]
    return make_result("C04", "重复记录", dup[DETAIL_COLS],
                       "同一 (date, code) 出现多行")


def check_codes(d: pd.DataFrame, sb: pd.DataFrame) -> list[CheckResult]:
    codes = pd.Series(np.asarray(d["code"].unique()), dtype="str")
    not_a = codes[~codes.str.startswith(config.A_SHARE_PREFIXES)]
    rows_not_a = d[d["code"].isin(not_a)].groupby("code", observed=True).size().rename("rows").reset_index()

    cdr = d[d["code"].str.startswith(CDR_PREFIX)].groupby("code", observed=True).agg(
        rows=("date", "size"), first=("date", "min"), last=("date", "max")).reset_index()

    no_basic = codes[~codes.isin(sb["code"])]
    rows_no_basic = (d[d["code"].isin(no_basic)].groupby("code", observed=True).size()
                     .rename("rows").reset_index())

    sb_type = sb.set_index("code")["type"]
    wrong_type = codes[codes.isin(sb_type.index)]
    wrong_type = wrong_type[sb_type.reindex(wrong_type).to_numpy() != "1"]
    wrong_type_df = pd.DataFrame({"code": wrong_type,
                                  "type": sb_type.reindex(wrong_type).to_numpy()})
    return [
        make_result("C05", "非 A 股代码", rows_not_a,
                    f"代码前缀不在 {config.A_SHARE_PREFIXES} 内（北交所、B 股、指数等）", "WARN"),
        make_result("C06", "科创板 CDR", cdr,
                    f"{CDR_PREFIX} 开头是存托凭证不是普通股，被 'sh.68' 前缀收进来了；"
                    "clean.py 需决定是否剔除", "WARN"),
        make_result("C07", "证券类型", pd.concat([rows_no_basic.assign(problem="stock_basic 中没有"),
                                                 wrong_type_df.assign(problem="type 不是 1（股票）")],
                                                ignore_index=True),
                    "日线里的代码应都能在 stock_basic 找到，且 type == 1", "WARN"),
    ]


def check_categories(d: pd.DataFrame) -> CheckResult:
    bad = d[~d["tradestatus"].isin([0, 1]) | ~d["isST"].isin([0, 1]) | (d["adjustflag"] != 3)]
    return make_result("C08", "取值范围", bad[DETAIL_COLS + ["adjustflag"]],
                       "tradestatus、isST 只能是 0/1；adjustflag 应全为 3（不复权）")


def check_trading_missing(d: pd.DataFrame) -> CheckResult:
    trading = tradable(d)
    cols = ["open", "high", "low", "close", "preclose", "amount", "turn", "pctChg"]
    bad = d.loc[trading & d[cols].isna().any(axis=1), DETAIL_COLS]
    return make_result("C09", "有成交日的关键字段缺失", bad,
                       "有成交的行，价格、成交额、换手率、涨跌幅都不应为空", "WARN")


def check_price_logic(d: pd.DataFrame) -> CheckResult:
    trading = tradable(d)
    p = d[["open", "high", "low", "close", "preclose"]]
    problems = pd.Series("", index=d.index, dtype="str")
    rules = {
        "价格<=0": (p <= 0).any(axis=1),
        "high<low": d["high"] < d["low"],
        "high<max(open,close)": d["high"] < d[["open", "close"]].max(axis=1),
        "low>min(open,close)": d["low"] > d[["open", "close"]].min(axis=1),
        "amount<=0": d["amount"] <= 0,
    }
    for name, mask in rules.items():
        problems = problems.mask(trading & mask, problems + name + ";")
    bad = d[problems != ""].assign(problem=problems[problems != ""])
    return make_result("C10", "价格自洽", bad[DETAIL_COLS + ["problem"]],
                       "有成交的行：价格为正，low <= open/close <= high，成交额为正")


def check_status_volume(d: pd.DataFrame) -> list[CheckResult]:
    susp_with_vol = d[(d["tradestatus"] == 0) & (d["volume"] > 0)]
    trade_no_vol = d[(d["tradestatus"] == 1) & ~(d["volume"] > 0)]
    susp = d[d["tradestatus"] == 0]
    susp_price_change = susp[(susp["close"] - susp["preclose"]).abs() > 1e-9]
    return [
        make_result("C11", "停牌却有成交量", susp_with_vol[DETAIL_COLS],
                    "tradestatus=0 但 volume>0。可交易性应以 tradestatus==1 且 volume>0 判断",
                    "WARN"),
        make_result("C12", "正常交易却无成交量", trade_no_vol[DETAIL_COLS],
                    "tradestatus=1 但 volume=0 或为空，当天实际买不进卖不出", "WARN"),
        make_result("C13", "停牌日价格变动", susp_price_change[DETAIL_COLS],
                    "停牌行 close 应等于 preclose，否则停牌日会产生虚假收益", "WARN"),
    ]


def check_vwap_turn(d: pd.DataFrame) -> list[CheckResult]:
    # 整列运算后只取出问题行，不复制整张表（1000 万行时整表复制要多占 1~2 GB）
    trading = tradable(d)
    vwap = d["amount"] / d["volume"]
    out = trading & ((vwap < d["low"] * (1 - VWAP_TOL)) | (vwap > d["high"] * (1 + VWAP_TOL)))
    bad_vwap = d.loc[out, DETAIL_COLS].copy()
    bad_vwap["vwap"] = vwap[out]
    bad_turn = d.loc[trading & ((d["turn"] <= 0) | (d["turn"] > 100)), DETAIL_COLS]
    return [
        make_result("C14", "成交均价越界", bad_vwap[DETAIL_COLS + ["vwap"]],
                    f"amount/volume 应落在 [low, high] 内（容差 {VWAP_TOL:.0%}）；"
                    "越界通常是 volume/amount 单位或数值错误", "WARN"),
        make_result("C15", "换手率异常", bad_turn[DETAIL_COLS],
                    "有成交的行换手率应在 (0, 100]（单位 %）；>100 多见于上市首日", "WARN"),
    ]


def check_return_consistency(d: pd.DataFrame) -> CheckResult:
    ok = tradable(d) & (d["preclose"] > 0)
    ret = (d["close"] / d["preclose"] - 1) * 100
    mask = ok & ((ret - d["pctChg"]).abs() > PCTCHG_TOL)
    bad = d.loc[mask, DETAIL_COLS].copy()
    bad["calc_pct"] = ret[mask]
    return make_result("C16", "涨跌幅自洽", bad[DETAIL_COLS + ["calc_pct"]],
                       f"(close/preclose-1)*100 与 pctChg 相差超过 {PCTCHG_TOL} 个百分点",
                       "WARN")


def check_preclose_continuity(d: pd.DataFrame) -> list[CheckResult]:
    """preclose 应等于上一条记录的 close；不相等说明是除权除息日（正常）或数据断档（异常）。

    除权除息日 preclose 是交易所公布的除权参考价，一定低于上一日收盘（分红、送转、配股都如此）。
    preclose 高于上一日收盘的情况很少见（缩股等），需要逐个看。
    """
    has_prev = d["prev_close"].notna() & (d["prev_close"] > 0)
    ratio = d["preclose"] / d["prev_close"]
    diff = has_prev & ((ratio - 1).abs() > PRECLOSE_TOL)
    # 注意：不要用 .assign(ratio=整列) —— 在空表上 pandas 会按整列的索引把行补回来
    ex_rights = d[diff & (ratio < 1)].copy()
    ex_rights["ratio"] = ratio[ex_rights.index]
    up = d[diff & (ratio > 1)].copy()
    up["ratio"] = ratio[up.index]
    gap_note = "（其中与上一条记录不连续的有 {} 行）"
    info = make_result("C17", "除权除息日", ex_rights[DETAIL_COLS + ["prev_close", "ratio"]],
                       "preclose < 上一日 close，视为除权除息，close/preclose 已自动包含分红送转"
                       + gap_note.format(int((ex_rights["gap_days"] > 1).sum())), "INFO")
    warn = make_result("C18", "preclose 高于上一日收盘", up[DETAIL_COLS + ["prev_close", "ratio"]],
                       "除权除息不会让 preclose 变高；可能是缩股或数据错误，需逐个核对"
                       + gap_note.format(int((up["gap_days"] > 1).sum())), "WARN")
    return [info, warn]


def check_price_limits(d: pd.DataFrame) -> CheckResult:
    """最高价/最低价是否突破当天的涨跌停价，并给突破的行分类。

    分类（按优先级）：
      上市初期   上市后前 5 个交易日（注册制新股不设涨跌幅；老规则首日 44%）
      退市整理期 距 outDate 不到 40 个交易日 —— 用到事后信息，只能解释，不能拿来剔除。
                 整理期首日不设涨跌幅，而且前面通常停牌过，所以必须排在"复牌首日"之前判断，
                 否则会被误归为复牌首日
      复牌首日   上一条记录停牌或无成交，或中间缺了交易日（暂停上市后恢复上市首日不设限）
      未解释     以上都不是，需要逐个核对
    """
    need = DETAIL_COLS + ["prev_status", "prev_volume", "gap_days", "days_since_ipo",
                          "days_to_out"]
    t = d.loc[tradable(d) & (d["preclose"] > 0), need]
    lim = price_limit(t)
    up = round_cent(t["preclose"] * (1 + lim))
    dn = round_cent(t["preclose"] * (1 - lim))
    tol = config.LIMIT_PRICE_TOL
    breach = (t["high"] > up + tol) | (t["low"] < dn - tol)
    b = t[breach].copy()
    b["limit"], b["limit_up"], b["limit_down"] = lim[breach], up[breach], dn[breach]

    resume = ((b["prev_status"] == 0) | ~(b["prev_volume"] > 0) | (b["gap_days"] > 1))
    cat = np.select(
        [b["days_since_ipo"] < NEW_LISTING_DAYS, b["days_to_out"] <= DELIST_WINDOW, resume],
        ["上市初期", "退市整理期", "复牌首日"], default="未解释")
    b["category"] = cat
    counts = b["category"].value_counts()
    n_unexplained = int(counts.get("未解释", 0))
    note = ("最高/最低价突破当日涨跌停价（容差 0.01 元）。分类："
            + "，".join(f"{k} {v}" for k, v in counts.items())
            + "。问题数只计'未解释'。复牌首日收益巨大，回测不应在复牌日买入")
    cols = DETAIL_COLS + ["limit", "limit_up", "limit_down", "days_since_ipo", "days_to_out",
                          "category"]
    return make_result("C19", "涨跌停越界", b[cols], note, "WARN", n=n_unexplained)


def check_gaps(d: pd.DataFrame) -> CheckResult:
    """股票在首次和最后一次出现之间，是否有交易日整行缺失（不是停牌行，是根本没有这一行）。"""
    g = d.groupby("code", observed=True).agg(first=("date", "min"), last=("date", "max"),
                              first_idx=("cal_idx", "min"), last_idx=("cal_idx", "max"),
                              rows=("date", "size"))
    g["missing_days"] = g["last_idx"] - g["first_idx"] + 1 - g["rows"]
    gaps = d[d["gap_days"] > 1]
    longest = gaps.groupby("code", observed=True)["gap_days"].max().rename("longest_gap")
    bad = g[g["missing_days"] > 0].join(longest).reset_index()
    return make_result("C20", "中间缺行", bad[["code", "first", "last", "rows", "missing_days",
                                            "longest_gap"]],
                       "存续期内某些交易日整行缺失。若是长期停牌，缺行期间的收益要当作 0 "
                       "并且不能在缺行期调仓", "WARN")


def check_listing_dates(d: pd.DataFrame) -> list[CheckResult]:
    before_ipo = d[d["ipo_date"].notna() & (d["date"] < d["ipo_date"])]
    after_out = d[d["out_date"].notna() & (d["date"] > d["out_date"])]
    # outDate 当天是否还有行情取决于 BaoStock 的口径（摘牌日还是最后交易日），只统计不判错
    on_out = int((d["date"] == d["out_date"]).sum())
    cols = DETAIL_COLS + ["ipo_date", "out_date"]
    return [
        make_result("C21", "上市日前有行情", before_ipo[cols],
                    "date < ipoDate。若存在，用 ipoDate 算'上市满 365 天'会出错"),
        make_result("C22", "退市日后有行情", after_out[cols],
                    f"date > outDate。若存在，说明 outDate 或日线有误"
                    f"（另有 {on_out} 行恰好在 outDate 当天，属口径问题，不计入）"),
    ]


def check_universe(raw: RawData, d: pd.DataFrame) -> list[CheckResult]:
    """幸存者偏差相关：月末名单与当天日线是否一致，退市股是否都在。"""
    uni = raw.universe.copy()
    uni["date"] = pd.to_datetime(uni["date"])
    month_ends = sorted(uni["date"].unique())
    daily_me = d.loc[d["date"].isin(month_ends), ["date", "code"]]
    m = uni[["date", "code"]].merge(daily_me, on=["date", "code"], how="outer", indicator=True)
    mismatch = m[m["_merge"] != "both"].copy()
    mismatch["problem"] = mismatch["_merge"].map(
        {"left_only": "在市名单有，日线没有", "right_only": "日线有，在市名单没有"}).astype("str")
    mismatch = mismatch.drop(columns="_merge")
    # 日线里只出现过北交所等非 A 股代码不算不一致（名单已按前缀过滤）
    mismatch = mismatch[mismatch["code"].str.startswith(config.A_SHARE_PREFIXES)]

    # 样本内退市的股票：最后一次出现早于最后一个交易日
    last_day = pd.Timestamp(raw.trade_days[-1])
    life = d.groupby("code", observed=True)["date"].agg(["min", "max"])
    life = life[life.index.str.startswith(config.A_SHARE_PREFIXES)]
    exited = life[life["max"] < last_day]
    in_uni = exited.index.isin(uni["code"])
    # 存续期覆盖了至少一个月末，却从没进过名单 → 名单漏了它，属于幸存者偏差
    me = pd.DatetimeIndex(month_ends)
    covers_me = np.array([((me >= a) & (me <= b)).any() for a, b in
                          zip(exited["min"], exited["max"])], dtype=bool)
    lost = exited[covers_me & ~in_uni].reset_index()
    # 没进过名单、但存续期也没跨过任何月末的（多半在名单起点 START_DATE 之前就退市了），不算漏
    n_before = int((~in_uni & ~covers_me & (exited["max"] < me[0])).sum())
    n_short = int((~in_uni & ~covers_me & (exited["max"] >= me[0])).sum())

    # 基本信息说在样本内退市，但日线一直到最后一天还在。
    # stock_basic 是下载当天（2026 年）的快照，outDate 在样本结束之后的股票交易到最后一天很正常
    sb = raw.stock_basic
    out = to_date(sb["outDate"])
    in_life = sb["code"].isin(life.index)
    sb_out = sb[in_life & out.notna() & (out <= last_day)]
    n_out_after = int((in_life & (out > last_day)).sum())
    still = life.loc[sb_out["code"]]
    still = still[still["max"] >= last_day].reset_index()

    return [
        make_result("C23", "月末名单与日线一致", mismatch,
                    f"{len(month_ends)} 个月末，名单（query_all_stock）与当天日线的 A 股代码应完全相同"),
        make_result("C24", "退市股保留", lost,
                    f"样本内停止交易的股票 {len(exited)} 只，其中 {int(in_uni.sum())} 只在月末名单里出现过；"
                    f"没出现过的 {n_before} 只在第一个月末 {me[0]:%Y-%m-%d} 之前就停止交易，"
                    f"{n_short} 只存续期没跨过任何月末。"
                    "列出的是存续期跨过月末却从没进名单的（幸存者偏差风险）"),
        make_result("C25", "退市日与日线矛盾", still,
                    "stock_basic 的 outDate 在样本内，但日线一直到样本最后一天还有记录"
                    f"（outDate 在样本结束之后的 {n_out_after} 只不算）", "WARN"),
    ]


def check_anchor(d: pd.DataFrame) -> CheckResult:
    s = d[(d["code"] == ANCHOR_CODE) & (d["date"].dt.year == ANCHOR_YEAR)]
    if s.empty:
        return CheckResult("C26", "复现锚点", "INFO", 0,
                           f"数据里没有 {ANCHOR_CODE} {ANCHOR_YEAR} 年的行情，跳过")
    r = float((s["close"] / s["preclose"]).prod() - 1)
    ok = abs(r - ANCHOR_RETURN) < 1e-6
    detail = pd.DataFrame([{"code": ANCHOR_CODE, "year": ANCHOR_YEAR, "rows": len(s),
                            "calc_return": round(r, 6), "expected": ANCHOR_RETURN}])
    return CheckResult("C26", "复现锚点", "PASS" if ok else "FAIL", 0 if ok else 1,
                       f"{ANCHOR_CODE} {ANCHOR_YEAR} 年 close/preclose 连乘 - 1 = {r:.6f}，"
                       f"应为 {ANCHOR_RETURN}（与后复权价格核对过）", detail)


def check_st_name(raw: RawData, d: pd.DataFrame) -> CheckResult:
    """月末当天：日线的 isST 与名单里的证券简称是否一致（简称带 ST 应当 isST == 1）。

    股票池要按 isST 剔除 ST 股，这个字段必须可靠。名单的 code_name 是 query_all_stock(当天)
    返回的简称；但实测它是下载时的当前简称（同一只股票在所有月末简称都一样，例如 sz.000004
    在 2017 年就叫"国华退"），拿它比对历史 isST 会产生大量假的不一致。
    所以先看简称是否随时间变化过：多个月末、却没有任何一只股票改过名，就判定为快照，
    只列出不一致行供参考，结论为 INFO、问题数为 0。
    """
    uni = raw.universe
    if "code_name" not in uni.columns or (uni["code_name"].fillna("").astype("str") == "").all():
        return CheckResult("C27", "ST 标记一致", "INFO", 0, "月末名单没有证券简称，跳过")
    u = uni[["date", "code", "code_name"]].copy()
    u["date"] = pd.to_datetime(u["date"])
    u["code"] = u["code"].astype("str")
    me = d.loc[d["date"].isin(u["date"].unique()), DETAIL_COLS].copy()
    me["code"] = me["code"].astype("str")
    m = me.merge(u, on=["date", "code"], how="inner")
    name_st = m["code_name"].fillna("").astype("str").str.upper().str.contains("ST")
    bad = m[name_st != (m["isST"] == 1)].copy()
    bad["problem"] = np.where(name_st[bad.index], "简称带 ST 但 isST=0", "isST=1 但简称不带 ST")
    bad = bad[["date", "code", "code_name", "isST", "problem"]]
    note = (f"{m['date'].nunique()} 个月末、{len(m):,} 行，比对 isST 与名单简称"
            "（简称含 ST、*ST、SST 视为 ST）")

    # 名单简称是否随时间变化：出现在 2 个以上月末的股票里，有没有任何一只改过名
    multi = u.groupby("code")["date"].nunique() >= 2
    n_names = u.groupby("code")["code_name"].nunique()
    if multi.sum() >= 10 and (n_names[multi] <= 1).all():
        return CheckResult(
            "C27", "ST 标记一致", "INFO", 0,
            note + f"。但名单里 {int(multi.sum()):,} 只跨月末的股票没有一只改过简称，说明简称是下载时的"
            f"快照、不是当时的简称，无法用来核对 isST；不一致的 {len(bad):,} 行仅供参考，不计问题",
            bad)
    return make_result("C27", "ST 标记一致", bad, note, "WARN")


def check_valuation(d: pd.DataFrame) -> list[CheckResult]:
    """估值字段：有成交行的缺失率（按年），以及疑似占位的 0 值。"""
    t = d.loc[tradable(d), ["date"] + VALUATION_COLS]
    y = t["date"].dt.year
    cover = t[VALUATION_COLS].isna().groupby(y).mean().mul(100).round(2)
    cover.columns = [f"{c}缺失%" for c in VALUATION_COLS]
    cover.insert(0, "有成交行", t.groupby(y).size())
    cover = cover.rename_axis("年份").reset_index()
    total_missing = t[VALUATION_COLS].isna().mean().mul(100)
    info = CheckResult("C28", "估值字段覆盖", "INFO", 0,
                       "有成交行的估值字段缺失率（整体）："
                       + "，".join(f"{c} {v:.2f}%" for c, v in total_missing.items())
                       + "。明细为按年统计", cover)

    zero = (t[VALUATION_COLS] == 0).any(axis=1)
    bad = d.loc[zero[zero].index, DETAIL_COLS + VALUATION_COLS]
    neg_pe = float((t["peTTM"] < 0).mean() * 100)
    neg_pb = int((t["pbMRQ"] < 0).sum())
    warn = make_result("C29", "估值字段为 0", bad,
                       "有成交行里估值恰好为 0，多半是缺失被写成了 0，算 EP、BP 前要当作缺失。"
                       f"（参考：peTTM 为负即亏损的占 {neg_pe:.1f}%，pbMRQ 为负即净资产为负的 "
                       f"{neg_pb} 行，都是正常现象）", "WARN")
    return [info, warn]


def check_one_price_limit(raw: RawData, d: pd.DataFrame) -> CheckResult:
    """一字涨停 / 一字跌停：open == high == low == close 且等于涨（跌）停价。

    一字涨停买不进，一字跌停卖不出。config.EXCLUDE_LIMIT_UP_UNBUYABLE 会在调仓日剔除一字涨停，
    这里统计它在月末调仓日影响多少行；一字跌停在回测里意味着持仓当天卖不掉。
    """
    need = DETAIL_COLS
    t = d.loc[tradable(d) & (d["preclose"] > 0), need]
    flat = (t["open"] == t["high"]) & (t["high"] == t["low"]) & (t["low"] == t["close"])
    t = t[flat].copy()
    lim = price_limit(t)
    tol = config.LIMIT_PRICE_TOL
    up = (t["close"] - round_cent(t["preclose"] * (1 + lim))).abs() <= tol
    dn = (t["close"] - round_cent(t["preclose"] * (1 - lim))).abs() <= tol
    t = t[up | dn].copy()
    t["type"] = np.where(up[t.index], "一字涨停", "一字跌停")
    month_ends = pd.to_datetime(pd.Series(raw.universe["date"].unique()))
    t["month_end"] = t["date"].isin(month_ends)
    n_me_up = int(((t["type"] == "一字涨停") & t["month_end"]).sum())
    n_me_dn = int(((t["type"] == "一字跌停") & t["month_end"]).sum())
    note = (f"全样本一字涨停 {int((t['type'] == '一字涨停').sum()):,} 行、一字跌停 "
            f"{int((t['type'] == '一字跌停').sum()):,} 行；其中月末调仓日一字涨停 {n_me_up} 行"
            f"（会被股票池剔除）、一字跌停 {n_me_dn} 行（持仓卖不出）。问题数为调仓日的两者之和")
    return CheckResult("C30", "一字涨跌停", "INFO", n_me_up + n_me_dn, note, t)


# ---------------------------------------------------------------------------
# 4. 数据概况和报告
# ---------------------------------------------------------------------------
def overview(d: pd.DataFrame) -> pd.DataFrame:
    """按年统计：行数、股票数、有成交行数、停牌行数、ST 行数。"""
    trading = tradable(d)
    y = d["date"].dt.year
    return pd.DataFrame({
        "行数": d.groupby(y).size(),
        "股票数": d.groupby(y)["code"].nunique(),
        "有成交行": trading.groupby(y).sum(),
        "停牌行": (d["tradestatus"] == 0).groupby(y).sum(),
        "ST行": (d["isST"] == 1).groupby(y).sum(),
    }).rename_axis("年份")


def md_table(df: pd.DataFrame) -> str:
    """不依赖 tabulate 的简单 Markdown 表格。"""
    if df.empty:
        return "（无）\n"
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):
        cells = []
        for v in row:
            if isinstance(v, pd.Timestamp):
                v = v.strftime("%Y-%m-%d")
            elif isinstance(v, float):
                v = f"{v:.6g}"
            cells.append(str(v).replace("|", "\\|"))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def write_outputs(results: list[CheckResult], raw: RawData, d: pd.DataFrame,
                  out_dir: Path, issue_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    issue_dir.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame([{"编号": r.check_id, "检查项": r.name, "结论": r.status,
                             "问题数": r.n_issues, "明细行数": len(r.detail), "说明": r.note}
                            for r in results])
    summary.to_csv(out_dir / "summary.csv", index=False, encoding="utf-8-sig")
    for r in results:
        if not r.detail.empty:
            r.detail.to_csv(issue_dir / f"{r.check_id}.csv", index=False, encoding="utf-8-sig")

    n_codes = d["code"].nunique()
    lines = [
        "# 原始数据质量报告\n",
        "由 `python src/quality.py` 生成，请勿手改。明细见 `data/quality/issues/<编号>.csv`。\n",
        "## 数据概况\n",
        f"- 日线：{len(raw.trade_days)} 个交易日（{raw.trade_days[0]} ~ {raw.trade_days[-1]}），"
        f"{len(d):,} 行，{n_codes:,} 只证券",
        f"- 月末在市名单：{raw.universe['date'].nunique()} 个月，"
        f"{raw.universe['code'].nunique():,} 只 A 股",
        f"- 证券基本信息：{len(raw.stock_basic):,} 条\n",
        md_table(overview(d).reset_index()),
        "### 空值个数（按 tradestatus 拆分）\n",
        md_table(raw.missing_counts),
        "## 检查结论\n",
        md_table(summary[["编号", "检查项", "结论", "问题数", "说明"]]),
        "## clean.py 处理建议\n",
        "只列出非 PASS 的项。建议需逐项确认后再写进 clean.py。\n",
        md_table(pd.DataFrame([{"编号": r.check_id, "检查项": r.name, "结论": r.status,
                                "处理建议": HANDLING.get(r.check_id, "")}
                               for r in results if r.status != "PASS"])),
        "## 问题样例\n",
    ]
    for r in results:
        if r.detail.empty:
            continue
        lines.append(f"### {r.check_id} {r.name}（{r.status}，明细 {len(r.detail):,} 行）\n")
        lines.append(md_table(r.detail.head(EXAMPLES_IN_REPORT)))
    (out_dir / "quality_report.md").write_text("\n".join(lines), encoding="utf-8")


def check_stale_amount(d: pd.DataFrame) -> CheckResult:
    """成交额与同一只股票上一条记录完全相同、成交量却不同：源数据把前一日的 amount 带了过来。

    2026-12 用 scripts/recheck_days.py 核实过：C14 的 61 行全部如此，按日接口和逐只接口
    返回的值一样（是 BaoStock 源数据本身的问题，不是下载出错）；volume 和 turn 正常
    （volume/turn 与次日一致）。这里另外还能抓到成交均价碰巧没越界的同类行。
    """
    prev_amount = d.groupby("code", sort=False, observed=True)["amount"].shift(1)
    mask = (tradable(d) & (d["amount"] > 0) & (d["amount"] == prev_amount)
            & (d["volume"] != d["prev_volume"]))
    bad = d.loc[mask, DETAIL_COLS].copy()
    bad["prev_amount"] = prev_amount[mask]
    by_day = bad["date"].dt.strftime("%Y-%m-%d").value_counts()
    days = "，".join(f"{k} {v} 行" for k, v in by_day.head(5).items())
    return make_result("C31", "成交额沿用前一日", bad,
                       "有成交、amount 与上一条记录完全相同但 volume 不同，"
                       f"说明 amount 是前一日的值。集中在：{days or '无'}", "WARN")


def run_checks(raw: RawData) -> tuple[list[CheckResult], pd.DataFrame]:
    d = add_context(raw)
    results: list[CheckResult] = []
    results += check_files(raw)
    results.append(check_duplicates(d))
    results += check_codes(d, raw.stock_basic)
    results.append(check_categories(d))
    results.append(check_trading_missing(d))
    results.append(check_price_logic(d))
    results += check_status_volume(d)
    results += check_vwap_turn(d)
    results.append(check_return_consistency(d))
    results += check_preclose_continuity(d)
    results.append(check_price_limits(d))
    results.append(check_gaps(d))
    results += check_listing_dates(d)
    results += check_universe(raw, d)
    results.append(check_anchor(d))
    results.append(check_st_name(raw, d))
    results += check_valuation(d)
    results.append(check_one_price_limit(raw, d))
    results.append(check_stale_amount(d))
    return results, d


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="原始数据质量检查")
    parser.add_argument("--raw-dir", type=Path, default=config.RAW_DIR)
    parser.add_argument("--out-dir", type=Path, default=config.RESULTS_DIR / "quality")
    parser.add_argument("--issue-dir", type=Path, default=config.DATA_DIR / "quality" / "issues")
    args = parser.parse_args(argv)

    print(f"读取 {args.raw_dir} ...")
    raw = load_raw(args.raw_dir)
    print(f"共 {len(raw.daily):,} 行，开始检查 ...")
    results, d = run_checks(raw)
    write_outputs(results, raw, d, args.out_dir, args.issue_dir)

    for r in results:
        print(f"[{r.status:4}] {r.check_id} {r.name}：{r.n_issues}")
    print(f"\n报告：{args.out_dir / 'quality_report.md'}")
    print(f"明细：{args.issue_dir}")
    return 1 if any(r.status == "FAIL" for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
