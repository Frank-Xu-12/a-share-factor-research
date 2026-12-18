"""用手工构造的小数据集测试 clean.py：每只股票埋一种情况，逐项核对标记、修改日志和下月收益。

运行（在仓库根目录）：
    python tests/test_clean.py
不需要网络和真实数据；数据写在临时目录里，跑完自动删除。
期望值都在测试里用手算写出，不调用 clean.py 的函数来算，避免"用被测代码验证被测代码"。
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import clean  # noqa: E402
import quality  # noqa: E402

COLS = quality.DAILY_COLS
DAYS = ["2024-01-29", "2024-01-30", "2024-01-31",
        "2024-02-01", "2024-02-02", "2024-02-28", "2024-02-29",
        "2024-03-01", "2024-03-04", "2024-03-28", "2024-03-29", "2024-04-01"]
MONTH_ENDS = ["2024-01-31", "2024-02-29", "2024-03-29"]


def row(date, code, close, preclose, volume=1000.0, amount=None, tradestatus=1, isST=0,
        open_=None, high=None, low=None, turn=1.0, pb=2.0):
    open_ = preclose if open_ is None else open_
    high = max(open_, close) if high is None else high
    low = min(open_, close) if low is None else low
    if amount is None:
        amount = volume * (open_ + close) / 2
    vals = dict(date=date, code=code, open=open_, high=high, low=low, close=close,
                preclose=preclose, volume=volume, amount=amount, adjustflag=3, turn=turn,
                tradestatus=tradestatus, pctChg=(close / preclose - 1) * 100, peTTM=10.0,
                pbMRQ=pb, psTTM=1.0, pcfNcfTTM=5.0, isST=isST)
    return {k: (v if isinstance(v, str) else f"{float(v):.6f}") for k, v in vals.items()}


def susp(date, code, price, volume=0.0):
    return row(date, code, price, price, volume=volume, amount=0.0, tradestatus=0, turn=0.0)


def path(code, closes, **special):
    """按收盘价序列造一只股票的全部行；special[日期] = 该行的额外参数或现成的行。"""
    rows, prev = [], closes[0]
    for d, c in zip(DAYS, closes):
        sp = dict(special.get(d, {}))
        if "code" not in sp:   # 参数字典；现成的行（如 susp() 造的）里有 code
            pc = sp.pop("preclose", prev)
            rows.append(row(d, code, c, pc, **sp))
        else:
            rows.append(sp)
        prev = c
    return rows


def build(raw: Path) -> None:
    rows = []
    # A sh.600010（不用 sh.600000，否则会触发复现锚点核对）：正常股票；02-02 除息 0.5 元（preclose = 10.4 - 0.5 = 9.9）
    a = [10.0, 10.0, 10.0, 10.2, 10.0, 10.5, 11.0, 11.2, 11.0, 11.5, 12.0, 12.1]
    rows += path("sh.600010", a, **{"2024-02-02": {"preclose": 9.9}})
    # B sz.000001：02-01（1 月末的买入日）停牌 → 买不进
    rows += path("sz.000001", [5.0] * 12, **{"2024-02-01": susp("2024-02-01", "sz.000001", 5.0)})
    # C sz.000002：03-01（1 月末持仓的卖出日）一字跌停，03-04 才卖出 → 顺延 1 天
    c = [8.0] * 7 + [7.2, 7.3, 7.3, 7.3, 7.3]
    rows += path("sz.000002", c, **{"2024-03-01": {"open_": 7.2, "high": 7.2, "low": 7.2}})
    # D sz.000003：*ST，01-31 进入退市整理期：isST 由 1 变 0，当天跌 50%（突破 10% 跌停）。
    # 02-28 是最后一个交易日（outDate），1 月末若持有则持有期内退市
    rows += path("sz.000003", [3.0, 3.0, 1.5, 1.4, 1.3, 1.2],
                 **{d: {"isST": 1} for d in DAYS[:2]})
    # L sz.000007：收盘价 0.9 元，低于 1 元
    rows += path("sz.000007", [0.9] * 12)
    # M sh.600002：01-30 正常摘帽（isST 由 1 变 0），当天只涨 3%，不能被误判为整理期
    rows += path("sh.600002", [5.0, 5.15] + [5.15] * 10, **{"2024-01-29": {"isST": 1}})
    # E sh.600001：1 月末 ST
    rows += path("sh.600001", [4.0] * 12, **{d: {"isST": 1} for d in DAYS[:3]})
    # F sh.688001：2023-06-01 上市，1 月末不满 365 天，3 月末也不满（2024-05-31 才满）
    rows += path("sh.688001", [30.0] * 12)
    # G sh.689009：CDR
    rows += path("sh.689009", [50.0] * 12)
    # H sz.300001：1 月末一字涨停（创业板 20%：10 × 1.2 = 12）
    h = [10.0, 10.0, 12.0] + [12.0] * 9
    rows += path("sz.300001", h, **{"2024-01-31": {"open_": 12.0, "high": 12.0, "low": 12.0}})
    # I sz.000004：02-02 成交额沿用 02-01（C31），02-01 的 pbMRQ = 0（C29）
    rows += path("sz.000004", [6.0] * 12, **{
        "2024-02-01": {"volume": 2000.0, "amount": 12000.0, "pb": 0.0},
        "2024-02-02": {"volume": 1500.0, "amount": 12000.0}})
    # J sz.000005：02-28 tradestatus = 0 但确实有成交、价格变了 → 按有成交处理，收益保留
    rows += path("sz.000005", [9.0] * 5 + [9.9] * 7,
                 **{"2024-02-28": {"tradestatus": 0, "volume": 800.0}})
    # K sz.000006：03-01 起停牌到样本结束 → 1 月末持仓卖不出，按最后收盘估值（censored）
    k = [7.0] * 7 + [7.0] * 5
    rows += path("sz.000006", k, **{d: susp(d, "sz.000006", 7.0) for d in DAYS[7:]})

    daily = pd.DataFrame(rows, columns=COLS)
    day_dir = raw / "daily_by_date"
    day_dir.mkdir(parents=True)
    for d, g in daily.groupby("date"):
        g.to_parquet(day_dir / f"{d}.parquet", index=False)

    cal = pd.date_range("2024-01-01", "2024-04-30").strftime("%Y-%m-%d")
    pd.DataFrame({"calendar_date": cal, "is_trading_day": ["1" if c in DAYS else "0" for c in cal]}
                 ).to_parquet(raw / "trade_dates.parquet", index=False)
    codes = sorted(daily["code"].unique())
    ipo = {c: "2000-01-01" for c in codes} | {"sh.688001": "2023-06-01"}
    out = {c: "" for c in codes} | {"sz.000003": "2024-02-28"}
    pd.DataFrame({"code": codes, "code_name": codes, "ipoDate": [ipo[c] for c in codes],
                  "outDate": [out[c] for c in codes], "type": "1", "status": "1"}
                 ).to_parquet(raw / "stock_basic.parquet", index=False)
    uni = daily[daily["date"].isin(MONTH_ENDS)][["date", "code"]].assign(tradeStatus="1",
                                                                         code_name="")
    uni.to_parquet(raw / "universe.parquet", index=False)

    # 季报股本（download_shares.py 的格式，全是字符串）：A 有三期
    prof = raw / "profit"
    prof.mkdir()
    pd.DataFrame({"code": "sh.600010",
                  "pubDate": ["2024-01-15", "2024-02-29", "2024-03-30"],
                  "statDate": ["2023-09-30", "2023-12-31", "2024-03-31"],
                  "totalShare": ["1000", "2000", "3000"], "liqaShare": ["1000", "2000", "3000"]}
                 ).to_parquet(prof / "sh.600010.parquet", index=False)


def main() -> None:
    old_start = quality.config.DOWNLOAD_START_DATE
    quality.config.DOWNLOAD_START_DATE = "2024-01-01"   # 构造数据只有 2024 年
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            build(tmp / "raw")
            code = clean.main(["--raw-dir", str(tmp / "raw"), "--out-dir", str(tmp / "clean"),
                               "--report-dir", str(tmp / "rep")])
            assert code == 0, "自检应全部通过"
            d = pd.read_parquet(tmp / "clean" / "daily.parquet")
            p = pd.read_parquet(tmp / "clean" / "pool.parquet")
            f = pd.read_parquet(tmp / "clean" / "fwd_returns.parquet")
            log = pd.read_csv(tmp / "clean" / "clean_log.csv")
            check_daily(d, log)
            check_pool(p)
            check_fwd(f)
            assert (tmp / "rep" / "clean_report.md").exists()
    finally:
        quality.config.DOWNLOAD_START_DATE = old_start
    print("\n全部断言通过")


def get(df, date, code, col):
    s = df.loc[(df["date"] == pd.Timestamp(date)) & (df["code"] == code), col]
    assert len(s) == 1, (date, code, col, len(s))
    return s.iloc[0]


def check_daily(d, log):
    n_raw = 13 * 12 - 6   # D 只有 6 行
    assert len(d) == n_raw, len(d)
    # 除息日收益 = close / preclose - 1，不是 close / 上一日 close - 1
    assert abs(get(d, "2024-02-02", "sh.600010", "ret") - (10.0 / 9.9 - 1)) < 1e-12
    # 复权价连乘：A 的 adj_close 在 02-29 = 10 × (10.2/10)(10/9.9)(10.5/10)(11/10.5)
    exp = 10 * (10.2 / 10) * (10.0 / 9.9) * (10.5 / 10) * (11 / 10.5)
    assert abs(get(d, "2024-02-29", "sh.600010", "adj_close") - exp) < 1e-9
    # 停牌日不可交易、收益 0；J 的 tradestatus=0 但有成交 → 可交易，收益 = 9.9/9 - 1
    assert not get(d, "2024-02-01", "sz.000001", "tradable")
    assert get(d, "2024-02-01", "sz.000001", "ret") == 0
    assert get(d, "2024-02-28", "sz.000005", "tradable")
    assert abs(get(d, "2024-02-28", "sz.000005", "ret") - 0.1) < 1e-12
    # C31：I 在 02-02 的 amount 设为缺失，vwap 用四价均值代替
    assert np.isnan(get(d, "2024-02-02", "sz.000004", "amount"))
    assert get(d, "2024-02-02", "sz.000004", "vwap_is_proxy")
    assert get(d, "2024-02-02", "sz.000004", "vwap") == 6.0
    # 正常行 vwap = amount / volume
    assert abs(get(d, "2024-02-01", "sz.000004", "vwap") - 6.0) < 1e-12
    # 一字板
    assert get(d, "2024-01-31", "sz.300001", "limit_up_flat")
    assert get(d, "2024-03-01", "sz.000002", "limit_down_flat")
    # 整理期标记：从 01-31 起到最后一天都在标记内；摘帽股不标记
    assert d.loc[d["code"] == "sz.000003", "delist_flag"].tolist() == [False] * 2 + [True] * 4
    assert not d.loc[d["code"] == "sh.600002", "delist_flag"].any()
    # 修改日志：C31 一行、C29 一行，原值、新值都记下来
    assert sorted(log["rule"]) == ["C29", "C31"], log
    r = log[log["rule"] == "C31"].iloc[0]
    assert (r["code"], r["field"], r["old"]) == ("sz.000004", "amount", 12000.0)
    assert np.isnan(get(d, "2024-02-01", "sz.000004", "pbMRQ"))


def check_pool(p):
    jan = p[p["date"] == pd.Timestamp("2024-01-31")].set_index("code")
    flags = {c: [k for k in clean.POOL_RULES if jan.loc[c, k]] for c in jan.index}
    assert flags == {
        "sh.600010": [], "sz.000001": [], "sz.000002": [], "sz.000004": [], "sz.000005": [],
        "sz.000006": [],
        "sz.000003": ["ex_delisting"],     # 整理期 isST = 0，只有这条能挡住
        "sz.000007": ["ex_penny"], "sh.600002": [],
        "sh.600001": ["ex_st"], "sh.688001": ["ex_new"], "sh.689009": ["ex_cdr"],
        "sz.300001": ["ex_limit_up"],
    }, flags
    assert jan["in_pool"].sum() == 7
    # 总股本按公告日对齐：02-29 当天公布的可以用；03-30 公布的 3 月末（03-29）还不能用
    assert [get(p, m, "sh.600010", "total_share") for m in MONTH_ENDS] == [1000, 2000, 2000]
    assert get(p, "2024-02-29", "sh.600010", "mktcap") == 11.0 * 2000
    assert np.isnan(get(p, "2024-01-31", "sz.000001", "total_share"))
    # 3 月末 K 停牌
    assert get(p, "2024-03-29", "sz.000006", "ex_suspended")


def check_fwd(f):
    t = "2024-01-31"
    # A 收盘口径：02-29 收盘 / 01-31 收盘，中间有除息
    exp_close = (10.2 / 10) * (10.0 / 9.9) * (10.5 / 10) * (11 / 10.5) - 1
    assert abs(get(f, t, "sh.600010", "ret_close") - exp_close) < 1e-12
    # A 均价口径：02-01 买，03-01 卖。均价 = (open + close) / 2（构造时 amount 就这么设的）
    # 中间 02-02 除息：前一日收盘 10.2，除权参考价 9.9，持有人每股多拿 0.3 元，
    # 相当于卖出价要乘以 10.2 / 9.9 才能和买入价比
    buy = (10.0 + 10.2) / 2
    sell = (11.0 + 11.2) / 2
    exp_vwap = sell / buy * (10.2 / 9.9) - 1
    assert abs(get(f, t, "sh.600010", "ret_vwap") - exp_vwap) < 1e-12, get(f, t, "sh.600010", "ret_vwap")
    assert get(f, t, "sh.600010", "sell_delay") == 0
    # B 买不进
    assert not get(f, t, "sz.000001", "can_buy") and np.isnan(get(f, t, "sz.000001", "ret_vwap"))
    # C 03-01 一字跌停，03-04 按均价 (7.2+7.3)/2 卖出
    assert get(f, t, "sz.000002", "sell_delay") == 1
    assert get(f, t, "sz.000002", "sell_date") == pd.Timestamp("2024-03-04")
    assert abs(get(f, t, "sz.000002", "ret_vwap") - ((7.2 + 7.3) / 2 / 8.0 - 1)) < 1e-12
    # D 持有期内退市：收益算到 02-28 收盘（1.5），之后是现金；敏感性再打五折
    assert get(f, t, "sz.000003", "delisted") and get(f, t, "sz.000003", "delisted_close")
    assert abs(get(f, t, "sz.000003", "ret_close") - (1.2 / 1.5 - 1)) < 1e-12
    r = get(f, t, "sz.000003", "ret_vwap")
    assert abs(r - (1.2 / ((1.5 + 1.4) / 2) - 1)) < 1e-12, r
    assert abs(get(f, t, "sz.000003", "ret_vwap_d50") - ((1 + r) * 0.5 - 1)) < 1e-12
    # K 卖出日起停牌到样本结束：按最后收盘估值，censored
    assert get(f, t, "sz.000006", "censored") and not get(f, t, "sz.000006", "delisted")
    assert abs(get(f, t, "sz.000006", "ret_vwap")) < 1e-12
    # 最后一个月末没有下一期
    assert f.loc[f["date"] == pd.Timestamp("2024-03-29"), "ret_close"].isna().all()
    # 2 月末持仓的卖出日是 04-01（样本最后一天），存在 → 有收益
    assert not np.isnan(get(f, "2024-02-29", "sh.600010", "ret_vwap"))


if __name__ == "__main__":
    main()
