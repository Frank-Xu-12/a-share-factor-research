"""用一份手工构造的小数据集测试 quality.py：故意埋入已知问题，看每项检查能否抓到。

运行（在仓库根目录）：
    python tests/test_quality.py
不需要网络，也不需要真实数据；数据写在临时目录里，跑完自动删除。
"""

import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import quality  # noqa: E402

COLS = quality.DAILY_COLS
DAYS = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05",
        "2024-01-08", "2024-01-09", "2024-01-10", "2024-01-31"]
MONTH_ENDS = ["2024-01-31"]


def row(date, code, close, preclose, volume=1000, tradestatus=1, isST=0,
        high=None, low=None, open_=None, amount=None, turn=1.0, pct=None):
    """造一行 BaoStock 格式的日线：所有值都是字符串，空值是 ""。"""
    open_ = preclose if open_ is None else open_
    high = max(open_, close) if high is None else high
    low = min(open_, close) if low is None else low
    if amount is None:
        amount = volume * (high + low) / 2
    pct = (close / preclose - 1) * 100 if pct is None else pct
    vals = dict(date=date, code=code, open=open_, high=high, low=low, close=close,
                preclose=preclose, volume=volume, amount=amount, adjustflag=3, turn=turn,
                tradestatus=tradestatus, pctChg=pct, peTTM="", pbMRQ="", psTTM="",
                pcfNcfTTM="", isST=isST)
    return {k: (v if isinstance(v, str) else (f"{v:.6f}" if isinstance(v, float) else str(v)))
            for k, v in vals.items()}


def build(raw: Path) -> None:
    rows = []
    # sh.600036：正常股票，01-05 除息（preclose 9.9 < 上一日收盘 10）；
    # 01-09 的 amount 沿用了 01-08 的值（10100），volume 却不同（C31）。
    # 成交均价 10100/990 = 10.20 恰好没越出 [low, high]，C14 抓不到，只有 C31 能抓到
    closes = [10, 10, 10, 10, 10.2, 10.3, 10.3, 10.4]
    prev = 10.0
    for i, (d, c) in enumerate(zip(DAYS, closes)):
        pc = 9.9 if d == "2024-01-05" else prev
        if d == "2024-01-09":
            rows.append(row(d, "sh.600036", float(c), pc, volume=990, amount=10100.0))
        else:
            rows.append(row(d, "sh.600036", float(c), pc))
        prev = float(c)
    # sz.000002：01-04 起停牌，其中 01-05 停牌却有成交量（C11），01-08 复牌首日涨 30%（C19 复牌首日）
    prev = 20.0
    for d in DAYS:
        if d in ("2024-01-04", "2024-01-05"):
            rows.append(row(d, "sz.000002", prev, prev, volume=500 if d == "2024-01-05" else 0,
                            tradestatus=0, turn=0.0, amount=0.0, pct=0.0))
            continue
        c = prev * 1.3 if d == "2024-01-08" else prev
        rows.append(row(d, "sz.000002", round(c, 2), prev))
        prev = round(c, 2)
    # sh.689009：CDR（C06）
    for d in DAYS:
        rows.append(row(d, "sh.689009", 50.0, 50.0))
    # sz.300001：01-08 high<low（C10）；01-09 正常交易却无量（C12）；01-03 涨 25% 未解释（C19）
    prev = 30.0
    for d in DAYS:
        if d == "2024-01-08":
            rows.append(row(d, "sz.300001", prev, prev, high=prev - 1, low=prev + 1))
            continue
        if d == "2024-01-09":
            rows.append(row(d, "sz.300001", prev, prev, volume=0, amount=0.0, turn=0.0))
            continue
        if d == "2024-01-31":
            # 一字涨停（C30）：创业板 20%，37.5 × 1.2 = 45.0，开高低收都是 45.0
            rows.append(row(d, "sz.300001", 45.0, prev, open_=45.0, high=45.0, low=45.0))
            continue
        c = round(prev * 1.25, 2) if d == "2024-01-03" else prev
        rows.append(row(d, "sz.300001", c, prev))
        prev = c
    # sz.000005：停牌 3 天后进入退市整理期，首日跌 50%（C19 应归为"退市整理期"而不是"复牌首日"）
    for d in DAYS[:3]:
        rows.append(row(d, "sz.000005", 4.0, 4.0, volume=0, tradestatus=0, turn=0.0,
                        amount=0.0, pct=0.0))
    rows.append(row("2024-01-05", "sz.000005", 2.0, 4.0))
    rows.append(row("2024-01-08", "sz.000005", 1.9, 2.0))
    # sh.600999：outDate 是 01-05，但 01-08 还有一行（C22）；01-31 在名单里却没日线（C23）
    for d in DAYS[:5]:
        rows.append(row(d, "sh.600999", 3.0, 3.0))
    # bj.830000：北交所，非 A 股（C05）
    rows.append(row("2024-01-02", "bj.830000", 5.0, 5.0))

    daily = pd.DataFrame(rows, columns=COLS)
    # 重复行（C04）
    daily = pd.concat([daily, daily[(daily["code"] == "sh.600036")
                                    & (daily["date"] == "2024-01-03")]], ignore_index=True)
    # 无法解析的数值（C03）
    daily.loc[(daily["code"] == "sh.689009") & (daily["date"] == "2024-01-02"), "turn"] = "abc"
    # 估值为 0（C29）
    daily.loc[(daily["code"] == "sh.689009") & (daily["date"] == "2024-01-03"), "pbMRQ"] = "0"

    day_dir = raw / "daily_by_date"
    day_dir.mkdir(parents=True)
    for d, g in daily.groupby("date"):
        if d == "2024-01-10":
            continue  # 交易日缺文件（C01）
        g.to_parquet(day_dir / f"{d}.parquet", index=False)
    g.assign(date="2024-01-06").to_parquet(day_dir / "2024-01-06.parquet", index=False)  # 非交易日（C01）

    cal = pd.date_range("2024-01-01", "2024-01-31").strftime("%Y-%m-%d")
    pd.DataFrame({"calendar_date": cal,
                  "is_trading_day": ["1" if c in DAYS else "0" for c in cal]}
                 ).to_parquet(raw / "trade_dates.parquet", index=False)
    pd.DataFrame({
        "code": ["sh.600036", "sz.000002", "sh.689009", "sz.300001", "sh.600999", "bj.830000",
                 "sz.000005"],
        "code_name": ["招商银行", "万科A", "九号公司", "特锐德", "退市股", "北交所", "整理期股"],
        "ipoDate": ["1999-11-10", "1991-01-29", "2020-10-29", "2009-10-30", "2000-01-01",
                    "2020-01-01", "1990-12-10"],
        # sh.600036 在样本结束之后才退市（C25 不应报）；sz.000005 在样本内退市
        "outDate": ["2026-03-01", "", "", "", "2024-01-05", "", "2024-01-10"],
        "type": ["1"] * 7,
        "status": ["1", "1", "1", "1", "0", "1", "0"],
    }).to_parquet(raw / "stock_basic.parquet", index=False)
    pd.DataFrame({"date": MONTH_ENDS * 5,
                  "code": ["sh.600036", "sz.000002", "sh.689009", "sz.300001", "sh.600999"],
                  "tradeStatus": "1",
                  # sh.600036 简称带 ST 但当天 isST=0（C27）
                  "code_name": ["ST招行", "万科A", "九号公司", "特锐德", "退市股"]}
                 ).to_parquet(raw / "universe.parquet", index=False)


def test_st_name_snapshot() -> None:
    """名单简称从不随时间变化（下载时的快照）时，C27 不能把简称和历史 isST 的差异算成问题。"""
    dates = pd.to_datetime(["2024-01-31", "2024-02-29", "2024-03-29"])
    codes = [f"sh.6000{i:02d}" for i in range(12)]
    uni = pd.DataFrame([(d.strftime("%Y-%m-%d"), c, "*ST甲" if c == "sh.600000" else "某股")
                        for d in dates for c in codes], columns=["date", "code", "code_name"])
    # sh.600000 只在 3 月戴帽：快照简称在 1、2 月与 isST 不一致
    daily = pd.DataFrame([(d, c, float(c == "sh.600000" and d == dates[-1]))
                          for d in dates for c in codes], columns=["date", "code", "isST"])
    for col in quality.DETAIL_COLS:
        if col not in daily:
            daily[col] = 1.0
    raw = quality.RawData([], pd.DataFrame(), uni, daily, *[pd.DataFrame()] * 4)
    r = quality.check_st_name(raw, daily)
    assert (r.status, r.n_issues, len(r.detail)) == ("INFO", 0, 2), (r.status, r.n_issues, r.note)
    # 简称随时间变化（历史简称）时照常比对：sh.600000 1、2 月叫"甲"，3 月改为"*ST甲"
    uni.loc[(uni["code"] == "sh.600000") & (uni["date"] != "2024-03-29"), "code_name"] = "甲"
    r = quality.check_st_name(raw, daily)
    assert (r.status, r.n_issues) == ("PASS", 0), (r.status, r.n_issues, r.note)


def main() -> None:
    test_st_name_snapshot()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        build(tmp / "raw")
        code = quality.main(["--raw-dir", str(tmp / "raw"), "--out-dir", str(tmp / "out"),
                             "--issue-dir", str(tmp / "issues")])
        s = pd.read_csv(tmp / "out" / "summary.csv").set_index("编号")
        report = (tmp / "out" / "quality_report.md").read_text(encoding="utf-8")

        expect = {
            "C01": ("FAIL", 2), "C03": ("FAIL", 1), "C04": ("FAIL", 2),
            "C05": ("WARN", 1), "C06": ("WARN", 1), "C10": ("FAIL", 1),
            "C11": ("WARN", 1), "C12": ("WARN", 1), "C17": ("INFO", 1),
            "C19": ("WARN", 1), "C22": ("FAIL", 1), "C26": ("INFO", 0),  # 没有 sh.600000，锚点跳过
            "C25": ("PASS", 0), "C27": ("WARN", 1), "C28": ("INFO", 0), "C29": ("WARN", 1),
            "C30": ("INFO", 1), "C31": ("WARN", 1),
        }
        for cid, (status, n) in expect.items():
            got = (s.loc[cid, "结论"], int(s.loc[cid, "问题数"]))
            assert got == (status, n), f"{cid}: 期望 {(status, n)}，实际 {got}"
        assert s.loc["C23", "结论"] == "FAIL"   # sh.600999 在名单里但 01-31 没日线
        c19 = pd.read_csv(tmp / "issues" / "C19.csv")
        cat = dict(zip(c19["code"], c19["category"]))
        assert cat == {"sz.000002": "复牌首日", "sz.300001": "未解释",
                       "sz.000005": "退市整理期"}, cat
        c31 = pd.read_csv(tmp / "issues" / "C31.csv")
        assert c31[["date", "code"]].values.tolist() == [["2024-01-09", "sh.600036"]], c31
        assert "C14" not in s.index or s.loc["C14", "问题数"] == 0 or             "sh.600036" not in pd.read_csv(tmp / "issues" / "C14.csv")["code"].tolist()
        assert code == 1                        # 有 FAIL，退出码应为 1
        assert "## 检查结论" in report
    print("\n全部断言通过")


if __name__ == "__main__":
    main()
