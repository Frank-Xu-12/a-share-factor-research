"""留出数据下载脚本和 2026 年涨跌停规则的测试（用假的 BaoStock，不需要网络）。

运行：python tests/test_holdout.py
"""

import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
import config  # noqa: E402
import rules  # noqa: E402


def test_st_limit_reform():
    d = pd.DataFrame({
        "date": pd.to_datetime(["2026-07-03", "2026-07-06", "2025-01-02", "2026-07-06",
                                "2020-08-21", "2026-08-03"]),
        "code": ["sh.600001", "sh.600001", "sz.000001", "sz.300001", "sz.300001", "sh.688001"],
        "isST": [1, 1, 0, 1, 1, 1]})
    assert rules.price_limit(d).tolist() == [0.05, 0.10, 0.10, 0.20, 0.05, 0.20]
    print("test_st_limit_reform 通过")


class FakeResult:
    """模仿 BaoStock 的查询结果：逐行读。"""

    def __init__(self, df):
        self.df, self.i = df, -1
        self.error_code, self.error_msg, self.fields = "0", "", list(df.columns)

    def next(self):
        self.i += 1
        return self.i < len(self.df)

    def get_row_data(self):
        return self.df.iloc[self.i].astype(str).tolist()


def fake_bs(login_code="0", login_msg="success"):
    calls = []

    def trade_dates(start_date, end_date):
        days = pd.date_range(start_date, end_date)
        return FakeResult(pd.DataFrame({"calendar_date": days.strftime("%Y-%m-%d"),
                                        "is_trading_day": (days.dayofweek < 5).astype(int)}))

    def daily(date):
        calls.append(date)
        cols = config.DAILY_FIELDS.split(",")
        row = {c: "1" for c in cols} | {"date": date, "code": "sh.600000"}
        return FakeResult(pd.DataFrame([row], columns=cols))

    return SimpleNamespace(
        calls=calls, login=lambda: SimpleNamespace(error_code=login_code, error_msg=login_msg),
        logout=lambda: None, query_trade_dates=trade_dates, query_daily_history_k_AStock=daily,
        query_stock_basic=lambda: FakeResult(pd.DataFrame({"code": ["sh.600000"]})),
        query_all_stock=lambda day: FakeResult(pd.DataFrame({"code": ["sh.600000", "sh.000001"]})))


def test_download_holdout():
    import download
    import download_holdout as h
    saved = {k: getattr(config, k) for k in ("START_DATE", "DOWNLOAD_START_DATE", "END_DATE", "RAW_DIR")}
    old = download.bs, download.SLEEP_SECONDS, download.relogin, h.PAUSE_SECONDS
    try:
        h.PAUSE_SECONDS = 0
        with tempfile.TemporaryDirectory() as tmp:
            raw, man = Path(tmp) / "raw", Path(tmp) / "manifest.csv"
            opts = ["--raw-dir", str(raw), "--manifest", str(man)]
            download.bs = bs = fake_bs()
            assert h.main(["--end", "2026-01-30"] + opts) == 0
            assert len(bs.calls) == len(pd.bdate_range("2026-01-01", "2026-01-30"))
            first = pd.read_csv(man)

            # 补齐：只下载新的日期，日历会更新，旧文件的登记不变
            download.bs = bs = fake_bs()
            assert h.main(["--end", "2026-02-27"] + opts) == 0
            assert min(bs.calls) == "2026-02-02"
            again = pd.read_csv(man)
            assert again.iloc[:len(first)].equals(first)

            # 登记过的文件被改动 → 报错
            f = raw / "daily_by_date" / "2026-01-05.parquet"
            pd.read_parquet(f).assign(close="2").to_parquet(f, index=False)
            try:
                h.write_manifest(raw / "daily_by_date", man)
                raise AssertionError("文件被改动却没有报错")
            except RuntimeError as e:
                assert "2026-01-05" in str(e)

            # 黑名单 → 立刻退出，不发任何查询
            download.bs = bs = fake_bs("10001011", "黑名单用户，请与管理员联系")
            try:
                h.main(["--end", "2026-03-31"] + opts)
                raise AssertionError("黑名单时没有退出")
            except SystemExit as e:
                assert "黑名单" in str(e)
            assert bs.calls == []
            try:
                h.relogin()
                raise AssertionError("重新登录遇到黑名单时没有退出")
            except SystemExit:
                pass
    finally:
        for k, v in saved.items():
            setattr(config, k, v)
        download.bs, download.SLEEP_SECONDS, download.relogin, h.PAUSE_SECONDS = old
    print("test_download_holdout 通过")


if __name__ == "__main__":
    test_st_limit_reform()
    test_download_holdout()
    print("全部通过")
