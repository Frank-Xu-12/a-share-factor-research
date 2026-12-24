"""下载 2026 年的留出数据（BaoStock），单独存放，方案定稿前不使用。

规则见 docs/stage3_preregistration.md：留出区间的数据可以提前下载，但定稿之前只检查文件是否
齐全、字段是否正确，不算因子、不算收益。所以本脚本存到 data/holdout/（不是 data/raw/），
现有的 clean.py、run_all.py、run_stage2.py 都读不到它；屏幕上也只打印日期和行数。

下载逻辑全部复用 download.py（同一个接口、同样的字段，口径和 2017–2025 年一致），只改三处：
1. 区间和存放目录；
2. 每次请求之间多停几秒。之前大量下载之后，本机 IP 被 BaoStock 列入过黑名单
   （2026-12-19 至 12-23 之间解除），原因没有得到官方确认，很可能是请求太多，所以放慢；
3. 登录返回"黑名单"时立刻退出，不重试。

运行（仓库根目录）：
    python src/download_holdout.py                     # 下载到 2026-11-30
    python src/download_holdout.py --end 2027-01-04    # 2027 年初补齐，已有的日期会跳过
产出：
    data/holdout/raw/          与 data/raw 结构相同（trade_dates、stock_basic、universe、daily_by_date）
    results/stage3/holdout_manifest.csv   每个日线文件的行数和 SHA-256，提交到仓库，
                                          用来证明之后使用的就是这一份、中途没有改过
"""

import argparse
import hashlib
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
import download  # noqa: E402

HOLDOUT_START = "2026-01-01"
DEFAULT_END = "2026-11-30"
LAST_MONTH = "2026-12"             # 月末名单只需要到这个月；2027 年 1 月的几天只用来平仓
PAUSE_SECONDS = 5                  # 每个交易日之间停几秒
BLACKLIST_CODE = "10001011"


def check_login(lg) -> None:
    """登录成功就返回；黑名单则直接结束程序（SystemExit 不会被 download.py 的重试逻辑接住）。"""
    if lg.error_code == BLACKLIST_CODE or "黑名单" in str(lg.error_msg):
        raise SystemExit(f"BaoStock 返回黑名单（{lg.error_msg}），已停止，不重试。已下载的日期都保留着。")
    if lg.error_code != "0":
        raise RuntimeError(f"登录失败：{lg.error_msg}")


def relogin() -> None:
    """替换 download.relogin：多一步黑名单检查。"""
    try:
        download.bs.logout()
    except Exception:
        pass
    download.drop_connection()
    try:
        check_login(download.bs.login())
    except Exception as e:
        print(f"  重新登录失败：{e}")


def drop_stale_calendar(raw_dir: Path, end: str) -> None:
    """补齐时，旧的交易日历和证券信息不够新，删掉重新下载（日线和名单不动）。"""
    path = raw_dir / "trade_dates.parquet"
    if path.exists() and pd.read_parquet(path)["calendar_date"].max() < end:
        path.unlink()
        (raw_dir / "stock_basic.parquet").unlink(missing_ok=True)


def write_manifest(day_dir: Path, path: Path) -> pd.DataFrame:
    """每个日线文件的行数和 SHA-256。已登记过的文件如果内容变了，直接报错。"""
    rows = [{"date": f.stem, "rows": len(pd.read_parquet(f, columns=["code"])),
             "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}
            for f in sorted(day_dir.glob("*.parquet"))]
    new = pd.DataFrame(rows, columns=["date", "rows", "sha256"])
    if path.exists():
        old = pd.read_csv(path, dtype=str)
        m = old.merge(new, on="date", how="left", suffixes=("_old", ""))
        changed = m.loc[m["sha256_old"] != m["sha256"], "date"].tolist()
        if changed:
            raise RuntimeError(f"这些日期的文件和登记的不一致或已丢失：{changed}")
    path.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(path, index=False)
    return new


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="下载 2026 年留出数据")
    p.add_argument("--end", default=DEFAULT_END, help="下载到哪一天（含），须是已经收盘的日期")
    p.add_argument("--raw-dir", type=Path, default=config.DATA_DIR / "holdout" / "raw")
    p.add_argument("--manifest", type=Path,
                   default=config.RESULTS_DIR / "stage3" / "holdout_manifest.csv")
    args = p.parse_args(argv)
    if pd.Timestamp(args.end) >= pd.Timestamp.now().normalize():
        raise SystemExit("--end 必须早于今天，避免存下盘中的半截数据")

    # download.py 的函数都从 config 读区间和目录，这里只在本进程内改掉
    config.START_DATE = config.DOWNLOAD_START_DATE = HOLDOUT_START
    config.END_DATE = args.end
    config.RAW_DIR = args.raw_dir
    download.SLEEP_SECONDS = PAUSE_SECONDS
    download.relogin = relogin

    args.raw_dir.mkdir(parents=True, exist_ok=True)
    download.keep_awake()
    drop_stale_calendar(args.raw_dir, args.end)
    check_login(download.bs.login())
    try:
        trade_dates = download.download_trade_dates()
        month_ends = [d for d in download.month_end_trading_days(trade_dates) if d[:7] <= LAST_MONTH]
        download.download_stock_basic()
        download.download_universe(month_ends)
        days = download.download_trading_days(trade_dates)
        failed = download.download_daily_by_date(days)
    finally:
        try:
            download.bs.logout()
        except Exception:
            pass

    man = write_manifest(args.raw_dir / "daily_by_date", args.manifest)
    print(f"\n已登记 {len(man)} / {len(days)} 个交易日，每日行数 {man['rows'].min()}~{man['rows'].max()}")
    if failed:
        print(f"还有 {len(failed)} 个交易日失败，过一会儿重新运行即可补齐：{failed}")
        return 1
    print("全部下载完成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
