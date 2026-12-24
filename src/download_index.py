"""第二阶段数据：中证500 指数日线 + 每个月末的中证500 成分股名单。

为什么要这两样：
    - 指数日线（sh.000905）：对冲收益 = 组合收益 − 指数收益 − 期货贴水，指数收益从这里算；
    - 历史成分股：选股范围是"当时"的中证500 成分股。用今天的名单回测过去，
      等于提前知道哪些股票后来涨进了中证500（幸存者偏差 + 未来函数）。

接口：
    bs.query_history_k_data_plus("sh.000905", 字段, start_date, end_date, frequency="d")
        指数的日 K 线，价格指数（不含分红）。约 2,450 行，超过一页 2000 行，用 download.result_to_df 逐行读。
    bs.query_zz500_stocks(date=某天)
        返回字段 updateDate, code, code_name。updateDate 是这份名单的更新日期。

成分股接口能不能用于回测，必须先核对（结果写进 data/raw/zz500_check.txt 并打印）：
    1. 每个月末名单是否都接近 500 只；
    2. updateDate 必须 <= 查询日期，否则就是拿到了"未来"的名单；
    3. 名单是否只在 6 月、12 月指数定期调整之后才明显变化。如果 100 多个月名单完全一样，
       说明接口只返回最新名单，不能用于回测；
    4. 抽查两个调整月（2019-12、2023-06）的每一个交易日，看名单在哪一天变：
       中证指数公司的定期调整在 6 月、12 月第二个星期五的下一个交易日生效。

运行（在仓库根目录，用 .venv 里的 python）：
    python src/download_index.py
产出（data/raw，不上传 GitHub）：
    index/sh.000905.parquet          指数日线
    zz500_by_date/<日期>.parquet       每个查询日一个文件（断点续传：存在就跳过）
    zz500.parquet                    月末名单合并成的长表：date（查询日）, updateDate, code, code_name
    zz500_check.txt                  上面 4 项核对的结果
"""

import sys
import time
from pathlib import Path

import baostock as bs
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
import download  # noqa: E402  复用 socket 超时、send_msg 修补、重试、断点保存

INDEX_CODE = "sh.000905"
INDEX_FIELDS = "date,code,open,high,low,close,preclose,volume,amount,pctChg"
INDEX_DIR = config.RAW_DIR / "index"
ZZ500_DIR = config.RAW_DIR / "zz500_by_date"
# 抽查名单在哪一天切换的两个调整月
CHECK_MONTHS = ("2019-12", "2023-06")


def trade_days() -> list[str]:
    """交易日历来自第一阶段已下载的 trade_dates.parquet（不重复下载）。"""
    td = pd.read_parquet(config.RAW_DIR / "trade_dates.parquet")
    td = td[td["is_trading_day"] == "1"]["calendar_date"]
    td = td[(td >= config.DOWNLOAD_START_DATE) & (td <= config.END_DATE)]
    return sorted(td.tolist())


def month_ends(days: list[str]) -> list[str]:
    """样本区间内每个月最后一个交易日（与 clean.py 的调仓日一致）。"""
    s = pd.Series(pd.to_datetime(days))
    s = s[(s >= config.START_DATE) & (s <= config.END_DATE)]
    me = s.groupby(s.dt.to_period("M")).max()
    return me.dt.strftime("%Y-%m-%d").tolist()


def download_index() -> pd.DataFrame:
    path = INDEX_DIR / f"{INDEX_CODE}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    print(f"下载指数日线 {INDEX_CODE} ...")
    df = download.query_with_retry(bs.query_history_k_data_plus, INDEX_CODE, INDEX_FIELDS,
                                   start_date=config.DOWNLOAD_START_DATE,
                                   end_date=config.END_DATE, frequency="d")
    if df.empty:
        raise RuntimeError("指数日线返回 0 行")
    download.save_parquet(df, path)
    print(f"  {len(df)} 行，{df['date'].min()} 至 {df['date'].max()}")
    return df


def download_members(dates: list[str]) -> list[str]:
    """每个日期查一次成分股，存一个文件。返回失败的日期。"""
    failed = []
    for i, day in enumerate(dates, 1):
        path = ZZ500_DIR / f"{day}.parquet"
        if path.exists():
            continue
        print(f"中证500 成分股 [{i}/{len(dates)}] {day}", flush=True)
        try:
            df = download.query_with_retry(bs.query_zz500_stocks, date=day)
        except Exception as e:
            print(f"  放弃 {day}：{e}")
            failed.append(day)
            continue
        if df.empty:
            # 交易日不应该是空名单，多半是服务器问题，不保存，下次重试
            print(f"  警告：{day} 返回空名单，下次运行重试")
            failed.append(day)
            continue
        df.insert(0, "date", day)
        download.save_parquet(df, path)
    return failed


def load_members(dates: list[str]) -> pd.DataFrame:
    parts = [pd.read_parquet(ZZ500_DIR / f"{d}.parquet") for d in dates
             if (ZZ500_DIR / f"{d}.parquet").exists()]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def check_members(m: pd.DataFrame, me: list[str], days: list[str]) -> tuple[list[str], bool]:
    """4 项核对，返回（报告文字行, 是否全部通过）。"""
    lines, ok = [], True
    mm = m[m["date"].isin(me)]
    n = mm.groupby("date")["code"].nunique()
    lines.append(f"1. 月末名单 {len(n)} 个月，每月只数：最少 {n.min()}，最多 {n.max()}，"
                 f"中位数 {n.median():.0f}")
    bad_n = n[(n < 450) | (n > 510)]
    if len(bad_n):
        ok = False
        lines.append(f"   只数异常的月份：{bad_n.to_dict()}")

    upd = pd.to_datetime(m["updateDate"], errors="coerce")
    future = m[upd > pd.to_datetime(m["date"])]
    lines.append(f"2. updateDate 晚于查询日的行：{len(future)}"
                 + ("（未来函数！）" if len(future) else ""))
    if len(future):
        ok = False
        lines.append(f"   例：{future.head(5).to_dict('records')}")
    lines.append(f"   各月末名单的 updateDate 取值：{sorted(mm['updateDate'].unique())[:40]}")

    sets = {d: frozenset(g["code"]) for d, g in mm.groupby("date")}
    ds = sorted(sets)
    changes = []
    for a, b in zip(ds[:-1], ds[1:]):
        k = len(sets[b] - sets[a])
        if k:
            changes.append((b, k))
    lines.append(f"3. 相邻月末名单发生变化的次数：{len(changes)}（共 {len(ds) - 1} 对相邻月）")
    lines.append(f"   每次换入的只数：{changes}")
    big = [d for d, k in changes if k >= 20]
    big_months = sorted({d[5:7] for d in big})
    lines.append(f"   换入 >= 20 只的月份：{big}（所在月份 {big_months}）")
    if not changes:
        ok = False
        lines.append("   所有月份名单完全相同：接口只返回最新名单，不能用于回测！")
    elif any(mo not in ("06", "07", "12", "01") for mo in big_months):
        lines.append("   注意：有大批量换股不在 6 月、12 月附近，需要人工查看")

    for ym in CHECK_MONTHS:
        dd = [d for d in days if d.startswith(ym)]
        sub = m[m["date"].isin(dd)]
        sset = {d: frozenset(g["code"]) for d, g in sub.groupby("date")}
        seq = []
        for a, b in zip(dd[:-1], dd[1:]):
            if a in sset and b in sset and sset[a] != sset[b]:
                seq.append(f"{a}→{b} 换入 {len(sset[b] - sset[a])} 只")
        lines.append(f"4. {ym} 每个交易日的名单：{len(sset)}/{len(dd)} 天有数据；"
                     f"变化：{seq if seq else '整月无变化'}")
    return lines, ok


def main() -> None:
    download.keep_awake()
    days = trade_days()
    me = month_ends(days)
    check_days = [d for d in days if d[:7] in CHECK_MONTHS]
    targets = sorted(set(me) | set(check_days))
    print(f"月末 {len(me)} 个，抽查日 {len(check_days)} 个，共查询 {len(targets)} 次")

    lg = bs.login()
    if lg.error_code != "0":
        raise RuntimeError(f"登录失败：{lg.error_msg}")
    try:
        idx = download_index()
        failed = download_members(targets)
        for round_no in range(1, download.RETRY_ROUNDS + 1):
            if not failed:
                break
            print(f"{len(failed)} 个日期失败，{download.OUTAGE_PAUSE_SECONDS // 60} 分钟后第 {round_no} 轮补跑")
            time.sleep(download.OUTAGE_PAUSE_SECONDS)
            download.relogin()
            failed = download_members(targets)
    finally:
        try:
            bs.logout()
        except Exception:
            pass

    if failed:
        raise SystemExit(f"还有 {len(failed)} 个日期没下载成功：{failed}，重新运行即可补齐")

    m = load_members(targets)
    lines, ok = check_members(m, me, days)
    lines.insert(0, f"指数日线 {INDEX_CODE}：{len(idx)} 行，{idx['date'].min()} 至 {idx['date'].max()}")
    text = "\n".join(lines)
    (config.RAW_DIR / "zz500_check.txt").write_text(text, encoding="utf-8")
    print(text)
    out = m[m["date"].isin(me)].sort_values(["date", "code"], ignore_index=True)
    download.save_parquet(out, config.RAW_DIR / "zz500.parquet")
    print(f"\n月末名单已合并：{config.RAW_DIR / 'zz500.parquet'}（{len(out)} 行）")
    print("核对全部通过" if ok else "核对没有全部通过，先别用这份名单，把上面的输出发给 Claude")


if __name__ == "__main__":
    main()
