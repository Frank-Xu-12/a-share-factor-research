"""从 BaoStock 下载原始数据，存成 parquet，支持断点续传。

运行方式（在仓库根目录）：
    python src/download.py

产出（都在 config.RAW_DIR = data/raw 下）：
    trade_dates.parquet        交易日历
    stock_basic.parquet        证券基本信息（上市日期 ipoDate、退市日期 outDate 等）
    universe.parquet           每个月末交易日当天在市的 A 股名单（防幸存者偏差）
    daily_by_date/<日期>.parquet  每个交易日全市场的不复权日线（一天一个文件）

日线为什么按日期下载、只下不复权：
    逐只股票下载（每只 10 年 × 两种复权）在 BaoStock 服务器上每次要 35~120 秒，
    5000 多只股票 × 2 要一百多个小时，而且大量超时。
    query_daily_history_k_AStock(date) 一次返回某天全市场所有股票，40 秒左右，
    2015-12 到 2025-12 约 2450 个交易日，二十几个小时可以下完。
    它只有不复权价格，但收益率不需要后复权：日收益 = close / preclose - 1，
    BaoStock 的 preclose 在除权除息日已经是除权参考价，连乘结果和后复权价格的涨幅
    完全一致（已用 sh.600000 的 2024 年数据核对：两者都是 0.616305）。

原则：下载阶段只"原样保存"，不做类型转换、不做任何剔除，这些都留给 clean.py。
"""

import socket
import sys
import time
import zlib
from pathlib import Path

import baostock as bs
import pandas as pd

# src/ 下的脚本直接运行时，Python 只会把 src/ 加进搜索路径，找不到根目录的 config.py。
# 这里把仓库根目录（本文件的上两级）加进去。
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

# BaoStock 的底层 socket 没有设置超时：服务器不回包时程序会永远卡住，也不会报错。
# 设置全局默认超时后，之后创建的 socket（包括 bs.login() 建立的连接）等待超过
# 这么多秒就抛出超时异常，BaoStock 返回错误码，我们的重试逻辑就能接手。
# 服务器算完才开始回包：按日全市场查询通常 20~55 秒，慢的时候超过 60 秒，所以给到 150 秒
SOCKET_TIMEOUT_SECONDS = 150
socket.setdefaulttimeout(SOCKET_TIMEOUT_SECONDS)



# ---------------------------------------------------------------------------
# 修补 BaoStock 的 send_msg
# ---------------------------------------------------------------------------
# 原版 baostock.util.socketutil.send_msg 用 while True 循环 recv，直到读到结束标记。
# 如果服务器中途关闭连接，recv 会一直返回空字节 b""，循环永远读不到结束标记，
# 程序就卡死在那里（不是在等网络，所以上面的 socket 超时也救不了）。
# 这里写一个修正版：读到空字节就判定连接已断，另外整次请求最多等 MAX_REQUEST_SECONDS 秒。
# BaoStock 所有模块都通过 sock.send_msg(...) 调用它，替换模块属性即可全局生效。
import baostock.common.contants as bs_cons  # noqa: E402
import baostock.common.context as bs_context  # noqa: E402
import baostock.util.socketutil as bs_socketutil  # noqa: E402

MAX_REQUEST_SECONDS = 240
END_MARK = b"<![CDATA[]]>\n"  # BaoStock 每条消息的结束标记

# 网络失败计数。result_to_df 用它发现"翻页失败"（见 result_to_df 的说明）
SEND_FAILURES = 0


def drop_connection() -> None:
    """关掉当前连接。

    请求超时后服务器迟早还会把那次的回包发过来。如果继续用这条连接，
    下一个请求会先读到上一个请求的数据（实测出现过解码乱码），甚至可能把别的股票的数据
    当成这次的结果。所以一旦出错就把连接扔掉，之后的请求直接失败，由重试逻辑重新登录。
    """
    conn = getattr(bs_context, "default_socket", None)
    if conn is not None:
        try:
            conn.close()
        except Exception:
            pass
    setattr(bs_context, "default_socket", None)


def safe_send_msg(msg):
    global SEND_FAILURES
    try:
        conn = getattr(bs_context, "default_socket", None)
        if conn is None:
            SEND_FAILURES += 1
            return None
        conn.send(bytes(msg + "\n", encoding="utf-8"))
        receive = b""
        deadline = time.monotonic() + MAX_REQUEST_SECONDS
        while not receive.endswith(END_MARK):
            if time.monotonic() > deadline:
                raise TimeoutError(f"整次请求超过 {MAX_REQUEST_SECONDS} 秒")
            chunk = conn.recv(8192)
            if chunk == b"":
                raise ConnectionError("服务器关闭了连接")
            receive += chunk
        # 以下解析逻辑与原版一致
        head_str = receive[: bs_cons.MESSAGE_HEADER_LENGTH].decode()
        head_arr = head_str.split(bs_cons.MESSAGE_SPLIT)
        if head_arr[1] in bs_cons.COMPRESSED_MESSAGE_TYPE_TUPLE:
            body_len = int(head_arr[2])
            body = receive[bs_cons.MESSAGE_HEADER_LENGTH: bs_cons.MESSAGE_HEADER_LENGTH + body_len]
            return head_str + zlib.decompress(body).decode()
        return receive.decode()
    except Exception as ex:
        # 返回 None，BaoStock 会把它变成错误码 10002007，由 query_with_retry 重试
        print(f"  网络异常：{ex}")
        SEND_FAILURES += 1
        drop_connection()
        return None


bs_socketutil.send_msg = safe_send_msg

# 失败后最多重试几次；每次重试前重新登录，应对 BaoStock 连接断开
MAX_RETRY = 3
# 每次请求之间停一小会儿，对免费服务器友好一点，也降低被断连的概率
SLEEP_SECONDS = 0.05
# 日线连续失败这么多天，就认为是断网/服务器宕机，暂停 OUTAGE_PAUSE_SECONDS 秒再继续
MAX_CONSECUTIVE_FAIL = 3
OUTAGE_PAUSE_SECONDS = 600
# 第一遍下完后，失败的日期自动再补跑几轮（每轮之间暂停 OUTAGE_PAUSE_SECONDS）
RETRY_ROUNDS = 3


# ---------------------------------------------------------------------------
# 通用工具
# ---------------------------------------------------------------------------
def result_to_df(rs) -> pd.DataFrame:
    """把 BaoStock 的查询结果逐行读成 DataFrame。

    不用 rs.get_data()：它在结果超过 2000 行（一页）时会调用 DataFrame.append，
    pandas 2.0 起这个方法已删除，会直接报 AttributeError。
    rs.next() 会自动翻页，所以逐行读不受 2000 行限制。

    坑：rs.next() 请求下一页时如果网络出错，它只是返回 False，不设置任何错误码，
    看起来就像"数据读完了"。结果会被截断在 2000 行的整数倍，而且被当成完整结果保存
    （旧版本就这样存下了 3 个只有 2000 行的残缺文件）。
    所以读之前记下网络失败次数，读完如果次数变了，就说明中途断过，按失败处理。
    """
    if rs.error_code != "0":
        raise RuntimeError(f"BaoStock 返回错误 {rs.error_code}: {rs.error_msg}")
    failures_before = SEND_FAILURES
    rows = []
    while rs.next():
        rows.append(rs.get_row_data())
    # 翻页过程中也可能出错，读完再检查一次
    if rs.error_code != "0":
        raise RuntimeError(f"BaoStock 翻页出错 {rs.error_code}: {rs.error_msg}")
    if SEND_FAILURES != failures_before:
        raise RuntimeError(f"翻页时网络中断，只读到 {len(rows)} 行，结果不完整")
    # 即使 0 行也保留列名，方便后面统一处理
    return pd.DataFrame(rows, columns=rs.fields)


def save_parquet(df: pd.DataFrame, path: Path) -> None:
    """先写临时文件，写完再改名，保证磁盘上不会出现写了一半的文件。

    断点续传靠"文件存在就跳过"来判断；如果直接写 path 时程序被中断，
    会留下一个残缺文件，下次运行会被误认为已完成。
    replace 在同一个磁盘上是原子操作：要么完全是旧状态，要么完全是新文件。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)


def query_with_retry(query_func, *args, **kwargs) -> pd.DataFrame:
    """调用一个 BaoStock 查询函数，失败则重新登录后重试。"""
    for attempt in range(1, MAX_RETRY + 1):
        try:
            rs = query_func(*args, **kwargs)
            df = result_to_df(rs)
            time.sleep(SLEEP_SECONDS)
            return df
        except Exception as e:  # 网络中断、服务器报错等都在这里处理
            print(f"  第 {attempt} 次失败：{e}")
            if attempt == MAX_RETRY:
                raise
            time.sleep(10 * 3 ** (attempt - 1))  # 依次等 10、30 秒，给服务器缓一缓
            relogin()


def relogin() -> None:
    """扔掉旧连接，重新登录（login 会新建一条 socket 连接）。"""
    try:
        bs.logout()  # 旧连接可能已经断了，退出失败也无所谓
    except Exception:
        pass
    drop_connection()
    try:
        lg = bs.login()
        if lg.error_code != "0":
            # 登录失败不抛异常：之后的请求会失败，由重试和暂停逻辑接手
            print(f"  重新登录失败：{lg.error_msg}")
    except Exception as e:
        print(f"  重新登录失败：{e}")


# ---------------------------------------------------------------------------
# 1. 交易日历
# ---------------------------------------------------------------------------
def download_trade_dates() -> pd.DataFrame:
    path = config.RAW_DIR / "trade_dates.parquet"
    if path.exists():
        return pd.read_parquet(path)
    # 按年分段查询：每段不到 400 行，不会触发翻页，单次请求也更轻
    start_year = int(config.DOWNLOAD_START_DATE[:4])
    end_year = int(config.END_DATE[:4])
    parts = []
    for year in range(start_year, end_year + 1):
        start = max(f"{year}-01-01", config.DOWNLOAD_START_DATE)
        end = min(f"{year}-12-31", config.END_DATE)
        print(f"下载交易日历 {year} ...")
        parts.append(query_with_retry(bs.query_trade_dates, start_date=start, end_date=end))
    df = pd.concat(parts, ignore_index=True)
    save_parquet(df, path)
    return df


def month_end_trading_days(trade_dates: pd.DataFrame) -> list[str]:
    """从交易日历中取出样本区间内每个月的最后一个交易日。"""
    td = trade_dates[trade_dates["is_trading_day"] == "1"].copy()
    td["date"] = pd.to_datetime(td["calendar_date"])
    td = td[(td["date"] >= config.START_DATE) & (td["date"] <= config.END_DATE)]
    # 按"年-月"分组，每组取日期最大的一天，就是该月最后一个交易日
    month_ends = td.groupby(td["date"].dt.to_period("M"))["date"].max()
    return month_ends.dt.strftime("%Y-%m-%d").tolist()


# ---------------------------------------------------------------------------
# 2. 证券基本信息
# ---------------------------------------------------------------------------
def download_stock_basic() -> pd.DataFrame:
    """包含 code, code_name, ipoDate, outDate, type, status。

    clean.py 用 ipoDate 判断"上市满 365 天"。这张表里的 status 是现在的状态，
    只能用 ipoDate/outDate 这类固定日期，不能用它判断历史上某天是否在市。
    """
    path = config.RAW_DIR / "stock_basic.parquet"
    if path.exists():
        return pd.read_parquet(path)
    print("下载证券基本信息 ...")
    df = query_with_retry(bs.query_stock_basic)
    save_parquet(df, path)
    return df


# ---------------------------------------------------------------------------
# 3. 每个月末的在市股票名单
# ---------------------------------------------------------------------------
def download_universe(month_ends: list[str]) -> pd.DataFrame:
    """对每个月末交易日调用 query_all_stock(day)，拼成一张长表。

    为什么不用"今天的股票列表"：2017–2025 年间退市的股票今天已经查不到，
    只用今天的名单等于提前知道了谁会活下来，这就是幸存者偏差。
    按当时的日期取名单，退市股在它还在市的那些月份都会出现。

    每个月存一个小文件，中断后已完成的月份不会重复下载。
    """
    month_dir = config.RAW_DIR / "universe_by_month"
    for i, day in enumerate(month_ends, 1):
        path = month_dir / f"{day}.parquet"
        if path.exists():
            continue
        print(f"在市名单 [{i}/{len(month_ends)}] {day}")
        try:
            df = query_with_retry(bs.query_all_stock, day=day)
        except Exception as e:
            # 某个月一直失败就先跳过，继续下一个月；最后统一检查缺了哪些月
            print(f"  放弃 {day}：{e}")
            continue
        if df.empty:
            # 正常的交易日不应该为空，空的话多半是服务器问题，不保存，下次重试
            print(f"  警告：{day} 返回空名单，跳过，下次运行会重试")
            continue
        df.insert(0, "date", day)
        save_parquet(df, path)

    # 名单缺月份时不能继续：缺的那个月里上市又退市的股票会被漏掉，
    # 那就又回到幸存者偏差了。所以直接停下，让用户重新运行补齐。
    missing = [d for d in month_ends if not (month_dir / f"{d}.parquet").exists()]
    if missing:
        raise SystemExit(
            f"\n还有 {len(missing)} 个月的在市名单没下载成功：{missing}\n"
            "已完成的月份都保存了，过几分钟重新运行本脚本即可补齐。"
        )

    # 合并所有月份，只保留 A 股（去掉指数等）
    files = sorted(month_dir.glob("*.parquet"))
    universe = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    universe = universe[universe["code"].str.startswith(config.A_SHARE_PREFIXES)]
    save_parquet(universe, config.RAW_DIR / "universe.parquet")
    print(f"在市名单：{len(files)} 个月，{universe['code'].nunique()} 只不同的 A 股")
    return universe


# ---------------------------------------------------------------------------
# 4. 每个交易日全市场的日线
# ---------------------------------------------------------------------------
def download_trading_days(trade_dates: pd.DataFrame) -> list[str]:
    """下载区间（含预热期）内的全部交易日。"""
    td = trade_dates[trade_dates["is_trading_day"] == "1"]["calendar_date"]
    td = td[(td >= config.DOWNLOAD_START_DATE) & (td <= config.END_DATE)]
    return sorted(td.tolist())


def download_daily_by_date(days: list[str]) -> list[str]:
    """每个交易日一次请求，拿当天全市场的不复权日线。返回失败的日期列表。

    每天存一个文件，断点续传：已存在的日期直接跳过。
    """
    day_dir = config.RAW_DIR / "daily_by_date"
    todo = [d for d in days if not (day_dir / f"{d}.parquet").exists()]
    print(f"日线：共 {len(days)} 个交易日，已完成 {len(days) - len(todo)}，还剩 {len(todo)}")
    expected_cols = config.DAILY_FIELDS.split(",")
    failed = []
    consecutive_fail = 0  # 连续失败的天数
    t_start = time.time()
    for i, day in enumerate(todo, 1):
        # 连续好几天都失败，多半是断网、电脑睡眠或服务器宕机，而不是这几天的数据有问题。
        # 旧版本这时会一路"放弃"下去，几分钟内把剩下的几千天全部标成失败后退出。
        # 现在先停下来等一会儿再继续，网络恢复后自然接着下。
        if consecutive_fail >= MAX_CONSECUTIVE_FAIL:
            print(f"  连续 {consecutive_fail} 天失败，暂停 {OUTAGE_PAUSE_SECONDS // 60} 分钟等网络恢复 ...")
            time.sleep(OUTAGE_PAUSE_SECONDS)
            relogin()
            consecutive_fail = 0
        t0 = time.time()
        try:
            df = query_with_retry(bs.query_daily_history_k_AStock, date=day)
        except Exception as e:
            # 一天失败不让整个程序停下，记下来最后统一补跑
            print(f"  放弃 {day}：{e}")
            failed.append(day)
            consecutive_fail += 1
            continue
        if df.empty:
            # 交易日不应该为空，空的话多半是服务器问题，不保存，下次重试
            print(f"  警告：{day} 返回 0 行，跳过，下次运行会重试")
            failed.append(day)
            consecutive_fail += 1
            continue
        consecutive_fail = 0
        if list(df.columns) != expected_cols:
            # 字段和 config.DAILY_FIELDS 不一致就停下，免得存下一堆格式不对的文件
            raise RuntimeError(f"{day} 返回的字段和预期不同：{list(df.columns)}")
        save_parquet(df, day_dir / f"{day}.parquet")
        # 按目前的平均速度估算剩余时间
        avg = (time.time() - t_start) / i
        left_h = avg * (len(todo) - i) / 3600
        print(f"日线 [{i}/{len(todo)}] {day}：{len(df)} 行，{time.time() - t0:.0f} 秒，"
              f"预计还要 {left_h:.1f} 小时")
    return failed


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def keep_awake() -> None:
    """Windows 下阻止系统在下载期间自动睡眠（屏幕仍可以关）。

    系统睡眠会断网，BaoStock 连接随之失效。SetThreadExecutionState 告诉 Windows
    "这个程序在干活，别睡"，程序退出后自动失效，不改系统设置。
    注意：笔记本合上盖子仍会按电源设置睡眠，这个管不到。
    """
    if sys.platform == "win32":
        import ctypes
        ES_CONTINUOUS = 0x80000000
        ES_SYSTEM_REQUIRED = 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)


def main() -> None:
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    keep_awake()

    lg = bs.login()
    if lg.error_code != "0":
        raise RuntimeError(f"登录失败：{lg.error_msg}")
    try:  # 无论中间是否报错，finally 都会执行 logout
        trade_dates = download_trade_dates()
        month_ends = month_end_trading_days(trade_dates)
        print(f"样本区间内共 {len(month_ends)} 个月末交易日")

        download_stock_basic()
        download_universe(month_ends)

        days = download_trading_days(trade_dates)
        failed = download_daily_by_date(days)
        # 失败的日期自动补跑几轮，不用人回来手动重新运行
        for round_no in range(1, RETRY_ROUNDS + 1):
            if not failed:
                break
            print(f"\n{len(failed)} 个交易日失败，{OUTAGE_PAUSE_SECONDS // 60} 分钟后第 {round_no} 轮补跑 ...")
            time.sleep(OUTAGE_PAUSE_SECONDS)
            relogin()
            failed = download_daily_by_date(days)  # 已存在的文件会跳过，只补失败的
    finally:
        try:
            bs.logout()
        except Exception:
            pass

    if failed:
        print(f"\n共 {len(failed)} 个交易日失败，重新运行本脚本会只补这些：{failed}")
    else:
        print("\n全部下载完成")


if __name__ == "__main__":
    main()
