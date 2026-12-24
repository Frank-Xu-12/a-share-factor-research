"""把第二阶段结果导出成一份给外部看的 Excel（月度收益底稿 + 公式计算的汇总指标）。

只读 results/stage2/<bench>/ 下 run_stage2.py --phase oos 的输出，不重新计算策略。
蓝字是回测程序输出的原始数据，黑字是 Excel 公式，汇总页的指标全部由月度底稿公式算出，
对方可以自己改公式复核。

用法：python scripts/export_stage2_xlsx.py [--out 路径]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.drawing.image import Image as XLImage
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402

BLUE = Font(color="0000FF")
BOLD = Font(bold=True)
TITLE = Font(bold=True, size=14)
HEAD_FILL = PatternFill("solid", fgColor="DDEBF7")
WRAP = Alignment(wrap_text=True, vertical="center")
PCT = "0.00%"

# 月度底稿的列：(表头, 来源列 或 None=公式, 公式模板)；{r} 为行号，{p} 为上一行
MONTHLY_COLS = [
    ("调仓日", None, None),
    ("持有月份", None, None),
    ("样本", None, None),
    ("组合\n(扣成本)", "net", None),
    ("指数", "index", None),
    ("超额\n=组合−指数", None, "=D{r}-E{r}"),
    ("空单比例\n(持仓 beta)", "hedge_ratio", None),
    ("期货收益\n(空单亏损)", "fut", None),
    ("期货成本\n(开平仓)", "fut_cost", None),
    ("其中：基差成本\n=期货−指数", "basis_cost", None),
    ("对冲(按 beta)\n=组合−比例×(期货+成本)", None, "=D{r}-G{r}*(H{r}+I{r})"),
    ("对冲(1:1)\n=组合−(期货+成本)", None, "=D{r}-(H{r}+I{r})"),
    ("对冲(80% 仓位)\n=0.8×对冲", None, f"={config.STOCK_WEIGHT}*K{{r}}"),
    ("期货来源", "hedge_src", None),
]
# 需要净值和回撤的序列：(名称, 收益列字母)
NAV_SERIES = [("组合", "D"), ("指数", "E"), ("超额", "F"), ("对冲 beta", "K"),
              ("对冲 1:1", "L"), ("对冲 80%", "M")]
FIRST = 6  # 第一行数据（第 5 行是"起点"）


def write_monthly(wb: Workbook, bench: str, m: pd.DataFrame, is_end: pd.Timestamp) -> dict:
    name = config.BENCHMARKS[bench]["name"]
    ws = wb.create_sheet(f"月度_{name}")
    n = len(m)
    last = FIRST + n - 1
    n_is = int((m["date"] <= is_end).sum())
    is_last = FIRST + n_is - 1
    ws["A1"] = f"月度收益与净值：{name} 版本（{m['date'].iloc[0]:%Y-%m} 至 {m['date'].iloc[-1]:%Y-%m} 调仓，共 {n} 个月）"
    ws["A1"].font = TITLE
    ws["A2"] = ("每行 = 调仓日次日按成交均价买入、持有到下一调仓日次日卖出的收益，组合已扣交易成本。"
                "期货收益 = 空单所用合约在同一持有期的涨跌（价格为当天 (开+高+低+收)/4）。"
                "蓝字为回测程序输出，黑字为公式。")
    heads = [h for h, _, _ in MONTHLY_COLS]
    nav0 = len(heads) + 1
    heads += [f"{s}\n净值" for s, _ in NAV_SERIES]
    heads += [f"{s}\n回撤(全样本)" for s, _ in NAV_SERIES]
    heads += [f"{s}\n回撤(样本外)" for s, _ in NAV_SERIES]
    for j, h in enumerate(heads, 1):
        c = ws.cell(4, j, h)
        c.font, c.fill, c.alignment = BOLD, HEAD_FILL, WRAP
    ws.row_dimensions[4].height = 48
    k = len(NAV_SERIES)
    ws.cell(5, 1, "起点")
    for i in range(k):
        ws.cell(5, nav0 + i, 1)
        ws.cell(5, nav0 + k + i, 0)
    for i, row in enumerate(m.itertuples(index=False)):
        r = FIRST + i
        ws.cell(r, 1, row.date.to_pydatetime()).number_format = "yyyy-mm-dd"
        ws.cell(r, 2, str(row.date.to_period("M") + 1))
        ws.cell(r, 3, "样本内" if row.date <= is_end else "样本外")
        for j, (_, src, f) in enumerate(MONTHLY_COLS, 1):
            if j <= 3:
                continue
            if src is not None:
                v = getattr(row, src)
                c = ws.cell(r, j, None if pd.isna(v) else v)
                c.font = BLUE
            else:
                c = ws.cell(r, j, f.format(r=r))
            if src != "hedge_src":
                c.number_format = "0.000" if src == "hedge_ratio" else PCT
        for i2, (_, col) in enumerate(NAV_SERIES):
            nc = get_column_letter(nav0 + i2)
            ws.cell(r, nav0 + i2, f"={nc}{r - 1}*(1+{col}{r})").number_format = "0.0000"
            ws.cell(r, nav0 + k + i2, f"={nc}{r}/MAX({nc}${5}:{nc}{r})-1").number_format = PCT
            if r > is_last:
                ws.cell(r, nav0 + 2 * k + i2,
                        f"={nc}{r}/MAX({nc}${is_last}:{nc}{r})-1").number_format = PCT
    ws.freeze_panes = "D6"
    ws.column_dimensions["A"].width = 12
    for j in range(2, len(heads) + 1):
        ws.column_dimensions[get_column_letter(j)].width = 13
    ws.column_dimensions["N"].width = 18
    return {"sheet": ws.title, "first": FIRST, "is_last": is_last, "last": last, "nav0": nav0, "k": k}


def write_summary(ws, start_row: int, bench: str, info: dict, n_basis: dict) -> int:
    name = config.BENCHMARKS[bench]["name"]
    sh = f"'{info['sheet']}'"
    ws.cell(start_row, 1, f"{name} 版本（{config.BENCHMARKS[bench]['future']} 对冲）").font = BOLD
    heads = ["序列", "区间", "年化收益", "年化波动", "夏普", "最大回撤", "月胜率", "月数"]
    r = start_row + 1
    for j, h in enumerate(heads, 1):
        c = ws.cell(r, j, h)
        c.font, c.fill = BOLD, HEAD_FILL
    labels = {"组合": "组合（纯多头，扣成本）", "指数": f"{name}指数", "超额": "相对指数超额",
              "对冲 beta": "期货对冲（按 beta，主结果）", "对冲 1:1": "期货对冲（1:1）",
              "对冲 80%": "期货对冲（80% 股票仓位折算）"}
    k, nav0 = info["k"], info["nav0"]
    periods = [("样本内", info["first"], info["is_last"], "full"),
               ("样本外", info["is_last"] + 1, info["last"], "oos"),
               ("全样本", info["first"], info["last"], "full")]
    for i, (s, col) in enumerate(NAV_SERIES):
        nc = get_column_letter(nav0 + i)
        ddc = get_column_letter(nav0 + k + i)
        ddo = get_column_letter(nav0 + 2 * k + i)
        for pname, a, b, dd in periods:
            r += 1
            rng = f"{sh}!${col}${a}:${col}${b}"
            ddr = f"{sh}!${ddc if dd == 'full' else ddo}${a}:${ddc if dd == 'full' else ddo}${b}"
            ws.cell(r, 1, labels[s])
            ws.cell(r, 2, pname)
            vals = [f"=({sh}!${nc}${b}/{sh}!${nc}${a - 1})^(12/COUNT({rng}))-1",
                    f"=STDEV({rng})*SQRT(12)",
                    f"=AVERAGE({rng})/STDEV({rng})*SQRT(12)",
                    f"=MIN({ddr})",
                    f'=COUNTIF({rng},">0")/COUNT({rng})',
                    f"=COUNT({rng})"]
            for j, v in enumerate(vals, 3):
                c = ws.cell(r, j, v)
                c.number_format = "0.00" if j == 5 else ("0" if j == 8 else PCT)
    r += 1
    ws.cell(r, 1, "年化基差成本（期货收益 − 指数收益，月均 × 12）")
    a, b = info["first"], info["last"]
    ws.cell(r, 2, "全样本")
    ws.cell(r, 3, f"=AVERAGE({sh}!$J${a}:$J${b})*12").number_format = PCT
    ws.cell(r, 4, n_basis[bench])
    return r + 2


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=config.RESULTS_DIR / "stage2")
    p.add_argument("--out", type=Path, default=config.RESULTS_DIR / "stage2" / "stage2_backtest.xlsx")
    args = p.parse_args(argv)
    is_end = pd.Timestamp(config.IS_END)
    benches = ["zz1000", "zz500"]
    monthly = {b: pd.read_csv(args.results / b / "monthly_oos.csv", parse_dates=["date"],
                              encoding="utf-8-sig") for b in benches}

    wb = Workbook()
    note = wb.active
    note.title = "策略说明"
    summ = wb.create_sheet("汇总")
    year_ws = wb.create_sheet("分年收益")
    exp_ws = wb.create_sheet("稳健性")
    infos = {b: write_monthly(wb, b, monthly[b], is_end) for b in benches}

    # 期货来源说明
    n_basis = {}
    for b in benches:
        vc = monthly[b]["hedge_src"].value_counts()
        n_basis[b] = "；".join(f"{k} {v} 个月" for k, v in vc.items())

    sel = {b: pd.read_json(args.results / b / "selection.json", typ="series") for b in benches}
    m0 = monthly["zz1000"]
    rows = [
        ("策略类型", "指数范围内多因子月度选股 + 股指期货空单对冲（个人研究，非实盘）"),
        ("主版本", "中证1000 范围选股，用中证1000 股指期货（IM）对冲；对照版本：中证500 范围 + IC"),
        ("样本区间", f"{m0['date'].iloc[0]:%Y-%m} 至 {m0['date'].iloc[-1]:%Y-%m} 月末调仓，共 {len(m0)} 个月"),
        ("样本外", f"样本内 = 调仓月 ≤ {is_end:%Y-%m}；之后 {int((m0['date'] > is_end).sum())} 个月为样本外。"
                  "因子取舍在样本内定好并提交到代码仓库后，样本外只运行一次"),
        ("选股范围", "每年 6、12 月末按过去 12 个月平均总市值排名近似指数成分（中证1000 ≈ 第 801–1800 名，"
                    "中证500 ≈ 第 301–800 名），剔除 ST、停牌、上市不满一年、一字涨停、退市整理期、1 元以下"),
        ("因子", "20 日换手率(−)、20 日反转(+)、异常换手率 LSY(−)、20 日波动率(−)、Amihud 非流动性(+)、"
                "EP(+)、BP(+)；方向事先按文献定"),
        ("入选因子", "；".join(f"{config.BENCHMARKS[b]['name']}：{', '.join(sel[b]['selected'])}" for b in benches)
         + "（规则：样本内市值中性后 RankIC 方向一致且 Newey-West t ≥ 2）"),
        ("组合构建", "每月截面缩尾 → 标准化 → 对 ln(流通市值) 取残差 → 再标准化，等权合成，"
                    f"选得分最高的 {config.TOP_N} 只等权持有一个月"),
        ("成交与成本", "月末收盘后出信号，次日按成交均价买卖；股票买卖各 0.1%，卖出另收印花税"
                      "（2023-08-28 起减半）；期货开平仓各 0.02%"),
        ("对冲", "用中金所真实合约日行情，每月持有到期日不早于平仓日的最近合约（含基差收敛和换月）；"
                "空单比例 = 持仓股票过去 250 日对指数 beta 的平均（月均约 0.75）；"
                "IM 上市前（2022-07 前）用同期 IC 合约的基差代理"),
        ("结论", "样本内相对中证1000 超额年化约 7%，但期货贴水年化约 8–9%，对冲后接近 0；"
                "样本外超额与对冲收益均为负。策略未达到夏普 1 以上、回撤 15–20% 以内的目标"),
        ("局限 1", "成分股为市值排名近似，未考虑指数的流动性筛选和缓冲区规则"),
        ("局限 2", "按 beta 定空单比例是在看过样本内 1:1 对冲结果后加入的；样本外仅 23 个月"),
        ("局限 3", "夏普未扣无风险利率；保证金占用只用 80% 仓位折算近似，未模拟追加保证金"),
        ("", ""),
        ("各页", "汇总（由月度底稿公式计算）· 分年收益 · 稳健性（程序输出）· 月度_中证1000 / 月度_中证500（全部底稿）"),
    ]
    note["A1"] = "策略与回测口径说明"
    note["A1"].font = TITLE
    note.cell(3, 1, "项目").font = BOLD
    note.cell(3, 2, "说明").font = BOLD
    for i, (k, v) in enumerate(rows, 4):
        note.cell(i, 1, k).font = BOLD
        note.cell(i, 2, v).alignment = Alignment(wrap_text=True, vertical="top")
    note.column_dimensions["A"].width = 12
    note.column_dimensions["B"].width = 110

    summ["A1"] = "中证1000 / 中证500 范围多因子选股 + 股指期货对冲：回测结果摘要"
    summ["A1"].font = TITLE
    summ["A2"] = "个人研究，非实盘。全部指标由月度底稿页公式计算；年化收益按复利，夏普 = 月均/月标准差 × √12（未扣无风险利率）。"
    r = 4
    for b in benches:
        r = write_summary(summ, r, b, infos[b], n_basis)
    summ.column_dimensions["A"].width = 34
    for j in range(2, 9):
        summ.column_dimensions[get_column_letter(j)].width = 12
    img_path = args.results / "zz1000" / "nav_oos.png"
    if img_path.exists():
        img = XLImage(str(img_path))
        img.width, img.height = 750, 600
        summ.add_image(img, "J4")
        summ["J3"] = "中证1000 版本净值（上：组合与指数；下：对冲后。竖线为样本外起点）"

    year_ws["A1"] = "分年收益（按调仓日所在年份复合；2025 年为 1–10 月调仓）"
    year_ws["A1"].font = TITLE
    r = 3
    for b in benches:
        y = pd.read_csv(args.results / b / "yearly_oos.csv", encoding="utf-8-sig")
        year_ws.cell(r, 1, f"{config.BENCHMARKS[b]['name']} 版本").font = BOLD
        r += 1
        for j, h in enumerate(y.columns, 1):
            c = year_ws.cell(r, j, h)
            c.font, c.fill = BOLD, HEAD_FILL
        for row in y.itertuples(index=False):
            r += 1
            for j, v in enumerate(row, 1):
                c = year_ws.cell(r, j, v)
                if j > 1:
                    c.font, c.number_format = BLUE, PCT
        r += 2
    for j in range(1, 7):
        year_ws.column_dimensions[get_column_letter(j)].width = 16

    exp_ws["A1"] = "稳健性与对照实验（回测程序输出）"
    exp_ws["A1"].font = TITLE
    exp_ws["A2"] = ("“幸存者偏差”一行用 2025 年底的成分股名单回看全部历史，用来说明照今天的名单回测会高估多少，"
                    "不是可用的结果；“因子多看 1 天”用于检查未来函数的影响方向。")
    r = 4
    for b in benches:
        e = pd.read_csv(args.results / b / "experiments_oos.csv", encoding="utf-8-sig")
        exp_ws.cell(r, 1, f"{config.BENCHMARKS[b]['name']} 版本").font = BOLD
        r += 1
        for j, h in enumerate(e.columns, 1):
            c = exp_ws.cell(r, j, h)
            c.font, c.fill, c.alignment = BOLD, HEAD_FILL, WRAP
        for row in e.itertuples(index=False):
            r += 1
            for j, (h, v) in enumerate(zip(e.columns, row), 1):
                c = exp_ws.cell(r, j, None if pd.isna(v) else v)
                if j > 2:
                    c.font = BLUE
                    c.number_format = "0" if h == "月数" else ("0.00" if "夏普" in h else PCT)
        r += 2
    exp_ws.column_dimensions["A"].width = 36
    for j in range(2, 12):
        exp_ws.column_dimensions[get_column_letter(j)].width = 12

    args.out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(args.out)
    print(f"已写出 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
