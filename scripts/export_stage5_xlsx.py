"""把第五轮选定的 A3 版本导出成一份给外部看的 Excel（月度底稿 + 公式计算的指标）。

只读 results/stage5/ 和 results/stage3/ 里已提交的输出，不重新计算策略。
蓝字是回测程序输出的原始数据，黑字是 Excel 公式，对方可以自己改公式复核。

用法：python scripts/export_stage5_xlsx.py [--out 路径]
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.chart import LineChart, Reference
from openpyxl.styles import Alignment
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import config  # noqa: E402
from export_stage2_xlsx import BLUE, BOLD, HEAD_FILL, PCT, TITLE, WRAP  # noqa: E402

# 月度页里的收益列：(表头, 列字母)
SERIES = [("策略 A3\n（股票用选股组合）", "C"), ("对照 A1\n（股票用中证1000 指数）", "D"),
          ("中证1000 指数", "E")]
FIRST = 6                     # 第一行数据，第 5 行是起点
LEG_COLS = {"bond": "国债", "gold": "黄金", "commodity": "商品", "equity": "股票"}
PREFIX = "第二阶段原版（对照）|"


def load() -> tuple[pd.DataFrame, pd.DataFrame, float]:
    read = dict(encoding="utf-8-sig", index_col=0, parse_dates=True)
    m = pd.read_csv(config.RESULTS_DIR / "stage5" / "monthly_dev.csv", **read)
    w = pd.read_csv(config.RESULTS_DIR / "stage5" / "weights.csv", **read)
    s3 = pd.read_csv(config.RESULTS_DIR / "stage3" / "monthly_dev.csv", **read)
    index = s3[PREFIX + "组合净"] - s3[PREFIX + "超额"]
    out = pd.DataFrame({"A3": m["A3"], "A1": m["A1"], "index": index})
    if out.isna().any().any() or not out.index.equals(w.index):
        raise SystemExit("月度收益、指数和权重的月份对不上")
    # 无风险利率的月度序列没有提交到仓库，用报告里的夏普反推平均值：夏普 = (月均×12 − rf) / 年化波动
    log = pd.read_csv(config.RESULTS_DIR / "stage5" / "log.csv", encoding="utf-8-sig")
    rf = []
    for key, name in (("A1", "风险平价，股票=指数"), ("A3", "风险平价，股票=选股组合")):
        sharpe = float(log.loc[log["版本"] == name, "夏普"].iloc[0])
        rf.append(out[key].mean() * 12 - sharpe * out[key].std() * 12 ** 0.5)
    if abs(rf[0] - rf[1]) > 5e-4:
        raise SystemExit(f"两个版本反推的无风险利率不一致：{rf}")
    return out, w, round(rf[1], 4)


def head(ws, row: int, names) -> None:
    for j, h in enumerate(names, 1):
        c = ws.cell(row, j, h)
        c.font, c.fill, c.alignment = BOLD, HEAD_FILL, WRAP


def write_monthly(ws, m: pd.DataFrame, w: pd.DataFrame) -> int:
    ws["A1"] = "月度收益、净值和权重"
    ws["A1"].font = TITLE
    ws["A2"] = "每行是调仓日次日到下一调仓日次日的收益，已扣交易成本。蓝字是回测程序输出，黑字是公式。"
    head(ws, 4, ["调仓日", "持有月份"] + [n for n, _ in SERIES]
         + [f"{n.split(chr(10))[0]}\n净值" for n, _ in SERIES]
         + [f"{n.split(chr(10))[0]}\n回撤" for n, _ in SERIES]
         + [f"{v}\n权重" for v in LEG_COLS.values()] + ["权重合计"])
    ws.row_dimensions[4].height = 48
    ws.cell(5, 1, "起点")
    for j in range(6, 9):
        ws.cell(5, j, 1).number_format = "0.0000"
        ws.cell(5, j + 3, 0).number_format = PCT
    for i, t in enumerate(m.index):
        r = FIRST + i
        ws.cell(r, 1, t.to_pydatetime()).number_format = "yyyy-mm-dd"
        ws.cell(r, 2, str(t.to_period("M") + 1))
        for j, col in enumerate(["A3", "A1", "index"], 3):
            c = ws.cell(r, j, float(m.at[t, col]))
            c.font, c.number_format = BLUE, PCT
            n = get_column_letter(j + 3)
            ws.cell(r, j + 3, f"={n}{r - 1}*(1+{get_column_letter(j)}{r})").number_format = "0.0000"
            ws.cell(r, j + 6, f"={n}{r}/MAX({n}$5:{n}{r})-1").number_format = PCT
        for j, col in enumerate(LEG_COLS, 12):
            c = ws.cell(r, j, float(w.at[t, col]))
            c.font, c.number_format = BLUE, "0.0%"
        ws.cell(r, 16, f"=SUM(L{r}:O{r})").number_format = "0.0%"
    ws.freeze_panes = "C6"
    for j in range(1, 17):
        ws.column_dimensions[get_column_letter(j)].width = 13
    return FIRST + len(m) - 1


def write_summary(ws, m: pd.DataFrame, last: int, rf: float) -> None:
    ws["A1"] = "低回撤多资产策略：回测指标"
    ws["A1"].font = TITLE
    ws["A2"] = "个人研究，非实盘。除无风险利率外，全部由“月度”页的公式计算。"
    ws["A4"], ws["B4"] = "一年期国债利率平均值", rf
    ws["B4"].font, ws["B4"].number_format = BLUE, PCT
    ws["C4"] = "回测期平均值，由报告中的夏普反推；算夏普时使用"
    head(ws, 6, ["指标"] + [n for n, _ in SERIES])
    ws.row_dimensions[6].height = 36
    rows = [("年化收益（复利）", "=月度!{n}{b}^(12/COUNT({r}))-1", PCT),
            ("年化波动", "=STDEV({r})*SQRT(12)", PCT),
            ("夏普（扣无风险利率）", "=(AVERAGE({r})*12-$B$4)/(STDEV({r})*SQRT(12))", "0.00"),
            ("最大回撤（按月）", "=MIN(月度!{d}{a}:{d}{b})", PCT),
            ("上涨月份占比", '=COUNTIF({r},">0")/COUNT({r})', PCT),
            ("最差一个月", "=MIN({r})", PCT),
            ("月数", "=COUNT({r})", "0")]
    for i, (name, f, fmt) in enumerate(rows, 7):
        ws.cell(i, 1, name)
        for j, (_, col) in enumerate(SERIES, 2):
            nav, dd = get_column_letter(j + 4), get_column_letter(j + 7)
            ws.cell(i, j, f.format(r=f"月度!{col}{FIRST}:{col}{last}", n=nav, d=dd, a=FIRST, b=last)
                    ).number_format = fmt
    ws.cell(16, 1, "分年收益（按持有月份）").font = BOLD
    head(ws, 17, ["年份"] + [n for n, _ in SERIES])
    ws.row_dimensions[17].height = 36
    years = (m.index.to_period("M") + 1).year
    for i, y in enumerate(sorted(set(years)), 18):
        k = [FIRST + p for p, v in enumerate(years) if v == y]
        ws.cell(i, 1, f"{y}（{len(k)} 个月）" if len(k) < 12 else str(y))
        for j in range(2, 5):
            n = get_column_letter(j + 4)
            ws.cell(i, j, f"=月度!{n}{k[-1]}/月度!{n}{k[0] - 1}-1").number_format = PCT
    ws.column_dimensions["A"].width = 26
    for c in "BCD":
        ws.column_dimensions[c].width = 28
    ch = LineChart()
    ch.title, ch.height, ch.width = "策略 A3 净值（起点 = 1）", 9, 18
    ch.add_data(Reference(ws.parent["月度"], min_col=6, min_row=5, max_row=last), titles_from_data=False)
    ch.set_categories(Reference(ws.parent["月度"], min_col=2, min_row=5, max_row=last))
    ch.legend = None
    ch.y_axis.scaling.min, ch.y_axis.number_format = 0.9, "0.0"
    ch.x_axis.tickLblSkip, ch.x_axis.delete, ch.y_axis.delete = 12, False, False
    ch.series[0].smooth = False
    ws.add_chart(ch, "F4")


def write_scenario(ws) -> None:
    """报告里的收益来源和国债 1.5% 情景，数字直接读报告的表格。"""
    text = (config.RESULTS_DIR / "stage5" / "stage5_dev_report.md").read_text(encoding="utf-8")
    ws["A1"] = "收益来源与国债收益下调情景（回测程序输出）"
    ws["A1"].font = TITLE
    r = 3
    for title, note in (("A1 的收益从哪里来", "A1 与策略 A3 权重相同，只有股票部分不同；单利平均"),
                        ("贴水和选股各贡献多少", "A3 − A1 是选股比指数每年多赚的部分；A2 是股票部分改用 IM 期货多头的对照版本"),
                        ("国债平均收益改成每年 1.5% 之后", "只下调国债平均收益，其他资产不变；夏普未扣无风险利率")):
        block = re.search(rf"## {re.escape(title)}\n(.*?)(?=\n## |\Z)", text, re.S).group(1)
        table = [[c.strip() for c in ln.strip("|").split("|")] for ln in block.splitlines() if ln.startswith("|")]
        ws.cell(r, 1, title).font = BOLD
        ws.cell(r, 2, note)
        head(ws, r + 1, table[0])
        for row in table[2:]:
            r += 1
            for j, v in enumerate(row, 1):
                pct = re.fullmatch(r"-?[\d.]+%", v)
                num = float(v[:-1]) / 100 if pct else float(v) if re.fullmatch(r"-?\d+\.\d+", v) else v
                c = ws.cell(r + 1, j, num)
                if not isinstance(num, str):
                    c.font, c.number_format = BLUE, PCT if pct else "0.00"
        r += 4
    ws.column_dimensions["A"].width = 32
    for c in "BCDEF":
        ws.column_dimensions[c].width = 24


def recalc(path: Path) -> None:
    """用 LibreOffice 重算一遍再存回，公式带上结果，手机预览也能看到数字。没装就跳过。"""
    exe = shutil.which("soffice")
    if exe is None:
        print("没有 LibreOffice，公式结果要用 Excel 打开后才会显示")
        return
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([exe, "--headless", "--convert-to", "xlsx", "--outdir", tmp, str(path)],
                       check=True, capture_output=True)
        shutil.copyfile(Path(tmp) / path.name, path)


NOTES = [
    ("策略", "国债、黄金、商品期货、股票四类资产按风险均分，每月调仓，不加杠杆，不做空个股"),
    ("国债", "中债-7-10年期国债指数（含票息）。指数不能直接买，实盘要换成国债 ETF 或现券"),
    ("黄金", "华安黄金 ETF（518880）"),
    ("商品", "豆粕、铜、PTA 三个期货品种等权，用真实合约，每次换到持仓量最大的合约"),
    ("股票", "中证1000 市值范围内按 7 个因子选 100 只，市值中性、等权。成分股按市值排名近似"),
    ("权重", "每月最后一个交易日，用过去 252 个交易日的日收益协方差，算出风险贡献相等的权重，次日调仓"),
    ("成本（单边）", "股票 0.1%，卖出另加印花税；国债、黄金、商品期货 0.02%。期货保证金以外的资金按收益 0 计"),
    ("局限 1", "没有真正的样本外：这段行情在研究中反复用过，本轮共比较了 6 个版本，历史夏普可能偏高"),
    ("局限 2", "收益一半以上来自国债。国债收益按每年 1.5% 估算时，年化约 3.5%，见“收益来源与情景”页"),
    ("局限 3", "只有 106 个月，夏普的标准误约 0.35；回撤按月计算，按日计算会略深"),
]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=config.RESULTS_DIR / "stage5" / "stage5_backtest.xlsx")
    args = p.parse_args(argv)
    m, w, rf = load()
    wb = Workbook()
    summ = wb.active
    summ.title = "指标"
    monthly, scen, note = (wb.create_sheet(n) for n in ("月度", "收益来源与情景", "说明"))
    last = write_monthly(monthly, m, w)
    write_summary(summ, m, last, rf)
    write_scenario(scen)
    note["A1"] = "策略与回测口径"
    note["A1"].font = TITLE
    for i, (k, v) in enumerate(NOTES, 3):
        note.cell(i, 1, k).font = BOLD
        note.cell(i, 2, v).alignment = Alignment(wrap_text=True, vertical="top")
    note.column_dimensions["A"].width = 14
    note.column_dimensions["B"].width = 100
    args.out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(args.out)
    recalc(args.out)
    print(f"已写入 {args.out}，{len(m)} 个月，反推的无风险利率 {rf:.2%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
