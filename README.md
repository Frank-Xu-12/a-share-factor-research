# A 股量价因子研究与论文复现

> 个人研究项目，进行中。结果部分待跑出真实数据后填写。

## 项目目标

用 2017–2025 年 A 股日线数据，搭建一套从数据下载、清洗、因子计算到因子评估和分组回测的完整研究流程，重点检查未来函数（look-ahead bias）、时间对齐和幸存者偏差。

- **第一阶段**：20 日反转、20 日换手率两个基准因子；月度 IC / Rank IC、ICIR、t 检验；五分组与多空组合回测（年化收益、夏普比率、最大回撤）；人为引入未来函数做对照实验。
- **第二阶段**：复现 Liu, Stambaugh & Yuan (2019), *Size and Value in China*（JFE）中的异常换手率因子；行业与市值中性化；Fama–MacBeth 截面回归；交易成本敏感性分析。

## 数据与口径

| 项目 | 设定 |
|---|---|
| 数据源 | [BaoStock](http://baostock.com)（免费，无需 Key） |
| 样本区间 | 2017-01-01 至 2025-12-31 |
| 股票池 | 全 A 剔除法：每个调仓日剔除 ST、停牌、上市不满 365 天、一字涨停无法买入的股票；按日取当时在市名单，保留退市股 |
| 调仓 | 月度，月末收盘计算因子，持有下一个月 |
| 复权 | 只下载不复权日线：收益用 close / preclose 计算（等同后复权收益）；市值、涨跌停判断直接用不复权价 |

全部参数见 [`config.py`](config.py)。

## 复现

需要 Python 3.14。

```bash
python3.14 -m venv .venv          # Windows: py -3.14 -m venv .venv
source .venv/bin/activate         # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python src/download.py           # 下载原始数据（BaoStock，约 20 小时，支持断点续传）
python src/quality.py            # 原始数据质量检查 → results/quality/quality_report.md
python tests/test_quality.py     # 用构造数据测试质量检查（不需要网络）
python src/download_shares.py    # 下载季度总股本（BaoStock，十几个小时，支持断点续传）
python src/clean.py              # 清洗 → data/clean/（日线面板、月末股票池、下月收益）+ results/clean/clean_report.md
python tests/test_clean.py       # 用构造数据测试清洗（不需要网络）
python scripts/recheck_days.py 2022-07-20   # 重新下载某天并与已存数据比对
python run_all.py                # 第一阶段：因子 → IC → 分组回测 → 对照实验 → results/stage1/stage1_report.md
python tests/test_stage1.py      # 用构造数据测试因子、IC、回测（含未来函数检查，不需要网络）
```

## 目录结构

```
config.py        参数集中配置
src/             下载、清洗（clean.py）、因子（factors.py）、评估（evaluate.py）、回测（backtest.py）
run_all.py       第一阶段一键运行
docs/            逐段讲解（clean_explained.md、stage1_explained.md）
tests/           测试（构造数据，不依赖网络）
notebooks/       报告与图表
results/         输出的图和表
data/            原始与清洗后数据（不上传，可由代码重新下载）
```

## 结果

待填写。

## 局限

待填写。
