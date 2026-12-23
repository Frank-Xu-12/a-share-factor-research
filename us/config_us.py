"""美股第一轮的全部参数。规则见 us/preregistration.md，跑出结果后不再修改。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT.parent / "data" / "raw" / "us"      # data/ 不进 git
OUT = ROOT.parent / "results" / "us_stage1"

HF_BASE = ("https://huggingface.co/datasets/OpenSourceAP/CrossSection/resolve/"
           "Data-Release-2026.10/")
FILES = {
    "SignalDoc.csv": "SignalDoc.csv",
    "quintiles_vw.parquet": "Portfolios/Full Sets Alt/PredictorAltPorts_QuintilesVW.parquet",
    "Predictors.parquet": "Firm Level Characteristics/Predictors.parquet",
}
FF_URL = ("https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
          "F-F_Research_Data_Factors_CSV.zip")

MAIN = ("2006-01", "2025-12")
RECENT = ("2016-01", "2025-12")

MIN_HISTORY = 60        # 至少多少个月收益历史
VOL_WINDOW = 36         # 估波动率、平均换手的窗口
MOM_WINDOW = 12         # M3 因子动量窗口
MAX_TURNOVER = 0.20     # M2、M3：单边月换手上限
TARGET_VOL = 0.08       # 年化目标波动
MAX_LEVERAGE = 3.0      # 多空各最多几元

COST = 0.0010           # 每成交 1 元的成本
BORROW = 0.005          # 空头年化借券费
COST_GRID = (0.0005, 0.0010, 0.0020)
BORROW_GRID = (0.0025, 0.005, 0.01, 0.03)
TURNOVER_FACTORS = ("std_turn", "ShareVol")
