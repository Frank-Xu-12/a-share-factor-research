"""第四轮：机器学习选股的训练、预测和取舍。规则见 docs/stage4_preregistration.md。

按时间向前滚动：每年第一个信号日 s 训练一次，只用 s 当天已经知道结果的样本
（卖出日 <= s），然后预测当年每个月。预测某个月时，模型没有见过那个月及之后的任何收益。
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
import evaluate  # noqa: E402

FEATURES = list(config.ML_FEATURES)


# ---------------------------------------------------------------------------
# 1. 特征与预测目标的截面处理
# ---------------------------------------------------------------------------
def rank_features(panel: pd.DataFrame, features=None) -> pd.DataFrame:
    """每个月把特征换算成截面排名，范围 −0.5 到 0.5；缺失填 0（当作排在中间）。"""
    f = list(features or FEATURES)
    g = panel.groupby("date")[f]
    r = (g.rank() - 0.5) / g.transform("count") - 0.5
    return r.fillna(0.0).astype("float64")


def make_label(panel: pd.DataFrame, ret_col: str = config.MAIN_RET) -> pd.Series:
    """每个月的下月收益缩尾后标准化。次日买不进的股票收益缺失，不参与训练。"""
    def one(s):
        w = evaluate.winsorize(s, config.ML_LABEL_WINSOR)
        return (w - w.mean()) / w.std(ddof=1)
    return panel.groupby("date")[ret_col].transform(one)


# ---------------------------------------------------------------------------
# 2. 训练样本的时间切分
# ---------------------------------------------------------------------------
def split_months(panel: pd.DataFrame, s: pd.Timestamp):
    """返回 (训练行, 验证行) 两个布尔序列。

    可用样本 = 收益不缺失且卖出日 <= s。停牌导致卖出顺延到 s 之后的个别股票因此也会排除。
    可用月份里最后 ML_VALID_MONTHS 个月作验证，其余训练。
    """
    has = panel[config.MAIN_RET].notna()
    ok = has & (panel["sell_date"] <= s)
    # 每月截面里过半数股票都已卖出的月份才算可用，避免只剩几只股票的残月
    share = ok.groupby(panel["date"]).sum() / has.groupby(panel["date"]).sum()
    months = share.index[share > 0.5].sort_values()
    if len(months) <= config.ML_VALID_MONTHS:
        raise ValueError(f"{s:%Y-%m-%d} 可用的训练月份只有 {len(months)} 个")
    cut = months[-config.ML_VALID_MONTHS]
    ok &= panel["date"].isin(months)
    return ok & (panel["date"] < cut), ok & (panel["date"] >= cut)


# ---------------------------------------------------------------------------
# 3. 模型
# ---------------------------------------------------------------------------
def fit_linear(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """最小二乘，第一个系数是截距。"""
    return np.linalg.lstsq(np.column_stack([np.ones(len(x)), x]), y, rcond=None)[0]


def fit_lgb(xt, yt, xv, yv, seed: int, params=None):
    import lightgbm as lgb
    p = {**config.ML_LGB_PARAMS, **(params or {}), "seed": seed, "deterministic": True,
         "force_row_wise": True, "verbosity": -1}
    dt = lgb.Dataset(xt, label=yt, feature_name=FEATURES)
    return lgb.train(p, dt, num_boost_round=config.ML_LGB_ROUNDS,
                     valid_sets=[lgb.Dataset(xv, label=yv, reference=dt)],
                     callbacks=[lgb.early_stopping(config.ML_LGB_EARLY_STOP, verbose=False)])


def walk_forward(panel: pd.DataFrame, ranked: pd.DataFrame, lgb_params=None):
    """panel：date、code、sell_date、下月收益；ranked：同索引的特征排名。
    预测目标每次训练时重新算，截面均值和标准差只用当时已知结果的股票。

    返回 (预测表, 训练记录, 特征重要性)。预测表列 L、G、E，测试年之前为缺失。
    """
    x = ranked[FEATURES].to_numpy()
    year = panel["date"].dt.year
    pred = pd.DataFrame(np.nan, index=panel.index, columns=["L", "G"])
    info, imp = [], []
    for yr in range(config.ML_FIRST_TEST_YEAR, int(year.max()) + 1):
        test = (year == yr).to_numpy()
        s = panel.loc[test, "date"].min()
        tr, va = (m.to_numpy() for m in split_months(panel, s))
        fit = tr | va
        y = make_label(panel[fit]).reindex(panel.index).to_numpy()
        coef = fit_linear(x[fit], y[fit])
        pred.loc[test, "L"] = coef[0] + x[test] @ coef[1:]
        models = [fit_lgb(x[tr], y[tr], x[va], y[va], k, lgb_params) for k in config.ML_SEEDS]
        pred.loc[test, "G"] = np.mean([m.predict(x[test]) for m in models], axis=0)
        info.append({"测试年": yr, "训练日": s, "训练起": panel.loc[tr, "date"].min(),
                     "训练止": panel.loc[tr, "date"].max(), "验证止": panel.loc[va, "date"].max(),
                     "最晚卖出日": panel.loc[fit, "sell_date"].max(), "训练行数": int(tr.sum()),
                     "验证行数": int(va.sum()),
                     "平均树数": float(np.mean([m.best_iteration for m in models]))})
        gain = np.mean([m.feature_importance("gain") for m in models], axis=0)
        imp.append(pd.DataFrame({"测试年": yr, "特征": FEATURES, "线性系数": coef[1:],
                                 "LightGBM增益占比": gain / gain.sum() if gain.sum() > 0 else 0.0}))
    r = pred.groupby(panel["date"]).rank(pct=True)
    pred["E"] = r[["L", "G"]].mean(axis=1, skipna=False)
    return pred, pd.DataFrame(info), pd.concat(imp, ignore_index=True)


# ---------------------------------------------------------------------------
# 4. 取舍
# ---------------------------------------------------------------------------
def choose(perf: pd.DataFrame) -> str:
    """perf：索引 base、L、G、E，列 超额夏普、差值t。按登记的规则返回选中的版本。"""
    c = perf.drop(index="base")
    ok = c[(c["超额夏普"] >= perf.loc["base", "超额夏普"] + config.ML_MIN_SHARPE_GAIN)
           & (c["差值t"] >= config.ML_MIN_DIFF_T)]
    if ok.empty:
        return "base"
    best = ok["超额夏普"].idxmax()
    if "L" in ok.index and ok.loc[best, "超额夏普"] < ok.loc["L", "超额夏普"] + config.ML_MIN_SHARPE_GAIN:
        return "L"
    return best
