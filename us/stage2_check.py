"""美股第二轮数据检查（规则第"先做数据检查"节）。只看覆盖率，不算任何因子收益。

用法：python us/stage2_check.py
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config_us as C  # noqa: E402
import stage2_data as S  # noqa: E402
import stage2_factors as F  # noqa: E402

# 已知退市或被收购的大公司，及大致最后交易日
GONE = {"TWTR": "2022-10-27", "ATVI": "2023-10-13", "CELG": "2019-11-20", "AGN": "2020-05-08",
        "RTN": "2020-04-02", "TWX": "2018-06-14", "ESRX": "2018-12-20", "AET": "2018-11-28",
        "MON": "2018-06-06", "RHT": "2019-07-08", "APC": "2019-08-08", "TIF": "2021-01-06",
        "XLNX": "2022-02-11", "ALXN": "2021-07-20", "CERN": "2022-06-07", "VMW": "2023-11-21",
        "SPLK": "2024-03-15", "PXD": "2024-05-02", "SGEN": "2023-12-13", "SIVB": "2023-03-09",
        "FRC": "2023-04-28", "SBNY": "2023-03-10", "LNKD": "2016-12-07", "YHOO": "2017-06-16",
        "EMC": "2016-09-06", "STJ": "2017-01-04", "BCR": "2017-12-28", "JCP": "2020-05-15",
        "HES": "2025-07-17", "ANSS": "2025-07-16"}
NOT_STOCK = (r"ETF|ETN|\bFund|Index|iShares|SPDR|ProShares|Direxion|Invesco|Vanguard|WisdomTree|"
             r"Warrant|\bUnits?\b|Right|Preferred|Depositary|\bADS\b|\bADR\b|Notes|Acquisition")


def main() -> None:
    b = S.load_all()
    price, vol, sh = b["price"], b["volume"], b["shares"]
    days = price.index
    a = pd.read_parquet(C.RAW / "alpaca" / "assets.parquet").drop_duplicates("symbol", keep="first")
    names = a.set_index("symbol")["name"].fillna("")

    ok = {}
    for s, d in GONE.items():
        i = days.searchsorted(pd.Timestamp(d), side="right") - 1
        ok[s] = s in price and price[s].iloc[max(0, i - 3):i + 1].notna().any()
    print(f"① 已知退市股 {sum(ok.values())}/{len(ok)} 有最后行情，其中有总股本的",
          sum(s in sh and sh[s].loc[:d].iloc[-60:].notna().any() for s, d in GONE.items()))

    print("没有行情的：", [k for k, v in ok.items() if not v])
    top_tag = b["events"]["tag"].value_counts(normalize=True).round(3).to_dict()
    print("总股本来源", top_tag, "改代码接上", len(b["joined"]))

    ends = F.month_ends(days)
    ends = ends[ends >= "2017-01-01"]
    dvol = (price * vol).rolling(21, min_periods=15).median().loc[ends]
    stock = [c for c in price.columns if not pd.Series([names.get(c, "")]).str.contains(NOT_STOCK, regex=True)[0]]
    foreign = set(b["foreign"])
    stock = [c for c in stock if c not in foreign]
    last = price.apply(pd.Series.last_valid_index)
    alive = last >= days[-5]
    rows = []
    for t in ends:
        top = dvol.loc[t, stock].nlargest(1500)
        top = top[top > 0].index
        has = sh.loc[t, top].notna()
        al = alive[top]
        rows.append({"date": t, "n": len(top), "覆盖": has.mean(), "在市覆盖": has[al].mean(),
                     "后来退市覆盖": has[~al].mean(), "后来退市占比": (~al).mean()})
    r = pd.DataFrame(rows)
    y = r.groupby(r["date"].dt.year).mean(numeric_only=True).round(3)

    m = pd.DataFrame({"last": last})
    pool_last = m[(sh.notna().sum() > 60) & (last < days[-5])]
    y["当年消失代码数"] = pool_last.groupby(pool_last["last"].dt.year).size()
    print("②③\n", y.to_string())
    t = ends[-1]
    top = dvol.loc[t, stock].nlargest(1500).index
    miss = [c for c in top if pd.isna(sh.loc[t, c])]
    print("最近一月缺总股本的前 40 个：", [(c, names.get(c, "")[:28]) for c in miss[:40]])
    S.OUT.mkdir(parents=True, exist_ok=True)
    y.to_csv(S.OUT / "data_check.csv", encoding="utf-8-sig")

    turn = (vol / sh)
    print("④")
    for s, d in (("AAPL", "2024-06-28"), ("KO", "2023-12-29"), ("TWTR", "2022-06-30"),
                 ("SIVB", "2022-12-30"), ("NVDA", "2024-06-28"), ("TSLA", "2022-12-30"), ("PG", "2024-06-28"), ("BA", "2020-12-31")):
        d = pd.Timestamp(d)
        print(s, d.date(), f"总股本 {sh.loc[d, s] / 1e6:,.0f} 百万，市值 {sh.loc[d, s] * price.loc[d, s] / 1e9:,.0f} 十亿，"
              f"21 日平均换手 {turn[s].loc[:d].tail(21).mean():.2%}")


if __name__ == "__main__":
    main()
