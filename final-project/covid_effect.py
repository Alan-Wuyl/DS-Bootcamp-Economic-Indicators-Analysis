"""
How the 2020 pandemic months affect the data and the models (2026-11-28).
Uses only data up to 2025-12 (nothing from 2026).
Run:  E:\\Claude\\.venv\\Scripts\\python.exe covid_effect.py
"""
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
src = (HERE / "model_draft.py").read_text(encoding="utf-8")
g = {"__file__": str(HERE / "model_draft.py"), "__name__": "head"}
exec(src.split("# ------------------------------------------------------------------ models")[0], g)
F, M, ALL, TASKS = g["F"], g["M"], g["ALL"], g["TASKS"]

# 1. How extreme were 2020 months compared with normal months (z-score = how many standard deviations)
pre = M[M.index < "2020-01-01"]
cols = {"unemployment change (pp)": M["unrate"].diff(), "oil return %": M["ret_Oil"], "S&P return %": M["ret_SP500"],
        "inflation change (pp)": M["infl"].diff()}
print("1. Most extreme month 2000-2025, and normal-month spread (2000-2019)")
for k, s in cols.items():
    sd = s[s.index < "2020-01-01"].std()
    d = s.abs().idxmax()
    print(f"  {k:28s} normal sd {sd:6.2f} | most extreme {d:%Y-%m}: {s[d]:8.2f}  (= {s[d] / sd:5.1f} sd)")

# 2. T2 target: how extreme are the training rows whose window touches 2020
df2 = F.copy(); df2["y"] = TASKS["T2_unemployment"]["y"]; df2 = df2.dropna(subset=ALL + ["y"])
print("\n2. T2 target y = unemployment(t+3) - unemployment(t-1)")
print("  normal rows (<2019-10) sd:", round(df2.loc[:"2019-09-30", "y"].std(), 3))
print("  rows 2019-10..2020-12:", df2.loc["2019-10-31":"2020-12-31", "y"].round(2).to_dict())

# 3. What gradient boosting learns with and without pandemic rows: predictions for 2021-2022
def gb():
    return GradientBoostingRegressor(max_depth=1, n_estimators=400, learning_rate=0.02, subsample=0.8, random_state=42)

cut = pd.Timestamp("2020-12-31") - pd.offsets.MonthEnd(3)      # refit Jan 2021 (known rows)
tr = df2[df2.index <= cut]
covid = tr.index >= "2019-10-31"                                   # windows that touch 2020
te = df2.loc["2021-01-31":"2022-12-31"]
m1 = gb().fit(tr[ALL], tr["y"]); m0 = gb().fit(tr[ALL][~covid], tr["y"][~covid])
out = pd.DataFrame({"actual": te["y"], "GB with 2020": m1.predict(te[ALL]), "GB without 2020": m0.predict(te[ALL]),
                    "unrate_chg3_last": te["unrate_chg3_last"]})
print("\n3. T2 predictions in 2021-2022 (refit Jan 2021):")
print(out.round(2).to_string())
imp = pd.DataFrame({"with 2020": m1.feature_importances_, "without 2020": m0.feature_importances_}, index=ALL)
print("  tree split importance (top 4 each):")
print(imp.sort_values("with 2020", ascending=False).head(4).round(3).to_string())
print(imp.sort_values("without 2020", ascending=False).head(4).round(3).to_string())

# 4. EDA-style correlation: oil return (t) vs unemployment change (t+k), with and without 2020
oil, du = M["ret_Oil"], M["unrate"].diff()
print("\n4. corr(oil return t, unemployment change t+k):")
for k in [0, 1, 2]:
    a = pd.concat([oil, du.shift(-k)], axis=1).dropna()
    b = a[(a.index.year != 2020) & ((a.index + pd.offsets.MonthEnd(k)).year != 2020)]
    print(f"  k={k}: all {a.corr().iloc[0, 1]:+.3f} (n={len(a)}) | without 2020 {b.corr().iloc[0, 1]:+.3f} (n={len(b)})")
print("  April 2020: oil return", round(oil["2020-04-30"], 1), "% , unemployment change", du["2020-04-30"])
