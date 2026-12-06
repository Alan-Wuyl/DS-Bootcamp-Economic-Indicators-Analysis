"""
One-time check of the FROZEN T1 inflation model on Jan-Aug 2026 (run once, 2026-11-28).

The model is NOT refit here. Its parameters are read from
results/review_fixes/T1_frozen_model_2026.json (saved before any 2026 result was computed).
Compared against: persistence (predict no change) and the no-fit inflation rule.
Sep and Oct 2026 are skipped: they need the missing Oct 2025 CPI.

Run:  E:\\Claude\\.venv\\Scripts\\python.exe holdout_2026.py
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import yfinance as yf

HERE = Path(__file__).resolve().parent
RAW_NEW = HERE / "data_snapshot_2026"
RAW_NEW.mkdir(exist_ok=True)
OUT = HERE / "results" / "holdout_2026"
OUT.mkdir(parents=True, exist_ok=True)

# ---- 1. add 2026 Yahoo prices to the old files (old rows are kept as they were)
for name, ticker in {"sp500": "^GSPC", "gold": "GC=F"}.items():
    target = RAW_NEW / f"yahoo_{name}.csv"
    if not target.exists():
        old = pd.read_csv(HERE / "data_snapshot" / f"yahoo_{name}.csv", parse_dates=["Date"])
        new = yf.download(ticker, start="2025-12-01", end="2026-11-01", auto_adjust=False, progress=False)
        new = new["Close"].squeeze().rename("Close").reset_index()
        new["Date"] = pd.to_datetime(new["Date"]).dt.tz_localize(None)
        overlap = old.merge(new, on="Date", suffixes=("_old", "_new"))
        print(f"{name}: overlap days {len(overlap)}, max abs diff {(overlap['Close_old'] - overlap['Close_new']).abs().max():.4f}")
        both = pd.concat([old, new[new["Date"] > old["Date"].max()]], ignore_index=True)
        both.to_csv(target, index=False)
        print(f"{name}: last date {both['Date'].max().date()}, rows added {len(both) - len(old)}")

# ---- 2. same feature code as model_draft.py, extended to Oct 2026
src = (HERE / "model_draft.py").read_text(encoding="utf-8")
head = src.split("# ------------------------------------------------------------------ models")[0]
head = head.replace('LAST_MONTH = "2025-12-31"', 'LAST_MONTH = "2026-10-31"')
head = head.replace('RAW / f"yahoo_{name}.csv"', 'RAW_NEW / f"yahoo_{name}.csv"')
g = {"__file__": str(HERE / "model_draft.py"), "__name__": "head", "RAW_NEW": RAW_NEW}
exec(head, g)
F, ALL, TASKS = g["F"], g["ALL"], g["TASKS"]

frozen = json.loads((HERE / "results" / "review_fixes" / "T1_frozen_model_2026.json").read_text(encoding="utf-8"))
assert frozen["features"] == ALL

df = F.copy()
df["y"] = TASKS["T1_inflation"]["y"]
te = df.loc["2026-01-31":"2026-08-31"]
assert te[ALL + ["y"]].notna().all().all(), te[ALL + ["y"]].isna().sum()

# ---- 3. predictions (frozen model in raw units = exactly the fitted pipeline)
p_model = frozen["raw_intercept"] + sum(c * te[f] for f, c in frozen["raw_coef_nonzero"].items())
p_rule = 2 * te["infl_last"] / 12 - te["base_effect"]
p_base = pd.Series(0.0, index=te.index)
y = te["y"]

table = pd.DataFrame({"actual": y, "frozen_lasso": p_model, "no_fit_rule": p_rule, "persistence": p_base,
                      "oil_%": te["ret_Oil"], "oil_last_%": te["ret_Oil_l1"], "base_effect": te["base_effect"]})
table.index = table.index.strftime("%Y-%m")
res = []
for k in ["persistence", "no_fit_rule", "frozen_lasso"]:
    e = table["actual"] - table[k]
    res.append({"model": k, "RMSE": float(np.sqrt((e ** 2).mean())), "MAE": float(e.abs().mean())})
res = pd.DataFrame(res).set_index("model")
res["skill_vs_persistence_%"] = 100 * (1 - res["RMSE"] / res.loc["persistence", "RMSE"])
res["skill_vs_rule_%"] = 100 * (1 - res["RMSE"] / res.loc["no_fit_rule", "RMSE"])
abs_err = (table[["frozen_lasso", "no_fit_rule", "persistence"]].rsub(table["actual"], axis=0)).abs()
wins = {"lasso_beats_persistence_months": int((abs_err["frozen_lasso"] < abs_err["persistence"]).sum()),
        "lasso_beats_rule_months": int((abs_err["frozen_lasso"] < abs_err["no_fit_rule"]).sum()),
        "rule_beats_persistence_months": int((abs_err["no_fit_rule"] < abs_err["persistence"]).sum()),
        "n_months": len(table)}

table.round(3).to_csv(OUT / "monthly_predictions.csv")
res.round(4).to_csv(OUT / "metrics.csv")
(OUT / "wins.json").write_text(json.dumps(wins, indent=2), encoding="utf-8")
print("\nper month (percentage points of inflation):")
print(table.round(3).to_string())
print("\nmetrics:")
print(res.round(3).to_string())
print("\nmonth-by-month wins:", wins)
