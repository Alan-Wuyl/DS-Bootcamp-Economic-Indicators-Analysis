"""
Follow-up checks after the cross-review (2026-11-28).

  A. Out-of-sample permutation importance for the chosen T1 Lasso:
     each year is scored only by the model refit that January, which never saw that year.
  B. T2 gradient boosting with and without training rows whose target window touches 2020.
  C. Freeze the T1 Lasso that would be used for 2026 (refit in Jan 2026) and record it,
     and check which 2026 months can even be computed. No 2026 values or errors are printed.

Reuses the data and feature code at the top of model_draft.py (everything before the models section).
Run:  E:\\Claude\\.venv\\Scripts\\python.exe review_fixes.py
"""
from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Lasso
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "review_fixes"
OUT.mkdir(parents=True, exist_ok=True)

src = (HERE / "model_draft.py").read_text(encoding="utf-8")
g = {"__file__": str(HERE / "model_draft.py"), "__name__": "head"}
exec(src.split("# ------------------------------------------------------------------ models")[0], g)
F, ALL, TASKS, fred = g["F"], g["ALL"], g["TASKS"], g["fred"]

LASSO_ALPHA = 0.1468   # chosen on 2015-2019 validation in model_draft.py


def lasso():
    return make_pipeline(StandardScaler(), Lasso(alpha=LASSO_ALPHA, max_iter=50000))


def task_frame(name):
    df = F.copy()
    df["y"] = TASKS[name]["y"]
    return df.dropna(subset=ALL + ["y"])


def known_until(year, h):
    return pd.Timestamp(f"{year}-01-01") - pd.offsets.MonthEnd(1) - pd.offsets.MonthEnd(h)


def rmse(e):
    return float(np.sqrt(np.mean(np.square(e))))


# ------------------------------------------------------------------ A. out-of-sample importance
df1 = task_frame("T1_inflation")
rng = np.random.default_rng(0)
REPEATS = 30
coef_rows, imp_rows = [], []
for period, (y0, y1) in {"valid_2015_2019": (2015, 2019), "test_2020_2025": (2020, 2025)}.items():
    fits = {}
    for year in range(y0, y1 + 1):
        tr = df1[df1.index <= known_until(year, 1)]
        te = df1[df1.index.year == year]
        m = lasso().fit(tr[ALL], tr["y"])
        fits[year] = (m, te)
        raw = m[-1].coef_ / m[0].scale_
        coef_rows.append({"refit_year": year, "train_last_row": tr.index.max().date(), "n_train": len(tr),
                          **{f: round(float(c), 4) for f, c in zip(ALL, raw)}})
    y_all = pd.concat([te["y"] for _, te in fits.values()])
    p_all = pd.concat([pd.Series(m.predict(te[ALL]), te.index) for m, te in fits.values()])
    base = rmse(y_all - p_all)
    for f in ALL:
        incs = []
        for _ in range(REPEATS):
            preds = []
            for m, te in fits.values():
                X = te[ALL].copy()
                X[f] = rng.permutation(X[f].values)      # shuffle inside the unseen year only
                preds.append(pd.Series(m.predict(X), te.index))
            incs.append(rmse(y_all - pd.concat(preds)) - base)
        imp_rows.append({"period": period, "feature": f, "rmse_increase_mean": np.mean(incs),
                         "rmse_increase_sd": np.std(incs), "model_rmse": base})
imp = pd.DataFrame(imp_rows)
imp.to_csv(OUT / "T1_lasso_oos_permutation_importance.csv", index=False)
coefs = pd.DataFrame(coef_rows)
coefs.to_csv(OUT / "T1_lasso_raw_coefficients_by_refit_year.csv", index=False)
print("A. T1 Lasso, out-of-sample permutation importance (RMSE increase, nonzero only)")
for period, d in imp.groupby("period"):
    d = d[d["rmse_increase_mean"].abs() > 1e-9].sort_values("rmse_increase_mean", ascending=False)
    print(f"  {period}: model RMSE {d['model_rmse'].iloc[0]:.4f}")
    print(d[["feature", "rmse_increase_mean", "rmse_increase_sd"]].round(4).to_string(index=False))
nz = coefs.set_index("refit_year")[ALL]
nz = nz.loc[:, (nz.abs() > 0).any()]
print("  raw coefficients by refit year (only features ever nonzero):")
print(nz.to_string())

# ------------------------------------------------------------------ B. T2 pandemic sensitivity
df2 = task_frame("T2_unemployment")
h2 = 3


def touches_2020(idx, lo, hi):
    """True if any month in [t+lo, t+hi] is in 2020."""
    return pd.Series([any((t + pd.offsets.MonthEnd(k)).year == 2020 if k else t.year == 2020
                          for k in range(lo, hi + 1)) for t in idx], index=idx)


def gb():
    return GradientBoostingRegressor(max_depth=1, n_estimators=400, learning_rate=0.02,
                                     subsample=0.8, random_state=42)


res = []
for label, (lo, hi) in {"window t-1..t+3": (-1, 3), "window t..t+3": (0, 3)}.items():
    covid_row = touches_2020(df2.index, lo, hi)
    preds = {"with 2020 rows": [], "without 2020 rows": []}
    for year in range(2020, 2026):
        te = df2[df2.index.year == year]
        tr_all = df2[df2.index <= known_until(year, h2)]
        for k, tr in {"with 2020 rows": tr_all, "without 2020 rows": tr_all[~covid_row[tr_all.index]]}.items():
            preds[k].append(pd.Series(gb().fit(tr[ALL], tr["y"]).predict(te[ALL]), te.index))
    eval_idx = df2.index[(df2.index.year >= 2020) & ~covid_row]
    y = df2.loc[eval_idx, "y"]
    row = {"definition": label, "n_eval_months": len(y),
           "baseline_RMSE": rmse(y), "baseline_MAE": float(y.abs().mean())}
    for k, p in preds.items():
        p = pd.concat(p).loc[eval_idx]
        row[f"GB {k} RMSE"] = rmse(y - p)
        row[f"GB {k} MAE"] = float((y - p).abs().mean())
    res.append(row)
t2 = pd.DataFrame(res)
t2.to_csv(OUT / "T2_gb_pandemic_sensitivity.csv", index=False)
print("\nB. T2 gradient boosting, eval on test months whose target window avoids 2020")
print(t2.round(3).T.to_string())

# ------------------------------------------------------------------ C. freeze the 2026 model
tr = df1[df1.index <= known_until(2026, 1)]
m = lasso().fit(tr[ALL], tr["y"])
raw = m[-1].coef_ / m[0].scale_
frozen = {
    "frozen_on": "2026-11-28",
    "model": "StandardScaler + Lasso", "alpha": LASSO_ALPHA, "features": ALL,
    "train_rows": len(tr), "train_first_row": str(tr.index.min().date()), "train_last_row": str(tr.index.max().date()),
    "note_last_row": "row t = forecast month; its target is inflation(t+1) - inflation(t-1)",
    "scaler_mean": dict(zip(ALL, np.round(m[0].mean_, 6).tolist())),
    "scaler_scale": dict(zip(ALL, np.round(m[0].scale_, 6).tolist())),
    "std_coef": dict(zip(ALL, np.round(m[-1].coef_, 6).tolist())),
    "raw_coef_nonzero": {f: round(float(c), 6) for f, c in zip(ALL, raw) if abs(c) > 1e-12},
    "raw_intercept": round(float(m[-1].intercept_ - (raw * m[0].mean_).sum()), 6),
}
(OUT / "T1_frozen_model_2026.json").write_text(json.dumps(frozen, indent=2), encoding="utf-8")
print("\nC. frozen 2026 T1 Lasso:", {k: frozen[k] for k in
      ["train_rows", "train_first_row", "train_last_row", "raw_coef_nonzero", "raw_intercept"]})

# Which 2026 forecast months are computable? Only NaN checks on raw CPI; no values printed.
cpi_raw = fred("CPIAUCSL")
cpi_raw.index = cpi_raw.index + pd.offsets.MonthEnd(0)
have = cpi_raw.notna()
print("  CPI months missing since 2024:", [d.strftime("%Y-%m") for d in have.index[(~have) & (have.index >= "2024-01-01")]])
print("  last CPI month in snapshot:", cpi_raw.dropna().index.max().strftime("%Y-%m"))
rows = []
for t in pd.date_range("2026-01-31", "2026-10-31", freq="ME"):
    need_base = [t - pd.offsets.MonthEnd(k) for k in (13, 12, 11)]     # mom(t-12), mom(t-11)
    need_y = [t + pd.offsets.MonthEnd(1), t + pd.offsets.MonthEnd(1) - pd.offsets.MonthEnd(12),
              t - pd.offsets.MonthEnd(1), t - pd.offsets.MonthEnd(13)]
    ok = lambda ds: all(bool(have.get(d, False)) for d in ds)
    rows.append({"forecast_month": t.strftime("%Y-%m"), "base_effect_ok": ok(need_base), "target_ok": ok(need_y)})
avail = pd.DataFrame(rows)
avail.to_csv(OUT / "T1_2026_month_availability.csv", index=False)
print(avail.to_string(index=False))
print("saved to", OUT)
