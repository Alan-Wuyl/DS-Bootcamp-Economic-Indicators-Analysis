"""
Exploration round 2 (2026-11-28): hypothesis-driven feature combinations, using the EDA findings.

HONESTY NOTE
  - 2020-2025 has already been looked at, and Jan-Aug 2026 was used once for the frozen model.
    So nothing here can be "confirmed" on untouched data. Results are EXPLORATORY.
  - Every combination is written down below BEFORE running. Models are ranked on 2015-2019
    validation only; test numbers are reported for all of them, not only the good ones.
  - Data used: up to 2025-12 only (no 2026).

Ideas tested (from the EDA and the first modeling round):
  T1 inflation   : oil leads inflation by ~1 month (the only EDA finding that survived the strict check).
                   New: recent CPI pace (last 3 monthly prints) instead of "last year's average month",
                   oil ups vs downs separately, dollar (EURUSD), gold.
  T2 unemployment: S&P leads unemployment by 2-4 months (weak EDA clue). Try S&P 3m/6m, oil 3m,
                   fed funds change, momentum; with and without pandemic training rows; Huber (robust) loss.
  T3 S&P 500     : a few macro / momentum ideas, baseline = historical mean.
  T4 fed funds   : NEW target. Change in the fed funds rate over the next 3 months.
                   Ideas: momentum (the Fed moves in steps), inflation, unemployment, S&P.

Run:  E:\\Claude\\.venv\\Scripts\\python.exe explore_combos.py
"""
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor, Lasso, LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "explore_combos"
OUT.mkdir(parents=True, exist_ok=True)
src = (HERE / "model_draft.py").read_text(encoding="utf-8")
g = {"__file__": str(HERE / "model_draft.py"), "__name__": "head"}
exec(src.split("# ------------------------------------------------------------------ run")[0], g)
F, M, ALL = g["F"], g["M"], g["ALL"]
scores, boot = g["scores"], g["block_bootstrap_skill"]
ME = pd.offsets.MonthEnd

# ------------------------------------------------------------------ extra features (all known at end of month t)
X = F.copy()
X["oil_up"] = F["ret_Oil"].clip(lower=0)
X["oil_down"] = F["ret_Oil"].clip(upper=0)
X["oil_3m"] = (M["lvl_Oil"] / M["lvl_Oil"].shift(3) - 1) * 100
X["sp500_6m"] = (M["lvl_SP500"] / M["lvl_SP500"].shift(6) - 1) * 100
X["mom3_last"] = M["cpi_mom"].shift(1).rolling(3).mean()          # average of the last 3 published monthly CPI moves
X["rule_pace"] = 2 * X["mom3_last"] - X["base_effect"]            # no-fit rule using the recent pace
X["unemp_momentum"] = F["unrate_chg3_last"] * 4 / 3                # same pace as last 3 months, over 4 months

TARGETS = {
    "T1_inflation": (M["infl"].shift(-1) - M["infl"].shift(1), 1),
    "T2_unemployment": (M["unrate"].shift(-3) - M["unrate"].shift(1), 3),
    "T3_sp500": (M["ret_SP500"].shift(-1), 1),
    "T4_fedfunds": (M["fedfunds"].shift(-3) - M["fedfunds"], 3),
}


def ols():
    return make_pipeline(StandardScaler(), LinearRegression())


def huber():
    return make_pipeline(StandardScaler(), HuberRegressor(epsilon=1.35, max_iter=2000))


def lasso(a):
    return lambda: make_pipeline(StandardScaler(), Lasso(alpha=a, max_iter=50000))


LASSO_GRID = np.logspace(-3, 0, 13)
EXTRA_ALL = ALL + ["oil_up", "oil_down", "oil_3m", "sp500_6m", "mom3_last"]

# name -> (kind, features, model). kind: "zero" | "mean" | "col" (no-fit column) | "fit" | "fit_nocovid"
SPECS = {
    "T1_inflation": {
        "Baseline: no change": ("zero", None, None),
        "Rule A: last year's pace (old)": ("col", "rule_pred", None),
        "Rule B: recent 3-month pace (new)": ("col", "rule_pace", None),
        "OLS: rule A + oil + oil_l1": ("fit", ["rule_pred", "ret_Oil", "ret_Oil_l1"], ols),
        "OLS: rule B + oil + oil_l1": ("fit", ["rule_pace", "ret_Oil", "ret_Oil_l1"], ols),
        "OLS: base + pace + oil + oil_l1": ("fit", ["base_effect", "mom3_last", "ret_Oil", "ret_Oil_l1"], ols),
        "OLS: base + pace + oil up/down + oil_l1": ("fit", ["base_effect", "mom3_last", "oil_up", "oil_down", "ret_Oil_l1"], ols),
        "OLS: base + pace + oil + oil_l1 + EURUSD": ("fit", ["base_effect", "mom3_last", "ret_Oil", "ret_Oil_l1", "ret_EURUSD"], ols),
        "OLS: base + pace + oil + oil_l1 + gold": ("fit", ["base_effect", "mom3_last", "ret_Oil", "ret_Oil_l1", "ret_Gold"], ols),
        "Lasso: all 20 features": ("lasso", EXTRA_ALL, None),
    },
    "T2_unemployment": {
        "Baseline: no change": ("zero", None, None),
        "Rule: same pace as last 3 months": ("col", "unemp_momentum", None),
        "OLS: momentum": ("fit", ["unrate_chg3_last"], ols),
        "OLS: momentum + S&P 3m": ("fit", ["unrate_chg3_last", "ret_SP500_3m"], ols),
        "OLS: momentum + S&P 6m": ("fit", ["unrate_chg3_last", "sp500_6m"], ols),
        "OLS: momentum + S&P 3m + fed chg": ("fit", ["unrate_chg3_last", "ret_SP500_3m", "fedfunds_chg3"], ols),
        "OLS: momentum + S&P 3m + oil 3m": ("fit", ["unrate_chg3_last", "ret_SP500_3m", "oil_3m"], ols),
        "OLS no-covid: momentum + S&P 3m": ("fit_nocovid", ["unrate_chg3_last", "ret_SP500_3m"], ols),
        "OLS no-covid: momentum + S&P 3m + fed chg": ("fit_nocovid", ["unrate_chg3_last", "ret_SP500_3m", "fedfunds_chg3"], ols),
        "Huber: momentum + S&P 3m + fed chg": ("fit", ["unrate_chg3_last", "ret_SP500_3m", "fedfunds_chg3"], huber),
        "Lasso: all 20 features": ("lasso", EXTRA_ALL, None),
    },
    "T3_sp500": {
        "Baseline: historical mean": ("mean", None, None),
        "OLS: S&P 3m momentum": ("fit", ["ret_SP500_3m"], ols),
        "OLS: fed chg + infl chg": ("fit", ["fedfunds_chg3", "infl_chg_last"], ols),
        "OLS: unemployment chg + fed chg": ("fit", ["unrate_chg3_last", "fedfunds_chg3"], ols),
        "Huber: fed chg + infl chg": ("fit", ["fedfunds_chg3", "infl_chg_last"], huber),
        "Lasso: all 20 features": ("lasso", EXTRA_ALL, None),
    },
    "T4_fedfunds": {
        "Baseline: no change": ("zero", None, None),
        "Rule: same move as last 3 months": ("col", "fedfunds_chg3", None),
        "OLS: momentum": ("fit", ["fedfunds_chg3"], ols),
        "OLS: momentum + inflation": ("fit", ["fedfunds_chg3", "infl_last", "infl_chg_last"], ols),
        "OLS: momentum + unemployment chg": ("fit", ["fedfunds_chg3", "unrate_chg3_last"], ols),
        "OLS: momentum + S&P 3m": ("fit", ["fedfunds_chg3", "ret_SP500_3m"], ols),
        "OLS: momentum + infl + unemp + S&P": ("fit", ["fedfunds_chg3", "infl_last", "infl_chg_last", "unrate_chg3_last", "ret_SP500_3m"], ols),
        "OLS: Taylor-style levels": ("fit", ["fedfunds", "infl_last", "unrate_last"], ols),
        "Lasso: all 20 features": ("lasso", EXTRA_ALL, None),
    },
}


def wf(df, kind, feats, make, h, y0, y1, train_ok):
    preds = []
    for year in range(y0, y1 + 1):
        ku = pd.Timestamp(f"{year}-01-01") - ME(1) - ME(h)
        tr = df[df.index <= ku]
        if kind == "fit_nocovid":
            tr = tr[~train_ok[tr.index].values]       # drop rows whose target window touches 2020
        te = df[df.index.year == year]
        if te.empty:
            continue
        if kind == "zero":
            p = np.zeros(len(te))
        elif kind == "mean":
            p = np.full(len(te), tr["y"].mean())
        elif kind == "col":
            p = te[feats].values
        else:
            p = make().fit(tr[feats], tr["y"]).predict(te[feats])
        preds.append(pd.Series(p, te.index))
    return pd.concat(preds)


rows = []
for task, specs in SPECS.items():
    y_all, h = TARGETS[task]
    need = sorted({f for k, f, _ in specs.values() if isinstance(f, list) for f in f} |
                  {f for k, f, _ in specs.values() if isinstance(f, str)} | set(EXTRA_ALL))
    df = X[need].copy()
    df["y"] = y_all
    df = df.dropna()
    # rows whose target window (t-1 .. t+h) touches 2020
    touch = pd.Series([any((t + ME(k)).year == 2020 for k in range(-1, h + 1)) for t in df.index], index=df.index)
    base_kind = "mean" if task == "T3_sp500" else "zero"
    pv = wf(df, base_kind, None, None, h, 2015, 2019, touch)
    pt = wf(df, base_kind, None, None, h, 2020, 2025, touch)
    yv, yt = df.loc[pv.index, "y"], df.loc[pt.index, "y"]
    calm = ~touch[yt.index].values
    ref_name = {"T1_inflation": "Rule A: last year's pace (old)", "T2_unemployment": "Rule: same pace as last 3 months",
                "T4_fedfunds": "Rule: same move as last 3 months"}.get(task)
    ref_t = wf(df, "col", specs[ref_name][1], None, h, 2020, 2025, touch) if ref_name else None
    print(f"\n==================== {task}  (rows {len(df)}, valid n={len(yv)}, test n={len(yt)}, calm test n={calm.sum()})")
    for name, (kind, feats, make) in specs.items():
        info = ""
        if kind == "lasso":       # pick alpha on validation only
            best = min(LASSO_GRID, key=lambda a: scores(yv, wf(df, "fit", feats, lasso(a), h, 2015, 2019, touch))["RMSE"])
            make, kind = lasso(best), "fit"
            m = make().fit(df[df.index <= pd.Timestamp("2019-12-31") - ME(h)][feats],
                           df[df.index <= pd.Timestamp("2019-12-31") - ME(h)]["y"])
            kept = [f for f, c in zip(feats, m[-1].coef_) if abs(c) > 1e-9]
            info = f"alpha={best:.4f}, keeps {kept}"
        p_v = wf(df, kind, feats, make, h, 2015, 2019, touch)
        p_t = wf(df, kind, feats, make, h, 2020, 2025, touch)
        sv, st, sc = scores(yv, p_v), scores(yt, p_t), scores(yt[calm], p_t[calm])
        lo, hi = boot(yt, p_t, pt)
        r = {"task": task, "model": name, "valid_RMSE": sv["RMSE"], "valid_skill_%": 100 * (1 - sv["RMSE"] / scores(yv, pv)["RMSE"]),
             "test_RMSE": st["RMSE"], "test_MAE": st["MAE"], "test_skill_%": 100 * (1 - st["RMSE"] / scores(yt, pt)["RMSE"]),
             "test_skill_90%": f"[{lo:.0f}, {hi:.0f}]",
             "calm_test_RMSE": sc["RMSE"], "calm_test_skill_%": 100 * (1 - sc["RMSE"] / scores(yt[calm], pt[calm])["RMSE"]),
             "info": info}
        if ref_t is not None:
            r["test_skill_vs_rule_%"] = 100 * (1 - st["RMSE"] / scores(yt, ref_t)["RMSE"])
            lo2, hi2 = boot(yt, p_t, ref_t)
            r["vs_rule_90%"] = f"[{lo2:.0f}, {hi2:.0f}]"
        rows.append(r)
    t = pd.DataFrame([r for r in rows if r["task"] == task]).sort_values("valid_RMSE")
    cols = ["model", "valid_RMSE", "valid_skill_%", "test_RMSE", "test_skill_%", "test_skill_90%",
            "calm_test_skill_%"] + (["test_skill_vs_rule_%", "vs_rule_90%"] if ref_t is not None else [])
    print(t[cols].round(3).to_string(index=False))
    for i in t["info"]:
        if i:
            print("  Lasso:", i)

pd.DataFrame(rows).to_csv(OUT / "all_results.csv", index=False)
print("\nsaved to", OUT)
