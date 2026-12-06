"""
Final project - modeling draft.

Question: do market indicators help forecast macro indicators (and the other way)?
Three monthly forecasting tasks, all made at the END of month t:

  T1 inflation    : y = inflation(t+1) - inflation(t-1)
                    (how much next month's inflation differs from the latest published one)
  T2 unemployment : y = unemployment(t+3) - unemployment(t-1)
                    (change over the next 3 months vs the latest published one)
  T3 S&P 500      : y = S&P 500 return in month t+1, in %
                    (the original midterm-style direction: macro -> market)

What we assume is known at the end of month t:
  - all market prices up to month t (they are public every day)
  - CPI and unemployment up to month t-1 (published early/mid month t)
  - fed funds rate for month t (the Fed's rate is public right away)
  - GDP for quarters that ended at least 2 months ago (same rule as the cleaning cells)

Splits (by forecast month t, never shuffled):
  train  : up to 2014-12   -> fit models
  valid  : 2015-01..2019-12 -> pick hyperparameters and the best model
  test   : 2020-01..2025-12 -> report once
In valid and test we refit every January on all data known by then (walk-forward).

Run:  E:\\Claude\\.venv\\Scripts\\python.exe model_draft.py
"""
from pathlib import Path
import itertools
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor, VotingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
RAW = HERE / "data_snapshot"
OUT = HERE / "results" / "model_draft"
OUT.mkdir(parents=True, exist_ok=True)
LAST_MONTH = "2025-12-31"
TRAIN_END, VALID_END = "2014-12-31", "2019-12-31"


# ------------------------------------------------------------------ data
def fred(series_id):
    df = pd.read_csv(RAW / f"fred_{series_id}.csv")
    df.columns = ["Date", "v"]
    s = pd.Series(pd.to_numeric(df["v"], errors="coerce").values,
                  index=pd.to_datetime(df["Date"]), name=series_id)
    return s


def yahoo(name):
    df = pd.read_csv(RAW / f"yahoo_{name}.csv", parse_dates=["Date"])
    return df.set_index("Date")["Close"]


def month_end(s):
    s = s.copy()
    s.index = s.index + pd.offsets.MonthEnd(0)
    return s


daily = pd.concat({
    "SP500": yahoo("sp500"), "Gold": yahoo("gold"),
    "Oil": fred("DCOILWTICO"), "EURUSD": fred("DEXUSEU"), "USDJPY": fred("DEXJPUS"),
}, axis=1).sort_index()
mkt = daily.ffill(limit=5).resample("ME").last()           # last trading day of each month
ret = mkt.pct_change(fill_method=None) * 100                 # monthly % change

cpi = month_end(fred("CPIAUCSL"))
infl = cpi.pct_change(12, fill_method=None) * 100           # inflation, year over year %
cpi_mom = cpi.pct_change(fill_method=None) * 100            # month over month %
unrate = month_end(fred("UNRATE"))
fedfunds = month_end(fred("FEDFUNDS"))

gdp = fred("GDPC1")
gdp_yoy = gdp.pct_change(4, fill_method=None) * 100
gdp_av = gdp_yoy.copy()
gdp_av.index = gdp_av.index + pd.DateOffset(months=5)      # usable from 2 months after quarter end
gdp_av = gdp_av.resample("MS").ffill()
gdp_av = month_end(gdp_av)

M = pd.DataFrame(index=pd.date_range("2000-01-31", LAST_MONTH, freq="ME"))
M = M.join(ret.add_prefix("ret_")).join(mkt.add_prefix("lvl_"))
M["infl"], M["cpi_mom"], M["unrate"], M["fedfunds"] = infl, cpi_mom, unrate, fedfunds
M["gdp_avail"] = gdp_av.reindex(M.index).ffill()

# ---- features: only what is known at the end of month t
infl_known = M["infl"].ffill()          # if a month was never published, use the last published value
unrate_known = M["unrate"].ffill()
F = pd.DataFrame(index=M.index)
F["ret_SP500"] = M["ret_SP500"]
F["ret_SP500_3m"] = (M["lvl_SP500"] / M["lvl_SP500"].shift(3) - 1) * 100
F["ret_Gold"] = M["ret_Gold"]
F["ret_Oil"] = M["ret_Oil"]
F["ret_Oil_l1"] = M["ret_Oil"].shift(1)
F["ret_EURUSD"] = M["ret_EURUSD"]
F["ret_USDJPY"] = M["ret_USDJPY"]
F["infl_last"] = infl_known.shift(1)
F["infl_chg_last"] = infl_known.shift(1) - infl_known.shift(2)
# Base effect: YoY inflation(t+1) - YoY inflation(t-1) = new months (t, t+1) - months leaving the window (t-12, t-11)
F["base_effect"] = M["cpi_mom"].shift(12) + M["cpi_mom"].shift(11)
F["unrate_last"] = unrate_known.shift(1)
F["unrate_chg3_last"] = unrate_known.shift(1) - unrate_known.shift(4)
F["fedfunds"] = M["fedfunds"]
F["fedfunds_chg3"] = M["fedfunds"] - M["fedfunds"].shift(3)
F["gdp_avail"] = M["gdp_avail"]
ALL = list(F.columns)
# No-fit inflation rule as a column (used only by the two "rule" linear models, not in ALL)
F["rule_pred"] = 2 * F["infl_last"] / 12 - F["base_effect"]

TASKS = {
    "T1_inflation": dict(
        y=M["infl"].shift(-1) - M["infl"].shift(1), h=1, base="persistence",
        core=["ret_Oil", "ret_Oil_l1", "base_effect", "infl_chg_last"],
        macro_only=["base_effect", "infl_chg_last", "unrate_chg3_last", "fedfunds_chg3"],
        extra={"Linear (base effect only)": ["base_effect"],
               "Linear (base effect + oil)": ["base_effect", "ret_Oil", "ret_Oil_l1"],
               "Linear (rule only)": ["rule_pred"],
               "Linear (rule + oil)": ["rule_pred", "ret_Oil", "ret_Oil_l1"]},
        rule_baseline=True,
        unit="percentage points of inflation"),
    "T2_unemployment": dict(
        y=M["unrate"].shift(-3) - M["unrate"].shift(1), h=3, base="persistence",
        core=["ret_SP500_3m", "unrate_chg3_last", "fedfunds_chg3"],
        macro_only=["unrate_chg3_last", "fedfunds_chg3", "infl_chg_last"],
        unit="percentage points of unemployment"),
    "T3_sp500": dict(
        y=M["ret_SP500"].shift(-1), h=1, base="mean",
        core=["infl_last", "unrate_chg3_last", "fedfunds", "gdp_avail"],
        macro_only=None,
        unit="% monthly return"),
}


# ------------------------------------------------------------------ models
def scaled(model):
    return make_pipeline(StandardScaler(), model)


def mlp(hidden, alpha):
    return VotingRegressor([(f"seed{s}", scaled(MLPRegressor(hidden_layer_sizes=hidden, alpha=alpha,
                                                              max_iter=4000, random_state=s)))
                            for s in range(5)])


# Smaller number = simpler / easier to explain. Used by the "simplest model within 5%" rule.
COMPLEXITY = {"Linear": 1, "Lasso": 2, "Ridge": 3, "Random forest": 4, "Gradient boosting": 5, "Neural net (MLP)": 6}


def complexity(name):
    return COMPLEXITY["Linear"] if name.startswith("Linear") else COMPLEXITY[name]


def candidates(task):
    c = []
    c.append(("Linear (core features)", "core", {}, lambda: scaled(LinearRegression())))
    if task["macro_only"]:
        c.append(("Linear (macro only)", "macro_only", {}, lambda: scaled(LinearRegression())))
    for name, feats in task.get("extra", {}).items():
        c.append((name, feats, {}, lambda: scaled(LinearRegression())))
    for a in np.logspace(-2, 4, 25):
        c.append(("Ridge", "all", {"alpha": float(round(a, 4))}, lambda a=a: scaled(Ridge(alpha=a))))
    for a in np.logspace(-3, 0.5, 22):
        c.append(("Lasso", "all", {"alpha": float(round(a, 4))}, lambda a=a: scaled(Lasso(alpha=a, max_iter=50000))))
    for d, leaf in itertools.product([2, 3, 4, 6], [5, 10, 20]):
        c.append(("Random forest", "all", {"max_depth": d, "min_samples_leaf": leaf},
                  lambda d=d, leaf=leaf: RandomForestRegressor(n_estimators=300, max_depth=d,
                                                               min_samples_leaf=leaf, random_state=42, n_jobs=-1)))
    for d, n, lr in itertools.product([1, 2, 3], [50, 150, 400], [0.02, 0.05]):
        c.append(("Gradient boosting", "all", {"max_depth": d, "n_estimators": n, "learning_rate": lr},
                  lambda d=d, n=n, lr=lr: GradientBoostingRegressor(max_depth=d, n_estimators=n, learning_rate=lr,
                                                                     subsample=0.8, random_state=42)))
    for hidden, a in itertools.product([(4,), (8,), (16,)], [0.1, 1.0, 10.0]):
        c.append(("Neural net (MLP)", "all", {"hidden": hidden, "alpha": a},
                  lambda hidden=hidden, a=a: mlp(hidden, a)))
    return c


def feature_list(task, kind):
    if isinstance(kind, list):
        return kind
    return {"core": task["core"], "macro_only": task["macro_only"], "all": ALL}[kind]


def rule_prediction(rows):
    """No-fitting inflation rule: assume the next two months each rise like the
    average month of the last year (inflation_last / 12), minus the two months
    that drop out of the year-over-year window (base effect)."""
    return 2 * rows["infl_last"] / 12 - rows["base_effect"]


# ------------------------------------------------------------------ walk-forward
def walk_forward(df, feats, make_model, h, start, end, base, exclude_2020=False):
    """Refit every January on rows whose target is already known, predict that year."""
    preds = []
    for year in range(pd.Timestamp(start).year, pd.Timestamp(end).year + 1):
        year_start = pd.Timestamp(f"{year}-01-01")
        known_until = year_start - pd.offsets.MonthEnd(1) - pd.offsets.MonthEnd(h + int(base == 'persistence'))  # macro labels published the following month
        tr = df[df.index <= known_until]
        if exclude_2020:
            # Exclude T2 training windows [t-1, t+3] intersecting calendar 2020.
            tr = tr[(tr.index < '2019-10-01') | (tr.index > '2021-01-31')]
        te = df[(df.index >= year_start) & (df.index <= pd.Timestamp(f"{year}-12-31")) & (df.index <= end)]
        if te.empty:
            continue
        if make_model is None:     # baseline
            p = np.zeros(len(te)) if base == "persistence" else np.full(len(te), tr["y"].mean())
        else:
            m = make_model()
            m.fit(tr[feats], tr["y"])
            p = m.predict(te[feats])
        preds.append(pd.Series(p, index=te.index))
    return pd.concat(preds)


def scores(y, p):
    e = y - p
    return {"RMSE": float(np.sqrt((e ** 2).mean())), "MAE": float(e.abs().mean()), "n": int(len(e))}


def block_bootstrap_skill(y, p_model, p_base, block=6, reps=2000, seed=0):
    """Paired six-observation blocks estimate sampling uncertainty assuming stationarity.
    This interval does not quantify forecast uncertainty for 2026."""
    rng = np.random.default_rng(seed)
    e_m, e_b = (y - p_model).values ** 2, (y - p_base).values ** 2
    n = len(y)
    out = []
    for _ in range(reps):
        starts = rng.integers(0, n - block + 1, size=int(np.ceil(n / block)))
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        out.append(100 * (1 - np.sqrt(e_m[idx].mean()) / np.sqrt(e_b[idx].mean())))
    return np.percentile(out, [5, 95])


# ------------------------------------------------------------------ run
all_test, all_valid, summary = [], [], []
for tname, task in TASKS.items():
    print(f"\n==================== {tname} ====================")
    df = F.copy()
    df["y"] = task["y"]
    df = df.dropna(subset=ALL + ["y"])
    h, base = task["h"], task["base"]
    print(f"rows: {len(df)} | {df.index.min().date()} .. {df.index.max().date()}")

    # ---- validation: every candidate, walk-forward over 2015-2019
    v_base = walk_forward(df, ALL, None, h, "2015-01-01", VALID_END, base)
    yv = df.loc[v_base.index, "y"]
    base_rmse_v = scores(yv, v_base)["RMSE"]
    rows = []
    for name, kind, params, make in candidates(task):
        feats = feature_list(task, kind)
        p = walk_forward(df, feats, make, h, "2015-01-01", VALID_END, base)
        s = scores(yv, p)
        rows.append({"task": tname, "model": name, "features": kind, "params": str(params), **s,
                     "skill_vs_baseline_%": 100 * (1 - s["RMSE"] / base_rmse_v), "_make": make})
    vt = pd.DataFrame(rows)
    best_per_family = vt.loc[vt.groupby("model")["RMSE"].idxmin()].sort_values("RMSE")
    all_valid.append(best_per_family.drop(columns="_make"))
    print(f"validation baseline ({base}) RMSE = {base_rmse_v:.4f}")
    if task.get("rule_baseline"):
        v_rule = rule_prediction(df.loc[yv.index])
        print(f"validation no-fit inflation rule RMSE = {scores(yv, v_rule)['RMSE']:.4f}")
    print(best_per_family[["model", "features", "params", "RMSE", "MAE", "skill_vs_baseline_%"]]
          .round(4).to_string(index=False))
    raw_winner = best_per_family.iloc[0]
    # Simplicity rule: the simplest option whose validation RMSE is within 5% of the best one.
    # The baseline counts as the simplest option of all.
    if base_rmse_v <= raw_winner["RMSE"] * 1.05:
        winner = pd.Series({"model": f"Baseline ({base})", "params": "", "skill_vs_baseline_%": 0.0})
    else:
        close = best_per_family[best_per_family["RMSE"] <= raw_winner["RMSE"] * 1.05].copy()
        close["cx"] = close["model"].map(complexity)
        winner = close.sort_values(["cx", "RMSE"]).iloc[0]
    print(f"--> lowest validation RMSE: {raw_winner['model']} {raw_winner['params']}")
    print(f"--> simplest within 5% of it: {winner['model']} {winner['params']}")

    # ---- test: each family with its validation-chosen setting, walk-forward 2020-2025
    t_base = walk_forward(df, ALL, None, h, "2020-01-01", LAST_MONTH, base)
    yt = df.loc[t_base.index, "y"]
    no2020 = yt.index.year != 2020
    base_s, base_s2 = scores(yt, t_base), scores(yt[no2020], t_base[no2020])
    test_rows = [{"task": tname, "model": f"Baseline ({base})", "params": "", **base_s,
                  "MAE_no2020": base_s2["MAE"], "RMSE_no2020": base_s2["RMSE"], "skill_%": 0.0, "skill_no2020_%": 0.0}]
    test_preds = {"actual": yt, f"Baseline ({base})": t_base}
    fitted = [(r["model"], r["params"], feature_list(task, r["features"]), r["_make"])
              for _, r in best_per_family.iterrows()]
    if task.get("rule_baseline"):
        fitted.insert(0, ("No-fit inflation rule", "", None, None))
    for name, params, feats, make in fitted:
        if make is None:
            p = rule_prediction(df.loc[yt.index])
        else:
            p = walk_forward(df, feats, make, h, "2020-01-01", LAST_MONTH, base)
        s, s2 = scores(yt, p), scores(yt[no2020], p[no2020])
        lo_i, hi_i = block_bootstrap_skill(yt, p, t_base)
        test_rows.append({"task": tname, "model": name, "params": params, **s,
                          "MAE_no2020": s2["MAE"], "RMSE_no2020": s2["RMSE"],
                          "skill_%": 100 * (1 - s["RMSE"] / base_s["RMSE"]),
                          "skill_no2020_%": 100 * (1 - s2["RMSE"] / base_s2["RMSE"]),
                          "skill_90%_low": lo_i, "skill_90%_high": hi_i})
        test_preds[name] = p
    if tname == "T2_unemployment":
        rows = []
        for name, params, feats, make in fitted:
            pred = walk_forward(df, feats, make, h, "2021-01-01", LAST_MONTH, base, exclude_2020=True)
            rows.append({"model": name, "params": params, **scores(yt.loc[pred.index], pred)})
        rows.append({"model": "Baseline (persistence)", **base_s2})
        pd.DataFrame(rows).to_csv(OUT / "T2_exclude_2020_training.csv", index=False)
    tt = pd.DataFrame(test_rows)
    if task.get("rule_baseline"):
        rule_rmse = float(tt.loc[tt["model"] == "No-fit inflation rule", "RMSE"].iloc[0])
        tt["skill_vs_rule_%"] = 100 * (1 - tt["RMSE"] / rule_rmse)
        for idx, name in tt["model"].items():
            low, high = block_bootstrap_skill(yt, test_preds[name], test_preds["No-fit inflation rule"])
            tt.loc[idx, ["rule_skill_90_low", "rule_skill_90_high"]] = [low, high]
        print("test skill vs the no-fit rule (%):", tt.set_index("model")["skill_vs_rule_%"].round(1).to_dict())
    tt["lowest_valid_rmse"] = tt["model"] == raw_winner["model"]
    tt["simplest_within_5%"] = tt["model"] == winner["model"]
    all_test.append(tt)
    lo = float(tt.loc[tt["simplest_within_5%"], "skill_90%_low"].iloc[0])
    hi = float(tt.loc[tt["simplest_within_5%"], "skill_90%_high"].iloc[0])
    print(f"\ntest baseline RMSE = {base_s['RMSE']:.4f} (without 2020: {base_s2['RMSE']:.4f})")
    print(tt[["model", "RMSE", "MAE", "skill_%", "skill_90%_low", "skill_90%_high", "RMSE_no2020", "skill_no2020_%"]]
          .round(3).to_string(index=False))
    if tname == "T3_sp500":
        for k in ["Baseline (mean)", winner["model"]]:
            acc = (np.sign(test_preds[k]) == np.sign(yt)).mean()
            print(f"direction accuracy ({k}): {acc:.3f}  | share of up months in test: {(yt > 0).mean():.3f}")
    pick = tt["simplest_within_5%"]
    summary.append({"task": tname, "lowest_valid_rmse": raw_winner["model"],
                    "chosen_simplest_within_5%": winner["model"], "params": winner["params"],
                    "test_skill_vs_rule_%": round(float(tt.loc[pick, "skill_vs_rule_%"].iloc[0]), 2) if task.get("rule_baseline") else np.nan,
                    "valid_skill_%": round(winner["skill_vs_baseline_%"], 1),
                    "test_skill_%": round(float(tt.loc[pick, "skill_%"].iloc[0]), 1),
                    "test_skill_no2020_%": round(float(tt.loc[pick, "skill_no2020_%"].iloc[0]), 1),
                    "test_skill_90%_interval": f"[{lo:.1f}, {hi:.1f}]"})

    # ---- explain: coefficients of the core linear model, Lasso, and importance of the winner
    train_all = df[df.index <= pd.Timestamp(VALID_END) - pd.offsets.MonthEnd(h)]
    lin = scaled(LinearRegression()).fit(train_all[task["core"]], train_all["y"])
    coef = pd.Series(lin[-1].coef_, index=task["core"]).rename("std_coef")
    coef.to_csv(OUT / f"{tname}_core_linear_coefficients.csv")
    print("\ncore linear model, standardized coefficients (fit on 2000-2019):")
    print(coef.round(4).to_string())
    lasso_row = best_per_family[best_per_family["model"] == "Lasso"].iloc[0]
    las = lasso_row["_make"]().fit(train_all[ALL], train_all["y"])
    lcoef = pd.Series(las[-1].coef_, index=ALL)
    lcoef.to_csv(OUT / f"{tname}_lasso_coefficients.csv")
    print("Lasso keeps:", lcoef[lcoef.abs() > 1e-6].round(4).to_dict())
    if "_make" in winner and isinstance(winner.get("_make"), type(lambda: 0)):
        feats_w = feature_list(task, winner["features"])
        wm = winner["_make"]().fit(train_all[feats_w], train_all["y"])
        valid_rows = df[(df.index >= "2015-01-01") & (df.index <= VALID_END)]
        pi = permutation_importance(wm, valid_rows[feats_w], valid_rows["y"], n_repeats=30, random_state=0,
                                    scoring="neg_root_mean_squared_error")
        imp = pd.Series(pi.importances_mean, index=feats_w).sort_values(ascending=False)
        imp.to_csv(OUT / f"{tname}_winner_permutation_importance.csv")
    for extra_name, feats_x in task.get("extra", {}).items():
        if "rule" in extra_name:
            m = scaled(LinearRegression()).fit(train_all[feats_x], train_all["y"])
            raw_coef = m[-1].coef_ / m[0].scale_
            print(f"{extra_name} raw coefficients (fit on 2000-2019):",
                  dict(zip(feats_x, np.round(raw_coef, 4))), "intercept", round(float(m[-1].intercept_ - (raw_coef * m[0].mean_).sum()), 4))

    # ---- plot test predictions
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(yt.index, yt, color="black", lw=1.5, label="actual")
    ax.plot(t_base.index, t_base, color="grey", ls="--", label=f"baseline ({base})")
    if winner["model"] in test_preds and not winner["model"].startswith("Baseline"):
        ax.plot(yt.index, test_preds[winner["model"]], color="tab:blue", label=f"{winner['model']} (chosen)")
    if "No-fit inflation rule" in test_preds:
        ax.plot(yt.index, test_preds["No-fit inflation rule"], color="tab:green", alpha=0.7, label="no-fit inflation rule")
    if raw_winner["model"] != winner["model"]:
        ax.plot(yt.index, test_preds[raw_winner["model"]], color="tab:red", alpha=0.6,
                label=f"{raw_winner['model']} (lowest validation RMSE)")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_title(f"{tname}: test period, target = {task['unit']}")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT / f"{tname}_test_predictions.png", dpi=130)
    plt.close()

pd.concat(all_valid).to_csv(OUT / "validation_best_per_family.csv", index=False)
pd.concat(all_test).to_csv(OUT / "test_metrics.csv", index=False)
pd.DataFrame(summary).to_csv(OUT / "summary.csv", index=False)
print("\n==================== SUMMARY ====================")
print(pd.DataFrame(summary).to_string(index=False))
print("saved to", OUT)
