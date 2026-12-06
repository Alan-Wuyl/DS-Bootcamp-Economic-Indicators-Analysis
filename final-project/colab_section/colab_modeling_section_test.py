import matplotlib
matplotlib.use('Agg')

# ===== Part 1, cell 1: download raw data and build the monthly table =====
# Why we download again instead of reading finance_economics_cleaned.csv:
#   the saved CSV already has the +2 / +5 month delay applied and the original month is dropped,
#   so we can't line up "which month a value belongs to" vs "when it was published".
#   The sources are the same as in the cleaning part (Yahoo Finance and FRED).
import itertools
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor, VotingRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
END_MAIN = "2025-12-31"   # the main study (training, validation, test) stops here
END_2026 = "2026-10-31"   # extra months, used ONLY in the one-time 2026 check at the very end


def fred(series_id):
    """One FRED series as a pandas Series indexed by date."""
    df = pd.read_csv(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}")
    df.columns = ["Date", "v"]
    return pd.Series(pd.to_numeric(df["v"], errors="coerce").values, index=pd.to_datetime(df["Date"]))


def yahoo(ticker):
    """Daily closing price from Yahoo Finance."""
    df = yf.download(ticker, start="2000-01-01", end="2026-11-01", auto_adjust=False, progress=False)
    s = df["Close"].squeeze()
    s.index = pd.to_datetime(s.index).tz_localize(None)
    return s


def month_end(s):
    """FRED labels a month by its first day (2020-04-01). Move the label to the month end (2020-04-30)."""
    s = s.copy()
    s.index = s.index + pd.offsets.MonthEnd(0)
    return s


# ---- market prices: last trading day of each month, then monthly % change
daily = pd.concat({"SP500": yahoo("^GSPC"), "Gold": yahoo("GC=F"), "Oil": fred("DCOILWTICO"),
                   "EURUSD": fred("DEXUSEU"), "USDJPY": fred("DEXJPUS")}, axis=1).sort_index()
mkt = daily.ffill(limit=5).resample("ME").last()
ret = mkt.pct_change(fill_method=None) * 100

# ---- macro values, each stored at the month it describes (not when it was published)
cpi = month_end(fred("CPIAUCSL"))
infl = cpi.pct_change(12, fill_method=None) * 100      # inflation = CPI vs 12 months ago, in %
cpi_mom = cpi.pct_change(fill_method=None) * 100       # CPI change vs last month, in %
unrate = month_end(fred("UNRATE"))
fedfunds = month_end(fred("FEDFUNDS"))
gdp_yoy = fred("GDPC1").pct_change(4, fill_method=None) * 100
gdp_av = gdp_yoy.copy()
gdp_av.index = gdp_av.index + pd.DateOffset(months=5)  # a quarter becomes usable 2 months after it ends
gdp_av = month_end(gdp_av.resample("MS").ffill())

M = pd.DataFrame(index=pd.date_range("2000-01-31", END_2026, freq="ME"))
M = M.join(ret.add_prefix("ret_")).join(mkt.add_prefix("lvl_"))
M["infl"], M["cpi_mom"], M["unrate"], M["fedfunds"] = infl, cpi_mom, unrate, fedfunds
M["gdp_avail"] = gdp_av.reindex(M.index).ffill()

# ---- the 15 input features: ONLY what is known at the end of month t
#   name               | what it is                                         | known up to
#   ret_SP500          | S&P 500 % change this month                         | month t
#   ret_SP500_3m       | S&P 500 % change over the last 3 months             | month t
#   ret_Gold           | gold % change this month                            | month t
#   ret_Oil, ret_Oil_l1| oil % change this month, and last month             | month t
#   ret_EURUSD/USDJPY  | exchange rate % change this month                   | month t
#   infl_last          | latest published inflation                          | month t-1
#   infl_chg_last      | change between the last two published inflation     | month t-1
#   base_effect        | CPI % change in months t-12 and t-11 (see below)    | a year ago
#   unrate_last        | latest published unemployment rate                  | month t-1
#   unrate_chg3_last   | unemployment change over the last 3 published months| month t-1
#   fedfunds           | fed funds rate this month                           | month t
#   fedfunds_chg3      | fed funds change over the last 3 months             | month t
#   gdp_avail          | latest GDP growth that was already published        | 2+ months after quarter end
# NASDAQ and the Dow are left out: they move almost exactly like the S&P 500.
infl_known, unrate_known = M["infl"].ffill(), M["unrate"].ffill()   # a never-published month keeps the last value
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
F["base_effect"] = M["cpi_mom"].shift(12) + M["cpi_mom"].shift(11)
F["unrate_last"] = unrate_known.shift(1)
F["unrate_chg3_last"] = unrate_known.shift(1) - unrate_known.shift(4)
F["fedfunds"] = M["fedfunds"]
F["fedfunds_chg3"] = M["fedfunds"] - M["fedfunds"].shift(3)
F["gdp_avail"] = M["gdp_avail"]
ALL = list(F.columns)
print(f"monthly table: {M.index.min().date()} .. {M.index.max().date()}, {len(ALL)} features")

# ===== Part 1, cell 2: targets, baselines and no-fit rules =====
main = M.loc[:END_MAIN]       # targets use data only up to Dec 2025; 2026 is kept for the final check

TASKS = {
    "T1 inflation": dict(
        y=main["infl"].shift(-1) - main["infl"].shift(1), h=1, base="persistence",
        core=["ret_Oil", "ret_Oil_l1", "base_effect", "infl_chg_last"],
        macro_only=["base_effect", "infl_chg_last", "unrate_chg3_last", "fedfunds_chg3"],
        extra={"Linear (base effect only)": ["base_effect"],
               "Linear (base effect + oil)": ["base_effect", "ret_Oil", "ret_Oil_l1"]},
        rule="rule_inflation", unit="percentage points"),
    "T2 unemployment": dict(
        y=main["unrate"].shift(-3) - main["unrate"].shift(1), h=3, base="persistence",
        core=["ret_SP500_3m", "unrate_chg3_last", "fedfunds_chg3"],
        macro_only=["unrate_chg3_last", "fedfunds_chg3", "infl_chg_last"],
        extra={}, rule=None, unit="percentage points"),
    "T3 S&P 500": dict(
        y=main["ret_SP500"].shift(-1), h=1, base="mean",
        core=["infl_last", "unrate_chg3_last", "fedfunds", "gdp_avail"],
        macro_only=None, extra={}, rule=None, unit="% monthly return"),
    "T4 fed funds": dict(
        y=main["fedfunds"].shift(-3) - main["fedfunds"], h=3, base="persistence",
        core=["fedfunds_chg3", "infl_chg_last", "unrate_chg3_last", "ret_SP500_3m"],
        macro_only=["fedfunds_chg3", "infl_last", "infl_chg_last", "unrate_chg3_last"],
        extra={"Linear (momentum only)": ["fedfunds_chg3"]},
        rule="rule_fed_momentum", unit="percentage points"),
}

# No-fit rules (no training):
#   T1: 2 x (latest inflation / 12) - base effect   (explained in the text cell above)
#   T4: "momentum" = the rate moves over the next 3 months as much as it did over the last 3 months.
#       The Fed usually raises or cuts in several steps in a row.
RULES = {"rule_inflation": 2 * F["infl_last"] / 12 - F["base_effect"],
         "rule_fed_momentum": F["fedfunds_chg3"]}

# Check the base-effect formula on real data (using the true new months, known only in hindsight)
new_months = M["cpi_mom"] + M["cpi_mom"].shift(-1)                 # price change in t and t+1
approx = new_months - F["base_effect"]
exact = TASKS["T1 inflation"]["y"]
chk = pd.concat([exact, approx], axis=1, keys=["exact", "approx"]).dropna()
print("base-effect formula vs exact change, 2001-2025:")
print(f"  correlation {chk.corr().iloc[0, 1]:.4f}, mean absolute gap {(chk['exact'] - chk['approx']).abs().mean():.3f} points")
print("\nexample month (forecast made at the end of June 2022):")
t = pd.Timestamp("2022-06-30")
print(f"  latest inflation (May 2022) = {F.loc[t, 'infl_last']:.2f}%,  normal month = {F.loc[t, 'infl_last'] / 12:.3f}%")
print(f"  base effect = CPI change in Jun 2021 + Jul 2021 = {F.loc[t, 'base_effect']:.3f}")
print(f"  rule: 2 x {F.loc[t, 'infl_last'] / 12:.3f} - {F.loc[t, 'base_effect']:.3f} = {RULES['rule_inflation'][t]:.3f}")
print(f"  actual change (Jul 2022 minus May 2022) = {exact[t]:.3f}")

# ===== Part 2, cell 1: the candidate models =====
def scaled(model):
    """StandardScaler first: every feature gets mean 0 and std 1, so the penalty treats them fairly."""
    return make_pipeline(StandardScaler(), model)


def mlp(hidden, alpha):
    """Model 6: average of 5 small neural networks that start from different random seeds."""
    return VotingRegressor([(f"seed{s}", scaled(MLPRegressor(hidden_layer_sizes=hidden, alpha=alpha,
                                                              max_iter=4000, random_state=s)))
                            for s in range(5)])


# smaller number = simpler and easier to explain (used by the "simplest within 5%" rule)
COMPLEXITY = {"Linear": 1, "Lasso": 2, "Ridge": 3, "Random forest": 4, "Gradient boosting": 5, "Neural net (MLP)": 6}


def complexity(name):
    return 1 if name.startswith("Linear") else COMPLEXITY[name]


def candidates(task):
    """Every (model, feature set, setting) we try. Settings are chosen on validation only."""
    c = []
    # Model 1: linear regression on a few hand-picked feature sets
    c.append(("Linear (core features)", task["core"], {}, lambda: scaled(LinearRegression())))
    if task["macro_only"]:
        c.append(("Linear (macro only)", task["macro_only"], {}, lambda: scaled(LinearRegression())))
    for name, feats in task["extra"].items():
        c.append((name, feats, {}, lambda: scaled(LinearRegression())))
    # Model 2: Ridge, all 15 features, 25 penalty strengths
    for a in np.logspace(-2, 4, 25):
        c.append(("Ridge", ALL, {"alpha": round(float(a), 4)}, lambda a=a: scaled(Ridge(alpha=a))))
    # Model 3: Lasso, all 15 features, 22 penalty strengths
    for a in np.logspace(-3, 0.5, 22):
        c.append(("Lasso", ALL, {"alpha": round(float(a), 4)}, lambda a=a: scaled(Lasso(alpha=a, max_iter=50000))))
    # Model 4: random forest, 300 trees, tree depth x minimum rows per leaf
    for d, leaf in itertools.product([2, 3, 4, 6], [5, 10, 20]):
        c.append(("Random forest", ALL, {"max_depth": d, "min_samples_leaf": leaf},
                  lambda d=d, leaf=leaf: RandomForestRegressor(n_estimators=300, max_depth=d, min_samples_leaf=leaf,
                                                               random_state=42, n_jobs=-1)))
    # Model 5: gradient boosting, depth x number of trees x learning rate (each tree sees 80% of rows)
    for d, n, lr in itertools.product([1, 2, 3], [50, 150, 400], [0.02, 0.05]):
        c.append(("Gradient boosting", ALL, {"max_depth": d, "n_estimators": n, "learning_rate": lr},
                  lambda d=d, n=n, lr=lr: GradientBoostingRegressor(max_depth=d, n_estimators=n, learning_rate=lr,
                                                                     subsample=0.8, random_state=42)))
    # Model 6: neural network, hidden neurons x L2 penalty
    for hidden, a in itertools.product([(4,), (8,), (16,)], [0.1, 1.0, 10.0]):
        c.append(("Neural net (MLP)", ALL, {"hidden": hidden, "alpha": a}, lambda hidden=hidden, a=a: mlp(hidden, a)))
    return c


print({t: len(candidates(task)) for t, task in TASKS.items()}, "settings per task")

# ===== Part 2, cell 2: walk-forward training, model choice on validation, results on test =====
# This cell takes a few minutes (it trains every setting once per year).
def walk_forward(df, feats, make_model, h, start, end, base):
    """Every January: refit on all rows whose answer is already known, then predict that year.
    A row's answer is known h months after its forecast month, so the last h rows are left out."""
    preds = []
    for year in range(pd.Timestamp(start).year, pd.Timestamp(end).year + 1):
        year_start = pd.Timestamp(f"{year}-01-01")
        known_until = year_start - pd.offsets.MonthEnd(1) - pd.offsets.MonthEnd(h)
        tr = df[df.index <= known_until]
        te = df[(df.index >= year_start) & (df.index <= min(pd.Timestamp(f"{year}-12-31"), pd.Timestamp(end)))]
        if te.empty:
            continue
        if make_model is None:                          # the baseline
            p = np.zeros(len(te)) if base == "persistence" else np.full(len(te), tr["y"].mean())
        else:
            p = make_model().fit(tr[feats], tr["y"]).predict(te[feats])
        preds.append(pd.Series(p, index=te.index))
    return pd.concat(preds)


def rmse(y, p):
    return float(np.sqrt(((y - p) ** 2).mean()))


def block_bootstrap(y, p_model, p_ref, block=6, reps=2000, seed=0):
    """90% interval of skill (%) vs a reference, resampling test months in 6-month blocks."""
    rng = np.random.default_rng(seed)
    e_m, e_r, n = ((y - p_model) ** 2).values, ((y - p_ref) ** 2).values, len(y)
    out = []
    for _ in range(reps):
        idx = np.concatenate([np.arange(s, s + block) for s in rng.integers(0, n - block + 1, int(np.ceil(n / block)))])[:n]
        out.append(100 * (1 - np.sqrt(e_m[idx].mean() / e_r[idx].mean())))
    return np.percentile(out, [5, 95])


RESULTS = {}
for tname, task in TASKS.items():
    df = F.loc[:END_MAIN].copy()
    df["y"] = task["y"]
    if task["rule"]:
        df["rule"] = RULES[task["rule"]]
    df = df.dropna(subset=ALL + ["y"])
    h, base = task["h"], task["base"]

    # ---- validation 2015-2019: score every setting, keep the best setting per family
    pv_base = walk_forward(df, ALL, None, h, "2015-01-01", "2019-12-31", base)
    yv = df.loc[pv_base.index, "y"]
    rows = []
    for name, feats, params, make in candidates(task):
        rows.append({"model": name, "params": params, "feats": feats, "make": make,
                     "valid_RMSE": rmse(yv, walk_forward(df, feats, make, h, "2015-01-01", "2019-12-31", base))})
    val = pd.DataFrame(rows)
    best = val.loc[val.groupby("model")["valid_RMSE"].idxmin()].sort_values("valid_RMSE").reset_index(drop=True)
    base_v = rmse(yv, pv_base)
    best["valid_skill_%"] = 100 * (1 - best["valid_RMSE"] / base_v)

    # ---- choice: simplest family within 5% of the best validation RMSE (baseline counts as simplest)
    top = best["valid_RMSE"].min()
    if base_v <= 1.05 * top:
        chosen = "Baseline"
    else:
        close = best[best["valid_RMSE"] <= 1.05 * top]
        chosen = close.assign(cx=close["model"].map(complexity)).sort_values(["cx", "valid_RMSE"])["model"].iloc[0]

    # ---- test 2020-2025: each family with its validation-chosen setting
    pt_base = walk_forward(df, ALL, None, h, "2020-01-01", END_MAIN, base)
    yt = df.loc[pt_base.index, "y"]
    preds = {"Baseline": pt_base}
    if task["rule"]:
        preds["No-fit rule"] = df.loc[yt.index, "rule"]
    for _, r in best.iterrows():
        preds[r["model"]] = walk_forward(df, r["feats"], r["make"], h, "2020-01-01", END_MAIN, base)
    test = []
    for name, p in preds.items():
        lo, hi = block_bootstrap(yt, p, pt_base)
        row = {"model": name, "valid_skill_%": 0.0 if name == "Baseline" else
               (100 * (1 - rmse(yv, df.loc[yv.index, "rule"]) / base_v) if name == "No-fit rule"
                else float(best.loc[best["model"] == name, "valid_skill_%"].iloc[0])),
               "test_RMSE": rmse(yt, p), "test_skill_%": 100 * (1 - rmse(yt, p) / rmse(yt, pt_base)),
               "test_skill_90%": f"[{lo:.0f}, {hi:.0f}]"}
        if task["rule"]:
            row["test_skill_vs_rule_%"] = 100 * (1 - rmse(yt, p) / rmse(yt, preds["No-fit rule"]))
        row["chosen"] = "<-- chosen" if name == chosen else ""
        test.append(row)
    test = pd.DataFrame(test)
    RESULTS[tname] = dict(df=df, best=best, test=test, preds=preds, yt=yt, chosen=chosen)

    print(f"\n==================== {tname}   (validation n={len(yv)}, test n={len(yt)} months)")
    print(f"best setting per family on validation: " +
          "; ".join(f"{m} {p}" for m, p in zip(best["model"], best["params"]) if p))
    print(test.round(1).assign(test_RMSE=test["test_RMSE"].round(3)).to_string(index=False))

# ---- plot: test-period forecasts of the chosen model vs actual, one panel per task
fig, axes = plt.subplots(4, 1, figsize=(11, 12))
for ax, (tname, R) in zip(axes, RESULTS.items()):
    ax.plot(R["yt"].index, R["yt"], color="black", lw=1.5, label="actual")
    ax.plot(R["yt"].index, R["preds"]["Baseline"], color="grey", ls="--", label="baseline")
    if "No-fit rule" in R["preds"]:
        ax.plot(R["yt"].index, R["preds"]["No-fit rule"], color="tab:green", alpha=0.8, label="no-fit rule")
    if R["chosen"] != "Baseline":
        ax.plot(R["yt"].index, R["preds"][R["chosen"]], color="tab:blue", label=f"{R['chosen']} (chosen)")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_title(f"{tname}: test period 2020-2025 ({TASKS[tname]['unit']})")
    ax.legend(fontsize=8, loc="upper left")
plt.tight_layout()
plt.show()

# ===== Part 3, cell 1: what the T1 Lasso uses =====
df1 = RESULTS["T1 inflation"]["df"]
alpha = RESULTS["T1 inflation"]["best"].set_index("model").loc["Lasso", "params"]["alpha"]
make_lasso = lambda: scaled(Lasso(alpha=alpha, max_iter=50000))

# (a) weights in original units, for each yearly refit. Lasso refits every January, so the weights move a bit.
coef_rows, fits = [], {}
for year in range(2015, 2026):
    cut = pd.Timestamp(f"{year}-01-01") - pd.offsets.MonthEnd(2)
    tr, te = df1[df1.index <= cut], df1[df1.index.year == year]
    m = make_lasso().fit(tr[ALL], tr["y"])
    fits[year] = (m, te)
    raw = m[-1].coef_ / m[0].scale_                     # undo the StandardScaler -> original units
    coef_rows.append(pd.Series(raw, index=ALL, name=year))
coefs = pd.DataFrame(coef_rows)
print(f"Lasso alpha = {alpha}. Weights in original units by refit year (features with a non-zero weight):")
print(coefs.loc[:, (coefs.abs() > 1e-9).any()].round(4).to_string())
print("Reading the 2020 row: +10% oil this month adds about 10 x 0.015 = 0.15 points to the forecast;"
      " a base effect of 0.5 lowers it by about 0.4.")

# (b) out-of-sample permutation importance: shuffle one feature inside each year, score with
#     the model that was refit BEFORE that year (it never saw that year), and see how much RMSE rises.
rng = np.random.default_rng(0)
imp = {}
for period, years in {"validation 2015-19": range(2015, 2020), "test 2020-25": range(2020, 2026)}.items():
    y_all = pd.concat([fits[y][1]["y"] for y in years])
    base_rmse = rmse(y_all, pd.concat([pd.Series(fits[y][0].predict(fits[y][1][ALL]), fits[y][1].index) for y in years]))
    out = {}
    for f in ALL:
        incs = []
        for _ in range(30):
            ps = []
            for y in years:
                m, te = fits[y]
                X = te[ALL].copy()
                X[f] = rng.permutation(X[f].values)
                ps.append(pd.Series(m.predict(X), te.index))
            incs.append(rmse(y_all, pd.concat(ps)) - base_rmse)
        out[f] = np.mean(incs)
    imp[period] = out
imp = pd.DataFrame(imp)
print("\nRMSE increase when a feature is shuffled (bigger = more useful); features with zero weight show 0:")
print(imp[(imp.abs() > 1e-6).any(axis=1)].sort_values("test 2020-25", ascending=False).round(3).to_string())

# ===== Part 3, cell 2: COVID and the unemployment models =====
# In April 2020 unemployment jumped 10.4 points in one month, about 65 times a normal month's move.
# A tree model can "learn" that one event as a rule. Here we refit the chosen gradient boosting setting
# with and without the training rows whose target window touches 2020, and score both on the same test
# months whose own window avoids 2020.
d2 = RESULTS["T2 unemployment"]["df"]
gb_make = RESULTS["T2 unemployment"]["best"].set_index("model").loc["Gradient boosting", "make"]
touch = pd.Series([any((t + pd.offsets.MonthEnd(k)).year == 2020 for k in range(0, 4)) for t in d2.index], index=d2.index)
p_with, p_without = [], []
for year in range(2020, 2026):
    cut = pd.Timestamp(f"{year}-01-01") - pd.offsets.MonthEnd(1) - pd.offsets.MonthEnd(3)
    tr, te = d2[d2.index <= cut], d2[d2.index.year == year]
    p_with.append(pd.Series(gb_make().fit(tr[ALL], tr["y"]).predict(te[ALL]), te.index))
    tr2 = tr[~touch[tr.index].values]
    p_without.append(pd.Series(gb_make().fit(tr2[ALL], tr2["y"]).predict(te[ALL]), te.index))
calm = d2.index[(d2.index.year >= 2020) & ~touch.values]
y = d2.loc[calm, "y"]
tab = pd.DataFrame({
    "RMSE": [rmse(y, 0), rmse(y, pd.concat(p_with)[calm]), rmse(y, pd.concat(p_without)[calm])],
    "MAE": [y.abs().mean(), (y - pd.concat(p_with)[calm]).abs().mean(), (y - pd.concat(p_without)[calm]).abs().mean()]},
    index=["no change", "gradient boosting, trained with 2020", "gradient boosting, trained without 2020"])
print(f"{len(y)} test months whose target window avoids 2020:")
print(tab.round(3).to_string())
print("\nWith 2020 in training, the model learned 'very low unemployment -> big jump next' (true only in early 2020),"
      "\nso in 2022, when unemployment was low again, it predicted false jumps of 2-3.6 points.")

# ===== why complex models drop the most: validation skill vs test skill, per family
rows = []
for tname, R in RESULTS.items():
    t = R["test"].set_index("model")
    for m in ["Linear (core features)", "Lasso", "Ridge", "Random forest", "Gradient boosting", "Neural net (MLP)"]:
        rows.append({"task": tname, "model": m, "valid_skill_%": t.loc[m, "valid_skill_%"], "test_skill_%": t.loc[m, "test_skill_%"]})
drop = pd.DataFrame(rows)
drop["drop"] = drop["valid_skill_%"] - drop["test_skill_%"]
print("\nskill on validation vs test (% better than the baseline):")
print(drop.pivot(index="model", columns="task", values="drop").round(0).to_string())
print("(numbers = validation skill minus test skill; bigger = lost more on new data)")

# ===== Part 3, cell 3: one-time 2026 check with the frozen T1 model =====
FROZEN = {"intercept": 0.289535, "ret_Oil": 0.010854, "ret_Oil_l1": 0.008298, "base_effect": -0.738091}
y26 = (M["infl"].shift(-1) - M["infl"].shift(1)).loc["2026-01-31":"2026-08-31"]   # uses 2026 CPI
X26 = F.loc[y26.index]
p_lasso = FROZEN["intercept"] + sum(FROZEN[f] * X26[f] for f in ["ret_Oil", "ret_Oil_l1", "base_effect"])
p_rule = RULES["rule_inflation"].loc[y26.index]
table = pd.DataFrame({"actual": y26, "frozen Lasso": p_lasso, "no-fit rule": p_rule, "no change": 0.0,
                      "oil % this month": X26["ret_Oil"], "base effect": X26["base_effect"]})
table.index = table.index.strftime("%Y-%m")
print(table.round(3).to_string())
summary = pd.Series({k: rmse(table["actual"], table[k]) for k in ["no change", "no-fit rule", "frozen Lasso"]})
print("\nRMSE:", summary.round(3).to_dict())
print(f"frozen Lasso vs no change: {100 * (1 - summary['frozen Lasso'] / summary['no change']):.0f}% lower error;"
      f" vs no-fit rule: {100 * (1 - summary['frozen Lasso'] / summary['no-fit rule']):.0f}% lower error")