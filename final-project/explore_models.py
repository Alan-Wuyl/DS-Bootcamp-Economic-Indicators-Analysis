"""
Exploration round 3 (2026-11-28): more ML model families on the four tasks.

HONESTY NOTE (same as round 2)
  - 2020-2025 has been looked at many times, Jan-Aug 2026 already used once. Results are EXPLORATORY.
  - All families and grids are written below BEFORE running. Hyperparameters and the ranking use
    2015-2019 validation only. Test numbers are reported for every family, good or bad.
  - Data up to 2025-12 only.
  - Trying many models raises the chance that one looks good by luck. Read the test column with that in mind.

Families (input = the same 20 features as round 2; scaled where the model needs it):
  Elastic Net        Ridge + Lasso mixed
  Huber (L2)         linear, but large errors count less (robust to outliers like 2020)
  Poly2 + Ridge      Week 8 PolynomialFeatures(degree 2) + Ridge penalty
  PCR                PCA squeezes 20 features into k summary features, then linear regression
  PLS                like PCR, but the summary features are chosen to predict y
  KNN                average y of the k most similar past months
  SVR (RBF)          support vector regression, smooth curved fit
  Decision tree      one shallow tree (easiest to draw)
  Extra trees        random forest with extra-random splits
  HistGB             a faster gradient boosting with L2 regularization
Reference rows from earlier rounds: baseline, the no-fit rule (T1/T2/T4), round-1 Lasso.

Run:  E:\\Claude\\.venv\\Scripts\\python.exe explore_models.py
"""
from pathlib import Path
import itertools
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import ElasticNet, HuberRegressor, Lasso, LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "explore_models"
OUT.mkdir(parents=True, exist_ok=True)

# reuse round-2 features, targets and walk-forward (everything before its main loop)
src2 = (HERE / "explore_combos.py").read_text(encoding="utf-8")
g = {"__file__": str(HERE / "explore_combos.py"), "__name__": "head"}
exec(src2.split("\nrows = []")[0], g)
X, TARGETS, EXTRA_ALL, wf, scores, boot, ME = (g[k] for k in
    ["X", "TARGETS", "EXTRA_ALL", "wf", "scores", "boot", "ME"])
S = StandardScaler


class PLS1(PLSRegression):
    """PLS that returns a flat prediction array like the other models."""
    def predict(self, X, copy=True):
        return np.ravel(super().predict(X, copy=copy))


def fam_grid():
    c = []
    for a, r in itertools.product(np.logspace(-3, 0, 7), [0.2, 0.5, 0.8]):
        c.append(("Elastic Net", f"alpha={a:.4f}, l1_ratio={r}", lambda a=a, r=r: make_pipeline(S(), ElasticNet(alpha=a, l1_ratio=r, max_iter=50000))))
    for a in [1e-4, 0.01, 1.0]:
        c.append(("Huber", f"alpha={a}", lambda a=a: make_pipeline(S(), HuberRegressor(alpha=a, max_iter=5000))))
    for a in np.logspace(0, 4, 5):
        c.append(("Poly2 + Ridge", f"alpha={a:.0f}", lambda a=a: make_pipeline(S(), PolynomialFeatures(2, include_bias=False), S(), Ridge(alpha=a))))
    for k in [1, 2, 3, 5, 8]:
        c.append(("PCR", f"k={k}", lambda k=k: make_pipeline(S(), PCA(n_components=k), LinearRegression())))
    for k in [1, 2, 3, 5]:
        c.append(("PLS", f"k={k}", lambda k=k: make_pipeline(S(), PLS1(n_components=k))))
    for k, w in itertools.product([5, 10, 20, 40], ["uniform", "distance"]):
        c.append(("KNN", f"k={k}, {w}", lambda k=k, w=w: make_pipeline(S(), KNeighborsRegressor(n_neighbors=k, weights=w))))
    for C, e in itertools.product([0.1, 1.0, 10.0], [0.1, 0.5]):
        c.append(("SVR (RBF)", f"C={C}, eps={e}", lambda C=C, e=e: TransformedTargetRegressor(
            regressor=make_pipeline(S(), SVR(C=C, epsilon=e)), transformer=S())))
    for d, leaf in itertools.product([1, 2, 3, 4], [10, 20]):
        c.append(("Decision tree", f"depth={d}, leaf={leaf}", lambda d=d, leaf=leaf: DecisionTreeRegressor(max_depth=d, min_samples_leaf=leaf, random_state=0)))
    for d in [2, 4, 6]:
        c.append(("Extra trees", f"depth={d}, leaf=10", lambda d=d: ExtraTreesRegressor(n_estimators=200, max_depth=d, min_samples_leaf=10, random_state=0, n_jobs=-1)))
    for d, n in itertools.product([2, 3], [100, 300]):
        c.append(("HistGB", f"depth={d}, iters={n}", lambda d=d, n=n: HistGradientBoostingRegressor(max_depth=d, max_iter=n, learning_rate=0.05, l2_regularization=1.0, min_samples_leaf=10, random_state=0)))
    return c


REF = {  # name -> (kind, column) from earlier rounds
    "T1_inflation": [("Baseline: no change", "zero", None), ("Rule A (no-fit)", "col", "rule_pred")],
    "T2_unemployment": [("Baseline: no change", "zero", None), ("Rule: same pace (no-fit)", "col", "unemp_momentum")],
    "T3_sp500": [("Baseline: historical mean", "mean", None)],
    "T4_fedfunds": [("Baseline: no change", "zero", None), ("Rule: same move (no-fit)", "col", "fedfunds_chg3")],
}
ROUND1_LASSO = {"T1_inflation": 0.1468, "T2_unemployment": 0.0046, "T3_sp500": None, "T4_fedfunds": None}

rows = []
for task, (y_all, h) in TARGETS.items():
    df = X[sorted(set(EXTRA_ALL) | {"rule_pred", "unemp_momentum", "fedfunds_chg3"})].copy()
    df["y"] = y_all
    df = df.dropna()
    touch = pd.Series([any((t + ME(k)).year == 2020 for k in range(-1, h + 1)) for t in df.index], index=df.index)
    base_kind = REF[task][0][1]
    pv, pt = (wf(df, base_kind, None, None, h, a, b, touch) for a, b in [(2015, 2019), (2020, 2025)])
    yv, yt = df.loc[pv.index, "y"], df.loc[pt.index, "y"]
    calm = ~touch[yt.index].values
    ref_rule = REF[task][1] if len(REF[task]) > 1 else None
    rule_t = wf(df, "col", ref_rule[2], None, h, 2020, 2025, touch) if ref_rule else None

    def record(name, params, p_v, p_t):
        sv, st, sc = scores(yv, p_v), scores(yt, p_t), scores(yt[calm], p_t[calm])
        lo, hi = boot(yt, p_t, pt)
        r = {"task": task, "model": name, "params": params,
             "valid_RMSE": sv["RMSE"], "valid_skill_%": 100 * (1 - sv["RMSE"] / scores(yv, pv)["RMSE"]),
             "test_RMSE": st["RMSE"], "test_skill_%": 100 * (1 - st["RMSE"] / scores(yt, pt)["RMSE"]),
             "test_skill_90%": f"[{lo:.0f}, {hi:.0f}]",
             "calm_test_skill_%": 100 * (1 - sc["RMSE"] / scores(yt[calm], pt[calm])["RMSE"])}
        if rule_t is not None:
            lo2, hi2 = boot(yt, p_t, rule_t)
            r["test_skill_vs_rule_%"] = 100 * (1 - st["RMSE"] / scores(yt, rule_t)["RMSE"])
            r["vs_rule_90%"] = f"[{lo2:.0f}, {hi2:.0f}]"
        rows.append(r)

    for name, kind, col in REF[task]:
        record(name, "", wf(df, kind, col, None, h, 2015, 2019, touch), wf(df, kind, col, None, h, 2020, 2025, touch))
    if ROUND1_LASSO[task]:
        mk = lambda a=ROUND1_LASSO[task]: make_pipeline(S(), Lasso(alpha=a, max_iter=50000))
        feats15 = g["ALL"]
        record("Round-1 Lasso (15 features)", f"alpha={ROUND1_LASSO[task]}",
               wf(df, "fit", feats15, mk, h, 2015, 2019, touch), wf(df, "fit", feats15, mk, h, 2020, 2025, touch))

    # validation: every configuration; keep the best per family
    val = []
    for fam, params, make in fam_grid():
        p = wf(df, "fit", EXTRA_ALL, make, h, 2015, 2019, touch)
        val.append((fam, params, make, scores(yv, p)["RMSE"], p))
    val = pd.DataFrame(val, columns=["fam", "params", "make", "rmse", "p"])
    best = val.loc[val.groupby("fam")["rmse"].idxmin()]
    for _, b in best.iterrows():
        p_t = wf(df, "fit", EXTRA_ALL, b["make"], h, 2020, 2025, touch)
        record(b["fam"], b["params"], b["p"], p_t)

    t = pd.DataFrame([r for r in rows if r["task"] == task]).sort_values("valid_RMSE")
    cols = ["model", "params", "valid_skill_%", "test_skill_%", "test_skill_90%", "calm_test_skill_%"] + \
           (["test_skill_vs_rule_%", "vs_rule_90%"] if rule_t is not None else [])
    print(f"\n==================== {task}  (valid n={len(yv)}, test n={len(yt)}, calm n={calm.sum()})")
    print(t[cols].round(1).to_string(index=False))

pd.DataFrame(rows).to_csv(OUT / "all_results.csv", index=False)
print("\nsaved to", OUT)
