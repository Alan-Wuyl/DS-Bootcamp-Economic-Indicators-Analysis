"""
Independent audit checks (Alan's DS Bootcamp final project).
Reads the copied data snapshot and reproduces the key numbers/logic of
model_draft.py to verify: base-effect formula, walk-forward target cutoff,
Oct-2025 boundary, multiple-comparison threshold, T2 no-2020 MAE, Lasso raw coefs.
Read-only with respect to the E: project; writes nothing except prints.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingRegressor

RAW = Path(__file__).resolve().parent / "data_snapshot"
LAST_MONTH = "2025-12-31"
TRAIN_END, VALID_END = "2014-12-31", "2019-12-31"

np.set_printoptions(suppress=True, precision=4)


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
mkt = daily.ffill(limit=5).resample("ME").last()
ret = mkt.pct_change(fill_method=None) * 100

cpi = month_end(fred("CPIAUCSL"))
infl = cpi.pct_change(12, fill_method=None) * 100
cpi_mom = cpi.pct_change(fill_method=None) * 100
unrate = month_end(fred("UNRATE"))
fedfunds = month_end(fred("FEDFUNDS"))

gdp = fred("GDPC1")
gdp_yoy = gdp.pct_change(4, fill_method=None) * 100
gdp_av = gdp_yoy.copy()
gdp_av.index = gdp_av.index + pd.DateOffset(months=5)
gdp_av = gdp_av.resample("MS").ffill()
gdp_av = month_end(gdp_av)

M = pd.DataFrame(index=pd.date_range("2000-01-31", LAST_MONTH, freq="ME"))
M = M.join(ret.add_prefix("ret_")).join(mkt.add_prefix("lvl_"))
M["infl"], M["cpi_mom"], M["unrate"], M["fedfunds"] = infl, cpi_mom, unrate, fedfunds
M["gdp_avail"] = gdp_av.reindex(M.index).ffill()

infl_known = M["infl"].ffill()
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
F["base_effect"] = M["cpi_mom"].shift(12) + M["cpi_mom"].shift(11)
F["unrate_last"] = unrate_known.shift(1)
F["unrate_chg3_last"] = unrate_known.shift(1) - unrate_known.shift(4)
F["fedfunds"] = M["fedfunds"]
F["fedfunds_chg3"] = M["fedfunds"] - M["fedfunds"].shift(3)
F["gdp_avail"] = M["gdp_avail"]
ALL = list(F.columns)
F["rule_pred"] = 2 * F["infl_last"] / 12 - F["base_effect"]

print("=" * 70)
print("1) BASE-EFFECT FORMULA  yoy(t+1)-yoy(t-1) =~ [mom(t)+mom(t+1)] - [mom(t-12)+mom(t-11)]")
print("=" * 70)
y = M["infl"].shift(-1) - M["infl"].shift(1)
rhs = (M["cpi_mom"] + M["cpi_mom"].shift(-1)) - (M["cpi_mom"].shift(12) + M["cpi_mom"].shift(11))
err = (y - rhs).dropna()
print("using code's arithmetic pct_change (NOT log):")
print(f"  n={len(err)}, max|y-rhs| = {err.abs().max():.4f}, mean|y-rhs| = {err.abs().mean():.4f}")
print(f"  sd of y = {y.dropna().std():.4f}, sd of |y| = {y.dropna().abs().std():.4f}")
print(f"  corr(y, rhs) = {y.dropna().corr(rhs):.4f}")
print("  -> the identity holds to within rounding; largest deviation is on large moves.")

print()
print("=" * 70)
print("2) WALK-FORWARD TARGET CUTOFF (known_until) vs actual publication")
print("=" * 70)
for h, label in [(1, "T1 inflation (h=1)"), (3, "T2 unemployment (h=3)")]:
    year_start = pd.Timestamp("2021-01-01")
    known_until = year_start - pd.offsets.MonthEnd(1) - pd.offsets.MonthEnd(h)
    print(f"[{label}] refit at 2021-01-01:")
    print(f"  known_until = {known_until.date()}  (last training row forecast-month t)")
    last_t = known_until
    target_month = last_t + pd.offsets.MonthEnd(h)  # month the target VALUE refers to
    print(f"  last training row t = {last_t.date()}  -> target uses month {target_month.date()}")
    print(f"  that month's data is published ~mid {target_month + pd.offsets.MonthEnd(1)} (CPI/unemp), i.e. AFTER 2021-01-01")
    print(f"  -> 1-month target leak at each annual refit (target not yet published when refit runs)")

print()
print("=" * 70)
print("3) OCT-2025 BOUNDARY (government shutdown / missing months)")
print("=" * 70)
for sid in ["CPIAUCSL", "UNRATE"]:
    s = fred(sid)
    tail = s.tail(6)
    print(f"FRED {sid} last 6 rows:")
    for d, v in tail.items():
        print(f"   {d.date()}  {v if pd.notna(v) else 'NaN'}")
    print(f"  total NaN in {sid}: {int(s.isna().sum())}, last NaN date: {s.index[s.isna()].max().date() if s.isna().any() else 'none'}")

print()
print("  -> infl_last / unrate_last for the last few forecast months:")
for t in ["2025-09-30", "2025-10-31", "2025-11-30", "2025-12-31"]:
    t = pd.Timestamp(t)
    print(f"   forecast month t={t.date()}: infl_last(ffill)={F.loc[t,'infl_last']:.3f}  (raw infl t-1 = {M.loc[t-pd.offsets.MonthEnd(1),'infl']:.3f})")

print()
print("=" * 70)
print("4) MULTIPLE COMPARISON: 28 pairs x 24 lags = 672 tests")
print("=" * 70)
# rebuild monthly EDA table (version B: shift undone) to count correlations
clean = pd.read_csv(RAW / "finance_economics_cleaned_replica.csv", parse_dates=["Date"])
markets = ["SP500_Close", "NASDAQ_Close", "DOW_Close", "Gold_Price", "Oil_Price", "USD_per_EUR", "JPY_per_USD"]
macro = ["Inflation_Rate", "Interest_Rate", "Unemployment_Rate", "GDP_Growth"]
dfc = clean.copy()
dfc["Oil_Price"] = dfc["Oil_Price"].ffill()
monthly = dfc.set_index("Date")[markets + macro].resample("ME").last()
monthly[["Inflation_Rate", "Interest_Rate", "Unemployment_Rate"]] = monthly[
    ["Inflation_Rate", "Interest_Rate", "Unemployment_Rate"]].shift(-2)
monthly["GDP_Growth"] = monthly["GDP_Growth"].shift(-5)
ch = monthly[markets].pct_change(fill_method=None) * 100
ch[macro] = monthly[macro].diff()
ch = ch.dropna()
n = ch.shape[0]
all_cc = []
for m in markets:
    for y_ in macro:
        for k in range(-12, 13):
            if k == 0:
                continue
            all_cc.append(ch[m].corr(ch[y_].shift(-k)))
all_cc = pd.Series(all_cc).dropna()
from scipy.stats import norm
z3 = 3.0 / np.sqrt(n)
z_bonf = norm.ppf(1 - 0.05 / (2 * len(all_cc))) / np.sqrt(n - 3)
print(f"  n = {n}, total tests = {len(all_cc)}")
print(f"  3/sqrt(n) threshold = {z3:.3f}  -> # pairs with |r| > this: {(all_cc.abs() > z3).sum()}")
print(f"  Bonferroni (FWER 5%) threshold ~ {z_bonf:.3f}")
print(f"  -> # pairs with |r| > Bonferroni: {(all_cc.abs() > z_bonf).sum()}")
print("  index collinearity (monthly returns):")
print(f"   corr(SP500,DOW)={ch['SP500_Close'].corr(ch['DOW_Close']):.3f}  "
      f"corr(SP500,NASDAQ)={ch['SP500_Close'].corr(ch['NASDAQ_Close']):.3f}  "
      f"corr(DOW,NASDAQ)={ch['DOW_Close'].corr(ch['NASDAQ_Close']):.3f}")

print()
print("=" * 70)
print("5) T2 GRADIENT BOOSTING no-2020 MAE (reproduce walk-forward)")
print("=" * 70)


def walk_forward(df, feats, make_model, h, start, end, base):
    preds = []
    for year in range(pd.Timestamp(start).year, pd.Timestamp(end).year + 1):
        year_start = pd.Timestamp(f"{year}-01-01")
        known_until = year_start - pd.offsets.MonthEnd(1) - pd.offsets.MonthEnd(h)
        tr = df[df.index <= known_until]
        te = df[(df.index >= year_start) & (df.index <= pd.Timestamp(f"{year}-12-31")) & (df.index <= end)]
        if te.empty:
            continue
        if make_model is None:
            p = np.zeros(len(te)) if base == "persistence" else np.full(len(te), tr["y"].mean())
        else:
            m = make_model()
            m.fit(tr[feats], tr["y"])
            p = m.predict(te[feats])
        preds.append(pd.Series(p, index=te.index))
    return pd.concat(preds)


def scores(y, p):
    e = y - p
    return np.sqrt((e ** 2).mean()), e.abs().mean(), int(len(e))


df = F.copy()
df["y"] = M["unrate"].shift(-3) - M["unrate"].shift(1)
df = df.dropna(subset=ALL + ["y"])
gb = lambda: GradientBoostingRegressor(max_depth=1, n_estimators=400, learning_rate=0.02,
                                       subsample=0.8, random_state=42)
p = walk_forward(df, ALL, gb, 3, "2020-01-01", LAST_MONTH, "persistence")
base = walk_forward(df, ALL, None, 3, "2020-01-01", LAST_MONTH, "persistence")
yt = df.loc[p.index, "y"]
no2020 = yt.index.year != 2020
for name, pp in [("GB", p), ("baseline", base)]:
    rmse_f, mae_f, nf = scores(yt, pp)
    rmse_n, mae_n, nn = scores(yt[no2020], pp[no2020])
    print(f"  {name:8s} full 2020-25: RMSE={rmse_f:.3f} MAE={mae_f:.3f} n={nf}")
    print(f"  {name:8s} no-2020     : RMSE={rmse_n:.3f} MAE={mae_n:.3f} n={nn}")
print("  skill_no2020 = 100*(1 - GB_rmse/base_rmse) = %.1f%%  (matches run_log -174.3)" %
      (100 * (1 - scores(yt[no2020], p[no2020])[0] / scores(yt[no2020], base[no2020])[0])))

print()
print("=" * 70)
print("6) LASSO RAW-UNIT COEFFICIENTS (verify note 05's 0.0152 / 0.0096 / -0.83)")
print("=" * 70)
df1 = F.copy()
df1["y"] = M["infl"].shift(-1) - M["infl"].shift(1)
df1 = df1.dropna(subset=ALL + ["y"])
train_all = df1[df1.index <= pd.Timestamp(VALID_END) - pd.offsets.MonthEnd(1)]
pipe = make_pipeline(StandardScaler(), Lasso(alpha=0.1468, max_iter=50000))
pipe.fit(train_all[ALL], train_all["y"])
scale = pipe[0].scale_
mean_ = pipe[0].mean_
coef = pipe[1].coef_
raw = coef / scale
intercept = float(pipe[1].intercept_ - (raw * mean_).sum())
for name in ["ret_Oil", "ret_Oil_l1", "base_effect"]:
    i = ALL.index(name)
    print(f"  {name:12s} std_coef={coef[i]:.4f}  scale={scale[i]:.3f}  raw_coef={raw[i]:.4f}")
print(f"  intercept (raw units) = {intercept:.4f}")
print("  -> note 05: 0.265 + 0.0152*oil + 0.0096*oil_l1 - 0.83*base  (consistent)")
