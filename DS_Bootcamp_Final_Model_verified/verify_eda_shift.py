"""
Check whether the EDA lead/lag results come from the release-delay shift.

Steps
1. Download the same sources as the Final colab (Yahoo + FRED).
2. Rebuild the cleaned table exactly like the colab cleaning cells.
3. Rerun the EDA exactly like the colab (version A = as in colab).
4. Rerun after undoing the shift (version B = macro in its own month).
5. Rerun B without 2020 (version C = check the COVID outlier).

Run:  E:\\Claude\\.venv\\Scripts\\python.exe verify_eda_shift.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

HERE = Path(__file__).resolve().parent
RAW = HERE / "data_snapshot"
OUT = HERE / "results" / "eda_shift_check"
RAW.mkdir(exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

START, END = "2000-01-01", "2026-01-01"


# ---------------------------------------------------------------- 1. download
def get_yahoo(ticker, name):
    path = RAW / f"yahoo_{name}.csv"
    if path.exists():
        return pd.read_csv(path, parse_dates=["Date"])
    import yfinance as yf
    df = yf.download(ticker, start=START, end=END, auto_adjust=False, progress=False)
    df.columns = df.columns.get_level_values(0)
    df = df.reset_index()[["Date", "Close"]]
    df.to_csv(path, index=False)
    return df


def get_fred(series_id):
    path = RAW / f"fred_{series_id}.csv"
    if not path.exists():
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
        pd.read_csv(url).to_csv(path, index=False)
    df = pd.read_csv(path)
    df.columns = ["Date", "value"]
    df["Date"] = pd.to_datetime(df["Date"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df


sp500 = get_yahoo("^GSPC", "sp500").rename(columns={"Close": "SP500_Close"})
nasdaq = get_yahoo("^IXIC", "nasdaq").rename(columns={"Close": "NASDAQ_Close"})
dow = get_yahoo("^DJI", "dow").rename(columns={"Close": "DOW_Close"})
gold = get_yahoo("GC=F", "gold").rename(columns={"Close": "Gold_Price"})

cpi = get_fred("CPIAUCSL").rename(columns={"value": "CPI"})
interest = get_fred("FEDFUNDS").rename(columns={"value": "Interest_Rate"})
gdp = get_fred("GDPC1").rename(columns={"value": "Real_GDP"})
unemployment = get_fred("UNRATE").rename(columns={"value": "Unemployment_Rate"})
oil = get_fred("DCOILWTICO").rename(columns={"value": "Oil_Price"})
eur = get_fred("DEXUSEU").rename(columns={"value": "USD_per_EUR"})
jpy = get_fred("DEXJPUS").rename(columns={"value": "JPY_per_USD"})

# --------------------------------------------------- 2. cleaning (as in colab)
cpi = cpi.sort_values("Date")
gdp = gdp.sort_values("Date")
cpi["Inflation_Rate"] = cpi["CPI"].pct_change(periods=12, fill_method=None) * 100
gdp["GDP_Growth"] = gdp["Real_GDP"].pct_change(periods=4, fill_method=None) * 100

market = sp500
for other in [nasdaq, dow, gold, oil, eur, jpy]:
    market = pd.merge(market, other, on="Date", how="left")
market = market.sort_values("Date")

# The release delay (colab cell 40)
delays = {"Inflation_Rate": (cpi, 2), "Interest_Rate": (interest, 2),
          "Unemployment_Rate": (unemployment, 2), "GDP_Growth": (gdp, 5)}
data = market
for col, (table, months) in delays.items():
    right = table[["Date", col]].copy()
    right["Available_Date"] = right["Date"] + pd.DateOffset(months=months)
    right = right[["Available_Date", col]].sort_values("Available_Date")
    data = pd.merge_asof(data.sort_values("Date"), right,
                         left_on="Date", right_on="Available_Date", direction="backward")
    data = data.drop(columns=["Available_Date"])

first_complete = data.dropna()["Date"].min()
clean = data[data["Date"] >= first_complete].copy().sort_values("Date")
fill_cols = ["Gold_Price", "Oil_Price", "USD_per_EUR", "JPY_per_USD"]
clean[fill_cols] = clean[fill_cols].ffill(limit=3)
clean["Inflation_Rate"] = clean["Inflation_Rate"].ffill()
clean["Unemployment_Rate"] = clean["Unemployment_Rate"].ffill()
clean.to_csv(RAW / "finance_economics_cleaned_replica.csv", index=False)

print("=== Replica of cleaned table ===")
print("shape:", clean.shape, "| start:", clean["Date"].min().date(), "| end:", clean["Date"].max().date())
print("colab reported: shape (6372, 12), start 2000-08-30, end 2025-12-31")

# ------------------------------------------------------- 3. EDA (as in colab)
markets = ["SP500_Close", "NASDAQ_Close", "DOW_Close", "Gold_Price", "Oil_Price", "USD_per_EUR", "JPY_per_USD"]
macro = ["Inflation_Rate", "Interest_Rate", "Unemployment_Rate", "GDP_Growth"]

df = clean.copy()
df["Oil_Price"] = df["Oil_Price"].ffill()
monthly_a = df.set_index("Date")[markets + macro].resample("ME").last()

# Version B: undo the shift so each macro value sits in the month it describes
monthly_b = monthly_a.copy()
monthly_b[["Inflation_Rate", "Interest_Rate", "Unemployment_Rate"]] = monthly_b[
    ["Inflation_Rate", "Interest_Rate", "Unemployment_Rate"]].shift(-2)
monthly_b["GDP_Growth"] = monthly_b["GDP_Growth"].shift(-5)

# Sanity check: version B must equal the raw FRED values for that month
truth = pd.DataFrame(index=monthly_b.index)
for col, (table, _) in delays.items():
    s = table.set_index("Date")[col]
    if col == "GDP_Growth":
        s = s.resample("MS").ffill()          # quarter value for each month of the quarter
    s.index = s.index + pd.offsets.MonthEnd(0)
    truth[col] = s.reindex(truth.index)
check = (monthly_b[macro] - truth[macro]).abs()
check = check.loc[monthly_b[macro].notna().all(axis=1) & (monthly_b.index < "2025-09-01")]
print("\n=== Check: shifted-back values vs raw FRED month values ===")
print("max abs difference per column (should be 0):")
print(check.max().round(6).to_string())


def make_changes(monthly, drop_2020=False):
    ch = monthly[markets].pct_change(fill_method=None) * 100
    ch[macro] = monthly[macro].diff()
    # Preserve the original complete-case sample without shifting across missing dates.
    ch.loc[ch.isna().any(axis=1)] = np.nan
    if drop_2020:
        ch.loc["2020-01-01":"2021-01-31"] = np.nan
    return ch


def cross_corr(ch, x, y, max_lag=12):
    return pd.Series({k: ch[x].corr(ch[y].shift(-k)) for k in range(-max_lag, max_lag + 1)})


def lead_lag_table(ch):
    n = ch.dropna().shape[0]
    # Retain the full original search family for Bonferroni even after index deduplication.
    # Pearson reference assumes independent observations, so treat it as a screening cutoff.
    family = len(markets) * len(macro) * 24
    rows = []
    for m in [x for x in markets if x not in ("DOW_Close", "NASDAQ_Close")]:
        for y in macro:
            cc = cross_corr(ch, m, y).drop(0)
            k = cc.abs().idxmax()
            pairs = pd.concat([ch[m], ch[y].shift(-k)], axis=1).dropna()
            dfree = len(pairs) - 2
            critical_t = student_t.isf(0.05 / (2 * family), dfree)
            cutoff = critical_t / np.sqrt(critical_t**2 + dfree)
            rows.append({"market": m, "macro": y, "lag": int(k), "corr": cc[k],
                         "n_overlap": len(pairs), "cutoff": cutoff, "passes": abs(cc[k]) > cutoff,
                         "leader": m if k > 0 else y})
    table = pd.DataFrame(rows)
    strong = table[table["passes"]].sort_values("corr", key=abs, ascending=False)
    return table, strong, table["cutoff"].min(), n


versions = {
    "A_as_in_colab": make_changes(monthly_a),
    "B_shift_undone": make_changes(monthly_b),
    "C_shift_undone_no2020": make_changes(monthly_b, drop_2020=True),
}

print(versions["B_shift_undone"][markets[:3]].corr().round(4))
summary_rows = []
for name, ch in versions.items():
    full, strong, strict, n = lead_lag_table(ch)
    full.to_csv(OUT / f"lead_lag_all_{name}.csv", index=False)
    strong.to_csv(OUT / f"lead_lag_strong_{name}.csv", index=False)
    same_month = ch.corr().loc[markets, macro].round(3)
    same_month.to_csv(OUT / f"same_month_corr_{name}.csv")
    thr = 2 / np.sqrt(n)
    print(f"\n=== Version {name} | months used = {n} | minimum pair-specific cutoff = {strict:.3f} ===")
    print(strong.to_string(index=False))
    print("lag counts among strong pairs:", strong["lag"].value_counts().sort_index().to_dict())
    print(f"same-month |r| > {thr:.3f}: ", int((same_month.abs() > thr).sum().sum()), "of 28 cells")
    summary_rows.append({"version": name, "months": n, "strong_pairs": len(strong),
                         "market_leads": int((strong["lag"] > 0).sum()),
                         "lag_counts": strong["lag"].value_counts().sort_index().to_dict(),
                         "same_month_descriptive_cells": int((same_month.abs() > thr).sum().sum())})

pd.DataFrame(summary_rows).to_csv(OUT / "summary.csv", index=False)

# Cross-correlation profiles for the 4 pairs the colab plotted
pairs = [("Oil_Price", "Inflation_Rate"), ("Inflation_Rate", "Interest_Rate"),
         ("SP500_Close", "Unemployment_Rate"), ("Interest_Rate", "SP500_Close")]
profiles = []
fig, axes = plt.subplots(2, 2, figsize=(13, 7), sharey=True)
for ax, (x, y) in zip(axes.flat, pairs):
    for name, color in [("A_as_in_colab", "tab:grey"), ("B_shift_undone", "tab:blue"),
                        ("C_shift_undone_no2020", "tab:orange")]:
        cc = cross_corr(versions[name], x, y)
        ax.plot(cc.index, cc.values, marker="o", ms=3, color=color, label=name)
        profiles.append(cc.rename(f"{x}->{y}|{name}"))
    ax.axvline(0, color="k", lw=0.8)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_title(f"{x} -> {y}")
    ax.set_xlabel("k (months): positive = first variable moves earlier")
axes.flat[0].legend(fontsize=8)
plt.tight_layout()
plt.savefig(OUT / "cross_corr_before_after.png", dpi=150)
pd.concat(profiles, axis=1).round(3).to_csv(OUT / "cross_corr_profiles.csv")

# Peak lag for the 4 plotted pairs
print("\n=== Peak lag of the 4 plotted pairs (lag 0 allowed) ===")
for x, y in pairs:
    peaks = []
    for name in versions:
        cc = cross_corr(versions[name], x, y)
        k = cc.abs().idxmax()
        peaks.append(f"{name}: k={k:+d}, r={cc[k]:.2f}")
    print(f"{x} -> {y}:  " + " | ".join(peaks))

print("\nSaved to", OUT)
