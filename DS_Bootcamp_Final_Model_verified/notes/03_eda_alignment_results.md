# Release-aligned EDA with multiple-comparison screening · November 28, 2026

The cleaned data reproduce the original 6,372 rows and 12 columns. Within the original verification window, shifting the macro series back to their reference months gives a maximum absolute difference of zero for all four FRED comparisons.

| Comparison | A: as displayed in Colab | B: aligned to reference month | C: aligned, pandemic excluded |
|---|---:|---:|---:|
| Complete monthly changes | 304 | 299 | 286 |
| Market/macro pairs passing the adjusted screen, equities counted once | 5 | 5 | 1 |
| Oil leads inflation, peak | 3 months, 0.418 | 1 month, 0.419 | 1 month, 0.408 |
| S&P 500 leads unemployment, peak | 3 months, −0.231 | 1 month, −0.231 | 2 months, −0.219 |

The earlier 3/√n threshold flagged thirteen pairs in B. The initial search involved 28 pairs and 24 nonzero lags, or 672 comparisons. Monthly equity-return correlations in B were 0.952 for S&P/Dow, 0.911 for S&P/Nasdaq, and 0.807 for Dow/Nasdaq. The primary table retains the S&P as the equity representative and conservatively keeps the original 672 comparisons in the adjustment. For each peak lag, the two-sided Pearson reference uses its actual overlapping sample size and a 5% Bonferroni familywise cutoff. Serial dependence limits this screen's interpretation. Same-month correlations are descriptive.

C masks all changes in 2020 and the January 2021 change measured from December 2020 while retaining the calendar slots. Oil leading inflation by one month is the only pair passing in both B and C. S&P/unemployment remains negative but its absolute correlation 0.219 is below its own 0.234 cutoff. Oil/unemployment, oil/GDP, and S&P/inflation pass in B only. These comparisons establish neither causal effects nor incremental forecast gains.
