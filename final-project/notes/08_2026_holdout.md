# Frozen inflation model on the 2026 holdout · November 28, 2026

`holdout_2026.py` reads the stored coefficients and scaling parameters from `results/review_fixes/T1_frozen_model_2026.json`. The January–August forecasts were scored once, with no refit. The original-unit equation is 0.290 + 0.0109 × current oil return (%) + 0.0083 × lagged oil return (%) − 0.738 × base effect. September and October require missing October 2025 CPI. Updated Yahoo prices for the S&P 500 and gold were appended; the 22 overlapping trading days matched exactly.

| Method | RMSE (pp) | MAE (pp) | RMSE gain vs. persistence | Gain vs. CPI rule |
|---|---:|---:|---:|---:|
| No change | 0.747 | 0.630 | 0% | — |
| CPI-only rule | 0.706 | 0.597 | +5.5% | 0% |
| Frozen Lasso | 0.395 | 0.341 | +47% | +44% |

Lasso beat persistence in eight of eight months and the CPI rule in seven. Oil moved +54% in March, −16% in May, −23% in June, and +22% in July. The oil terms helped track inflation during these swings. Excluding March and April, six-month RMSE was 0.372 for Lasso, 0.625 for the rule, and 0.559 for persistence.

The result adds evidence from a volatile period to the 2020–2025 test, when the models tied. Eight adjacent months provide limited evidence about performance across regimes. The model settings were chosen on 2015–2019 validation; team members or assistants may have seen public economic news before the check. Further tuning would require a new confirmation period. See `results/holdout_2026/` for monthly predictions, metrics, and win counts.
