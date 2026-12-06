# Round two: testing feature combinations · November 28, 2026

The combinations were specified in `explore_combos.py` before running this round. Rank them on 2015–2019 validation and report all 2020–2025 test results. Both that test period and the separate 2026 holdout had already been inspected. This exploratory round uses data only through December 2025 and does not replace the frozen model. See `results/explore_combos/all_results.csv` and `results/explore_combos_log.txt`.

The new inputs available at month-end were the mean of the latest three published CPI monthly changes (`mom3_last`), an alternative rule B equal to twice that mean less the base effect (`rule_pace`), positive and negative oil returns (`oil_up`, `oil_down`), three-month oil return, and six-month S&P return. T4 adds the change in the federal funds rate over the next three months.

## T1 inflation

Figures are percentage reductions in RMSE. Brackets give 90% intervals where reported.

| Model | Validation vs. persistence | Test vs. persistence | Test vs. original rule A |
|---|---:|---:|---|
| Lasso, 20 inputs | +45% | +33% | +2% [−34, 30] |
| OLS, base effect + recent pace + oil | +27% | +24% | −10% |
| CPI-only rule A | +21% | +31% | — |
| Recent-pace rule B | −3% | +28% | −4% |
| OLS, rule A + oil | +6% | +38% | +11% [−10, 24] |
| OLS, rule B + oil | +1% | +42% | +17% [−1, 24] |

The validation winner retained the base effect, negative oil returns, and three-month oil returns. This raises an exploratory question about asymmetric pass-through. The rule-plus-oil regressions ranked well in testing but weakly in validation. Rule B did not improve on rule A across periods.

## T2 unemployment and T3 equity returns

Top unemployment models improved validation RMSE by 3–7% and all lost to persistence on the full test. On calmer months, an OLS fit excluding pandemic training rows and using unemployment momentum, three-month stocks, and rate changes gained 13%, versus only 3% in validation. Lasso selected its smallest penalty and retained nearly all predictors. The weak stock/unemployment correlation did not produce dependable forecast gains. No equity-return model reliably exceeded the historical mean.

## T4 federal funds rate

| Model | Validation vs. persistence | Test vs. persistence | Calmer months |
|---|---:|---:|---:|
| Repeat the previous three-month rate change | +22% | +16% [−40, 47] | +36% |
| OLS, previous three-month change | +22% | +21% [−7, 44] | +33% |
| Add three-month S&P return | +21% | +18% | +28% |
| Add inflation to the rate history | +19% | +7% | +11% |
| Use rate history, inflation, unemployment, and stocks | +17% | −4% | +11% |

Rate changes often occur in a sequence of policy steps. The momentum benchmark improved on persistence in both periods, with wide intervals. The result concerns a macro series' own history; additional market signals did not improve the validation ranking.
