# Independent modeling replication · November 28, 2026

Run `model_draft.py` with the Yahoo Finance and FRED files in `data_snapshot/`. The metrics, coefficient tables, run log, and test prediction plots are under `results/model_draft/`.

## Forecast design

At the end of month t we observe market prices and the federal funds rate through t, CPI and unemployment through t−1, and GDP for quarters that ended at least two months earlier. These availability rules are applied to the original series separately from the EDA cleaning shifts.

| Task | Target | Benchmark |
|---|---|---|
| T1 | Inflation(t+1) − inflation(t−1), percentage points | No change and the CPI-only base-effect rule |
| T2 | Unemployment(t+3) − unemployment(t−1), percentage points | No change |
| T3 | S&P 500 return in t+1, percent | Historical mean return |

Train on 2001–2014, select settings on 2015–2019, and report 2020–2025 forecasts. Splits follow the forecast origin and preserve chronological order. Each January the procedure refits on historical rows. In the corrected January 2021 refit, the latest published macro target is November 2020. This gives an October forecast origin for T1 and an August origin for T2.

## Models and selection

We compared ordinary linear regression on selected inputs, Lasso, Ridge, random forests, gradient boosting, and a one-hidden-layer neural network. The neural network used 4, 8, or 16 units and averaged five seeds. Lasso penalizes absolute weights and can eliminate inputs. Ridge penalizes squared weights. Forests average trees; boosting fits trees successively to residuals. The linear models and basic benchmarks connect to the course's Week 6 and Week 8 material. With roughly 300 months and no decision/action in the target, the project focused on supervised forecasts. Deeper networks would add estimation risk.

Year-over-year inflation uses a moving twelve-month window. Forecasting the change from t−1 to t+1 adds two new months and removes two known months from the prior year. The CPI-only rule estimates each incoming month's inflation as one twelfth of the latest annual inflation rate:

```text
predicted change = 2 × latest year-over-year inflation / 12
                   − (monthly CPI growth in t−12 + monthly CPI growth in t−11)
```

Among models within 5% of the lowest validation RMSE, choose the simplest, counting the benchmark as a candidate. The team introduced this criterion after inspecting initial test results. A separate 2026 confirmation was planned.

## Results


### T1 inflation

RMSE is in percentage points. Positive skill means lower RMSE. The interval compares paired errors for the same months against the CPI-only rule.

| Model | Validation RMSE | Test RMSE | Gain vs. rule | 90% interval vs. rule | Gain vs. persistence |
|---|---:|---:|---:|---:|---:|
| No-fit inflation rule | 0.302 | 0.563 | +0.0% | [0.0%, 0.0%] | +31.0% |
| Lasso | 0.192 | 0.564 | -0.2% | [-34.4%, 24.4%] | +30.8% |
| Linear (rule + oil) | 0.364 | 0.502 | +10.8% | [-10.5%, 23.7%] | +38.4% |
| Linear (rule only) | 0.316 | 0.552 | +2.0% | [-2.3%, 6.8%] | +32.3% |
| Ridge | 0.219 | 0.546 | +3.0% | [-32.0%, 28.5%] | +33.0% |
| Neural net (MLP) | 0.185 | 0.883 | -56.8% | [-106.3%, -26.2%] | -8.2% |
| Baseline (persistence) | 0.384 | 0.816 | -44.9% | [-83.2%, -14.8%] | +0.0% |

The CPI-only rule captured about 31% lower RMSE relative to no change, chiefly from the known base effect. The test period did not establish a stable incremental benefit from oil. Note 05's coefficients describe a historical explanatory fit; the walk-forward models were fitted annually.

The original rule-plus-oil regression scored 0.361 on validation and 0.503 on test (+38% versus persistence). The original 90% intervals versus persistence were [12.9%, 45.4%] for the rule and [12.3%, 57.0%] for rule plus oil. Overlap does not test their difference; the table directly compares paired errors. The linear alternative refits both the rule coefficient and the intercept. Its favorable test rank was identified post hoc.

### T2 unemployment

Each row uses the same 56 forecast origins in 2021–2025. Errors are percentage points. The two boosting fits use the same validation-selected settings.

| Method | RMSE | MAE |
|---|---:|---:|
| No change | 0.440 | 0.279 |
| Boosting with pandemic training rows | 1.264 | 0.887 |
| Boosting excluding pandemic training windows | 0.397 | 0.282 |

In the original fit, excluding 2020 only from scoring gave boosting RMSE/MAE of 1.205/0.829 versus 0.440/0.279 for persistence. The replication excludes training targets whose [t−1, t+3] window intersects calendar 2020 (origins October 2019 through January 2021). Feature definitions stay fixed. The reduction in errors supports sensitivity to pandemic training rows. This comparison cannot isolate a single predictor or justify changing the primary model after testing.

### T3 equity returns

Validation selected the historical mean. Directional accuracy of 64.8% equaled the share of positive test months.

## Interpretation and uncertainty

The CPI base effect accounts for most of the gain over persistence. Unemployment and equity returns showed no stable out-of-sample gains. Associations do not establish causality.

The 90% intervals assume approximately stationary test losses. We resample paired errors in blocks of six consecutive valid observations (2,000 repetitions, fifth and 95th percentiles). They exclude uncertainty from model selection, post hoc comparisons, and structural changes in 2026.

## Prespecified 2026 evaluation

Before viewing outcomes, fix the Lasso penalty, fifteen inputs, scaling procedure, and CPI rule. Fit once using labels available January 1, 2026 and freeze all parameters. For January–October origins, use only month-end information and score once the corresponding CPI values are released. Report each absolute error, MAE in percentage points, and direction matches over evaluable months (record zero separately). List missing months. Avoid retuning, adding the post hoc rule-plus-oil fit, or drawing significance conclusions from ten months. This replication did not evaluate 2026; the main project separately records the subsequent holdout.
