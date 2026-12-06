# Modeling design and original results · November 27, 2026

Run `model_draft.py` with the Yahoo Finance and FRED files in `data_snapshot/`. The metrics, coefficient tables, run log, and test prediction plots are under `results/model_draft/`.

## Forecast design

At the end of month t we observe market prices and the federal funds rate through t, CPI and unemployment through t−1, and GDP for quarters that ended at least two months earlier. These availability rules are applied to the original series separately from the EDA cleaning shifts.

| Task | Target | Benchmark |
|---|---|---|
| T1 | Inflation(t+1) − inflation(t−1), percentage points | No change and the CPI-only base-effect rule |
| T2 | Unemployment(t+3) − unemployment(t−1), percentage points | No change |
| T3 | S&P 500 return in t+1, percent | Historical mean return |

Train on 2001–2014, select settings on 2015–2019, and report 2020–2025 forecasts. Splits follow the forecast origin and preserve chronological order. Each January the procedure refits on historical rows. The original label cutoff and its subsequent correction are documented in the independent audit.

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

| Model | Validation RMSE | Test RMSE | Skill vs. no change | 90% interval |
|---|---:|---:|---:|---|
| No change | 0.384 | 0.816 | 0% | — |
| CPI-only rule | 0.303 | 0.563 | +31% | [13%, 45%] |
| Selected Lasso | 0.192 | 0.563 | +31% | [6.5%, 48%] |
| Ridge | 0.218 | 0.539 | +34% | [9%, 51%] |
| Neural network (lowest validation RMSE) | 0.188 | 0.862 | −6% | [−51%, 20%] |

Lasso retained the current and previous oil returns and the base effect. Its validation RMSE of 0.192 was about 35% below the 0.294 base-effect-only linear regression. On the test period, the CPI-only rule matched Lasso. The neural network extrapolated poorly during the 2020–2022 oil swings. See note 07 for the later review of the rule-plus-oil alternative and the stronger benchmark.

### T2 unemployment

Gradient boosting improved validation RMSE by 25% but lost to persistence in testing. The April 2020 surge and subsequent decline influenced later fits. After excluding 2020 from scoring, random forest roughly matched persistence; other models did worse.

### T3 S&P 500 returns

Lasso shrank all coefficients to zero. Directional accuracy of 64.8% equals the fraction of positive test months, as with predicting a rise every month.

## Interpretation

The clearest improvement over no change was for inflation, largely from the known base effect. Oil's additional value varied across periods. Unemployment and stock returns showed no stable improvement over their benchmarks. The comparisons do not establish causality.
