# Round three: ten additional model families · November 28, 2026

`explore_models.py` used round two's 20 features. The model families and grids were written before this run. Each family was tuned on 2015–2019; all 2020–2025 results are available in `results/explore_models/all_results.csv` and `results/explore_models_log.txt`. Repeated inspection makes this an exploratory comparison.

| Family | Approach |
|---|---|
| Elastic Net | Combine L1 and L2 penalties. |
| Huber | Reduce the influence of large residuals in a linear regression. |
| Quadratic features + Ridge | Add squares and pairwise interactions and regularize the coefficients. |
| PCR | Regress on principal components of the predictors. |
| PLS | Construct latent directions using information about the target. |
| KNN | Average outcomes from the k closest historical observations. |
| RBF SVR | Fit a smooth nonlinear support-vector regression. |
| Decision tree | Split observations using conditional rules. |
| Extra Trees | Average trees with randomized split thresholds. |
| Histogram gradient boosting | Fit boosted trees using histogram bins and L2 regularization. |

### Inflation

| Model | Validation skill vs. persistence | Test skill vs. persistence | Test skill vs. CPI rule |
|---|---:|---:|---|
| Round-one Lasso | +50% | +31% | 0% |
| Elastic Net | +43% | +33% | +2.5% [−34, 29] |
| SVR | +44% | +24% | −10% |
| Histogram boosting | +36% | +29% | −3% |
| Extra Trees | +33% | +24% | −10% |
| CPI-only rule | +21% | +31% | — |
| Quadratic features + Ridge | +23% | −75% | −154% |

Elastic Net performed similarly to Lasso. Polynomial terms magnified extreme 2020 inputs outside the training range, producing large errors. The earlier neural network also struggled with extrapolation.

### Unemployment, stocks, and interest rates

Extra Trees led unemployment validation (+20%) but scored +0.3% on the full test and −10% on calmer months. KNN (k=40) and SVR predicted near-zero changes and roughly tied persistence. For the S&P 500, test gains ranged from −8% to +0.6%, with little evidence of repeatable improvement. For rates, the simple momentum forecast led validation (+22.5%). Huber gained 24% in testing but had ranked below momentum in validation.

Across three rounds the project examined about 20 families and more than 100 settings. The expansion did not displace the earlier benchmarks. Roughly 300 monthly observations and unusually large 2020–2022 inputs restricted how confidently we could compare flexible models.
