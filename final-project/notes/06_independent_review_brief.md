# Independent review brief · original request

Review the NYU Data Science Bootcamp team's final data checks and modeling draft. Report verified issues and strengths in plain language suitable for an early undergraduate in electrical and computer engineering. The original request asked for a Chinese reply and plain English for team-facing material.

## Scope and evidence

Use a separate working folder for new scripts and outputs. Treat the shared Colab and Slides as read-only. Identify anything you could not access or run. Report all planned comparisons and retain the stated test period.

Team cos(a): Alan Wu (modeling), Selina Zheng, Carolina Zhu, and Om Dash. The midterm used a Kaggle dataset of uncertain provenance. The final project uses Yahoo Finance and FRED downloads. The research question asks whether relationships between markets and macroeconomic indicators improve forecasts. The [shared notebook](https://colab.research.google.com/drive/1RsX7PAJuLxNXJlMzGRdhEIs6hGmVmzwo) has 79 cells, with cleaning in 0–63 and EDA in 64–78.

Inputs and evidence include the Yahoo S&P, Nasdaq, Dow, and gold CSVs; FRED CPIAUCSL, FEDFUNDS, GDPC1, UNRATE, DCOILWTICO, DEXUSEU, and DEXJPUS; the cleaned replica; notes 01–05; and the two results directories. The original Windows run used Python 3.14, scikit-learn 1.9.1, pandas 3.1.1, statsmodels, and yfinance. Run `verify_eda_shift.py` and `model_draft.py` against the bundled snapshots.

## Questions for the EDA reviewer

1. Check the backward as-of join using availability dates two months after CPI, rates, and unemployment, and five months after quarter-start for GDP. Verify the 6,372 × 12 table spanning August 30, 2000 to December 31, 2025.
2. Verify that month-end aggregation on the trading calendar shifts macro values forward. Compare each column to its original FRED reference month after applying −2/−5 shifts. The reported maximum discrepancy is zero on the check window.
3. Reproduce the original screen. Ten of 13 pairs peak at +3 before alignment and eleven at +1 afterwards. For oil/inflation check r=0.418 at +3 before alignment, 0.419 at +1 afterwards, and 0.268 at zero. Check whether oil/unemployment (about 0.39) reverses and disappears without 2020, and whether stocks/unemployment shows r around −0.16 to −0.22 at two to four months.
4. Inspect sample boundaries, especially forward-filled October 2025 gaps. Assess the choice of masking pandemic changes before pairwise correlation and the 3/√n screen across 28 pairs × 24 lags.

## Questions for the modeling reviewer

The monthly targets are inflation(t+1)−inflation(t−1), unemployment(t+3)−unemployment(t−1), and next-month S&P 500 return. Compare with persistence for the first two and the training mean for stocks. Use a second inflation benchmark, 2 × latest annual inflation / 12 minus the two outgoing monthly CPI changes.

The seven market features are current and three-month S&P returns, gold return, current and lagged oil returns, and the two currency returns. The eight macro features are `infl_last`, `infl_chg_last`, `base_effect`, `unrate_last`, `unrate_chg3_last`, `fedfunds`, `fedfunds_chg3`, and `gdp_avail`. Dow and Nasdaq are excluded because they overlap with the S&P.

Audit each feature and training label as of month-end. In particular, does the January cutoff include unpublished December macro data? Check GDP release alignment and training-only scaling. Verify the additive approximation to annual CPI change. Consider whether an AR(1) or seasonal naive forecast would provide a useful comparison.

Training ends in 2014. Validate on 2015–2019 and test on 2020–2025, refitting every January. Candidates include linear subsets, Ridge, Lasso, random forest, gradient boosting, and a five-seed shallow MLP with 4/8/16 hidden units. Assess the post hoc rule selecting the simplest candidate within 5% of the best validation RMSE. Examine moving-block bootstrap intervals (six observations, 2,000 draws, central 90%) and plan a one-time frozen 2026 check.

## Results to reproduce and challenge

- T1 validation MLP 0.188 and Lasso 0.192. Selected Lasso α≈0.147. Test RMSE: persistence 0.816, Lasso 0.563 (+31%, interval 6.5–48%), CPI rule 0.563, Ridge 0.539, MLP 0.862, rule-plus-oil linear regression 0.503. The historical Lasso in original units is 0.265 + 0.0152 × current oil return + 0.0096 × lagged oil return − 0.83 × base effect.
- T2 validation boosting improved 25%. In testing, the models lost to persistence. Investigate the −174% result after excluding 2020 and distinguish scoring exclusions from training exclusions.
- T3 Lasso coefficients were all zero. Directional accuracy of 64.8% equaled the share of up months.
- Evaluate simple alternatives such as a gasoline proxy, lagged inflation, or Elastic Net. Distinguish association, timing, prediction, and causal claims.

Return a severity-ranked list with file and line or cell references, consequences and proposed fixes, the numerical checks actually run, findings that hold up, and a three-to-five-sentence presentation recommendation.
