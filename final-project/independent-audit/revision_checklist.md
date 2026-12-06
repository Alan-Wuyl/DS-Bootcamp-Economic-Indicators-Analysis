# Revision request following the independent audit

Historical instructions to the modeling author. The reviewer reproduced the results and asked for scoped edits, reruns of affected scripts, a file-and-line change list, and old/new T1 and T2 figures. The original request specified Chinese for the response and plain English for team-facing material.

1. **January refits.** In model_draft.py (original line 211), move the macro-label cutoff from MonthEnd(h) to MonthEnd(h+1). December CPI and unemployment are still unpublished on January 1. Expect one fewer training row per year for each macro target. Compare test_metrics.csv and summary.csv; verify the actual direction of changes by running the code.
2. **Inflation headline.** In note 04 and the summary interpretation, lead with the approximately zero increment over the CPI-only rule. About 31% improvement over no change is already achieved by accounting for the two months leaving the annual CPI window.
3. **Omitted linear comparison.** Add Linear (rule + oil), original test RMSE 0.503 (+38% versus persistence), validation 0.361. Label it a post hoc observation. The rule scored 0.563; the two original 90% intervals versus persistence were [12.9%, 45.4%] and [12.3%, 57.0%]. Independent confirmation would be needed to promote this result.
4. **EDA.** Replace the general claim of thirteen strong links with the oil/inflation finding (about 0.42) and weaker S&P/unemployment observation (about −0.22). The search covered 28 pairs × 24 lags. Use a 5% familywise Bonferroni cutoff (about 0.23) or a block-bootstrap maximum absolute correlation, and count only one broad equity signal. The three index correlations round to 0.95, 0.91, and 0.81.
5. **Unemployment sensitivity.** Include absolute RMSE/MAE for persistence (0.440/0.279) and boosting (1.205/0.829). The original −174% excludes only 2020 test months. Repeat with pandemic training windows excluded and report the result.
6. **Intervals.** Explain the stationarity assumption for block resampling in note 04 and the model comments. The intervals concern sampling uncertainty in the scored months.
7. **Boundaries and vintages.** Also exclude the January 2021 change from December 2020. Retain the note on revised GDP.
8. **Prespecified evaluation.** Freeze Lasso and the CPI rule, then report monthly absolute errors, MAE, and direction counts without tuning or small-sample significance tests.

Preserve the −2/−5 alignment and zero-difference verification, the rule 2 × infl_last / 12 − base_effect, feature availability including GDP's five months, training-only scaling, the original illustrative three-variable coefficients, and the distinction between association and causality.
