# Can financial markets help forecast the U.S. economy?

[Chinese edition](README%28CN%29.md) · [Final presentation (14 slides)](final-project/slides/Final-Presentation.pptx) · [Modeling notebook](final-project/colab_section/colab_modeling_section.ipynb) · [Python version](final-project/colab_section/colab_modeling_section_test.py)

For our NYU Data Science Bootcamp final project, we compared monthly forecasts from market and macroeconomic indicators with simple benchmarks. We aligned Yahoo Finance prices and FRED releases to the information available at each forecast date. Alan Wu led modeling on a team with Om Dash, Selina Zheng, and Carolina Zhu.

## What the forecasts showed

| Target at month-end | Benchmark | Result |
|---|---|---|
| Next month's year-over-year CPI inflation relative to the latest release | A CPI-only rule that accounts for the two months dropping out of the annual comparison | The rule cut test RMSE by about 31% relative to predicting no change. A Lasso model using oil prices essentially tied the rule in 2020–2025. |
| Unemployment three months ahead relative to the latest release | No change | No consistent improvement. Including pandemic observations in training materially changed later predictions. |
| Next month's S&P 500 return | Historical mean return | The validation procedure selected the historical mean. |
| Change in the federal funds rate over three months (exploratory) | Continue the previous three-month change | The simple momentum rule ranked first in validation. |

We selected model settings using 2015–2019 and evaluated forecasts for 2020–2025. The team added its simplicity criterion after seeing initial test results. A separate check froze the inflation model before scoring January–August 2026. Lasso's mean absolute error was **0.341 percentage points**, versus **0.597** for the CPI-only rule. It had the smaller absolute error in seven of eight months. Missing historical CPI prevented evaluation of September and October. [Monthly predictions](final-project/results/holdout_2026/monthly_predictions.csv) · [Holdout interpretation](final-project/notes/08_2026_holdout.md)

## Explore the work

| Question | Files |
|---|---|
| How were forecasts and release lags implemented? | [Notebook, generator and test log](final-project/colab_section) · [Modeling script](final-project/model_draft.py) · [EDA alignment](final-project/verify_eda_shift.py) |
| How were reviewer feedback and the pandemic handled? | [Review fixes](final-project/review_fixes.py) · [Frozen-model evaluation](final-project/holdout_2026.py) · [Pandemic sensitivity](final-project/covid_effect.py) |
| Did additional predictors or models help? | [Feature experiments](final-project/explore_combos.py) · [Model comparisons](final-project/explore_models.py) |
| Where are the inputs and outputs? | [Historical snapshots](final-project/data_snapshot) · [2026 snapshots](final-project/data_snapshot_2026) · [Metrics and logs](final-project/results) · [Presentation materials](final-project/slides) |
| How did the conclusions evolve? | [Research notes 01–11](final-project/notes) · [Initial audit](final-project/independent-audit) · [Review responses](final-project/notes/07_review_responses.md) |

The [independent replication](DS_Bootcamp_Final_Model_verified) applies the publication delay to inflation and unemployment training labels. It also counts equity indices once and screens lead–lag correlations against the original 672 comparisons. The replication's inflation Lasso test RMSE was 0.564, compared with 0.563 in the main project's review. Each directory contains its own scripts and outputs. [Side-by-side metrics](DS_Bootcamp_Final_Model_verified/results/model_draft/test_metrics_old_new.csv) · [Replication notes](DS_Bootcamp_Final_Model_verified/notes/04_modeling_notes.md)

## Reproduce the independent analysis

From the repository root, install the Python dependencies and run:

```sh
python -m pip install -r final-project/requirements.txt
python DS_Bootcamp_Final_Model_verified/verify_eda_shift.py
python DS_Bootcamp_Final_Model_verified/model_draft.py
```

These commands update the replication's results directory using the bundled snapshots. The final notebook also supports online data downloads, whose values may change with revisions. The archived CSVs, parameter JSON, and run logs record the published experiments. The root-level `build_verified_notes.py` regenerates the historical comparison tables and replication notes.
