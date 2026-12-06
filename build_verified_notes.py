"""Rebuild the replication's side-by-side metrics and English modeling note."""
from pathlib import Path
import re

import pandas as pd


ROOT = Path(__file__).resolve().parent
ORIGINAL = ROOT / "final-project" / "results" / "model_draft"
REPLICATION = ROOT / "DS_Bootcamp_Final_Model_verified"
RESULTS = REPLICATION / "results" / "model_draft"
NOTE = REPLICATION / "notes" / "04_modeling_notes.md"


def compare_versions(name, keys):
    versions = []
    for directory in (ORIGINAL, RESULTS):
        frame = pd.read_csv(directory / f"{name}.csv")
        versions.append(frame[frame.task.str.startswith(("T1", "T2"))])
    compared = versions[0].merge(
        versions[1], on=keys, suffixes=("_old", "_new"), validate="one_to_one"
    )
    compared.to_csv(RESULTS / f"{name}_old_new.csv", index=False, encoding="utf-8-sig")


def models_for(frame, task):
    return frame[frame.task == task].set_index("model")


def write_note():
    test = pd.read_csv(RESULTS / "test_metrics.csv")
    validation = models_for(pd.read_csv(RESULTS / "validation_best_per_family.csv"), "T1_inflation")
    inflation = models_for(test, "T1_inflation")
    log = (RESULTS / "run_log.txt").read_text(encoding="utf-8-sig")
    rule = "No-fit inflation rule"
    persistence = "Baseline (persistence)"
    benchmark_rmse = {
        rule: float(re.search(r"validation no-fit inflation rule RMSE = ([.\d]+)", log)[1]),
        persistence: float(re.search(r"validation baseline \(persistence\) RMSE = ([.\d]+)", log)[1]),
    }
    design, marker, _ = NOTE.read_text(encoding="utf-8").partition("## Results\n")
    if not marker:
        raise ValueError(f"Missing results heading in {NOTE.name}")
    rows = [design + marker, """
### T1 inflation

RMSE is in percentage points. Positive skill means lower RMSE. The interval compares paired errors for the same months against the CPI-only rule.

| Model | Validation RMSE | Test RMSE | Gain vs. rule | 90% interval vs. rule | Gain vs. persistence |
|---|---:|---:|---:|---:|---:|"""]
    for name in (rule, "Lasso", "Linear (rule + oil)", "Linear (rule only)", "Ridge", "Neural net (MLP)", persistence):
        r = inflation.loc[name]
        val = benchmark_rmse[name] if name in benchmark_rmse else validation.loc[name, "RMSE"]
        rows.append(f"| {name} | {val:.3f} | {r.RMSE:.3f} | {r['skill_vs_rule_%']:+.1f}% | "
                    f"[{r.rule_skill_90_low:.1f}%, {r.rule_skill_90_high:.1f}%] | {r['skill_%']:+.1f}% |")
    rows.append("""
The CPI-only rule captured about 31% lower RMSE relative to no change, chiefly from the known base effect. The test period did not establish a stable incremental benefit from oil. Note 05's coefficients describe a historical explanatory fit; the walk-forward models were fitted annually.

The original rule-plus-oil regression scored 0.361 on validation and 0.503 on test (+38% versus persistence). The original 90% intervals versus persistence were [12.9%, 45.4%] for the rule and [12.3%, 57.0%] for rule plus oil. Overlap does not test their difference; the table directly compares paired errors. The linear alternative refits both the rule coefficient and the intercept. Its favorable test rank was identified post hoc.

### T2 unemployment

Each row uses the same 56 forecast origins in 2021–2025. Errors are percentage points. The two boosting fits use the same validation-selected settings.

| Method | RMSE | MAE |
|---|---:|---:|""")
    unemp = models_for(test, "T2_unemployment")
    sensitivity = pd.read_csv(RESULTS / "T2_exclude_2020_training.csv").set_index("model")
    for label, row, rmse, mae in [
        ("No change", unemp.loc[persistence], "RMSE_no2020", "MAE_no2020"),
        ("Boosting with pandemic training rows", unemp.loc["Gradient boosting"], "RMSE_no2020", "MAE_no2020"),
        ("Boosting excluding pandemic training windows", sensitivity.loc["Gradient boosting"], "RMSE", "MAE"),
    ]:
        rows.append(f"| {label} | {row[rmse]:.3f} | {row[mae]:.3f} |")
    rows.append("""
In the original fit, excluding 2020 only from scoring gave boosting RMSE/MAE of 1.205/0.829 versus 0.440/0.279 for persistence. The replication excludes training targets whose [t−1, t+3] window intersects calendar 2020 (origins October 2019 through January 2021). Feature definitions stay fixed. The reduction in errors supports sensitivity to pandemic training rows. This comparison cannot isolate a single predictor or justify changing the primary model after testing.

### T3 equity returns

Validation selected the historical mean. Directional accuracy of 64.8% equaled the share of positive test months.

## Interpretation and uncertainty

The CPI base effect accounts for most of the gain over persistence. Unemployment and equity returns showed no stable out-of-sample gains. Associations do not establish causality.

The 90% intervals assume approximately stationary test losses. We resample paired errors in blocks of six consecutive valid observations (2,000 repetitions, fifth and 95th percentiles). They exclude uncertainty from model selection, post hoc comparisons, and structural changes in 2026.

## Prespecified 2026 evaluation

Before viewing outcomes, fix the Lasso penalty, fifteen inputs, scaling procedure, and CPI rule. Fit once using labels available January 1, 2026 and freeze all parameters. For January–October origins, use only month-end information and score once the corresponding CPI values are released. Report each absolute error, MAE in percentage points, and direction matches over evaluable months (record zero separately). List missing months. Avoid retuning, adding the post hoc rule-plus-oil fit, or drawing significance conclusions from ten months. This replication did not evaluate 2026; the main project separately records the subsequent holdout.
""")
    NOTE.write_text("\n".join(rows), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    compare_versions("test_metrics", ["task", "model"])
    compare_versions("summary", ["task"])
    write_note()
