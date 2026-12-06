# Release lags, heatmaps, and market leads · November 27, 2026

## Where the lag comes from

The FRED date identifies the observation period. For example, April 2020 unemployment is recorded as 14.8% on April 1, although the figure was released May 8. April CPI also became available in May. The team approximated those release schedules with an availability date two months after the monthly observation date, or five months after the start of a GDP quarter.

For a forecast issued April 30, using April unemployment would give the model information unavailable that day. The conservative two-month convention supplies February unemployment (3.5%). A model trained on later releases could appear to perform well in a backtest through information leakage.

## Reading the heatmap

Each cell measures the linear association of two monthly changes. A correlation of +1 means perfect positive alignment, −1 perfect negative alignment, and zero implies no linear association. Stock and gold prices can both rise over decades; comparing monthly changes asks whether unusually large movements occur together. For about 300 independent observations, ±0.11 is a rough pointwise 95% noise band.

Near-zero same-month correlation can coexist with a delayed, nonlinear, or crisis-specific relationship. Here there is an additional timing problem: a heatmap built from release-shifted columns compares this month's market with an earlier month's economic conditions.

## What a market lead means

Stocks can react to expectations before firms cut jobs. Sequence alone cannot establish causality. Suppose stocks fall and unemployment rises in June. A two-month shift displays April unemployment in June, May unemployment in July, and June unemployment in August. Even simultaneous events now appear two months apart.

This affects five interpretations in the initial presentation:

1. True same-month relationships may appear at +2.
2. Ten of the twelve original hits shared a +3 lag, consistent with a one-month lead plus the imposed two-month delay.
3. The oil/unemployment peak at +1 changes sign in time to −1 after correction. The April unemployment jump and May oil rebound are plausible drivers.
4. GDP at +7 could correspond to about +2 after reversing its five-month shift.
5. Taking the three-month lead literally could lead the group to choose the wrong unemployment forecast horizon.

For descriptive EDA, compare the months the values describe. For prediction, use the latest observations available at the forecast date. These were hypotheses awaiting the reproduction documented in note 03.
