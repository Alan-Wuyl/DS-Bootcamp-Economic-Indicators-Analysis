# Data and exploratory analysis · November 27, 2026

This initial review used the shared Final.ipynb (79 cells, cleaning in cells 0–63 and EDA in 64–78). The timing and outlier explanations below were hypotheses at this stage. Note 03 reports the subsequent checks.

## Series and units

| Column | Frequency | Interpretation |
|---|---|---|
| SP500_Close | Trading days | Closing level of the S&P 500, a broad U.S. large-cap index. |
| NASDAQ_Close | Trading days | Nasdaq Composite, with greater exposure to technology stocks. |
| DOW_Close | Trading days | Dow Jones Industrial Average, covering 30 large companies. The three indices tend to move together. |
| Gold_Price | Trading days | Gold futures (Yahoo GC=F), often used as a safe-haven asset. |
| Oil_Price | Trading days | WTI spot crude in dollars per barrel. Prices briefly reached about −$37 on April 20, 2020 amid storage constraints. |
| USD_per_EUR | Trading days | Dollars per euro. A rise means a stronger euro relative to the dollar. |
| JPY_per_USD | Trading days | Yen per dollar. A rise means a stronger dollar relative to the yen. |
| Inflation_Rate | Monthly | Year-over-year CPI change in percent. At 3%, the basket costs approximately 3% more than a year earlier. |
| Interest_Rate | Monthly average | Effective federal funds rate (FEDFUNDS), a measure of overnight rates influenced by monetary policy. |
| Unemployment_Rate | Monthly | Unemployed people as a share of the labor force. |
| GDP_Growth | Quarterly | Year-over-year growth in inflation-adjusted output. |

Unemployment is usually published early the following month and CPI around midmonth. The advance GDP estimate arrives about a month after quarter-end and is subsequently revised. The policy rate is observable much sooner.

## From source data to 6,372 trading days

1. Download the indices and gold from Yahoo Finance. Use FRED for CPI, interest rates, real GDP, unemployment, WTI, and the two exchange rates.
2. Calculate inflation as the 12-month percentage change in CPI and real GDP growth as the four-quarter percentage change.
3. Use S&P 500 trading dates as the left-hand calendar for the other daily series.
4. Assign an availability date to each macro observation. The cleaning notebook adds two months to the monthly series and five months to the date marking the start of a GDP quarter. A backward as-of join takes the latest available observation on each trading date. For May 15, 2020, this places March unemployment (4.4%) in the table, although April's 14.8% had actually been published on May 8. The conservative lag guards against looking ahead.
5. Gold sets the first complete date, August 30, 2000. Carry prices forward for at most three days across different holiday calendars. The notebook also carried forward inflation and unemployment for 22 trading days in December 2025. The availability shift points to missing October 2025 data; the initial review did not verify the reason. EDA filled 17 remaining oil gaps.
6. The replica has 6,372 rows and 12 columns through December 31, 2025.

## What the original plots showed

The notebook takes month-end observations, computes market percentage returns and first differences of macro series, and compares roughly 300 months. Differencing reduces the spurious correlation that arises when two levels trend upward. In the 2001, 2008, and 2020 recession plots, stocks sold off before or alongside rising unemployment. Unemployment approached 10% in 2009 and 15% in 2020. Oil moved sharply and gold held up relatively well.

The original same-month heatmap showed only oil and rates (−0.14) beyond the rough 0.11 threshold. Cross-correlation paired X this month with Y at lag k. Oil and inflation peaked at +3 months (r = 0.42), stocks and unemployment near +3/+4 (about −0.23), and rates versus stocks near −3. Across seven markets, four macro series, and 24 nonzero lags, the original summary reported 12 pairs above 3/√n, ten at exactly +3 months.

## Why the dates and the pandemic matter

A macro observation in the cleaned table is indexed by availability. March inflation in that table may describe January. This moves a same-month relationship to +2 and a true one-month lead to +3. GDP was shifted five months; a peak at +7 could correspond to about +2 on a quarterly series. Use reference months to study economic timing and availability dates to build forecast features.

April 2020 unemployment jumped roughly ten percentage points versus ordinary changes of 0.1–0.2; oil nearly doubled in May. A single extreme pair can dominate Pearson correlation. The old +1 oil-to-unemployment peak becomes −1 after undoing the shift. Its direction and sensitivity to removing 2020 require a direct check.

The screen searches 672 combinations. Serial correlation and multiple comparisons complicate the original pointwise threshold. GDP changes are often zero when quarterly figures are carried forward. Year-over-year CPI already averages across a twelve-month window, and energy enters the consumer basket. The three stock indices overlap substantially. FRED snapshots also contain revised data, especially GDP, whereas forecasters would have seen earlier releases.

Exchange-rate signs, chronological order, uniqueness of dates, and the exceptional negative oil price were checked. The planned follow-up was to reproduce the snapshots, reverse the shifts, and compare lead–lag results with and without 2020 before choosing the modeling design.
