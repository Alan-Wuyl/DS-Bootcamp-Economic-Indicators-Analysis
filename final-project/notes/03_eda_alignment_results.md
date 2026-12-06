# Checking the release-delay explanation · November 27, 2026

The script `verify_eda_shift.py` reproduced the 6,372 × 12 table from August 30, 2000 to December 31, 2025. The first twelve lead–lag entries matched the Colab screenshot to two decimals. A thirteenth, Dow/GDP at lag six (0.174), barely cleared the 0.172 threshold; a source revision was one possible explanation. Within the comparison window, all four macro series matched their FRED reference-month values after shifts of −2 and −5 months (maximum absolute differences zero).

| Original descriptive screen | A: release-shifted | B: reference months | C: B excluding 2020 |
|---|---:|---:|---:|
| Months | 304 | 299 | 287 |
| Pairs above 3/√n | 13 | 13 | 13 |
| Peak lags | Ten at +3 | Eleven at +1 | Six at one or two months; remaining peaks at ±7 to ±12 |
| Same-month cells above the pointwise threshold, out of 28 | 1 | 5 | 3 |

For oil/inflation, A at +3 (0.418) corresponds to B at +1 (0.419). A at +2 (0.267) corresponds to B at zero (0.268). The result weakens the original claim of a general three-month market lead. The oil/inflation relationship remains around 0.41 after excluding 2020. Oil/unemployment reverses direction after alignment and fades when 2020 is removed. The stock/unemployment relationship spreads across two to four months (about −0.16 to −0.22). Stock/rate peaks move, and GDP peaks near the edge of the ±12-month window are difficult to interpret with annual growth and quarterly data. Relative timing between two macro series shifted by the same amount is preserved.

This table reproduces the historical screen. The independent replication applies a multiple-comparison threshold and counts the overlapping equity indices once.
