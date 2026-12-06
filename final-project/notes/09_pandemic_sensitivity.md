# How the 2020 pandemic affected the models · November 28, 2026

Source: `covid_effect.py` and `results/covid_effect_log.txt`. Data end in December 2025.

| Monthly change | 2000–2019 standard deviation | Largest observation in the study | Size in standard deviations |
|---|---:|---|---:|
| Unemployment | 0.16 percentage points | April 2020, +10.4 pp | 65 |
| Oil return | 9.2% | May 2020, +85% | 9 |
| S&P 500 return | 4.2% | October 2008, −17% | 4 |
| Inflation | 0.45 pp | November 2008, −2.6 pp | 6 |

Unemployment and oil stand out in 2020. Stocks and inflation had their most extreme monthly changes in the 2008 financial crisis.

## How boosting responded

The unemployment target compares the rate three months ahead with the latest published rate. Its ordinary standard deviation was 0.43 pp. The January 2020 forecast origin had a target of +11.2 pp; later origins included −6.4 and −5.4. Before the shock, unemployment was near 3.5%. A tree can split on that low level and associate it with a later surge. The importance of the latest unemployment level dropped from 0.52 to 0.005 when pandemic training observations were removed.

| 2022 forecast origin | Actual change (pp) | Fit including 2020 | Fit excluding pandemic rows |
|---|---:|---:|---:|
| June | −0.1 | +3.62 | +0.26 |
| September | −0.1 | +3.24 | +0.11 |
| December | −0.1 | +2.30 | +0.15 |

When unemployment returned to around 3.6%, the first fit repeatedly forecast jumps. Excluding pandemic rows shifted importance toward recent unemployment changes, interest-rate changes, and three-month stock returns. RMSE fell from about 1.2 to 0.38 versus 0.44 for persistence. Linear models cannot express the same threshold rule, although extreme observations can still move their slopes.

## Correlations and reporting

Oil returns in month t and unemployment changes in t+1 had r=−0.377 in the full sample and −0.113 without 2020. The March oil collapse and April unemployment spike contribute a large product of deviations from the two means. Shared exposure to the pandemic makes a causal interpretation unwarranted.

Inflation changed less abruptly. In the original test, Lasso's improvement over persistence was +31% with 2020 and +28.5% without it. Report both analyses. Pandemic indicators or robust losses such as Huber are possible sensitivity checks, but a single episode offers limited information about the next shock.
