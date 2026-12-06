# How Lasso selected the inflation predictors · November 27, 2026

The example uses 227 monthly training observations from 2001–2019. Ordinary least squares chooses an intercept and a weight for each of 15 inputs by minimizing mean squared error. In standardized units, the base effect carried −0.556, current oil +0.218, and lagged oil +0.206. GDP (+0.126), interest rates (+0.125), gold (+0.043), and several other markets (roughly 0.003–0.03) also received weight. With few observations, some of those associations may reflect noise.

Lasso adds a penalty proportional to the sum of absolute weights. A predictor must reduce error enough to justify its weight. The absolute-value penalty can push coefficients exactly to zero. Ridge instead penalizes squared weights: at 0.01 the squared penalty is only 0.0001, so small coefficients typically remain.

| Penalty α | Nonzero coefficients | Example |
|---:|---:|---|
| 0.0001 | 15 | Close to ordinary least squares |
| 0.01 | 13 | Most inputs remain |
| 0.05 | 7 | Two oil terms, the base effect, and several small weights |
| 0.147 | 3 | Current oil return, lagged oil return, base effect |
| 0.3 | 2 | Base effect and a small current-oil weight |
| 0.6 | 0 | Constant prediction |

We compared 22 penalties on 2015–2019 validation RMSE. Scaling is important: oil returns have a standard deviation around 9%, while the base effect is around 0.5. Fit the mean and standard deviation on training data before applying the penalty.

In the original units, the historical fit gives:

```text
Change in inflation (pp) ≈ 0.265 + 0.0152 × current oil return (%)
                                + 0.0096 × previous oil return (%)
                                − 0.83 × base effect
```

If oil gains 10% this month, is flat the previous month, and the outgoing months contribute 0.5, the prediction is 0.265 + 0.152 − 0.415 ≈ 0. The oil and base-effect contributions nearly cancel. The annual walk-forward model refits yearly; these particular coefficients illustrate the 2001–2019 fit.

Lasso models a linear relationship and shrinks genuine effects along with noise. The current-oil standardized coefficient falls from 0.218 to 0.138. This trades some bias for stability. The coefficients describe associations.

```python
from sklearn.linear_model import Lasso
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

model = make_pipeline(StandardScaler(), Lasso(alpha=0.147))
model.fit(X_train, y_train)
model.predict(X_test)
```
