# Evaluation

I measure quality with the RMSE on `rv_next5`, which is in the same unit as the target. MAE and R² are reported next to it. I chose the RMSE because it penalizes big errors heavily, and the costly mistake here is missing a very turbulent week.

Scores on the test set (2022-01-03 to 2026-09-25), for the final model and the two baselines:

| | RMSE | MAE | R² |
|---|---|---|---|
| Random forest | 0.0241 | 0.0147 | 0.304 |
| Persistence (`rv_5d`) | 0.0316 | 0.0197 | -0.196 |
| VIX rescaled | 0.0314 | 0.0186 | -0.182 |

The model beats both baselines on every metric, with an RMSE about 23% lower. Both baselines have a negative R²: they do worse than simply predicting the average volatility of the period.

The R² falls from 0.485 in validation to 0.304 in test, while the RMSE improves (0.0262 to 0.0241). The test period is calmer, with no week like March 2020, so there is less variance to explain.

In real use, the model is usefull to rank stocks by expected risk for the coming week. It cannot anticipate a crash: its inputs are past volatility and the VIX.

In `notebooks/split-train-eval.ipynb`, the permutation importance puts `range_5d` first and gives almost nothing to `rv_5d` and `rv_20d`. These variables are strongly correlated: with one of them per group, `rv_5d` becomes the most important, so near zero means redundant here, not useless.
