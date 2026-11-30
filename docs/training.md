# Machine learning approach

I measure quality with the RMSE on `rv_next5`, which is in the same unit as the target. MAE and R² are reported next to it.

The split is by time, never random: train until 2018-12-31, validation from 2019 to 2021, test from 2022. The target looks 5 trading days ahead, so I remove the last 5 dates of train and validation. Otherwise some targets would contain returns from the next block.

I train three candidates on train and score them on validation: a linear regression on `rv_5d`, `rv_20d` and `rv_60d` (the classic volatility forecast), a random forest on all features, and a `HistGradientBoostingRegressor` on all features. The forest and the boosting are tuned by hand on a small grid of 4 combinations each, as in the course.

The rule is to keep the candidate with the lowest validation RMSE. The random forest wins with 0.02617. The boosting is close but a bit worse (0.02645), and the linear regression, with only three features, stays behind (0.02893).

The chosen forest (`min_samples_leaf=50`, `max_features=1.0`) is retrained on train + validation, then scored once on the test set. `uv run train` does all of this and saves the trace in `models/results.json`.
