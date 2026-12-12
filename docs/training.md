# Machine learning approach

The metrics and why I chose them are explained in [evaluation.md](evaluation.md).

The split is by time, never random: train until 2018-12-31, validation from 2019 to 2021, test from 2022. The target looks 5 trading days ahead, so I remove the last 5 dates of train and validation. Otherwise some targets would contain returns from the next block.

I train four candidates on train and score them on validation: a linear regression on `rv_5d`, `rv_20d` and `rv_60d` (the classic volatility forecast), a random forest on all features, a `HistGradientBoostingRegressor` on all features, and the same random forest trained without outliers. The forest and the boosting are tuned by hand on a small grid of 4 combinations each, as in the course, and the forest without outliers on 2.

For the last candidate, an Isolation Forest flags 1% of the training rows as outliers and I remove them before fitting. Validation and test keep all their rows, otherwise the score would be measured on easier weeks.

The rule is to keep the candidate with the lowest validation RMSE. The random forest wins with 0.02617. The boosting is close but a bit worse (0.02645), and the linear regression, with only three features, stays behind (0.02893). Removing the outliers makes the forest slightly worse (0.02655): the removed rows are mostly crisis periods, which the model needs to see.  The chosen forest has an RMSE of 0.0230 on train against 0.0262 on validation, so it overfits a little, but the gap stays moderate.

The chosen forest (`min_samples_leaf=50`, `max_features=1.0`) is retrained on train + validation, then scored once on the test set. `uv run train` does all of this and saves the trace in `models/results.json`.
