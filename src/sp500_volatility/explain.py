import pandas as pd
from sklearn.inspection import permutation_importance

from sp500_volatility.transforms import TARGET


N_SAMPLE = 50_000
RANDOM_STATE = 42


def permutation_importances(model, df: pd.DataFrame, n_sample: int = N_SAMPLE, n_repeats: int = 5) -> pd.Series:
    """RMSE increase when each feature is shuffled, on a fixed random sample of df."""
    sample = df.sample(n = min(n_sample, len(df)), random_state = RANDOM_STATE)
    features = list(model.feature_names_in_)
    result = permutation_importance(
        model,
        sample[features],
        sample[TARGET],
        scoring = 'neg_root_mean_squared_error',
        n_repeats = n_repeats,
        random_state = RANDOM_STATE,
    )
    return pd.Series(result.importances_mean, index = features).sort_values(ascending = False)
