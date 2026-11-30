from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr
from sklearn.inspection import permutation_importance

from sp500_volatility.transforms import TARGET


N_SAMPLE = 50_000
RANDOM_STATE = 42


def permutation_importances(model, df: pd.DataFrame, n_sample: int = N_SAMPLE, n_repeats: int = 5) -> pd.Series:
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


def spearman_correlation(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    corr = spearmanr(df[features]).correlation
    return pd.DataFrame(corr, index = features, columns = features)


def correlation_linkage(corr: pd.DataFrame) -> np.ndarray:
    return hierarchy.linkage(squareform(1 - corr.values, checks = False), method = 'average')


def correlated_groups(linkage: np.ndarray, features: list[str], threshold: float) -> list[list[str]]:
    groups = defaultdict(list)
    for feature, cluster_id in zip(features, hierarchy.fcluster(linkage, threshold, criterion = 'distance')):
        groups[cluster_id].append(feature)
    return list(groups.values())
