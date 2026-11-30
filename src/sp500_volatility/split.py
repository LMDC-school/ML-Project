import pandas as pd


# Split by time, never randomly, so the model is always tested on a period it has not seen
TRAIN_END = '2018-12-31'
VALID_END = '2021-12-31'
# The target looks 5 trading days ahead, so the last 5 dates of a block would see the next block
EMBARGO_DAYS = 5


def drop_last_dates(df: pd.DataFrame, n_dates: int, date_col: str = 'date') -> pd.DataFrame:
    """Remove the rows of the last n_dates distinct dates of df."""
    dates = df[date_col].drop_duplicates().sort_values()
    return df[~df[date_col].isin(dates.iloc[-n_dates:])]


def time_split(
    df: pd.DataFrame,
    train_end: str = TRAIN_END,
    valid_end: str = VALID_END,
    embargo: int = EMBARGO_DAYS,
    date_col: str = 'date',
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split df into train (up to train_end), validation (up to valid_end) and test
    (everything after), removing the last `embargo` dates of train and validation.
    """
    dates = df[date_col]
    train = df[dates <= train_end]
    valid = df[(dates > train_end) & (dates <= valid_end)]
    test = df[dates > valid_end]
    train = drop_last_dates(train, embargo, date_col)
    valid = drop_last_dates(valid, embargo, date_col)
    return train.copy(), valid.copy(), test.copy()
