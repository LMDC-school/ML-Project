from pathlib import Path
import numpy as np
import pandas as pd


DATA_DIR = Path('data')
PROCESSED_PATH = DATA_DIR / 'processed' / 'dataset.parquet'

MACRO_COLS = ['VIXCLS', 'DGS10', 'T10Y2Y']
TARGET = 'rv_next5'
FEATURE_COLS = [
    'ret', 'ret_sq', 'rv_5d', 'rv_20d', 'rv_60d',
    'range_5d', 'ret_5d', 'ret_20d', 'volume_z', 'VIXCLS',
]


# ---------------------------------------------------------------------------
# Project pipeline: raw files -> merged -> cleaned -> target + features
# ---------------------------------------------------------------------------

def load_raw(data_dir: Path = DATA_DIR) -> dict[str, pd.DataFrame]:
    """
    Load the Kaggle S&P 500 files and the three FRED series.
    """
    data_dir = Path(data_dir)
    raw = {
        'stocks': pd.read_csv(data_dir / 'sp500_stocks.csv.xz', parse_dates = ['date']),
        'companies': pd.read_csv(data_dir / 'sp500_companies.csv', parse_dates = ['date_added']),
    }
    for col in MACRO_COLS:
        raw[col] = pd.read_csv(data_dir / f'{col}.csv', parse_dates = ['observation_date'])
    return raw


def merge_datasets(raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Join company info (on symbol) and the FRED series (on date) to the daily prices.
    """
    comp = raw['companies'][['symbol', 'sector', 'company', 'sub_industry']]
    df = raw['stocks'].merge(comp, on = 'symbol', how = 'left')

    for col in MACRO_COLS:
        fred = raw[col][['observation_date', col]]
        df = df.merge(fred, left_on = 'date', right_on = 'observation_date', how = 'left')
        df = df.drop(columns = 'observation_date')
    return df


def fill_macro(df: pd.DataFrame) -> pd.DataFrame:
    """
    Forward-fill the macro indicators by date: on a bond-market holiday,
    use the previous trading day's value.
    """
    macro = (df.groupby('date')[MACRO_COLS].first()
               .sort_index()
               .ffill())

    df = df.drop(columns = MACRO_COLS).merge(macro, on = 'date', how = 'left')
    return df.sort_values(['symbol', 'date']).reset_index(drop = True)


def add_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add daily log returns and the target: realized volatility over the next
    5 trading days, sqrt(sum of the next 5 squared log returns), per stock.
    """
    df = df.sort_values(['symbol', 'date']).reset_index(drop = True)
    df['log_close'] = np.log(df['close'])
    df['ret'] = df.groupby('symbol')['log_close'].diff()
    df['ret_sq'] = df['ret'] ** 2

    g = df.groupby('symbol')
    df[TARGET] = np.sqrt(sum(g['ret_sq'].shift(-k) for k in range(1, 6)))
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add the stock-level features. Each one uses only past data and is computed
    per stock, so one stock never leaks into another. Expects add_target first.
    """
    g = df.groupby('symbol')

    def past_rv(k):
        # Rolling realized volatility over k days, rescaled to a weekly horizon
        return np.sqrt(g['ret_sq'].transform(lambda s: s.rolling(k).mean()) * 5)

    df['rv_5d'] = past_rv(5)
    df['rv_20d'] = past_rv(20)
    df['rv_60d'] = past_rv(60)

    df['hl_range'] = np.log(df['high'] / df['low'])
    df['range_5d'] = df.groupby('symbol')['hl_range'].transform(lambda s: s.rolling(5).mean())

    df['ret_5d'] = g['log_close'].diff(5)
    df['ret_20d'] = g['log_close'].diff(20)

    df['log_volume'] = np.log1p(df['volume'])
    g = df.groupby('symbol')
    df['volume_z'] = (g['log_volume'].transform(lambda s: s.rolling(5).mean())
                      - g['log_volume'].transform(lambda s: s.rolling(60).mean()))
    return df


def drop_incomplete(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drop rows where a feature or the target can't be computed
    (start and end of each stock's history, zero prices).
    """
    df = df.replace([np.inf, -np.inf], np.nan)
    return df.dropna(subset = FEATURE_COLS + [TARGET]).reset_index(drop = True)


def drop_unreliable(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drop rows with frozen prices (zero volatility over the next 5 days)
    or zero traded volume: these quotes are stale, not real market moves.
    """
    keep = (df[TARGET] > 0) & (df['volume'] > 0)
    return df[keep].reset_index(drop = True)


def build_dataset(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """
    Run the full pipeline, from the raw files to the model-ready dataset.
    """
    df = merge_datasets(load_raw(data_dir))
    df = fill_macro(df)
    df = add_target(df)
    df = add_features(df)
    df = drop_incomplete(df)
    return drop_unreliable(df)


def save_dataset(df: pd.DataFrame, path: Path = PROCESSED_PATH) -> None:
    """Save the model-ready dataset as parquet."""
    path = Path(path)
    path.parent.mkdir(parents = True, exist_ok = True)
    df.to_parquet(path, index = False)


def load_dataset(path: Path = PROCESSED_PATH) -> pd.DataFrame:
    """Load the model-ready dataset."""
    return pd.read_parquet(path)


def main() -> None:
    """Build the dataset from the raw files and save it."""
    dataset = build_dataset()
    save_dataset(dataset)
    print(f'Saved {len(dataset):,} rows x {dataset.shape[1]} columns to {PROCESSED_PATH}')


if __name__ == '__main__':
    main()
