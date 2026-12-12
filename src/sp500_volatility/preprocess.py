from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


DATA_DIR = Path('data')
PROCESSED_PATH = DATA_DIR / 'processed' / 'dataset.parquet'

MACRO_COLS = ['VIXCLS', 'DGS10', 'T10Y2Y']
TARGET = 'rv_next5'
FEATURE_COLS = [
    'ret', 'ret_sq', 'rv_5d', 'rv_20d', 'rv_60d',
    'range_5d', 'ret_5d', 'ret_20d', 'volume_z', 'VIXCLS',
]


def load_raw(data_dir: Path = DATA_DIR) -> dict[str, pd.DataFrame]:
    data_dir = Path(data_dir)
    raw = {
        'stocks': pd.read_csv(data_dir / 'sp500_stocks.csv.xz', parse_dates = ['date']),
        'companies': pd.read_csv(data_dir / 'sp500_companies.csv', parse_dates = ['date_added']),
    }
    for col in MACRO_COLS:
        raw[col] = pd.read_csv(data_dir / f'{col}.csv', parse_dates = ['observation_date'])
    return raw


def merge_datasets(raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    comp = raw['companies'][['symbol', 'sector', 'company', 'sub_industry']]
    df = raw['stocks'].merge(comp, on = 'symbol', how = 'left')

    for col in MACRO_COLS:
        fred = raw[col][['observation_date', col]]
        df = df.merge(fred, left_on = 'date', right_on = 'observation_date', how = 'left')
        df = df.drop(columns = 'observation_date')
    return df


def fill_macro(df: pd.DataFrame) -> pd.DataFrame:
    macro = (df.groupby('date')[MACRO_COLS].first()
               .sort_index()
               .ffill())

    df = df.drop(columns = MACRO_COLS).merge(macro, on = 'date', how = 'left')
    return df.sort_values(['symbol', 'date']).reset_index(drop = True)


def add_target(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(['symbol', 'date']).reset_index(drop = True)
    df['log_close'] = np.log(df['close'])
    df['ret'] = df.groupby('symbol')['log_close'].diff()
    df['ret_sq'] = df['ret'] ** 2

    g = df.groupby('symbol')
    df[TARGET] = np.sqrt(sum(g['ret_sq'].shift(-k) for k in range(1, 6)))
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby('symbol')

    def past_rv(k):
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
    df = df.replace([np.inf, -np.inf], np.nan)
    return df.dropna(subset = FEATURE_COLS + [TARGET]).reset_index(drop = True)


def drop_unreliable(df: pd.DataFrame) -> pd.DataFrame:
    keep = (df[TARGET] > 0) & (df['volume'] > 0)
    return df[keep].reset_index(drop = True)

def find_outliers(df: pd.DataFrame, features: list[str], params: dict | None = None) -> pd.Series:
    pred = IsolationForest(**(params or {})).fit_predict(df[features])
    return pd.Series(pred == -1, index = df.index)


def exclude_outliers(df: pd.DataFrame, features: list[str], params: dict | None = None) -> pd.DataFrame:
    return df[~find_outliers(df, features, params)]



def build_dataset(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    df = merge_datasets(load_raw(data_dir))
    df = fill_macro(df)
    df = add_target(df)
    df = add_features(df)
    df = drop_incomplete(df)
    return drop_unreliable(df)


def save_dataset(df: pd.DataFrame, path: Path = PROCESSED_PATH) -> None:
    path = Path(path)
    path.parent.mkdir(parents = True, exist_ok = True)
    df.to_parquet(path, index = False)


def load_dataset(path: Path = PROCESSED_PATH) -> pd.DataFrame:
    return pd.read_parquet(path)


def main() -> None:
    dataset = build_dataset()
    save_dataset(dataset)
    print(f'Saved {len(dataset):,} rows x {dataset.shape[1]} columns to {PROCESSED_PATH}')


if __name__ == '__main__':
    main()
