import argparse
import pandas as pd

from sp500_volatility.metrics import compare, persistence_baseline, vix_baseline
from sp500_volatility.preprocess import PROCESSED_PATH, TARGET, load_dataset
from sp500_volatility.split import time_split
from sp500_volatility.train import MODEL_PATH, RESULTS_PATH, load_model, load_results, predict


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description = 'Next-week realized volatility of S&P 500 stocks.')
    parser.add_argument('--split', choices = ['valid', 'test'], default = 'test')
    parser.add_argument('--symbol')
    parser.add_argument('--date', type = pd.Timestamp, help = 'YYYY-MM-DD')
    args = parser.parse_args()
    if (args.symbol is None) != (args.date is None):
        parser.error('--symbol and --date go together')
    return args


def show_scores(model, df: pd.DataFrame, split: str) -> None:
    selected = load_results()['selected']
    print(f"Final model: {selected['name']} {selected['params']}")
    print(f"{split}: {len(df):,} rows, {df['date'].min():%Y-%m-%d} to {df['date'].max():%Y-%m-%d}\n")
    print(compare(df, predict(model, df), TARGET).round(5).to_string())


def show_forecast(model, df: pd.DataFrame, symbol: str, date: pd.Timestamp) -> None:
    stock = df[df['symbol'] == symbol]
    if stock.empty:
        raise SystemExit(f'Unknown symbol: {symbol}')
    row = stock[stock['date'] == date]
    if row.empty:
        raise SystemExit(f"No data for {symbol} on {date:%Y-%m-%d} "
                         f"(available from {stock['date'].min():%Y-%m-%d} to {stock['date'].max():%Y-%m-%d}, trading days only)")
    values = {
        'Observed': row[TARGET].iloc[0],
        'Model': predict(model, row)[0],
        'Persistence (rv_5d)': persistence_baseline(row).iloc[0],
        'VIX rescaled': vix_baseline(row).iloc[0],
    }
    print(f'{symbol} on {date:%Y-%m-%d}, volatility over the next 5 trading days:')
    for name, value in values.items():
        print(f'  {name:<20} {value:6.2%}')


def main() -> None:
    args = parse_args()
    if not (PROCESSED_PATH.exists() and MODEL_PATH.exists() and RESULTS_PATH.exists()):
        raise SystemExit('Missing dataset or model: run `uv run build-dataset` then `uv run train`.')
    df = load_dataset()
    model = load_model()
    if args.symbol:
        show_forecast(model, df, args.symbol.upper(), args.date)
    else:
        _, valid, test = time_split(df)
        show_scores(model, valid if args.split == 'valid' else test, args.split)


if __name__ == '__main__':
    main()
