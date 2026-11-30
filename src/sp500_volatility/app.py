import subprocess
import sys
import pandas as pd
import streamlit as st

from sp500_volatility.metrics import persistence_baseline, vix_baseline
from sp500_volatility.split import time_split
from sp500_volatility.train import MODEL_PATH, RESULTS_PATH, load_model, load_results, predict
from sp500_volatility.transforms import PROCESSED_PATH, TARGET, load_dataset


FORECASTS = {
    TARGET: 'Observed',
    'model': 'Model',
    'persistence': 'Persistence (rv_5d)',
    'vix': 'VIX rescaled',
}


@st.cache_resource
def get_model():
    """Load the final model once."""
    return load_model()


@st.cache_data
def get_test_forecasts() -> pd.DataFrame:
    """Test period with the observed volatility, the model and both baselines."""
    _, _, df = time_split(load_dataset())
    df['model'] = predict(get_model(), df)
    df['persistence'] = persistence_baseline(df)
    df['vix'] = vix_baseline(df)
    return df[['date', 'symbol', *FORECASTS]]


def show_stock(df: pd.DataFrame) -> None:
    """Forecasts for one stock and one date, then the model against reality over the test period."""
    symbol = st.selectbox('Stock', sorted(df['symbol'].unique()))
    stock = df[df['symbol'] == symbol].set_index('date').sort_index()
    date = st.selectbox(
        'Date (forecast for the next 5 trading days)',
        stock.index,
        index = len(stock) - 1,
        format_func = lambda d: f'{d:%Y-%m-%d}',
    )

    row = stock.loc[date]
    for col, (key, label) in zip(st.columns(len(FORECASTS)), FORECASTS.items()):
        col.metric(label, f'{row[key]:.2%}')

    st.subheader(f'{symbol}: model vs observed volatility over the test period')
    st.line_chart(stock[[TARGET, 'model']].rename(columns = FORECASTS), color = ['#9e9e9e', '#ff7f0e'])


def show_scores() -> None:
    """Test scores of the final model and both baselines, read from results.json."""
    results = load_results()
    st.subheader('Test scores, all stocks (2022 onwards)')
    st.caption(f"Final model: {results['selected']['name']} {results['selected']['params']}")
    st.dataframe(pd.DataFrame(results['test']).T.round(5))


def page() -> None:
    """The Streamlit page."""
    st.title('Next-week volatility of S&P 500 stocks')
    if not (PROCESSED_PATH.exists() and MODEL_PATH.exists() and RESULTS_PATH.exists()):
        st.error('Missing dataset or model: run `uv run build-dataset` then `uv run train`.')
        st.stop()
    st.write('Realized volatility over the next 5 trading days, as a share of the price.')
    show_stock(get_test_forecasts())
    show_scores()


def main() -> None:
    """Launch the Streamlit app (entry point of `uv run app`)."""
    subprocess.run([sys.executable, '-m', 'streamlit', 'run', __file__], check = True)


if __name__ == '__main__':
    page()
