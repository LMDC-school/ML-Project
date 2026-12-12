# Overview

I want to predict the realized volatility of every S&P 500 stock over the next 5 trading days, using only what is known at the close of day t.

I chose volatility rather than price because prices are close to unpredictable, while volatility clusters in time: a turbulent week is often followed by another one. That makes it predictible.

The central question is whether a model can beat two baselines: persistence (next week as volatile as this week) and the VIX, the market's own forecast, rescaled to 5 days.

The data comes from two sources. Daily prices and company info of the S&P 500 stocks come from [Kaggle](https://www.kaggle.com/datasets/darkmatternet/s-and-p-500-stocks-25-years-of-data-updated-daily). The VIX, the 10-year rate and the 10y-2y spread come from FRED: [VIXCLS](https://fred.stlouisfed.org/series/VIXCLS), [DGS10](https://fred.stlouisfed.org/series/DGS10), [T10Y2Y](https://fred.stlouisfed.org/series/T10Y2Y). A first look at the raw data (missing values, distributions, autocorrelation) is in `notebooks/eda.ipynb`.

There are two main limits. The Kaggle file only has the companies that are in the index today, so there is a survivorship bias. The VIX measures the volatility of the index, not of a single stock, so it is a rough baseline at the stock level.
