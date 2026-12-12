# Data preprocessing

The code is in `src/sp500_volatility/preprocess.py` and every step is shown in `notebooks/preprocess.ipynb`.

1. Merge: I join the company info on the symbol and the FRED series on the date.
2. Fill the macro values: the only gaps are in the FRED columns, on bond-market holidays when stocks still trade. I forward-fill by date, so a holiday takes the previous day's value.
3. Target: `rv_next5`, the realized volatility over the next 5 trading days, where r is the daily log return:
   $$rv\_next5_t = \sqrt{\sum_{k=1}^{5} r_{t+k}^2}$$
4. Features: past volatility over 5, 20 and 60 days, high-low range, past returns, abnormal volume and the VIX close. They only use past data and are computed per stock, so nothing leaks from the future or from another stock. The two rate series are kept in the dataset but not used as features.
5. Drop incomplete rows: at the start of each stock the rolling windows are not full, and at the end the target is unknown.
6. Drop unreliable rows: a target of 0 means the price did not move for 5 days, and a volume of 0 means nothing traded. These are stale quotes (6,730 rows in total).
7. Extreme returns are kept in the dataset. They are real crashes, like AIG in September 2008, and the model has to see them. Removing outliers from the training rows is tested as a separate candidate, see [training.md](training.md).

The final dataset has 2,910,308 rows for 503 stocks, from March 2000 to September 2026.
