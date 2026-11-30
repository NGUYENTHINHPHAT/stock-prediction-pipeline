"""
Label construction and market-feature joins in SQL (DuckDB over pandas frames).

Both are exactly where look-ahead bias creeps in, so they are written as
explicit, reviewable SQL:

* the label uses LEAD(close, h): the *only* place future prices are read;
* market data is attached with an ASOF JOIN, which takes the latest market row
  at or before each stock row's date, i.e. what was known at that close.
"""
import duckdb
import pandas as pd

MARKET_TICKERS = {"^VIX": "vix", "SPY": "spy", "XLK": "xlk"}

LABEL_SQL = """
SELECT *,
       (future_close - close) / close                                      AS target_return,
       CASE WHEN (future_close - close) / close > 0 THEN 1 ELSE 0 END      AS target_direction
FROM (
    SELECT *, LEAD(close, {h}) OVER (PARTITION BY symbol ORDER BY date) AS future_close
    FROM stocks
)
ORDER BY symbol, date
"""

MARKET_SQL = """
WITH returns AS (                      -- per-ticker returns from its own history
    SELECT symbol, date, close,
           close / LAG(close, 1) OVER w - 1 AS ret_1d,
           close / LAG(close, 5) OVER w - 1 AS ret_5d
    FROM market
    WINDOW w AS (PARTITION BY symbol ORDER BY date)
),
wide AS (                              -- one row per market date
    SELECT date,
           any_value(close)  FILTER (WHERE symbol = '^VIX') AS vix,
           any_value(ret_1d) FILTER (WHERE symbol = 'SPY')  AS spy_return_1d,
           any_value(ret_5d) FILTER (WHERE symbol = 'SPY')  AS spy_return_5d,
           any_value(ret_1d) FILTER (WHERE symbol = 'XLK')  AS xlk_return_1d,
           any_value(ret_5d) FILTER (WHERE symbol = 'XLK')  AS xlk_return_5d
    FROM returns
    GROUP BY date
)
SELECT s.*, w.vix, w.spy_return_1d, w.spy_return_5d, w.xlk_return_1d, w.xlk_return_5d
FROM stocks s
ASOF LEFT JOIN wide w ON s.date >= w.date   -- latest market close known at s.date
ORDER BY s.symbol, s.date
"""


def add_forward_return_labels(stocks: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Add future_close, target_return, target_direction (1 if up after `horizon` rows)."""
    with duckdb.connect() as con:
        con.register("stocks", stocks)
        return con.execute(LABEL_SQL.format(h=int(horizon))).df()


def add_market_features(stocks: pd.DataFrame, market: pd.DataFrame) -> pd.DataFrame:
    """Attach VIX level and SPY/XLK 1d & 5d returns, point-in-time."""
    with duckdb.connect() as con:
        con.register("stocks", stocks)
        con.register("market", market[["symbol", "date", "close"]])
        return con.execute(MARKET_SQL).df()
