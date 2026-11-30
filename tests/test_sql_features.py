"""SQL labels and the point-in-time ASOF market join."""
import numpy as np
import pandas as pd

from src.data.sql_features import add_forward_return_labels, add_market_features
from tests.conftest import make_ohlcv


def test_sql_labels_match_pandas(ohlcv):
    out = add_forward_return_labels(ohlcv, horizon=5)
    for _, g in out.groupby("symbol"):
        expected = g["close"].shift(-5) / g["close"] - 1
        np.testing.assert_allclose(g["target_return"], expected, equal_nan=True)
        assert (g["target_direction"] == (expected > 0).astype(int)).all()


def _market(dates, extra_vix_day=None):
    rng = np.random.default_rng(7)
    frames = []
    for sym in ["^VIX", "SPY", "XLK"]:
        d = list(dates) + ([extra_vix_day] if sym == "^VIX" and extra_vix_day is not None else [])
        frames.append(pd.DataFrame({"symbol": sym, "date": pd.to_datetime(sorted(d)),
                                    "close": 100 + rng.normal(0, 1, len(d)).cumsum()}))
    return pd.concat(frames, ignore_index=True)


def test_market_join_uses_each_tickers_own_trading_days():
    """VIX sometimes prints on market holidays. SPY's 5-day return must still span
    5 SPY sessions, not 5 rows of the union calendar."""
    dates = pd.bdate_range("2024-01-01", periods=30)
    holiday = pd.Timestamp("2024-01-06")       # a Saturday: VIX-only row
    market = _market(dates, extra_vix_day=holiday)
    stocks = make_ohlcv(n_days=30, symbols=["AAA"]).assign(date=dates)

    out = add_market_features(stocks, market).set_index("date")
    spy = market[market.symbol == "SPY"].set_index("date")["close"]
    np.testing.assert_allclose(out["spy_return_5d"], spy / spy.shift(5) - 1, equal_nan=True)


def test_asof_join_never_uses_a_later_market_close():
    """A stock row with no same-day market row gets the latest *earlier* market close."""
    dates = pd.bdate_range("2024-01-01", periods=20)
    market = _market(dates.delete(10))         # market data missing on day 10
    stocks = make_ohlcv(n_days=20, symbols=["AAA"]).assign(date=dates)

    out = add_market_features(stocks, market).set_index("date")
    vix = market[market.symbol == "^VIX"].set_index("date")["close"]
    assert out.loc[dates[10], "vix"] == vix.loc[dates[9]]
