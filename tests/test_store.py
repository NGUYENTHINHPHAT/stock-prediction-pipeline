"""DuckDB price store: dedup, incremental loading, adjustment detection, prediction log."""
from datetime import datetime

import duckdb
import pandas as pd
import pytest

from src.data.store import PriceStore
from tests.conftest import make_ohlcv


class FakeYahoo:
    """Serves a fixed price history and records every download request."""

    def __init__(self, history: pd.DataFrame):
        self.history = history
        self.calls = []

    def __call__(self, symbols, start, end):
        self.calls.append((tuple(symbols), start.date(), end.date()))
        h = self.history
        return h[h["symbol"].isin(symbols) & (h["date"] >= start) & (h["date"] < end)].copy()


@pytest.fixture
def history():
    return make_ohlcv(n_days=120, symbols=["AAA", "BBB"])


def rows(path):
    with duckdb.connect(str(path)) as con:
        return con.execute("SELECT count(*), count(DISTINCT (symbol, date)) FROM prices").fetchone()


def test_first_load_then_cache_hit(tmp_path, history):
    yahoo = FakeYahoo(history)
    store = PriceStore(tmp_path / "m.duckdb", downloader=yahoo)
    start, end = datetime(2023, 1, 2), history["date"].max().to_pydatetime() + pd.Timedelta(days=1)

    first = store.get(["AAA", "BBB"], start, end)
    assert len(first) == len(history)
    n_calls = len(yahoo.calls)

    second = store.get(["AAA", "BBB"], start, end)
    pd.testing.assert_frame_equal(first, second)
    assert len(yahoo.calls) == n_calls, "fully cached range must not hit the network"


def test_incremental_load_fetches_only_recent_days_without_duplicates(tmp_path, history):
    cutoff = history["date"].sort_values().unique()[100]
    yahoo = FakeYahoo(history[history["date"] < cutoff])
    store = PriceStore(tmp_path / "m.duckdb", downloader=yahoo)
    start = datetime(2023, 1, 2)
    store.get(["AAA"], start, cutoff.to_pydatetime())

    # 20 new trading days arrive
    yahoo.history = history
    yahoo.calls.clear()
    end = history["date"].max().to_pydatetime() + pd.Timedelta(days=1)
    out = store.get(["AAA"], start, end)

    (_, inc_start, _), = yahoo.calls
    assert inc_start > start.date(), "only the overlap window + new days are downloaded"
    assert len(out) == (history["symbol"] == "AAA").sum()
    total, distinct = rows(tmp_path / "m.duckdb")
    assert total == distinct, "PRIMARY KEY (symbol, date) keeps rows unique"


def test_dividend_readjustment_triggers_full_reload(tmp_path, history):
    aaa = history[history["symbol"] == "AAA"].copy()
    cutoff = aaa["date"].iloc[100]
    yahoo = FakeYahoo(aaa[aaa["date"] < cutoff])
    store = PriceStore(tmp_path / "m.duckdb", downloader=yahoo)
    store.get(["AAA"], datetime(2023, 1, 2), cutoff.to_pydatetime())

    # A dividend rescales the entire adjusted history by 0.99
    adjusted = aaa.copy()
    adjusted[["open", "high", "low", "close"]] *= 0.99
    yahoo.history = adjusted
    end = aaa["date"].max().to_pydatetime() + pd.Timedelta(days=1)
    out = store.get(["AAA"], datetime(2023, 1, 2), end)

    # every stored price is on the new basis, not a mix of old and new
    pd.testing.assert_series_equal(out["close"].reset_index(drop=True),
                                   adjusted["close"].reset_index(drop=True), check_names=False)
    with duckdb.connect(str(tmp_path / "m.duckdb")) as con:
        modes = [m for (m,) in con.execute("SELECT mode FROM fetch_log ORDER BY fetched_at").fetchall()]
    assert modes == ["full", "reload"]


def test_float_noise_does_not_trigger_reload(tmp_path, history):
    aaa = history[history["symbol"] == "AAA"].copy()
    cutoff = aaa["date"].iloc[100]
    yahoo = FakeYahoo(aaa[aaa["date"] < cutoff])
    store = PriceStore(tmp_path / "m.duckdb", downloader=yahoo)
    store.get(["AAA"], datetime(2023, 1, 2), cutoff.to_pydatetime())

    jitter = aaa.copy()
    jitter["close"] *= 1 + 5e-7          # the size of Yahoo's run-to-run float noise
    yahoo.history = jitter
    store.get(["AAA"], datetime(2023, 1, 2), aaa["date"].max().to_pydatetime() + pd.Timedelta(days=1))
    with duckdb.connect(str(tmp_path / "m.duckdb")) as con:
        assert con.execute("SELECT count(*) FROM fetch_log WHERE mode = 'reload'").fetchone()[0] == 0


def test_prediction_log_is_deduplicated_and_scored(tmp_path, history):
    yahoo = FakeYahoo(history)
    store = PriceStore(tmp_path / "m.duckdb", downloader=yahoo)
    store.get(["AAA", "BBB"], datetime(2023, 1, 2),
              history["date"].max().to_pydatetime() + pd.Timedelta(days=1))

    day = history["date"].sort_values().unique()[50]
    preds = pd.DataFrame({"as_of_date": [day, day], "symbol": ["AAA", "BBB"], "horizon_days": 5,
                          "model_version": "v1", "p_up": [0.6, 0.4], "base_rate": [0.55, 0.55]})
    store.log_predictions(preds)
    store.log_predictions(preds)          # same day, same model -> overwrite, not duplicate

    rec = store.track_record(horizon=5)
    assert rec["n_logged"] == 2 and rec["n_scored"] == 2

    # realized return = close 5 trading days later / close - 1
    aaa = history[history["symbol"] == "AAA"].set_index("date")["close"]
    i = aaa.index.get_loc(day)
    realized_up = aaa.iloc[i + 5] > aaa.iloc[i]
    bbb = history[history["symbol"] == "BBB"].set_index("date")["close"]
    expected_hits = (realized_up == True) + ((bbb.iloc[i + 5] > bbb.iloc[i]) == False)
    assert rec["hit_rate"] == pytest.approx(expected_hits / 2)


def test_recent_predictions_are_not_scored_yet(tmp_path, history):
    store = PriceStore(tmp_path / "m.duckdb", downloader=FakeYahoo(history))
    store.get(["AAA"], datetime(2023, 1, 2), history["date"].max().to_pydatetime() + pd.Timedelta(days=1))
    last_day = history["date"].max()
    store.log_predictions(pd.DataFrame({"as_of_date": [last_day], "symbol": ["AAA"], "horizon_days": 5,
                                        "model_version": "v1", "p_up": [0.6], "base_rate": [0.5]}))
    assert store.track_record(horizon=5) == {"horizon_days": 5, "n_logged": 1, "n_scored": 0}
