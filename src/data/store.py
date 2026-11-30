"""
Local DuckDB store for daily prices and the API's prediction log.

Prices are cached so each run downloads only the days it doesn't have yet.
One subtlety makes this harder than "append new rows": Yahoo returns
*adjusted* prices, and every dividend or split rescales the whole history.
A naive incremental cache would splice old-basis rows onto new-basis rows and
corrupt returns. So every update re-downloads a short overlap window; if the
overlapping closes no longer match what is stored, that symbol's history is
reloaded in full.
"""
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Callable, Iterable, List, Optional

import duckdb
import pandas as pd

from src.utils.logger import log

# (symbols, start, end) -> DataFrame[date, symbol, open, high, low, close, volume]
Downloader = Callable[[List[str], datetime, datetime], pd.DataFrame]

OVERLAP_DAYS = 10        # calendar days re-downloaded to detect re-adjusted history
BACKFILL_SLACK_DAYS = 7  # requested start may fall on a weekend/holiday
REL_TOL = 1e-4           # Yahoo float jitter is ~1e-7; the smallest dividend adjustment is ~1e-3

SCHEMA = """
CREATE TABLE IF NOT EXISTS prices (
    symbol  VARCHAR NOT NULL,
    date    DATE    NOT NULL,
    open    DOUBLE,
    high    DOUBLE,
    low     DOUBLE,
    close   DOUBLE  NOT NULL,
    volume  DOUBLE,
    PRIMARY KEY (symbol, date)
);

CREATE TABLE IF NOT EXISTS fetch_log (
    fetched_at TIMESTAMP NOT NULL,
    symbol     VARCHAR   NOT NULL,
    mode       VARCHAR   NOT NULL,   -- 'full' | 'incremental' | 'reload'
    n_rows     INTEGER   NOT NULL
);

CREATE TABLE IF NOT EXISTS predictions (
    as_of_date    DATE      NOT NULL,  -- last close the features used
    symbol        VARCHAR   NOT NULL,
    horizon_days  INTEGER   NOT NULL,
    model_version VARCHAR   NOT NULL,
    p_up          DOUBLE    NOT NULL,
    base_rate     DOUBLE,
    predicted_at  TIMESTAMP NOT NULL,
    PRIMARY KEY (as_of_date, symbol, horizon_days, model_version)
);
"""

PRICE_COLS = ["date", "symbol", "open", "high", "low", "close", "volume"]


class PriceStore:
    """DuckDB-backed price cache with incremental, adjustment-aware loading."""

    def __init__(self, path: str, downloader: Downloader):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.download = downloader
        with self._connect() as con:
            con.execute(SCHEMA)

    def _connect(self) -> duckdb.DuckDBPyConnection:
        # Short-lived connections so the file isn't locked between calls.
        return duckdb.connect(str(self.path))

    # ------------------------------------------------------------------ prices

    def get(self, symbols: Iterable[str], start: datetime, end: datetime) -> pd.DataFrame:
        """Prices for [start, end), downloading only what the store is missing."""
        symbols = list(symbols)
        for sym in symbols:
            self._update_symbol(sym, start, end)
        with self._connect() as con:
            return con.execute(
                f"""
                SELECT date::TIMESTAMP AS date, symbol, open, high, low, close, volume
                FROM prices
                WHERE symbol IN ({', '.join('?' * len(symbols))})
                  AND date >= ?::DATE AND date < ?::DATE
                ORDER BY symbol, date
                """,
                [*symbols, start.date(), end.date()],
            ).df()

    def _update_symbol(self, sym: str, start: datetime, end: datetime) -> None:
        with self._connect() as con:
            lo, hi = con.execute(
                "SELECT min(date), max(date) FROM prices WHERE symbol = ?", [sym]
            ).fetchone()

        if lo is None or start.date() < lo - timedelta(days=BACKFILL_SLACK_DAYS):
            self._reload(sym, min(start.date(), lo or start.date()), end, mode="full")
            return
        if hi >= end.date() - timedelta(days=1):
            return  # already up to date

        fresh = self._download(sym, datetime.combine(hi - timedelta(days=OVERLAP_DAYS), datetime.min.time()), end)
        if fresh.empty:
            return
        if self._basis_changed(sym, fresh, before=hi):
            log.info(f"{sym}: stored prices were re-adjusted (dividend/split) - reloading history")
            self._reload(sym, lo, end, mode="reload")
            return
        self._upsert(fresh)
        self._log(sym, "incremental", len(fresh))

    def _basis_changed(self, sym: str, fresh: pd.DataFrame, before: date) -> bool:
        """Compare overlap closes. The last stored day is excluded: it may have been a
        partial intraday bar, which is legitimately replaced."""
        with self._connect() as con:
            con.register("fresh", fresh)
            n_diff = con.execute(
                """
                SELECT count(*)
                FROM prices p JOIN fresh f
                  ON p.symbol = f.symbol AND p.date = f.date::DATE
                WHERE p.symbol = ? AND p.date < ?
                  AND abs(f.close / p.close - 1) > ?
                """,
                [sym, before, REL_TOL],
            ).fetchone()[0]
        return n_diff > 0

    def _reload(self, sym: str, start: date, end: datetime, mode: str) -> None:
        df = self._download(sym, datetime.combine(start, datetime.min.time()), end)
        with self._connect() as con:
            # Replace the symbol's history atomically. Upsert first, then drop dates the
            # new download lacks: DuckDB rejects DELETE-then-INSERT of the same key in
            # one transaction.
            con.register("df", df)
            con.execute("BEGIN TRANSACTION")
            con.execute("INSERT OR REPLACE INTO prices "
                        "SELECT symbol, date::DATE, open, high, low, close, volume FROM df")
            con.execute("DELETE FROM prices WHERE symbol = ? "
                        "AND date NOT IN (SELECT date::DATE FROM df)", [sym])
            con.execute("COMMIT")
        self._log(sym, mode, len(df))

    def _upsert(self, df: pd.DataFrame) -> None:
        with self._connect() as con:
            con.register("df", df)
            con.execute(
                "INSERT OR REPLACE INTO prices "
                "SELECT symbol, date::DATE, open, high, low, close, volume FROM df"
            )

    def _download(self, sym: str, start: datetime, end: datetime) -> pd.DataFrame:
        df = self.download([sym], start, end)
        return df[PRICE_COLS] if not df.empty else df

    def _log(self, sym: str, mode: str, n: int) -> None:
        log.info(f"Price store: {sym} {mode} load, {n} rows")
        with self._connect() as con:
            con.execute("INSERT INTO fetch_log VALUES (now(), ?, ?, ?)", [sym, mode, n])

    # ------------------------------------------------------------- predictions

    def log_predictions(self, rows: pd.DataFrame) -> None:
        """rows: as_of_date, symbol, horizon_days, model_version, p_up, base_rate.
        Re-predicting the same day with the same model overwrites, not duplicates."""
        with self._connect() as con:
            con.register("rows", rows)
            con.execute(
                """
                INSERT OR REPLACE INTO predictions
                SELECT as_of_date::DATE, symbol, horizon_days, model_version,
                       p_up, base_rate, now()
                FROM rows
                """
            )

    def track_record(self, horizon: int) -> dict:
        """Score logged predictions whose horizon has passed against realized returns."""
        with self._connect() as con:
            scored = con.execute(
                f"""
                WITH fwd AS (
                    SELECT symbol, date, close,
                           LEAD(close, {int(horizon)}) OVER (PARTITION BY symbol ORDER BY date) AS fwd_close
                    FROM prices
                )
                SELECT p.as_of_date, p.symbol, p.p_up, p.base_rate,
                       f.fwd_close / f.close - 1 AS realized_return
                FROM predictions p
                JOIN fwd f ON f.symbol = p.symbol AND f.date = p.as_of_date
                WHERE p.horizon_days = ? AND f.fwd_close IS NOT NULL
                ORDER BY p.as_of_date, p.symbol
                """,
                [horizon],
            ).df()
            n_logged = con.execute(
                "SELECT count(*) FROM predictions WHERE horizon_days = ?", [horizon]
            ).fetchone()[0]

        out = {"horizon_days": horizon, "n_logged": int(n_logged), "n_scored": len(scored)}
        if len(scored):
            up = scored["realized_return"] > 0
            out.update({
                "first_date": str(scored["as_of_date"].min().date()),
                "last_date": str(scored["as_of_date"].max().date()),
                "hit_rate": float(((scored["p_up"] > 0.5) == up).mean()),
                "realized_up_rate": float(up.mean()),
                "mean_return_when_p_up_above_base": float(
                    scored.loc[scored["p_up"] > scored["base_rate"], "realized_return"].mean()
                ) if (scored["p_up"] > scored["base_rate"]).any() else None,
            })
        return out
