"""
data_loader.py  –  OHLCV data loading utilities for the EUR/USD quant system.

Provides four loaders used by run_backtest.py:

    load_from_csv(csv_path, csv_dir)          – local CSV / TSV file
    load_from_live(ticker, period, interval)  – yfinance live download
    load_from_questdb(host, port, table)      – QuestDB REST API
    load_eurusd_data(source, ...)             – convenience dispatcher

All loaders return a pd.DataFrame with a DatetimeIndex and lower-case columns:
    open, high, low, close, volume

Supported CSV formats
---------------------
1. Tab-separated, no header (MetaTrader export):
       2022-02-25 04:15\t1.12201\t1.12265\t1.12170\t1.12265\t978
2. Comma-separated with header row containing open/high/low/close (any case).
3. Any separator – auto-detected via csv.Sniffer.
"""

import csv as _csv
import io
import os
from typing import Optional

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# internal helpers
# ---------------------------------------------------------------------------

def _normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Lower-case all column names and rename common variants."""
    df.columns = [c.strip().lower() for c in df.columns]
    rename = {
        "date":       "datetime",
        "timestamp":  "datetime",
        "time":       "datetime",
        "vol":        "volume",
        "tick_volume":"volume",
        "bid":        "close",   # fallback for bid-only feeds
        "price":      "close",
    }
    df = df.rename(columns=rename)
    return df


def _set_datetime_index(df: pd.DataFrame) -> pd.DataFrame:
    """Move a datetime column to the index, or parse the existing index."""
    if "datetime" in df.columns:
        df["datetime"] = pd.to_datetime(df["datetime"], format="mixed", dayfirst=False)
        df = df.set_index("datetime")
    else:
        df.index = pd.to_datetime(df.index, format="mixed", dayfirst=False)
    df.index.name = "datetime"
    return df.sort_index()


def _validate(df: pd.DataFrame, source_label: str) -> pd.DataFrame:
    """Check required columns exist and drop rows with NaN in OHLC."""
    required = {"open", "high", "low", "close"}
    missing  = required - set(df.columns)
    if missing:
        raise ValueError(
            f"[{source_label}] DataFrame missing columns: {missing}. "
            f"Got: {list(df.columns)}"
        )
    before = len(df)
    df = df.dropna(subset=list(required))
    dropped = before - len(df)
    if dropped:
        print(f"[{source_label}] dropped {dropped} rows with NaN in OHLC")
    if "volume" not in df.columns:
        df["volume"] = 0
    return df[["open", "high", "low", "close", "volume"]]


# ---------------------------------------------------------------------------
# load_from_csv
# ---------------------------------------------------------------------------

def load_from_csv(
    csv_path: str,
    csv_dir: Optional[str] = None,
    sep: Optional[str] = None,
) -> pd.DataFrame:
    """
    Load OHLCV data from a local CSV or TSV file.

    Handles:
    * Tab-separated MetaTrader files with no header row.
    * Comma / semicolon / space separated files with a header row.
    * Auto-detects separator when sep=None.

    Args:
        csv_path : File name or full path to the CSV file.
        csv_dir  : Optional directory prefix (joined with os.path.join).
        sep      : Force a specific separator.  None = auto-detect.

    Returns:
        DataFrame with DatetimeIndex and columns [open, high, low, close, volume].
    """
    full_path = csv_path if csv_dir is None else os.path.join(csv_dir, csv_path)
    if not os.path.exists(full_path):
        raise FileNotFoundError(f"[load_from_csv] File not found: {full_path}")

    # Read a sample to detect format
    with open(full_path, "r", encoding="utf-8", errors="replace") as fh:
        sample = fh.read(4096)

    first_line = sample.splitlines()[0] if sample else ""

    # Detect whether there is a meaningful header
    has_header = any(
        kw in first_line.lower()
        for kw in ("open", "close", "high", "low", "date", "time", "volume", "vol")
    )

    # Auto-detect separator
    if sep is None:
        if "\t" in first_line:
            sep = "\t"
        else:
            try:
                dialect = _csv.Sniffer().sniff(sample, delimiters=",;| ")
                sep = dialect.delimiter
            except _csv.Error:
                sep = ","

    if not has_header:
        # MetaTrader / headerless format:  datetime open high low close volume
        col_names = ["datetime", "open", "high", "low", "close", "volume"]
        df = pd.read_csv(
            full_path,
            sep=sep,
            header=None,
            names=col_names,
            parse_dates=["datetime"],
            index_col="datetime",
        )
    else:
        df = pd.read_csv(full_path, sep=sep)
        df = _normalise_columns(df)
        df = _set_datetime_index(df)

    df = _normalise_columns(df) if has_header else df
    df.columns = [c.lower() for c in df.columns]

    # Ensure OHLCV are numeric
    for col in ["open", "high", "low", "close"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if "volume" in df.columns:
        df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0)

    df = _validate(df, source_label=f"load_from_csv({csv_path})")
    print(f"[load_from_csv] {len(df)} rows loaded from {full_path}")
    return df


# ---------------------------------------------------------------------------
# load_from_live
# ---------------------------------------------------------------------------

def load_from_live(
    ticker: str = "EURUSD=X",
    period: str = "60d",
    interval: str = "15m",
) -> pd.DataFrame:
    """
    Download live OHLCV data from Yahoo Finance via yfinance.

    Args:
        ticker   : yfinance ticker symbol, e.g. "EURUSD=X", "GBPUSD=X".
        period   : History window, e.g. "7d", "30d", "60d", "1y".
        interval : Bar size, e.g. "1m", "5m", "15m", "1h", "1d".
                   Note: intraday data is limited to 60 days by Yahoo.

    Returns:
        DataFrame with DatetimeIndex and columns [open, high, low, close, volume].
    """
    try:
        import yfinance as yf
    except ImportError:
        raise ImportError(
            "[load_from_live] yfinance is required for live data. "
            "Install it with:  pip install yfinance"
        )

    print(f"[load_from_live] downloading {ticker}  period={period}  interval={interval} ...")
    raw = yf.download(ticker, period=period, interval=interval, progress=False, auto_adjust=True)

    if raw.empty:
        raise RuntimeError(
            f"[load_from_live] yfinance returned no data for ticker={ticker}. "
            "Check the ticker symbol and your internet connection."
        )

    # yfinance returns title-case columns; newer versions return MultiIndex
    df = raw.copy()

    # Flatten MultiIndex BEFORE normalising — must happen first
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]

    df = _normalise_columns(df)

    df = _set_datetime_index(df)
    df = _validate(df, source_label=f"load_from_live({ticker})")
    print(f"[load_from_live] {len(df)} rows  ({df.index[0]}  ->  {df.index[-1]})")
    return df


# ---------------------------------------------------------------------------
# load_from_questdb
# ---------------------------------------------------------------------------

def load_from_questdb(
    host: str = "localhost",
    port: int = 9000,
    table: str = "eurusd_15min",
    limit: Optional[int] = None,
) -> pd.DataFrame:
    """
    Query OHLCV data from a running QuestDB instance via its REST API.

    Args:
        host  : QuestDB host (default "localhost").
        port  : QuestDB HTTP port (default 9000).
        table : Table name to query.
        limit : Optional row limit (most recent rows).

    Returns:
        DataFrame with DatetimeIndex and columns [open, high, low, close, volume].
    """
    try:
        import requests
    except ImportError:
        raise ImportError(
            "[load_from_questdb] requests is required. "
            "Install it with:  pip install requests"
        )

    limit_clause = f" LIMIT -{limit}" if limit else ""
    query = f"SELECT * FROM '{table}' ORDER BY timestamp ASC{limit_clause};"
    url   = f"http://{host}:{port}/exec"

    print(f"[load_from_questdb] querying {url}  table={table} ...")
    try:
        resp = requests.get(url, params={"query": query}, timeout=30)
        resp.raise_for_status()
    except Exception as exc:
        raise RuntimeError(f"[load_from_questdb] HTTP request failed: {exc}") from exc

    payload = resp.json()
    if "error" in payload:
        raise RuntimeError(f"[load_from_questdb] QuestDB error: {payload['error']}")

    columns = [col["name"] for col in payload["columns"]]
    rows    = payload.get("dataset", [])
    if not rows:
        raise RuntimeError(f"[load_from_questdb] No rows returned from table '{table}'.")

    df = pd.DataFrame(rows, columns=columns)
    df = _normalise_columns(df)
    df = _set_datetime_index(df)
    df = _validate(df, source_label=f"load_from_questdb({table})")
    print(f"[load_from_questdb] {len(df)} rows  ({df.index[0]}  ->  {df.index[-1]})")
    return df


# ---------------------------------------------------------------------------
# load_eurusd_data  –  convenience dispatcher
# ---------------------------------------------------------------------------

def load_eurusd_data(
    source: str = "csv",
    csv_path: str = "EURUSD15.csv",
    csv_dir: Optional[str] = None,
    # live params
    ticker: str = "EURUSD=X",
    period: str = "60d",
    interval: str = "15m",
    # questdb params
    host: str = "localhost",
    port: int = 9000,
    table: str = "eurusd_15min",
) -> pd.DataFrame:
    """
    Convenience wrapper that dispatches to the appropriate loader.

    Args:
        source   : "csv", "live", or "questdb".
        csv_path : Path to CSV file (used when source="csv").
        csv_dir  : Optional directory prefix for csv_path.
        ticker   : yfinance ticker (used when source="live").
        period   : History window (used when source="live").
        interval : Bar interval (used when source="live").
        host     : QuestDB host (used when source="questdb").
        port     : QuestDB port (used when source="questdb").
        table    : QuestDB table (used when source="questdb").

    Returns:
        DataFrame with DatetimeIndex and columns [open, high, low, close, volume].
    """
    if source == "csv":
        return load_from_csv(csv_path=csv_path, csv_dir=csv_dir)
    if source == "live":
        return load_from_live(ticker=ticker, period=period, interval=interval)
    if source == "questdb":
        return load_from_questdb(host=host, port=port, table=table)
    raise ValueError(
        f"[load_eurusd_data] Unknown source '{source}'. "
        "Choose from: 'csv', 'live', 'questdb'."
    )