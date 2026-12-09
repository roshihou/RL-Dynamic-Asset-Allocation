"""Validate local adjusted closes or normalize user-supplied chart JSON."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


TICKERS = ("SPY", "IEF")


def parse(ticker, raw):
    document = json.loads(raw)["chart"]
    if document["error"] or not document["result"]:
        raise ValueError(f"Local response contains no chart for {ticker}: {document['error']}")
    chart = document["result"][0]
    meta = chart["meta"]
    if meta["symbol"] != ticker or meta["currency"] != "USD" or meta["dataGranularity"] != "1d":
        raise ValueError(f"Unexpected chart metadata for {ticker}")
    index = pd.to_datetime(chart["timestamp"], unit="s", utc=True)
    index = index.tz_convert("America/New_York").normalize().tz_localize(None)
    close = chart["indicators"]["adjclose"][0]["adjclose"]
    series = pd.Series(close, index=index, name=ticker, dtype="float64")
    if series.empty or not series.index.is_unique or not series.index.is_monotonic_increasing:
        raise ValueError(f"Invalid daily index for {ticker}")
    if not np.isfinite(series).all() or (series <= 0).any():
        raise ValueError(f"Missing, nonpositive or non-finite adjusted close for {ticker}")
    return series


def read_prices(path):
    data = pd.read_csv(path, index_col="date", parse_dates=True)
    if list(data.columns) != list(TICKERS):
        raise ValueError(f"Expected {TICKERS!r} adjusted closes in this order")
    if data.empty or not isinstance(data.index, pd.DatetimeIndex) or data.index.hasnans:
        raise ValueError("date must be a nonempty column of valid dates")
    if not data.index.is_monotonic_increasing or not data.index.is_unique:
        raise ValueError("Daily dates must be increasing and unique")
    if not all(pd.api.types.is_numeric_dtype(data[column]) for column in TICKERS):
        raise ValueError("SPY and IEF prices must be numeric")
    if not np.isfinite(data.to_numpy()).all() or (data.to_numpy() <= 0).any():
        raise ValueError("Daily prices must be finite and positive")
    return data


def build_prices(destination, raw_directory):
    series = []
    hashes = {}
    for ticker in TICKERS:
        raw = (raw_directory / f"{ticker}.json").read_bytes()
        hashes[ticker] = hashlib.sha256(raw).hexdigest()
        series.append(parse(ticker, raw))
    if not series[0].index.equals(series[1].index):
        raise ValueError("SPY and IEF have different dates; inspect source data before aligning")
    frame = pd.concat(series, axis=1)
    frame.index.name = "date"
    if frame.index[0] > pd.Timestamp("2004-01-05") or frame.index[-1] < pd.Timestamp("2026-01-02"):
        raise ValueError("Response does not cover the configured experiment dates")
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination, float_format="%.10f", lineterminator="\n")
    metadata = {
        "source": "User-supplied local chart JSON, indicators.adjclose",
        "raw_sha256": hashes,
        "csv_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
        "first_date": frame.index[0].date().isoformat(),
        "last_date": frame.index[-1].date().isoformat(),
        "observations": len(frame),
    }
    destination.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"{len(frame):,} daily closes, {metadata['first_date']} to {metadata['last_date']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--validate", type=Path, metavar="CSV", help="Check a local date,SPY,IEF CSV without writing")
    action.add_argument("--raw-dir", type=Path, help="Directory of authorized local SPY.json and IEF.json files")
    parser.add_argument("--output", type=Path, default=Path("outputs/prices.csv"), help="Local CSV output for --raw-dir")
    args = parser.parse_args()
    try:
        if args.validate is not None:
            data = read_prices(args.validate)
            print(f"Valid price CSV: {len(data):,} rows, {data.index[0].date()} to {data.index[-1].date()}")
        else:
            build_prices(args.output, args.raw_dir)
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        parser.error(f"{exc}. See docs/data.md for the local file formats.")
