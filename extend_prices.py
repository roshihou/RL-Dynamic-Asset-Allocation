"""Append the locked 2026 evaluation period without revising the original price path."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data_source import TICKERS, parse, read_prices


ANCHOR = pd.Timestamp("2026-01-09")
LAST_CLOSE = pd.Timestamp("2026-12-04")


def extend_prices(base_path, destination, raw_directory):
    original = read_prices(base_path).loc[:ANCHOR]
    if original.empty or original.index[-1] != ANCHOR:
        raise ValueError(f"Original sample must contain {ANCHOR.date()} for effective-date alignment")
    paths = {}
    hashes = {}
    for ticker in TICKERS:
        raw = (raw_directory / f"{ticker}.json").read_bytes()
        hashes[ticker] = hashlib.sha256(raw).hexdigest()
        paths[ticker] = parse(ticker, raw).loc[:LAST_CLOSE]
    if not paths[TICKERS[0]].index.equals(paths[TICKERS[1]].index):
        raise ValueError("The two extension responses contain different trading dates")
    newer = pd.DataFrame(paths)
    if ANCHOR not in newer.index or newer.index[-1] != LAST_CLOSE:
        raise ValueError(f"The extension needs the {ANCHOR.date()} overlap and closes through {LAST_CLOSE.date()}")

    # Preserve the original prices and use the overlap ratio to align the adjusted-price bases.
    scale = original.loc[ANCHOR] / newer.loc[ANCHOR]
    aligned = newer * scale
    overlap = original.loc[original.index.intersection(aligned.index)]
    discrepancy = np.max(np.abs((aligned.loc[overlap.index] / overlap).to_numpy() - 1))
    if discrepancy > 0.002:
        raise ValueError("Adjusted price series disagree in the overlap after rescaling")
    combined = pd.concat([original, aligned.loc[aligned.index > ANCHOR]])
    combined.index.name = "date"
    destination.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(destination, float_format="%.10f", lineterminator="\n")
    manifest = {
        "source": "User-supplied local chart JSON, indicators.adjclose",
        "base_csv_sha256": hashlib.sha256(base_path.read_bytes()).hexdigest(),
        "extension_raw_sha256": hashes,
        "combined_csv_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
        "price_alignment_date": ANCHOR.date().isoformat(),
        "extension_scale": scale.to_dict(),
        "overlap_max_relative_discrepancy": float(discrepancy),
        "first_date": combined.index[0].date().isoformat(),
        "last_date": combined.index[-1].date().isoformat(),
        "observations": len(combined),
        "added_observations": int(len(combined) - len(original)),
    }
    destination.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"{len(original)} original closes and {manifest['added_observations']} new closes through {LAST_CLOSE.date()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="Local base CSV")
    parser.add_argument("--output", type=Path, default=Path("outputs/prices_v2.csv"))
    parser.add_argument("--raw-dir", type=Path, required=True, help="Directory of authorized local extension JSON files")
    args = parser.parse_args()
    try:
        extend_prices(args.base, args.output, args.raw_dir)
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        parser.error(f"{exc}. See docs/data.md for the local file formats.")
