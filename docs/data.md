# Data and Reproduction

## Local CSV input

Provide a UTF-8 CSV with these columns in this order:

```csv
date,SPY,IEF
```

Use one row per common eligible trading date, in ascending date order with no duplicate dates. Format dates as `YYYY-MM-DD` in the New York market calendar. Supply positive, finite, numeric **USD adjusted closes** for both ETFs. Adjusted close should consistently account for splits and distributions. Read the source's adjustment methodology before mixing providers or snapshots.

The frozen real-data workflow uses historical coverage beginning in January 2004 and requires enough observations for its 63-trading-day features, the eight-year training periods, and the complete evaluation through the close on 2026-12-04. Keep the full set of aligned sessions. A CSV format check cannot establish that every exchange session is present.

Market observations are supplied by the user through a source they are authorized to access and use. This release contains no real market-price file or automated market-data retrieval.

## Validation and local run

From the repository root:

```sh
python -B data_source.py --validate data/prices_v2.csv
python -B run.py --prices data/prices_v2.csv --results outputs/run
```

The validator checks column labels, parseable unique dates in ascending order, numeric positive finite prices, and nonempty input. The full study additionally checks completed training and test periods. To verify the engine with no market data, run `python -B examples/synthetic_demo.py`.

## Optional local normalization and alignment

The import utilities can read pre-existing authorized chart-response files on disk. These must be named `SPY.json` and `IEF.json` and contain instrument metadata, UTC chart timestamps, and a daily adjusted-close array in `indicators.adjclose`. The parser converts timestamps to New York market dates and requires the two instruments to share the same date index. The extension utility preserves the base history through 2026-01-09, aligns each instrument on that overlap date, and appends later dates through 2026-12-04.

```sh
python -B data_source.py --raw-dir data/local-base --output outputs/prices.csv
python -B extend_prices.py --base outputs/prices.csv --raw-dir data/local-extension --output outputs/prices_v2.csv
```

These commands only read local files. They write new CSVs and provenance manifests to the paths chosen by the user.

## Reproduction levels

**Frozen-snapshot reproduction** requires the original inputs or a byte-equivalent authorized copy, compatible dependencies, and the frozen settings. Compare SHA-256 hashes with the private archive before comparing metrics or individual policy decisions. Files supplied from the private archive are subject to the source's terms.

**Approximate reproduction** uses a newly obtained adjusted-close series. Revised prices, distributions, data vendors, or date coverage can change market states near zero and action rankings near a tie. Label the output as a separate run and report the source and dates. The synthetic example validates model behavior without testing agreement with real-data results.
