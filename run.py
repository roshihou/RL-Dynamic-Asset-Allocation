"""Run the 2 x 2 workflow, benchmarks, and independent signal diagnostics."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from allocation import run_market
from data_source import read_prices
from signal_audit import audit_signals


OUTCOME_METRICS = [
    "total_return", "cagr", "volatility", "sharpe_rf0", "max_drawdown",
    "annual_turnover", "mean_spy_weight", "hold_fraction", "gross_log_annual", "fee_log_annual", "net_log_annual",
]
CONTRASTS = {
    "horizon_original": {"multiperiod": 1, "myopic": -1},
    "horizon_limited": {"multiperiod_limited": 1, "myopic_limited": -1},
    "limit_myopic": {"myopic_limited": 1, "myopic": -1},
    "limit_multiperiod": {"multiperiod_limited": 1, "multiperiod": -1},
    "horizon_x_limit": {"multiperiod_limited": 1, "myopic_limited": -1, "multiperiod": -1, "myopic": 1},
}


def iqm(data):
    ordered = np.sort(np.asarray(data, dtype=float))
    n = len(ordered)
    lo = np.arange(n) / n
    hi = np.arange(1, n + 1) / n
    weights = np.maximum(0, np.minimum(hi, 0.75) - np.maximum(lo, 0.25))
    return float(np.dot(ordered, weights) / 0.5)


def summarize(detail):
    aggregate = detail["aggregate_by_seed"]
    summary = aggregate.groupby(["scope", "fee_bps", "policy"], sort=False)[OUTCOME_METRICS].agg(iqm).reset_index()
    matched_summary, matching_folds = [], []
    for (scope, fee), fee_results in aggregate.groupby(["scope", "fee_bps"]):
        frames = {name: group.set_index("seed")[OUTCOME_METRICS] for name, group in fee_results.groupby("policy")}
        for label, weights in CONTRASTS.items():
            paired = sum(weight * frames[name] for name, weight in weights.items())
            for measure in OUTCOME_METRICS:
                gap = paired[measure]
                matched_summary.append({
                    "scope": scope, "fee_bps": fee, "contrast": label, "metric": measure, "iqm_difference": iqm(gap),
                    "mean_difference": gap.mean(), "p25": gap.quantile(0.25), "p75": gap.quantile(0.75),
                    "min": gap.min(), "max": gap.max(), "positive_seeds": (gap > 1e-12).sum(), "n_seeds": len(gap),
                })
    for (fee, year), window in detail["fold_by_seed"].groupby(["fee_bps", "fold"]):
        results = {name: group.set_index("seed").total_return for name, group in window.groupby("policy")}
        for contrast, weights in CONTRASTS.items():
            difference = sum(weight * results[name] for name, weight in weights.items())
            matching_folds.append({
                "fee_bps": fee, "fold": year, "contrast": contrast,
                "iqm_return_difference": iqm(difference), "p25": difference.quantile(0.25), "p75": difference.quantile(0.75),
                "positive_seeds": (difference > 1e-12).sum(),
            })
    return {
        "summary": summary,
        "paired_seed_summary": pd.DataFrame(matched_summary),
        "paired_oos_folds": pd.DataFrame(matching_folds),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices", type=Path, required=True)
    parser.add_argument("--results", type=Path, default=Path("outputs/run"), help="New or empty output directory")
    args = parser.parse_args()
    if args.results.exists() and (not args.results.is_dir() or any(args.results.iterdir())):
        parser.error("--results must be a new or empty directory")
    try:
        prices = read_prices(args.prices)
    except (OSError, ValueError) as exc:
        parser.error(f"Cannot read --prices: {exc}. See docs/data.md for the required local CSV.")
    detail = run_market(prices, progress=lambda message: print(message, flush=True))
    tables = detail | summarize(detail)
    print("Portfolio experiments finished; checking the frozen signal forecasts", flush=True)
    forecasts, scores, gate = audit_signals(prices)
    tables.update({"signal_weeks": forecasts, "signal_scores": scores})
    args.results.mkdir(parents=True, exist_ok=True)
    (args.results / "signal_gate.json").write_text(json.dumps(gate, indent=2) + "\n", encoding="utf-8")
    for name, frame in tables.items():
        csv = args.results / (f"{name}.csv.gz" if name in ("daily_nav", "trades") else f"{name}.csv")
        frame.to_csv(csv, index=False, float_format="%.10f", lineterminator="\n")
    columns = ["scope", "policy", "total_return", "cagr", "max_drawdown", "sharpe_rf0", "annual_turnover"]
    print(tables["summary"].query("fee_bps == 10")[columns].round(4).to_string(index=False))
    print(f"Signal gate: {gate}")


if __name__ == "__main__":
    main()
