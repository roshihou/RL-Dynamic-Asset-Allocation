"""Plot the 2 x 2 ETF experiment and the return forecast diagnostics."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


NAMES = ("myopic", "multiperiod", "myopic_limited", "multiperiod_limited", "no_trade_band", "fixed_80_20")
LABELS = ("One step", "Multi-step", "One step + cap", "Multi-step + cap", "45–55% band", "80/20 weekly")
COLORS = ("#8AA5B5", "#C29A89", "#236690", "#AA4B34", "#348372", "#627279")
INK = "#20313D"
MUTED = "#4C606D"


def format_axis(ax):
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.spines["bottom"].set_color("#BBC9D0")
    ax.grid(axis="x", color="#E4EBEF", linewidth=.8)
    ax.axvline(0, color="#8CA1AE", linewidth=.8)
    ax.tick_params(length=0, colors=MUTED, labelsize=9)
    ax.set_axisbelow(True)


def bar_panel(ax, summary, aggregate, scope, metric, title):
    result = summary.loc[summary.scope == scope].set_index("policy").loc[list(NAMES), metric]
    ranges = aggregate.loc[aggregate.scope == scope].groupby("policy")[metric].quantile([.25, .75]).unstack()
    limits = ranges.loc[list(NAMES)]
    width = np.maximum(np.array([result - limits[.25], limits[.75] - result]), 0)
    y = np.arange(len(NAMES))
    ax.barh(y, result, color=COLORS, height=.62, zorder=3)
    ax.errorbar(result, y, xerr=width, fmt="none", ecolor=INK, elinewidth=1, capsize=3, zorder=4)
    margin = max(result.abs().max(), .01) * .04
    for i, value in enumerate(result):
        if value >= 0:
            x, align = limits.iloc[i][.75] + margin, "left"
        else:
            x, align = limits.iloc[i][.25] - margin, "right"
        ax.text(x, i, f"{value:.2%}", color=INK, fontsize=8.7, ha=align, va="center")
    ax.set_yticks(y, labels=LABELS)
    ax.invert_yaxis()
    ax.margins(x=.17)
    ax.set_title(title, loc="left", weight="bold", color=INK, fontsize=12, pad=12)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    format_axis(ax)


def plot(results, destination, fee):
    summary = pd.read_csv(results / "summary.csv").query("fee_bps == @fee")
    aggregate = pd.read_csv(results / "aggregate_by_seed.csv").query("fee_bps == @fee")
    folds = pd.read_csv(results / "paired_oos_folds.csv").query("fee_bps == @fee and contrast in ['horizon_original','horizon_limited']")
    fig = plt.figure(figsize=(12.6, 7.4), facecolor="white")
    grids = fig.add_gridspec(2, 2, height_ratios=[1.05, .77])
    fig.subplots_adjust(left=.135, right=.96, top=.818, bottom=.135, wspace=.40, hspace=.60)
    fig.text(.135, .936, "Does a 10-point rebalancing cap help?", fontsize=20, weight="bold", color=INK)
    fig.text(.135, .895, f"SPY / IEF   |   {fee} bp per unit of one-way turnover   |   12 matched runs per learned strategy",
             fontsize=10.5, color=MUTED)
    bar_panel(fig.add_subplot(grids[0, 0]), summary, aggregate, "development", "cagr", "2013–2025 review · net annualized return")
    bar_panel(fig.add_subplot(grids[0, 1]), summary, aggregate, "holdout_2026", "total_return", "2026 extension · net period return")

    bottom = fig.add_subplot(grids[1, :])
    for tag, name, color, offset in (
        ("horizon_original", "Original targets", "#8AA5B5", -.16),
        ("horizon_limited", "10-point cap", "#AA4B34", .16),
    ):
        subset = folds.loc[folds.contrast == tag]
        bottom.bar(subset.fold + offset, subset.iqm_return_difference, width=.30, color=color, label=name, zorder=3)
    bottom.axhline(0, color="#8CA1AE", lw=.8)
    bottom.axvline(2025.5, color="#8CA1AE", ls="--", lw=.9)
    bottom.set_title("Multi-step minus one-step net return in each fold", loc="left", color=INK, fontsize=12, weight="bold", pad=10)
    bottom.legend(loc="best", frameon=False, fontsize=8.5, ncol=2)
    bottom.set_xticks(sorted(folds.fold.unique()))
    bottom.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=1, symbol=""))
    bottom.set_ylabel("Paired IQM gap (pp)")
    bottom.tick_params(length=0, colors=MUTED, labelsize=9)
    bottom.spines[["top", "left", "right"]].set_visible(False)
    bottom.spines["bottom"].set_color("#BBC9D0")
    bottom.grid(axis="y", color="#E4EBEF", linewidth=.8)
    bottom.set_axisbelow(True)
    fig.text(.135, .042, "Bars are IQMs across matched runs; whiskers show the middle 50% of training runs.\n"
             "The extension includes the first cross-year holding interval and ends on Dec 4, 2026. Source: Yahoo Finance adjusted closes.",
             fontsize=8.5, color=MUTED, linespacing=1.38)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("outputs/run"))
    parser.add_argument("--output", type=Path, default=Path("outputs/performance.png"))
    parser.add_argument("--fee", default=10, type=int, choices=[0, 10, 25])
    args = parser.parse_args()
    plot(args.results, args.output, args.fee)
