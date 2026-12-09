"""Test next-week stock-minus-bond forecast skill on unseen weekly returns."""

import numpy as np
import pandas as pd

from allocation import PRIOR_WEEKS, available_history, evaluation_periods, make_weekly_market


FORECASTS = ("unconditional", "four_states", "relative_trend")


def predict_returns(train, test, label, prior_mean):
    statistics = train.groupby(label).spread.agg(["sum", "count"])
    conditional = (statistics["sum"] + PRIOR_WEEKS * prior_mean) / (statistics["count"] + PRIOR_WEEKS)
    return test[label].map(conditional).fillna(prior_mean)


def forecast_scores(data, window):
    realized = data.spread.to_numpy()
    sse = {name: np.sum((data[name].to_numpy() - realized) ** 2) for name in FORECASTS}
    return [
        {"window": window, "forecast": name, "weeks": len(data),
         "rmse": np.sqrt(sse[name] / len(data)), "r2_vs_unconditional": 1 - sse[name] / sse["unconditional"],
         "sign_accuracy": np.mean(np.sign(data[name]) == np.sign(realized)),
         "mean_forecast": data[name].mean(), "mean_realized": data.spread.mean()}
        for name in FORECASTS
    ]


def audit_signals(prices):
    periods = make_weekly_market(prices).periods.assign(spread=lambda f: f.spy_gross - f.ief_gross)
    signals, scores = [], []
    for fold, window in evaluation_periods(periods).groupby("fold"):
        train = available_history(periods, window.signal.iloc[0])
        unconditional = train.spread.mean()
        forecast = window[["signal", "start", "end", "fold", "market", "relative_trend", "spread"]].copy()
        forecast["unconditional"] = unconditional
        forecast["four_states"] = predict_returns(train, window, "market", unconditional)
        forecast["relative_trend"] = predict_returns(train, window, "relative_trend", unconditional)
        signals.append(forecast)
        scores.extend(forecast_scores(forecast, str(fold)))
    forecasts = pd.concat(signals, ignore_index=True)
    for name, mask in [("development", forecasts.fold <= 2025), ("holdout_2026", forecasts.fold == 2026)]:
        scores.extend(forecast_scores(forecasts.loc[mask], name))
    summary = pd.DataFrame(scores)
    annual = summary.loc[summary.window.str.fullmatch(r"201[3-9]|202[0-5]")].pivot(index="window", columns="forecast", values="rmse")
    skill = summary.loc[summary.window.isin(["development", "holdout_2026"])].pivot(index="window", columns="forecast", values="rmse")
    wins = int(((annual.relative_trend < annual.unconditional) & (annual.relative_trend < annual.four_states)).sum())
    improves_dev = bool(skill.loc["development", "relative_trend"] < skill.loc["development", ["unconditional", "four_states"]].min())
    improves_holdout = bool(skill.loc["holdout_2026", "relative_trend"] < skill.loc["holdout_2026", ["unconditional", "four_states"]].min())
    decision = {"development_windows_beats_both": wins, "development_pooled_beats_both": improves_dev,
                "holdout_pooled_beats_both": improves_holdout,
                "passes_prediction_gate": wins >= 7 and improves_dev and improves_holdout}
    return forecasts, summary, decision
