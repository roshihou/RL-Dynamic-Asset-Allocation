"""Run the frozen allocation engine on reproducible synthetic prices."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Support direct execution from the repository without installing it as a package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from allocation import (
    ACTION_SETS,
    FEES_BPS,
    HOLDINGS,
    MARKET_STATES,
    MULTI_DISCOUNT,
    available_history,
    empirical_model,
    fit_policies,
    make_weekly_market,
    metrics,
    policy_weight,
    replay,
)


SYNTHETIC_SEED = 20261209


def synthetic_prices():
    random = np.random.default_rng(SYNTHETIC_SEED)
    dates = pd.bdate_range("2040-01-02", periods=1_250)
    # Invented drift regimes and shocks. Ticker labels only match the input schema.
    drifts = np.array([[0.0007, 0.00035], [0.00085, -0.0004],
                      [-0.00075, 0.0003], [-0.0006, -0.00035]])
    regimes = (np.arange(len(dates)) // 88) % len(drifts)
    shocks = random.normal(0.0, [0.004, 0.002], size=(len(dates), 2))
    logs = drifts[regimes] + shocks
    logs[0] = 0
    prices = pd.DataFrame(100 * np.exp(np.cumsum(logs, axis=0)), index=dates, columns=["SPY", "IEF"])
    prices.index.name = "date"
    if not (np.isfinite(prices.to_numpy()).all() and (prices.to_numpy() > 0).all()):
        raise ValueError("Synthetic prices must be positive and finite")
    return prices


def check_replay(daily, trades, action_set, fee_bps, test):
    np.testing.assert_array_equal(trades.date, test.start)
    if len(trades) != len(test) or not daily.date.is_unique:
        raise ValueError("Unexpected number of synthetic decisions or duplicate daily rows")
    prior = trades.prior_spy_weight.to_numpy()
    target = trades.target_spy_weight.to_numpy()
    eligible = action_set.targets(prior)
    np.testing.assert_allclose(np.min(np.abs(eligible - target[:, None]), axis=1), 0, atol=1e-12)
    if np.any((prior < 0) | (prior > 1) | (target < 0) | (target > 1)):
        raise ValueError("Holdings outside [0, 1]")
    turnover = np.abs(target - prior)
    np.testing.assert_allclose(trades.turnover, turnover, atol=1e-12)
    if action_set.relative and turnover.max() > 0.10 + 1e-12:
        raise ValueError("Synthetic limited policy violated the 10-point cap")
    np.testing.assert_allclose(trades.fee_fraction, fee_bps / 10_000 * turnover, atol=1e-12)
    nav = daily.nav.to_numpy()
    if np.any((nav <= 0) | ~np.isfinite(nav)):
        raise ValueError("Synthetic NAV must be positive and finite")
    np.testing.assert_allclose(np.cumprod(1 + daily.net_return), nav, atol=1e-12, rtol=1e-12)


def run_demo():
    market = make_weekly_market(synthetic_prices())
    test = market.periods.iloc[len(market.periods) * 7 // 10:]
    cutoff = test.signal.iloc[0]
    train = available_history(market.periods, cutoff)
    if len(train) == 0 or train.end.max() > cutoff or not (test.signal < test.start).all():
        raise ValueError("Synthetic train and test timing is invalid")
    if set(train.market) != set(range(MARKET_STATES)):
        raise ValueError("Synthetic training sample does not cover all four market states")

    model_checks = {}
    run_checks = []
    continuous_decisions = 0
    n_states = MARKET_STATES * len(HOLDINGS)
    for name, action_set in ACTION_SETS.items():
        reward, transition = empirical_model(train, action_set=action_set)
        one, multi, sweeps = fit_policies(train, action_set=action_set)
        n_actions = 1 + len(action_set.moves)
        expected_q_shape = (len(FEES_BPS), MARKET_STATES, len(HOLDINGS), n_actions)
        if reward.shape != expected_q_shape or one.shape != expected_q_shape or multi.shape != expected_q_shape:
            raise ValueError("Unexpected shape for reward or Q tables")
        if transition.shape != (n_states * n_actions, n_states) or np.any(transition < 0):
            raise ValueError("Invalid transition matrix shape or probability")
        if any(not np.isfinite(table).all() for table in (reward, transition, one, multi)):
            raise ValueError("Synthetic model contains non-finite entries")
        row_error = float(np.max(np.abs(transition.sum(axis=1) - 1)))
        np.testing.assert_allclose(transition.sum(axis=1), 1, atol=1e-12, rtol=0)
        np.testing.assert_array_equal(one, reward)
        continuation = np.einsum("ij,bj->bi", transition, multi.max(axis=-1).reshape(len(FEES_BPS), n_states))
        bellman_error = float(np.max(np.abs(multi - reward - MULTI_DISCOUNT * continuation.reshape(multi.shape))))
        if bellman_error > 1e-9:
            raise ValueError("Synthetic multi-period Q table fails the Bellman residual check")

        # Off-grid choice uses the same linear interpolation as the real experiment.
        probe_weight = 0.4375
        probe = multi[0, 0]
        low = np.searchsorted(HOLDINGS, probe_weight) - 1
        mix = (probe_weight - HOLDINGS[low]) / (HOLDINGS[low + 1] - HOLDINGS[low])
        scores = (1 - mix) * probe[low] + mix * probe[low + 1]
        choice = np.flatnonzero(scores >= scores.max() - 1e-12)[0]
        np.testing.assert_allclose(policy_weight(multi[0], 0, probe_weight, action_set),
                                   action_set.targets(probe_weight)[choice], atol=1e-12)
        model_checks[name] = {"transition_shape": list(transition.shape), "q_shape": list(multi.shape),
                              "max_row_sum_error": row_error, "bellman_residual": bellman_error,
                              "value_iteration_sweeps": sweeps}
        for fee_index, fee in enumerate(FEES_BPS):
            for horizon, table in (("one_step", one[fee_index]), ("multi_step", multi[fee_index])):
                daily, trades = replay(
                    market.daily_prices, test,
                    lambda week, weight: policy_weight(table, week.market, weight, action_set),
                    fee,
                )
                check_replay(daily, trades, action_set, fee, test)
                positions = trades.prior_spy_weight.to_numpy() * (len(HOLDINGS) - 1)
                off_grid = int(np.sum(np.abs(positions - np.rint(positions)) > 1e-8))
                continuous_decisions += off_grid
                performance = metrics(daily, trades)
                if not np.isfinite(list(performance.values())).all():
                    raise ValueError("Synthetic metrics contain non-finite values")
                run_checks.append({"actions": name, "horizon": horizon, "fee_bps": fee,
                                   "daily_rows": len(daily), "off_grid_decisions": off_grid,
                                   "max_one_way_turnover": float(trades.turnover.max()),
                                   "ending_nav": float(daily.nav.iloc[-1]),
                                   **performance})
    if continuous_decisions == 0:
        raise ValueError("Synthetic replay did not exercise off-grid holdings")
    return {"data": "synthetic", "seed": SYNTHETIC_SEED, "market_states": MARKET_STATES,
            "holdings_grid_points": len(HOLDINGS), "train_weeks": len(train),
            "test_weeks": len(test), "decision_rows": len(test) * len(run_checks),
            "off_grid_decisions": continuous_decisions, "models": model_checks, "runs": run_checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/synthetic_demo.json"))
    args = parser.parse_args()
    result = run_demo()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"SYNTHETIC DATA ONLY | seed={result['seed']} | train={result['train_weeks']} weeks | test={result['test_weeks']} weeks")
    for name, model in result["models"].items():
        print(f"{name}: P={model['transition_shape']}, Q={model['q_shape']}, "
              f"max row-sum error={model['max_row_sum_error']:.2e}, "
              f"Bellman residual={model['bellman_residual']:.2e}")
    for item in result["runs"]:
        print(f"{item['actions']:8} {item['horizon']:10} {item['fee_bps']:2} bp "
              f"NAV={item['ending_nav']:.6f} max turnover={item['max_one_way_turnover']:.4f}")
    print(f"Checked {result['decision_rows']} decisions, including {result['off_grid_decisions']} off-grid holdings.")
    print(f"Synthetic diagnostics written to {args.output}")


if __name__ == "__main__":
    main()
