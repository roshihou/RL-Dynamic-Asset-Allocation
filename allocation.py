"""Walk-forward allocation research with matched one-step and multi-step policies."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


MARKET_STATES = 4
HOLDINGS = np.linspace(0.0, 1.0, 21)
FEES_BPS = (0, 10, 25)
SEEDS = tuple(range(12))
MULTI_DISCOUNT = 0.95
FEATURE_DAYS = 63
TRAIN_YEARS = 8
FIRST_TEST = pd.Timestamp("2013-01-01")
DEVELOPMENT_END = pd.Timestamp("2025-12-31")
LAST_TEST = pd.Timestamp("2026-12-04")
BLOCK_WEEKS = 13
PRIOR_WEEKS = 4


@dataclass(frozen=True)
class ActionSet:
    moves: tuple[float, ...]
    relative: bool = False

    def targets(self, weight):
        current = np.asarray(weight)[..., None]
        if self.relative:
            adjustments = np.clip(current + np.array(self.moves), 0.0, 1.0)
        else:
            adjustments = np.broadcast_to(self.moves, current.shape[:-1] + (len(self.moves),))
        return np.concatenate((current, adjustments), axis=-1)


ORIGINAL_ACTIONS = ActionSet((0.0, 0.25, 0.50, 0.75, 1.0))
LIMITED_ACTIONS = ActionSet((-0.10, -0.05, 0.05, 0.10), relative=True)
ACTION_SETS = {"original": ORIGINAL_ACTIONS, "limited": LIMITED_ACTIONS}


@dataclass(frozen=True)
class WeeklyMarket:
    periods: pd.DataFrame
    daily_prices: pd.DataFrame


def make_weekly_market(prices):
    weekly = prices.index.to_series().resample("W-FRI").last().dropna()
    # A Friday bin is usable once the input extends through that calendar week.
    weekly = weekly.loc[weekly.index <= prices.index[-1]]
    indices = prices.index.get_indexer(weekly)
    indices = indices[indices > FEATURE_DAYS]
    features = prices.pct_change(FEATURE_DAYS, fill_method=None).to_numpy()[indices - 1]
    state = (features[:, 0] >= 0).astype(int) * 2 + (features[:, 1] >= 0)
    returns = prices.pct_change(fill_method=None)
    var = returns.rolling(FEATURE_DAYS).var().to_numpy()[indices - 1]
    cov = returns["SPY"].rolling(FEATURE_DAYS).cov(returns["IEF"]).to_numpy()[indices - 1]
    # Precompute the constrained risky weight from the 2-asset minimum-variance formula.
    denominator = var[:, 0] + var[:, 1] - 2 * cov
    minvar = np.divide(var[:, 1] - cov, denominator, out=np.full(len(indices), 0.5), where=denominator > 1e-15)
    gross = prices.to_numpy()[indices[1:]] / prices.to_numpy()[indices[:-1]]
    periods = pd.DataFrame({
        "start": prices.index[indices[:-1]],
        "signal": prices.index[indices[:-1] - 1],
        "end": prices.index[indices[1:]],
        "start_idx": indices[:-1],
        "end_idx": indices[1:],
        "market": state[:-1],
        "next_market": state[1:],
        "relative_trend": (features[:-1, 0] >= features[:-1, 1]).astype(int),
        "spy_gross": gross[:, 0],
        "ief_gross": gross[:, 1],
        "minvar": minvar[:-1].clip(0.0, 1.0),
    })
    periods["fold"] = periods.end.dt.year
    return WeeklyMarket(periods, prices)


def available_history(periods, cutoff):
    return periods.loc[(periods.start >= cutoff - pd.DateOffset(years=TRAIN_YEARS)) & (periods.end <= cutoff)]


def evaluation_periods(periods):
    return periods.loc[(periods.start >= FIRST_TEST) & (periods.end <= LAST_TEST)]


def training_sample(periods, cutoff, seed, fold):
    available = available_history(periods, cutoff)
    if len(available) < 300:
        raise ValueError(f"Training history for {fold} has only {len(available)} complete weeks")
    random = np.random.default_rng(np.random.SeedSequence([seed, fold]))
    block_start = random.integers(0, len(available), size=(len(available) + BLOCK_WEEKS - 1) // BLOCK_WEEKS)
    selection = ((block_start[:, None] + np.arange(BLOCK_WEEKS)) % len(available)).ravel()[:len(available)]
    return available.iloc[selection], available


def empirical_model(sample, fees_bps=FEES_BPS, action_set=ORIGINAL_ACTIONS):
    """Estimate a Bellman operator from historical one-step outcomes for each action."""
    targets = action_set.targets(HOLDINGS)
    grid_size, actions = targets.shape
    turnover = np.abs(targets - HOLDINGS[:, None])
    spy, ief = sample[["spy_gross", "ief_gross"]].to_numpy().T
    post_spy = spy[:, None, None] * targets
    period_gross = post_spy + ief[:, None, None] * (1 - targets)
    next_holding = np.clip(post_spy / period_gross, 0, 1) * (grid_size - 1)
    lower = np.floor(next_holding).astype(int)
    upper = np.minimum(lower + 1, grid_size - 1)
    upper_weight = next_holding - lower
    state = sample.market.to_numpy(dtype=int)
    next_state = sample.next_market.to_numpy(dtype=int)
    local_pair = np.arange(grid_size * actions).reshape(grid_size, actions)
    pair = state[:, None, None] * grid_size * actions + local_pair
    market_offset = next_state[:, None, None] * grid_size
    n_states = MARKET_STATES * grid_size
    n_pairs = n_states * actions

    lower_bin = (pair * n_states + market_offset + lower).ravel()
    upper_bin = (pair * n_states + market_offset + upper).ravel()
    transition_sum = (
        np.bincount(lower_bin, weights=(1 - upper_weight).ravel(), minlength=n_pairs * n_states)
        + np.bincount(upper_bin, weights=upper_weight.ravel(), minlength=n_pairs * n_states)
    ).reshape(MARKET_STATES, grid_size, actions, n_states)
    state_counts = np.bincount(state, minlength=MARKET_STATES)
    # A pooled historical prior contributes the same four pseudo-observations to each regime.
    state_total = state_counts + PRIOR_WEEKS
    prior_transition = transition_sum.sum(axis=0) / len(sample)
    transition = (transition_sum + PRIOR_WEEKS * prior_transition) / state_total[:, None, None, None]

    log_gross = np.log(period_gross)
    reward_means = []
    for cost in fees_bps:
        reward = log_gross + np.log1p(-cost / 10_000 * turnover)
        reward_sum = np.bincount(pair.ravel(), weights=reward.ravel(), minlength=n_pairs)
        reward_sum = reward_sum.reshape(MARKET_STATES, grid_size, actions)
        prior_reward = reward_sum.sum(axis=0) / len(sample)
        reward_means.append((reward_sum + PRIOR_WEEKS * prior_reward) / state_total[:, None, None])
    return np.stack(reward_means), transition.reshape(n_pairs, n_states)


def fit_policies(sample, fees_bps=FEES_BPS, discount=MULTI_DISCOUNT, action_set=ORIGINAL_ACTIONS):
    reward, transition = empirical_model(sample, fees_bps, action_set)
    values = reward.max(axis=-1).reshape(len(fees_bps), -1)
    for iteration in range(1, 451):
        continuation = np.einsum("ij,bj->bi", transition, values).reshape(reward.shape)
        q_values = reward + discount * continuation
        updated = q_values.max(axis=-1).reshape(values.shape)
        if np.max(np.abs(updated - values)) < 1e-9:
            return reward, q_values, iteration
        values = updated
    raise RuntimeError("Fitted Q iteration failed to converge")


def policy_weight(q_values, state, weight, action_set=ORIGINAL_ACTIONS):
    position = weight * (len(HOLDINGS) - 1)
    low = int(np.floor(position))
    high = min(low + 1, len(HOLDINGS) - 1)
    scores = q_values[state, low] + (position - low) * (q_values[state, high] - q_values[state, low])
    action = np.flatnonzero(scores >= scores.max() - 1e-12)[0]
    return float(action_set.targets(weight)[action])


def band_weight(weight, lower=0.45, upper=0.55):
    return float(np.clip(weight, lower, upper))


def replay(prices, test, policy, fee_bps):
    """Carry drifted holdings across windows and hold between observed week-end closes."""
    data = prices.to_numpy()
    weight = 0.5
    wealth = 1.0
    daily_rows = []
    trades = []
    for t in test.itertuples(index=False):
        target = float(policy(t, weight))
        if not 0 <= target <= 1:
            raise ValueError("Target stock weight must be in [0, 1]")
        turnover = abs(target - weight)
        trade_cost = fee_bps / 10_000 * turnover
        relative = data[t.start_idx + 1:t.end_idx + 1] / data[t.start_idx]
        period_gross = target * relative[:, 0] + (1 - target) * relative[:, 1]
        net_wealth = wealth * (1 - trade_cost) * period_gross
        daily_return = net_wealth / np.r_[wealth, net_wealth[:-1]] - 1.0
        dates = prices.index[t.start_idx + 1:t.end_idx + 1]
        daily_rows.extend(zip(dates, np.full(len(dates), t.fold), daily_return, net_wealth))
        trades.append((t.start, t.signal, t.end, t.fold, t.market, weight, target, turnover, trade_cost))
        weight = np.clip(target * relative[-1, 0] / period_gross[-1], 0, 1)
        wealth = net_wealth[-1]
    daily = pd.DataFrame(daily_rows, columns=["date", "fold", "net_return", "nav"])
    trading = pd.DataFrame(trades, columns=[
        "date", "signal", "end", "fold", "market", "prior_spy_weight", "target_spy_weight", "turnover", "fee_fraction",
    ])
    if daily.date.duplicated().any() or not daily.date.is_monotonic_increasing:
        raise ValueError("Backtest holding periods overlap or are out of order")
    return daily, trading


def metrics(daily, trades):
    returns = daily.net_return.to_numpy()
    log_returns = np.log1p(returns)
    wealth = np.exp(np.cumsum(log_returns))
    high = np.maximum.accumulate(np.r_[1.0, wealth])[1:]
    years = len(returns) / 252
    sigma = returns.std(ddof=1)
    net_log_annual = log_returns.sum() / years
    fee_log_annual = np.log1p(-trades.fee_fraction).sum() / years
    return {
        "total_return": wealth[-1] - 1,
        "cagr": np.exp(np.log(wealth[-1]) / years) - 1,
        "volatility": sigma * np.sqrt(252),
        "sharpe_rf0": returns.mean() / sigma * np.sqrt(252) if sigma > 0 else 0.0,
        "max_drawdown": np.min(wealth / high - 1),
        "annual_turnover": trades.turnover.sum() / years,
        "mean_spy_weight": trades.target_spy_weight.mean(),
        "hold_fraction": (trades.turnover <= 1e-12).mean(),
        "gross_log_annual": net_log_annual - fee_log_annual,
        "fee_log_annual": fee_log_annual,
        "net_log_annual": net_log_annual,
    }


def run_market(prices, progress=print):
    market = make_weekly_market(prices)
    test = evaluation_periods(market.periods)
    if test.empty or test.fold.nunique() != LAST_TEST.year - FIRST_TEST.year + 1 or test.end.max() != LAST_TEST:
        raise ValueError("Input prices do not cover the original windows and the complete locked extension")
    fitted = {}
    audit = []
    for year, period in test.groupby("fold"):
        cutoff = period.signal.iloc[0]
        for seed in SEEDS:
            sample, train = training_sample(market.periods, cutoff, seed, year)
            iterations = {}
            for name, action_set in ACTION_SETS.items():
                one, multi, iterations[name] = fit_policies(sample, action_set=action_set)
                fitted[year, seed, name] = (one, multi)
            audit.append({
                "fold": year, "seed": seed, "train_start": train.start.min(), "train_end": train.end.max(),
                "first_test_signal": cutoff, "first_test_execution": period.start.min(),
                "last_test_close": period.end.max(), "training_weeks": len(train), "test_weeks": len(period),
                "iterations_original": iterations["original"], "iterations_limited": iterations["limited"],
            })
        progress(f"Fold {year}: {len(train)} past weekly transitions, {len(period)} test transitions")

    primary, yearly, nav, all_trades = [], [], [], []

    def evaluate(label, seed, fee, choose):
        daily, trading = replay(market.daily_prices, test, choose, fee)
        identity = {"policy": label, "seed": seed, "fee_bps": fee}
        for scope, development in (("development", True), ("holdout_2026", False)):
            daily_part = daily.loc[(daily.fold <= DEVELOPMENT_END.year) == development]
            trade_part = trading.loc[(trading.fold <= DEVELOPMENT_END.year) == development]
            primary.append(identity | {"scope": scope} | metrics(daily_part, trade_part))
        trade_groups = trading.groupby("fold")
        for year, daily_slice in daily.groupby("fold"):
            order_slice = trade_groups.get_group(year)
            yearly.append(identity | {"fold": year} | metrics(daily_slice, order_slice))
        nav.append(daily.assign(**identity))
        all_trades.append(trading.assign(**identity))

    def minvar(period, weight):
        candidates = ORIGINAL_ACTIONS.targets(weight)
        return float(candidates[np.argmin(np.abs(candidates - period.minvar))])

    for fee_id, fee in enumerate(FEES_BPS):
        for seed in SEEDS:
            for space, action_set in ACTION_SETS.items():
                for horizon, name in enumerate(("myopic", "multiperiod")):
                    def decide(period, weight):
                        q = fitted[period.fold, seed, space][horizon][fee_id]
                        return policy_weight(q, period.market, weight, action_set)

                    label = name if space == "original" else f"{name}_limited"
                    evaluate(label, seed, fee, decide)
        evaluate("equal_weight", -1, fee, lambda _period, _weight: 0.5)
        evaluate("minimum_variance", -1, fee, minvar)
        evaluate("spy_buy_hold", -1, fee, lambda _period, _weight: 1.0)
        evaluate("no_trade_band", -1, fee, lambda _period, weight: band_weight(weight))
        evaluate("fixed_80_20", -1, fee, lambda _period, _weight: 0.8)
    return {
        "aggregate_by_seed": pd.DataFrame(primary),
        "fold_by_seed": pd.DataFrame(yearly),
        "daily_nav": pd.concat(nav, ignore_index=True),
        "trades": pd.concat(all_trades, ignore_index=True),
        "training_audit": pd.DataFrame(audit),
    }
