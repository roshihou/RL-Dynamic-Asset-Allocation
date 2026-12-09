# Experimental Design

The study tests whether discounted planning and a local rebalancing cap change allocation behavior on the same historical SPY–IEF market path. See the [mathematical methodology](docs/methodology.md) for state construction, reward, interpolation, and the solver.

## 1. Information Timing and Walk-Forward Split

The study uses weekly holding periods constructed from aligned daily USD adjusted closes. The signal date precedes execution by one observed trading session. At the execution close, the replay uses the drifted pre-trade weight marked at that close and applies the chosen target. The period ends at the next weekly execution close. This distinguishes a lagged market signal from the idealized same-close observation and fill convention.

For an annual test fold, let $u_0$ be its first signal date. A training row is eligible only if its start is on or after $u_0$ minus eight calendar years and its end is on or before $u_0$. Every training holding-period return is therefore realized by the signal cutoff. The historical training routine requires at least 300 complete eligible weekly transitions per fold. The model is estimated once at the start of the fold. The portfolio executes weekly and carries its holdings and wealth across fold boundaries.

The **2013–2025 development review** consists of chronological walk-forward folds that were available during project development. The **2026 extension window** is evaluated separately. Fold membership is determined by the holding-period end, so the extension includes the first cross-year period that starts at the 2025-12-26 close. The final eligible close is 2026-12-04. The full CLI expects coverage of the configured folds and the exact final close. See [`available_history` and `evaluation_periods`](allocation.py#L80-L95) and [`run_market`](allocation.py#L222-L259).

## 2. Circular Block Bootstrap and Matched Seeds

Construct each weekly row before resampling, with its current and successor regime, execution dates, and two realized ETF factors. For training history of length $n$, draw block starts independently and uniformly with replacement from $0,\ldots,n-1$. Use $\lceil n/13\rceil$ blocks of 13 consecutive row indices, wrapping indices modulo $n$. Concatenate the blocks and keep the first $n$ sampled rows.

A row keeps its original successor regime and returns. Neither a wraparound nor a join between sampled blocks creates a new transition between weeks. The block design retains local clusters of observed scenarios while perturbing the estimation sample.

The 12 seed labels are 0 through 11. Within each fold the generator uses `SeedSequence([seed, fold])`, and the same sampled rows feed both action sets and both horizons at every fee. Value iteration then runs deterministically conditional on that sampled model. All learned strategies and baselines are executed on the same realized test-market path. The 12 seeds characterize training-sample sensitivity on that path. See [`training_sample`](allocation.py#L88-L95).

```mermaid
flowchart TD
    A["Completed weekly rows in the preceding eight years"] --> B["13-week circular resampling within each seed and annual fold"]
    B --> C["Myopic and multi-period policies for each of two action sets"]
    C --> D["Freeze each fitted policy for one annual fold"]
    D --> E["Execute weekly on the same realized market path"]
    E --> F["Pair strategy outcomes by seed within each fee"]
```

## 3. Factorial Design and Benchmarks

Use the 2×2 design below at each of **0, 10, and 25 basis points of cost per unit of one-way turnover**. The myopic score uses the estimated immediate reward. The multi-period score uses a continuation value with discount $\gamma=0.95$. The empirical transition matrix is shared across fees within each action set, but rewards and fee-specific policies are evaluated separately.

| Action set | Myopic | Multi-period |
| --- | --- | --- |
| Original, indexed $O$ | Hold or choose 0%, 25%, 50%, 75%, or 100% stock weight | Same targets with continuation value |
| Limited, indexed $L$ | Hold or move ±5 or ±10 percentage points, clipped to the feasible range | Same relative moves with continuation value |

Let $O_0,O_\gamma,L_0,L_\gamma$ denote the four matched outputs for a given metric, fee, window, and seed. The code reports five direct contrasts.

| Contrast | Within-seed difference |
| --- | --- |
| Horizon effect under original actions | $O_\gamma-O_0$ |
| Horizon effect under limited actions | $L_\gamma-L_0$ |
| Limit effect for the myopic policy | $L_0-O_0$ |
| Limit effect for the multi-period policy | $L_\gamma-O_\gamma$ |
| Horizon-by-limit interaction | $(L_\gamma-L_0)-(O_\gamma-O_0)$ |

The interaction measures a difference of contrasts under this factorial simulation. It does not identify a policy intervention's causal effect on market outcomes. See [`CONTRASTS` and `summarize`](run.py#L19-L65).

| Benchmark | Rule and economic role |
| --- | --- |
| Weekly 50/50 | Reset to half SPY and half IEF. It provides an equal-weight rebalancing reference. |
| Rolling minimum variance | Estimate the two variances and covariance from the preceding 63 daily returns available at the signal close. Compute the constrained analytical stock weight and use the nearest slot among hold and the original absolute targets. This provides a risk-based reference. |
| SPY buy-and-hold | Move to full SPY exposure at the first rebalance and keep that exposure. This provides a passive equity reference. |
| No-trade band | Keep the current stock weight inside 45%–55%. Outside the band, move to the nearest boundary. This provides a simple cost-aware rebalancing reference. |
| Weekly 80/20 | Reset to 80% SPY and 20% IEF. This provides a fixed allocation with higher equity exposure than 50/50. |

For minimum variance, the unconstrained SPY weight is
$(\sigma_B^2-\sigma_{SB})/(\sigma_S^2+\sigma_B^2-2\sigma_{SB})$.
The implementation uses 0.5 when the denominator is at most `1e-15`, clips the result to $[0,1]$, and maps it to the nearest feasible target. Benchmark and learned portfolios use common cost and timing conventions, with an initial 50/50 holding. The baselines are comparisons with different risk exposures. See [`make_weekly_market`](allocation.py#L48-L77) and the [benchmark policies](allocation.py#L261-L279).

## 4. Performance Measures and Paired Aggregation

Let $R_d$ be a daily net portfolio return in the selected evaluation scope, $n$ its number of observations, and $n_{\mathrm{yr}}=n/252$. For metrics within a scope, build $N_d=\prod_{k\le d}(1+R_k)$ from $N_0=1$. Portfolio positions are carried across folds during replay. Rebasing for a metric does not reset the actual simulated holdings.

$$
\begin{aligned}
\mathrm{Total\ return} &= N_n-1,\\
\mathrm{CAGR} &=N_n^{1/n_{\mathrm{yr}}}-1,\\
\mathrm{Annualized\ volatility} &=\sqrt{252}\,s_R,\\
\mathrm{Sharpe}_{r_f=0} &=\sqrt{252}\,\bar R/s_R,\\
\mathrm{Maximum\ drawdown} &=\min_d\left(N_d/\max_{0\le k\le d}N_k-1\right),\\
\mathrm{Annual\ turnover} &=\frac{1}{n_{\mathrm{yr}}}\sum_t|a_t-w_t|.
\end{aligned}
$$

Here $s_R$ is the sample standard deviation of daily returns. The implementation returns zero for Sharpe when volatility is zero. Drawdown uses the negative-return convention. Turnover is one-way and includes the first rebalance from the initial portfolio. The extension is shown using its cumulative period return, with annualized measures available as separate metrics. See [`metrics`](allocation.py#L198-L219).

The interquartile mean (IQM) averages the middle half of the empirical distribution. The implementation weights sorted observations by their overlap with the percentile interval $[0.25,0.75]$. With 12 observations of equal weight this selects the middle six. Strategy summaries first aggregate each strategy. Paired contrasts first subtract the matched values within a seed, then aggregate those differences.

$$
\operatorname{IQM}(Y-X)\quad\text{and}\quad
\operatorname{IQM}(Y)-\operatorname{IQM}(X)
$$

Here $X$ and $Y$ denote matched series of metric values. The two expressions are unequal in general and can coincide in particular samples. The archived paired summary stores IQM, mean, quartiles, extrema, and positive-seed counts. Seed quartiles describe variation across training draws and do not form an independent-market confidence interval. Per-fold horizon contrasts use cumulative net returns. See [`iqm` and `summarize`](run.py#L28-L65).

## 5. Out-of-Sample Signal Diagnostic

The response is next week's SPY-minus-IEF simple return, equivalently $g_S-g_B$. Within each annual fold, three forecasts are estimated from the eligible training history before replay begins.

1. The unconditional training mean.
2. The four-regime conditional mean.
3. The conditional mean under the sign of the trailing 63-session SPY-minus-IEF return, with a zero spread in the nonnegative group.

The conditional estimators use four pseudo-observations at the unconditional mean. The diagnostic uses the eligible training rows in their original order. Evaluation reports RMSE, relative out-of-sample $R^2$ against the unconditional forecast, sign accuracy, and forecast and realized means. The relative $R^2$ is $1-\mathrm{SSE}_{\mathrm{model}}/\mathrm{SSE}_{\mathrm{unconditional}}$ over the relevant test rows.

The relative-trend rule passes the screen only if its RMSE is strictly lower than **both** comparisons in at least **7 of the 13** development folds and in each of the two pooled evaluation windows. The frozen allocation model uses the original four-state signal. The detailed local diagnostics export the conditional forecast in `relative_trend`. The two-group label is used internally to construct the forecast. See [`audit_signals`](signal_audit.py#L30-L54).

## 6. Synthetic Check and Empirical Availability

The [synthetic example](examples/synthetic_demo.py) uses a shorter chronological split through the same estimator, solver, and replay functions. It checks implementation properties without applying the real-data annual schedule. The [validation record](docs/validation.md) gives its diagnostics.

The design, settings, and evaluation rules are included here. The market snapshot, observed empirical comparison results, and performance figures remain in the original local archive pending confirmation of disclosure rights.
