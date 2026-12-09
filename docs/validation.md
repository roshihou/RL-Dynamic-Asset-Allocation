# Implementation Validation

## 1. Validation Scope

The candidate passed the six ETF unit tests and all five `--help` commands in a fresh Windows Python 3.13.12 virtual environment. It also passed local JSON normalization and alignment checks on invented inputs. A repeat of the synthetic demo with network and DNS calls intercepted matched the archived synthetic JSON byte for byte.

The full local backtest used the original frozen market input after SHA-256 validation. Every ETF result table matched the archive byte for byte after decompression where applicable. The historical figure regenerated locally with the archived data mappings. Market data, historical results, and the figure remain private pending disclosure clearance.

## 2. Unit Tests

| Test in [`test_allocation.py`](../test_allocation.py) | Purpose |
| --- | --- |
| `test_rebalance_then_hold_uses_drift_and_debits_fee_once` | Matches an analytical wealth path, carries the drifted weight, charges the fee once, and checks daily compounding and gross log accounting. |
| `test_features_do_not_see_execution_close_and_training_cuts_off` | Perturbs prices at and after the execution close. Checks that the current lagged signal, regime and minimum-variance input stay unchanged and that training ends by the signal cutoff. |
| `test_fitted_q_on_analytic_constant_return_market` | Checks stochastic rows, immediate rewards for the myopic case, the analytical discounted value, and the selected allocation in a constant-return model. |
| `test_relative_actions_respect_both_allocation_and_rebalance_limits` | Checks hold, clipped boundary behavior, feasible weights, and the maximum 10-percentage-point adjustment. |
| `test_band_rule_trades_to_nearest_boundary` | Checks a starting weight below, inside, and above the no-trade band. |
| `test_limited_multiperiod_policy_can_trade_ahead_of_favorable_regime` | Uses a constructed regime switch where the limited multi-period policy builds exposure before the favorable regime while the myopic policy reduces it. |

The timing test concerns signal construction and training eligibility. The close-mark execution assumption remains part of the modeled design.

## 3. Synthetic Offline Demonstration

[`examples/synthetic_demo.py`](../examples/synthetic_demo.py) generates **1,250** business-day observations from invented two-asset log-return drifts and Gaussian shocks under four cycling generator regimes. The engine derives its own regimes from the synthetic price history. Its SPY and IEF labels match the input schema. The generator uses fixed seed **20261209**.

After feature construction, the shorter chronological split supplies **164 training weeks** and **72 replay weeks**. A cutoff excludes training rows ending after the first replay signal. The demo reuses the core empirical estimator, policy solver, continuous-holding action lookup, and fee-adjusted replay. It omits the historical design's annual folds and paired bootstrap. Each action-set/horizon/fee combination has its own replay. All **12 configurations** together produce **864 decisions**, of which **170** have off-grid pre-trade weights.

Run `python -B examples/synthetic_demo.py` from the repository root. The CLI writes its synthetic-only diagnostics to `outputs/synthetic_demo.json`. The network-intercepted repeat writes to a separate QA path for comparison. Synthetic portfolio statistics describe the invented price path.

## 4. Numerical Diagnostics

Values below are from the local synthetic diagnostic and its matching rerun. Row errors and residuals are rounded.

| Diagnostic | Original actions | Limited actions |
| --- | ---: | ---: |
| Transition matrix shape | 504 × 84 | 420 × 84 |
| Q-array shape, fee × regime × weight × slot | 3 × 4 × 21 × 6 | 3 × 4 × 21 × 5 |
| Maximum absolute transition row-sum error | $3.33\times10^{-16}$ | $4.44\times10^{-16}$ |
| Maximum absolute Bellman Q residual | $9.22\times10^{-10}$ | $9.16\times10^{-10}$ |
| Value iteration sweeps | 281 | 274 |
| Largest observed one-way weight change | 1.00 | 0.10 |
| Pre-trade and target weight bounds | All in $[0,1]$ | All in $[0,1]$ |
| Action feasibility, fee debits, and daily NAV compounding | Passed | Passed |

The demonstration checks nonnegative transition probabilities, transition rows within `1e-12` of one, finite reward and Q arrays, equality of myopic scores and immediate reward, and a multi-period fixed-point residual below `1e-9`. It explicitly tests off-grid Q interpolation and validates replay choices against eligible slots. The compounding check compares the product of daily net factors to the NAV path. The residual measures numerical consistency with the fitted model. Predictive accuracy is a separate empirical question.

## 5. Reproducibility Boundaries

| Check | Status |
| --- | --- |
| Clean Windows Python 3.13.12 environment | Verified dependency installation, import isolation, unit tests, and synthetic replay |
| Network interception | Verified synthetic replay, CLI help, and the local input checks; zero network or DNS attempts |
| Input rejection and output isolation | Verified. Insufficient backtest coverage, insufficient training history, and a missing plot input directory produce tracebacks. |
| Frozen real-price regression | Verified exact ETF result content. GZIP container timestamps differed. |
| Full historical figure generation | Verified with a headless backend and checked against the archived data mappings |
| Linux and macOS execution | Yet to be verified |

For the real-data regression, first confirm the authorized price input and its fingerprint. Compare aggregate metrics, paired differences, training cutoffs and signal-screen outputs in a fresh ignored directory. For a plot built from another authorized data source, review the source caption. The current [plot template](../plot_results.py#L86-L90) labels the source used by the archived study.

## 6. Research Integrity

The release candidate preserves the ETF allocation and signal algorithms. Course-derived auxiliary code and real market data remain in the private research archive. No archived empirical values or third-party figures are used to substantiate the synthetic checks. The original model inputs, experiment results, and local reference materials remain intact.
