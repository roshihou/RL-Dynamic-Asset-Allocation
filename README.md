# Dynamic Asset Allocation with Model-Based Reinforcement Learning

*Empirical MDP Planning, Transaction Costs, Rebalancing Constraints, and Walk-Forward Backtesting*

## Project Overview

Inspired by an undergraduate course in Quantitative Analysis Software Applications at Fudan University, this project extends a classroom allocation problem into an independent empirical study of **SPY and IEF**. It estimates a finite Markov decision process (MDP) from historical ETF observations and solves it with vectorized Bellman value iteration.

The study asks when looking ahead changes an allocation decision. A rebalance incurs a cost today and changes the weight carried into the next period. A cap on each weight adjustment can require more than one rebalance to reach a target. These mechanisms make the comparison between immediate and multi-period planning economically meaningful.

[Mathematical methodology](docs/methodology.md) · [Experiment protocol](experiment.md) · [Validation record](docs/validation.md) · [Data requirements](docs/data.md)

## Research Questions

1. Does multi-period planning improve allocation decisions relative to a myopic policy?
2. Can local rebalancing constraints mitigate excessive portfolio turnover?
3. How robust are the differences to transaction costs, training-sample perturbations, and market conditions?

## Technical Highlights

| Component | Research configuration |
| --- | --- |
| State representation | **84 discrete states** from four market regimes and 21 pre-trade stock weights |
| Actions | **504 original** and **420 limited** state–action slots, including hold |
| Estimation and planning | Empirical rewards and transitions, linear interpolation for portfolio weights, and vectorized Bellman value iteration |
| Walk-forward evaluation | Eight-year rolling training windows, annual refits, and weekly execution |
| Experimental controls | 13-week circular block bootstrap, 12 matched seeds, three cost scenarios, a 2×2 factorial design, and five benchmark rules |

Slots can map to the same target at grid points or allocation boundaries. The rolling design describes the historical research protocol. The offline demo uses a smaller synthetic split.

## Research Pipeline

```mermaid
flowchart TD
    A["ETF prices"] --> B["Features"]
    B --> C["State/action"]
    C --> D["Estimate MDP"]
    D --> E["Value iterate"]
    E --> F["Policy"]
    F --> G["Backtest"]
    G --> H["Paired stats"]
```

The pipeline constructs weekly market features and state–action spaces, estimates empirical rewards and transitions, solves the Bellman equations, executes policies at continuous portfolio weights, and evaluates walk-forward backtests using paired statistical comparisons.

## Mathematical Framework

The state is $s_t=(m_t,w_t)$, where $m_t$ is the four-regime market label and $w_t$ is the pre-trade SPY weight. Let $a_t$ be the target SPY weight, $g_{S,t+1}$ and $g_{B,t+1}$ the stock and bond gross returns, and $c$ the proportional fee per unit of one-way turnover.

$$
g_{p,t+1}=a_tg_{S,t+1}+(1-a_t)g_{B,t+1}
$$

$$
r_{t+1}=\log(g_{p,t+1})+\log(1-c|a_t-w_t|),
\qquad
w_{t+1}=\frac{a_tg_{S,t+1}}{g_{p,t+1}}
$$

The myopic rule scores actions by their smoothed expected one-period reward, $Q_{\mathrm{myopic}}(s,a)=\tilde r(s,a)$. The multi-period rule uses $\gamma=0.95$ and solves

```math
Q^{\ast}(s,a)=\tilde{r}(s,a)+\gamma\sum_{s^{\prime}}\tilde{P}(s^{\prime}\mid s,a)V^{\ast}(s^{\prime})
```

```math
V^{\ast}(s)=\max_{a} Q^{\ast}(s,a)
```

One interpolation assigns the next drifted holding to adjacent grid states when estimating transitions. A second interpolates action scores at the current weight in the simulated portfolio. The [methodology](docs/methodology.md) derives both steps and states when planning can reduce to a one-period decision.

## Experimental Design

| Action set | Myopic, discount 0 | Multi-period, discount 0.95 |
| --- | --- | --- |
| Original | Hold or choose an absolute target | Same actions with continuation value |
| Limited | Hold or adjust by ±5 or ±10 percentage points | Same actions with continuation value |

The study solves each configuration at **0, 10, and 25 basis points** of cost per unit of one-way turnover. Benchmarks are weekly 50/50, rolling minimum variance, SPY buy-and-hold, a 45%–55% no-trade band, and weekly 80/20.

Within each year and seed, the four strategies share the same resampled training observations and all seeds face the same realized test-market path. The interquartile mean (IQM) summarizes each strategy and the separately computed within-seed differences. The [experiment protocol](experiment.md) defines the five contrasts, metric formulas, and signal-screening rule.

## Implementation Validation

| Check | Verified on the local candidate |
| --- | --- |
| Unit tests and CLI checks | **6 ETF tests** passed. All **5 CLI help commands** passed in the release-candidate checks. |
| Synthetic input | Fixed seed **20261209**, **164 training weeks**, **72 replay weeks**, and **12 configurations** |
| Replay coverage | **864 weekly decisions**, including **170** with off-grid holdings |
| Allocation cap | Maximum one-way turnover for limited actions was **0.10** of portfolio weight per decision |
| Transition rows | Maximum absolute row-sum errors were approximately **3.33 × 10⁻¹⁶** and **4.44 × 10⁻¹⁶** for the original and limited models |
| Bellman solution | Largest observed residual was approximately **9.22 × 10⁻¹⁰** |
| Offline check | The synthetic run reproduced its saved diagnostics with network calls blocked |

These checks concern numerical implementation on an invented market. See the [validation record](docs/validation.md) for test names, tolerances, and pending checks.

## Empirical Results and Availability

The archived study evaluates fee-adjusted return, annualized volatility, zero-rate Sharpe ratio, maximum drawdown, and one-way turnover. It reports the **2013–2025 development review** and the **2026 extension window** separately. The historical workflow can run locally with an authorized price series that meets the fixed coverage requirements.

A clean Windows run reproduced the archived ETF experiment using the original frozen input. The result tables and the decompressed daily and weekly records matched the archive exactly. Market observations, historical results, and performance figures remain in the local research archive pending disclosure clearance.

## Repository Structure

```text
.
├── README.md
├── experiment.md
├── requirements.txt
├── .gitignore
├── allocation.py
├── data_source.py
├── extend_prices.py
├── plot_results.py
├── run.py
├── signal_audit.py
├── test_allocation.py
├── docs/
│   ├── data.md
│   ├── methodology.md
│   ├── references.md
│   └── validation.md
└── examples/
    └── synthetic_demo.py
```

- [`allocation.py`](allocation.py) estimates the MDP, solves policies, and replays allocations. [`run.py`](run.py) runs the complete experiment and paired summaries.
- [`data_source.py`](data_source.py) validates or parses local data. [`extend_prices.py`](extend_prices.py) aligns authorized local adjusted-price snapshots.
- [`signal_audit.py`](signal_audit.py) evaluates the forecasts. [`plot_results.py`](plot_results.py) plots locally generated results. [`test_allocation.py`](test_allocation.py) and the [synthetic demo](examples/synthetic_demo.py) check the implementation.

## Quick Start

Use Python 3.13 and run the commands from the repository root. The Windows commands below were verified in a fresh Python 3.13.12 virtual environment.

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B -m unittest -v
.\.venv\Scripts\python.exe -B examples/synthetic_demo.py
```

**Linux or macOS**

These commands have been reviewed for Unix-style paths. Execution on Linux and macOS has yet to be verified.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -B -m unittest -v
.venv/bin/python -B examples/synthetic_demo.py
```

**Authorized local market data**

```bash
python -B data_source.py --validate path/to/prices.csv
python -B run.py --prices path/to/prices.csv --results outputs/full_run
python -B plot_results.py --results outputs/full_run --output outputs/full_run/performance.png
```

Replace `path/to/prices.csv` with your local input. `run.py` requires a new or empty results directory. The synthetic demo writes `outputs/synthetic_demo.json`. See [Data and Reproduction](docs/data.md) for coverage, adjustment conventions, and the distinction between frozen-snapshot and approximate reproduction.

## Limitations

- The portfolio is a price taker. The cost model is proportional and abstracts from spread, slippage, and market impact.
- Features use the preceding trading session. Execution uses holdings marked at the same close as the simulated fill, an idealized timing convention.
- The four-regime state approximates the Markov property. Grid discretization and interpolation introduce approximation error. An estimated transition model can also drift as markets change, and multi-period planning can propagate estimation errors.
- The objective is discounted net log return. Sharpe ratio and drawdown are realized evaluation metrics.
- Bootstrap seeds describe training-sample sensitivity on a shared test path. The development review informed the study design, and the extension covers a limited period.
- Historical performance cannot establish future profitability. The repository is a research simulator.

## References and Acknowledgements

Section 11.4 of Fudan University's *Quantitative Analysis Software Applications* course provided the starting point. The project contribution is the empirical ETF workflow and its controlled comparisons. Bellman value iteration, circular block resampling, and IQM are established methods.

[References and acknowledgements](docs/references.md) records the academic sources and their roles. The teaching auxiliary model and third-party materials remain in the local archive.
