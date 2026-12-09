# Mathematical Methodology

The ETF engine estimates a finite MDP from historical market scenarios. This document follows the order of [`allocation.py`](../allocation.py), from observations to an executable allocation rule.

## 1. Market Features and Information Timing

Let $p_{k,d}$ be the adjusted close of ETF $k$ on the aligned daily observation indexed by $d$. Use $S$ for SPY and $B$ for IEF. The code groups daily rows into Friday-ending calendar weeks, takes the last observed session in each, and discards a final bin whose Friday label lies beyond the input. A holiday week can therefore use a close earlier than Friday. The date index must already reflect common eligible sessions.

For weekly execution $t$, write $d_t$ for its closing observation and $u_t=d_t-1$ for the preceding daily observation. Features use the 63-trading-day return measured at $u_t$.

$$
x_{k,t}=\frac{p_{k,u_t}}{p_{k,u_t-63}}-1,\qquad
m_t=2\mathbf{1}\{x_{S,t}\geq 0\}+\mathbf{1}\{x_{B,t}\geq 0\}.
$$

| Regime | SPY signal | IEF signal |
| --- | --- | --- |
| 0 | Negative | Negative |
| 1 | Negative | Nonnegative |
| 2 | Nonnegative | Negative |
| 3 | Nonnegative | Nonnegative |

The **signal close** is $u_t$. The **simulated fill** is at the execution close $d_t$. The **holding-period end** is the next execution close $d_{t+1}$. Hence the weekly asset factors are $g_{k,t+1}=p_{k,d_{t+1}}/p_{k,d_t}$. The next regime $m_{t+1}$ is constructed from the daily observation before $d_{t+1}$. It enters training as the recorded successor, after the holding period has completed.

The simulated portfolio observes pre-trade holdings marked at $d_t$ and fills at that same close. The regime signal is lagged. The holdings convention is an idealized assumption about the availability of close marks and fills. See [`make_weekly_market`](../allocation.py#L48-L77) and [`replay`](../allocation.py#L167-L195).

## 2. State and Action Spaces

The simulated portfolio is fully invested and long-only. Its pre-trade SPY weight is $w$, and the IEF weight is $1-w$. During estimation, the state space is

$$
\mathcal S=\{0,1,2,3\}\times\mathcal W,\qquad
\mathcal W=\{0,0.05,\ldots,1\}.
$$

Four regimes multiplied by 21 grid points give **84 states**. At execution time the portfolio weight can lie between grid points.

The original and limited action slots produce ordered target weights.

$$
\mathcal A_O(w)=(w,0,0.25,0.50,0.75,1),
$$

$$
\mathcal A_L(w)=\big(\operatorname{clip}(w+d,0,1)\big)_{d\in(0,-0.10,-0.05,0.05,0.10)}.
$$

The tuples preserve slot order and put hold first. Write $a_j(w)$ for the absolute target implemented by slot $j$. In the limited rule, the adjustment is relative to the pre-trade weight, and the realized one-way weight change is bounded by 0.10. The hold slot can coincide with a grid target in the original rule. Clipping can also make different limited slots coincide near a boundary. The flattened models therefore have **504** and **420** state–action slots, respectively. See [`ActionSet.targets`](../allocation.py#L23-L39).

## 3. Portfolio Wealth, Transaction Costs, and Rewards

Write $W_t$ for pre-trade wealth and $a_t$ for the target SPY weight. The fee per unit of one-way turnover is $c=\mathrm{bps}/10{,}000$. With a fully invested two-asset allocation, the half sum of absolute changes in both weights reduces to the absolute stock-weight change.

$$
\tau_t=\frac{|a_t-w_t|+|(1-a_t)-(1-w_t)|}{2}=|a_t-w_t|.
$$

The gross portfolio factor determines fee-adjusted wealth and the log reward.

$$
g_{p,t+1}=a_tg_{S,t+1}+(1-a_t)g_{B,t+1},
$$

$$
W_{t+1}=W_t(1-c\tau_t)g_{p,t+1},
\qquad
r_{t+1}=\log\frac{W_{t+1}}{W_t}
       =\log(g_{p,t+1})+\log(1-c\tau_t).
$$

The fee debits wealth pro rata. Asset weights then drift with the two ETF factors.

$$
w_{t+1}
 =\frac{W_t(1-c\tau_t)a_tg_{S,t+1}}{W_{t+1}}
 =\frac{a_tg_{S,t+1}}{g_{p,t+1}}.
$$

The same holdings are marked at each daily close in the replay. The fee appears in the first daily return after the rebalance and is not charged again within that week. The optimization criterion is expected discounted cumulative net log return. Sharpe ratio, volatility, and drawdown are realized evaluation metrics. See [`empirical_model`](../allocation.py#L98-L138), [`replay`](../allocation.py#L167-L195), and [`metrics`](../allocation.py#L198-L219).

## 4. Empirical MDP Estimation

### Market scenarios and counterfactual holdings

Each sampled weekly row provides a market scenario $D_i=(m_i,m'_i,g_{S,i},g_{B,i})$. The observed inputs are market prices. Investor action slots are supplied by the model. For each current grid weight $w$ and candidate slot $j$, the research model applies $a_j(w)$ to the same scenario, yielding a reward $r_{i,c}(w,j)$ and a drifted weight $w'_i(w,j)$ through the wealth equations above.

The price-taker assumption treats the scenario's asset factors and next regime as exogenous to the simulated portfolio. The same market observation can be evaluated under several slots. Those evaluations share one market realization. Approximating the conditional market dynamics by the four regimes is a separate modeling assumption. Market exogeneity does not imply that four regimes capture all predictive information.

### Transition interpolation and smoothing

Let $w_L,w_U$ be the adjacent grid weights bracketing $w'_i$, and let $\xi_i=(w'_i-w_L)/(w_U-w_L)$ if the bracket has positive width. At the top of the grid the two indices can coincide and $\xi_i=0$. Define the simulated next-state mass $K_i(s'\mid w,j)$ by assigning $1-\xi_i$ to $(m'_i,w_L)$ and $\xi_i$ to $(m'_i,w_U)$. Other states receive zero mass. At a grid point, the full observation weight lands in that grid state.

```mermaid
flowchart LR
    A["Current regime and one of 21 weights"] --> B["Apply candidate action slot"]
    B --> C["Reuse one observed market scenario"]
    C --> D["Next regime and drifted weight"]
    D --> E["Mass 1 minus mix at lower grid weight"]
    D --> F["Mass mix at upper grid weight"]
```

For regime $m$, let $I_m=\{i:m_i=m\}$, $n_m=|I_m|$, and $N$ be the size of the resampled training set. At each $(w,j)$, the pooled reward and transition prior use all $N$ rows.

$$
\bar r_{\mathrm{pool},c}(w,j)=\frac{1}{N}\sum_{i=1}^{N}r_{i,c}(w,j),
\qquad
P_{\mathrm{pool}}(s'\mid w,j)=\frac{1}{N}\sum_{i=1}^{N}K_i(s'\mid w,j).
$$

The implementation uses a prior weight $h=4$, in units of weekly observations.

$$
\tilde r_c((m,w),j)=
\frac{\sum_{i\in I_m}r_{i,c}(w,j)+h\bar r_{\mathrm{pool},c}(w,j)}{n_m+h},
$$

$$
\tilde P(s'\mid(m,w),j)=
\frac{\sum_{i\in I_m}K_i(s'\mid w,j)+hP_{\mathrm{pool}}(s'\mid w,j)}{n_m+h}.
$$

For $n_m>0$ these are convex combinations of the conditional empirical estimates and their pooled counterparts. An empty regime uses the pooled estimates. The pseudo-observations control shrinkage without adding independent weekly data. Every $K_i$ has unit mass, so the smoothed transition rows also sum to one. See [`empirical_model`](../allocation.py#L98-L138).

## 5. Bellman Value Iteration

The myopic action score is the immediate expected reward, $Q_{\mathrm{myopic}}(s,j)=\tilde r(s,j)$. For discounted planning with $\gamma=0.95$, the code initializes with the one-period value and then iterates on the fixed model.

$$
V^{(0)}(s)=\max_j\tilde r(s,j),
$$

$$
Q^{(k+1)}=\tilde r+\gamma\tilde P V^{(k)},
\qquad
V^{(k+1)}(s)=\max_jQ^{(k+1)}(s,j).
$$

Starting from the one-period optimum, each Bellman update adds one decision period to the finite-horizon interpretation. It reuses the same rewards and transitions. Each sweep operates on an estimated model with no new market observations.

For row-stochastic $\tilde P$, the optimality operator $T$ is a $\gamma$-contraction in the sup norm. For any $V,U$, the difference of the two maxima is bounded by the largest difference between corresponding terms. That difference is bounded by $\gamma\|V-U\|_\infty$ because each transition row is a probability distribution.

$$
\|TV-TU\|_\infty \leq \gamma\|V-U\|_\infty.
$$

The empirical operator has a unique discounted fixed point. The code returns the reward table for the myopic policy and the latest $Q$ table for the multi-period policy when the maximum absolute value update drops below `1e-9`. It raises an error if this does not happen within 450 sweeps. A small residual establishes consistency with the fitted operator. Market forecast accuracy and strategy performance require separate evidence. See [`fit_policies`](../allocation.py#L141-L151) and the [validation record](validation.md).

## 6. Vectorized Numerical Implementation

```python
np.einsum("ij,bj->bi", transition, values)
```

Here `i` enumerates flattened current state–action slots, `j` enumerates next states, and `b` indexes the fee settings. Thus the contraction returns $\sum_j \tilde P_{ij} V_{bj}$ simultaneously for each state–action slot and fee.

| Array | Original actions | Limited actions |
| --- | --- | --- |
| Transition matrix, slot × next state | `(504, 84)` | `(420, 84)` |
| State values, fee × state | `(3, 84)` | `(3, 84)` |
| Continuation before reshaping, fee × slot | `(3, 504)` | `(3, 420)` |
| Rewards and Q values, fee × regime × holding × action | `(3, 4, 21, 6)` | `(3, 4, 21, 5)` |

For a fixed action set and training sample, a change in fees changes the reward. It does not change the market scenario or the drifted weight conditional on the same action. The empirical transition matrix is therefore shared across the three fee batches, while value functions and chosen actions can differ. See [`fit_policies`](../allocation.py#L141-L151).

## 7. Continuous-Holding Policy Execution

At the simulated execution close, the current portfolio weight $w$ can be off-grid. With grid neighbors $w_L,w_U$ and mixing proportion $\lambda=(w-w_L)/(w_U-w_L)$, the execution score is computed separately for each action slot.

$$
\hat Q(m,w,j)=(1-\lambda)Q(m,w_L,j)+\lambda Q(m,w_U,j).
$$

At the upper endpoint the lookup directly uses the endpoint value. The policy selects the first slot whose score is within `1e-12` of the maximum. It then applies **that slot at the actual weight**. A hold uses $w$, an original move uses its absolute target, and a limited move adds its signed increment to $w$ and clips it to $[0,1]$.

This interpolation scores actions at a current off-grid holding. The interpolation used to build $\tilde P$ allocates probability mass across neighboring *next* holdings. See [`policy_weight`](../allocation.py#L154-L160).

```mermaid
flowchart TD
    A["Initialize values with one-step reward maxima"] --> B["Compute fee-batched continuation and Q"]
    B --> C["Take the maximum over action slots"]
    C -->|Value change above tolerance| B
    C -->|Value change below tolerance| D["Keep the converged policy scores"]
    D --> E["Interpolate each slot at the actual holding"]
    E --> F["Select the slot and compute the continuous target"]
```

## 8. Economic Mechanisms and Theoretical Boundaries

Proportional costs make a target's payoff depend on starting holdings. Weight drift links the position chosen today to next week's starting point. A relative rebalancing limit also changes which targets can be reached next week. Planning can value moving in advance when the desired trade would take more than one period. The actual gain from planning depends on the quality of the empirical dynamics and the costs incurred.

In an idealized model with zero fees, a common set of attainable target weights at every current holding, and exogenous regime dynamics conditional on the current regime, the one-period opportunity set and rewards are independent of $w$. The one-period value is then independent of $w$, and successive Bellman updates preserve this property. The continuation term is common across current targets, so a myopic maximizer can also maximize the multi-period score. Ties can admit more than one maximizer.

The original action set here includes a hold slot that preserves the current weight, and the limited set explicitly depends on that weight. The idealized equivalence therefore cannot be asserted for this implementation solely by setting fees to zero. The solver's optimality statement concerns the estimated MDP on its grid. Execution at continuous holdings and out-of-sample market performance involve additional approximation and estimation risks.
