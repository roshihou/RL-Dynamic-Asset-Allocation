# References and Acknowledgements

- Charpentier, A., Élie, R., & Remlinger, C. (2023). Reinforcement learning in economics and finance. *Computational Economics, 62*, 425–462. [DOI and article](https://doi.org/10.1007/s10614-021-10119-4)
- Rawat, P. (2026). *A survey of reinforcement learning for economics*. arXiv:2603.08956v6. [Preprint](https://arxiv.org/abs/2603.08956v6) · [Author's web version](https://lalten.org/pages/rawat_rl_economics.html)
- Fujimoto, S., Meger, D., Precup, D., Nachum, O., & Gu, S. S. (2022). Why should I trust you, Bellman? The Bellman error is a poor replacement for value error. *Proceedings of ICML, PMLR 162*, 6918–6943. [Proceedings](https://proceedings.mlr.press/v162/fujimoto22a.html)
- Leland, H. E. (1999). *Optimal portfolio management with transactions costs and capital gains taxes*. UC Berkeley Research Program in Finance, Working Paper RPF-290. [Working paper record](https://escholarship.org/uc/item/0fw6k0hm)
- Agarwal, R., Schwarzer, M., Castro, P. S., Courville, A., & Bellemare, M. G. (2021). Deep reinforcement learning at the edge of the statistical precipice. *Advances in Neural Information Processing Systems, 34*. [Paper](https://arxiv.org/abs/2108.13264)

Charpentier et al. and Rawat provide the economic and reinforcement-learning context. Fujimoto et al. motivates separating solver diagnostics from value or policy accuracy. Leland provides background for a no-trade region. The fixed band used here is a benchmark chosen for this study. Agarwal et al. motivates using interquartile means and checking variation across runs.

The project began with section 11.4 of *Quantitative Analysis Software Applications*, an undergraduate course at Fudan University. Course materials and the classroom auxiliary experiment remain in the original archive. The project extension is the empirical ETF allocation workflow and its rebalancing factorial design, execution model, benchmarks, and signal diagnostic. Value iteration, the empirical MDP framework, block resampling, and aggregation methods are established research tools.
