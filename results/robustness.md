## Robustness and ablations (SPEC 8.11, 9.7; side by side, no decisions)

| experiment | BIC choice | analysis model | bootstrap replicates excluded | Delta_CAPM XLU | Delta_CAPM XLP | Delta_CAPM XLV | RQ3 hmm_rolling vs ols126_t | RQ3 hmm_rolling vs static_rolling |
|---|---|---|---|---|---|---|---|---|
| default | k3_shared | k3_shared | 21% | 0.18 (0.12), inconclusive | 0.277 (0.077), meaningful difference | 0.195 (0.069), meaningful difference | -0.72 (p < 0.001) | 0.78 (p < 0.001) |
| ablation_beta_only | k3_independent | k3_independent | 22% | 0.25 (0.11), meaningful difference | 0.322 (0.052), meaningful difference | 0.221 (0.058), meaningful difference | -0.73 (p < 0.001) | 0.77 (p < 0.001) |
| ablation_diag | k4_shared | k4_shared | 31% | 0.38 (0.12), meaningful difference | 0.391 (0.096), meaningful difference | 0.280 (0.075), meaningful difference | -1.71 (p < 0.001) | 0.52 (p < 0.001) |
| ablation_gaussian | k2_independent | k2_independent | 0% | 0.33 (0.17), inconclusive | 0.14 (0.11), inconclusive | 0.051 (0.082), inconclusive | -1.78 (p < 0.001) | 0.87 (p < 0.001) |
| robust_shrinkage | k3_shared | k3_shared | 21% | 0.18 (0.12), inconclusive | 0.275 (0.076), meaningful difference | 0.195 (0.068), meaningful difference | -0.72 (p < 0.001) | 0.78 (p < 0.001) |
| robust_start_2019 | k3_shared | k3_shared | 23% | 0.18 (0.13), inconclusive | 0.281 (0.085), meaningful difference | 0.199 (0.075), meaningful difference | -0.58 (p < 0.001) | 0.77 (p < 0.001) |
| robust_three_factors | k3_shared | k3_shared | 71% | 0.244 (0.094), meaningful difference | 0.311 (0.069), meaningful difference | 0.212 (0.061), meaningful difference | -0.59 (p < 0.001) | 0.37 (p < 0.001) |
| robust_pre_2023 | k2_shared | k2_shared | 15% | 0.12 (0.13), inconclusive | -0.012 (0.060), inconclusive | -0.089 (0.058), inconclusive | -0.64 (p 0.0015) | -0.14 (p 0.25) |

