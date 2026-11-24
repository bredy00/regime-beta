# Tables for experiment ablation_diag

## Model selection (SPEC 8.1)

| sample | model | log L | BIC | BIC weight | certified | best hits | reliable | answer-stable | eligible | BIC choice | analysis | reason |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full | k1_independent | -32107.4 | 64966.7 | 0 | yes | 1 | yes | yes | yes | no |  |  |
| full | k1_shared | -31884.0 | 64512.3 | 0 | yes | 1 | yes | yes | yes | no |  |  |
| full | k2_independent | -31149.8 | 63818.7 | < 0.001 | yes | 8 | yes | yes | yes | no |  |  |
| full | k2_shared | -30943.9 | 63391.7 | < 0.001 | yes | 8 | yes | yes | yes | no |  |  |
| full | k3_independent | -30478.9 | 63259.2 | < 0.001 | yes | 8 | yes | yes | yes | no |  |  |
| full | k3_shared | -30342.2 | 62963.0 | 0 | yes | 5 | yes | no | no | no |  | answer-unstable: spread 0.158 |
| full | k4_independent | -30008.3 | 63115.6 | 0 | yes | 1 | no | yes | no | no |  | unreliable: best_hits 1 |
| full | k4_shared | -29883.6 | 62835.8 | 1.0 | yes | 3 | yes | yes | yes | yes | selected |  |
| train | k1_independent | -24404.2 | 49537.2 | < 0.001 | yes | 1 | yes | yes | yes | no |  |  |
| train | k1_shared | -24198.0 | 49117.3 | < 0.001 | yes | 1 | yes | yes | yes | no |  |  |
| train | k2_independent | -23630.2 | 48732.5 | < 0.001 | yes | 8 | yes | yes | yes | no |  |  |
| train | k2_shared | -23520.1 | 48497.7 | 0 | yes | 6 | yes | no | no | no |  | answer-unstable: spread 0.298 |
| train | k3_independent | -23167.0 | 48564.4 | 0 | yes | 8 | yes | no | no | no |  | answer-unstable: spread 0.489 |
| train | k3_shared | -23080.9 | 48370.1 | 1.0 | yes | 4 | yes | yes | yes | yes | selected |  |
| train | k4_independent | -22736.4 | 48476.0 | < 0.001 | yes | 3 | yes | yes | yes | no |  |  |
| train | k4_shared | -22642.8 | 48259.3 | 0 | yes | 1 | no | yes | no | no |  | unreliable: best_hits 1 |

- full: `k4_shared` over `k3_independent` by 423.4 BIC points: very strong (Kass and Raftery 1995).
- train: `k3_shared` over `k4_independent` by 105.9 BIC points: very strong (Kass and Raftery 1995). The BIC minimum over all certified fits, `k4_shared`, is not eligible.

## Out-of-sample scores by candidate (SPEC 8.1, 8.11; no decisions)

Nats per test day: the candidates' train fits, frozen, scored on the test days as `hmm_frozen` is (SPEC 8.3).

| model | test days | mean conditional score | mean joint score |
|---|---|---|---|
| k1_independent | 416 | -13.780 | -18.955 |
| k1_shared | 416 | -13.736 | -18.925 |
| k2_independent | 416 | -13.635 | -18.805 |
| k2_shared | 416 | -13.592 | -18.860 |
| k3_independent | 416 | -13.736 | -18.862 |
| k3_shared | 416 | -13.654 | -18.867 |
| k4_independent | 416 | -13.653 | -18.770 |
| k4_shared | 416 | -13.583 | -18.705 |

## RQ1: k4_shared (SPEC 8.8, 8.11)

| family | ticker | statistic | estimate (se_rob) | se_obs | se_boot | p_dec | adjusted p | rejected | fragile | class | exclusion bound |
|---|---|---|---|---|---|---|---|---|---|---|---|
| primary | XLU | delta_capm | 0.38 (0.12) | 0.066 | 0.068 | 0.0020 | 0.0022 | yes | no | meaningful difference | 0.58 |
| primary | XLP | delta_capm | 0.391 (0.096) | 0.048 | 0.054 | < 0.001 | 0.0022 | yes | no | meaningful difference | 0.55 |
| primary | XLV | delta_capm | 0.280 (0.075) | 0.048 | 0.052 | < 0.001 | 0.0022 | yes | no | meaningful difference | 0.40 |
| level | XLU | beta_capm_top | 0.732 (0.095) | 0.037 | 0.037 | 0.0033 | 0.0033 | yes | no |  | - |
| level | XLP | beta_capm_top | 0.600 (0.056) | 0.023 | 0.024 | < 0.001 | 0.0022 | yes | no |  | - |
| level | XLV | beta_capm_top | 0.731 (0.045) | 0.023 | 0.025 | < 0.001 | 0.0022 | yes | no |  | - |
| dispersion |  | log_dispersion | -0.83 (0.17) | 0.076 | 0.081 | < 0.001 | < 0.001 | yes | no |  | - |
| secondary | XLB | delta_capm | 0.222 (0.044) | 0.049 | 0.053 | 0.0029 | 0.0053 | yes | no | meaningful difference | 0.31 |
| secondary | XLC | delta_capm | 0.102 (0.077) | 0.045 | 0.048 | 0.19 | 0.20 | no | no | inconclusive | 0.23 |
| secondary | XLE | delta_capm | 0.98 (0.21) | 0.093 | 0.099 | < 0.001 | 0.0024 | yes | no | meaningful difference | 1.3 |
| secondary | XLF | delta_capm | 0.335 (0.087) | 0.045 | 0.048 | < 0.001 | 0.0024 | yes | no | meaningful difference | 0.48 |
| secondary | XLI | delta_capm | 0.106 (0.054) | 0.040 | 0.044 | 0.054 | 0.062 | yes | no | meaningful difference | 0.20 |
| secondary | XLK | delta_capm | -0.285 (0.080) | 0.043 | 0.047 | 0.0014 | 0.0035 | yes | no | meaningful difference | 0.42 |
| secondary | XLP | delta_capm | 0.391 (0.096) | 0.048 | 0.054 | < 0.001 | 0.0024 | yes | no | meaningful difference | 0.55 |
| secondary | XLRE | delta_capm | 0.37 (0.11) | 0.061 | 0.063 | 0.0020 | 0.0041 | yes | no | meaningful difference | 0.56 |
| secondary | XLU | delta_capm | 0.38 (0.12) | 0.066 | 0.068 | 0.0020 | 0.0041 | yes | no | meaningful difference | 0.58 |
| secondary | XLV | delta_capm | 0.280 (0.075) | 0.048 | 0.052 | < 0.001 | 0.0024 | yes | no | meaningful difference | 0.40 |
| secondary | XLY | delta_capm | -0.117 (0.055) | 0.043 | 0.046 | 0.037 | 0.047 | yes | no | meaningful difference | 0.21 |
| secondary | XLB | delta_ff_mkt | 0.098 (0.045) | 0.049 | 0.054 | 0.053 | 0.062 | yes | no | meaningful difference | 0.18 |
| secondary | XLC | delta_ff_mkt | -0.013 (0.071) | 0.052 | 0.056 | 0.86 | 0.86 | no | no | inconclusive | 0.13 |
| secondary | XLE | delta_ff_mkt | 0.83 (0.13) | 0.091 | 0.097 | < 0.001 | 0.0024 | yes | no | meaningful difference | 1.0 |
| secondary | XLF | delta_ff_mkt | 0.153 (0.043) | 0.038 | 0.043 | 0.0065 | 0.010 | yes | no | meaningful difference | 0.23 |
| secondary | XLI | delta_ff_mkt | 0.076 (0.058) | 0.040 | 0.044 | 0.20 | 0.20 | no | no | inconclusive | 0.17 |
| secondary | XLK | delta_ff_mkt | -0.146 (0.054) | 0.039 | 0.043 | 0.0088 | 0.013 | yes | no | meaningful difference | 0.24 |
| secondary | XLP | delta_ff_mkt | 0.25 (0.10) | 0.048 | 0.052 | 0.015 | 0.021 | yes | no | meaningful difference | 0.42 |
| secondary | XLRE | delta_ff_mkt | 0.281 (0.095) | 0.063 | 0.066 | 0.0044 | 0.0074 | yes | no | meaningful difference | 0.44 |
| secondary | XLU | delta_ff_mkt | 0.43 (0.12) | 0.073 | 0.075 | < 0.001 | 0.0024 | yes | no | meaningful difference | 0.63 |
| secondary | XLV | delta_ff_mkt | 0.254 (0.074) | 0.051 | 0.055 | 0.0010 | 0.0028 | yes | no | meaningful difference | 0.38 |
| secondary | XLY | delta_ff_mkt | -0.282 (0.054) | 0.049 | 0.053 | < 0.001 | 0.0024 | yes | no | meaningful difference | 0.37 |

## Sensitivity to K (SPEC 8.8; no decisions)

| model | eligible | BIC choice | analysis | family | ticker | statistic | estimate (se_rob) |
|---|---|---|---|---|---|---|---|
| k2_shared | yes | no | no | primary | XLU | delta_capm | 0.13 (0.10) |
| k2_shared | yes | no | no | primary | XLP | delta_capm | 0.286 (0.067) |
| k2_shared | yes | no | no | primary | XLV | delta_capm | 0.243 (0.061) |
| k2_shared | yes | no | no | level | XLU | beta_capm_top | 0.468 (0.074) |
| k2_shared | yes | no | no | level | XLP | beta_capm_top | 0.508 (0.035) |
| k2_shared | yes | no | no | level | XLV | beta_capm_top | 0.697 (0.030) |
| k2_shared | yes | no | no | dispersion |  | log_dispersion | -0.47 (0.13) |
| k2_shared | yes | no | no | secondary | XLB | delta_capm | 0.185 (0.036) |
| k2_shared | yes | no | no | secondary | XLC | delta_capm | 0.139 (0.050) |
| k2_shared | yes | no | no | secondary | XLE | delta_capm | 0.70 (0.14) |
| k2_shared | yes | no | no | secondary | XLF | delta_capm | 0.231 (0.059) |
| k2_shared | yes | no | no | secondary | XLI | delta_capm | 0.069 (0.038) |
| k2_shared | yes | no | no | secondary | XLK | delta_capm | -0.186 (0.061) |
| k2_shared | yes | no | no | secondary | XLP | delta_capm | 0.286 (0.067) |
| k2_shared | yes | no | no | secondary | XLRE | delta_capm | 0.160 (0.094) |
| k2_shared | yes | no | no | secondary | XLU | delta_capm | 0.13 (0.10) |
| k2_shared | yes | no | no | secondary | XLV | delta_capm | 0.243 (0.061) |
| k2_shared | yes | no | no | secondary | XLY | delta_capm | -0.128 (0.040) |
| k2_shared | yes | no | no | secondary | XLB | delta_ff_mkt | 0.157 (0.039) |
| k2_shared | yes | no | no | secondary | XLC | delta_ff_mkt | 0.052 (0.048) |
| k2_shared | yes | no | no | secondary | XLE | delta_ff_mkt | 0.661 (0.097) |
| k2_shared | yes | no | no | secondary | XLF | delta_ff_mkt | 0.155 (0.030) |
| k2_shared | yes | no | no | secondary | XLI | delta_ff_mkt | 0.095 (0.039) |
| k2_shared | yes | no | no | secondary | XLK | delta_ff_mkt | -0.102 (0.048) |
| k2_shared | yes | no | no | secondary | XLP | delta_ff_mkt | 0.226 (0.062) |
| k2_shared | yes | no | no | secondary | XLRE | delta_ff_mkt | 0.114 (0.085) |
| k2_shared | yes | no | no | secondary | XLU | delta_ff_mkt | 0.15 (0.10) |
| k2_shared | yes | no | no | secondary | XLV | delta_ff_mkt | 0.250 (0.066) |
| k2_shared | yes | no | no | secondary | XLY | delta_ff_mkt | -0.224 (0.036) |
| k3_shared | no | no | no | primary | XLU | delta_capm | 0.13 (0.15) |
| k3_shared | no | no | no | primary | XLP | delta_capm | 0.329 (0.094) |
| k3_shared | no | no | no | primary | XLV | delta_capm | 0.297 (0.076) |
| k3_shared | no | no | no | level | XLU | beta_capm_top | 0.48 (0.13) |
| k3_shared | no | no | no | level | XLP | beta_capm_top | 0.539 (0.049) |
| k3_shared | no | no | no | level | XLV | beta_capm_top | 0.748 (0.038) |
| k3_shared | no | no | no | dispersion |  | log_dispersion | -0.52 (0.20) |
| k3_shared | no | no | no | secondary | XLB | delta_capm | 0.193 (0.042) |
| k3_shared | no | no | no | secondary | XLC | delta_capm | 0.148 (0.072) |
| k3_shared | no | no | no | secondary | XLE | delta_capm | 0.85 (0.18) |
| k3_shared | no | no | no | secondary | XLF | delta_capm | 0.278 (0.074) |
| k3_shared | no | no | no | secondary | XLI | delta_capm | 0.099 (0.044) |
| k3_shared | no | no | no | secondary | XLK | delta_capm | -0.184 (0.084) |
| k3_shared | no | no | no | secondary | XLP | delta_capm | 0.329 (0.094) |
| k3_shared | no | no | no | secondary | XLRE | delta_capm | 0.10 (0.14) |
| k3_shared | no | no | no | secondary | XLU | delta_capm | 0.13 (0.15) |
| k3_shared | no | no | no | secondary | XLV | delta_capm | 0.297 (0.076) |
| k3_shared | no | no | no | secondary | XLY | delta_capm | -0.117 (0.051) |
| k3_shared | no | no | no | secondary | XLB | delta_ff_mkt | 0.091 (0.052) |
| k3_shared | no | no | no | secondary | XLC | delta_ff_mkt | -0.002 (0.068) |
| k3_shared | no | no | no | secondary | XLE | delta_ff_mkt | 0.78 (0.13) |
| k3_shared | no | no | no | secondary | XLF | delta_ff_mkt | 0.189 (0.037) |
| k3_shared | no | no | no | secondary | XLI | delta_ff_mkt | 0.101 (0.055) |
| k3_shared | no | no | no | secondary | XLK | delta_ff_mkt | -0.102 (0.049) |
| k3_shared | no | no | no | secondary | XLP | delta_ff_mkt | 0.208 (0.081) |
| k3_shared | no | no | no | secondary | XLRE | delta_ff_mkt | 0.04 (0.14) |
| k3_shared | no | no | no | secondary | XLU | delta_ff_mkt | 0.19 (0.15) |
| k3_shared | no | no | no | secondary | XLV | delta_ff_mkt | 0.260 (0.061) |
| k3_shared | no | no | no | secondary | XLY | delta_ff_mkt | -0.295 (0.052) |
| k4_shared | yes | yes | yes | primary | XLU | delta_capm | 0.38 (0.12) |
| k4_shared | yes | yes | yes | primary | XLP | delta_capm | 0.391 (0.096) |
| k4_shared | yes | yes | yes | primary | XLV | delta_capm | 0.280 (0.075) |
| k4_shared | yes | yes | yes | level | XLU | beta_capm_top | 0.732 (0.095) |
| k4_shared | yes | yes | yes | level | XLP | beta_capm_top | 0.600 (0.056) |
| k4_shared | yes | yes | yes | level | XLV | beta_capm_top | 0.731 (0.045) |
| k4_shared | yes | yes | yes | dispersion |  | log_dispersion | -0.83 (0.17) |
| k4_shared | yes | yes | yes | secondary | XLB | delta_capm | 0.222 (0.044) |
| k4_shared | yes | yes | yes | secondary | XLC | delta_capm | 0.102 (0.077) |
| k4_shared | yes | yes | yes | secondary | XLE | delta_capm | 0.98 (0.21) |
| k4_shared | yes | yes | yes | secondary | XLF | delta_capm | 0.335 (0.087) |
| k4_shared | yes | yes | yes | secondary | XLI | delta_capm | 0.106 (0.054) |
| k4_shared | yes | yes | yes | secondary | XLK | delta_capm | -0.285 (0.080) |
| k4_shared | yes | yes | yes | secondary | XLP | delta_capm | 0.391 (0.096) |
| k4_shared | yes | yes | yes | secondary | XLRE | delta_capm | 0.37 (0.11) |
| k4_shared | yes | yes | yes | secondary | XLU | delta_capm | 0.38 (0.12) |
| k4_shared | yes | yes | yes | secondary | XLV | delta_capm | 0.280 (0.075) |
| k4_shared | yes | yes | yes | secondary | XLY | delta_capm | -0.117 (0.055) |
| k4_shared | yes | yes | yes | secondary | XLB | delta_ff_mkt | 0.098 (0.045) |
| k4_shared | yes | yes | yes | secondary | XLC | delta_ff_mkt | -0.013 (0.071) |
| k4_shared | yes | yes | yes | secondary | XLE | delta_ff_mkt | 0.83 (0.13) |
| k4_shared | yes | yes | yes | secondary | XLF | delta_ff_mkt | 0.153 (0.043) |
| k4_shared | yes | yes | yes | secondary | XLI | delta_ff_mkt | 0.076 (0.058) |
| k4_shared | yes | yes | yes | secondary | XLK | delta_ff_mkt | -0.146 (0.054) |
| k4_shared | yes | yes | yes | secondary | XLP | delta_ff_mkt | 0.25 (0.10) |
| k4_shared | yes | yes | yes | secondary | XLRE | delta_ff_mkt | 0.281 (0.095) |
| k4_shared | yes | yes | yes | secondary | XLU | delta_ff_mkt | 0.43 (0.12) |
| k4_shared | yes | yes | yes | secondary | XLV | delta_ff_mkt | 0.254 (0.074) |
| k4_shared | yes | yes | yes | secondary | XLY | delta_ff_mkt | -0.282 (0.054) |

## RQ3: forecast comparisons (SPEC 8.5, 8.11)

| family | A | B | n | mean difference | p EWC | p SB | p decision | Holm p | top-5 share | p without episodes |
|---|---|---|---|---|---|---|---|---|---|---|
| primary | hmm_rolling | ols126_t | 416 | -1.708 | < 0.001 | < 0.001 | < 0.001 | < 0.001 | 0.08 | < 0.001 |
| primary | hmm_rolling | static_rolling | 416 | 0.524 | < 0.001 | < 0.001 | < 0.001 | < 0.001 | 0.12 | < 0.001 |
| secondary | hmm_frozen | hmm_rolling | 416 | -0.698 | 0.0021 | < 0.001 | 0.0021 | - | 0.13 | 0.0015 |
| secondary | hmm_frozen | static_rolling | 416 | -0.174 | 0.27 | 0.20 | 0.27 | - | -0.07 | 0.067 |
| secondary | hmm_frozen | ols126_gauss | 416 | -2.323 | < 0.001 | < 0.001 | < 0.001 | - | 0.01 | < 0.001 |
| secondary | hmm_frozen | ols126_t | 416 | -2.406 | < 0.001 | < 0.001 | < 0.001 | - | 0.07 | < 0.001 |
| secondary | hmm_rolling | ols126_gauss | 416 | -1.625 | < 0.001 | < 0.001 | < 0.001 | - | -0.00 | < 0.001 |
| secondary | static_rolling | ols126_gauss | 416 | -2.149 | < 0.001 | < 0.001 | < 0.001 | - | 0.00 | < 0.001 |
| secondary | static_rolling | ols126_t | 416 | -2.233 | < 0.001 | < 0.001 | < 0.001 | - | 0.06 | < 0.001 |
| secondary | ols126_gauss | ols126_t | 416 | -0.083 | 0.30 | 0.26 | 0.30 | - | 1.46 | 0.34 |

## Calibration (SPEC 8.6; no decisions)

| forecaster | ticker | n | coverage | p Kupiec | p Ljung-Box |
|---|---|---|---|---|---|
| hmm_frozen | XLB | 416 | 0.950 | < 0.001 | 0.85 |
| hmm_frozen | XLC | 416 | 0.959 | 0.0076 | < 0.001 |
| hmm_frozen | XLE | 416 | 0.918 | < 0.001 | 0.11 |
| hmm_frozen | XLF | 416 | 0.880 | < 0.001 | < 0.001 |
| hmm_frozen | XLI | 416 | 0.925 | < 0.001 | < 0.001 |
| hmm_frozen | XLK | 416 | 0.861 | < 0.001 | < 0.001 |
| hmm_frozen | XLP | 416 | 0.882 | < 0.001 | 0.030 |
| hmm_frozen | XLRE | 416 | 0.981 | 0.91 | 0.13 |
| hmm_frozen | XLU | 416 | 0.959 | 0.0076 | 0.68 |
| hmm_frozen | XLV | 416 | 0.853 | < 0.001 | 0.11 |
| hmm_frozen | XLY | 416 | 0.947 | < 0.001 | 0.62 |
| hmm_rolling | XLB | 416 | 0.935 | < 0.001 | 0.56 |
| hmm_rolling | XLC | 416 | 0.964 | 0.035 | 0.026 |
| hmm_rolling | XLE | 416 | 0.942 | < 0.001 | 0.52 |
| hmm_rolling | XLF | 416 | 0.904 | < 0.001 | < 0.001 |
| hmm_rolling | XLI | 416 | 0.928 | < 0.001 | < 0.001 |
| hmm_rolling | XLK | 416 | 0.892 | < 0.001 | < 0.001 |
| hmm_rolling | XLP | 416 | 0.904 | < 0.001 | 0.049 |
| hmm_rolling | XLRE | 416 | 0.976 | 0.57 | 0.0053 |
| hmm_rolling | XLU | 416 | 0.964 | 0.035 | 0.65 |
| hmm_rolling | XLV | 416 | 0.909 | < 0.001 | 0.074 |
| hmm_rolling | XLY | 416 | 0.966 | 0.070 | 0.55 |
| static_rolling | XLB | 416 | 0.959 | 0.0076 | 0.67 |
| static_rolling | XLC | 416 | 0.969 | 0.13 | 0.0012 |
| static_rolling | XLE | 416 | 0.957 | 0.0033 | 0.044 |
| static_rolling | XLF | 416 | 0.897 | < 0.001 | < 0.001 |
| static_rolling | XLI | 416 | 0.933 | < 0.001 | < 0.001 |
| static_rolling | XLK | 416 | 0.875 | < 0.001 | < 0.001 |
| static_rolling | XLP | 416 | 0.909 | < 0.001 | 0.051 |
| static_rolling | XLRE | 416 | 0.986 | 0.39 | 0.11 |
| static_rolling | XLU | 416 | 0.971 | 0.23 | 0.58 |
| static_rolling | XLV | 416 | 0.906 | < 0.001 | 0.094 |
| static_rolling | XLY | 416 | 0.950 | < 0.001 | 0.60 |
| ols126_gauss | XLB | 416 | 0.964 | 0.035 | 0.047 |
| ols126_gauss | XLC | 416 | 0.974 | 0.37 | 0.051 |
| ols126_gauss | XLE | 416 | 0.957 | 0.0033 | 0.27 |
| ols126_gauss | XLF | 416 | 0.938 | < 0.001 | 0.22 |
| ols126_gauss | XLI | 416 | 0.957 | 0.0033 | 0.021 |
| ols126_gauss | XLK | 416 | 0.952 | < 0.001 | 0.38 |
| ols126_gauss | XLP | 416 | 0.976 | 0.57 | 0.055 |
| ols126_gauss | XLRE | 416 | 0.974 | 0.37 | 0.019 |
| ols126_gauss | XLU | 416 | 0.966 | 0.070 | 0.98 |
| ols126_gauss | XLV | 416 | 0.971 | 0.23 | 0.054 |
| ols126_gauss | XLY | 416 | 0.962 | 0.017 | 0.77 |
| ols126_t | XLB | 416 | 0.971 | 0.23 | 0.18 |
| ols126_t | XLC | 416 | 0.976 | 0.57 | 0.083 |
| ols126_t | XLE | 416 | 0.974 | 0.37 | 0.48 |
| ols126_t | XLF | 416 | 0.964 | 0.035 | 0.13 |
| ols126_t | XLI | 416 | 0.971 | 0.23 | 0.0026 |
| ols126_t | XLK | 416 | 0.978 | 0.81 | 0.51 |
| ols126_t | XLP | 416 | 0.986 | 0.39 | < 0.001 |
| ols126_t | XLRE | 416 | 0.988 | 0.21 | 0.0067 |
| ols126_t | XLU | 416 | 0.981 | 0.91 | 0.96 |
| ols126_t | XLV | 416 | 0.971 | 0.23 | 0.0069 |
| ols126_t | XLY | 416 | 0.976 | 0.57 | 0.34 |

## Composition breaks (SPEC 8.9, A2; no decisions)

Descriptive (amendment A2). Read each event's p-value against the share of ordinary (placebo) days on which the same test rejects at 5% for that sector; the percentile places the event's statistic among those days and is never a p-value.

| event | ticker | days before / after | shift in market loading | Wald F | p | BH p | placebo days rejecting at 5% | event percentile among placebo days |
|---|---|---|---|---|---|---|---|---|
| Select Sector capping rule | XLB | 1503 / 486 | -0.113 | 5.63 | < 0.001 | < 0.001 | 8% of 984 | 1.000 |
| Select Sector capping rule | XLC | 1503 / 486 | -0.087 | 6.49 | < 0.001 | < 0.001 | 62% of 984 | 0.995 |
| Select Sector capping rule | XLE | 1503 / 486 | -0.531 | 12.92 | < 0.001 | < 0.001 | 99% of 984 | 0.913 |
| GICS 2023 reclassification | XLF | 1123 / 866 | -0.198 | 11.67 | < 0.001 | < 0.001 | 27% of 984 | 1.000 |
| Select Sector capping rule | XLF | 1503 / 486 | 0.109 | 3.91 | < 0.001 | < 0.001 | 27% of 984 | 0.838 |
| GICS 2023 reclassification | XLI | 1123 / 866 | -0.067 | 3.34 | 0.0028 | 0.0035 | 64% of 984 | 0.888 |
| Select Sector capping rule | XLI | 1503 / 486 | 0.018 | 0.84 | 0.54 | 0.54 | 64% of 984 | 0.143 |
| GICS 2023 reclassification | XLK | 1123 / 866 | 0.060 | 5.29 | < 0.001 | < 0.001 | 73% of 984 | 0.706 |
| Select Sector capping rule | XLK | 1503 / 486 | -0.002 | 8.75 | < 0.001 | < 0.001 | 73% of 984 | 0.895 |
| GICS 2023 reclassification | XLP | 1123 / 866 | -0.065 | 2.67 | 0.014 | 0.014 | 90% of 984 | 0.191 |
| Select Sector capping rule | XLP | 1503 / 486 | -0.300 | 5.40 | < 0.001 | < 0.001 | 90% of 984 | 0.714 |
| Select Sector capping rule | XLRE | 1503 / 486 | -0.261 | 11.13 | < 0.001 | < 0.001 | 84% of 984 | 0.774 |
| Select Sector capping rule | XLU | 1503 / 486 | -0.225 | 3.39 | 0.0025 | 0.0027 | 89% of 984 | 0.246 |
| Select Sector capping rule | XLV | 1503 / 486 | -0.316 | 11.26 | < 0.001 | < 0.001 | 95% of 984 | 0.937 |
| GICS 2023 reclassification | XLY | 1123 / 866 | 0.206 | 5.68 | < 0.001 | < 0.001 | 96% of 984 | 0.763 |
| Select Sector capping rule | XLY | 1503 / 486 | 0.014 | 5.02 | < 0.001 | < 0.001 | 96% of 984 | 0.690 |

## Coherence check (SPEC 8.10)

| ticker | implied static CAPM beta | K = 1 CAPM beta | difference |
|---|---|---|---|
| XLB | 0.893 | 0.891 | 0.002 |
| XLC | 0.977 | 0.990 | -0.012 |
| XLE | 0.801 | 0.812 | -0.011 |
| XLF | 0.912 | 0.914 | -0.002 |
| XLI | 0.903 | 0.904 | -0.001 |
| XLK | 1.258 | 1.268 | -0.010 |
| XLP | 0.448 | 0.441 | 0.007 |
| XLRE | 0.743 | 0.680 | 0.063 |
| XLU | 0.507 | 0.437 | 0.071 |
| XLV | 0.623 | 0.638 | -0.015 |
| XLY | 1.137 | 1.133 | 0.003 |

