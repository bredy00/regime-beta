# Tables for experiment ablation_beta_only

## Model selection (SPEC 8.1)

| sample | model | log L | BIC | BIC weight | certified | best hits | reliable | answer-stable | eligible | BIC choice | analysis | reason |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full | k1_independent | -19859.4 | 40729.0 | < 0.001 | yes | 1 | yes | yes | yes | no |  |  |
| full | k2_independent | -18934.9 | 39905.5 | < 0.001 | yes | 8 | yes | yes | yes | no |  |  |
| full | k3_independent | -18321.6 | 39719.3 | 1.0 | yes | 7 | yes | yes | yes | yes | selected |  |
| full | k4_independent | -17925.6 | 39983.0 | 0 | yes | 1 | no | yes | no | no |  | unreliable: best_hits 1 |
| train | k1_independent | -14656.7 | 30292.3 | < 0.001 | yes | 1 | yes | yes | yes | no |  |  |
| train | k2_independent | -13999.7 | 29972.1 | 1.0 | yes | 8 | yes | yes | yes | yes |  |  |
| train | k3_independent | -13541.0 | 30063.0 | < 0.001 | yes | 3 | yes | yes | yes | no | raised |  |
| train | k4_independent | -13177.0 | 30358.3 | 0 | yes | 1 | no | yes | no | no |  | unreliable: best_hits 1 |

- full: `k3_independent` over `k2_independent` by 186.1 BIC points: very strong (Kass and Raftery 1995).
- train: `k2_independent` over `k3_independent` by 91.0 BIC points: very strong (Kass and Raftery 1995).

## Out-of-sample scores by candidate (SPEC 8.1, 8.11; no decisions)

Nats per test day: the candidates' train fits, frozen, scored on the test days as `hmm_frozen` is (SPEC 8.3).

| model | test days | mean conditional score | mean joint score |
|---|---|---|---|
| k1_independent | 416 | -13.116 | -13.116 |
| k2_independent | 416 | -12.906 | -12.906 |
| k3_independent | 416 | -12.694 | -12.694 |
| k4_independent | 416 | -12.692 | -12.692 |

## RQ1: k3_independent (SPEC 8.8, 8.11)

| family | ticker | statistic | estimate (se_rob) | se_obs | se_boot | p_dec | adjusted p | rejected | fragile | class | exclusion bound |
|---|---|---|---|---|---|---|---|---|---|---|---|
| primary | XLU | delta_capm | 0.25 (0.11) | 0.048 | 0.099 | 0.020 | 0.025 | yes | no | meaningful difference | 0.43 |
| primary | XLP | delta_capm | 0.322 (0.052) | 0.033 | 0.078 | 0.0083 | 0.025 | yes | no | meaningful difference | 0.41 |
| primary | XLV | delta_capm | 0.221 (0.058) | 0.035 | 0.073 | 0.012 | 0.025 | yes | no | meaningful difference | 0.32 |
| level | XLU | beta_capm_top | 0.612 (0.099) | 0.033 | 0.088 | 0.0058 | 0.0077 | yes | no |  | - |
| level | XLP | beta_capm_top | 0.550 (0.035) | 0.019 | 0.063 | 0.0038 | 0.0077 | yes | no |  | - |
| level | XLV | beta_capm_top | 0.677 (0.040) | 0.020 | 0.063 | 0.0026 | 0.0077 | yes | no |  | - |
| dispersion |  | log_dispersion | -0.55 (0.14) | 0.059 | 0.15 | 0.012 | 0.012 | yes | no |  | - |
| secondary | XLB | delta_capm | 0.197 (0.035) | 0.032 | 0.072 | 0.027 | 0.039 | yes | no | meaningful difference | 0.28 |
| secondary | XLC | delta_capm | 0.076 (0.039) | 0.031 | 0.074 | 0.11 | 0.12 | no | yes | inconclusive | 0.15 |
| secondary | XLE | delta_capm | 0.72 (0.14) | 0.061 | 0.15 | 0.0083 | 0.027 | yes | no | meaningful difference | 0.95 |
| secondary | XLF | delta_capm | 0.337 (0.041) | 0.024 | 0.061 | 0.0083 | 0.027 | yes | no | meaningful difference | 0.41 |
| secondary | XLI | delta_capm | 0.095 (0.032) | 0.025 | 0.069 | 0.053 | 0.062 | yes | no | meaningful difference | 0.16 |
| secondary | XLK | delta_capm | -0.262 (0.045) | 0.025 | 0.054 | 0.0070 | 0.027 | yes | yes | meaningful difference | 0.34 |
| secondary | XLP | delta_capm | 0.322 (0.052) | 0.033 | 0.078 | 0.0083 | 0.027 | yes | no | meaningful difference | 0.41 |
| secondary | XLRE | delta_capm | 0.299 (0.088) | 0.044 | 0.090 | 0.012 | 0.027 | yes | no | meaningful difference | 0.45 |
| secondary | XLU | delta_capm | 0.25 (0.11) | 0.048 | 0.099 | 0.020 | 0.034 | yes | no | meaningful difference | 0.43 |
| secondary | XLV | delta_capm | 0.221 (0.058) | 0.035 | 0.073 | 0.012 | 0.027 | yes | no | meaningful difference | 0.32 |
| secondary | XLY | delta_capm | -0.116 (0.050) | 0.031 | 0.058 | 0.038 | 0.052 | yes | no | meaningful difference | 0.20 |
| secondary | XLB | delta_ff_mkt | 0.113 (0.043) | 0.036 | 0.056 | 0.047 | 0.061 | yes | no | meaningful difference | 0.19 |
| secondary | XLC | delta_ff_mkt | 0.033 (0.041) | 0.035 | 0.056 | 0.43 | 0.43 | no | no | inconclusive | 0.11 |
| secondary | XLE | delta_ff_mkt | 0.48 (0.15) | 0.068 | 0.11 | 0.0070 | 0.027 | yes | no | meaningful difference | 0.73 |
| secondary | XLF | delta_ff_mkt | 0.130 (0.039) | 0.027 | 0.038 | 0.013 | 0.027 | yes | no | meaningful difference | 0.19 |
| secondary | XLI | delta_ff_mkt | 0.060 (0.038) | 0.028 | 0.041 | 0.12 | 0.12 | no | no | inconclusive | 0.12 |
| secondary | XLK | delta_ff_mkt | -0.101 (0.043) | 0.028 | 0.037 | 0.022 | 0.034 | yes | no | meaningful difference | 0.17 |
| secondary | XLP | delta_ff_mkt | 0.233 (0.055) | 0.037 | 0.053 | 0.0038 | 0.027 | yes | yes | meaningful difference | 0.33 |
| secondary | XLRE | delta_ff_mkt | 0.233 (0.084) | 0.048 | 0.075 | 0.014 | 0.027 | yes | no | meaningful difference | 0.37 |
| secondary | XLU | delta_ff_mkt | 0.22 (0.11) | 0.054 | 0.083 | 0.053 | 0.062 | yes | no | meaningful difference | 0.41 |
| secondary | XLV | delta_ff_mkt | 0.214 (0.059) | 0.039 | 0.059 | 0.0089 | 0.027 | yes | no | meaningful difference | 0.31 |
| secondary | XLY | delta_ff_mkt | -0.157 (0.052) | 0.035 | 0.051 | 0.015 | 0.027 | yes | no | meaningful difference | 0.24 |

## Sensitivity to K (SPEC 8.8; no decisions)

| model | eligible | BIC choice | analysis | family | ticker | statistic | estimate (se_rob) |
|---|---|---|---|---|---|---|---|
| k2_independent | yes | no | no | primary | XLU | delta_capm | 0.149 (0.079) |
| k2_independent | yes | no | no | primary | XLP | delta_capm | 0.312 (0.046) |
| k2_independent | yes | no | no | primary | XLV | delta_capm | 0.247 (0.050) |
| k2_independent | yes | no | no | level | XLU | beta_capm_top | 0.524 (0.070) |
| k2_independent | yes | no | no | level | XLP | beta_capm_top | 0.551 (0.027) |
| k2_independent | yes | no | no | level | XLV | beta_capm_top | 0.710 (0.029) |
| k2_independent | yes | no | no | dispersion |  | log_dispersion | -0.47 (0.12) |
| k2_independent | yes | no | no | secondary | XLB | delta_capm | 0.189 (0.035) |
| k2_independent | yes | no | no | secondary | XLC | delta_capm | 0.128 (0.037) |
| k2_independent | yes | no | no | secondary | XLE | delta_capm | 0.64 (0.14) |
| k2_independent | yes | no | no | secondary | XLF | delta_capm | 0.276 (0.040) |
| k2_independent | yes | no | no | secondary | XLI | delta_capm | 0.094 (0.034) |
| k2_independent | yes | no | no | secondary | XLK | delta_capm | -0.217 (0.048) |
| k2_independent | yes | no | no | secondary | XLP | delta_capm | 0.312 (0.046) |
| k2_independent | yes | no | no | secondary | XLRE | delta_capm | 0.194 (0.078) |
| k2_independent | yes | no | no | secondary | XLU | delta_capm | 0.149 (0.079) |
| k2_independent | yes | no | no | secondary | XLV | delta_capm | 0.247 (0.050) |
| k2_independent | yes | no | no | secondary | XLY | delta_capm | -0.116 (0.035) |
| k2_independent | yes | no | no | secondary | XLB | delta_ff_mkt | 0.131 (0.045) |
| k2_independent | yes | no | no | secondary | XLC | delta_ff_mkt | 0.050 (0.039) |
| k2_independent | yes | no | no | secondary | XLE | delta_ff_mkt | 0.49 (0.16) |
| k2_independent | yes | no | no | secondary | XLF | delta_ff_mkt | 0.133 (0.041) |
| k2_independent | yes | no | no | secondary | XLI | delta_ff_mkt | 0.087 (0.041) |
| k2_independent | yes | no | no | secondary | XLK | delta_ff_mkt | -0.095 (0.048) |
| k2_independent | yes | no | no | secondary | XLP | delta_ff_mkt | 0.263 (0.051) |
| k2_independent | yes | no | no | secondary | XLRE | delta_ff_mkt | 0.153 (0.076) |
| k2_independent | yes | no | no | secondary | XLU | delta_ff_mkt | 0.170 (0.090) |
| k2_independent | yes | no | no | secondary | XLV | delta_ff_mkt | 0.265 (0.052) |
| k2_independent | yes | no | no | secondary | XLY | delta_ff_mkt | -0.195 (0.040) |
| k3_independent | yes | yes | yes | primary | XLU | delta_capm | 0.25 (0.11) |
| k3_independent | yes | yes | yes | primary | XLP | delta_capm | 0.322 (0.052) |
| k3_independent | yes | yes | yes | primary | XLV | delta_capm | 0.221 (0.058) |
| k3_independent | yes | yes | yes | level | XLU | beta_capm_top | 0.612 (0.099) |
| k3_independent | yes | yes | yes | level | XLP | beta_capm_top | 0.550 (0.035) |
| k3_independent | yes | yes | yes | level | XLV | beta_capm_top | 0.677 (0.040) |
| k3_independent | yes | yes | yes | dispersion |  | log_dispersion | -0.55 (0.14) |
| k3_independent | yes | yes | yes | secondary | XLB | delta_capm | 0.197 (0.035) |
| k3_independent | yes | yes | yes | secondary | XLC | delta_capm | 0.076 (0.039) |
| k3_independent | yes | yes | yes | secondary | XLE | delta_capm | 0.72 (0.14) |
| k3_independent | yes | yes | yes | secondary | XLF | delta_capm | 0.337 (0.041) |
| k3_independent | yes | yes | yes | secondary | XLI | delta_capm | 0.095 (0.032) |
| k3_independent | yes | yes | yes | secondary | XLK | delta_capm | -0.262 (0.045) |
| k3_independent | yes | yes | yes | secondary | XLP | delta_capm | 0.322 (0.052) |
| k3_independent | yes | yes | yes | secondary | XLRE | delta_capm | 0.299 (0.088) |
| k3_independent | yes | yes | yes | secondary | XLU | delta_capm | 0.25 (0.11) |
| k3_independent | yes | yes | yes | secondary | XLV | delta_capm | 0.221 (0.058) |
| k3_independent | yes | yes | yes | secondary | XLY | delta_capm | -0.116 (0.050) |
| k3_independent | yes | yes | yes | secondary | XLB | delta_ff_mkt | 0.113 (0.043) |
| k3_independent | yes | yes | yes | secondary | XLC | delta_ff_mkt | 0.033 (0.041) |
| k3_independent | yes | yes | yes | secondary | XLE | delta_ff_mkt | 0.48 (0.15) |
| k3_independent | yes | yes | yes | secondary | XLF | delta_ff_mkt | 0.130 (0.039) |
| k3_independent | yes | yes | yes | secondary | XLI | delta_ff_mkt | 0.060 (0.038) |
| k3_independent | yes | yes | yes | secondary | XLK | delta_ff_mkt | -0.101 (0.043) |
| k3_independent | yes | yes | yes | secondary | XLP | delta_ff_mkt | 0.233 (0.055) |
| k3_independent | yes | yes | yes | secondary | XLRE | delta_ff_mkt | 0.233 (0.084) |
| k3_independent | yes | yes | yes | secondary | XLU | delta_ff_mkt | 0.22 (0.11) |
| k3_independent | yes | yes | yes | secondary | XLV | delta_ff_mkt | 0.214 (0.059) |
| k3_independent | yes | yes | yes | secondary | XLY | delta_ff_mkt | -0.157 (0.052) |
| k4_independent | no | no | no | primary | XLU | delta_capm | 0.532 (0.062) |
| k4_independent | no | no | no | primary | XLP | delta_capm | 0.520 (0.051) |
| k4_independent | no | no | no | primary | XLV | delta_capm | 0.288 (0.065) |
| k4_independent | no | no | no | level | XLU | beta_capm_top | 0.831 (0.052) |
| k4_independent | no | no | no | level | XLP | beta_capm_top | 0.656 (0.027) |
| k4_independent | no | no | no | level | XLV | beta_capm_top | 0.719 (0.032) |
| k4_independent | no | no | no | dispersion |  | log_dispersion | -0.944 (0.075) |
| k4_independent | no | no | no | secondary | XLB | delta_capm | 0.293 (0.038) |
| k4_independent | no | no | no | secondary | XLC | delta_capm | 0.188 (0.049) |
| k4_independent | no | no | no | secondary | XLE | delta_capm | 0.82 (0.14) |
| k4_independent | no | no | no | secondary | XLF | delta_capm | 0.367 (0.049) |
| k4_independent | no | no | no | secondary | XLI | delta_capm | 0.131 (0.037) |
| k4_independent | no | no | no | secondary | XLK | delta_capm | -0.333 (0.054) |
| k4_independent | no | no | no | secondary | XLP | delta_capm | 0.520 (0.051) |
| k4_independent | no | no | no | secondary | XLRE | delta_capm | 0.537 (0.065) |
| k4_independent | no | no | no | secondary | XLU | delta_capm | 0.532 (0.062) |
| k4_independent | no | no | no | secondary | XLV | delta_capm | 0.288 (0.065) |
| k4_independent | no | no | no | secondary | XLY | delta_capm | -0.135 (0.036) |
| k4_independent | no | no | no | secondary | XLB | delta_ff_mkt | 0.180 (0.049) |
| k4_independent | no | no | no | secondary | XLC | delta_ff_mkt | 0.126 (0.058) |
| k4_independent | no | no | no | secondary | XLE | delta_ff_mkt | 0.41 (0.14) |
| k4_independent | no | no | no | secondary | XLF | delta_ff_mkt | 0.149 (0.043) |
| k4_independent | no | no | no | secondary | XLI | delta_ff_mkt | 0.111 (0.043) |
| k4_independent | no | no | no | secondary | XLK | delta_ff_mkt | -0.181 (0.052) |
| k4_independent | no | no | no | secondary | XLP | delta_ff_mkt | 0.481 (0.065) |
| k4_independent | no | no | no | secondary | XLRE | delta_ff_mkt | 0.467 (0.063) |
| k4_independent | no | no | no | secondary | XLU | delta_ff_mkt | 0.572 (0.077) |
| k4_independent | no | no | no | secondary | XLV | delta_ff_mkt | 0.350 (0.068) |
| k4_independent | no | no | no | secondary | XLY | delta_ff_mkt | -0.237 (0.043) |

## RQ3: forecast comparisons (SPEC 8.5, 8.11)

| family | A | B | n | mean difference | p EWC | p SB | p decision | Holm p | top-5 share | p without episodes |
|---|---|---|---|---|---|---|---|---|---|---|
| primary | hmm_rolling | ols126_t | 416 | -0.728 | < 0.001 | < 0.001 | < 0.001 | < 0.001 | 0.12 | 0.0010 |
| primary | hmm_rolling | static_rolling | 416 | 0.771 | < 0.001 | < 0.001 | < 0.001 | < 0.001 | 0.03 | < 0.001 |
| secondary | hmm_frozen | hmm_rolling | 416 | -0.774 | < 0.001 | < 0.001 | < 0.001 | - | 0.09 | < 0.001 |
| secondary | hmm_frozen | static_rolling | 416 | -0.004 | 0.98 | 0.97 | 0.98 | - | 12.75 | 0.91 |
| secondary | hmm_frozen | ols126_gauss | 416 | -1.363 | < 0.001 | < 0.001 | < 0.001 | - | 0.01 | < 0.001 |
| secondary | hmm_frozen | ols126_t | 416 | -1.503 | < 0.001 | < 0.001 | < 0.001 | - | 0.08 | < 0.001 |
| secondary | hmm_rolling | ols126_gauss | 416 | -0.588 | 0.0053 | < 0.001 | 0.0053 | - | -0.07 | 0.011 |
| secondary | static_rolling | ols126_gauss | 416 | -1.359 | < 0.001 | < 0.001 | < 0.001 | - | 0.00 | < 0.001 |
| secondary | static_rolling | ols126_t | 416 | -1.499 | < 0.001 | < 0.001 | < 0.001 | - | 0.05 | < 0.001 |
| secondary | ols126_gauss | ols126_t | 416 | -0.140 | 0.069 | 0.043 | 0.069 | - | 0.85 | 0.063 |

## Calibration (SPEC 8.6; no decisions)

| forecaster | ticker | n | coverage | p Kupiec | p Ljung-Box |
|---|---|---|---|---|---|
| hmm_frozen | XLB | 416 | 0.918 | < 0.001 | 0.0015 |
| hmm_frozen | XLC | 416 | 0.935 | < 0.001 | < 0.001 |
| hmm_frozen | XLE | 416 | 0.925 | < 0.001 | 0.012 |
| hmm_frozen | XLF | 416 | 0.875 | < 0.001 | < 0.001 |
| hmm_frozen | XLI | 416 | 0.887 | < 0.001 | < 0.001 |
| hmm_frozen | XLK | 416 | 0.870 | < 0.001 | < 0.001 |
| hmm_frozen | XLP | 416 | 0.897 | < 0.001 | 0.0068 |
| hmm_frozen | XLRE | 416 | 0.966 | 0.070 | < 0.001 |
| hmm_frozen | XLU | 416 | 0.978 | 0.81 | 0.67 |
| hmm_frozen | XLV | 416 | 0.877 | < 0.001 | 0.015 |
| hmm_frozen | XLY | 416 | 0.950 | < 0.001 | 0.40 |
| hmm_rolling | XLB | 416 | 0.938 | < 0.001 | 0.0010 |
| hmm_rolling | XLC | 416 | 0.962 | 0.017 | < 0.001 |
| hmm_rolling | XLE | 416 | 0.945 | < 0.001 | 0.025 |
| hmm_rolling | XLF | 416 | 0.897 | < 0.001 | < 0.001 |
| hmm_rolling | XLI | 416 | 0.925 | < 0.001 | < 0.001 |
| hmm_rolling | XLK | 416 | 0.897 | < 0.001 | < 0.001 |
| hmm_rolling | XLP | 416 | 0.950 | < 0.001 | < 0.001 |
| hmm_rolling | XLRE | 416 | 0.981 | 0.91 | 0.0044 |
| hmm_rolling | XLU | 416 | 0.971 | 0.23 | 0.72 |
| hmm_rolling | XLV | 416 | 0.933 | < 0.001 | 0.0027 |
| hmm_rolling | XLY | 416 | 0.962 | 0.017 | 0.75 |
| static_rolling | XLB | 416 | 0.974 | 0.37 | 0.14 |
| static_rolling | XLC | 416 | 0.971 | 0.23 | < 0.001 |
| static_rolling | XLE | 416 | 0.957 | 0.0033 | 0.041 |
| static_rolling | XLF | 416 | 0.901 | < 0.001 | < 0.001 |
| static_rolling | XLI | 416 | 0.942 | < 0.001 | < 0.001 |
| static_rolling | XLK | 416 | 0.868 | < 0.001 | < 0.001 |
| static_rolling | XLP | 416 | 0.923 | < 0.001 | 0.050 |
| static_rolling | XLRE | 416 | 0.993 | 0.032 | < 0.001 |
| static_rolling | XLU | 416 | 0.983 | 0.63 | 0.29 |
| static_rolling | XLV | 416 | 0.913 | < 0.001 | 0.11 |
| static_rolling | XLY | 416 | 0.964 | 0.035 | 0.37 |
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
| ols126_t | XLB | 416 | 0.971 | 0.23 | 0.15 |
| ols126_t | XLC | 416 | 0.976 | 0.57 | 0.080 |
| ols126_t | XLE | 416 | 0.974 | 0.37 | 0.46 |
| ols126_t | XLF | 416 | 0.954 | 0.0013 | 0.14 |
| ols126_t | XLI | 416 | 0.971 | 0.23 | 0.0032 |
| ols126_t | XLK | 416 | 0.974 | 0.37 | 0.49 |
| ols126_t | XLP | 416 | 0.986 | 0.39 | 0.0011 |
| ols126_t | XLRE | 416 | 0.988 | 0.21 | 0.0072 |
| ols126_t | XLU | 416 | 0.978 | 0.81 | 0.96 |
| ols126_t | XLV | 416 | 0.971 | 0.23 | 0.0089 |
| ols126_t | XLY | 416 | 0.974 | 0.37 | 0.39 |

## Composition breaks (SPEC 8.9, A2; no decisions)

Descriptive (amendment A2). Read each event's p-value against the share of ordinary (placebo) days on which the same test rejects at 5% for that sector; the percentile places the event's statistic among those days and is never a p-value.

| event | ticker | days before / after | shift in market loading | Wald F | p | BH p | placebo days rejecting at 5% | event percentile among placebo days |
|---|---|---|---|---|---|---|---|---|
| Select Sector capping rule | XLB | 1503 / 486 | -0.095 | 5.26 | < 0.001 | < 0.001 | 18% of 984 | 0.996 |
| Select Sector capping rule | XLC | 1503 / 486 | -0.065 | 6.82 | < 0.001 | < 0.001 | 71% of 984 | 1.000 |
| Select Sector capping rule | XLE | 1503 / 486 | -0.394 | 13.10 | < 0.001 | < 0.001 | 99% of 984 | 0.912 |
| GICS 2023 reclassification | XLF | 1123 / 866 | -0.221 | 13.52 | < 0.001 | < 0.001 | 67% of 984 | 1.000 |
| Select Sector capping rule | XLF | 1503 / 486 | 0.151 | 5.29 | < 0.001 | < 0.001 | 67% of 984 | 0.833 |
| GICS 2023 reclassification | XLI | 1123 / 866 | -0.101 | 3.85 | < 0.001 | < 0.001 | 84% of 984 | 0.788 |
| Select Sector capping rule | XLI | 1503 / 486 | 0.046 | 0.69 | 0.66 | 0.66 | 84% of 984 | 0.000 |
| GICS 2023 reclassification | XLK | 1123 / 866 | 0.104 | 5.46 | < 0.001 | < 0.001 | 77% of 984 | 0.443 |
| Select Sector capping rule | XLK | 1503 / 486 | -0.077 | 7.95 | < 0.001 | < 0.001 | 77% of 984 | 0.578 |
| GICS 2023 reclassification | XLP | 1123 / 866 | -0.092 | 3.69 | 0.0012 | 0.0012 | 100% of 984 | 0.309 |
| Select Sector capping rule | XLP | 1503 / 486 | -0.211 | 4.37 | < 0.001 | < 0.001 | 100% of 984 | 0.390 |
| Select Sector capping rule | XLRE | 1503 / 486 | -0.232 | 13.93 | < 0.001 | < 0.001 | 91% of 984 | 0.914 |
| Select Sector capping rule | XLU | 1503 / 486 | -0.196 | 4.31 | < 0.001 | < 0.001 | 89% of 984 | 0.271 |
| Select Sector capping rule | XLV | 1503 / 486 | -0.257 | 13.02 | < 0.001 | < 0.001 | 100% of 984 | 0.715 |
| GICS 2023 reclassification | XLY | 1123 / 866 | 0.206 | 6.65 | < 0.001 | < 0.001 | 88% of 984 | 0.933 |
| Select Sector capping rule | XLY | 1503 / 486 | -0.008 | 5.47 | < 0.001 | < 0.001 | 88% of 984 | 0.820 |

## Coherence check (SPEC 8.10)

| ticker | implied static CAPM beta | K = 1 CAPM beta | difference |
|---|---|---|---|
| XLB | 0.891 | 0.917 | -0.027 |
| XLC | 0.949 | 0.974 | -0.025 |
| XLE | 0.824 | 0.920 | -0.096 |
| XLF | 0.932 | 0.970 | -0.038 |
| XLI | 0.918 | 0.930 | -0.012 |
| XLK | 1.271 | 1.242 | 0.029 |
| XLP | 0.433 | 0.480 | -0.048 |
| XLRE | 0.701 | 0.713 | -0.012 |
| XLU | 0.483 | 0.493 | -0.010 |
| XLV | 0.614 | 0.653 | -0.039 |
| XLY | 1.129 | 1.109 | 0.020 |

