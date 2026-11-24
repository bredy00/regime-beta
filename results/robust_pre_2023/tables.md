# Tables for experiment robust_pre_2023

## Model selection (SPEC 8.1)

| sample | model | log L | BIC | BIC weight | certified | best hits | reliable | answer-stable | eligible | BIC choice | analysis | reason |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full | k1_independent | -16448.4 | 33978.5 | < 0.001 | yes | 1 | yes | yes | yes | no |  |  |
| full | k1_shared | -16276.7 | 33628.1 | < 0.001 | yes | 1 | yes | yes | yes | no |  |  |
| full | k2_independent | -15685.6 | 33548.5 | < 0.001 | yes | 8 | yes | yes | yes | no |  |  |
| full | k2_shared | -15538.9 | 33241.1 | 1.0 | yes | 8 | yes | yes | yes | yes | fallback |  |
| full | k3_independent | -15188.5 | 33664.1 | 0 | yes | 4 | yes | no | no | no |  | answer-unstable: spread 0.088 |
| full | k3_shared | -15089.6 | 33445.3 | 0 | yes | 6 | yes | no | no | no |  | answer-unstable: spread 0.162 |
| full | k4_independent | -14778.9 | 33968.7 | 0 | yes | 1 | no | yes | no | no |  | unreliable: best_hits 1 |
| full | k4_shared | -14698.8 | 33780.4 | 0 | yes | 1 | no | no | no | no |  | unreliable: best_hits 1; answer-unstable: spread 0.203 |
| train | k1_independent | -12259.0 | 25560.5 | < 0.001 | yes | 1 | yes | yes | yes | no |  |  |
| train | k1_shared | -12101.3 | 25238.4 | < 0.001 | yes | 1 | yes | yes | yes | no |  |  |
| train | k2_independent | -11526.1 | 25150.9 | < 0.001 | yes | 8 | yes | yes | yes | no |  |  |
| train | k2_shared | -11416.1 | 24917.2 | 1.0 | yes | 8 | yes | yes | yes | yes |  |  |
| train | k3_independent | -11079.8 | 25327.9 | < 0.001 | yes | 5 | yes | yes | yes | no |  |  |
| train | k3_shared | -11017.7 | 25183.2 | < 0.001 | yes | 3 | yes | yes | yes | no | raised |  |
| train | k4_independent | -10827.2 | 25905.6 | 0 | yes | 1 | no | no | no | no |  | unreliable: best_hits 1; answer-unstable: spread 0.296 |
| train | k4_shared | -10769.5 | 25763.2 | 0 | yes | 2 | no | no | no | no |  | unreliable: best_hits 2; answer-unstable: spread 0.312 |

- full: `k2_shared` over `k2_independent` by 307.4 BIC points: very strong (Kass and Raftery 1995).
- train: `k2_shared` over `k2_independent` by 233.6 BIC points: very strong (Kass and Raftery 1995).

## Out-of-sample scores by candidate (SPEC 8.1, 8.11; no decisions)

Nats per test day: the candidates' train fits, frozen, scored on the test days as `hmm_frozen` is (SPEC 8.3).

| model | test days | mean conditional score | mean joint score |
|---|---|---|---|
| k1_independent | 252 | -11.136 | -17.372 |
| k1_shared | 252 | -11.036 | -17.233 |
| k2_independent | 252 | -11.262 | -17.473 |
| k2_shared | 252 | -11.177 | -17.359 |
| k3_independent | 252 | -11.456 | -17.732 |
| k3_shared | 252 | -11.279 | -17.567 |
| k4_independent | 252 | -12.304 | -18.137 |
| k4_shared | 252 | -12.001 | -17.954 |

## RQ1: k2_shared (SPEC 8.8, 8.11)

| family | ticker | statistic | estimate (se_rob) | se_obs | se_boot | p_dec | adjusted p | rejected | fragile | class | exclusion bound |
|---|---|---|---|---|---|---|---|---|---|---|---|
| primary | XLU | delta_capm | 0.12 (0.13) | 0.052 | 0.066 | 0.36 | 0.71 | no | no | inconclusive | 0.34 |
| primary | XLP | delta_capm | -0.012 (0.060) | 0.035 | 0.042 | 0.84 | 0.84 | no | no | inconclusive | 0.11 |
| primary | XLV | delta_capm | -0.089 (0.058) | 0.033 | 0.041 | 0.13 | 0.39 | no | no | inconclusive | 0.19 |
| level | XLU | beta_capm_top | 0.54 (0.11) | 0.037 | 0.045 | < 0.001 | 0.0018 | yes | no |  | - |
| level | XLP | beta_capm_top | 0.509 (0.057) | 0.024 | 0.030 | < 0.001 | 0.0018 | yes | no |  | - |
| level | XLV | beta_capm_top | 0.656 (0.046) | 0.023 | 0.030 | < 0.001 | 0.0018 | yes | no |  | - |
| dispersion |  | log_dispersion | -0.17 (0.16) | 0.075 | 0.091 | 0.30 | 0.30 | no | no |  | - |
| secondary | XLB | delta_capm | -0.028 (0.050) | 0.038 | 0.050 | 0.58 | 0.85 | no | no | inconclusive | 0.11 |
| secondary | XLC | delta_capm | -0.115 (0.041) | 0.034 | 0.047 | 0.018 | 0.15 | no | no | inconclusive | 0.19 |
| secondary | XLE | delta_capm | 0.06 (0.17) | 0.083 | 0.11 | 0.72 | 0.88 | no | no | inconclusive | 0.34 |
| secondary | XLF | delta_capm | 0.021 (0.081) | 0.041 | 0.052 | 0.80 | 0.88 | no | no | inconclusive | 0.16 |
| secondary | XLI | delta_capm | -0.059 (0.068) | 0.033 | 0.042 | 0.39 | 0.61 | no | no | inconclusive | 0.17 |
| secondary | XLK | delta_capm | -0.079 (0.049) | 0.029 | 0.038 | 0.12 | 0.28 | no | no | inconclusive | 0.16 |
| secondary | XLP | delta_capm | -0.012 (0.060) | 0.035 | 0.042 | 0.84 | 0.88 | no | no | inconclusive | 0.11 |
| secondary | XLRE | delta_capm | 0.179 (0.097) | 0.049 | 0.066 | 0.072 | 0.21 | no | no | inconclusive | 0.34 |
| secondary | XLU | delta_capm | 0.12 (0.13) | 0.052 | 0.066 | 0.36 | 0.60 | no | no | inconclusive | 0.34 |
| secondary | XLV | delta_capm | -0.089 (0.058) | 0.033 | 0.041 | 0.13 | 0.29 | no | no | inconclusive | 0.19 |
| secondary | XLY | delta_capm | 0.017 (0.061) | 0.030 | 0.040 | 0.78 | 0.88 | no | no | inconclusive | 0.12 |
| secondary | XLB | delta_ff_mkt | -0.044 (0.037) | 0.038 | 0.053 | 0.33 | 0.60 | no | no | inconclusive | 0.12 |
| secondary | XLC | delta_ff_mkt | -0.016 (0.041) | 0.037 | 0.051 | 0.71 | 0.88 | no | no | inconclusive | 0.093 |
| secondary | XLE | delta_ff_mkt | 0.010 (0.069) | 0.065 | 0.089 | 0.91 | 0.91 | no | no | inconclusive | 0.15 |
| secondary | XLF | delta_ff_mkt | -0.062 (0.026) | 0.023 | 0.031 | 0.046 | 0.20 | no | no | inconclusive | 0.11 |
| secondary | XLI | delta_ff_mkt | -0.092 (0.034) | 0.028 | 0.037 | 0.022 | 0.15 | no | no | inconclusive | 0.15 |
| secondary | XLK | delta_ff_mkt | 0.035 (0.033) | 0.024 | 0.031 | 0.29 | 0.59 | no | no | inconclusive | 0.090 |
| secondary | XLP | delta_ff_mkt | -0.100 (0.051) | 0.033 | 0.042 | 0.056 | 0.21 | no | no | inconclusive | 0.19 |
| secondary | XLRE | delta_ff_mkt | 0.157 (0.087) | 0.055 | 0.076 | 0.077 | 0.21 | no | no | inconclusive | 0.30 |
| secondary | XLU | delta_ff_mkt | 0.04 (0.12) | 0.054 | 0.071 | 0.75 | 0.88 | no | no | inconclusive | 0.25 |
| secondary | XLV | delta_ff_mkt | -0.176 (0.054) | 0.034 | 0.044 | 0.0035 | 0.077 | yes | yes | meaningful difference | 0.27 |
| secondary | XLY | delta_ff_mkt | 0.115 (0.050) | 0.031 | 0.044 | 0.028 | 0.15 | no | no | inconclusive | 0.20 |

## Sensitivity to K (SPEC 8.8; no decisions)

| model | eligible | BIC choice | analysis | family | ticker | statistic | estimate (se_rob) |
|---|---|---|---|---|---|---|---|
| k2_shared | yes | yes | yes | primary | XLU | delta_capm | 0.12 (0.13) |
| k2_shared | yes | yes | yes | primary | XLP | delta_capm | -0.012 (0.060) |
| k2_shared | yes | yes | yes | primary | XLV | delta_capm | -0.089 (0.058) |
| k2_shared | yes | yes | yes | level | XLU | beta_capm_top | 0.54 (0.11) |
| k2_shared | yes | yes | yes | level | XLP | beta_capm_top | 0.509 (0.057) |
| k2_shared | yes | yes | yes | level | XLV | beta_capm_top | 0.656 (0.046) |
| k2_shared | yes | yes | yes | dispersion |  | log_dispersion | -0.17 (0.16) |
| k2_shared | yes | yes | yes | secondary | XLB | delta_capm | -0.028 (0.050) |
| k2_shared | yes | yes | yes | secondary | XLC | delta_capm | -0.115 (0.041) |
| k2_shared | yes | yes | yes | secondary | XLE | delta_capm | 0.06 (0.17) |
| k2_shared | yes | yes | yes | secondary | XLF | delta_capm | 0.021 (0.081) |
| k2_shared | yes | yes | yes | secondary | XLI | delta_capm | -0.059 (0.068) |
| k2_shared | yes | yes | yes | secondary | XLK | delta_capm | -0.079 (0.049) |
| k2_shared | yes | yes | yes | secondary | XLP | delta_capm | -0.012 (0.060) |
| k2_shared | yes | yes | yes | secondary | XLRE | delta_capm | 0.179 (0.097) |
| k2_shared | yes | yes | yes | secondary | XLU | delta_capm | 0.12 (0.13) |
| k2_shared | yes | yes | yes | secondary | XLV | delta_capm | -0.089 (0.058) |
| k2_shared | yes | yes | yes | secondary | XLY | delta_capm | 0.017 (0.061) |
| k2_shared | yes | yes | yes | secondary | XLB | delta_ff_mkt | -0.044 (0.037) |
| k2_shared | yes | yes | yes | secondary | XLC | delta_ff_mkt | -0.016 (0.041) |
| k2_shared | yes | yes | yes | secondary | XLE | delta_ff_mkt | 0.010 (0.069) |
| k2_shared | yes | yes | yes | secondary | XLF | delta_ff_mkt | -0.062 (0.026) |
| k2_shared | yes | yes | yes | secondary | XLI | delta_ff_mkt | -0.092 (0.034) |
| k2_shared | yes | yes | yes | secondary | XLK | delta_ff_mkt | 0.035 (0.033) |
| k2_shared | yes | yes | yes | secondary | XLP | delta_ff_mkt | -0.100 (0.051) |
| k2_shared | yes | yes | yes | secondary | XLRE | delta_ff_mkt | 0.157 (0.087) |
| k2_shared | yes | yes | yes | secondary | XLU | delta_ff_mkt | 0.04 (0.12) |
| k2_shared | yes | yes | yes | secondary | XLV | delta_ff_mkt | -0.176 (0.054) |
| k2_shared | yes | yes | yes | secondary | XLY | delta_ff_mkt | 0.115 (0.050) |
| k3_shared | no | no | no | primary | XLU | delta_capm | 0.60 (0.11) |
| k3_shared | no | no | no | primary | XLP | delta_capm | 0.121 (0.094) |
| k3_shared | no | no | no | primary | XLV | delta_capm | -0.109 (0.069) |
| k3_shared | no | no | no | level | XLU | beta_capm_top | 0.779 (0.095) |
| k3_shared | no | no | no | level | XLP | beta_capm_top | 0.607 (0.072) |
| k3_shared | no | no | no | level | XLV | beta_capm_top | 0.712 (0.063) |
| k3_shared | no | no | no | dispersion |  | log_dispersion | -0.66 (0.18) |
| k3_shared | no | no | no | secondary | XLB | delta_capm | 0.073 (0.044) |
| k3_shared | no | no | no | secondary | XLC | delta_capm | -0.037 (0.070) |
| k3_shared | no | no | no | secondary | XLE | delta_capm | 0.09 (0.18) |
| k3_shared | no | no | no | secondary | XLF | delta_capm | 0.10 (0.10) |
| k3_shared | no | no | no | secondary | XLI | delta_capm | -0.040 (0.069) |
| k3_shared | no | no | no | secondary | XLK | delta_capm | -0.158 (0.063) |
| k3_shared | no | no | no | secondary | XLP | delta_capm | 0.121 (0.094) |
| k3_shared | no | no | no | secondary | XLRE | delta_capm | 0.576 (0.068) |
| k3_shared | no | no | no | secondary | XLU | delta_capm | 0.60 (0.11) |
| k3_shared | no | no | no | secondary | XLV | delta_capm | -0.109 (0.069) |
| k3_shared | no | no | no | secondary | XLY | delta_capm | 0.051 (0.070) |
| k3_shared | no | no | no | secondary | XLB | delta_ff_mkt | 0.010 (0.059) |
| k3_shared | no | no | no | secondary | XLC | delta_ff_mkt | 0.045 (0.060) |
| k3_shared | no | no | no | secondary | XLE | delta_ff_mkt | -0.118 (0.077) |
| k3_shared | no | no | no | secondary | XLF | delta_ff_mkt | -0.009 (0.031) |
| k3_shared | no | no | no | secondary | XLI | delta_ff_mkt | -0.063 (0.048) |
| k3_shared | no | no | no | secondary | XLK | delta_ff_mkt | -0.076 (0.048) |
| k3_shared | no | no | no | secondary | XLP | delta_ff_mkt | 0.148 (0.080) |
| k3_shared | no | no | no | secondary | XLRE | delta_ff_mkt | 0.545 (0.066) |
| k3_shared | no | no | no | secondary | XLU | delta_ff_mkt | 0.645 (0.075) |
| k3_shared | no | no | no | secondary | XLV | delta_ff_mkt | -0.007 (0.041) |
| k3_shared | no | no | no | secondary | XLY | delta_ff_mkt | -0.045 (0.040) |
| k4_shared | no | no | no | primary | XLU | delta_capm | 0.63 (0.13) |
| k4_shared | no | no | no | primary | XLP | delta_capm | 0.192 (0.089) |
| k4_shared | no | no | no | primary | XLV | delta_capm | -0.021 (0.049) |
| k4_shared | no | no | no | level | XLU | beta_capm_top | 0.81 (0.12) |
| k4_shared | no | no | no | level | XLP | beta_capm_top | 0.679 (0.066) |
| k4_shared | no | no | no | level | XLV | beta_capm_top | 0.800 (0.041) |
| k4_shared | no | no | no | dispersion |  | log_dispersion | -0.56 (0.26) |
| k4_shared | no | no | no | secondary | XLB | delta_capm | 0.092 (0.050) |
| k4_shared | no | no | no | secondary | XLC | delta_capm | -0.144 (0.047) |
| k4_shared | no | no | no | secondary | XLE | delta_capm | 0.37 (0.15) |
| k4_shared | no | no | no | secondary | XLF | delta_capm | 0.162 (0.097) |
| k4_shared | no | no | no | secondary | XLI | delta_capm | 0.029 (0.069) |
| k4_shared | no | no | no | secondary | XLK | delta_capm | -0.197 (0.062) |
| k4_shared | no | no | no | secondary | XLP | delta_capm | 0.192 (0.089) |
| k4_shared | no | no | no | secondary | XLRE | delta_capm | 0.590 (0.078) |
| k4_shared | no | no | no | secondary | XLU | delta_capm | 0.63 (0.13) |
| k4_shared | no | no | no | secondary | XLV | delta_capm | -0.021 (0.049) |
| k4_shared | no | no | no | secondary | XLY | delta_capm | -0.072 (0.032) |
| k4_shared | no | no | no | secondary | XLB | delta_ff_mkt | -0.030 (0.059) |
| k4_shared | no | no | no | secondary | XLC | delta_ff_mkt | -0.014 (0.050) |
| k4_shared | no | no | no | secondary | XLE | delta_ff_mkt | 0.048 (0.070) |
| k4_shared | no | no | no | secondary | XLF | delta_ff_mkt | -0.068 (0.029) |
| k4_shared | no | no | no | secondary | XLI | delta_ff_mkt | -0.112 (0.057) |
| k4_shared | no | no | no | secondary | XLK | delta_ff_mkt | -0.033 (0.054) |
| k4_shared | no | no | no | secondary | XLP | delta_ff_mkt | 0.06 (0.11) |
| k4_shared | no | no | no | secondary | XLRE | delta_ff_mkt | 0.467 (0.085) |
| k4_shared | no | no | no | secondary | XLU | delta_ff_mkt | 0.47 (0.15) |
| k4_shared | no | no | no | secondary | XLV | delta_ff_mkt | -0.046 (0.059) |
| k4_shared | no | no | no | secondary | XLY | delta_ff_mkt | -0.048 (0.025) |

## RQ3: forecast comparisons (SPEC 8.5, 8.11)

| family | A | B | n | mean difference | p EWC | p SB | p decision | Holm p | top-5 share | p without episodes |
|---|---|---|---|---|---|---|---|---|---|---|
| primary | hmm_rolling | ols126_t | 252 | -0.638 | < 0.001 | < 0.001 | < 0.001 | 0.0015 | 0.09 | 0.0092 |
| primary | hmm_rolling | static_rolling | 252 | -0.138 | 0.25 | 0.17 | 0.25 | 0.25 | 0.34 | 0.026 |
| secondary | hmm_frozen | hmm_rolling | 252 | -0.339 | 0.0035 | < 0.001 | 0.0035 | - | -0.02 | 0.043 |
| secondary | hmm_frozen | static_rolling | 252 | -0.477 | 0.0039 | < 0.001 | 0.0039 | - | 0.17 | < 0.001 |
| secondary | hmm_frozen | ols126_gauss | 252 | -0.808 | < 0.001 | < 0.001 | < 0.001 | - | 0.02 | 0.0056 |
| secondary | hmm_frozen | ols126_t | 252 | -0.977 | < 0.001 | < 0.001 | < 0.001 | - | 0.08 | 0.0032 |
| secondary | hmm_rolling | ols126_gauss | 252 | -0.469 | 0.0056 | < 0.001 | 0.0056 | - | -0.01 | 0.036 |
| secondary | static_rolling | ols126_gauss | 252 | -0.331 | 0.087 | 0.037 | 0.087 | - | -0.35 | 0.28 |
| secondary | static_rolling | ols126_t | 252 | -0.500 | 0.011 | < 0.001 | 0.011 | - | 0.12 | 0.079 |
| secondary | ols126_gauss | ols126_t | 252 | -0.169 | 0.022 | 0.026 | 0.026 | - | 0.82 | 0.059 |

## Calibration (SPEC 8.6; no decisions)

| forecaster | ticker | n | coverage | p Kupiec | p Ljung-Box |
|---|---|---|---|---|---|
| hmm_frozen | XLB | 252 | 0.984 | 0.63 | 0.095 |
| hmm_frozen | XLC | 252 | 0.937 | < 0.001 | 0.15 |
| hmm_frozen | XLE | 252 | 0.933 | < 0.001 | 0.19 |
| hmm_frozen | XLF | 252 | 0.956 | 0.020 | 0.89 |
| hmm_frozen | XLI | 252 | 0.968 | 0.22 | 0.85 |
| hmm_frozen | XLK | 252 | 0.940 | < 0.001 | 0.032 |
| hmm_frozen | XLP | 252 | 0.956 | 0.020 | 0.16 |
| hmm_frozen | XLRE | 252 | 0.921 | < 0.001 | 0.33 |
| hmm_frozen | XLU | 252 | 0.933 | < 0.001 | 0.064 |
| hmm_frozen | XLV | 252 | 0.964 | 0.11 | 0.23 |
| hmm_frozen | XLY | 252 | 0.933 | < 0.001 | 0.36 |
| hmm_rolling | XLB | 252 | 0.984 | 0.63 | 0.077 |
| hmm_rolling | XLC | 252 | 0.944 | < 0.001 | 0.17 |
| hmm_rolling | XLE | 252 | 0.937 | < 0.001 | 0.024 |
| hmm_rolling | XLF | 252 | 0.964 | 0.11 | 0.60 |
| hmm_rolling | XLI | 252 | 0.968 | 0.22 | 0.77 |
| hmm_rolling | XLK | 252 | 0.929 | < 0.001 | 0.014 |
| hmm_rolling | XLP | 252 | 0.956 | 0.020 | 0.15 |
| hmm_rolling | XLRE | 252 | 0.917 | < 0.001 | 0.56 |
| hmm_rolling | XLU | 252 | 0.952 | 0.0077 | 0.0013 |
| hmm_rolling | XLV | 252 | 0.972 | 0.40 | 0.28 |
| hmm_rolling | XLY | 252 | 0.968 | 0.22 | 0.33 |
| static_rolling | XLB | 252 | 0.984 | 0.63 | 0.21 |
| static_rolling | XLC | 252 | 0.944 | < 0.001 | 0.029 |
| static_rolling | XLE | 252 | 0.960 | 0.049 | 0.10 |
| static_rolling | XLF | 252 | 0.972 | 0.40 | 0.96 |
| static_rolling | XLI | 252 | 0.976 | 0.67 | 0.86 |
| static_rolling | XLK | 252 | 0.972 | 0.40 | 0.034 |
| static_rolling | XLP | 252 | 0.980 | 0.99 | 0.076 |
| static_rolling | XLRE | 252 | 0.956 | 0.020 | 0.28 |
| static_rolling | XLU | 252 | 0.968 | 0.22 | 0.0046 |
| static_rolling | XLV | 252 | 0.976 | 0.67 | 0.027 |
| static_rolling | XLY | 252 | 0.952 | 0.0077 | 0.16 |
| ols126_gauss | XLB | 252 | 0.972 | 0.40 | 0.67 |
| ols126_gauss | XLC | 252 | 0.968 | 0.22 | 0.65 |
| ols126_gauss | XLE | 252 | 0.956 | 0.020 | 0.25 |
| ols126_gauss | XLF | 252 | 0.968 | 0.22 | 0.0036 |
| ols126_gauss | XLI | 252 | 0.968 | 0.22 | 0.86 |
| ols126_gauss | XLK | 252 | 0.960 | 0.049 | 0.095 |
| ols126_gauss | XLP | 252 | 0.976 | 0.67 | 0.91 |
| ols126_gauss | XLRE | 252 | 0.960 | 0.049 | 0.70 |
| ols126_gauss | XLU | 252 | 0.956 | 0.020 | 0.32 |
| ols126_gauss | XLV | 252 | 0.976 | 0.67 | 0.17 |
| ols126_gauss | XLY | 252 | 0.976 | 0.67 | 0.99 |
| ols126_t | XLB | 252 | 0.992 | 0.12 | 0.68 |
| ols126_t | XLC | 252 | 0.976 | 0.67 | 0.057 |
| ols126_t | XLE | 252 | 0.964 | 0.11 | 0.67 |
| ols126_t | XLF | 252 | 0.976 | 0.67 | 0.011 |
| ols126_t | XLI | 252 | 0.972 | 0.40 | 0.80 |
| ols126_t | XLK | 252 | 0.976 | 0.67 | 0.055 |
| ols126_t | XLP | 252 | 0.984 | 0.63 | 0.52 |
| ols126_t | XLRE | 252 | 0.964 | 0.11 | 0.60 |
| ols126_t | XLU | 252 | 0.972 | 0.40 | 0.23 |
| ols126_t | XLV | 252 | 0.992 | 0.12 | 0.38 |
| ols126_t | XLY | 252 | 0.984 | 0.63 | 0.97 |

## Composition breaks (SPEC 8.9, A2; no decisions)

Descriptive (amendment A2). Read each event's p-value against the share of ordinary (placebo) days on which the same test rejects at 5% for that sector; the percentile places the event's statistic among those days and is never a p-value.

| event | ticker | days before / after | shift in market loading | Wald F | p | BH p | placebo days rejecting at 5% | event percentile among placebo days |
|---|---|---|---|---|---|---|---|---|
| Select Sector capping rule | XLB | 1123 / 0 | outside the sample | - | - | - | 11% of 624 | - |
| Select Sector capping rule | XLC | 1123 / 0 | outside the sample | - | - | - | 55% of 624 | - |
| Select Sector capping rule | XLE | 1123 / 0 | outside the sample | - | - | - | 98% of 624 | - |
| GICS 2023 reclassification | XLF | 1123 / 0 | outside the sample | - | - | - | 81% of 624 | - |
| Select Sector capping rule | XLF | 1123 / 0 | outside the sample | - | - | - | 81% of 624 | - |
| GICS 2023 reclassification | XLI | 1123 / 0 | outside the sample | - | - | - | 57% of 624 | - |
| Select Sector capping rule | XLI | 1123 / 0 | outside the sample | - | - | - | 57% of 624 | - |
| GICS 2023 reclassification | XLK | 1123 / 0 | outside the sample | - | - | - | 59% of 624 | - |
| Select Sector capping rule | XLK | 1123 / 0 | outside the sample | - | - | - | 59% of 624 | - |
| GICS 2023 reclassification | XLP | 1123 / 0 | outside the sample | - | - | - | 100% of 624 | - |
| Select Sector capping rule | XLP | 1123 / 0 | outside the sample | - | - | - | 100% of 624 | - |
| Select Sector capping rule | XLRE | 1123 / 0 | outside the sample | - | - | - | 100% of 624 | - |
| Select Sector capping rule | XLU | 1123 / 0 | outside the sample | - | - | - | 90% of 624 | - |
| Select Sector capping rule | XLV | 1123 / 0 | outside the sample | - | - | - | 100% of 624 | - |
| GICS 2023 reclassification | XLY | 1123 / 0 | outside the sample | - | - | - | 100% of 624 | - |
| Select Sector capping rule | XLY | 1123 / 0 | outside the sample | - | - | - | 100% of 624 | - |

## Coherence check (SPEC 8.10)

| ticker | implied static CAPM beta | K = 1 CAPM beta | difference |
|---|---|---|---|
| XLB | 0.925 | 0.934 | -0.009 |
| XLC | 1.007 | 1.018 | -0.011 |
| XLE | 0.964 | 0.967 | -0.002 |
| XLF | 0.963 | 0.967 | -0.004 |
| XLI | 0.914 | 0.923 | -0.009 |
| XLK | 1.224 | 1.227 | -0.003 |
| XLP | 0.513 | 0.519 | -0.006 |
| XLRE | 0.730 | 0.714 | 0.016 |
| XLU | 0.488 | 0.480 | 0.008 |
| XLV | 0.691 | 0.701 | -0.011 |
| XLY | 1.097 | 1.092 | 0.005 |

