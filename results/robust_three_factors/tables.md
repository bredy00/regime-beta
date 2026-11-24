# Tables for experiment robust_three_factors

## Model selection (SPEC 8.1)

| sample | model | log L | BIC | BIC weight | certified | best hits | reliable | answer-stable | eligible | BIC choice | analysis | reason |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full | k1_independent | -27922.6 | 56764.2 | < 0.001 | yes | 1 | yes | yes | yes | no |  |  |
| full | k1_shared | -27825.7 | 56562.9 | < 0.001 | yes | 1 | yes | yes | yes | no |  |  |
| full | k2_independent | -27172.3 | 56197.8 | < 0.001 | yes | 8 | yes | yes | yes | no |  |  |
| full | k2_shared | -27035.0 | 55908.1 | < 0.001 | yes | 8 | yes | yes | yes | no |  |  |
| full | k3_independent | -26565.7 | 55934.2 | < 0.001 | yes | 8 | yes | yes | yes | no |  |  |
| full | k3_shared | -26472.7 | 55725.3 | 1.0 | yes | 6 | yes | yes | yes | yes | selected |  |
| full | k4_independent | -26166.9 | 56101.2 | < 0.001 | yes | 3 | yes | yes | yes | no |  |  |
| full | k4_shared | -26096.1 | 55929.2 | 0 | yes | 1 | no | yes | no | no |  | unreliable: best_hits 1 |
| train | k1_independent | -21457.9 | 43806.4 | < 0.001 | yes | 1 | yes | yes | yes | no |  |  |
| train | k1_shared | -21303.6 | 43490.4 | < 0.001 | yes | 1 | yes | yes | yes | no |  |  |
| train | k2_independent | -20868.9 | 43533.7 | < 0.001 | yes | 8 | yes | yes | yes | no |  |  |
| train | k2_shared | -20751.4 | 43284.1 | 1.0 | yes | 6 | yes | yes | yes | yes |  |  |
| train | k3_independent | -20361.4 | 43439.0 | < 0.001 | yes | 5 | yes | yes | yes | no | raised |  |
| train | k3_shared | -20281.6 | 43257.2 | 0 | yes | 5 | yes | no | no | no |  | answer-unstable: spread 0.227 |
| train | k4_independent | -19974.6 | 43600.1 | 0 | yes | 2 | no | yes | no | no |  | unreliable: best_hits 2 |
| train | k4_shared | -19897.5 | 43416.5 | 0 | yes | 3 | yes | no | no | no |  | answer-unstable: spread 0.215 |

- full: `k3_shared` over `k2_shared` by 182.8 BIC points: very strong (Kass and Raftery 1995).
- train: `k2_shared` over `k3_independent` by 154.8 BIC points: very strong (Kass and Raftery 1995). The BIC minimum over all certified fits, `k3_shared`, is not eligible.

## Out-of-sample scores by candidate (SPEC 8.1, 8.11; no decisions)

Nats per test day: the candidates' train fits, frozen, scored on the test days as `hmm_frozen` is (SPEC 8.3).

| model | test days | mean conditional score | mean joint score |
|---|---|---|---|
| k1_independent | 416 | -12.725 | -16.012 |
| k1_shared | 416 | -12.892 | -16.214 |
| k2_independent | 416 | -12.865 | -16.079 |
| k2_shared | 416 | -12.608 | -16.006 |
| k3_independent | 416 | -12.630 | -15.918 |
| k3_shared | 416 | -12.712 | -16.023 |
| k4_independent | 416 | -12.585 | -15.834 |
| k4_shared | 416 | -12.657 | -15.931 |

## RQ1: k3_shared (SPEC 8.8, 8.11)

| family | ticker | statistic | estimate (se_rob) | se_obs | se_boot | p_dec | adjusted p | rejected | fragile | class | exclusion bound |
|---|---|---|---|---|---|---|---|---|---|---|---|
| primary | XLU | delta_capm | 0.244 (0.094) | 0.052 | 0.059 | 0.012 | 0.012 | yes | no | meaningful difference | 0.40 |
| primary | XLP | delta_capm | 0.311 (0.069) | 0.039 | 0.045 | 0.0017 | 0.0052 | yes | no | meaningful difference | 0.43 |
| primary | XLV | delta_capm | 0.212 (0.061) | 0.039 | 0.045 | 0.0017 | 0.0052 | yes | no | meaningful difference | 0.31 |
| level | XLU | beta_capm_top | 0.572 (0.079) | 0.029 | 0.036 | 0.0017 | 0.0052 | yes | no |  | - |
| level | XLP | beta_capm_top | 0.510 (0.044) | 0.019 | 0.023 | 0.0017 | 0.0052 | yes | no |  | - |
| level | XLV | beta_capm_top | 0.648 (0.036) | 0.018 | 0.022 | 0.0017 | 0.0052 | yes | no |  | - |
| dispersion |  | log_dispersion | -0.58 (0.13) | 0.058 | 0.067 | 0.0017 | 0.0017 | yes | no |  | - |
| secondary | XLB | delta_capm | 0.180 (0.039) | 0.040 | 0.046 | 0.0017 | 0.0035 | yes | yes | meaningful difference | 0.26 |
| secondary | XLC | delta_capm | 0.148 (0.052) | 0.035 | 0.042 | 0.0056 | 0.0083 | yes | no | meaningful difference | 0.23 |
| secondary | XLE | delta_capm | 0.69 (0.15) | 0.077 | 0.088 | 0.0017 | 0.0035 | yes | no | meaningful difference | 0.95 |
| secondary | XLF | delta_capm | 0.254 (0.066) | 0.038 | 0.042 | 0.0017 | 0.0035 | yes | no | meaningful difference | 0.36 |
| secondary | XLI | delta_capm | 0.038 (0.046) | 0.031 | 0.037 | 0.41 | 0.41 | no | no | inconclusive | 0.11 |
| secondary | XLK | delta_capm | -0.236 (0.062) | 0.035 | 0.040 | 0.0017 | 0.0035 | yes | no | meaningful difference | 0.34 |
| secondary | XLP | delta_capm | 0.311 (0.069) | 0.039 | 0.045 | 0.0017 | 0.0035 | yes | no | meaningful difference | 0.43 |
| secondary | XLRE | delta_capm | 0.291 (0.084) | 0.048 | 0.056 | 0.0017 | 0.0035 | yes | no | meaningful difference | 0.43 |
| secondary | XLU | delta_capm | 0.244 (0.094) | 0.052 | 0.059 | 0.012 | 0.015 | yes | no | meaningful difference | 0.40 |
| secondary | XLV | delta_capm | 0.212 (0.061) | 0.039 | 0.045 | 0.0017 | 0.0035 | yes | no | meaningful difference | 0.31 |
| secondary | XLY | delta_capm | -0.098 (0.048) | 0.035 | 0.040 | 0.045 | 0.048 | yes | no | meaningful difference | 0.18 |
| secondary | XLB | delta_ff_mkt | 0.182 (0.032) | 0.038 | 0.044 | 0.0035 | 0.0059 | yes | no | meaningful difference | 0.25 |
| secondary | XLC | delta_ff_mkt | 0.116 (0.056) | 0.038 | 0.046 | 0.041 | 0.046 | yes | no | meaningful difference | 0.21 |
| secondary | XLE | delta_ff_mkt | 0.626 (0.095) | 0.069 | 0.082 | 0.0017 | 0.0035 | yes | no | meaningful difference | 0.78 |
| secondary | XLF | delta_ff_mkt | 0.199 (0.042) | 0.029 | 0.030 | 0.0017 | 0.0035 | yes | no | meaningful difference | 0.27 |
| secondary | XLI | delta_ff_mkt | 0.074 (0.034) | 0.030 | 0.035 | 0.038 | 0.044 | yes | no | meaningful difference | 0.13 |
| secondary | XLK | delta_ff_mkt | -0.203 (0.055) | 0.032 | 0.035 | 0.0017 | 0.0035 | yes | no | meaningful difference | 0.29 |
| secondary | XLP | delta_ff_mkt | 0.304 (0.059) | 0.041 | 0.046 | 0.0017 | 0.0035 | yes | no | meaningful difference | 0.40 |
| secondary | XLRE | delta_ff_mkt | 0.266 (0.074) | 0.049 | 0.058 | 0.0052 | 0.0082 | yes | no | meaningful difference | 0.39 |
| secondary | XLU | delta_ff_mkt | 0.229 (0.086) | 0.055 | 0.060 | 0.0099 | 0.014 | yes | no | meaningful difference | 0.37 |
| secondary | XLV | delta_ff_mkt | 0.252 (0.061) | 0.043 | 0.050 | 0.0035 | 0.0059 | yes | no | meaningful difference | 0.35 |
| secondary | XLY | delta_ff_mkt | -0.108 (0.042) | 0.038 | 0.043 | 0.021 | 0.025 | yes | no | meaningful difference | 0.18 |

## Sensitivity to K (SPEC 8.8; no decisions)

| model | eligible | BIC choice | analysis | family | ticker | statistic | estimate (se_rob) |
|---|---|---|---|---|---|---|---|
| k2_shared | yes | no | no | primary | XLU | delta_capm | 0.151 (0.085) |
| k2_shared | yes | no | no | primary | XLP | delta_capm | 0.309 (0.063) |
| k2_shared | yes | no | no | primary | XLV | delta_capm | 0.254 (0.057) |
| k2_shared | yes | no | no | level | XLU | beta_capm_top | 0.479 (0.068) |
| k2_shared | yes | no | no | level | XLP | beta_capm_top | 0.508 (0.034) |
| k2_shared | yes | no | no | level | XLV | beta_capm_top | 0.690 (0.029) |
| k2_shared | yes | no | no | dispersion |  | log_dispersion | -0.50 (0.11) |
| k2_shared | yes | no | no | secondary | XLB | delta_capm | 0.184 (0.035) |
| k2_shared | yes | no | no | secondary | XLC | delta_capm | 0.157 (0.048) |
| k2_shared | yes | no | no | secondary | XLE | delta_capm | 0.71 (0.14) |
| k2_shared | yes | no | no | secondary | XLF | delta_capm | 0.256 (0.057) |
| k2_shared | yes | no | no | secondary | XLI | delta_capm | 0.068 (0.038) |
| k2_shared | yes | no | no | secondary | XLK | delta_capm | -0.214 (0.060) |
| k2_shared | yes | no | no | secondary | XLP | delta_capm | 0.309 (0.063) |
| k2_shared | yes | no | no | secondary | XLRE | delta_capm | 0.189 (0.086) |
| k2_shared | yes | no | no | secondary | XLU | delta_capm | 0.151 (0.085) |
| k2_shared | yes | no | no | secondary | XLV | delta_capm | 0.254 (0.057) |
| k2_shared | yes | no | no | secondary | XLY | delta_capm | -0.123 (0.040) |
| k2_shared | yes | no | no | secondary | XLB | delta_ff_mkt | 0.183 (0.031) |
| k2_shared | yes | no | no | secondary | XLC | delta_ff_mkt | 0.118 (0.054) |
| k2_shared | yes | no | no | secondary | XLE | delta_ff_mkt | 0.641 (0.094) |
| k2_shared | yes | no | no | secondary | XLF | delta_ff_mkt | 0.203 (0.041) |
| k2_shared | yes | no | no | secondary | XLI | delta_ff_mkt | 0.098 (0.035) |
| k2_shared | yes | no | no | secondary | XLK | delta_ff_mkt | -0.182 (0.055) |
| k2_shared | yes | no | no | secondary | XLP | delta_ff_mkt | 0.300 (0.055) |
| k2_shared | yes | no | no | secondary | XLRE | delta_ff_mkt | 0.157 (0.079) |
| k2_shared | yes | no | no | secondary | XLU | delta_ff_mkt | 0.127 (0.083) |
| k2_shared | yes | no | no | secondary | XLV | delta_ff_mkt | 0.280 (0.058) |
| k2_shared | yes | no | no | secondary | XLY | delta_ff_mkt | -0.126 (0.038) |
| k3_shared | yes | yes | yes | primary | XLU | delta_capm | 0.244 (0.094) |
| k3_shared | yes | yes | yes | primary | XLP | delta_capm | 0.311 (0.069) |
| k3_shared | yes | yes | yes | primary | XLV | delta_capm | 0.212 (0.061) |
| k3_shared | yes | yes | yes | level | XLU | beta_capm_top | 0.572 (0.079) |
| k3_shared | yes | yes | yes | level | XLP | beta_capm_top | 0.510 (0.044) |
| k3_shared | yes | yes | yes | level | XLV | beta_capm_top | 0.648 (0.036) |
| k3_shared | yes | yes | yes | dispersion |  | log_dispersion | -0.58 (0.13) |
| k3_shared | yes | yes | yes | secondary | XLB | delta_capm | 0.180 (0.039) |
| k3_shared | yes | yes | yes | secondary | XLC | delta_capm | 0.148 (0.052) |
| k3_shared | yes | yes | yes | secondary | XLE | delta_capm | 0.69 (0.15) |
| k3_shared | yes | yes | yes | secondary | XLF | delta_capm | 0.254 (0.066) |
| k3_shared | yes | yes | yes | secondary | XLI | delta_capm | 0.038 (0.046) |
| k3_shared | yes | yes | yes | secondary | XLK | delta_capm | -0.236 (0.062) |
| k3_shared | yes | yes | yes | secondary | XLP | delta_capm | 0.311 (0.069) |
| k3_shared | yes | yes | yes | secondary | XLRE | delta_capm | 0.291 (0.084) |
| k3_shared | yes | yes | yes | secondary | XLU | delta_capm | 0.244 (0.094) |
| k3_shared | yes | yes | yes | secondary | XLV | delta_capm | 0.212 (0.061) |
| k3_shared | yes | yes | yes | secondary | XLY | delta_capm | -0.098 (0.048) |
| k3_shared | yes | yes | yes | secondary | XLB | delta_ff_mkt | 0.182 (0.032) |
| k3_shared | yes | yes | yes | secondary | XLC | delta_ff_mkt | 0.116 (0.056) |
| k3_shared | yes | yes | yes | secondary | XLE | delta_ff_mkt | 0.626 (0.095) |
| k3_shared | yes | yes | yes | secondary | XLF | delta_ff_mkt | 0.199 (0.042) |
| k3_shared | yes | yes | yes | secondary | XLI | delta_ff_mkt | 0.074 (0.034) |
| k3_shared | yes | yes | yes | secondary | XLK | delta_ff_mkt | -0.203 (0.055) |
| k3_shared | yes | yes | yes | secondary | XLP | delta_ff_mkt | 0.304 (0.059) |
| k3_shared | yes | yes | yes | secondary | XLRE | delta_ff_mkt | 0.266 (0.074) |
| k3_shared | yes | yes | yes | secondary | XLU | delta_ff_mkt | 0.229 (0.086) |
| k3_shared | yes | yes | yes | secondary | XLV | delta_ff_mkt | 0.252 (0.061) |
| k3_shared | yes | yes | yes | secondary | XLY | delta_ff_mkt | -0.108 (0.042) |
| k4_shared | no | no | no | primary | XLU | delta_capm | 0.29 (0.12) |
| k4_shared | no | no | no | primary | XLP | delta_capm | 0.330 (0.079) |
| k4_shared | no | no | no | primary | XLV | delta_capm | 0.218 (0.068) |
| k4_shared | no | no | no | level | XLU | beta_capm_top | 0.63 (0.11) |
| k4_shared | no | no | no | level | XLP | beta_capm_top | 0.530 (0.060) |
| k4_shared | no | no | no | level | XLV | beta_capm_top | 0.656 (0.048) |
| k4_shared | no | no | no | dispersion |  | log_dispersion | -0.58 (0.21) |
| k4_shared | no | no | no | secondary | XLB | delta_capm | 0.177 (0.045) |
| k4_shared | no | no | no | secondary | XLC | delta_capm | 0.196 (0.060) |
| k4_shared | no | no | no | secondary | XLE | delta_capm | 0.52 (0.17) |
| k4_shared | no | no | no | secondary | XLF | delta_capm | 0.234 (0.068) |
| k4_shared | no | no | no | secondary | XLI | delta_capm | 0.011 (0.052) |
| k4_shared | no | no | no | secondary | XLK | delta_capm | -0.225 (0.063) |
| k4_shared | no | no | no | secondary | XLP | delta_capm | 0.330 (0.079) |
| k4_shared | no | no | no | secondary | XLRE | delta_capm | 0.326 (0.091) |
| k4_shared | no | no | no | secondary | XLU | delta_capm | 0.29 (0.12) |
| k4_shared | no | no | no | secondary | XLV | delta_capm | 0.218 (0.068) |
| k4_shared | no | no | no | secondary | XLY | delta_capm | -0.041 (0.063) |
| k4_shared | no | no | no | secondary | XLB | delta_ff_mkt | 0.218 (0.037) |
| k4_shared | no | no | no | secondary | XLC | delta_ff_mkt | 0.109 (0.057) |
| k4_shared | no | no | no | secondary | XLE | delta_ff_mkt | 0.634 (0.098) |
| k4_shared | no | no | no | secondary | XLF | delta_ff_mkt | 0.209 (0.046) |
| k4_shared | no | no | no | secondary | XLI | delta_ff_mkt | 0.073 (0.039) |
| k4_shared | no | no | no | secondary | XLK | delta_ff_mkt | -0.239 (0.055) |
| k4_shared | no | no | no | secondary | XLP | delta_ff_mkt | 0.327 (0.067) |
| k4_shared | no | no | no | secondary | XLRE | delta_ff_mkt | 0.328 (0.076) |
| k4_shared | no | no | no | secondary | XLU | delta_ff_mkt | 0.313 (0.095) |
| k4_shared | no | no | no | secondary | XLV | delta_ff_mkt | 0.270 (0.065) |
| k4_shared | no | no | no | secondary | XLY | delta_ff_mkt | -0.103 (0.046) |

## RQ3: forecast comparisons (SPEC 8.5, 8.11)

| family | A | B | n | mean difference | p EWC | p SB | p decision | Holm p | top-5 share | p without episodes |
|---|---|---|---|---|---|---|---|---|---|---|
| primary | hmm_rolling | ols126_t | 416 | -0.592 | < 0.001 | < 0.001 | < 0.001 | < 0.001 | 0.08 | < 0.001 |
| primary | hmm_rolling | static_rolling | 416 | 0.370 | < 0.001 | < 0.001 | < 0.001 | < 0.001 | 0.13 | 0.0012 |
| secondary | hmm_frozen | hmm_rolling | 416 | -0.612 | < 0.001 | < 0.001 | < 0.001 | - | 0.12 | < 0.001 |
| secondary | hmm_frozen | static_rolling | 416 | -0.242 | 0.032 | 0.0072 | 0.032 | - | 0.19 | 0.015 |
| secondary | hmm_frozen | ols126_gauss | 416 | -1.037 | < 0.001 | < 0.001 | < 0.001 | - | 0.00 | < 0.001 |
| secondary | hmm_frozen | ols126_t | 416 | -1.204 | < 0.001 | < 0.001 | < 0.001 | - | 0.06 | < 0.001 |
| secondary | hmm_rolling | ols126_gauss | 416 | -0.425 | 0.021 | 0.0037 | 0.021 | - | -0.04 | 0.025 |
| secondary | static_rolling | ols126_gauss | 416 | -0.796 | < 0.001 | < 0.001 | < 0.001 | - | -0.02 | 0.0011 |
| secondary | static_rolling | ols126_t | 416 | -0.963 | < 0.001 | < 0.001 | < 0.001 | - | 0.06 | < 0.001 |
| secondary | ols126_gauss | ols126_t | 416 | -0.167 | 0.021 | 0.014 | 0.021 | - | 0.65 | 0.017 |

## Calibration (SPEC 8.6; no decisions)

| forecaster | ticker | n | coverage | p Kupiec | p Ljung-Box |
|---|---|---|---|---|---|
| hmm_frozen | XLB | 416 | 0.940 | < 0.001 | 0.10 |
| hmm_frozen | XLC | 416 | 0.954 | 0.0013 | < 0.001 |
| hmm_frozen | XLE | 416 | 0.962 | 0.017 | 0.0061 |
| hmm_frozen | XLF | 416 | 0.899 | < 0.001 | < 0.001 |
| hmm_frozen | XLI | 416 | 0.921 | < 0.001 | < 0.001 |
| hmm_frozen | XLK | 416 | 0.875 | < 0.001 | < 0.001 |
| hmm_frozen | XLP | 416 | 0.875 | < 0.001 | 0.019 |
| hmm_frozen | XLRE | 416 | 0.971 | 0.23 | < 0.001 |
| hmm_frozen | XLU | 416 | 0.988 | 0.21 | 0.46 |
| hmm_frozen | XLV | 416 | 0.868 | < 0.001 | 0.022 |
| hmm_frozen | XLY | 416 | 0.952 | < 0.001 | 0.52 |
| hmm_rolling | XLB | 416 | 0.942 | < 0.001 | 0.19 |
| hmm_rolling | XLC | 416 | 0.964 | 0.035 | < 0.001 |
| hmm_rolling | XLE | 416 | 0.959 | 0.0076 | 0.014 |
| hmm_rolling | XLF | 416 | 0.918 | < 0.001 | < 0.001 |
| hmm_rolling | XLI | 416 | 0.928 | < 0.001 | < 0.001 |
| hmm_rolling | XLK | 416 | 0.894 | < 0.001 | < 0.001 |
| hmm_rolling | XLP | 416 | 0.923 | < 0.001 | 0.15 |
| hmm_rolling | XLRE | 416 | 0.976 | 0.57 | 0.0041 |
| hmm_rolling | XLU | 416 | 0.978 | 0.81 | 0.54 |
| hmm_rolling | XLV | 416 | 0.911 | < 0.001 | 0.14 |
| hmm_rolling | XLY | 416 | 0.959 | 0.0076 | 0.71 |
| static_rolling | XLB | 416 | 0.962 | 0.017 | 0.11 |
| static_rolling | XLC | 416 | 0.969 | 0.13 | < 0.001 |
| static_rolling | XLE | 416 | 0.964 | 0.035 | 0.025 |
| static_rolling | XLF | 416 | 0.925 | < 0.001 | < 0.001 |
| static_rolling | XLI | 416 | 0.947 | < 0.001 | < 0.001 |
| static_rolling | XLK | 416 | 0.892 | < 0.001 | < 0.001 |
| static_rolling | XLP | 416 | 0.918 | < 0.001 | 0.056 |
| static_rolling | XLRE | 416 | 0.993 | 0.032 | < 0.001 |
| static_rolling | XLU | 416 | 0.988 | 0.21 | 0.26 |
| static_rolling | XLV | 416 | 0.913 | < 0.001 | 0.064 |
| static_rolling | XLY | 416 | 0.959 | 0.0076 | 0.76 |
| ols126_gauss | XLB | 416 | 0.959 | 0.0076 | 0.070 |
| ols126_gauss | XLC | 416 | 0.959 | 0.0076 | 0.32 |
| ols126_gauss | XLE | 416 | 0.959 | 0.0076 | 0.16 |
| ols126_gauss | XLF | 416 | 0.935 | < 0.001 | 0.76 |
| ols126_gauss | XLI | 416 | 0.957 | 0.0033 | 0.032 |
| ols126_gauss | XLK | 416 | 0.950 | < 0.001 | 0.016 |
| ols126_gauss | XLP | 416 | 0.964 | 0.035 | 0.18 |
| ols126_gauss | XLRE | 416 | 0.974 | 0.37 | 0.072 |
| ols126_gauss | XLU | 416 | 0.966 | 0.070 | 0.94 |
| ols126_gauss | XLV | 416 | 0.957 | 0.0033 | 0.18 |
| ols126_gauss | XLY | 416 | 0.964 | 0.035 | 0.61 |
| ols126_t | XLB | 416 | 0.971 | 0.23 | 0.053 |
| ols126_t | XLC | 416 | 0.974 | 0.37 | 0.20 |
| ols126_t | XLE | 416 | 0.969 | 0.13 | 0.32 |
| ols126_t | XLF | 416 | 0.952 | < 0.001 | 0.75 |
| ols126_t | XLI | 416 | 0.969 | 0.13 | 0.0032 |
| ols126_t | XLK | 416 | 0.962 | 0.017 | 0.0078 |
| ols126_t | XLP | 416 | 0.976 | 0.57 | 0.0077 |
| ols126_t | XLRE | 416 | 0.988 | 0.21 | 0.022 |
| ols126_t | XLU | 416 | 0.974 | 0.37 | 0.85 |
| ols126_t | XLV | 416 | 0.966 | 0.070 | 0.10 |
| ols126_t | XLY | 416 | 0.971 | 0.23 | 0.59 |

## Composition breaks (SPEC 8.9, A2; no decisions)

Descriptive (amendment A2). Read each event's p-value against the share of ordinary (placebo) days on which the same test rejects at 5% for that sector; the percentile places the event's statistic among those days and is never a p-value.

| event | ticker | days before / after | shift in market loading | Wald F | p | BH p | placebo days rejecting at 5% | event percentile among placebo days |
|---|---|---|---|---|---|---|---|---|
| Select Sector capping rule | XLB | 1503 / 486 | -0.089 | 3.05 | 0.016 | 0.022 | 13% of 984 | 0.873 |
| Select Sector capping rule | XLC | 1503 / 486 | -0.211 | 5.84 | < 0.001 | < 0.001 | 35% of 984 | 0.977 |
| Select Sector capping rule | XLE | 1503 / 486 | -0.443 | 8.51 | < 0.001 | < 0.001 | 97% of 984 | 0.778 |
| GICS 2023 reclassification | XLF | 1123 / 866 | -0.215 | 11.10 | < 0.001 | < 0.001 | 97% of 984 | 1.000 |
| Select Sector capping rule | XLF | 1503 / 486 | 0.094 | 4.07 | 0.0027 | 0.0050 | 97% of 984 | 0.173 |
| GICS 2023 reclassification | XLI | 1123 / 866 | -0.142 | 4.07 | 0.0027 | 0.0034 | 59% of 984 | 0.638 |
| Select Sector capping rule | XLI | 1503 / 486 | 0.109 | 1.14 | 0.33 | 0.33 | 59% of 984 | 0.296 |
| GICS 2023 reclassification | XLK | 1123 / 866 | 0.055 | 7.43 | < 0.001 | < 0.001 | 83% of 984 | 0.901 |
| Select Sector capping rule | XLK | 1503 / 486 | 0.074 | 1.91 | 0.11 | 0.12 | 83% of 984 | 0.068 |
| GICS 2023 reclassification | XLP | 1123 / 866 | -0.121 | 3.93 | 0.0035 | 0.0035 | 41% of 984 | 0.970 |
| Select Sector capping rule | XLP | 1503 / 486 | -0.249 | 7.24 | < 0.001 | < 0.001 | 41% of 984 | 1.000 |
| Select Sector capping rule | XLRE | 1503 / 486 | -0.229 | 14.66 | < 0.001 | < 0.001 | 89% of 984 | 0.785 |
| Select Sector capping rule | XLU | 1503 / 486 | -0.129 | 3.12 | 0.014 | 0.022 | 89% of 984 | 0.147 |
| Select Sector capping rule | XLV | 1503 / 486 | -0.271 | 14.60 | < 0.001 | < 0.001 | 91% of 984 | 0.740 |
| GICS 2023 reclassification | XLY | 1123 / 866 | 0.210 | 7.02 | < 0.001 | < 0.001 | 30% of 984 | 1.000 |
| Select Sector capping rule | XLY | 1503 / 486 | -0.087 | 2.89 | 0.021 | 0.026 | 30% of 984 | 0.790 |

## Coherence check (SPEC 8.10)

| ticker | implied static CAPM beta | K = 1 CAPM beta | difference |
|---|---|---|---|
| XLB | 0.878 | 0.889 | -0.011 |
| XLC | 0.963 | 0.981 | -0.018 |
| XLE | 0.751 | 0.805 | -0.054 |
| XLF | 0.887 | 0.904 | -0.017 |
| XLI | 0.880 | 0.903 | -0.023 |
| XLK | 1.275 | 1.275 | 0.000 |
| XLP | 0.417 | 0.433 | -0.016 |
| XLRE | 0.737 | 0.677 | 0.060 |
| XLU | 0.499 | 0.441 | 0.057 |
| XLV | 0.584 | 0.626 | -0.042 |
| XLY | 1.152 | 1.134 | 0.018 |

