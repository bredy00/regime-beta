# Tables for experiment default

## Model selection (SPEC 8.1)

| sample | model | log L | BIC | BIC weight | certified | best hits | reliable | answer-stable | eligible | BIC choice | analysis | reason |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full | k1_independent | -30047.2 | 61264.2 | 0 | yes | 1 | yes | yes | yes | no |  |  |
| full | k1_shared | -29806.0 | 60774.1 | < 0.001 | yes | 1 | yes | yes | yes | no |  |  |
| full | k2_independent | -28897.4 | 60149.3 | < 0.001 | yes | 8 | yes | yes | yes | no |  |  |
| full | k2_shared | -28663.3 | 59665.9 | < 0.001 | yes | 8 | yes | yes | yes | no |  |  |
| full | k3_independent | -28088.0 | 59730.6 | < 0.001 | yes | 8 | yes | yes | yes | no |  |  |
| full | k3_shared | -27892.2 | 59316.2 | 1.0 | yes | 8 | yes | yes | yes | yes | selected |  |
| full | k4_independent | -27599.4 | 59968.8 | 0 | yes | 1 | no | yes | no | no |  | unreliable: best_hits 1 |
| full | k4_shared | -27411.4 | 59562.4 | 0 | yes | 4 | yes | no | no | no |  | answer-unstable: spread 0.205 |
| train | k1_independent | -22732.5 | 46598.6 | < 0.001 | yes | 1 | yes | yes | yes | no |  |  |
| train | k1_shared | -22523.9 | 46174.0 | < 0.001 | yes | 1 | yes | yes | yes | no |  |  |
| train | k2_independent | -21895.5 | 46072.8 | < 0.001 | yes | 6 | yes | yes | yes | no |  |  |
| train | k2_shared | -21709.5 | 45686.0 | 1.0 | yes | 7 | yes | yes | yes | yes |  |  |
| train | k3_independent | -21265.7 | 45976.2 | < 0.001 | yes | 6 | yes | yes | yes | no | raised |  |
| train | k3_shared | -21098.8 | 45620.4 | 0 | yes | 4 | yes | no | no | no |  | answer-unstable: spread 0.183 |
| train | k4_independent | -20793.5 | 46209.5 | 0 | yes | 1 | no | no | no | no |  | unreliable: best_hits 1; answer-unstable: spread 0.131 |
| train | k4_shared | -20653.5 | 45900.2 | 0 | yes | 2 | no | yes | no | no |  | unreliable: best_hits 2 |

- full: `k3_shared` over `k2_shared` by 349.6 BIC points: very strong (Kass and Raftery 1995).
- train: `k2_shared` over `k3_independent` by 290.2 BIC points: very strong (Kass and Raftery 1995). The BIC minimum over all certified fits, `k3_shared`, is not eligible.

## Out-of-sample scores by candidate (SPEC 8.1, 8.11; no decisions)

Nats per test day: the candidates' train fits, frozen, scored on the test days as `hmm_frozen` is (SPEC 8.3).

| model | test days | mean conditional score | mean joint score |
|---|---|---|---|
| k1_independent | 416 | -13.116 | -18.292 |
| k1_shared | 416 | -13.042 | -18.226 |
| k2_independent | 416 | -12.904 | -18.072 |
| k2_shared | 416 | -12.843 | -18.029 |
| k3_independent | 416 | -12.714 | -17.913 |
| k3_shared | 416 | -12.479 | -17.731 |
| k4_independent | 416 | -12.689 | -17.930 |
| k4_shared | 416 | -12.477 | -17.730 |

## RQ1: k3_shared (SPEC 8.8, 8.11)

| family | ticker | statistic | estimate (se_rob) | se_obs | se_boot | p_dec | adjusted p | rejected | fragile | class | exclusion bound |
|---|---|---|---|---|---|---|---|---|---|---|---|
| primary | XLU | delta_capm | 0.18 (0.12) | 0.056 | 0.064 | 0.14 | 0.14 | no | no | inconclusive | 0.38 |
| primary | XLP | delta_capm | 0.277 (0.077) | 0.041 | 0.049 | 0.0019 | 0.0057 | yes | no | meaningful difference | 0.41 |
| primary | XLV | delta_capm | 0.195 (0.069) | 0.041 | 0.048 | 0.0060 | 0.012 | yes | no | meaningful difference | 0.31 |
| level | XLU | beta_capm_top | 0.53 (0.11) | 0.036 | 0.042 | < 0.001 | 0.0019 | yes | no |  | - |
| level | XLP | beta_capm_top | 0.501 (0.058) | 0.024 | 0.029 | < 0.001 | 0.0019 | yes | no |  | - |
| level | XLV | beta_capm_top | 0.653 (0.048) | 0.023 | 0.027 | < 0.001 | 0.0019 | yes | no |  | - |
| dispersion |  | log_dispersion | -0.53 (0.16) | 0.066 | 0.079 | 0.0015 | 0.0015 | yes | no |  | - |
| secondary | XLB | delta_capm | 0.158 (0.050) | 0.042 | 0.051 | 0.011 | 0.021 | yes | no | meaningful difference | 0.24 |
| secondary | XLC | delta_capm | 0.092 (0.052) | 0.036 | 0.043 | 0.085 | 0.11 | no | no | inconclusive | 0.18 |
| secondary | XLE | delta_capm | 0.72 (0.19) | 0.086 | 0.10 | 0.0013 | 0.010 | yes | no | meaningful difference | 1.0 |
| secondary | XLF | delta_capm | 0.235 (0.083) | 0.043 | 0.052 | 0.0064 | 0.016 | yes | no | meaningful difference | 0.37 |
| secondary | XLI | delta_capm | 0.034 (0.062) | 0.035 | 0.041 | 0.59 | 0.59 | no | no | inconclusive | 0.14 |
| secondary | XLK | delta_capm | -0.220 (0.068) | 0.036 | 0.044 | 0.0019 | 0.010 | yes | no | meaningful difference | 0.33 |
| secondary | XLP | delta_capm | 0.277 (0.077) | 0.041 | 0.049 | 0.0019 | 0.010 | yes | no | meaningful difference | 0.41 |
| secondary | XLRE | delta_capm | 0.234 (0.097) | 0.050 | 0.056 | 0.018 | 0.034 | yes | no | meaningful difference | 0.40 |
| secondary | XLU | delta_capm | 0.18 (0.12) | 0.056 | 0.064 | 0.14 | 0.16 | no | no | inconclusive | 0.38 |
| secondary | XLV | delta_capm | 0.195 (0.069) | 0.041 | 0.048 | 0.0060 | 0.016 | yes | no | meaningful difference | 0.31 |
| secondary | XLY | delta_capm | -0.119 (0.061) | 0.036 | 0.043 | 0.055 | 0.075 | yes | no | meaningful difference | 0.22 |
| secondary | XLB | delta_ff_mkt | 0.124 (0.039) | 0.040 | 0.049 | 0.021 | 0.035 | yes | no | meaningful difference | 0.20 |
| secondary | XLC | delta_ff_mkt | 0.041 (0.048) | 0.039 | 0.045 | 0.40 | 0.42 | no | no | inconclusive | 0.12 |
| secondary | XLE | delta_ff_mkt | 0.60 (0.10) | 0.072 | 0.087 | 0.0013 | 0.010 | yes | no | meaningful difference | 0.78 |
| secondary | XLF | delta_ff_mkt | 0.140 (0.033) | 0.030 | 0.036 | 0.0038 | 0.014 | yes | no | meaningful difference | 0.20 |
| secondary | XLI | delta_ff_mkt | 0.059 (0.038) | 0.031 | 0.036 | 0.12 | 0.15 | no | no | inconclusive | 0.12 |
| secondary | XLK | delta_ff_mkt | -0.104 (0.045) | 0.031 | 0.035 | 0.023 | 0.037 | yes | no | meaningful difference | 0.18 |
| secondary | XLP | delta_ff_mkt | 0.188 (0.066) | 0.041 | 0.048 | 0.0060 | 0.016 | yes | no | meaningful difference | 0.30 |
| secondary | XLRE | delta_ff_mkt | 0.187 (0.081) | 0.052 | 0.058 | 0.025 | 0.037 | yes | no | meaningful difference | 0.32 |
| secondary | XLU | delta_ff_mkt | 0.16 (0.11) | 0.059 | 0.069 | 0.14 | 0.16 | no | no | inconclusive | 0.35 |
| secondary | XLV | delta_ff_mkt | 0.185 (0.068) | 0.044 | 0.051 | 0.0086 | 0.019 | yes | no | meaningful difference | 0.30 |
| secondary | XLY | delta_ff_mkt | -0.172 (0.051) | 0.039 | 0.047 | 0.0038 | 0.014 | yes | no | meaningful difference | 0.26 |

## Sensitivity to K (SPEC 8.8; no decisions)

| model | eligible | BIC choice | analysis | family | ticker | statistic | estimate (se_rob) |
|---|---|---|---|---|---|---|---|
| k2_shared | yes | no | no | primary | XLU | delta_capm | 0.115 (0.084) |
| k2_shared | yes | no | no | primary | XLP | delta_capm | 0.284 (0.060) |
| k2_shared | yes | no | no | primary | XLV | delta_capm | 0.232 (0.056) |
| k2_shared | yes | no | no | level | XLU | beta_capm_top | 0.474 (0.072) |
| k2_shared | yes | no | no | level | XLP | beta_capm_top | 0.515 (0.036) |
| k2_shared | yes | no | no | level | XLV | beta_capm_top | 0.696 (0.031) |
| k2_shared | yes | no | no | dispersion |  | log_dispersion | -0.44 (0.12) |
| k2_shared | yes | no | no | secondary | XLB | delta_capm | 0.165 (0.033) |
| k2_shared | yes | no | no | secondary | XLC | delta_capm | 0.151 (0.047) |
| k2_shared | yes | no | no | secondary | XLE | delta_capm | 0.62 (0.16) |
| k2_shared | yes | no | no | secondary | XLF | delta_capm | 0.224 (0.057) |
| k2_shared | yes | no | no | secondary | XLI | delta_capm | 0.059 (0.038) |
| k2_shared | yes | no | no | secondary | XLK | delta_capm | -0.181 (0.057) |
| k2_shared | yes | no | no | secondary | XLP | delta_capm | 0.284 (0.060) |
| k2_shared | yes | no | no | secondary | XLRE | delta_capm | 0.154 (0.081) |
| k2_shared | yes | no | no | secondary | XLU | delta_capm | 0.115 (0.084) |
| k2_shared | yes | no | no | secondary | XLV | delta_capm | 0.232 (0.056) |
| k2_shared | yes | no | no | secondary | XLY | delta_capm | -0.115 (0.039) |
| k2_shared | yes | no | no | secondary | XLB | delta_ff_mkt | 0.143 (0.039) |
| k2_shared | yes | no | no | secondary | XLC | delta_ff_mkt | 0.055 (0.044) |
| k2_shared | yes | no | no | secondary | XLE | delta_ff_mkt | 0.57 (0.13) |
| k2_shared | yes | no | no | secondary | XLF | delta_ff_mkt | 0.145 (0.033) |
| k2_shared | yes | no | no | secondary | XLI | delta_ff_mkt | 0.090 (0.037) |
| k2_shared | yes | no | no | secondary | XLK | delta_ff_mkt | -0.098 (0.044) |
| k2_shared | yes | no | no | secondary | XLP | delta_ff_mkt | 0.246 (0.052) |
| k2_shared | yes | no | no | secondary | XLRE | delta_ff_mkt | 0.125 (0.073) |
| k2_shared | yes | no | no | secondary | XLU | delta_ff_mkt | 0.147 (0.084) |
| k2_shared | yes | no | no | secondary | XLV | delta_ff_mkt | 0.252 (0.055) |
| k2_shared | yes | no | no | secondary | XLY | delta_ff_mkt | -0.205 (0.036) |
| k3_shared | yes | yes | yes | primary | XLU | delta_capm | 0.18 (0.12) |
| k3_shared | yes | yes | yes | primary | XLP | delta_capm | 0.277 (0.077) |
| k3_shared | yes | yes | yes | primary | XLV | delta_capm | 0.195 (0.069) |
| k3_shared | yes | yes | yes | level | XLU | beta_capm_top | 0.53 (0.11) |
| k3_shared | yes | yes | yes | level | XLP | beta_capm_top | 0.501 (0.058) |
| k3_shared | yes | yes | yes | level | XLV | beta_capm_top | 0.653 (0.048) |
| k3_shared | yes | yes | yes | dispersion |  | log_dispersion | -0.53 (0.16) |
| k3_shared | yes | yes | yes | secondary | XLB | delta_capm | 0.158 (0.050) |
| k3_shared | yes | yes | yes | secondary | XLC | delta_capm | 0.092 (0.052) |
| k3_shared | yes | yes | yes | secondary | XLE | delta_capm | 0.72 (0.19) |
| k3_shared | yes | yes | yes | secondary | XLF | delta_capm | 0.235 (0.083) |
| k3_shared | yes | yes | yes | secondary | XLI | delta_capm | 0.034 (0.062) |
| k3_shared | yes | yes | yes | secondary | XLK | delta_capm | -0.220 (0.068) |
| k3_shared | yes | yes | yes | secondary | XLP | delta_capm | 0.277 (0.077) |
| k3_shared | yes | yes | yes | secondary | XLRE | delta_capm | 0.234 (0.097) |
| k3_shared | yes | yes | yes | secondary | XLU | delta_capm | 0.18 (0.12) |
| k3_shared | yes | yes | yes | secondary | XLV | delta_capm | 0.195 (0.069) |
| k3_shared | yes | yes | yes | secondary | XLY | delta_capm | -0.119 (0.061) |
| k3_shared | yes | yes | yes | secondary | XLB | delta_ff_mkt | 0.124 (0.039) |
| k3_shared | yes | yes | yes | secondary | XLC | delta_ff_mkt | 0.041 (0.048) |
| k3_shared | yes | yes | yes | secondary | XLE | delta_ff_mkt | 0.60 (0.10) |
| k3_shared | yes | yes | yes | secondary | XLF | delta_ff_mkt | 0.140 (0.033) |
| k3_shared | yes | yes | yes | secondary | XLI | delta_ff_mkt | 0.059 (0.038) |
| k3_shared | yes | yes | yes | secondary | XLK | delta_ff_mkt | -0.104 (0.045) |
| k3_shared | yes | yes | yes | secondary | XLP | delta_ff_mkt | 0.188 (0.066) |
| k3_shared | yes | yes | yes | secondary | XLRE | delta_ff_mkt | 0.187 (0.081) |
| k3_shared | yes | yes | yes | secondary | XLU | delta_ff_mkt | 0.16 (0.11) |
| k3_shared | yes | yes | yes | secondary | XLV | delta_ff_mkt | 0.185 (0.068) |
| k3_shared | yes | yes | yes | secondary | XLY | delta_ff_mkt | -0.172 (0.051) |
| k4_shared | no | no | no | primary | XLU | delta_capm | 0.35 (0.14) |
| k4_shared | no | no | no | primary | XLP | delta_capm | 0.52 (0.15) |
| k4_shared | no | no | no | primary | XLV | delta_capm | 0.31 (0.14) |
| k4_shared | no | no | no | level | XLU | beta_capm_top | 0.53 (0.11) |
| k4_shared | no | no | no | level | XLP | beta_capm_top | 0.501 (0.058) |
| k4_shared | no | no | no | level | XLV | beta_capm_top | 0.653 (0.048) |
| k4_shared | no | no | no | dispersion |  | log_dispersion | -0.91 (0.19) |
| k4_shared | no | no | no | secondary | XLB | delta_capm | 0.147 (0.069) |
| k4_shared | no | no | no | secondary | XLC | delta_capm | 0.279 (0.077) |
| k4_shared | no | no | no | secondary | XLE | delta_capm | 1.32 (0.27) |
| k4_shared | no | no | no | secondary | XLF | delta_capm | 0.35 (0.13) |
| k4_shared | no | no | no | secondary | XLI | delta_capm | -0.052 (0.078) |
| k4_shared | no | no | no | secondary | XLK | delta_capm | -0.45 (0.15) |
| k4_shared | no | no | no | secondary | XLP | delta_capm | 0.52 (0.15) |
| k4_shared | no | no | no | secondary | XLRE | delta_capm | 0.52 (0.15) |
| k4_shared | no | no | no | secondary | XLU | delta_capm | 0.35 (0.14) |
| k4_shared | no | no | no | secondary | XLV | delta_capm | 0.31 (0.14) |
| k4_shared | no | no | no | secondary | XLY | delta_capm | -0.051 (0.079) |
| k4_shared | no | no | no | secondary | XLB | delta_ff_mkt | -0.069 (0.064) |
| k4_shared | no | no | no | secondary | XLC | delta_ff_mkt | 0.147 (0.066) |
| k4_shared | no | no | no | secondary | XLE | delta_ff_mkt | 1.19 (0.22) |
| k4_shared | no | no | no | secondary | XLF | delta_ff_mkt | 0.138 (0.073) |
| k4_shared | no | no | no | secondary | XLI | delta_ff_mkt | -0.12 (0.11) |
| k4_shared | no | no | no | secondary | XLK | delta_ff_mkt | -0.097 (0.070) |
| k4_shared | no | no | no | secondary | XLP | delta_ff_mkt | 0.21 (0.13) |
| k4_shared | no | no | no | secondary | XLRE | delta_ff_mkt | 0.28 (0.11) |
| k4_shared | no | no | no | secondary | XLU | delta_ff_mkt | 0.24 (0.14) |
| k4_shared | no | no | no | secondary | XLV | delta_ff_mkt | 0.12 (0.12) |
| k4_shared | no | no | no | secondary | XLY | delta_ff_mkt | -0.231 (0.079) |

## RQ3: forecast comparisons (SPEC 8.5, 8.11)

| family | A | B | n | mean difference | p EWC | p SB | p decision | Holm p | top-5 share | p without episodes |
|---|---|---|---|---|---|---|---|---|---|---|
| primary | hmm_rolling | ols126_t | 416 | -0.723 | < 0.001 | < 0.001 | < 0.001 | < 0.001 | 0.08 | < 0.001 |
| primary | hmm_rolling | static_rolling | 416 | 0.776 | < 0.001 | < 0.001 | < 0.001 | < 0.001 | 0.08 | < 0.001 |
| secondary | hmm_frozen | hmm_rolling | 416 | -0.800 | < 0.001 | < 0.001 | < 0.001 | - | 0.09 | < 0.001 |
| secondary | hmm_frozen | static_rolling | 416 | -0.025 | 0.85 | 0.84 | 0.85 | - | 0.36 | 0.67 |
| secondary | hmm_frozen | ols126_gauss | 416 | -1.384 | < 0.001 | < 0.001 | < 0.001 | - | -0.00 | < 0.001 |
| secondary | hmm_frozen | ols126_t | 416 | -1.524 | < 0.001 | < 0.001 | < 0.001 | - | 0.05 | < 0.001 |
| secondary | hmm_rolling | ols126_gauss | 416 | -0.583 | 0.0069 | < 0.001 | 0.0069 | - | -0.11 | 0.0095 |
| secondary | static_rolling | ols126_gauss | 416 | -1.359 | < 0.001 | < 0.001 | < 0.001 | - | 0.00 | < 0.001 |
| secondary | static_rolling | ols126_t | 416 | -1.499 | < 0.001 | < 0.001 | < 0.001 | - | 0.05 | < 0.001 |
| secondary | ols126_gauss | ols126_t | 416 | -0.140 | 0.069 | 0.043 | 0.069 | - | 0.85 | 0.063 |

## Calibration (SPEC 8.6; no decisions)

| forecaster | ticker | n | coverage | p Kupiec | p Ljung-Box |
|---|---|---|---|---|---|
| hmm_frozen | XLB | 416 | 0.938 | < 0.001 | 0.072 |
| hmm_frozen | XLC | 416 | 0.930 | < 0.001 | < 0.001 |
| hmm_frozen | XLE | 416 | 0.942 | < 0.001 | 0.14 |
| hmm_frozen | XLF | 416 | 0.880 | < 0.001 | < 0.001 |
| hmm_frozen | XLI | 416 | 0.901 | < 0.001 | < 0.001 |
| hmm_frozen | XLK | 416 | 0.873 | < 0.001 | < 0.001 |
| hmm_frozen | XLP | 416 | 0.894 | < 0.001 | 0.016 |
| hmm_frozen | XLRE | 416 | 0.971 | 0.23 | < 0.001 |
| hmm_frozen | XLU | 416 | 0.978 | 0.81 | 0.49 |
| hmm_frozen | XLV | 416 | 0.877 | < 0.001 | 0.013 |
| hmm_frozen | XLY | 416 | 0.957 | 0.0033 | 0.36 |
| hmm_rolling | XLB | 416 | 0.940 | < 0.001 | 0.13 |
| hmm_rolling | XLC | 416 | 0.959 | 0.0076 | < 0.001 |
| hmm_rolling | XLE | 416 | 0.952 | < 0.001 | 0.10 |
| hmm_rolling | XLF | 416 | 0.897 | < 0.001 | < 0.001 |
| hmm_rolling | XLI | 416 | 0.921 | < 0.001 | < 0.001 |
| hmm_rolling | XLK | 416 | 0.901 | < 0.001 | < 0.001 |
| hmm_rolling | XLP | 416 | 0.942 | < 0.001 | 0.0084 |
| hmm_rolling | XLRE | 416 | 0.978 | 0.81 | 0.0044 |
| hmm_rolling | XLU | 416 | 0.974 | 0.37 | 0.64 |
| hmm_rolling | XLV | 416 | 0.935 | < 0.001 | 0.015 |
| hmm_rolling | XLY | 416 | 0.964 | 0.035 | 0.56 |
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
| XLB | 0.874 | 0.894 | -0.020 |
| XLC | 0.953 | 0.985 | -0.032 |
| XLE | 0.770 | 0.815 | -0.045 |
| XLF | 0.894 | 0.914 | -0.019 |
| XLI | 0.894 | 0.907 | -0.013 |
| XLK | 1.277 | 1.266 | 0.010 |
| XLP | 0.418 | 0.443 | -0.025 |
| XLRE | 0.692 | 0.683 | 0.009 |
| XLU | 0.455 | 0.446 | 0.009 |
| XLV | 0.607 | 0.635 | -0.028 |
| XLY | 1.137 | 1.131 | 0.005 |

