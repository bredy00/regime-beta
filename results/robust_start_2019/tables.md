# Tables for experiment robust_start_2019

## Model selection (SPEC 8.1)

| sample | model | log L | BIC | BIC weight | certified | best hits | reliable | answer-stable | eligible | BIC choice | analysis | reason |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full | k1_independent | -29055.9 | 59276.4 | 0 | yes | 1 | yes | yes | yes | no |  |  |
| full | k1_shared | -28819.7 | 58796.7 | < 0.001 | yes | 1 | yes | yes | yes | no |  |  |
| full | k2_independent | -27950.2 | 58245.0 | < 0.001 | yes | 8 | yes | yes | yes | no |  |  |
| full | k2_shared | -27725.5 | 57780.5 | < 0.001 | yes | 8 | yes | yes | yes | no |  |  |
| full | k3_independent | -27213.3 | 57966.2 | < 0.001 | yes | 3 | yes | yes | yes | no |  |  |
| full | k3_shared | -27017.8 | 57552.6 | 1.0 | yes | 3 | yes | yes | yes | yes | selected |  |
| full | k4_independent | -26725.0 | 58199.7 | 0 | yes | 1 | no | yes | no | no |  | unreliable: best_hits 1 |
| full | k4_shared | -26537.0 | 57793.5 | 0 | yes | 1 | no | no | no | no |  | unreliable: best_hits 1; answer-unstable: spread 0.171 |
| train | k1_independent | -21763.5 | 44654.2 | < 0.001 | yes | 1 | yes | yes | yes | no |  |  |
| train | k1_shared | -21560.8 | 44241.5 | < 0.001 | yes | 1 | yes | yes | yes | no |  |  |
| train | k2_independent | -21022.2 | 44313.5 | < 0.001 | yes | 3 | yes | yes | yes | no |  |  |
| train | k2_shared | -20832.9 | 43920.2 | 0 | yes | 2 | no | yes | no | no |  | unreliable: best_hits 2 |
| train | k3_independent | -20391.2 | 44208.0 | < 0.001 | yes | 3 | yes | yes | yes | no |  |  |
| train | k3_shared | -20224.6 | 43853.0 | 0 | yes | 3 | yes | no | no | no |  | answer-unstable: spread 0.165 |
| train | k4_independent | -19944.2 | 44485.2 | 0 | yes | 2 | no | no | no | no |  | unreliable: best_hits 2; answer-unstable: spread 0.464 |
| train | k4_shared | -19778.4 | 44124.3 | 1.0 | yes | 5 | yes | yes | yes | yes | selected |  |

- full: `k3_shared` over `k2_shared` by 228.0 BIC points: very strong (Kass and Raftery 1995).
- train: `k4_shared` over `k3_independent` by 83.7 BIC points: very strong (Kass and Raftery 1995). The BIC minimum over all certified fits, `k3_shared`, is not eligible.

## Out-of-sample scores by candidate (SPEC 8.1, 8.11; no decisions)

Nats per test day: the candidates' train fits, frozen, scored on the test days as `hmm_frozen` is (SPEC 8.3).

| model | test days | mean conditional score | mean joint score |
|---|---|---|---|
| k1_independent | 416 | -13.079 | -18.249 |
| k1_shared | 416 | -13.003 | -18.180 |
| k2_independent | 416 | -13.318 | -18.485 |
| k2_shared | 416 | -12.849 | -18.031 |
| k3_independent | 416 | -12.715 | -17.912 |
| k3_shared | 416 | -12.480 | -17.731 |
| k4_independent | 416 | -12.731 | -17.892 |
| k4_shared | 416 | -12.477 | -17.730 |

## RQ1: k3_shared (SPEC 8.8, 8.11)

| family | ticker | statistic | estimate (se_rob) | se_obs | se_boot | p_dec | adjusted p | rejected | fragile | class | exclusion bound |
|---|---|---|---|---|---|---|---|---|---|---|---|
| primary | XLU | delta_capm | 0.18 (0.13) | 0.056 | 0.064 | 0.17 | 0.17 | no | no | inconclusive | 0.40 |
| primary | XLP | delta_capm | 0.281 (0.085) | 0.041 | 0.049 | 0.0016 | 0.0049 | yes | no | meaningful difference | 0.42 |
| primary | XLV | delta_capm | 0.199 (0.075) | 0.041 | 0.047 | 0.010 | 0.020 | yes | no | meaningful difference | 0.32 |
| level | XLU | beta_capm_top | 0.54 (0.12) | 0.036 | 0.041 | < 0.001 | 0.0019 | yes | no |  | - |
| level | XLP | beta_capm_top | 0.504 (0.068) | 0.025 | 0.030 | < 0.001 | 0.0019 | yes | no |  | - |
| level | XLV | beta_capm_top | 0.657 (0.057) | 0.023 | 0.027 | < 0.001 | 0.0019 | yes | no |  | - |
| dispersion |  | log_dispersion | -0.54 (0.18) | 0.068 | 0.075 | 0.0042 | 0.0042 | yes | no |  | - |
| secondary | XLB | delta_capm | 0.158 (0.049) | 0.042 | 0.049 | 0.0084 | 0.023 | yes | no | meaningful difference | 0.24 |
| secondary | XLC | delta_capm | 0.092 (0.052) | 0.036 | 0.042 | 0.084 | 0.11 | no | no | inconclusive | 0.18 |
| secondary | XLE | delta_capm | 0.72 (0.19) | 0.086 | 0.097 | < 0.001 | 0.0071 | yes | no | meaningful difference | 1.0 |
| secondary | XLF | delta_capm | 0.236 (0.085) | 0.043 | 0.050 | 0.0070 | 0.022 | yes | no | meaningful difference | 0.38 |
| secondary | XLI | delta_capm | 0.035 (0.062) | 0.035 | 0.041 | 0.58 | 0.58 | no | no | inconclusive | 0.14 |
| secondary | XLK | delta_capm | -0.221 (0.067) | 0.036 | 0.042 | 0.0017 | 0.0092 | yes | no | meaningful difference | 0.33 |
| secondary | XLP | delta_capm | 0.281 (0.085) | 0.041 | 0.049 | 0.0016 | 0.0092 | yes | no | meaningful difference | 0.42 |
| secondary | XLRE | delta_capm | 0.234 (0.097) | 0.050 | 0.056 | 0.019 | 0.033 | yes | no | meaningful difference | 0.40 |
| secondary | XLU | delta_capm | 0.18 (0.13) | 0.056 | 0.064 | 0.17 | 0.18 | no | no | inconclusive | 0.40 |
| secondary | XLV | delta_capm | 0.199 (0.075) | 0.041 | 0.047 | 0.010 | 0.024 | yes | no | meaningful difference | 0.32 |
| secondary | XLY | delta_capm | -0.120 (0.063) | 0.036 | 0.042 | 0.062 | 0.085 | yes | no | meaningful difference | 0.23 |
| secondary | XLB | delta_ff_mkt | 0.123 (0.039) | 0.040 | 0.049 | 0.019 | 0.033 | yes | no | meaningful difference | 0.20 |
| secondary | XLC | delta_ff_mkt | 0.041 (0.049) | 0.039 | 0.046 | 0.41 | 0.43 | no | no | inconclusive | 0.12 |
| secondary | XLE | delta_ff_mkt | 0.60 (0.10) | 0.072 | 0.083 | < 0.001 | 0.0071 | yes | no | meaningful difference | 0.77 |
| secondary | XLF | delta_ff_mkt | 0.140 (0.033) | 0.030 | 0.036 | 0.0039 | 0.017 | yes | no | meaningful difference | 0.20 |
| secondary | XLI | delta_ff_mkt | 0.060 (0.038) | 0.031 | 0.037 | 0.12 | 0.14 | no | no | inconclusive | 0.12 |
| secondary | XLK | delta_ff_mkt | -0.105 (0.045) | 0.031 | 0.036 | 0.023 | 0.036 | yes | no | meaningful difference | 0.18 |
| secondary | XLP | delta_ff_mkt | 0.192 (0.073) | 0.042 | 0.048 | 0.011 | 0.024 | yes | no | meaningful difference | 0.31 |
| secondary | XLRE | delta_ff_mkt | 0.187 (0.082) | 0.052 | 0.058 | 0.026 | 0.038 | yes | no | meaningful difference | 0.32 |
| secondary | XLU | delta_ff_mkt | 0.17 (0.12) | 0.059 | 0.068 | 0.17 | 0.18 | no | no | inconclusive | 0.37 |
| secondary | XLV | delta_ff_mkt | 0.188 (0.073) | 0.044 | 0.052 | 0.013 | 0.026 | yes | no | meaningful difference | 0.31 |
| secondary | XLY | delta_ff_mkt | -0.173 (0.052) | 0.039 | 0.047 | 0.0045 | 0.017 | yes | no | meaningful difference | 0.26 |

## Sensitivity to K (SPEC 8.8; no decisions)

| model | eligible | BIC choice | analysis | family | ticker | statistic | estimate (se_rob) |
|---|---|---|---|---|---|---|---|
| k2_shared | yes | no | no | primary | XLU | delta_capm | 0.146 (0.085) |
| k2_shared | yes | no | no | primary | XLP | delta_capm | 0.291 (0.063) |
| k2_shared | yes | no | no | primary | XLV | delta_capm | 0.222 (0.058) |
| k2_shared | yes | no | no | level | XLU | beta_capm_top | 0.499 (0.072) |
| k2_shared | yes | no | no | level | XLP | beta_capm_top | 0.514 (0.038) |
| k2_shared | yes | no | no | level | XLV | beta_capm_top | 0.679 (0.032) |
| k2_shared | yes | no | no | dispersion |  | log_dispersion | -0.49 (0.12) |
| k2_shared | yes | no | no | secondary | XLB | delta_capm | 0.191 (0.037) |
| k2_shared | yes | no | no | secondary | XLC | delta_capm | 0.145 (0.050) |
| k2_shared | yes | no | no | secondary | XLE | delta_capm | 0.69 (0.14) |
| k2_shared | yes | no | no | secondary | XLF | delta_capm | 0.240 (0.059) |
| k2_shared | yes | no | no | secondary | XLI | delta_capm | 0.057 (0.040) |
| k2_shared | yes | no | no | secondary | XLK | delta_capm | -0.199 (0.058) |
| k2_shared | yes | no | no | secondary | XLP | delta_capm | 0.291 (0.063) |
| k2_shared | yes | no | no | secondary | XLRE | delta_capm | 0.184 (0.085) |
| k2_shared | yes | no | no | secondary | XLU | delta_capm | 0.146 (0.085) |
| k2_shared | yes | no | no | secondary | XLV | delta_capm | 0.222 (0.058) |
| k2_shared | yes | no | no | secondary | XLY | delta_capm | -0.126 (0.043) |
| k2_shared | yes | no | no | secondary | XLB | delta_ff_mkt | 0.161 (0.040) |
| k2_shared | yes | no | no | secondary | XLC | delta_ff_mkt | 0.058 (0.047) |
| k2_shared | yes | no | no | secondary | XLE | delta_ff_mkt | 0.62 (0.10) |
| k2_shared | yes | no | no | secondary | XLF | delta_ff_mkt | 0.151 (0.031) |
| k2_shared | yes | no | no | secondary | XLI | delta_ff_mkt | 0.084 (0.037) |
| k2_shared | yes | no | no | secondary | XLK | delta_ff_mkt | -0.102 (0.044) |
| k2_shared | yes | no | no | secondary | XLP | delta_ff_mkt | 0.231 (0.058) |
| k2_shared | yes | no | no | secondary | XLRE | delta_ff_mkt | 0.140 (0.077) |
| k2_shared | yes | no | no | secondary | XLU | delta_ff_mkt | 0.159 (0.087) |
| k2_shared | yes | no | no | secondary | XLV | delta_ff_mkt | 0.234 (0.060) |
| k2_shared | yes | no | no | secondary | XLY | delta_ff_mkt | -0.213 (0.038) |
| k3_shared | yes | yes | yes | primary | XLU | delta_capm | 0.18 (0.13) |
| k3_shared | yes | yes | yes | primary | XLP | delta_capm | 0.281 (0.085) |
| k3_shared | yes | yes | yes | primary | XLV | delta_capm | 0.199 (0.075) |
| k3_shared | yes | yes | yes | level | XLU | beta_capm_top | 0.54 (0.12) |
| k3_shared | yes | yes | yes | level | XLP | beta_capm_top | 0.504 (0.068) |
| k3_shared | yes | yes | yes | level | XLV | beta_capm_top | 0.657 (0.057) |
| k3_shared | yes | yes | yes | dispersion |  | log_dispersion | -0.54 (0.18) |
| k3_shared | yes | yes | yes | secondary | XLB | delta_capm | 0.158 (0.049) |
| k3_shared | yes | yes | yes | secondary | XLC | delta_capm | 0.092 (0.052) |
| k3_shared | yes | yes | yes | secondary | XLE | delta_capm | 0.72 (0.19) |
| k3_shared | yes | yes | yes | secondary | XLF | delta_capm | 0.236 (0.085) |
| k3_shared | yes | yes | yes | secondary | XLI | delta_capm | 0.035 (0.062) |
| k3_shared | yes | yes | yes | secondary | XLK | delta_capm | -0.221 (0.067) |
| k3_shared | yes | yes | yes | secondary | XLP | delta_capm | 0.281 (0.085) |
| k3_shared | yes | yes | yes | secondary | XLRE | delta_capm | 0.234 (0.097) |
| k3_shared | yes | yes | yes | secondary | XLU | delta_capm | 0.18 (0.13) |
| k3_shared | yes | yes | yes | secondary | XLV | delta_capm | 0.199 (0.075) |
| k3_shared | yes | yes | yes | secondary | XLY | delta_capm | -0.120 (0.063) |
| k3_shared | yes | yes | yes | secondary | XLB | delta_ff_mkt | 0.123 (0.039) |
| k3_shared | yes | yes | yes | secondary | XLC | delta_ff_mkt | 0.041 (0.049) |
| k3_shared | yes | yes | yes | secondary | XLE | delta_ff_mkt | 0.60 (0.10) |
| k3_shared | yes | yes | yes | secondary | XLF | delta_ff_mkt | 0.140 (0.033) |
| k3_shared | yes | yes | yes | secondary | XLI | delta_ff_mkt | 0.060 (0.038) |
| k3_shared | yes | yes | yes | secondary | XLK | delta_ff_mkt | -0.105 (0.045) |
| k3_shared | yes | yes | yes | secondary | XLP | delta_ff_mkt | 0.192 (0.073) |
| k3_shared | yes | yes | yes | secondary | XLRE | delta_ff_mkt | 0.187 (0.082) |
| k3_shared | yes | yes | yes | secondary | XLU | delta_ff_mkt | 0.17 (0.12) |
| k3_shared | yes | yes | yes | secondary | XLV | delta_ff_mkt | 0.188 (0.073) |
| k3_shared | yes | yes | yes | secondary | XLY | delta_ff_mkt | -0.173 (0.052) |
| k4_shared | no | no | no | primary | XLU | delta_capm | 0.36 (0.15) |
| k4_shared | no | no | no | primary | XLP | delta_capm | 0.52 (0.15) |
| k4_shared | no | no | no | primary | XLV | delta_capm | 0.31 (0.15) |
| k4_shared | no | no | no | level | XLU | beta_capm_top | 0.54 (0.12) |
| k4_shared | no | no | no | level | XLP | beta_capm_top | 0.505 (0.068) |
| k4_shared | no | no | no | level | XLV | beta_capm_top | 0.657 (0.056) |
| k4_shared | no | no | no | dispersion |  | log_dispersion | -0.92 (0.20) |
| k4_shared | no | no | no | secondary | XLB | delta_capm | 0.145 (0.068) |
| k4_shared | no | no | no | secondary | XLC | delta_capm | 0.280 (0.077) |
| k4_shared | no | no | no | secondary | XLE | delta_capm | 1.32 (0.27) |
| k4_shared | no | no | no | secondary | XLF | delta_capm | 0.35 (0.13) |
| k4_shared | no | no | no | secondary | XLI | delta_capm | -0.052 (0.078) |
| k4_shared | no | no | no | secondary | XLK | delta_capm | -0.45 (0.15) |
| k4_shared | no | no | no | secondary | XLP | delta_capm | 0.52 (0.15) |
| k4_shared | no | no | no | secondary | XLRE | delta_capm | 0.52 (0.15) |
| k4_shared | no | no | no | secondary | XLU | delta_capm | 0.36 (0.15) |
| k4_shared | no | no | no | secondary | XLV | delta_capm | 0.31 (0.15) |
| k4_shared | no | no | no | secondary | XLY | delta_capm | -0.054 (0.081) |
| k4_shared | no | no | no | secondary | XLB | delta_ff_mkt | -0.070 (0.064) |
| k4_shared | no | no | no | secondary | XLC | delta_ff_mkt | 0.148 (0.067) |
| k4_shared | no | no | no | secondary | XLE | delta_ff_mkt | 1.19 (0.22) |
| k4_shared | no | no | no | secondary | XLF | delta_ff_mkt | 0.138 (0.073) |
| k4_shared | no | no | no | secondary | XLI | delta_ff_mkt | -0.12 (0.11) |
| k4_shared | no | no | no | secondary | XLK | delta_ff_mkt | -0.098 (0.070) |
| k4_shared | no | no | no | secondary | XLP | delta_ff_mkt | 0.22 (0.13) |
| k4_shared | no | no | no | secondary | XLRE | delta_ff_mkt | 0.28 (0.11) |
| k4_shared | no | no | no | secondary | XLU | delta_ff_mkt | 0.25 (0.15) |
| k4_shared | no | no | no | secondary | XLV | delta_ff_mkt | 0.13 (0.12) |
| k4_shared | no | no | no | secondary | XLY | delta_ff_mkt | -0.232 (0.080) |

## RQ3: forecast comparisons (SPEC 8.5, 8.11)

| family | A | B | n | mean difference | p EWC | p SB | p decision | Holm p | top-5 share | p without episodes |
|---|---|---|---|---|---|---|---|---|---|---|
| primary | hmm_rolling | ols126_t | 416 | -0.582 | < 0.001 | < 0.001 | < 0.001 | < 0.001 | 0.14 | 0.0023 |
| primary | hmm_rolling | static_rolling | 416 | 0.768 | < 0.001 | < 0.001 | < 0.001 | < 0.001 | 0.04 | < 0.001 |
| secondary | hmm_frozen | hmm_rolling | 416 | -0.702 | < 0.001 | < 0.001 | < 0.001 | - | 0.08 | < 0.001 |
| secondary | hmm_frozen | static_rolling | 416 | 0.066 | 0.53 | 0.50 | 0.53 | - | -0.43 | 0.71 |
| secondary | hmm_frozen | ols126_gauss | 416 | -1.147 | < 0.001 | < 0.001 | < 0.001 | - | -0.01 | < 0.001 |
| secondary | hmm_frozen | ols126_t | 416 | -1.284 | < 0.001 | < 0.001 | < 0.001 | - | 0.09 | < 0.001 |
| secondary | hmm_rolling | ols126_gauss | 416 | -0.444 | 0.024 | 0.0044 | 0.024 | - | -0.25 | 0.031 |
| secondary | static_rolling | ols126_gauss | 416 | -1.212 | < 0.001 | < 0.001 | < 0.001 | - | -0.01 | < 0.001 |
| secondary | static_rolling | ols126_t | 416 | -1.350 | < 0.001 | < 0.001 | < 0.001 | - | 0.05 | < 0.001 |
| secondary | ols126_gauss | ols126_t | 416 | -0.138 | 0.074 | 0.048 | 0.074 | - | 0.86 | 0.069 |

## Calibration (SPEC 8.6; no decisions)

| forecaster | ticker | n | coverage | p Kupiec | p Ljung-Box |
|---|---|---|---|---|---|
| hmm_frozen | XLB | 416 | 0.925 | < 0.001 | 0.76 |
| hmm_frozen | XLC | 416 | 0.947 | < 0.001 | < 0.001 |
| hmm_frozen | XLE | 416 | 0.945 | < 0.001 | 0.47 |
| hmm_frozen | XLF | 416 | 0.894 | < 0.001 | < 0.001 |
| hmm_frozen | XLI | 416 | 0.911 | < 0.001 | < 0.001 |
| hmm_frozen | XLK | 416 | 0.897 | < 0.001 | < 0.001 |
| hmm_frozen | XLP | 416 | 0.913 | < 0.001 | 0.030 |
| hmm_frozen | XLRE | 416 | 0.976 | 0.57 | 0.085 |
| hmm_frozen | XLU | 416 | 0.978 | 0.81 | 0.88 |
| hmm_frozen | XLV | 416 | 0.892 | < 0.001 | 0.035 |
| hmm_frozen | XLY | 416 | 0.962 | 0.017 | 0.86 |
| hmm_rolling | XLB | 416 | 0.930 | < 0.001 | 0.60 |
| hmm_rolling | XLC | 416 | 0.959 | 0.0076 | 0.014 |
| hmm_rolling | XLE | 416 | 0.945 | < 0.001 | 0.41 |
| hmm_rolling | XLF | 416 | 0.911 | < 0.001 | < 0.001 |
| hmm_rolling | XLI | 416 | 0.921 | < 0.001 | < 0.001 |
| hmm_rolling | XLK | 416 | 0.918 | < 0.001 | < 0.001 |
| hmm_rolling | XLP | 416 | 0.954 | 0.0013 | 0.025 |
| hmm_rolling | XLRE | 416 | 0.976 | 0.57 | 0.28 |
| hmm_rolling | XLU | 416 | 0.978 | 0.81 | 0.87 |
| hmm_rolling | XLV | 416 | 0.935 | < 0.001 | 0.0022 |
| hmm_rolling | XLY | 416 | 0.966 | 0.070 | 0.82 |
| static_rolling | XLB | 416 | 0.954 | 0.0013 | 0.65 |
| static_rolling | XLC | 416 | 0.969 | 0.13 | < 0.001 |
| static_rolling | XLE | 416 | 0.957 | 0.0033 | 0.042 |
| static_rolling | XLF | 416 | 0.894 | < 0.001 | < 0.001 |
| static_rolling | XLI | 416 | 0.935 | < 0.001 | < 0.001 |
| static_rolling | XLK | 416 | 0.887 | < 0.001 | < 0.001 |
| static_rolling | XLP | 416 | 0.916 | < 0.001 | 0.058 |
| static_rolling | XLRE | 416 | 0.990 | 0.093 | 0.10 |
| static_rolling | XLU | 416 | 0.974 | 0.37 | 0.54 |
| static_rolling | XLV | 416 | 0.911 | < 0.001 | 0.086 |
| static_rolling | XLY | 416 | 0.950 | < 0.001 | 0.63 |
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
| ols126_t | XLK | 416 | 0.976 | 0.57 | 0.49 |
| ols126_t | XLP | 416 | 0.986 | 0.39 | 0.0010 |
| ols126_t | XLRE | 416 | 0.988 | 0.21 | 0.0071 |
| ols126_t | XLU | 416 | 0.978 | 0.81 | 0.96 |
| ols126_t | XLV | 416 | 0.971 | 0.23 | 0.0088 |
| ols126_t | XLY | 416 | 0.974 | 0.37 | 0.39 |

## Composition breaks (SPEC 8.9, A2; no decisions)

Descriptive (amendment A2). Read each event's p-value against the share of ordinary (placebo) days on which the same test rejects at 5% for that sector; the percentile places the event's statistic among those days and is never a p-value.

| event | ticker | days before / after | shift in market loading | Wald F | p | BH p | placebo days rejecting at 5% | event percentile among placebo days |
|---|---|---|---|---|---|---|---|---|
| Select Sector capping rule | XLB | 1440 / 486 | -0.099 | 5.35 | < 0.001 | < 0.001 | 21% of 921 | 0.996 |
| Select Sector capping rule | XLC | 1440 / 486 | -0.068 | 6.52 | < 0.001 | < 0.001 | 78% of 921 | 0.998 |
| Select Sector capping rule | XLE | 1440 / 486 | -0.370 | 13.09 | < 0.001 | < 0.001 | 98% of 921 | 0.895 |
| GICS 2023 reclassification | XLF | 1060 / 866 | -0.220 | 13.38 | < 0.001 | < 0.001 | 66% of 921 | 1.000 |
| Select Sector capping rule | XLF | 1440 / 486 | 0.149 | 5.04 | < 0.001 | < 0.001 | 66% of 921 | 0.799 |
| GICS 2023 reclassification | XLI | 1060 / 866 | -0.100 | 3.80 | < 0.001 | < 0.001 | 46% of 921 | 0.965 |
| Select Sector capping rule | XLI | 1440 / 486 | 0.048 | 0.69 | 0.66 | 0.66 | 46% of 921 | 0.000 |
| GICS 2023 reclassification | XLK | 1060 / 866 | 0.105 | 5.63 | < 0.001 | < 0.001 | 80% of 921 | 0.621 |
| Select Sector capping rule | XLK | 1440 / 486 | -0.075 | 7.32 | < 0.001 | < 0.001 | 80% of 921 | 0.755 |
| GICS 2023 reclassification | XLP | 1060 / 866 | -0.092 | 3.78 | < 0.001 | < 0.001 | 70% of 921 | 0.533 |
| Select Sector capping rule | XLP | 1440 / 486 | -0.212 | 4.16 | < 0.001 | < 0.001 | 70% of 921 | 0.605 |
| Select Sector capping rule | XLRE | 1440 / 486 | -0.241 | 13.98 | < 0.001 | < 0.001 | 71% of 921 | 0.955 |
| Select Sector capping rule | XLU | 1440 / 486 | -0.211 | 4.31 | < 0.001 | < 0.001 | 78% of 921 | 0.406 |
| Select Sector capping rule | XLV | 1440 / 486 | -0.248 | 11.80 | < 0.001 | < 0.001 | 100% of 921 | 0.855 |
| GICS 2023 reclassification | XLY | 1060 / 866 | 0.202 | 6.29 | < 0.001 | < 0.001 | 85% of 921 | 0.928 |
| Select Sector capping rule | XLY | 1440 / 486 | -0.006 | 5.28 | < 0.001 | < 0.001 | 85% of 921 | 0.928 |

## Coherence check (SPEC 8.10)

| ticker | implied static CAPM beta | K = 1 CAPM beta | difference |
|---|---|---|---|
| XLB | 0.875 | 0.896 | -0.021 |
| XLC | 0.949 | 0.979 | -0.031 |
| XLE | 0.765 | 0.805 | -0.040 |
| XLF | 0.895 | 0.916 | -0.020 |
| XLI | 0.892 | 0.903 | -0.011 |
| XLK | 1.274 | 1.262 | 0.012 |
| XLP | 0.418 | 0.439 | -0.022 |
| XLRE | 0.701 | 0.696 | 0.005 |
| XLU | 0.466 | 0.461 | 0.004 |
| XLV | 0.600 | 0.620 | -0.020 |
| XLY | 1.137 | 1.133 | 0.004 |

