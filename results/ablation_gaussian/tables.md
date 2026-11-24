# Tables for experiment ablation_gaussian

## Model selection (SPEC 8.1)

| sample | model | log L | BIC | BIC weight | certified | best hits | reliable | answer-stable | eligible | BIC choice | analysis | reason |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full | k1_independent | -31911.2 | 64977.0 | 0 | yes | 1 | yes | yes | yes | no |  |  |
| full | k2_independent | -29804.3 | 61932.9 | 1.0 | yes | 8 | yes | yes | yes | yes | fallback |  |
| full | k3_independent | -28909.7 | 61328.6 | 0 | yes | 10 | yes | no | no | no |  | answer-unstable: spread 0.829 |
| full | k4_independent | -28234.9 | 61179.0 | 0 | yes | 3 | yes | no | no | no |  | answer-unstable: spread 0.160 |
| train | k1_independent | -24095.5 | 49309.9 | 0 | yes | 1 | yes | yes | yes | no |  |  |
| train | k2_independent | -22499.9 | 47252.2 | < 0.001 | yes | 8 | yes | yes | yes | no |  |  |
| train | k3_independent | -21774.6 | 46949.8 | 1.0 | yes | 7 | yes | yes | yes | yes | selected |  |
| train | k4_independent | -21219.5 | 47002.7 | 0 | yes | 1 | no | no | no | no |  | unreliable: best_hits 1; answer-unstable: spread 0.051 |

- full: `k2_independent` over `k1_independent` by 3044.1 BIC points: very strong (Kass and Raftery 1995). The BIC minimum over all certified fits, `k4_independent`, is not eligible.
- train: `k3_independent` over `k2_independent` by 302.3 BIC points: very strong (Kass and Raftery 1995).

## Out-of-sample scores by candidate (SPEC 8.1, 8.11; no decisions)

Nats per test day: the candidates' train fits, frozen, scored on the test days as `hmm_frozen` is (SPEC 8.3).

| model | test days | mean conditional score | mean joint score |
|---|---|---|---|
| k1_independent | 416 | -15.077 | -20.681 |
| k2_independent | 416 | -14.212 | -19.453 |
| k3_independent | 416 | -14.279 | -19.486 |
| k4_independent | 416 | -14.213 | -19.402 |

## RQ1: k2_independent (SPEC 8.8, 8.11)

| family | ticker | statistic | estimate (se_rob) | se_obs | se_boot | p_dec | adjusted p | rejected | fragile | class | exclusion bound |
|---|---|---|---|---|---|---|---|---|---|---|---|
| primary | XLU | delta_capm | 0.33 (0.17) | 0.045 | 0.043 | 0.058 | 0.17 | no | no | inconclusive | 0.61 |
| primary | XLP | delta_capm | 0.14 (0.11) | 0.033 | 0.031 | 0.24 | 0.47 | no | no | inconclusive | 0.32 |
| primary | XLV | delta_capm | 0.051 (0.082) | 0.031 | 0.030 | 0.54 | 0.54 | no | no | inconclusive | 0.19 |
| level | XLU | beta_capm_top | 0.66 (0.16) | 0.032 | 0.032 | 0.017 | 0.017 | yes | no |  | - |
| level | XLP | beta_capm_top | 0.533 (0.096) | 0.024 | 0.024 | < 0.001 | 0.0015 | yes | no |  | - |
| level | XLV | beta_capm_top | 0.671 (0.068) | 0.022 | 0.022 | < 0.001 | 0.0015 | yes | no |  | - |
| dispersion |  | log_dispersion | -0.39 (0.25) | 0.064 | 0.061 | 0.13 | 0.13 | no | no |  | - |
| secondary | XLB | delta_capm | 0.044 (0.060) | 0.033 | 0.031 | 0.46 | 0.56 | no | no | inconclusive | 0.14 |
| secondary | XLC | delta_capm | -0.046 (0.052) | 0.030 | 0.029 | 0.38 | 0.56 | no | no | inconclusive | 0.13 |
| secondary | XLE | delta_capm | 0.17 (0.20) | 0.071 | 0.067 | 0.41 | 0.56 | no | no | inconclusive | 0.50 |
| secondary | XLF | delta_capm | 0.126 (0.097) | 0.034 | 0.033 | 0.20 | 0.55 | no | no | inconclusive | 0.29 |
| secondary | XLI | delta_capm | 0.060 (0.056) | 0.027 | 0.025 | 0.29 | 0.56 | no | no | inconclusive | 0.15 |
| secondary | XLK | delta_capm | -0.064 (0.065) | 0.028 | 0.027 | 0.33 | 0.56 | no | no | inconclusive | 0.17 |
| secondary | XLP | delta_capm | 0.14 (0.11) | 0.033 | 0.031 | 0.24 | 0.55 | no | no | inconclusive | 0.32 |
| secondary | XLRE | delta_capm | 0.21 (0.12) | 0.042 | 0.040 | 0.078 | 0.28 | no | no | inconclusive | 0.40 |
| secondary | XLU | delta_capm | 0.33 (0.17) | 0.045 | 0.043 | 0.058 | 0.26 | no | no | inconclusive | 0.61 |
| secondary | XLV | delta_capm | 0.051 (0.082) | 0.031 | 0.030 | 0.54 | 0.58 | no | no | inconclusive | 0.19 |
| secondary | XLY | delta_capm | -0.100 (0.074) | 0.028 | 0.027 | 0.18 | 0.55 | no | no | inconclusive | 0.22 |
| secondary | XLB | delta_ff_mkt | 0.000 (0.031) | 0.030 | 0.030 | 0.99 | 0.99 | no | no | equivalent | 0.053 |
| secondary | XLC | delta_ff_mkt | -0.027 (0.032) | 0.030 | 0.030 | 0.40 | 0.56 | no | no | equivalent | 0.080 |
| secondary | XLE | delta_ff_mkt | 0.058 (0.083) | 0.058 | 0.057 | 0.49 | 0.56 | no | no | inconclusive | 0.20 |
| secondary | XLF | delta_ff_mkt | 0.024 (0.031) | 0.022 | 0.021 | 0.44 | 0.56 | no | no | equivalent | 0.077 |
| secondary | XLI | delta_ff_mkt | 0.023 (0.023) | 0.023 | 0.022 | 0.33 | 0.56 | no | no | equivalent | 0.061 |
| secondary | XLK | delta_ff_mkt | -0.064 (0.031) | 0.024 | 0.024 | 0.048 | 0.26 | no | no | inconclusive | 0.12 |
| secondary | XLP | delta_ff_mkt | 0.106 (0.091) | 0.031 | 0.029 | 0.25 | 0.55 | no | no | inconclusive | 0.26 |
| secondary | XLRE | delta_ff_mkt | 0.19 (0.10) | 0.043 | 0.041 | 0.060 | 0.26 | no | no | inconclusive | 0.36 |
| secondary | XLU | delta_ff_mkt | 0.28 (0.14) | 0.046 | 0.043 | 0.057 | 0.26 | no | no | inconclusive | 0.52 |
| secondary | XLV | delta_ff_mkt | 0.043 (0.071) | 0.032 | 0.031 | 0.55 | 0.58 | no | no | inconclusive | 0.16 |
| secondary | XLY | delta_ff_mkt | -0.099 (0.051) | 0.029 | 0.027 | 0.057 | 0.26 | no | no | inconclusive | 0.18 |

## Sensitivity to K (SPEC 8.8; no decisions)

| model | eligible | BIC choice | analysis | family | ticker | statistic | estimate (se_rob) |
|---|---|---|---|---|---|---|---|
| k2_independent | yes | yes | yes | primary | XLU | delta_capm | 0.33 (0.17) |
| k2_independent | yes | yes | yes | primary | XLP | delta_capm | 0.14 (0.11) |
| k2_independent | yes | yes | yes | primary | XLV | delta_capm | 0.051 (0.082) |
| k2_independent | yes | yes | yes | level | XLU | beta_capm_top | 0.66 (0.16) |
| k2_independent | yes | yes | yes | level | XLP | beta_capm_top | 0.533 (0.096) |
| k2_independent | yes | yes | yes | level | XLV | beta_capm_top | 0.671 (0.068) |
| k2_independent | yes | yes | yes | dispersion |  | log_dispersion | -0.39 (0.25) |
| k2_independent | yes | yes | yes | secondary | XLB | delta_capm | 0.044 (0.060) |
| k2_independent | yes | yes | yes | secondary | XLC | delta_capm | -0.046 (0.052) |
| k2_independent | yes | yes | yes | secondary | XLE | delta_capm | 0.17 (0.20) |
| k2_independent | yes | yes | yes | secondary | XLF | delta_capm | 0.126 (0.097) |
| k2_independent | yes | yes | yes | secondary | XLI | delta_capm | 0.060 (0.056) |
| k2_independent | yes | yes | yes | secondary | XLK | delta_capm | -0.064 (0.065) |
| k2_independent | yes | yes | yes | secondary | XLP | delta_capm | 0.14 (0.11) |
| k2_independent | yes | yes | yes | secondary | XLRE | delta_capm | 0.21 (0.12) |
| k2_independent | yes | yes | yes | secondary | XLU | delta_capm | 0.33 (0.17) |
| k2_independent | yes | yes | yes | secondary | XLV | delta_capm | 0.051 (0.082) |
| k2_independent | yes | yes | yes | secondary | XLY | delta_capm | -0.100 (0.074) |
| k2_independent | yes | yes | yes | secondary | XLB | delta_ff_mkt | 0.000 (0.031) |
| k2_independent | yes | yes | yes | secondary | XLC | delta_ff_mkt | -0.027 (0.032) |
| k2_independent | yes | yes | yes | secondary | XLE | delta_ff_mkt | 0.058 (0.083) |
| k2_independent | yes | yes | yes | secondary | XLF | delta_ff_mkt | 0.024 (0.031) |
| k2_independent | yes | yes | yes | secondary | XLI | delta_ff_mkt | 0.023 (0.023) |
| k2_independent | yes | yes | yes | secondary | XLK | delta_ff_mkt | -0.064 (0.031) |
| k2_independent | yes | yes | yes | secondary | XLP | delta_ff_mkt | 0.106 (0.091) |
| k2_independent | yes | yes | yes | secondary | XLRE | delta_ff_mkt | 0.19 (0.10) |
| k2_independent | yes | yes | yes | secondary | XLU | delta_ff_mkt | 0.28 (0.14) |
| k2_independent | yes | yes | yes | secondary | XLV | delta_ff_mkt | 0.043 (0.071) |
| k2_independent | yes | yes | yes | secondary | XLY | delta_ff_mkt | -0.099 (0.051) |
| k3_independent | no | no | no | primary | XLU | delta_capm | 0.50 (0.33) |
| k3_independent | no | no | no | primary | XLP | delta_capm | 0.48 (0.22) |
| k3_independent | no | no | no | primary | XLV | delta_capm | 0.31 (0.19) |
| k3_independent | no | no | no | level | XLU | beta_capm_top | 0.71 (0.14) |
| k3_independent | no | no | no | level | XLP | beta_capm_top | 0.581 (0.086) |
| k3_independent | no | no | no | level | XLV | beta_capm_top | 0.695 (0.063) |
| k3_independent | no | no | no | dispersion |  | log_dispersion | -0.90 (0.34) |
| k3_independent | no | no | no | secondary | XLB | delta_capm | 0.217 (0.075) |
| k3_independent | no | no | no | secondary | XLC | delta_capm | 0.16 (0.18) |
| k3_independent | no | no | no | secondary | XLE | delta_capm | 0.96 (0.29) |
| k3_independent | no | no | no | secondary | XLF | delta_capm | 0.39 (0.17) |
| k3_independent | no | no | no | secondary | XLI | delta_capm | 0.09 (0.11) |
| k3_independent | no | no | no | secondary | XLK | delta_capm | -0.36 (0.22) |
| k3_independent | no | no | no | secondary | XLP | delta_capm | 0.48 (0.22) |
| k3_independent | no | no | no | secondary | XLRE | delta_capm | 0.46 (0.17) |
| k3_independent | no | no | no | secondary | XLU | delta_capm | 0.50 (0.33) |
| k3_independent | no | no | no | secondary | XLV | delta_capm | 0.31 (0.19) |
| k3_independent | no | no | no | secondary | XLY | delta_capm | -0.131 (0.061) |
| k3_independent | no | no | no | secondary | XLB | delta_ff_mkt | 0.098 (0.093) |
| k3_independent | no | no | no | secondary | XLC | delta_ff_mkt | 0.07 (0.17) |
| k3_independent | no | no | no | secondary | XLE | delta_ff_mkt | 0.70 (0.34) |
| k3_independent | no | no | no | secondary | XLF | delta_ff_mkt | 0.17 (0.20) |
| k3_independent | no | no | no | secondary | XLI | delta_ff_mkt | 0.063 (0.084) |
| k3_independent | no | no | no | secondary | XLK | delta_ff_mkt | -0.17 (0.27) |
| k3_independent | no | no | no | secondary | XLP | delta_ff_mkt | 0.35 (0.18) |
| k3_independent | no | no | no | secondary | XLRE | delta_ff_mkt | 0.36 (0.17) |
| k3_independent | no | no | no | secondary | XLU | delta_ff_mkt | 0.46 (0.43) |
| k3_independent | no | no | no | secondary | XLV | delta_ff_mkt | 0.29 (0.19) |
| k3_independent | no | no | no | secondary | XLY | delta_ff_mkt | -0.217 (0.053) |
| k4_independent | no | no | no | primary | XLU | delta_capm | 0.46 (0.16) |
| k4_independent | no | no | no | primary | XLP | delta_capm | 0.36 (0.12) |
| k4_independent | no | no | no | primary | XLV | delta_capm | 0.22 (0.10) |
| k4_independent | no | no | no | level | XLU | beta_capm_top | 0.81 (0.14) |
| k4_independent | no | no | no | level | XLP | beta_capm_top | 0.59 (0.11) |
| k4_independent | no | no | no | level | XLV | beta_capm_top | 0.701 (0.085) |
| k4_independent | no | no | no | dispersion |  | log_dispersion | -0.71 (0.19) |
| k4_independent | no | no | no | secondary | XLB | delta_capm | 0.215 (0.048) |
| k4_independent | no | no | no | secondary | XLC | delta_capm | 0.024 (0.042) |
| k4_independent | no | no | no | secondary | XLE | delta_capm | 0.91 (0.12) |
| k4_independent | no | no | no | secondary | XLF | delta_capm | 0.344 (0.097) |
| k4_independent | no | no | no | secondary | XLI | delta_capm | 0.151 (0.044) |
| k4_independent | no | no | no | secondary | XLK | delta_capm | -0.211 (0.075) |
| k4_independent | no | no | no | secondary | XLP | delta_capm | 0.36 (0.12) |
| k4_independent | no | no | no | secondary | XLRE | delta_capm | 0.32 (0.12) |
| k4_independent | no | no | no | secondary | XLU | delta_capm | 0.46 (0.16) |
| k4_independent | no | no | no | secondary | XLV | delta_capm | 0.22 (0.10) |
| k4_independent | no | no | no | secondary | XLY | delta_capm | -0.224 (0.050) |
| k4_independent | no | no | no | secondary | XLB | delta_ff_mkt | 0.097 (0.033) |
| k4_independent | no | no | no | secondary | XLC | delta_ff_mkt | 0.014 (0.041) |
| k4_independent | no | no | no | secondary | XLE | delta_ff_mkt | 0.558 (0.066) |
| k4_independent | no | no | no | secondary | XLF | delta_ff_mkt | 0.125 (0.033) |
| k4_independent | no | no | no | secondary | XLI | delta_ff_mkt | 0.093 (0.036) |
| k4_independent | no | no | no | secondary | XLK | delta_ff_mkt | -0.109 (0.049) |
| k4_independent | no | no | no | secondary | XLP | delta_ff_mkt | 0.25 (0.11) |
| k4_independent | no | no | no | secondary | XLRE | delta_ff_mkt | 0.24 (0.11) |
| k4_independent | no | no | no | secondary | XLU | delta_ff_mkt | 0.37 (0.16) |
| k4_independent | no | no | no | secondary | XLV | delta_ff_mkt | 0.213 (0.095) |
| k4_independent | no | no | no | secondary | XLY | delta_ff_mkt | -0.238 (0.044) |

## RQ3: forecast comparisons (SPEC 8.5, 8.11)

| family | A | B | n | mean difference | p EWC | p SB | p decision | Holm p | top-5 share | p without episodes |
|---|---|---|---|---|---|---|---|---|---|---|
| primary | hmm_rolling | ols126_t | 416 | -1.782 | < 0.001 | < 0.001 | < 0.001 | < 0.001 | 0.17 | < 0.001 |
| primary | hmm_rolling | static_rolling | 416 | 0.868 | < 0.001 | < 0.001 | < 0.001 | < 0.001 | 0.19 | < 0.001 |
| secondary | hmm_frozen | hmm_rolling | 416 | -1.305 | 0.0041 | 0.0016 | 0.0041 | - | 0.18 | 0.0031 |
| secondary | hmm_frozen | static_rolling | 416 | -0.437 | 0.11 | 0.056 | 0.11 | - | -0.10 | 0.066 |
| secondary | hmm_frozen | ols126_gauss | 416 | -2.948 | < 0.001 | < 0.001 | < 0.001 | - | 0.14 | < 0.001 |
| secondary | hmm_frozen | ols126_t | 416 | -3.088 | < 0.001 | < 0.001 | < 0.001 | - | 0.14 | < 0.001 |
| secondary | hmm_rolling | ols126_gauss | 416 | -1.642 | < 0.001 | < 0.001 | < 0.001 | - | 0.10 | < 0.001 |
| secondary | static_rolling | ols126_gauss | 416 | -2.511 | < 0.001 | < 0.001 | < 0.001 | - | 0.11 | < 0.001 |
| secondary | static_rolling | ols126_t | 416 | -2.651 | < 0.001 | < 0.001 | < 0.001 | - | 0.16 | < 0.001 |
| secondary | ols126_gauss | ols126_t | 416 | -0.140 | 0.069 | 0.043 | 0.069 | - | 0.85 | 0.063 |

## Calibration (SPEC 8.6; no decisions)

| forecaster | ticker | n | coverage | p Kupiec | p Ljung-Box |
|---|---|---|---|---|---|
| hmm_frozen | XLB | 416 | 0.942 | < 0.001 | 0.87 |
| hmm_frozen | XLC | 416 | 0.962 | 0.017 | 0.16 |
| hmm_frozen | XLE | 416 | 0.954 | 0.0013 | 0.095 |
| hmm_frozen | XLF | 416 | 0.887 | < 0.001 | < 0.001 |
| hmm_frozen | XLI | 416 | 0.923 | < 0.001 | 0.0011 |
| hmm_frozen | XLK | 416 | 0.841 | < 0.001 | < 0.001 |
| hmm_frozen | XLP | 416 | 0.889 | < 0.001 | 0.16 |
| hmm_frozen | XLRE | 416 | 0.981 | 0.91 | 0.028 |
| hmm_frozen | XLU | 416 | 0.976 | 0.57 | 0.63 |
| hmm_frozen | XLV | 416 | 0.875 | < 0.001 | 0.51 |
| hmm_frozen | XLY | 416 | 0.945 | < 0.001 | 0.62 |
| hmm_rolling | XLB | 416 | 0.942 | < 0.001 | 0.76 |
| hmm_rolling | XLC | 416 | 0.964 | 0.035 | 0.0033 |
| hmm_rolling | XLE | 416 | 0.957 | 0.0033 | 0.086 |
| hmm_rolling | XLF | 416 | 0.894 | < 0.001 | < 0.001 |
| hmm_rolling | XLI | 416 | 0.925 | < 0.001 | 0.0015 |
| hmm_rolling | XLK | 416 | 0.880 | < 0.001 | < 0.001 |
| hmm_rolling | XLP | 416 | 0.913 | < 0.001 | 0.22 |
| hmm_rolling | XLRE | 416 | 0.983 | 0.63 | 0.021 |
| hmm_rolling | XLU | 416 | 0.976 | 0.57 | 0.48 |
| hmm_rolling | XLV | 416 | 0.921 | < 0.001 | 0.25 |
| hmm_rolling | XLY | 416 | 0.959 | 0.0076 | 0.53 |
| static_rolling | XLB | 416 | 0.938 | < 0.001 | 0.052 |
| static_rolling | XLC | 416 | 0.966 | 0.070 | 0.029 |
| static_rolling | XLE | 416 | 0.952 | < 0.001 | 0.0063 |
| static_rolling | XLF | 416 | 0.882 | < 0.001 | < 0.001 |
| static_rolling | XLI | 416 | 0.928 | < 0.001 | < 0.001 |
| static_rolling | XLK | 416 | 0.865 | < 0.001 | < 0.001 |
| static_rolling | XLP | 416 | 0.911 | < 0.001 | 0.091 |
| static_rolling | XLRE | 416 | 0.976 | 0.57 | < 0.001 |
| static_rolling | XLU | 416 | 0.966 | 0.070 | 0.22 |
| static_rolling | XLV | 416 | 0.894 | < 0.001 | 0.33 |
| static_rolling | XLY | 416 | 0.938 | < 0.001 | 0.56 |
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
| Select Sector capping rule | XLB | 1503 / 486 | -0.074 | 3.62 | 0.0014 | 0.0017 | 21% of 984 | 0.952 |
| Select Sector capping rule | XLC | 1503 / 486 | -0.116 | 8.06 | < 0.001 | < 0.001 | 80% of 984 | 1.000 |
| Select Sector capping rule | XLE | 1503 / 486 | -0.335 | 8.61 | < 0.001 | < 0.001 | 99% of 984 | 0.840 |
| GICS 2023 reclassification | XLF | 1123 / 866 | -0.206 | 13.00 | < 0.001 | < 0.001 | 88% of 984 | 1.000 |
| Select Sector capping rule | XLF | 1503 / 486 | 0.144 | 6.31 | < 0.001 | < 0.001 | 88% of 984 | 0.866 |
| GICS 2023 reclassification | XLI | 1123 / 866 | -0.101 | 4.67 | < 0.001 | < 0.001 | 41% of 984 | 0.975 |
| Select Sector capping rule | XLI | 1503 / 486 | 0.066 | 0.99 | 0.43 | 0.43 | 41% of 984 | 0.087 |
| GICS 2023 reclassification | XLK | 1123 / 866 | 0.092 | 5.26 | < 0.001 | < 0.001 | 65% of 984 | 0.464 |
| Select Sector capping rule | XLK | 1503 / 486 | -0.081 | 10.41 | < 0.001 | < 0.001 | 65% of 984 | 0.749 |
| GICS 2023 reclassification | XLP | 1123 / 866 | -0.097 | 3.38 | 0.0026 | 0.0026 | 99% of 984 | 0.117 |
| Select Sector capping rule | XLP | 1503 / 486 | -0.187 | 4.80 | < 0.001 | < 0.001 | 99% of 984 | 0.236 |
| Select Sector capping rule | XLRE | 1503 / 486 | -0.211 | 11.03 | < 0.001 | < 0.001 | 91% of 984 | 0.640 |
| Select Sector capping rule | XLU | 1503 / 486 | -0.166 | 3.40 | 0.0024 | 0.0027 | 87% of 984 | 0.250 |
| Select Sector capping rule | XLV | 1503 / 486 | -0.225 | 12.22 | < 0.001 | < 0.001 | 99% of 984 | 0.706 |
| GICS 2023 reclassification | XLY | 1123 / 866 | 0.192 | 5.91 | < 0.001 | < 0.001 | 96% of 984 | 0.587 |
| Select Sector capping rule | XLY | 1503 / 486 | 0.009 | 4.90 | < 0.001 | < 0.001 | 96% of 984 | 0.484 |

## Coherence check (SPEC 8.10)

| ticker | implied static CAPM beta | K = 1 CAPM beta | difference |
|---|---|---|---|
| XLB | 0.913 | 0.913 | 0.000 |
| XLC | 0.955 | 0.955 | -0.000 |
| XLE | 0.915 | 0.915 | 0.000 |
| XLF | 0.972 | 0.972 | 0.000 |
| XLI | 0.938 | 0.938 | 0.000 |
| XLK | 1.242 | 1.242 | -0.000 |
| XLP | 0.494 | 0.494 | 0.000 |
| XLRE | 0.773 | 0.773 | 0.000 |
| XLU | 0.571 | 0.571 | 0.000 |
| XLV | 0.655 | 0.655 | 0.000 |
| XLY | 1.089 | 1.089 | -0.000 |

