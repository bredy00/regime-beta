# regime-beta

Do sector betas change with the state of the market? This repository fits a hidden Markov model with one market regime shared by the eleven S&P 500 sector ETFs. Inside each regime it estimates their Fama–French five-factor loadings and CAPM betas, with certified optima, standard errors that stay honest when the model is wrong, and a locked, pre-registered evaluation.

Status: Stage 1 in progress, target v1.0.0. Design in [docs/SPEC.md](docs/SPEC.md) (version 7), build order in [docs/PLAN.md](docs/PLAN.md), and how to start the build with Claude Code in [docs/START.md](docs/START.md). The pre-registration is the git tag `prereg-v7`, and `prereg.lock` makes any later change to a decision or an experiment visible. After the first download the lock also records the SHA-256 of the raw data, so the data cannot be fetched again once results are known without an amendment saying so.

## Questions

1. How much do the five-factor loadings and CAPM betas of the sector ETFs change between the calmest and the most volatile market regime? Does the beta of the defensive sectors (XLU, XLP, XLV) change, and does it stay below 1 under stress? Do sector betas move closer together or further apart?
2. How many regimes does the data support, and do factors and sector returns share their fat-tail scale within a regime?
3. Does the regime model predict sector returns, given the same-day factors, better than a rolling-window regression and better than the same model without regimes? Are its predictive densities calibrated?

The statistic, test and decision rule for each question were fixed before any real data was fitted (SPEC 8.11). So was the power the design can expect (SPEC 8.13). Changes in beta of about 0.15 to 0.20 or more should be detectable. Smaller ones mostly will not be, and equivalence within ±0.10 cannot be shown, so every contrast also reports the smallest change the data rule out. The number of regimes BIC finds is expected to be small even if the market has more (SPEC 8.13), so question 2's answer is read as a lower bound. The sample ends on 2026-08-31 and the test period starts on 2025-01-02, both fixed in advance.

## Method (Stage 1)

- **Data.** Daily excess returns of XLB, XLC, XLE, XLF, XLI, XLK, XLP, XLRE, XLU, XLV and XLY from 1 October 2018 to 31 August 2026, with Mkt-RF, SMB, HML, RMW and CMA from the Kenneth French Data Library. Quality gates include a lead–lag alignment test and a check that neither source stops before the fixed end date. Two index events inside the sample are tested for and checked with a robustness run, not modelled: the March 2023 GICS reclassification (XLK, XLF, XLI, XLY, XLP) and the September 2024 Select Sector capping rule. The French library rebuilds its factors at every update, so the raw files of the first download are locked by their SHA-256.
- **Model.** A K-state Markov chain shared by all sectors. In regime k the factors follow a five-dimensional Student-t, and the sector returns follow a five-factor regression with regime-specific intercepts and loadings and an eleven-dimensional Student-t residual with full covariance. The fat-tail scale of factors and residuals is either independent or shared (factors and returns jointly t), and the data choose which.

$$
f_t \mid S_t = k \sim t_5\!\left(\mu_k, \Sigma^f_k, \nu^f_k\right), \qquad
y_t \mid f_t, S_t = k \sim t_{11}\!\left(\alpha_k + \beta_k f_t,\ \Sigma^\varepsilon_k,\ \nu^\varepsilon_k\right)
$$

- **Estimation.**
  - Small-EM with volatility-binned, split and random starts.
  - Every long run is polished, and degenerate optima are dropped.
  - Newton steps on exact JAX derivatives.
  - Every fit carries a certificate (gradient below 1e-6; a positive definite, well-conditioned information matrix), a reliability flag (its optimum was reached at least three times) and an answer-stability flag (optima within 5 nats of the best give the same contrasts to within 0.05).
- **Uncertainty.**
  - Observed-information standard errors.
  - Robust standard errors from the EWC long-run variance of each quantity's influence series.
  - A parametric bootstrap with posterior-overlap label alignment.
  - Every decision uses the more conservative of the bootstrap and robust p-values. Scale parameters are flagged because no method covers them reliably under within-regime volatility clustering.
- **Selection.** K from 1 (no regimes) to 4, crossed with the two scale links, chosen by BIC among certified, reliable, answer-stable fits, with BIC weights and Kass–Raftery evidence labels. That answers question 2. BIC is conservative at this size: in simulations of a market with three regimes it never chose three. So questions 1 and 3 use at least three regimes, BIC may add a fourth, and every number of regimes is reported side by side.
- **Diagnostics.** Agreement of the regime path with a factor-only HMM shows whether the regimes are market states or partly beta regimes. Break tests at the two index events show whether a composition change moved a sector's loadings. They condition on the factor-only regimes, so a calmer market after an event is not mistaken for a change in the ETF, and a sector in both events gets both shifts in one regression, so one event's change is not blamed on the other.
- **Forecast evaluation.**
  - Forecasters are compared on the conditional log score `log p(y_t | f_t, past)`, with rolling-origin refits.
  - The tests use the EWC long-run variance and a stationary bootstrap.
  - The competitors include a rolling regression, with a leverage adjustment and shrunk residual correlations so that it is not a straw man, and the same model without regimes, which separates the value of regimes from that of a longer estimation window.
  - Calibration is checked with interval coverage and with Ljung–Box tests on squared PIT z-scores.

## Quick start

Requires [uv](https://docs.astral.sh/uv/). JAX installs as an ordinary CPU wheel on Windows, macOS and Linux.

```
uv sync
uv run pytest
uv run regime-beta all        # fetch, fit, bootstrap, evaluate, report, checksums
uv run regime-beta verify     # confirm the artifacts match their checksums
uv run regime-beta prereg --check
```

Robustness and ablation runs are separate experiments, for example `uv run regime-beta all --config configs/ablation_gaussian.toml`.

## Layout

```
configs/                 experiments: default.toml, ablation_*.toml, robust_*.toml, smoke.toml (tests)
docs/SPEC.md             design: data, model, estimation, inference, evaluation, architecture, tests
docs/PLAN.md             day-by-day build plan with its checkpoints
docs/START.md            the owner's checklist and the prompts that start the build
prereg.lock              hashes of the pre-registered decisions and, after the first download, of the raw data
src/regime_beta/
  prereg.py              pre-registration lock
  data/                  downloads, caching, French parser, panel, quality gates
  core/                  random keys, linear algebra, Student-t, HMM recursions, test statistics
  model/                 model spec, parameters and bijector, likelihood, moments, simulation
  inference/             EM, refinement and certificate, information, robust errors, bootstrap
  evaluation/            selection, forecasters, calibration, betas, diagnostics
  experiment/            orchestration, artifact contracts and versioned artifacts
  report/                figures and tables
tests/                   offline tests, fixtures and golden fits
results/, figures/       outputs of the committed runs
data/                    downloaded and processed data (not committed)
```

## Roadmap

| Stage | Release | Content |
|---|---|---|
| 1 | v1 | Regime-switching five-factor model: certified maximum likelihood, robust and bootstrap inference, pre-registered difference, equivalence, level and dispersion tests (this release) |
| 2 | v2 | Bayesian fit: NUTS on the same likelihood, or Gibbs sampling with forward-filtering backward-sampling; label-switching control |
| 3 | v3 | Betas that drift inside each regime: regime-switching state-space model with the Kim filter |
| 3.5 | v3.5 | Dual Kalman filter: joint estimation of time-varying betas and slowly moving parameters |
| 4 | v4 | t-EGARCH conditional volatility for factors and residuals, feeding conditional beta forecasts; it also addresses the within-regime volatility clustering that Stage 1 can only flag |
| Extension | | Regime-conditional covariance matrices with shrinkage for portfolio construction |

Every stage plugs into the same data layer, prediction-error interface, forecaster protocol, artifact contracts and evaluation (SPEC section 10).

## Results

The pre-registered analysis on the recorded data, reported row by row as SPEC 8.11 requires, whatever the outcome. Full tables: `results/default/tables.md`; robustness runs side by side: `results/robustness.md`.

**Provenance.** Pre-registration: tag `prereg-v7` at commit `daa326878dd0`, with two amendments in SPEC section 15: A1 (2026-10-30, prices from Interactive Brokers) and A2 (2026-11-18, composition breaks reported descriptively). Data vintage recorded in `prereg.lock` by commit `541dcfc` on 2026-11-17: IBKR adjusted closes fetched on 2026-11-17 and the French factors downloaded on 2026-10-30, built from the 202609 CRSP database. 1,989 trading days from 2018-10-01 to 2026-08-31: 1,573 train, 416 test from 2025-01-02. Every artifact in `results/` and `figures/` came from two clean runs of all eight experiments on the recorded data, which agree bit for bit apart from their timings (PLAN R4). Every acceptance criterion of SPEC 13 holds except item 5: the default bootstrap excluded 415 of 1,999 replicates (20.76%) against a limit of 5%. The cause and why no decision depends on it are under Uncertainty in RQ1 and in the note under SPEC 13 item 5.

### What the regimes are

BIC chooses three regimes with a shared fat-tail scale (`k3_shared`), and they behave more like eras than recurring market states. They are very persistent (expected durations 391, 282 and 188 trading days, with robust standard errors 289, 203 and 134) and almost certain day by day (the average posterior probability of the assigned regime is at least 0.997). On the most likely (Viterbi) path the middle regime, by market variance, runs from October 2018 to early March 2020, the most volatile from March 2020 to June 2022, the middle again to July 2023, and the calmest from July 2023 to the end of the sample, apart from 4 days in November 2024 and 7 days in April 2025 in the most volatile regime. So the calmest regime holds 88% of the days of the 2025 tariff drawdown, the middle regime the whole Q4 2018 sell-off, and the most volatile 57% of the COVID crash and 63% of the 2022 bear market, the middle regime the rest. A Student-t HMM of the factors alone agrees with the model's regimes on 53% of days (correlation of the top-regime probabilities 0.45), below the 0.8 of SPEC 8.9, so these are partly beta regimes rather than market states. Read every contrast below with that in mind: "top minus bottom" compares the stress spells of 2020 to 2022 with the calm years from mid-2023 as much as stress with calm.

### RQ2: how many regimes?

| Model (full sample) | log L | BIC | BIC weight | AIC | ICL | Out-of-sample score | Best hits | Eligible |
|---|---|---|---|---|---|---|---|---|
| `k1_independent` | -30047.2 | 61264.2 | 0 | 60402.5 | 61264.2 | -13.116 | 1 | yes |
| `k1_shared` | -29806.0 | 60774.1 | < 0.001 | 59918.0 | 60774.1 | -13.042 | 1 | yes |
| `k2_independent` | -28897.4 | 60149.3 | < 0.001 | 58414.8 | 60158.6 | -12.904 | 8 | yes |
| `k2_shared` | -28663.3 | 59665.9 | < 0.001 | 57942.5 | 59667.6 | -12.843 | 8 | yes |
| `k3_independent` | -28088.0 | 59730.6 | < 0.001 | 57112.0 | 59741.8 | -12.714 | 8 | yes |
| **`k3_shared`** | -27892.2 | **59316.2** | 1.0 | 56714.4 | **59329.4** | -12.479 | 8 | yes |
| `k4_independent` | -27599.4 | 59968.8 | 0 | 56454.9 | 60003.0 | -12.689 | 1 | no: unreliable |
| `k4_shared` | -27411.4 | 59562.4 | 0 | **56070.8** | 59605.4 | **-12.477** | 4 | no: answer-unstable (spread 0.205) |

The out-of-sample score is the mean conditional log score per test day (416 days, nats) of each candidate's train fit, frozen, as for `hmm_frozen` (SPEC 8.3). Every fit is certified. Best hits counts the long EM runs that reached the best optimum, and a fit needs three to be reliable (6.3); at K = 1 a single run replaces the search and is reliable by definition. Every candidate except the two at K = 4 is reliable and answer-stable, with no competitive optimum.

- **Three regimes, shared scale.** `k3_shared` beats the next eligible fit, `k2_shared`, by 349.6 BIC points: very strong on the Kass–Raftery scale. ICL agrees. The shared scale wins at every K, by 414.4 BIC points at K = 3, so factors and sector returns share their fat-tail scale within a regime.
- **Where the other criteria disagree.** AIC and the out-of-sample score prefer `k4_shared`, by a hair out of sample (0.002 nats per day), but it fails answer stability: optima within the competitive window differ by up to 0.205 in the contrasts. Both agree with BIC that three regimes beat two. As SPEC 8.1 says, the eligible BIC choice decides.
- **Against the design (8.13).** In the design's own three-regime model BIC never found three regimes, so three here is more than the design expected; RQ2's answer is still a lower bound.
- **Train sample.** The BIC minimum over all certified train fits is `k3_shared`, but it is answer-unstable (spread 0.183) and not eligible. The eligible choice is `k2_shared`, 290.2 BIC points ahead of `k3_independent`, so the analysis model for RQ3 is raised to three regimes (SPEC 8.1) and is `k3_independent`. That rule costs RQ3 some accuracy: out of sample `k3_independent` scores 0.235 nats per day below `k3_shared`.

### RQ1: do sector betas change between regimes?

Contrasts are top minus bottom regime by market variance, in the analysis model `k3_shared`. Decisions use `p_dec = max(p_boot, p_rob)` (7.8).

| Primary (Holm, α = 0.05, δ = 0.10) | Δ CAPM beta (se_rob) | p_rob | Adjusted p | Class | Exclusion bound |
|---|---|---|---|---|---|
| XLU | 0.18 (0.12) | 0.14 | 0.14 | inconclusive | 0.38 |
| XLP | 0.277 (0.077) | < 0.001 | 0.0057 | meaningful difference | 0.41 |
| XLV | 0.195 (0.069) | 0.0060 | 0.012 | meaningful difference | 0.31 |

- **XLP and XLV: meaningful differences.** XLP's CAPM beta is 0.28 higher in the top regime than in the bottom one, XLV's 0.20 higher. XLU's change is not distinguishable from zero; changes above 0.38 are ruled out. The design expected changes of 0.15 to 0.20 or more to be found and "inconclusive" for smaller ones (8.13). These rises rest on the years after March 2023: the sample that ends before the 2023 reclassification does not show them (see Robustness).
- **Most of the contrast is the calm era.** XLP's CAPM beta is 0.224 (0.050) in the calm regime, against 0.510 (0.037) in the middle regime and 0.501 (0.058) in the most volatile; XLV's is 0.458 (0.049) against 0.729 (0.038) and 0.653 (0.048). Between the middle and the most volatile regime the defensive betas barely move. The contrast measures how low they are in the calm years since mid-2023, when XLK's CAPM beta is 1.417 (0.053), more than how they rise under stress. XLU is the exception: its beta rises across the three regimes, 0.353 (0.046), 0.405 (0.080) and 0.532 (0.111), but not decisively.
- **Levels: below 1 under stress.** Top-regime CAPM betas are 0.53 (0.11) for XLU, 0.501 (0.058) for XLP and 0.653 (0.048) for XLV; each is below 1 with Holm-adjusted p = 0.0019.
- **Dispersion: betas move closer together.** The log ratio of the spread of the eleven CAPM betas, top over bottom regime, is −0.53 (0.16), p = 0.0015: in the volatile regime the sector betas are less dispersed.
- **Secondary (Benjamini–Hochberg, q = 0.10).** The CAPM-beta contrast is a meaningful difference for 8 of 11 sectors and inconclusive for XLC, XLI and XLU; the five-factor market-loading contrast gives the same split. The largest are XLE, +0.72 (0.19), and the falls of XLK, −0.220 (0.068), and XLY, −0.119 (0.061). Full rows in `tables.md`.
- **Sensitivity to K (no decisions; table below).** The certified two-regime model gives similar primary contrasts. The ineligible K = 4 fit gives larger ones with the same top-regime betas to three digits: the most volatile regime is stable across K, the calmest is not.
- **Uncertainty.** The robust standard errors run 1.25 times the observed-information ones at the median (up to 3.4), and above the design's 0.050 to 0.064: the model is misspecified to a degree the robust errors are built for. The parametric bootstrap excluded 415 of 1,999 replicates (20.8%, above the 5% flag of 7.4). With regimes this persistent, a simulated panel often never visits one of them, and its three-regime refit is degenerate: replaying the bootstrap's simulations with the same keys, 1,587 of the 1,999 paths visit every regime for at least 30 days, and 1,584 replicates are kept. So `se_boot` describes panels that, like the observed one, visit every regime, and is probably smaller than an unconditional one. Decisions take the larger of the bootstrap and robust p-values, so an optimistic bootstrap cannot create a rejection: every rejection here also holds on the robust p-value alone, and XLU's bootstrap p-value of 0.012 does not overrule its robust 0.14.

Sensitivity to K (8.8): the RQ1 statistics at every certified K with the analysis model's shared link, estimate (se_rob), no p-values and no decisions. Every row, the secondary family included, is in `tables.md`.

| Model | Eligible | Δ CAPM XLU | Δ CAPM XLP | Δ CAPM XLV | Top-regime β XLU | Top-regime β XLP | Top-regime β XLV | Log dispersion ratio |
|---|---|---|---|---|---|---|---|---|
| `k2_shared` | yes | 0.115 (0.084) | 0.284 (0.060) | 0.232 (0.056) | 0.474 (0.072) | 0.515 (0.036) | 0.696 (0.031) | −0.44 (0.12) |
| **`k3_shared`** (analysis) | yes | 0.18 (0.12) | 0.277 (0.077) | 0.195 (0.069) | 0.53 (0.11) | 0.501 (0.058) | 0.653 (0.048) | −0.53 (0.16) |
| `k4_shared` | no | 0.35 (0.14) | 0.52 (0.15) | 0.31 (0.14) | 0.53 (0.11) | 0.501 (0.058) | 0.653 (0.048) | −0.91 (0.19) |

### RQ3: does the regime model forecast better?

Mean difference in the conditional log score per test day (416 days), first model minus second:

| Comparison | Mean difference | Adjusted p (Holm) | Design expectation (8.13) |
|---|---|---|---|
| `hmm_rolling` against `ols126_t` | −0.723 | < 0.001 | +0.62 |
| `hmm_rolling` against `static_rolling` | +0.776 | < 0.001 | +0.144 |

- **Regimes help, rolling windows help more.** The regime model beats the same model without regimes by far more than the design expected, but loses to a 126-day rolling regression with t errors, which the design expected it to beat in every panel. Both point the same way: the loadings drift over time, which a rolling window follows and three regimes follow only in part.
- **Secondary (no decisions).** The regime model also loses to the Gaussian rolling regression (−0.583, p = 0.0069), and the frozen regime model, fitted once on the train sample, scores 0.800 worse than the rolling one. The five most influential test days account for 8% of each primary difference, and both primary differences stay significant without the episode days (p < 0.001). At the 98% level the regime models' intervals are too narrow: `hmm_rolling` covers 90% to 98% of test days and Kupiec's test rejects for 9 of 11 sectors, against 1 of 11 for `ols126_t`.
- **Beta paths (8.7).** Over the test period the filtered regime loadings of `M_A_train` barely move with the rolling regression's: correlations −0.13 to 0.00 for XLK, XLU, XLE and XLF, mean absolute gaps 0.12 to 0.45 (XLE the largest), and their daily changes line up best at lags between −10 and +18 days, with cross-correlations of 0.15 at most.

### Composition breaks (8.9 and A2; descriptive, no decisions)

The break regressions reject at most ordinary dates as well as at the events, because the loadings drift within regimes, so their p-values say little on their own (A2). Per sector, the same test rejects at 18% (XLB) to 100% (XLP, XLV) of the 984 placebo days. Three event statistics sit above essentially every ordinary day: XLC and XLB at the 2024 capping rule (percentiles 1.000 and 0.996) and XLF at the 2023 GICS reclassification (1.000). XLK, the sector both events changed most, sits at 0.44 and 0.58: its shifts look like its ordinary drift. The analysis before the first event is in the robustness table.

### Diagnostics (8.11)

No decision is fragile (7.8). The ridge moves no scale matrix by more than 0.01% (4.4 flags it above 1%). Two transition probabilities are held fixed by the count rule of 6.5, each with fewer than one expected move: calm to middle and middle to calm. Every scale quantity (Σ, ν, the regime and static covariances; 702 of the 1,101 estimates) carries the scale flag of 7.2 and enters no decision. The robust-to-observed error ratios are under RQ1, the answer spreads under RQ2, and the regime source under "What the regimes are".

### Robustness (no decisions)

Each experiment of SPEC 9.7 reruns selection, inference and evaluation on its own. The table is `results/robustness.md`; "bootstrap replicates excluded" is the share of the analysis model's 1,999 replicates that the degeneracy rule removed.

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

- **Across the eight runs.** XLP and XLV are meaningful differences in every run whose analysis model has three or four regimes, and inconclusive in the two that fall back to two regimes (Gaussian tails, and the sample before 2023). XLU is a meaningful difference in three runs and inconclusive in five. Out of sample the regime model loses to the rolling t regression in every run (−0.58 to −1.78 nats per test day) and beats the same model without regimes in every run but the pre-2023 one (+0.37 to +0.87).
- **A shrinkage prior or a 2019 start changes nothing.** Both choose `k3_shared` and give the same classes, with the three primary contrasts within 0.005 of the default's.
- **Before the 2023 reclassification the defensive rises vanish.** On the sample to 2023-03-17 BIC chooses two regimes and both three-regime fits are answer-unstable, so the analysis model falls back to `k2_shared` (8.1). Its contrasts are 0.12 (0.13), −0.012 (0.060) and −0.089 (0.058), all inconclusive, where the same two-regime model on the full sample gives 0.115 (0.084), 0.284 (0.060) and 0.232 (0.056). Out of sample, on its own last 252 days, the regime model no longer beats the same model without regimes (−0.14, p = 0.25).
- **Three factors: the same answer, a conditioned bootstrap.** BIC again chooses `k3_shared`, and all three primary contrasts are meaningful differences, XLU's too at 0.244 (0.094). Its middle regime is a one-off era from October 2018 to February 2020 that the fitted chain never re-enters (transition probabilities into it below 1e-19), and the bootstrap starts each simulated panel in a regime drawn uniformly (7.4), so the 1,352 panels that start elsewhere never visit it. All 1,422 excluded replicates are degenerate (SPEC 6.9): in 948 the EM objective stopped being finite (`n_objective_not_finite`), and the other 474 had too few effective days or an ill-conditioned scale. None reached the iteration cap, in this run or any other. The 577 kept replicates start in that regime, as the observed panel does. The bootstrap and the robust p-values each reject all three primary contrasts, so no class depends on it.
- **Diagonal residual covariance: four regimes, larger contrasts.** BIC chooses `k4_shared`, eligible here, and all three primary contrasts are meaningful differences, from 0.28 to 0.39. Out of sample the regime model loses to the rolling regression by much more (−1.71): without the residual correlations it scores 1.04 nats per test day worse than the default's, while its t benchmark, whose ν comes from the diagonal K = 1 fit as 8.3 says, moves by only 0.06.
- **Regimes from the factor–return relationship alone: XLU joins.** Without the factor block (SPEC 4.3) BIC again chooses three regimes, `k3_independent` (a shared scale needs the factor block), with the same eras, and all three primary contrasts are meaningful differences: 0.25 (0.11), 0.322 (0.052) and 0.221 (0.058). As in the default, the XLP and XLV contrasts come from the calm era (XLP's CAPM beta is 0.23 there against 0.54 and 0.55), while XLU's beta rises with volatility (0.36, 0.44, 0.61). Out of sample it matches the default (−0.73 and +0.77).
- **Gaussian emissions: no eras, nothing decided.** With Gaussian tails the three- and four-regime fits are answer-unstable (spreads 0.829 and 0.160), so the analysis model falls back to `k2_independent` (8.1). Its two regimes are not eras: the most likely path switches regime 301 times, the second regime marking short volatile spells. All three primary contrasts are inconclusive: 0.33 (0.17), 0.14 (0.11) and 0.051 (0.082). The bootstrap keeps every replicate. Out of sample it loses to the rolling t regression by −1.78, against the default's −0.72; that benchmark is exactly the default's, since its ν comes from the K = 1 independent t fit, fitted for this purpose (8.3).

### Figures

![CAPM betas by regime](figures/default/betas_by_regime.png)

![Smoothed regime probabilities](figures/default/regime_probabilities.png)

![Primary contrasts with intervals](figures/default/contrasts.png)

### Limitations

These results lean on the first six; the rest complete the list of SPEC section 14, in brief.

- **The regimes are partly eras and partly beta regimes** (the factors alone agree with them on 53% of days). The contrasts mix stress with time; a composition change or a slow drift in the loadings can be absorbed as a regime.
- **The loadings drift within regimes**, which the rolling regression follows better, and which makes the composition-break tests uninformative (A2).
- **The bootstrap conditions on visiting every regime** (20.8% of replicates excluded here, 71% in the three-factor run), so `se_boot` is probably too small; decisions take the larger p-value, and every rejection also holds on the robust one.
- **The defensive rises depend on the years after March 2023**, the same years as the 2023 and 2024 composition changes; this design cannot tell a change of regime from a change of composition there.
- **Power is modest by design**: changes below about 0.15 are often missed, and equivalence within ±0.10 cannot be shown.
- **Inference conditions on the analysis model**; the K-sensitivity table shows what other K would say.
- **Smoothed regime probabilities use future data.** They describe the past; anything resembling a trading signal must use filtered or predicted quantities.
- **Volatility clusters within regimes**, which Stage 1 does not model: the errors of scale parameters (regime variances, ν) are too small by any method tried, so they carry the scale flag and decide nothing. Stage 4 models the clustering.
- **The two kinds of error answer different worries.** The bootstrap assumes the model is right; the robust errors do not, but rely on asymptotics. Taking the more conservative of the two costs some power.
- **BIC is conservative about K at this size** and only a rough guide, so RQ2's answer is a lower bound in practice, and the floor of three regimes for RQ1 and RQ3 is a design choice made on simulated evidence, not a finding.
- **Nearly equal optima.** At K = 4 many optima lie within a few nats; answer stability checks only the optima the search found, and bootstrap replicates, refitted from the estimate, ignore which optimum is the global one.
- **Composition changes are tested, not modelled.** The break regressions are descriptive here (A2), and the run before the first event is the guard for RQ1.
- **Regime names are labels** from the ordering by market variance.
- **The data vintage is fixed** by the first download; another vintage of the French factors or of IBKR's adjusted prices would give slightly different numbers.
- **The comparison with the rolling regression mostly measures the estimation noise of 126-day windows** (in simulation even the model without regimes beat it by 0.45 nats per test day); the comparison with the model without regimes is the one that speaks to regimes.
- **Forecast tests at about 400 days.** The expanding windows sit outside the fixed-window theory, no test is well sized with rare, large score differences (hence the influence and episode-excluded checks), and the calibration checks have limited power.
- **Boundary parameters**, here the two fixed transitions, have no asymptotic standard errors; their uncertainty comes from the bootstrap only.
- **Data access and alignment.** Rebuilding the data needs an Interactive Brokers account with market data permission and a running IB Gateway, and IBKR's dividend adjustment may differ slightly from other vendors'. Small timing and close-price differences remain between the ETF closes and the CRSP-based factors, and expense ratios are inside the ETF returns.
- **The design analysis uses the prototype's realistic parameters**, not the real data, and the three-factor run uses the SMB and HML of the five-factor file.

## Data and licence

Code under the MIT licence. Factor data from the Kenneth R. French Data Library. Prices come from Interactive Brokers through IB Gateway and `ib_async`, which needs an IBKR account with market data permission for the ETFs. Prices are not redistributed here, so run `uv run regime-beta fetch` with IB Gateway running to download them.

## Key references

- Biernacki, C., Celeux, G. and Govaert, G. (2003). Choosing starting values for the EM algorithm for getting the highest likelihood in multivariate Gaussian mixture models. *Computational Statistics & Data Analysis* 41(3–4), 561–575.
- Fama, E. F. and French, K. R. (2015). A five-factor asset pricing model. *Journal of Financial Economics* 116(1), 1–22.
- Hamilton, J. D. (1989). A new approach to the economic analysis of nonstationary time series and the business cycle. *Econometrica* 57(2), 357–384.
- Lakens, D., Scheel, A. M. and Isager, P. M. (2018). Equivalence testing for psychological research: a tutorial. *Advances in Methods and Practices in Psychological Science* 1(2), 259–269.
- Lazarus, E., Lewis, D. J., Stock, J. H. and Watson, M. W. (2018). HAR inference: recommendations for practice. *Journal of Business & Economic Statistics* 36(4), 541–559.
- Pouzo, D., Psaradakis, Z. and Sola, M. (2022). Maximum likelihood estimation in Markov regime-switching models with covariate-dependent transition probabilities. *Econometrica* 90(4), 1681–1710.
- White, H. (1982). Maximum likelihood estimation of misspecified models. *Econometrica* 50(1), 1–25.

The full list is in the spec.
