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

Added with v1.0.0.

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
