# regime-beta: Stage 1 design specification, version 7

Status: approved for implementation, target release v1.0.0. Version 7, 2026-10-26; supersedes version 6 of 2026-10-23. This is the version to lock and tag as the pre-registration (9.9).

This file is the source of truth for Stage 1 and for the interfaces later stages build on. `docs/PLAN.md` gives the build order. A change to any decision here is first recorded in section 15 (Amendments), then made in code. Once `prereg.lock` exists, a test enforces this for sections 1 to 8 and for the values of every experiment in `configs/`.

"Must" marks a requirement that a test or an acceptance criterion checks. "Should" marks a default that may change through an amendment.

---

## 0. What version 7 changes

Version 6 checked the diagnostics and benchmarks under realistic conditions. Version 7 checks the one step every answer depends on, the choice of the number of regimes, and closes gaps in how the data and the index events are handled. Appendix A gives the review of version 6, Appendix B the earlier reviews, Appendix C the evidence.

1. **BIC no longer sets the number of regimes for RQ1 and RQ3.** In the design's own three-regime model, BIC never chose three regimes: it chose two in 19 of 22 simulated panels and one in 3. Each regime adds about 155 parameters, so BIC accepts one only if it adds about 600 nats of log-likelihood. The third regime added 167 to 415, although a three-regime fit matched the true regimes on 94% to 99% of days. Answering with BIC's two regimes would have cost real information: the contrasts kept a median 80% of their size (55% for XLP), and the regime forecaster's gain over the model without regimes fell from 0.14 to 0.10 nats per test day. RQ2 is still answered by BIC. RQ1 and RQ3 now use an analysis model with at least three regimes (`min_regimes`), and BIC may add a fourth. RQ1 makes no claim when BIC finds no regimes at all, because on data without regimes forced two-regime fits produced spurious contrasts (8.1, 8.13).
2. **Every RQ1 statistic at every K.** A new table reports the RQ1 statistics with their standard errors for every certified number of regimes, without decisions, so the README shows whether the answer depends on K (8.8).
3. **Composition breaks tested jointly, with HC3 errors.** XLF, XLI, XLK, XLP and XLY are listed in both index events. Tested one event at a time, a shift of 0.15 at one event was blamed on the other 48% to 58% of the time. Each ticker now gets one regression holding the shifts of every event that lists it, and the false alarms fell to 6% to 7%. HC3 errors then bring the error rate without any shift from 5.9% to 6.7% down to 5.1% to 5.3% (8.9).
4. **The data vintage is part of the pre-registration.** The French library rebuilds its factors at every update, from CRSP's new CIZ files since January 2025, and published factor returns differ with the download date (Akey, Robertson and Simutin 2023). After the first fetch, the SHA-256 of the raw files is written into `prereg.lock`. From then on `fetch` reuses exactly those files, refuses `--refresh`, and `fit` refuses any other data until an amendment allows a new vintage (3.5, 9.9).
5. **One panel per experiment.** Every experiment used to write the same `data/processed/panel.parquet`, so a robustness run with another window overwrote the default panel. Each experiment now has its own directory (3.3).
6. **No silently shortened sample.** Version 6 let the window end on "the last date both sources cover", which brought back the dependence on the fetch date that the fixed end removes. A new gate fails `fetch` if the panel ends more than 7 days before 2026-08-31 (3.1, 3.4).
7. **Smaller fixes.** Rolling-origin fits that fail certification are used for prediction and recorded, and an origin with only degenerate fits keeps the previous parameters (8.4). Episodes are now defined by a rule (every S&P 500 decline of 15% or more), which keeps the same four (8.9). T31 has a PLAN task, and stale comments in the configs are corrected.

---

## 1. Questions and scope

Sector exposures to common risk factors are usually quoted as one number per sector. Stage 1 asks whether those exposures move with the state of the market, using one hidden market regime shared by all eleven sectors.

- **RQ1.** How much do the Fama–French five-factor loadings and the CAPM-implied betas of the eleven S&P 500 sector ETFs change between the calmest and the most volatile market regime? In particular, does the beta of the defensive sectors (XLU, XLP, XLV) change, and does it stay below 1 in the most volatile regime? Do sector betas move closer together or further apart there? Changes below 0.10 count as negligible. The answer is given for the analysis model of 8.1, which uses BIC's number of regimes but at least `min_regimes` (three), and for every other number of regimes as a sensitivity check (8.8). If BIC selects one regime, RQ1 makes no claim.
- **RQ2.** How many regimes does the data support (one to four), and do factors and sector returns share their fat-tail scale within a regime?
- **RQ3.** Does a regime-switching model predict sector returns, given the same-day factors, better than a rolling-window regression and better than the same model without regimes? Are its predictive densities calibrated, and how do the two beta paths differ in timing?

The statistic, test and decision rule for each question are fixed in 8.11. The power the design can expect is stated in 8.13.

Out of scope for Stage 1: Bayesian inference, betas that drift within a regime, Kalman filters, GARCH, portfolio construction and trading rules. Section 10 says where each one plugs in.

---

## 2. Conventions

| Item | Convention |
|---|---|
| Time | Days t = 1, ..., T in formulas; 0-based arrays in code. A day is a trading day present in both data sources. |
| Regimes | k = 1, ..., K in formulas; 0-based in code. After ordering (6.10), regime 0 has the lowest market variance. |
| Sizes | N = 11 assets, F = 5 factors, `x_t = (1, f_t)` of length F + 1. |
| Units | Returns and factors in percent per day; covariances in %²; log-densities in nats. |
| Floating point | float64 everywhere. JAX runs on the CPU with 64-bit floats enabled at package import. A test must fail if any model array is float32. |
| Information sets | `I_t = {(f_s, y_s) : s <= t}`. Filtered means conditional on `I_t`; predicted means conditional on `I_{t-1}`; the conditional score conditions on `I_{t-1}` and `f_t`. |
| Randomness | `jax.random` keys only, derived from the config seed by `fold_in` with a purpose id and integer ids (9.6). No global random state. |
| Matrices | `B_k` has shape (F + 1, N): row 0 holds the intercepts, rows 1 to F the loadings. Scale matrices are stored as matrices and parametrised by their Cholesky factor. |
| Models | A candidate model is a pair (K, scale link), named `k{K}_{link}`, for example `k3_shared`. |
| Tests | A null hypothesis is rejected when its p-value, after any multiplicity adjustment, satisfies p ≤ α. |
| Output precision | Floats in CSV and JSON are written with 17 significant digits, so they round-trip exactly. Tables for people follow 8.12. |

Numerical tolerances, all set in the config:

| Name | Default | Meaning |
|---|---|---|
| `em_tol` | 1e-10 | relative change of the penalised objective that ends a long EM run |
| monotonicity | 1e-9 | relative drop of the objective that counts as an EM failure (fixed, not configurable) |
| `newton_gtol` | 1e-9 | Newton refinement stops once the largest gradient entry is below this |
| `grad_tol` | 1e-6 | largest gradient entry, in nats per unconstrained unit, allowed in a certified fit |
| `info_max_condition` | 1e10 | largest condition number of the information matrix in a certified fit |
| `min_transition_count` | 1 | off-diagonal transitions with fewer expected moves are boundary parameters |
| `bound_margin` | 1e-3 | ν closer than this to a bound is fixed just inside it |
| `distinct_tol` | 0.01 nats | polished objectives closer than this are the same optimum |
| `min_best_hits` | 3 | long runs that must reach the best optimum for a fit to be reliable |
| `competitive_window` | 5 nats | optima this close to the best must give contrasts within δ/2 of the best's for the fit to be answer-stable |

---

## 3. Data

### 3.1 Sources and window

| Item | Choice |
|---|---|
| Assets | XLB, XLC, XLE, XLF, XLI, XLK, XLP, XLRE, XLU, XLV, XLY (SPDR Select Sector ETFs) |
| Prices | Interactive Brokers daily bars through the TWS API (IB Gateway, client `ib_async`): `whatToShow = "ADJUSTED_LAST"`, the last-trade close adjusted for splits and dividends, with `barSizeSetting = "1 day"`, `useRTH = True` and no end date, for each ticker's contract `Stock(ticker, "SMART", "USD", primaryExchange="ARCA")`, recorded by its IBKR contract id (amendment A1) |
| Factors | Kenneth French Data Library, "Fama/French 5 Factors (2x3) [Daily]": Mkt-RF, SMB, HML, RMW, CMA, RF |
| Window | first return on 2018-10-01; last on 2026-08-31. `fetch` fails if either source stops more than 7 days before the end (3.4) |
| Calendar | inner join on date |

**Why 2018-10-01.** XLC launched in June 2018, but XLK and XLY were rebuilt after the close on 21 September 2018 for the new GICS communication services sector, and Alphabet, Facebook (now Meta), Netflix and others moved into XLC. Starting in October avoids that reshuffle. The window still contains the Q4 2018 sell-off, the COVID crash, the 2022 bear market and the 2025 tariff drawdown.

**Composition events inside the window.** Two later index events changed what some ETFs hold:

| Event | First day | ETFs | Change |
|---|---|---|---|
| GICS reclassification (S&P Dow Jones Indices and MSCI 2022), effective after the close on 17 March 2023 | 2023-03-20 | XLK, XLF, XLI, XLY, XLP | Visa, Mastercard, PayPal, Fiserv, Fidelity National Information, Global Payments, FleetCor and Jack Henry moved from XLK to XLF; ADP, Paychex and Broadridge from XLK to XLI; Target, Dollar General and Dollar Tree from XLY to XLP |
| Select Sector capping rule (S&P Dow Jones Indices 2024), effective before the open | 2024-09-23 | all, mainly XLK | the combined weight of the largest companies is now cut to 45% in proportion, instead of capping the smallest of them at 4.5% in turn |

Shares move between and within sectors all the time; these two are the discrete changes. Stage 1 does not model them, because a deterministic break inside a regime model would need its own design. Instead it tests for them (8.9), repeats the analysis on the sample before the first one (`robust_pre_2023`, 9.7), and reports both in the README. Both dates are in `[[evaluation.composition_events]]`.

No other discrete change took effect inside the window. The GICS consultation that S&P Dow Jones Indices and MSCI opened in July 2026 runs to 30 October 2026, and any change it brings will be announced by November 2026 (S&P Dow Jones Indices and MSCI 2026). S&P Dow Jones Indices' 2026 consultation on very large companies left the S&P 500's eligibility rules, from which the Select Sector indices are drawn, unchanged (S&P Dow Jones Indices 2026).

**Why a fixed end.** With an open end, the analysis would depend on the day the data were fetched, and repeated fetching would become a hidden choice. The end date is fixed before any data is seen. A source that lags would shorten the sample by itself and bring the same dependence back, so `fetch` fails instead of truncating (3.4). The French library's September 2026 update already covers August 2026.

### 3.2 Construction

1. Download prices from 14 calendar days before the start, so that the first return exists. Simple return `r[i,t] = P[i,t] / P[i,t-1] - 1`; the return on day t uses the closes of t − 1 and t.
2. Excess return in percent: `y[i,t] = 100 * r[i,t] - RF[t]`. Simple, not log, returns, because the factors are simple returns and the factor model is linear in them.
3. Inner-join on date. Keep dates in the window where all eleven returns and all factors exist. Drop the rest and record each dropped date with its reason.
4. Split by date: days from `data.test_start` (2025-01-02) on are `test`, earlier days `train`. With the full window the test period has about 415 days (about 21% of the sample) and contains the 2025 tariff drawdown.

### 3.3 Panel contract

Each experiment writes its own panel, `data/processed/<experiment>/panel.parquet`, because the robustness experiments change the window or the factors (9.7) and must never overwrite the default panel. Raw files in `data/raw/` are shared. The panel must have:

- index `date`: timezone-naive dates, unique, strictly increasing;
- column `split`: `"train"` or `"test"`, all train days before all test days;
- the factor columns in config order, then `RF`, then the tickers in config order;
- every numeric column float64 in percent per day, with no missing or non-finite value.

In memory, models receive a `PanelArrays` value (`core/arrays.py`): `dates`, `F` (T × F), `Y` (T × N), `test_mask` (bool, length T), `factor_names`, `tickers`.

**data_id.** The first 16 hexadecimal characters of the SHA-256 of: the column names joined by commas, the dates as int64 days since 1970-01-01, and the numeric values as float64 in C order. It identifies the panel independently of the parquet library version, and every artifact records it.

`data/processed/<experiment>/panel_meta.json` records:

- the source URLs and download timestamps;
- `raw_sha256`, the SHA-256 of each raw file by role (`etf_prices`, `french_factors`), which is the data vintage of 3.5, the IBKR contract id of each ticker, and the `ib_async` and IB Gateway server versions;
- the CRSP vintage line of the French file (the "created using the YYYYMM CRSP database" sentence);
- the first and last dates per source and the effective window;
- T, T_train, T_test, the dropped dates and the QA report.

### 3.4 Quality gates

A FAIL stops `fetch`; a WARN is recorded in `panel_meta.json` and printed.

| Check | Rule | Level |
|---|---|---|
| Dates | unique and strictly increasing in each source | FAIL |
| Coverage | each ticker covers at least 95% of the factor dates in the window | FAIL |
| Finite values | no NaN or infinity after the join | FAIL |
| Risk-free rate | every RF value in [-0.01, 0.1] %/day | FAIL |
| Alignment | correlation of the equal-weighted sector excess return with Mkt-RF at lag 0 exceeds the largest absolute correlation at lags −1 and +1 by at least 0.5 | FAIL |
| Split | at least 1,000 train days and 250 test days | FAIL |
| Window end | the last panel date lies at most `end_gap_days` (7) calendar days before `data.end` | FAIL |
| Large moves | any daily excess return above 15% in absolute value is listed (not removed) | WARN |
| Stale prices | a run of 3 or more consecutive zero returns in one ticker is listed | WARN |
| Calendar | dates present in only one source are listed | WARN |

The alignment gate exists because an off-by-one-day merge would leave every number plausible and every beta wrong. Lag-0 correlation should be near 0.98 and lag ±1 near zero. The window-end gate exists because a factor file that ends a month early would quietly shorten the test period; seven days leave room for holidays.

### 3.5 Raw files and caching

- Raw downloads go to `data/raw/` with the download date in the name, plus a JSON sidecar (URL or tickers, timestamp, library version, SHA-256). They are never edited by hand.
- The newest cached file is reused unless `--refresh` is given. Adjusted history is recomputed after every dividend, so the cached snapshot, not a fresh download, is what makes a run reproducible.
- **The data vintage is part of the pre-registration.** The French library rebuilds its factors at every update, and from January 2025 it builds them from CRSP's new CIZ files (French, "Changes in CRSP Data"). Published factor returns differ substantially depending on when they were downloaded, mostly because the construction method changed (Akey, Robertson and Simutin 2023). A fetch after the results were seen could therefore change them, and repeated fetching would become a hidden choice. So the SHA-256 digests of the raw files behind the first panel are written into `prereg.lock` before any fit (9.9). From then on `fetch` builds every panel from exactly those raw files, `fetch --refresh` is refused, and `fit` refuses a panel built from other raw files, until an amendment allows a new vintage.
- The French CSV is parsed by keeping the header row `,Mkt-RF,SMB,HML,RMW,CMA,RF` and the lines whose first field is exactly eight digits. A missing-value code (−99.99 or −999) or a non-numeric field must raise an error.
- No data is committed (market data received through Interactive Brokers may not be redistributed).

Expected size: about 1,990 trading days, of which about 1,575 train and 415 test.

---

## 4. Model

### 4.1 Regime chain

A hidden regime `S_t` in {1, ..., K} is shared by all eleven assets and follows a first-order Markov chain with transition matrix A, `A[j,k] = P(S_t = k | S_{t-1} = j)`.

The initial distribution is fixed at uniform, `pi = 1/K`, and is not estimated: estimating it from one day drives it to a vertex of the simplex and adds K − 1 parameters that carry no information. Simulations from a fitted model draw `S_1` from the same uniform π, so the bootstrap generates data from exactly the model it refits.

### 4.2 Emissions

Given `S_t = k`, each day has a factor block (present when `model.factor_block = true`) and an asset block, the Fama–French regression. Both are Student-t. `t_d(m, S, nu)` is the d-dimensional Student-t with location m, scale matrix S and ν degrees of freedom:

$$
\log t_d(z;\, m, S, \nu) = \log\Gamma\!\left(\tfrac{\nu+d}{2}\right) - \log\Gamma\!\left(\tfrac{\nu}{2}\right) - \tfrac{d}{2}\log(\nu\pi) - \tfrac12\log\lvert S\rvert - \tfrac{\nu+d}{2}\log\!\left(1+\tfrac{\delta}{\nu}\right),
\qquad \delta = (z-m)^\top S^{-1}(z-m).
$$

Each block is a Gaussian scale mixture, `z | tau ~ N(m, S / tau)` with `tau ~ Gamma(nu/2, rate = nu/2)`. The **scale link** says whether the two blocks share τ.

**Independent scales** (`scale_link = "independent"`): separate `tau_f[t]`, `tau_e[t]` and separate degrees of freedom.

$$
f_t \mid S_t = k \sim t_F\!\left(\mu_k, \Sigma^f_k, \nu^f_k\right), \qquad
y_t \mid f_t, S_t = k \sim t_N\!\left(B_k^\top x_t, \Sigma^\varepsilon_k, \nu^\varepsilon_k\right).
$$

**Shared scale** (`scale_link = "shared"`): one τ per day for both blocks, so `(f_t, y_t)` is jointly `t_{F+N}` within a regime, with one ν per regime (stored in `nu_e`). The factor block is `t_F(mu_k, Sigma_f[k], nu_k)` and the asset block is the conditional Student-t

$$
y_t \mid f_t, S_t = k \sim t_N\!\left(B_k^\top x_t,\ \tfrac{\nu_k + \delta^f_t}{\nu_k + F}\,\Sigma^\varepsilon_k,\ \nu_k + F\right),
$$

whose log-density is

$$
c_t(k) = \log\Gamma\!\left(\tfrac{\nu+F+N}{2}\right) - \log\Gamma\!\left(\tfrac{\nu+F}{2}\right) - \tfrac{N}{2}\log\!\big((\nu+\delta^f_t)\pi\big) - \tfrac12\log\lvert\Sigma^\varepsilon_k\rvert - \tfrac{\nu+F+N}{2}\log\!\left(1+\tfrac{\delta^\varepsilon_t}{\nu+\delta^f_t}\right).
$$

Under a shared scale, residuals are wider on days when the factors are extreme. That matches practice, since idiosyncratic volatility moves with market volatility (Herskovic et al. 2016). The prototype matched the factor block plus this conditional block against SciPy's joint t density to 6e-15.

With `model.tails = "gaussian"` both blocks are Gaussian, `log N_d(z; m, S) = -(d/2) log(2 pi) - (1/2) log|S| - delta/2`, there is no ν, and only independent scales exist.

Emission log-density: `log b_t(k) = a_t(k) + c_t(k)`, with `a_t(k)` the factor-block log-density (zero when the block is off) and `c_t(k)` the asset-block log-density given `f_t`.

### 4.3 Design choices

- **One shared regime.** The regime is a property of the market, so one chain drives all eleven ETFs.
- **Factor block on by default.** Without it the chain only sees how sector returns relate to factors, so the regimes become "beta regimes" that need not match calm or stressed markets. With it, the factors inform the regime path, but the eleven-dimensional asset block informs it too and can dominate. In simulation, the full model recovered regimes that moved only betas and residuals (agreement with the truth 0.96) even though the factors carried no regime information. So whether the regimes are market states is measured, not assumed: 8.9 compares the regime path with that of an HMM on the factors alone. The beta-only version is an ablation.
- **Multivariate t.** Fat tails keep the model from opening a regime for every outlier.
- **Full residual covariance.** Sector residuals stay correlated after the five factors (XLK and XLC, for example); treating them as independent would count the same news eleven times and make regime probabilities overconfident. The diagonal version is an ablation.
- **Scale link chosen by the data.** Both links are candidates, and BIC chooses K and the link together (8.1). The meaning of `B_k`, of the betas and of every derived quantity in section 5 is the same under both links, so the research questions do not depend on which one wins.
- **Static within a regime.** Volatility that clusters inside a regime is not modelled in Stage 1. Its consequences for inference are measured (7.2) and flagged; Stage 4 models it.
- **ν in [2.01, 200].** ν above 2 keeps covariances finite, which the betas of section 5 need.

### 4.4 Penalised objective

The estimator maximises

$$
\mathcal{O}(\theta) = \log L(\theta) - \sum_{k}\sum_{b \in \{f,\varepsilon\}} \left[ \frac{\lambda}{2}\operatorname{tr}\!\left(\Sigma^{b\,-1}_k\right) + \frac{m}{2}\left( \log\lvert\Sigma^b_k\rvert + \operatorname{tr}\!\left(\Sigma^{b}_{0}\,\Sigma^{b\,-1}_k\right)\right) \right].
$$

- **Ridge.** `lambda = model.ridge` (default 0.001 %²) keeps a small regime from going singular. Its effect on a scale matrix is at most `lambda / (n_k * eig_min(Sigma_k))` in relative terms. This **ridge influence** is reported for every fit and flagged above 1%. The ridge does not stop a regime collapsing onto a dozen outlier days; the degeneracy rule of 6.9 does.
- **Shrinkage prior.** `m = model.cov_prior_days` (default 0, off) shrinks each regime's scale matrix toward the pooled scale `Sigma_0` of the K = 1 fit (same link, same sample), with the weight of m effective days. With m = 10, a 40-day regime is shrunk by 20% and a 1,000-day regime by 1%. The robustness run `robust_shrinkage` uses m = 10. For K = 1, m is always 0.
- **Information criteria.** AIC, BIC and ICL use the unpenalised log L at the optimum of the penalised objective.

The penalty is the log-density of an (improper) inverse-Wishart-type prior, so every M-step of 6.2 is an exact maximiser and EM stays monotone. The prototypes confirmed this with m = 0 and m = 20 and under both scale links.

### 4.5 Parameter space and unconstrained coordinates

`Params` is a `NamedTuple` (a JAX pytree) with fields in this order: `A` (K × K), `mu` (K × F), `sigma_f` (K × F × F), `nu_f` (K), `B` (K × (F + 1) × N), `sigma_e` (K × N × N), `nu_e` (K). Fields a configuration does not use hold empty arrays, so every configuration has the same pytree structure:

- with the factor block off, `mu`, `sigma_f` and `nu_f`;
- under a shared scale, `nu_f` (and `nu_e` holds the common ν);
- under Gaussian tails, both ν fields.

Optimisation and the information matrix work in unconstrained coordinates η. The bijection must be finite for every valid parameter and round-trip to 1e-12:

| Natural | Unconstrained | Count per regime |
|---|---|---|
| row j of A | `eta[j,k] = log A[j,k] - log A[j,j]` for every k ≠ j, with A clipped below at 1e-300 before the log | K − 1 |
| μ_k, B_k | identity | F; (F + 1)N |
| full Σ (d × d) | lower triangle of its Cholesky factor L in `numpy.tril_indices(d)` order, each diagonal entry replaced by its log | d(d + 1)/2 |
| diagonal Σ | log of each diagonal entry | d |
| ν | `logit(z)` with `z = (nu - nu_lo) / (nu_hi - nu_lo)` clipped to [1e-12, 1 − 1e-12] | 1 |

The flat vector concatenates the fields in `Params` order, regime-major within each field, and contains only coordinates the configuration uses.

**Why the diagonal is the reference.** The self-transition `A[j,j]` is the largest entry of every row (about 0.95 to 0.99), so a logit against it never divides by a near-zero probability. With the last column as reference (version 2), a rare transition into the last regime makes every coordinate of that row ill-defined. With the diagonal as reference, a rare transition affects exactly one coordinate, which the boundary rule of 6.5 can fix on its own.

**Why the clips.** EM drove an unvisited transition to 3e-30 within 76 iterations; continued iterations would underflow to exactly 0. The bound rule sets ν to exactly 200 when the data look Gaussian. Without the clips, both give infinite coordinates. The clips change no likelihood value that matters: boundary coordinates are held fixed (6.5).

### 4.6 Parameter count

$$
p = K(K-1) + K\left[\,F + c_F + N(F+1) + c_N + n_\nu\,\right],
$$

with `c_d = d(d+1)/2` for a full scale matrix and `c_d = d` for a diagonal one. Drop `F + c_F` when the factor block is off. `n_nu` is 2 for independent t scales with the factor block, 1 for a shared scale or for independent scales without the factor block, and 0 for Gaussian tails. Boundary parameters (6.5) stay in the count. For N = 11 and F = 5:

| Configuration | K = 1 | K = 2 | K = 3 | K = 4 |
|---|---|---|---|---|
| default, independent scales | 154 | 310 | 468 | 628 |
| default, shared scale | 153 | 308 | 465 | 624 |
| factor block off | 133 | 268 | 405 | 544 |
| diagonal residual covariance, independent scales | 99 | 200 | 303 | 408 |
| Gaussian tails | 152 | 306 | 462 | 620 |

---

## 5. Derived quantities

All definitions use the ordered regimes of 6.10. Write `Bl_k = B_k[1:, :]` (the F × N loadings), `V^f_k = Sigma_f[k] * nu / (nu - 2)` and `V^e_k = Sigma_e[k] * nu / (nu - 2)`, the covariances, with ν the block's degrees of freedom (the common ν under a shared scale; under Gaussian tails `V = Sigma`). Under both links the factors and the residuals are uncorrelated within a regime, so the formulas below hold for both.

### 5.1 Five-factor loading

`beta_FF[k,i,j] = Bl_k[j,i]`. The market loading is j = Mkt-RF.

### 5.2 CAPM-implied regime beta

`beta_CAPM[k,i] = (Bl_k' V^f_k)[i, Mkt] / V^f_k[Mkt, Mkt]`: the total market exposure of sector i in regime k, including exposure that arrives through factors correlated with the market. The ν factor cancels, so `Sigma_f` can be used directly. This is the number to quote about beta overexposure.

### 5.3 Regime moments

`E[y | k] = alpha_k + Bl_k' mu_k`, `Cov(y, f | k) = Bl_k' V^f_k`, `Cov(y | k) = Bl_k' V^f_k Bl_k + V^e_k`. The last one is what the portfolio extension uses.

### 5.4 Static (mixture) moments

With `p` the stationary distribution of A (left eigenvector for eigenvalue 1, normalised to sum to 1):
`E[f] = sum_k p_k mu_k`; `Cov(f) = sum_k p_k (V^f_k + mu_k mu_k') - E[f] E[f]'`; `Cov(y, f) = sum_k p_k (Bl_k' V^f_k + E[y|k] mu_k') - E[y] E[f]'`.

The **implied static CAPM beta** is `Cov(y, f)[i, Mkt] / Cov(f)[Mkt, Mkt]` and the implied static loadings are `Cov(y, f) Cov(f)^{-1}`. The version 2 prototype matched these formulas against 400,000 simulated days to within 0.0012.

### 5.5 Regime contrast

`Delta[i] = beta[top, i] - beta[bottom, i]`, where top is the regime with the highest and bottom the regime with the lowest market variance, computed for both `beta_CAPM` and the market loading. The contrast is defined by rank, not by name: for K = 4 the top regime is the one named "crash".

### 5.6 Beta paths

For sector i and either beta of 5.1 or 5.2: smoothed `sum_k P(S_t = k | I_T) beta[k,i]`, filtered with `P(S_t = k | I_t)`, predicted with `P(S_t = k | I_{t-1})`. Only filtered and predicted paths are causal.

### 5.7 Rolling OLS loading

The rolling loading at day t is the market coefficient of an OLS of `y_i` on `x` over days t − W + 1 to t, with W = 126 by default; it is causal and includes day t. The rolling forecaster of 8.3 uses days t − W to t − 1 instead.

Under realistic parameters (prototype) its standard error is 0.063 at the median sector in a neutral regime (0.053 to 0.127 across sectors), 0.080 in a calm regime and 0.049 in a stressed one. The formula `sqrt(Var(e_i) [Cov(f)^{-1}]_{Mkt,Mkt} / W)` matched a Monte Carlo estimate to within 3%. This is the yardstick behind the smallest effect of interest (8.8).

### 5.8 Expected duration

`1 / (1 - A[k,k])` trading days for regime k.

### 5.9 Without the factor block

The beta-only ablation has no `Sigma_f`, so 5.2 to 5.4 use the regime factor covariance `V^f_k = sum_t gamma_t(k) (f_t - fbar_k)(f_t - fbar_k)' / n_k`, with `fbar_k = sum_t gamma_t(k) f_t / n_k`, computed from the observed factors after fitting. Its bootstrap draws regimes and returns conditional on the observed factors (7.4).

### 5.10 Beta dispersion

`log D = log(sd_i beta_CAPM[top, i] / sd_i beta_CAPM[bottom, i])`, with standard deviations over the eleven sectors (ddof 0) and top and bottom as in 5.5. D below 1 means that sector betas sit closer together in the most volatile regime; D above 1, further apart. It summarises in one number whether the cross-section of betas converges in stress.

---

## 6. Estimation

### 6.1 E-step

For each regime k, from the current parameters:

- Mahalanobis distances `delta_f[t,k]` and `delta_e[t,k]` from Cholesky factors and triangular solves (never an explicit inverse);
- `a_t(k)`, `c_t(k)` and `log b_t(k)` as in 4.2;
- t-weights, which equal `E[tau | data, S_t = k]`: under independent scales `u_f[t,k] = (nu_f[k] + F) / (nu_f[k] + delta_f[t,k])` and `u_e[t,k] = (nu_e[k] + N) / (nu_e[k] + delta_e[t,k])`; under a shared scale one weight `u[t,k] = (nu[k] + F + N) / (nu[k] + delta_f[t,k] + delta_e[t,k])` for both blocks; all ones under Gaussian tails.

Then the scaled forward–backward recursion on max-shifted emissions, as `lax.scan` loops:

```
m_t        = max_k log b_t(k)
bt_t(k)    = exp(log b_t(k) - m_t)
p_1        = pi                                  # predicted probabilities
p_t        = alpha_{t-1} @ A
alpha_t    = p_t * bt_t / c_t                    # c_t makes alpha_t sum to 1
beta_T     = 1
beta_t     = A @ (bt_{t+1} * beta_{t+1}) / c_{t+1}
gamma_t(k) = alpha_t(k) * beta_t(k)
xi_t(j,k)  = alpha_t(j) * A[j,k] * bt_{t+1}(k) * beta_{t+1}(k) / c_{t+1}
log L      = sum_t (log c_t + m_t)
```

From the same pass, all verified against brute-force path enumeration:

- **Joint score** `JS_t = log p(f_t, y_t | I_{t-1}) = log c_t + m_t = logsumexp_k(log p_t(k) + a_t(k) + c_t(k))`.
- **Conditional score** `CS_t = log p(y_t | f_t, I_{t-1}) = JS_t - logsumexp_k(log p_t(k) + a_t(k))`; with the factor block off, `CS_t = JS_t`.
- **Posterior path entropy** `H = -sum_k gamma_1(k) log gamma_1(k) - sum_{t<T} sum_{j,k} xi_t(j,k) log(xi_t(j,k) / gamma_t(j))`, the exact entropy of `P(S_{1:T} | I_T)`, used by ICL.
- **Viterbi path**, computed separately in log space.

`JS` is the prediction-error decomposition: `log L = sum_t JS_t`. The robust standard errors of 7.2 differentiate it day by day.

### 6.2 M-step

With `n_k = sum_t gamma_t(k)`:

- **Chain.** `A[j,k] = sum_{t<T} xi_t(j,k) / sum_{t<T} gamma_t(j)`. π is not updated.
- **Factor block**, weights `w_t = gamma_t(k) u_f[t,k]` (the shared weight under a shared scale): `mu_k = sum_t w_t f_t / sum_t w_t`, then `Sigma_f[k] = (S + lambda I + m Sigma0_f) / (n_k + m)` with scatter `S = sum_t w_t (f_t - mu_k)(f_t - mu_k)'`. The denominator is `n_k + m`, not `sum_t w_t`.
- **Asset block**, weights `w_t = gamma_t(k) u_e[t,k]` (the shared weight under a shared scale): `B_k = (X' W X)^{-1} X' W Y`, solved from the normal equations for all N equations at once. With identical regressors in every equation and one weight per day this equals GLS for any residual scale, so B and Σ never need to be iterated against each other. Then `e_t = y_t - B_k' x_t`, `S = sum_t w_t e_t e_t'` (its diagonal only, for `"diag"`), and `Sigma_e[k] = (S + lambda I + m Sigma0_e) / (n_k + m)`.
- **Degrees of freedom**, for each block and regime, with `u` the block's weights from the E-step and d = F (factor block), N (asset block) or F + N (shared scale): solve for ν in [`nu_lo`, `nu_hi`]

  $$
  \log\tfrac{\nu}{2} + 1 - \psi\!\left(\tfrac{\nu}{2}\right) + \frac{1}{n_k}\sum_t \gamma_t(k)\left(\log u_{t,k} - u_{t,k}\right) + \psi\!\left(\tfrac{\nu_{\text{old}}+d}{2}\right) - \log\tfrac{\nu_{\text{old}}+d}{2} = 0 .
  $$

  The left side decreases in ν. If it is ≤ 0 at `nu_lo`, take `nu_lo`; if it is ≥ 0 at `nu_hi`, take `nu_hi`; otherwise bisect 80 times (jit-friendly).

### 6.3 Initialisation: small-EM

Candidate models are fitted in increasing K for each link and sample, so that the K − 1 fit is available. For each (K, link, sample), following the short-run strategy of Biernacki, Celeux and Govaert (2003):

1. **Volatility candidates.** (a) The 21-day rolling standard deviation of Mkt-RF, back-filled for the first 20 days, cut into K equal-frequency bins, lowest volatility first. (b) The same for the equal-weighted sector excess return. Bins, medians and every other initialisation statistic use the sample's days only (6.4).
2. **Split candidates** (K ≥ 2). Take the regime path of the K − 1 fit of the same link and sample (its best optimum), using the argmax of its smoothed probabilities. For each of its regimes j, move the days of regime j whose 21-day rolling Mkt-RF volatility is above their median into a new regime. This gives K − 1 more candidates.
3. **Random candidates.** Fill up to `n_short` (64) with paths drawn from a Markov chain with persistence 0.98 and equal off-diagonals. Each has its own key `key_for(seed, INIT, K, link_id, sample, round, candidate)`; `link_id` is 0 for independent and 1 for shared, `sample` is 0 for the full sample and 1 for train, and `round` is 0, or 1 for an escalation.
4. **From a path.** Set γ to the one-hot path, `xi_t = gamma_t gamma_{t+1}' + 1e-6` (EM can never move a transition probability away from exactly zero, so none may start there), `u = 1`, `nu = nu_init`, and do one M-step without the ν update.
5. **Short runs.** `short_iter` (25) EM iterations from every candidate.
6. **Long runs.** The `n_long` (8) best short runs continue to `em_tol` (1e-10) or `em_max_iter` (5,000).
7. **Polish every long run** (6.5, 6.6), then check degeneracy (6.9) and drop degenerate fits. Rank the rest by polished objective. Polished objectives within `distinct_tol` (0.01 nats) of each other are the same optimum.
8. **Reliability.** `best_hits` is the number of non-degenerate long runs at the best optimum. If it is below `min_best_hits` (3), run one escalation round with doubled `n_short` and `n_long` and fresh keys, pool the long runs of both rounds, and recount. A fit with `best_hits >= 3` is **reliable**; otherwise it is reported as unreliable and is never selected (8.1).
9. **Answer stability.** Every other distinct non-degenerate optimum within `competitive_window` (5 nats) of the best is **competitive**. For each one, compute the 22 contrasts of the secondary family (8.8): Δ_CAPM and the market-loading Δ_FF of every sector, with each optimum's regimes ordered by its own market variances. The **answer spread** is the largest absolute difference between a competitive optimum's contrast and the best optimum's. A fit is **answer-stable** when the spread is at most δ/2 (0.05), or when it has no competitive optimum. An answer-unstable fit is reported and never selected (8.1).
10. **Refine** the best optimum (6.7) and certify it (6.8).

For K = 1 a single run from the all-ones path replaces the procedure; it is always reliable and answer-stable.

**Why 5 nats.** On the Kass–Raftery scale, an optimum less than 5 nats worse (2 log B below 10) is not very strongly worse, so the data do not settle between the two. If two such optima give different answers, the answer depends on which one the search happens to find. The check costs no derivatives: contrasts need parameters only.

**Why every step.** Each step answers a failure seen in the prototype at the real size:
- At K = 3 the procedure was dependable: 8 of 8 long runs reached the same optimum on one simulated panel and 5 of 7 non-degenerate runs on another, and a complete fit took 10 s after compilation.
- At K = 4 with a 62-day crash regime:
  - Two of eight long runs stopped at 1e-8 were 197 and 15.6 nats short of their optimum, and the first was heading for a spurious optimum with a 14-day regime. Runs ranked at 1e-8 are therefore ranked on the wrong numbers, so the tolerance is now 1e-10 and every run is polished.
  - Three of four seeds produced such a spurious optimum, with a 12- to 16-day regime, 128 to 202 nats above the best sensible fit of the same seed. Ranking only after the degeneracy check removes these.
  - The best non-degenerate optimum differed across four seeds (spread 12.6 nats), each reached once. Split candidates made the outcome identical in three of three seeds, but it was still reached only once per seed, and it lay 3.9 nats below the best optimum one random seed had found. That is why reliability is measured and required rather than assumed.
  - The near-best optima did not agree on the answer. Six distinct optima lay within 15 nats of the best, with crash regimes of 64 to 154 days. Their contrasts differed from the best's by up to 0.43, which is 4.9 standard errors, and XLU's contrast ranged from −0.16 to +0.25. The two optima within 5 nats differed from the best by 0.17 and 0.25, so the fit is answer-unstable. Reliability alone would not have caught a fit like this if its best optimum had been found three times.

### 6.4 EM loop

- Alternate E- and M-steps; the steps are jitted pure functions that take the data as arguments, so they compile once per model shape. The loop is Python (for logging and stopping).
- Every sample in Stage 1 is a prefix of the panel: the train sample, the full sample and each rolling-origin window. Fits therefore take the full arrays and a day mask (`mask[t] = t < n_days`), so each (K, link) compiles once instead of once per sample length. Masked days get zero emission log-density, so they leave log L, γ and ξ of the real days unchanged, and they are left out of every M-step sum (including the ξ sums of the chain). Robust standard errors use the real days only.
- Masking uses `jnp.where`, never multiplication by the mask, because 0 × inf is NaN. Masked rows of F and Y are replaced by zeros before any arithmetic, and masked emission log-densities, γ, ξ and t-weights are set with `where`. In the prototype, multiplying by the mask turned all 150 masked days into NaN once the masked returns held +inf. With `where`, a fit whose test-period data were replaced by noise and +inf gave bitwise identical parameters (T28).
- Stop when `|O_new - O_old| < em_tol * |O_old|`, or after `em_max_iter` iterations, which flags the run as not converged. The polish (6.6) finishes what EM leaves.
- A drop of the objective larger than 1e-9 in relative terms must abort the run with an error: every step is an exact maximiser, so a drop is a bug.

### 6.5 Boundary parameters

After each long run and before its polish, two rules fix parameters at the edge of the parameter space. A fixed parameter is held at its current natural value, excluded from η and from every derivative, and listed in the certificate with its reason.

- **Count rule.** An off-diagonal transition `A[j,k]` with expected count `sum_{t<T} xi_t(j,k) < min_transition_count` (1) is fixed. Such a transition was effectively never observed, so its likelihood is flat in the logit and its information is zero for practical purposes.
- **Bound rule.** A ν within `bound_margin` (1e-3) of `nu_lo` or `nu_hi` is set to `nu_lo + bound_margin` or `nu_hi - bound_margin` and fixed. A ν at the upper bound means the block looks Gaussian. The likelihood is flat there, and a ν exactly on the bound has no finite coordinate.

Both rules are re-applied once after the polish, and anything newly fixed is reported. A fixed parameter is reported with the label "boundary" instead of a standard error: its value is where EM left it, not an estimate.

### 6.6 Polish

EM converges linearly, and its stopping rule measures the objective, not the parameters. The polish moves the EM point toward the optimum:

- Minimise `-O(eta)` over the free coordinates with SciPy's L-BFGS-B, using a jitted JAX `value_and_grad` (`gtol = polish_gtol` 1e-9, `ftol = 1e-15`, `maxiter = polish_max_iter` 5,000, `maxcor = 30`).
- Accept the result if its objective is at least the EM objective minus 1e-9 in relative terms; otherwise keep the EM point and flag `polish_rejected`.

At the real problem size L-BFGS stopped with a largest gradient entry of 8.2e-4 (prototype). That is good enough to rank optima and to start Newton steps, not good enough to certify.

### 6.7 Flat directions and Newton refinement

**Flat-direction rule.** Compute the information matrix `I = -d²O/d eta²` on the free coordinates (7.1). While I is not positive definite, or its condition number exceeds `info_max_condition` (1e10):

1. Take the eigenvector of the smallest eigenvalue.
2. If a single coordinate carries more than 0.9 of its length, fix that coordinate (reason "flat direction") and recompute. Do this at most 10 times.
3. Otherwise stop: the fit is uncertified with reason "flat direction", and the three largest coordinates of the eigenvector are reported.

**Newton refinement.** From the polished point, repeat at most `newton_max_steps` (5) times, stopping once the largest gradient entry is below `newton_gtol` (1e-9):

1. Solve `I d = g` by Cholesky, where g is the gradient of O on the free coordinates.
2. Set `eta <- eta + t d` with t = 1, halving t while the objective drops by more than 1e-12 in relative terms.

Near the optimum Newton converges quadratically. The information matrix of 7.1 is the Hessian at the final point. Prototype results:
- small problem: one step took the largest gradient entry from 5.9e-5 to 8.3e-12;
- real size, K = 3: two steps took it from 8.2e-4 to 4.2e-12;
- complete K = 4 fit: it ended at 5.6e-9.

**Cross-machine agreement.** The distance to the exact optimum is about `max|g| / eig_min(I)` in η units. Both numbers are recorded for every fit, so the agreement to expect between machines is known per run. On one machine, repeated runs are identical byte for byte (Appendix C).

### 6.8 Certificate

A fit is **certified** when all of these hold:

1. the largest absolute entry of the gradient on the free coordinates is at most `grad_tol` (1e-6);
2. the information matrix on the free coordinates is positive definite with condition number at most `info_max_condition`;
3. the fit is not degenerate (6.9).

Every fit reports:

- the gradient maximum;
- the smallest and largest eigenvalue of the information matrix, and its condition number;
- the fixed coordinates with their reasons;
- the ridge influence (4.4);
- the number of Newton steps, `best_hits` and the reliability flag.

An uncertified fit is reported with the reason, and its parameters are never used for a decision. Rolling-origin fits, which only predict, follow 8.4.

### 6.9 Degeneracy

A fit is **degenerate** if any `n_k < min_occupancy` (30) days, any scale matrix has condition number above `max_condition` (1e10), or the objective is not finite. Degenerate fits are excluded from ranking, selection and inference, and counted. A regime fitted to a handful of extreme days raises the likelihood without bound as its scale shrinks. In the prototype such fits beat the best sensible one by 128 to 202 nats, which is why degeneracy must be checked before optima are ranked.

### 6.10 Label ordering and names

For reporting, sort regimes by their market variance `V^f_k[Mkt, Mkt] = Sigma_f[k][Mkt, Mkt] * nu_k / (nu_k - 2)` (5), smallest first; under Gaussian tails it is `Sigma_f[k][Mkt, Mkt]`, and without the factor block it is the γ-weighted market variance of 5.9. Sorting by the scale entry alone, as version 5 did, can disagree with the variance when ν differs between regimes: a regime with scale 1.0 and ν = 3 has variance 3.0, one with scale 1.5 and ν = 30 has variance 1.6. Apply the same permutation to every parameter (both axes of A), every regime-indexed array and the Viterbi path. Names: K = 1 single; K = 2 calm, stressed; K = 3 calm, neutral, stressed; K = 4 calm, neutral, stressed, crash. Names come from the ordering and are not findings.

Ordering is for reports only and must never be used to match bootstrap replicates (7.5). In the prototype, re-sorting replicates by market variance matched only 109 of 200 correctly when two regimes had similar variance.

---

## 7. Inference

### 7.1 Observed information

`I(eta_hat) = -d²O/d eta²` on the free coordinates at the certified optimum, computed exactly with `jax.hessian` (forward over reverse) and symmetrised. `V_obs = I^{-1}`, by Cholesky. With m > 0 or λ > 0 this is the curvature of the penalised objective, which the reports state.

### 7.2 Robust standard errors

Under misspecification the estimator converges to the parameter that minimises the Kullback–Leibler divergence rate from the data (Douc and Moulines 2012). Its covariance then takes the quasi-maximum-likelihood sandwich form (White 1982), whose asymptotic theory for regime-switching models under possible misspecification is given by Pouzo, Psaradakis and Sola (2022). For a scalar quantity `g(eta)`:

- per-day scores `s_t = dJS_t / d eta` on the free coordinates: the T × p matrix computed exactly with forward-mode differentiation (`jax.jacfwd`) of the prediction-error decomposition;
- gradient `G = dg / d eta` and **influence series** `psi_t = G' I^{-1} s_t`, one number per day;
- `se_rob(g) = sqrt(T * Omega)`, where Omega is the equal-weighted cosine (EWC) long-run variance of ψ:
  `Omega = (1/B) sum_{j=1}^{B} Lambda_j²`, `Lambda_j = sqrt(2/T) sum_t (psi_t - psibar) cos(pi j (t - 1/2) / T)`,
  with `B = robust_terms = floor(0.4 T^(2/3))` (63 for T = 2,000) (Lazarus, Lewis, Stock and Watson 2018);
- robust tests and intervals use Student-t critical values with B degrees of freedom.

The column sums of the score matrix must equal the gradient of log L to 1e-9 relative (prototype: 6e-12). Under correct specification `se_rob` and `se_obs` agree.

**Evidence (200 simulated datasets per design, T = 2,000).**

| Design | Quantity | Coverage: observed | Coverage: Newey–West lag 7 (version 3) | Coverage: EWC (version 4) |
|---|---|---|---|---|
| correct specification | CAPM contrasts | 0.950 | 0.945 | 0.955 |
| correct specification | regime variances | 0.950 | 0.948 | 0.938 |
| shared latent scale, fitted with independent scales | CAPM contrasts | 0.930 | 0.947 | 0.948 |
| shared latent scale, fitted with independent scales | loadings | 0.916 | 0.949 | 0.944 |
| shared latent scale, fitted with independent scales | log durations | 0.925 | 0.940 | 0.950 |
| market volatility clustering within regimes, GARCH(1,1) with persistence 0.98, three seeds | CAPM contrasts | 0.932 to 0.963 | 0.940 to 0.962 | 0.937 to 0.958 |
| market volatility clustering within regimes, GARCH(1,1) with persistence 0.98, three seeds | loadings | 0.948 to 0.949 | 0.942 to 0.947 | 0.940 |
| market volatility clustering within regimes, GARCH(1,1) with persistence 0.98, three seeds | log durations | 0.953 | 0.950 | 0.950 |
| market volatility clustering within regimes, GARCH(1,1) with persistence 0.98, three seeds | regime variances | 0.53 to 0.57 | 0.67 to 0.72 | 0.83 to 0.85 |

The designs are K = 2 with F = 2 and N = 3, fitted with independent scales. In the GARCH design the market factor's shocks follow a GARCH(1,1) inside each regime. Its rows for contrasts and variances cover three seeds of 200 datasets, loadings two and durations one.

**Scale flag.** No estimator tried covers regime variances under persistent within-regime clustering. A longer Newey–West lag (59) reached 0.85, and 31 cosine terms reached 0.88. So every quantity of these types carries `scale_flag = true` in the artifacts and is never used for a decision:

- entries of `Sigma_f` and `Sigma_e`;
- ν;
- `V^f`, `V^e`, `Cov(y | k)`;
- the static covariances.

Loadings, intercepts, CAPM betas, their contrasts, transition probabilities and durations are not flagged.

### 7.3 Delta method

For any smooth quantity `g(eta)` (natural parameters, betas of section 5, durations, contrasts): `G = jax.grad(g)(eta_hat)`, `se_obs = sqrt(G' I^{-1} G)`, and `se_rob` from its influence series (7.2).

### 7.4 Parametric bootstrap

For each model in `inference.boot_models` (default `"analysis"`: the analysis model `M_A` of 8.1, or the exploratory fit of 8.1 when BIC selects one regime):

1. Simulate R = `n_boot` (default 1,999) panels of length T from the full-sample estimate, exactly as the model is specified: `S_1` uniform, regimes from A, latent scales per the scale link, factors and returns from the model. Key `key_for(seed, BOOTSTRAP, K, link_id, r)` for replicate r. Without the factor block, simulate regimes and returns conditional on the observed factors.
2. Refit each replicate by EM, warm-started at the estimate, to `em_tol`, without restarts. Polish only if `boot_polish = true`. In the prototype, warm-started refits never changed their own labels (0 of 200), and a refit at the real size took 0.04 s.
3. Align labels (7.5), then compute every quantity of section 5 for the replicate.
4. Exclude degenerate or non-converged replicates and count them. More than `max_excluded_share` (5%) excluded is flagged.

Outputs per quantity:

- `se_boot`, the standard deviation (ddof 1), with Monte Carlo standard error `se_boot / sqrt(2(R - 1))`;
- the 95% percentile interval;
- for contrasts, the two-sided bootstrap p-value `p_boot = (1 + #{r : |Delta*_r - Delta_hat| >= |Delta_hat|}) / (R + 1)`, with Monte Carlo standard error `sqrt(p_boot (1 - p_boot) / R)`;
- for contrasts, the critical value `c_boot`: the `alpha (R + 1)`-th largest value of `|Delta*_r - Delta_hat|` (the 100th largest for R = 1,999 and α = 0.05). Then `p_boot <= alpha` holds exactly when `|Delta_hat| > c_boot`;
- for contrasts, the one-sided equivalence p-values against the margin δ (8.8): `p_upper = (1 + #{Delta*_r - Delta_hat <= Delta_hat - delta}) / (R + 1)` and `p_lower = (1 + #{Delta*_r - Delta_hat >= Delta_hat + delta}) / (R + 1)`, with `p_equiv_boot = max(p_upper, p_lower)`.

R = 1,999 makes `alpha (R + 1)` an integer for α = 0.05 (Davidson and MacKinnon 2000). Near the Holm threshold 0.05/3, the Monte Carlo standard error of a p-value is 0.003.

### 7.5 Label alignment

Match each replicate's regimes to the estimate's with the Hungarian algorithm (`scipy.optimize.linear_sum_assignment`). The default (`inference.alignment = "posterior"`) maximises the **posterior overlap on the original data**:

$$
C_{kl} = -\sum_t \hat\gamma_t(k)\, \gamma^{*}_t(l),
$$

where `gamma_hat` is the estimate's smoothed probabilities and `gamma*` the replicate's, both evaluated on the original panel (one extra forward–backward pass per replicate). Regimes are matched by the days they claim. This needs no standard errors and does not depend on the parametrisation.

The alternative (`"parameters"`) uses the squared distance between all regime-specific coordinates of η (μ, Σ factors, ν, B), each standardised by its `se_obs`. In the prototype, both matched all 200 randomly permuted replicates of a design with two similar regimes; variance ordering matched 109 (6.10). The posterior version is the default because it keeps working when the information matrix of the estimate is unavailable. Never standardise by parameter magnitude: version 2's prototype showed that this relabels good replicates and inflates bootstrap standard errors about threefold.

Record the number of replicates whose matching is not the identity.

### 7.6 Conditional standard errors

For column i of `B_k`: `Cov = Sigma_e[k][i,i] * (X' W_k X)^{-1}` with `W_k = diag(gamma_t(k) u_e[t,k])`. They treat regime probabilities and t-weights as known. They are cheap and kept as a diagnostic, but they never support a claim.

### 7.7 Agreement and misspecification diagnostics

For the analysis model `M_A` (8.1), report the median and range over all loadings of:

- `se_rob / se_obs`, the misspecification diagnostic, which is near 1 under correct specification;
- `se_obs / se_boot`, the Monte Carlo agreement.

A median `se_rob / se_obs` above 1.1 is flagged as evidence of misspecification and discussed in the README.

### 7.8 Decision rules

Every pre-registered claim about a contrast Δ uses two tests, each taking the more conservative of a model-based (bootstrap) and a model-robust p-value. Write `t_B` for Student-t with the B degrees of freedom of 7.2, and δ for `evaluation.sesoi` (0.10).

**Difference test** (H0: Δ = 0):
- `p_rob = 2 * t_B.sf(|Delta_hat| / se_rob)`;
- `p_dec = max(p_boot, p_rob)`;
- decision interval `Delta_hat ± max(c_boot, t_B.ppf(0.975) * se_rob)`, which excludes zero exactly when `p_dec <= 0.05` (before any multiplicity adjustment).

**Equivalence test** (two one-sided tests, H0: |Δ| ≥ δ; Schuirmann 1987):
- `p_equiv_rob = max(t_B.cdf((Delta_hat - delta) / se_rob), t_B.cdf((-delta - Delta_hat) / se_rob))`;
- `p_equiv = max(p_equiv_boot, p_equiv_rob)`.

For the robust part this is the familiar condition that the 90% interval lies inside (−δ, δ). At the boundary |Δ| = δ the prototype rejected 4.88% (bootstrap), 4.87% (robust) and 4.67% (both) of 20,000 samples at the 5% level. With a standard error of 0.04 it declared equivalence 61% of the time when Δ = 0 and 34% when Δ = 0.05. The realistic standard error is closer to 0.055, where this power all but disappears (8.13).

**Exclusion bound.** `b = |Delta_hat| + max(c_boot90, t_B.ppf(0.95) * se_rob)`, where `c_boot90` is the 0.1 (R + 1)-th (the 200th) largest `|Delta*_r - Delta_hat|`. It is the larger absolute endpoint of the 90% decision interval. The data therefore rule out any change of b or more at the 5% level (two one-sided tests, before any multiplicity adjustment). It is reported for every contrast, because the equivalence test against δ has little power. Its expected value is about 0.12 to 0.15 when the true change is zero (8.13).

**One-sided level test** (H0: θ ≥ θ0 against θ < θ0):
- `p_rob = t_B.cdf((theta_hat - theta0) / se_rob)`;
- `p_boot = (1 + #{r : theta*_r - theta_hat <= theta_hat - theta0}) / (R + 1)`;
- `p_dec = max(p_boot, p_rob)`.

**Classification** (Lakens, Scheel and Isager 2018), from the family-adjusted p-values of 8.8:

| Difference rejected | Equivalence rejected (equivalent) | Class |
|---|---|---|
| yes | no | meaningful difference |
| yes | yes | trivial difference |
| no | yes | equivalent |
| no | no | inconclusive |

A decision is **fragile** when `p_boot` sets the binding p-value and lies within two Monte Carlo standard errors of its threshold. Fragile decisions are reported as such.

---

## 8. Evaluation and pre-registered analysis

### 8.1 Model selection

Fit every candidate model, K in `model.k_values` crossed with link in `model.scale_links`, on the full sample and on train. Report, per model and sample:

- log L, p, `AIC = -2 log L + 2p`, `BIC = -2 log L + p log T`, `ICL = BIC + 2H`;
- certificate status, `best_hits` and the reliability flag;
- the number of competitive optima, the answer spread and the answer-stability flag (6.3).

A fit is **eligible** when it is certified, non-degenerate, reliable and answer-stable.

- **Rule for RQ2:** `M_star = (K_star, link_star) = argmin BIC` over eligible full-sample fits.
- **Analysis model for RQ1, `M_A`.** If `K_star = 1`, there is none: RQ1 answers "no regimes selected", and the eligible fit with K = max(2, `min_regimes`) and the lower BIC of its two links is analysed as exploratory. Otherwise let `K_A = max(K_star, min_regimes)`, with `evaluation.min_regimes` = 3. If `K_A = K_star`, `M_A = M_star` (status "selected"). If not, `M_A` is the eligible fit with K = `K_A` and the lower BIC of its two links ("raised"); if neither link is eligible at `K_A`, it is the eligible fit with the largest K below `K_A` ("fallback", at worst `M_star`).
- **Analysis model for RQ3, `M_A_train`.** The same rule on the train fits, so the out-of-sample comparison never uses test data to choose the model, with one difference: `K_star = 1` on train also gives `K_A = min_regimes`. RQ3's comparison with the model without regimes is itself the test of whether regimes help, so it needs no gate.
- **Strength of the choice.** Report BIC weights `w_m = exp(-DeltaBIC_m / 2) / sum exp(-DeltaBIC / 2)` over eligible fits of the sample. Also report the BIC difference between `M_star` and the runner-up, with the Kass and Raftery (1995) label: 0 to 2 "not worth more than a bare mention", 2 to 6 "positive", 6 to 10 "strong", above 10 "very strong".
- **Ineligible winners.** If the BIC minimum over all certified fits is not eligible (unreliable or answer-unstable), the README says so: BIC prefers a model whose optimum could not be found reproducibly, or whose answers depend on which nearly equal optimum is found. The eligible choice still decides.
- AIC, ICL and the out-of-sample scores are reported next to BIC; if they disagree with it the README says so, and the rules above still decide.

**Why BIC answers RQ2 but does not set the number of regimes for RQ1 and RQ3.** At this size BIC is conservative about K. A regime adds about 155 parameters, so BIC accepts it only if it raises the log-likelihood by about 600 nats. In the design's own three-regime model (8.13) the third regime added 167 to 415 nats, and BIC chose two regimes in 19 of 22 simulated panels and one in 3, never three. Yet a three-regime fit matched the true regimes on 94% to 99% of days. The two kinds of error do not cost the same:
- **A missing regime biases.** It merges ordinary days into the top or bottom regime. The two-regime fits kept a median 80% of the three-regime contrasts (55% for XLP), and the regime forecaster gained 0.10 instead of 0.14 nats per test day over the model without regimes.
- **An extra regime adds noise.** It splits a regime by volatility. The contrast keeps its expected value and gets noisier, and answer stability (6.3) guards the noisy cases.

So RQ1 and RQ3 use at least three regimes (calm, neutral, stressed), and BIC may add a fourth but never remove the third. BIC still decides whether there are regimes at all: when it selects one regime, RQ1 makes no claim. On data without regimes, forced two-regime fits gave contrasts whose observed-information intervals missed zero 24% of the time (8.13). Setting `min_regimes = 1` restores the version 6 rule; it is a value in a locked config, so changing it needs an amendment.

In simulations, BIC chose the right scale link both ways with margins of 210 and 214 (T = 3,000, K = 2).

### 8.2 Forecast target

Every forecaster produces the conditional score `CS_t = log p(y_t | f_t, I_{t-1})` on each test day. It is the common currency of this stage and the later ones, because every model in the roadmap predicts sector returns given the factors, while only some of them model the factors. The joint score is reported for factor-block models as a diagnostic.

### 8.3 Forecasters

| Name | Description |
|---|---|
| `hmm_frozen` | `M_A_train` (8.1), parameters from the train fit, frozen; one forward pass over the full sample |
| `hmm_rolling` | `M_A_train` with rolling-origin refits (8.4) |
| `static_rolling` | K = 1 with the link of `M_A_train`, rolling-origin refits |
| `ols{W}_gauss` | OLS on days t − W to t − 1; `y_t ~ N(B_hat' x_t, (1 + h_t) Sigma_hat)` with leverage `h_t = x_t' (X'X)^{-1} x_t`. `Sigma_hat` has the residual variances `diag(E'E) / (W - F - 1)` and the residual correlations shrunk toward zero with the intensity of Schäfer and Strimmer (2005, target D), estimated from the same window |
| `ols{W}_t` | the same mean and scale with an N-dimensional t: ν is `nu_e` of the K = 1 train fit with independent scales (fitted for this purpose if independent scales are not a candidate), and the scale is `(1 + h_t) Sigma_hat (nu - 2) / nu`, so the covariance matches |

W = 126 by default. Two allowances make the rolling regression the strongest simple competitor, so that a win by the regime model is not an artefact of ignoring the rolling window's estimation noise. The leverage factor `1 + h_t` is the classical allowance for estimating B from only W days. The correlation shrinkage stops 66 residual correlations estimated from 126 days from dominating the score: in the prototype the unshrunk benchmark lost to the regime model by 0.91 nats per test day, the shrunk one by 0.62, with a mean shrinkage intensity of 0.75. The shrinkage leaves the variances, and so the marginal predictive densities of 8.6, unchanged.

### 8.4 Rolling origin

- Origins at test-day indices `T_train + j * refit_every` (default 63) for j = 0, 1, ... while below T. Origin 0 reuses the train fit.
- At origin j ≥ 1, fit on all days before it (an expanding window): warm start from the previous origin's estimate plus `rolling_restarts` (4) random small-EM candidates with keys `key_for(seed, ROLLING, K, link_id, j, c)`. Keep the best non-degenerate fit, then polish, refine and certify it (6.5 to 6.8).
- Score the days from this origin to the next with one forward pass over all days up to the block's end, using that origin's parameters.
- These fits only predict; their parameters are never interpreted. A fit that is not certified is still used, and its certificate is recorded with the scores. If every candidate at an origin is degenerate, the origin keeps the previous origin's parameters and says so. Either way the forecast stays causal, and the forecasting method is fixed in advance rather than repaired by hand.

A test must check causality: changing data after day t leaves every score up to day t unchanged.

### 8.5 Comparing forecasters

**Primary family.** `hmm_rolling` against `ols126_t`, the practitioner's benchmark, and against `static_rolling`, the same model without regimes refitted on the same expanding windows. The first comparison can be won by a longer estimation window alone; the second isolates the regimes. Holm at α = 0.05 over the two decision p-values. Every other pair is secondary.

**When there is no regime model on train.** If `M_A_train` would have one regime (possible only with `min_regimes = 1`) or no train fit with K ≥ 2 is eligible, RQ3 answers "no regime model on train". Both primary comparisons are then made with the K = 2 train fit with the lower BIC of its two links and labelled exploratory, provided that fit is eligible; otherwise they are not made, and the README says why.

For forecasters A and B, let `d_t = CS_A[t] - CS_B[t]` over the n test days, with mean `dbar`. Test equal expected score, two-sided:

- **EWC test** (Lazarus, Lewis, Stock and Watson 2018; for forecast comparisons, Coroneo and Iacone 2020): `B_e = floor(0.4 n^(2/3))` cosine terms (22 for n = 415), `Lambda_j = sqrt(2/n) sum_t (d_t - dbar) cos(pi j (t - 1/2) / n)`, `Omega = mean_j Lambda_j²`, `t = dbar / sqrt(Omega / n)`, with p-value from Student-t with `B_e` degrees of freedom.
- **Stationary bootstrap** (Politis and Romano 1994): mean block length `ceil(n^(1/3))` (8 for n = 415), 9,999 resamples of the centred series, `p_SB = (1 + #{|mean*_r| >= |dbar|}) / (R + 1)`, keys `key_for(seed, TEST, pair_id)`.
- **Decision p-value** `p = max(p_EWC, p_SB)`.
- Also reported, without a decision:
  - the Newey–West statistic with lag `floor(4 (n/100)^(2/9))` and a normal p-value (version 2's test, for continuity);
  - the five days with the largest `|d_t|` and their share of `sum_t d_t`;
  - the decision p-value recomputed without the days of any episode (8.9) that falls in the test period.

Sizes at the 5% level in the prototype (n = 400, 2,000 samples per design):

| Design | Newey–West | EWC | Stationary bootstrap | max(EWC, SB) |
|---|---|---|---|---|
| iid t3 | 0.053 | 0.048 | 0.058 | 0.043 |
| AR(1) 0.3, t3 innovations | 0.063 | 0.043 | 0.065 | 0.041 |
| AR(1) 0.3 with rare skewed jumps | 0.079 | 0.070 | 0.079 | 0.065 |

Power at a mean of 0.25 for the AR(1) design: Newey–West 0.955, decision rule 0.919. The last design mimics crash days, where a few large score differences dominate. No asymptotic test is well sized there at n = 400, which is why the influence check is reported.

The comparison is between forecasting methods (model plus estimation scheme). Giacomini and White's (2006) theory assumes a rolling estimation window of fixed size, and the HMM uses an expanding one, so the p-values are approximate in that sense (section 14).

### 8.6 Calibration

For each forecaster of 8.3 and each sector i, the **marginal PIT** is `u_t = P(y_it <= observed y_it | f_t, I_{t-1})`:

- **HMM forecasters:** a mixture over regimes with weights proportional to `p_t(k) exp(a_t(k))`, of univariate t marginals. Location `(B_k' x_t)_i`. Scale `sqrt(Sigma_e[k][i,i])` with df `nu_e[k]` under independent scales, or `sqrt(Sigma_e[k][i,i] (nu_k + delta_f) / (nu_k + F))` with df `nu_k + F` under a shared scale.
- **OLS forecasters:** the univariate normal or t marginal with the leverage-inflated scale.

Reported, without a decision, per forecaster and sector:

- **98% interval coverage**: the share of `u_t` inside [0.01, 0.99] (expected 0.98), with Kupiec's likelihood-ratio test on the number of days outside it (Kupiec 1995);
- **leftover volatility clustering**: the Ljung–Box test with 10 lags on the squared, demeaned z-scores `z_t = Phi^{-1}(u_t)` (Ljung and Box 1978).

The Berkowitz (2001) test is not used. In the prototype, against data from a regime model, it rejected a static Gaussian regression only 2% to 4% of the time, less often than its own size (4% to 6%). The two checks above rejected that wrong forecaster 14% to 19% (coverage) and 53% to 63% (Ljung–Box) of the time, at sizes of 4.2% to 5.4% and 3.8% to 4.8% (500 samples of 400 days).

### 8.7 Beta-path comparison

For each highlighted sector (`report.highlight`) and `M_A_train`, compare the filtered regime-implied market loading with the 126-day rolling OLS loading over the test period. Report:

- their correlation;
- the mean absolute difference;
- the lag (from −20 to +20 days) that maximises the cross-correlation of their daily changes. A positive lag means the rolling path lags the regime path.

### 8.8 Regime contrasts, levels, dispersion and multiple testing

On the full-sample fit of the analysis model `M_A` (8.1), with the decision rules of 7.8 and the smallest effect of interest **δ = 0.10** (`evaluation.sesoi`), about 1.5 times the standard error of the 126-day rolling beta (5.7). Top and bottom are the regimes with the highest and lowest market variance (5.5).

- **Primary family:** `Delta_CAPM[i]` for XLU, XLP and XLV (`evaluation.primary_family`). Holm step-down at α = 0.05, applied separately to the difference p-values and to the equivalence p-values; then the classification of 7.8 and the exclusion bound.
- **Level family:** `beta_CAPM[top, i]` for XLU, XLP and XLV against 1, with the one-sided test of 7.8 (H1: β < 1). Holm at α = 0.05. A rejection means the sector stays defensive in the most volatile regime.
- **Dispersion:** the log dispersion ratio of 5.10. It gets the difference test of 7.8 at α = 0.05, on its own, and its decision interval is reported on the ratio scale. Below 0, sector betas sit closer together in the most volatile regime (the "betas go to one" pattern); above 0, further apart.
- **Secondary family:** `Delta_CAPM` and the market-loading `Delta_FF` for all eleven sectors (22 contrasts). Benjamini–Hochberg at q = 0.10, applied separately to both kinds of p-value; then the classification and exclusion bounds.
- **Sensitivity to K** (reported, no decision): every statistic above, with its estimate, `se_obs` and `se_rob`, for every certified full-sample fit with the link of `M_A` and K ≥ 2, in `k_sensitivity.csv`. A contrast compares the regimes with the highest and lowest market variance, so its meaning depends on K. With fewer regimes than the market has, the top or bottom regime mixes two kinds of day and the contrast shrinks toward zero. With more, a regime is split by volatility, and the contrast keeps its expected value but gets noisier. BIC is conservative at this size (8.1, 8.13), so the README shows this table next to the RQ1 results.
- Every statistic is reported with:
  - `se_obs`, `se_rob` and `se_boot`, and the decision interval;
  - `p_boot`, `p_rob`, `p_dec`, and for contrasts `p_equiv`, the class and the exclusion bound;
  - the adjusted p-values and the fragile flag.

### 8.9 Regime diagnostics and episodes

For each candidate model, report:

- occupancy `n_k` and the share of days by Viterbi regime;
- expected durations with `se_rob` (and bootstrap intervals for bootstrapped models);
- the average posterior probability of the assigned regime, `APP_k = mean of gamma_t(k) over days with Viterbi regime k` (0.8 or more suggests well-separated regimes);
- normalised entropy `H / (T log K)`.

**Episodes** (config `[[evaluation.episodes]]`) are every decline of the S&P 500 of 15% or more inside the window. Each runs from the first trading day after the closing high to the closing low, clipped to the sample. They are an external check, never used for fitting. No other decline reached 15%: the corrections of autumn 2023 and early 2026 fell about 10%.

| Episode | Start | End | Note |
|---|---|---|---|
| Q4 2018 sell-off | 2018-10-01 | 2018-12-24 | high on 2018-09-20, before the sample; decline 19.8% |
| COVID crash | 2020-02-20 | 2020-03-23 | high 2020-02-19; decline 33.9% |
| 2022 bear market | 2022-01-04 | 2022-10-12 | high 2022-01-03; decline 25.4% |
| 2025 tariff drawdown | 2025-02-20 | 2025-04-08 | high 2025-02-19; the 2025-04-08 close of 4,982.77 was 18.9% below it |

For each episode and model: the number of days, the share of days in each Viterbi regime and the mean smoothed probability of each regime. An episode with no day in the sample is listed as outside it, for example the 2025 episode in `robust_pre_2023`.

**Regime source.** For `M_A`, fit a Student-t HMM with the same number of regimes to the factors alone. It uses small-EM from the two volatility candidates and 16 random candidates with keys `key_for(seed, SOURCE, K, sample, candidate)`. Report the Hungarian-matched share of days on which the two models' most likely regimes agree, and the correlation of their top-regime smoothed probabilities. In simulation the agreement was 0.96 when regimes drove the factors and betas, and 0.56 when they drove only betas and residuals. Below 0.8, the README describes the regimes as partly beta regimes rather than market states.

**Composition breaks.** For each ticker listed in any event of `[[evaluation.composition_events]]` (3.1), on the full sample:
- regress the sector's excess return on the factors with an intercept and loadings for each regime of the factor-only path of the regime-source diagnostic (the argmax of its smoothed probabilities each day; a single regime when there is no analysis model), plus, for every event that lists the ticker, a shift of every coefficient from the event date that is common to all regimes;
- weight each day by the inverse residual variance of its regime, taken from a first unweighted fit of the same regression;
- for each event, test its F + 1 shifts jointly with a heteroskedasticity-robust Wald test (White 1980) in F form, F(F + 1, T − p), with p the number of coefficients. The robust covariance is HC3 (MacKinnon and White 1985): each squared weighted residual is divided by (1 − h_t)², with h_t the leverage of day t in the weighted regression.

Regimes with fewer than 30 days share one pooled block; if that block has fewer than 30 days, its days join the largest block (A2). An event with fewer than 250 days on either side is listed as outside the sample, and its shifts stay out of the regression. A shift from a date (an event or a placebo day) is identified when some regime block has at least 30 days on each side of the date between the neighbouring shift dates of the same regression, or the ends of the sample. An event whose shift is not identified is listed as not identified, with no statistic, and its shifts stay out of the regression; the check repeats until every remaining event is identified (A2). Report, per event and ticker, the shift in the market loading, the statistic, the p-value, the Benjamini–Hochberg-adjusted p-value within the event, and the number of events in the regression, with no decision.

**Placebo context (A2).** For each ticker, the same HC3 Wald F is also computed at placebo days: every trading day with at least 250 trading days before it and 250 from it on, more than 126 trading days from every composition event inside the sample, whose shift is identified. At each placebo day the ticker's regression gains one more block of F + 1 shifts from that day, common to all regimes, with the regression's weights kept. Report per ticker the number of placebo days and the share of them at which the test rejects at 5%, and per event the share of placebo statistics below the event's. The README reads each event's p-value against its ticker's placebo rejection share and describes the percentile, which is never treated as a p-value. No claim that an event changed a sector's loadings rests on these regressions: on the real panel they rejected at most ordinary dates, because the loadings also drift within regimes.

**Why this form of the break test.** Version 5's test was a K = 1 regression with an EWC long-run variance, validated on data without regimes (6.6% rejections at 5%). Under the realistic regime model of 8.13, with no composition change at all (1,000 panels, XLU, event after day 1,120 of 1,990), it rejected 14.7% of the time with an unchanged regime mix, and 15.3% when the stressed regime became five times rarer after the event. Two things go wrong:
- **Error rate.** Regime-dependent volatility inflates the EWC test's error rate: with regime-specific coefficients and EWC it still rejected 15.8% and 11.1%.
- **Regime mix.** A change in the regime mix moves K = 1 loadings by itself: with HC0 errors the K = 1 test rejected 9.2% and 11.7%.

Regime-specific coefficients with regime weights and HC0 errors rejected 5.7% and 6.5% on the full model's path, and 5.0% and 3.7% on the factor-only path (300 panels per scenario). They detected a shift in the market loading of 0.10 31% to 34% of the time, and of 0.15 65% to 66%. The factor-only path is used because a composition change in one sector cannot move it, whereas the full model could absorb such a change as a regime. Daily regression residuals have negligible serial correlation, so heteroskedasticity-robust errors suffice here. The EWC long-run variance stays where the scores are dependent (7.2, 8.5).

**Why one regression per ticker.** XLF, XLI, XLK, XLP and XLY are listed in both events. Tested one event at a time, as in version 6, an event's later days are compared with all earlier days, which straddle the other event. In simulation (1,000 panels per scenario, XLK, events after days 1,120 and 1,500 of 1,990, regime path of the full model at the true parameters, HC0 errors throughout), a shift of 0.15 in the market loading at the first event only made the one-event test of the second event reject 58% of the time, and a shift at the second event only made the test of the first reject 48% of the time. With both shifts in one regression, the test of the event without a shift rejected 6.2% and 6.9% of the time, and 6.7% and 7.2% without any shift. Separating the events costs power: a shift of 0.15 was detected 73% of the time at the first event and 60% at the second, against 95% and 87% for the one-event tests, which cannot tell the two events apart.

**Why HC3.** HC0 errors left the joint test slightly too liberal: in a second run of 1,000 panels it rejected 5.9% and 6.7% without any shift, and 5.3% to 6.1% at the event without a shift. HC3 rejected 5.3% and 5.1%, and 3.6% to 4.5%. It widens the errors of high-leverage days, here mostly the stressed regime's few days with large factor moves, and it is the usual recommendation for regressions of any size (Long and Ervin 2000). It costs a little power: a shift of 0.15 was detected 72% and 54% of the time with HC3, against 76% and 59% with HC0.

### 8.10 Coherence check

Compare the implied static CAPM betas of `M_A` (5.4) with the CAPM betas of the K = 1 fit with the same link, sector by sector. Large gaps mean the regime model distorts the average behaviour; report them.

### 8.11 Pre-registered decision table

The README must report every row below, whatever the outcome. Error rates are controlled within each family: Holm for the RQ1 primary and level families and the RQ3 primary family, Benjamini–Hochberg for the RQ1 secondary family. The dispersion test stands alone at 5%. There is no adjustment across families or questions, so each family's claims carry their own error rate and should be read that way.

| Question | Statistic | Rule |
|---|---|---|
| RQ2 | BIC over (K, link), full sample | `M_star = argmin BIC` among eligible fits. Also report BIC weights, the Kass–Raftery label, AIC, ICL, out-of-sample scores, `best_hits`, the reliability and answer stability of every candidate, the BIC difference between the links at `K_star`, and the design analysis of BIC's choice (8.13). |
| RQ1 primary | `Delta_CAPM` for XLU, XLP, XLV in the analysis model `M_A` (8.1) | difference and equivalence tests with δ = 0.10, each Holm at α = 0.05; one of four classes per sector (7.8); exclusion bounds. If BIC selects one regime, the answer is "no regimes selected", and the contrasts of the eligible fit with max(2, `min_regimes`) regimes (three by default) are reported as exploratory, without decisions; if no such fit is eligible, nothing is reported (8.1). |
| RQ1 levels | `beta_CAPM` in the top regime for XLU, XLP, XLV | one-sided test of β < 1, Holm at α = 0.05 |
| RQ1 dispersion | log dispersion ratio over the 11 sectors | two-sided, `p_dec <= 0.05` |
| RQ1 secondary | `Delta_CAPM` and `Delta_FF`, all 11 sectors | both tests, BH at q = 0.10; classes and exclusion bounds |
| RQ3 primary | mean CS difference of `hmm_rolling` (`M_A_train`) against `ols126_t` and against `static_rolling` | two-sided, `max(p_EWC, p_SB)`, Holm at α = 0.05 over the two |
| RQ3 secondary | the same against `ols126_gauss` and `hmm_frozen`; calibration (8.6); beta-path correlation, gap and lag; influence and episode-excluded results | reported, no decision |
| Robustness | the primary statistics in each robustness and ablation experiment (9.7) | reported side by side, no decision |
| Sensitivity | the RQ1 statistics at every certified K with the link of `M_A` (8.8) | reported next to RQ1, no decision |
| Diagnostics | `se_rob / se_obs` (7.7), fragile flags, ridge influence, fixed coordinates, scale flags, answer spreads, regime source, composition breaks | reported |

### 8.12 Reporting precision

In tables for people, an estimate is printed to the decimal place of the second significant digit of its reported standard error, for example 0.873 (0.012). Standard errors and p-values get two significant digits; p-values below 0.001 print as "< 0.001". Artifacts keep full precision (2).

### 8.13 Design analysis (before the data)

This is what the design can be expected to deliver, stated before any data is seen. It uses the realistic K = 3 parameters of the prototype: sector market loadings and residual scales typical of the ETFs, market volatility in the ratio 0.7 : 1.1 : 2.2 across regimes, and T = 1,990 (Appendix C).

**RQ2: what BIC can find.** Every candidate was fitted to simulated panels with small-EM (volatility, split and random candidates; long runs polished; degenerate fits dropped):
- **Correct specification (22 panels).** BIC chose two regimes in 19 panels and one in 3, never the true three. The third regime raised the log-likelihood by 167 to 415 nats (median 380), against the 600 that BIC asks for, and a fourth by 143 to 200. A three-regime fit nevertheless matched the true regimes on 94% to 99% of days (median 97%). AIC, which asks for about 160 nats per regime, overshot: among K ≥ 2 it chose three regimes in 8 panels and four in 14.
- **Volatility clustering inside regimes (18 panels).** Each day's factor deviations and residuals were multiplied by a common factor `exp(x_t - 0.04)`, with `x_t` a Gaussian AR(1) with persistence 0.98 and standard deviation 0.2. BIC chose two regimes in 17 panels and one in 1, and AIC four in 14. The three-regime fit's agreement with the true regimes fell to between 49% and 88% (median 74%).

A BIC answer of one or two regimes is therefore what this design produces even when the market has three, and RQ2 is reported with that caveat. It is also why RQ1 and RQ3 use at least three regimes (8.1). With the gate of 8.1, RQ1 has a primary answer in the 19 of 22 panels where BIC selected regimes, and the analysis model is then the three-regime fit, so the numbers below apply to it.

**RQ1.** Standard errors at the true parameters (two sets of four simulated panels):
- `Delta_CAPM`: 0.050 to 0.064 for XLP, XLU and XLV; median over the eleven sectors 0.051 to 0.058, range 0.039 to 0.086;
- the market-loading contrast: median 0.046;
- `beta_CAPM` in the top regime: 0.043 to 0.054 for the defensive sectors;
- the log dispersion ratio: 0.073.

Power of one primary contrast, normal approximation. Under Holm the first test runs at α/3 and the last at α, so each cell gives the range between the two.

| True \|Δ\| | Difference, se 0.05 | Difference, se 0.06 | Equivalence, se 0.05 | Equivalence, se 0.06 |
|---|---|---|---|---|
| 0 | 0.02 to 0.05 | 0.02 to 0.05 | 0.00 to 0.28 | 0.00 to 0.02 |
| 0.05 | 0.08 to 0.17 | 0.06 to 0.13 | 0.00 to 0.17 | 0.00 to 0.01 |
| 0.10 | 0.35 to 0.52 | 0.23 to 0.38 | 0.00 to 0.04 | 0.00 |
| 0.15 | 0.73 to 0.85 | 0.54 to 0.71 | 0.00 | 0.00 |
| 0.20 | 0.95 to 0.98 | 0.83 to 0.92 | 0.00 | 0.00 |
| 0.30 | 1.00 | 1.00 | 0.00 | 0.00 |

Consequences, recorded now so that they cannot be explained away later:
- **Large changes are detectable; small ones are not.** A change of 0.15 to 0.20 or more in a defensive sector's beta will probably be found. A change of 0.10 is found at best half the time.
- **"Equivalent" is out of reach for the primary family.** With Holm, equivalence within ±0.10 needs a standard error below 0.047 to be possible at all, and below 0.029 for 80% power. A small true change will usually be classified "inconclusive". The exclusion bound, expected at 0.12 to 0.15 when there is no change, says how large a change the data rule out.
- **The level tests are strong.** For top-regime betas between 0.47 and 0.66 their power is close to 1.
- **The dispersion test is moderate.** It detects a log ratio of 0.20 (a 22% change in spread) with probability 0.78, and 0.10 with probability 0.28.
- **K = 4 contrasts are much noisier.** They involve a crash regime of a few dozen days, and their standard errors were 0.05 to 0.11 in the prototype. Answer stability (6.3) decides whether they are reported at all.

**RQ3.** Under the same design, with 1,575 train and 415 test days and frozen train fits (no rolling refits), the results over 200 simulated panels were:
- **Against the model without regimes.** The regime model scored 0.144 nats per test day better on average (sd over panels 0.080). The primary test, after Holm, detected the difference in 73% of panels.
- **Against the 126-day rolling regression.** The regime model won in every panel: by 0.88 nats per day against the unshrunk benchmark of version 5, and by 0.62 against the shrunk one of 8.3 (60 panels).
- **Where the rolling regression loses.** Even the model without regimes beat the shrunk rolling regression, by 0.45 nats per day. Most of the rolling regression's deficit is therefore the estimation noise of 126-day windows, not missing regimes, and the comparison with `static_rolling` is the one that speaks to regimes.

**What BIC's two regimes would have delivered.** Two-regime fits of correctly specified panels (24 panels) kept a median 80% of the three-regime contrasts: −0.033, −0.085 and −0.036 for XLP, XLU and XLV, against the true −0.060, −0.109 and −0.035. Their Monte Carlo standard deviations were 0.039 to 0.049. The primary difference test would then detect XLU's change 30% to 46% of the time and XLP's 6% to 13%, against 26% to 41% and 11% to 22% with three regimes (with the standard errors listed under RQ1 above). Frozen two-regime train fits beat the model without regimes by 0.102 nats per test day (sd over panels 0.076), detected in 58% of panels, against 0.144 and 73% with three regimes. In both cases the comparison with the rolling regression is rejected first, so after Holm this test runs at α. The two-regime contrasts are also a different quantity: depending on the panel, the top regime took in the neutral days or the bottom regime did (the smaller regime held 252 to 933 days), so each contrast mixed two kinds of day.

**When there are no regimes.** On panels without any regimes (the static model with the neutral regime's parameters, 20 panels), forced two-regime fits found spurious regimes, some as small as 81 days. Their CAPM contrasts had a Monte Carlo standard deviation of 0.108 at the median sector. Intervals from the observed information missed zero 24% of the time at the 5% level, robust intervals 7.2% of the time (8.8% for the defensive sectors). This is why RQ1 makes no claim when BIC selects one regime (8.1), and why the observed information never decides (7.8).

These numbers assume the model is right, except where stated. With real data, the size of both RQ3 gaps is the finding.

---

## 9. Architecture

### 9.1 Packages and dependency rule

```
src/regime_beta/
  __init__.py        selects the JAX CPU backend (unless JAX_PLATFORMS is set) and enables float64
  config.py          load, extend, validate and hash configurations; model ids (implemented)
  prereg.py          pre-registration lock (implemented)
  cli.py             command line (implemented; calls the experiment layer)
  core/              arrays.py and keys.py (implemented), linalg.py, student_t.py, hmm.py, stats.py
  data/              sources.py, french.py, panel.py, qa.py        (the only network and raw-file code)
  model/             spec.py (implemented), params.py, likelihood.py, moments.py, simulate.py
  inference/         em.py, refine.py, information.py, robust.py, bootstrap.py
  evaluation/        selection.py, forecast.py, calibration.py, betas.py, diagnostics.py
  experiment/        run.py, artifacts.py, schemas.py (implemented)
  report/            figures.py, tables.py
```

Allowed imports inside the package (a test parses every module and enforces the table):

| Layer | May import |
|---|---|
| `config` | nothing from the package |
| `prereg` | `config` |
| `core` | `core` |
| `data` | `config`, `core` |
| `model` | `config`, `core` |
| `inference` | `config`, `core`, `model` |
| `evaluation` | `config`, `core`, `model`, `inference` |
| `experiment` | everything except `report`, `cli` and `prereg` |
| `report` | `config`, `core`, `model`, `evaluation`, `experiment` |
| `cli` | `config`, `experiment`, `report`, `prereg` |

Every layer may also import its own modules. `data` and `model` never import each other: `PanelArrays` lives in `core/arrays.py`. `core` and `model` are pure functions of arrays: no I/O, no global state, jit-compatible, with the data passed as arguments so each function compiles once per shape.

### 9.2 Model specification

`ModelSpec` is a frozen dataclass: `K, N, F, scale_link, factor_block, residual_cov, tails, nu_bounds, nu_init, ridge, cov_prior_days, dynamics`, built from `[model]` and one (K, link) pair. A shared scale requires the factor block and t tails. Stage 1 accepts only `dynamics = "static"`; any other value must fail validation with a message naming the stage that will add it (`"random_walk"`: Stage 3).

### 9.3 Core interfaces

```python
# model/likelihood.py   (arrays in, so that everything jit-compiles)
def emission_logdens(params, F, Y, spec) -> Emissions                # a, c, u_f, u_e, delta_f, delta_e
def posterior(params, F, Y, spec, mask=None) -> Posterior             # loglik, gamma, xi, filtered, predicted, scores, entropy
def predictive_logdens(params, F, Y, spec, mask=None) -> Predictive   # per-day JS_t and CS_t: the central interface
def objective(params, F, Y, spec, sigma0, mask=None) -> jax.Array     # O(theta) of 4.4, differentiable

# model/params.py
def to_unconstrained(params, spec) -> jax.Array                       # 4.5, finite everywhere
def from_unconstrained(eta, spec) -> Params
def initial_free_mask(params, xi_counts, spec, est) -> FreeMask       # 6.5

# inference
def fit(panel, spec, est, key, sigma0=None, warm_start=None, previous=None, n_days=None) -> FitResult   # em.py: 6.3 to 6.9
def scores(fit, panel) -> np.ndarray                                  # robust.py: n_days x p per-day scores
def robust_se(psi, terms) -> (np.ndarray, int)                        # robust.py: EWC on influence series
```

`previous` is the best fit with K − 1 regimes (same link and sample), the source of the split candidates. `n_days` is the length of the prefix the fit uses (default: the whole panel); `mask` is the matching day mask of 6.4.

Every fitting engine, in this stage and later ones, returns a `FitResult` with at least:

- `params`, `loglik`, `objective` and `posterior`;
- `free`, the `FreeMask`;
- `certificate`: gradient maximum, eigenvalue range, condition number, fixed coordinates, ridge influence, Newton steps;
- `diagnostics`: iterations, restarts, `best_hits`, reliability, and the competitive optima of 6.3 with their parameters;
- `spec`.

Every model exposes `predictive_logdens`. From it the framework derives the log-likelihood, the robust standard errors and the forecast comparisons, so a later stage that implements it gets all three for free.

### 9.4 Forecaster protocol

```python
class Forecaster(Protocol):
    name: str
    def conditional_scores(self, panel: PanelArrays) -> np.ndarray: ...       # (T,), NaN outside the test split
    def marginal_pits(self, panel: PanelArrays) -> np.ndarray: ...            # (T, N), NaN outside the test split
    def market_beta_path(self, panel: PanelArrays, kind: str) -> np.ndarray: ...  # (T, N); kind "filtered" or "predicted"
```

The evaluation layer only sees this protocol, so later stages add forecasters without touching it.

### 9.5 Artifacts

`results/<experiment>/` (experiment name from the config) is written only by `experiment/artifacts.py`, with `schema_version = 7` in every JSON file. Figures go to `figures/<experiment>/`.

| Path | Content |
|---|---|
| `manifest.json` | resolved config, `config_hash`, `data_id`, `panel_meta`, package versions, Python and platform, git commit if available; no times |
| `timings.json` | start and end time and duration of each step (the only file that differs between identical runs) |
| `checksums.sha256` | SHA-256 of every other artifact, one line per file, sorted by path |
| `inputs/<step>.json` | step, `data_id`, `config_hash` and package version used by fit, bootstrap, evaluate and report |
| `selection.csv` | one row per model and sample: 8.1 columns, BIC weights, certificate fields, `best_hits`, reliability, competitive optima, answer spread and stability, eligibility, degenerate counts, the BIC choice of the sample, and the analysis model with its status (selected, raised, fallback) |
| `composition_breaks.csv` | event, date, ticker, days before and after, number of regimes, Wald F, its degrees of freedom, p-value and Benjamini–Hochberg-adjusted p-value, shift in the market loading, number of events whose shifts share the ticker's regression, whether the event's shift is identified, number of placebo days, share of placebo days rejecting at 5%, the event's percentile among the placebo statistics (8.9, A2) |
| `k_sensitivity.csv` | for every certified full-sample fit with the link of `M_A` and K ≥ 2: model, K, link, eligibility, whether it is `M_star` and whether it is `M_A`, and the estimate, `se_obs`, `se_rob` and robust degrees of freedom of every RQ1 statistic; no p-values (8.8) |
| `{model}/params.json` | natural parameters, fixed coordinates with reasons, certificate |
| `{model}/estimates.csv` | long format: quantity, regime, ticker, factor, estimate, se_obs, se_rob, se_cond, se_boot, ci_lo, ci_hi, boundary, scale_flag |
| `{model}/regimes.csv` | date, split, smoothed, filtered and predicted probability per regime, Viterbi regime |
| `{model}/beta_paths.parquet` | date × ticker: smoothed, filtered and predicted market loading and CAPM beta; rolling OLS loading |
| `{model}/rq1.csv` | one row per RQ1 statistic (primary, level, dispersion and secondary families): family, ticker, quantity, estimate, null value, alternative, standard errors and robust degrees of freedom, half width, p_boot and its Monte Carlo error, p_rob, p_dec, adjusted p-value, rejected, fragile; for contrasts also the equivalence p-values (bootstrap, robust, decision and adjusted), equivalent, classification and exclusion bound |
| `{model}/diagnostics.json` | occupancy, durations, APP, entropy, episodes, ridge influence, bootstrap counts and label switches, agreement and misspecification diagnostics, regime source, the contrasts at every competitive optimum |
| `oos/scores.parquet` | date, forecaster, CS, JS |
| `oos/tests.csv` | family (primary or secondary), forecaster A, forecaster B, mean difference, EWC t and p, SB p, decision p, Holm-adjusted p for the primary family, Newey–West t and p, influence share, episode-excluded p |
| `oos/calibration.csv` | forecaster, ticker, n, interval level, coverage, days outside, Kupiec p, Ljung–Box lags, statistic and p |
| `oos/candidates.csv` | model, K, scale link, test days, mean conditional and joint log score per test day of the candidate's train fit, frozen, as `hmm_frozen` (8.1, 8.3, 8.11; reported next to BIC) |
| `tables.md` | the Markdown tables of the README |

`{model}` is the model id, for example `k3_shared`.

**Contracts.** `experiment/schemas.py` lists the required columns (with kinds) of every CSV and the required keys of every JSON artifact. Every artifact must validate before it is written. A later stage may add columns or keys but must never remove or change one.

**Inputs.** Every step writes `inputs/<step>.json` with the `data_id`, `config_hash` and package version it used. A step must refuse to read the artifacts of an upstream step whose inputs file differs from its own, and tell the user which step to rerun. PNG figures are written without the matplotlib "Software" metadata, so identical inputs give identical bytes.

### 9.6 Random keys

`key_for(seed, purpose, *ids)` folds a purpose id (`INIT = 1`, `BOOTSTRAP = 2`, `ROLLING = 3`, `TEST = 4`, `SOURCE = 5`) and then each integer id into `jax.random.key(seed)`. Streams are therefore independent of the order in which fits run: adding K = 5 later does not change any K = 1 to 4 result. Experiments share the seed, so ablations use common random numbers, which makes their comparisons less noisy.

### 9.7 Configuration and experiments

- An experiment is one TOML file in `configs/`. An override file starts with `extends = "default.toml"`; tables merge recursively, arrays and scalars replace.
- `config_hash` is the SHA-256 of the canonical JSON of the resolved configuration (sorted keys, ISO dates).
- Shipped experiments:

| File | Change from default | Purpose |
|---|---|---|
| `default.toml` | none | the pre-registered analysis |
| `ablation_beta_only.toml` | `factor_block = false`, independent scales only | regimes from betas alone |
| `ablation_diag.toml` | `residual_cov = "diag"` | cost of ignoring residual correlation |
| `ablation_gaussian.toml` | `tails = "gaussian"`, independent scales only | cost of thin tails |
| `robust_shrinkage.toml` | `cov_prior_days = 10` | small-regime regularisation |
| `robust_start_2019.toml` | `start = 2019-01-02` | without the Q4 2018 sell-off |
| `robust_three_factors.toml` | factors Mkt-RF, SMB, HML | three of the five factors (the SMB of the five-factor file, not the three-factor file's) |
| `robust_pre_2023.toml` | `end = 2023-03-17`, `test_start = 2022-03-17`, at least 800 train and 240 test days | the sample before the 2023 GICS reclassification (3.1); its test period is the last year before the change |
| `smoke.toml` | K ≤ 2 with `min_regimes = 2`, tiny budgets, 2020-01 to 2021-06 | the offline end-to-end test only (T39); not an analysis |

### 9.8 Command line

`regime-beta fetch | fit | bootstrap | evaluate | report | verify | prereg | all`, each with `--config PATH` (default `configs/default.toml`):

- `fetch` and `all` take `--refresh`;
- `fit` and `all` take `--models` (model ids, default all candidates);
- `prereg` takes one of `--init`, `--check`, `--update`, `--record-data` (9.9);
- for an experiment listed in `prereg.lock`, `fit` and `all` refuse to fit until the data vintage is recorded and then refuse a panel built from other raw files, while `fetch` reuses the recorded raw files and refuses `--refresh` (9.9);
- `all` ends by writing `checksums.sha256`, and `verify` recomputes every checksum in it and reports any difference.

`cli` reaches `report` only to run the report step. Console output is ASCII only, because the development machine runs Windows.

### 9.9 Pre-registration protocol

Before the first `fetch` of real data:

1. Run `regime-beta prereg --init`, which writes `prereg.lock`. The lock holds:
   - the SHA-256 of SPEC sections 1 to 8 (questions, conventions, data, model, derived quantities, estimation, inference and the analysis), with line endings and trailing spaces normalised;
   - the `config_hash` of every resolved experiment in `configs/` except `smoke.toml`, so comments may change but values may not, and an experiment cannot be added or removed unnoticed;
   - the number of amendments in section 15.
2. Commit the lock with this spec, the plan and the configs, tag the commit `prereg-v7`, and push both.
3. Have the README cite the tag and its commit hash.

After the first `fetch`, and before any fit:

1. Run `regime-beta prereg --record-data`. It copies `raw_sha256` from the default panel's `panel_meta.json` (3.3) into the lock: the data vintage of 3.5.
2. Commit the lock and push. The commit's place in the history shows that the vintage was fixed before any model was fitted.

From then on, for every experiment the lock lists, `fetch` reuses exactly the recorded raw files, `fetch --refresh` is refused, and `fit` refuses a panel whose raw files differ from the recorded ones. Every experiment builds its panel from the same cached raw files, so the robustness runs share the vintage. A new vintage needs an amendment first, exactly like a change to a decision.

After the tag, `tests/test_prereg.py` fails if sections 1 to 8 or an experiment's values change, or if an experiment is added or removed. To make a change:

1. Add an amendment `### A<n>. <date>: <sections>: <change>` to section 15, with the reason and whether any result had been seen.
2. Make the change.
3. Run `regime-beta prereg --update`, which refuses unless the amendment count went up. It keeps the recorded data vintage; `--record-data` may then record a new one.

The git history and the lock together make every change after the tag visible.

---

## 10. Extension points for later stages

| Stage | Plugs in as | Reuses |
|---|---|---|
| 2: Bayesian | `inference/nuts.py` (NUTS on η, priors in a new `[priors]` table) or `inference/gibbs.py` with `core/hmm.ffbs`; label switching handled with the posterior-overlap alignment of 7.5 applied to draws | `model.likelihood.objective` (the forward pass marginalises the regimes), the bijector of 4.5, the Forecaster protocol (posterior-averaged scores and PITs) |
| 3: Kim filter | `dynamics = "random_walk"`: betas follow `beta_t = beta_{t-1} + eta_t` with regime-dependent noise; `core/kalman.py` and `core/kim.py`; maximum likelihood with the polish, Newton and certificate of 6.6 to 6.8 | data, `ModelSpec`, `predictive_logdens`, robust standard errors, evaluation, bootstrap, artifact contracts |
| 3.5: dual Kalman | `inference/dual_kf.py`: an online filter pair for betas and slowly moving parameters | Forecaster protocol, beta-path comparison, calibration |
| 4: t-EGARCH | `model/garch.py`: conditional variances of factors and residuals, conditional betas from conditional covariances; it removes the within-regime clustering that makes Stage 1's scale-parameter errors unreliable | `predictive_logdens`, Forecaster protocol, forecast tests, calibration |
| Portfolio extension | `evaluation/portfolio.py`: regime covariances `Cov(y \| k)` of 5.3 weighted by predicted probabilities, with Ledoit–Wolf shrinkage | `moments.py`, predicted probabilities |

The rule that makes this work: a new stage adds modules, configuration values and artifact columns, and never changes the meaning of an existing column. The contracts of 9.5 and the golden fits of T43 check it.

---

## 11. Verification

Tests run offline, on fixtures and simulated data. Tests marked `slow` (a few minutes) are excluded by default and run with `uv run pytest -m slow` before a release; CI runs the default set, which includes the end-to-end test.

| ID | Test | Pass condition |
|---|---|---|
| T1 | Forward–backward against brute-force enumeration (K = 3, T = 6, emission log-densities near −400) | log L, γ and ξ agree to 1e-10 |
| T2 | Normalisation | rows of γ and A sum to 1; each ξ_t sums to 1; ξ marginals equal γ_t and γ_{t+1} |
| T3 | Causality of the forward pass | changing emissions after day t leaves JS_s and CS_s unchanged for s ≤ t |
| T4 | t and Gaussian log-densities | equal `scipy.stats.multivariate_t.logpdf` and `multivariate_normal.logpdf` |
| T5 | Weighted LS equals GLS | numerical minimisation of the GLS objective with a random Σ gives the WLS solution to 1e-5 |
| T6 | ν recovery | 20,000 draws of a five-dimensional t with ν = 5, K = 1: estimate within 0.5 |
| T7 | Monotone EM | penalised objective never drops by more than 1e-9 relative, for m = 0 and m = 20, under both scale links |
| T8 | Recovery | simulated K = 2, T = 3,000, F = 2, N = 3: state accuracy ≥ 0.95, largest loading error ≤ 0.15, diagonal of A within 0.02 |
| T9 | Determinism | same key and data give identical objectives and parameters |
| T10 | French parser | fixture with text header and footer: six columns, dates parsed, percent units kept, footer ignored, missing-value code raises |
| T11 | Panel | hand-made prices: excess returns, inner join, no NaN, unique increasing dates, fixed end date, date-based split, contract of 3.3; panel and meta written to the experiment's own directory, and `raw_sha256` holds the digest of each raw file |
| T12 | Parameter count | formula of 4.6 equals the table and the length of η, for every row of the table |
| T13 | Label ordering | sorted by market variance including the factor ν / (ν − 2), also in a case where the scale entries sort the other way; permutation applied to both axes of A and to every regime-indexed array |
| T14 | Conditional score | CS_t equals brute-force `log p(y_t \| f_t, I_{t-1})` to 1e-10 |
| T15 | Path entropy | H equals brute-force entropy of `P(S_{1:T} \| I_T)` to 1e-10 |
| T16 | Bijector | natural → η → natural round-trips to 1e-12; finite for an exact-zero transition and for ν exactly on a bound |
| T17 | Gradient | directional derivatives of O along 20 random directions equal Richardson-extrapolated central differences to 1e-7 relative |
| T18 | Polish, Newton, certificate | on simulated K = 2 data: L-BFGS then Newton reaches max\|grad\| ≤ 1e-9 within 3 steps, the objective never decreases, the fit is certified |
| T19 | Information against bootstrap (slow) | simulated K = 2, R = 200: median `se_obs / se_boot` over loadings in [0.85, 1.15] |
| T20 | Label alignment | 100 randomly permuted replicates of a design with two similar regimes are all restored by posterior overlap and by the parameter cost |
| T21 | Mixture moments | implied static CAPM betas equal Monte Carlo values from 400,000 simulated days to within 0.02 |
| T22 | Shrinkage prior | m = 0 reproduces the ridge-only update; for m > 0 the M-step maximises the penalised Q (checked against a numerical optimiser) |
| T23 | Forecast tests | EWC, stationary bootstrap and Newey–West match hand-computed examples; stationary-bootstrap block lengths have mean `ceil(n^(1/3))` within Monte Carlo error |
| T24 | Holm and BH | match worked examples from the original papers, with rejection at p ≤ α |
| T25 | Alignment and window-end gates | a fixture with factors shifted by one day fails 3.4; so does one whose factor file ends a month before `data.end` |
| T26 | Configuration | `extends` deep merge, validation errors, model ids, fixed dates, and a stable `config_hash` |
| T27 | Precision | every model array is float64 and JAX x64 is on after `import regime_beta` |
| T28 | Rolling origin and day masks | perturbing data after day t leaves all scores up to day t unchanged; log L, γ, ξ and the scores of the real days of a masked prefix equal those computed on the truncated arrays to 1e-12 relative; a train fit's η is bitwise identical when every test-day value is replaced by noise or +inf; an origin whose candidates are all degenerate keeps the previous origin's parameters, and an uncertified origin fit is used with its certificate recorded |
| T29 | Layering | no module imports from a layer above it (9.1) |
| T30 | Shared scale density | factor block plus conditional asset block equals the joint `t_{F+N}` density of SciPy to 1e-10 |
| T31 | Scale-link selection (slow) | BIC picks the generating link for data simulated under each link (K = 2, T = 3,000) |
| T32 | Boundary rules | a fit with an unvisited transition is certified after the count rule; a ν driven to a bound is fixed by the bound rule or the flat-direction rule |
| T33 | Per-day scores | column sums equal the gradient of log L to 1e-9 relative; one column matches finite differences |
| T34 | Robust standard errors (slow) | 200 datasets per design (K = 2, F = 2, N = 3, T = 2,000). For CAPM contrasts and loadings, the coverage of 95% robust intervals is at least 0.91 under correct specification, under a shared latent scale fitted with independent scales, and under within-regime GARCH; under the first two, the median of `se_rob / MC sd` lies in [0.9, 1.1]. |
| T35 | Rolling OLS forecaster | predictive density equals the formula of 8.3; the shrinkage intensity matches a hand-computed Schäfer–Strimmer example and lies in [0, 1]; variances are unchanged by the shrinkage; the density tends to the plug-in density as W grows |
| T36 | Decision duality | with R = 1,999: the decision interval excludes zero exactly when `p_dec <= 0.05`; `c_boot` is the 100th largest deviation; ties handled as in 7.4 |
| T37 | Checksums | two identical runs give identical `checksums.sha256`; `verify` detects a changed artifact; `timings.json` is excluded |
| T38 | Model selection | `M_star` is the BIC minimum among eligible fits only; an uncertified, unreliable or answer-unstable minimum is skipped and listed; the analysis model follows 8.1 for every combination of `K_star`, `min_regimes` and eligibility, including the "raised" and "fallback" cases |
| T39 | End-to-end | on a synthetic panel with `configs/smoke.toml`, every step from `fit` to `verify` runs offline; every artifact validates against `experiment/schemas.py`; a second run gives identical checksums |
| T40 | Pre-registration lock and data vintage | `prereg --check` passes on the repository once the lock exists; sections 1 to 8 are locked and section 9 is not; `update` refuses without a new amendment; config comments do not count, values do; added and removed experiments are reported; `smoke.toml` is not locked. `--record-data` writes the raw digests once; `fit` refuses a locked experiment before they are recorded and refuses a panel built from other raw files; `fetch --refresh` is refused once they are recorded; a second vintage needs an amendment, and `update` keeps the recorded one (implemented) |
| T41 | Calibration checks | Kupiec and Ljung–Box match worked examples; under a true model their size is within Monte Carlo error of 0.05 (slow) |
| T42 | Equivalence test | at the boundary \|Δ\| = δ, the bootstrap and robust TOST reject within Monte Carlo error of 0.05 |
| T43 | Golden fits | the committed fits on the committed simulated panels (K = 2, both links) are reproduced to 1e-7 in η |
| T44 | Influence series | `psi` equals `G' I^{-1} s_t` computed by dense algebra; on data simulated from the model (K = 2, T = 3,000) the median of `se_rob / se_obs` over loadings lies in [0.85, 1.15] |
| T45 | Answer stability | a fit with a competitive optimum whose contrasts differ from the best's by more than δ/2 is flagged, one within δ/2 is not, and K = 1 is always stable; on the K = 4 design of Appendix C the default procedure flags the fit (slow) |
| T46 | Regime source (slow) | agreement with the factor-only HMM is at least 0.9 on data whose regimes drive the factors, and at most 0.7 on data whose regimes drive only betas and residuals (K = 3, T = 1,990) |
| T47 | RQ1 level and dispersion statistics | the one-sided p-values and the exclusion bound match hand-computed examples; with R = 1,999 the exclusion bound equals the larger absolute endpoint of the 90% decision interval; the delta-method se of the log dispersion ratio is within 15% of its Monte Carlo standard deviation over 100 simulated panels (slow) |
| T48 | Composition breaks | the weighted, regime-specific Wald F with HC3 errors and its p-value match a hand-computed example, also with two events in one regression; a pooled block of fewer than 30 days joins the largest block and an unidentified event is listed, not fitted; the placebo statistics equal direct weighted HC3 regressions with the extra block to 1e-10, and the placebo columns follow from them (A2); on 1,000 panels from the realistic K = 3 model, with the regime chain continuing across the event (A2), without a composition change the rejection rate at 5% among panels in which the event is identified lies in [0.03, 0.08], also when the stressed regime is five times rarer after the event; a shift of 0.15 in XLU's market loading at one event is rejected at least 50% of the time; for a ticker in two events, a shift of 0.15 at one of them leaves the other's rejection rate in [0.03, 0.08] (slow) |
| T49 | Fallback rules | with one regime selected on the full sample, RQ1 reports "no regimes selected" and analyses the eligible fit with max(2, `min_regimes`) regimes as exploratory; with no regime model on train, RQ3 reports "no regime model on train" and uses the eligible K = 2 train fit as exploratory; nothing when those fits are not eligible |
| T50 | K sensitivity | `k_sensitivity.csv` lists every certified full-sample fit with the link of `M_A` and K ≥ 2, flags `M_star`, `M_A` and the eligible fits, repeats each fit's estimates and robust standard errors exactly, and holds no p-value |

The prototypes behind this spec passed:
- T1 to T3, T5 to T8, T12, T14 to T16, T18 to T21;
- T30, T31, T33, T34, T42, the size part of T41, and the Student-t half of T4;
- the masked-prefix parts of T28, T46, and the size and power parts of T48 for one event and for two events in one regression (Appendix C);
- the determinism behind T9 and T37, across separate processes (Appendix C);
- the T40 data-vintage cycle and the refusals of `fit` and `fetch --refresh`, which are implemented and tested in the scaffold.

---

## 12. Performance budget

Measured in the prototype on a shared cloud CPU at the real size (T = 2,000, N = 11, F = 5), with data passed as arguments so that nothing recompiles:

| Operation | Time |
|---|---|
| one EM iteration (K = 3) | about 2 ms |
| objective value and gradient (K = 3) | about 3 ms |
| Hessian, 468 coordinates (K = 3) | 2.8 s (10.8 s on the first call, which compiles) |
| per-day score matrix, 2,000 × 468 | 0.75 s (2.7 s on the first call) |
| complete fit, K = 3 (64 short runs, 8 long runs to 1e-8, polish of the best, Newton, information, scores; the version 3 procedure) | 10.2 s after 17.7 s of compilation |
| complete fit, K = 4 (same steps) | 44.1 s after 49.0 s of compilation |
| small-EM at K = 4 with the version 4 procedure (long runs to 1e-10, all 8 polished, degeneracy check) | 17 to 40 s per seed after compilation |
| one bootstrap replicate (simulate and warm-started EM, K = 3) | 0.04 s |

Expected for the default experiment:
- fits of 8 candidate models on two samples: about 15 minutes, including one compilation per (K, link) and escalation rounds for K = 4;
- rolling origin: a few minutes, with no new compilation thanks to the day masks of 6.4;
- bootstrap of `M_A` with R = 1,999: a few minutes, including alignment;
- the checks added since version 5 are cheap: answer stability needs parameters only, the factor-only HMM of the regime-source diagnostic takes seconds, the break regressions are weighted least squares, and the K-sensitivity table reuses the fits and their robust standard errors.

The default pipeline must finish in under 30 minutes on a laptop CPU, excluding the download.

---

## 13. Acceptance criteria for v1.0.0

1. `uv run pytest` passes locally and in CI, including T39 and T40; `uv run pytest -m slow` passes locally; `uv run ruff check .` and `uv run ruff format --check .` are clean.
2. `prereg.lock` and the tag `prereg-v7` exist and predate the first real `fetch`, and `regime-beta prereg --check` passes (9.9).
3. `uv run regime-beta fetch` builds the panel with no FAIL in the quality gates and prints the QA report with the effective window. The data vintage is recorded in `prereg.lock` by a commit that predates the first real fit.
4. `uv run regime-beta fit` reports the certificate, `best_hits`, reliability and answer spread of every candidate on both samples. `M_star` and `M_A_train` exist (are eligible), so does `M_A` unless BIC selects one regime, and every ineligible candidate is listed with its reason.
5. `uv run regime-beta bootstrap` excludes at most 5% of replicates, and the diagnostics of 7.7 are reported.

   **Not met at v1.0.0** (recorded 2026-12-09; the owner decided to release with it recorded). The default experiment's bootstrap excluded 415 of 1,999 replicates (20.76%) against `max_excluded_share` = 5%, and every robustness run except the Gaussian ablation exceeded 5% too (14.7% to 71.1%). The cause is the fitted model, not the code: its regimes are eras that the chain leaves rarely and in places never re-enters, so many simulated panels, which start in a regime drawn uniformly (7.4), spend fewer than 30 days in some regime, and their refits are degenerate (6.9). Replaying the default bootstrap's simulations with the same keys, 1,587 of the 1,999 paths visit every regime for at least 30 days, and 1,584 replicates are kept. The exclusions are flagged in `bootstrap.json` and discussed in the README. Decisions take the larger of the bootstrap and robust p-values (7.8), so every rejection also holds on the robust p-value alone. The criterion stands as written.

6. `uv run regime-beta evaluate` writes every artifact of 9.5, each validating against its contract, and the causality tests pass.
7. `uv run regime-beta report` writes the figures and `tables.md`. The README answers RQ1 to RQ3 with every row of 8.11, the K-sensitivity table, the robustness table, the composition-break results and the limitations, using the precision rules of 8.12. It quotes the design analysis of 8.13 next to the RQ1, RQ2 and RQ3 results, so that an "inconclusive" class, a small K or a lost comparison is read against what the design could deliver.
8. The default pipeline finishes in under 30 minutes on a laptop CPU, excluding the download.
9. Two clean runs of `uv run regime-beta all` on the cached data give identical `checksums.sha256` on the same machine, and `uv run regime-beta verify` passes. The release is tagged v1.0.0.

The figures are:

- regime probabilities with episodes shaded;
- a loadings heatmap per regime;
- market loading and CAPM beta by regime with decision intervals and the ±δ band;
- contrasts with the primary family marked and their classes;
- filtered and smoothed beta paths against the rolling loading;
- cumulative out-of-sample score differences;
- PIT histograms for the highlighted sectors;
- BIC, AIC, ICL and out-of-sample score by model;
- the primary contrasts at every K, from the K-sensitivity table;
- the transition matrix with durations;
- `se_rob` and `se_boot` against `se_obs`.

They are PNG at 200 dpi. Colour is fine in plots; documents stay plain black and white.

---

## 14. Known limitations

- Smoothed regime probabilities use future data. They describe the past; anything resembling a trading signal must use filtered or predicted quantities.
- Volatility clusters within regimes in real returns, and Stage 1 does not model it. Under such clustering, standard errors of scale parameters (regime variances, ν) are too small by any method tried (best coverage 0.88), so they are flagged and never used for a decision. The decision quantities kept 94% to 96% coverage in the prototype. Stage 4 models the clustering.
- The parametric bootstrap assumes the model is right; the robust errors do not, but rely on asymptotics. The decision rule takes the more conservative of the two, which costs some power.
- Inference conditions on the analysis model; selection uncertainty is not propagated (post-selection inference). BIC weights show how decisive BIC's choice was, the K-sensitivity table shows how much the answer depends on K, and the design study (PLAN X0) measures selection directly.
- BIC is conservative about K at this size (8.13): in the design's own three-regime model it never chose three regimes and chose one in 3 of 22 panels. RQ2's answer is therefore a lower bound in practice, and RQ1 has no primary answer in the cases where BIC finds no regimes even though they exist. The floor of three regimes for RQ1 and RQ3 is a design choice made on simulated evidence, not a finding; with fewer regimes in the real market it costs precision, and the K-sensitivity table shows by how much.
- With K = 4 and a small crash regime the likelihood has many optima within a few nats of each other. The best one may not be found reproducibly, and nearly equal optima can give contradictory answers; such fits are reported as unreliable or answer-unstable and not selected (6.3). Answer stability checks only the optima the search found. A crash regime that exists only in March 2020 is one episode, not a population; the test period (which includes the 2025 tariff drawdown) is the first real test of whether it generalises.
- Bootstrap replicates are refitted from the estimate, so they stay in its basin and ignore the uncertainty about which optimum is the global one. Answer stability bounds that uncertainty for the analysis model at δ/2; it does not remove it.
- RQ1 has modest power (8.13). Changes in beta of about 0.15 to 0.20 or more can be detected, smaller ones mostly cannot, and equivalence within ±0.10 cannot be shown for the primary family. Small effects will be reported as inconclusive, with exclusion bounds.
- The regimes are inferred from the factors and the sector returns together, so they can be partly beta regimes rather than market states. The regime-source diagnostic measures this but does not change the model.
- Index composition changed during the sample (3.1): the 2023 GICS reclassification for XLK, XLF, XLI, XLY and XLP, the 2024 capping rule mainly for XLK. Stage 1 tests for these shifts and repeats the analysis before the first, but does not model them. A regime model may absorb a permanent shift as a regime. The break test is modest: for a sector in one event it detected a 0.10 shift in a market loading 31% to 34% of the time and a 0.15 shift 65% to 66% of the time in simulation, and for a sector in both events, which needs both shifts in one regression, a 0.15 shift 54% to 72% of the time. A moderate composition effect can pass unnoticed. On the real panel the loadings also drift within regimes, and the break regressions rejected at most ordinary dates (A2). They describe how unusual each event's shift is, but cannot establish that a composition change moved a sector's loadings; the analysis before the first event (`robust_pre_2023`) remains the guard for RQ1.
- Regime names are labels from an ordering (6.10).
- BIC is a rough guide to the number of HMM states, which is why AIC, ICL, out-of-sample scores, the K-sensitivity table and the robustness runs sit next to it.
- The data vintage is fixed by the first download. Another vintage of the French factors (they are rebuilt at every update) or of Yahoo's adjusted prices would give slightly different numbers; reproducing the study elsewhere means rebuilding from the recorded files or accepting that difference (3.5).
- Beating the rolling regression mostly measures the estimation noise of 126-day windows: in simulation even the model without regimes beat it by 0.45 nats per test day. The comparison with the model without regimes is the one that speaks to regimes.
- The forecast comparison uses expanding estimation windows for the HMM, outside the fixed-window theory of Giacomini and White (2006). With rare, large score differences no test is well sized at about 400 days (6.5% at a nominal 5% in the prototype), hence the influence and episode-excluded checks.
- The calibration checks have limited power at about 400 days: against a clearly wrong forecaster the coverage test rejected 14% to 19% of the time.
- Boundary parameters (unvisited transitions, ν at a bound) have no asymptotic standard errors; their uncertainty comes from the bootstrap only.
- Fetching prices needs an Interactive Brokers account with market data permission for the eleven ETFs and a running, logged-in IB Gateway, so anyone rebuilding the data from scratch needs such an account; reruns from the recorded raw files do not. IBKR's dividend adjustment may differ slightly from other vendors' (amendment A1).
- ETF returns are Interactive Brokers' adjusted last-trade closes and factors are built from CRSP data; small timing and close-price differences remain, and expense ratios are inside the ETF returns. The alignment gate catches only gross errors.
- The design analysis uses the prototype's realistic parameters, not the real data. The real standard errors are known only after the fit.
- The three-factor robustness run uses the SMB and HML of the five-factor file, which differ slightly from the three-factor file's.

---

## 15. Amendments

Each amendment is a heading `### A<n>. <date>: <sections>: <one-line change>`, followed by the reason, whether any result had been seen, and who agreed. After adding one, run `regime-beta prereg --update`.

### A1. 2026-10-30: 3.1, 3.3, 3.5: ETF prices from Interactive Brokers instead of Yahoo Finance

**Change.** ETF prices come from Interactive Brokers' TWS API, through IB Gateway and the `ib_async` client, instead of Yahoo Finance through `yfinance`. Each ticker's contract `Stock(ticker, "SMART", "USD", primaryExchange="ARCA")` is resolved to its IBKR contract id, and its daily bars are requested with `whatToShow = "ADJUSTED_LAST"` (last-trade prices adjusted for splits and dividends), `barSizeSetting = "1 day"`, `useRTH = True` and no end date, which IBKR requires for adjusted data, reaching back at least 14 calendar days before `data.start`. `panel_meta.json` records the contract ids and the `ib_async` and IB Gateway server versions in place of the yfinance version (3.3). Returns, the window, the split, the quality gates, the data vintage and every analysis rule are unchanged. Section 14, PLAN D3, CLAUDE.md, START.md and the README follow, and `ib_async` replaces `yfinance` as a dependency.

**Reason.** The owner asked to take prices from the broker the project already uses, through its documented API, instead of an unofficial scraper. `yfinance` reads Yahoo's web pages without an agreement and fails now and then (CLAUDE.md); on 2026-10-29 Yahoo answered this machine's plain requests with HTTP 429. `ADJUSTED_LAST` gives the quantity 3.2 needs, closes adjusted for splits and dividends. The costs: a fetch needs an IBKR account with market data permission for the ETFs and a logged-in IB Gateway, and IBKR's dividend adjustment may differ slightly from Yahoo's.

**Results seen.** None. No price or factor data for the window had been downloaded, no panel built and no model fitted. Before this amendment the only IBKR data requested, on 2026-10-30 to test the connection (IB Gateway 10.50, API server version 178), were the eleven contract ids, the earliest available date for three ETFs (1998-12-22 for XLB and XLE, 2018-06-19 for XLC) and five daily XLB bars dated 2026-10-23 to 2026-10-29, after the window; only their dates were printed. A request with an end date was refused with error 321, "End date not supported with adjusted last".

**Agreed by** the owner, 2026-10-30.

### A2. 2026-11-18: 8.9, 9.5, 11, 14: composition breaks reported descriptively against placebo dates; unidentified shifts and small pooled blocks handled

**Change.**

1. *Placebo context (8.9).* The composition-break regressions, statistics and p-values stay as specified and still carry no decision. For each ticker, the same HC3 Wald F is also computed at placebo days: every trading day with at least 250 trading days before it and 250 from it on, more than 126 trading days from every composition event inside the sample, whose shift is identified (point 2). At each placebo day the ticker's regression gains one more block of F + 1 shifts from that day, common to all regimes, with the regression's weights kept. Reported per ticker: the number of placebo days and the share of them at which the test rejects at 5% (`placebo_reject_share`); per event, the share of placebo statistics below the event's (`placebo_percentile`). The README reads each event's p-value against its ticker's placebo rejection share and describes the percentile, which is never treated as a p-value. No claim that an event changed a sector's loadings rests on these regressions.
2. *Identification (8.9).* A shift from a date (an event or a placebo day) is identified when some regime block has at least 30 days on each side of the date between the neighbouring shift dates of the same regression, or the ends of the sample. An event whose shift is not identified is listed as not identified, with no statistic, and its shifts stay out of the regression; the check repeats until every remaining event is identified.
3. *Pooled block (8.9).* Regimes with fewer than 30 days share one pooled block, as before; if that block has fewer than 30 days, its days join the largest block.
4. *Outputs (9.5).* `composition_breaks.csv` gains the columns `identified`, `n_placebo`, `placebo_reject_share` and `placebo_percentile`. No existing column changes.
5. *T48 (11).* Simulated panels continue the regime chain across the event: the first regime after the event is drawn from the transition matrix in force after it, given the last regime before it. `simulate` gains an optional `first_state`; without it S_1 stays uniform and every existing draw is unchanged. T48 adds that a pooled block of fewer than 30 days and an unidentified event are handled as 8.9 says, and that the placebo statistics equal direct weighted HC3 regressions with the extra block to 1e-10. Its size and power criteria are unchanged; its rates count the panels in which the event is identified.
6. *Limitations (14).* The composition bullet gains: "On the real panel the loadings also drift within regimes, and the break regressions rejected at most ordinary dates (A2). They describe how unusual each event's shift is, but cannot establish that a composition change moved a sector's loadings; the analysis before the first event (`robust_pre_2023`) remains the guard for RQ1."

**Reason.** On the real panel the 8.9 test rejected 268 of 297 placebo tests at 5% (90.2%; 27 dates spaced 42 trading days apart, more than 120 days from both events, one placebo event per regression, all eleven sectors), so its p-values say nothing about the composition events. In a design study on the realistic K = 3 model (Appendix C; 300 panels per scenario), a placebo-calibrated p-value was liberal without drift (7% to 13% at 5%) and no better under drift, and drift-adjusted versions held their level only by losing most of their power (0.11 to 0.51 against a 0.15 shift, against 0.50 to 0.85 for the HC3 test). T48 stopped with a singular matrix on the realistic design: in its simulation the regime was redrawn at the event, which put a regime switch exactly at the event in 55% of panels, and some panels left no regime block on both sides of an event; a pooled block of six days was fitted exactly. With points 2, 3 and 5 every simulated panel ran.

**Results seen.** Before this amendment, on the real panel and under SPEC as locked: every output of `fit`, `bootstrap`, `evaluate`, `report`, `extend` and `health` of 2026-11-17, including `composition_breaks.csv` (HC3 p-values below 0.001 in 14 of 16 event-ticker rows, 0.0012 and 0.66 in the other two), and the exploratory placebo run above. Not computed on the real panel: the placebo columns of point 1 and the identification rule of point 2. The design study used simulated panels only.

**Agreed by** the owner, 2026-11-18.

---

## Appendix A. Review of version 6

| # | Finding in version 6 | Severity | Change in version 7 |
|---|---|---|---|
| 1 | BIC's choice of K had never been simulated at the real size. In the design's own three-regime model it chose two regimes in 19 of 22 panels and one in 3, never three, so the design analysis of RQ1 and RQ3 described a model the pipeline would not have used | high | analysis model with at least three regimes for RQ1 and RQ3, BIC kept for RQ2, no RQ1 claim when BIC finds no regimes (8.1, T38, T49); design analysis of BIC and of the two-regime alternative (8.13); limitation (14) |
| 2 | The RQ1 answer depends on K, and nothing showed by how much | medium | K-sensitivity table (8.8, 9.5, T50) |
| 3 | Five ETFs are listed in both composition events, but each event was tested on its own: a shift at one event was blamed on the other 48% to 58% of the time; HC0 errors were also slightly liberal | medium | one regression per ticker with the shifts of every event that lists it; HC3 errors (8.9, T48) |
| 4 | The data vintage was not part of the pre-registration, although the French library rebuilds its factors at every update and a refetch after the results could change them | medium | raw-file digests recorded in the lock before any fit; `fetch` pinned and `fit` refusing other data (3.5, 9.8, 9.9, T40) |
| 5 | Every experiment wrote the same panel file, so robustness runs overwrote the default panel | medium | one processed directory per experiment (3.3, T11, T26) |
| 6 | The fixed end date had a fallback that let a lagging source shorten the sample | low | window-end gate (3.1, 3.4, T25) |
| 7 | No rule for uncertified or degenerate rolling-origin fits, which 6.8 seemed to forbid | low | rule (6.8, 8.4, T28) |
| 8 | Episodes were a list without a rule, and the 2026 correction had not been considered | low | 15% rule, same four episodes (8.9) |
| 9 | T31 had no PLAN task; config comments still described version 5's break test | low | fixed |

## Appendix B. Earlier reviews (condensed)

Version 6 fixed these weaknesses of version 5:

- a composition-break test that rejected 14% to 18% of the time without any change once the data had realistic regimes;
- a rolling benchmark that estimated 66 residual correlations from 126 days;
- no a priori power for RQ3, and no account of what beating the rolling regression means;
- robust standard errors checked only in a small design;
- regimes sorted by the scale entry instead of the variance;
- no rule for RQ3 when K = 1 wins on train, and an exploratory K = 2 fit that need not be eligible;
- error control across families left implicit.

Version 5 fixed these weaknesses of version 4:

- the claim that each ETF kept one composition, despite the 2023 GICS reclassification and the 2024 capping rule;
- equivalence tests presented as making null results informative, when their power is close to zero;
- K = 4 answers that depended on which of several nearly equal optima the search found;
- RQ1 wording that did not match its tests;
- the unverified claim that the factor block makes regimes market states;
- an RQ3 primary comparison that a longer estimation window alone could win;
- a lock that left the questions, the data rules and the robustness runs open;
- masking by multiplication, and no test that a train fit ignores the test period.

Version 4 fixed these weaknesses of version 3:

- at K = 4, EM stopped at 1e-8 was 197 nats short, only the best run was polished, and degenerate optima were ranked;
- the best K = 4 optimum depended on the seed, and the `best_hits` rule had no consequence;
- robust errors were validated only for a distributional misspecification, not for volatility clustering;
- non-rejections could not be interpreted, and the bootstrap duality was off by one order statistic;
- RQ3 had no calibration check, and the Berkowitz test turned out to lack power;
- an open end date and a fraction-based split let the fetch date change the analysis;
- the pre-registration depended on discipline alone, and there was no end-to-end test or artifact contract;
- selection strength, byte-identical reruns, complete-fit times and numerical drift were not checked;
- every sample length compiled the model again.

Version 3 fixed these weaknesses of version 2:

- uncertified optima: L-BFGS stopped at a gradient of 8.2e-4;
- singular information from unvisited transitions, and infinite ν coordinates at bounds;
- standard errors that assumed correct specification;
- an untested latent-scale assumption;
- an over-rejecting forecast test, and too few bootstrap replicates;
- a contrast named inconsistently;
- the 2025 episode starting after the peak.

Version 2 fixed these weaknesses of version 1:

- no certified optimum and only conditional standard errors, with bootstrap label matching unspecified;
- out-of-sample scores not comparable across models;
- no pre-specified tests, and K chosen with test data;
- π estimated from one day, and 20 random restarts;
- no data-alignment check;
- a NumPy core without derivatives or stable interfaces.

## Appendix C. Prototype evidence

Seven throwaway prototypes were run on simulated data before the specifications were written: NumPy for version 1, JAX for versions 2 to 7. Designs use realistic parameters for the real problem size (T = 2,000, N = 11, F = 5) unless stated.

| Check | Result |
|---|---|
| Forward–backward against brute force | agreement to 2e-13 over 50 random cases |
| Joint score, conditional score, path entropy against brute force | agreement to 1e-10 |
| Shared scale against the joint 5-dimensional t | 6.2e-15 |
| EM monotonicity: ridge, shrinkage prior m = 20, both scale links | no decrease in any of 28 runs |
| Scale-link selection by BIC (K = 2, T = 3,000) | correct link both ways; margins 210 and 214 |
| EM, polish and Newton, small problem | max\|grad\| 0.32 at the 1e-8 EM stop; 5.9e-5 after L-BFGS; 8.3e-12 after one Newton step |
| Polish and Newton, K = 3 | 8.2e-4 after L-BFGS; 4.2e-12 after two Newton steps |
| Unvisited transition | driven to 2.9e-30 in 76 EM iterations; information condition number 3.9e16; 6.4e2 after the count rule |
| ν at the upper bound | infinite logit; the flat-direction rule fixed it; condition number 9.2e3 |
| Complete fit, K = 3 | 10.2 s after 17.7 s of compilation; best_hits 8 of 8; final max\|grad\| 3.2e-12 |
| Complete fit, K = 4 (87-day crash regime) | 44.1 s after 49.0 s of compilation; final max\|grad\| 5.6e-9 |
| K = 4 small-EM (62-day crash regime), EM stopping | two of eight long runs stopped at 1e-8 were 197 and 15.6 nats short of their optimum; the first ended at a spurious optimum with a 14-day regime |
| K = 4 small-EM, degeneracy | three of four seeds produced a spurious optimum with a 12- to 16-day regime, 128 to 202 nats above the best sensible fit of the same seed |
| K = 4 small-EM, reproducibility | best non-degenerate optimum −35933.2, −35936.6, −35932.0, −35924.0 over four seeds (each reached once); split candidates gave −35927.9 in three of three seeds, reached once per seed; a fit started at the true parameters reached −35938.1 |
| K = 4 small-EM with the version 3 procedure (EM to 1e-8, no degeneracy check before ranking) | the best optimum was spurious in two of four seeds; doubling the budgets to 128 short and 16 long runs still reached each seed's best only once, and it was spurious in two of three seeds |
| Small-EM at K = 3 on the same data | best_hits 5 of 7 |
| Robust errors, correct specification and shared-scale misspecification (200 datasets each) | table in 7.2 |
| Robust errors, within-regime GARCH (three seeds × 200 datasets) | table in 7.2; regime variances also with Newey–West lag 59 (0.85) and 31 cosine terms (0.88) |
| Per-day score sums against the gradient | 6.4e-12 relative |
| Label alignment, 200 permuted replicates, two similar regimes | posterior overlap 200; parameter costs 200; variance ordering 109; warm refits whose labels drifted 0 |
| Equivalence test at the boundary (20,000 samples) | rejection 0.0488 bootstrap, 0.0487 robust, 0.0467 both (Monte Carlo SE 0.0015) |
| Standard error of the 126-day rolling market loading | median 0.063 (neutral), 0.080 (calm), 0.049 (stressed); formula against Monte Carlo 0.974 |
| Calibration checks (500 samples of 400 days, three sectors) | size: Berkowitz 0.044 to 0.060, coverage 0.042 to 0.054, Ljung–Box 0.038 to 0.048; power against a static Gaussian forecaster: Berkowitz 0.018 to 0.038, coverage 0.136 to 0.188, Ljung–Box 0.526 to 0.632 |
| Forecast-test size and power (n = 400) | table in 8.5 |
| Determinism across two processes | identical SHA-256 of parameters, Hessian and per-day scores |
| Implied static CAPM betas against 400,000 simulated days | within 0.0012 |
| ν recovery (five-dimensional t, ν = 5, 20,000 draws) | 4.97 |
| Recovery on simulated K = 2 data (T = 3,000) | state accuracy 0.982; largest loading error 0.07 |
| K = 4 answers at every optimum found (two random seeds, split candidates, a start at the truth; 62-day crash regime) | 17 distinct non-degenerate optima, 6 within 15 nats of the best with crash regimes of 64 to 154 days; their Δ_CAPM differed from the best's by up to 0.427 (4.9 standard errors); XLU's contrast ranged from −0.159 to +0.246; the two optima within 5 nats differed by 0.167 and 0.254; true contrasts of XLP, XLU, XLV 0.059, 0.030, 0.069 |
| Information at the best K = 4 optimum | smallest eigenvalue 7.7e-11, condition number about 4e14 |
| RQ1 standard errors at the truth (K = 3 realistic design, T = 1,990, two sets of four panels) | Δ_CAPM of XLP, XLU, XLV 0.050, 0.064, 0.059 and 0.051, 0.061, 0.051; median over the 11 sectors 0.058 and 0.051 (range 0.039 to 0.086); market-loading contrast median 0.046; top-regime β_CAPM of the defensive sectors 0.043 to 0.054; log dispersion ratio 0.073 (true value 0.200); true Δ_CAPM of XLP, XLU, XLV −0.060, −0.109, −0.035 |
| RQ1 power | table in 8.13 |
| Regime source (K = 3, T = 1,990) | regimes driving factors and betas: full model against the truth 0.964, factor-only HMM against the full model 0.960; regimes driving only betas and residuals: 0.958 and 0.563 |
| Composition-break test (2,000 panels per shift; XLU-like sector; break after day 1,120 of 1,990; t6 errors) | rejection at 5%: 0.066 without a shift, 0.123 at 0.05, 0.406 at 0.10, 0.752 at 0.15 |
| Masked prefixes (450 of 600 days, K = 2) | γ and ξ equal to the truncated arrays' to 4.4e-15, log L to 3.5e-16 relative; after 200 EM iterations η equal to 2.5e-14; with the test days replaced by noise and +inf, bitwise identical η; masking by multiplication: NaN on all 150 masked days |
| Composition-break test under the realistic regime model (1,000 panels per scenario; XLU; event after day 1,120 of 1,990; regime path from the full model at the true parameters) | rejection at 5% without a composition change, with an unchanged regime mix and with the stressed regime five times rarer after the event: version 5 test 0.147 and 0.153; one regime with HC0 errors 0.092 and 0.117; regime-specific with EWC 0.158 and 0.111; regime-specific with HC0 0.080 and 0.069; regime-specific, weighted, HC0 (version 6) 0.057 and 0.065. Power of the version 6 test with the rarer stressed regime: 0.311 at a shift of 0.10, 0.663 at 0.15 |
| The same on the factor-only HMM path (300 panels per scenario) | version 5 test 0.143 and 0.183; one regime with HC0 0.083 and 0.093; regime-specific with EWC 0.147 and 0.130; regime-specific with HC0 0.090 and 0.053; version 6 test 0.050 and 0.037. Power of the version 6 test: 0.340 at a shift of 0.10, 0.650 at 0.15 |
| RQ3 design (realistic K = 3, 200 panels, frozen train fits, 415 test days) | mean score difference per test day: regime model minus the version 5 rolling benchmark 0.877, minus the model without regimes 0.144 (sd over panels 0.080); rejected after Holm in 100% and 72.5% of panels |
| Rolling benchmark variants (60 panels) | regime model minus the unshrunk benchmark 0.912, the shrunk one 0.619, rolling betas with the K = 1 covariance 0.500 nats per day; model without regimes minus the same three 0.741, 0.448, 0.328; mean shrinkage intensity 0.75 |
| Robust standard errors at the real size (realistic K = 3, T = 1,990, 100 panels, correct specification) | median ratio of se_obs and se_rob to the Monte Carlo sd: Δ_CAPM 0.959 and 0.989, top-regime β_CAPM 0.884 and 0.932, log D 0.947 and 0.971; 95% coverage with se_obs and se_rob: 0.958 and 0.967, 0.945 and 0.932, 0.940 and 0.970; Monte Carlo sd medians 0.049, 0.039 and 0.073 |
| BIC's choice of K (realistic K = 3, T = 1,990; independent scales; small-EM with volatility, split and 16 short candidates, 4 long runs polished, degenerate fits dropped) | correct specification, 22 panels: K = 1 in 3, K = 2 in 19, K = 3 or 4 in none; log-likelihood gain of the third regime 167 to 415 nats (median 380), of the fourth 143 to 200; three-regime fit against the truth 0.935 to 0.987 (median 0.971); AIC among K ≥ 2: three regimes in 8, four in 14. With volatility clustering inside regimes (common log-volatility AR(1), persistence 0.98, sd 0.2), 18 panels: K = 1 in 1, K = 2 in 17; gains 221 to 418 and 153 to 209 nats; agreement 0.494 to 0.884 (median 0.741); AIC four regimes in 14 |
| Contrasts at three and four regimes (the same panels) | mean error of Δ_CAPM for XLP, XLU, XLV: K = 3 0.011, −0.001, −0.022 (sd 0.058 to 0.065); K = 4 0.000, 0.013, −0.020 (sd 0.070 to 0.088). With clustering: K = 3 0.027, 0.000, 0.004; K = 4 0.032, −0.017, −0.001 |
| Two-regime fits of the three-regime model (24 panels) | mean Δ_CAPM of XLP, XLU, XLV −0.033, −0.085, −0.036 against the true −0.060, −0.109, −0.035; median ratio over the 11 sectors 0.80; Monte Carlo sd 0.039, 0.045, 0.049; mean se_obs 0.037, 0.045, 0.038. Frozen two-regime train fits minus the model without regimes: 0.102 nats per test day (sd over panels 0.076), rejected at 5% in 58% of panels |
| Forced two-regime fits of data without regimes (static model with the neutral regime's parameters, 20 panels, 19 certified) | Monte Carlo sd of Δ_CAPM 0.108 at the median sector; rejection of Δ = 0 at 5% per contrast with se_obs 0.244, with se_rob 0.072 (defensive sectors 0.088) |
| Composition breaks with two events (1,000 panels per scenario; XLK; events after days 1,120 and 1,500 of 1,990; regime path of the full model at the true parameters; HC0) | rejection at 5% of the one-event tests and of the joint regression, first and second event: no shift 0.068, 0.089 and 0.067, 0.072; 0.15 at the first only 0.947, 0.582 and 0.734, 0.062; 0.15 at the second only 0.482, 0.866 and 0.069, 0.597; 0.10 at the first only 0.619, 0.303 and 0.417, 0.062; 0.10 at the second only 0.208, 0.516 and 0.063, 0.326; 0.15 at both 1.000, 0.999 and 0.763, 0.626 |
| HC0 against HC3 in the joint regression (1,000 new panels per scenario) | first and second event with HC0 and with HC3: no shift 0.059, 0.067 and 0.053, 0.051; 0.15 at the first only 0.760, 0.053 and 0.719, 0.036; 0.15 at the second only 0.061, 0.592 and 0.045, 0.537; 0.10 at the first only 0.403, 0.060 and 0.362, 0.036 |
| Composition breaks under drift (A2; 300 panels per scenario from the realistic K = 3 model, the real `k3_shared` fit; XLU in the first event, XLK in both; events after days 1,120 and 1,500 of 1,989; regime path of the full model at the true parameters, the chain continuing across the event; drift a random walk in both sectors' market loadings whose standard deviation reaches 0.10 or 0.20 by the last day) | rejection at 5% for XLU first, XLK first and XLK second, with the HC3 test / a placebo p-value (the event's rank among the placebo statistics) / a cubic trend in every coefficient: no change 0.063, 0.033, 0.031 / 0.123, 0.100, 0.072 / 0.050, 0.030, 0.038; stressed regime five times rarer 0.054, 0.061, 0.076 / 0.110, 0.115, 0.134 / 0.033, 0.061, 0.065; drift 0.10 0.123, 0.158, 0.120 / 0.197, 0.161, 0.134 / 0.080, 0.064, 0.062; drift 0.20 0.234, 0.360, 0.268 / 0.241, 0.253, 0.148 / 0.037, 0.101, 0.093; 0.15 at the first event 0.495, 0.852, 0.067 / 0.569, 0.839, 0.120 / 0.110, 0.342, 0.056. Splines with knots every 126 or 250 days and a linear trend held their level about as well as the cubic trend and detected the shift 0.11 to 0.15 (XLU) and 0.19 to 0.51 (XLK) of the time. Events identified in 95% to 100% of panels; no numerical failure in 5,400 runs |

---

## References

- Akey, P., Robertson, A. and Simutin, M. (2023). Noisy factors? The retroactive impact of methodological changes on the Fama–French factors. ECGI Finance Working Paper 920/2023.
- Amisano, G. and Giacomini, R. (2007). Comparing density forecasts via weighted likelihood ratio tests. *Journal of Business & Economic Statistics* 25(2), 177–190.
- Baum, L. E., Petrie, T., Soules, G. and Weiss, N. (1970). A maximization technique occurring in the statistical analysis of probabilistic functions of Markov chains. *Annals of Mathematical Statistics* 41(1), 164–171.
- Benjamini, Y. and Hochberg, Y. (1995). Controlling the false discovery rate: a practical and powerful approach to multiple testing. *Journal of the Royal Statistical Society B* 57(1), 289–300.
- Berkowitz, J. (2001). Testing density forecasts, with applications to risk management. *Journal of Business & Economic Statistics* 19(4), 465–474.
- Biernacki, C., Celeux, G. and Govaert, G. (2000). Assessing a mixture model for clustering with the integrated completed likelihood. *IEEE Transactions on Pattern Analysis and Machine Intelligence* 22(7), 719–725.
- Biernacki, C., Celeux, G. and Govaert, G. (2003). Choosing starting values for the EM algorithm for getting the highest likelihood in multivariate Gaussian mixture models. *Computational Statistics & Data Analysis* 41(3–4), 561–575.
- Byrd, R. H., Lu, P., Nocedal, J. and Zhu, C. (1995). A limited memory algorithm for bound constrained optimization. *SIAM Journal on Scientific Computing* 16(5), 1190–1208.
- Coroneo, L. and Iacone, F. (2020). Comparing predictive accuracy in small samples using fixed-smoothing asymptotics. *Journal of Applied Econometrics* 35, 391–405.
- Davidson, R. and MacKinnon, J. G. (2000). Bootstrap tests: how many bootstraps? *Econometric Reviews* 19(1), 55–68.
- Diebold, F. X. and Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics* 13(3), 253–263.
- Douc, R. and Moulines, E. (2012). Asymptotic properties of the maximum likelihood estimation in misspecified hidden Markov models. *Annals of Statistics* 40(5), 2697–2732.
- Fama, E. F. and French, K. R. (2015). A five-factor asset pricing model. *Journal of Financial Economics* 116(1), 1–22.
- French, K. R. Changes in CRSP data. Kenneth R. French Data Library (the switch to CRSP's CIZ files with CRSP's January 2025 release).
- Giacomini, R. and White, H. (2006). Tests of conditional predictive ability. *Econometrica* 74(6), 1545–1578.
- Hamilton, J. D. (1989). A new approach to the economic analysis of nonstationary time series and the business cycle. *Econometrica* 57(2), 357–384.
- Herskovic, B., Kelly, B., Lustig, H. and Van Nieuwerburgh, S. (2016). The common factor in idiosyncratic volatility: quantitative asset pricing implications. *Journal of Financial Economics* 119(2), 249–283.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics* 6(2), 65–70.
- Kass, R. E. and Raftery, A. E. (1995). Bayes factors. *Journal of the American Statistical Association* 90(430), 773–795.
- Kim, C.-J. (1994). Dynamic linear models with Markov-switching. *Journal of Econometrics* 60(1–2), 1–22.
- Kupiec, P. H. (1995). Techniques for verifying the accuracy of risk measurement models. *Journal of Derivatives* 3(2), 73–84.
- Lakens, D., Scheel, A. M. and Isager, P. M. (2018). Equivalence testing for psychological research: a tutorial. *Advances in Methods and Practices in Psychological Science* 1(2), 259–269.
- Lazarus, E., Lewis, D. J., Stock, J. H. and Watson, M. W. (2018). HAR inference: recommendations for practice. *Journal of Business & Economic Statistics* 36(4), 541–559.
- Ledoit, O. and Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices. *Journal of Multivariate Analysis* 88(2), 365–411.
- Liu, C. and Rubin, D. B. (1995). ML estimation of the t distribution using EM and its extensions, ECM and ECME. *Statistica Sinica* 5(1), 19–39.
- Long, J. S. and Ervin, L. H. (2000). Using heteroscedasticity consistent standard errors in the linear regression model. *The American Statistician* 54(3), 217–224.
- MacKinnon, J. G. and White, H. (1985). Some heteroskedasticity-consistent covariance matrix estimators with improved finite sample properties. *Journal of Econometrics* 29(3), 305–325.
- Ljung, G. M. and Box, G. E. P. (1978). On a measure of lack of fit in time series models. *Biometrika* 65(2), 297–303.
- McLachlan, G. J. (1987). On bootstrapping the likelihood ratio test statistic for the number of components in a normal mixture. *Applied Statistics* 36(3), 318–324.
- Newey, W. K. and West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica* 55(3), 703–708.
- Peel, D. and McLachlan, G. J. (2000). Robust mixture modelling using the t distribution. *Statistics and Computing* 10(4), 339–348.
- Pinheiro, J. C. and Bates, D. M. (1996). Unconstrained parametrizations for variance-covariance matrices. *Statistics and Computing* 6(3), 289–296.
- Politis, D. N. and Romano, J. P. (1994). The stationary bootstrap. *Journal of the American Statistical Association* 89(428), 1303–1313.
- Pouzo, D., Psaradakis, Z. and Sola, M. (2022). Maximum likelihood estimation in Markov regime-switching models with covariate-dependent transition probabilities. *Econometrica* 90(4), 1681–1710.
- Rabiner, L. R. (1989). A tutorial on hidden Markov models and selected applications in speech recognition. *Proceedings of the IEEE* 77(2), 257–286.
- S&P Dow Jones Indices (2024). Explaining changes to Select Sector indices. *Indexology* blog, 10 September 2024.
- S&P Dow Jones Indices (2026). S&P Dow Jones Indices consultation on treatment of megacap companies: results. Press release, 4 June 2026.
- S&P Dow Jones Indices and MSCI (2022). S&P Dow Jones Indices and MSCI announce revisions to the Global Industry Classification Standard (GICS) structure in 2023. Press release, 31 March 2022.
- S&P Dow Jones Indices and MSCI (2026). S&P Dow Jones Indices and MSCI announce consultation on potential changes to the Global Industry Classification Standard (GICS). Press release, 17 July 2026.
- Schäfer, J. and Strimmer, K. (2005). A shrinkage approach to large-scale covariance matrix estimation and implications for functional genomics. *Statistical Applications in Genetics and Molecular Biology* 4(1), article 32.
- Schuirmann, D. J. (1987). A comparison of the two one-sided tests procedure and the power approach for assessing the equivalence of average bioavailability. *Journal of Pharmacokinetics and Biopharmaceutics* 15(6), 657–680.
- Stephens, M. (2000). Dealing with label switching in mixture models. *Journal of the Royal Statistical Society B* 62(4), 795–809.
- White, H. (1980). A heteroskedasticity-consistent covariance matrix estimator and a direct test for heteroskedasticity. *Econometrica* 48(4), 817–838.
- White, H. (1982). Maximum likelihood estimation of misspecified models. *Econometrica* 50(1), 1–25.
- Kenneth R. French Data Library, Fama/French 5 Factors (2x3) [Daily].
