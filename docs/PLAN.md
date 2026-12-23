# Stage 1 implementation plan, version 7

Read `docs/SPEC.md` first; section numbers below refer to it. Work top to bottom. Each task names its files and tests and ends with a "Done when" line. For numerical code, write the tests first. Tick a box in the same commit that finishes the task.

Budget: about 30 minutes of setup plus seven working days. The prototype code behind the spec (Appendix C) is not in the repository; the spec's formulas and the tests are the reference.

The stub signatures in `src/regime_beta/` are the intended API. They may change if a better shape appears, as long as the tests keep their intent; say so in the commit message.

## Checkpoints

Stop at each of these and wait for Tuna's explicit go (`docs/START.md` says what he checks):

1. Before `prereg --init` and the `prereg-v7` tag (S0.4), with CI green on GitHub.
2. Before the first real download (D6).
3. After the first download and before `prereg --record-data` (D7), with the QA report.
4. After the first real fit (I6), with the smoke expectations of Day 5, the selection table, BIC's choice and the analysis model.
5. Before tagging v1.0.0 (R4), with the README results.

Stop as well whenever a locked decision looks wrong (amendments go in SPEC section 15), and at the end of each day give a short report: tasks done, tests passing, anything that worried you, what comes next.

Status on 2026-11-04: IB Gateway has not reached IBKR's servers since 2026-10-30, so D6's real fetch, D7 and checkpoint 3 wait for it. On the owner's instruction the offline tasks of Days 2 to 7 go ahead in order meanwhile, tested on simulated data; every step that needs the real panel (the real fetch, the first real fit, the real evaluation, the robustness runs, the README results and the release) waits for the data.

Decision on 2026-11-04: the prototype's realistic parameter sets behind the slow parts of T45 (the K = 4 design of Appendix C) and T48 (the realistic K = 3 model) are not in the repository, so the owner decided that the realistic designs come from the real fit: the K = 3 and K = 4 full-sample fits with the scale link of `M_A`. After the first real `fit`, run `uv run python tests/fixtures/make_realistic.py` and commit `tests/fixtures/realistic.json`; until then those tests skip with that instruction. I4 and V5 are ticked once they pass. SPEC is unchanged.

---

## Day 0. Setup and pre-registration (30 minutes)

- [x] **S0.1** Unzip, `git init`, commit the scaffold as it is.
- [x] **S0.2** `uv sync` (installs the CPU build of JAX; on Windows this is a normal wheel), then `uv run pytest` and `uv run ruff check .`.
- [x] **S0.3** Create the GitHub repository, push, and check that CI passes.
- [x] **S0.4** Pre-register (SPEC 9.9):
  1. `uv run regime-beta prereg --init`;
  2. commit `prereg.lock`;
  3. tag the commit `prereg-v7`;
  4. push the commit and the tag.

  From now on a change to SPEC sections 1 to 8, to a value in any experiment config, or to the set of experiments needs an amendment in SPEC section 15 and `regime-beta prereg --update`; the test suite enforces this (T40). The data vintage is recorded on Day 1 (D7), after the first fetch.

Done when: CI is green on `main`, the tag is on GitHub, and the scaffold tests pass (T26, T27, T29, T40 and the schema tests).

---

## Day 1. Data layer and quality gates

Files: `data/french.py`, `data/sources.py`, `data/panel.py`, `data/qa.py`, `tests/test_data.py`, `tests/fixtures/`.

- [x] **D1** `french.parse_french_csv` and `french.crsp_vintage`. Download the real zip once, copy its first eight and last three lines into `tests/fixtures/ff5_daily_sample.csv`, replace every number with a made-up value, and add a first line saying the values are synthetic. Test T10.
- [x] **D2** `sources.download_french_factors` and `french.read_french_zip`: `requests`, 60-second timeout, three attempts with backoff, cache and sidecar (SPEC 3.5). If the URL returns 404, copy the current link from the data library page into `configs/default.toml` (a URL is not a decision value, but the lock still needs an amendment entry; keep it to one line).
- [x] **D3** `sources.download_etf_prices` through IB Gateway with `ib_async` (SPEC 3.1, amendment A1): qualify `Stock(ticker, "SMART", "USD", primaryExchange="ARCA")` for each ticker, then `reqHistoricalData(contract, endDateTime="", durationStr=<whole years back to start - 14 days>, barSizeSetting="1 day", whatToShow="ADJUSTED_LAST", useRTH=True, formatDate=1)`, one request per ticker within IBKR's pacing limits. Close panel, timezone-naive dates, three attempts, cache and sidecar with the contract ids and the client and server versions. Fail if a ticker comes back empty or starts after start - 14 days. Connection settings come from `REGIME_BETA_IB_HOST`, `REGIME_BETA_IB_PORT` and `REGIME_BETA_IB_CLIENT_ID`; tests use a fake client and never connect.
- [x] **D4** `panel.build_panel` with the fixed end date and date-based split, `panel.data_id`, `panel.to_arrays`, `panel.load_panel` (SPEC 3.2, 3.3). The panel and `panel_meta.json` go to `cfg.processed_dir` (`data/processed/<experiment>/`), and the meta holds `raw_sha256` by role. Test T11, including every point of the contract.
- [x] **D5** `qa.run_checks` including the split gate and the window-end gate (SPEC 3.4). Test T25 with a fixture whose factors are shifted by one day and one whose factor file ends a month early.
- [x] **D6** `experiment.run.fetch` behind `regime-beta fetch`: write the panel and `panel_meta.json`, print the QA report in ASCII, including the effective last date. When the CLI passes the recorded vintage (`pinned`), reuse exactly the cached raw files with those digests and fail if one is missing (SPEC 3.5).
- [x] **D7** Record the data vintage (SPEC 3.5, 9.9), once, after the first real fetch and before any fit:
  1. `uv run regime-beta prereg --record-data`;
  2. commit `prereg.lock` and push.

  `prereg.record_data`, `prereg.check_data` and the refusal in `cli` are already implemented and tested (T40); `fit` refuses to run until this is done.

Done when: T10, T11 and T25 pass; a real `uv run regime-beta fetch` passes every FAIL gate; the report looks sane (lag-0 alignment correlation above 0.9, mean RF below 0.03 %/day, daily standard deviations between 0.7 and 3 %, last date 2026-08-31); the data vintage is committed.

---

## Day 2. Core numerics

Files: `core/linalg.py`, `core/student_t.py`, `core/hmm.py`, `core/stats.py`, `tests/test_core.py`.

- [x] **C1** `linalg`: Cholesky with a clear error, log-determinant, Mahalanobis distances by triangular solve, `tril_to_vec` and `vec_to_tril`, `weakest_direction`, condition number.
- [x] **C2** `student_t`: t and Gaussian log-densities, the conditional t of a shared scale, t-weights, `update_nu` by 80-step bisection (SPEC 4.2, 6.2). Tests T4, T6 and T30.
- [x] **C3** `hmm.posterior`: scaled forward–backward with uniform π, γ, ξ, filtered and predicted probabilities, joint and conditional scores, path entropy (SPEC 6.1); `viterbi`. Tests T1, T2, T3, T14, T15. Leave `ffbs` raising NotImplementedError for Stage 2.
- [x] **C4** `stats`: Newey–West and EWC long-run variances, stationary-bootstrap indices, `equal_score_test`, Holm, Benjamini–Hochberg with the convention "reject when p <= alpha" (SPEC 2, 8.5, 8.8). Tests T23 and T24.

Done when: T1 to T4, T6, T14, T15, T23, T24 and T30 pass, and everything in `core` jit-compiles.

---

## Day 3. Model layer

Files: `model/spec.py`, `model/params.py`, `model/likelihood.py`, `model/moments.py`, `model/simulate.py`, `tests/test_model.py`.

- [x] **M1** `ModelSpec` is implemented; add tests for the scale-link rules.
- [x] **M2** `params`:
  - `n_params` and `coordinate_names`;
  - the bijector with diagonal-reference logits and the clips of SPEC 4.5;
  - `initial_free_mask` with the count and bound rules (SPEC 6.5);
  - `permute` (both axes of A), `order_regimes` by market variance including ν / (ν − 2), and `stationary_distribution`;
  - JSON with 17 significant digits.

  Tests T12, T13, T16.
- [x] **M3** `likelihood`: `emission_logdens` for both scale links, `posterior`, `predictive_logdens`, `penalty` and `objective` (SPEC 4.4). Test T17.
- [x] **M4** `moments`: regime and static moments, CAPM-implied betas, the variance-rank contrast, durations (SPEC section 5), and the γ-weighted factor covariance of SPEC 5.9. Test T21.
- [x] **M5** `simulate(params, spec, T, key, F_given)`: S_1 uniform, latent scales per link, conditional on F without the factor block.

Done when: T12, T13, T16, T17 and T21 pass.

---

## Day 4. Estimation

Files: `inference/em.py`, `inference/refine.py`, `tests/test_inference.py`, `tests/golden/`.

- [x] **E1** Jitted `e_step` and `m_step` for both scale links, with the data and the day mask as arguments, so each (K, link) compiles once for every sample (SPEC 6.1, 6.2, 6.4). Tests T5, T7 and T22.
- [x] **E2** Small-EM (SPEC 6.3):
  - candidates: volatility bins, split candidates from the K − 1 fit, random paths;
  - short runs, then long runs to `em_tol`;
  - every long run polished, degenerate fits dropped, `best_hits` counted;
  - one escalation round, and the reliability flag;
  - the competitive optima (within `competitive_window` of the best) kept with their parameters for the answer-stability check of SPEC 6.3.

  Add the EM loop that aborts on a drop of the objective (SPEC 6.4).
- [x] **E3** `refine`, then test T18 and T32:
  - `apply_boundary_rules` (SPEC 6.5);
  - `polish` (SPEC 6.6);
  - `fix_flat_directions` and `newton_refine` (SPEC 6.7);
  - `certify` (SPEC 6.8);
  - degeneracy (SPEC 6.9).
- [x] **E4** `fit(panel, spec, est, key, sigma0, warm_start, previous, n_days)` (SPEC 9.3), fitting K in increasing order so split candidates exist; regimes ordered for reporting (SPEC 6.10).
- [x] **E5** Golden fits (SPEC 11, T43): simulate one small panel per scale link with a fixed key and save it to `tests/golden/`. Fit each, save the certified η, and commit both. From now on any change that moves a golden fit by more than 1e-7 must be explained in the commit message.

Done when: T7, T8, T9, T18, T32 and T43 pass, and a full `fit` on simulated K = 2 data with T = 3,000 takes under a minute and ends with max|grad| below 1e-9.

---

## Day 5. Inference, selection and the first real fit

Files: `inference/information.py`, `inference/robust.py`, `inference/bootstrap.py`, `evaluation/selection.py`, `experiment/artifacts.py`, `experiment/run.py`, tests.

- [x] **I1** `observed_information`, `delta_method` and `conditional_se` (SPEC 7.1, 7.3, 7.6).
- [x] **I2** `robust.scores` by `jax.jacfwd` of `predictive_logdens`, `influence`, and `robust_se` by EWC (SPEC 7.2). Tests T33, T44 and T34 (slow).
- [x] **I3** `bootstrap`, `align_posterior`, `align_parameters`, `decide` with the exclusion bound, `decide_one_sided`, `classify` and `diagnostics` (SPEC 7.4, 7.5, 7.7, 7.8). Tests T19 (slow), T20, T36, T42 and the p-value parts of T47.
- [x] **I4** `answer_spread`, `selection_table`, `select` (eligible = certified, non-degenerate, reliable, answer-stable), `analysis_model` (`M_A` and `M_A_train` with `min_regimes` and the RQ1 gate), `exploratory_fallback` and `evidence_label` (SPEC 6.3, 8.1, 8.5, 8.11). Tests T38, T45, T49 and T31 (slow).
- [x] **I5** `artifacts`:
  - writers with `schema_version = 7`, 17-digit floats and LF endings;
  - `manifest.json` without times, plus `timings.json`;
  - `inputs/<step>.json` with the refusal rule (SPEC 9.5);
  - artifacts validated against `experiment/schemas.py` before writing.
- [x] **I6** `run.fit` and `run.bootstrap` behind the CLI, then the first real run.

Smoke expectations for the first real fit; if one fails, suspect a data or unit bug before believing anything:
- the K = 1 market loadings all lie between 0.2 and 1.8, with XLU and XLP below XLK and XLY;
- every candidate is certified, reliable and answer-stable, or the reason is clear and listed;
- the highest-variance regime covers mid-March 2020;
- `se_rob / se_obs` is reported. A median well above 1 is a finding, not a bug;
- BIC choosing one or two regimes is expected (SPEC 8.13); the analysis model then has three, with status "raised".

Done when: T19, T20, T33, T34, T36, T38, T42, T44 and T45 pass, and `results/default/` holds the selection table, parameters, estimates and the bootstrap output for `M_A`.

---

## Day 6. Evaluation

Files: `evaluation/forecast.py`, `evaluation/calibration.py`, `evaluation/betas.py`, `evaluation/diagnostics.py`, `experiment/run.py`, tests.

- [x] **V1** The `Forecaster` protocol (SPEC 9.4), the forecasters of SPEC 8.3 with the leverage factor and shrunk residual correlations (`shrink_correlation`), the K = 1 fallback of SPEC 8.5, and the rolling origin of SPEC 8.4 with masked prefixes and its rule for uncertified and degenerate origin fits. Tests T28, T35 and T49.
- [x] **V2** `compare`: EWC and stationary-bootstrap tests, decision p-value, Holm over the two primary pairs, Newey–West for continuity, influence share, episode-excluded p-value (SPEC 8.5).
- [x] **V3** Beta paths, the rolling OLS loading and the path comparison (SPEC 5.6, 5.7, 8.7).
- [x] **V4** `rq1_table`: primary contrasts with difference and equivalence tests, classes and exclusion bounds; the level tests of β < 1; the log dispersion ratio; the secondary family with BH (SPEC 5.10, 7.8, 8.8). Then `k_sensitivity`: the same statistics with their standard errors, without decisions, for every certified full-sample fit with the link of `M_A` and K ≥ 2. Tests T47 and T50.
- [x] **V5** Regime diagnostics, episodes (including those outside the sample), the regime-source diagnostic, the composition-break tests (one regression per ticker holding the shifts of every event that lists it, on the factor-only regime path of the regime-source HMM), and the coherence check (SPEC 8.9, 8.10). Tests T46 and T48 (slow).
- [x] **V5a** Amendment A2 (2026-11-18, SPEC 8.9, 9.5, 11, 14): the composition-break regressions become descriptive, with placebo days as context (`placebo_reject_share`, `placebo_percentile`); unidentified shifts are listed, not fitted; a pooled block under 30 days joins the largest block; `simulate(first_state=...)` lets T48 continue the regime chain across the event. Tests written first: T48 additions, `first_state`.
- [x] **V6** `calibration`: marginal PITs from every forecaster, Kupiec coverage and Ljung–Box on squared PIT z-scores (SPEC 8.6). Test T41.
- [x] **V7** `run.evaluate` behind the CLI; real run.

Done when: T28, T35, T41, T46, T47, T48 and T50 pass, and `results/default/` holds every artifact of SPEC 9.5.

---

## Day 7. Report, robustness, end-to-end and release

Files: `report/figures.py`, `report/tables.py`, `core/stats.py` (`round_to_se`), `experiment/artifacts.py`, `tests/test_e2e.py`, `README.md`.

- [x] **R0** `tests/test_e2e.py` (T39), run in CI:
  1. build a synthetic panel from a fixed key with the shape and dates of `configs/smoke.toml`, and write it where a temporary config extending `smoke.toml` points;
  2. run `fit`, `bootstrap`, `evaluate`, `report`, then the checksums and `verify`;
  3. validate every artifact against `experiment/schemas.py`;
  4. run everything again and compare checksums.
- [x] **R1** The figures listed in SPEC 13 (PNG without the "Software" metadata), and `tables.md` with the precision rules of SPEC 8.12. Both are built from artifacts only; the report never refits anything.
- [x] **R2** Run the seven robustness and ablation experiments of SPEC 9.7, including `robust_pre_2023`, and build the robustness table.
- [x] **R3** README Results: every row of SPEC 8.11, the design analysis of SPEC 8.13 next to RQ1, RQ2 and RQ3, the K-sensitivity table next to RQ1, the composition-break results, the robustness table, two or three figures, the limitations of SPEC 14, and the `prereg-v7` tag with its commit hash and the commit that recorded the data vintage.
- [x] **R4** `write_checksums`, `verify_checksums` and `regime-beta verify` (T37). Then:
  1. delete `results/` and `figures/`;
  2. run `uv run regime-beta all` twice on the cached data;
  3. confirm the checksums are identical and `verify` passes;
  4. commit and tag `v1.0.0`.

  Ticked 2026-12-09 with SPEC 13 item 5 not met (20.76% of bootstrap replicates excluded against 5%), recorded under that item; the owner decided to release.

Done when: every item of SPEC 13 holds.

---

## Stretch, only after v1.0.0

- [ ] **X0** Design study (recommended before publishing): simulate 50 panels from the fitted `M_A` and rerun selection and inference. Report how often BIC recovers (K, link), how often the analysis model has the generating K, and the coverage of the decision intervals.
- [ ] **X1** Bootstrap likelihood-ratio test for K against K + 1 (McLachlan 1987), reported next to BIC. SPEC 8.13 shows why it matters: BIC never found the design's third regime, which added about 380 nats, far more than a likelihood-ratio test needs.
- [ ] **X2** JAX persistent compilation cache, so that repeated runs skip the compilation the day masks already limit to once per (K, link) and run (about 18 s at K = 3 and 49 s at K = 4 in the prototype).
- [ ] **X3** Stage 2 preview: NUTS on η for K = 2 with weak priors, checking that posterior means sit near the certified optimum.
- [ ] **X4** If a composition break is large (SPEC 8.9), a variant with deterministic post-event shifts in the affected sectors' loadings, reported next to the main results.

---

## Exploratory extensions (owner request of 2026-11-16; not pre-registered)

These measure how well the locked methods are calibrated. They change no setting of SPEC sections 1 to 8 or of a locked config, feed no pre-registered decision, and write to `results/<experiment>_extensions/`, beside the pre-registered results. Making any of them part of the analysis needs an amendment (SPEC 9.9, 15).

- [x] **N1** `regime_beta.extensions`: backtests (Kupiec, Christoffersen independence and conditional coverage, Engle-Manganelli DQ, Du-Escanciano ES violations, PIT uniformity, hedging backtest), network modulators by regime with delta-method errors, volatility propagators (A^h, spectral half-life, impulse responses, Mincer-Zarnowitz and QLIKE backtest), Wasserstein mean reversion (model curve and parametric-bootstrap check of the empirical series), TD methods (LSTD(lambda), online TD(lambda)) against the model's value weights.
- [x] **N2** Health fix: the resource guard (Hessian blocks sized from XLA's memory analysis against a fixed budget), memory, disk and gateway guards, and the health check of every procedure.
- [x] **N3** Integration: `regime-beta extend` and `regime-beta health`, contracts of the new artifacts, refusal of stale inputs, checksums of the extension directory, and a slow pipeline test on the smoke panel.
