# CLAUDE.md

Stage 1 of regime-beta: a Student-t hidden Markov model with one market regime shared by the eleven SPDR sector ETFs, giving their Fama–French five-factor loadings and CAPM betas inside each regime.

The pipeline:
- EM, then an L-BFGS polish and Newton steps on exact JAX derivatives, with a certificate for every fit;
- observed-information, robust (EWC on influence series) and bootstrap standard errors;
- K and the latent-scale link chosen together by BIC among certified, reliable, answer-stable fits for RQ2, and an analysis model with at least three regimes for RQ1 and RQ3;
- pre-registered difference, equivalence, level and dispersion tests, with an honest a priori power analysis.

Daily data from 2018-10-01 to 2026-08-31.

- `docs/SPEC.md` (version 7) says what to build. It is the source of truth and, once tagged `prereg-v7`, the pre-registration, locked by `prereg.lock`. After the first fetch the lock also holds the data vintage.
- `docs/PLAN.md` says in which order. Work task by task and tick the boxes.

## Commands

```
uv sync                                       # install from uv.lock (Python 3.12, JAX on CPU)
uv run pytest                                 # default tests, offline (excludes slow)
uv run pytest -m slow                         # slow statistical tests, before a release
uv run ruff check . && uv run ruff format --check .
uv run regime-beta fetch [--refresh]          # download, cache, QA, build the panel
uv run regime-beta fit [--models k3_shared]   # small-EM, EM, refine, certify, information, selection
uv run regime-beta bootstrap                  # parametric bootstrap of the analysis model
uv run regime-beta evaluate                   # forecasts, tests, calibration, contrasts, diagnostics
uv run regime-beta report                     # figures and tables from artifacts
uv run regime-beta verify                     # recompute artifact checksums
uv run regime-beta prereg --check             # compare SPEC 1-8 and every experiment config with prereg.lock
uv run regime-beta prereg --record-data       # once, after the first real fetch and before any fit
uv run regime-beta all                        # everything, ending with checksums
```

Every command takes `--config PATH` (default `configs/default.toml`) and runs from the repository root. Experiments are config files; `configs/ablation_*.toml` and `configs/robust_*.toml` extend the default, and `configs/smoke.toml` is the tiny experiment of the end-to-end test. A model id is `k{K}_{link}`, for example `k3_shared`.

## Rules

1. Follow PLAN.md in order. Write the listed tests first for numerical code. A task is done when its "Done when" line holds; tick its box in the same commit. Stop at the checkpoints listed at the top of PLAN.md and wait for Tuna's go.
2. The spec's decisions are fixed and locked: SPEC sections 1 to 8 and every experiment config except `smoke.toml`. If one looks wrong, stop and ask Tuna. If he agrees, add an amendment `### A<n>.` to SPEC section 15 (date, sections, change, reason, whether any result had been seen), make the change, and run `regime-beta prereg --update` in the same commit. A new robustness run is a change too, and so is fetching new data once the vintage is recorded: never run `fetch --refresh` after Day 1 without an amendment.
3. Units: percent per day; covariances in %²; log-densities in nats.
4. Precision: float64 everywhere. `import regime_beta` forces JAX onto the CPU with x64 enabled; never create arrays before that import, and never cast to float32.
5. `core/` and `model/` are pure functions of arrays: no I/O, no globals, no Python side effects inside `jit`. Pass the data as arguments, never through closures, so each function compiles once per shape. Every sample is a prefix of the panel: fit it through a day mask on the full arrays (SPEC 6.4), never by slicing, so each (K, link) compiles once. Pass K, N, F and the scale link through `ModelSpec`.
6. Linear algebra through Cholesky factors and triangular solves; no explicit inverse in the numerical core.
7. Layers import downwards only (SPEC 9.1); `tests/test_architecture.py` enforces it.
8. Randomness only through `core.keys.key_for(seed, PURPOSE, *ids)`. No `np.random` and no global keys.
9. No look-ahead: out-of-sample scores use parameters fitted on earlier data and predicted or filtered quantities only. The model for RQ3 is chosen on train.
10. Only `experiment/artifacts.py` writes results:
    - `schema_version = 7`, 17-digit floats, LF endings;
    - an `inputs/<step>.json` per step, and times only in `timings.json`;
    - every artifact validated against `experiment/schemas.py`. Add columns if needed, but never remove or change one.

    A step must refuse inputs whose `data_id` or `config_hash` differs from its own.
11. Tests never use the network; fixtures live in `tests/fixtures/` and `tests/golden/`. Mark tests longer than about 20 seconds `@pytest.mark.slow`, except the end-to-end test, which runs in CI.
12. Ask before adding a dependency. After any change to dependencies run `uv lock` and commit `uv.lock`.
13. Never edit or commit `data/`. Each experiment's panel lives in `data/processed/<experiment>/` (`Config.processed_dir`); raw files in `data/raw/` are shared. Commit `results/` and `figures/` only from a clean `uv run regime-beta all` whose `verify` passes.
14. Style: type hints on public functions, short NumPy-style docstrings, ASCII-only Python source and console output (the development machine runs Windows). Docs in British English, plain Markdown: no badges, no emoji, no coloured text. Colour is fine inside plots.
15. Never loosen a test's criterion or a tolerance to make it pass. A failing statistical test or a surprising number is a finding: find out why, and report it. Long commands (a full `fit`, `all`, the robustness runs) take up to 30 minutes; run them in the background and follow their logs.

## Gotchas

- EM's relative-change rule can stop far from convergence. At K = 4 a run stopped at 1e-8 gained 197 nats when continued. Run long EM runs to 1e-10, polish every long run, and drop degenerate fits before ranking (SPEC 6.3).
- Spurious optima with a 12–16-day regime beat the best sensible fit by 128 to 202 nats; the degeneracy rule (fewer than 30 effective days) is what removes them. Never rank before applying it.
- Nearly equal optima can give contradictory answers: at K = 4, optima within 15 nats differed by up to 0.43 in their CAPM contrasts, and XLU's contrast changed sign. Keep every optimum within `competitive_window` of the best and check answer stability (SPEC 6.3) before a fit can be eligible.
- L-BFGS alone does not certify. Always finish with the Newton refinement of SPEC 6.7.
- EM drives unvisited transitions towards zero and puts ν exactly on a bound. Apply the boundary rules of SPEC 6.5 before the polish and the flat-direction rule before Newton.
- Transition logits use the diagonal as reference; only the lower Cholesky triangles enter η; logs of A are clipped at 1e-300 and ν logits at 1e-12.
- Under a shared scale there is one ν per regime, stored in `nu_e`, and one t-weight for both blocks; `nu_f` is empty.
- Robust standard errors come from the EWC long-run variance of each scalar's influence series, with Student-t critical values. They are reliable for loadings, CAPM betas, contrasts and durations. They are not reliable for scale parameters when volatility clusters within regimes, so scale quantities carry `scale_flag = true` and never enter a decision.
- Bootstrap labels: align by posterior overlap on the original data (SPEC 7.5). Never by variance ordering, and never by parameter magnitude.
- Parameters evaluated on data they were not fitted to (a bootstrap replicate on the original panel) can make the scaled forward-backward return NaN. EM sets transitions into a regime the replicate rarely visited to exactly zero; on the original data the filter then gives that regime exactly zero mass, every day that prefers it multiplies its backward variable by 1/normaliser until it overflows, and 0 x inf = NaN spreads to every earlier day (replicate 1420 of the full dry run; a normaliser of exactly zero, 0 / 0, is the other route). Alignment uses `likelihood.smoothed_gamma` (log space); keep it that way.
- A bootstrap replicate is "not converged" only when EM reached `em_max_iter` (SPEC 6.4); a refit whose objective stops being finite is degenerate (6.9) and is also counted in `n_objective_not_finite` of `bootstrap.json` (`bootstrap.exclusion_reason`). With `S_1` uniform, a regime the fitted chain never re-enters stays empty in most simulated panels and their refits break down: 948 replicates of `robust_three_factors`, labelled "not converged" before 2026-11-24. `n_objective_not_finite` is part of the `bootstrap.json` contract from R4 on.
- `health.csv` records this machine's memory, disk, working tree and times, so like `timings.json` it is never checksummed (`artifacts.VOLATILE`). Before 2026-11-24 `extend` checksummed it, and the next health run broke `verify` of `default_extensions`.
- Reject when p <= alpha. Then `c_boot` (the 100th largest bootstrap deviation for R = 1,999) makes the decision interval exactly dual to `p_dec`.
- Calibration uses Kupiec coverage and Ljung–Box on squared PIT z-scores. The Berkowitz test was dropped: it had no power against a clearly wrong forecaster.
- RQ1 power is modest by design (SPEC 8.13): equivalence within ±0.10 is out of reach, and changes below about 0.15 are often missed. An "inconclusive" class is the expected result for small changes, not a bug; report the exclusion bound.
- Mask with `jnp.where`, never by multiplying with the mask: 0 × inf is NaN. A train fit must not change at all when the test-period data change (T28).
- XLK, XLF, XLI, XLY and XLP changed composition on 2023-03-20 (GICS) and every Select Sector index changed its capping rule on 2024-09-23. These are in `[[evaluation.composition_events]]`; do not "fix" the data around them.
- Those five tickers sit in both events, so each ticker gets one break regression holding the shifts of every event that lists it. Testing one event at a time blamed the other event's shift on it about half the time in simulation (SPEC 8.9).
- The French library rebuilds its factors at every update (from CRSP's CIZ files since January 2025), and adjusted prices are recomputed after every dividend, so a refetch changes the data. The vintage is locked: `fit` refuses a panel whose raw SHA-256 digests differ from `prereg.lock` (SPEC 3.5, 9.9).
- Rolling-origin fits only predict. Use the best non-degenerate fit even if it is uncertified and record its certificate; if every candidate is degenerate, keep the previous origin's parameters (SPEC 8.4).
- EM can never move a transition probability away from exactly zero, which is why the initialiser adds 1e-6 to ξ.
- A drop of the penalised objective larger than 1e-9 in relative terms is a bug, not noise.
- Regime 0 always has the lowest market variance: `Sigma_f[Mkt, Mkt] * nu / (nu - 2)`, not the scale entry alone, which sorts differently when ν differs between regimes. Names (calm, neutral, stressed, crash) are labels, not findings; contrasts are top minus bottom by variance rank.
- The rolling OLS benchmark shrinks its residual correlations (Schafer–Strimmer, target D). Without that, 66 correlations from 126 days dominate the multivariate score and make the benchmark a straw man.
- BIC is conservative at this size: each regime costs about 155 parameters, so BIC wants about 600 nats per extra regime. In the design's own three-regime model it chose two regimes (or one) in every simulated panel. So BIC answers RQ2 only. RQ1 and RQ3 use the analysis model `M_A` / `M_A_train` with at least `min_regimes` = 3 regimes (SPEC 8.1). Expect status "raised", and do not "fix" it.
- If BIC selects one regime on the full sample, RQ1 makes no claim and the three-regime fit is exploratory; RQ3 has no such gate, because its comparison with the model without regimes is the test (SPEC 8.1, 8.5, 8.11).
- `k_sensitivity.csv` reports the RQ1 statistics at every certified K with no p-values. Never choose K from it.
- The break regressions use HC3 errors, each squared weighted residual divided by (1 - h_t)^2. HC0 was slightly too liberal in simulation (SPEC 8.9).
- The break regressions are descriptive since amendment A2: on the real panel the same test rejected at 90% of ordinary dates, because the loadings drift within regimes, and no calibration fixed that in simulation (a placebo p-value was liberal; drift-adjusted tests lost most of their power). Read each event against its ticker's `placebo_reject_share`; never treat `placebo_percentile` as a p-value. A pooled block under 30 days joins the largest block, and an unidentified shift is listed, not fitted.
- Prices come through IB Gateway with `ib_async` (SPEC 3.1, amendment A1). The Gateway must be running and logged in, with the API on 127.0.0.1 and Read-Only API checked; host, port and client id come from `REGIME_BETA_IB_HOST`, `REGIME_BETA_IB_PORT` and `REGIME_BETA_IB_CLIENT_ID`. `whatToShow="ADJUSTED_LAST"` takes no end date, so each request runs back from today and the panel cuts the window. Pace requests (no identical request within 15 s, at most 60 in 10 minutes), retry three times, then fall back to the newest cache. Error 162 or 354 means a missing market data permission, not a code bug. Tests never connect: they use a fake client.
- The French CSV has free text above and below the data: parse by the eight-digit date rule.
- `uv.lock` pins pandas 3: copy-on-write is always on and text columns use the new string dtype, so never rely on chained assignment.
- The first call of a jitted function compiles it (about 18 s for a complete K = 3 fit, 49 s at K = 4), and every new array shape compiles again. That is why samples are masked prefixes of the full arrays rather than slices. Time things after a warm-up call.
