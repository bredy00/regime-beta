"""Uncertainty: observed information and the delta method (I1), per-day scores, influence
series and robust standard errors (T33, T44, T34), bootstrap and decisions (I3)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from helpers import draws, panel_of, random_params, simulated, uniforms
from scipy import stats

from regime_beta.config import load_config
from regime_beta.core.arrays import PanelArrays
from regime_beta.core.keys import INIT, TEST, key_for
from regime_beta.inference import bootstrap, em, information, robust
from regime_beta.model import likelihood, moments, simulate
from regime_beta.model.params import coordinate_names, from_unconstrained, to_unconstrained
from regime_beta.model.spec import ModelSpec

DEFAULT_EST = load_config("configs/default.toml").estimation


def warm_fit(spec: ModelSpec, days: int, seed: int) -> tuple[PanelArrays, em.FitResult]:
    """A certified fit warm-started at the generating parameters."""
    truth = random_params(spec, seed=seed)
    f, y, _ = simulate.simulate(truth, spec, days, key_for(seed, TEST, 1))
    panel = panel_of(f, y)
    fit = em.fit(panel, spec, DEFAULT_EST, key_for(1, INIT, spec.K, 0, 0), warm_start=truth)
    assert fit.certificate.certified, fit.certificate.reason
    return panel, fit


# --- I1: observed information, delta method, conditional standard errors --------------------


def test_observed_information_and_the_delta_method() -> None:
    spec = ModelSpec(K=2, N=3, F=2)
    panel, fit = warm_fit(spec, 800, 130)
    info = information.observed_information(fit, panel, None)
    assert info.positive_definite and info.eig_min > 0
    p = info.eta.shape[0]
    assert np.allclose(np.asarray(info.cov_obs) @ np.asarray(info.info), np.eye(p), atol=1e-8)
    params = information.params_of(fit)
    j = list(information.free_index(fit)).index(coordinate_names(spec).index("B[1][1,0]"))
    value, se_obs, se_rob = information.delta_method(lambda e: params(e).B[1, 1, 0], info)
    assert float(value) == pytest.approx(float(fit.params.B[1, 1, 0]), rel=1e-12)
    assert float(se_obs) == pytest.approx(np.sqrt(float(info.cov_obs[j, j])), rel=1e-10)
    assert se_rob is None
    beta, se_beta, _ = information.delta_method(lambda e: moments.capm_beta(params(e), spec), info)
    assert beta.shape == se_beta.shape == (2, 3) and (np.asarray(se_beta) > 0).all()


def test_conditional_standard_errors_by_hand() -> None:
    spec = ModelSpec(K=2, N=3, F=2)
    panel, fit = warm_fit(spec, 600, 134)
    se = np.asarray(information.conditional_se(fit, panel))
    _, _, u_e, _ = em.e_step(fit.params, panel.F, panel.Y, jnp.ones(600), spec, None)
    x = np.hstack([np.ones((600, 1)), panel.F])
    for k in range(2):
        w = np.asarray(fit.posterior.gamma)[:, k] * np.asarray(u_e)[:, k]
        inv = np.linalg.inv((x * w[:, None]).T @ x)
        for i in range(3):
            hand = np.sqrt(float(fit.params.sigma_e[k, i, i]) * np.diag(inv))
            assert np.allclose(se[k, :, i], hand, rtol=1e-9)


# --- I2: scores, influence series, robust standard errors (T33, T44, T34) -------------------


def test_scores_sum_to_the_gradient_and_match_finite_differences() -> None:  # T33
    spec = ModelSpec(K=2, N=3, F=2)
    f, y, _ = simulated(spec, 300, 131)
    params = random_params(spec, seed=132)  # away from the optimum, so the gradient is large
    fit = em.fit_result(params, f, y, jnp.ones(300), spec, None, {"n_days": 300})
    S = robust.scores(fit, panel_of(f, y))
    eta = to_unconstrained(params, spec)

    def loglik(e: jax.Array) -> jax.Array:
        return likelihood.posterior(from_unconstrained(e, spec), f, y, spec).loglik

    grad = np.asarray(jax.grad(loglik)(eta))
    assert S.shape == (300, eta.shape[0])
    assert np.max(np.abs(S.sum(axis=0) - grad)) <= 1e-9 * np.max(np.abs(grad))

    def joint(e: jax.Array) -> np.ndarray:
        return np.asarray(
            likelihood.predictive_logdens(from_unconstrained(e, spec), f, y, spec).joint
        )

    j, h = coordinate_names(spec).index("B[0][1,2]"), 1e-5
    fd = (joint(eta.at[j].add(h)) - joint(eta.at[j].add(-h))) / (2 * h)
    assert np.allclose(S[:, j], fd, rtol=1e-6, atol=1e-8)

    head = robust.scores(replace_days(fit, 250), panel_of(f, y))
    alone = robust.scores(
        em.fit_result(params, f[:250], y[:250], jnp.ones(250), spec, None, {"n_days": 250}),
        panel_of(f[:250], y[:250]),
    )
    assert head.shape == (250, eta.shape[0]) and np.allclose(head, alone, rtol=1e-10, atol=1e-12)


def replace_days(fit: em.FitResult, n_days: int) -> em.FitResult:
    from dataclasses import replace

    return replace(fit, diagnostics=fit.diagnostics | {"n_days": n_days})


def test_influence_series_and_robust_se_under_the_model() -> None:  # T44
    spec = ModelSpec(K=2, N=3, F=2)
    panel, fit = warm_fit(spec, 3000, 133)
    info = information.observed_information(fit, panel, None)
    S = robust.scores(fit, panel)
    params = information.params_of(fit)

    def loadings(e: jax.Array) -> jax.Array:
        return params(e).B[:, 1:, :].reshape(-1)

    G = np.asarray(jax.jacrev(loadings)(info.eta))
    psi = robust.influence(S, np.asarray(info.info), G)
    dense = S @ np.linalg.inv(np.asarray(info.info)) @ G.T
    assert np.allclose(psi, dense, rtol=1e-8, atol=1e-14)
    se_rob, terms = robust.robust_se(psi, "auto")
    assert terms == int(np.floor(0.4 * 3000 ** (2 / 3)))
    _, se_obs, _ = information.delta_method(loadings, info)
    ratio = se_rob / np.asarray(se_obs)
    assert 0.85 <= np.median(ratio) <= 1.15
    sandwich, _ = robust.with_robust(info, S, "auto")
    _, _, se_rob_delta = information.delta_method(loadings, sandwich)
    assert np.allclose(np.asarray(se_rob_delta), se_rob, rtol=1e-8)


ROBUST_DESIGNS = ("correct", "shared", "garch")


def garch_factors(f: np.ndarray, states: np.ndarray, params: object, seed: int) -> np.ndarray:
    """Scale every day's factor deviation from its regime mean by sqrt(h_t), where h_t is a
    GARCH(1,1) variance (alpha 0.08, beta 0.90, persistence 0.98, mean one) driven by the
    standardised market deviation: volatility clustering within regimes that leaves every
    covariance, loading and CAPM beta of the model unchanged on average (SPEC 7.2)."""
    mu = np.asarray(params.mu)[states]
    dev = np.asarray(f) - mu
    sd = np.sqrt(np.asarray(moments.covariances(params, ModelSpec(K=2, N=3, F=2))[0])[:, 0, 0])
    e = dev[:, 0] / sd[states]
    h = np.ones(len(e))
    for t in range(1, len(e)):
        h[t] = 0.02 + 0.08 * h[t - 1] * e[t - 1] ** 2 + 0.90 * h[t - 1]
    return mu + np.sqrt(h)[:, None] * dev


def robust_replicate(design: str, r: int) -> tuple[np.ndarray, np.ndarray, int, bool]:
    """(estimates, se_rob, B, certified) of 12 loadings and 3 CAPM contrasts for one dataset."""
    fit_spec = ModelSpec(K=2, N=3, F=2)
    gen_spec = ModelSpec(K=2, N=3, F=2, scale_link="shared") if design == "shared" else fit_spec
    truth = random_params(gen_spec, seed=140)
    key = key_for(140, TEST, ROBUST_DESIGNS.index(design), r)
    f, y, s = simulate.simulate(truth, gen_spec, 2000, key)
    if design == "garch":
        new_f = garch_factors(f, np.asarray(s), truth, r)
        y = y + jnp.einsum("tf,tfn->tn", jnp.asarray(new_f) - f, truth.B[np.asarray(s), 1:, :])
        f = jnp.asarray(new_f)
    start = truth._replace(nu_f=truth.nu_e) if design == "shared" else truth
    panel = panel_of(f, y)
    fit = em.fit(panel, fit_spec, DEFAULT_EST, key_for(1, INIT, 2, 0, 0), warm_start=start)
    info = information.observed_information(fit, panel, None)
    params = information.params_of(fit)

    def quantities(e: jax.Array) -> jax.Array:
        p = params(e)
        beta = moments.capm_beta(p, fit_spec)
        return jnp.concatenate([p.B[:, 1:, :].reshape(-1), beta[1] - beta[0]])

    G = np.asarray(jax.jacrev(quantities)(info.eta))
    psi = robust.influence(robust.scores(fit, panel), np.asarray(info.info), G)
    se, terms = robust.robust_se(psi, "auto")
    return np.asarray(quantities(info.eta)), se, terms, fit.certificate.certified


@pytest.mark.slow
@pytest.mark.parametrize("design", ROBUST_DESIGNS)
def test_robust_intervals_cover(design: str) -> None:  # T34
    from scipy import stats

    gen_spec = ModelSpec(
        K=2, N=3, F=2, scale_link="shared" if design == "shared" else "independent"
    )
    truth = random_params(gen_spec, seed=140)
    beta = moments.capm_beta(truth, gen_spec)
    target = np.concatenate(
        [np.asarray(truth.B[:, 1:, :]).reshape(-1), np.asarray(beta[1] - beta[0])]
    )
    runs = [robust_replicate(design, r) for r in range(200)]
    certified = np.array([c for *_, c in runs])
    assert certified.sum() >= 190
    est = np.array([e for e, *_ in runs])[certified]
    se = np.array([s for _, s, *_ in runs])[certified]
    terms = np.array([b for _, _, b, _ in runs])[certified]
    covered = np.abs(est - target) <= stats.t.ppf(0.975, terms)[:, None] * se
    coverage = {"loadings": covered[:, :12].mean(), "contrasts": covered[:, 12:].mean()}
    ratio = np.median(se / est.std(axis=0, ddof=1))
    print(f"T34 {design}: coverage {coverage}, median se_rob / MC sd {ratio:.3f}")
    assert min(coverage.values()) >= 0.91
    if design != "garch":
        assert 0.9 <= ratio <= 1.1


# --- I3: bootstrap, alignment, decisions (T19, T20, T36, T42, T47) -------------------------


@pytest.mark.parametrize("max_iter", [400, 12])  # 12: some runs stop at the cap, not converged
def test_run_pool_ends_every_run_where_run_batch_does(max_iter: int) -> None:
    # D11: in fixed batches every lane waits for the batch's slowest run; the pool gives a lane
    # that finishes the next run. Each run must still end exactly where run_batch leaves it.
    spec = ModelSpec(K=2, N=3, F=2)
    truth = random_params(spec, seed=162)
    start = random_params(spec, seed=163)  # away from the truth, so the runs differ in length
    lanes, n_runs, days = 4, 11, 200
    sims = [simulate.simulate(truth, spec, days, key_for(162, TEST, r)) for r in range(n_runs)]
    F_all = jnp.stack([s[0] for s in sims])
    Y_all = jnp.stack([s[1] for s in sims])
    mask = jnp.ones(days)

    def chunk(c: int) -> tuple[jax.Array, jax.Array]:  # padded with the last run, as the bootstrap
        ids = list(range(c * lanes, min(n_runs, (c + 1) * lanes)))
        rows = jnp.asarray(ids + [ids[-1]] * (lanes - len(ids)))
        return F_all[rows], Y_all[rows]

    pooled = em.run_pool(start, n_runs, chunk, mask, spec, None, max_iter, 1e-10, lanes)
    batch_steps = 0
    for c in range(-(-n_runs // lanes)):
        F_c, Y_c = chunk(c)
        starts = jax.tree.map(lambda x: jnp.broadcast_to(x, (lanes, *x.shape)), start)
        runs = em.run_batch(starts, F_c, Y_c, mask, spec, None, max_iter, 1e-10)
        batch_steps += int(runs.iterations.max()) + 1
        for i, r in enumerate(range(c * lanes, min(n_runs, (c + 1) * lanes))):
            assert pooled.iterations[r] == runs.iterations[i]
            assert pooled.converged[r] == runs.converged[i]
            assert np.array_equal(pooled.objective[r], runs.objective[i], equal_nan=True)
            same = jax.tree.map(
                lambda a, b, i=i: np.array_equal(np.asarray(a), np.asarray(b)[i]),
                pooled.params[r], runs.params,
            )  # fmt: skip
            assert all(jax.tree.leaves(same)), r
    assert pooled.steps <= batch_steps
    if max_iter == 12:
        assert not pooled.converged.all()  # the cap was reached


def test_exclusion_reasons_follow_the_spec() -> None:
    # SPEC 6.4: "not converged" means em_max_iter was reached; 6.9: a fit whose objective is not
    # finite is degenerate. The bootstrap once counted refits that broke down as not converged
    # (948 replicates of robust_three_factors, none at the iteration cap).
    nan, inf = float("nan"), float("inf")
    assert bootstrap.exclusion_reason(nan, converged=False) == "degenerate"
    assert bootstrap.exclusion_reason(-inf, converged=False) == "degenerate"
    assert bootstrap.exclusion_reason(inf, converged=True) == "degenerate"
    assert bootstrap.exclusion_reason(-15000.0, converged=False) == "not converged"
    assert bootstrap.exclusion_reason(-15000.0, converged=True) == ""  # then the 6.9 check


def similar_regimes_fit() -> tuple[PanelArrays, em.FitResult]:
    """K = 3 with regimes 1 and 2 of nearly equal market variance but different loadings."""
    spec = ModelSpec(K=3, N=3, F=2)
    truth = random_params(spec, seed=150)
    truth = truth._replace(sigma_f=truth.sigma_f.at[2].set(1.05 * truth.sigma_f[1]))
    truth = truth._replace(nu_f=truth.nu_f.at[2].set(truth.nu_f[1]))
    f, y, _ = simulate.simulate(truth, spec, 1500, key_for(150, TEST, 1))
    panel = panel_of(f, y)
    return panel, em.fit(panel, spec, DEFAULT_EST, key_for(1, INIT, 3, 0, 0), warm_start=truth)


smoothed = jax.jit(likelihood.posterior, static_argnames=("spec",))


def test_alignment_restores_permuted_replicates() -> None:  # T20
    panel, fit = similar_regimes_fit()
    spec = fit.spec
    info = information.observed_information(fit, panel, None)
    idx = information.free_index(fit)
    eta_hat = np.asarray(to_unconstrained(fit.params, spec))
    se_full = np.full(eta_hat.shape, np.nan)
    se_full[idx] = np.sqrt(np.diag(np.asarray(info.cov_obs)))
    gamma_hat = np.asarray(fit.posterior.gamma)
    for r in range(100):
        eta_rep = eta_hat.copy()
        eta_rep[idx] += se_full[idx] * draws(151, (idx.size,), r)
        rep = from_unconstrained(jnp.asarray(eta_rep), spec)
        pi = np.argsort(uniforms(152, (3,), r))
        shuffled = bootstrap.permute(rep, pi)
        gamma_rep = np.asarray(smoothed(shuffled, panel.F, panel.Y, spec=spec).gamma)
        assert np.array_equal(bootstrap.align_posterior(gamma_hat, gamma_rep), np.argsort(pi))
        by_cost = bootstrap.align_parameters(
            bootstrap.regime_coordinates(eta_hat, spec),
            bootstrap.regime_coordinates(np.asarray(to_unconstrained(shuffled, spec)), spec),
            bootstrap.regime_coordinates(se_full, spec),
        )
        assert np.array_equal(by_cost, np.argsort(pi))


def test_alignment_survives_parameters_that_misfit_the_original_data() -> None:
    """A replicate's parameters can make a day of the original panel hundreds of nats likelier
    under a regime its filter cannot reach; the scaled recursion then returns NaN (the full dry
    run of 2026-11-17 stopped on such a replicate). Alignment evaluates the replicate with the
    log-space pass, which agrees with the scaled one wherever that one works (SPEC 7.5)."""
    spec = ModelSpec(K=2, N=3, F=2, tails="gaussian")
    truth = random_params(spec, seed=160)
    f, y, _ = simulate.simulate(truth, spec, 300, key_for(160, TEST, 1))
    batch = jax.tree.map(lambda x: x[None], truth)
    ordinary = np.asarray(bootstrap._gamma_on(batch, f, y, spec=spec)[0])
    expected = np.asarray(smoothed(truth, f, y, spec=spec).gamma)
    assert np.allclose(ordinary, expected, rtol=0, atol=1e-12)
    # regime 0 absorbing, regime 1 with 100 times the residual variance, and a 60% residual
    # move on day 250: the filter has lost regime 1 entirely by then
    stuck = truth._replace(
        A=jnp.array([[1.0, 0.0], [0.5, 0.5]]), sigma_e=truth.sigma_e.at[1].multiply(100.0)
    )
    y_bad = y.at[250].add(60.0)
    assert not np.isfinite(np.asarray(smoothed(stuck, f, y_bad, spec=spec).gamma)).all()
    batch = jax.tree.map(lambda x: x[None], stuck)
    robust = np.asarray(bootstrap._gamma_on(batch, f, y_bad, spec=spec)[0])
    assert np.isfinite(robust).all()
    assert np.allclose(robust.sum(axis=1), 1.0, rtol=0, atol=1e-12)
    assert np.allclose(robust[:251, 1], 1.0, rtol=0, atol=1e-9)  # only regime 1 reaches day 250


def test_decision_interval_is_dual_to_the_p_value() -> None:  # T36
    deviations = np.round(draws(153, (1999,), 1) * 1024) / 1024  # dyadic: exact arithmetic
    for estimate in np.arange(-64, 65) / 16:
        d = bootstrap.decide(estimate, estimate + deviations, 0.6, 0.5, 63, 0.10)
        ranked = np.sort(np.abs(deviations))[::-1]
        c_boot = ranked[99]  # the 100th largest deviation
        assert d.half_width == max(c_boot, stats.t.ppf(0.975, 63) * 0.5)
        assert (abs(estimate) > d.half_width) == (d.p_dec <= 0.05)
        assert d.p_dec == max(d.p_boot, d.p_rob)
    tie = np.sort(np.abs(deviations))[::-1][99]  # |estimate| equal to c_boot: not rejected
    d = bootstrap.decide(tie, tie + deviations, 0.6, 1e-6, 63, 0.10)
    assert d.p_boot == pytest.approx(101 / 2000) and d.p_dec > 0.05


def test_equivalence_tests_hold_their_level_at_the_margin() -> None:  # T42
    delta, se, n = 0.10, 0.04, 4000
    estimates = delta + se * draws(154, (n,), 1)
    noise = se * draws(154, (n, 1999), 2)
    boot = np.array(
        [
            bootstrap.decide(e, e + z, se, se, 63, delta).p_equiv_boot
            for e, z in zip(estimates, noise, strict=True)
        ]
    )
    rob = np.array(
        [
            bootstrap.decide(e, e + z, se, se, 63, delta).p_equiv_rob
            for e, z in zip(estimates, noise, strict=True)
        ]
    )
    mcse = np.sqrt(0.05 * 0.95 / n)
    for p in (boot, rob):
        assert abs(np.mean(p <= 0.05) - 0.05) <= 3 * mcse


def test_one_sided_p_values_and_the_exclusion_bound_by_hand() -> None:  # T47 (p-values)
    est, null = 0.70, 0.81
    devs = np.array(
        [
            -0.3,
            -0.2,
            -0.15,
            -0.1,
            -0.05,
            0.0,
            0.02,
            0.05,
            0.08,
            0.1,
            0.12,
            0.15,
            0.2,
            0.25,
            0.3,
            0.35,
            0.4,
            0.5,
            0.6,
        ]
    )
    one = bootstrap.decide_one_sided(est, est + devs, 0.05, 0.06, 40, null)
    assert one.p_boot == pytest.approx((1 + 3) / 20)  # devs <= est - null = -0.11
    assert one.p_rob == pytest.approx(stats.t.cdf((est - null) / 0.06, 40))
    assert one.p_dec == max(one.p_boot, one.p_rob)
    assert one.se_boot == pytest.approx(np.std(devs, ddof=1))
    deviations = draws(155, (1999,), 1)
    d = bootstrap.decide(0.04, 0.04 + 0.05 * deviations, 0.05, 0.05, 63, 0.10)
    c90 = np.sort(np.abs(0.05 * deviations))[::-1][199]  # the 200th largest
    half90 = max(c90, stats.t.ppf(0.95, 63) * 0.05)
    assert d.exclusion_bound == pytest.approx(
        max(abs(0.04 - half90), abs(0.04 + half90)), rel=1e-12
    )
    small = bootstrap.decide(0.3, 0.3 + devs, 0.05, 0.06, 40, 0.10)
    assert small.p_boot == pytest.approx((1 + np.sum(np.abs(devs) >= 0.3)) / 20)
    assert bootstrap.classify(0.01, 0.20, 0.05) == "meaningful difference"
    assert bootstrap.classify(0.01, 0.01, 0.05) == "trivial difference"
    assert bootstrap.classify(0.30, 0.01, 0.05) == "equivalent"
    assert bootstrap.classify(0.30, 0.20, 0.05) == "inconclusive"
    assert bootstrap.classify(0.05, 0.05, 0.05) == "trivial difference"  # reject when p <= alpha


@pytest.mark.slow
def test_observed_information_agrees_with_the_bootstrap() -> None:  # T19
    from dataclasses import replace

    spec = ModelSpec(K=2, N=3, F=2)
    panel, fit = warm_fit(spec, 2000, 156)
    inf = replace(load_config("configs/default.toml").inference, n_boot=200)
    result = bootstrap.bootstrap(fit, panel, DEFAULT_EST, inf)
    assert result.n_requested == 200 and result.n_excluded <= 10
    reps = np.array([np.asarray(p.B[:, 1:, :]).reshape(-1) for p in result.replicates])
    se_boot = reps.std(axis=0, ddof=1)
    info = information.observed_information(fit, panel, None)
    params = information.params_of(fit)
    _, se_obs, _ = information.delta_method(lambda e: params(e).B[:, 1:, :].reshape(-1), info)
    ratio = np.asarray(se_obs) / se_boot
    print(f"T19: median se_obs / se_boot {np.median(ratio):.3f}, relabelled {result.n_relabelled}")
    assert 0.85 <= np.median(ratio) <= 1.15
