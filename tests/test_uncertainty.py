"""Uncertainty: observed information and the delta method (I1), per-day scores, influence
series and robust standard errors (T33, T44, T34), bootstrap and decisions (I3)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from helpers import panel_of, random_params, simulated

from regime_beta.config import load_config
from regime_beta.core.arrays import PanelArrays
from regime_beta.core.keys import INIT, TEST, key_for
from regime_beta.inference import em, information, robust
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
