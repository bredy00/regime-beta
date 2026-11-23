"""Estimation: E-step and M-step (T5, T7, T22), the EM loop and start candidates, refinement
and certificate (T18, T32), the fit driver (T8, T9) and golden fits (T43)."""

from __future__ import annotations

import itertools
import json
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from helpers import (
    GOLDEN,
    GOLDEN_LINKS,
    draws,
    golden_fit,
    golden_panel,
    panel_of,
    random_params,
    simulated,
    spd,
    uniforms,
)
from scipy import optimize

from regime_beta.config import load_config
from regime_beta.core.arrays import PanelArrays
from regime_beta.core.keys import INIT, TEST, key_for
from regime_beta.inference import em, refine
from regime_beta.model import likelihood, simulate
from regime_beta.model.likelihood import PooledScale
from regime_beta.model.params import coordinate_names, from_unconstrained, to_unconstrained
from regime_beta.model.spec import ModelSpec

DEFAULT_EST = load_config("configs/default.toml").estimation


# --- E1: E-step and M-step (T5, T7, T22) ---------------------------------------------------


def test_weighted_least_squares_is_gls_for_any_scale() -> None:  # T5
    days, n_f, n_y = 80, 2, 3
    x = np.hstack([np.ones((days, 1)), draws(80, (days, n_f), 1)])
    y = draws(80, (days, n_y), 2)
    w = 0.2 + uniforms(80, (days,), 3)
    inv = np.linalg.inv(spd(80, n_y, 4))

    def gls(b_flat: np.ndarray) -> float:
        r = y - x @ b_flat.reshape(n_f + 1, n_y)
        return float(np.einsum("t,ti,ij,tj->", w, r, inv, r))

    res = optimize.minimize(gls, np.zeros((n_f + 1) * n_y), method="BFGS", options={"gtol": 1e-10})
    wls = np.asarray(em.weighted_least_squares(jnp.asarray(x), jnp.asarray(y), jnp.asarray(w)))
    assert np.allclose(res.x.reshape(n_f + 1, n_y), wls, atol=1e-5)


def test_weighted_least_squares_reaches_the_minimum_with_few_heavy_days() -> None:  # T5
    """A regime with about as many effective days as coefficients: six nearly collinear days
    carry the weight. The normal equations square the condition number and miss the minimum
    the M-step must reach (the EM descent of 2026-11-23)."""
    days, n_y = 200, 11
    f = np.array(draws(92, (days, 5), 1))
    f[:6] = draws(92, (1, 5), 2) + 1e-7 * draws(92, (6, 5), 3)
    x = np.hstack([np.ones((days, 1)), f])
    y = np.asarray(draws(92, (days, n_y), 4))
    w = np.full(days, 1e-14)
    w[:6] = 1.0 + np.arange(6) / 10
    sw = np.sqrt(w)
    reference = np.linalg.lstsq(x * sw[:, None], y * sw[:, None], rcond=None)[0]

    def ssr(b: np.ndarray) -> float:
        return float(np.sum(w[:, None] * (y - x @ b) ** 2))

    wls = np.asarray(em.weighted_least_squares(jnp.asarray(x), jnp.asarray(y), jnp.asarray(w)))
    assert ssr(wls) <= ssr(reference) * (1.0 + 1e-10)


def test_em_stays_monotone_on_the_replicate_that_lowered_it() -> None:  # T7
    """Bootstrap replicate 1623 of robust_pre_2023's k2_shared never visits regime 0; its
    refit squeezes regime 0 to about six effective days, where the normal-equation solve
    lowered the objective 203 times in 413 iterations (2026-11-23)."""
    from pathlib import Path

    from regime_beta.core.keys import BOOTSTRAP
    from regime_beta.inference.bootstrap import _simulate_batch
    from regime_beta.model.params import from_json

    record = json.loads(
        (Path(__file__).parent / "fixtures" / "descent_case.json").read_text(encoding="ascii")
    )
    spec = ModelSpec.from_config(load_config("configs/default.toml").model, 2, "shared", 11, 5)
    params = from_json(record["params"], spec)
    key = key_for(record["seed"], BOOTSTRAP, spec.K, 1, record["replicate"])
    f, y, states = _simulate_batch(params, key[None], None, spec=spec, days=record["days"])
    f, y = f[0], y[0]
    assert not np.any(np.asarray(states[0]) == 0)  # the replicate never visits regime 0
    mask = jnp.ones(record["days"])
    objectives = []
    for _ in range(500):
        params, obj = em.em_step(params, f, y, mask, None, spec)
        objectives.append(float(obj))
        if len(objectives) > 1 and abs(objectives[-1] - objectives[-2]) < 1e-10 * abs(
            objectives[-2]
        ):
            break
    objectives = np.array(objectives)
    assert (np.diff(objectives) >= -1e-9 * np.abs(objectives[:-1])).all()


@pytest.mark.parametrize("link", ["independent", "shared"])
@pytest.mark.parametrize("prior_days", [0.0, 20.0])
def test_em_never_lowers_the_penalised_objective(link: str, prior_days: float) -> None:  # T7
    spec = ModelSpec(K=2, N=3, F=2, scale_link=link, cov_prior_days=prior_days)
    f, y, _ = simulated(spec, 600, 81)
    sigma0 = PooledScale(
        sigma_f=jnp.asarray(np.cov(np.asarray(f).T)), sigma_e=jnp.asarray(np.cov(np.asarray(y).T))
    )
    params = random_params(spec, seed=82)
    mask = jnp.ones(600)
    objectives = []
    for _ in range(60):
        params, obj = em.em_step(params, f, y, mask, sigma0, spec)
        objectives.append(float(obj))
    objectives = np.array(objectives)
    assert np.isfinite(objectives).all()
    assert (np.diff(objectives) >= -1e-9 * np.abs(objectives[:-1])).all()
    assert objectives[-1] > objectives[0]


def factor_block_q(theta: np.ndarray, f: np.ndarray, g: np.ndarray, u: np.ndarray, ridge: float,
                   prior_days: float, prior: np.ndarray) -> float:  # fmt: skip
    """Penalised Q of one regime's factor block, theta = (mu, log-Cholesky of Sigma)."""
    mu = theta[:2]
    low = np.array([[np.exp(theta[2]), 0.0], [theta[3], np.exp(theta[4])]])
    sigma = low @ low.T
    inv = np.linalg.inv(sigma)
    logdet = np.linalg.slogdet(sigma)[1]
    r = f - mu
    q = np.sum(g * (-0.5 * logdet - 0.5 * u * np.einsum("ti,ij,tj->t", r, inv, r)))
    q -= 0.5 * ridge * np.trace(inv) + 0.5 * prior_days * (logdet + np.trace(prior @ inv))
    return float(q)


def test_m_step_with_and_without_the_shrinkage_prior() -> None:  # T22
    spec0 = ModelSpec(K=2, N=3, F=2)
    f, y, _ = simulated(spec0, 400, 83)
    params = random_params(spec0, seed=84)
    mask = jnp.ones(400)
    post, u_f, u_e, _ = em.e_step(params, f, y, mask, spec0, None)
    new = em.m_step(post.gamma, post.xi, u_f, u_e, f, y, mask, params, spec0, None)
    g, uf, fx = np.asarray(post.gamma), np.asarray(u_f), np.asarray(f)
    for k in range(2):  # m = 0: the ridge-only update
        w = g[:, k] * uf[:, k]
        mu = w @ fx / w.sum()
        scatter = (w[:, None] * (fx - mu)).T @ (fx - mu)
        assert np.allclose(np.asarray(new.mu)[k], mu, rtol=1e-12)
        assert np.allclose(
            np.asarray(new.sigma_f)[k],
            (scatter + spec0.ridge * np.eye(2)) / g[:, k].sum(),
            rtol=1e-10,
        )

    spec_m = ModelSpec(K=2, N=3, F=2, cov_prior_days=20.0)
    prior = spd(85, 2)
    sigma0 = PooledScale(sigma_f=jnp.asarray(prior), sigma_e=jnp.asarray(spd(86, 3)))
    new_m = em.m_step(post.gamma, post.xi, u_f, u_e, f, y, mask, params, spec_m, sigma0)
    start = np.array([0.0, 0.0, 0.0, 0.0, 0.0])
    res = optimize.minimize(
        lambda th: -factor_block_q(th, fx, g[:, 0], uf[:, 0], spec_m.ridge, 20.0, prior),
        start, method="BFGS", options={"gtol": 1e-10},
    )  # fmt: skip
    low = np.array([[np.exp(res.x[2]), 0.0], [res.x[3], np.exp(res.x[4])]])
    assert np.allclose(np.asarray(new_m.mu)[0], res.x[:2], atol=1e-6)
    assert np.allclose(np.asarray(new_m.sigma_f)[0], low @ low.T, atol=1e-6)


def test_masked_m_step_equals_the_truncated_one() -> None:
    spec = ModelSpec(K=2, N=3, F=2, scale_link="shared")
    f, y, _ = simulated(spec, 300, 87)
    params = random_params(spec, seed=88)
    mask = jnp.asarray(np.arange(300) < 220, dtype=jnp.float64)
    masked, obj_m = em.em_step(params, f, y, mask, None, spec)
    head, obj_h = em.em_step(params, f[:220], y[:220], jnp.ones(220), None, spec)
    assert float(obj_m) == pytest.approx(float(obj_h), rel=1e-12)
    for field in masked._fields:
        assert np.allclose(
            np.asarray(getattr(masked, field)),
            np.asarray(getattr(head, field)),
            rtol=1e-10,
            atol=1e-12,
        )
    poisoned_f = f.at[220:].set(jnp.inf)
    poisoned_y = y.at[220:].set(jnp.nan)
    again, _ = em.em_step(params, poisoned_f, poisoned_y, mask, None, spec)
    for field in masked._fields:
        assert np.array_equal(np.asarray(getattr(masked, field)), np.asarray(getattr(again, field)))


def test_batched_step_equals_single_steps() -> None:
    spec = ModelSpec(K=2, N=3, F=2)
    f, y, _ = simulated(spec, 200, 89)
    starts = [random_params(spec, seed=s) for s in (90, 91, 92)]
    batch = jax.tree.map(lambda *xs: jnp.stack(xs), *starts)
    new_b, obj_b = em.em_step_batch(batch, f, y, jnp.ones(200), None, spec)
    for i, start in enumerate(starts):
        new, obj = em.em_step(start, f, y, jnp.ones(200), None, spec)
        assert float(obj_b[i]) == pytest.approx(float(obj), rel=1e-12)
        assert np.allclose(np.asarray(new_b.B[i]), np.asarray(new.B), rtol=1e-10)


# --- E2: start candidates and the EM loop ----------------------------------------------------


def test_volatility_and_random_candidates() -> None:
    spec = ModelSpec(K=3, N=3, F=2)
    f, y, _ = simulated(spec, 500, 100)
    est = replace(DEFAULT_EST, n_short=10)
    key = key_for(1, INIT, 3, 0, 0, 0)
    paths = em.init_candidates(panel_of(f, y), spec, est, key)
    assert paths.shape == (10, 500) and paths.min() >= 0 and paths.max() <= 2
    vol = pd.Series(np.asarray(f)[:, 0]).rolling(21).std().bfill().to_numpy()
    means = [vol[paths[0] == k].mean() for k in range(3)]
    assert means[0] < means[1] < means[2]  # lowest volatility first
    assert np.array_equal(paths, em.init_candidates(panel_of(f, y), spec, est, key))
    other = em.init_candidates(panel_of(f, y), spec, est, key_for(1, INIT, 3, 0, 0, 1))
    assert not np.array_equal(paths[2:], other[2:])  # escalation rounds draw fresh paths
    stays = np.mean(paths[2:, 1:] == paths[2:, :-1])
    assert abs(stays - est.init_persistence) < 0.02
    single = em.init_candidates(panel_of(f, y), ModelSpec(K=1, N=3, F=2), est, key)
    assert single.shape == (1, 500) and not single.any()


def test_split_candidates_come_from_the_previous_fit() -> None:
    spec2 = ModelSpec(K=2, N=3, F=2)
    f, y, _ = simulated(spec2, 400, 101)
    previous = em.run_em(
        random_params(spec2, seed=102), panel_of(f, y), spec2, DEFAULT_EST, None, 50
    )
    spec3 = ModelSpec(K=3, N=3, F=2)
    est = replace(DEFAULT_EST, n_short=6)
    paths = em.init_candidates(panel_of(f, y), spec3, est, key_for(1, INIT, 3, 0, 0, 0), previous)
    base = np.asarray(previous.posterior.gamma).argmax(axis=1)
    vol = pd.Series(np.asarray(f)[:, 0]).rolling(21).std().bfill().to_numpy()
    for j in range(2):
        split = paths[2 + j]
        moved = (base == j) & (vol > np.median(vol[base == j]))
        assert np.array_equal(split, np.where(moved, 2, base))


def test_paths_become_parameters_without_zero_transitions() -> None:
    spec = ModelSpec(K=2, N=3, F=2, scale_link="shared")
    f, y, _ = simulated(spec, 300, 103)
    path = (np.arange(300) >= 150).astype(np.int32)  # one move only
    params = em.params_from_paths(jnp.asarray(path[None]), f, y, jnp.ones(300), None, spec)
    a = np.asarray(params.A)[0]
    assert (a > 0).all() and np.allclose(a.sum(axis=1), 1)
    assert np.allclose(np.asarray(params.nu_e)[0], spec.nu_init)
    assert np.allclose(np.asarray(params.mu)[0, 0], np.asarray(f)[:150].mean(axis=0))


def test_run_em_reaches_the_tolerance_and_reports_it() -> None:
    spec = ModelSpec(K=2, N=3, F=2)
    f, y, _ = simulated(spec, 600, 104)
    est = replace(DEFAULT_EST, em_tol=1e-9)
    fit = em.run_em(random_params(spec, seed=105), panel_of(f, y), spec, est, None, 3000)
    assert fit.diagnostics["converged"] and fit.diagnostics["iterations"] < 3000
    assert np.isfinite(fit.objective) and fit.loglik >= fit.objective
    assert float(fit.posterior.loglik) == pytest.approx(fit.loglik)


def test_a_drop_of_the_objective_aborts_em(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = ModelSpec(K=2, N=3, F=2)
    f, y, _ = simulated(spec, 200, 106)
    real = em.em_step_batch
    calls = {"n": 0}

    def falling(*args: object, **kwargs: object) -> tuple:
        new, obj = real(*args, **kwargs)
        calls["n"] += 1
        return new, obj - 10.0 * calls["n"]  # a step that lowers the objective

    monkeypatch.setattr(em, "em_step_batch", falling)
    with pytest.raises(em.EMDescentError, match="dropped"):
        em.run_em(random_params(spec, seed=107), panel_of(f, y), spec, DEFAULT_EST, None, 20)


def test_a_small_em_round_ignores_the_days_after_the_sample() -> None:
    spec = ModelSpec(K=2, N=3, F=2)
    f, y, _ = simulated(spec, 400, 108)
    est = replace(DEFAULT_EST, n_short=6, n_long=3, em_tol=1e-8)
    key = key_for(1, INIT, 2, 0, 1, 0)
    runs = em.small_em_round(panel_of(f, y), spec, est, key, None, n_days=300)
    assert runs.objective.shape == (3,) and np.isfinite(runs.objective).all()
    assert runs.converged.all()
    poisoned = panel_of(f.at[300:].set(jnp.inf), y.at[300:].set(jnp.nan))
    again = em.small_em_round(poisoned, spec, est, key, None, n_days=300)
    assert np.array_equal(runs.objective, again.objective)
    assert np.array_equal(np.asarray(runs.params.B), np.asarray(again.params.B))


def test_optima_are_ranked_after_dropping_degenerate_runs() -> None:
    obj = np.array([-100.0, -99.995, -90.0, -100.02, -103.0, -120.0, np.nan, -99.999])
    degenerate = np.array([False, False, True, False, False, False, False, False])
    ranking = em.rank_optima(obj, degenerate, DEFAULT_EST)  # distinct 0.01, window 5 nats
    assert ranking.order.tolist() == [1, 7, 0, 3, 4, 5]  # degenerate and failed runs dropped
    assert ranking.best_hits == 3
    assert ranking.optima.tolist() == [1, 3, 4, 5]
    assert ranking.competitive.tolist() == [3, 4]
    none = em.rank_optima(obj[:3], np.ones(3, bool), DEFAULT_EST)
    assert none.best_hits == 0 and none.order.size == 0 and none.competitive.size == 0


# --- E3: boundary rules, polish, Newton, certificate (T18, T32) and degeneracy --------------


def em_fit(spec: ModelSpec, f: jnp.ndarray, y: jnp.ndarray, start: object) -> em.FitResult:
    return em.run_em(start, panel_of(f, y), spec, DEFAULT_EST, None, DEFAULT_EST.em_max_iter)


def refined(fit: em.FitResult, panel: PanelArrays) -> tuple[em.FitResult, em.FitResult]:
    fit = replace(fit, free=refine.apply_boundary_rules(fit, DEFAULT_EST))
    polished = refine.polish(fit, panel, DEFAULT_EST, None)
    free = refine.fix_flat_directions(polished, panel, DEFAULT_EST, None)
    return polished, refine.newton_refine(replace(polished, free=free), panel, DEFAULT_EST, None)


def fixed_names(fit: em.FitResult) -> dict[str, str]:
    names = coordinate_names(fit.spec)
    return {names[i]: reason for i, reason in fit.free.reasons.items()}


@pytest.mark.parametrize("link", ["independent", "shared"])
def test_polish_and_newton_certify_a_fit(link: str) -> None:  # T18
    spec = ModelSpec(K=2, N=3, F=2, scale_link=link)
    truth = random_params(spec, seed=110)
    f, y, _ = simulate.simulate(truth, spec, 1000, key_for(110, TEST, 1))
    fit = em_fit(spec, f, y, truth)
    polished, final = refined(fit, panel_of(f, y))
    assert polished.objective >= fit.objective - 1e-9 * abs(fit.objective)
    assert final.objective >= polished.objective - 1e-12 * abs(polished.objective)
    cert = refine.certify(final, panel_of(f, y), DEFAULT_EST, None)
    assert cert.certified, cert.reason
    assert cert.newton_steps <= 3 and cert.grad_max_abs <= 1e-9


def test_an_unvisited_transition_is_fixed_and_the_fit_certified() -> None:  # T32
    spec = ModelSpec(K=3, N=3, F=2)
    chain = jnp.array([[0.98, 0.02, 0.0], [0.01, 0.98, 0.01], [0.0, 0.02, 0.98]])
    truth = random_params(spec, seed=114)._replace(A=chain)
    f, y, _ = simulate.simulate(truth, spec, 1500, key_for(114, TEST, 1))
    start = truth._replace(A=jnp.full((3, 3), 0.01) + 0.97 * jnp.eye(3))
    _, final = refined(em_fit(spec, f, y, start), panel_of(f, y))
    fixed = fixed_names(final)
    assert fixed.get("logit A[0,2]") == "transition count"
    assert fixed.get("logit A[2,0]") == "transition count"
    cert = refine.certify(final, panel_of(f, y), DEFAULT_EST, None)
    assert cert.certified, cert.reason


def test_a_nu_driven_to_a_bound_is_fixed() -> None:  # T32
    spec = ModelSpec(K=1, N=3, F=2)
    f = 4.0 * (np.asarray(uniforms(115, (800, 2), 1)) - 0.5)  # lighter tails than any t
    noise = 2.0 * (np.asarray(uniforms(115, (800, 3), 2)) - 0.5)
    y = jnp.asarray(f @ np.array([[1.0, 0.5, 0.8], [0.2, -0.3, 0.4]]) + noise)
    f = jnp.asarray(f)
    _, final = refined(em_fit(spec, f, y, random_params(spec, seed=115)), panel_of(f, y))
    fixed = fixed_names(final)
    assert fixed.get("logit nu_f[0]") in ("nu bound", "flat direction")
    assert fixed.get("logit nu_e[0]") in ("nu bound", "flat direction")
    cert = refine.certify(final, panel_of(f, y), DEFAULT_EST, None)
    assert cert.certified, cert.reason


def test_degenerate_fits_are_recognised() -> None:  # SPEC 6.9
    spec = ModelSpec(K=2, N=3, F=2)
    f, y, _ = simulated(spec, 300, 116)
    params = random_params(spec, seed=116)
    fit = em.fit_result(params, f, y, jnp.ones(300), spec, None, {"n_days": 300})

    def with_gamma(fit: em.FitResult, regime_1: np.ndarray) -> em.FitResult:
        gamma = np.stack([~regime_1, regime_1], axis=1).astype(float)
        return replace(fit, posterior=fit.posterior._replace(gamma=jnp.asarray(gamma)))

    days = np.arange(300)
    clean = with_gamma(fit, days >= 150)
    assert refine.degeneracy(clean, DEFAULT_EST) == ""
    assert "occupancy" in refine.degeneracy(with_gamma(fit, days >= 280), DEFAULT_EST)
    late = with_gamma(replace(fit, diagnostics={"n_days": 200}), days >= 180)
    assert "occupancy" in refine.degeneracy(late, DEFAULT_EST)  # only sample days count
    flat = params._replace(sigma_e=params.sigma_e.at[1].set(jnp.diag(jnp.array([1.0, 1.0, 1e-12]))))
    assert "condition" in refine.degeneracy(replace(clean, params=flat), DEFAULT_EST)
    assert "objective" in refine.degeneracy(replace(clean, objective=float("nan")), DEFAULT_EST)


# --- E4: the fit driver (T8, T9) -------------------------------------------------------------


def fits_in_order(panel: PanelArrays, spec: ModelSpec, est: object) -> list[em.FitResult]:
    """K = 1 up to spec.K, each with the previous fit for its split candidates (SPEC 6.3)."""
    fits: list[em.FitResult] = []
    for k in range(1, spec.K + 1):
        spec_k = replace(spec, K=k)
        key = key_for(est.seed, INIT, k, 0, 0)
        fits.append(em.fit(panel, spec_k, est, key, previous=fits[-1] if fits else None))
    return fits


def best_permutation(states: np.ndarray, gamma: np.ndarray) -> tuple[np.ndarray, float]:
    k = gamma.shape[1]
    perms = [np.array(p) for p in itertools.permutations(range(k))]
    scores = [np.mean(gamma[:, p].argmax(axis=1) == states) for p in perms]
    i = int(np.argmax(scores))
    return perms[i], float(scores[i])


@pytest.mark.slow
def test_a_k2_fit_recovers_the_simulated_model() -> None:  # T8
    spec = ModelSpec(K=2, N=3, F=2)
    truth = random_params(spec, seed=118)
    f, y, states = simulate.simulate(truth, spec, 3000, key_for(118, TEST, 1))
    fit = fits_in_order(panel_of(f, y), spec, DEFAULT_EST)[-1]
    perm, accuracy = best_permutation(np.asarray(states), np.asarray(fit.posterior.gamma))
    assert accuracy >= 0.95
    loadings = np.asarray(fit.params.B)[perm, 1:, :] - np.asarray(truth.B)[:, 1:, :]
    assert np.max(np.abs(loadings)) <= 0.15
    diagonal = np.diagonal(np.asarray(fit.params.A)[np.ix_(perm, perm)])
    assert np.max(np.abs(diagonal - np.diagonal(np.asarray(truth.A)))) <= 0.02
    assert fit.certificate.certified, fit.certificate.reason


def test_the_fit_is_deterministic_and_ordered() -> None:  # T9, SPEC 6.10
    spec = ModelSpec(K=2, N=3, F=2)
    f, y, _ = simulated(spec, 400, 119)
    est = replace(DEFAULT_EST, n_short=4, n_long=2, min_best_hits=1)
    one = fits_in_order(panel_of(f, y), spec, est)
    two = fits_in_order(panel_of(f, y), spec, est)
    for a, b in zip(one, two, strict=True):
        assert a.objective == b.objective
        for field in a.params._fields:
            assert np.array_equal(
                np.asarray(getattr(a.params, field)), np.asarray(getattr(b.params, field))
            )
    fit = one[-1]
    variance = np.asarray(fit.params.sigma_f)[:, 0, 0] * (lambda nu: nu / (nu - 2))(
        np.asarray(fit.params.nu_f)
    )
    assert variance[0] < variance[1]  # regime 0 has the lowest market variance
    for name in ("iterations", "restarts", "best_hits", "reliable", "escalated", "n_degenerate"):
        assert name in fit.diagnostics
    assert fit.diagnostics["restarts"] == 4 and not fit.diagnostics["escalated"]
    assert one[0].diagnostics["reliable"] and one[0].diagnostics["restarts"] == 1


def test_too_few_best_hits_trigger_one_escalation_round() -> None:  # SPEC 6.3 step 8
    spec = ModelSpec(K=2, N=3, F=2)
    f, y, _ = simulated(spec, 400, 120)
    est = replace(DEFAULT_EST, n_short=4, n_long=2, min_best_hits=5)
    fit = em.fit(panel_of(f, y), spec, est, key_for(1, INIT, 2, 0, 0))
    assert fit.diagnostics["escalated"] and fit.diagnostics["restarts"] == 4 + 8
    hits = fit.diagnostics["best_hits"]
    assert hits <= 6 and fit.diagnostics["reliable"] == (hits >= 5)


# --- E5: golden fits (T43) -------------------------------------------------------------------


@pytest.mark.parametrize("link", GOLDEN_LINKS)
def test_the_golden_fits_are_reproduced(link: str) -> None:  # T43
    stored = json.loads((GOLDEN / f"fit_{link}.json").read_text(encoding="utf-8"))
    fit = golden_fit(golden_panel(link), link)
    assert fit.spec.name == stored["model"] and coordinate_names(fit.spec) == stored["names"]
    assert fit.certificate.certified and stored["certified"]
    eta = np.asarray(to_unconstrained(fit.params, fit.spec))
    assert np.max(np.abs(eta - np.asarray(stored["eta"]))) <= 1e-7


def test_the_blocked_hessian_equals_jax_hessian() -> None:  # SPEC 7.1, memory bound
    spec = ModelSpec(K=2, N=3, F=2, scale_link="shared")
    params = random_params(spec, seed=125)
    f, y, _ = simulated(spec, 200, 125)
    fit = em.fit_result(params, f, y, jnp.ones(200), spec, None, {"n_days": 200})
    eta = np.asarray(to_unconstrained(params, spec))
    free = np.array([i for i in range(eta.size) if i % 5 != 3])  # some coordinates held fixed
    blocked = refine.Objective(fit, panel_of(f, y), None).information(eta, free)

    def objective(e: jnp.ndarray) -> jnp.ndarray:
        return likelihood.objective(from_unconstrained(e, spec), f, y, spec, None)

    dense = -np.asarray(jax.hessian(objective)(jnp.asarray(eta)))[np.ix_(free, free)]
    assert np.allclose(blocked, 0.5 * (dense + dense.T), rtol=1e-10, atol=1e-10)
