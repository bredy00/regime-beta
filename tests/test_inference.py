"""Estimation: E-step and M-step (T5, T7, T22), the EM loop and start candidates, refinement
and certificate (T18, T32), the fit driver (T8, T9) and golden fits (T43)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from helpers import draws, random_params, spd, uniforms
from scipy import optimize

from regime_beta.core.keys import TEST, key_for
from regime_beta.inference import em
from regime_beta.model import simulate
from regime_beta.model.likelihood import PooledScale
from regime_beta.model.spec import ModelSpec


def simulated(spec: ModelSpec, days: int, seed: int) -> tuple[jnp.ndarray, jnp.ndarray, np.ndarray]:
    truth = random_params(spec, seed=seed)
    f, y, s = simulate.simulate(truth, spec, days, key_for(seed, TEST, 1))
    return f, y, np.asarray(s)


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
