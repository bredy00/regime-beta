"""Core numerics: linear algebra (C1), Student-t pieces (T4, T6, T30), the HMM recursion
(T1 to T3, T14, T15) and test statistics (T23, T24)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import stats

from regime_beta.core import linalg, student_t
from regime_beta.core.keys import TEST, key_for


def draws(seed: int, shape: tuple[int, ...], *ids: int) -> np.ndarray:
    return np.asarray(jax.random.normal(key_for(seed, TEST, *ids), shape), dtype=np.float64)


def spd(seed: int, d: int) -> np.ndarray:
    """A well-conditioned symmetric positive definite matrix."""
    a = draws(seed, (d, d))
    return a @ a.T + d * np.eye(d)


# --- C1: linear algebra ----------------------------------------------------------------------


def test_cholesky_factor_and_clear_error() -> None:
    s = spd(1, 5)
    low = np.asarray(linalg.cholesky(jnp.asarray(s)))
    assert np.allclose(low @ low.T, s, atol=1e-12) and np.allclose(low, np.tril(low))
    with pytest.raises(ValueError, match="positive definite"):
        linalg.cholesky(jnp.asarray(-s))
    jitted = jax.jit(linalg.cholesky)(jnp.asarray(-s))  # traced: no exception, NaNs instead
    assert not np.isfinite(np.asarray(jitted)).all()


def test_logdet_and_mahalanobis() -> None:
    s = spd(2, 4)
    low = linalg.cholesky(jnp.asarray(s))
    assert float(linalg.logdet_from_chol(low)) == pytest.approx(np.linalg.slogdet(s)[1], abs=1e-12)
    e = draws(2, (7, 4), 1)
    expected = np.einsum("ti,ij,tj->t", e, np.linalg.inv(s), e)
    assert np.allclose(np.asarray(linalg.mahalanobis_sq(jnp.asarray(e), low)), expected, rtol=1e-12)
    batch = jnp.stack([low, 2 * low])
    assert np.allclose(np.asarray(linalg.logdet_from_chol(batch))[1], np.linalg.slogdet(4 * s)[1])


def test_tril_vector_round_trip() -> None:
    d = 4
    low = np.asarray(linalg.cholesky(jnp.asarray(spd(3, d))))
    v = np.asarray(linalg.tril_to_vec(jnp.asarray(low)))
    rows, cols = np.tril_indices(d)
    expected = low[rows, cols].copy()
    expected[rows == cols] = np.log(np.diag(low))
    assert v.shape == (d * (d + 1) // 2,) and np.allclose(v, expected, atol=0)
    back = np.asarray(linalg.vec_to_tril(jnp.asarray(v), d))
    assert np.allclose(back, low, rtol=1e-12, atol=1e-14) and np.allclose(back, np.tril(back))


def test_weakest_direction_and_condition_number() -> None:
    s = spd(4, 6)
    value, vector = linalg.weakest_direction(jnp.asarray(s))
    w, v = np.linalg.eigh(s)
    assert float(value) == pytest.approx(w[0], rel=1e-12)
    assert abs(abs(float(np.asarray(vector) @ v[:, 0])) - 1) < 1e-10
    assert float(linalg.condition_number(jnp.asarray(s))) == pytest.approx(
        np.linalg.cond(s), rel=1e-10
    )
    assert np.isinf(float(linalg.condition_number(jnp.asarray(np.diag([1.0, 0.0, 2.0])))))


def test_linalg_jit_compiles() -> None:
    s = jnp.asarray(spd(5, 3))
    low = jax.jit(linalg.cholesky)(s)
    jax.jit(linalg.logdet_from_chol)(low)
    jax.jit(linalg.mahalanobis_sq)(jnp.ones((4, 3)), low)
    v = jax.jit(linalg.tril_to_vec)(low)
    jax.jit(linalg.vec_to_tril, static_argnums=1)(v, 3)
    jax.jit(linalg.weakest_direction)(s)
    jax.jit(linalg.condition_number)(s)


# --- C2: Student-t pieces (T4, T6, T30) ---------------------------------------------------------


def test_t_and_gauss_logpdf_match_scipy() -> None:  # T4
    d, nu = 5, 4.5
    s = spd(10, d)
    e = draws(10, (12, d), 1)
    low = linalg.cholesky(jnp.asarray(s))
    lp, delta = student_t.logpdf_t(jnp.asarray(e), low, jnp.asarray(nu))
    ref = stats.multivariate_t(loc=np.zeros(d), shape=s, df=nu).logpdf(e)
    assert np.allclose(np.asarray(lp), ref, rtol=1e-12, atol=1e-10)
    expected_delta = np.einsum("ti,ij,tj->t", e, np.linalg.inv(s), e)
    assert np.allclose(np.asarray(delta), expected_delta, rtol=1e-12)
    lg, _ = student_t.logpdf_gauss(jnp.asarray(e), low)
    gauss = stats.multivariate_normal(mean=np.zeros(d), cov=s).logpdf(e)
    assert np.allclose(np.asarray(lg), gauss, rtol=1e-12, atol=1e-10)


def test_shared_scale_density_equals_the_joint_t() -> None:  # T30
    n_f, n_y, nu = 3, 4, 6.0
    s_f, s_e = spd(11, n_f), spd(12, n_y)
    f = draws(11, (9, n_f), 1)
    e = draws(12, (9, n_y), 1)  # e = y - B'x, the asset block's centred rows
    a, delta_f = student_t.logpdf_t(jnp.asarray(f), linalg.cholesky(jnp.asarray(s_f)), nu)
    c, _ = student_t.logpdf_t_conditional(
        jnp.asarray(e), linalg.cholesky(jnp.asarray(s_e)), nu, delta_f, n_f
    )
    shape = np.block([[s_f, np.zeros((n_f, n_y))], [np.zeros((n_y, n_f)), s_e]])
    joint = stats.multivariate_t(loc=np.zeros(n_f + n_y), shape=shape, df=nu).logpdf(
        np.hstack([f, e])
    )
    assert np.allclose(np.asarray(a + c), joint, rtol=0, atol=1e-10)


def test_t_weights() -> None:
    delta = jnp.asarray([0.0, 2.0, 10.0])
    assert np.allclose(np.asarray(student_t.t_weights(delta, 4.0, 3)), [7 / 4, 7 / 6, 7 / 14])


def test_nu_update_stops_at_the_bounds() -> None:
    n, d = 200, 5
    ones = jnp.ones(n)
    # Gaussian-looking weights move nu up by d per step until the upper bound
    assert float(
        student_t.update_nu(ones, ones, jnp.asarray(10.0), d, (2.01, 200.0))
    ) == pytest.approx(15.0, abs=1e-9)
    assert float(student_t.update_nu(ones, ones, jnp.asarray(198.0), d, (2.01, 200.0))) == 200.0
    tiny = jnp.full(n, 1e-6)  # extreme tails push nu to the lower bound
    assert float(student_t.update_nu(ones, tiny, jnp.asarray(3.0), d, (2.01, 200.0))) == 2.01
    gaps = jnp.where(jnp.arange(n) < n // 2, 1.0, 0.0)  # weightless days never count, even NaN ones
    nan_u = jnp.where(gaps > 0, ones, jnp.nan)
    assert float(
        student_t.update_nu(gaps, nan_u, jnp.asarray(10.0), d, (2.01, 200.0))
    ) == pytest.approx(15.0, abs=1e-9)


def test_nu_recovery() -> None:  # T6
    d, nu_true, n = 5, 5.0, 20_000
    k1, k2 = jax.random.split(key_for(13, TEST, 1))
    z = jax.random.normal(k1, (n, d))
    tau = jax.random.gamma(k2, nu_true / 2, (n,)) / (nu_true / 2)
    x = np.asarray(z / jnp.sqrt(tau)[:, None], dtype=np.float64)
    mu, cov, nu = x.mean(axis=0), np.cov(x.T), 10.0
    update = jax.jit(student_t.update_nu, static_argnums=(3, 4))
    for _ in range(300):
        delta = linalg.mahalanobis_sq(jnp.asarray(x - mu), linalg.cholesky(jnp.asarray(cov)))
        u = np.asarray(student_t.t_weights(delta, nu, d))
        mu = (u[:, None] * x).sum(axis=0) / u.sum()
        r = x - mu
        cov = (u[:, None] * r).T @ r / n
        nu = float(update(jnp.ones(n), jnp.asarray(u), jnp.asarray(nu), d, (2.01, 200.0)))
    assert abs(nu - nu_true) < 0.5


def test_student_t_jit_compiles() -> None:
    low = linalg.cholesky(jnp.asarray(spd(14, 3)))
    e = jnp.ones((4, 3))
    jax.jit(student_t.logpdf_t)(e, low, 5.0)
    jax.jit(student_t.logpdf_gauss)(e, low)
    jax.jit(student_t.logpdf_t_conditional, static_argnums=4)(e, low, 5.0, jnp.ones(4), 2)
    jax.jit(student_t.t_weights, static_argnums=2)(jnp.ones(4), 5.0, 3)
