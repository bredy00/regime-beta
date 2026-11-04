"""Core numerics: linear algebra (C1), Student-t pieces (T4, T6, T30), the HMM recursion
(T1 to T3, T14, T15) and test statistics (T23, T24)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from regime_beta.core import linalg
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
