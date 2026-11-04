"""Cholesky-based linear algebra (SPEC 4.5, 6.1). No explicit inverses."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import solve_triangular


def cholesky(S: jax.Array) -> jax.Array:
    """Lower Cholesky factor of a symmetric positive definite matrix. PLAN C1.

    Outside jit a matrix that is not positive definite raises ValueError; inside jit the
    factor holds NaNs instead, which the degeneracy and certificate checks catch."""
    L = jnp.linalg.cholesky(S)
    if not isinstance(L, jax.core.Tracer) and not bool(jnp.all(jnp.isfinite(L))):
        raise ValueError("matrix is not positive definite: its Cholesky factor is not finite")
    return L


def logdet_from_chol(L: jax.Array) -> jax.Array:
    """log|S| = 2 sum log diag(L). PLAN C1."""
    return 2.0 * jnp.sum(jnp.log(jnp.diagonal(L, axis1=-2, axis2=-1)), axis=-1)


def mahalanobis_sq(E: jax.Array, L: jax.Array) -> jax.Array:
    """Row-wise (e' S^-1 e) for E of shape (T, d), by one triangular solve. PLAN C1."""
    Z = solve_triangular(L, E.T, lower=True)
    return jnp.sum(Z * Z, axis=0)


def tril_to_vec(L: jax.Array) -> jax.Array:
    """Lower triangle in numpy.tril_indices order, diagonal replaced by its log (SPEC 4.5)."""
    d = L.shape[-1]
    rows, cols = np.tril_indices(d)
    v = L[..., rows, cols]
    on_diag = jnp.asarray(rows == cols)
    return jnp.where(on_diag, jnp.log(jnp.where(on_diag, v, 1.0)), v)


def vec_to_tril(v: jax.Array, d: int) -> jax.Array:
    """Inverse of tril_to_vec: rebuild L with a positive diagonal. PLAN C1."""
    rows, cols = np.tril_indices(d)
    on_diag = jnp.asarray(rows == cols)
    entries = jnp.where(on_diag, jnp.exp(v), v)
    return jnp.zeros((*v.shape[:-1], d, d), dtype=v.dtype).at[..., rows, cols].set(entries)


def weakest_direction(H: jax.Array) -> tuple[jax.Array, jax.Array]:
    """(smallest eigenvalue, its unit eigenvector) of a symmetric matrix, for the
    flat-direction rule of SPEC 6.7. PLAN C1."""
    w, V = jnp.linalg.eigh(H)
    return w[0], V[:, 0]


def condition_number(S: jax.Array) -> jax.Array:
    """Ratio of the largest to the smallest eigenvalue of a symmetric matrix. PLAN C1.

    Infinite when the smallest eigenvalue is not positive."""
    w = jnp.linalg.eigvalsh(S)
    return jnp.where(w[0] > 0, w[-1] / jnp.where(w[0] > 0, w[0], 1.0), jnp.inf)
