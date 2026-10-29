"""Cholesky-based linear algebra (SPEC 4.5, 6.1). No explicit inverses."""

from __future__ import annotations

import jax


def cholesky(S: jax.Array) -> jax.Array:
    """Lower Cholesky factor of a symmetric positive definite matrix. PLAN C1."""
    raise NotImplementedError("core.linalg.cholesky (PLAN C1)")


def logdet_from_chol(L: jax.Array) -> jax.Array:
    """log|S| = 2 sum log diag(L). PLAN C1."""
    raise NotImplementedError("core.linalg.logdet_from_chol (PLAN C1)")


def mahalanobis_sq(E: jax.Array, L: jax.Array) -> jax.Array:
    """Row-wise (e' S^-1 e) for E of shape (T, d), by one triangular solve. PLAN C1."""
    raise NotImplementedError("core.linalg.mahalanobis_sq (PLAN C1)")


def tril_to_vec(L: jax.Array) -> jax.Array:
    """Lower triangle in numpy.tril_indices order, diagonal replaced by its log (SPEC 4.5)."""
    raise NotImplementedError("core.linalg.tril_to_vec (PLAN C1)")


def vec_to_tril(v: jax.Array, d: int) -> jax.Array:
    """Inverse of tril_to_vec: rebuild L with a positive diagonal. PLAN C1."""
    raise NotImplementedError("core.linalg.vec_to_tril (PLAN C1)")


def weakest_direction(H: jax.Array) -> tuple[jax.Array, jax.Array]:
    """(smallest eigenvalue, its unit eigenvector) of a symmetric matrix, for the
    flat-direction rule of SPEC 6.7. PLAN C1."""
    raise NotImplementedError("core.linalg.weakest_direction (PLAN C1)")


def condition_number(S: jax.Array) -> jax.Array:
    """Ratio of the largest to the smallest eigenvalue of a symmetric matrix. PLAN C1."""
    raise NotImplementedError("core.linalg.condition_number (PLAN C1)")
