"""Multivariate Student-t and Gaussian pieces, including the conditional t of a shared
latent scale (SPEC 4.2, 6.1, 6.2)."""

from __future__ import annotations

import jax


def logpdf_t(E: jax.Array, L: jax.Array, nu: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Student-t log-density of each centred row of E given the scale's Cholesky factor L.

    Returns (logpdf, delta), both of length T. PLAN C2, test T4.
    """
    raise NotImplementedError("core.student_t.logpdf_t (PLAN C2)")


def logpdf_gauss(E: jax.Array, L: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Gaussian log-density of each centred row of E. PLAN C2, test T4."""
    raise NotImplementedError("core.student_t.logpdf_gauss (PLAN C2)")


def logpdf_t_conditional(
    E: jax.Array, L: jax.Array, nu: jax.Array, delta_f: jax.Array, F: int
) -> tuple[jax.Array, jax.Array]:
    """Asset block under a shared scale: t_N(0, (nu + delta_f)/(nu + F) Sigma_e, nu + F)
    for centred rows E (SPEC 4.2). Returns (logpdf, delta_e). PLAN C2, test T30."""
    raise NotImplementedError("core.student_t.logpdf_t_conditional (PLAN C2)")


def t_weights(delta: jax.Array, nu: jax.Array, d: int) -> jax.Array:
    """E[tau | data] = (nu + d) / (nu + delta); under a shared scale call it with
    d = F + N and delta = delta_f + delta_e. PLAN C2."""
    raise NotImplementedError("core.student_t.t_weights (PLAN C2)")


def update_nu(
    gamma_k: jax.Array, u: jax.Array, nu_old: jax.Array, d: int, bounds: tuple[float, float]
) -> jax.Array:
    """Degrees-of-freedom update of SPEC 6.2 by 80-step bisection, clipped to bounds.

    PLAN C2, test T6.
    """
    raise NotImplementedError("core.student_t.update_nu (PLAN C2)")
