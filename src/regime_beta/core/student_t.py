"""Multivariate Student-t and Gaussian pieces, including the conditional t of a shared
latent scale (SPEC 4.2, 6.1, 6.2)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax
from jax.scipy.special import digamma, gammaln

from regime_beta.core.linalg import logdet_from_chol, mahalanobis_sq

BISECTION_STEPS = 80


def logpdf_t(E: jax.Array, L: jax.Array, nu: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Student-t log-density of each centred row of E given the scale's Cholesky factor L.

    Returns (logpdf, delta), both of length T. PLAN C2, test T4.
    """
    d = E.shape[-1]
    delta = mahalanobis_sq(E, L)
    lp = (
        gammaln(0.5 * (nu + d))
        - gammaln(0.5 * nu)
        - 0.5 * d * jnp.log(nu * jnp.pi)
        - 0.5 * logdet_from_chol(L)
        - 0.5 * (nu + d) * jnp.log1p(delta / nu)
    )
    return lp, delta


def logpdf_gauss(E: jax.Array, L: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Gaussian log-density of each centred row of E. PLAN C2, test T4."""
    d = E.shape[-1]
    delta = mahalanobis_sq(E, L)
    lp = -0.5 * d * jnp.log(2.0 * jnp.pi) - 0.5 * logdet_from_chol(L) - 0.5 * delta
    return lp, delta


def logpdf_t_conditional(
    E: jax.Array, L: jax.Array, nu: jax.Array, delta_f: jax.Array, F: int
) -> tuple[jax.Array, jax.Array]:
    """Asset block under a shared scale: t_N(0, (nu + delta_f)/(nu + F) Sigma_e, nu + F)
    for centred rows E (SPEC 4.2). Returns (logpdf, delta_e). PLAN C2, test T30."""
    n = E.shape[-1]
    delta_e = mahalanobis_sq(E, L)
    lp = (
        gammaln(0.5 * (nu + F + n))
        - gammaln(0.5 * (nu + F))
        - 0.5 * n * jnp.log((nu + delta_f) * jnp.pi)
        - 0.5 * logdet_from_chol(L)
        - 0.5 * (nu + F + n) * jnp.log1p(delta_e / (nu + delta_f))
    )
    return lp, delta_e


def t_weights(delta: jax.Array, nu: jax.Array, d: int) -> jax.Array:
    """E[tau | data] = (nu + d) / (nu + delta); under a shared scale call it with
    d = F + N and delta = delta_f + delta_e. PLAN C2."""
    return (nu + d) / (nu + delta)


def update_nu(
    gamma_k: jax.Array, u: jax.Array, nu_old: jax.Array, d: int, bounds: tuple[float, float]
) -> jax.Array:
    """Degrees-of-freedom update of SPEC 6.2 by 80-step bisection, clipped to bounds.

    The left side decreases in nu: at or below zero at the lower bound gives the lower bound,
    at or above zero at the upper bound gives the upper bound. Days with zero weight never
    count, even when their t-weight is not finite. PLAN C2, test T6.
    """
    lo, hi = float(bounds[0]), float(bounds[1])
    counted = gamma_k > 0
    safe_u = jnp.where(counted, u, 1.0)
    n_k = jnp.sum(gamma_k)
    half = 0.5 * (nu_old + d)
    const = (
        jnp.sum(jnp.where(counted, gamma_k * (jnp.log(safe_u) - safe_u), 0.0)) / n_k
        + digamma(half)
        - jnp.log(half)
    )

    def score(nu: jax.Array) -> jax.Array:
        return jnp.log(0.5 * nu) + 1.0 - digamma(0.5 * nu) + const

    def step(_: int, bracket: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        a, b = bracket
        mid = 0.5 * (a + b)
        above = score(mid) > 0
        return jnp.where(above, mid, a), jnp.where(above, b, mid)

    a, b = lax.fori_loop(0, BISECTION_STEPS, step, (jnp.asarray(lo), jnp.asarray(hi)))
    root = 0.5 * (a + b)
    lo_a, hi_a = jnp.asarray(lo), jnp.asarray(hi)
    return jnp.where(score(lo_a) <= 0, lo_a, jnp.where(score(hi_a) >= 0, hi_a, root))
