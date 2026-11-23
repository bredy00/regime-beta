"""Emission densities, the prediction-error decomposition and the penalised objective
(SPEC 4.2, 4.4, 6.1, 9.3).

predictive_logdens is the central interface of the framework: every model of every stage
returns its per-day predictive log-densities, from which the log-likelihood, the robust
standard errors (SPEC 7.2) and the forecast comparisons (SPEC 8.5) all follow.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.scipy.linalg import solve_triangular

from regime_beta.core import hmm
from regime_beta.core.hmm import Posterior
from regime_beta.core.linalg import cholesky, logdet_from_chol
from regime_beta.core.student_t import (
    logpdf_gauss,
    logpdf_t,
    logpdf_t_conditional,
    t_weights,
)
from regime_beta.model.params import Params
from regime_beta.model.spec import ModelSpec


class Emissions(NamedTuple):
    a: jax.Array  # (T, K) factor-block log-density, zeros when the block is off
    c: jax.Array  # (T, K) asset-block log-density given f (conditional t under a shared scale)
    u_f: jax.Array  # (T, K) factor-block t-weights (equal to u_e under a shared scale)
    u_e: jax.Array  # (T, K) asset-block t-weights
    delta_f: jax.Array  # (T, K) squared Mahalanobis distances
    delta_e: jax.Array  # (T, K)


class Predictive(NamedTuple):
    joint: jax.Array  # (T,) JS_t = log p(f_t, y_t | I_t-1)
    conditional: jax.Array  # (T,) CS_t = log p(y_t | f_t, I_t-1)


class PooledScale(NamedTuple):
    """Sigma_0 of SPEC 4.4: the scale matrices of the K = 1 fit on the same sample."""

    sigma_f: jax.Array  # (F, F); the empty field of Params without the factor block
    sigma_e: jax.Array  # (N, N)


def pooled_scale(params: Params, spec: ModelSpec) -> PooledScale:
    """Sigma_0 from the parameters of a K = 1 fit. Without the factor block sigma_f stays the
    empty field it is in every Params of that configuration; the penalty never reads it."""
    if spec.K != 1:
        raise ValueError(f"Sigma_0 comes from the K = 1 fit, not from K = {spec.K} (SPEC 4.4)")
    sigma_f = params.sigma_f[0] if spec.factor_block else params.sigma_f
    return PooledScale(sigma_f=sigma_f, sigma_e=params.sigma_e[0])


def design(F: jax.Array) -> jax.Array:
    """x_t = (1, f_t): the regressors of the asset block, shape (T, F + 1)."""
    return jnp.concatenate([jnp.ones((F.shape[0], 1), dtype=F.dtype), F], axis=1)


def emission_logdens(params: Params, F: jax.Array, Y: jax.Array, spec: ModelSpec) -> Emissions:
    """Both blocks for every regime and day, for either scale link. PLAN M3."""
    k, n_f, n_y = spec.K, spec.F, spec.N
    days = F.shape[0]
    E_e = Y[None] - jnp.einsum("tr,krn->ktn", design(F), params.B)
    L_e = cholesky(params.sigma_e)
    ones = jnp.ones((k, days), dtype=F.dtype)
    if spec.factor_block:
        E_f = F[None] - params.mu[:, None, :]
        L_f = cholesky(params.sigma_f)
        if spec.tails == "gaussian":
            a, d_f = jax.vmap(logpdf_gauss)(E_f, L_f)
            u_f = ones
        else:
            nu_f = params.nu_f if spec.scale_link == "independent" else params.nu_e
            a, d_f = jax.vmap(logpdf_t)(E_f, L_f, nu_f)
            u_f = t_weights(d_f, nu_f[:, None], n_f)
    else:
        a, d_f, u_f = jnp.zeros((k, days), dtype=F.dtype), jnp.zeros((k, days), F.dtype), ones
    if spec.tails == "gaussian":
        c, d_e = jax.vmap(logpdf_gauss)(E_e, L_e)
        u_e = ones
    elif spec.scale_link == "independent":
        c, d_e = jax.vmap(logpdf_t)(E_e, L_e, params.nu_e)
        u_e = t_weights(d_e, params.nu_e[:, None], n_y)
    else:
        conditional = jax.vmap(logpdf_t_conditional, in_axes=(0, 0, 0, 0, None))
        c, d_e = conditional(E_e, L_e, params.nu_e, d_f, n_f)
        u_e = t_weights(d_f + d_e, params.nu_e[:, None], n_f + n_y)
        u_f = u_e
    return Emissions(a=a.T, c=c.T, u_f=u_f.T, u_e=u_e.T, delta_f=d_f.T, delta_e=d_e.T)


def masked_data(
    F: jax.Array, Y: jax.Array, mask: jax.Array | None
) -> tuple[jax.Array, jax.Array, jax.Array | None]:
    """Replace masked rows of F and Y by zeros before any arithmetic (SPEC 6.4): with where,
    never by multiplication, because 0 times inf is NaN."""
    if mask is None:
        return F, Y, None
    keep = mask > 0
    return jnp.where(keep[:, None], F, 0.0), jnp.where(keep[:, None], Y, 0.0), keep


def posterior(
    params: Params, F: jax.Array, Y: jax.Array, spec: ModelSpec, mask: jax.Array | None = None
) -> Posterior:
    """Uniform pi, then core.hmm.posterior on the two blocks. mask (T,) of 0/1 marks the days
    of the sample; masked days get zero emission log-density (SPEC 6.4). PLAN M3."""
    F, Y, keep = masked_data(F, Y, mask)
    em = emission_logdens(params, F, Y, spec)
    a, c = em.a, em.c
    if keep is not None:
        a = jnp.where(keep[:, None], a, 0.0)
        c = jnp.where(keep[:, None], c, 0.0)
    pi = jnp.full(spec.K, 1.0 / spec.K, dtype=F.dtype)
    return hmm.posterior(pi, params.A, a, c, keep)


def smoothed_gamma(params: Params, F: jax.Array, Y: jax.Array, spec: ModelSpec) -> jax.Array:
    """Smoothed regime probabilities (T, K) with uniform pi by the log-space pass of
    core.hmm.log_smoother: for parameters evaluated on data they were not fitted to, such as
    a bootstrap replicate on the original panel (SPEC 7.5)."""
    em = emission_logdens(params, F, Y, spec)
    pi = jnp.full(spec.K, 1.0 / spec.K, dtype=F.dtype)
    return hmm.log_smoother(pi, params.A, em.a + em.c)


def predictive_logdens(
    params: Params, F: jax.Array, Y: jax.Array, spec: ModelSpec, mask: jax.Array | None = None
) -> Predictive:
    """Per-day joint and conditional predictive log-densities (zero on masked days); their
    sums over days are the log-likelihoods. Differentiable in params. PLAN M3, T3, T14, T28."""
    post = posterior(params, F, Y, spec, mask)
    return Predictive(joint=post.joint_score, conditional=post.cond_score)


def _block_penalty(
    sigma: jax.Array, sigma0: jax.Array | None, ridge: float, prior_days: float
) -> jax.Array:
    """lambda/2 tr(S^-1) + m/2 (log|S| + tr(S0 S^-1)) summed over regimes, by triangular
    solves: tr(S^-1) = ||L^-1||_F^2 and tr(S0 S^-1) = ||L^-1 L0||_F^2."""
    low = cholesky(sigma)
    eye = jnp.eye(sigma.shape[-1], dtype=sigma.dtype)
    inv_low = jax.vmap(lambda lk: solve_triangular(lk, eye, lower=True))(low)
    total = 0.5 * ridge * jnp.sum(inv_low**2)
    if prior_days > 0:
        low0 = cholesky(sigma0)
        scaled = jax.vmap(lambda lk: solve_triangular(lk, low0, lower=True))(low)
        total = total + 0.5 * prior_days * jnp.sum(
            logdet_from_chol(low) + jnp.sum(scaled**2, axis=(1, 2))
        )
    return total


def penalty(params: Params, spec: ModelSpec, sigma0: PooledScale | None) -> jax.Array:
    """Ridge and shrinkage-prior terms of SPEC 4.4 (sigma0 unused when m = 0). PLAN M3."""
    prior_days = spec.cov_prior_days if spec.K > 1 else 0.0
    if prior_days > 0 and sigma0 is None:
        raise ValueError("cov_prior_days > 0 needs the pooled K = 1 scales (sigma0)")
    total = _block_penalty(
        params.sigma_e, sigma0.sigma_e if sigma0 else None, spec.ridge, prior_days
    )
    if spec.factor_block:
        total = total + _block_penalty(
            params.sigma_f, sigma0.sigma_f if sigma0 else None, spec.ridge, prior_days
        )
    return total


def objective(
    params: Params,
    F: jax.Array,
    Y: jax.Array,
    spec: ModelSpec,
    sigma0: PooledScale | None,
    mask: jax.Array | None = None,
) -> jax.Array:
    """Penalised objective O(theta) of SPEC 4.4 over the masked sample. PLAN M3, test T17."""
    return posterior(params, F, Y, spec, mask).loglik - penalty(params, spec, sigma0)
