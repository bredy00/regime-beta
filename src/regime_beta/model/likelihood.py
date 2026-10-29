"""Emission densities, the prediction-error decomposition and the penalised objective
(SPEC 4.2, 4.4, 6.1, 9.3).

predictive_logdens is the central interface of the framework: every model of every stage
returns its per-day predictive log-densities, from which the log-likelihood, the robust
standard errors (SPEC 7.2) and the forecast comparisons (SPEC 8.5) all follow.
"""

from __future__ import annotations

from typing import NamedTuple

import jax

from regime_beta.core.hmm import Posterior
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

    sigma_f: jax.Array  # (F, F)
    sigma_e: jax.Array  # (N, N)


def emission_logdens(params: Params, F: jax.Array, Y: jax.Array, spec: ModelSpec) -> Emissions:
    """Both blocks for every regime and day, for either scale link. PLAN M3."""
    raise NotImplementedError("model.likelihood.emission_logdens (PLAN M3)")


def posterior(
    params: Params, F: jax.Array, Y: jax.Array, spec: ModelSpec, mask: jax.Array | None = None
) -> Posterior:
    """Uniform pi, then core.hmm.posterior on the two blocks. mask (T,) of 0/1 marks the days
    of the sample; masked days get zero emission log-density (SPEC 6.4). PLAN M3."""
    raise NotImplementedError("model.likelihood.posterior (PLAN M3)")


def predictive_logdens(
    params: Params, F: jax.Array, Y: jax.Array, spec: ModelSpec, mask: jax.Array | None = None
) -> Predictive:
    """Per-day joint and conditional predictive log-densities (zero on masked days); their
    sums over days are the log-likelihoods. Differentiable in params. PLAN M3, T3, T14, T28."""
    raise NotImplementedError("model.likelihood.predictive_logdens (PLAN M3)")


def penalty(params: Params, spec: ModelSpec, sigma0: PooledScale | None) -> jax.Array:
    """Ridge and shrinkage-prior terms of SPEC 4.4 (sigma0 unused when m = 0). PLAN M3."""
    raise NotImplementedError("model.likelihood.penalty (PLAN M3)")


def objective(
    params: Params,
    F: jax.Array,
    Y: jax.Array,
    spec: ModelSpec,
    sigma0: PooledScale | None,
    mask: jax.Array | None = None,
) -> jax.Array:
    """Penalised objective O(theta) of SPEC 4.4 over the masked sample. PLAN M3, test T17."""
    raise NotImplementedError("model.likelihood.objective (PLAN M3)")
