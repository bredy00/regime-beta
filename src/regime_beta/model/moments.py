"""Derived quantities of SPEC section 5: covariances, betas, moments, contrasts, durations."""

from __future__ import annotations

from typing import NamedTuple

import jax

from regime_beta.model.params import Params
from regime_beta.model.spec import ModelSpec


class StaticMoments(NamedTuple):
    mean_f: jax.Array  # (F,)
    mean_y: jax.Array  # (N,)
    cov_f: jax.Array  # (F, F)
    cov_yf: jax.Array  # (N, F)
    capm_beta: jax.Array  # (N,) implied static CAPM beta
    loadings: jax.Array  # (N, F) implied static loadings


def covariances(params: Params, spec: ModelSpec) -> tuple[jax.Array, jax.Array]:
    """V_f[k] = sigma_f[k] nu/(nu - 2) and V_e[k] likewise, with the common nu under a shared
    scale (Gaussian: the scales) (SPEC 5). PLAN M4."""
    raise NotImplementedError("model.moments.covariances (PLAN M4)")


def capm_beta(params: Params, spec: ModelSpec) -> jax.Array:
    """CAPM-implied regime betas, shape (K, N) (SPEC 5.2). PLAN M4."""
    raise NotImplementedError("model.moments.capm_beta (PLAN M4)")


def regime_cov_y(params: Params, spec: ModelSpec) -> jax.Array:
    """Cov(y | k) = Bl' V_f Bl + V_e, shape (K, N, N) (SPEC 5.3). PLAN M4."""
    raise NotImplementedError("model.moments.regime_cov_y (PLAN M4)")


def static_moments(params: Params, spec: ModelSpec) -> StaticMoments:
    """Mixture moments under the stationary distribution (SPEC 5.4). PLAN M4, test T21."""
    raise NotImplementedError("model.moments.static_moments (PLAN M4)")


def contrast(values: jax.Array) -> jax.Array:
    """Top minus bottom market-variance regime (last minus first ordered regime) along axis 0,
    defined by rank, not by name (SPEC 5.5). PLAN M4."""
    raise NotImplementedError("model.moments.contrast (PLAN M4)")


def durations(params: Params) -> jax.Array:
    """Expected durations 1 / (1 - A[k, k]) in trading days (SPEC 5.8). PLAN M4."""
    raise NotImplementedError("model.moments.durations (PLAN M4)")
