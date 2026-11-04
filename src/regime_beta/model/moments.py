"""Derived quantities of SPEC section 5: covariances, betas, moments, contrasts, durations."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from regime_beta.model.params import Params, stationary_distribution
from regime_beta.model.spec import ModelSpec


class StaticMoments(NamedTuple):
    mean_f: jax.Array  # (F,)
    mean_y: jax.Array  # (N,)
    cov_f: jax.Array  # (F, F)
    cov_yf: jax.Array  # (N, F)
    capm_beta: jax.Array  # (N,) implied static CAPM beta
    loadings: jax.Array  # (N, F) implied static loadings


def _t_factor(nu: jax.Array) -> jax.Array:
    return (nu / (nu - 2.0))[:, None, None]


def covariances(params: Params, spec: ModelSpec) -> tuple[jax.Array, jax.Array]:
    """V_f[k] = sigma_f[k] nu/(nu - 2) and V_e[k] likewise, with the common nu under a shared
    scale (Gaussian: the scales) (SPEC 5). PLAN M4.

    V_f is empty without the factor block; use factor_moments for SPEC 5.9 instead."""
    if spec.tails == "gaussian":
        return params.sigma_f, params.sigma_e
    v_e = params.sigma_e * _t_factor(params.nu_e)
    if not spec.factor_block:
        return params.sigma_f, v_e
    nu_f = params.nu_f if spec.scale_link == "independent" else params.nu_e
    return params.sigma_f * _t_factor(nu_f), v_e


def factor_moments(
    gamma: jax.Array, F: jax.Array, mask: jax.Array | None = None
) -> tuple[jax.Array, jax.Array]:
    """gamma-weighted regime factor means and covariances of SPEC 5.9, for the beta-only
    ablation: fbar_k = sum_t gamma_t(k) f_t / n_k and V_f[k] = sum_t gamma_t(k) (f_t - fbar_k)
    (f_t - fbar_k)' / n_k, over the sample's days."""
    if mask is not None:
        keep = mask > 0
        gamma = jnp.where(keep[:, None], gamma, 0.0)
        F = jnp.where(keep[:, None], F, 0.0)
    n_k = jnp.sum(gamma, axis=0)
    mean = (gamma.T @ F) / n_k[:, None]
    centred = F[None] - mean[:, None, :]
    cov = jnp.einsum("tk,kti,ktj->kij", gamma, centred, centred) / n_k[:, None, None]
    return mean, cov


def _factor_cov(params: Params, spec: ModelSpec, v_f: jax.Array | None) -> jax.Array:
    if v_f is not None:
        return v_f
    if not spec.factor_block:
        raise ValueError("without the factor block, pass V_f from factor_moments (SPEC 5.9)")
    return covariances(params, spec)[0]


def capm_beta(params: Params, spec: ModelSpec, V_f: jax.Array | None = None) -> jax.Array:
    """CAPM-implied regime betas, shape (K, N) (SPEC 5.2). PLAN M4.

    (Bl_k' V_f[k])[i, Mkt] / V_f[k][Mkt, Mkt]; the nu factor cancels."""
    v_f = _factor_cov(params, spec, V_f)
    loadings = params.B[:, 1:, :]
    cov_yf = jnp.einsum("kfn,kfg->kng", loadings, v_f)
    return cov_yf[:, :, 0] / v_f[:, 0, 0][:, None]


def regime_cov_y(params: Params, spec: ModelSpec, V_f: jax.Array | None = None) -> jax.Array:
    """Cov(y | k) = Bl' V_f Bl + V_e, shape (K, N, N) (SPEC 5.3). PLAN M4."""
    v_f = _factor_cov(params, spec, V_f)
    v_e = covariances(params, spec)[1]
    loadings = params.B[:, 1:, :]
    return jnp.einsum("kfn,kfg,kgm->knm", loadings, v_f, loadings) + v_e


def static_moments(
    params: Params,
    spec: ModelSpec,
    mu: jax.Array | None = None,
    V_f: jax.Array | None = None,
) -> StaticMoments:
    """Mixture moments under the stationary distribution (SPEC 5.4). PLAN M4, test T21.

    Without the factor block pass the regime factor means and covariances of SPEC 5.9."""
    p = stationary_distribution(params.A)
    v_f = _factor_cov(params, spec, V_f)
    mu = params.mu if mu is None else mu
    alpha, loadings = params.B[:, 0, :], params.B[:, 1:, :]
    mean_y_k = alpha + jnp.einsum("kfn,kf->kn", loadings, mu)
    mean_f = p @ mu
    mean_y = p @ mean_y_k
    cov_f = jnp.einsum("k,kij->ij", p, v_f + mu[:, :, None] * mu[:, None, :]) - jnp.outer(
        mean_f, mean_f
    )
    within = jnp.einsum("kfn,kfg->kng", loadings, v_f) + mean_y_k[:, :, None] * mu[:, None, :]
    cov_yf = jnp.einsum("k,kng->ng", p, within) - jnp.outer(mean_y, mean_f)
    return StaticMoments(
        mean_f=mean_f,
        mean_y=mean_y,
        cov_f=cov_f,
        cov_yf=cov_yf,
        capm_beta=cov_yf[:, 0] / cov_f[0, 0],
        loadings=jnp.linalg.solve(cov_f, cov_yf.T).T,
    )


def contrast(values: jax.Array) -> jax.Array:
    """Top minus bottom market-variance regime (last minus first ordered regime) along axis 0,
    defined by rank, not by name (SPEC 5.5). PLAN M4."""
    return values[-1] - values[0]


def durations(params: Params) -> jax.Array:
    """Expected durations 1 / (1 - A[k, k]) in trading days (SPEC 5.8). PLAN M4."""
    return 1.0 / (1.0 - jnp.diagonal(params.A))
