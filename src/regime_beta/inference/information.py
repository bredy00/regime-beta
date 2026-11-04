"""Observed information, delta method and conditional standard errors (SPEC 7.1, 7.3, 7.6)."""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy import linalg

from regime_beta.core.arrays import PanelArrays
from regime_beta.inference.em import FitResult, day_mask
from regime_beta.inference.refine import Objective
from regime_beta.model.likelihood import (
    PooledScale,
    design,
    emission_logdens,
    masked_data,
)
from regime_beta.model.params import Params, from_unconstrained, n_params, to_unconstrained


class Information(NamedTuple):
    eta: jax.Array  # free unconstrained coordinates at the optimum
    info: jax.Array  # -d2 O / d eta2 on the free coordinates
    cov_obs: jax.Array | None  # inverse of the observed information; None if not PD
    cov_rob: jax.Array | None  # sandwich of SPEC 7.2; None if not computed
    eig_min: float
    eig_max: float
    positive_definite: bool


def free_index(fit: FitResult) -> np.ndarray:
    """Indices of the free coordinates of the full unconstrained vector."""
    if fit.free is None:
        return np.arange(n_params(fit.spec))
    return np.flatnonzero(fit.free.mask)


def params_of(fit: FitResult) -> Callable[[jax.Array], Params]:
    """Parameters as a function of the free coordinates, the fixed ones held at the fit's
    values (SPEC 6.5). Differentiable, for the delta method."""
    full = to_unconstrained(fit.params, fit.spec)
    idx = jnp.asarray(free_index(fit))
    spec = fit.spec

    def params(eta_free: jax.Array) -> Params:
        return from_unconstrained(full.at[idx].set(eta_free), spec)

    return params


def observed_information(
    fit: FitResult, panel: PanelArrays, sigma0: PooledScale | None
) -> Information:
    """-d2 O / d eta2 on fit.free by jax.hessian, symmetrised and inverted by Cholesky
    (SPEC 7.1). PLAN I1."""
    idx = free_index(fit)
    eta = np.asarray(to_unconstrained(fit.params, fit.spec))
    info = Objective(fit, panel, sigma0).information(eta, idx)
    eig = np.linalg.eigvalsh(info) if idx.size else np.array([np.nan])
    cov_obs = None
    if np.isfinite(info).all() and idx.size:
        try:
            factor = linalg.cho_factor(info, lower=True)
            cov_obs = linalg.cho_solve(factor, np.eye(idx.size))
            cov_obs = 0.5 * (cov_obs + cov_obs.T)
        except linalg.LinAlgError:
            cov_obs = None
    return Information(
        eta=jnp.asarray(eta[idx]),
        info=jnp.asarray(info),
        cov_obs=None if cov_obs is None else jnp.asarray(cov_obs),
        cov_rob=None,
        eig_min=float(eig[0]),
        eig_max=float(eig[-1]),
        positive_definite=cov_obs is not None,
    )


def delta_method(
    g: Callable[[jax.Array], jax.Array], info: Information
) -> tuple[jax.Array, jax.Array, jax.Array | None]:
    """(g(eta_hat), se_obs, se_rob) with Cov(g) = G V G' for V_obs and V_rob (SPEC 7.3).
    PLAN I1.

    g maps the free coordinates to a scalar or an array of quantities (build it with
    params_of); the standard errors have g's shape. se_rob is None without cov_rob."""
    value = g(info.eta)
    jac = jax.jacrev(g)(info.eta)
    G = jnp.reshape(jac, (-1, info.eta.shape[0]))

    def se(cov: jax.Array) -> jax.Array:
        var = jnp.einsum("qi,ij,qj->q", G, cov, G)
        return jnp.reshape(jnp.sqrt(var), jnp.shape(value))

    if info.cov_obs is None:
        raise ValueError("the observed information is not positive definite: no se_obs")
    se_rob = None if info.cov_rob is None else se(info.cov_rob)
    return value, se(info.cov_obs), se_rob


def conditional_se(fit: FitResult, panel: PanelArrays) -> jax.Array:
    """Standard errors of B, shape (K, F + 1, N), treating gamma and u_e as known
    (SPEC 7.6, diagnostic only). PLAN I1.

    Column i of B_k has Cov = Sigma_e[k][i,i] (X' W_k X)^-1 with W_k = diag(gamma_t(k)
    u_e[t,k]) over the sample's days."""
    spec = fit.spec
    mask = day_mask(panel.T, fit.diagnostics.get("n_days"))
    F0, Y0, keep = masked_data(jnp.asarray(panel.F), jnp.asarray(panel.Y), mask)
    u_e = emission_logdens(fit.params, F0, Y0, spec).u_e
    w = jnp.where(keep[:, None], fit.posterior.gamma * u_e, 0.0)
    X = design(F0)

    def regime(w_k: jax.Array, sigma_k: jax.Array) -> jax.Array:
        xtwx = (X * w_k[:, None]).T @ X
        factor = jax.scipy.linalg.cho_factor(xtwx, lower=True)
        inv_diag = jnp.diagonal(jax.scipy.linalg.cho_solve(factor, jnp.eye(X.shape[1])))
        return jnp.sqrt(inv_diag[:, None] * jnp.diagonal(sigma_k)[None, :])

    return jax.vmap(regime, in_axes=(1, 0))(w, fit.params.sigma_e)
