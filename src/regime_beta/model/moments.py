"""Derived quantities of SPEC section 5: covariances, betas, moments, contrasts, durations."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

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


class Quantity(NamedTuple):
    """One row of a model's estimates (SPEC 9.5): regime -1 for static quantities and
    contrasts; ticker and factor hold "a|b" for covariance entries; A[j, k] has regime j and
    factor str(k)."""

    quantity: str
    regime: int
    ticker: str
    factor: str
    scale_flag: bool  # SPEC 7.2: never used for a decision


def _pairs(d: int) -> tuple[np.ndarray, np.ndarray]:
    return np.tril_indices(d)


def quantity_table(
    spec: ModelSpec, factor_names: tuple[str, ...], tickers: tuple[str, ...]
) -> list[Quantity]:
    """Labels of every quantity of SPEC 5 in the order of quantity_values."""
    k_all, f_names, t_names = range(spec.K), factor_names, tickers
    rows: list[Quantity] = []

    def add(
        name: str, regime: int, ticker: str = "", factor: str = "", scale: bool = False
    ) -> None:
        rows.append(Quantity(name, regime, ticker, factor, scale))

    if spec.K > 1:
        for j in k_all:
            for k in k_all:
                add("A", j, factor=str(k))
        for k in k_all:
            add("duration", k)
        for k in k_all:
            add("stationary", k)
    if spec.factor_block:
        for k in k_all:
            for f in f_names:
                add("mu", k, factor=f)
        rows_f, cols_f = _pairs(spec.F)
        for k in k_all:
            for i, j in zip(rows_f, cols_f, strict=True):
                add("sigma_f", k, factor=f"{f_names[i]}|{f_names[j]}", scale=True)
    for name, present in (("nu_f", spec.has_nu_f), ("nu_e", spec.has_nu_e)):
        if present:
            for k in k_all:
                add(name, k, scale=True)
    for k in k_all:
        for t in t_names:
            add("alpha", k, ticker=t)
    for k in k_all:
        for t in t_names:
            for f in f_names:
                add("beta_ff", k, ticker=t, factor=f)
    rows_e, cols_e = _pairs(spec.N)
    diag_e = [
        (i, j) for i, j in zip(rows_e, cols_e, strict=True) if spec.residual_cov == "full" or i == j
    ]
    for k in k_all:
        for i, j in diag_e:
            add("sigma_e", k, ticker=f"{t_names[i]}|{t_names[j]}", scale=True)
    for k in k_all:
        for t in t_names:
            add("beta_capm", k, ticker=t)
    rows_f, cols_f = _pairs(spec.F)
    for name, n_rows, n_cols, names in (
        ("V_f", rows_f, cols_f, f_names), ("V_e", rows_e, cols_e, t_names),
        ("cov_y", rows_e, cols_e, t_names),
    ):  # fmt: skip
        for k in k_all:
            for i, j in zip(n_rows, n_cols, strict=True):
                label = f"{names[i]}|{names[j]}"
                if name == "V_f":
                    add(name, k, factor=label, scale=True)
                else:
                    add(name, k, ticker=label, scale=True)
    for k in k_all:
        for t in t_names:
            add("mean_y", k, ticker=t)
    for f in f_names:
        add("static_mean_f", -1, factor=f)
    for t in t_names:
        add("static_mean_y", -1, ticker=t)
    for i, j in zip(rows_f, cols_f, strict=True):
        add("static_cov_f", -1, factor=f"{f_names[i]}|{f_names[j]}", scale=True)
    for t in t_names:
        add("static_capm_beta", -1, ticker=t)
    for t in t_names:
        for f in f_names:
            add("static_loading", -1, ticker=t, factor=f)
    if spec.K > 1:
        for name in ("contrast_capm", "contrast_ff_mkt"):
            for t in t_names:
                add(name, -1, ticker=t)
        add("log_dispersion", -1)
    return rows


def log_dispersion(beta: jax.Array) -> jax.Array:
    """log(sd_i beta[top, i] / sd_i beta[bottom, i]), ddof 0 (SPEC 5.10)."""
    return jnp.log(jnp.std(beta[-1]) / jnp.std(beta[0]))


def quantity_values(
    params: Params,
    spec: ModelSpec,
    V_f: jax.Array | None = None,
    mu_f: jax.Array | None = None,
) -> jax.Array:
    """Every quantity of quantity_table as one vector, differentiable in params. Without the
    factor block pass the regime factor covariances and means of SPEC 5.9 (held fixed)."""
    k_all = spec.K
    parts: list[jax.Array] = []
    if k_all > 1:
        parts += [params.A.reshape(-1), durations(params), stationary_distribution(params.A)]
    rows_f, cols_f = _pairs(spec.F)
    rows_e, cols_e = _pairs(spec.N)
    if spec.factor_block:
        parts += [params.mu.reshape(-1), params.sigma_f[:, rows_f, cols_f].reshape(-1)]
    if spec.has_nu_f:
        parts.append(params.nu_f)
    if spec.has_nu_e:
        parts.append(params.nu_e)
    parts += [params.B[:, 0, :].reshape(-1), jnp.swapaxes(params.B[:, 1:, :], 1, 2).reshape(-1)]
    if spec.residual_cov == "full":
        parts.append(params.sigma_e[:, rows_e, cols_e].reshape(-1))
    else:
        parts.append(jnp.diagonal(params.sigma_e, axis1=1, axis2=2).reshape(-1))
    v_f = covariances(params, spec)[0] if V_f is None else jnp.asarray(V_f)
    v_e = covariances(params, spec)[1]
    beta = capm_beta(params, spec, v_f)
    parts.append(beta.reshape(-1))
    mu = params.mu if mu_f is None else jnp.asarray(mu_f)
    mean_y = params.B[:, 0, :] + jnp.einsum("kfn,kf->kn", params.B[:, 1:, :], mu)
    parts += [
        v_f[:, rows_f, cols_f].reshape(-1),
        v_e[:, rows_e, cols_e].reshape(-1),
        regime_cov_y(params, spec, v_f)[:, rows_e, cols_e].reshape(-1),
        mean_y.reshape(-1),
    ]
    static = static_moments(params, spec, mu=mu, V_f=v_f)
    parts += [
        static.mean_f,
        static.mean_y,
        static.cov_f[rows_f, cols_f],
        static.capm_beta,
        static.loadings.reshape(-1),
    ]
    if k_all > 1:
        parts += [contrast(beta), contrast(params.B[:, 1, :]), log_dispersion(beta)[None]]
    return jnp.concatenate(parts)
