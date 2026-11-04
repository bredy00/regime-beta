"""Per-day scores, influence series and robust standard errors (SPEC 7.2).

For a scalar quantity g with gradient G on the free coordinates, the influence series is
psi_t = G' I^-1 s_t, where s_t = d JS_t / d eta and I is the information matrix. Its robust
standard error is sqrt(T * Omega), with Omega the equal-weighted cosine (EWC) long-run variance
of psi using floor(0.4 T^(2/3)) cosine terms; robust tests use Student-t critical values with
that many degrees of freedom (Lazarus, Lewis, Stock and Watson 2018).
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from scipy import linalg

from regime_beta.core.arrays import PanelArrays
from regime_beta.core.stats import ewc_terms
from regime_beta.inference.em import FitResult, day_mask
from regime_beta.inference.information import Information, free_index
from regime_beta.model.likelihood import predictive_logdens
from regime_beta.model.params import from_unconstrained, to_unconstrained
from regime_beta.model.spec import ModelSpec

SCALE_QUANTITIES = ("sigma_f", "sigma_e", "nu_f", "nu_e", "V_f", "V_e", "cov_y", "static_cov")
"""Quantity types whose robust standard errors are unreliable under within-regime volatility
clustering (SPEC 7.2, 14); reported with scale_flag = true and never used for a decision."""

SCORE_BLOCK = 64  # tangent directions per forward-mode pass, which bounds the memory


def _joint(
    eta_free: jax.Array,
    eta_full: jax.Array,
    idx: jax.Array,
    F: jax.Array,
    Y: jax.Array,
    mask: jax.Array,
    spec: ModelSpec,
) -> jax.Array:
    params = from_unconstrained(eta_full.at[idx].set(eta_free), spec)
    return predictive_logdens(params, F, Y, spec, mask).joint


@partial(jax.jit, static_argnames=("spec",))
def _score_block(
    eta_free: jax.Array,
    tangents: jax.Array,
    eta_full: jax.Array,
    idx: jax.Array,
    F: jax.Array,
    Y: jax.Array,
    mask: jax.Array,
    spec: ModelSpec,
) -> jax.Array:
    """(T, b) forward-mode derivatives of the per-day joint scores along b tangents."""

    def along(v: jax.Array) -> jax.Array:
        def joint(e: jax.Array) -> jax.Array:
            return _joint(e, eta_full, idx, F, Y, mask, spec)

        return jax.jvp(joint, (eta_free,), (v,))[1]

    return jax.vmap(along, out_axes=1)(tangents)


def scores(fit: FitResult, panel: PanelArrays) -> np.ndarray:
    """T x p matrix of d JS_t / d eta on the free coordinates, by jax.jacfwd of the
    prediction-error decomposition; column sums equal the gradient of log L. PLAN I2, T33.

    Forward mode runs in blocks of 64 basis directions. Only the sample's days are returned
    (rows 0 to n_days - 1): robust standard errors use the real days only (SPEC 6.4)."""
    n = int(fit.diagnostics.get("n_days", panel.T))
    F, Y = jnp.asarray(panel.F), jnp.asarray(panel.Y)
    mask = day_mask(panel.T, n)
    idx = free_index(fit)
    eta_full = to_unconstrained(fit.params, fit.spec)
    eta_free = eta_full[jnp.asarray(idx)]
    p = idx.size
    basis = np.eye(p)
    columns = []
    for start in range(0, p, SCORE_BLOCK):
        chunk = basis[start : start + SCORE_BLOCK]
        tangents = np.zeros((SCORE_BLOCK, p))
        tangents[: len(chunk)] = chunk
        block = _score_block(
            eta_free, jnp.asarray(tangents), eta_full, jnp.asarray(idx), F, Y, mask, spec=fit.spec
        )
        columns.append(np.asarray(block)[:, : len(chunk)])
    return np.concatenate(columns, axis=1)[:n]


def _cosine_projection(x: np.ndarray, terms: int) -> np.ndarray:
    """(B, q): Lambda_j = sqrt(2/T) sum_t (x_t - xbar) cos(pi j (t - 1/2) / T), j = 1..B."""
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean(axis=0)
    n = x.shape[0]
    t = np.arange(1, n + 1)
    j = np.arange(1, terms + 1)[:, None]
    return np.sqrt(2.0 / n) * (np.cos(np.pi * j * (t - 0.5) / n) @ x)


def _terms(n: int, terms: int | str) -> int:
    return ewc_terms(n) if terms == "auto" else int(terms)


def influence(S: np.ndarray, info: np.ndarray, G: np.ndarray) -> np.ndarray:
    """(T, q) influence series psi = S I^-1 G' for q scalar quantities with gradients G (q, p),
    by Cholesky solves. PLAN I2."""
    G = np.atleast_2d(np.asarray(G, dtype=np.float64))
    solved = linalg.cho_solve(linalg.cho_factor(np.asarray(info), lower=True), G.T)
    return np.asarray(S) @ solved


def robust_se(psi: np.ndarray, terms: int | str) -> tuple[np.ndarray, int]:
    """(se_rob for each column of psi, degrees of freedom B): se = sqrt(T * EWC LRV of psi),
    B = floor(0.4 T^(2/3)) when terms is "auto". PLAN I2, tests T34 (slow), T44."""
    psi = np.asarray(psi, dtype=np.float64)
    if psi.ndim == 1:
        psi = psi[:, None]
    n = psi.shape[0]
    b = _terms(n, terms)
    lam = _cosine_projection(psi, b)
    return np.sqrt(n * np.mean(lam**2, axis=0)), b


def with_robust(info: Information, S: np.ndarray, terms: int | str) -> tuple[Information, int]:
    """info with cov_rob = T I^-1 Omega_S I^-1, Omega_S the EWC long-run covariance of the
    scores, so that delta_method gives se_rob = sqrt(T * EWC LRV of psi) for any quantity
    (SPEC 7.2, 7.3). Returns (info, B)."""
    S = np.asarray(S, dtype=np.float64)
    n = S.shape[0]
    b = _terms(n, terms)
    lam = _cosine_projection(S, b)
    omega = lam.T @ lam / b
    factor = linalg.cho_factor(np.asarray(info.info), lower=True)
    half = linalg.cho_solve(factor, omega)
    cov = n * linalg.cho_solve(factor, half.T)
    return info._replace(cov_rob=jnp.asarray(0.5 * (cov + cov.T))), b
