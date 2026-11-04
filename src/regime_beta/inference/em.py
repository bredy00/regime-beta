"""Small-EM initialisation, the EM loop and the fit driver (SPEC 6.1 to 6.4, 9.3)."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial

import jax
import jax.numpy as jnp
from jax.scipy.linalg import cho_factor, cho_solve

from regime_beta.config import EstimationConfig
from regime_beta.core import hmm
from regime_beta.core.arrays import PanelArrays
from regime_beta.core.hmm import Posterior
from regime_beta.core.student_t import update_nu as nu_update
from regime_beta.model.likelihood import (
    PooledScale,
    design,
    emission_logdens,
    masked_data,
    penalty,
)
from regime_beta.model.params import FreeMask, Params
from regime_beta.model.spec import ModelSpec


@dataclass(frozen=True)
class Certificate:
    """SPEC 6.8. certified = gradient, information and degeneracy checks all pass."""

    grad_max_abs: float
    eig_min: float
    eig_max: float
    condition: float
    newton_steps: int
    ridge_influence: float
    fixed: dict[str, str]  # coordinate name -> reason ("transition count", "nu bound", ...)
    certified: bool
    reason: str = ""


@dataclass
class FitResult:
    """What every fitting engine returns (SPEC 9.3).

    ``diagnostics`` holds at least: "iterations", "restarts", "best_hits", "reliable"
    (best_hits >= est.min_best_hits, or K = 1), "escalated" (an escalation round ran),
    "n_degenerate" (long runs dropped as degenerate before ranking) and "competitive" (the
    objective and parameters of every other distinct non-degenerate optimum within
    est.competitive_window of the best, for the answer-stability check of SPEC 6.3).
    """

    spec: ModelSpec
    params: Params
    loglik: float  # unpenalised, for AIC, BIC and ICL
    objective: float  # penalised, ranks runs
    posterior: Posterior
    free: FreeMask | None
    certificate: Certificate | None
    diagnostics: dict[str, object] = field(default_factory=dict)


def e_step(
    params: Params,
    F: jax.Array,
    Y: jax.Array,
    mask: jax.Array,
    spec: ModelSpec,
    sigma0: PooledScale | None,
) -> tuple[Posterior, jax.Array, jax.Array, jax.Array]:
    """Jitted E-step on the masked sample: (posterior, u_f, u_e, penalised objective).
    PLAN E1.

    Masked rows of F and Y become zeros before any arithmetic, and the masked days' emission
    log-densities and t-weights are set to zero with where (SPEC 6.4)."""
    F0, Y0, keep = masked_data(F, Y, mask)
    em = emission_logdens(params, F0, Y0, spec)
    a = jnp.where(keep[:, None], em.a, 0.0)
    c = jnp.where(keep[:, None], em.c, 0.0)
    pi = jnp.full(spec.K, 1.0 / spec.K, dtype=F.dtype)
    post = hmm.posterior(pi, params.A, a, c, keep)
    u_f = jnp.where(keep[:, None], em.u_f, 0.0)
    u_e = jnp.where(keep[:, None], em.u_e, 0.0)
    return post, u_f, u_e, post.loglik - penalty(params, spec, sigma0)


def weighted_least_squares(X: jax.Array, Y: jax.Array, w: jax.Array) -> jax.Array:
    """B = (X'WX)^-1 X'WY for all N equations at once, by a Cholesky solve. With identical
    regressors in every equation and one weight per day this is GLS for any residual scale
    (SPEC 6.2, test T5)."""
    xw = X * w[:, None]
    return cho_solve(cho_factor(xw.T @ X, lower=True), xw.T @ Y)


def _scales(
    scatter: jax.Array, n_k: jax.Array, ridge: float, prior_days: float, prior: jax.Array | None
) -> jax.Array:
    """(S + lambda I + m Sigma_0) / (n_k + m) for every regime (SPEC 6.2)."""
    d = scatter.shape[-1]
    numerator = scatter + ridge * jnp.eye(d)
    if prior_days > 0:
        numerator = numerator + prior_days * prior
    return numerator / (n_k + prior_days)[:, None, None]


def m_step(
    gamma: jax.Array,
    xi: jax.Array,
    u_f: jax.Array,
    u_e: jax.Array,
    F: jax.Array,
    Y: jax.Array,
    mask: jax.Array,
    prev: Params,
    spec: ModelSpec,
    sigma0: PooledScale | None,
    update_nu: bool = True,
) -> Params:
    """Jitted closed-form M-step of SPEC 6.2 for either scale link, with the penalty of
    SPEC 4.4; masked days are left out of every sum (SPEC 6.4). PLAN E1, tests T5, T7, T22."""
    keep = mask > 0
    F0, Y0, _ = masked_data(F, Y, mask)
    g = jnp.where(keep[:, None], gamma, 0.0)
    moves = jnp.where(keep[1:, None, None], xi, 0.0).sum(axis=0)
    A = moves / moves.sum(axis=1, keepdims=True)
    n_k = g.sum(axis=0)
    prior_days = spec.cov_prior_days if spec.K > 1 else 0.0
    if prior_days > 0 and sigma0 is None:
        raise ValueError("cov_prior_days > 0 needs the pooled K = 1 scales (sigma0)")

    mu, sigma_f = prev.mu, prev.sigma_f
    if spec.factor_block:
        w_f = g * u_f
        mu = (w_f.T @ F0) / w_f.sum(axis=0)[:, None]
        centred = F0[None] - mu[:, None, :]
        scatter = jnp.einsum("tk,kti,ktj->kij", w_f, centred, centred)
        sigma_f = _scales(scatter, n_k, spec.ridge, prior_days, sigma0.sigma_f if sigma0 else None)

    w_e = g * u_e
    X = design(F0)
    B = jax.vmap(weighted_least_squares, in_axes=(None, None, 1))(X, Y0, w_e)
    resid = Y0[None] - jnp.einsum("tr,krn->ktn", X, B)
    scatter = jnp.einsum("tk,kti,ktj->kij", w_e, resid, resid)
    prior_e = sigma0.sigma_e if sigma0 else None
    if spec.residual_cov == "diag":
        eye = jnp.eye(spec.N)
        scatter = scatter * eye
        prior_e = prior_e * eye if prior_e is not None else None
    sigma_e = _scales(scatter, n_k, spec.ridge, prior_days, prior_e)

    nu_f, nu_e = prev.nu_f, prev.nu_e
    if update_nu and spec.tails == "t":
        per_regime = jax.vmap(nu_update, in_axes=(1, 1, 0, None, None))
        if spec.scale_link == "shared":
            nu_e = per_regime(g, u_e, prev.nu_e, spec.F + spec.N, spec.nu_bounds)
        else:
            nu_e = per_regime(g, u_e, prev.nu_e, spec.N, spec.nu_bounds)
            if spec.has_nu_f:
                nu_f = per_regime(g, u_f, prev.nu_f, spec.F, spec.nu_bounds)
    return Params(A=A, mu=mu, sigma_f=sigma_f, nu_f=nu_f, B=B, sigma_e=sigma_e, nu_e=nu_e)


@partial(jax.jit, static_argnames=("spec", "update_nu"))
def em_step(
    params: Params,
    F: jax.Array,
    Y: jax.Array,
    mask: jax.Array,
    sigma0: PooledScale | None,
    spec: ModelSpec,
    update_nu: bool = True,
) -> tuple[Params, jax.Array]:
    """One EM iteration: (updated parameters, penalised objective at the input parameters).
    Data and mask are arguments, so each (K, link) and array shape compiles once (SPEC 6.4)."""
    post, u_f, u_e, obj = e_step(params, F, Y, mask, spec, sigma0)
    new = m_step(post.gamma, post.xi, u_f, u_e, F, Y, mask, params, spec, sigma0, update_nu)
    return new, obj


@partial(jax.jit, static_argnames=("spec", "update_nu"))
def em_step_batch(
    params: Params,
    F: jax.Array,
    Y: jax.Array,
    mask: jax.Array,
    sigma0: PooledScale | None,
    spec: ModelSpec,
    update_nu: bool = True,
) -> tuple[Params, jax.Array]:
    """em_step for a batch of parameter sets with a leading axis (the small-EM runs)."""
    one = partial(em_step.__wrapped__, spec=spec, update_nu=update_nu)
    return jax.vmap(one, in_axes=(0, None, None, None, None))(params, F, Y, mask, sigma0)


def init_candidates(
    panel: PanelArrays,
    spec: ModelSpec,
    est: EstimationConfig,
    key: jax.Array,
    previous: FitResult | None = None,
    n_short: int | None = None,
) -> jax.Array:
    """(n_short, T) integer start paths (SPEC 6.3): two volatility candidates; K - 1 split
    candidates from previous (the K - 1 fit), each moving the days of one of its regimes
    whose 21-day market volatility is above that regime's median into a new regime; the rest
    random, with keys derived from ``key`` = key_for(seed, INIT, K, link_id, sample, round)
    by candidate index. n_short defaults to est.n_short (doubled in an escalation round).
    PLAN E2."""
    raise NotImplementedError("inference.em.init_candidates (PLAN E2)")


def run_em(
    params: Params,
    panel: PanelArrays,
    spec: ModelSpec,
    est: EstimationConfig,
    sigma0: PooledScale | None,
    max_iter: int,
) -> FitResult:
    """EM from params until em_tol or max_iter; aborts on a drop of the objective (SPEC 6.4)."""
    raise NotImplementedError("inference.em.run_em (PLAN E2)")


def fit(
    panel: PanelArrays,
    spec: ModelSpec,
    est: EstimationConfig,
    key: jax.Array,
    sigma0: PooledScale | None = None,
    warm_start: Params | None = None,
    previous: FitResult | None = None,
    n_days: int | None = None,
) -> FitResult:
    """Small-EM of SPEC 6.3 and the EM loop of 6.4, then refinement and certification.

    The fit uses the first n_days days of the panel (default: all) through a day mask, so the
    train sample, the full sample and every rolling-origin window share one compilation.

    Steps:
    - short runs from every candidate (init_candidates, with split candidates when previous,
      the best fit with K - 1 regimes for the same link and sample, is given);
    - long runs of the best n_long to em_tol;
    - every long run gets the boundary rules and polish of inference.refine (SPEC 6.5, 6.6);
    - degenerate runs are dropped before ranking (SPEC 6.9), and best_hits is counted with
      distinct_tol;
    - if best_hits < min_best_hits: one escalation round with doubled n_short and n_long and
      round = 1 keys, its long runs pooled with the first round's before recounting;
    - every other distinct non-degenerate optimum within competitive_window of the best is
      kept in diagnostics["competitive"] for the answer-stability check (SPEC 6.3);
    - the best optimum gets the flat-direction rule, Newton refinement and certificate
      (SPEC 6.7, 6.8), and regimes are ordered for reporting (SPEC 6.10).

    With warm_start, runs EM from it instead (bootstrap replicates, rolling origins). K = 1
    uses a single run and is always reliable. PLAN E4, E5.
    """
    raise NotImplementedError("inference.em.fit (PLAN E4)")
