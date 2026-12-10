"""Small-EM initialisation, the EM loop and the fit driver (SPEC 6.1 to 6.4, 9.3)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from jax.scipy.linalg import solve_triangular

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
from regime_beta.model.moments import factor_moments
from regime_beta.model.params import FreeMask, Params, order_regimes, permute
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
    """B = argmin_B sum_t w_t ||Y_t - X_t B||^2 for all N equations at once, by a QR
    factorisation of sqrt(w) X and a triangular solve. With identical regressors in every
    equation and one weight per day this is GLS for any residual scale (SPEC 6.2, test T5).

    Not the normal equations: they square the condition number, and for a regime with about
    as many effective days as coefficients their Cholesky solve missed the minimum by enough
    to lower the EM objective (bootstrap of robust_pre_2023, 2026-11-23; test T7)."""
    sw = jnp.sqrt(w)
    q, r = jnp.linalg.qr(X * sw[:, None])
    return solve_triangular(r, q.T @ (Y * sw[:, None]), lower=False)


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


@partial(jax.jit, static_argnames=("spec", "update_nu"))
def em_step_data_batch(
    params: Params,
    F: jax.Array,
    Y: jax.Array,
    mask: jax.Array,
    sigma0: PooledScale | None,
    spec: ModelSpec,
    update_nu: bool = True,
) -> tuple[Params, jax.Array]:
    """em_step for a batch of parameter sets, each with its own data (bootstrap replicates)."""
    one = partial(em_step.__wrapped__, spec=spec, update_nu=update_nu)
    return jax.vmap(one, in_axes=(0, 0, 0, None, None))(params, F, Y, mask, sigma0)


VOL_WINDOW = 21  # trading days of the rolling volatility behind the start candidates
XI_FLOOR = 1e-6  # added to every transition of a start path: EM cannot leave an exact zero
DESCENT_TOL = 1e-9  # a relative drop of the objective larger than this aborts EM (SPEC 6.4)


class EMDescentError(RuntimeError):
    """The penalised objective dropped. Every EM step is an exact maximiser, so a drop is a
    bug, not noise (SPEC 6.4)."""


class BatchRuns(NamedTuple):
    """EM runs with a leading run axis."""

    params: Params
    objective: np.ndarray  # penalised objective at params; NaN for a run that broke down
    iterations: np.ndarray
    converged: np.ndarray


class Ranking(NamedTuple):
    """Run indices after the degeneracy check, ranked by objective (SPEC 6.3 steps 7 to 9)."""

    order: np.ndarray  # every non-degenerate run, best first
    best_hits: int  # runs at the best optimum
    optima: np.ndarray  # the best run of each distinct optimum, best first
    competitive: np.ndarray  # the other distinct optima within competitive_window of the best


def rolling_vol(x: np.ndarray) -> np.ndarray:
    """21-day rolling standard deviation, back-filled over the first 20 days (SPEC 6.3)."""
    series = pd.Series(np.asarray(x, dtype=np.float64))
    return series.rolling(VOL_WINDOW).std().bfill().to_numpy()


def volatility_bins(vol: np.ndarray, k: int) -> np.ndarray:
    """K equal-frequency bins by rank, lowest volatility first."""
    ranks = np.argsort(np.argsort(vol, kind="stable"), kind="stable")
    return (ranks * k // vol.shape[0]).astype(np.int32)


def random_path(key: jax.Array, days: int, k: int, persistence: float) -> np.ndarray:
    """A path of the chain that stays with probability persistence and otherwise moves to
    one of the other K - 1 regimes with equal probability, started uniformly."""
    k_start, k_stay, k_jump = jax.random.split(key, 3)
    start = int(jax.random.randint(k_start, (), 0, k))
    stay = np.asarray(jax.random.uniform(k_stay, (days - 1,))) < persistence
    jump = np.asarray(jax.random.randint(k_jump, (days - 1,), 1, k))
    steps = np.concatenate([[start], np.where(stay, 0, jump)])
    return (np.cumsum(steps) % k).astype(np.int32)


def init_candidates(
    panel: PanelArrays,
    spec: ModelSpec,
    est: EstimationConfig,
    key: jax.Array,
    previous: FitResult | None = None,
    n_short: int | None = None,
) -> np.ndarray:
    """(n_short, T) integer start paths (SPEC 6.3): two volatility candidates; K - 1 split
    candidates from previous (the K - 1 fit), each moving the days of one of its regimes
    whose 21-day market volatility is above that regime's median into a new regime; the rest
    random, with keys derived from ``key`` = key_for(seed, INIT, K, link_id, sample, round)
    by candidate index. n_short defaults to est.n_short (doubled in an escalation round).
    PLAN E2.

    panel holds the sample's days only (panel.head(n_days)), so every statistic uses them
    (SPEC 6.4). K = 1 gives the single path of regime 0."""
    days, k = panel.T, spec.K
    if k == 1:
        return np.zeros((1, days), dtype=np.int32)
    n_short = est.n_short if n_short is None else n_short
    vol = rolling_vol(panel.F[:, 0])
    paths = [volatility_bins(vol, k), volatility_bins(rolling_vol(panel.Y.mean(axis=1)), k)]
    if previous is not None:
        base = np.asarray(previous.posterior.gamma)[:days].argmax(axis=1).astype(np.int32)
        for j in range(k - 1):
            in_j = base == j
            if in_j.any():
                moved = in_j & (vol > np.median(vol[in_j]))
                paths.append(np.where(moved, k - 1, base).astype(np.int32))
    for c in range(len(paths), n_short):
        paths.append(random_path(jax.random.fold_in(key, c), days, k, est.init_persistence))
    return np.stack(paths[:n_short])


def _skeleton(spec: ModelSpec) -> Params:
    """Parameters whose nu fields (nu_init) and empty blocks the first M-step keeps."""
    k, f, n = spec.K, spec.F, spec.N
    empty = jnp.zeros((0,))
    nu = jnp.full(k, spec.nu_init)
    return Params(
        A=jnp.full((k, k), 1.0 / k),
        mu=jnp.zeros((k, f)) if spec.factor_block else empty,
        sigma_f=jnp.tile(jnp.eye(f), (k, 1, 1)) if spec.factor_block else empty,
        nu_f=nu if spec.has_nu_f else empty,
        B=jnp.zeros((k, f + 1, n)),
        sigma_e=jnp.tile(jnp.eye(n), (k, 1, 1)),
        nu_e=nu if spec.has_nu_e else empty,
    )


@partial(jax.jit, static_argnames=("spec",))
def params_from_paths(
    paths: jax.Array,
    F: jax.Array,
    Y: jax.Array,
    mask: jax.Array,
    sigma0: PooledScale | None,
    spec: ModelSpec,
) -> Params:
    """Start parameters from paths (n, T) (SPEC 6.3 step 4): gamma one-hot, xi_t = gamma_t
    gamma_t+1' + 1e-6, u = 1, nu = nu_init, and one M-step without the nu update."""
    skeleton = _skeleton(spec)

    def one(path: jax.Array) -> Params:
        gamma = jax.nn.one_hot(path, spec.K, dtype=F.dtype)
        xi = gamma[:-1, :, None] * gamma[1:, None, :] + XI_FLOOR
        ones = jnp.ones_like(gamma)
        return m_step(gamma, xi, ones, ones, F, Y, mask, skeleton, spec, sigma0, update_nu=False)

    return jax.vmap(one)(paths)


def _where_runs(flags: np.ndarray, new: Params, old: Params) -> Params:
    def pick(a: jax.Array, b: jax.Array) -> jax.Array:
        return jnp.where(jnp.asarray(flags).reshape((-1,) + (1,) * (a.ndim - 1)), a, b)

    return jax.tree.map(pick, new, old)


def run_batch(
    params: Params,
    F: jax.Array,
    Y: jax.Array,
    mask: jax.Array,
    spec: ModelSpec,
    sigma0: PooledScale | None,
    max_iter: int,
    tol: float,
) -> BatchRuns:
    """EM for a batch of runs until |O_new - O_old| < tol |O_old| or max_iter updates (SPEC
    6.4). A finished run is frozen; a run whose objective stops being finite is frozen with a
    NaN objective and is degenerate. A drop larger than 1e-9 in relative terms raises
    EMDescentError. F and Y with a leading run axis give every run its own data."""
    runs = params.A.shape[0]
    active = np.ones(runs, dtype=bool)
    failed = np.zeros(runs, dtype=bool)
    converged = np.zeros(runs, dtype=bool)
    iterations = np.zeros(runs, dtype=np.int64)
    prev = np.full(runs, np.nan)
    for step in range(max_iter + 1):
        step_fn = em_step_batch if F.ndim == 2 else em_step_data_batch
        new, obj = step_fn(params, F, Y, mask, sigma0, spec=spec)
        obj = np.asarray(obj)
        broken = active & ~np.isfinite(obj)
        failed |= broken
        active &= ~broken
        if step > 0:
            dropped = active & (obj < prev - DESCENT_TOL * np.abs(prev))
            if dropped.any():
                i = int(np.flatnonzero(dropped)[0])
                raise EMDescentError(
                    f"the EM objective of {spec.name} dropped from {prev[i]:.17g} to "
                    f"{obj[i]:.17g} at iteration {step} of run {i}; every step is an exact "
                    "maximiser, so this is a bug (SPEC 6.4)"
                )
            done = active & (np.abs(obj - prev) < tol * np.abs(prev))
            converged |= done
            active &= ~done
        if step == max_iter or not active.any():
            break
        prev = np.where(active, obj, prev)
        params = _where_runs(active, new, params)
        iterations += active
    return BatchRuns(params, np.where(failed, np.nan, obj), iterations, converged)


class PoolRuns(NamedTuple):
    """EM runs that went through the lanes of run_pool, in run order."""

    params: list[Params]  # final parameters of every run
    objective: np.ndarray  # penalised objective at params; NaN for a run that broke down
    iterations: np.ndarray
    converged: np.ndarray
    steps: int  # batched EM steps the pool took


def run_pool(
    start: Params,
    n_runs: int,
    chunk: Callable[[int], tuple[jax.Array, jax.Array]],
    mask: jax.Array,
    spec: ModelSpec,
    sigma0: PooledScale | None,
    max_iter: int,
    tol: float,
    lanes: int,
) -> PoolRuns:
    """EM from start for n_runs runs, each with its own data, through `lanes` vectorised slots.

    In fixed batches (run_batch) every slot idles until its batch's slowest run ends; here a
    slot whose run ends takes the next run at once (bootstrap replicates, D11 of the 17 November
    fixes). chunk(c) returns the data of runs c * lanes to c * lanes + lanes - 1 with a leading
    axis of `lanes`, the last chunk padded. Each run meets the stopping rules of run_batch at the
    same evaluations, in a batch of the same shape, so it ends where run_batch leaves it: a
    finite objective that changed by less than tol in relative terms (converged), max_iter
    updates (not converged), or an objective that is not finite (NaN objective). A drop larger
    than DESCENT_TOL in relative terms raises EMDescentError."""
    objective = np.full(n_runs, np.nan)
    iterations = np.zeros(n_runs, dtype=np.int64)
    converged = np.zeros(n_runs, dtype=bool)
    final: list[Params | None] = [None] * n_runs
    run_of = np.full(lanes, -1)  # the run in each lane, -1 when the lane is idle
    step_of = np.zeros(lanes, dtype=np.int64)  # updates applied to the lane's run so far
    prev = np.full(lanes, np.nan)
    begin = jax.tree.map(lambda x: jnp.broadcast_to(x, (lanes, *x.shape)), start)
    params = begin
    F_pool, Y_pool = chunk(0)
    loaded = (0, F_pool, Y_pool)
    first = min(lanes, n_runs)
    run_of[:first] = np.arange(first)
    next_run = first

    def fill(free: np.ndarray) -> None:
        """Give the next runs to the free lanes, each from its start and on its own data."""
        nonlocal next_run, loaded, F_pool, Y_pool, params
        idx, rows_f, rows_y = [], [], []
        for j in free:
            if next_run >= n_runs:
                break
            c, row = divmod(next_run, lanes)
            if loaded[0] != c:
                loaded = (c, *chunk(c))
            idx.append(int(j))
            rows_f.append(loaded[1][row])
            rows_y.append(loaded[2][row])
            run_of[j], step_of[j], prev[j] = next_run, 0, np.nan
            next_run += 1
        if idx:
            where = jnp.asarray(idx)
            F_pool = F_pool.at[where].set(jnp.stack(rows_f))
            Y_pool = Y_pool.at[where].set(jnp.stack(rows_y))
            params = _where_runs(np.isin(np.arange(lanes), idx), begin, params)

    steps = 0
    while (run_of >= 0).any():
        live = run_of >= 0
        new, obj = em_step_data_batch(params, F_pool, Y_pool, mask, sigma0, spec=spec)
        obj = np.asarray(obj)
        steps += 1
        broken = live & ~np.isfinite(obj)
        later = live & ~broken & (step_of > 0)
        dropped = later & (obj < prev - DESCENT_TOL * np.abs(prev))
        if dropped.any():
            j = int(np.flatnonzero(dropped)[0])
            raise EMDescentError(
                f"the EM objective of {spec.name} dropped from {prev[j]:.17g} to {obj[j]:.17g} "
                f"at iteration {step_of[j]} of run {run_of[j]}; every step is an exact "
                "maximiser, so this is a bug (SPEC 6.4)"
            )
        done = later & (np.abs(obj - prev) < tol * np.abs(prev))
        capped = live & ~broken & ~done & (step_of == max_iter)
        ending = broken | done | capped
        for j in np.flatnonzero(ending):
            r = int(run_of[j])
            final[r] = jax.tree.map(lambda x, j=j: x[j], params)
            objective[r] = np.nan if broken[j] else obj[j]
            iterations[r] = step_of[j]
            converged[r] = bool(done[j])
        going = live & ~ending
        params = _where_runs(going, new, params)
        prev = np.where(going, obj, prev)
        step_of = step_of + going
        run_of[ending] = -1
        fill(np.flatnonzero(ending))
    return PoolRuns(final, objective, iterations, converged, steps)  # type: ignore[arg-type]


def day_mask(T: int, n_days: int | None = None) -> jax.Array:
    """mask[t] = t < n_days (default: every day) (SPEC 6.4)."""
    n = T if n_days is None else n_days
    return jnp.asarray(np.arange(T) < n, dtype=jnp.float64)


_e_step = jax.jit(e_step, static_argnames=("spec",))


def fit_result(
    params: Params,
    F: jax.Array,
    Y: jax.Array,
    mask: jax.Array,
    spec: ModelSpec,
    sigma0: PooledScale | None,
    diagnostics: dict[str, object] | None = None,
) -> FitResult:
    """Wrap one parameter set with its posterior, log-likelihood and objective."""
    post, _, _, obj = _e_step(params, F, Y, mask, spec=spec, sigma0=sigma0)
    return FitResult(
        spec=spec,
        params=params,
        loglik=float(post.loglik),
        objective=float(obj),
        posterior=post,
        free=None,
        certificate=None,
        diagnostics=dict(diagnostics or {}),
    )


def run_em(
    params: Params,
    panel: PanelArrays,
    spec: ModelSpec,
    est: EstimationConfig,
    sigma0: PooledScale | None,
    max_iter: int,
    n_days: int | None = None,
) -> FitResult:
    """EM from params until em_tol or max_iter; aborts on a drop of the objective (SPEC 6.4).
    diagnostics records "iterations", "converged" and "n_days"."""
    F, Y = jnp.asarray(panel.F), jnp.asarray(panel.Y)
    mask = day_mask(panel.T, n_days)
    batch = jax.tree.map(lambda x: x[None], params)
    runs = run_batch(batch, F, Y, mask, spec, sigma0, max_iter, est.em_tol)
    diagnostics = {
        "iterations": int(runs.iterations[0]),
        "converged": bool(runs.converged[0]),
        "n_days": panel.T if n_days is None else n_days,
    }
    single = jax.tree.map(lambda x: x[0], runs.params)
    return fit_result(single, F, Y, mask, spec, sigma0, diagnostics)


def small_em_round(
    panel: PanelArrays,
    spec: ModelSpec,
    est: EstimationConfig,
    key: jax.Array,
    sigma0: PooledScale | None,
    previous: FitResult | None = None,
    n_days: int | None = None,
    scale: int = 1,
) -> BatchRuns:
    """Steps 1 to 6 of SPEC 6.3 for one round: candidates from the sample's days, short_iter
    EM iterations from each, and the n_long best continued to em_tol or em_max_iter. scale = 2
    doubles n_short and n_long (the escalation round, with round = 1 in key). The long runs
    come back in the order of their short-run objectives, best first."""
    F, Y = jnp.asarray(panel.F), jnp.asarray(panel.Y)
    n = panel.T if n_days is None else n_days
    mask = day_mask(panel.T, n)
    paths = init_candidates(panel.head(n), spec, est, key, previous, scale * est.n_short)
    paths = np.pad(paths, ((0, 0), (0, panel.T - n)))
    starts = params_from_paths(jnp.asarray(paths), F, Y, mask, sigma0, spec=spec)
    short = run_batch(starts, F, Y, mask, spec, sigma0, est.short_iter, est.em_tol)
    score = np.where(np.isfinite(short.objective), -short.objective, np.inf)
    best = np.argsort(score, kind="stable")[: scale * est.n_long]
    chosen = jax.tree.map(lambda x: x[best], short.params)
    return run_batch(chosen, F, Y, mask, spec, sigma0, est.em_max_iter, est.em_tol)


def rank_optima(objectives: np.ndarray, degenerate: np.ndarray, est: EstimationConfig) -> Ranking:
    """Steps 7 to 9 of SPEC 6.3 on polished objectives: drop degenerate and broken runs, rank
    the rest, treat objectives within distinct_tol of an optimum's best run as that optimum,
    count best_hits and list the competitive optima."""
    obj = np.asarray(objectives, dtype=np.float64)
    ok = ~np.asarray(degenerate, dtype=bool) & np.isfinite(obj)
    order = np.flatnonzero(ok)[np.argsort(-obj[ok], kind="stable")]
    if order.size == 0:
        return Ranking(order, 0, order, order)
    best = obj[order[0]]
    optima, top = [], np.inf
    for i in order:
        if obj[i] < top - est.distinct_tol:
            optima.append(i)
            top = obj[i]
    optima = np.asarray(optima, dtype=np.int64)
    rest = optima[1:]
    return Ranking(
        order=order,
        best_hits=int(np.sum(obj[order] >= best - est.distinct_tol)),
        optima=optima,
        competitive=rest[obj[rest] >= best - est.competitive_window],
    )


def fit(
    panel: PanelArrays,
    spec: ModelSpec,
    est: EstimationConfig,
    key: jax.Array,
    sigma0: PooledScale | None = None,
    warm_start: Params | None = None,
    previous: FitResult | None = None,
    n_days: int | None = None,
    restarts: int = 0,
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

    With warm_start, runs EM from it and from ``restarts`` random paths keyed by
    fold_in(key, c) instead, keeping the best non-degenerate run (rolling origins, SPEC 8.4,
    with key = key_for(seed, ROLLING, K, link_id, j)). K = 1 uses a single run and is always
    reliable. The regimes are ordered before the flat-direction rule, so the free mask and
    the certificate refer to the reported order. If every run is degenerate, the best of
    them is returned uncertified with diagnostics["all_degenerate"]. PLAN E4, E5.
    """
    from regime_beta.inference import refine  # refine imports this module

    n = panel.T if n_days is None else n_days
    F, Y = jnp.asarray(panel.F), jnp.asarray(panel.Y)
    mask = day_mask(panel.T, n)

    def finish(runs: BatchRuns, i: int) -> FitResult:
        """Step 7 of SPEC 6.3 for one long run: the boundary rules, then the polish."""
        diagnostics = {
            "n_days": n,
            "iterations": int(runs.iterations[i]),
            "converged": bool(runs.converged[i]),
        }
        params = jax.tree.map(lambda x: x[i], runs.params)
        run = fit_result(params, F, Y, mask, spec, sigma0, diagnostics)
        run = replace(run, free=refine.apply_boundary_rules(run, est))
        return refine.polish(run, panel, est, sigma0) if np.isfinite(run.objective) else run

    def rank(pooled: list[FitResult]) -> Ranking:
        degenerate = np.array([refine.degeneracy(r, est) != "" for r in pooled])
        return rank_optima(np.array([r.objective for r in pooled]), degenerate, est)

    escalated = False
    if warm_start is not None:
        starts = jax.tree.map(lambda x: x[None], warm_start)
        if restarts and spec.K > 1:
            paths = np.stack(
                [
                    random_path(jax.random.fold_in(key, c), n, spec.K, est.init_persistence)
                    for c in range(restarts)
                ]
            )
            paths = np.pad(paths, ((0, 0), (0, panel.T - n)))
            randoms = params_from_paths(jnp.asarray(paths), F, Y, mask, sigma0, spec=spec)
            starts = jax.tree.map(lambda w, r: jnp.concatenate([w, r]), starts, randoms)
        runs = run_batch(starts, F, Y, mask, spec, sigma0, est.em_max_iter, est.em_tol)
        pooled = [finish(runs, i) for i in range(runs.objective.shape[0])]
        n_starts = len(pooled)
        ranking = rank(pooled)
    else:
        pooled, n_starts = [], 0
        for round_ in (0, 1):
            if round_ == 1:
                if spec.K == 1 or ranking.best_hits >= est.min_best_hits:
                    break
                escalated = True
            scale = 1 + round_
            round_key = jax.random.fold_in(key, round_)
            runs = small_em_round(panel, spec, est, round_key, sigma0, previous, n, scale)
            pooled += [finish(runs, i) for i in range(runs.objective.shape[0])]
            n_starts += 1 if spec.K == 1 else scale * est.n_short
            ranking = rank(pooled)

    if ranking.order.size:
        best = pooled[int(ranking.order[0])]
    else:
        finite = [i for i, r in enumerate(pooled) if np.isfinite(r.objective)]
        best = pooled[max(finite, key=lambda i: pooled[i].objective) if finite else 0]
    perm = _variance_order(best, F, mask)
    if not np.array_equal(perm, np.arange(spec.K)):
        best = fit_result(permute(best.params, perm), F, Y, mask, spec, sigma0, best.diagnostics)
        best = replace(best, free=refine.apply_boundary_rules(best, est))
    if ranking.order.size:  # SPEC 6.7 on the best optimum
        best = replace(best, free=refine.fix_flat_directions(best, panel, est, sigma0))
        best = refine.newton_refine(best, panel, est, sigma0)
    competitive = [_ordered_optimum(pooled[int(i)], F, mask) for i in ranking.competitive]
    diagnostics = best.diagnostics | {
        "restarts": n_starts,
        "best_hits": ranking.best_hits,
        "reliable": spec.K == 1 or ranking.best_hits >= est.min_best_hits,
        "escalated": escalated,
        "n_degenerate": len(pooled) - int(ranking.order.size),
        "all_degenerate": not ranking.order.size,
        "long_objectives": [r.objective for r in pooled],
        "competitive": competitive,
        "V_f": _regime_factor_cov(best, F, mask),
    }
    certificate = refine.certify(best, panel, est, sigma0)
    return replace(best, certificate=certificate, diagnostics=diagnostics)


def _regime_factor_cov(fit: FitResult, F: jax.Array, mask: jax.Array) -> np.ndarray | None:
    """The gamma-weighted regime factor covariances of SPEC 5.9 without the factor block,
    which the CAPM betas then need (None with the factor block)."""
    if fit.spec.factor_block:
        return None
    return np.asarray(factor_moments(fit.posterior.gamma, F, mask)[1])


def _ordered_optimum(fit: FitResult, F: jax.Array, mask: jax.Array) -> dict[str, object]:
    """A competitive optimum for the answer-stability check (SPEC 6.3 step 9): its
    objective, its parameters ordered by its own market variances, and its V_f of SPEC 5.9
    in the same order when there is no factor block."""
    perm = _variance_order(fit, F, mask)
    v_f = _regime_factor_cov(fit, F, mask)
    return {
        "objective": fit.objective,
        "params": permute(fit.params, perm),
        "V_f": None if v_f is None else v_f[perm],
    }


def _variance_order(fit: FitResult, F: jax.Array, mask: jax.Array) -> np.ndarray:
    """Regimes by ascending market variance (SPEC 6.10); without the factor block, the
    gamma-weighted market variance of SPEC 5.9."""
    factor_var = None
    if not fit.spec.factor_block:
        _, cov = factor_moments(fit.posterior.gamma, F, mask)
        factor_var = np.asarray(cov)[:, 0, 0]
    return order_regimes(fit.params, fit.spec, factor_var)
