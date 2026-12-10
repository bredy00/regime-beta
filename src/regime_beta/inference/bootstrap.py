"""Parametric bootstrap, label alignment, difference and equivalence decisions
(SPEC 7.4, 7.5, 7.7, 7.8)."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy import optimize, stats

from regime_beta.config import EstimationConfig, InferenceConfig
from regime_beta.core.arrays import PanelArrays
from regime_beta.core.keys import BOOTSTRAP, key_for
from regime_beta.inference import refine
from regime_beta.inference.em import FitResult, e_step, run_pool
from regime_beta.inference.information import free_index, observed_information
from regime_beta.model.likelihood import PooledScale, smoothed_gamma
from regime_beta.model.params import Params, block_slices, permute, to_unconstrained
from regime_beta.model.simulate import simulate
from regime_beta.model.spec import ModelSpec

__all__ = ["permute"]  # re-exported for callers that align replicates by hand

CLASSES = ("meaningful difference", "trivial difference", "equivalent", "inconclusive")
REGIME_FIELDS = ("mu", "sigma_f", "nu_f", "B", "sigma_e", "nu_e")  # SPEC 7.5: mu, Sigma, nu, B
BOOT_BATCH = 50  # replicates per batched EM call; the last batch is padded to this size


class BootstrapResult(NamedTuple):
    replicates: list[Params]  # aligned, non-excluded replicates
    n_requested: int
    n_excluded: int
    n_relabelled: int
    reasons: dict[str, int] | None = None  # excluded replicates: "not converged", "degenerate"
    iterations: np.ndarray | None = None  # EM iterations of every replicate, in order
    n_objective_not_finite: int = 0  # degenerate replicates whose EM objective broke down


def exclusion_reason(objective: float, converged: bool) -> str:
    """Why a replicate's EM refit is excluded before its estimate is checked for degeneracy
    (SPEC 7.4): "degenerate" when its objective stopped being finite (6.9), "not converged"
    when it reached em_max_iter without meeting em_tol (6.4), otherwise "". run_batch stops
    a run whose objective breaks down without marking it converged, so the objective must be
    checked first: counting those runs as not converged was a bug."""
    if not np.isfinite(objective):
        return "degenerate"
    return "" if converged else "not converged"


class Decision(NamedTuple):
    """Unadjusted decision quantities for one contrast (SPEC 7.8). Reject when p <= alpha."""

    estimate: float
    se_obs: float
    se_rob: float
    df_rob: int  # EWC degrees of freedom of the robust test
    se_boot: float
    p_boot: float
    p_boot_mcse: float
    p_rob: float
    p_dec: float  # max(p_boot, p_rob)
    # max(c_boot, t_{df, 0.975} se_rob), with c_boot the alpha (R + 1)-th largest |draw - est|
    half_width: float
    p_equiv_boot: float
    p_equiv_rob: float
    p_equiv: float  # max of both: two one-sided tests against +-sesoi
    # |estimate| + max(c_boot90, t_{df, 0.95} se_rob), c_boot90 the 0.1 (R + 1)-th largest
    # |draw - est|: the data rule out |Delta| >= exclusion_bound at the 5% level (SPEC 7.8)
    exclusion_bound: float


class OneSided(NamedTuple):
    """Unadjusted one-sided test of H0: theta >= null against theta < null (SPEC 7.8)."""

    estimate: float
    null: float
    se_obs: float
    se_rob: float
    df_rob: int
    se_boot: float
    p_boot: float  # (1 + #{draw - est <= est - null}) / (R + 1)
    p_boot_mcse: float
    p_rob: float  # t_df.cdf((est - null) / se_rob)
    p_dec: float  # max(p_boot, p_rob)


def regime_coordinates(eta: np.ndarray, spec: ModelSpec) -> np.ndarray:
    """(K, q): the regime-specific coordinates of a full unconstrained vector (mu, the
    Cholesky factors of both scales, nu, B), one row per regime (SPEC 7.5)."""
    eta = np.asarray(eta, dtype=np.float64)
    slices = block_slices(spec)
    parts = [
        eta[slices[name]].reshape(spec.K, -1)
        for name in REGIME_FIELDS
        if name in slices and slices[name].stop > slices[name].start
    ]
    return np.concatenate(parts, axis=1)


def _assignment(cost: np.ndarray) -> np.ndarray:
    rows, cols = optimize.linear_sum_assignment(cost)
    perm = np.empty(len(rows), dtype=np.int64)
    perm[rows] = cols
    return perm


def align_posterior(gamma_hat: np.ndarray, gamma_rep: np.ndarray) -> np.ndarray:
    """Hungarian matching maximising sum_t gamma_hat[t, k] gamma_rep[t, l], both evaluated on
    the original panel; returns perm with replicate regime perm[k] matched to estimate regime
    k (SPEC 7.5). Never align by ordering or by parameter magnitude. PLAN I3, test T20."""
    return _assignment(-np.asarray(gamma_hat).T @ np.asarray(gamma_rep))


def align_parameters(eta_hat: np.ndarray, eta_rep: np.ndarray, se_obs: np.ndarray) -> np.ndarray:
    """Alternative alignment on regime-specific coordinates standardised by se_obs (SPEC 7.5).
    PLAN I3, test T20.

    Inputs are (K, q) rows of regime_coordinates; coordinates without a finite positive
    se_obs (fixed ones) do not count."""
    hat, rep, se = (np.asarray(a, dtype=np.float64) for a in (eta_hat, eta_rep, se_obs))
    usable = np.isfinite(se) & (se > 0)
    scaled = (hat[:, None, :] - rep[None, :, :]) / np.where(usable, se, 1.0)[:, None, :]
    return _assignment(np.sum(np.where(usable[:, None, :], scaled, 0.0) ** 2, axis=2))


@partial(jax.jit, static_argnames=("spec", "days"))
def _simulate_batch(
    params: Params, keys: jax.Array, F_given: jax.Array | None, spec: ModelSpec, days: int
) -> tuple[jax.Array, jax.Array, jax.Array]:
    return jax.vmap(lambda k: simulate(params, spec, days, k, F_given))(keys)


@partial(jax.jit, static_argnames=("spec",))
def _own_fits(
    params: Params,
    F: jax.Array,
    Y: jax.Array,
    mask: jax.Array,
    sigma0: PooledScale | None,
    spec: ModelSpec,
) -> tuple:
    """Posterior and objective of every replicate on its own data."""
    post, _, _, obj = jax.vmap(lambda p, f, y: e_step(p, f, y, mask, spec, sigma0))(params, F, Y)
    return post, obj


@partial(jax.jit, static_argnames=("spec",))
def _gamma_on(params: Params, F: jax.Array, Y: jax.Array, spec: ModelSpec) -> jax.Array:
    """Smoothed probabilities of every replicate's parameters on the original data, by the
    log-space pass: on data a replicate does not fit, the scaled recursion can return NaN
    (0 / 0 or 0 x inf; the full dry run of 2026-11-17 stopped on replicate 1420) (SPEC 7.5)."""
    return jax.vmap(lambda p: smoothed_gamma(p, F, Y, spec))(params)


def _take(tree: object, i: int) -> object:
    return jax.tree.map(lambda x: x[i], tree)


def bootstrap(
    fit: FitResult,
    panel: PanelArrays,
    est: EstimationConfig,
    inf: InferenceConfig,
    sigma0: PooledScale | None = None,
) -> BootstrapResult:
    """Simulate exactly from the fit (uniform S_1; conditional on F without the factor block),
    refit warm-started through a pool of lanes (em.run_pool), align, exclude degenerate
    replicates (SPEC 7.4). PLAN I3.

    Replicate r uses key_for(est.seed, BOOTSTRAP, K, link_id, r) and has the fit's sample
    length. Refits run EM to em_tol without restarts in BOOT_BATCH vectorised lanes, a lane
    taking the next replicate as soon as its own ends, so no lane waits for a slow one; each
    refit ends exactly where a fixed batch would leave it. With boot_polish each is polished.
    Non-converged and degenerate replicates are excluded and counted (exclusion_reason; a
    refit whose objective breaks down is degenerate, and is also counted in
    n_objective_not_finite); the rest are aligned (inf.alignment) and relabelled where needed."""
    spec = fit.spec
    n = int(fit.diagnostics.get("n_days", panel.T))
    link_id = 0 if spec.scale_link == "independent" else 1
    F_obs, Y_obs = jnp.asarray(panel.F[:n]), jnp.asarray(panel.Y[:n])
    F_given = None if spec.factor_block else F_obs
    gamma_hat = np.asarray(fit.posterior.gamma)[:n]
    mask = jnp.ones(n)
    se_coords = None
    if inf.alignment == "parameters":
        info = observed_information(fit, panel, sigma0)
        se_full = np.full(to_unconstrained(fit.params, spec).shape, np.nan)
        if info.cov_obs is not None:
            se_full[free_index(fit)] = np.sqrt(np.diag(np.asarray(info.cov_obs)))
        se_coords = regime_coordinates(se_full, spec)
        eta_hat = regime_coordinates(np.asarray(to_unconstrained(fit.params, spec)), spec)
    elif inf.alignment != "posterior":
        raise ValueError(f"unknown alignment {inf.alignment!r}")

    replicates: list[Params] = []
    excluded = relabelled = not_finite = 0
    reasons = {"not converged": 0, "degenerate": 0}

    def chunk(c: int) -> tuple[list[int], jax.Array, jax.Array]:
        """Replicates c * BOOT_BATCH onwards, simulated together; the last chunk is padded."""
        ids = list(range(c * BOOT_BATCH, min(inf.n_boot, (c + 1) * BOOT_BATCH)))
        padded = ids + [ids[-1]] * (BOOT_BATCH - len(ids))
        keys = jnp.stack([key_for(est.seed, BOOTSTRAP, spec.K, link_id, r) for r in padded])
        F_b, Y_b, _ = _simulate_batch(fit.params, keys, F_given, spec=spec, days=n)
        return ids, F_b, Y_b

    pool = run_pool(
        fit.params, inf.n_boot, lambda c: chunk(c)[1:], mask, spec, sigma0, est.em_max_iter,
        est.em_tol, BOOT_BATCH,
    )  # fmt: skip
    for c in range(-(-inf.n_boot // BOOT_BATCH)):
        ids, F_b, Y_b = chunk(c)
        rows = ids + [ids[-1]] * (BOOT_BATCH - len(ids))
        stacked = jax.tree.map(lambda *xs: jnp.stack(xs), *[pool.params[r] for r in rows])
        post, obj = _own_fits(stacked, F_b, Y_b, mask, sigma0, spec=spec)
        gamma_orig = np.asarray(_gamma_on(stacked, F_obs, Y_obs, spec=spec))
        for i in range(len(ids)):
            params_i = _take(stacked, i)
            rep = FitResult(
                spec, params_i, float(post.loglik[i]), float(obj[i]), _take(post, i), None, None,
                {"n_days": n},
            )  # fmt: skip
            gamma_i = gamma_orig[i]
            if inf.boot_polish and np.isfinite(rep.objective):
                rep_panel = PanelArrays(
                    panel.dates[:n], np.asarray(F_b[i]), np.asarray(Y_b[i]), np.zeros(n, bool),
                    panel.factor_names, panel.tickers,
                )  # fmt: skip
                rep = replace(rep, free=refine.apply_boundary_rules(rep, est))
                rep = refine.polish(rep, rep_panel, est, sigma0)
                params_i = rep.params
                one = jax.tree.map(lambda x: x[None], params_i)
                gamma_i = np.asarray(_gamma_on(one, F_obs, Y_obs, spec=spec)[0])
            r = ids[i]
            reason = exclusion_reason(float(pool.objective[r]), bool(pool.converged[r]))
            if not reason and refine.degeneracy(rep, est):
                reason = "degenerate"
            if reason:
                excluded += 1
                reasons[reason] += 1
                not_finite += int(not np.isfinite(pool.objective[r]))
                continue
            if se_coords is None and not np.isfinite(gamma_i).all():
                raise ValueError(
                    f"bootstrap replicate {ids[i]} of {spec.name} converged and is not "
                    "degenerate, but its smoothed probabilities on the original data are not "
                    "finite even in log space; this is a bug (SPEC 7.5)"
                )
            if se_coords is None:
                perm = align_posterior(gamma_hat, gamma_i)
            else:
                eta_rep = regime_coordinates(np.asarray(to_unconstrained(params_i, spec)), spec)
                perm = align_parameters(eta_hat, eta_rep, se_coords)
            if not np.array_equal(perm, np.arange(spec.K)):
                relabelled += 1
                params_i = permute(params_i, perm)
            replicates.append(params_i)
    return BootstrapResult(
        replicates, inf.n_boot, excluded, relabelled, reasons, pool.iterations, not_finite
    )


def _largest(dev: np.ndarray, share: float) -> float:
    """The share (R + 1)-th largest entry of dev (the 100th for share 0.05 and R = 1,999)."""
    m = max(1, int(np.floor(share * (dev.size + 1) + 1e-9)))
    return float(np.sort(dev)[::-1][min(m, dev.size) - 1])


def decide(
    estimate: float,
    draws: np.ndarray,
    se_obs: float,
    se_rob: float,
    df_rob: int,
    sesoi: float,
    alpha: float = 0.05,
) -> Decision:
    """Symmetric bootstrap and robust difference tests, two one-sided equivalence tests and
    the exclusion bound, with the exact conventions of SPEC 7.8. PLAN I3, tests T36, T42."""
    draws = np.asarray(draws, dtype=np.float64)
    r = draws.size
    shift = draws - estimate
    dev = np.abs(shift)
    t = stats.t(df_rob)
    p_boot = (1 + np.sum(dev >= abs(estimate))) / (r + 1)
    p_rob = float(2.0 * t.sf(abs(estimate) / se_rob))
    p_upper = (1 + np.sum(shift <= estimate - sesoi)) / (r + 1)
    p_lower = (1 + np.sum(shift >= estimate + sesoi)) / (r + 1)
    p_equiv_boot = float(max(p_upper, p_lower))
    p_equiv_rob = float(
        max(t.cdf((estimate - sesoi) / se_rob), t.cdf((-sesoi - estimate) / se_rob))
    )
    return Decision(
        estimate=float(estimate),
        se_obs=float(se_obs),
        se_rob=float(se_rob),
        df_rob=int(df_rob),
        se_boot=float(np.std(draws, ddof=1)),
        p_boot=float(p_boot),
        p_boot_mcse=float(np.sqrt(p_boot * (1 - p_boot) / r)),
        p_rob=p_rob,
        p_dec=float(max(p_boot, p_rob)),
        half_width=max(_largest(dev, alpha), float(t.ppf(1 - alpha / 2)) * se_rob),
        p_equiv_boot=p_equiv_boot,
        p_equiv_rob=p_equiv_rob,
        p_equiv=max(p_equiv_boot, p_equiv_rob),
        exclusion_bound=abs(estimate)
        + max(_largest(dev, 2 * alpha), float(t.ppf(1 - alpha)) * se_rob),
    )


def decide_one_sided(
    estimate: float,
    draws: np.ndarray,
    se_obs: float,
    se_rob: float,
    df_rob: int,
    null: float,
) -> OneSided:
    """One-sided bootstrap and robust tests of theta < null, for the defensive-beta level
    test of SPEC 8.8. PLAN I3, test T47."""
    draws = np.asarray(draws, dtype=np.float64)
    r = draws.size
    p_boot = (1 + np.sum(draws - estimate <= estimate - null)) / (r + 1)
    p_rob = float(stats.t.cdf((estimate - null) / se_rob, df_rob))
    return OneSided(
        estimate=float(estimate),
        null=float(null),
        se_obs=float(se_obs),
        se_rob=float(se_rob),
        df_rob=int(df_rob),
        se_boot=float(np.std(draws, ddof=1)),
        p_boot=float(p_boot),
        p_boot_mcse=float(np.sqrt(p_boot * (1 - p_boot) / r)),
        p_rob=p_rob,
        p_dec=float(max(p_boot, p_rob)),
    )


def classify(p_diff_adjusted: float, p_equiv_adjusted: float, alpha: float) -> str:
    """One of CLASSES from family-adjusted p-values (SPEC 7.8):
    rejected and not equivalent -> meaningful difference; rejected and equivalent -> trivial
    difference; not rejected and equivalent -> equivalent; neither -> inconclusive. PLAN I3."""
    different = p_diff_adjusted <= alpha
    equivalent = p_equiv_adjusted <= alpha
    if different:
        return CLASSES[1] if equivalent else CLASSES[0]
    return CLASSES[2] if equivalent else CLASSES[3]


def diagnostics(
    se_obs: np.ndarray, se_rob: np.ndarray, se_boot: np.ndarray
) -> dict[str, float | bool]:
    """Median and range of se_rob / se_obs and se_obs / se_boot over loadings (SPEC 7.7).
    PLAN I3. A median se_rob / se_obs above 1.1 sets "misspecification"."""
    rob_obs = np.asarray(se_rob, dtype=np.float64) / np.asarray(se_obs, dtype=np.float64)
    obs_boot = np.asarray(se_obs, dtype=np.float64) / np.asarray(se_boot, dtype=np.float64)
    out: dict[str, float | bool] = {}
    for name, ratio in (("rob_obs", rob_obs), ("obs_boot", obs_boot)):
        out[f"{name}_median"] = float(np.median(ratio))
        out[f"{name}_min"] = float(np.min(ratio))
        out[f"{name}_max"] = float(np.max(ratio))
    out["misspecification"] = bool(out["rob_obs_median"] > 1.1)
    return out
