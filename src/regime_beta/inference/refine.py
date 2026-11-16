"""Boundary rules, L-BFGS polish, flat-direction rule, Newton refinement, the certificate and
degeneracy (SPEC 6.5 to 6.9)."""

from __future__ import annotations

import os
from dataclasses import replace
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from scipy import linalg, optimize

from regime_beta.config import EstimationConfig
from regime_beta.core.arrays import PanelArrays
from regime_beta.inference.em import Certificate, FitResult, day_mask, fit_result
from regime_beta.model.likelihood import PooledScale, objective
from regime_beta.model.params import (
    FreeMask,
    Params,
    clamp_nu,
    coordinate_names,
    from_unconstrained,
    initial_free_mask,
    n_params,
    to_unconstrained,
)
from regime_beta.model.spec import ModelSpec

POLISH_FTOL = 1e-15
POLISH_MAXCOR = 30
POLISH_REL_TOL = 1e-9  # a polish may not lower the EM objective by more than this (SPEC 6.6)
FLAT_SHARE = 0.9  # a coordinate with |v_i| above this in the unit weakest eigenvector is fixed
FLAT_MAX_FIXES = 10
STEP_REL_TOL = 1e-12  # a Newton step may not lower the objective by more than this (SPEC 6.7)
MAX_HALVINGS = 40


def _eta_objective(
    eta: jax.Array,
    F: jax.Array,
    Y: jax.Array,
    mask: jax.Array,
    sigma0: PooledScale | None,
    spec: ModelSpec,
) -> jax.Array:
    return objective(from_unconstrained(eta, spec), F, Y, spec, sigma0, mask)


_value_and_grad = jax.jit(jax.value_and_grad(_eta_objective), static_argnames=("spec",))
_gradient = jax.grad(_eta_objective)
HESSIAN_BLOCK = 32  # directions per block when the backend reports no memory analysis
MAX_BLOCK = 64
HESSIAN_BUDGET_MB = 1536  # temporary memory of one block; REGIME_BETA_HESSIAN_MB overrides
_BLOCK_SIZES: dict[tuple, int] = {}


@partial(jax.jit, static_argnames=("spec",))
def _hessian_columns(
    eta: jax.Array,
    tangents: jax.Array,
    F: jax.Array,
    Y: jax.Array,
    mask: jax.Array,
    sigma0: PooledScale | None,
    spec: ModelSpec,
) -> jax.Array:
    """(b, p) Hessian-vector products along b tangents, forward over reverse (SPEC 7.1).
    jax.hessian takes every direction at once: about 4.4 MB each at K = 4 and the real
    size, 2.8 GB in all, which ran out of memory."""

    def along(v: jax.Array) -> jax.Array:
        def grad(e: jax.Array) -> jax.Array:
            return _gradient(e, F, Y, mask, sigma0, spec)

        return jax.jvp(grad, (eta,), (v,))[1]

    return jax.vmap(along)(tangents)


def hessian_block(
    eta: np.ndarray,
    F: jax.Array,
    Y: jax.Array,
    mask: jax.Array,
    sigma0: PooledScale | None,
    spec: ModelSpec,
) -> int:
    """Directions per Hessian block (resource guard): the largest power of two up to 64 whose
    temporary memory, as XLA's memory analysis of the compiled block reports it, fits the
    budget. Depends only on the shapes and the budget, so runs on one machine stay identical;
    32 when the backend reports no analysis."""
    key = (spec, tuple(F.shape), tuple(Y.shape), int(eta.size))
    if key not in _BLOCK_SIZES:
        budget = float(os.environ.get("REGIME_BETA_HESSIAN_MB", HESSIAN_BUDGET_MB)) * 2**20
        probe = 4
        try:
            tangents = jnp.zeros((probe, eta.size))
            lowered = _hessian_columns.lower(
                jnp.asarray(eta), tangents, F, Y, mask, sigma0, spec=spec
            )
            per = lowered.compile().memory_analysis().temp_size_in_bytes / probe
            size = int(2 ** np.floor(np.log2(max(budget / max(per, 1.0), 1.0))))
        except (AttributeError, RuntimeError, TypeError, ValueError):
            size = HESSIAN_BLOCK
        _BLOCK_SIZES[key] = min(max(size, 1), MAX_BLOCK)
    return _BLOCK_SIZES[key]


class Objective:
    """O(eta) of one fit on its masked sample, as NumPy values for SciPy."""

    def __init__(self, fit: FitResult, panel: PanelArrays, sigma0: PooledScale | None) -> None:
        self.spec = fit.spec
        self.sigma0 = sigma0
        self.F, self.Y = jnp.asarray(panel.F), jnp.asarray(panel.Y)
        self.mask = day_mask(panel.T, fit.diagnostics.get("n_days"))

    def value_and_grad(self, eta: np.ndarray) -> tuple[float, np.ndarray]:
        v, g = _value_and_grad(
            jnp.asarray(eta), self.F, self.Y, self.mask, self.sigma0, spec=self.spec
        )
        return float(v), np.asarray(g)

    def information(self, eta: np.ndarray, free: np.ndarray) -> np.ndarray:
        """I = -d2 O / d eta2 on the free coordinates, symmetrised; only the free columns
        are computed, hessian_block() directions at a time."""
        free = np.asarray(free)
        p = np.asarray(eta).size
        rows = []
        size = hessian_block(np.asarray(eta), self.F, self.Y, self.mask, self.sigma0, self.spec)
        for start in range(0, free.size, size):
            chunk = free[start : start + size]
            tangents = np.zeros((size, p))
            tangents[np.arange(chunk.size), chunk] = 1.0
            block = _hessian_columns(
                jnp.asarray(eta), jnp.asarray(tangents), self.F, self.Y, self.mask,
                self.sigma0, spec=self.spec,
            )  # fmt: skip
            rows.append(np.asarray(block)[: chunk.size][:, free])
        info = -np.concatenate(rows) if rows else np.zeros((0, 0))
        return 0.5 * (info + info.T)

    def result(self, eta: np.ndarray, like: FitResult, **diagnostics: object) -> FitResult:
        params = from_unconstrained(jnp.asarray(eta), self.spec)
        return self.wrap(params, like, **diagnostics)

    def wrap(self, params: Params, like: FitResult, **diagnostics: object) -> FitResult:
        out = fit_result(
            params,
            self.F,
            self.Y,
            self.mask,
            self.spec,
            self.sigma0,
            like.diagnostics | diagnostics,
        )
        return replace(out, free=like.free)


def _free(fit: FitResult) -> FreeMask:
    if fit.free is not None:
        return fit.free
    return FreeMask(mask=np.ones(n_params(fit.spec), dtype=bool), reasons={})


def _n_days(fit: FitResult) -> int:
    return int(fit.diagnostics.get("n_days", fit.posterior.gamma.shape[0]))


def apply_boundary_rules(fit: FitResult, est: EstimationConfig) -> FreeMask:
    """Count rule for transitions and bound rule for nu (SPEC 6.5), added to the coordinates
    the fit already holds fixed. Transition counts sum xi over the sample's transitions only.
    The caller moves a nu at a bound to bound -/+ margin with clamp_nu. PLAN E3, test T32."""
    counts = np.asarray(fit.posterior.xi)[: _n_days(fit) - 1].sum(axis=0)
    rules = initial_free_mask(fit.params, counts, fit.spec, est)
    if fit.free is None:
        return rules
    reasons = rules.reasons | fit.free.reasons
    return FreeMask(mask=fit.free.mask & rules.mask, reasons=reasons)


def polish(
    fit: FitResult, panel: PanelArrays, est: EstimationConfig, sigma0: PooledScale | None
) -> FitResult:
    """Minimise -O(eta) over the free coordinates with SciPy L-BFGS-B on a jitted JAX
    value_and_grad; reject a result that lowers the objective (SPEC 6.6). PLAN E3.

    Starts from the EM point with every nu at a bound moved inside (SPEC 6.5), then
    re-applies the boundary rules once and records what they newly fix in
    diagnostics["newly_fixed"]; "polish_rejected" flags a rejected result."""
    problem = Objective(fit, panel, sigma0)
    free = _free(fit)
    start = replace(fit, params=clamp_nu(fit.params, fit.spec, est.bound_margin), free=free)
    eta0 = np.asarray(to_unconstrained(start.params, fit.spec))
    idx = np.flatnonzero(free.mask)

    def negative(x: np.ndarray) -> tuple[float, np.ndarray]:
        eta = eta0.copy()
        eta[idx] = x
        v, g = problem.value_and_grad(eta)
        if not np.isfinite(v):
            return np.inf, np.zeros_like(x)
        return -v, -g[idx]

    iterations = 0
    eta = eta0
    if idx.size:
        res = optimize.minimize(
            negative,
            eta0[idx],
            jac=True,
            method="L-BFGS-B",
            options={
                "gtol": est.polish_gtol,
                "ftol": POLISH_FTOL,
                "maxiter": est.polish_max_iter,
                "maxcor": POLISH_MAXCOR,
            },
        )
        eta = eta0.copy()
        eta[idx] = res.x
        iterations = int(res.nit)
    polished = problem.result(eta, start)
    floor = fit.objective - POLISH_REL_TOL * abs(fit.objective)
    rejected = not (np.isfinite(polished.objective) and polished.objective >= floor)
    out = problem.wrap(start.params, start) if rejected else polished

    rules = apply_boundary_rules(out, est)
    newly = sorted(set(rules.reasons) - set(free.reasons))
    if newly:
        out = problem.wrap(
            clamp_nu(out.params, fit.spec, est.bound_margin), replace(out, free=rules)
        )
    names = coordinate_names(fit.spec)
    return replace(
        out,
        free=rules,
        diagnostics=out.diagnostics
        | {
            "polish_rejected": rejected,
            "polish_iterations": iterations,
            "newly_fixed": [names[i] for i in newly],
        },
    )


def fix_flat_directions(
    fit: FitResult, panel: PanelArrays, est: EstimationConfig, sigma0: PooledScale | None
) -> FreeMask:
    """Fix single coordinates that dominate the weakest eigenvector until the information is
    positive definite with condition number <= info_max_condition (SPEC 6.7). PLAN E3, T32.

    A coordinate dominates when it carries more than 0.9 of the unit eigenvector's length
    (|v_i| > 0.9). At most 10 coordinates are fixed; if the weakest direction is spread over
    several coordinates the rule stops and certify reports the fit as uncertified."""
    problem = Objective(fit, panel, sigma0)
    free = _free(fit)
    eta = np.asarray(to_unconstrained(fit.params, fit.spec))
    mask = free.mask.copy()
    reasons = dict(free.reasons)
    info = problem.information(eta, np.arange(mask.size))
    for _ in range(FLAT_MAX_FIXES):
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            break
        w, v = np.linalg.eigh(info[np.ix_(idx, idx)])
        if w[0] > 0 and w[-1] <= est.info_max_condition * w[0]:
            break
        weakest = v[:, 0]
        j = int(np.argmax(np.abs(weakest)))
        if abs(weakest[j]) <= FLAT_SHARE:
            break
        mask[idx[j]] = False
        reasons[int(idx[j])] = "flat direction"
    return FreeMask(mask=mask, reasons=reasons)


def newton_refine(
    fit: FitResult, panel: PanelArrays, est: EstimationConfig, sigma0: PooledScale | None
) -> FitResult:
    """Newton steps on the exact Hessian with backtracking until max|grad| <= newton_gtol
    (SPEC 6.7). PLAN E3, test T18.

    Each step solves I d = g by Cholesky and halves t from 1 while the objective drops by
    more than 1e-12 in relative terms. Stops early when I is not positive definite or no
    step length is acceptable. diagnostics["newton_steps"] counts the accepted steps."""
    problem = Objective(fit, panel, sigma0)
    free = _free(fit)
    idx = np.flatnonzero(free.mask)
    eta = np.asarray(to_unconstrained(fit.params, fit.spec))
    value, grad = problem.value_and_grad(eta)
    steps = 0
    for _ in range(est.newton_max_steps):
        if idx.size == 0 or np.max(np.abs(grad[idx])) < est.newton_gtol:
            break
        try:
            factor = linalg.cho_factor(problem.information(eta, idx), lower=True)
        except linalg.LinAlgError:
            break
        direction = linalg.cho_solve(factor, grad[idx])
        t, accepted = 1.0, False
        for _ in range(MAX_HALVINGS):
            trial = eta.copy()
            trial[idx] += t * direction
            v_new, g_new = problem.value_and_grad(trial)
            if np.isfinite(v_new) and v_new >= value - STEP_REL_TOL * abs(value):
                accepted = True
                break
            t *= 0.5
        if not accepted:
            break
        eta, value, grad = trial, v_new, g_new
        steps += 1
    return problem.result(eta, replace(fit, free=free), newton_steps=steps)


def ridge_influence(fit: FitResult) -> float:
    """Largest lambda / (n_k eig_min(Sigma_k)) over regimes and scale blocks (SPEC 4.4)."""
    n_k = np.asarray(fit.posterior.gamma)[: _n_days(fit)].sum(axis=0)
    scales = [np.asarray(fit.params.sigma_e)]
    if fit.spec.factor_block:
        scales.append(np.asarray(fit.params.sigma_f))
    worst = 0.0
    for sigma in scales:
        eig_min = np.linalg.eigvalsh(sigma)[:, 0]
        worst = max(worst, float(np.max(fit.spec.ridge / (n_k * eig_min))))
    return worst


def degeneracy(fit: FitResult, est: EstimationConfig) -> str:
    """Why the fit is degenerate (SPEC 6.9), or "" if it is not: a regime with fewer than
    min_occupancy effective sample days, a scale matrix with condition number above
    max_condition, or an objective that is not finite. PLAN E3."""
    reasons = []
    if not np.isfinite(fit.objective):
        reasons.append("objective not finite")
    gamma = np.asarray(fit.posterior.gamma)[: _n_days(fit)]
    n_k = gamma.sum(axis=0)
    if not np.all(n_k >= est.min_occupancy):
        reasons.append(f"occupancy {np.nanmin(n_k):.1f} effective days below {est.min_occupancy}")
    scales = [np.asarray(fit.params.sigma_e)]
    if fit.spec.factor_block:
        scales.append(np.asarray(fit.params.sigma_f))
    for sigma in scales:
        if not np.isfinite(sigma).all():
            reasons.append("scale matrix not finite")
            break
        eig = np.linalg.eigvalsh(sigma)
        if not np.all((eig[:, 0] > 0) & (eig[:, -1] <= est.max_condition * eig[:, 0])):
            reasons.append(f"scale condition above {est.max_condition:g}")
            break
    return "; ".join(reasons)


def certify(
    fit: FitResult, panel: PanelArrays, est: EstimationConfig, sigma0: PooledScale | None
) -> Certificate:
    """Gradient, information and degeneracy checks of SPEC 6.8. PLAN E3.

    An information matrix that is not positive definite or too ill-conditioned is reported
    with the three largest coordinates of its weakest eigenvector."""
    problem = Objective(fit, panel, sigma0)
    free = _free(fit)
    idx = np.flatnonzero(free.mask)
    names = coordinate_names(fit.spec)
    eta = np.asarray(to_unconstrained(fit.params, fit.spec))
    _, grad = problem.value_and_grad(eta)
    grad_max = float(np.max(np.abs(grad[idx]))) if idx.size else 0.0
    reasons = []
    if not grad_max <= est.grad_tol:
        reasons.append(f"gradient {grad_max:.3g} above {est.grad_tol:g}")
    eig_min = eig_max = condition = float("nan")
    if idx.size:
        w, v = np.linalg.eigh(problem.information(eta, idx))
        eig_min, eig_max = float(w[0]), float(w[-1])
        condition = eig_max / eig_min if eig_min > 0 else float("inf")
        if not (eig_min > 0 and condition <= est.info_max_condition):
            top = np.argsort(-np.abs(v[:, 0]), kind="stable")[:3]
            reasons.append("flat direction: " + ", ".join(names[idx[i]] for i in top))
    degenerate = degeneracy(fit, est)
    if degenerate:
        reasons.append("degenerate: " + degenerate)
    return Certificate(
        grad_max_abs=grad_max,
        eig_min=eig_min,
        eig_max=eig_max,
        condition=condition,
        newton_steps=int(fit.diagnostics.get("newton_steps", 0)),
        ridge_influence=ridge_influence(fit),
        fixed={names[i]: reason for i, reason in sorted(free.reasons.items())},
        certified=not reasons,
        reason="; ".join(reasons),
    )
