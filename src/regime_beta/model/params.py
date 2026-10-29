"""Parameters as a JAX pytree, ordering, serialisation and the bijector.

SPEC 4.5, 4.6, 6.5 and 6.10.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import numpy as np

from regime_beta.model.spec import ModelSpec

REGIME_NAMES: dict[int, tuple[str, ...]] = {
    1: ("single",),
    2: ("calm", "stressed"),
    3: ("calm", "neutral", "stressed"),
    4: ("calm", "neutral", "stressed", "crash"),
}
A_FLOOR = 1e-300  # transition probabilities are clipped here before taking logs (SPEC 4.5)
LOGIT_CLIP = 1e-12  # (nu - lo) / (hi - lo) is clipped to [LOGIT_CLIP, 1 - LOGIT_CLIP]


class Params(NamedTuple):
    """Field order is the flattening order of the unconstrained vector (SPEC 4.5).

    Fields switched off by the spec hold empty arrays (factor block off: mu, sigma_f, nu_f;
    nu_f also under a shared scale; both nu fields under Gaussian tails), so every
    configuration has the same pytree structure. Under a shared scale nu_e is the common nu.
    """

    A: jax.Array  # (K, K)
    mu: jax.Array  # (K, F)
    sigma_f: jax.Array  # (K, F, F)
    nu_f: jax.Array  # (K,) or (0,)
    B: jax.Array  # (K, F + 1, N); row 0 intercepts, rows 1..F loadings
    sigma_e: jax.Array  # (K, N, N)
    nu_e: jax.Array  # (K,) or (0,)


class FreeMask(NamedTuple):
    """Which coordinates of the unconstrained vector are estimated; the rest are held fixed
    at their current natural values (SPEC 6.5, 6.7)."""

    mask: np.ndarray  # bool, one entry per coordinate of the full unconstrained vector
    reasons: dict[int, str]  # coordinate -> why it is fixed ("transition count", "nu bound", ...)


def regime_names(K: int) -> tuple[str, ...]:
    """Names by market-variance order; generic names above K = 4."""
    return REGIME_NAMES.get(K, tuple(f"regime_{k}" for k in range(K)))


def n_params(spec: ModelSpec) -> int:
    """Free-parameter count of SPEC 4.6 (boundary parameters still counted). PLAN M2, T12."""
    raise NotImplementedError("model.params.n_params (PLAN M2)")


def coordinate_names(spec: ModelSpec) -> list[str]:
    """Human-readable name of every coordinate of the full unconstrained vector, in order,
    e.g. "logit A[0,2]", "B[1][2,XLK]" (used in certificates and the flat-direction rule)."""
    raise NotImplementedError("model.params.coordinate_names (PLAN M2)")


def to_unconstrained(params: Params, spec: ModelSpec) -> jax.Array:
    """Full unconstrained vector of SPEC 4.5: transition logits against the diagonal, lower
    log-Cholesky triangles, clipped nu logits. Finite for every valid parameter. PLAN M2, T16."""
    raise NotImplementedError("model.params.to_unconstrained (PLAN M2)")


def from_unconstrained(eta: jax.Array, spec: ModelSpec) -> Params:
    """Inverse of to_unconstrained. PLAN M2."""
    raise NotImplementedError("model.params.from_unconstrained (PLAN M2)")


def initial_free_mask(params: Params, xi_counts: np.ndarray, spec: ModelSpec, est: Any) -> FreeMask:
    """Fix transitions with expected count below est.min_transition_count and nu within
    est.bound_margin of a bound (moved to bound -/+ margin) (SPEC 6.5). PLAN M2."""
    raise NotImplementedError("model.params.initial_free_mask (PLAN M2)")


def permute(params: Params, perm: np.ndarray) -> Params:
    """Reorder regimes; A is permuted on both axes. PLAN M2, test T13."""
    raise NotImplementedError("model.params.permute (PLAN M2)")


def order_regimes(
    params: Params, spec: ModelSpec, factor_var: np.ndarray | None = None
) -> np.ndarray:
    """Permutation by ascending market variance V^f_k[Mkt, Mkt] = Sigma_f[k][Mkt, Mkt] times
    nu_k / (nu_k - 2) (Sigma_f alone under Gaussian tails). Without the factor block,
    factor_var must hold the gamma-weighted market variance of SPEC 5.9 for each regime.
    Used for reporting only, never for aligning replicates (SPEC 6.10). PLAN M2, T13."""
    raise NotImplementedError("model.params.order_regimes (PLAN M2)")


def stationary_distribution(A: jax.Array) -> jax.Array:
    """Left eigenvector of A for eigenvalue 1, normalised to sum to 1. PLAN M2."""
    raise NotImplementedError("model.params.stationary_distribution (PLAN M2)")


def to_json(params: Params, spec: ModelSpec) -> dict[str, Any]:
    """Nested lists with floats kept to 17 significant digits. PLAN M2."""
    raise NotImplementedError("model.params.to_json (PLAN M2)")


def from_json(obj: dict[str, Any], spec: ModelSpec) -> Params:
    """Inverse of to_json. PLAN M2."""
    raise NotImplementedError("model.params.from_json (PLAN M2)")
