"""Parameters as a JAX pytree, ordering, serialisation and the bijector.

SPEC 4.5, 4.6, 6.5 and 6.10.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from regime_beta.core.linalg import cholesky, tril_to_vec, vec_to_tril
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


def _cov_size(d: int, full: bool) -> int:
    return d * (d + 1) // 2 if full else d


def _blocks(spec: ModelSpec) -> list[tuple[str, int]]:
    """(field, number of unconstrained coordinates) in the order of SPEC 4.5."""
    k, f, n = spec.K, spec.F, spec.N
    blocks = [("A", k * (k - 1))]
    if spec.factor_block:
        blocks += [("mu", k * f), ("sigma_f", k * _cov_size(f, True))]
    if spec.has_nu_f:
        blocks.append(("nu_f", k))
    blocks += [("B", k * (f + 1) * n), ("sigma_e", k * _cov_size(n, spec.residual_cov == "full"))]
    if spec.has_nu_e:
        blocks.append(("nu_e", k))
    return blocks


def block_slices(spec: ModelSpec) -> dict[str, slice]:
    """Where each field's coordinates sit in the unconstrained vector."""
    out, start = {}, 0
    for field, size in _blocks(spec):
        out[field] = slice(start, start + size)
        start += size
    return out


def n_params(spec: ModelSpec) -> int:
    """Free-parameter count of SPEC 4.6 (boundary parameters still counted). PLAN M2, T12."""
    return sum(size for _, size in _blocks(spec))


def _cov_names(field: str, k: int, d: int, full: bool) -> list[str]:
    if not full:
        return [f"log {field}[{k}][{i},{i}]" for i in range(d)]
    rows, cols = np.tril_indices(d)
    letter = field.replace("sigma", "L")
    return [
        f"log {letter}[{k}][{r},{c}]" if r == c else f"{letter}[{k}][{r},{c}]"
        for r, c in zip(rows, cols, strict=True)
    ]


def coordinate_names(spec: ModelSpec) -> list[str]:
    """Human-readable name of every coordinate of the full unconstrained vector, in order,
    e.g. "logit A[0,2]", "B[1][2,3]" (used in certificates and the flat-direction rule)."""
    k_all, f, n = spec.K, spec.F, spec.N
    names: list[str] = []
    for field, _ in _blocks(spec):
        for k in range(k_all):
            if field == "A":
                names += [f"logit A[{k},{j}]" for j in range(k_all) if j != k]
            elif field == "mu":
                names += [f"mu[{k}][{j}]" for j in range(f)]
            elif field == "sigma_f":
                names += _cov_names("sigma_f", k, f, True)
            elif field in ("nu_f", "nu_e"):
                names.append(f"logit {field}[{k}]")
            elif field == "B":
                names += [f"B[{k}][{r},{i}]" for r in range(f + 1) for i in range(n)]
            elif field == "sigma_e":
                names += _cov_names("sigma_e", k, n, spec.residual_cov == "full")
    return names


def _nu_to_logit(nu: jax.Array, spec: ModelSpec) -> jax.Array:
    lo, hi = spec.nu_bounds
    z = jnp.clip((nu - lo) / (hi - lo), LOGIT_CLIP, 1.0 - LOGIT_CLIP)
    return jnp.log(z) - jnp.log1p(-z)


def _nu_from_logit(x: jax.Array, spec: ModelSpec) -> jax.Array:
    lo, hi = spec.nu_bounds
    return lo + (hi - lo) * jax.nn.sigmoid(x)


def _off_diagonal(k: int) -> tuple[np.ndarray, np.ndarray]:
    return np.nonzero(~np.eye(k, dtype=bool))


def to_unconstrained(params: Params, spec: ModelSpec) -> jax.Array:
    """Full unconstrained vector of SPEC 4.5: transition logits against the diagonal, lower
    log-Cholesky triangles, clipped nu logits. Finite for every valid parameter. PLAN M2, T16."""
    parts = []
    for field, _ in _blocks(spec):
        if field == "A":
            log_a = jnp.log(jnp.maximum(params.A, A_FLOOR))
            rel = log_a - jnp.diagonal(log_a)[:, None]
            parts.append(rel[_off_diagonal(spec.K)])
        elif field == "mu":
            parts.append(params.mu.reshape(-1))
        elif field == "sigma_f":
            parts.append(tril_to_vec(cholesky(params.sigma_f)).reshape(-1))
        elif field in ("nu_f", "nu_e"):
            parts.append(_nu_to_logit(getattr(params, field), spec))
        elif field == "B":
            parts.append(params.B.reshape(-1))
        elif field == "sigma_e":
            if spec.residual_cov == "full":
                parts.append(tril_to_vec(cholesky(params.sigma_e)).reshape(-1))
            else:
                parts.append(jnp.log(jnp.diagonal(params.sigma_e, axis1=1, axis2=2)).reshape(-1))
    return jnp.concatenate(parts)


def from_unconstrained(eta: jax.Array, spec: ModelSpec) -> Params:
    """Inverse of to_unconstrained. PLAN M2."""
    k, f, n = spec.K, spec.F, spec.N
    empty = jnp.zeros((0,), dtype=eta.dtype)
    out: dict[str, jax.Array] = {"A": jnp.ones((1, 1), dtype=eta.dtype)}
    out |= {name: empty for name in ("mu", "sigma_f", "nu_f", "nu_e")}
    start = 0
    for field, size in _blocks(spec):
        chunk = eta[start : start + size]
        start += size
        if field == "A":
            if k > 1:
                logits = jnp.zeros((k, k), dtype=eta.dtype).at[_off_diagonal(k)].set(chunk)
                out["A"] = jax.nn.softmax(logits, axis=1)
        elif field == "mu":
            out["mu"] = chunk.reshape(k, f)
        elif field == "sigma_f":
            low = vec_to_tril(chunk.reshape(k, -1), f)
            out["sigma_f"] = low @ jnp.swapaxes(low, 1, 2)
        elif field in ("nu_f", "nu_e"):
            out[field] = _nu_from_logit(chunk, spec)
        elif field == "B":
            out["B"] = chunk.reshape(k, f + 1, n)
        elif field == "sigma_e":
            if spec.residual_cov == "full":
                low = vec_to_tril(chunk.reshape(k, -1), n)
                out["sigma_e"] = low @ jnp.swapaxes(low, 1, 2)
            else:
                out["sigma_e"] = jnp.exp(chunk.reshape(k, n))[:, :, None] * jnp.eye(n)
    return Params(**out)


def clamp_nu(params: Params, spec: ModelSpec, margin: float) -> Params:
    """Move every nu within margin of a bound to bound + margin or bound - margin (the bound
    rule of SPEC 6.5); other parameters are unchanged."""
    lo, hi = spec.nu_bounds

    def clamp(nu: jax.Array) -> jax.Array:
        if nu.size == 0:
            return nu
        nu = jnp.where(nu < lo + margin, lo + margin, nu)
        return jnp.where(nu > hi - margin, hi - margin, nu)

    return params._replace(nu_f=clamp(params.nu_f), nu_e=clamp(params.nu_e))


def initial_free_mask(params: Params, xi_counts: np.ndarray, spec: ModelSpec, est: Any) -> FreeMask:
    """Fix transitions with expected count below est.min_transition_count and nu within
    est.bound_margin of a bound (moved to bound -/+ margin by clamp_nu) (SPEC 6.5). PLAN M2."""
    mask = np.ones(n_params(spec), dtype=bool)
    reasons: dict[int, str] = {}
    lo, hi = spec.nu_bounds
    edge = est.bound_margin * (1 + 1e-9)
    for field, where in block_slices(spec).items():
        if field == "A":
            counts = np.asarray(xi_counts)[_off_diagonal(spec.K)]
            for i in np.nonzero(counts < est.min_transition_count)[0]:
                reasons[where.start + int(i)] = "transition count"
        elif field in ("nu_f", "nu_e"):
            nu = np.asarray(getattr(params, field))
            for i in np.nonzero((nu <= lo + edge) | (nu >= hi - edge))[0]:
                reasons[where.start + int(i)] = "nu bound"
    mask[list(reasons)] = False
    return FreeMask(mask=mask, reasons=reasons)


def _take(x: jax.Array, perm: np.ndarray) -> jax.Array:
    return x if x.size == 0 else x[perm]


def permute(params: Params, perm: np.ndarray) -> Params:
    """Reorder regimes; A is permuted on both axes. PLAN M2, test T13."""
    perm = np.asarray(perm)
    return Params(
        A=params.A[np.ix_(perm, perm)],
        mu=_take(params.mu, perm),
        sigma_f=_take(params.sigma_f, perm),
        nu_f=_take(params.nu_f, perm),
        B=params.B[perm],
        sigma_e=params.sigma_e[perm],
        nu_e=_take(params.nu_e, perm),
    )


def order_regimes(
    params: Params, spec: ModelSpec, factor_var: np.ndarray | None = None
) -> np.ndarray:
    """Permutation by ascending market variance V^f_k[Mkt, Mkt] = Sigma_f[k][Mkt, Mkt] times
    nu_k / (nu_k - 2) (Sigma_f alone under Gaussian tails). Without the factor block,
    factor_var must hold the gamma-weighted market variance of SPEC 5.9 for each regime.
    Used for reporting only, never for aligning replicates (SPEC 6.10). PLAN M2, T13."""
    if not spec.factor_block:
        if factor_var is None:
            raise ValueError("without the factor block, factor_var must be given (SPEC 5.9)")
        variance = np.asarray(factor_var, dtype=np.float64)
    else:
        variance = np.asarray(params.sigma_f)[:, 0, 0]
        if spec.tails == "t":
            nu = np.asarray(params.nu_f if spec.scale_link == "independent" else params.nu_e)
            variance = variance * nu / (nu - 2.0)
    return np.argsort(variance, kind="stable")


def stationary_distribution(A: jax.Array) -> jax.Array:
    """Left eigenvector of A for eigenvalue 1, normalised to sum to 1. PLAN M2."""
    k = A.shape[0]
    system = (A.T - jnp.eye(k)).at[-1].set(1.0)
    return jnp.linalg.solve(system, jnp.zeros(k).at[-1].set(1.0))


def to_json(params: Params, spec: ModelSpec) -> dict[str, Any]:
    """Nested lists with floats kept to 17 significant digits. PLAN M2."""
    fields = {
        name: np.asarray(getattr(params, name), dtype=np.float64).tolist()
        for name in Params._fields
    }
    return {"model": spec.name, "fields": fields}


def from_json(obj: dict[str, Any], spec: ModelSpec) -> Params:
    """Inverse of to_json. PLAN M2."""
    if obj.get("model") != spec.name:
        raise ValueError(f"parameters of {obj.get('model')!r} cannot load into {spec.name}")
    fields = obj["fields"]
    return Params(
        **{name: jnp.asarray(np.asarray(fields[name], dtype=np.float64)) for name in Params._fields}
    )
