"""Long-term mean-reverting Wasserstein distance (exploratory).

The h-day-ahead predictive distribution of the market return is a mixture over regimes with
weights x_t A^h. As h grows it reverts to the stationary mixture P_inf; the distance
W_1(P_{t+h|t}, P_inf) measures how far the current state is from the long run, and its decay
over h is the distributional counterpart of the volatility propagator. For two regimes it
decays exactly like |lambda_2|^h.

Empirically, the W_1 distance d_t between the last W days' return distribution and the
long-run distribution is a mean-reverting series. Its AR(1) coefficient is compared with the
same statistic on panels simulated from the fit: if the regime dynamics are right, the data's
distributional mean reversion looks like the model's (a parametric-bootstrap p-value).

W_1 between mixtures that share components is the integral of |F_a - F_b|, computed on a
sinh grid with closed-form Student-t tail integrals beyond it, so heavy tails (nu near 2) do
not bias it.
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import numpy as np
from scipy import stats

from regime_beta.extensions.propagator import propagate, stationary
from regime_beta.model.params import Params
from regime_beta.model.spec import ModelSpec

GRID_POINTS = 4001
GRID_REACH = 400.0  # the grid spans +-400 of the largest scale around the centre


def _cdf(z: np.ndarray, df: float) -> np.ndarray:
    return stats.norm.cdf(z) if np.isinf(df) else stats.t.cdf(z, df)


def _excess(c: float, loc: float, scale: float, df: float) -> float:
    """E[(X - c)^+] for X = loc + scale T_df (normal when df is infinite)."""
    z = (c - loc) / scale
    if np.isinf(df):
        return float(scale * (stats.norm.pdf(z) - z * stats.norm.sf(z)))
    return float(scale * ((df + z**2) / (df - 1) * stats.t.pdf(z, df) - z * stats.t.sf(z, df)))


def wasserstein_1(
    w_a: np.ndarray, w_b: np.ndarray, loc: np.ndarray, scale: np.ndarray, df: np.ndarray
) -> float:
    """W_1 between the mixtures sum_k w_k t(loc_k, scale_k, df_k) with weights w_a and w_b."""
    dw = np.asarray(w_a, dtype=np.float64) - np.asarray(w_b, dtype=np.float64)
    if not np.any(dw):
        return 0.0
    centre, spread = float(np.mean(loc)), float(np.max(scale))
    u = np.linspace(-np.arcsinh(GRID_REACH), np.arcsinh(GRID_REACH), GRID_POINTS)
    x = centre + spread * np.sinh(u)
    diff = sum(dw[k] * _cdf((x - loc[k]) / scale[k], df[k]) for k in range(dw.size))
    inner = float(np.trapezoid(np.abs(diff), x))
    right = abs(sum(dw[k] * _excess(x[-1], loc[k], scale[k], df[k]) for k in range(dw.size)))
    left = abs(sum(dw[k] * _excess(2 * loc[k] - x[0], loc[k], scale[k], df[k])
                   for k in range(dw.size)))  # fmt: skip
    return inner + right + left


def empirical_w1(a: np.ndarray, b: np.ndarray, points: int = 400) -> float:
    """W_1 between two samples: the mean gap of their quantile functions on a midpoint grid."""
    u = (np.arange(points) + 0.5) / points
    return float(np.mean(np.abs(np.quantile(a, u) - np.quantile(b, u))))


def market_components(
    params: Params, spec: ModelSpec, mu_f: np.ndarray | None = None, V_f: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(loc, scale, df) of the market factor's marginal in each regime: a t with nu_f, or
    with the common nu under a shared scale (the marginal of a joint t), or normal; without
    the factor block, the normal approximation from SPEC 5.9's moments."""
    K = spec.K
    if not spec.factor_block:
        return np.asarray(mu_f)[:, 0], np.sqrt(np.asarray(V_f)[:, 0, 0]), np.full(K, np.inf)
    loc = np.asarray(params.mu)[:, 0]
    scale = np.sqrt(np.asarray(params.sigma_f)[:, 0, 0])
    if spec.tails == "gaussian":
        return loc, scale, np.full(K, np.inf)
    nu = params.nu_f if spec.scale_link == "independent" else params.nu_e
    return loc, scale, np.asarray(nu, dtype=np.float64)


def reversion_curve(
    x: np.ndarray, A: np.ndarray, components: tuple, horizons: tuple[int, ...]
) -> np.ndarray:
    """W_1(P_{t+h|t}, P_inf) for each h, from regime probabilities x."""
    p = stationary(A)
    return np.array([wasserstein_1(propagate(x, A, h), p, *components) for h in horizons])


def curve_half_life(horizons: tuple[int, ...], curve: np.ndarray) -> float:
    """Days for the curve to halve from its first horizon, by log-linear interpolation."""
    h, c = np.asarray(horizons, dtype=np.float64), np.asarray(curve, dtype=np.float64)
    target = np.log(c[0] / 2.0)
    logs = np.log(np.maximum(c, 1e-300))
    below = np.flatnonzero(logs <= target)
    if below.size == 0:
        return float("inf")
    i = int(below[0])
    frac = (logs[i - 1] - target) / (logs[i - 1] - logs[i])
    return float(h[i - 1] + frac * (h[i] - h[i - 1]) - h[0])


def rolling_distance(r: np.ndarray, window: int, points: int = 200) -> np.ndarray:
    """d_t = W_1(last `window` returns, all returns) for t = window - 1, ..., T - 1."""
    r = np.asarray(r, dtype=np.float64)
    u = (np.arange(points) + 0.5) / points
    windows = np.lib.stride_tricks.sliding_window_view(r, window)
    return np.mean(np.abs(np.quantile(windows, u, axis=1) - np.quantile(r, u)[:, None]), axis=0)


def ar1(series: np.ndarray) -> tuple[float, float]:
    """(phi, half-life) of an AR(1) fitted by OLS with an intercept."""
    s = np.asarray(series, dtype=np.float64)
    X = np.column_stack([np.ones(s.size - 1), s[:-1]])
    phi = float(np.linalg.lstsq(X, s[1:], rcond=None)[0][1])
    half = float(np.log(0.5) / np.log(phi)) if 0.0 < phi < 1.0 else float("inf")
    return phi, half


def reversion_check(
    r_obs: np.ndarray,
    simulate_market: Callable[[jax.Array], np.ndarray],
    keys: list[jax.Array],
    window: int,
) -> dict[str, object]:
    """AR(1) of the observed rolling W_1 series against the same statistic on series
    simulated from the fit; the two-sided parametric-bootstrap p-value."""
    phi_obs, half_obs = ar1(rolling_distance(r_obs, window))
    sims = np.array([ar1(rolling_distance(simulate_market(k), window))[0] for k in keys])
    below = (1 + np.sum(sims <= phi_obs)) / (sims.size + 1)
    above = (1 + np.sum(sims >= phi_obs)) / (sims.size + 1)
    return {
        "phi_observed": phi_obs, "half_life_observed": half_obs,
        "phi_simulated_median": float(np.median(sims)),
        "phi_simulated_5": float(np.quantile(sims, 0.05)),
        "phi_simulated_95": float(np.quantile(sims, 0.95)),
        "p_value": float(min(1.0, 2 * min(below, above))), "simulations": int(sims.size),
    }  # fmt: skip
