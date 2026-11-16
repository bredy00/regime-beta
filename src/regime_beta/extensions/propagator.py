"""Volatility propagators (exploratory): how a volatility state travels through the regime
chain, and whether the propagated forecasts are calibrated.

The propagator is K(h) = A^h. With filtered probabilities x_t, the regime probabilities h days
ahead are x_t A^h; with the market's mean m_k and variance v_k in regime k, the daily variance
h days ahead is that mixture's E[r^2] - E[r]^2, and the cumulative variance over the next h
days is the sum of those (the regime means make cross-day covariances negligible). The second
eigenvalue modulus |lambda_2| of A sets how fast a volatility state decays to the stationary
level: half-life log(1/2) / log |lambda_2| trading days.

Calibration backtest: realised cumulative squared market returns against the propagated
forecast, by Mincer-Zarnowitz regression (intercept 0 and slope 1 jointly, EWC errors with the
fixed-b F reference of Lazarus, Lewis, Stock and Watson 2018) and by QLIKE loss against a
rolling-variance benchmark. Forecasts are causal when x_t comes from frozen train parameters.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from regime_beta.core.stats import ewc_terms
from regime_beta.extensions.settings import BENCHMARK_WINDOW, HORIZONS


def propagate(probs: np.ndarray, A: np.ndarray, h: int) -> np.ndarray:
    """Regime probabilities h days ahead: probs A^h."""
    return np.asarray(probs, dtype=np.float64) @ np.linalg.matrix_power(np.asarray(A), h)


def stationary(A: np.ndarray) -> np.ndarray:
    w, v = np.linalg.eig(np.asarray(A).T)
    p = np.real(v[:, np.argmin(np.abs(w - 1.0))])
    return p / p.sum()


def spectral(A: np.ndarray) -> dict[str, object]:
    """Eigenvalue moduli of A (largest first), |lambda_2| and the volatility half-life."""
    moduli = np.sort(np.abs(np.linalg.eigvals(np.asarray(A))))[::-1]
    lam2 = float(moduli[1]) if moduli.size > 1 else 0.0
    half = float(np.log(0.5) / np.log(lam2)) if 0.0 < lam2 < 1.0 else float("inf")
    return {"moduli": moduli.tolist(), "lambda2": lam2, "half_life": half if lam2 > 0 else 0.0}


def daily_variance(probs: np.ndarray, m: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Variance of the market return under regime probabilities probs (..., K)."""
    probs = np.asarray(probs, dtype=np.float64)
    first = probs @ m
    return probs @ (v + m**2) - first**2


def cumulative_forecast(
    filtered: np.ndarray, A: np.ndarray, m: np.ndarray, v: np.ndarray, horizon: int
) -> np.ndarray:
    """Sum over j = 1..horizon of the daily variance j days ahead of each row of filtered."""
    probs = np.asarray(filtered, dtype=np.float64)
    total = np.zeros(probs.shape[:-1])
    for _ in range(horizon):
        probs = probs @ np.asarray(A)
        total = total + daily_variance(probs, m, v)
    return total


def impulse_responses(
    A: np.ndarray, m: np.ndarray, v: np.ndarray, horizons: tuple[int, ...]
) -> np.ndarray:
    """(K, len(horizons)): the daily variance h days after starting surely in regime k, minus
    the stationary variance; it decays like |lambda_2|^h."""
    K = np.asarray(A).shape[0]
    base = daily_variance(stationary(A), m, v)
    return np.array(
        [[daily_variance(propagate(np.eye(K)[k], A, h), m, v) - base for h in horizons]
         for k in range(K)]
    )  # fmt: skip


def mincer_zarnowitz(
    realized: np.ndarray, forecast: np.ndarray, terms: int | str = "auto"
) -> dict[str, float]:
    """OLS of realized on [1, forecast] with EWC covariance of the coefficients, and the Wald
    test of (intercept, slope) = (0, 1) referred to F(2, B - 1) (fixed-b, q = 2)."""
    y = np.asarray(realized, dtype=np.float64)
    X = np.column_stack([np.ones(y.size), np.asarray(forecast, dtype=np.float64)])
    n = y.size
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ X.T @ y
    g = X * (y - X @ beta)[:, None]
    b = ewc_terms(n) if terms == "auto" else int(terms)
    b = max(b, 2)
    t = np.arange(1, n + 1)
    j = np.arange(1, b + 1)[:, None]
    lam = np.sqrt(2.0 / n) * (np.cos(np.pi * j * (t - 0.5) / n) @ (g - g.mean(axis=0)))
    omega = lam.T @ lam / b
    cov = n * xtx_inv @ omega @ xtx_inv
    d = beta - np.array([0.0, 1.0])
    wald = float(d @ np.linalg.solve(cov, d))
    f_stat = (b - 1) / (2 * b) * wald
    return {
        "intercept": float(beta[0]), "slope": float(beta[1]),
        "se_intercept": float(np.sqrt(cov[0, 0])), "se_slope": float(np.sqrt(cov[1, 1])),
        "p_joint": float(stats.f.sf(f_stat, 2, b - 1)), "terms": b,
    }  # fmt: skip


def qlike(realized: np.ndarray, forecast: np.ndarray) -> float:
    """Mean QLIKE loss RV/F - log(RV/F) - 1, robust to noise in the realised variance."""
    ratio = np.maximum(np.asarray(realized), 1e-12) / np.asarray(forecast)
    return float(np.mean(ratio - np.log(ratio) - 1.0))


def propagator_backtest(
    r: np.ndarray,
    filtered: np.ndarray,
    A: np.ndarray,
    m: np.ndarray,
    v: np.ndarray,
    start: int,
    horizons: tuple[int, ...] = HORIZONS,
    window: int = BENCHMARK_WINDOW,
) -> pd.DataFrame:
    """Non-overlapping forecasts made on day t for days t+1..t+h, from t = start - 1 on: the
    propagated cumulative variance and a rolling benchmark h * mean(r^2) over the last window
    days, against the realised sum of squared returns."""
    r = np.asarray(r, dtype=np.float64)
    rows = []
    for h in horizons:
        origins = np.arange(start - 1, r.size - h, h)
        realized = np.array([np.sum(r[t + 1 : t + 1 + h] ** 2) for t in origins])
        model = cumulative_forecast(np.asarray(filtered)[origins], A, m, v, h)
        bench = np.array([h * np.mean(r[max(t - window + 1, 0) : t + 1] ** 2) for t in origins])
        mz, mz_bench = mincer_zarnowitz(realized, model), mincer_zarnowitz(realized, bench)
        rows.append({
            "horizon": h, "n": int(origins.size), "mz_intercept": mz["intercept"],
            "mz_slope": mz["slope"], "se_slope": mz["se_slope"], "p_mz": mz["p_joint"],
            "bench_slope": mz_bench["slope"], "p_mz_bench": mz_bench["p_joint"],
            "qlike_model": qlike(realized, model), "qlike_bench": qlike(realized, bench),
        })  # fmt: skip
    return pd.DataFrame(rows)
