"""Calibration of marginal predictive densities (SPEC 8.6).

For each forecaster and sector: the PIT u_t = P(y_it <= observed | f_t, I_t-1), the coverage of
the central 98% interval with Kupiec's test, and the Ljung-Box(10) test on squared PIT z-scores
for volatility clustering the forecaster left unexplained. The Berkowitz test is deliberately
not used: in the prototype it rejected a misspecified forecaster less often than its size.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import special, stats

PIT_CLIP = 1e-12  # PITs are kept inside (0, 1) before the inverse normal


def hmm_marginal_pit(
    predicted: np.ndarray,
    a: np.ndarray,
    loc: np.ndarray,
    scale: np.ndarray,
    df: np.ndarray,
    y: np.ndarray,
) -> np.ndarray:
    """(T, N) PITs of the regime mixture: weights proportional to predicted(t, k) exp(a(t, k)),
    univariate t marginals with the given location (T, K, N), scale (T, K, N) and df (K,) or
    (T, K). PLAN V6.

    An infinite df gives the normal marginal (Gaussian tails)."""
    pred = np.asarray(predicted, dtype=np.float64)
    T, K = pred.shape
    with np.errstate(divide="ignore"):
        log_w = np.log(pred) + np.asarray(a, dtype=np.float64)
    weights = np.exp(log_w - special.logsumexp(log_w, axis=1, keepdims=True))  # (T, K)
    z = (np.asarray(y, dtype=np.float64)[:, None, :] - loc) / scale  # (T, K, N)
    df = np.broadcast_to(np.asarray(df, dtype=np.float64), (T, K))[:, :, None]
    cdf = np.where(np.isinf(df), stats.norm.cdf(z), stats.t.cdf(z, np.where(np.isinf(df), 1.0, df)))
    return np.einsum("tk,tkn->tn", weights, cdf)


def kupiec(pit: np.ndarray, level: float = 0.98) -> tuple[float, int, float]:
    """(coverage, days outside, p-value): the share of PITs inside the central interval
    [(1 - level)/2, (1 + level)/2], the number outside it, and Kupiec's likelihood-ratio
    p-value (chi-squared, 1 df) for an outside rate of 1 - level. PLAN V6, test T41."""
    u = np.asarray(pit, dtype=np.float64)
    u = u[np.isfinite(u)]
    n = u.size
    lo, hi = (1.0 - level) / 2.0, (1.0 + level) / 2.0
    x = int(np.sum((u < lo) | (u > hi)))
    rate0 = 1.0 - level
    rate = x / n
    lr = -2.0 * (
        special.xlogy(n - x, 1.0 - rate0) + special.xlogy(x, rate0)
        - special.xlogy(n - x, 1.0 - rate) - special.xlogy(x, rate)
    )  # fmt: skip
    return 1.0 - rate, x, float(stats.chi2.sf(max(lr, 0.0), 1))


def ljung_box_squared(pit: np.ndarray, lags: int = 10) -> tuple[float, float]:
    """(Q, p-value) of the Ljung-Box test on squared, demeaned PIT z-scores. PLAN V6, T41."""
    u = np.asarray(pit, dtype=np.float64)
    u = u[np.isfinite(u)]
    z = stats.norm.ppf(np.clip(u, PIT_CLIP, 1.0 - PIT_CLIP))
    s = z**2 - np.mean(z**2)
    n = s.size
    denominator = float(s @ s)
    rho = np.array([float(s[k:] @ s[:-k]) / denominator for k in range(1, lags + 1)])
    q = float(n * (n + 2) * np.sum(rho**2 / (n - np.arange(1, lags + 1))))
    return q, float(stats.chi2.sf(q, lags))


def calibration_table(
    pits: dict[str, np.ndarray], tickers: tuple[str, ...], level: float = 0.98, lags: int = 10
) -> pd.DataFrame:
    """Rows of oos/calibration.csv for every forecaster and sector, PITs (T, N) restricted
    to test days (SPEC 8.6, 9.5). PLAN V6.

    Days with a missing PIT (outside the forecaster's test days) are left out."""
    rows = []
    for name, pit in pits.items():
        for i, ticker in enumerate(tickers):
            u = np.asarray(pit, dtype=np.float64)[:, i]
            u = u[np.isfinite(u)]
            coverage, outside, p_kupiec = kupiec(u, level)
            q, p_lb = ljung_box_squared(u, lags)
            rows.append({
                "forecaster": name, "ticker": ticker, "n": int(u.size), "level": float(level),
                "coverage": coverage, "n_outside": outside, "p_kupiec": p_kupiec,
                "lb_lags": int(lags), "lb_stat": q, "p_ljung_box_sq": p_lb,
            })  # fmt: skip
    frame = pd.DataFrame(rows)
    for column in ("forecaster", "ticker"):
        if column in frame:
            frame[column] = frame[column].astype("string")
    return frame
