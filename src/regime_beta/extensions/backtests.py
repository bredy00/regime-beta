"""Backtests of the predictive distributions and of the beta forecasts (exploratory).

Necessary conditions for a correct predictive distribution, each testable alone:
- unconditional coverage of a tail at level alpha (Kupiec 1995, proportion of failures);
- independence of the tail hits (Christoffersen 1998, first-order Markov alternative);
- uniform PITs (Kolmogorov-Smirnov);
- the cumulative tail violations of Du and Escanciano (2017), an expected-shortfall backtest
  that needs the PITs only.
Joint tests, with power against level and clustering failures at once:
- conditional coverage LR_cc = LR_uc + LR_ind (Christoffersen 1998);
- the dynamic quantile test of Engle and Manganelli (2004) on lagged hits.
No finite battery proves a forecaster right: failing a necessary condition falsifies it, and
passing every check is the strongest evidence these data can give. Reported without decisions.

The economic backtest hedges each sector's return with a forecaster's market beta and compares
the squared hedging errors of two forecasters with the score tests of SPEC 8.5.
"""

from __future__ import annotations

import jax
import numpy as np
import pandas as pd
from scipy import special, stats

from regime_beta.core.stats import equal_score_test
from regime_beta.extensions.settings import DQ_LAGS, TAIL_LEVELS


def _finite(pit: np.ndarray) -> np.ndarray:
    u = np.asarray(pit, dtype=np.float64)
    return u[np.isfinite(u)]


def pof_test(hits: np.ndarray, alpha: float) -> tuple[float, float, float]:
    """(hit rate, LR_uc, p): Kupiec's proportion-of-failures test of a hit rate alpha."""
    h = np.asarray(hits, dtype=bool)
    n, x = h.size, int(h.sum())
    rate = x / n
    lr = -2.0 * (
        special.xlogy(n - x, 1 - alpha) + special.xlogy(x, alpha)
        - special.xlogy(n - x, 1 - rate) - special.xlogy(x, rate)
    )  # fmt: skip
    return rate, float(max(lr, 0.0)), float(stats.chi2.sf(max(lr, 0.0), 1))


def independence_test(hits: np.ndarray) -> tuple[float, float]:
    """(LR_ind, p): Christoffersen's test of first-order Markov dependence of the hits."""
    h = np.asarray(hits, dtype=np.int64)
    prev, nxt = h[:-1], h[1:]
    n00 = int(np.sum((prev == 0) & (nxt == 0)))
    n01 = int(np.sum((prev == 0) & (nxt == 1)))
    n10 = int(np.sum((prev == 1) & (nxt == 0)))
    n11 = int(np.sum((prev == 1) & (nxt == 1)))
    if n01 + n11 == 0 or n10 + n11 == 0:
        return 0.0, 1.0
    pi0, pi1 = n01 / (n00 + n01), n11 / (n10 + n11)
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)
    restricted = special.xlogy(n00 + n10, 1 - pi) + special.xlogy(n01 + n11, pi)
    free = (special.xlogy(n00, 1 - pi0) + special.xlogy(n01, pi0)
            + special.xlogy(n10, 1 - pi1) + special.xlogy(n11, pi1))  # fmt: skip
    lr = max(-2.0 * (restricted - free), 0.0)
    return float(lr), float(stats.chi2.sf(lr, 1))


def conditional_coverage(hits: np.ndarray, alpha: float) -> tuple[float, float]:
    """(LR_cc, p) = LR_uc + LR_ind against chi-squared with 2 df (Christoffersen 1998)."""
    lr = pof_test(hits, alpha)[1] + independence_test(hits)[0]
    return float(lr), float(stats.chi2.sf(lr, 2))


def dq_test(hits: np.ndarray, alpha: float, lags: int = DQ_LAGS) -> tuple[float, float]:
    """(DQ, p): Engle and Manganelli's dynamic quantile test, hits minus alpha regressed on a
    constant and their own lags; chi-squared with the rank of the regressors as df."""
    h = np.asarray(hits, dtype=np.float64) - alpha
    y = h[lags:]
    X = np.column_stack([np.ones(y.size)] + [h[lags - j : h.size - j] for j in range(1, lags + 1)])
    beta, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    fitted = X @ beta
    dq = float(fitted @ fitted) / (alpha * (1 - alpha))
    return dq, float(stats.chi2.sf(dq, rank))


def es_violation_test(pit: np.ndarray, alpha: float) -> tuple[float, float]:
    """(U, p): Du and Escanciano's unconditional ES backtest. H_t = (alpha - u_t)/alpha on tail
    days and 0 otherwise has mean alpha/2 and variance alpha (1/3 - alpha/4) when the PITs are
    uniform, so U = sqrt(n) (mean(H) - alpha/2) / sd is standard normal."""
    u = _finite(pit)
    H = np.where(u <= alpha, (alpha - u) / alpha, 0.0)
    z = np.sqrt(u.size) * (H.mean() - alpha / 2) / np.sqrt(alpha * (1 / 3 - alpha / 4))
    return float(z), float(2 * stats.norm.sf(abs(z)))


def backtest_table(
    pits: dict[str, np.ndarray], tickers: tuple[str, ...], levels: tuple[float, ...] = TAIL_LEVELS
) -> pd.DataFrame:
    """One row per forecaster, ticker, tail and level: hits, rate and the p-values of every
    necessary and joint check; PITs (T, N) with NaN outside the test days."""
    rows = []
    for name, pit in pits.items():
        for i, ticker in enumerate(tickers):
            u_all = _finite(np.asarray(pit)[:, i])
            p_ks = float(stats.kstest(u_all, "uniform").pvalue)
            for tail in ("lower", "upper"):
                u = u_all if tail == "lower" else 1.0 - u_all
                for alpha in levels:
                    hits = u < alpha
                    rate, _, p_pof = pof_test(hits, alpha)
                    p_ind = independence_test(hits)[1]
                    p_cc = conditional_coverage(hits, alpha)[1]
                    p_dq = dq_test(hits, alpha)[1]
                    es_u, p_es = es_violation_test(u, alpha)
                    rows.append({
                        "forecaster": name, "ticker": ticker, "tail": tail, "level": alpha,
                        "n": int(u.size), "hits": int(hits.sum()), "rate": rate,
                        "p_pof": p_pof, "p_ind": p_ind, "p_ks": p_ks, "es_u": es_u,
                        "p_es": p_es, "p_cc": p_cc, "p_dq": p_dq,
                        "necessary_ok": bool(min(p_pof, p_ind, p_ks, p_es) > 0.05),
                        "joint_ok": bool(min(p_cc, p_dq) > 0.05),
                    })  # fmt: skip
    frame = pd.DataFrame(rows)
    for column in ("forecaster", "ticker", "tail"):
        if column in frame:
            frame[column] = frame[column].astype("string")
    return frame


def hedge_backtest(
    y: np.ndarray,
    f_mkt: np.ndarray,
    betas: dict[str, np.ndarray],
    days: np.ndarray,
    reference: str,
    key: jax.Array,
    sb_resamples: int = 999,
    tickers: tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """Hedge sector i with forecaster A's market beta: error e_t = y_it - beta_it f_t. Compare
    each forecaster's squared errors with the reference's by the score tests of SPEC 8.5
    (scores -e^2) on the days where both betas exist; mse_ratio below 1 favours A."""
    y, f = np.asarray(y, dtype=np.float64), np.asarray(f_mkt, dtype=np.float64)
    rows = []
    for name, beta in betas.items():
        if name == reference:
            continue
        for i in range(y.shape[1]):
            a, b = np.asarray(beta)[:, i], np.asarray(betas[reference])[:, i]
            use = np.asarray(days, dtype=bool) & np.isfinite(a) & np.isfinite(b)
            loss_a = (y[use, i] - a[use] * f[use]) ** 2
            loss_b = (y[use, i] - b[use] * f[use]) ** 2
            test = equal_score_test(
                -loss_a, -loss_b, jax.random.fold_in(key, i), "auto", sb_resamples, "auto", 5
            )
            rows.append({
                "forecaster": name, "reference": reference,
                "ticker": tickers[i] if tickers else str(i), "n": int(use.sum()),
                "mse": float(loss_a.mean()), "mse_reference": float(loss_b.mean()),
                "mse_ratio": float(loss_a.mean() / loss_b.mean()), "p_ewc": test.p_ewc,
                "p_sb": test.p_sb, "p_decision": test.p_decision,
            })  # fmt: skip
    frame = pd.DataFrame(rows)
    for column in ("forecaster", "reference", "ticker"):
        if column in frame:
            frame[column] = frame[column].astype("string")
    return frame
