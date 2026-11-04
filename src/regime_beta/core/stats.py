"""Test statistics: EWC and Newey-West long-run variances, the stationary bootstrap,
equal-score tests, Holm and Benjamini-Hochberg (SPEC 7.2, 8.5, 8.8)."""

from __future__ import annotations

from typing import NamedTuple

import jax
import numpy as np
from scipy import stats


class ScoreTest(NamedTuple):
    """Equal expected score test of SPEC 8.5 for one pair of forecasters."""

    n: int
    mean_diff: float
    ewc_t: float
    ewc_terms: int
    p_ewc: float
    p_sb: float
    p_decision: float  # max(p_ewc, p_sb)
    nw_t: float
    nw_lag: int
    p_nw: float  # reported for continuity only
    influence_share: float  # share of sum(d) from the influence_days largest |d_t|


def nw_lag(n: int) -> int:
    """Newey-West rule of thumb floor(4 (n / 100)^(2/9)). PLAN C4."""
    return int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))


def newey_west_lrv(d: np.ndarray, lag: int) -> float:
    """Long-run variance of d with Bartlett weights 1 - j / (lag + 1). PLAN C4, test T23."""
    x = np.asarray(d, dtype=np.float64)
    x = x - x.mean()
    n = len(x)
    lrv = float(x @ x) / n
    for j in range(1, lag + 1):
        lrv += 2.0 * (1.0 - j / (lag + 1.0)) * float(x[j:] @ x[:-j]) / n
    return lrv


def ewc_terms(n: int) -> int:
    """floor(0.4 n^(2/3)) cosine terms (Lazarus, Lewis, Stock and Watson 2018). PLAN C4."""
    return int(np.floor(0.4 * n ** (2.0 / 3.0)))


def ewc_lrv(d: np.ndarray, terms: int) -> float:
    """Equal-weighted cosine long-run variance: mean_j Lambda_j^2 with
    Lambda_j = sqrt(2/n) sum_t (d_t - dbar) cos(pi j (t - 1/2) / n). PLAN C4, test T23."""
    x = np.asarray(d, dtype=np.float64)
    x = x - x.mean()
    n = len(x)
    t = np.arange(1, n + 1)
    j = np.arange(1, terms + 1)[:, None]
    lam = np.sqrt(2.0 / n) * (np.cos(np.pi * j * (t - 0.5) / n) @ x)
    return float(np.mean(lam**2))


def stationary_bootstrap_indices(
    key: jax.Array, n: int, resamples: int, mean_block: int
) -> np.ndarray:
    """(resamples, n) indices of the Politis-Romano stationary bootstrap with geometric block
    lengths of mean mean_block, wrapping around the end. PLAN C4, test T23."""
    k_start, k_new = jax.random.split(key)
    starts = np.asarray(jax.random.randint(k_start, (resamples, n), 0, n))
    new_block = np.asarray(jax.random.uniform(k_new, (resamples, n))) < 1.0 / mean_block
    new_block[:, 0] = True
    pos = np.arange(n)
    last_start = np.maximum.accumulate(np.where(new_block, pos, 0), axis=1)
    first = np.take_along_axis(starts, last_start, axis=1)
    return (first + pos - last_start) % n


def equal_score_test(
    score_a: np.ndarray,
    score_b: np.ndarray,
    key: jax.Array,
    ewc: int | str,
    sb_resamples: int,
    sb_mean_block: int | str,
    influence_days: int,
) -> ScoreTest:
    """EWC t-test with t_B critical values, stationary-bootstrap p-value, decision
    p = max of both, Newey-West for continuity, influence share (SPEC 8.5). PLAN C4."""
    d = np.asarray(score_a, dtype=np.float64) - np.asarray(score_b, dtype=np.float64)
    n = len(d)
    dbar = float(d.mean())
    terms = ewc_terms(n) if ewc == "auto" else int(ewc)
    t_ewc = dbar / np.sqrt(ewc_lrv(d, terms) / n)
    p_ewc = float(2.0 * stats.t.sf(abs(t_ewc), df=terms))
    block = int(np.ceil(n ** (1.0 / 3.0))) if sb_mean_block == "auto" else int(sb_mean_block)
    idx = stationary_bootstrap_indices(key, n, sb_resamples, block)
    means = (d - dbar)[idx].mean(axis=1)
    p_sb = float((1 + np.sum(np.abs(means) >= abs(dbar))) / (sb_resamples + 1))
    lag = nw_lag(n)
    t_nw = dbar / np.sqrt(newey_west_lrv(d, lag) / n)
    top = np.argsort(-np.abs(d), kind="stable")[:influence_days]
    total = float(d.sum())
    share = float(d[top].sum() / total) if total != 0 else float("nan")
    return ScoreTest(
        n=n,
        mean_diff=dbar,
        ewc_t=float(t_ewc),
        ewc_terms=terms,
        p_ewc=p_ewc,
        p_sb=p_sb,
        p_decision=max(p_ewc, p_sb),
        nw_t=float(t_nw),
        nw_lag=lag,
        p_nw=float(2.0 * stats.norm.sf(abs(t_nw))),
        influence_share=share,
    )


def holm(p: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """Holm step-down: (adjusted p-values, rejected where adjusted p <= alpha). PLAN C4, T24."""
    p = np.asarray(p, dtype=np.float64)
    m = len(p)
    order = np.argsort(p, kind="stable")
    stepped = np.minimum(1.0, (m - np.arange(m)) * p[order])
    adjusted = np.empty(m)
    adjusted[order] = np.maximum.accumulate(stepped)
    return adjusted, adjusted <= alpha


def benjamini_hochberg(p: np.ndarray, q: float) -> tuple[np.ndarray, np.ndarray]:
    """Benjamini-Hochberg step-up: (adjusted p-values, rejected where adjusted p <= q).
    PLAN C4, test T24."""
    p = np.asarray(p, dtype=np.float64)
    m = len(p)
    order = np.argsort(p, kind="stable")
    scaled = np.minimum(1.0, m / np.arange(1, m + 1) * p[order])
    adjusted = np.empty(m)
    adjusted[order] = np.minimum.accumulate(scaled[::-1])[::-1]
    return adjusted, adjusted <= q


def round_to_se(estimate: float, se: float) -> tuple[str, str]:
    """Format an estimate to the decimal place of the second significant digit of its SE,
    and the SE to two significant digits (SPEC 8.12). PLAN R1.

    The SE is rounded first, so an SE that rounds up to a new magnitude (0.0996 to 0.10)
    sets the place. Without a finite positive SE the estimate gets four significant digits."""
    if not np.isfinite(se) or se <= 0:
        return f"{estimate:.4g}", "nan" if not np.isfinite(se) else "0"

    def place(x: float) -> int:  # decimals that keep two significant digits of x
        return 1 - int(np.floor(np.log10(abs(x))))

    se_r = round(se, place(se))
    decimals = place(se_r)

    def text(x: float) -> str:
        if decimals > 0:
            return f"{round(x, decimals):.{decimals}f}"
        return f"{round(x, decimals):.0f}"

    return text(estimate), text(se_r)
