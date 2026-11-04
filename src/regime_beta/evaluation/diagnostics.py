"""Regime diagnostics, regime source, composition breaks, episodes and the coherence check
(SPEC 8.9, 8.10)."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy import linalg, optimize, stats

from regime_beta.config import CompositionEvent, Episode, EstimationConfig
from regime_beta.core import hmm
from regime_beta.core.arrays import PanelArrays
from regime_beta.core.linalg import cholesky
from regime_beta.core.stats import benjamini_hochberg
from regime_beta.core.student_t import logpdf_t, t_weights, update_nu
from regime_beta.inference.em import XI_FLOOR, FitResult, day_mask, init_candidates
from regime_beta.model.likelihood import emission_logdens, masked_data
from regime_beta.model.moments import capm_beta, static_moments
from regime_beta.model.spec import ModelSpec

MIN_EVENT_DAYS = 250  # days needed on each side of a composition event (SPEC 8.9)
MIN_REGIME_DAYS = 30  # smaller regimes of the factor-only path share one pooled block
SOURCE_RANDOM = 16  # random candidates of the regime-source HMM besides the two volatility ones


def _n_days(fit: FitResult, panel: PanelArrays) -> int:
    return int(fit.diagnostics.get("n_days", panel.T))


def viterbi_path(fit: FitResult, panel: PanelArrays) -> np.ndarray:
    """Most likely regime path over the fit's sample days."""
    n = _n_days(fit, panel)
    F0, Y0, keep = masked_data(jnp.asarray(panel.F), jnp.asarray(panel.Y), day_mask(panel.T, n))
    em_ = emission_logdens(fit.params, F0, Y0, fit.spec)
    log_b = jnp.where(keep[:, None], em_.a + em_.c, 0.0)
    pi = jnp.full(fit.spec.K, 1.0 / fit.spec.K)
    return np.asarray(hmm.viterbi(pi, fit.params.A, log_b))[:n]


def regime_diagnostics(fit: FitResult, panel: PanelArrays) -> dict[str, object]:
    """Occupancy, Viterbi shares, durations, APP and normalised entropy. PLAN V5.

    APP_k is the mean of gamma_t(k) over the days whose Viterbi regime is k (NaN when there
    is none); the entropy is H / (T log K), 0 for K = 1 (SPEC 8.9)."""
    K, n = fit.spec.K, _n_days(fit, panel)
    gamma = np.asarray(fit.posterior.gamma)[:n]
    path = viterbi_path(fit, panel)
    app = [
        float(gamma[path == k, k].mean()) if (path == k).any() else float("nan") for k in range(K)
    ]
    a_kk = np.diagonal(np.asarray(fit.params.A))
    entropy = float(fit.posterior.entropy) / (n * np.log(K)) if K > 1 else 0.0
    return {
        "occupancy": gamma.sum(axis=0).tolist(),
        "viterbi_share": [float(np.mean(path == k)) for k in range(K)],
        "durations": (1.0 / (1.0 - a_kk)).tolist() if K > 1 else [float("inf")],
        "app": app,
        "entropy": entropy,
    }


def episode_table(
    fit: FitResult, panel: PanelArrays, episodes: tuple[Episode, ...]
) -> pd.DataFrame:
    """Days, Viterbi shares and mean smoothed probabilities per episode, clipped to the
    sample; an episode with no day in the sample is listed as outside it. PLAN V5.

    One row per episode and regime."""
    K, n = fit.spec.K, _n_days(fit, panel)
    days = panel.dates[:n].astype("datetime64[D]")
    gamma = np.asarray(fit.posterior.gamma)[:n]
    path = viterbi_path(fit, panel)
    rows = []
    for ep in episodes:
        inside = (days >= np.datetime64(ep.start, "D")) & (days <= np.datetime64(ep.end, "D"))
        count = int(inside.sum())
        for k in range(K):
            rows.append({
                "episode": ep.name, "start": str(ep.start), "end": str(ep.end), "n_days": count,
                "outside_sample": count == 0, "regime": k,
                "viterbi_share": float(np.mean(path[inside] == k)) if count else float("nan"),
                "mean_smoothed": float(gamma[inside, k].mean()) if count else float("nan"),
            })  # fmt: skip
    return pd.DataFrame(rows)


# --- regime source: a Student-t HMM on the factors alone ------------------------------------


class FactorHMM(NamedTuple):
    A: jax.Array  # (K, K)
    mu: jax.Array  # (K, F)
    sigma: jax.Array  # (K, F, F)
    nu: jax.Array  # (K,)


def _factor_estep(params: FactorHMM, F: jax.Array, keep: jax.Array) -> tuple:
    def regime(mu: jax.Array, sigma: jax.Array, nu: jax.Array) -> tuple[jax.Array, jax.Array]:
        return logpdf_t(F - mu, cholesky(sigma), nu)

    lp, delta = jax.vmap(regime, out_axes=1)(params.mu, params.sigma, params.nu)
    a = jnp.where(keep[:, None], lp, 0.0)
    K = params.A.shape[0]
    post = hmm.posterior(jnp.full(K, 1.0 / K), params.A, a, jnp.zeros_like(a), keep)
    u = jnp.where(keep[:, None], t_weights(delta, params.nu, F.shape[1]), 0.0)
    return post, u


def _factor_mstep(
    gamma: jax.Array, xi: jax.Array, u: jax.Array, F: jax.Array, keep: jax.Array,
    nu: jax.Array, ridge: float, bounds: tuple[float, float], update: bool,
) -> FactorHMM:  # fmt: skip
    g = jnp.where(keep[:, None], gamma, 0.0)
    moves = jnp.where(keep[1:, None, None], xi, 0.0).sum(axis=0)
    A = moves / moves.sum(axis=1, keepdims=True)
    w = g * u
    mu = (w.T @ F) / w.sum(axis=0)[:, None]
    centred = F[None] - mu[:, None, :]
    scatter = jnp.einsum("tk,kti,ktj->kij", w, centred, centred)
    sigma = (scatter + ridge * jnp.eye(F.shape[1])) / g.sum(axis=0)[:, None, None]
    if update:
        nu = jax.vmap(update_nu, in_axes=(1, 1, 0, None, None))(g, u, nu, F.shape[1], bounds)
    return FactorHMM(A, mu, sigma, nu)


@partial(jax.jit, static_argnames=("K", "ridge", "bounds", "nu_init"))
def _factor_starts(
    paths: jax.Array, F: jax.Array, keep: jax.Array, K: int, ridge: float,
    bounds: tuple[float, float], nu_init: float,
) -> FactorHMM:  # fmt: skip
    def one(path: jax.Array) -> FactorHMM:
        gamma = jax.nn.one_hot(path, K, dtype=F.dtype)
        xi = gamma[:-1, :, None] * gamma[1:, None, :] + XI_FLOOR
        nu = jnp.full(K, nu_init)
        return _factor_mstep(gamma, xi, jnp.ones_like(gamma), F, keep, nu, ridge, bounds, False)

    return jax.vmap(one)(paths)


@partial(jax.jit, static_argnames=("ridge", "bounds"))
def _factor_step(
    params: FactorHMM, F: jax.Array, keep: jax.Array, ridge: float, bounds: tuple[float, float]
) -> tuple[FactorHMM, jax.Array]:
    def one(p: FactorHMM) -> tuple[FactorHMM, jax.Array]:
        post, u = _factor_estep(p, F, keep)
        new = _factor_mstep(post.gamma, post.xi, u, F, keep, p.nu, ridge, bounds, True)
        return new, post.loglik

    return jax.vmap(one)(params)


def fit_factor_hmm(
    panel: PanelArrays, K: int, n_days: int, est: EstimationConfig, key: jax.Array,
    ridge: float, bounds: tuple[float, float], nu_init: float,
) -> tuple[FactorHMM, jax.Array]:  # fmt: skip
    """Small-EM for a Student-t HMM on the factors alone (SPEC 8.9): the two volatility
    candidates and 16 random ones keyed by candidate index from key (= key_for(seed, SOURCE,
    K, sample)), every run to em_tol or em_max_iter, the best run with at least
    min_occupancy effective days in each regime. Returns its parameters and smoothed
    probabilities on the panel's days (zero weight after n_days)."""
    F = jnp.asarray(panel.F)
    keep = jnp.asarray(np.arange(panel.T) < n_days)
    spec = ModelSpec(K=K, N=panel.Y.shape[1], F=panel.F.shape[1])
    paths = init_candidates(panel.head(n_days), spec, replace(est, n_short=2 + SOURCE_RANDOM), key)
    paths = np.pad(paths, ((0, 0), (0, panel.T - n_days)))
    params = _factor_starts(jnp.asarray(paths), F, keep, K, ridge, bounds, nu_init)
    prev = None
    for _ in range(est.em_max_iter):
        new, loglik = _factor_step(params, F, keep, ridge, bounds)
        loglik = np.asarray(loglik)
        if prev is not None and np.all(
            ~np.isfinite(loglik) | (np.abs(loglik - prev) < est.em_tol * np.abs(prev))
        ):
            break
        prev, params = loglik, new
    best, best_ll = None, -np.inf
    for i in range(loglik.shape[0]):
        p = jax.tree.map(lambda x, i=i: x[i], params)
        post, _ = _factor_estep(p, F, keep)
        n_k = np.asarray(post.gamma)[:n_days].sum(axis=0)
        if np.isfinite(loglik[i]) and (n_k >= est.min_occupancy).all() and loglik[i] > best_ll:
            best, best_ll = (p, post.gamma), loglik[i]
    if best is None:
        raise ValueError("every factor-only HMM run is degenerate")
    p, gamma = best
    variance = np.asarray(p.sigma)[:, 0, 0] * np.asarray(p.nu) / (np.asarray(p.nu) - 2.0)
    order = np.argsort(variance, kind="stable")
    ordered = FactorHMM(p.A[np.ix_(order, order)], p.mu[order], p.sigma[order], p.nu[order])
    return ordered, gamma[:, order]


def regime_source(
    fit: FitResult, panel: PanelArrays, est: EstimationConfig, key: jax.Array
) -> tuple[dict[str, float], np.ndarray]:
    """Agreement of the analysis model's regime path with a Student-t HMM with the same K
    fitted to the factors alone (small-EM from volatility and random candidates): the
    Hungarian-matched share of days with the same most likely regime, and the correlation of
    the top-regime smoothed probabilities (SPEC 8.9). Also returns the factor-only path (T,),
    the argmax of its smoothed probabilities ordered by market variance, for
    composition_breaks. PLAN V5, test T46."""
    spec, n = fit.spec, _n_days(fit, panel)
    _, gamma_src = fit_factor_hmm(
        panel, spec.K, n, est, key, spec.ridge, spec.nu_bounds, spec.nu_init
    )
    src = np.asarray(gamma_src)[:n]
    own = np.asarray(fit.posterior.gamma)[:n]
    a, b = own.argmax(axis=1), src.argmax(axis=1)
    confusion = np.zeros((spec.K, spec.K))
    np.add.at(confusion, (a, b), 1.0)
    rows, cols = optimize.linear_sum_assignment(-confusion)
    agreement = float(confusion[rows, cols].sum() / n)
    top = -1
    corr = float(np.corrcoef(own[:, top], src[:, top])[0, 1]) if spec.K > 1 else float("nan")
    return {"agreement": agreement, "top_correlation": corr}, b


# --- composition breaks ------------------------------------------------------------------------


def _blocks(path: np.ndarray) -> np.ndarray:
    """Regime blocks of the factor-only path: regimes with fewer than 30 days share one."""
    counts = np.bincount(path)
    small = counts < MIN_REGIME_DAYS
    labels = np.where(small[path], -1, path)
    _, block = np.unique(labels, return_inverse=True)
    return block


def _hc3_wald(X: np.ndarray, y: np.ndarray, block: np.ndarray, tests: list[slice]) -> tuple:
    """Weighted regression with weights 1 / residual variance of each regime block (from an
    unweighted first fit), HC3 covariance, and the Wald F of each slice of coefficients."""
    beta0 = linalg.lstsq(X, y)[0]
    resid0 = y - X @ beta0
    var = np.array([np.mean(resid0[block == b] ** 2) for b in range(block.max() + 1)])
    w = 1.0 / var[block]
    Xw, yw = X * np.sqrt(w)[:, None], y * np.sqrt(w)
    factor = linalg.cho_factor(Xw.T @ Xw, lower=True)
    beta = linalg.cho_solve(factor, Xw.T @ yw)
    e = yw - Xw @ beta
    bread = linalg.cho_solve(factor, np.eye(X.shape[1]))
    h = np.einsum("ti,ij,tj->t", Xw, bread, Xw)
    meat = (Xw * (e / (1.0 - h))[:, None] ** 2).T @ Xw
    cov = bread @ meat @ bread
    n, p = X.shape
    out = []
    for sl in tests:
        b, v = beta[sl], cov[sl, sl]
        q = b.size
        wald = float(b @ linalg.solve(v, b, assume_a="pos")) / q
        out.append((wald, q, n - p, float(stats.f.sf(wald, q, n - p)), beta))
    return out


def composition_breaks(
    panel: PanelArrays, events: tuple[CompositionEvent, ...], factor_path: np.ndarray | None
) -> pd.DataFrame:
    """Rows of composition_breaks.csv (SPEC 8.9). One regression per ticker listed in any
    event: the sector on the factors with coefficients specific to each regime of factor_path
    (one regime when None; regimes with fewer than 30 days pooled), plus post-event shifts,
    common to all regimes, for every event that lists the ticker and has at least 250 days on
    either side; days weighted by the inverse residual variance of their regime from a first
    unweighted fit of the same regression. For each event, the HC3 Wald test of its F + 1
    shifts in F form; Benjamini-Hochberg within each event; events_in_regression counts the
    shift blocks. Events without enough days are listed with NaN. PLAN V5, test T48."""
    T, n_f = panel.F.shape
    path = np.zeros(T, dtype=np.int64) if factor_path is None else np.asarray(factor_path)[:T]
    block = _blocks(path)
    Z = np.hstack([np.ones((T, 1)), panel.F])
    regime_cols = [Z * (block == b)[:, None] for b in range(block.max() + 1)]
    days = panel.dates.astype("datetime64[D]")
    rows = []
    tickers = sorted({t for ev in events for t in ev.tickers}, key=panel.tickers.index)
    for ticker in tickers:
        mine = [ev for ev in events if ticker in ev.tickers]
        after = {ev.name: days >= np.datetime64(ev.date, "D") for ev in mine}
        usable = [ev for ev in mine if MIN_EVENT_DAYS <= after[ev.name].sum() <= T - MIN_EVENT_DAYS]
        X = np.hstack(regime_cols + [Z * after[ev.name][:, None] for ev in usable])
        base = sum(c.shape[1] for c in regime_cols)
        tests = [
            slice(base + i * (n_f + 1), base + (i + 1) * (n_f + 1)) for i in range(len(usable))
        ]
        results = dict(zip([ev.name for ev in usable],
                           _hc3_wald(X, panel.Y[:, panel.tickers.index(ticker)], block, tests),
                           strict=True)) if usable else {}  # fmt: skip
        for i, ev in enumerate(mine):
            n_after = int(after[ev.name].sum())
            res = results.get(ev.name)
            shift = (
                float(res[4][tests[[e.name for e in usable].index(ev.name)]][1]) if res else np.nan
            )
            rows.append({
                "event": ev.name, "date": str(ev.date), "ticker": ticker,
                "n_before": T - n_after, "n_after": n_after, "regimes": int(block.max() + 1),
                "wald_f": res[0] if res else np.nan, "df_num": res[1] if res else n_f + 1,
                "df_den": res[2] if res else 0, "p_value": res[3] if res else np.nan,
                "p_bh": np.nan, "shift_market_loading": shift,
                "events_in_regression": len(usable),
            })  # fmt: skip
            del i
    frame = pd.DataFrame(rows)
    for name in frame["event"].unique() if len(frame) else []:
        rows_ = (frame["event"] == name) & frame["p_value"].notna()
        if rows_.any():
            frame.loc[rows_, "p_bh"] = benjamini_hochberg(
                frame.loc[rows_, "p_value"].to_numpy(), 1.0
            )[0]
    for column in ("event", "date", "ticker"):
        if column in frame:
            frame[column] = frame[column].astype("string")
    return frame


def coherence(fit_k: FitResult, fit_1: FitResult, tickers: tuple[str, ...] = ()) -> pd.DataFrame:
    """Implied static CAPM betas of M_star against the K = 1 betas with the same scale link
    (SPEC 8.10). PLAN V5."""
    static = np.asarray(static_moments(fit_k.params, fit_k.spec).capm_beta)
    single = np.asarray(capm_beta(fit_1.params, fit_1.spec))[0]
    names = tickers or tuple(str(i) for i in range(static.size))
    return pd.DataFrame(
        {"ticker": list(names), "static_capm_beta": static, "k1_capm_beta": single,
         "difference": static - single}
    )  # fmt: skip
