"""Forecasters on the conditional log score, rolling origin and comparisons (SPEC 8.2 to 8.5).

Every forecaster, in this stage and later ones, implements the Forecaster protocol,
so the evaluation code never depends on a particular model family (SPEC 9.4).
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Protocol, runtime_checkable

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy import linalg, special, stats

from regime_beta.config import Config
from regime_beta.core.arrays import PanelArrays
from regime_beta.core.keys import ROLLING, TEST, key_for
from regime_beta.core.stats import ScoreTest, equal_score_test, holm
from regime_beta.inference import em
from regime_beta.inference.em import FitResult
from regime_beta.model.likelihood import (
    PooledScale,
    emission_logdens,
    masked_data,
    pooled_scale,
    posterior,
)
from regime_beta.model.params import Params
from regime_beta.model.spec import ModelSpec

FORECASTERS = ("hmm_frozen", "hmm_rolling", "static_rolling", "ols{W}_gauss", "ols{W}_t")
PRIMARY_PAIRS = (("hmm_rolling", "ols{W}_t"), ("hmm_rolling", "static_rolling"))
"""RQ3 primary family, Holm at alpha (SPEC 8.5, 8.11); every other pair is secondary."""


@runtime_checkable
class Forecaster(Protocol):
    name: str

    def conditional_scores(self, panel: PanelArrays) -> np.ndarray:
        """log p(y_t | f_t, I_t-1) on test days, NaN elsewhere, shape (T,)."""
        ...

    def marginal_pits(self, panel: PanelArrays) -> np.ndarray:
        """(T, N) PITs P(y_it <= observed | f_t, I_t-1) on test days, NaN elsewhere (SPEC 8.6)."""
        ...

    def market_beta_path(self, panel: PanelArrays, kind: str) -> np.ndarray:
        """(T, N) market loading path; kind is "filtered" or "predicted"."""
        ...


def rolling_origins(n_train: int, T: int, every: int) -> list[tuple[int, int]]:
    """(origin, block end) pairs covering the test days; origin 0 reuses the train fit
    (SPEC 8.4). PLAN V1."""
    starts = list(range(n_train, T, every))
    return [(s, min(s + every, T)) for s in starts]


def shrink_correlation(E: np.ndarray) -> tuple[np.ndarray, float]:
    """(shrunk correlation matrix, intensity) of residuals E (W, N): the sample correlations
    shrunk toward zero with the Schafer and Strimmer (2005) target-D intensity, clipped to
    [0, 1]; the unit diagonal is kept (SPEC 8.3). PLAN V1, test T35."""
    E = np.asarray(E, dtype=np.float64)
    n = E.shape[0]
    x = (E - E.mean(axis=0)) / E.std(axis=0, ddof=1)
    w = x[:, :, None] * x[:, None, :]  # (n, N, N)
    w_bar = w.mean(axis=0)
    r = n / (n - 1) * w_bar
    var_r = n / (n - 1) ** 3 * np.sum((w - w_bar) ** 2, axis=0)
    off = ~np.eye(E.shape[1], dtype=bool)
    denominator = np.sum(r[off] ** 2)
    intensity = 1.0 if denominator == 0 else float(np.clip(np.sum(var_r[off]) / denominator, 0, 1))
    shrunk = (1.0 - intensity) * r
    np.fill_diagonal(shrunk, 1.0)
    return shrunk, intensity


def ols_predictive(
    Y_window: np.ndarray, X_window: np.ndarray, x_t: np.ndarray, y_t: np.ndarray, nu: float | None
) -> float:
    """Rolling-OLS predictive log-density of y_t with the leverage factor 1 + h_t and the
    residual covariance built from diag(E'E) / (W - F - 1) and shrink_correlation(E):
    Gaussian when nu is None, otherwise an N-dimensional t with matched covariance
    (SPEC 8.3). PLAN V1, test T35.

    X_window holds the factors (W, F); the intercept is added here."""
    Y = np.asarray(Y_window, dtype=np.float64)
    W, n_factors = np.asarray(X_window).shape
    Z = np.hstack([np.ones((W, 1)), np.asarray(X_window, dtype=np.float64)])
    z_t = np.concatenate([[1.0], np.asarray(x_t, dtype=np.float64)])
    factor = linalg.cho_factor(Z.T @ Z, lower=True)
    B = linalg.cho_solve(factor, Z.T @ Y)
    E = Y - Z @ B
    leverage = float(z_t @ linalg.cho_solve(factor, z_t))
    sd = np.sqrt(np.sum(E**2, axis=0) / (W - n_factors - 1))
    R, _ = shrink_correlation(E)
    scale = (1.0 + leverage) * R * np.outer(sd, sd)
    if nu is not None:
        scale = scale * (nu - 2.0) / nu
    resid = np.asarray(y_t, dtype=np.float64) - B.T @ z_t
    low = linalg.cholesky(scale, lower=True)
    z = linalg.solve_triangular(low, resid, lower=True)
    logdet = 2.0 * np.sum(np.log(np.diag(low)))
    d, quad = resid.size, float(z @ z)
    if nu is None:
        return float(-0.5 * (d * np.log(2 * np.pi) + logdet + quad))
    return float(
        special.gammaln(0.5 * (nu + d)) - special.gammaln(0.5 * nu)
        - 0.5 * d * np.log(nu * np.pi) - 0.5 * logdet
        - 0.5 * (nu + d) * np.log1p(quad / nu)
    )  # fmt: skip


@partial(jax.jit, static_argnames=("spec",))
def _hmm_pass(
    params: Params, F: jax.Array, Y: jax.Array, mask: jax.Array, spec: ModelSpec
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """(conditional scores, predicted and filtered probabilities, factor log-densities a,
    joint scores) of one forward-backward pass over the days before the mask ends."""
    post = posterior(params, F, Y, spec, mask)
    F0, Y0, keep = masked_data(F, Y, mask)
    a = jnp.where(keep[:, None], emission_logdens(params, F0, Y0, spec).a, 0.0)
    return post.cond_score, post.predicted, post.filtered, a, post.joint_score


def conditional_marginals(
    params: Params, spec: ModelSpec, F: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(location, scale, df) of y_it given f_t in each regime, shapes (T, K, N), (T, K, N) and
    (T, K): normal under Gaussian tails (df inf), t with nu_e under independent scales, and
    t with nu + F under a shared scale, whose scale grows with the factor's Mahalanobis
    distance (SPEC 4.2, 8.6)."""
    F = np.asarray(F, dtype=np.float64)
    T, K = F.shape[0], spec.K
    Z = np.hstack([np.ones((T, 1)), F])
    loc = np.einsum("tr,krn->tkn", Z, np.asarray(params.B))
    var_e = np.diagonal(np.asarray(params.sigma_e), axis1=1, axis2=2)  # (K, N)
    if spec.tails == "gaussian":
        return loc, np.broadcast_to(np.sqrt(var_e)[None], loc.shape), np.full((T, K), np.inf)
    nu = np.asarray(params.nu_e)
    if spec.scale_link == "independent":
        scale = np.broadcast_to(np.sqrt(var_e)[None], loc.shape)
        return loc, scale, np.broadcast_to(nu[None], (T, K))
    dev = F[:, None, :] - np.asarray(params.mu)[None]
    low = np.linalg.cholesky(np.asarray(params.sigma_f))  # (K, F, F)
    solved = np.stack(
        [linalg.solve_triangular(low[k], dev[:, k, :].T, lower=True) for k in range(K)]
    )
    delta = np.sum(solved**2, axis=1).T  # (T, K)
    factor = (nu[None] + delta) / (nu[None] + spec.F)
    scale = np.sqrt(var_e[None] * factor[:, :, None])
    return loc, scale, np.broadcast_to((nu + spec.F)[None], (T, K))


@dataclass
class HMMForecaster:
    """A regime model scored block by block: each (origin, end, params) block scores the days
    from origin to end with one forward pass over every day before end (SPEC 8.3, 8.4)."""

    name: str
    spec: ModelSpec
    blocks: list[tuple[int, int, Params]]
    origins: list[dict[str, object]] = field(default_factory=list)
    exploratory: bool = False

    def _passes(self, panel: PanelArrays) -> Iterator[tuple[int, int, Params, tuple]]:
        F, Y = jnp.asarray(panel.F), jnp.asarray(panel.Y)
        for origin, end, params in self.blocks:
            mask = jnp.asarray(np.arange(panel.T) < end, dtype=jnp.float64)
            yield origin, end, params, _hmm_pass(params, F, Y, mask, spec=self.spec)

    def conditional_scores(self, panel: PanelArrays) -> np.ndarray:
        out = np.full(panel.T, np.nan)
        for origin, end, _, (cond, *_) in self._passes(panel):
            out[origin:end] = np.asarray(cond)[origin:end]
        return out

    def joint_scores(self, panel: PanelArrays) -> np.ndarray:
        """log p(f_t, y_t | I_t-1) on the scored days (SPEC 8.2, a diagnostic)."""
        out = np.full(panel.T, np.nan)
        for origin, end, _, (*_, joint) in self._passes(panel):
            out[origin:end] = np.asarray(joint)[origin:end]
        return out

    def marginal_pits(self, panel: PanelArrays) -> np.ndarray:
        from regime_beta.evaluation.calibration import hmm_marginal_pit

        out = np.full(panel.Y.shape, np.nan)
        for origin, end, params, (_, pred, _, a, _) in self._passes(panel):
            loc, scale, df = conditional_marginals(params, self.spec, panel.F)
            pit = hmm_marginal_pit(np.asarray(pred), np.asarray(a), loc, scale, df, panel.Y)
            out[origin:end] = pit[origin:end]
        return out

    def market_beta_path(self, panel: PanelArrays, kind: str) -> np.ndarray:
        out = np.full(panel.Y.shape, np.nan)
        for origin, end, params, (_, pred, filt, _, _) in self._passes(panel):
            probs = np.asarray(filt if kind == "filtered" else pred)
            out[origin:end] = probs[origin:end] @ np.asarray(params.B[:, 1, :])
        return out


def _ols_window(Y: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, Any, np.ndarray]:
    """(B, Cholesky factor of Z'Z, residual covariance before leverage) of one window."""
    W, n_factors = X.shape
    Z = np.hstack([np.ones((W, 1)), X])
    factor = linalg.cho_factor(Z.T @ Z, lower=True)
    B = linalg.cho_solve(factor, Z.T @ Y)
    E = Y - Z @ B
    sd = np.sqrt(np.sum(E**2, axis=0) / (W - n_factors - 1))
    R, _ = shrink_correlation(E)
    return B, factor, R * np.outer(sd, sd)


@dataclass
class OLSForecaster:
    """Rolling OLS on days t - W to t - 1 with the leverage factor and shrunk correlations,
    Gaussian (nu None) or t with matched covariance (SPEC 8.3)."""

    name: str
    window: int
    nu: float | None
    exploratory: bool = False
    origins: list[dict[str, object]] = field(default_factory=list)

    def _days(self, panel: PanelArrays) -> range:
        return range(max(panel.n_train, self.window), panel.T)

    def conditional_scores(self, panel: PanelArrays) -> np.ndarray:
        out = np.full(panel.T, np.nan)
        W = self.window
        for t in self._days(panel):
            out[t] = ols_predictive(
                panel.Y[t - W : t], panel.F[t - W : t], panel.F[t], panel.Y[t], self.nu
            )
        return out

    def marginal_pits(self, panel: PanelArrays) -> np.ndarray:
        out = np.full(panel.Y.shape, np.nan)
        W = self.window
        for t in self._days(panel):
            B, factor, sigma = _ols_window(panel.Y[t - W : t], panel.F[t - W : t])
            z_t = np.concatenate([[1.0], panel.F[t]])
            scale = (1.0 + float(z_t @ linalg.cho_solve(factor, z_t))) * np.diag(sigma)
            u = (panel.Y[t] - B.T @ z_t) / np.sqrt(scale)
            if self.nu is None:
                out[t] = stats.norm.cdf(u)
            else:
                out[t] = stats.t.cdf(u / np.sqrt((self.nu - 2.0) / self.nu), self.nu)
        return out

    def market_beta_path(self, panel: PanelArrays, kind: str) -> np.ndarray:
        out = np.full(panel.Y.shape, np.nan)
        W, shift = self.window, 1 if kind == "filtered" else 0
        for t in self._days(panel):
            lo, hi = t - W + shift, t + shift
            B, _, _ = _ols_window(panel.Y[lo:hi], panel.F[lo:hi])
            out[t] = B[1]
        return out


def _certificate_record(
    origin: int, end: int, fit: FitResult | None, kept: bool
) -> dict[str, object]:
    cert = None if fit is None else fit.certificate
    return {
        "origin": origin,
        "end": end,
        "certified": None if cert is None else bool(cert.certified),
        "reason": "" if cert is None else cert.reason,
        "kept_previous": kept,
    }


def rolling_hmm(
    name: str,
    cfg: Config,
    panel: PanelArrays,
    fit: FitResult,
    sigma0: PooledScale | None = None,
    exploratory: bool = False,
) -> HMMForecaster:
    """Rolling-origin refits (SPEC 8.4): origin 0 uses the train fit; at origin j >= 1, EM
    from the previous origin's estimate plus rolling_restarts random candidates (keys
    key_for(seed, ROLLING, K, link_id, j, c)) on all earlier days, the best non-degenerate fit
    polished, refined and certified. An uncertified fit is used with its certificate recorded;
    if every candidate is degenerate, the previous origin's parameters are kept."""
    spec = fit.spec
    origins = rolling_origins(panel.n_train, panel.T, cfg.evaluation.refit_every)
    link_id = 0 if spec.scale_link == "independent" else 1
    params = fit.params
    blocks = [(origins[0][0], origins[0][1], params)]
    records = [_certificate_record(*origins[0], fit, False)]
    for j, (origin, end) in enumerate(origins[1:], start=1):
        key = key_for(cfg.estimation.seed, ROLLING, spec.K, link_id, j)
        new = em.fit(
            panel, spec, cfg.estimation, key, sigma0, warm_start=params, n_days=origin,
            restarts=cfg.evaluation.rolling_restarts,
        )  # fmt: skip
        kept = bool(new.diagnostics.get("all_degenerate", False))
        if not kept:
            params = new.params
        blocks.append((origin, end, params))
        records.append(_certificate_record(origin, end, new, kept))
    return HMMForecaster(name, spec, blocks, records, exploratory)


def build_forecasters(
    cfg: Config,
    panel: PanelArrays,
    train_fits: Mapping[str, FitResult],
    m_train: str | None,
    exploratory: bool = False,
    nu: float | None = None,
) -> list[Forecaster]:
    """The forecasters of SPEC 8.3 for M_A_train, the analysis model on train (SPEC 8.1). When
    there is none (only possible with min_regimes = 1), the regime forecasters use the eligible
    K = 2 train fit with the link of the train BIC choice and are labelled exploratory, or are
    left out when that fit is not eligible (SPEC 8.5). Rolling-origin fits
    only predict: the best non-degenerate fit at an origin is used even when uncertified, with
    its certificate recorded, and an origin whose candidates are all degenerate keeps the
    previous origin's parameters (SPEC 8.4). PLAN V1, T28.

    train_fits maps model ids to train fits: m_train (the analysis or exploratory model, None
    for neither) and the K = 1 fit of its link. nu is the nu of the rolling t forecaster,
    nu_e of the K = 1 train fit with independent t scales; when it is None, train_fits must
    hold that fit as k1_independent."""
    W = cfg.evaluation.rolling_window
    out: list[Forecaster] = []
    if m_train is not None:
        fit = train_fits[m_train]
        static = train_fits[f"k1_{fit.spec.scale_link}"]
        sigma0 = pooled_scale(static.params, static.spec)
        prior = sigma0 if fit.spec.cov_prior_days > 0 else None
        frozen = [(panel.n_train, panel.T, fit.params)]
        record = [_certificate_record(panel.n_train, panel.T, fit, False)]
        out.append(HMMForecaster("hmm_frozen", fit.spec, frozen, record, exploratory))
        out.append(rolling_hmm("hmm_rolling", cfg, panel, fit, prior, exploratory))
        out.append(rolling_hmm("static_rolling", cfg, panel, static, None, exploratory))
    if nu is None:
        nu = float(np.asarray(train_fits["k1_independent"].params.nu_e)[0])
    out.append(OLSForecaster(f"ols{W}_gauss", W, None))
    out.append(OLSForecaster(f"ols{W}_t", W, nu))
    return out


def primary_pairs(window: int) -> list[tuple[str, str]]:
    """PRIMARY_PAIRS with the rolling window filled in, e.g. ("hmm_rolling", "ols126_t")."""
    return [
        (a.replace("{W}", str(window)), b.replace("{W}", str(window))) for a, b in PRIMARY_PAIRS
    ]


def in_episodes(dates: np.ndarray, episodes: tuple) -> np.ndarray:
    """True on days inside any episode (start and end included, SPEC 8.9)."""
    days = np.asarray(dates).astype("datetime64[D]")
    inside = np.zeros(days.shape, dtype=bool)
    for ep in episodes:
        inside |= (days >= np.datetime64(ep.start, "D")) & (days <= np.datetime64(ep.end, "D"))
    return inside


def compare(scores: pd.DataFrame, pairs: list[tuple[str, str]], cfg: Config) -> pd.DataFrame:
    """core.stats.equal_score_test for each (A, B) pair, plus the episode-excluded decision
    p-value; Holm over PRIMARY_PAIRS gives p_adjusted for the primary family (SPEC 8.5).
    PLAN V2.

    scores is long (date, forecaster, CS); each pair uses the days where both forecasters
    have a score, and pair i uses the key key_for(seed, TEST, i). Rows follow
    oos/tests.csv; secondary pairs have no adjusted p-value."""
    ev = cfg.evaluation
    wide = scores.pivot(index="date", columns="forecaster", values="CS")
    primary = set(primary_pairs(ev.rolling_window))
    rows = []
    for i, (a, b) in enumerate(pairs):
        both = wide[[a, b]].dropna()
        key = key_for(cfg.estimation.seed, TEST, i)

        def run(frame: pd.DataFrame, key: jax.Array = key, a: str = a, b: str = b) -> ScoreTest:
            return equal_score_test(
                frame[a].to_numpy(), frame[b].to_numpy(), key, ev.ewc_terms, ev.sb_resamples,
                ev.sb_mean_block, ev.influence_days,
            )  # fmt: skip

        result = run(both)
        calm = ~in_episodes(both.index.to_numpy(), ev.episodes)
        p_ex = result.p_decision if calm.all() else run(both[calm]).p_decision
        rows.append(
            {
                "family": "primary" if (a, b) in primary else "secondary",
                "forecaster_a": a, "forecaster_b": b, "n": result.n,
                "mean_diff": result.mean_diff, "p_adjusted": np.nan, "ewc_t": result.ewc_t,
                "ewc_terms": result.ewc_terms, "p_ewc": result.p_ewc, "p_sb": result.p_sb,
                "p_decision": result.p_decision, "nw_t": result.nw_t, "nw_lag": result.nw_lag,
                "p_nw": result.p_nw, "influence_share": result.influence_share,
                "p_decision_ex_episodes": p_ex,
            }
        )  # fmt: skip
    frame = pd.DataFrame(rows)
    is_primary = (frame["family"] == "primary").to_numpy() if len(frame) else np.zeros(0, bool)
    if is_primary.any():
        adjusted, _ = holm(frame.loc[is_primary, "p_decision"].to_numpy(), ev.alpha)
        frame.loc[is_primary, "p_adjusted"] = adjusted
    for column in ("family", "forecaster_a", "forecaster_b"):
        frame[column] = frame[column].astype("string")
    return frame
