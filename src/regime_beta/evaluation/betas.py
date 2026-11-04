"""Beta paths, rolling OLS loadings, path comparison and the RQ1 statistics
(SPEC 5.6, 5.7, 8.7, 8.8)."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy import linalg

from regime_beta.core.arrays import PanelArrays
from regime_beta.core.stats import benjamini_hochberg, holm
from regime_beta.inference.bootstrap import classify, decide, decide_one_sided
from regime_beta.inference.em import FitResult
from regime_beta.model.moments import capm_beta, factor_moments


def beta_paths(fit: FitResult, panel: PanelArrays) -> pd.DataFrame:
    """Smoothed, filtered and predicted market loading and CAPM beta per ticker (SPEC 5.6);
    without the factor block the CAPM beta uses the gamma-weighted factor covariance
    (SPEC 5.9). PLAN V3.

    Long format over the fit's sample days: date, ticker, loading_{kind}, capm_{kind} for
    kind in smoothed, filtered, predicted."""
    spec = fit.spec
    n = int(fit.diagnostics.get("n_days", panel.T))
    V_f = None
    if not spec.factor_block:
        mask = jnp.asarray(np.arange(panel.T) < n, dtype=jnp.float64)
        V_f = factor_moments(fit.posterior.gamma, jnp.asarray(panel.F), mask)[1]
    loading = np.asarray(fit.params.B[:, 1, :])  # (K, N)
    capm = np.asarray(capm_beta(fit.params, spec, V_f))  # (K, N)
    post = fit.posterior
    columns: dict[str, np.ndarray] = {}
    for kind, probs in (("smoothed", post.gamma), ("filtered", post.filtered),
                        ("predicted", post.predicted)):  # fmt: skip
        p = np.asarray(probs)[:n]
        columns[f"loading_{kind}"] = (p @ loading).reshape(-1)
        columns[f"capm_{kind}"] = (p @ capm).reshape(-1)
    n_tickers = len(panel.tickers)
    frame = pd.DataFrame(
        {
            "date": np.repeat(panel.dates[:n], n_tickers),
            "ticker": np.tile(np.asarray(panel.tickers, dtype=object), n),
            **columns,
        }
    )
    frame["ticker"] = frame["ticker"].astype("string")
    return frame


def rolling_ols_loading(panel: PanelArrays, window: int) -> np.ndarray:
    """(T, N) market loading of an OLS on days t - W + 1 .. t; NaN before W days. PLAN V3."""
    T, N = panel.Y.shape
    out = np.full((T, N), np.nan)
    Z = np.hstack([np.ones((T, 1)), panel.F])
    for t in range(window - 1, T):
        z, y = Z[t - window + 1 : t + 1], panel.Y[t - window + 1 : t + 1]
        factor = linalg.cho_factor(z.T @ z, lower=True)
        out[t] = linalg.cho_solve(factor, z.T @ y)[1]
    return out


def path_comparison(
    regime_path: np.ndarray, rolling_path: np.ndarray, max_lag: int = 20
) -> dict[str, float]:
    """Correlation, mean absolute gap and the lag maximising the cross-correlation of daily
    changes (positive: the rolling path lags). PLAN V3.

    Days where either path is missing are dropped first; lag L correlates the regime path's
    change on day t with the rolling path's change on day t + L."""
    a, b = np.asarray(regime_path, dtype=np.float64), np.asarray(rolling_path, dtype=np.float64)
    both = np.isfinite(a) & np.isfinite(b)
    a, b = a[both], b[both]
    da, db = np.diff(a), np.diff(b)
    best_lag, best = 0, -np.inf
    for lag in range(-max_lag, max_lag + 1):
        x, y = (da[: len(da) - lag], db[lag:]) if lag >= 0 else (da[-lag:], db[: len(db) + lag])
        if len(x) > 2:
            c = float(np.corrcoef(x, y)[0, 1])
            if c > best:
                best_lag, best = lag, c
    return {
        "correlation": float(np.corrcoef(a, b)[0, 1]),
        "mean_abs_diff": float(np.mean(np.abs(a - b))),
        "lag": float(best_lag),
        "lag_correlation": best,
    }


def log_dispersion_ratio(beta_capm: np.ndarray, top: int, bottom: int) -> float:
    """log of sd_i(beta_CAPM[top, i]) / sd_i(beta_CAPM[bottom, i]) over the sectors, standard
    deviations with ddof 0: below 0, sector betas are closer together in the most volatile
    regime (SPEC 8.8). Differentiable when written with jax.numpy. PLAN V4, test T47."""
    beta = jnp.asarray(beta_capm)
    return jnp.log(jnp.std(beta[top]) / jnp.std(beta[bottom]))


RQ1_QUANTITIES = {
    "delta_capm": "contrast_capm",
    "delta_ff_mkt": "contrast_ff_mkt",
    "beta_capm_top": "beta_capm",
    "log_dispersion": "log_dispersion",
}
"""RQ1 statistic -> the estimates.csv quantity it reads (beta_capm in the top regime)."""


def rq1_statistics(
    estimates: pd.DataFrame, primary_family: tuple[str, ...]
) -> list[tuple[str, str, str, int]]:
    """(family, ticker, statistic, estimates row) of every RQ1 statistic of SPEC 8.8, in
    report order: primary, level, dispersion, secondary."""
    top = int(estimates["regime"].max())
    quantity, ticker = estimates["quantity"].astype(str), estimates["ticker"].fillna("").astype(str)

    def row(stat: str, name: str, regime: int = -1) -> int:
        hits = np.flatnonzero(
            (quantity == RQ1_QUANTITIES[stat]) & (ticker == name)
            & (estimates["regime"].to_numpy() == regime)
        )  # fmt: skip
        if hits.size != 1:
            raise ValueError(f"estimates hold {hits.size} rows for {stat} {name!r}")
        return int(hits[0])

    out = [("primary", t, "delta_capm", row("delta_capm", t)) for t in primary_family]
    out += [("level", t, "beta_capm_top", row("beta_capm_top", t, top)) for t in primary_family]
    out.append(("dispersion", "", "log_dispersion", row("log_dispersion", "")))
    tickers = [t for t in ticker[quantity == "contrast_capm"]]
    for stat in ("delta_capm", "delta_ff_mkt"):
        out += [("secondary", t, stat, row(stat, t)) for t in tickers]
    return out


def rq1_decisions(
    estimates: pd.DataFrame,
    draws: np.ndarray,
    df_rob: int,
    primary_family: tuple[str, ...],
    sesoi: float,
    alpha: float,
) -> pd.DataFrame:
    """Unadjusted decision quantities of every RQ1 statistic (SPEC 7.8, 8.8): the difference
    and equivalence tests and the exclusion bound for contrasts, the one-sided test of
    beta < 1 for the level family, the difference test alone for the dispersion. draws are
    the aligned bootstrap replicates, one column per estimates row."""
    rows = []
    for family, ticker, stat, i in rq1_statistics(estimates, primary_family):
        est, se_obs, se_rob = (
            float(estimates.iloc[i][c]) for c in ("estimate", "se_obs", "se_rob")
        )
        base = {"family": family, "ticker": ticker, "quantity": stat, "df_rob": int(df_rob)}
        if family == "level":
            one = decide_one_sided(est, draws[:, i], se_obs, se_rob, df_rob, 1.0)
            rows.append(base | {
                "estimate": est, "null": 1.0, "alternative": "less", "se_obs": se_obs,
                "se_rob": se_rob, "se_boot": one.se_boot, "half_width": np.nan,
                "p_boot": one.p_boot, "p_boot_mcse": one.p_boot_mcse, "p_rob": one.p_rob,
                "p_dec": one.p_dec, "p_equiv_boot": np.nan, "p_equiv_rob": np.nan,
                "p_equiv": np.nan, "exclusion_bound": np.nan,
            })  # fmt: skip
            continue
        d = decide(est, draws[:, i], se_obs, se_rob, df_rob, sesoi, alpha)
        equiv = family != "dispersion"
        rows.append(base | {
            "estimate": est, "null": 0.0, "alternative": "two-sided", "se_obs": se_obs,
            "se_rob": se_rob, "se_boot": d.se_boot, "half_width": d.half_width,
            "p_boot": d.p_boot, "p_boot_mcse": d.p_boot_mcse, "p_rob": d.p_rob, "p_dec": d.p_dec,
            "p_equiv_boot": d.p_equiv_boot if equiv else np.nan,
            "p_equiv_rob": d.p_equiv_rob if equiv else np.nan,
            "p_equiv": d.p_equiv if equiv else np.nan,
            "exclusion_bound": d.exclusion_bound if equiv else np.nan,
        })  # fmt: skip
    return pd.DataFrame(rows)


def _thresholds(p: np.ndarray, level: float, method: str) -> np.ndarray:
    """Each hypothesis's own threshold on the raw p scale: Holm level / (m - rank + 1), BH
    rank level / m, or level alone."""
    m = p.size
    ranks = np.empty(m, dtype=np.int64)
    ranks[np.argsort(p, kind="stable")] = np.arange(1, m + 1)
    if method == "holm":
        return level / (m - ranks + 1)
    if method == "bh":
        return ranks * level / m
    return np.full(m, level)


def rq1_table(
    decisions: pd.DataFrame,
    primary_family: tuple[str, ...],
    alpha: float,
    fdr_q: float,
) -> pd.DataFrame:
    """Rows of {model}/rq1.csv (SPEC 8.8, 9.5):
    - primary family: Delta_CAPM of the defensive sectors, Holm on the difference and on the
      equivalence p-values, four-way classification, fragile flags, exclusion bounds;
    - secondary family: Delta_CAPM and Delta_FF of every sector, BH on both;
    - level family: beta_CAPM in the top regime of the defensive sectors against 1, one-sided,
      Holm;
    - dispersion: the log dispersion ratio, two-sided, alone.
    PLAN V4.

    decisions come from rq1_decisions. A decision is fragile when p_boot sets p_dec and lies
    within two Monte Carlo standard errors of the hypothesis's own threshold (SPEC 7.8)."""
    out = decisions.copy()
    out["p_adjusted"] = np.nan
    out["p_equiv_adjusted"] = np.nan
    out["rejected"] = False
    out["fragile"] = False
    out["equivalent"] = False
    out["classification"] = ""
    rules = {"primary": ("holm", alpha), "level": ("holm", alpha), "dispersion": ("none", alpha),
             "secondary": ("bh", fdr_q)}  # fmt: skip
    for family, (method, level) in rules.items():
        rows = (out["family"] == family).to_numpy()
        if not rows.any():
            continue
        p = out.loc[rows, "p_dec"].to_numpy()
        adjust = holm if method == "holm" else benjamini_hochberg
        adjusted = p if method == "none" else adjust(p, level)[0]
        out.loc[rows, "p_adjusted"] = adjusted
        out.loc[rows, "rejected"] = adjusted <= level
        binding = out.loc[rows, "p_boot"].to_numpy() >= out.loc[rows, "p_rob"].to_numpy()
        gap = np.abs(p - _thresholds(p, level, method))
        out.loc[rows, "fragile"] = binding & (gap <= 2 * out.loc[rows, "p_boot_mcse"].to_numpy())
        if family in ("primary", "secondary"):
            pe = out.loc[rows, "p_equiv"].to_numpy()
            pe_adjusted = adjust(pe, level)[0]
            out.loc[rows, "p_equiv_adjusted"] = pe_adjusted
            out.loc[rows, "equivalent"] = pe_adjusted <= level
            out.loc[rows, "classification"] = [
                classify(a, b, level) for a, b in zip(adjusted, pe_adjusted, strict=True)
            ]
    columns = [
        "family", "ticker", "quantity", "estimate", "null", "alternative", "se_obs", "se_rob",
        "df_rob", "se_boot", "half_width", "p_boot", "p_boot_mcse", "p_rob", "p_dec",
        "p_adjusted", "rejected", "fragile", "p_equiv_boot", "p_equiv_rob", "p_equiv",
        "p_equiv_adjusted", "equivalent", "classification", "exclusion_bound",
    ]  # fmt: skip
    out = out[columns]
    for column in ("family", "ticker", "quantity", "alternative", "classification"):
        out[column] = out[column].astype("string")
    for column in ("rejected", "fragile", "equivalent"):
        out[column] = out[column].astype(bool)
    return out.reset_index(drop=True)


def k_sensitivity(
    fits: dict[str, FitResult],
    estimates: dict[str, pd.DataFrame],
    eligible: dict[str, bool],
    selected: str,
    analysis: str,
    primary_family: tuple[str, ...] = (),
    df_rob: dict[str, int] | None = None,
) -> pd.DataFrame:
    """Rows of k_sensitivity.csv (SPEC 8.8, 9.5): for every certified full-sample fit with the
    analysis model's scale link and K >= 2, the estimate, se_obs and se_rob of every RQ1
    statistic (contrasts, top-regime betas, log dispersion ratio), with its eligibility and
    whether it is M_star (selected) or M_A (analysis). No p-values and no decisions: the table
    shows whether the answer depends on K. PLAN V4, test T50."""
    link = fits[analysis].spec.scale_link
    rows = []
    for model in sorted(fits, key=lambda m: (fits[m].spec.K, m)):
        fit = fits[model]
        cert = fit.certificate
        if fit.spec.K < 2 or fit.spec.scale_link != link or cert is None or not cert.certified:
            continue
        frame = estimates[model]
        for family, ticker, stat, i in rq1_statistics(frame, primary_family):
            rows.append({
                "model": model, "K": fit.spec.K, "scale_link": link,
                "eligible": bool(eligible.get(model, False)), "selected": model == selected,
                "analysis": model == analysis, "family": family, "ticker": ticker,
                "quantity": stat, "estimate": float(frame.iloc[i]["estimate"]),
                "se_obs": float(frame.iloc[i]["se_obs"]), "se_rob": float(frame.iloc[i]["se_rob"]),
                "df_rob": int((df_rob or {}).get(model, 0)),
            })  # fmt: skip
    out = pd.DataFrame(rows)
    for column in ("model", "scale_link", "family", "ticker", "quantity"):
        if column in out:
            out[column] = out[column].astype("string")
    return out
