"""Figures of SPEC 13. Matplotlib with the Agg backend; colour is fine in plots."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from regime_beta.config import Config
from regime_beta.experiment import artifacts
from regime_beta.report.tables import report_model


def _save(fig: Figure, path: Path, dpi: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, metadata={"Software": None})  # identical inputs, identical bytes
    return path


def _strings(frame: pd.DataFrame) -> pd.DataFrame:
    for column in ("quantity", "ticker", "factor", "family", "classification"):
        if column in frame:
            frame[column] = frame[column].fillna("").astype(str)
    return frame


def regime_probabilities(cfg: Config, regimes: pd.DataFrame) -> Figure:
    dates = pd.to_datetime(regimes["date"])
    columns = sorted(c for c in regimes if c.startswith("smoothed_"))
    fig = Figure(figsize=(10, 3.5))
    ax = fig.add_subplot()
    ax.stackplot(dates, *[regimes[c] for c in columns], labels=[c.split("_")[1] for c in columns])
    for ep in cfg.evaluation.episodes:
        start, end = pd.Timestamp(ep.start), pd.Timestamp(ep.end)
        if end >= dates.iloc[0] and start <= dates.iloc[-1]:
            ax.axvspan(max(start, dates.iloc[0]), min(end, dates.iloc[-1]), color="k", alpha=0.15)
    ax.set_ylabel("smoothed probability")
    ax.set_title("Regime probabilities (shaded: episodes)")
    ax.legend(title="regime", loc="upper left", fontsize=7)
    return fig


def loadings_heatmap(estimates: pd.DataFrame) -> Figure:
    rows = estimates[estimates["quantity"] == "beta_ff"]
    regimes = sorted(rows["regime"].unique())
    tickers = list(dict.fromkeys(rows["ticker"]))
    factors = list(dict.fromkeys(rows["factor"]))
    fig = Figure(figsize=(3.2 * len(regimes), 4.5))
    limit = float(np.nanmax(np.abs(rows["estimate"])))
    for i, k in enumerate(regimes):
        ax = fig.add_subplot(1, len(regimes), i + 1)
        part = rows[rows["regime"] == k].pivot(index="ticker", columns="factor", values="estimate")
        image = ax.imshow(
            part.loc[tickers, factors].to_numpy(), cmap="RdBu_r", vmin=-limit, vmax=limit
        )
        ax.set_xticks(range(len(factors)), factors, rotation=45, fontsize=7)
        ax.set_yticks(range(len(tickers)), tickers, fontsize=7)
        ax.set_title(f"regime {k}")
    fig.colorbar(image, ax=fig.axes, shrink=0.7)
    return fig


def _interval(rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = rows["ci_lo"].to_numpy(), rows["ci_hi"].to_numpy()
    est, se = rows["estimate"].to_numpy(), rows["se_rob"].to_numpy()
    missing = ~(np.isfinite(lo) & np.isfinite(hi))
    lo = np.where(missing, est - 1.96 * se, lo)
    hi = np.where(missing, est + 1.96 * se, hi)
    return est - lo, hi - est


def betas_by_regime(cfg: Config, estimates: pd.DataFrame, market: str) -> Figure:
    fig = Figure(figsize=(10, 6))
    panels = (("beta_ff", "market loading"), ("beta_capm", "CAPM beta"))
    for i, (quantity, label) in enumerate(panels):
        ax = fig.add_subplot(2, 1, i + 1)
        rows = estimates[estimates["quantity"] == quantity]
        if quantity == "beta_ff":
            rows = rows[rows["factor"] == market]
        regimes = sorted(rows["regime"].unique())
        tickers = list(dict.fromkeys(rows["ticker"]))
        for j, k in enumerate(regimes):
            part = rows[rows["regime"] == k].set_index("ticker").loc[tickers].reset_index()
            x = np.arange(len(tickers)) + (j - (len(regimes) - 1) / 2) * 0.2
            ax.errorbar(
                x, part["estimate"], yerr=_interval(part), fmt="o", ms=3, label=f"regime {k}"
            )
        delta = cfg.evaluation.sesoi
        ax.axhspan(1 - delta, 1 + delta, color="k", alpha=0.08)
        ax.axhline(1.0, color="k", lw=0.6)
        ax.set_xticks(range(len(tickers)), tickers, fontsize=7)
        ax.set_ylabel(label)
        ax.legend(fontsize=6, ncol=len(regimes))
    fig.suptitle("Betas by regime with 95% intervals (band: 1 +- delta)")
    return fig


def contrasts(cfg: Config, rq1: pd.DataFrame) -> Figure:
    rows = rq1[(rq1["family"] == "secondary") & (rq1["quantity"] == "delta_capm")]
    primary = set(cfg.evaluation.primary_family)
    fig = Figure(figsize=(10, 4))
    ax = fig.add_subplot()
    x = np.arange(len(rows))
    marks = ["s" if t in primary else "o" for t in rows["ticker"]]
    for xi, (_, row), mark in zip(x, rows.iterrows(), marks, strict=True):
        ax.errorbar(xi, row["estimate"], yerr=row["half_width"], fmt=mark, ms=5, color="C0")
        ax.annotate(row["classification"], (xi, row["estimate"] + row["half_width"]), fontsize=6,
                    ha="center", va="bottom")  # fmt: skip
    delta = cfg.evaluation.sesoi
    ax.axhspan(-delta, delta, color="k", alpha=0.08)
    ax.axhline(0.0, color="k", lw=0.6)
    ax.set_xticks(x, [f"{t}*" if t in primary else t for t in rows["ticker"]], fontsize=7)
    ax.set_ylabel("Delta CAPM (top - bottom)")
    ax.set_title("CAPM contrasts with decision intervals (* primary family; band: +- delta)")
    return fig


def beta_paths(cfg: Config, paths: pd.DataFrame) -> Figure:
    tickers = list(cfg.report.highlight)
    fig = Figure(figsize=(10, 2.4 * len(tickers)))
    for i, ticker in enumerate(tickers):
        ax = fig.add_subplot(len(tickers), 1, i + 1)
        part = paths[paths["ticker"] == ticker]
        dates = pd.to_datetime(part["date"])
        for column, label in (("loading_filtered", "filtered"), ("loading_smoothed", "smoothed"),
                              ("rolling_ols_loading", "rolling OLS")):  # fmt: skip
            ax.plot(dates, part[column], lw=0.8, label=label)
        ax.set_ylabel(ticker)
        ax.legend(fontsize=6, loc="upper left")
    fig.suptitle("Market loading paths")
    return fig


def cumulative_scores(scores: pd.DataFrame, tests: pd.DataFrame) -> Figure:
    wide = scores.pivot(index="date", columns="forecaster", values="CS")
    fig = Figure(figsize=(10, 4))
    ax = fig.add_subplot()
    for _, row in tests[tests["family"] == "primary"].iterrows():
        a, b = row["forecaster_a"], row["forecaster_b"]
        both = wide[[a, b]].dropna()
        ax.plot(pd.to_datetime(both.index), (both[a] - both[b]).cumsum(), label=f"{a} - {b}")
    ax.axhline(0.0, color="k", lw=0.6)
    ax.set_ylabel("cumulative score difference (nats)")
    ax.legend(fontsize=7)
    ax.set_title("Out-of-sample conditional scores, primary comparisons")
    return fig


def pit_histograms(cfg: Config, pits: pd.DataFrame) -> Figure:
    tickers = list(cfg.report.highlight)
    fig = Figure(figsize=(10, 2.2 * len(tickers)))
    bins = np.linspace(0, 1, 21)
    for i, ticker in enumerate(tickers):
        ax = fig.add_subplot(len(tickers), 1, i + 1)
        for name, part in pits[pits["ticker"] == ticker].groupby("forecaster", sort=True):
            ax.hist(part["pit"], bins=bins, density=True, histtype="step", label=name)
        ax.axhline(1.0, color="k", lw=0.6)
        ax.set_ylabel(ticker)
    fig.axes[0].legend(fontsize=6, ncol=3)
    fig.suptitle("PIT histograms (flat at 1 when calibrated)")
    return fig


def model_criteria(table: pd.DataFrame, candidates: pd.DataFrame | None) -> Figure:
    """BIC, AIC, ICL and out-of-sample score by model (SPEC 13): the candidates' train fits,
    frozen, scored on the test days (oos/candidates.csv)."""
    full = table[table["sample"] == "full"]
    fig = Figure(figsize=(10, 4))
    ax = fig.add_subplot(1, 2, 1)
    for column in ("bic", "aic", "icl"):
        ax.plot(full["model"], full[column], "o-", ms=4, label=column.upper())
    ax.tick_params(axis="x", labelrotation=45, labelsize=7)
    ax.legend(fontsize=7)
    ax.set_title("Information criteria, full sample")
    if candidates is not None and len(candidates):
        ax2 = fig.add_subplot(1, 2, 2)
        ax2.bar(candidates["model"], candidates["mean_cs"])
        ax2.tick_params(axis="x", labelrotation=45, labelsize=7)
        ax2.set_title("Out-of-sample score by model (nats per test day)")
    return fig


def k_sensitivity(sens: pd.DataFrame) -> Figure:
    rows = sens[sens["family"] == "primary"]
    fig = Figure(figsize=(6, 4))
    ax = fig.add_subplot()
    for i, (ticker, part) in enumerate(rows.groupby("ticker", sort=True)):
        ax.errorbar(part["K"] + 0.08 * i, part["estimate"], yerr=1.96 * part["se_rob"], fmt="o-",
                    ms=4, label=ticker)  # fmt: skip
    ax.axhline(0.0, color="k", lw=0.6)
    ax.set_xlabel("K")
    ax.set_ylabel("Delta CAPM")
    ax.legend(fontsize=7)
    ax.set_title("Primary contrasts at every certified K (no decisions)")
    return fig


def transition_matrix(estimates: pd.DataFrame) -> Figure:
    rows = estimates[estimates["quantity"] == "A"]
    K = int(rows["regime"].max()) + 1
    A = np.zeros((K, K))
    for _, row in rows.iterrows():
        A[int(row["regime"]), int(row["factor"])] = row["estimate"]
    durations = estimates[estimates["quantity"] == "duration"]["estimate"].to_numpy()
    fig = Figure(figsize=(4.5, 4))
    ax = fig.add_subplot()
    ax.imshow(A, cmap="Greys", vmin=0, vmax=1)
    for j in range(K):
        for k in range(K):
            ax.text(k, j, f"{A[j, k]:.3f}", ha="center", va="center", color="C3", fontsize=8)
    ax.set_xticks(range(K))
    ax.set_yticks(range(K), [f"{k} ({d:.0f} d)" for k, d in enumerate(durations)])
    ax.set_xlabel("to regime")
    ax.set_ylabel("from regime (expected duration)")
    return fig


def standard_errors(estimates: pd.DataFrame) -> Figure:
    rows = estimates[~estimates["scale_flag"].astype(bool) & np.isfinite(estimates["se_obs"])]
    fig = Figure(figsize=(5, 5))
    ax = fig.add_subplot()
    ax.loglog(rows["se_obs"], rows["se_rob"], ".", ms=3, label="se_rob")
    if np.isfinite(rows["se_boot"]).any():
        ax.loglog(rows["se_obs"], rows["se_boot"], ".", ms=3, label="se_boot")
    low, high = float(rows["se_obs"].min()), float(rows["se_obs"].max())
    ax.plot([low, high], [low, high], "k-", lw=0.6)
    ax.set_xlabel("se_obs")
    ax.legend(fontsize=7)
    ax.set_title("Robust and bootstrap against observed-information errors")
    return fig


def make_figures(cfg: Config) -> list[Path]:
    """Write every figure of SPEC 13 for report.model into cfg.figures_dir as PNG without the
    matplotlib "Software" metadata, and return the paths. PLAN R1.

    Built from artifacts only; a figure whose artifact is missing is skipped."""
    out, dpi = cfg.results_dir, cfg.report.dpi
    table = artifacts.read_csv(out / "selection.csv")
    model = report_model(cfg, table)
    written: list[Path] = []

    def read(path: Path, reader: Callable[[Path], pd.DataFrame]) -> pd.DataFrame | None:
        return _strings(reader(path)) if path.exists() else None

    scores = read(out / "oos" / "scores.parquet", pd.read_parquet)
    candidates = read(out / "oos" / "candidates.csv", artifacts.read_csv)
    jobs: list[tuple[str, Callable[[], Figure] | None]] = [
        ("model_criteria.png", lambda: model_criteria(table, candidates)),
    ]
    tests = read(out / "oos" / "tests.csv", artifacts.read_csv)
    if scores is not None and tests is not None:
        jobs.append(("cumulative_scores.png", lambda: cumulative_scores(scores, tests)))
    pits = read(out / "oos" / "pits.parquet", pd.read_parquet)
    if pits is not None:
        jobs.append(("pit_histograms.png", lambda: pit_histograms(cfg, pits)))
    sens = read(out / "k_sensitivity.csv", artifacts.read_csv)
    if sens is not None and len(sens):
        jobs.append(("k_sensitivity.png", lambda: k_sensitivity(sens)))
    if model is not None:
        estimates = read(out / model / "estimates.csv", artifacts.read_csv)
        regimes = read(out / model / "regimes.csv", artifacts.read_csv)
        rq1 = read(out / model / "rq1.csv", artifacts.read_csv)
        paths = read(out / model / "beta_paths.parquet", pd.read_parquet)
        market = cfg.data.factors[0]
        jobs += [
            ("regime_probabilities.png", lambda: regime_probabilities(cfg, regimes)),
            ("loadings_heatmap.png", lambda: loadings_heatmap(estimates)),
            ("betas_by_regime.png", lambda: betas_by_regime(cfg, estimates, market)),
            ("transition_matrix.png", lambda: transition_matrix(estimates)),
            ("standard_errors.png", lambda: standard_errors(estimates)),
        ]
        if rq1 is not None:
            jobs.append(("contrasts.png", lambda: contrasts(cfg, rq1)))
        if paths is not None:
            jobs.append(("beta_paths.png", lambda: beta_paths(cfg, paths)))
    for name, build in jobs:
        written.append(_save(build(), cfg.figures_dir / name, dpi))
    return written
