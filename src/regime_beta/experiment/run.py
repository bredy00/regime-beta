"""One function per CLI step. Each step reads upstream artifacts, checks the upstream
inputs/<step>.json, and writes its own artifacts through experiment.artifacts (SPEC 9.5, 9.8)."""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from regime_beta.config import PANEL_META_FILE, Config
from regime_beta.core.arrays import PanelArrays
from regime_beta.data.french import read_french_zip
from regime_beta.data.panel import build_panel, data_id, load_panel, save_panel, to_arrays
from regime_beta.data.qa import format_report, run_checks
from regime_beta.data.sources import (
    download_etf_prices,
    download_french_factors,
    read_sidecar,
    sha256_file,
)
from regime_beta.evaluation import selection
from regime_beta.experiment import artifacts, evaluating, fitting
from regime_beta.inference import bootstrap as boot

RAW_ROLES = ("etf_prices", "french_factors")


class QualityGateError(RuntimeError):
    """A FAIL rule of the quality gates (SPEC 3.4) stopped fetch; no panel was written."""


def fetch(cfg: Config, refresh: bool = False, pinned: dict[str, str] | None = None) -> Path:
    """Download or reuse raw files, run the quality gates, write the panel and its meta (with
    raw_sha256) to cfg.processed_dir, and print the QA report in ASCII. With pinned digests
    (the vintage recorded in prereg.lock, passed by the CLI), reuse exactly the cached raw
    files with those SHA-256 digests, never newer ones, and fail if one is missing
    (SPEC 3.5, 9.9). PLAN D6."""
    pinned = pinned or {}
    if pinned and set(pinned) != set(RAW_ROLES):
        raise ValueError(f"the recorded data vintage must list {RAW_ROLES}, found {sorted(pinned)}")
    data = cfg.data
    french_path = download_french_factors(
        data.french_url, data.raw_dir, refresh, pinned.get("french_factors")
    )
    price_path = download_etf_prices(
        data.tickers, data.start, data.raw_dir, refresh, pinned.get("etf_prices")
    )
    raw_sha256 = {"etf_prices": sha256_file(price_path), "french_factors": sha256_file(french_path)}
    factors, vintage = read_french_zip(french_path)
    prices = pd.read_parquet(price_path)
    panel, meta = build_panel(prices, factors, data, raw_sha256)
    report = run_checks(panel, prices, factors, data.qa, data.end)
    meta |= {
        "experiment": cfg.name,
        "config_hash": cfg.config_hash,
        "crsp_vintage": vintage,
        "raw_files": {
            "etf_prices": {"path": price_path.as_posix(), **read_sidecar(price_path)},
            "french_factors": {"path": french_path.as_posix(), **read_sidecar(french_path)},
        },
        "qa": {"fails": report.fails, "warnings": report.warnings, "details": report.details},
    }
    print(f"fetch: experiment {cfg.name}")
    print(f"  prices:  {price_path.as_posix()} (sha256 {raw_sha256['etf_prices'][:16]})")
    print(f"  factors: {french_path.as_posix()} (sha256 {raw_sha256['french_factors'][:16]})")
    print(f"  CRSP vintage: {vintage}")
    print(format_report(report))
    window = meta["window"]
    print(f"  effective window: {window['first']} to {window['last']}")
    if not report.ok:
        raise QualityGateError(
            f"{len(report.fails)} quality gate(s) failed, no panel written: "
            + "; ".join(report.fails)
        )
    path = save_panel(panel, meta, cfg.processed_dir)
    print(f"  panel: {path.as_posix()} (data_id {meta['data_id']})")
    return path


def _load(cfg: Config) -> tuple[PanelArrays, str, dict[str, Any]]:
    panel = load_panel(cfg.processed_dir)
    meta = json.loads((cfg.processed_dir / PANEL_META_FILE).read_text(encoding="utf-8"))
    return to_arrays(panel, cfg.data), data_id(panel), meta


def fit(cfg: Config, models: Sequence[str] | None = None) -> Path:
    """Fit every candidate model (default: cfg.model_ids()) on train and full sample, in
    increasing K for each link and sample so that the K - 1 fit supplies split candidates
    (SPEC 6.3); certify, compute information and robust standard errors, check answer
    stability, and write the selection table (BIC weights, reliability, answer spread,
    eligibility, the BIC choices and the analysis models M_A and M_A_train) and per-model
    artifacts. PLAN I6."""
    started = time.perf_counter()
    arrays, did, meta = _load(cfg)
    fits, pooled = fitting.fit_models(cfg, arrays, models)
    T = {"full": arrays.T, "train": arrays.n_train}
    table = selection.selection_table(
        fits, T, tolerance=cfg.evaluation.sesoi / 2, min_regimes=cfg.evaluation.min_regimes
    )
    out = cfg.results_dir
    artifacts.write_csv(out / "selection.csv", table)
    for model in sorted({m for m, _ in fits}):
        full = fits[(model, "full")]
        frame, df_rob = fitting.estimates_frame(
            full, arrays, pooled[(model, "full")], cfg.inference.robust_terms
        )
        record = fitting.params_record(model, full, fits.get((model, "train")), pooled, df_rob)
        artifacts.write_json(out / model / "params.json", record)
        artifacts.write_csv(out / model / "estimates.csv", frame)
        artifacts.write_csv(out / model / "regimes.csv", fitting.regimes_frame(full, arrays))
    star = table.loc[table["selected"] & (table["sample"] == "full"), "model"]
    print(f"fit: M_star {star.iloc[0] if len(star) else 'none'}; " + "; ".join(
        f"{s}: analysis {table.loc[table['sample'] == s, 'analysis_status'].iloc[0]}"
        for s in table["sample"].unique()
    ))  # fmt: skip
    artifacts.write_inputs(cfg, "fit", did)
    artifacts.update_manifest(
        cfg, "fit", {"data_id": did, "panel_meta": meta, "models": sorted({m for m, _ in fits})}
    )
    artifacts.record_timing(cfg, "fit", time.perf_counter() - started)
    return out


def boot_models(cfg: Config, table: pd.DataFrame) -> list[str]:
    """inference.boot_models: "analysis" is M_A, or the exploratory fit of SPEC 8.1 when BIC
    selects one regime; otherwise the listed model ids."""
    if cfg.inference.boot_models != "analysis":
        return list(cfg.inference.boot_models)
    full = table[table["sample"] == "full"]
    chosen = full.loc[full["analysis"].astype(bool), "model"]
    if len(chosen):
        return [str(chosen.iloc[0])]
    k = max(2, cfg.evaluation.min_regimes)
    fallback = selection.exploratory_fallback(table, "full", k)
    return [] if fallback is None else [fallback]


def bootstrap(cfg: Config) -> Path:
    """Parametric bootstrap for inference.boot_models with alignment, decisions and
    diagnostics. PLAN I6.

    Writes se_boot and the 95% percentile interval into {model}/estimates.csv, the aligned
    replicate draws of every quantity to {model}/bootstrap.parquet (one column per
    estimates row) and the counts to {model}/bootstrap.json."""
    started = time.perf_counter()
    arrays, did, _ = _load(cfg)
    artifacts.check_inputs(cfg, "fit", did)
    out = cfg.results_dir
    table = artifacts.read_csv(out / "selection.csv")
    models = boot_models(cfg, table)
    for model in models:
        record = artifacts.read_json(out / model / "params.json")
        fit_, sigma0 = fitting.load_fit(cfg, record, model, arrays)
        result = boot.bootstrap(fit_, arrays, cfg.estimation, cfg.inference, sigma0)
        draws = fitting.bootstrap_draws(fit_, arrays, result)
        estimates = artifacts.read_csv(out / model / "estimates.csv")
        for column in ("quantity", "ticker", "factor"):
            estimates[column] = estimates[column].fillna("").astype("string")
        if len(draws) > 1:
            estimates["se_boot"] = draws.std(axis=0, ddof=1)
            estimates["ci_lo"] = np.percentile(draws, 2.5, axis=0)
            estimates["ci_hi"] = np.percentile(draws, 97.5, axis=0)
        artifacts.write_csv(out / model / "estimates.csv", estimates)
        frame = pd.DataFrame(draws, columns=[str(i) for i in range(draws.shape[1])])
        artifacts.write_parquet(out / model / "bootstrap.parquet", frame)
        share = result.n_excluded / max(result.n_requested, 1)
        its = np.asarray(result.iterations if result.iterations is not None else [], dtype=float)
        artifacts.write_json(
            out / model / "bootstrap.json",
            {
                "model": model, "n_requested": result.n_requested,
                "n_excluded": result.n_excluded, "n_relabelled": result.n_relabelled,
                "excluded_share": share,
                "excluded_flag": share > cfg.inference.max_excluded_share,
                "excluded_reasons": result.reasons or {},
                "n_objective_not_finite": result.n_objective_not_finite,
                "iterations_median": float(np.median(its)) if its.size else None,
                "iterations_max": int(its.max()) if its.size else None,
            },
        )  # fmt: skip
        why = result.reasons or {}
        print(f"bootstrap: {model}: {len(draws)} of {result.n_requested} replicates kept, "
              f"{result.n_relabelled} relabelled; excluded: {why.get('degenerate', 0)} "
              f"degenerate ({result.n_objective_not_finite} with an objective that broke down), "
              f"{why.get('not converged', 0)} not converged")  # fmt: skip
    artifacts.write_inputs(cfg, "bootstrap", did)
    artifacts.update_manifest(cfg, "bootstrap", {"models": models})
    artifacts.record_timing(cfg, "bootstrap", time.perf_counter() - started)
    return out


def evaluate(cfg: Config) -> Path:
    """Forecasters and their tests (Holm over the RQ3 primary pairs), calibration, beta paths,
    the RQ1 table (contrasts, levels, dispersion), regime diagnostics, regime source,
    composition breaks, episodes and the coherence check (SPEC 8.2 to 8.10). PLAN V7."""
    started = time.perf_counter()
    arrays, did, _ = _load(cfg)
    artifacts.check_inputs(cfg, "fit", did)
    artifacts.check_inputs(cfg, "bootstrap", did)
    out = cfg.results_dir
    table = artifacts.read_csv(out / "selection.csv")
    records = {m: artifacts.read_json(out / m / "params.json") for m in sorted(set(table["model"]))}
    scores, tests, calib, found, info = evaluating.forecasts(cfg, arrays, table, records)
    artifacts.write_parquet(out / "oos" / "scores.parquet", scores)
    artifacts.write_csv(out / "oos" / "tests.csv", tests)
    artifacts.write_csv(out / "oos" / "calibration.csv", calib)
    artifacts.write_csv(
        out / "oos" / "candidates.csv", evaluating.candidate_scores(cfg, arrays, table, records)
    )
    artifacts.write_parquet(
        out / "oos" / "pits.parquet", evaluating.pit_frame(arrays, info["pits"])
    )
    result = evaluating.evaluate_models(cfg, arrays, table, records)
    m_a = result["m_a"]
    if result["rq1"] is not None:
        artifacts.write_csv(out / m_a / "rq1.csv", result["rq1"])
    if result["k_sensitivity"] is not None:
        artifacts.write_csv(out / "k_sensitivity.csv", result["k_sensitivity"])
    artifacts.write_csv(out / "composition_breaks.csv", result["breaks"])
    window = cfg.evaluation.rolling_window
    for model, diag in result["diagnostics"].items():
        if model == m_a:
            diag["path_comparison"] = evaluating.path_comparisons(cfg, arrays, found)
            diag["forecast_origins"] = info["origins"]
        artifacts.write_json(out / model / "diagnostics.json", diag)
        frame = evaluating.beta_path_frame(result["fits"][model], arrays, window)
        artifacts.write_parquet(out / model / "beta_paths.parquet", frame)
    print(f"evaluate: M_A {m_a or 'none'}{' (exploratory)' if result['exploratory'] else ''}; "
          f"M_A_train {info['m_train'] or 'none'}; {len(tests)} forecast comparisons")  # fmt: skip
    artifacts.write_inputs(cfg, "evaluate", did)
    artifacts.update_manifest(
        cfg, "evaluate",
        {"m_a": m_a, "m_train": info["m_train"], "rq1_exploratory": result["exploratory"],
         "rq3_exploratory": info["exploratory"]},
    )  # fmt: skip
    artifacts.record_timing(cfg, "evaluate", time.perf_counter() - started)
    return out


def verify(cfg: Config) -> list[str]:
    """Recompute every checksum of results/<experiment>/ and return the paths that differ.
    PLAN R4."""
    return artifacts.verify_checksums(cfg.results_dir)
