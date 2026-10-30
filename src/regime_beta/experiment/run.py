"""One function per CLI step. Each step reads upstream artifacts, checks the upstream
inputs/<step>.json, and writes its own artifacts through experiment.artifacts (SPEC 9.5, 9.8)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from regime_beta.config import Config
from regime_beta.data.french import read_french_zip
from regime_beta.data.panel import build_panel, save_panel
from regime_beta.data.qa import format_report, run_checks
from regime_beta.data.sources import (
    download_etf_prices,
    download_french_factors,
    read_sidecar,
    sha256_file,
)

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


def fit(cfg: Config, models: Sequence[str] | None = None) -> Path:
    """Fit every candidate model (default: cfg.model_ids()) on train and full sample, in
    increasing K for each link and sample so that the K - 1 fit supplies split candidates
    (SPEC 6.3); certify, compute information and robust standard errors, check answer
    stability, and write the selection table (BIC weights, reliability, answer spread,
    eligibility, the BIC choices and the analysis models M_A and M_A_train) and per-model
    artifacts. PLAN I6."""
    raise NotImplementedError("experiment.run.fit (PLAN I6)")


def bootstrap(cfg: Config) -> Path:
    """Parametric bootstrap for inference.boot_models with alignment, decisions and
    diagnostics. PLAN I6."""
    raise NotImplementedError("experiment.run.bootstrap (PLAN I6)")


def evaluate(cfg: Config) -> Path:
    """Forecasters and their tests (Holm over the RQ3 primary pairs), calibration, beta paths,
    the RQ1 table (contrasts, levels, dispersion), regime diagnostics, regime source,
    composition breaks, episodes and the coherence check (SPEC 8.2 to 8.10). PLAN V7."""
    raise NotImplementedError("experiment.run.evaluate (PLAN V7)")


def verify(cfg: Config) -> list[str]:
    """Recompute every checksum of results/<experiment>/ and return the paths that differ.
    PLAN R4."""
    raise NotImplementedError("experiment.run.verify (PLAN R4)")
