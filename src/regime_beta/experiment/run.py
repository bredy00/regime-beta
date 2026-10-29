"""One function per CLI step. Each step reads upstream artifacts, checks the upstream
inputs/<step>.json, and writes its own artifacts through experiment.artifacts (SPEC 9.5, 9.8)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from regime_beta.config import Config


def fetch(cfg: Config, refresh: bool = False, pinned: dict[str, str] | None = None) -> Path:
    """Download or reuse raw files, run the quality gates, write the panel and its meta (with
    raw_sha256) to cfg.processed_dir, and print the QA report in ASCII. With pinned digests
    (the vintage recorded in prereg.lock, passed by the CLI), reuse exactly the cached raw
    files with those SHA-256 digests, never newer ones, and fail if one is missing
    (SPEC 3.5, 9.9). PLAN D6."""
    raise NotImplementedError("experiment.run.fetch (PLAN D6)")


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
