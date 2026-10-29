"""Markdown tables for the README (SPEC 8.11, 9.5)."""

from __future__ import annotations

from pathlib import Path

from regime_beta.config import Config


def make_tables(cfg: Config) -> Path:
    """Write results/<experiment>/tables.md: selection with BIC weights, every pre-registered row
    of SPEC 8.11, forecast tests, calibration, robustness; numbers formatted by SPEC 8.12.
    PLAN R1."""
    raise NotImplementedError("report.tables.make_tables (PLAN R1)")
