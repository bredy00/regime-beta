"""Figures of SPEC 13. Matplotlib with the Agg backend; colour is fine in plots."""

from __future__ import annotations

from pathlib import Path

from regime_beta.config import Config


def make_figures(cfg: Config) -> list[Path]:
    """Write every figure of SPEC 13 for report.model into cfg.figures_dir as PNG without the
    matplotlib "Software" metadata, and return the paths. PLAN R1."""
    raise NotImplementedError("report.figures.make_figures (PLAN R1)")
