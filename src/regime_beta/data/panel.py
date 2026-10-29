"""Build, identify, store and load the analysis panel (SPEC 3.2, 3.3)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from regime_beta.config import PANEL_FILE, PANEL_META_FILE, DataConfig
from regime_beta.core.arrays import PanelArrays

__all__ = ["PANEL_FILE", "PANEL_META_FILE", "build_panel", "data_id", "load_panel", "to_arrays"]


def build_panel(
    prices: pd.DataFrame, factors: pd.DataFrame, cfg: DataConfig, raw_sha256: dict[str, str]
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Excess returns 100 (P_t / P_t-1 - 1) - RF_t, inner join, trim, drop incomplete dates,
    add the split column; return (panel, meta) satisfying the contract of SPEC 3.3. The meta
    holds raw_sha256, the SHA-256 of each raw file by role ("etf_prices", "french_factors"),
    which prereg --record-data locks (SPEC 3.5, 9.9). PLAN D4, test T11."""
    raise NotImplementedError("data.panel.build_panel (PLAN D4)")


def data_id(panel: pd.DataFrame) -> str:
    """First 16 hex characters of the SHA-256 of column names, dates as int64 days and the
    float64 values in C order (SPEC 3.3). PLAN D4."""
    raise NotImplementedError("data.panel.data_id (PLAN D4)")


def to_arrays(panel: pd.DataFrame, cfg: DataConfig) -> PanelArrays:
    """Convert the stored panel to PanelArrays, checking the contract. PLAN D4."""
    raise NotImplementedError("data.panel.to_arrays (PLAN D4)")


def load_panel(processed_dir: Path) -> pd.DataFrame:
    """Read processed_dir / PANEL_FILE, where processed_dir is Config.processed_dir
    (data/processed/<experiment>/), so experiments never read each other's panels. PLAN D4."""
    raise NotImplementedError("data.panel.load_panel (PLAN D4)")
