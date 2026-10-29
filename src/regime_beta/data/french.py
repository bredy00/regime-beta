"""Parser for the Kenneth French daily five-factor CSV (SPEC 3.5)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

FRENCH_COLUMNS = ("Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF")
MISSING_CODES = (-99.99, -999.0)


def parse_french_csv(text: str) -> pd.DataFrame:
    """Header row plus lines whose first field is exactly eight digits (YYYYMMDD).

    Returns a frame indexed by a DatetimeIndex named "date" with FRENCH_COLUMNS as
    float64 in percent. Raises ValueError on a missing-value code or a non-numeric
    field. PLAN D1, test T10.
    """
    raise NotImplementedError("data.french.parse_french_csv (PLAN D1)")


def crsp_vintage(text: str) -> str | None:
    """The 'created using the YYYYMM CRSP database' sentence, if present. PLAN D1."""
    raise NotImplementedError("data.french.crsp_vintage (PLAN D1)")


def read_french_zip(path: Path) -> tuple[pd.DataFrame, str | None]:
    """Open a cached zip; return (factors, CRSP vintage). PLAN D2."""
    raise NotImplementedError("data.french.read_french_zip (PLAN D2)")
