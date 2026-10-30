"""Parser for the Kenneth French daily five-factor CSV (SPEC 3.5)."""

from __future__ import annotations

import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

FRENCH_COLUMNS = ("Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF")
MISSING_CODES = (-99.99, -999.0)
_DATE = re.compile(r"^\d{8}$")
# "This file was created by using the 202609 CRSP database." (older files: "created using")
_VINTAGE = re.compile(r"created (?:by )?using the \d{6} CRSP database")


def parse_french_csv(text: str) -> pd.DataFrame:
    """Header row plus lines whose first field is exactly eight digits (YYYYMMDD).

    Returns a frame indexed by a DatetimeIndex named "date" with FRENCH_COLUMNS as
    float64 in percent. Raises ValueError on a missing-value code or a non-numeric
    field. PLAN D1, test T10.
    """
    header = ["", *FRENCH_COLUMNS]
    seen_header = False
    dates: list[str] = []
    rows: list[list[float]] = []
    for line in text.splitlines():
        fields = [f.strip() for f in line.split(",")]
        if not seen_header:
            seen_header = fields == header
            continue
        if not _DATE.match(fields[0]):
            continue  # blank lines and the copyright footer
        if len(fields) != len(header):
            raise ValueError(
                f"French file: {fields[0]} has {len(fields)} fields, expected {len(header)}"
            )
        values = []
        for name, raw in zip(FRENCH_COLUMNS, fields[1:], strict=True):
            try:
                value = float(raw)
            except ValueError:
                raise ValueError(
                    f"French file: non-numeric {name} on {fields[0]}: {raw!r}"
                ) from None
            if not np.isfinite(value):
                raise ValueError(f"French file: non-numeric {name} on {fields[0]}: {raw!r}")
            if value in MISSING_CODES:
                raise ValueError(f"French file: missing-value code {raw} for {name} on {fields[0]}")
            values.append(value)
        dates.append(fields[0])
        rows.append(values)
    if not seen_header:
        raise ValueError("French file: header row ',Mkt-RF,SMB,HML,RMW,CMA,RF' not found")
    if not rows:
        raise ValueError("French file: no data lines after the header")
    index = pd.DatetimeIndex(pd.to_datetime(dates, format="%Y%m%d"), name="date")
    return pd.DataFrame(
        np.asarray(rows, dtype=np.float64), index=index, columns=list(FRENCH_COLUMNS)
    )


def crsp_vintage(text: str) -> str | None:
    """The 'created using the YYYYMM CRSP database' sentence, if present. PLAN D1."""
    for line in text.splitlines():
        if _VINTAGE.search(line):
            return line.strip()
    return None


def read_french_zip(path: Path) -> tuple[pd.DataFrame, str | None]:
    """Open a cached zip; return (factors, CRSP vintage). PLAN D2."""
    with zipfile.ZipFile(path) as archive:
        members = [n for n in archive.namelist() if n.lower().endswith(".csv")]
        if len(members) != 1:
            raise ValueError(f"{path.name}: expected one CSV inside, found {members}")
        text = archive.read(members[0]).decode("utf-8", errors="replace")
    return parse_french_csv(text), crsp_vintage(text)
