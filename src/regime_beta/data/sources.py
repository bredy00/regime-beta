"""Downloads with caching and JSON sidecars (SPEC 3.5). Network access lives only here."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from pathlib import Path

PRICE_BUFFER_DAYS = 14  # calendar days downloaded before data.start


def download_french_factors(
    url: str, raw_dir: Path, refresh: bool = False, pinned_sha256: str | None = None
) -> Path:
    """Fetch the factor zip, or reuse the newest cache; write ff5_daily_YYYYMMDD.zip and a
    sidecar (URL, timestamp, SHA-256). requests, 60 s timeout, three attempts. Every experiment
    shares the cached file, whose SHA-256 is the "french_factors" entry of the data vintage.
    With pinned_sha256, return the cached file with that digest and never download (SPEC 3.5,
    9.9). PLAN D2."""
    raise NotImplementedError("data.sources.download_french_factors (PLAN D2)")


def download_etf_prices(
    tickers: Sequence[str],
    start: date,
    raw_dir: Path,
    refresh: bool = False,
    pinned_sha256: str | None = None,
) -> Path:
    """Fetch daily ADJUSTED_LAST closes from IB Gateway with ib_async, back to start -
    PRICE_BUFFER_DAYS (SPEC 3.1, amendment A1), or reuse the newest cache when it covers the
    tickers and the start; write etf_close_YYYYMMDD.parquet and a sidecar with the contract ids
    and the client and server versions. Fails if a ticker comes back empty. Its
    SHA-256 is the "etf_prices" entry of the data vintage; with pinned_sha256, return the
    cached file with that digest and never download (SPEC 3.5, 9.9). PLAN D3."""
    raise NotImplementedError("data.sources.download_etf_prices (PLAN D3)")
