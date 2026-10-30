"""Downloads with caching and JSON sidecars (SPEC 3.5). Network access lives only here."""

from __future__ import annotations

import hashlib
import io
import json
import re
import time
import zipfile
from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import requests

PRICE_BUFFER_DAYS = 14  # calendar days downloaded before data.start
FRENCH_PREFIX = "ff5_daily_"
ETF_PREFIX = "etf_close_"
ATTEMPTS = 3
TIMEOUT_S = 60
BACKOFF_S = 2.0  # seconds before the second attempt; doubles before the third
_sleep = time.sleep  # tests replace it


def sha256_file(path: Path) -> str:
    """SHA-256 hex digest of a file's bytes."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sidecar_path(path: Path) -> Path:
    """The JSON sidecar of a raw file: same name with .json."""
    return path.with_suffix(".json")


def read_sidecar(path: Path) -> dict[str, Any]:
    """The sidecar of a raw file, or {} when it has none."""
    side = sidecar_path(path)
    return json.loads(side.read_text(encoding="utf-8")) if side.exists() else {}


def cached_files(raw_dir: Path, prefix: str, suffix: str) -> list[Path]:
    """Raw files of one role, oldest first; names carry the download date
    (prefix + YYYYMMDD, then _2, _3, ... for later downloads on the same day)."""
    pattern = re.compile(rf"^{re.escape(prefix)}(\d{{8}})(?:_(\d+))?{re.escape(suffix)}$")
    if not raw_dir.is_dir():
        return []
    found = []
    for path in raw_dir.iterdir():
        match = pattern.match(path.name)
        if match:
            found.append(((match.group(1), int(match.group(2) or 1)), path))
    return [path for _, path in sorted(found)]


def pinned_file(raw_dir: Path, prefix: str, suffix: str, digest: str, role: str) -> Path:
    """The cached raw file whose SHA-256 is the recorded vintage digest (SPEC 3.5, 9.9)."""
    for path in reversed(cached_files(raw_dir, prefix, suffix)):
        if sha256_file(path) == digest:
            return path
    raise FileNotFoundError(
        f"the recorded {role} file (SHA-256 {digest[:16]}...) is not in {raw_dir}; restore "
        "data/raw from the backup, or amend SPEC section 15 to allow a new vintage"
    )


def write_raw(
    raw_dir: Path, prefix: str, suffix: str, payload: bytes, sidecar: dict[str, Any]
) -> Path:
    """Write a new raw file named with today's date, never overwriting different bytes, and
    its sidecar with the SHA-256 and size added."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    stamp = date.today().strftime("%Y%m%d")
    path = raw_dir / f"{prefix}{stamp}{suffix}"
    n = 2
    while path.exists() and path.read_bytes() != payload:
        path = raw_dir / f"{prefix}{stamp}_{n}{suffix}"
        n += 1
    path.write_bytes(payload)
    meta = {
        **sidecar,
        "file": path.name,
        "sha256": hashlib.sha256(payload).hexdigest(),
        "bytes": len(payload),
    }
    text = json.dumps(meta, indent=2, sort_keys=True) + "\n"
    sidecar_path(path).write_text(text, encoding="utf-8", newline="\n")
    return path


def utc_now() -> str:
    """The current UTC time as an ISO 8601 string, to the second."""
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def with_retries[T](action: Callable[[], T], what: str, hint: str = "") -> T:
    """Run action up to ATTEMPTS times with doubling back-off; raise RuntimeError after."""
    last: Exception | None = None
    for attempt in range(1, ATTEMPTS + 1):
        try:
            return action()
        except Exception as exc:  # network libraries raise many types
            last = exc
            if attempt < ATTEMPTS:
                _sleep(BACKOFF_S * 2 ** (attempt - 1))
    raise RuntimeError(f"{what} failed after {ATTEMPTS} attempts: {last}{hint}") from last


def download_french_factors(
    url: str, raw_dir: Path, refresh: bool = False, pinned_sha256: str | None = None
) -> Path:
    """Fetch the factor zip, or reuse the newest cache; write ff5_daily_YYYYMMDD.zip and a
    sidecar (URL, timestamp, SHA-256). requests, 60 s timeout, three attempts. Every experiment
    shares the cached file, whose SHA-256 is the "french_factors" entry of the data vintage.
    With pinned_sha256, return the cached file with that digest and never download (SPEC 3.5,
    9.9). PLAN D2."""
    if pinned_sha256:
        return pinned_file(raw_dir, FRENCH_PREFIX, ".zip", pinned_sha256, "french_factors")
    if not refresh:
        cached = cached_files(raw_dir, FRENCH_PREFIX, ".zip")
        if cached:
            return cached[-1]

    def get() -> bytes:
        response = requests.get(url, timeout=TIMEOUT_S)
        response.raise_for_status()
        return response.content

    payload = with_retries(
        get,
        f"download of {url}",
        hint="; if the library moved the file, copy the current link from the data library page "
        "into configs/default.toml with an amendment entry (PLAN D2)",
    )
    if not zipfile.is_zipfile(io.BytesIO(payload)):
        raise ValueError(f"{url} returned {len(payload)} bytes that are not a zip archive")
    sidecar = {
        "role": "french_factors",
        "url": url,
        "downloaded_at": utc_now(),
        "library": f"requests {requests.__version__}",
    }
    return write_raw(raw_dir, FRENCH_PREFIX, ".zip", payload, sidecar)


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
