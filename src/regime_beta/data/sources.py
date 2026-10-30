"""Downloads with caching and JSON sidecars (SPEC 3.5). Network access lives only here."""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import time
import zipfile
from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

PRICE_BUFFER_DAYS = 14  # calendar days downloaded before data.start
FRENCH_PREFIX = "ff5_daily_"
ETF_PREFIX = "etf_close_"
PRIMARY_EXCHANGE = "ARCA"  # the SPDR sector ETFs list on NYSE Arca (SPEC 3.1, A1)
IB_HOST_ENV, DEFAULT_IB_HOST = "REGIME_BETA_IB_HOST", "127.0.0.1"
IB_PORT_ENV, DEFAULT_IB_PORT = "REGIME_BETA_IB_PORT", 4001  # 4002 for a paper login
IB_CLIENT_ENV, DEFAULT_IB_CLIENT_ID = "REGIME_BETA_IB_CLIENT_ID", 17
PACING_S = 1.0  # pause between historical requests, well inside IBKR's pacing limits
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


def ib_settings() -> tuple[str, int, int]:
    """IB Gateway host, port and client id from REGIME_BETA_IB_HOST, REGIME_BETA_IB_PORT and
    REGIME_BETA_IB_CLIENT_ID (defaults: a live Gateway on this machine)."""
    host = os.environ.get(IB_HOST_ENV, DEFAULT_IB_HOST)
    port = int(os.environ.get(IB_PORT_ENV, DEFAULT_IB_PORT))
    client_id = int(os.environ.get(IB_CLIENT_ENV, DEFAULT_IB_CLIENT_ID))
    return host, port, client_id


def ib_connect() -> Any:
    """A read-only ib_async connection to IB Gateway. The Gateway must be running and logged
    in; error 502 or a refused connection means it is not, or listens on another port. No
    account data is requested at start-up beyond the positions call ib_async always makes, and
    a Gateway that accepts the socket but does not answer that call fails here at once instead
    of after every history request has timed out."""
    from ib_async import IB, StartupFetchNONE

    host, port, client_id = ib_settings()
    ib = IB()
    try:
        ib.connect(
            host,
            port,
            clientId=client_id,
            readonly=True,
            timeout=20,
            fetchFields=StartupFetchNONE,
            raiseSyncErrors=True,
        )
    except (ConnectionError, TimeoutError, OSError) as exc:
        ib.disconnect()
        raise RuntimeError(
            f"IB Gateway at {host}:{port} did not answer ({exc}); make sure it is running and "
            "logged in, and close any dialog open in its window"
        ) from exc
    return ib


def _covers(path: Path, tickers: Sequence[str], first_needed: date) -> bool:
    """True when a cached price file holds every ticker from first_needed on."""
    closes = pd.read_parquet(path)
    if not set(tickers) <= set(closes.columns):
        return False
    first = closes[list(tickers)].apply(lambda s: s.first_valid_index())
    return bool((first <= pd.Timestamp(first_needed)).all())


def _bars(ib: Any, contract: Any, duration: str) -> pd.Series:
    """One ticker's ADJUSTED_LAST daily closes. IBKR refuses an end date for adjusted bars, so
    the request always runs back from today."""
    bars = ib.reqHistoricalData(
        contract,
        endDateTime="",
        durationStr=duration,
        barSizeSetting="1 day",
        whatToShow="ADJUSTED_LAST",
        useRTH=True,
        formatDate=1,
    )
    if not bars:
        raise RuntimeError(f"IBKR returned no bars for {contract.symbol}")
    index = pd.DatetimeIndex([pd.Timestamp(b.date) for b in bars])
    return pd.Series([float(b.close) for b in bars], index=index, dtype=np.float64)


def _ib_closes(
    ib: Any, tickers: Sequence[str], first_needed: date
) -> tuple[pd.DataFrame, dict[str, int], str]:
    from ib_async import Stock

    contracts = [Stock(t, "SMART", "USD", primaryExchange=PRIMARY_EXCHANGE) for t in tickers]
    qualified = {c.symbol: c for c in ib.qualifyContracts(*contracts) if getattr(c, "conId", 0)}
    missing = [t for t in tickers if t not in qualified]
    if missing:
        raise ValueError(f"IBKR has no contract for {missing} on {PRIMARY_EXCHANGE}")
    years = math.ceil((date.today() - first_needed).days / 365.25)
    duration = f"{years} Y"
    series = {}
    for i, ticker in enumerate(tickers):
        if i:
            _sleep(PACING_S)
        series[ticker] = with_retries(
            lambda c=qualified[ticker]: _bars(ib, c, duration),
            f"IBKR history for {ticker}",
            hint="; error 162 or 354 means a missing market data permission",
        )
    closes = pd.DataFrame(series).sort_index()
    closes.index.name = "date"
    for ticker in tickers:
        first = closes[ticker].first_valid_index()
        if first is None or first > pd.Timestamp(first_needed):
            raise ValueError(f"IBKR history for {ticker} starts {first}, after {first_needed}")
    return closes, {t: int(qualified[t].conId) for t in tickers}, duration


def download_etf_prices(
    tickers: Sequence[str],
    start: date,
    raw_dir: Path,
    refresh: bool = False,
    pinned_sha256: str | None = None,
    connect: Callable[[], Any] | None = None,
) -> Path:
    """Fetch daily ADJUSTED_LAST closes from IB Gateway with ib_async, back to start -
    PRICE_BUFFER_DAYS (SPEC 3.1, amendment A1), or reuse the newest cache when it covers the
    tickers and the start; write etf_close_YYYYMMDD.parquet and a sidecar with the contract ids
    and the client and server versions. Fails if a ticker comes back empty. Its
    SHA-256 is the "etf_prices" entry of the data vintage; with pinned_sha256, return the
    cached file with that digest and never download (SPEC 3.5, 9.9). connect returns a
    connected client (default ib_connect; tests pass a fake). PLAN D3."""
    if pinned_sha256:
        return pinned_file(raw_dir, ETF_PREFIX, ".parquet", pinned_sha256, "etf_prices")
    first_needed = start - timedelta(days=PRICE_BUFFER_DAYS)
    if not refresh:
        for path in reversed(cached_files(raw_dir, ETF_PREFIX, ".parquet")):
            if _covers(path, tickers, first_needed):
                return path
    ib = (connect or ib_connect)()
    try:
        closes, con_ids, duration = _ib_closes(ib, tickers, first_needed)
        server_version = ib.client.serverVersion()
    finally:
        ib.disconnect()
    buffer = io.BytesIO()
    closes.to_parquet(buffer)
    sidecar = {
        "role": "etf_prices",
        "source": "Interactive Brokers TWS API through IB Gateway",
        "tickers": list(tickers),
        "con_ids": con_ids,
        "primary_exchange": PRIMARY_EXCHANGE,
        "what_to_show": "ADJUSTED_LAST",
        "bar_size": "1 day",
        "use_rth": True,
        "duration": duration,
        "first_needed": first_needed.isoformat(),
        "first_date": closes.index[0].date().isoformat(),
        "last_date": closes.index[-1].date().isoformat(),
        "rows": len(closes),
        "downloaded_at": utc_now(),
        "library": f"ib_async {_ib_async_version()}",
        "server_version": server_version,
    }
    return write_raw(raw_dir, ETF_PREFIX, ".parquet", buffer.getvalue(), sidecar)


def _ib_async_version() -> str:
    import ib_async

    return str(getattr(ib_async, "__version__", "unknown"))
