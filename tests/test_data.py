"""Data layer: French parser (T10), downloads and caches, panel (T11), quality gates (T25)."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import requests

from regime_beta.data import sources
from regime_beta.data.french import (
    FRENCH_COLUMNS,
    crsp_vintage,
    parse_french_csv,
    read_french_zip,
)

FIXTURES = Path(__file__).parent / "fixtures"
FRENCH_SAMPLE = FIXTURES / "ff5_daily_sample.csv"


def french_text() -> str:
    return FRENCH_SAMPLE.read_text(encoding="utf-8")


# --- T10: French parser -------------------------------------------------------------------


def test_french_parser_reads_the_fixture() -> None:
    df = parse_french_csv(french_text())
    assert list(df.columns) == list(FRENCH_COLUMNS)
    assert isinstance(df.index, pd.DatetimeIndex)
    assert df.index.name == "date"
    assert df.index.tz is None
    assert list(df.index.strftime("%Y-%m-%d")) == [
        "1963-07-01", "1963-07-02", "1963-07-03", "2026-09-30",
    ]  # fmt: skip
    assert all(dtype == np.float64 for dtype in df.dtypes)
    # percent units are kept, not divided by 100
    assert df.loc["1963-07-01", "Mkt-RF"] == 1.11
    assert df.loc["2026-09-30", "CMA"] == -0.89
    assert df.loc["1963-07-03", "RF"] == 0.03


def test_french_parser_ignores_header_text_and_footer() -> None:
    df = parse_french_csv(french_text())
    assert len(df) == 4
    assert np.isfinite(df.to_numpy()).all()


def test_french_parser_reads_crlf_like_lf() -> None:
    lf = parse_french_csv(french_text())
    crlf = parse_french_csv(french_text().replace("\n", "\r\n"))
    pd.testing.assert_frame_equal(lf, crlf)


@pytest.mark.parametrize("code", ["-99.99", "-999", "-999.0"])
def test_french_parser_rejects_missing_value_codes(code: str) -> None:
    text = french_text().replace("   -0.56,", f"   {code},")
    with pytest.raises(ValueError, match="missing-value code"):
        parse_french_csv(text)


@pytest.mark.parametrize("bad", ["n/a", "", "1.2.3"])
def test_french_parser_rejects_non_numeric_fields(bad: str) -> None:
    text = french_text().replace("    0.75,", f"    {bad},")
    with pytest.raises(ValueError, match="non-numeric"):
        parse_french_csv(text)


def test_french_parser_needs_the_header_row() -> None:
    text = french_text().replace(",Mkt-RF,SMB,HML,RMW,CMA,RF", "")
    with pytest.raises(ValueError, match="header"):
        parse_french_csv(text)


def test_french_parser_rejects_a_short_data_line() -> None:
    text = french_text().replace("19630702,   -0.12,", "19630702,")
    with pytest.raises(ValueError, match="fields"):
        parse_french_csv(text)


def test_crsp_vintage_sentence() -> None:
    assert crsp_vintage(french_text()) == "This file was created by using the 202609 CRSP database."
    other = "This file was created using the 202501 CRSP database.\n,Mkt-RF\n"
    assert crsp_vintage(other) == "This file was created using the 202501 CRSP database."
    assert crsp_vintage(",Mkt-RF,SMB,HML,RMW,CMA,RF\n19630701,1,1,1,1,1,1\n") is None


# --- D2: French download, cache and sidecar ------------------------------------------------

FRENCH_URL = "https://example.org/F-F_Research_Data_5_Factors_2x3_daily_CSV.zip"


def french_zip_bytes(text: str | None = None) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("F-F_Research_Data_5_Factors_2x3_daily.csv", text or french_text())
    return buf.getvalue()


class FakeResponse:
    def __init__(self, content: bytes, status: int = 200) -> None:
        self.content = content
        self.status_code = status

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} error")


@pytest.fixture
def no_sleep(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    slept: list[float] = []
    monkeypatch.setattr(sources, "_sleep", slept.append)
    return slept


def forbid_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: object, **kwargs: object) -> FakeResponse:
        raise AssertionError("no download expected")

    monkeypatch.setattr(sources.requests, "get", fail)


def test_read_french_zip(tmp_path: Path) -> None:
    path = tmp_path / "ff5.zip"
    path.write_bytes(french_zip_bytes())
    factors, vintage = read_french_zip(path)
    assert list(factors.columns) == list(FRENCH_COLUMNS) and len(factors) == 4
    assert vintage == "This file was created by using the 202609 CRSP database."


def test_french_download_writes_cache_and_sidecar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, float]] = []

    def get(url: str, timeout: float) -> FakeResponse:
        calls.append((url, timeout))
        return FakeResponse(french_zip_bytes())

    monkeypatch.setattr(sources.requests, "get", get)
    path = sources.download_french_factors(FRENCH_URL, tmp_path)
    assert calls == [(FRENCH_URL, 60)]
    assert path.parent == tmp_path and path.name.startswith("ff5_daily_") and path.suffix == ".zip"
    side = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    assert side["role"] == "french_factors" and side["url"] == FRENCH_URL
    assert side["sha256"] == sources.sha256_file(path)
    assert side["library"].startswith("requests ") and side["downloaded_at"]


def test_french_download_reuses_the_newest_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "ff5_daily_20260101.zip").write_bytes(french_zip_bytes())
    newest = tmp_path / "ff5_daily_20260201.zip"
    newest.write_bytes(french_zip_bytes(french_text().replace("1.11", "1.12")))
    forbid_network(monkeypatch)
    assert sources.download_french_factors(FRENCH_URL, tmp_path) == newest


def test_french_refresh_downloads_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "ff5_daily_20260101.zip").write_bytes(french_zip_bytes())
    monkeypatch.setattr(
        sources.requests, "get", lambda url, timeout: FakeResponse(french_zip_bytes())
    )
    path = sources.download_french_factors(FRENCH_URL, tmp_path, refresh=True)
    assert path.name != "ff5_daily_20260101.zip"


def test_french_pinned_digest_wins_and_never_downloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    older = tmp_path / "ff5_daily_20260101.zip"
    older.write_bytes(french_zip_bytes())
    (tmp_path / "ff5_daily_20260201.zip").write_bytes(
        french_zip_bytes(french_text().replace("1.11", "1.12"))
    )
    forbid_network(monkeypatch)
    digest = sources.sha256_file(older)
    assert sources.download_french_factors(FRENCH_URL, tmp_path, pinned_sha256=digest) == older
    assert (
        sources.download_french_factors(FRENCH_URL, tmp_path, refresh=True, pinned_sha256=digest)
        == older
    )
    with pytest.raises(FileNotFoundError, match="recorded"):
        sources.download_french_factors(FRENCH_URL, tmp_path, pinned_sha256="0" * 64)


def test_french_download_retries_with_backoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_sleep: list[float]
) -> None:
    outcomes: list[object] = [
        requests.ConnectionError("down"),
        FakeResponse(b"", 503),
        FakeResponse(french_zip_bytes()),
    ]

    def get(url: str, timeout: float) -> FakeResponse:
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome  # type: ignore[return-value]

    monkeypatch.setattr(sources.requests, "get", get)
    path = sources.download_french_factors(FRENCH_URL, tmp_path)
    assert path.exists() and len(no_sleep) == 2 and no_sleep[1] > no_sleep[0]


def test_french_download_gives_up_after_three_attempts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_sleep: list[float]
) -> None:
    monkeypatch.setattr(sources.requests, "get", lambda url, timeout: FakeResponse(b"", 404))
    with pytest.raises(RuntimeError, match="3 attempts"):
        sources.download_french_factors(FRENCH_URL, tmp_path)
    assert not list(tmp_path.glob("ff5_daily_*"))


def test_french_download_rejects_a_non_zip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_sleep: list[float]
) -> None:
    monkeypatch.setattr(
        sources.requests, "get", lambda url, timeout: FakeResponse(b"<html>moved</html>")
    )
    with pytest.raises(ValueError, match="not a zip"):
        sources.download_french_factors(FRENCH_URL, tmp_path)
