"""Data layer: French parser (T10), downloads and caches, panel (T11), quality gates (T25)."""

from __future__ import annotations

import io
import json
import zipfile
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import jax
import numpy as np
import pandas as pd
import pytest
import requests

from regime_beta.config import DataConfig, QAConfig
from regime_beta.core.keys import TEST, key_for
from regime_beta.data import sources
from regime_beta.data.french import (
    FRENCH_COLUMNS,
    crsp_vintage,
    parse_french_csv,
    read_french_zip,
)
from regime_beta.data.panel import build_panel, data_id, load_panel, save_panel, to_arrays
from regime_beta.data.qa import QAReport, run_checks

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


# --- D3: ETF prices from IB Gateway (fake client, no network) -------------------------------


def weekdays(first: date, last: date) -> list[date]:
    days, d = [], first
    while d <= last:
        if d.weekday() < 5:
            days.append(d)
        d += timedelta(days=1)
    return days


class FakeIB:
    """Stands in for ib_async.IB: qualifies contracts and returns daily bars per symbol."""

    def __init__(self, bars: dict[str, list[tuple[date, float]]], con_id: bool = True) -> None:
        self.bars = bars
        self.con_id = con_id
        self.requests: list[dict[str, object]] = []
        self.disconnected = False
        self.client = SimpleNamespace(serverVersion=lambda: 178)

    def qualifyContracts(self, *contracts: object) -> list[object]:  # noqa: N802 (ib_async API)
        for i, contract in enumerate(contracts):
            if self.con_id:
                contract.conId = 1000 + i  # type: ignore[attr-defined]
        return list(contracts)

    def reqHistoricalData(self, contract: object, **kwargs: object) -> list[object]:  # noqa: N802
        symbol = contract.symbol  # type: ignore[attr-defined]
        self.requests.append({"symbol": symbol, **kwargs})
        return [SimpleNamespace(date=d, close=c) for d, c in self.bars.get(symbol, [])]

    def disconnect(self) -> None:
        self.disconnected = True


START = date(2018, 10, 1)
DAYS = weekdays(date(2018, 9, 3), date(2018, 10, 12))


def bars_for(*tickers: str, first: date = DAYS[0]) -> dict[str, list[tuple[date, float]]]:
    return {
        t: [(d, 50.0 + i + k) for k, d in enumerate(DAYS) if d >= first]
        for i, t in enumerate(tickers)
    }


def forbid_connect() -> FakeIB:
    raise AssertionError("no connection expected")


def test_etf_download_requests_adjusted_daily_bars(tmp_path: Path) -> None:
    fake = FakeIB(bars_for("XLU", "XLP"))
    path = sources.download_etf_prices(["XLU", "XLP"], START, tmp_path, connect=lambda: fake)
    assert path.name.startswith("etf_close_") and path.suffix == ".parquet"
    assert fake.disconnected
    for request in fake.requests:
        assert request["whatToShow"] == "ADJUSTED_LAST"
        assert request["endDateTime"] == ""
        assert request["barSizeSetting"] == "1 day"
        assert request["useRTH"] is True
        assert str(request["durationStr"]).endswith(" Y")
    closes = pd.read_parquet(path)
    assert list(closes.columns) == ["XLU", "XLP"]
    assert closes.index.name == "date" and closes.index.tz is None
    assert all(dtype == np.float64 for dtype in closes.dtypes)
    assert closes.loc["2018-09-04", "XLP"] == 52.0
    side = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    assert side["role"] == "etf_prices" and side["what_to_show"] == "ADJUSTED_LAST"
    assert side["con_ids"] == {"XLU": 1000, "XLP": 1001}
    assert side["server_version"] == 178 and side["library"].startswith("ib_async ")
    assert side["sha256"] == sources.sha256_file(path)


def test_etf_download_fails_on_an_empty_ticker(tmp_path: Path, no_sleep: list[float]) -> None:
    fake = FakeIB(bars_for("XLU"))
    with pytest.raises(RuntimeError, match="XLP"):
        sources.download_etf_prices(["XLU", "XLP"], START, tmp_path, connect=lambda: fake)
    assert fake.disconnected
    assert not list(tmp_path.glob("etf_close_*"))


def test_etf_download_fails_when_history_starts_late(tmp_path: Path) -> None:
    fake = FakeIB(bars_for("XLU", first=date(2018, 9, 25)))
    with pytest.raises(ValueError, match="starts"):
        sources.download_etf_prices(["XLU"], START, tmp_path, connect=lambda: fake)


def test_etf_download_needs_contract_ids(tmp_path: Path) -> None:
    fake = FakeIB(bars_for("XLU"), con_id=False)
    with pytest.raises(ValueError, match="contract"):
        sources.download_etf_prices(["XLU"], START, tmp_path, connect=lambda: fake)


def test_etf_cache_is_reused_only_when_it_covers_tickers_and_start(tmp_path: Path) -> None:
    first = sources.download_etf_prices(
        ["XLU", "XLP"], START, tmp_path, connect=lambda: FakeIB(bars_for("XLU", "XLP"))
    )
    assert (
        sources.download_etf_prices(["XLP", "XLU"], START, tmp_path, connect=forbid_connect)
        == first
    )
    fake = FakeIB(bars_for("XLU", "XLP", "XLV"))
    again = sources.download_etf_prices(
        ["XLU", "XLP", "XLV"], START, tmp_path, connect=lambda: fake
    )
    assert again != first and fake.requests


def test_etf_pinned_digest_never_connects(tmp_path: Path) -> None:
    path = sources.download_etf_prices(
        ["XLU"], START, tmp_path, connect=lambda: FakeIB(bars_for("XLU"))
    )
    digest = sources.sha256_file(path)
    got = sources.download_etf_prices(
        ["XLU"], START, tmp_path, refresh=True, pinned_sha256=digest, connect=forbid_connect
    )
    assert got == path


# --- T11: panel ------------------------------------------------------------------------------

QA = QAConfig(
    min_coverage=0.95, rf_range=(-0.01, 0.1), alignment_margin=0.5, max_abs_return=15.0,
    max_zero_run=3, min_train_days=1, min_test_days=1, end_gap_days=7,
)  # fmt: skip
PRICE_DATES = [
    "2020-01-02",
    "2020-01-03",
    "2020-01-06",
    "2020-01-07",
    "2020-01-08",
    "2020-01-09",
    "2020-01-10",
    "2020-01-13",
]
FACTOR_DATES = ["2020-01-03", "2020-01-06", "2020-01-07", "2020-01-08", "2020-01-10", "2020-01-13"]


def data_cfg(tmp_path: Path, **changes: object) -> DataConfig:
    fields: dict[str, object] = {
        "tickers": ("AAA", "BBB"), "start": date(2020, 1, 3), "end": date(2020, 1, 10),
        "test_start": date(2020, 1, 8), "french_url": "https://example.org/ff5.zip",
        "factors": ("Mkt-RF", "SMB", "HML", "RMW", "CMA"), "raw_dir": tmp_path / "raw",
        "processed_dir": tmp_path / "processed", "qa": QA,
    }  # fmt: skip
    fields.update(changes)
    return DataConfig(**fields)  # type: ignore[arg-type]


def hand_prices() -> pd.DataFrame:
    # BBB has no close on 2020-01-06, so it has no return on 01-06 or 01-07 (no forward fill)
    return pd.DataFrame(
        {
            "AAA": [100, 101, 99, 99, 102, 103, 104, 105],
            "BBB": [50, 50.5, np.nan, 51, 52, 52, 53, 54],
        },
        index=pd.DatetimeIndex(PRICE_DATES, name="date"),
        dtype=np.float64,
    )


def hand_factors() -> pd.DataFrame:
    k = np.arange(len(FACTOR_DATES), dtype=np.float64)
    cols = {
        "Mkt-RF": 0.5 + 0.1 * k,
        "SMB": -0.1 * k,
        "HML": 0.05 * k,
        "RMW": 0.2 + 0 * k,
        "CMA": -0.3 + 0 * k,
        "RF": 0.02 + 0 * k,
    }
    return pd.DataFrame(cols, index=pd.DatetimeIndex(FACTOR_DATES, name="date"))


DIGESTS = {"etf_prices": "a" * 64, "french_factors": "b" * 64}


def test_panel_excess_returns_and_inner_join(tmp_path: Path) -> None:
    panel, meta = build_panel(hand_prices(), hand_factors(), data_cfg(tmp_path), DIGESTS)
    assert list(panel.index.strftime("%Y-%m-%d")) == ["2020-01-03", "2020-01-08", "2020-01-10"]
    assert panel.loc["2020-01-03", "AAA"] == pytest.approx(100 * (101 / 100 - 1) - 0.02, abs=1e-12)
    assert panel.loc["2020-01-08", "BBB"] == pytest.approx(100 * (52 / 51 - 1) - 0.02, abs=1e-12)
    assert panel.loc["2020-01-10", "AAA"] == pytest.approx(100 * (104 / 103 - 1) - 0.02, abs=1e-12)
    assert panel.loc["2020-01-08", "Mkt-RF"] == pytest.approx(0.8)
    reasons = {d["date"]: d["reason"] for d in meta["dropped_dates"]}
    assert reasons == {
        "2020-01-06": "no return for BBB",
        "2020-01-07": "no return for BBB",
        "2020-01-09": "no factors",
    }


def test_panel_contract(tmp_path: Path) -> None:
    panel, meta = build_panel(hand_prices(), hand_factors(), data_cfg(tmp_path), DIGESTS)
    assert list(panel.columns) == [
        "split",
        "Mkt-RF",
        "SMB",
        "HML",
        "RMW",
        "CMA",
        "RF",
        "AAA",
        "BBB",
    ]
    assert panel.index.name == "date" and panel.index.tz is None
    assert panel.index.is_unique and panel.index.is_monotonic_increasing
    numeric = panel.drop(columns="split")
    assert all(dtype == np.float64 for dtype in numeric.dtypes)
    assert np.isfinite(numeric.to_numpy()).all()
    assert list(panel["split"]) == ["train", "test", "test"]
    assert (meta["T"], meta["T_train"], meta["T_test"]) == (3, 1, 2)
    assert meta["window"]["last"] == "2020-01-10" and meta["raw_sha256"] == DIGESTS


def test_panel_keeps_the_fixed_end_date(tmp_path: Path) -> None:
    panel, _ = build_panel(hand_prices(), hand_factors(), data_cfg(tmp_path), DIGESTS)
    assert panel.index.max() == pd.Timestamp(
        "2020-01-10"
    )  # 01-13 is in both sources but after data.end
    longer, _ = build_panel(
        hand_prices(), hand_factors(), data_cfg(tmp_path, end=date(2020, 1, 13)), DIGESTS
    )
    assert longer.index.max() == pd.Timestamp("2020-01-13")


def test_panel_uses_the_configured_factors(tmp_path: Path) -> None:
    cfg = data_cfg(tmp_path, factors=("Mkt-RF", "SMB", "HML"))
    panel, _ = build_panel(hand_prices(), hand_factors(), cfg, DIGESTS)
    assert list(panel.columns) == ["split", "Mkt-RF", "SMB", "HML", "RF", "AAA", "BBB"]


def test_panel_and_meta_go_to_each_experiments_directory(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "etf_close_20200114.parquet").write_bytes(b"prices")
    (raw / "ff5_daily_20200114.zip").write_bytes(b"factors")
    digests = {
        "etf_prices": sources.sha256_file(raw / "etf_close_20200114.parquet"),
        "french_factors": sources.sha256_file(raw / "ff5_daily_20200114.zip"),
    }
    cfg = data_cfg(tmp_path)
    panel, meta = build_panel(hand_prices(), hand_factors(), cfg, digests)
    save_panel(panel, meta, cfg.processed_dir / "default")
    save_panel(panel.iloc[:2], meta, cfg.processed_dir / "robust_start_2019")
    saved = json.loads(
        (cfg.processed_dir / "default" / "panel_meta.json").read_text(encoding="utf-8")
    )
    assert saved["raw_sha256"] == digests
    assert len(load_panel(cfg.processed_dir / "default")) == 3
    assert len(load_panel(cfg.processed_dir / "robust_start_2019")) == 2


def test_data_id(tmp_path: Path) -> None:
    panel, meta = build_panel(hand_prices(), hand_factors(), data_cfg(tmp_path), DIGESTS)
    did = data_id(panel)
    assert len(did) == 16 and int(did, 16) >= 0 and meta["data_id"] == did
    save_panel(panel, meta, tmp_path / "p")
    assert data_id(load_panel(tmp_path / "p")) == did
    changed = panel.copy()
    changed.iloc[0, changed.columns.get_loc("AAA")] += 1e-9
    assert data_id(changed) != did


def test_to_arrays_and_contract_checks(tmp_path: Path) -> None:
    cfg = data_cfg(tmp_path)
    panel, _ = build_panel(hand_prices(), hand_factors(), cfg, DIGESTS)
    arrays = to_arrays(panel, cfg)
    assert arrays.F.shape == (3, 5) and arrays.Y.shape == (3, 2)
    assert arrays.F.dtype == np.float64 and arrays.Y.dtype == np.float64
    assert arrays.dates.dtype == np.dtype("datetime64[D]")
    assert list(arrays.test_mask) == [False, True, True]
    assert arrays.factor_names == cfg.factors and arrays.tickers == cfg.tickers
    with pytest.raises(ValueError, match="increasing"):
        to_arrays(panel.iloc[[1, 0, 2]], cfg)
    gap = panel.copy()
    gap.iloc[0, gap.columns.get_loc("AAA")] = np.nan
    with pytest.raises(ValueError, match="finite"):
        to_arrays(gap, cfg)
    with pytest.raises(ValueError, match="columns"):
        to_arrays(panel.drop(columns="RF"), cfg)
    flipped = panel.copy()
    flipped["split"] = ["test", "train", "test"]
    with pytest.raises(ValueError, match="train"):
        to_arrays(flipped, cfg)


# --- T25: quality gates ------------------------------------------------------------------------

QA_GATES = QAConfig(
    min_coverage=0.95, rf_range=(-0.01, 0.1), alignment_margin=0.5, max_abs_return=15.0,
    max_zero_run=3, min_train_days=200, min_test_days=100, end_gap_days=7,
)  # fmt: skip
SYN_TICKERS = ("AAA", "BBB", "CCC")


def synthetic_sources() -> tuple[pd.DataFrame, pd.DataFrame, DataConfig]:
    """400 weekdays where sector returns load on same-day Mkt-RF; prices from returns."""
    days = pd.DatetimeIndex(weekdays(date(2020, 1, 1), date(2021, 7, 30))[:400], name="date")
    draws = np.asarray(jax.random.normal(key_for(25, TEST, 1), (len(days), 8)), dtype=np.float64)
    mkt = draws[:, 0]
    cols = {"Mkt-RF": mkt, "SMB": 0.3 * draws[:, 1], "HML": 0.3 * draws[:, 2]}
    cols |= {"RMW": 0.2 * draws[:, 3], "CMA": 0.2 * draws[:, 4], "RF": np.full(len(days), 0.01)}
    factors = pd.DataFrame(cols, index=days)
    excess = np.column_stack(
        [b * mkt + 0.3 * draws[:, 5 + i] for i, b in enumerate((0.6, 1.0, 1.3))]
    )
    growth = 1 + (excess + 0.01) / 100
    closes = 100 * np.vstack([np.ones(3), np.cumprod(growth, axis=0)])
    price_days = pd.DatetimeIndex([days[0] - pd.Timedelta(days=3), *days], name="date")
    prices = pd.DataFrame(closes, index=price_days, columns=list(SYN_TICKERS))
    cfg = DataConfig(
        tickers=SYN_TICKERS, start=days[0].date(), end=days[-1].date(), test_start=days[260].date(),
        french_url="https://example.org/ff5.zip", factors=("Mkt-RF", "SMB", "HML", "RMW", "CMA"),
        raw_dir=Path("raw"), processed_dir=Path("processed"), qa=QA_GATES,
    )  # fmt: skip
    return prices, factors, cfg


def gates(prices: pd.DataFrame, factors: pd.DataFrame, cfg: DataConfig) -> QAReport:
    panel, _ = build_panel(prices, factors, cfg, DIGESTS)
    return run_checks(panel, prices, factors, cfg.qa, cfg.end)


def test_clean_synthetic_data_pass_every_gate() -> None:
    report = gates(*synthetic_sources())
    assert report.ok, report.fails
    assert report.details["lag_corr"]["0"] > 0.9
    assert max(abs(report.details["lag_corr"]["-1"]), abs(report.details["lag_corr"]["+1"])) < 0.2
    assert not report.warnings


def test_factors_shifted_by_one_day_fail_the_alignment_gate() -> None:
    prices, factors, cfg = synthetic_sources()
    shifted = factors.shift(1).iloc[1:]  # each day carries the previous day's factors
    report = gates(prices, shifted, cfg)
    assert any(f.startswith("alignment") for f in report.fails), report.fails


def test_a_factor_file_ending_a_month_early_fails_the_window_end_gate() -> None:
    prices, factors, cfg = synthetic_sources()
    early = factors.loc[: factors.index[-1] - pd.Timedelta(days=31)]
    report = gates(prices, early, cfg)
    assert any(f.startswith("window end") for f in report.fails), report.fails


def test_other_fail_gates() -> None:
    prices, factors, cfg = synthetic_sources()
    bad_rf = factors.copy()
    bad_rf.iloc[10, bad_rf.columns.get_loc("RF")] = 0.5
    assert any(f.startswith("risk-free") for f in gates(prices, bad_rf, cfg).fails)
    short = DataConfig(**{**cfg.__dict__, "test_start": factors.index[350].date()})
    assert any(f.startswith("split") for f in gates(prices, factors, short).fails)
    sparse = prices.copy()
    sparse.iloc[100:140, 0] = np.nan  # AAA misses 40 of 400 days
    assert any(f.startswith("coverage") for f in gates(sparse, factors, cfg).fails)
    panel, _ = build_panel(prices, factors, cfg, DIGESTS)
    doubled = pd.concat([factors.iloc[:5], factors]).sort_index()
    assert any(
        f.startswith("dates") for f in run_checks(panel, prices, doubled, cfg.qa, cfg.end).fails
    )
    broken = panel.copy()
    broken.iloc[3, broken.columns.get_loc("BBB")] = np.inf
    assert any(
        f.startswith("finite") for f in run_checks(broken, prices, factors, cfg.qa, cfg.end).fails
    )


def test_warn_gates_are_listed_not_fatal() -> None:
    prices, factors, cfg = synthetic_sources()
    moved = prices.copy()
    moved.iloc[50:, 1] *= 1.25  # one 25% jump in BBB
    moved.iloc[200:204, 2] = moved.iloc[199, 2]  # four equal closes in CCC: a run of zero returns
    extra = pd.concat(
        [factors, factors.iloc[[-1]].set_axis([factors.index[-1] + pd.Timedelta(days=3)])]
    )
    cfg_long = DataConfig(
        **{**cfg.__dict__, "end": (factors.index[-1] + pd.Timedelta(days=3)).date()}
    )
    report = gates(moved, extra, cfg_long)
    assert report.ok, report.fails
    text = " ".join(report.warnings)
    assert "large moves" in text and "stale prices" in text and "calendar" in text
    assert report.details["large_moves"][0]["ticker"] == "BBB"
    assert report.details["stale_runs"][0]["ticker"] == "CCC"
