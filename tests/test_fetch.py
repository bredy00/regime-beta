"""PLAN D6: regime-beta fetch, offline, from cached raw files (SPEC 3.3 to 3.5, 9.8)."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import jax
import numpy as np
import pandas as pd
import pytest

from regime_beta.cli import main
from regime_beta.config import load_config
from regime_beta.core.keys import TEST, key_for
from regime_beta.data import sources
from regime_beta.experiment import run

ROOT = Path(__file__).resolve().parents[1]
TICKERS = ["XLB", "XLC", "XLE", "XLF", "XLI", "XLK", "XLP", "XLRE", "XLU", "XLV", "XLY"]


def write_config(base: Path) -> Path:
    """A temporary experiment on the smoke window whose data live under base."""
    path = base / "fetchtest.toml"
    path.write_text(
        f'extends = "{(ROOT / "configs" / "smoke.toml").as_posix()}"\n\n'
        '[experiment]\nname = "fetchtest"\n\n'
        f'[data]\nraw_dir = "{(base / "raw").as_posix()}"\n'
        f'processed_dir = "{(base / "processed").as_posix()}"\n',
        encoding="utf-8",
    )
    return path


def write_raw_files(raw: Path, factor_end: str = "2021-07-30") -> tuple[Path, Path]:
    """Cached synthetic raw files: sector returns load on same-day Mkt-RF."""
    days = pd.bdate_range("2019-12-02", "2021-07-30", name="date")
    shape = (len(days), 6 + len(TICKERS))
    draws = np.asarray(jax.random.normal(key_for(6, TEST, 1), shape), dtype=np.float64)
    mkt = draws[:, 0]
    cols = {"Mkt-RF": mkt, "SMB": 0.3 * draws[:, 1], "HML": 0.3 * draws[:, 2]}
    cols |= {"RMW": 0.2 * draws[:, 3], "CMA": 0.2 * draws[:, 4], "RF": np.full(len(days), 0.004)}
    factors = pd.DataFrame(cols, index=days)
    excess = mkt[:, None] * np.linspace(0.5, 1.4, len(TICKERS)) + 0.4 * draws[:, 6:]
    closes = 50 * np.cumprod(1 + (excess + 0.004) / 100, axis=0)
    raw.mkdir(parents=True)
    price_path = raw / "etf_close_20260101.parquet"
    pd.DataFrame(closes, index=days, columns=TICKERS).to_parquet(price_path)
    rows = factors.loc[:factor_end]
    lines = [
        "Synthetic factors for the fetch test",
        "This file was created by using the 202609 CRSP database.",
        "",
        ",Mkt-RF,SMB,HML,RMW,CMA,RF",
    ]
    lines += [
        day.strftime("%Y%m%d") + "," + ",".join(f"{v:.4f}" for v in values)
        for day, values in zip(rows.index, rows.to_numpy(), strict=True)
    ]
    lines += ["", "Copyright"]
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("F-F_Research_Data_5_Factors_2x3_daily.csv", "\r\n".join(lines) + "\r\n")
    french_path = raw / "ff5_daily_20260101.zip"
    french_path.write_bytes(buffer.getvalue())
    return price_path, french_path


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbid(*args: object, **kwargs: object) -> None:
        raise AssertionError("fetch must reuse the cached raw files here")

    monkeypatch.setattr(sources, "ib_connect", forbid)
    monkeypatch.setattr(sources.requests, "get", forbid)


def test_fetch_builds_the_panel_from_cached_raw_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    price_path, french_path = write_raw_files(tmp_path / "raw")
    cfg = load_config(write_config(tmp_path))
    path = run.fetch(cfg)
    assert path == tmp_path / "processed" / "fetchtest" / "panel.parquet"
    meta = json.loads((path.parent / "panel_meta.json").read_text(encoding="utf-8"))
    assert meta["raw_sha256"] == {
        "etf_prices": sources.sha256_file(price_path),
        "french_factors": sources.sha256_file(french_path),
    }
    assert meta["crsp_vintage"] == "This file was created by using the 202609 CRSP database."
    assert meta["qa"]["fails"] == [] and meta["window"]["last"] == "2021-06-30"
    assert meta["experiment"] == "fetchtest" and meta["config_hash"] == cfg.config_hash
    assert meta["qa"]["details"]["lag_corr"]["0"] > 0.9
    out = capsys.readouterr().out
    assert out.isascii()
    assert "effective window: 2020-01-02 to 2021-06-30" in out and "FAIL none" in out


def test_a_pinned_vintage_uses_exactly_the_recorded_files(tmp_path: Path) -> None:
    price_path, french_path = write_raw_files(tmp_path / "raw")
    newer = tmp_path / "raw" / "etf_close_20260201.parquet"
    (pd.read_parquet(price_path) * 1.01).to_parquet(newer)
    cfg = load_config(write_config(tmp_path))
    pinned = {
        "etf_prices": sources.sha256_file(price_path),
        "french_factors": sources.sha256_file(french_path),
    }
    path = run.fetch(cfg, pinned=pinned)
    meta = json.loads((path.parent / "panel_meta.json").read_text(encoding="utf-8"))
    assert meta["raw_sha256"] == pinned
    assert run.fetch(cfg)  # unpinned, the newest cache wins
    unpinned = json.loads((path.parent / "panel_meta.json").read_text(encoding="utf-8"))
    assert unpinned["raw_sha256"]["etf_prices"] == sources.sha256_file(newer)
    with pytest.raises(FileNotFoundError, match="recorded"):
        run.fetch(cfg, pinned={**pinned, "etf_prices": "0" * 64})
    with pytest.raises(ValueError, match="vintage"):
        run.fetch(cfg, pinned={"etf_prices": pinned["etf_prices"]})


def test_a_failed_gate_stops_fetch_before_writing(tmp_path: Path) -> None:
    write_raw_files(tmp_path / "raw", factor_end="2021-05-28")
    cfg = load_config(write_config(tmp_path))
    with pytest.raises(run.QualityGateError, match="window end"):
        run.fetch(cfg)
    assert not (tmp_path / "processed" / "fetchtest" / "panel.parquet").exists()


def test_cli_fetch_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    good, bad = tmp_path / "good", tmp_path / "bad"
    write_raw_files(good / "raw")
    write_raw_files(bad / "raw", factor_end="2021-05-28")
    assert main(["fetch", "--config", str(write_config(good))]) == 0
    assert main(["fetch", "--config", str(write_config(bad))]) == 1
    err = capsys.readouterr().err
    assert err.isascii() and "window end" in err
