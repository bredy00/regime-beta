"""Artifact writers: contracts, formats, inputs and the manifest (SPEC 9.5, PLAN I5)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from regime_beta.config import Config, load_config
from regime_beta.evaluation.selection import SELECTION_COLUMNS
from regime_beta.experiment import artifacts


@pytest.fixture
def cfg(tmp_path: Path) -> Config:
    base = load_config("configs/default.toml")
    return replace(base, report=replace(base.report, results_dir=tmp_path / "results"))


def test_json_is_sorted_ascii_lf_with_exact_floats(tmp_path: Path) -> None:
    path = tmp_path / "k3_shared" / "params.json"
    obj = {
        "model": "k3_shared", "params": {"b": [0.1, 1 / 3, 2.0], "a": np.float64(np.pi)},
        "fixed": {}, "certificate": {"certified": True, "eig_min": float("nan")},
    }  # fmt: skip
    artifacts.write_json(path, obj)
    raw = path.read_bytes()
    assert b"\r\n" not in raw and raw.isascii()
    text = raw.decode("ascii")
    assert text.index('"certificate"') < text.index('"model"') < text.index('"params"')
    back = json.loads(text)
    assert back["schema_version"] == 7 and back["params"]["b"] == [0.1, 1 / 3, 2.0]
    assert back["params"]["a"] == np.pi and isinstance(back["params"]["b"][2], float)
    assert np.isnan(back["certificate"]["eig_min"])
    with pytest.raises(artifacts.ContractError, match="certificate"):
        artifacts.write_json(
            tmp_path / "k3_shared" / "params.json", {"model": "x", "params": {}, "fixed": {}}
        )


def test_csv_follows_its_contract_with_exact_floats(tmp_path: Path) -> None:
    row = {c: 0 for c in SELECTION_COLUMNS}
    row |= {
        "model": "k2_shared", "scale_link": "shared", "sample": "full", "reason": "",
        "analysis_status": "selected", "loglik": -1 / 3, "objective": -0.5, "aic": 1.0,
        "bic": 2.0, "icl": 3.0, "entropy": 0.25, "bic_weight": 1.0, "grad_max_abs": 1e-12,
        "eig_min": 0.1, "condition": 10.0, "answer_spread": 0.0, "certified": True,
        "reliable": True, "answer_stable": True, "eligible": True, "selected": True,
        "analysis": True,
    }  # fmt: skip
    frame = pd.DataFrame([row], columns=list(SELECTION_COLUMNS))
    path = tmp_path / "selection.csv"
    artifacts.write_csv(path, frame)
    assert b"\r\n" not in path.read_bytes()
    back = artifacts.read_csv(path)
    assert back.loc[0, "loglik"] == -1 / 3 and back.loc[0, "grad_max_abs"] == 1e-12
    with pytest.raises(artifacts.ContractError, match="bic"):
        artifacts.write_csv(path, frame.drop(columns=["bic"]))


def test_inputs_refuse_stale_upstream_artifacts(cfg: Config) -> None:
    path = artifacts.write_inputs(cfg, "fit", "data-1")
    assert path == cfg.results_dir / "inputs" / "fit.json"
    record = json.loads(path.read_text())
    assert record["config_hash"] == cfg.config_hash and record["data_id"] == "data-1"
    artifacts.check_inputs(cfg, "fit", "data-1")
    with pytest.raises(artifacts.StaleInputsError, match="rerun `regime-beta fit"):
        artifacts.check_inputs(cfg, "fit", "data-2")
    other = replace(cfg, config_hash="0" * 64)
    with pytest.raises(artifacts.StaleInputsError, match="config_hash"):
        artifacts.check_inputs(other, "fit", "data-1")
    with pytest.raises(artifacts.StaleInputsError, match="run `regime-beta bootstrap` first"):
        artifacts.check_inputs(cfg, "bootstrap", "data-1")


def test_the_manifest_has_no_times_and_timings_do(cfg: Config) -> None:
    artifacts.update_manifest(
        cfg, "fit", {"data_id": "data-1", "panel_meta": {"T": 2000}, "models": 8}
    )
    artifacts.update_manifest(cfg, "bootstrap", {"replicates": 1999})
    manifest = json.loads((cfg.results_dir / "manifest.json").read_text())
    assert manifest["data_id"] == "data-1" and manifest["panel_meta"] == {"T": 2000}
    assert manifest["steps"] == {"fit": {"models": 8}, "bootstrap": {"replicates": 1999}}
    assert "numpy" in manifest["versions"] and manifest["config_hash"] == cfg.config_hash
    assert "time" not in json.dumps(manifest).lower().replace("timings", "")
    artifacts.record_timing(cfg, "fit", 12.5)
    timings = json.loads((cfg.results_dir / "timings.json").read_text())
    assert timings["steps"]["fit"]["seconds"] == 12.5 and "start" in timings["steps"]["fit"]


def test_contract_keys_of_paths() -> None:
    assert (
        artifacts.contract_key(Path("results/default/k3_shared/estimates.csv"))
        == "{model}/estimates.csv"
    )
    assert artifacts.contract_key(Path("results/default/inputs/fit.json")) == "inputs/{step}.json"
    assert artifacts.contract_key(Path("results/default/oos/tests.csv")) == "oos/tests.csv"
    assert artifacts.contract_key(Path("results/default/selection.csv")) == "selection.csv"


def test_checksums_cover_every_artifact_but_timings_and_health(tmp_path: Path) -> None:  # T37
    # health.csv records this machine's memory, disk, working tree and times, and every health
    # run rewrites it, so checksumming it broke verify of default_extensions (2026-11-24)
    out = tmp_path / "results"
    artifacts.write_text(out / "tables.md", "| a |\n")
    artifacts.write_text(out / "health.csv", "area,status\nenvironment,PASS\n")
    boot = {  # every key of the bootstrap.json contract
        "model": "k3_shared", "n_requested": 19, "n_excluded": 0, "n_relabelled": 0,
        "excluded_share": 0.0, "excluded_flag": False,
        "excluded_reasons": {"degenerate": 0, "not converged": 0},
        "n_objective_not_finite": 0, "iterations_median": 20.0, "iterations_max": 30,
    }  # fmt: skip
    artifacts.write_json(out / "k3_shared" / "bootstrap.json", boot)
    artifacts.write_json(out / "timings.json", {"steps": {}})
    first = artifacts.write_checksums(out).read_text(encoding="ascii")
    assert [line.split("  ")[1] for line in first.splitlines()] == [
        "k3_shared/bootstrap.json",
        "tables.md",
    ]
    assert artifacts.verify_checksums(out) == []
    artifacts.write_json(out / "timings.json", {"steps": {"fit": 1}})  # times may change
    artifacts.write_text(out / "health.csv", "area,status\nenvironment,WARN\n")  # so may health
    assert artifacts.verify_checksums(out) == []
    assert artifacts.write_checksums(out).read_text(encoding="ascii") == first
    artifacts.write_text(out / "tables.md", "| b |\n")
    artifacts.write_text(out / "extra.md", "new\n")
    assert artifacts.verify_checksums(out) == ["extra.md", "tables.md"]


def test_verify_skips_health_in_an_older_checksum_list(tmp_path: Path) -> None:
    # checksum lists written before health.csv was excluded still name it
    out = tmp_path / "results"
    artifacts.write_text(out / "tables.md", "| a |\n")
    listed = artifacts.write_checksums(out).read_text(encoding="ascii")
    (out / artifacts.CHECKSUMS).write_text(listed + "0" * 64 + "  health.csv\n", encoding="ascii")
    artifacts.write_text(out / "health.csv", "area,status\nenvironment,PASS\n")
    assert artifacts.verify_checksums(out) == []
