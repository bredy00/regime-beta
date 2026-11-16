"""The resource guard, the health checks and the `extend` / `health` steps (exploratory,
owner request 2026-11-16)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from helpers import smoke_config, write_synthetic_panel

from regime_beta.config import load_config
from regime_beta.experiment import artifacts, extend, run
from regime_beta.experiment.schemas import CSV_COLUMNS, JSON_KEYS, validate_frame, validate_keys
from regime_beta.extensions import guards, health
from regime_beta.model.spec import ModelSpec


def test_the_guards_report_resources_and_plan_the_hessian(monkeypatch: pytest.MonkeyPatch) -> None:
    mem = guards.memory_status()
    if sys.platform == "win32":
        assert mem is not None and mem["total"] > mem["available"] > 0
    monkeypatch.setenv("REGIME_BETA_IB_PORT", "1")  # nothing listens on port 1
    assert guards.gateway_open(timeout=0.5) == (False, "127.0.0.1:1")
    plan = guards.hessian_plan(ModelSpec(K=2, N=3, F=2), 300)
    assert 1 <= plan["block"] <= 64 and plan["peak_gb"] > 0
    monkeypatch.setenv("REGIME_BETA_HESSIAN_MB", "0.001")  # a tiny budget forces one direction
    from regime_beta.inference import refine

    refine._BLOCK_SIZES.clear()
    assert guards.hessian_plan(ModelSpec(K=2, N=3, F=2), 301)["block"] == 1
    refine._BLOCK_SIZES.clear()


@pytest.mark.slow
def test_every_procedure_is_healthy() -> None:
    checks = health.numerical_checks(load_config("configs/default.toml").estimation)
    failed = [(c.name, c.value) for c in checks if c.status != "PASS"]
    assert not failed, failed


@pytest.mark.slow
def test_extend_and_health_on_the_smoke_panel(tmp_path: Path) -> None:
    cfg = smoke_config(tmp_path)
    write_synthetic_panel(cfg, seed=220)
    run.fit(cfg)
    run.bootstrap(cfg)
    run.evaluate(cfg)
    out = extend.extend(cfg)
    assert out == tmp_path / "results" / "smoke_extensions"
    for path in sorted(out.rglob("*")):
        key = artifacts.contract_key(path)
        if path.suffix == ".csv" and key in CSV_COLUMNS:
            assert not validate_frame(artifacts.read_csv(path), CSV_COLUMNS[key]), path
        elif path.suffix == ".json" and key in JSON_KEYS:
            assert not validate_keys(artifacts.read_json(path), JSON_KEYS[key]), path
    for name in ("backtests.csv", "hedge.csv", "network.csv", "propagator.csv", "td.csv",
                 "extensions.json", "checksums.sha256"):  # fmt: skip
        assert (out / name).exists(), name
    assert artifacts.verify_checksums(out) == []
    assert not (
        cfg.results_dir / "extensions.json"
    ).exists()  # the pre-registered results stay as they were
    summary = artifacts.read_json(out / "extensions.json")
    assert summary["spectral"]["full"]["lambda2"] < 1 and np.isfinite(summary["td"][0]["p_value"])
    _, frame = extend.health_step(cfg)
    artifact_rows = frame[frame["area"] == "artifacts"]
    assert len(artifact_rows) >= 3 and (artifact_rows["status"] == "PASS").all()
