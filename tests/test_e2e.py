"""T39: the whole pipeline offline on a synthetic smoke panel, twice (SPEC 11, PLAN R0)."""

from __future__ import annotations

import json
from pathlib import Path

from helpers import smoke_config, write_synthetic_panel

from regime_beta.experiment import artifacts, run
from regime_beta.experiment.schemas import CSV_COLUMNS, JSON_KEYS, validate_frame, validate_keys


def run_all(cfg: object) -> str:
    """fit, bootstrap, evaluate, report and the checksums, as `regime-beta all` runs them."""
    run.fit(cfg)
    run.bootstrap(cfg)
    run.evaluate(cfg)
    from regime_beta.report.figures import make_figures
    from regime_beta.report.tables import make_tables

    make_figures(cfg)
    make_tables(cfg)
    path = artifacts.write_checksums(cfg.results_dir)
    return path.read_text(encoding="ascii")


def test_the_pipeline_runs_offline_and_reproduces(tmp_path: Path) -> None:  # T39
    cfg = smoke_config(tmp_path)
    write_synthetic_panel(cfg, seed=210)
    first = run_all(cfg)
    out = cfg.results_dir
    assert run.verify(cfg) == []
    for path in sorted(out.rglob("*")):
        key = artifacts.contract_key(path)
        if path.suffix == ".csv" and key in CSV_COLUMNS:
            assert not validate_frame(artifacts.read_csv(path), CSV_COLUMNS[key]), path
        elif path.suffix == ".json" and key in JSON_KEYS:
            assert not validate_keys(
                json.loads(path.read_text(encoding="ascii")), JSON_KEYS[key]
            ), path
    expected = (
        "selection.csv", "k_sensitivity.csv", "composition_breaks.csv", "manifest.json",
        "oos/tests.csv", "oos/calibration.csv", "oos/scores.parquet", "tables.md",
    )  # fmt: skip
    for name in expected:
        assert (out / name).exists(), name
    assert "timings.json" not in first
    assert any(cfg.figures_dir.glob("*.png"))
    second = run_all(cfg)
    assert second == first  # identical checksums on a second run
    (out / "selection.csv").write_text("changed\n", encoding="ascii")
    assert run.verify(cfg) == ["selection.csv"]
