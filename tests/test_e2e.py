"""T39: the whole pipeline offline on a synthetic smoke panel, twice (SPEC 11, PLAN R0)."""

from __future__ import annotations

import json
import tomllib
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest
from helpers import smoke_config, write_synthetic_panel

from regime_beta.experiment import artifacts, run
from regime_beta.experiment.evaluating import analysis_or_fallback
from regime_beta.experiment.schemas import CSV_COLUMNS, JSON_KEYS, validate_frame, validate_keys

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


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


def assert_valid_artifacts(out: Path) -> None:
    """Every CSV and JSON artifact under out satisfies its contract in experiment/schemas.py."""
    for path in sorted(out.rglob("*")):
        key = artifacts.contract_key(path)
        if path.suffix == ".csv" and key in CSV_COLUMNS:
            assert not validate_frame(artifacts.read_csv(path), CSV_COLUMNS[key]), path
        elif path.suffix == ".json" and key in JSON_KEYS:
            assert not validate_keys(
                json.loads(path.read_text(encoding="ascii")), JSON_KEYS[key]
            ), path


def test_the_pipeline_runs_offline_and_reproduces(tmp_path: Path) -> None:  # T39
    cfg = smoke_config(tmp_path)
    write_synthetic_panel(cfg, seed=210)
    first = run_all(cfg)
    out = cfg.results_dir
    assert run.verify(cfg) == []
    assert_valid_artifacts(out)
    expected = (
        "selection.csv", "k_sensitivity.csv", "composition_breaks.csv", "manifest.json",
        "oos/tests.csv", "oos/calibration.csv", "oos/scores.parquet", "oos/candidates.csv",
        "tables.md",
    )  # fmt: skip
    for name in expected:
        assert (out / name).exists(), name
    # a candidate's out-of-sample score is hmm_frozen's when the candidate is M_A_train
    table = artifacts.read_csv(out / "selection.csv")
    m_train = analysis_or_fallback(table, "train", cfg)[0]
    cands = artifacts.read_csv(out / "oos" / "candidates.csv")
    scores = pd.read_parquet(out / "oos" / "scores.parquet")
    frozen = scores.loc[scores["forecaster"] == "hmm_frozen", "CS"]
    assert m_train in set(cands["model"]) and len(frozen)
    row = cands[cands["model"] == m_train].iloc[0]
    assert row["n"] == len(frozen) and row["mean_cs"] == pytest.approx(frozen.mean(), rel=1e-12)
    assert "BIC points" in (out / "tables.md").read_text(encoding="ascii")
    assert "timings.json" not in first
    assert any(cfg.figures_dir.glob("*.png"))
    second = run_all(cfg)
    assert second == first  # identical checksums on a second run
    (out / "selection.csv").write_text("changed\n", encoding="ascii")
    assert run.verify(cfg) == ["selection.csv"]


@pytest.mark.slow
@pytest.mark.parametrize("experiment", ["ablation_beta_only", "ablation_gaussian"])
def test_the_pipeline_runs_for_the_ablations(tmp_path: Path, experiment: str) -> None:
    """The [model] section of an ablation config on the smoke panel, once through: every step
    runs, every artifact is valid and both RQ3 primary comparisons are there. Without it, three
    failures went unseen until the real runs: the pooled scale indexed the empty sigma_f, the
    coherence check had no factor moments without the factor block (SPEC 5.9, 8.10), and under
    Gaussian tails the rolling t benchmark had no nu (SPEC 8.3)."""
    text = (CONFIGS / f"{experiment}.toml").read_text(encoding="utf-8")
    changes = {
        k: tuple(v) if isinstance(v, list) else v for k, v in tomllib.loads(text)["model"].items()
    }
    cfg = smoke_config(tmp_path)
    cfg = replace(cfg, model=replace(cfg.model, **changes))
    write_synthetic_panel(cfg, seed=210)
    run_all(cfg)
    assert run.verify(cfg) == []
    assert_valid_artifacts(cfg.results_dir)
    tests = artifacts.read_csv(cfg.results_dir / "oos" / "tests.csv")
    primary = set(tests.loc[tests["family"] == "primary", "forecaster_b"])
    assert primary == {f"ols{cfg.evaluation.rolling_window}_t", "static_rolling"}
