"""The fit and bootstrap steps on a synthetic smoke panel (PLAN I6; the full pipeline is T39)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from helpers import smoke_config, write_synthetic_panel

from regime_beta.experiment import artifacts, fitting, run


@pytest.mark.slow
def test_fit_bootstrap_and_evaluate_write_valid_artifacts(tmp_path: Path) -> None:
    cfg = smoke_config(tmp_path)
    arrays = write_synthetic_panel(cfg, seed=170)
    out = run.fit(cfg)
    table = artifacts.read_csv(out / "selection.csv")
    assert set(table["model"]) == set(cfg.model_ids()) and set(table["sample"]) == {"full", "train"}
    for model in cfg.model_ids():
        record = artifacts.read_json(out / model / "params.json")
        assert {"params", "fixed", "certificate", "train"} <= set(record)
        regimes = artifacts.read_csv(out / model / "regimes.csv")
        assert len(regimes) == arrays.T and regimes["viterbi"].between(0, int(model[1]) - 1).all()
        rebuilt, _ = fitting.load_fit(cfg, record, model, arrays)
        assert rebuilt.objective == pytest.approx(record["objective"], rel=1e-12)
    estimates = artifacts.read_csv(out / "k2_independent" / "estimates.csv")
    loadings = estimates[estimates["quantity"] == "beta_ff"]
    certified = artifacts.read_json(out / "k2_independent" / "params.json")["certificate"][
        "certified"
    ]
    if certified:
        assert np.isfinite(loadings["se_obs"]).all() and np.isfinite(loadings["se_rob"]).all()
    assert estimates.loc[estimates["quantity"] == "nu_f", "scale_flag"].all()

    run.bootstrap(cfg)
    for model in run.boot_models(cfg, table):
        boot = artifacts.read_json(out / model / "bootstrap.json")
        assert boot["n_requested"] == cfg.inference.n_boot
        reasons = boot["excluded_reasons"]
        assert set(reasons) == {"degenerate", "not converged"}
        assert sum(reasons.values()) == boot["n_excluded"]
        assert 0 <= boot["n_objective_not_finite"] <= reasons["degenerate"]
        draws = artifacts.read_csv(out / model / "estimates.csv")
        kept = boot["n_requested"] - boot["n_excluded"]
        if kept > 1:
            assert np.isfinite(draws.loc[draws["quantity"] == "beta_ff", "se_boot"]).all()
    run.evaluate(cfg)
    for name in ("oos/tests.csv", "oos/calibration.csv", "composition_breaks.csv",
                 "k_sensitivity.csv", "oos/scores.parquet"):  # fmt: skip
        assert (out / name).exists(), name
    tests = artifacts.read_csv(out / "oos" / "tests.csv")
    assert (tests["family"] == "primary").sum() == 2
    for model in cfg.model_ids():
        diag = artifacts.read_json(out / model / "diagnostics.json")
        assert sum(diag["occupancy"]) == pytest.approx(arrays.T)
        assert (out / model / "beta_paths.parquet").exists()
    for model in run.boot_models(cfg, table):
        rq1 = artifacts.read_csv(out / model / "rq1.csv")
        assert set(rq1["family"]) == {"primary", "level", "dispersion", "secondary"}
        assert artifacts.read_json(out / model / "diagnostics.json")["regime_source"] is not None
    write_synthetic_panel(cfg, seed=171)  # new data: bootstrap must refuse the old fit
    with pytest.raises(artifacts.StaleInputsError, match="fit"):
        run.bootstrap(cfg)
