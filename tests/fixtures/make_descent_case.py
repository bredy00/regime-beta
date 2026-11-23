"""Export the fit behind the EM descent of 2026-11-23 for the regression test of T7.

The bootstrap of robust_pre_2023 stopped when bootstrap replicate 1623 of k2_shared lowered
the EM objective: its simulated panel never visits regime 0, the refit squeezes regime 0 to
about six effective days, and the normal-equation solve of the weighted least squares was
too inexact there to be the exact maximiser that EM needs. This writes the full-sample
k2_shared parameters (natural parameters only, no data) so that the test can regenerate the
replicate from its bootstrap key and check that EM stays monotone.

usage (repository root, after `uv run regime-beta fit --config configs/robust_pre_2023.toml`):
    uv run python tests/fixtures/make_descent_case.py
"""

from __future__ import annotations

import json
from pathlib import Path

from regime_beta.config import load_config
from regime_beta.data.panel import load_panel, to_arrays
from regime_beta.experiment import artifacts, fitting
from regime_beta.model.params import to_json

OUT = Path(__file__).resolve().parent / "descent_case.json"
MODEL, REPLICATE = "k2_shared", 1623


def main() -> None:
    cfg = load_config("configs/robust_pre_2023.toml")
    arrays = to_arrays(load_panel(cfg.processed_dir), cfg.data)
    record = artifacts.read_json(cfg.results_dir / MODEL / "params.json")
    fit, sigma0 = fitting.load_fit(cfg, record, MODEL, arrays)
    if sigma0 is not None:
        raise SystemExit("expected no shrinkage prior in robust_pre_2023")
    inputs = artifacts.read_json(cfg.results_dir / "inputs" / "fit.json")
    out = {
        "decision": "EM descent of 2026-11-23: bootstrap replicate of robust_pre_2023",
        "source": {"experiment": cfg.name, "data_id": inputs.get("data_id"),
                   "config_hash": inputs.get("config_hash")},
        "model": MODEL, "days": int(fit.diagnostics.get("n_days", arrays.T)),
        "seed": cfg.estimation.seed, "replicate": REPLICATE,
        "params": to_json(fit.params, fit.spec),
    }  # fmt: skip
    OUT.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="ascii", newline="\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
