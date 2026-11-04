"""Export the realistic designs of the slow parts of T45 and T48 from the real fit.

The prototype's realistic parameter sets (SPEC 8.13, Appendix C) are not in the repository.
On 2026-11-04 the owner decided that the realistic designs come from the real fit instead:
the K = 3 and K = 4 full-sample fits with the scale link of the analysis model M_A.

Run once, after `regime-beta fit` on the real data, from the repository root:
    uv run python tests/fixtures/make_realistic.py
It writes tests/fixtures/realistic.json (natural parameters, the panel's length, tickers and
factors, and the provenance of the fit). Commit it with the results of that run.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from regime_beta.config import load_config, parse_model_id
from regime_beta.data.panel import load_panel
from regime_beta.experiment import artifacts
from regime_beta.experiment.evaluating import analysis_or_fallback

OUT = Path(__file__).resolve().parent / "realistic.json"


def main() -> None:
    cfg = load_config("configs/default.toml")
    results = cfg.results_dir
    table = artifacts.read_csv(results / "selection.csv")
    model_a, exploratory = analysis_or_fallback(table, "full", cfg)
    if model_a is None:
        raise SystemExit("no analysis model and no exploratory fit: no realistic design")
    link = parse_model_id(model_a)[1]
    panel = load_panel(cfg.processed_dir)
    inputs = artifacts.read_json(results / "inputs" / "fit.json")
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    ).stdout.strip()
    record = {
        "decision": "realistic designs from the real fit (owner, 2026-11-04)",
        "source": {
            "analysis_model": model_a,
            "exploratory": exploratory,
            "data_id": inputs["data_id"],
            "config_hash": inputs["config_hash"],
            "git_commit": commit,
        },
        "days": int(len(panel)),
        "factors": list(cfg.data.factors),
        "tickers": list(cfg.data.tickers),
    }
    for k in (3, 4):
        model = f"k{k}_{link}"
        fit = artifacts.read_json(results / model / "params.json")
        record[f"k{k}"] = {
            "model": model,
            "params": fit["params"],
            "certified": bool(fit["certificate"]["certified"]),
        }
    OUT.write_text(
        json.dumps(record, indent=1, sort_keys=True) + "\n", encoding="ascii", newline="\n"
    )
    print(f"wrote {OUT} from {model_a} (link {link}, {record['days']} days)")


if __name__ == "__main__":
    main()
