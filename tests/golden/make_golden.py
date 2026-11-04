"""Write the golden panels and fits of T43 (SPEC 11, PLAN E5).

Run once from the repository root: uv run python tests/golden/make_golden.py
Rerunning overwrites the committed files; any change that moves a golden fit by more than
1e-7 in eta must be explained in the commit message.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from helpers import (  # noqa: E402
    GOLDEN,
    GOLDEN_DAYS,
    GOLDEN_ESTIMATION,
    GOLDEN_LINKS,
    GOLDEN_SEED,
    golden_fit,
    golden_panel,
    random_params,
)

from regime_beta.core.keys import TEST, key_for  # noqa: E402
from regime_beta.model import simulate  # noqa: E402
from regime_beta.model.params import coordinate_names, to_unconstrained  # noqa: E402
from regime_beta.model.spec import ModelSpec  # noqa: E402


def main() -> None:
    for link_id, link in enumerate(GOLDEN_LINKS):
        spec = ModelSpec(K=2, N=3, F=2, scale_link=link)
        truth = random_params(spec, seed=GOLDEN_SEED)
        f, y, _ = simulate.simulate(truth, spec, GOLDEN_DAYS, key_for(GOLDEN_SEED, TEST, link_id))
        rows = np.hstack([np.asarray(f), np.asarray(y)])
        with open(GOLDEN / f"panel_{link}.csv", "w", encoding="utf-8", newline="\n") as out:
            out.write("f0,f1,a,b,c\n")
            for row in rows:
                out.write(",".join(f"{v:.17g}" for v in row) + "\n")
        fit = golden_fit(golden_panel(link), link)  # fit the numbers as stored
        record = {
            "model": fit.spec.name,
            "estimation": GOLDEN_ESTIMATION,
            "objective": fit.objective,
            "certified": fit.certificate.certified,
            "grad_max_abs": fit.certificate.grad_max_abs,
            "names": coordinate_names(fit.spec),
            "eta": [float(v) for v in np.asarray(to_unconstrained(fit.params, fit.spec))],
        }
        text = json.dumps(record, indent=1) + "\n"
        (GOLDEN / f"fit_{link}.json").write_text(text, encoding="utf-8", newline="\n")
        print(f"{fit.spec.name}: objective {fit.objective:.6f}, certified {record['certified']}")


if __name__ == "__main__":
    main()
