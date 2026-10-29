"""Quality gates of SPEC 3.4."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import pandas as pd

from regime_beta.config import QAConfig


@dataclass
class QAReport:
    fails: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    details: dict[str, object] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.fails


def run_checks(
    panel: pd.DataFrame,
    prices: pd.DataFrame,
    factors: pd.DataFrame,
    cfg: QAConfig,
    end: date | None,
) -> QAReport:
    """Every FAIL and WARN rule of SPEC 3.4, including the lead-lag alignment gate and the
    window-end gate (the last panel date at most cfg.end_gap_days before end; skipped when end
    is None). PLAN D5, test T25."""
    raise NotImplementedError("data.qa.run_checks (PLAN D5)")
