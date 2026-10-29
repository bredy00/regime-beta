"""Model selection over (K, scale link), selection strength, and the analysis models of RQ1 and
RQ3, which use at least evaluation.min_regimes regimes (SPEC 8.1)."""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

from regime_beta.inference.em import FitResult

SELECTION_COLUMNS = (
    "model", "K", "scale_link", "sample", "n_params", "loglik", "objective", "aic", "bic", "icl",
    "entropy", "bic_weight", "certified", "reliable", "answer_stable", "eligible", "reason",
    "grad_max_abs", "eig_min", "condition", "n_fixed", "best_hits", "n_degenerate",
    "n_competitive", "answer_spread", "selected", "analysis", "analysis_status",
)  # fmt: skip
"""selected: the BIC choice of the sample (M_star on the full sample); analysis: the analysis
model of the sample (M_A, M_A_train) with its status from analysis_model (SPEC 8.1)."""

KASS_RAFTERY = ((2.0, "not worth more than a bare mention"), (6.0, "positive"), (10.0, "strong"))
"""Upper bounds of Delta BIC for each label; above 10 the evidence is "very strong"."""


def selection_table(
    fits: Mapping[tuple[str, str], FitResult], T: Mapping[str, int]
) -> pd.DataFrame:
    """One row per (model id, sample) with SELECTION_COLUMNS; ICL = BIC + 2 H; boundary
    parameters stay in n_params; eligible = certified, non-degenerate, reliable and
    answer-stable; BIC weights within each sample over eligible models (0 for the others).
    PLAN I4."""
    raise NotImplementedError("evaluation.selection.selection_table (PLAN I4)")


def select(table: pd.DataFrame, sample: str, rule: str = "bic") -> str:
    """Model id minimising the rule among the eligible fits of one sample: M_star, the
    answer to RQ2, on sample "full". Raises if none is eligible; an ineligible model with a
    lower criterion is reported by the caller (SPEC 8.1). PLAN I4, test T38."""
    raise NotImplementedError("evaluation.selection.select (PLAN I4)")


def analysis_model(
    table: pd.DataFrame, sample: str, min_regimes: int, rule: str = "bic"
) -> tuple[str | None, str]:
    """(model id, status) of the analysis model of SPEC 8.1: M_A on sample "full" (RQ1) and
    M_A_train on "train" (RQ3). With K_sel the K of select(table, sample):
    - on "full", K_sel = 1 gives (None, "none"): RQ1 makes no claim (exploratory_fallback);
    - otherwise K_A = max(K_sel, min_regimes) (on "train" also when K_sel = 1). The select()
      model when its K is K_A ("selected"); else the eligible K_A fit with the lower criterion
      of its two links ("raised"); else the eligible fit with the largest K in [2, K_A)
      ("fallback"); else (None, "none"). K_A = 1, possible only with min_regimes = 1, also
      gives (None, "none").
    PLAN I4, tests T38 and T49."""
    raise NotImplementedError("evaluation.selection.analysis_model (PLAN I4)")


def answer_spread(fit: FitResult, tolerance: float) -> tuple[int, float, bool]:
    """(competitive optima, spread, answer-stable) for SPEC 6.3: the largest absolute
    difference between the 22 secondary-family contrasts (Delta_CAPM and the market-loading
    Delta_FF of every sector, each optimum ordered by its own market variance) at any
    non-degenerate optimum within est.competitive_window of the best and at the best;
    answer-stable when the spread is at most tolerance (sesoi / 2). K = 1 is always stable.
    PLAN I4, test T45."""
    raise NotImplementedError("evaluation.selection.answer_spread (PLAN I4)")


def exploratory_fallback(table: pd.DataFrame, sample: str, k: int) -> str | None:
    """The eligible model with k regimes and the lower BIC of its links in that sample, for
    the exploratory analyses that replace RQ1 or RQ3 when there is no analysis model: k is
    max(2, min_regimes) for RQ1 when BIC selects one regime, and 2 for RQ3; None when no
    such fit is eligible (SPEC 8.1, 8.5, 8.11). PLAN I4, test T49."""
    raise NotImplementedError("evaluation.selection.exploratory_fallback (PLAN I4)")


def evidence_label(delta_bic: float) -> str:
    """Kass and Raftery (1995) label for the BIC difference to the runner-up. PLAN I4."""
    raise NotImplementedError("evaluation.selection.evidence_label (PLAN I4)")
