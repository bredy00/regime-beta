"""Model selection over (K, scale link), selection strength, and the analysis models of RQ1 and
RQ3, which use at least evaluation.min_regimes regimes (SPEC 8.1)."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from regime_beta.inference.em import FitResult
from regime_beta.model.moments import capm_beta, contrast
from regime_beta.model.params import Params, n_params
from regime_beta.model.spec import ModelSpec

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


def secondary_contrasts(
    params: Params, spec: ModelSpec, V_f: np.ndarray | None = None
) -> np.ndarray:
    """The 2N contrasts of the secondary family (SPEC 8.8): Delta_CAPM of every sector, then
    the market-loading Delta_FF of every sector, top minus bottom regime. params must be
    ordered by market variance; V_f is needed without the factor block (SPEC 5.9)."""
    beta = capm_beta(params, spec, None if V_f is None else np.asarray(V_f))
    market = params.B[:, 1, :]
    return np.concatenate([np.asarray(contrast(beta)), np.asarray(contrast(market))])


def answer_spread(fit: FitResult, tolerance: float) -> tuple[int, float, bool]:
    """(competitive optima, spread, answer-stable) for SPEC 6.3: the largest absolute
    difference between the 22 secondary-family contrasts (Delta_CAPM and the market-loading
    Delta_FF of every sector, each optimum ordered by its own market variance) at any
    non-degenerate optimum within est.competitive_window of the best and at the best;
    answer-stable when the spread is at most tolerance (sesoi / 2). K = 1 is always stable.
    PLAN I4, test T45."""
    competitive = fit.diagnostics.get("competitive") or []
    if fit.spec.K == 1 or not competitive:
        return 0, 0.0, True
    best = secondary_contrasts(fit.params, fit.spec, fit.diagnostics.get("V_f"))
    spread = max(
        float(np.max(np.abs(secondary_contrasts(c["params"], fit.spec, c.get("V_f")) - best)))
        for c in competitive
    )
    return len(competitive), spread, spread <= tolerance


def _reasons(fit: FitResult, reliable: bool, stable: bool, spread: float) -> list[str]:
    cert = fit.certificate
    reasons = []
    if cert is None or not cert.certified:
        reasons.append("uncertified: " + (cert.reason if cert is not None else "no certificate"))
    if fit.diagnostics.get("all_degenerate", False):
        reasons.append("degenerate")
    if not reliable:
        reasons.append(f"unreliable: best_hits {fit.diagnostics.get('best_hits')}")
    if not stable:
        reasons.append(f"answer-unstable: spread {spread:.3f}")
    return reasons


def selection_table(
    fits: Mapping[tuple[str, str], FitResult],
    T: Mapping[str, int],
    tolerance: float,
    min_regimes: int,
) -> pd.DataFrame:
    """One row per (model id, sample) with SELECTION_COLUMNS; ICL = BIC + 2 H; boundary
    parameters stay in n_params; eligible = certified, non-degenerate, reliable and
    answer-stable; BIC weights within each sample over eligible models (0 for the others).
    PLAN I4.

    tolerance is sesoi / 2 for answer_spread; selected marks select() and analysis the
    analysis_model() of each sample, whose status every row of the sample carries."""
    rows = []
    for (model, sample), fit in fits.items():
        spec, cert, diag = fit.spec, fit.certificate, fit.diagnostics
        p, days = n_params(spec), T[sample]
        n_comp, spread, stable = answer_spread(fit, tolerance)
        reliable = bool(diag.get("reliable", spec.K == 1))
        reasons = _reasons(fit, reliable, stable, spread)
        bic = -2.0 * fit.loglik + p * np.log(days)
        entropy = float(fit.posterior.entropy)
        rows.append(
            {
                "model": model, "K": spec.K, "scale_link": spec.scale_link, "sample": sample,
                "n_params": p, "loglik": fit.loglik, "objective": fit.objective,
                "aic": -2.0 * fit.loglik + 2.0 * p, "bic": bic, "icl": bic + 2.0 * entropy,
                "entropy": entropy, "bic_weight": 0.0,
                "certified": cert is not None and cert.certified, "reliable": reliable,
                "answer_stable": stable, "eligible": not reasons, "reason": "; ".join(reasons),
                "grad_max_abs": cert.grad_max_abs if cert else np.nan,
                "eig_min": cert.eig_min if cert else np.nan,
                "condition": cert.condition if cert else np.nan,
                "n_fixed": len(cert.fixed) if cert else 0,
                "best_hits": int(diag.get("best_hits", 1)),
                "n_degenerate": int(diag.get("n_degenerate", 0)),
                "n_competitive": n_comp, "answer_spread": spread,
                "selected": False, "analysis": False, "analysis_status": "",
            }
        )  # fmt: skip
    table = pd.DataFrame(rows, columns=list(SELECTION_COLUMNS))
    table = table.sort_values(["sample", "K", "scale_link"], kind="stable").reset_index(drop=True)
    for sample in table["sample"].unique():
        in_sample = table["sample"] == sample
        chosen = in_sample & table["eligible"]
        if chosen.any():
            delta = table.loc[chosen, "bic"] - table.loc[chosen, "bic"].min()
            weights = np.exp(-0.5 * delta)
            table.loc[chosen, "bic_weight"] = weights / weights.sum()
            table.loc[in_sample & (table["model"] == select(table, sample)), "selected"] = True
        model, status = analysis_model(table, sample, min_regimes)
        table.loc[in_sample, "analysis_status"] = status
        if model is not None:
            table.loc[in_sample & (table["model"] == model), "analysis"] = True
    return table


def _best(rows: pd.DataFrame, rule: str) -> str:
    return str(rows.sort_values([rule, "K", "model"], kind="stable")["model"].iloc[0])


def select(table: pd.DataFrame, sample: str, rule: str = "bic") -> str:
    """Model id minimising the rule among the eligible fits of one sample: M_star, the
    answer to RQ2, on sample "full". Raises if none is eligible; an ineligible model with a
    lower criterion is reported by the caller (SPEC 8.1). PLAN I4, test T38."""
    rows = table[(table["sample"] == sample) & table["eligible"].astype(bool)]
    if rows.empty:
        raise ValueError(f"no eligible fit on sample {sample!r}")
    return _best(rows, rule)


def ineligible_minimum(table: pd.DataFrame, sample: str, rule: str = "bic") -> str | None:
    """The rule's minimum over every certified fit of the sample when that fit is not
    eligible (unreliable or answer-unstable), for the README (SPEC 8.1); else None."""
    rows = table[(table["sample"] == sample) & table["certified"].astype(bool)]
    if rows.empty:
        return None
    winner = _best(rows, rule)
    return None if bool(rows.loc[rows["model"] == winner, "eligible"].iloc[0]) else winner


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
    try:
        star = select(table, sample, rule)
    except ValueError:
        return None, "none"
    rows = table[table["sample"] == sample]
    eligible = rows[rows["eligible"].astype(bool)]
    k_star = int(rows.loc[rows["model"] == star, "K"].iloc[0])
    if sample == "full" and k_star == 1:
        return None, "none"
    k_a = max(k_star, min_regimes)
    if k_a == 1:
        return None, "none"
    if k_star == k_a:
        return star, "selected"
    at_k_a = eligible[eligible["K"] == k_a]
    if not at_k_a.empty:
        return _best(at_k_a, rule), "raised"
    below = eligible[(eligible["K"] >= 2) & (eligible["K"] < k_a)]
    if not below.empty:
        return _best(below[below["K"] == below["K"].max()], rule), "fallback"
    return None, "none"


def exploratory_fallback(table: pd.DataFrame, sample: str, k: int) -> str | None:
    """The eligible model with k regimes and the lower BIC of its links in that sample, for
    the exploratory analyses that replace RQ1 or RQ3 when there is no analysis model: k is
    max(2, min_regimes) for RQ1 when BIC selects one regime, and 2 for RQ3; None when no
    such fit is eligible (SPEC 8.1, 8.5, 8.11). PLAN I4, test T49."""
    rows = table[(table["sample"] == sample) & table["eligible"].astype(bool) & (table["K"] == k)]
    return None if rows.empty else _best(rows, "bic")


def evidence_label(delta_bic: float) -> str:
    """Kass and Raftery (1995) label for the BIC difference to the runner-up. PLAN I4."""
    for upper, label in KASS_RAFTERY:
        if delta_bic <= upper:
            return label
    return "very strong"
