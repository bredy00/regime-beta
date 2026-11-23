"""Markdown tables for the README (SPEC 8.11, 9.5)."""

from __future__ import annotations

import math
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from regime_beta.config import Config
from regime_beta.core.stats import round_to_se
from regime_beta.evaluation import selection
from regime_beta.experiment import artifacts
from regime_beta.experiment.evaluating import analysis_or_fallback


def format_p(p: float) -> str:
    """Two significant digits; below 0.001 as "< 0.001" (SPEC 8.12)."""
    if p is None or not math.isfinite(p):
        return "-"
    if p < 0.001:
        return "< 0.001"
    digits = max(1 - math.floor(math.log10(p)), 0)
    return f"{p:.{digits}f}"


def format_se(se: float) -> str:
    if se is None or not math.isfinite(se) or se <= 0:
        return "-"
    return round_to_se(0.0, se)[1]


def format_estimate(estimate: float, se: float) -> str:
    """The estimate to the place of the second significant digit of its SE, with the SE."""
    if not math.isfinite(estimate):
        return "-"
    text, se_text = round_to_se(estimate, se)
    return f"{text} ({se_text})" if se_text not in ("nan", "0") else text


def markdown(frame: pd.DataFrame) -> str:
    """A plain Markdown table."""

    def cell(value: object) -> str:
        if isinstance(value, bool):
            return "yes" if value else "no"
        if value is None or (isinstance(value, float) and not math.isfinite(value)):
            return "-"
        return str(value)

    header = "| " + " | ".join(frame.columns) + " |"
    rule = "|" + "|".join("---" for _ in frame.columns) + "|"
    rows = ["| " + " | ".join(cell(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([header, rule, *rows])


def report_model(cfg: Config, table: pd.DataFrame) -> str | None:
    """report.model: "analysis" is M_A (or the exploratory fit when BIC selects one regime)."""
    if cfg.report.model != "analysis":
        return cfg.report.model
    return analysis_or_fallback(table, "full", cfg)[0]


def _pairs(values: Iterable[float], ses: Iterable[float]) -> list[str]:
    return [format_estimate(v, s) for v, s in zip(values, ses, strict=True)]


def selection_section(table: pd.DataFrame) -> list[str]:
    rows = pd.DataFrame(
        {
            "sample": table["sample"],
            "model": table["model"],
            "log L": [f"{v:.1f}" for v in table["loglik"]],
            "BIC": [f"{v:.1f}" for v in table["bic"]],
            "BIC weight": [format_p(v) if v > 0 else "0" for v in table["bic_weight"]],
            "certified": table["certified"].astype(bool),
            "best hits": table["best_hits"],
            "reliable": table["reliable"].astype(bool),
            "answer-stable": table["answer_stable"].astype(bool),
            "eligible": table["eligible"].astype(bool),
            "BIC choice": table["selected"].astype(bool),
            "analysis": [
                s if a else ""
                for s, a in zip(table["analysis_status"], table["analysis"], strict=True)
            ],
            "reason": table["reason"].fillna(""),
        }
    )
    return ["## Model selection (SPEC 8.1)", "", markdown(rows), "", *strength_lines(table), ""]


def strength_lines(table: pd.DataFrame) -> list[str]:
    """Per sample, BIC's choice against the eligible runner-up with the Kass and Raftery (1995)
    label, and whether the BIC minimum over all certified fits is ineligible (SPEC 8.1)."""
    lines = []
    for sample in dict.fromkeys(table["sample"]):
        part = table[table["sample"] == sample].sort_values("bic")
        eligible = part[part["eligible"].astype(bool)]
        if not len(eligible):
            continue
        star = str(eligible["model"].iloc[0])
        if len(eligible) > 1:
            delta = float(eligible["bic"].iloc[1] - eligible["bic"].iloc[0])
            text = (
                f"- {sample}: `{star}` over `{eligible['model'].iloc[1]}` by {delta:.1f} BIC "
                f"points: {selection.evidence_label(delta)} (Kass and Raftery 1995)."
            )
        else:
            text = f"- {sample}: `{star}`, the only eligible fit."
        certified = part[part["certified"].astype(bool)]
        if len(certified) and str(certified["model"].iloc[0]) != star:
            text += (
                f" The BIC minimum over all certified fits, `{certified['model'].iloc[0]}`, "
                "is not eligible."
            )
        lines.append(text)
    return lines


def candidates_section(cands: pd.DataFrame) -> list[str]:
    """Out-of-sample scores by candidate (SPEC 8.1, 8.11): each candidate's train fit, frozen,
    scored on the test days as hmm_frozen is. Reported next to BIC; no decisions."""
    rows = pd.DataFrame(
        {
            "model": cands["model"],
            "test days": cands["n"],
            "mean conditional score": [f"{v:.3f}" for v in cands["mean_cs"]],
            "mean joint score": [f"{v:.3f}" for v in cands["mean_js"]],
        }
    )
    title = "## Out-of-sample scores by candidate (SPEC 8.1, 8.11; no decisions)"
    note = (
        "Nats per test day: the candidates' train fits, frozen, scored on the test days as "
        "`hmm_frozen` is (SPEC 8.3)."
    )
    return [title, "", note, "", markdown(rows), ""]


def rq1_section(model: str, rq1: pd.DataFrame) -> list[str]:
    rows = pd.DataFrame(
        {
            "family": rq1["family"],
            "ticker": rq1["ticker"].fillna(""),
            "statistic": rq1["quantity"],
            "estimate (se_rob)": _pairs(rq1["estimate"], rq1["se_rob"]),
            "se_obs": [format_se(v) for v in rq1["se_obs"]],
            "se_boot": [format_se(v) for v in rq1["se_boot"]],
            "p_dec": [format_p(v) for v in rq1["p_dec"]],
            "adjusted p": [format_p(v) for v in rq1["p_adjusted"]],
            "rejected": rq1["rejected"].astype(bool),
            "fragile": rq1["fragile"].astype(bool),
            "class": rq1["classification"].fillna(""),
            "exclusion bound": [format_se(v) for v in rq1["exclusion_bound"]],
        }
    )
    note = (
        " (exploratory)" if "exploratory" in rq1 and rq1["exploratory"].astype(bool).any() else ""
    )
    return [f"## RQ1: {model}{note} (SPEC 8.8, 8.11)", "", markdown(rows), ""]


def sensitivity_section(sens: pd.DataFrame) -> list[str]:
    rows = pd.DataFrame(
        {
            "model": sens["model"],
            "eligible": sens["eligible"].astype(bool),
            "BIC choice": sens["selected"].astype(bool),
            "analysis": sens["analysis"].astype(bool),
            "family": sens["family"],
            "ticker": sens["ticker"].fillna(""),
            "statistic": sens["quantity"],
            "estimate (se_rob)": _pairs(sens["estimate"], sens["se_rob"]),
        }
    )
    return ["## Sensitivity to K (SPEC 8.8; no decisions)", "", markdown(rows), ""]


def forecast_section(tests: pd.DataFrame) -> list[str]:
    rows = pd.DataFrame(
        {
            "family": tests["family"],
            "A": tests["forecaster_a"],
            "B": tests["forecaster_b"],
            "n": tests["n"],
            "mean difference": [f"{v:.3f}" for v in tests["mean_diff"]],
            "p EWC": [format_p(v) for v in tests["p_ewc"]],
            "p SB": [format_p(v) for v in tests["p_sb"]],
            "p decision": [format_p(v) for v in tests["p_decision"]],
            "Holm p": [format_p(v) for v in tests["p_adjusted"]],
            "top-5 share": [f"{v:.2f}" for v in tests["influence_share"]],
            "p without episodes": [format_p(v) for v in tests["p_decision_ex_episodes"]],
        }
    )
    return ["## RQ3: forecast comparisons (SPEC 8.5, 8.11)", "", markdown(rows), ""]


def calibration_section(calib: pd.DataFrame) -> list[str]:
    rows = pd.DataFrame(
        {
            "forecaster": calib["forecaster"],
            "ticker": calib["ticker"],
            "n": calib["n"],
            "coverage": [f"{v:.3f}" for v in calib["coverage"]],
            "p Kupiec": [format_p(v) for v in calib["p_kupiec"]],
            "p Ljung-Box": [format_p(v) for v in calib["p_ljung_box_sq"]],
        }
    )
    return ["## Calibration (SPEC 8.6; no decisions)", "", markdown(rows), ""]


MIN_EVENT_DAYS = 250  # an event needs this many days on each side (SPEC 8.9)
PRIMARY_TICKERS = ("XLU", "XLP", "XLV")  # the RQ1 primary family (SPEC 8.11)
ROBUSTNESS = (
    "ablation_beta_only", "ablation_diag", "ablation_gaussian", "robust_shrinkage",
    "robust_start_2019", "robust_three_factors", "robust_pre_2023",
)  # the shipped robustness and ablation experiments (SPEC 9.7)  # fmt: skip


def _shift_cell(value: float, before: int, after: int) -> str:
    if math.isfinite(value):
        return f"{value:.3f}"
    outside = min(before, after) < MIN_EVENT_DAYS
    return "outside the sample" if outside else "not identified"


def breaks_section(breaks: pd.DataFrame) -> list[str]:
    """Composition breaks with the placebo context of amendment A2: descriptive, no decision.
    Each event's p-value is read against its sector's placebo rejection share; the percentile
    is never a p-value."""
    n_placebo = breaks.get("n_placebo", pd.Series(0, index=breaks.index))
    share = breaks.get("placebo_reject_share", pd.Series(math.nan, index=breaks.index))
    pct = breaks.get("placebo_percentile", pd.Series(math.nan, index=breaks.index))
    rows = pd.DataFrame(
        {
            "event": breaks["event"],
            "ticker": breaks["ticker"],
            "days before / after": [
                f"{a} / {b}" for a, b in zip(breaks["n_before"], breaks["n_after"], strict=True)
            ],
            "shift in market loading": [
                _shift_cell(v, a, b)
                for v, a, b in zip(
                    breaks["shift_market_loading"],
                    breaks["n_before"],
                    breaks["n_after"],
                    strict=True,
                )
            ],
            "Wald F": [f"{v:.2f}" if math.isfinite(v) else "-" for v in breaks["wald_f"]],
            "p": [format_p(v) for v in breaks["p_value"]],
            "BH p": [format_p(v) for v in breaks["p_bh"]],
            "placebo days rejecting at 5%": [
                f"{s:.0%} of {int(n)}" if n > 0 and math.isfinite(s) else "-"
                for s, n in zip(share, n_placebo, strict=True)
            ],
            "event percentile among placebo days": [
                f"{v:.3f}" if math.isfinite(v) else "-" for v in pct
            ],
        }
    )
    note = (
        "Descriptive (amendment A2). Read each event's p-value against the share of ordinary "
        "(placebo) days on which the same test rejects at 5% for that sector; the percentile "
        "places the event's statistic among those days and is never a p-value."
    )
    return ["## Composition breaks (SPEC 8.9, A2; no decisions)", "", note, "", markdown(rows), ""]


def robustness_section(root: Path, cfg: Config) -> list[str]:
    """Side by side for every experiment with results under root (default first, then SPEC
    9.7's order): BIC's choice, the analysis model, the share of its bootstrap replicates
    excluded (SPEC 7.4), the RQ1 primary contrasts with their classes and the RQ3 primary
    differences (SPEC 8.11: reported, no decisions). PLAN R2."""
    rows = []
    for name in ("default", *ROBUSTNESS):
        path = root / name / "selection.csv"
        if not path.exists():
            continue
        table = artifacts.read_csv(path)
        full = table[table["sample"] == "full"]
        star = full.loc[full["selected"].astype(bool), "model"]
        model, exploratory = analysis_or_fallback(table, "full", cfg)
        boot_path = root / name / str(model) / "bootstrap.json"
        share = artifacts.read_json(boot_path)["excluded_share"] if boot_path.exists() else None
        row = {
            "experiment": name,
            "BIC choice": str(star.iloc[0]) if len(star) else "-",
            "analysis model": (model or "-") + (" (exploratory)" if exploratory else ""),
            "bootstrap replicates excluded": "-" if share is None else f"{share:.0%}",
        }
        rq1_path = root / name / str(model) / "rq1.csv"
        rq1 = artifacts.read_csv(rq1_path) if model and rq1_path.exists() else None
        for ticker in PRIMARY_TICKERS:
            cell = "-"
            if rq1 is not None:
                hit = rq1[
                    (rq1["family"] == "primary") & (rq1["quantity"] == "delta_capm")
                    & (rq1["ticker"] == ticker)
                ]  # fmt: skip
                if len(hit):
                    r = hit.iloc[0]
                    cell = f"{format_estimate(r['estimate'], r['se_rob'])}, {r['classification']}"
            row[f"Delta_CAPM {ticker}"] = cell
        tests_path = root / name / "oos" / "tests.csv"
        tests = artifacts.read_csv(tests_path) if tests_path.exists() else None
        for other in ("ols126_t", "static_rolling"):
            cell = "-"
            if tests is not None:
                hit = tests[(tests["family"] == "primary") & (tests["forecaster_b"] == other)]
                if len(hit):
                    r = hit.iloc[0]
                    cell = f"{r['mean_diff']:.2f} (p {format_p(r['p_adjusted'])})"
            row[f"RQ3 hmm_rolling vs {other}"] = cell
        rows.append(row)
    if not rows:
        return []
    title = "## Robustness and ablations (SPEC 8.11, 9.7; side by side, no decisions)"
    return [title, "", markdown(pd.DataFrame(rows)), ""]


def make_tables(cfg: Config) -> Path:
    """Write results/<experiment>/tables.md: selection with BIC weights, every pre-registered row
    of SPEC 8.11, forecast tests, calibration, robustness; numbers formatted by SPEC 8.12.
    PLAN R1.

    Built from artifacts only; a section whose artifact is missing is left out."""
    out = cfg.results_dir
    table = artifacts.read_csv(out / "selection.csv")
    lines = [f"# Tables for experiment {cfg.name}", ""]
    lines += selection_section(table)
    if (out / "oos" / "candidates.csv").exists():
        lines += candidates_section(artifacts.read_csv(out / "oos" / "candidates.csv"))
    model = report_model(cfg, table)
    if model and (out / model / "rq1.csv").exists():
        lines += rq1_section(model, artifacts.read_csv(out / model / "rq1.csv"))
    if (out / "k_sensitivity.csv").exists():
        lines += sensitivity_section(artifacts.read_csv(out / "k_sensitivity.csv"))
    if (out / "oos" / "tests.csv").exists():
        lines += forecast_section(artifacts.read_csv(out / "oos" / "tests.csv"))
    if (out / "oos" / "calibration.csv").exists():
        lines += calibration_section(artifacts.read_csv(out / "oos" / "calibration.csv"))
    if (out / "composition_breaks.csv").exists():
        lines += breaks_section(artifacts.read_csv(out / "composition_breaks.csv"))
    if model and (out / model / "diagnostics.json").exists():
        coherence = artifacts.read_json(out / model / "diagnostics.json").get("coherence")
        if coherence:
            frame = pd.DataFrame(coherence)
            rows = pd.DataFrame(
                {
                    "ticker": frame["ticker"],
                    "implied static CAPM beta": [f"{v:.3f}" for v in frame["static_capm_beta"]],
                    "K = 1 CAPM beta": [f"{v:.3f}" for v in frame["k1_capm_beta"]],
                    "difference": [f"{v:.3f}" for v in frame["difference"]],
                }
            )
            lines += ["## Coherence check (SPEC 8.10)", "", markdown(rows), ""]
    path = out / "tables.md"
    artifacts.write_text(path, "\n".join(lines) + "\n")
    if cfg.name == "default":  # one robustness table for the README, outside every checksum
        section = robustness_section(out.parent, cfg)
        if section:
            artifacts.write_text(out.parent / "robustness.md", "\n".join(section) + "\n")
    return path
