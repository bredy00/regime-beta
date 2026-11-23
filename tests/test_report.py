"""Report: reporting precision (SPEC 8.12), tables and figures from artifacts (PLAN R1)."""

from __future__ import annotations

from pathlib import Path

import pytest

from regime_beta.core.stats import round_to_se


@pytest.mark.parametrize(
    ("estimate", "se", "expected"),
    [
        (0.8731, 0.01234, ("0.873", "0.012")),  # the example of SPEC 8.12
        (0.8731, 0.0996, ("0.87", "0.10")),  # the SE rounds up to a new magnitude
        (123.456, 12.34, ("123", "12")),
        (1234.5, 123.4, ("1230", "120")),
        (-0.0456, 0.00321, ("-0.0456", "0.0032")),
        (0.5, 0.25, ("0.50", "0.25")),
    ],
)
def test_round_to_se(estimate: float, se: float, expected: tuple[str, str]) -> None:
    assert round_to_se(estimate, se) == expected


def test_round_to_se_without_a_usable_se() -> None:
    assert round_to_se(0.123456, float("nan")) == ("0.1235", "nan")
    assert round_to_se(0.123456, 0.0) == ("0.1235", "0")


# --- R2: robustness table; composition breaks with the placebo context of amendment A2 --------


def test_breaks_section_labels_and_placebo_context() -> None:
    import math

    import pandas as pd

    from regime_beta.report.tables import breaks_section

    nan = math.nan
    frame = pd.DataFrame({
        "event": ["e1", "e1", "e2"], "ticker": ["a", "b", "c"],
        "n_before": [800, 800, 100], "n_after": [600, 600, 1300],
        "shift_market_loading": [0.1234, nan, nan], "wald_f": [5.678, nan, nan],
        "p_value": [0.0004, nan, nan], "p_bh": [0.0008, nan, nan],
        "identified": [True, False, False], "n_placebo": [984, 984, 0],
        "placebo_reject_share": [0.6697, 0.6697, nan], "placebo_percentile": [0.9959, nan, nan],
    })  # fmt: skip
    text = "\n".join(breaks_section(frame))
    assert "| e1 | a | 800 / 600 | 0.123 | 5.68 | < 0.001 | < 0.001 | 67% of 984 | 0.996 |" in text
    assert "| e1 | b | 800 / 600 | not identified | - | - | - | 67% of 984 | - |" in text
    assert "| e2 | c | 100 / 1300 | outside the sample | - | - | - | - | - |" in text
    assert "never a p-value" in text


def test_robustness_section_reads_every_experiment(tmp_path, monkeypatch) -> None:  # noqa: ANN001
    import pandas as pd

    from regime_beta.config import load_config
    from regime_beta.report import tables

    def selection(model: str) -> pd.DataFrame:
        return pd.DataFrame({"sample": ["full", "full"], "model": ["k2_shared", model],
                             "selected": [False, True], "analysis": [False, True]})  # fmt: skip

    def rq1(xlp: float) -> pd.DataFrame:
        return pd.DataFrame({
            "family": ["primary"] * 3 + ["level"], "quantity": ["delta_capm"] * 3 + ["beta_capm"],
            "ticker": ["XLU", "XLP", "XLV", "XLU"], "estimate": [0.179144, xlp, 0.195389, 0.5],
            "se_rob": [0.12014, 0.076896, 0.068658, 0.1],
            "classification": ["inconclusive"] + ["meaningful difference"] * 2 + [""],
        })  # fmt: skip

    tests = pd.DataFrame({"family": ["primary", "primary", "secondary"],
                          "forecaster_a": ["hmm_rolling"] * 3,
                          "forecaster_b": ["ols126_t", "static_rolling", "hmm_frozen"],
                          "mean_diff": [-0.72321, 0.775679, 0.1],
                          "p_adjusted": [0.000351, 0.0002, 0.5]})  # fmt: skip
    frames = {
        "default/selection.csv": selection("k3_shared"), "default/k3_shared/rq1.csv": rq1(0.276825),
        "default/oos/tests.csv": tests,
        "robust_pre_2023/selection.csv": selection("k3_independent"),
        "robust_pre_2023/k3_independent/rq1.csv": rq1(0.31),
    }  # fmt: skip
    for rel in frames:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("")
    (tmp_path / "default" / "k3_shared" / "bootstrap.json").write_text(
        '{"excluded_share": 0.20760380190095049, "n_excluded": 415}', encoding="ascii"
    )
    monkeypatch.setattr(
        tables.artifacts, "read_csv",
        lambda path: frames[Path(path).relative_to(tmp_path).as_posix()],
    )  # fmt: skip
    text = "\n".join(tables.robustness_section(tmp_path, load_config("configs/default.toml")))
    assert "| bootstrap replicates excluded |" in text
    assert (
        "| default | k3_shared | k3_shared | 21% | 0.18 (0.12), inconclusive | "
        "0.277 (0.077), meaningful difference | 0.195 (0.069), meaningful difference | "
        "-0.72 (p < 0.001) | 0.78 (p < 0.001) |"
    ) in text
    assert (  # no bootstrap artifact there
        "| robust_pre_2023 | k3_independent | k3_independent | - | 0.18 (0.12), inconclusive | "
    ) in text
    assert "| robust_pre_2023 |" in text and text.count("| - | - |") == 1  # no RQ3 artifacts there
    assert "ablation_diag" not in text  # experiments without results are left out


# --- R3: what SPEC 8.11 asks for RQ2 next to BIC ----------------------------------------------


def test_strength_lines_state_the_choice_and_an_ineligible_minimum() -> None:
    import pandas as pd

    from regime_beta.report.tables import strength_lines

    table = pd.DataFrame({
        "sample": ["full"] * 3 + ["train"] * 2,
        "model": ["k2_shared", "k3_shared", "k4_shared", "k1_shared", "k2_shared"],
        "bic": [59665.9, 59316.2, 59200.0, 46174.0, 45686.0],
        "certified": [True] * 5, "eligible": [True, True, False, True, True],
        "selected": [False, True, False, False, True],
    })  # fmt: skip
    assert strength_lines(table) == [
        "- full: `k3_shared` over `k2_shared` by 349.7 BIC points: very strong (Kass and Raftery "
        "1995). The BIC minimum over all certified fits, `k4_shared`, is not eligible.",
        "- train: `k2_shared` over `k1_shared` by 488.0 BIC points: very strong (Kass and "
        "Raftery 1995).",
    ]


def test_candidates_section_lists_every_candidate() -> None:
    import pandas as pd

    from regime_beta.report.tables import candidates_section

    cands = pd.DataFrame({"model": ["k1_shared", "k3_shared"], "K": [1, 3],
                          "scale_link": ["shared", "shared"], "n": [416, 416],
                          "mean_cs": [-14.12345, -13.98765],
                          "mean_js": [-20.5, -20.25]})  # fmt: skip
    text = "\n".join(candidates_section(cands))
    assert "| k3_shared | 416 | -13.988 | -20.250 |" in text
    assert "train fits, frozen" in text
