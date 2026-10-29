"""The artifact contracts of SPEC 9.5 are well formed and the validators work."""

from __future__ import annotations

import pandas as pd

from regime_beta.evaluation.selection import SELECTION_COLUMNS
from regime_beta.experiment.artifacts import SCHEMA_VERSION
from regime_beta.experiment.schemas import (
    CSV_COLUMNS,
    JSON_KEYS,
    KIND_CHECKS,
    validate_frame,
    validate_keys,
)


def test_contracts_use_known_kinds() -> None:
    for columns in CSV_COLUMNS.values():
        assert set(columns.values()) <= set(KIND_CHECKS)
    assert all("schema_version" in keys for keys in JSON_KEYS.values())


def test_contracts_match_the_code() -> None:
    assert SCHEMA_VERSION == 7
    assert tuple(CSV_COLUMNS["selection.csv"]) == SELECTION_COLUMNS
    rq1 = set(CSV_COLUMNS["{model}/rq1.csv"])
    assert {"p_boot", "p_rob", "p_dec", "p_equiv_boot", "p_equiv_rob", "p_equiv"} <= rq1
    assert {"null", "alternative", "exclusion_bound", "classification"} <= rq1
    assert "scale_flag" in CSV_COLUMNS["{model}/estimates.csv"]
    assert "events_in_regression" in CSV_COLUMNS["composition_breaks.csv"]
    k_sens = CSV_COLUMNS["k_sensitivity.csv"]
    assert {"K", "eligible", "selected", "analysis", "estimate", "se_rob"} <= set(k_sens)
    assert {"selected", "analysis", "analysis_status"} <= set(SELECTION_COLUMNS)
    assert not {"p_dec", "rejected"} & set(k_sens)  # reported without a decision (SPEC 8.8)


def test_validate_frame() -> None:
    columns = {"model": "str", "K": "int", "bic": "float", "certified": "bool"}
    good = pd.DataFrame(
        {"model": ["k1_shared"], "K": [1], "bic": [1.0], "certified": [True], "x": [0]}
    )
    assert validate_frame(good, columns) == []
    bad = good.drop(columns=["bic"]).assign(K=[1.5])
    problems = validate_frame(bad, columns)
    assert any("bic" in p for p in problems) and any("'K'" in p for p in problems)


def test_validate_keys() -> None:
    assert validate_keys({"a": 1, "b": 2}, ("a",)) == []
    assert validate_keys({"a": 1}, ("a", "b")) == ["missing key 'b'"]
