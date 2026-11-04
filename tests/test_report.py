"""Report: reporting precision (SPEC 8.12), tables and figures from artifacts (PLAN R1)."""

from __future__ import annotations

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
