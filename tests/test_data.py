"""Data layer: French parser (T10), downloads and caches, panel (T11), quality gates (T25)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from regime_beta.data.french import FRENCH_COLUMNS, crsp_vintage, parse_french_csv

FIXTURES = Path(__file__).parent / "fixtures"
FRENCH_SAMPLE = FIXTURES / "ff5_daily_sample.csv"


def french_text() -> str:
    return FRENCH_SAMPLE.read_text(encoding="utf-8")


# --- T10: French parser -------------------------------------------------------------------


def test_french_parser_reads_the_fixture() -> None:
    df = parse_french_csv(french_text())
    assert list(df.columns) == list(FRENCH_COLUMNS)
    assert isinstance(df.index, pd.DatetimeIndex)
    assert df.index.name == "date"
    assert df.index.tz is None
    assert list(df.index.strftime("%Y-%m-%d")) == [
        "1963-07-01", "1963-07-02", "1963-07-03", "2026-09-30",
    ]  # fmt: skip
    assert all(dtype == np.float64 for dtype in df.dtypes)
    # percent units are kept, not divided by 100
    assert df.loc["1963-07-01", "Mkt-RF"] == 1.11
    assert df.loc["2026-09-30", "CMA"] == -0.89
    assert df.loc["1963-07-03", "RF"] == 0.03


def test_french_parser_ignores_header_text_and_footer() -> None:
    df = parse_french_csv(french_text())
    assert len(df) == 4
    assert np.isfinite(df.to_numpy()).all()


def test_french_parser_reads_crlf_like_lf() -> None:
    lf = parse_french_csv(french_text())
    crlf = parse_french_csv(french_text().replace("\n", "\r\n"))
    pd.testing.assert_frame_equal(lf, crlf)


@pytest.mark.parametrize("code", ["-99.99", "-999", "-999.0"])
def test_french_parser_rejects_missing_value_codes(code: str) -> None:
    text = french_text().replace("   -0.56,", f"   {code},")
    with pytest.raises(ValueError, match="missing-value code"):
        parse_french_csv(text)


@pytest.mark.parametrize("bad", ["n/a", "", "1.2.3"])
def test_french_parser_rejects_non_numeric_fields(bad: str) -> None:
    text = french_text().replace("    0.75,", f"    {bad},")
    with pytest.raises(ValueError, match="non-numeric"):
        parse_french_csv(text)


def test_french_parser_needs_the_header_row() -> None:
    text = french_text().replace(",Mkt-RF,SMB,HML,RMW,CMA,RF", "")
    with pytest.raises(ValueError, match="header"):
        parse_french_csv(text)


def test_french_parser_rejects_a_short_data_line() -> None:
    text = french_text().replace("19630702,   -0.12,", "19630702,")
    with pytest.raises(ValueError, match="fields"):
        parse_french_csv(text)


def test_crsp_vintage_sentence() -> None:
    assert crsp_vintage(french_text()) == "This file was created by using the 202609 CRSP database."
    other = "This file was created using the 202501 CRSP database.\n,Mkt-RF\n"
    assert crsp_vintage(other) == "This file was created using the 202501 CRSP database."
    assert crsp_vintage(",Mkt-RF,SMB,HML,RMW,CMA,RF\n19630701,1,1,1,1,1,1\n") is None
