"""Unit tests for the locale-safe Nsight Compute CSV parser."""

from __future__ import annotations

from pathlib import Path

import pytest

from cudametry.profiler.csv_parser import (
    CsvParseError,
    extract_metric_parts,
    parse_localized_number,
    parse_ncu_csv,
)

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


@pytest.mark.parametrize(
    ("cell", "expected_val", "expected_fmt", "expected_unit"),
    [
        ("0", 0.0, "plain", None),
        ("2560.5", 2560.5, "plain", None),
        ("-42.75", -42.75, "plain", None),
        ("1.25e+06", 1.25e6, "scientific", None),
        ("-3.5E-4", -3.5e-4, "scientific", None),
        ("16,777,216", 16777216.0, "western_grouped", None),
        ("-12,345.25", -12345.25, "western_grouped", None),
        ("1,86,944", 186944.0, "indian_grouped", None),
        ("6,80,00,00,000", 6800000000.0, "indian_grouped", None),
        ("1,14,08,20,312.50", 1140820312.5, "indian_grouped", None),
        ("3.5 us", 3.5, "unit_bearing_plain", "us"),
        ("16.40%", 16.4, "unit_bearing_plain", "%"),
        ("1,86,944 B", 186944.0, "unit_bearing_indian_grouped", "B"),
        ("16,777,216 byte", 16777216.0, "unit_bearing_western_grouped", "byte"),
    ],
)
def test_parse_localized_number_valid(
    cell: str, expected_val: float, expected_fmt: str, expected_unit: str | None
) -> None:
    res = parse_localized_number(cell)
    assert res.availability == "available"
    assert res.value == pytest.approx(expected_val)
    assert res.detected_format == expected_fmt
    assert res.embedded_unit == expected_unit


@pytest.mark.parametrize("cell", ["", "   ", "N/A", "n/a", "Not Available", "-", "--", "NaN", "inf"])
def test_parse_localized_number_unavailable(cell: str) -> None:
    res = parse_localized_number(cell)
    assert res.availability == "unavailable"
    assert res.value is None


@pytest.mark.parametrize("cell", ["12,3,45", "1,,000", "abc", "CachePreferNone", "12,34,5"])
def test_parse_localized_number_rejects_malformed(cell: str) -> None:
    res = parse_localized_number(cell)
    assert res.availability == "unparseable"
    assert res.value is None
    assert res.raw_value == cell


def test_extract_metric_parts() -> None:
    assert extract_metric_parts("dram__bytes_read.sum") == ("dram__bytes_read", "sum")
    assert extract_metric_parts("sm__cycles_elapsed.avg.per_second") == (
        "sm__cycles_elapsed",
        "avg.per_second",
    )
    assert extract_metric_parts("launch__registers_per_thread") == (
        "launch__registers_per_thread",
        None,
    )


def test_parse_details_en_in_fixture() -> None:
    raw = (FIXTURES / "ncu_details_en_in.csv").read_text(encoding="utf-8")
    parsed = parse_ncu_csv(raw)
    assert parsed.page_format == "details"
    assert len(parsed.launches) == 1
    # Commas inside quoted non-numeric columns MUST be preserved intact.
    assert parsed.launches[0]["block_size"] == "(256, 1, 1)"
    assert parsed.launches[0]["grid_size"] == "(4, 1, 1)"
    assert len(parsed.rule_rows) == 1
    assert parsed.rule_rows[0]["rule_name"] == "SOLBottleneck"

    by_id = {m.metric_id: m for m in parsed.metrics}
    assert by_id["dram__cycles_elapsed.avg.per_second"].value == pytest.approx(6.8e9)
    assert by_id["dram__cycles_elapsed.avg.per_second"].detected_format == "indian_grouped"
    assert by_id["sm__cycles_elapsed.avg.per_second"].value == pytest.approx(1140820312.5)
    assert by_id["sm__cycles_elapsed.avg"].value == pytest.approx(2922.0)
    assert by_id["dram__bytes_read.sum"].value == pytest.approx(186944.0)
    assert by_id["custom__unavailable_metric"].availability == "unavailable"
    assert by_id["custom__unavailable_metric"].value is None
    assert len(parsed.profiler_messages) == 2


def test_parse_raw_mixed_fixture() -> None:
    raw = (FIXTURES / "ncu_raw_mixed.csv").read_text(encoding="utf-8")
    parsed = parse_ncu_csv(raw)
    assert parsed.page_format == "raw"
    assert len(parsed.launches) == 1
    assert parsed.launches[0]["block_size"] == "(256, 1, 1)"
    assert parsed.launches[0]["grid_size"] == "(16384, 1, 1)"
    assert parsed.units_row["dram__bytes_read.sum"] == "byte"

    by_id = {m.metric_id: m for m in parsed.metrics}
    assert by_id["dram__bytes_read.sum"].value == pytest.approx(16777216.0)
    assert by_id["dram__bytes_read.sum"].detected_format == "western_grouped"
    assert by_id["dram__bytes_write.sum"].value == pytest.approx(18694400.0)
    assert by_id["dram__bytes_write.sum"].detected_format == "indian_grouped"
    assert by_id["sm__cycles_elapsed.avg.per_second"].value == pytest.approx(1140820312.5)
    assert by_id["signed_delta.avg"].value == pytest.approx(-12345.25)
    assert by_id["sci_val.sum"].value == pytest.approx(1.25e6)
    assert by_id["unit_bearing.val"].value == pytest.approx(3.5)
    assert by_id["unit_bearing.val"].unit == "us"
    assert by_id["unavail_metric.sum"].availability == "unavailable"
    assert by_id["unavail_metric.sum"].value is None
    assert by_id["bad_group.sum"].availability == "unparseable"
    assert by_id["bad_group.sum"].value is None


def test_parse_malformed_fixtures() -> None:
    bad_cols = (FIXTURES / "ncu_malformed.csv").read_text(encoding="utf-8")
    with pytest.raises(CsvParseError, match="expected 4 columns"):
        parse_ncu_csv(bad_cols)

    with pytest.raises(CsvParseError, match="Could not locate"):
        parse_ncu_csv("no csv header here\njust text\n")

    with pytest.raises(CsvParseError, match="Malformed CSV syntax"):
        parse_ncu_csv('"ID","Kernel Name"\n"0","unterminated\n')

    with pytest.raises(CsvParseError, match="header only"):
        parse_ncu_csv('"ID","Kernel Name"\n')
