"""Locale-safe parser for NVIDIA Nsight Compute (ncu) CSV output.

Always parses CSV syntax using Python's stdlib ``csv`` module first so quoted
commas are preserved and never stripped globally from raw profiler output.
"""

from __future__ import annotations

import csv
import io
import math
import re
from dataclasses import dataclass, field
from typing import Literal

Availability = Literal["available", "unavailable", "unparseable"]

# Exact numeric grammar variants (explicitly rejecting malformed grouping like "12,3,45").
_PLAIN_NUM_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
_WESTERN_NUM_RE = re.compile(r"^[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?$")
_INDIAN_NUM_RE = re.compile(r"^[+-]?\d{1,2}(?:,\d{2})+,\d{3}(?:\.\d+)?$")
_UNIT_BEARING_RE = re.compile(
    r"^\s*([+-]?(?:\d[\d,]*(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*([A-Za-z%µ/]+(?:[0-9^/\-]*))\s*$"
)

_UNAVAILABLE_TOKENS = frozenset(
    {
        "",
        "n/a",
        "na",
        "not available",
        "not supported",
        "unavailable",
        "none",
        "<none>",
        "-",
        "--",
        "inf",
        "-inf",
        "nan",
    }
)

_DETAILS_REQUIRED_COLS = ("Metric Name", "Metric Unit", "Metric Value")
_RAW_ID_COL = "ID"
_RAW_METADATA_COLS = frozenset(
    {
        "ID",
        "Process ID",
        "Process Name",
        "Host Name",
        "Kernel Name",
        "Context",
        "Stream",
        "Block Size",
        "Grid Size",
        "Device",
        "CC",
    }
)


class CsvParseError(ValueError):
    """Raised when Nsight Compute CSV structure is malformed."""


@dataclass(frozen=True)
class NumericParseResult:
    raw_value: str
    value: float | None
    availability: Availability
    detected_format: str
    embedded_unit: str | None = None
    reason: str | None = None


@dataclass(frozen=True)
class NormalizedMetric:
    metric_id: str
    base_name: str
    rollup: str | None
    unit: str | None
    raw_value: str
    value: float | None
    availability: Availability
    detected_format: str
    kernel_name: str | None = None
    launch_id: str | None = None
    block_size: str | None = None
    grid_size: str | None = None
    context: str | None = None
    stream: str | None = None
    device: str | None = None
    cc: str | None = None
    section_name: str | None = None
    parse_reason: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "metric_id": self.metric_id,
            "base_name": self.base_name,
            "rollup": self.rollup,
            "unit": self.unit,
            "raw_value": self.raw_value,
            "value": self.value,
            "availability": self.availability,
            "detected_format": self.detected_format,
            "kernel_name": self.kernel_name,
            "launch_id": self.launch_id,
            "block_size": self.block_size,
            "grid_size": self.grid_size,
            "context": self.context,
            "stream": self.stream,
            "device": self.device,
            "cc": self.cc,
            "section_name": self.section_name,
            "parse_reason": self.parse_reason,
        }


@dataclass
class ParsedNcuCsv:
    page_format: Literal["raw", "details"]
    headers: list[str]
    units_row: dict[str, str] = field(default_factory=dict)
    preamble_lines: list[str] = field(default_factory=list)
    profiler_messages: list[str] = field(default_factory=list)
    launches: list[dict[str, str]] = field(default_factory=list)
    metrics: list[NormalizedMetric] = field(default_factory=list)
    rule_rows: list[dict[str, str]] = field(default_factory=list)


def extract_metric_parts(metric_id: str) -> tuple[str, str | None]:
    """Splits ``base__name.suffix.sub`` into ``(base__name, suffix.sub)``."""
    stripped = metric_id.strip()
    if "." not in stripped:
        return stripped, None
    base, rollup = stripped.split(".", 1)
    return base, rollup or None


def _parse_numeric_core(token: str) -> tuple[float | None, str, str | None]:
    if _PLAIN_NUM_RE.match(token):
        fmt = "scientific" if ("e" in token or "E" in token) else "plain"
        val = float(token)
        if not math.isfinite(val):
            return None, "non_finite", "Non-finite numeric value"
        return val, fmt, None
    if _WESTERN_NUM_RE.match(token):
        val = float(token.replace(",", ""))
        return val, "western_grouped", None
    if _INDIAN_NUM_RE.match(token):
        val = float(token.replace(",", ""))
        return val, "indian_grouped", None
    return None, "invalid", f"Unrecognized numeric format: {token!r}"


def parse_localized_number(raw_cell: str) -> NumericParseResult:
    """Parses a single CSV cell without globally stripping commas."""
    text = raw_cell.strip()
    if text.lower() in _UNAVAILABLE_TOKENS:
        return NumericParseResult(
            raw_value=raw_cell,
            value=None,
            availability="unavailable",
            detected_format="sentinel",
            reason="Explicit unavailable/empty metric cell",
        )

    val, fmt, err = _parse_numeric_core(text)
    if err is None and val is not None:
        return NumericParseResult(
            raw_value=raw_cell,
            value=val,
            availability="available",
            detected_format=fmt,
        )

    unit_match = _UNIT_BEARING_RE.match(text)
    if unit_match:
        num_part, unit_part = unit_match.group(1), unit_match.group(2)
        uval, ufmt, uerr = _parse_numeric_core(num_part)
        if uerr is None and uval is not None:
            return NumericParseResult(
                raw_value=raw_cell,
                value=uval,
                availability="available",
                detected_format=f"unit_bearing_{ufmt}",
                embedded_unit=unit_part,
            )
        return NumericParseResult(
            raw_value=raw_cell,
            value=None,
            availability="unparseable",
            detected_format="invalid_unit_bearing",
            embedded_unit=unit_part,
            reason=uerr,
        )

    return NumericParseResult(
        raw_value=raw_cell,
        value=None,
        availability="unparseable",
        detected_format=fmt,
        reason=err,
    )


def _split_preamble_and_csv(raw_text: str) -> tuple[list[str], list[str], str]:
    """Separates NCU ``==PROF==``/``==WARNING==``/app stdout lines from CSV payload."""
    lines = raw_text.lstrip("\ufeff").splitlines()
    preamble: list[str] = []
    prof_msgs: list[str] = []
    csv_start: int | None = None

    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("==") and "==" in stripped[2:]:
            prof_msgs.append(stripped)
            continue
        # Header line begins with quoted "ID" column on both --page details and --page raw.
        if stripped.startswith('"ID",') or stripped.startswith("ID,"):
            csv_start = idx
            break
        preamble.append(line)

    if csv_start is None:
        raise CsvParseError("Could not locate Nsight Compute CSV header starting with 'ID,'")

    csv_lines: list[str] = []
    for line in lines[csv_start:]:
        stripped = line.strip()
        if stripped.startswith("==") and "==" in stripped[2:]:
            prof_msgs.append(stripped)
            continue
        csv_lines.append(line)

    return preamble, prof_msgs, "\n".join(csv_lines)


def _read_rows(csv_payload: str) -> list[list[str]]:
    reader = csv.reader(io.StringIO(csv_payload, newline=""), strict=True)
    try:
        rows = [row for row in reader if any(cell != "" for cell in row)]
    except csv.Error as exc:
        raise CsvParseError(f"Malformed CSV syntax: {exc}") from exc
    if not rows:
        raise CsvParseError("CSV payload contains no rows")
    return rows


def parse_ncu_csv(raw_text: str) -> ParsedNcuCsv:
    """Parses Nsight Compute ``--csv`` output (``--page raw`` or ``--page details``)."""
    preamble, prof_msgs, csv_payload = _split_preamble_and_csv(raw_text)
    rows = _read_rows(csv_payload)
    headers = [h.strip() for h in rows[0]]
    if len(headers) < 2 or headers[0] != _RAW_ID_COL:
        raise CsvParseError(f"Unexpected NCU CSV header: {headers[:5]}")

    # Branch 1: --page details --csv (vertical Metric Name / Unit / Value table).
    if all(col in headers for col in _DETAILS_REQUIRED_COLS):
        result = ParsedNcuCsv(
            page_format="details",
            headers=headers,
            preamble_lines=preamble,
            profiler_messages=prof_msgs,
        )
        col_idx = {name: i for i, name in enumerate(headers)}
        min_required_cols = max(col_idx[c] for c in _DETAILS_REQUIRED_COLS) + 1
        seen_launches: set[tuple[str, str, str, str]] = set()
        for row_num, row in enumerate(rows[1:], start=2):
            if len(row) > len(headers) or len(row) < min_required_cols:
                raise CsvParseError(
                    f"Malformed details CSV row {row_num}: expected between {min_required_cols} "
                    f"and {len(headers)} columns, got {len(row)}"
                )
            # Nsight Compute omits trailing empty Rule columns on metric rows in --page details.
            if len(row) < len(headers):
                row = row + [""] * (len(headers) - len(row))
            get = lambda name: row[col_idx[name]] if name in col_idx else ""
            launch_key = (get("ID"), get("Kernel Name"), get("Block Size"), get("Grid Size"))
            if launch_key not in seen_launches:
                seen_launches.add(launch_key)
                result.launches.append(
                    {
                        "id": get("ID"),
                        "process_id": get("Process ID"),
                        "process_name": get("Process Name"),
                        "kernel_name": get("Kernel Name"),
                        "context": get("Context"),
                        "stream": get("Stream"),
                        "block_size": get("Block Size"),
                        "grid_size": get("Grid Size"),
                        "device": get("Device"),
                        "cc": get("CC"),
                    }
                )

            metric_name = get("Metric Name").strip()
            if not metric_name:
                rule_name = get("Rule Name").strip()
                if rule_name:
                    result.rule_rows.append(
                        {
                            "rule_name": rule_name,
                            "rule_type": get("Rule Type"),
                            "rule_description": get("Rule Description"),
                        }
                    )
                continue

            parsed_num = parse_localized_number(get("Metric Value"))
            unit_cell = get("Metric Unit").strip() or parsed_num.embedded_unit
            base, rollup = extract_metric_parts(metric_name)
            result.metrics.append(
                NormalizedMetric(
                    metric_id=metric_name,
                    base_name=base,
                    rollup=rollup,
                    unit=unit_cell or None,
                    raw_value=parsed_num.raw_value,
                    value=parsed_num.value,
                    availability=parsed_num.availability,
                    detected_format=parsed_num.detected_format,
                    kernel_name=get("Kernel Name") or None,
                    launch_id=get("ID") or None,
                    block_size=get("Block Size") or None,
                    grid_size=get("Grid Size") or None,
                    context=get("Context") or None,
                    stream=get("Stream") or None,
                    device=get("Device") or None,
                    cc=get("CC") or None,
                    section_name=get("Section Name") or None,
                    parse_reason=parsed_num.reason,
                )
            )
        return result

    # Branch 2: --page raw --csv (wide format: header row, optional units row, launch rows).
    result = ParsedNcuCsv(
        page_format="raw",
        headers=headers,
        preamble_lines=preamble,
        profiler_messages=prof_msgs,
    )
    if len(rows) < 2:
        raise CsvParseError("Raw NCU CSV contains header only with no unit or data rows")

    data_rows = rows[1:]
    # Detect NCU raw units row (first column ID is empty).
    if len(data_rows[0]) != len(headers):
        raise CsvParseError(
            f"Malformed raw CSV row 2: expected {len(headers)} columns, got {len(data_rows[0])}"
        )
    if data_rows[0][0].strip() == "":
        result.units_row = {
            headers[i]: data_rows[0][i].strip() for i in range(len(headers))
        }
        data_rows = data_rows[1:]

    col_idx = {name: i for i, name in enumerate(headers)}
    for row_offset, row in enumerate(data_rows):
        if len(row) != len(headers):
            raise CsvParseError(
                f"Malformed raw CSV data row {row_offset + 1}: expected {len(headers)} columns, "
                f"got {len(row)}"
            )
        get = lambda name: row[col_idx[name]] if name in col_idx else ""
        result.launches.append(
            {
                "id": get("ID"),
                "process_id": get("Process ID"),
                "process_name": get("Process Name"),
                "kernel_name": get("Kernel Name"),
                "context": get("Context"),
                "stream": get("Stream"),
                "block_size": get("Block Size"),
                "grid_size": get("Grid Size"),
                "device": get("Device"),
                "cc": get("CC"),
            }
        )
        for col_name in headers:
            if col_name in _RAW_METADATA_COLS:
                continue
            raw_val = get(col_name)
            parsed_num = parse_localized_number(raw_val)
            unit_cell = result.units_row.get(col_name, "") or (parsed_num.embedded_unit or "")
            base, rollup = extract_metric_parts(col_name)
            result.metrics.append(
                NormalizedMetric(
                    metric_id=col_name,
                    base_name=base,
                    rollup=rollup,
                    unit=unit_cell or None,
                    raw_value=parsed_num.raw_value,
                    value=parsed_num.value,
                    availability=parsed_num.availability,
                    detected_format=parsed_num.detected_format,
                    kernel_name=get("Kernel Name") or None,
                    launch_id=get("ID") or None,
                    block_size=get("Block Size") or None,
                    grid_size=get("Grid Size") or None,
                    context=get("Context") or None,
                    stream=get("Stream") or None,
                    device=get("Device") or None,
                    cc=get("CC") or None,
                    section_name=None,
                    parse_reason=parsed_num.reason,
                )
            )

    return result
