"""Unit tests for Nsight Compute adapter discovery, semantics, and schema output."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import jsonschema
import pytest

from cudametry.profiler.ncu_adapter import (
    NcuAdapterError,
    NcuInfo,
    NcuProfileRequest,
    _extract_pass_count,
    build_ncu_command,
    discover_ncu,
    run_ncu_profile,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_PATH = REPO_ROOT / "schemas" / "ncu_profile_v0.1.0.schema.json"
FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def _fake_ncu_info(tmp_path: Path) -> NcuInfo:
    exe = tmp_path / "ncu.bat"
    exe.write_text("@echo off\n", encoding="utf-8")
    return NcuInfo(
        executable_path=exe,
        version_line="2025.3.1.0 (build 36398880)",
        raw_version_output="Version 2025.3.1.0 (build 36398880) (public-release)",
    )


def _fake_target(tmp_path: Path) -> Path:
    tgt = tmp_path / "cudametry-runner.exe"
    tgt.write_bytes(b"stub")
    return tgt


def test_discover_ncu_missing_explicit_path_fails(tmp_path: Path) -> None:
    missing = tmp_path / "nonexistent_ncu.bat"
    with pytest.raises(NcuAdapterError, match="not found at explicit path"):
        discover_ncu(missing)


def test_build_command_enforces_experimental_mode_semantics(tmp_path: Path) -> None:
    info = _fake_ncu_info(tmp_path)
    target = _fake_target(tmp_path)

    req_flushed = NcuProfileRequest(
        target_exe=target,
        target_args=("--warmup-batches", "10"),
        kernel_name="cudametry_streaming_copy_add_f32",
        report_path=tmp_path / "out.ncu-rep",
        raw_csv_path=tmp_path / "out.csv",
        experimental_mode="flushed_kernel_replay",
        launch_skip=10,
        launch_count=1,
    )
    cmd = build_ncu_command(info, req_flushed)
    assert cmd[cmd.index("--replay-mode") + 1] == "kernel"
    assert cmd[cmd.index("--cache-control") + 1] == "all"
    assert cmd[cmd.index("--clock-control") + 1] == "base"
    assert cmd[cmd.index("--launch-skip") + 1] == "10"
    assert cmd[cmd.index("--launch-count") + 1] == "1"

    req_warmed = NcuProfileRequest(
        target_exe=target,
        target_args=("--warmup-batches", "10"),
        kernel_name="cudametry_streaming_copy_add_f32",
        report_path=tmp_path / "warm.ncu-rep",
        raw_csv_path=tmp_path / "warm.csv",
        experimental_mode="application_warmed",
        launch_skip=10,
        launch_count=1,
    )
    cmd_warm = build_ncu_command(info, req_warmed)
    assert cmd_warm[cmd_warm.index("--replay-mode") + 1] == "application"
    assert cmd_warm[cmd_warm.index("--cache-control") + 1] == "none"
    assert cmd_warm[cmd_warm.index("--clock-control") + 1] == "base"


def test_non_base_clock_rejected_by_default(tmp_path: Path) -> None:
    info = _fake_ncu_info(tmp_path)
    target = _fake_target(tmp_path)
    req = NcuProfileRequest(
        target_exe=target,
        target_args=(),
        kernel_name="k",
        report_path=tmp_path / "r.ncu-rep",
        raw_csv_path=tmp_path / "r.csv",
        experimental_mode="flushed_kernel_replay",
        clock_control="none",
    )
    with pytest.raises(NcuAdapterError, match="clock_control='base'"):
        build_ncu_command(info, req)


def test_extract_pass_count() -> None:
    txt = '==PROF== Profiling "k" - 0: 0%....50%....100% - 3 passes\n'
    count, evidence = _extract_pass_count(txt)
    assert count == 3
    assert len(evidence) == 1

    txt_app = (
        '==PROF== Profiling "k": Application replay pass 1\n'
        '==PROF== Profiling "k": Application replay pass 2\n'
        '==PROF== Profiling "k": Application replay pass 3\n'
    )
    count2, evidence2 = _extract_pass_count(txt_app)
    assert count2 == 3
    assert len(evidence2) == 3

    count3, evidence3 = _extract_pass_count("no pass line")
    assert count3 is None
    assert evidence3 == []


def test_export_report_to_csv_omits_print_metric_name_on_raw(tmp_path: Path) -> None:
    from cudametry.profiler.ncu_adapter import export_report_to_csv

    info = _fake_ncu_info(tmp_path)
    report = tmp_path / "r.ncu-rep"
    report.write_bytes(b"rep")
    seen_cmds: list[list[str]] = []

    def fake_run(cmd: list[str], **_kwargs: object) -> MagicMock:
        seen_cmds.append(cmd)
        m = MagicMock()
        m.returncode = 0
        m.stdout = ""
        m.stderr = ""
        return m

    with patch("cudametry.profiler.ncu_adapter.subprocess.run", side_effect=fake_run):
        export_report_to_csv(info, report, "raw")
        export_report_to_csv(info, report, "details")

    assert "--print-metric-name" not in seen_cmds[0]
    assert "--print-metric-name" in seen_cmds[1]


def test_run_ncu_profile_tracks_missing_and_unavailable_metrics_and_schema(tmp_path: Path) -> None:
    info = _fake_ncu_info(tmp_path)
    target = _fake_target(tmp_path)
    report = tmp_path / "cap.ncu-rep"
    raw_csv = tmp_path / "cap.csv"
    fixture_csv = (FIXTURES / "ncu_raw_mixed.csv").read_text(encoding="utf-8")

    req = NcuProfileRequest(
        target_exe=target,
        target_args=(),
        kernel_name="cudametry_streaming_copy_add_f32",
        report_path=report,
        raw_csv_path=raw_csv,
        experimental_mode="flushed_kernel_replay",
        metrics=("dram__bytes_read.sum", "unavail_metric.sum", "missing_on_device.sum"),
    )

    def fake_run(cmd: list[str], **_kwargs: object) -> MagicMock:
        m = MagicMock()
        m.returncode = 0
        if "--export" in cmd:
            report.write_bytes(b"fake-ncu-rep")
            m.stdout = '==PROF== Profiling "cudametry_streaming_copy_add_f32" - 0: 0%...100% - 2 passes\n'
            m.stderr = ""
        else:
            m.stdout = fixture_csv
            m.stderr = ""
        return m

    with patch("cudametry.profiler.ncu_adapter.subprocess.run", side_effect=fake_run):
        res = run_ncu_profile(info, req)

    assert res.return_code == 0
    assert res.reported_pass_count == 2
    assert res.missing_requested_metrics == ["missing_on_device.sum"]
    assert "unavail_metric.sum" in res.unavailable_metrics
    assert "bad_group.sum" in res.unavailable_metrics
    assert raw_csv.is_file()
    assert report.is_file()

    payload = res.to_dict()
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    jsonschema.validate(instance=payload, schema=schema)
