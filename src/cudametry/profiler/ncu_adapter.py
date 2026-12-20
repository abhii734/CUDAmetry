"""Minimal explicit-path adapter for NVIDIA Nsight Compute CLI (ncu)."""

from __future__ import annotations

import os
import re
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from .csv_parser import ParsedNcuCsv, parse_ncu_csv

PROFILER_SCHEMA_VERSION = "0.1.0"
DEFAULT_NCU_PATHS = (
    Path(r"C:\Program Files\NVIDIA Corporation\Nsight Compute 2025.3.1\ncu.bat"),
    Path(r"C:\Program Files\NVIDIA Corporation\Nsight Compute 2025.3.1\target\windows-desktop-win7-x64\ncu.exe"),
)

# Verified against GA107 via `ncu --query-metrics --chips ga107 --query-metrics-mode suffix`
# and `ncu --list-metrics --section LaunchStats` on Nsight Compute 2025.3.1.0.
DEFAULT_GA107_METRICS: tuple[str, ...] = (
    "gpu__time_duration.sum",
    "lts__t_sector_hit_rate.pct",
    "lts__t_sectors_op_read.sum",
    "lts__t_sectors_op_write.sum",
    "lts__t_bytes.sum",
    "dram__bytes.sum",
    "dram__bytes_read.sum",
    "dram__bytes_write.sum",
    "sm__cycles_elapsed.avg",
    "sm__cycles_elapsed.avg.per_second",
    "dram__cycles_elapsed.avg",
    "dram__cycles_elapsed.avg.per_second",
    "launch__registers_per_thread",
    "launch__grid_size",
    "launch__block_size",
)

ExperimentalMode = Literal["flushed_kernel_replay", "application_warmed"]

EXPERIMENTAL_MODES: dict[str, dict[str, str]] = {
    "flushed_kernel_replay": {
        "replay_mode": "kernel",
        "cache_control": "all",
        "interpretation": (
            "Cache-flushed kernel-replay baseline (NOT a full application-level cold-memory "
            "experiment)."
        ),
    },
    "application_warmed": {
        "replay_mode": "application",
        "cache_control": "none",
        "interpretation": (
            "Application-replay mode with cache control disabled; only valid as warm-cache "
            "evidence when the target executable performs explicit preconditioning before the "
            "selected launch."
        ),
    },
}

_VERSION_RE = re.compile(r"Version\s+([0-9]+(?:\.[0-9]+)+(?:\s*\(build\s+\d+\))?)")
_PASSES_RE = re.compile(r"(?:\(|-\s+)(\d+)\s+pass(?:es)?(?:\)|\b)", re.IGNORECASE)
_APP_REPLAY_PASSES_RE = re.compile(r"Application\s+replay\s+pass\s+(\d+)", re.IGNORECASE)
_PASS_INDEX_RE = re.compile(r"Profiling\s+\"[^\"]+\"\s*-\s*(\d+)\s*:\s*pass\s+(\d+)", re.IGNORECASE)


class NcuAdapterError(RuntimeError):
    """Raised when NCU discovery, configuration, or execution fails."""


@dataclass(frozen=True)
class NcuInfo:
    executable_path: Path
    version_line: str
    raw_version_output: str


@dataclass(frozen=True)
class NcuProfileRequest:
    target_exe: Path
    target_args: tuple[str, ...]
    kernel_name: str
    report_path: Path
    raw_csv_path: Path
    experimental_mode: ExperimentalMode
    metrics: tuple[str, ...] = DEFAULT_GA107_METRICS
    sections: tuple[str, ...] = ()
    launch_skip: int = 0
    launch_count: int = 1
    clock_control: Literal["base", "none"] = "base"
    page: Literal["raw", "details"] = "raw"
    allow_non_base_clock: bool = False
    force_overwrite: bool = True
    kernel_name_base: Literal["function", "demangled", "mangled"] = "function"
    timeout_s: float = 300.0
    env_overrides: dict[str, str] = field(default_factory=dict)


@dataclass
class NcuProfileResult:
    schema_version: str
    timestamp_utc: str
    ncu_info: NcuInfo
    request: NcuProfileRequest
    command: list[str]
    return_code: int
    subprocess_wall_time_s: float
    replay_mode: str
    cache_control: str
    clock_control: str
    mode_interpretation: str
    reported_pass_count: int | None
    reported_pass_count_evidence: list[str]
    parsed_csv: ParsedNcuCsv | None
    raw_stdout: str
    raw_stderr: str
    warnings: list[str]
    unavailable_metrics: list[str]
    missing_requested_metrics: list[str]
    timing_caveat: str = (
        "subprocess_wall_time_s includes NCU replay passes, instrumentation, and report export; "
        "NEVER substitute profiling duration for unprofiled CUDA timing."
    )

    def to_dict(self) -> dict[str, object]:
        metrics_out = (
            [m.to_dict() for m in self.parsed_csv.metrics] if self.parsed_csv else []
        )
        launches_out = self.parsed_csv.launches if self.parsed_csv else []
        return {
            "schema_version": self.schema_version,
            "timestamp_utc": self.timestamp_utc,
            "ncu": {
                "executable_path": str(self.ncu_info.executable_path),
                "version": self.ncu_info.version_line,
            },
            "experimental_mode": {
                "name": self.request.experimental_mode,
                "replay_mode": self.replay_mode,
                "cache_control": self.cache_control,
                "clock_control": self.clock_control,
                "interpretation": self.mode_interpretation,
            },
            "command": self.command,
            "artifacts": {
                "ncu_report_path": str(self.request.report_path),
                "raw_csv_path": str(self.request.raw_csv_path),
            },
            "selection": {
                "kernel_name": self.request.kernel_name,
                "kernel_name_base": self.request.kernel_name_base,
                "launch_skip": self.request.launch_skip,
                "launch_count": self.request.launch_count,
                "observed_launch_count": len(launches_out),
                "launches": launches_out,
            },
            "collection": {
                "page": self.request.page,
                "requested_metrics": list(self.request.metrics),
                "requested_sections": list(self.request.sections),
                "reported_pass_count": self.reported_pass_count,
                "reported_pass_count_evidence": self.reported_pass_count_evidence,
                "missing_requested_metrics": self.missing_requested_metrics,
                "unavailable_metrics": self.unavailable_metrics,
            },
            "subprocess": {
                "return_code": self.return_code,
                "wall_time_s": self.subprocess_wall_time_s,
                "timing_caveat": self.timing_caveat,
            },
            "profiler_messages": (
                self.parsed_csv.profiler_messages if self.parsed_csv else []
            ),
            "warnings": self.warnings,
            "metrics": metrics_out,
        }


def discover_ncu(explicit_path: Path | None = None) -> NcuInfo:
    """Resolves Nsight Compute strictly by explicit path (no silent PATH guessing)."""
    candidates: list[Path]
    if explicit_path is not None:
        candidates = [explicit_path]
    else:
        env_override = os.environ.get("CUDAMETRY_NCU_EXE")
        if env_override:
            candidates = [Path(env_override)]
        else:
            candidates = list(DEFAULT_NCU_PATHS)

    chosen: Path | None = None
    for cand in candidates:
        if cand.is_file():
            chosen = cand
            break

    if chosen is None:
        searched = ", ".join(str(p) for p in candidates)
        raise NcuAdapterError(f"Nsight Compute CLI not found at explicit path(s): {searched}")

    proc = subprocess.run(
        [str(chosen), "--version"],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    if proc.returncode != 0:
        raise NcuAdapterError(
            f"ncu --version failed (exit {proc.returncode}) at {chosen}: "
            f"{(proc.stderr or proc.stdout).strip()}"
        )
    combined = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    m = _VERSION_RE.search(combined)
    version_line = m.group(1) if m else combined.strip().splitlines()[-1]
    return NcuInfo(
        executable_path=chosen,
        version_line=version_line,
        raw_version_output=combined.strip(),
    )


def validate_request(req: NcuProfileRequest) -> dict[str, str]:
    if req.experimental_mode not in EXPERIMENTAL_MODES:
        raise NcuAdapterError(
            f"Unsupported experimental_mode {req.experimental_mode!r}; expected one of "
            f"{sorted(EXPERIMENTAL_MODES)}"
        )
    if req.clock_control != "base" and not req.allow_non_base_clock:
        raise NcuAdapterError(
            "Primary profiling runs must use clock_control='base'. Set allow_non_base_clock=True "
            "only for an isolated clock-sensitivity study."
        )
    if req.launch_count < 1:
        raise NcuAdapterError("launch_count must be >= 1")
    if req.launch_skip < 0:
        raise NcuAdapterError("launch_skip must be >= 0")
    if not req.kernel_name.strip():
        raise NcuAdapterError("kernel_name must be non-empty")
    if not req.metrics and not req.sections:
        raise NcuAdapterError("At least one metric or section must be requested")
    if not req.target_exe.is_file():
        raise NcuAdapterError(f"Target executable not found: {req.target_exe}")
    return EXPERIMENTAL_MODES[req.experimental_mode]


def build_ncu_command(ncu_info: NcuInfo, req: NcuProfileRequest) -> list[str]:
    mode_cfg = validate_request(req)
    cmd = [
        str(ncu_info.executable_path),
        "--replay-mode",
        mode_cfg["replay_mode"],
        "--cache-control",
        mode_cfg["cache_control"],
        "--clock-control",
        req.clock_control,
        "--kernel-name-base",
        req.kernel_name_base,
        "--kernel-name",
        req.kernel_name,
        "--launch-skip",
        str(req.launch_skip),
        "--launch-count",
        str(req.launch_count),
        "--target-processes",
        "application-only",
        "--export",
        str(req.report_path),
    ]
    if req.force_overwrite:
        cmd.append("--force-overwrite")
    for section in req.sections:
        cmd.extend(["--section", section])
    if req.metrics:
        cmd.extend(["--metrics", ",".join(req.metrics)])
    cmd.extend([str(req.target_exe), *req.target_args])
    return cmd


def _extract_pass_count(text: str) -> tuple[int | None, list[str]]:
    evidence: list[str] = []
    pass_count: int | None = None
    max_pass_idx: int | None = None
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        m_passes = _PASSES_RE.search(s)
        if m_passes and ("pass" in s.lower()):
            evidence.append(s)
            pass_count = int(m_passes.group(1))
            continue
        m_app = _APP_REPLAY_PASSES_RE.search(s)
        if m_app:
            evidence.append(s)
            pidx = int(m_app.group(1))
            max_pass_idx = pidx if max_pass_idx is None else max(max_pass_idx, pidx)
            continue
        m_idx = _PASS_INDEX_RE.search(s)
        if m_idx:
            evidence.append(s)
            pidx = int(m_idx.group(2))
            max_pass_idx = pidx if max_pass_idx is None else max(max_pass_idx, pidx)

    if pass_count is None and max_pass_idx is not None:
        pass_count = max_pass_idx
    return pass_count, evidence


def _collect_warnings(combined_output: str, req: NcuProfileRequest) -> list[str]:
    warnings: list[str] = []
    for line in combined_output.splitlines():
        s = line.strip()
        if s.startswith("==WARNING==") or s.startswith("==ERROR=="):
            warnings.append(s)
    if req.experimental_mode == "application_warmed":
        warnings.append(
            "application_warmed mode requires verifying explicit preconditioning before the "
            "selected launch; do not assume L2 residency without inspecting counter evidence."
        )
    return warnings


def export_report_to_csv(
    ncu_info: NcuInfo,
    report_path: Path,
    page: Literal["raw", "details"],
    timeout_s: float = 120.0,
) -> tuple[str, int]:
    """Exports an existing ``.ncu-rep`` file into raw CSV using exact metric names/base units."""
    cmd = [
        str(ncu_info.executable_path),
        "--import",
        str(report_path),
        "--page",
        page,
        "--csv",
        "--print-units",
        "base",
    ]
    # Nsight Compute rejects --print-metric-name on --page raw (raw already uses exact IDs).
    if page == "details":
        cmd.extend(["--print-metric-name", "name"])
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        timeout=timeout_s,
    )
    output = (proc.stdout or "") + (("\n" + proc.stderr) if proc.stderr else "")
    return output, proc.returncode


def run_ncu_profile(ncu_info: NcuInfo, req: NcuProfileRequest) -> NcuProfileResult:
    """Runs NCU once to produce ``.ncu-rep``, then exports and parses CSV cleanly."""
    mode_cfg = validate_request(req)
    req.report_path.parent.mkdir(parents=True, exist_ok=True)
    req.raw_csv_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = build_ncu_command(ncu_info, req)
    env = os.environ.copy()
    env.update(req.env_overrides)

    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        timeout=req.timeout_s,
        env=env,
    )
    wall_s = time.perf_counter() - t0

    combined = (proc.stdout or "") + (("\n" + proc.stderr) if proc.stderr else "")
    pass_count, pass_evidence = _extract_pass_count(combined)
    warnings = _collect_warnings(combined, req)

    parsed: ParsedNcuCsv | None = None
    missing_metrics: list[str] = []
    unavailable_metrics: list[str] = []

    if proc.returncode == 0 and req.report_path.is_file():
        csv_text, csv_rc = export_report_to_csv(ncu_info, req.report_path, req.page)
        req.raw_csv_path.write_text(csv_text, encoding="utf-8")
        if csv_rc != 0:
            warnings.append(f"ncu --import CSV export exited with code {csv_rc}")
        else:
            parsed = parse_ncu_csv(csv_text)
            seen_ids = {m.metric_id for m in parsed.metrics}
            for req_m in req.metrics:
                if req_m not in seen_ids:
                    missing_metrics.append(req_m)
            unavailable_metrics = sorted(
                {m.metric_id for m in parsed.metrics if m.availability != "available"}
            )
            if len(parsed.launches) != req.launch_count:
                warnings.append(
                    f"Observed launch count ({len(parsed.launches)}) differs from requested "
                    f"launch_count ({req.launch_count})."
                )
    else:
        warnings.append(
            f"ncu profiling exited with code {proc.returncode}; report_exists="
            f"{req.report_path.is_file()}"
        )

    return NcuProfileResult(
        schema_version=PROFILER_SCHEMA_VERSION,
        timestamp_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z",
        ncu_info=ncu_info,
        request=req,
        command=cmd,
        return_code=proc.returncode,
        subprocess_wall_time_s=wall_s,
        replay_mode=mode_cfg["replay_mode"],
        cache_control=mode_cfg["cache_control"],
        clock_control=req.clock_control,
        mode_interpretation=mode_cfg["interpretation"],
        reported_pass_count=pass_count,
        reported_pass_count_evidence=pass_evidence,
        parsed_csv=parsed,
        raw_stdout=proc.stdout or "",
        raw_stderr=proc.stderr or "",
        warnings=warnings,
        unavailable_metrics=unavailable_metrics,
        missing_requested_metrics=missing_metrics,
    )
