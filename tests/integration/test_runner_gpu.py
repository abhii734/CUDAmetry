"""Integration tests for cudametry-runner.exe on the real NVIDIA GPU.

Covers:
1. Device discovery (--skip-benchmarks)
2. NVRTC compile + PTX loading metadata
3. Probe kernel exact correctness
4. Empty-kernel launch 3-way timing separation & raw/summary consistency
5. Streaming-memory correctness & algorithmic effective bandwidth math
6. JSON Schema validation (draft 2020-12)
7. Missing CUDA driver DLL error handling (no silent fallback)
8. Missing NVRTC DLL & missing sibling builtins DLL error handling
9. NVRTC compile error handling & VRAM safety guard / invalid args
10. Multi-session uniqueness
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import jsonschema
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_PATH = REPO_ROOT / "schemas" / "result_v0.1.0.schema.json"
DEFAULT_RUNNER = REPO_ROOT / "build" / "cudametry-runner.exe"


def runner_path() -> Path:
    override = os.environ.get("CUDAMETRY_RUNNER_EXE")
    p = Path(override) if override else DEFAULT_RUNNER
    if not p.is_file():
        pytest.skip(f"cudametry-runner executable not found at {p}")
    return p


def load_schema() -> dict:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(runner_path()), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def test_device_discovery_and_schema() -> None:
    proc = run_cli("--skip-benchmarks")
    assert proc.returncode == 0, f"stderr={proc.stderr}"
    data = json.loads(proc.stdout)
    jsonschema.validate(instance=data, schema=load_schema())

    props = data["device"]["static_properties"]
    assert props["device_count"] >= 1
    assert "RTX 2050" in props["name"] or props["multiprocessor_count"] > 0
    assert props["uuid"].startswith("GPU-")
    assert props["compute_capability"] == "8.6"
    assert props["l2_cache_size_bytes"] == 1048576
    assert props["warp_size"] == 32
    assert data["benchmarks"]["probe_correctness"] is None
    assert data["benchmarks"]["empty_launch"] is None
    assert data["benchmarks"]["streaming_copy_add"] is None


def test_full_run_correctness_timings_and_schema(tmp_path: Path) -> None:
    out_file = tmp_path / "run.json"
    proc = run_cli(
        "--output",
        str(out_file),
        "--warmup-batches",
        "10",
        "--measured-batches",
        "10",
        "--launches-per-batch",
        "200",
        "--stream-bytes-per-buffer",
        str(16 * 1024 * 1024),
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}"
    data = json.loads(out_file.read_text(encoding="utf-8"))
    jsonschema.validate(instance=data, schema=load_schema())

    # NVRTC & PTX metadata
    nvrtc = data["environment"]["nvrtc"]
    assert nvrtc is not None
    assert nvrtc["major"] == 13 and nvrtc["minor"] == 0
    assert nvrtc["target_arch"] == "compute_86"
    assert Path(nvrtc["nvrtc_dll_path"]).name.lower().startswith("nvrtc64_")
    assert Path(nvrtc["builtins_dll_path"]).name.lower().startswith("nvrtc-builtins64_")

    # Probe correctness
    probe = data["benchmarks"]["probe_correctness"]
    assert probe["correctness"]["passed"] is True
    assert probe["correctness"]["elements_checked"] == 1024
    assert probe["correctness"]["mismatches"] == 0
    assert probe["kernel"]["ptx_target"] == "sm_86"
    assert probe["kernel"]["function_attributes"]["CU_FUNC_ATTRIBUTE_NUM_REGS"] is not None
    assert probe["kernel"]["function_attributes"]["CU_FUNC_ATTRIBUTE_PTX_VERSION"] == 86
    assert probe["kernel"]["function_attributes"]["CU_FUNC_ATTRIBUTE_BINARY_VERSION"] == 86

    # Empty launch: 3 separate timings, raw preserved, summary matches NumPy
    empty = data["benchmarks"]["empty_launch"]
    assert empty["launch_sequence_ok"] is True
    assert empty["kernel"]["ptx_target"] == "sm_86"
    t = empty["timings"]
    for key in ("host_submit_ns", "stream_elapsed_ms", "end_to_end_ns"):
        assert len(t["raw_per_batch"][key]) == 10
    for key in ("host_submit", "stream_elapsed", "end_to_end"):
        arr = np.array(t["per_launch_ns"][key], dtype=np.float64)
        summ = t["summary_per_launch_ns"][key]
        assert summ["count"] == 10
        assert np.isclose(summ["median"], float(np.median(arr)), rtol=1e-9, atol=1e-9)
        assert np.isclose(summ["p10"], float(np.percentile(arr, 10)), rtol=1e-9, atol=1e-9)
        assert np.isclose(summ["p90"], float(np.percentile(arr, 90)), rtol=1e-9, atol=1e-9)
        assert np.isclose(summ["stddev"], float(np.std(arr, ddof=1)), rtol=1e-9, atol=1e-9)
        mad = float(np.median(np.abs(arr - np.median(arr))))
        assert np.isclose(summ["mad"], mad, rtol=1e-9, atol=1e-9)

    # Check exact batch->launch amortization relationship
    raw_host = np.array(t["raw_per_batch"]["host_submit_ns"])
    assert np.allclose(raw_host / 200.0, t["per_launch_ns"]["host_submit"], rtol=1e-12)
    raw_stream_ms = np.array(t["raw_per_batch"]["stream_elapsed_ms"])
    assert np.allclose((raw_stream_ms * 1e6) / 200.0, t["per_launch_ns"]["stream_elapsed"], rtol=1e-12)

    # Streaming correctness + algorithmic byte accounting
    st = data["benchmarks"]["streaming_copy_add"]
    expected_buf = 16 * 1024 * 1024
    assert st["total_device_buffer_bytes"] == expected_buf * 2
    assert st["algorithmic_bytes_read_per_launch"] == expected_buf
    assert st["algorithmic_bytes_written_per_launch"] == expected_buf
    assert st["algorithmic_total_bytes_per_launch"] == expected_buf * 2
    assert st["correctness"]["passed"] is True
    assert st["correctness"]["elements_checked"] == expected_buf // 4
    assert st["correctness"]["mismatches"] == 0
    assert "NOT physical DRAM bandwidth" in st["caveat"]

    bw_raw = np.array(st["effective_bandwidth"]["raw_gb_per_s"])
    stream_ms = np.array(st["timings"]["raw_per_batch"]["stream_elapsed_ms"])
    expected_bw = (expected_buf * 2) / (stream_ms * 1e-3) / 1e9
    assert np.allclose(bw_raw, expected_bw, rtol=1e-12)


def test_multi_session_unique_ids() -> None:
    p1 = run_cli("--skip-benchmarks")
    p2 = run_cli("--skip-benchmarks")
    assert p1.returncode == 0 and p2.returncode == 0
    d1 = json.loads(p1.stdout)
    d2 = json.loads(p2.stdout)
    assert d1["session_id"] != d2["session_id"]


def test_missing_cuda_driver_dll_error() -> None:
    proc = run_cli("--cuda-driver-path", r"C:\does_not_exist_cudametry\nvcuda.dll")
    assert proc.returncode != 0
    err = json.loads(proc.stderr)
    assert err["status"] == "error"
    assert err["error_code"] == "dll_not_found"


def test_missing_nvrtc_dll_error() -> None:
    proc = run_cli("--nvrtc-path", r"C:\does_not_exist_cudametry\nvrtc64_130_0.dll")
    assert proc.returncode != 0
    err = json.loads(proc.stderr)
    assert err["status"] == "error"
    assert err["error_code"] == "dll_not_found"


def test_orphan_nvrtc_missing_builtins_error(tmp_path: Path) -> None:
    fake = tmp_path / "nvrtc64_130_0.dll"
    fake.write_bytes(b"invalid")
    proc = run_cli("--nvrtc-path", str(fake))
    assert proc.returncode != 0
    err = json.loads(proc.stderr)
    assert err["status"] == "error"
    assert err["error_code"] == "dll_not_found"
    assert "builtins" in err["message"].lower()


def test_nvrtc_compile_error_for_invalid_arch() -> None:
    proc = run_cli("--arch", "compute_999", "--warmup-batches", "1", "--measured-batches", "1")
    assert proc.returncode != 0
    err = json.loads(proc.stderr)
    assert err["status"] == "error"
    assert err["error_code"] == "nvrtc_error"


def test_invalid_arguments_and_vram_guard() -> None:
    p_zero = run_cli("--measured-batches", "0")
    assert p_zero.returncode != 0
    err_zero = json.loads(p_zero.stderr)
    assert err_zero["error_code"] == "invalid_argument"

    p_unaligned = run_cli("--stream-bytes-per-buffer", "1025")
    assert p_unaligned.returncode != 0
    err_unaligned = json.loads(p_unaligned.stderr)
    assert err_unaligned["error_code"] == "invalid_argument"

    p_oom = run_cli(
        "--stream-bytes-per-buffer",
        str(3 * 1024 * 1024 * 1024),
        "--warmup-batches",
        "1",
        "--measured-batches",
        "1",
        "--launches-per-batch",
        "10",
    )
    assert p_oom.returncode != 0
    err_oom = json.loads(p_oom.stderr)
    assert err_oom["error_code"] == "insufficient_memory"
