"""Builds the sanitized, committed Phase 2 reference dataset under benchmarks/reference/phase2/.

Scrubs local user paths, OneDrive paths, GPU UUIDs, and machine-specific drive roots.
Preserves exact measurements, raw samples, anomaly flags, representative raw CSVs, and plots.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS = REPO_ROOT / "benchmarks" / "results"
OUT = REPO_ROOT / "benchmarks" / "reference" / "phase2"

_REDACT_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"file:///[A-Za-z]:/Users/[^/\s)]+/OneDrive/Documents/GitHub/CUDAmetry", re.I), "<REPO_ROOT>"),
    (re.compile(r"[A-Za-z]:\\+Users\\+[^\\\"\s]+\\+OneDrive\\+Documents\\+GitHub\\+CUDAmetry", re.I), "<REPO_ROOT>"),
    (re.compile(r"[A-Za-z]:/Users/[^/\"\s]+/OneDrive/Documents/GitHub/CUDAmetry", re.I), "<REPO_ROOT>"),
    (re.compile(r"[A-Za-z]:\\+Users\\+[^\\\"\s]+", re.I), "<USER_HOME>"),
    (re.compile(r"[A-Za-z]:/Users/[^/\"\s]+", re.I), "<USER_HOME>"),
    (re.compile(r"C:\\+Program Files\\+NVIDIA Corporation\\+Nsight Compute[^\\\"\s]*\\+ncu\.bat", re.I), "<NCU_CLI>"),
    (re.compile(r"D:\\+(?=bin|include|lib)", re.I), "<CUDA_TOOLKIT>/"),
    (re.compile(r"D:/(?=bin|include|lib)", re.I), "<CUDA_TOOLKIT>/"),
    (re.compile(r"\bGPU-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"), "<REDACTED_GPU_UUID>"),
]

_FORBIDDEN_CHECK = re.compile(
    r"visab|OneDrive|file:///|GPU-[0-9a-fA-F]{8}|[A-Za-z]:\\Users|[A-Za-z]:/Users",
    re.IGNORECASE,
)


def sanitize_text(text: str) -> str:
    out = text
    for pat, repl in _REDACT_PATTERNS:
        out = pat.sub(repl, out)
    return out


def sanitize_obj(obj: Any) -> Any:
    if isinstance(obj, str):
        return sanitize_text(obj)
    if isinstance(obj, list):
        return [sanitize_obj(v) for v in obj]
    if isinstance(obj, dict):
        return {k: sanitize_obj(v) for k, v in obj.items() if k not in ("raw_stdout", "raw_stderr", "command")}
    return obj


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_unprofiled_460() -> Path:
    src_dir = RESULTS / "phase2c5_full" / "unprofiled"
    records = json.loads((src_dir / "summary_records.json").read_text(encoding="utf-8"))
    manifest = json.loads((src_dir / "manifest.json").read_text(encoding="utf-8"))
    sanitized_runs: list[dict[str, Any]] = []
    for r in records:
        raw_path = src_dir / r["raw_json"]
        raw = json.loads(raw_path.read_text(encoding="utf-8"))
        if r["workload"] == "copy_add":
            t = raw["benchmarks"]["streaming_copy_add"]["timings"]["per_launch_ns"]
            samples = {
                "host_submit_ns": t["host_submit"],
                "stream_elapsed_ns": t["stream_elapsed"],
                "end_to_end_ns": t["end_to_end"],
            }
        else:
            t = raw["timings_ns"]
            samples = {
                "host_submit_ns": t["host_submit"]["samples"],
                "stream_elapsed_ns": t["stream_elapsed"]["samples"],
                "end_to_end_ns": t["end_to_end"]["samples"],
            }
        sanitized_runs.append(
            {
                "index": r["index"],
                "label": r["label"],
                "workload": r["workload"],
                "bytes_arg": r["bytes_arg"],
                "passes": r["passes"],
                "rep": r["rep"],
                "footprints": r["footprints"],
                "correct": r["correct"],
                "host_submit": r["host_submit"],
                "stream_elapsed": r["stream_elapsed"],
                "end_to_end": r["end_to_end"],
                "samples": samples,
                "telemetry_before": r["telemetry_before"],
                "telemetry_after": r["telemetry_after"],
                "l2_policy": r["l2_policy"],
            }
        )
    payload = sanitize_obj(
        {
            "dataset": "phase2c5_full_unprofiled_460",
            "hardware_scope": "NVIDIA GeForce RTX 2050 Laptop GPU (GA107, SM 8.6, Windows 11 WDDM)",
            "seed": manifest["seed"],
            "reps": manifest["reps"],
            "sizes_bytes": manifest["sizes_bytes"],
            "warmup_launches": manifest["warmup_launches"],
            "measured_launches": manifest["measured_launches"],
            "cache_state_caveat": manifest["cache_state_caveat"],
            "barrier_control_note": manifest["barrier_control_note"],
            "precondition": {
                "purpose": manifest["precondition"]["purpose"],
                "correct": manifest["precondition"]["correct"],
                "telemetry_before": manifest["precondition"]["telemetry_before"],
                "telemetry_after": manifest["precondition"]["telemetry_after"],
                "l2_policy": manifest["precondition"]["l2_policy"],
            },
            "run_count": len(sanitized_runs),
            "runs": sanitized_runs,
        }
    )
    out_path = OUT / "unprofiled_460_sanitized.json"
    out_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    return out_path


def build_ncu_160() -> Path:
    src_dir = RESULTS / "phase2c5_full" / "ncu_transition"
    records = json.loads((src_dir / "records.json").read_text(encoding="utf-8"))
    manifest = json.loads((src_dir / "manifest.json").read_text(encoding="utf-8"))
    cleaned_records: list[dict[str, Any]] = []
    for r in records:
        cleaned_records.append(
            {
                "index": r["index"],
                "label": r["label"],
                "stream": r["stream"],
                "workload": r["workload"],
                "bytes_arg": r["bytes_arg"],
                "passes": r["passes"],
                "rep": r["rep"],
                "footprints": r["footprints"],
                "algorithmic_write_bytes_total": r["algorithmic_write_bytes_total"],
                "replay_mode": r["replay_mode"],
                "cache_control": r["cache_control"],
                "clock_control": r["clock_control"],
                "stdout_pass_count": r["stdout_pass_count"],
                "profiler__replayer_passes": r["profiler__replayer_passes"],
                "missing_requested_metrics": r["missing_requested_metrics"],
                "correct": r["correct"],
                "return_code": r["return_code"],
                "metrics": r["metrics"],
            }
        )
    payload = sanitize_obj(
        {
            "dataset": "phase2c5_ncu_transition_160",
            "hardware_scope": "NVIDIA GeForce RTX 2050 Laptop GPU (GA107, SM 8.6, Windows 11 WDDM)",
            "seed": manifest["seed"],
            "ncu_version": manifest["ncu_version"],
            "transition_sizes_bytes": manifest["transition_sizes_bytes"],
            "streams": manifest["streams"],
            "non_single_pass_count": manifest["non_single_pass_count"],
            "note": (
                "Independent 1-pass evidence streams (profiler__replayer_passes == 1.0). "
                "Do NOT combine Stream read_H and Stream read_M into one simultaneous identity. "
                "Binary .ncu-rep reports remain archived locally."
            ),
            "capture_count": len(cleaned_records),
            "captures": cleaned_records,
        }
    )
    out_path = OUT / "ncu_transition_160_sanitized.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path


def build_phase2d() -> Path:
    src = RESULTS / "phase2d_regs" / "phase2d_summary.json"
    rows = json.loads(src.read_text(encoding="utf-8"))
    payload = sanitize_obj(
        {
            "dataset": "phase2d_registers_summary",
            "hardware_scope": "NVIDIA GeForce RTX 2050 Laptop GPU (GA107, SM 8.6, Windows 11 WDDM)",
            "toolchain": {
                "nvrtc": "13.0",
                "ptxas": "V13.0.88 (-v -arch=sm_86)",
                "cuobjdump": "V13.0.85",
                "nvdisasm": "V13.0.85",
                "ncu": "2025.3.1.0 (build 36398880)",
                "driver": "581.83",
            },
            "semantic_note": (
                "CU_FUNC_ATTRIBUTE_NUM_REGS (matches ptxas/cuobjdump/EIATTR_REGCOUNT), "
                "NCU launch__registers_per_thread (max(16, EIATTR_REGCOUNT) empirically on 6/6), "
                "and NCU launch__registers_per_thread_allocated (512 regs/warp minimum, 256 regs/warp step) "
                "are distinct metrics and must NOT be equated. EIATTR_REGCOUNT == max_R_index + 3 remains unexplained."
            ),
            "kernels": rows,
        }
    )
    out_path = OUT / "phase2d_registers_summary_sanitized.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path


def copy_csv_fixtures() -> list[Path]:
    dst_dir = OUT / "csv_fixtures"
    dst_dir.mkdir(parents=True, exist_ok=True)
    mapping = [
        (RESULTS / "phase2c5_full" / "ncu_transition" / "read_H_1024k_p2_rep1.csv", "read_H_1024k_p2_rep1.csv"),
        (RESULTS / "phase2c5_full" / "ncu_transition" / "read_M_1024k_p2_rep1.csv", "read_M_1024k_p2_rep1.csv"),
        (RESULTS / "phase2c5_full" / "ncu_transition" / "read_M_1024k_p2_rep3.csv", "read_M_1024k_p2_rep3.csv"),
        (RESULTS / "phase2c5_full" / "ncu_transition" / "write_WH_1024k_p2_rep1.csv", "write_WH_1024k_p2_rep1.csv"),
        (RESULTS / "phase2d_regs" / "probe_affine" / "cubin_exact.csv", "phase2d_probe_affine_cubin.csv"),
    ]
    copied: list[Path] = []
    for src, name in mapping:
        dst = dst_dir / name
        dst.write_text(sanitize_text(src.read_text(encoding="utf-8", errors="replace")), encoding="utf-8")
        copied.append(dst)
    return copied


def copy_plots() -> list[Path]:
    dst_dir = OUT / "plots"
    dst_dir.mkdir(parents=True, exist_ok=True)
    copied: list[Path] = []
    for name in (
        "unprofiled_working_set_sweep.png",
        "timing_distributions_read_cg.png",
        "ncu_single_pass_transition.png",
        "write_only_alg_write_ratio.png",
    ):
        src = RESULTS / "phase2c5_full" / "plots" / name
        dst = dst_dir / name
        shutil.copy2(src, dst)
        copied.append(dst)
    return copied


def audit_sanitized_dir() -> None:
    hits: list[str] = []
    for p in sorted(OUT.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in (".json", ".csv", ".md", ".txt"):
            continue
        text = p.read_text(encoding="utf-8", errors="replace")
        for m in _FORBIDDEN_CHECK.finditer(text):
            hits.append(f"{p.relative_to(REPO_ROOT)}: {m.group(0)!r}")
            if len(hits) >= 20:
                break
    if hits:
        raise RuntimeError("Sanitization audit FAILED:\n" + "\n".join(hits))


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True, exist_ok=True)

    f_unprof = build_unprofiled_460()
    f_ncu = build_ncu_160()
    f_reg = build_phase2d()
    csvs = copy_csv_fixtures()
    plots = copy_plots()

    artifacts = []
    for p in sorted([f_unprof, f_ncu, f_reg, *csvs, *plots]):
        artifacts.append(
            {
                "path": p.relative_to(OUT).as_posix(),
                "bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }
        )

    manifest = {
        "schema_version": "0.1.0",
        "dataset_id": "cudametry-phase2-reference-rtx2050",
        "hardware": {
            "gpu_model": "NVIDIA GeForce RTX 2050 Laptop GPU",
            "chip": "GA107",
            "compute_capability": "8.6",
            "sm_count": 16,
            "vram_bytes": 4294443008,
            "nominal_l2_bytes": 1048576,
            "ctx_persisting_l2_limit_default_bytes": 196608,
            "stream_access_policy_window_default_bytes": 0,
            "driver_model": "WDDM",
            "max_power_watts": 50,
            "memory_bus_width_bits": 64,
        },
        "software": {
            "os": "Windows 11 Home Single Language x64 (10.0.26300)",
            "nvidia_driver": "581.83 (CUDA Driver API 13.0)",
            "cuda_toolkit": "13.0.3",
            "nvrtc": "13.0.88",
            "ptxas": "V13.0.88",
            "cuobjdump_nvdisasm": "V13.0.85",
            "nsight_compute": "2025.3.1.0 (build 36398880)",
            "host_compiler": "WinLibs GCC 16.2.0 (MinGW-w64 x86_64-ucrt-posix-seh)",
            "python": "3.13.14",
        },
        "methodology_summary": {
            "unprofiled_sweep": "460/460 randomized paired runs (64 KiB - 256 MiB, n=5 reps, seed=20261223), disjoint 16 MiB clock precondition (NOT cold-cache), SM clocks 1455-1860 MHz (not fixed), 54-63 C.",
            "ncu_transition": "160/160 single-pass NCU captures (768 KiB - 1.25 MiB, seed=20261224, --replay-mode kernel --cache-control all --clock-control base). Independent read_H/read_M/write_WH/write_WM streams.",
            "register_forensics": "6 kernels verified identically via Driver-JIT PTX and ptxas-assembled cubin; preserves CU_FUNC_ATTRIBUTE_NUM_REGS, launch__registers_per_thread, and launch__registers_per_thread_allocated separately.",
            "local_only_archives": "Full binary .ncu-rep files, raw unredacted logs, and Phase 2B/2B.1/2C pilot captures remain archived locally in gitignored benchmarks/results/.",
        },
        "sanitization": {
            "redacted": ["local Windows user and cloud-sync folder paths", "GPU UUID", "local drive roots"],
            "preserved": ["raw numeric samples", "metric IDs and units", "en-IN CSV grouping", "anomalous captures"],
        },
        "reproduction_commands": [
            "cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++",
            "cmake --build build --parallel",
            "python scripts/run_phase2c5_full_unprofiled.py",
            "python scripts/run_phase2c5_ncu_transition.py",
            "python scripts/analyze_phase2c5_full.py",
            "python scripts/run_phase2d_registers.py",
        ],
        "artifacts": artifacts,
    }
    manifest_path = OUT / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    audit_sanitized_dir()
    total_bytes = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
    print(f"Built sanitized Phase 2 reference dataset: {len(artifacts) + 1} files, {total_bytes:,} bytes total")
    print("Sanitization audit: PASS")


if __name__ == "__main__":
    main()
