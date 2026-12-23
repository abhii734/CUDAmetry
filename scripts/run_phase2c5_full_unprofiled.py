"""Phase 2C.5 Part A: Full randomized unprofiled sweep (64 KiB -> 256 MiB).

Workloads:
- barrier_ctrl (separate zero-data cooperative control group; never mechanically subtracted)
- read_cg (cooperative 16-CTA ld.global.cg.f32, 1 & 2 passes)
- write_only (cooperative 16-CTA st.global.f32, 1 & 2 passes)
- copy_add (untouched Phase 1 cudametry-runner.exe, 1 pass; total_allocated = 2 * N)

Runs a disjoint 16 MiB clock-preconditioning step before idx=000.
Does NOT establish or claim cold-cache measurements.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from cudametry.profiler.sweep import (  # noqa: E402
    build_randomized_paired_schedule,
    compute_footprint_metadata,
)

OUT_DIR = REPO_ROOT / "benchmarks" / "results" / "phase2c5_full" / "unprofiled"
SWEEP_EXE = REPO_ROOT / "build" / "cudametry-l2-sweep.exe"
RUNNER_EXE = REPO_ROOT / "build" / "cudametry-runner.exe"

SIZES_BYTES: list[int] = [
    64 * 1024,       # 64 KiB
    128 * 1024,      # 128 KiB
    256 * 1024,      # 256 KiB
    512 * 1024,      # 512 KiB
    768 * 1024,      # 768 KiB
    896 * 1024,      # 896 KiB
    1024 * 1024,     # 1 MiB
    1152 * 1024,     # 1.125 MiB
    1280 * 1024,     # 1.25 MiB
    1536 * 1024,     # 1.5 MiB
    2 * 1024 * 1024,
    4 * 1024 * 1024,
    8 * 1024 * 1024,
    16 * 1024 * 1024,
    32 * 1024 * 1024,
    64 * 1024 * 1024,
    128 * 1024 * 1024,
    256 * 1024 * 1024,
]


def run_precondition() -> dict[str, Any]:
    """Disjoint >L2 scratch allocation solely for GPU clock preconditioning (not cold-cache)."""
    cmd = [
        str(SWEEP_EXE),
        "--workload",
        "read_cg",
        "--bytes",
        str(16 * 1024 * 1024),
        "--grid",
        "16",
        "--block",
        "256",
        "--passes",
        "1",
        "--warmup",
        "20",
        "--iters",
        "20",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=120)
    if proc.returncode != 0:
        raise RuntimeError(f"Clock precondition failed: rc={proc.returncode} {proc.stderr}")
    data = json.loads(proc.stdout)
    (OUT_DIR / "precondition.json").write_text(proc.stdout, encoding="utf-8")
    return {
        "purpose": "GPU clock preconditioning via disjoint 16 MiB (> 1 MiB L2) scratch process; does NOT establish cold-cache state.",
        "command": cmd,
        "correct": data["correct"],
        "telemetry_before": data.get("telemetry_before"),
        "telemetry_after": data.get("telemetry_after"),
        "l2_policy": data.get("l2_policy"),
    }


def main() -> None:
    seed = 20261223
    reps = 5
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    precond = run_precondition()
    print(
        f"[precond] ok={precond['correct']} "
        f"SM={precond['telemetry_before'].get('sm_clock_mhz')}->{precond['telemetry_after'].get('sm_clock_mhz')}MHz "
        f"T={precond['telemetry_before'].get('temperature_c')}->{precond['telemetry_after'].get('temperature_c')}C",
        flush=True,
    )

    items: list[tuple[str, int]] = [("barrier_ctrl", 0)]
    items += [("read_cg", b) for b in SIZES_BYTES]
    items += [("write_only", b) for b in SIZES_BYTES]
    items += [("copy_add", b) for b in SIZES_BYTES]

    schedule = build_randomized_paired_schedule(items, reps=reps, seed=seed, grid_x=16, block_x=256)
    manifest: dict[str, Any] = {
        "phase": "2c5_full_unprofiled",
        "seed": seed,
        "reps": reps,
        "sizes_bytes": SIZES_BYTES,
        "warmup_launches": 10,
        "measured_launches": 20,
        "cache_state_caveat": (
            "Each invocation runs in a fresh process with HtoD initialization and 10 warmup "
            "launches before timing; these are NOT cold-cache measurements."
        ),
        "barrier_control_note": (
            "barrier_ctrl is preserved as a separate zero-data control group; its counts/timings "
            "are NOT mechanically subtracted from read_cg or write_only."
        ),
        "precondition": precond,
        "task_count": len(schedule),
        "schedule": [
            {
                "index": idx,
                "label": t.label,
                "workload": t.workload,
                "bytes_arg": t.bytes_arg,
                "passes": t.passes,
                "rep": t.rep,
                "footprints": compute_footprint_metadata(
                    t.workload, t.bytes_arg, grid_x=t.grid_x or 16, block_x=t.block_x
                ),
            }
            for idx, t in enumerate(schedule)
        ],
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    records: list[dict[str, Any]] = []
    for idx, t in enumerate(schedule):
        res_path = OUT_DIR / f"{idx:03d}_{t.label}.json"
        if t.workload == "copy_add":
            cmd = [
                str(RUNNER_EXE),
                "--output",
                str(res_path),
                "--warmup-batches",
                "10",
                "--measured-batches",
                "20",
                "--launches-per-batch",
                "10",
                "--stream-bytes-per-buffer",
                str(t.bytes_arg),
                "--stream-iters-per-batch",
                "1",
                "--stream-block-size",
                "256",
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=180)
            if proc.returncode != 0 or not res_path.is_file():
                raise RuntimeError(f"copy_add failed ({t.label}): rc={proc.returncode} {proc.stderr}")
            data = json.loads(res_path.read_text(encoding="utf-8"))
            st = data["benchmarks"]["streaming_copy_add"]
            sp = st["timings"]["summary_per_launch_ns"]
            tel_b = data["device"].get("live_telemetry_before", {})
            tel_a = data["device"].get("live_telemetry_after", {})
            correct = bool(st["correctness"]["passed"])
            rec = {
                "index": idx,
                "label": t.label,
                "workload": t.workload,
                "bytes_arg": t.bytes_arg,
                "passes": 1,
                "rep": t.rep,
                "raw_json": res_path.name,
                "footprints": compute_footprint_metadata(t.workload, t.bytes_arg, 16, 256),
                "correct": correct,
                "host_submit": sp["host_submit"],
                "stream_elapsed": sp["stream_elapsed"],
                "end_to_end": sp["end_to_end"],
                "telemetry_before": tel_b,
                "telemetry_after": tel_a,
                "l2_policy": None,
            }
        else:
            cmd = [
                str(SWEEP_EXE),
                "--workload",
                t.workload,
                "--bytes",
                str(t.bytes_arg if t.bytes_arg > 0 else 262_144),
                "--grid",
                "16",
                "--block",
                "256",
                "--passes",
                str(t.passes),
                "--warmup",
                "10",
                "--iters",
                "20",
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=180)
            if proc.returncode != 0:
                raise RuntimeError(f"{t.label} failed: rc={proc.returncode} {proc.stderr}")
            res_path.write_text(proc.stdout, encoding="utf-8")
            data = json.loads(proc.stdout)
            tel_b = data.get("telemetry_before", {})
            tel_a = data.get("telemetry_after", {})
            correct = bool(data["correct"])
            rec = {
                "index": idx,
                "label": t.label,
                "workload": t.workload,
                "bytes_arg": t.bytes_arg,
                "passes": t.passes,
                "rep": t.rep,
                "raw_json": res_path.name,
                "footprints": compute_footprint_metadata(t.workload, t.bytes_arg, 16, 256),
                "correct": correct,
                "host_submit": data["timings_ns"]["host_submit"]["summary"],
                "stream_elapsed": data["timings_ns"]["stream_elapsed"]["summary"],
                "end_to_end": data["timings_ns"]["end_to_end"]["summary"],
                "telemetry_before": tel_b,
                "telemetry_after": tel_a,
                "l2_policy": data.get("l2_policy"),
            }
        if not correct:
            raise RuntimeError(f"Correctness failure on {t.label}")
        records.append(rec)
        if (idx + 1) % 20 == 0 or idx == 0 or idx + 1 == len(schedule):
            elapsed = time.perf_counter() - t_start
            print(
                f"[unprof {idx+1:03d}/{len(schedule)} | {elapsed:5.1f}s] {t.label}: "
                f"stream_med={rec['stream_elapsed']['median']:.0f}ns "
                f"T={rec['telemetry_before'].get('temperature_c')}->{rec['telemetry_after'].get('temperature_c')}C "
                f"SM={rec['telemetry_before'].get('sm_clock_mhz')}->{rec['telemetry_after'].get('sm_clock_mhz')}MHz",
                flush=True,
            )

    (OUT_DIR / "summary_records.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"DONE {len(records)} runs in {time.perf_counter() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
