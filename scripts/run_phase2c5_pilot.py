"""Phase 2C.5 Pilot Runner: randomized unprofiled + NCU sweep around 256K/768K/1M/1.25M.

Preserves all raw artifacts under benchmarks/results/phase2c5_pilot/ (gitignored).
Reuses existing barrier_ctrl NCU captures in benchmarks/results/phase2c5_pilot/barrier_ctrl/.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import jsonschema

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from cudametry.profiler.ncu_adapter import (  # noqa: E402
    NcuProfileRequest,
    discover_ncu,
    run_ncu_profile,
)
from cudametry.profiler.sweep import (  # noqa: E402
    build_randomized_paired_schedule,
    compute_footprint_metadata,
)

PILOT_DIR = REPO_ROOT / "benchmarks" / "results" / "phase2c5_pilot"
SWEEP_EXE = REPO_ROOT / "build" / "cudametry-l2-sweep.exe"
RUNNER_EXE = REPO_ROOT / "build" / "cudametry-runner.exe"
PILOT_REF_JSON = REPO_ROOT / "benchmarks" / "results" / "phase2c_pilot" / "cg_256k_p2_flushed.json"
NCU_SCHEMA_PATH = REPO_ROOT / "schemas" / "ncu_profile_v0.1.0.schema.json"

COOP_SIZES = [262_144, 786_432, 1_048_576, 1_310_720]  # 256 KiB, 768 KiB, 1 MiB, 1.25 MiB
COPY_ADD_BUF_SIZES = [262_144, 524_288, 786_432, 1_048_576, 1_310_720]

KERNEL_NAMES = {
    "barrier_ctrl": "cudametry_l2_coop_barrier_ctrl",
    "read_cg": "cudametry_l2_coop_read_cg",
    "write_only": "cudametry_l2_coop_write_only",
    "copy_add": "cudametry_streaming_copy_add_f32",
}


def run_unprofiled_pilot(seed: int = 20261220, reps: int = 5) -> None:
    out_dir = PILOT_DIR / "unprofiled"
    out_dir.mkdir(parents=True, exist_ok=True)
    items: list[tuple[str, int]] = [("barrier_ctrl", 0)]
    items += [("read_cg", b) for b in COOP_SIZES]
    items += [("write_only", b) for b in COOP_SIZES]
    items += [("copy_add", b) for b in COPY_ADD_BUF_SIZES]

    schedule = build_randomized_paired_schedule(items, reps=reps, seed=seed, grid_x=16, block_x=256)
    manifest: dict[str, Any] = {
        "phase": "2c5_pilot_unprofiled",
        "seed": seed,
        "reps": reps,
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
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    records: list[dict[str, Any]] = []
    for idx, t in enumerate(schedule):
        res_path = out_dir / f"{idx:03d}_{t.label}.json"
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
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=120)
            if proc.returncode != 0 or not res_path.is_file():
                raise RuntimeError(f"copy_add failed ({t.label}): rc={proc.returncode} {proc.stderr}")
            data = json.loads(res_path.read_text(encoding="utf-8"))
            st = data["benchmarks"]["streaming_copy_add"]
            sp = st["timings"]["summary_per_launch_ns"]
            tel_b = data["device"].get("live_telemetry_before", {})
            tel_a = data["device"].get("live_telemetry_after", {})
            rec = {
                "index": idx,
                "label": t.label,
                "workload": t.workload,
                "bytes_arg": t.bytes_arg,
                "passes": 1,
                "rep": t.rep,
                "footprints": compute_footprint_metadata(t.workload, t.bytes_arg, 16, 256),
                "correct": st["correctness"]["passed"],
                "stream_elapsed_median_ns": sp["stream_elapsed"]["median"],
                "host_submit_median_ns": sp["host_submit"]["median"],
                "end_to_end_median_ns": sp["end_to_end"]["median"],
                "temp_before_c": tel_b.get("temperature_c"),
                "temp_after_c": tel_a.get("temperature_c"),
                "sm_clk_before_mhz": tel_b.get("sm_clock_mhz"),
                "sm_clk_after_mhz": tel_a.get("sm_clock_mhz"),
                "mem_clk_before_mhz": tel_b.get("memory_clock_mhz"),
                "mem_clk_after_mhz": tel_a.get("memory_clock_mhz"),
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
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=120)
            if proc.returncode != 0:
                raise RuntimeError(f"{t.label} failed: rc={proc.returncode} {proc.stderr}")
            res_path.write_text(proc.stdout, encoding="utf-8")
            data = json.loads(proc.stdout)
            tel_b = data.get("telemetry_before", {})
            tel_a = data.get("telemetry_after", {})
            rec = {
                "index": idx,
                "label": t.label,
                "workload": t.workload,
                "bytes_arg": t.bytes_arg,
                "passes": t.passes,
                "rep": t.rep,
                "footprints": compute_footprint_metadata(t.workload, t.bytes_arg, 16, 256),
                "correct": data["correct"],
                "stream_elapsed_median_ns": data["timings_ns"]["stream_elapsed"]["summary"]["median"],
                "host_submit_median_ns": data["timings_ns"]["host_submit"]["summary"]["median"],
                "end_to_end_median_ns": data["timings_ns"]["end_to_end"]["summary"]["median"],
                "temp_before_c": tel_b.get("temperature_c"),
                "temp_after_c": tel_a.get("temperature_c"),
                "sm_clk_before_mhz": tel_b.get("sm_clock_mhz"),
                "sm_clk_after_mhz": tel_a.get("sm_clock_mhz"),
                "mem_clk_before_mhz": tel_b.get("memory_clock_mhz"),
                "mem_clk_after_mhz": tel_a.get("memory_clock_mhz"),
            }
        records.append(rec)
        if not rec["correct"]:
            raise RuntimeError(f"Correctness failure on {t.label}")
        print(
            f"[unprof {idx+1:02d}/{len(schedule)}] {t.label}: ok={rec['correct']} "
            f"stream_med={rec['stream_elapsed_median_ns']:.0f}ns "
            f"host_med={rec['host_submit_median_ns']:.0f}ns "
            f"T={rec['temp_before_c']}->{rec['temp_after_c']}C "
            f"SM={rec['sm_clk_before_mhz']}->{rec['sm_clk_after_mhz']}MHz",
            flush=True,
        )

    (out_dir / "summary_records.json").write_text(json.dumps(records, indent=2), encoding="utf-8")


def run_ncu_pilot(seed: int = 20261221, reps: int = 3) -> None:
    out_dir = PILOT_DIR / "ncu"
    out_dir.mkdir(parents=True, exist_ok=True)
    pilot_ref = json.loads(PILOT_REF_JSON.read_text(encoding="utf-8"))
    metrics = tuple(pilot_ref["collection"]["requested_metrics"])
    schema = json.loads(NCU_SCHEMA_PATH.read_text(encoding="utf-8"))
    ncu = discover_ncu()

    items: list[tuple[str, int]] = []
    items += [("read_cg", b) for b in COOP_SIZES]
    items += [("write_only", b) for b in COOP_SIZES]
    items += [("copy_add", b) for b in COPY_ADD_BUF_SIZES]

    schedule = build_randomized_paired_schedule(items, reps=reps, seed=seed, grid_x=16, block_x=256)
    manifest = {
        "phase": "2c5_pilot_ncu",
        "seed": seed,
        "reps": reps,
        "ncu_executable": str(ncu.executable_path),
        "ncu_version": ncu.version_line,
        "metrics": list(metrics),
        "task_count": len(schedule),
        "note": "barrier_ctrl (6 captures) validated in ../barrier_ctrl/",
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
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    for idx, t in enumerate(schedule):
        if t.workload == "copy_add":
            runner_json = out_dir / f"{t.label}_runner.json"
            target_exe = RUNNER_EXE
            target_args = (
                "--output",
                str(runner_json),
                "--warmup-batches",
                "10",
                "--measured-batches",
                "1",
                "--launches-per-batch",
                "1",
                "--stream-bytes-per-buffer",
                str(t.bytes_arg),
                "--stream-iters-per-batch",
                "1",
                "--stream-block-size",
                "256",
            )
            launch_skip = 10
        else:
            target_exe = SWEEP_EXE
            target_args = (
                "--workload",
                t.workload,
                "--bytes",
                str(t.bytes_arg),
                "--grid",
                "16",
                "--block",
                "256",
                "--passes",
                str(t.passes),
                "--warmup",
                "0",
                "--iters",
                "1",
            )
            launch_skip = 0

        req = NcuProfileRequest(
            target_exe=target_exe,
            target_args=target_args,
            kernel_name=KERNEL_NAMES[t.workload],
            report_path=out_dir / f"{t.label}.ncu-rep",
            raw_csv_path=out_dir / f"{t.label}.csv",
            experimental_mode="flushed_kernel_replay",
            metrics=metrics,
            launch_skip=launch_skip,
            launch_count=1,
            clock_control="base",
            page="raw",
        )
        res = run_ncu_profile(ncu, req)
        payload = res.to_dict()
        jsonschema.validate(instance=payload, schema=schema)
        (out_dir / f"{t.label}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

        if t.workload == "copy_add":
            r_data = json.loads((out_dir / f"{t.label}_runner.json").read_text(encoding="utf-8"))
            ok = bool(r_data["benchmarks"]["streaming_copy_add"]["correctness"]["passed"])
        else:
            ok = ('"correct": true' in res.raw_stdout) and ('"mismatches": 0' in res.raw_stdout)

        print(
            f"[ncu {idx+1:02d}/{len(schedule)}] {t.label}: rc={res.return_code} ok={ok} "
            f"passes={res.reported_pass_count} missing={len(res.missing_requested_metrics)} "
            f"warn={len(res.warnings)} wall={res.subprocess_wall_time_s:.2f}s",
            flush=True,
        )
        if res.return_code != 0 or not ok or res.missing_requested_metrics:
            raise RuntimeError(
                f"NCU capture issue on {t.label}: rc={res.return_code} ok={ok} "
                f"missing={res.missing_requested_metrics} warnings={res.warnings}"
            )


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("all", "unprofiled"):
        run_unprofiled_pilot()
    if mode in ("all", "ncu"):
        run_ncu_pilot()


if __name__ == "__main__":
    main()
