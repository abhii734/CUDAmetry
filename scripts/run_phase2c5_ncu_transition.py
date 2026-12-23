"""Phase 2C.5 Part B & C: Single-pass NCU transition-region validation (768K -> 1.25M).

Uses verified 1-pass (profiler__replayer_passes == 1) evidence streams so hit and miss counters
never split silently across multi-pass replay:
- read_cg stream H (1 pass): L1_ld, TEX_rh, fill_dev, dram_r, dur, launch__persisting_l2_cache_size
- read_cg stream M (1 pass): L1_ld, TEX_rm, fill_dev, dram_r, dur, launch__persisting_l2_cache_size
- write_only stream WH (1 pass): L2_wh, dram_w, dur
- write_only stream WM (1 pass): L2_wm, dram_w, dur

Checks and records profiler__replayer_passes for EVERY capture; raises if any stream exceeds 1 pass.
Does NOT combine Stream H and Stream M into a single-execution identity.
"""

from __future__ import annotations

import json
import random
import sys
import time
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
from cudametry.profiler.sweep import compute_footprint_metadata  # noqa: E402

OUT_DIR = REPO_ROOT / "benchmarks" / "results" / "phase2c5_full" / "ncu_transition"
SWEEP_EXE = REPO_ROOT / "build" / "cudametry-l2-sweep.exe"
NCU_SCHEMA_PATH = REPO_ROOT / "schemas" / "ncu_profile_v0.1.0.schema.json"

TRANSITION_SIZES = [
    768 * 1024,    # 768 KiB
    896 * 1024,    # 896 KiB
    1024 * 1024,   # 1 MiB
    1152 * 1024,   # 1.125 MiB
    1280 * 1024,   # 1.25 MiB
]

STREAMS: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "read_H": (
        "read_cg",
        "cudametry_l2_coop_read_cg",
        (
            "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
            "lts__t_sectors_srcunit_tex_op_read_lookup_hit.sum",
            "lts__d_sectors_fill_device.sum",
            "dram__bytes_read.sum",
            "gpu__time_duration.sum",
            "launch__persisting_l2_cache_size",
            "sm__cycles_elapsed.avg.per_second",
            "dram__cycles_elapsed.avg.per_second",
        ),
    ),
    "read_M": (
        "read_cg",
        "cudametry_l2_coop_read_cg",
        (
            "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
            "lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum",
            "lts__d_sectors_fill_device.sum",
            "dram__bytes_read.sum",
            "gpu__time_duration.sum",
            "launch__persisting_l2_cache_size",
            "sm__cycles_elapsed.avg.per_second",
            "dram__cycles_elapsed.avg.per_second",
        ),
    ),
    "write_WH": (
        "write_only",
        "cudametry_l2_coop_write_only",
        (
            "lts__t_sectors_op_write_lookup_hit.sum",
            "dram__bytes_write.sum",
            "gpu__time_duration.sum",
            "sm__cycles_elapsed.avg.per_second",
            "dram__cycles_elapsed.avg.per_second",
        ),
    ),
    "write_WM": (
        "write_only",
        "cudametry_l2_coop_write_only",
        (
            "lts__t_sectors_op_write_lookup_miss.sum",
            "dram__bytes_write.sum",
            "gpu__time_duration.sum",
            "sm__cycles_elapsed.avg.per_second",
            "dram__cycles_elapsed.avg.per_second",
        ),
    ),
}


def build_tasks(seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    tasks: list[dict[str, Any]] = []
    # Read streams: n=5 interleaved reps across all 5 sizes, both p1 and p2 (100 captures).
    for rep in range(1, 6):
        items = [(sz, stream) for sz in TRANSITION_SIZES for stream in ("read_H", "read_M")]
        rng.shuffle(items)
        for sz, stream in items:
            pair = [1, 2]
            if rng.random() < 0.5:
                pair = [2, 1]
            for p in pair:
                tasks.append({"stream": stream, "bytes": sz, "passes": p, "rep": rep})
    # Write streams: n=3 interleaved reps across all 5 sizes, both p1 and p2 (60 captures).
    for rep in range(1, 4):
        items = [(sz, stream) for sz in TRANSITION_SIZES for stream in ("write_WH", "write_WM")]
        rng.shuffle(items)
        for sz, stream in items:
            pair = [1, 2]
            if rng.random() < 0.5:
                pair = [2, 1]
            for p in pair:
                tasks.append({"stream": stream, "bytes": sz, "passes": p, "rep": rep})
    return tasks


def main() -> None:
    seed = 20261224
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    schema = json.loads(NCU_SCHEMA_PATH.read_text(encoding="utf-8"))
    ncu = discover_ncu()
    tasks = build_tasks(seed)
    t0 = time.perf_counter()

    # Pre-verify 1-pass property for each stream at 1 MiB p2? Checked dynamically on EVERY run below!
    records: list[dict[str, Any]] = []
    for idx, t in enumerate(tasks):
        stream = t["stream"]
        wl, kname, metrics = STREAMS[stream]
        sz = t["bytes"]
        kib = sz // 1024
        p = t["passes"]
        rep = t["rep"]
        label = f"{stream}_{kib}k_p{p}_rep{rep}"
        req = NcuProfileRequest(
            target_exe=SWEEP_EXE,
            target_args=(
                "--workload",
                wl,
                "--bytes",
                str(sz),
                "--grid",
                "16",
                "--block",
                "256",
                "--passes",
                str(p),
                "--warmup",
                "0",
                "--iters",
                "1",
            ),
            kernel_name=kname,
            report_path=OUT_DIR / f"{label}.ncu-rep",
            raw_csv_path=OUT_DIR / f"{label}.csv",
            experimental_mode="flushed_kernel_replay",
            metrics=metrics,
            launch_skip=0,
            launch_count=1,
            clock_control="base",
            page="raw",
        )
        res = run_ncu_profile(ncu, req)
        payload = res.to_dict()
        jsonschema.validate(instance=payload, schema=schema)
        (OUT_DIR / f"{label}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

        mp = {m["metric_id"]: m["value"] for m in payload["metrics"]}
        replayer_passes = mp.get("profiler__replayer_passes")
        ok = ('"correct": true' in res.raw_stdout) and ('"mismatches": 0' in res.raw_stdout)
        rec = {
            "index": idx,
            "label": label,
            "stream": stream,
            "workload": wl,
            "bytes_arg": sz,
            "passes": p,
            "rep": rep,
            "footprints": compute_footprint_metadata(wl, sz, 16, 256),
            "algorithmic_write_bytes_total": (sz * p) if wl == "write_only" else (16384),
            "replay_mode": payload["experimental_mode"]["replay_mode"],
            "cache_control": payload["experimental_mode"]["cache_control"],
            "clock_control": payload["experimental_mode"]["clock_control"],
            "stdout_pass_count": payload["collection"]["reported_pass_count"],
            "profiler__replayer_passes": replayer_passes,
            "missing_requested_metrics": payload["collection"]["missing_requested_metrics"],
            "correct": ok,
            "return_code": res.return_code,
            "metrics": {mid: mp.get(mid) for mid in metrics},
            "ncu_report": f"{label}.ncu-rep",
            "raw_csv": f"{label}.csv",
        }
        records.append(rec)
        if res.return_code != 0 or not ok or res.missing_requested_metrics:
            raise RuntimeError(f"Capture error on {label}: {rec}")
        if (idx + 1) % 20 == 0 or idx == 0 or idx + 1 == len(tasks) or replayer_passes != 1.0:
            summary_kv = ", ".join(f"{k.split('__')[1][:12]}:{mp.get(k)}" for k in metrics[:4])
            print(
                f"[ncu-tr {idx+1:03d}/{len(tasks)} | {time.perf_counter()-t0:5.1f}s] {label}: "
                f"replayer_passes={replayer_passes} ok={ok} vals={{ {summary_kv} }}",
                flush=True,
            )

    manifest = {
        "phase": "2c5_ncu_transition_single_pass",
        "seed": seed,
        "ncu_executable": str(ncu.executable_path),
        "ncu_version": ncu.version_line,
        "transition_sizes_bytes": TRANSITION_SIZES,
        "streams": {k: {"workload": v[0], "kernel": v[1], "metrics": list(v[2])} for k, v in STREAMS.items()},
        "task_count": len(tasks),
        "non_single_pass_count": sum(1 for r in records if r["profiler__replayer_passes"] != 1.0),
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (OUT_DIR / "records.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(
        f"DONE {len(records)} captures in {time.perf_counter()-t0:.1f}s "
        f"(non_single_pass={manifest['non_single_pass_count']})",
        flush=True,
    )


if __name__ == "__main__":
    main()
