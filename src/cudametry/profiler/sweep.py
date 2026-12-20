"""Randomized sweep scheduling, footprint accounting, and differential analysis helpers."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

DIFFERENTIAL_METRIC_IDS: tuple[str, ...] = (
    "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_miss.sum",
    "lts__t_sectors_op_read_lookup_hit.sum",
    "lts__t_sectors_op_read_lookup_miss.sum",
    "lts__t_sectors_srcunit_tex_op_read_lookup_hit.sum",
    "lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum",
    "lts__t_sectors_srcunit_gcc.sum",
    "lts__t_sectors_op_write_lookup_hit.sum",
    "lts__t_sectors_op_write_lookup_miss.sum",
    "lts__d_sectors_fill_device.sum",
    "dram__bytes_read.sum",
    "dram__bytes_write.sum",
    "gpu__time_duration.sum",
)


@dataclass(frozen=True)
class SweepTask:
    workload: str  # barrier_ctrl | read_cg | write_only | copy_add
    bytes_arg: int  # buffer size N (0 for barrier_ctrl; bytes_per_buffer for copy_add)
    passes: int
    rep: int
    grid_x: int = 16
    block_x: int = 256
    tag: str = ""

    @property
    def label(self) -> str:
        if self.tag:
            return self.tag
        if self.workload == "barrier_ctrl":
            return f"barrier_ctrl_p{self.passes}_rep{self.rep}"
        size_k = self.bytes_arg // 1024
        if self.workload == "copy_add":
            return f"copy_add_buf{size_k}k_rep{self.rep}"
        return f"{self.workload}_{size_k}k_p{self.passes}_rep{self.rep}"


def compute_footprint_metadata(
    workload: str,
    bytes_arg: int,
    grid_x: int = 16,
    block_x: int = 256,
) -> dict[str, int]:
    """Computes explicit read/write/allocated/touched footprints and 32 B sector counts."""
    out_bytes = grid_x * block_x * 4
    if workload == "barrier_ctrl":
        read_b = 0
        write_b = out_bytes
    elif workload == "read_cg":
        read_b = bytes_arg
        write_b = out_bytes
    elif workload == "write_only":
        read_b = 0
        write_b = bytes_arg
    elif workload == "copy_add":
        # Phase 1 cudametry-runner allocates src (bytes_arg) and dst (bytes_arg).
        read_b = bytes_arg
        write_b = bytes_arg
    else:
        raise ValueError(f"Unsupported workload: {workload!r}")

    total_b = read_b + write_b
    return {
        "read_footprint_bytes": read_b,
        "write_footprint_bytes": write_b,
        "total_allocated_bytes": total_b,
        "total_touched_bytes": total_b,
        "unique_read_sectors_32b": (read_b + 31) // 32,
        "unique_write_sectors_32b": (write_b + 31) // 32,
    }


def build_randomized_paired_schedule(
    workloads_and_sizes: list[tuple[str, int]],
    reps: int,
    seed: int,
    grid_x: int = 16,
    block_x: int = 256,
) -> list[SweepTask]:
    """Builds a deterministic randomized schedule keeping paired (p1, p2) together per rep.

    Within each replicate:
    - The order of (workload, bytes_arg) pairs is shuffled.
    - For two-pass cooperative workloads (barrier_ctrl, read_cg, write_only), the execution order
      of (p1, p2) vs (p2, p1) is also randomized to reduce directional drift bias.
    - For Phase 1 copy_add (single-pass runner kernel), one task is emitted per replicate.
    """
    if reps < 1:
        raise ValueError("reps must be >= 1")
    rng = random.Random(seed)
    schedule: list[SweepTask] = []
    for rep in range(1, reps + 1):
        items = list(workloads_and_sizes)
        rng.shuffle(items)
        for workload, bytes_arg in items:
            if workload == "copy_add":
                schedule.append(
                    SweepTask(
                        workload=workload,
                        bytes_arg=bytes_arg,
                        passes=1,
                        rep=rep,
                        grid_x=0,
                        block_x=block_x,
                    )
                )
            else:
                pair = [1, 2]
                if rng.random() < 0.5:
                    pair = [2, 1]
                for p in pair:
                    schedule.append(
                        SweepTask(
                            workload=workload,
                            bytes_arg=bytes_arg,
                            passes=p,
                            rep=rep,
                            grid_x=grid_x,
                            block_x=block_x,
                        )
                    )
    return schedule


def extract_metric_map(payload: dict[str, Any]) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for m in payload.get("metrics", []):
        val = m.get("value")
        out[m["metric_id"]] = float(val) if val is not None else None
    return out


def compute_paired_differential(
    p1_metrics: dict[str, float | None],
    p2_metrics: dict[str, float | None],
    metric_ids: tuple[str, ...] = DIFFERENTIAL_METRIC_IDS,
) -> dict[str, float | None]:
    """Returns p2 - p1 per metric; preserves None whenever either side is unavailable."""
    diff: dict[str, float | None] = {}
    for mid in metric_ids:
        v1 = p1_metrics.get(mid)
        v2 = p2_metrics.get(mid)
        if v1 is None or v2 is None:
            diff[mid] = None
        else:
            diff[mid] = v2 - v1
    return diff
