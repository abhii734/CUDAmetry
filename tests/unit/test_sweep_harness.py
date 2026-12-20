"""Unit tests for Phase 2C.5 randomized sweep harness helpers."""

from __future__ import annotations

import pytest

from cudametry.profiler.sweep import (
    build_randomized_paired_schedule,
    compute_footprint_metadata,
    compute_paired_differential,
    extract_metric_map,
)


def test_footprint_metadata_distinguishes_all_workloads() -> None:
    b = compute_footprint_metadata("barrier_ctrl", 0, grid_x=16, block_x=256)
    assert b["read_footprint_bytes"] == 0
    assert b["write_footprint_bytes"] == 16384
    assert b["total_allocated_bytes"] == 16384
    assert b["unique_read_sectors_32b"] == 0
    assert b["unique_write_sectors_32b"] == 512

    r = compute_footprint_metadata("read_cg", 262144, grid_x=16, block_x=256)
    assert r["read_footprint_bytes"] == 262144
    assert r["write_footprint_bytes"] == 16384
    assert r["total_allocated_bytes"] == 278528
    assert r["unique_read_sectors_32b"] == 8192

    w = compute_footprint_metadata("write_only", 262144, grid_x=16, block_x=256)
    assert w["read_footprint_bytes"] == 0
    assert w["write_footprint_bytes"] == 262144
    assert w["total_allocated_bytes"] == 262144
    assert w["unique_write_sectors_32b"] == 8192

    c = compute_footprint_metadata("copy_add", 262144, grid_x=0, block_x=256)
    assert c["read_footprint_bytes"] == 262144
    assert c["write_footprint_bytes"] == 262144
    assert c["total_allocated_bytes"] == 524288
    assert c["unique_read_sectors_32b"] == 8192
    assert c["unique_write_sectors_32b"] == 8192


def test_footprint_metadata_rejects_unknown_workload() -> None:
    with pytest.raises(ValueError, match="Unsupported workload"):
        compute_footprint_metadata("unknown", 1024)


def test_randomized_paired_schedule_is_deterministic_and_complete() -> None:
    items = [
        ("barrier_ctrl", 0),
        ("read_cg", 262144),
        ("write_only", 262144),
        ("copy_add", 262144),
    ]
    s1 = build_randomized_paired_schedule(items, reps=3, seed=42)
    s2 = build_randomized_paired_schedule(items, reps=3, seed=42)
    assert [t.label for t in s1] == [t.label for t in s2]
    # 3 two-pass workloads * 2 + 1 single-pass copy_add = 7 tasks/rep * 3 reps = 21 tasks.
    assert len(s1) == 21
    for rep in (1, 2, 3):
        rep_tasks = [t for t in s1 if t.rep == rep]
        assert len(rep_tasks) == 7
        assert sum(1 for t in rep_tasks if t.workload == "read_cg") == 2
        assert {t.passes for t in rep_tasks if t.workload == "read_cg"} == {1, 2}
        assert sum(1 for t in rep_tasks if t.workload == "copy_add") == 1


def test_compute_paired_differential_preserves_missing_as_none() -> None:
    p1 = extract_metric_map(
        {
            "metrics": [
                {"metric_id": "dram__bytes_read.sum", "value": 268160},
                {"metric_id": "lts__t_sectors_srcunit_tex_op_read_lookup_hit.sum", "value": 16},
                {"metric_id": "lts__d_sectors_fill_device.sum", "value": None},
            ]
        }
    )
    p2 = extract_metric_map(
        {
            "metrics": [
                {"metric_id": "dram__bytes_read.sum", "value": 268288},
                {"metric_id": "lts__t_sectors_srcunit_tex_op_read_lookup_hit.sum", "value": 8232},
                {"metric_id": "lts__d_sectors_fill_device.sum", "value": 8381},
            ]
        }
    )
    diff = compute_paired_differential(
        p1,
        p2,
        (
            "dram__bytes_read.sum",
            "lts__t_sectors_srcunit_tex_op_read_lookup_hit.sum",
            "lts__d_sectors_fill_device.sum",
            "missing_metric",
        ),
    )
    assert diff["dram__bytes_read.sum"] == 128.0
    assert diff["lts__t_sectors_srcunit_tex_op_read_lookup_hit.sum"] == 8216.0
    assert diff["lts__d_sectors_fill_device.sum"] is None
    assert diff["missing_metric"] is None
