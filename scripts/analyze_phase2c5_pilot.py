"""Summarizes and plots Phase 2C.5 pilot results (unprofiled + NCU + barrier control)."""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from cudametry.profiler.sweep import (  # noqa: E402
    DIFFERENTIAL_METRIC_IDS,
    compute_footprint_metadata,
    compute_paired_differential,
    extract_metric_map,
)

PILOT_DIR = REPO_ROOT / "benchmarks" / "results" / "phase2c5_pilot"
COOP_SIZES = [262_144, 786_432, 1_048_576, 1_310_720]
COPY_ADD_BUF_SIZES = [262_144, 524_288, 786_432, 1_048_576, 1_310_720]


def load_ncu_metrics(path: Path) -> dict[str, float | None]:
    return extract_metric_map(json.loads(path.read_text(encoding="utf-8")))


def fmt_vals(vals: list[float | None], decimals: int = 0) -> str:
    parts = []
    for v in vals:
        if v is None:
            parts.append("NA")
        elif decimals == 0:
            parts.append(f"{v:,.0f}")
        else:
            parts.append(f"{v:,.{decimals}f}")
    return " / ".join(parts)


def analyze_barrier_ctrl() -> None:
    d = PILOT_DIR / "barrier_ctrl"
    print("=== BARRIER CONTROL (zero-data, 16 CTAs x 256 threads) ===")
    keys = [
        "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
        "l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum",
        "lts__t_sectors_srcunit_tex_op_read_lookup_hit.sum",
        "lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum",
        "lts__t_sectors_op_read_lookup_hit.sum",
        "lts__t_sectors_op_read_lookup_miss.sum",
        "lts__t_sectors_srcunit_gcc.sum",
        "lts__t_sectors_op_write_lookup_hit.sum",
        "lts__t_sectors_op_write_lookup_miss.sum",
        "lts__d_sectors_fill_device.sum",
        "dram__bytes_read.sum",
        "dram__bytes_write.sum",
        "gpu__time_duration.sum",
        "sm__cycles_elapsed.avg.per_second",
        "dram__cycles_elapsed.avg.per_second",
    ]
    p1 = [load_ncu_metrics(d / f"barrier_ctrl_16cta_p1_rep{r}.json") for r in (1, 2, 3)]
    p2 = [load_ncu_metrics(d / f"barrier_ctrl_16cta_p2_rep{r}.json") for r in (1, 2, 3)]
    for k in keys:
        v1 = [m.get(k) for m in p1]
        v2 = [m.get(k) for m in p2]
        df = [(b - a) if (a is not None and b is not None) else None for a, b in zip(v1, v2)]
        dec = 2 if "per_second" in k else 0
        print(f"  {k}: p1=[{fmt_vals(v1, dec)}]  p2=[{fmt_vals(v2, dec)}]  diff=[{fmt_vals(df, dec)}]")


def analyze_coop_workload(workload: str) -> list[dict[str, Any]]:
    d = PILOT_DIR / "ncu"
    print(f"\n=== NCU {workload.upper()} (16 CTAs x 256 threads, reps 1..3) ===")
    summary_rows: list[dict[str, Any]] = []
    for sz in COOP_SIZES:
        kib = sz // 1024
        fp = compute_footprint_metadata(workload, sz, 16, 256)
        uniq_r = fp["unique_read_sectors_32b"]
        uniq_w = fp["unique_write_sectors_32b"]
        p1 = [load_ncu_metrics(d / f"{workload}_{kib}k_p1_rep{r}.json") for r in (1, 2, 3)]
        p2 = [load_ncu_metrics(d / f"{workload}_{kib}k_p2_rep{r}.json") for r in (1, 2, 3)]
        diffs = [compute_paired_differential(a, b, DIFFERENTIAL_METRIC_IDS) for a, b in zip(p1, p2)]

        print(f"\n-- {workload} {kib} KiB (read_fp={fp['read_footprint_bytes']:,} B [{uniq_r:,} sec], write_fp={fp['write_footprint_bytes']:,} B [{uniq_w:,} sec], alloc={fp['total_allocated_bytes']:,} B) --")
        for k in (
            "l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum",
            "lts__t_sectors_srcunit_tex_op_read_lookup_hit.sum",
            "lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum",
            "lts__t_sectors_op_read_lookup_miss.sum",
            "lts__t_sectors_srcunit_gcc.sum",
            "lts__t_sectors_op_write_lookup_hit.sum",
            "lts__t_sectors_op_write_lookup_miss.sum",
            "lts__d_sectors_fill_device.sum",
            "dram__bytes_read.sum",
            "dram__bytes_write.sum",
            "gpu__time_duration.sum",
        ):
            v1 = [m.get(k) for m in p1]
            v2 = [m.get(k) for m in p2]
            df = [dm.get(k) for dm in diffs]
            print(f"  {k}: p1=[{fmt_vals(v1)}]  p2=[{fmt_vals(v2)}]  p2-p1=[{fmt_vals(df)}]")

        d_tex_rh = [dm["lts__t_sectors_srcunit_tex_op_read_lookup_hit.sum"] for dm in diffs]
        d_tex_rm = [dm["lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum"] for dm in diffs]
        d_dr = [dm["dram__bytes_read.sum"] for dm in diffs]
        d_dw = [dm["dram__bytes_write.sum"] for dm in diffs]
        d_fill = [dm["lts__d_sectors_fill_device.sum"] for dm in diffs]
        d_dur = [dm["gpu__time_duration.sum"] for dm in diffs]
        p1_dur = [m["gpu__time_duration.sum"] for m in p1]
        p2_dur = [m["gpu__time_duration.sum"] for m in p2]

        med_tex_rh = statistics.median([x for x in d_tex_rh if x is not None])
        med_tex_rm = statistics.median([x for x in d_tex_rm if x is not None])
        summary_rows.append(
            {
                "workload": workload,
                "size_bytes": sz,
                "size_kib": kib,
                "unique_read_sectors": uniq_r,
                "unique_write_sectors": uniq_w,
                "diff_tex_rh_med": med_tex_rh,
                "diff_tex_rm_med": med_tex_rm,
                "diff_tex_rh_pct": (100.0 * med_tex_rh / uniq_r) if uniq_r else None,
                "diff_tex_rm_pct": (100.0 * med_tex_rm / uniq_r) if uniq_r else None,
                "diff_dram_r_med": statistics.median([x for x in d_dr if x is not None]),
                "diff_dram_w_med": statistics.median([x for x in d_dw if x is not None]),
                "diff_fill_med": statistics.median([x for x in d_fill if x is not None]),
                "p1_dur_med_ns": statistics.median([x for x in p1_dur if x is not None]),
                "p2_dur_med_ns": statistics.median([x for x in p2_dur if x is not None]),
                "diff_dur_med_ns": statistics.median([x for x in d_dur if x is not None]),
                "diff_tex_rh_all": d_tex_rh,
                "diff_tex_rm_all": d_tex_rm,
                "diff_dram_r_all": d_dr,
                "diff_dram_w_all": d_dw,
            }
        )
    return summary_rows


def analyze_copy_add() -> None:
    d = PILOT_DIR / "ncu"
    print("\n=== NCU COPY_ADD (Phase 1 cudametry-runner.exe, reps 1..3) ===")
    for sz in COPY_ADD_BUF_SIZES:
        kib = sz // 1024
        fp = compute_footprint_metadata("copy_add", sz, 16, 256)
        runs = [load_ncu_metrics(d / f"copy_add_buf{kib}k_rep{r}.json") for r in (1, 2, 3)]
        print(f"\n-- copy_add buf={kib} KiB (read={fp['read_footprint_bytes']:,} B, write={fp['write_footprint_bytes']:,} B, total_alloc={fp['total_allocated_bytes']:,} B) --")
        for k in (
            "l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum",
            "lts__t_sectors_srcunit_tex_op_read_lookup_hit.sum",
            "lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum",
            "lts__t_sectors_op_read_lookup_miss.sum",
            "lts__t_sectors_op_write_lookup_hit.sum",
            "lts__t_sectors_op_write_lookup_miss.sum",
            "lts__d_sectors_fill_device.sum",
            "dram__bytes_read.sum",
            "dram__bytes_write.sum",
            "gpu__time_duration.sum",
        ):
            print(f"  {k}: [{fmt_vals([m.get(k) for m in runs])}]")


def analyze_unprofiled() -> None:
    recs = json.loads((PILOT_DIR / "unprofiled" / "summary_records.json").read_text(encoding="utf-8"))
    print("\n=== UNPROFILIED RANDOMIZED PAIRED SWEEP (5 reps, 10 warmup / 20 measured) ===")
    grouped: dict[tuple[str, int, int], list[dict[str, Any]]] = {}
    for r in recs:
        key = (r["workload"], r["bytes_arg"], r["passes"])
        grouped.setdefault(key, []).append(r)
    temps = [r["temp_before_c"] for r in recs if r["temp_before_c"] is not None]
    sm_clks = [r["sm_clk_before_mhz"] for r in recs if r["sm_clk_before_mhz"] is not None]
    print(f"  Total runs: {len(recs)} | temp range: {min(temps)}–{max(temps)} C | SM clock range (before): {min(sm_clks)}–{max(sm_clks)} MHz")
    for (wl, sz, p), items in sorted(grouped.items()):
        st_meds = [x["stream_elapsed_median_ns"] for x in items]
        hs_meds = [x["host_submit_median_ns"] for x in items]
        print(
            f"  {wl:12s} {sz//1024:5d}KiB p{p}: "
            f"stream_med=[{min(st_meds):.0f}..{statistics.median(st_meds):.0f}..{max(st_meds):.0f}] ns | "
            f"host_med={statistics.median(hs_meds):.0f} ns"
        )


def make_pilot_plot(read_rows: list[dict[str, Any]]) -> Path:
    out_png = PILOT_DIR / "read_cg_pilot_l2_transition.png"
    labels = [f"{r['size_kib']} KiB" if r["size_kib"] < 1024 else f"{r['size_kib']/1024:g} MiB" for r in read_rows]
    hits_pct = [r["diff_tex_rh_pct"] for r in read_rows]
    miss_pct = [r["diff_tex_rm_pct"] for r in read_rows]
    fill_pct = [100.0 * r["diff_fill_med"] / r["unique_read_sectors"] for r in read_rows]
    diff_dr_kib = [r["diff_dram_r_med"] / 1024.0 for r in read_rows]

    x = list(range(len(labels)))
    width = 0.25
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.8, 6.8), sharex=True, gridspec_kw={"height_ratios": [1.35, 1.0]})

    b1 = ax1.bar([i - width for i in x], hits_pct, width, label="Diff TEX L2 read hits (p2 - p1)")
    b2 = ax1.bar(x, miss_pct, width, label="Diff TEX L2 read misses (p2 - p1)")
    b3 = ax1.bar([i + width for i in x], fill_pct, width, color="#7f7f7f", hatch="//", label="Diff L2 device fills (p2 - p1, cross-check)")
    ax1.axhline(100.0, linestyle="--", linewidth=0.8, alpha=0.5)
    ax1.set_ylim(0, 128)
    ax1.set_ylabel("% of Unique 32 B Read Sectors")
    ax1.set_title(
        "Phase 2C.5 Pilot: Cooperative read_cg (16 CTAs, Flushed Kernel Replay, n=3 paired reps)\n"
        "Differential Pass 2 vs Pass 1 Control — NOT isolated Pass 2 counters"
    )
    ax1.legend(loc="upper center", ncol=3, fontsize=7.8, frameon=True)
    ax1.grid(axis="y", alpha=0.25)
    for bar in list(b1) + list(b2) + list(b3):
        h = bar.get_height()
        y_pos = max(h, 0.0)
        ax1.annotate(
            f"{h:.1f}%",
            xy=(bar.get_x() + bar.get_width() / 2, y_pos),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.0,
        )
    ax1.annotate(
        "Multi-pass replay caveat:\nhit + miss < L1_ld at 1 MiB\n(see checkpoint doc)",
        xy=(2 + 0.05, 63),
        xytext=(1.35, 86),
        arrowprops=dict(arrowstyle="->", lw=0.8, color="#444444"),
        fontsize=7.0,
        color="#333333",
        bbox=dict(boxstyle="round,pad=0.25", fc="#fff8e1", ec="#c8b060", lw=0.7),
    )

    ax2.bar(x, diff_dr_kib, width=0.42, color="#4a4a4a", label="Median diff DRAM read (KiB, p2 - p1)")
    ax2.set_ylim(0, 1560)
    ax2.set_ylabel("p2 - p1 DRAM Read (KiB)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_xlabel("Read Footprint (nominal GA107 L2 = 1 MiB; +16 KiB output buffer)")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper left", fontsize=8.0)
    for i, val in enumerate(diff_dr_kib):
        ax2.annotate(f"{val:,.1f} KiB", xy=(i, max(val, 0.0)), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.5)

    fig.tight_layout()
    fig.savefig(out_png, dpi=140)
    plt.close(fig)
    return out_png


def main() -> None:
    analyze_barrier_ctrl()
    read_rows = analyze_coop_workload("read_cg")
    write_rows = analyze_coop_workload("write_only")
    analyze_copy_add()
    analyze_unprofiled()
    out_png = make_pilot_plot(read_rows)
    summary_path = PILOT_DIR / "pilot_summary.json"
    summary_path.write_text(
        json.dumps({"read_cg": read_rows, "write_only": write_rows}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved plot: {out_png}")
    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()
