"""Analyzes and plots Phase 2C.5 Part A (full unprofiled sweep) and Part B/C (single-pass NCU transition)."""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
BASE_DIR = REPO_ROOT / "benchmarks" / "results" / "phase2c5_full"
UNPROF_DIR = BASE_DIR / "unprofiled"
NCU_DIR = BASE_DIR / "ncu_transition"
PLOT_DIR = BASE_DIR / "plots"


def size_label(b: int) -> str:
    if b == 0:
        return "0"
    kib = b / 1024.0
    if kib < 1024.0:
        return f"{kib:g}K"
    mib = kib / 1024.0
    return f"{mib:g}M"


def summarize_unprofiled() -> dict[str, Any]:
    records = json.loads((UNPROF_DIR / "summary_records.json").read_text(encoding="utf-8"))
    manifest = json.loads((UNPROF_DIR / "manifest.json").read_text(encoding="utf-8"))
    grouped: dict[tuple[str, int, int], list[dict[str, Any]]] = {}
    for r in records:
        grouped.setdefault((r["workload"], r["bytes_arg"], r["passes"]), []).append(r)

    summary: list[dict[str, Any]] = []
    for (wl, sz, p), items in sorted(grouped.items()):
        st_meds = [x["stream_elapsed"]["median"] for x in items]
        hs_meds = [x["host_submit"]["median"] for x in items]
        e2e_meds = [x["end_to_end"]["median"] for x in items]
        temps_b = [x["telemetry_before"].get("temperature_c") for x in items if x["telemetry_before"].get("temperature_c") is not None]
        temps_a = [x["telemetry_after"].get("temperature_c") for x in items if x["telemetry_after"].get("temperature_c") is not None]
        sm_b = [x["telemetry_before"].get("sm_clock_mhz") for x in items if x["telemetry_before"].get("sm_clock_mhz") is not None]
        mem_b = [x["telemetry_before"].get("memory_clock_mhz") for x in items if x["telemetry_before"].get("memory_clock_mhz") is not None]
        fp = items[0]["footprints"]
        summary.append(
            {
                "workload": wl,
                "bytes_arg": sz,
                "size_label": size_label(sz),
                "passes": p,
                "reps": len(items),
                "footprints": fp,
                "stream_elapsed_med_ns": statistics.median(st_meds),
                "stream_elapsed_min_ns": min(st_meds),
                "stream_elapsed_max_ns": max(st_meds),
                "host_submit_med_ns": statistics.median(hs_meds),
                "end_to_end_med_ns": statistics.median(e2e_meds),
                "temp_range_c": [min(temps_b + temps_a), max(temps_b + temps_a)] if (temps_b or temps_a) else None,
                "sm_clk_before_range_mhz": [min(sm_b), max(sm_b)] if sm_b else None,
                "mem_clk_before_range_mhz": [min(mem_b), max(mem_b)] if mem_b else None,
                "alg_eff_gbps_stream": (
                    (p * (fp["read_footprint_bytes"] + fp["write_footprint_bytes"])) / statistics.median(st_meds)
                    if wl in ("read_cg", "write_only", "copy_add") and sz > 0
                    else None
                ),
            }
        )

    # Note exact alg bytes for read_cg excludes tiny 16 KiB out write when reporting read-only rate?
    # Keep total (read_fp + write_fp) explicit above, AND compute pure buffer-pass rate separately.
    for row in summary:
        if row["workload"] == "read_cg":
            row["alg_read_bytes_per_sec_gbps"] = (row["passes"] * row["bytes_arg"]) / row["stream_elapsed_med_ns"]
        elif row["workload"] == "write_only":
            row["alg_write_bytes_per_sec_gbps"] = (row["passes"] * row["bytes_arg"]) / row["stream_elapsed_med_ns"]
        elif row["workload"] == "copy_add":
            row["alg_copy_add_bytes_per_sec_gbps"] = (2 * row["bytes_arg"]) / row["stream_elapsed_med_ns"]

    all_temps = [
        x["telemetry_before"].get("temperature_c")
        for x in records
        if x["telemetry_before"].get("temperature_c") is not None
    ] + [
        x["telemetry_after"].get("temperature_c")
        for x in records
        if x["telemetry_after"].get("temperature_c") is not None
    ]
    all_sm_b = [
        x["telemetry_before"].get("sm_clock_mhz")
        for x in records
        if x["telemetry_before"].get("sm_clock_mhz") is not None
    ]
    low_sm = [
        {"index": x["index"], "label": x["label"], "sm_before": x["telemetry_before"].get("sm_clock_mhz"), "stream_med_ns": x["stream_elapsed"]["median"]}
        for x in records
        if (x["telemetry_before"].get("sm_clock_mhz") or 0) < 1400
    ]

    out = {
        "total_runs": len(records),
        "all_correct": all(r["correct"] for r in records),
        "temp_range_c": [min(all_temps), max(all_temps)] if all_temps else None,
        "sm_before_range_mhz": [min(all_sm_b), max(all_sm_b)] if all_sm_b else None,
        "low_clock_runs_before_1400mhz": low_sm,
        "precondition": manifest["precondition"],
        "summary": summary,
    }
    (BASE_DIR / "unprofiled_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== UNPROFILED FULL SWEEP SUMMARY ===")
    print(f"Runs: {len(records)} | all_correct={out['all_correct']} | temp={out['temp_range_c']} C | SM_before={out['sm_before_range_mhz']} MHz | low_sm_count={len(low_sm)}")
    for row in summary:
        wl = row["workload"]
        rate = row.get("alg_read_bytes_per_sec_gbps") or row.get("alg_write_bytes_per_sec_gbps") or row.get("alg_copy_add_bytes_per_sec_gbps") or 0.0
        print(
            f"  {wl:12s} {row['size_label']:>6s} p{row['passes']}: "
            f"stream={row['stream_elapsed_med_ns']:11,.0f} ns [{row['stream_elapsed_min_ns']:,.0f}..{row['stream_elapsed_max_ns']:,.0f}] | "
            f"host={row['host_submit_med_ns']:7,.0f} | e2e={row['end_to_end_med_ns']:11,.0f} | alg={rate:6.2f} GB/s"
        )
    return out


def summarize_ncu_transition() -> dict[str, Any]:
    records = json.loads((NCU_DIR / "records.json").read_text(encoding="utf-8"))
    manifest = json.loads((NCU_DIR / "manifest.json").read_text(encoding="utf-8"))
    non_1pass = [r["label"] for r in records if r["profiler__replayer_passes"] != 1.0]
    print("\n=== NCU SINGLE-PASS TRANSITION VALIDATION ===")
    print(f"Total captures: {len(records)} | non_single_pass={len(non_1pass)} {non_1pass}")

    # Organize by (stream, bytes_arg, passes) -> list of records
    grp: dict[tuple[str, int, int], list[dict[str, Any]]] = {}
    for r in records:
        grp.setdefault((r["stream"], r["bytes_arg"], r["passes"]), []).append(r)

    read_out: list[dict[str, Any]] = []
    for sz in manifest["transition_sizes_bytes"]:
        kib = sz // 1024
        uniq_r = sz // 32
        row: dict[str, Any] = {"bytes_arg": sz, "size_kib": kib, "unique_read_sectors": uniq_r}
        print(f"\n-- read_cg {kib} KiB ({uniq_r:,} unique 32 B sectors) --")
        for stream, key_metric in (
            ("read_H", "lts__t_sectors_srcunit_tex_op_read_lookup_hit.sum"),
            ("read_M", "lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum"),
        ):
            p1 = sorted(grp[(stream, sz, 1)], key=lambda x: x["rep"])
            p2 = sorted(grp[(stream, sz, 2)], key=lambda x: x["rep"])
            p1_v = [x["metrics"][key_metric] for x in p1]
            p2_v = [x["metrics"][key_metric] for x in p2]
            p1_l1 = [x["metrics"]["l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum"] for x in p1]
            p2_l1 = [x["metrics"]["l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum"] for x in p2]
            p1_fd = [x["metrics"]["lts__d_sectors_fill_device.sum"] for x in p1]
            p2_fd = [x["metrics"]["lts__d_sectors_fill_device.sum"] for x in p2]
            p1_dr = [x["metrics"]["dram__bytes_read.sum"] for x in p1]
            p2_dr = [x["metrics"]["dram__bytes_read.sum"] for x in p2]
            p1_dur = [x["metrics"]["gpu__time_duration.sum"] for x in p1]
            p2_dur = [x["metrics"]["gpu__time_duration.sum"] for x in p2]

            # Same-pass coherence check per capture!
            if stream == "read_H":
                # In a single pass with zero background traffic, TEX_rh + fill_dev - p1_baseline_non_tex ~ L1_ld.
                # Specifically report L1_ld - TEX_rh (implied misses + polling diff) vs fill_dev!
                p2_implied_miss = [l1 - h for l1, h in zip(p2_l1, p2_v)]
                coh_note = [fd - imp for fd, imp in zip(p2_fd, p2_implied_miss)]
                row["H"] = {
                    "p1_tex_rh": p1_v, "p2_tex_rh": p2_v,
                    "diff_tex_rh": [b - a for a, b in zip(p1_v, p2_v)],
                    "p2_l1_minus_rh": p2_implied_miss,
                    "p2_fill_dev": p2_fd,
                    "p1_fill_dev": p1_fd,
                    "diff_fill_dev": [b - a for a, b in zip(p1_fd, p2_fd)],
                    "p1_dram_r": p1_dr, "p2_dram_r": p2_dr,
                    "diff_dram_r": [b - a for a, b in zip(p1_dr, p2_dr)],
                    "p2_fill_minus_implied_miss": coh_note,
                    "p1_dur": p1_dur, "p2_dur": p2_dur,
                }
                print(
                    f"  Stream H (1-pass): p1_rh={p1_v} | p2_rh={p2_v} | diff_rh={[b-a for a,b in zip(p1_v,p2_v)]}\n"
                    f"    p2 (L1_ld - rh)={p2_implied_miss} | p2_fill={p2_fd} | (fill - (L1_ld - rh))={coh_note}\n"
                    f"    diff_dr={[b-a for a,b in zip(p1_dr,p2_dr)]}"
                )
            else:
                p2_implied_hit = [l1 - m for l1, m in zip(p2_l1, p2_v)]
                coh_note = [fd - m for fd, m in zip(p2_fd, p2_v)]
                row["M"] = {
                    "p1_tex_rm": p1_v, "p2_tex_rm": p2_v,
                    "diff_tex_rm": [b - a for a, b in zip(p1_v, p2_v)],
                    "p2_l1_minus_rm": p2_implied_hit,
                    "p2_fill_dev": p2_fd,
                    "p1_fill_dev": p1_fd,
                    "diff_fill_dev": [b - a for a, b in zip(p1_fd, p2_fd)],
                    "p1_dram_r": p1_dr, "p2_dram_r": p2_dr,
                    "diff_dram_r": [b - a for a, b in zip(p1_dr, p2_dr)],
                    "p2_fill_minus_rm": coh_note,
                    "p1_dur": p1_dur, "p2_dur": p2_dur,
                }
                print(
                    f"  Stream M (1-pass): p1_rm={p1_v} | p2_rm={p2_v} | diff_rm={[b-a for a,b in zip(p1_v,p2_v)]}\n"
                    f"    p2 (L1_ld - rm)={p2_implied_hit} | p2_fill={p2_fd} | (fill - rm)={coh_note}\n"
                    f"    diff_dr={[b-a for a,b in zip(p1_dr,p2_dr)]}"
                )
        read_out.append(row)

    write_out: list[dict[str, Any]] = []
    print("\n-- write_only (Part C: total algorithmic write accounting across ALL passes) --")
    for sz in manifest["transition_sizes_bytes"]:
        kib = sz // 1024
        wh_p1 = sorted(grp[("write_WH", sz, 1)], key=lambda x: x["rep"])
        wh_p2 = sorted(grp[("write_WH", sz, 2)], key=lambda x: x["rep"])
        wm_p1 = sorted(grp[("write_WM", sz, 1)], key=lambda x: x["rep"])
        wm_p2 = sorted(grp[("write_WM", sz, 2)], key=lambda x: x["rep"])
        # Combine dram_w across all 6 single-pass captures per (sz, passes) as separate evidence streams
        dw_p1_wh = [x["metrics"]["dram__bytes_write.sum"] for x in wh_p1]
        dw_p2_wh = [x["metrics"]["dram__bytes_write.sum"] for x in wh_p2]
        dw_p1_wm = [x["metrics"]["dram__bytes_write.sum"] for x in wm_p1]
        dw_p2_wm = [x["metrics"]["dram__bytes_write.sum"] for x in wm_p2]
        alg_p1 = sz
        alg_p2 = sz * 2
        row = {
            "bytes_arg": sz,
            "size_kib": kib,
            "alg_write_p1_bytes": alg_p1,
            "alg_write_p2_bytes": alg_p2,
            "p1_l2_wh": [x["metrics"]["lts__t_sectors_op_write_lookup_hit.sum"] for x in wh_p1],
            "p2_l2_wh": [x["metrics"]["lts__t_sectors_op_write_lookup_hit.sum"] for x in wh_p2],
            "p1_l2_wm": [x["metrics"]["lts__t_sectors_op_write_lookup_miss.sum"] for x in wm_p1],
            "p2_l2_wm": [x["metrics"]["lts__t_sectors_op_write_lookup_miss.sum"] for x in wm_p2],
            "p1_dram_w_all": dw_p1_wh + dw_p1_wm,
            "p2_dram_w_all": dw_p2_wh + dw_p2_wm,
            "p1_dram_w_to_alg_ratio_med": statistics.median(dw_p1_wh + dw_p1_wm) / alg_p1,
            "p2_dram_w_to_alg_ratio_med": statistics.median(dw_p2_wh + dw_p2_wm) / alg_p2,
            "p1_dur_wh": [x["metrics"]["gpu__time_duration.sum"] for x in wh_p1],
            "p2_dur_wh": [x["metrics"]["gpu__time_duration.sum"] for x in wh_p2],
        }
        write_out.append(row)
        print(
            f"  write_only {kib} KiB: p1 alg={alg_p1:,} B, med_dw={statistics.median(row['p1_dram_w_all']):,.0f} B "
            f"(ratio={row['p1_dram_w_to_alg_ratio_med']:.3f}) | "
            f"p2 alg={alg_p2:,} B, med_dw={statistics.median(row['p2_dram_w_all']):,.0f} B "
            f"(ratio={row['p2_dram_w_to_alg_ratio_med']:.3f}) | L2_wh p1={row['p1_l2_wh']} p2={row['p2_l2_wh']} | L2_wm p1={row['p1_l2_wm']} p2={row['p2_l2_wm']}"
        )

    out = {"non_single_pass": non_1pass, "read_cg": read_out, "write_only": write_out}
    (BASE_DIR / "ncu_transition_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def make_plots(unprof: dict[str, Any], ncu: dict[str, Any]) -> None:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    # 1. Unprofiled working-set sweep plotted against TOTAL TOUCHED FOOTPRINT (read_fp + write_fp),
    # with repetition-level min-max error bars so local spikes are visible rather than hidden.
    unprof_recs = json.loads((UNPROF_DIR / "summary_records.json").read_text(encoding="utf-8"))
    rows = unprof["summary"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.2, 7.8), sharex=True)
    series = [
        ("read_cg", 1, "read_cg p1 (alg N/t; touched=N+16K)", "o-"),
        ("read_cg", 2, "read_cg p2 (alg 2N/t; touched=N+16K)", "s--"),
        ("write_only", 1, "write_only p1 (alg N/t; touched=N)", "^-"),
        ("write_only", 2, "write_only p2 (alg 2N/t; touched=N)", "v--"),
        ("copy_add", 1, "copy_add p1 (alg 2N/t; touched=2N)", "D-"),
    ]
    for wl, p, label, style in series:
        pts = sorted(
            [r for r in rows if r["workload"] == wl and r["passes"] == p],
            key=lambda x: x["footprints"]["total_touched_bytes"],
        )
        xs = [r["footprints"]["total_touched_bytes"] / 1024.0 for r in pts]
        ys_rate = []
        yerr_lo = []
        yerr_hi = []
        ys_us = []
        us_lo = []
        us_hi = []
        for r in pts:
            alg_bytes = (2 * r["bytes_arg"]) if wl == "copy_add" else (p * r["bytes_arg"])
            rep_st = [
                rec["stream_elapsed"]["median"]
                for rec in unprof_recs
                if rec["workload"] == wl and rec["bytes_arg"] == r["bytes_arg"] and rec["passes"] == p
            ]
            rep_rates = [alg_bytes / s for s in rep_st]
            med_r = statistics.median(rep_rates)
            med_u = statistics.median(rep_st) / 1000.0
            ys_rate.append(med_r)
            yerr_lo.append(max(0.0, med_r - min(rep_rates)))
            yerr_hi.append(max(0.0, max(rep_rates) - med_r))
            ys_us.append(med_u)
            us_lo.append(max(0.0, med_u - min(rep_st) / 1000.0))
            us_hi.append(max(0.0, max(rep_st) / 1000.0 - med_u))
        ax1.errorbar(
            xs, ys_rate, yerr=[yerr_lo, yerr_hi], fmt=style, label=label,
            markersize=4.2, lw=1.3, capsize=2.2, elinewidth=0.8, alpha=0.92,
        )
        ax2.errorbar(
            xs, ys_us, yerr=[us_lo, us_hi], fmt=style, label=label,
            markersize=4.2, lw=1.3, capsize=2.2, elinewidth=0.8, alpha=0.92,
        )

    for ax in (ax1, ax2):
        ax.set_xscale("log", base=2)
        ax.axvline(1024.0, color="#c62828", linestyle=":", lw=1.3, label="Nominal L2 (1 MiB touched)")
        ax.grid(True, which="both", alpha=0.22)
    ax1.set_ylim(0, 152)
    ax1.set_ylabel("Algorithmic Rate (GB/s, decimal)")
    ax1.set_title(
        "Phase 2C.5 Unprofiled Working-Set Sweep vs Total Touched Footprint (n=5 reps, min–max bars)\n"
        "SM clocks 1455–1860 MHz (not fixed); algorithmic traffic (2N for p2) ≠ unique touched footprint"
    )
    ax1.legend(loc="upper left", ncol=3, fontsize=7.4)
    ax2.set_yscale("log")
    ax2.set_ylabel("stream_elapsed (µs, log; median & min–max)")
    ax2.set_xlabel("Total Unique Touched Footprint (read_fp + write_fp, KiB, log2)")
    ticks = [64, 128, 256, 512, 768, 1024, 1280, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288]
    ax2.set_xticks(ticks)
    ax2.set_xticklabels([size_label(t * 1024) for t in ticks], rotation=35, ha="right", fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "unprofiled_working_set_sweep.png", dpi=140)
    plt.close(fig)

    # 2. Single-pass NCU transition distribution plot (768K -> 1.25M): Stream H vs Stream M (NEVER summed as one execution!).
    rrows = ncu["read_cg"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.4, 7.2), sharex=True)
    x_pos = np.arange(len(rrows))
    rng = np.random.default_rng(7)
    labels = [f"{r['size_kib']} KiB" if r["size_kib"] < 1024 else f"{r['size_kib']/1024:g} MiB" for r in rrows]

    for i, r in enumerate(rrows):
        uniq = r["unique_read_sectors"]
        rh_pct = [100.0 * v / uniq for v in r["H"]["diff_tex_rh"]]
        rm_pct = [100.0 * v / uniq for v in r["M"]["diff_tex_rm"]]
        fd_h_pct = [100.0 * v / uniq for v in r["H"]["diff_fill_dev"]]
        fd_m_pct = [100.0 * v / uniq for v in r["M"]["diff_fill_dev"]]
        ax1.scatter(np.full(len(rh_pct), i - 0.16) + rng.uniform(-0.03, 0.03, len(rh_pct)), rh_pct, color="#1565c0", s=42, zorder=3, label="Stream H: p2-p1 TEX_rh (%)" if i == 0 else None)
        ax1.scatter(np.full(len(rm_pct), i + 0.16) + rng.uniform(-0.03, 0.03, len(rm_pct)), rm_pct, color="#ef6c00", marker="^", s=45, zorder=3, label="Stream M: p2-p1 TEX_rm (%)" if i == 0 else None)
        ax1.plot([i - 0.24, i - 0.08], [statistics.median(rh_pct)] * 2, color="#0d47a1", lw=2.2)
        ax1.plot([i + 0.08, i + 0.24], [statistics.median(rm_pct)] * 2, color="#e65100", lw=2.2)

        ax2.scatter(np.full(len(fd_h_pct), i - 0.16) + rng.uniform(-0.03, 0.03, len(fd_h_pct)), fd_h_pct, color="#1565c0", alpha=0.8, s=36, label="Stream H: p2-p1 fill_dev (%)" if i == 0 else None)
        ax2.scatter(np.full(len(fd_m_pct), i + 0.16) + rng.uniform(-0.03, 0.03, len(fd_m_pct)), fd_m_pct, color="#ef6c00", marker="^", alpha=0.8, s=36, label="Stream M: p2-p1 fill_dev (%)" if i == 0 else None)
        ax2.plot([i - 0.24, i - 0.08], [statistics.median(fd_h_pct)] * 2, color="#0d47a1", lw=2.2)
        ax2.plot([i + 0.08, i + 0.24], [statistics.median(fd_m_pct)] * 2, color="#e65100", lw=2.2)

    ax1.axhline(100.0, linestyle="--", lw=0.8, alpha=0.5)
    ax1.set_ylim(-8, 118)
    ax1.set_ylabel("p2 - p1 (% of Unique 32 B Sectors)")
    ax1.set_title("Phase 2C.5 Single-Pass NCU Transition Study (16 CTAs, Flushed Replay, base clock, n=5/stream)\nIndependent 1-pass streams — Stream H and Stream M are NOT simultaneous captures")
    ax1.legend(loc="center left", fontsize=8.0)
    ax1.grid(axis="y", alpha=0.25)

    ax2.axhline(100.0, linestyle="--", lw=0.8, alpha=0.5)
    ax2.set_ylim(-8, 125)
    ax2.set_ylabel("p2 - p1 fill_dev (% of Unique Sectors)")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(labels)
    ax2.set_xlabel("read_cg Read Footprint (nominal L2 = 1 MiB; +16 KiB out; default ctx persisting limit = 192 KiB, window=0)")
    ax2.legend(loc="upper left", fontsize=8.0)
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(PLOT_DIR / "ncu_single_pass_transition.png", dpi=140)
    plt.close(fig)

    # 3. Write-only DRAM write traffic vs TOTAL algorithmic writes across all passes (Part C).
    wrows = ncu["write_only"]
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    wx = np.arange(len(wrows))
    wlabels = [f"{r['size_kib']} KiB" if r["size_kib"] < 1024 else f"{r['size_kib']/1024:g} MiB" for r in wrows]
    p1_ratios = [r["p1_dram_w_to_alg_ratio_med"] for r in wrows]
    p2_ratios = [r["p2_dram_w_to_alg_ratio_med"] for r in wrows]
    ax.bar(wx - 0.18, p1_ratios, width=0.34, label="p1: dram_w / (1 × write_fp)")
    ax.bar(wx + 0.18, p2_ratios, width=0.34, label="p2: dram_w / (2 × write_fp)")
    for i, r in enumerate(wrows):
        all1 = [v / r["alg_write_p1_bytes"] for v in r["p1_dram_w_all"]]
        all2 = [v / r["alg_write_p2_bytes"] for v in r["p2_dram_w_all"]]
        ax.scatter(np.full(len(all1), i - 0.18), all1, color="#111111", s=18, zorder=4)
        ax.scatter(np.full(len(all2), i + 0.18), all2, color="#111111", s=18, zorder=4)
    ax.axhline(1.0, linestyle="--", color="#c62828", lw=1.0, label="1.0× total algorithmic writes")
    ax.set_ylim(0, 1.35)
    ax.set_xticks(wx)
    ax.set_xticklabels(wlabels)
    ax.set_xlabel("write_only Buffer Footprint N (passes=1 writes N; passes=2 writes 2N)")
    ax.set_ylabel("Measured dram__bytes_write / Total Algorithmic Writes")
    ax.set_title("Phase 2C.5 Part C: write_only DRAM Write Traffic vs Total Algorithmic Writes (n=6 captures/point)\nNot '2× write amplification': p2 writes 2N logical bytes across two passes")
    ax.legend(loc="lower right", fontsize=8.0)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "write_only_alg_write_ratio.png", dpi=140)
    plt.close(fig)

    # 4. Per-repetition timing medians (3-way separation: host_submit, stream_elapsed, end_to_end)
    # with median bar and min-max whiskers across n=5 reps.
    sel_sizes = [64*1024, 256*1024, 768*1024, 896*1024, 1024*1024, 1152*1024, 1280*1024, 4*1024*1024, 64*1024*1024, 256*1024*1024]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.2, 7.0), sharex=True)
    x_i = np.arange(len(sel_sizes))
    for ax, p, title in (
        (ax1, 1, "read_cg p1 (1 pass): per-rep medians, median bar & min–max whiskers (n=5)"),
        (ax2, 2, "read_cg p2 (2 passes): per-rep medians, median bar & min–max whiskers (n=5)"),
    ):
        for offset, metric, color, lbl in (
            (-0.22, "host_submit", "#1976d2", "host_submit"),
            (0.0, "stream_elapsed", "#388e3c", "stream_elapsed"),
            (0.22, "end_to_end", "#d32f2f", "end_to_end"),
        ):
            for i, sz in enumerate(sel_sizes):
                vals = [r[metric]["median"] / 1000.0 for r in unprof_recs if r["workload"] == "read_cg" and r["bytes_arg"] == sz and r["passes"] == p]
                ax.plot([i + offset, i + offset], [min(vals), max(vals)], color=color, lw=1.1, alpha=0.65)
                ax.scatter(np.full(len(vals), i + offset), vals, color=color, s=22, alpha=0.85, zorder=3, label=lbl if i == 0 else None)
                ax.plot([i + offset - 0.09, i + offset + 0.09], [statistics.median(vals)] * 2, color=color, lw=2.1, zorder=4)
        ax.set_yscale("log")
        ax.set_ylabel("Per-Rep Median Latency (µs, log)")
        ax.set_title(title, fontsize=9.5)
        ax.grid(axis="y", which="both", alpha=0.22)
        ax.legend(loc="upper left", ncol=3, fontsize=8.0)
    ax2.set_xticks(x_i)
    ax2.set_xticklabels([size_label(s) for s in sel_sizes])
    ax2.set_xlabel("read_cg Read Footprint N (total touched = N + 16 KiB; separate timing planes)")
    fig.suptitle("Phase 2C.5 — Per-Repetition Timing Medians (n=5) (SM 1455–1860 MHz)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(PLOT_DIR / "timing_distributions_read_cg.png", dpi=140)
    plt.close(fig)
    print(f"\nSaved plots under {PLOT_DIR}")


def main() -> None:
    unprof = summarize_unprofiled()
    ncu = summarize_ncu_transition()
    make_plots(unprof, ncu)


if __name__ == "__main__":
    main()
