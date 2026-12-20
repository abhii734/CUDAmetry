# Phase 2C.4 Checkpoint — Cooperative Multi-CTA `ld.global.cg` L2 Validation

**Status:** PASS — all Phase 2C.4 acceptance criteria met; stopped for review before Phase 2C.5 (working-set sweep).
**Branch:** `phase2/ncu-memory-hierarchy` (built on `79b7d1a`; nothing pushed or tagged).
**Preservation:** Commit `79b7d1a`, Phase 1 `cudametry-runner.exe` (`benchmark.cpp`, `kernels.hpp`, `runner.cpp`), `cudametry-l2-probe` (`l2_probe_main.cpp`), and all `phase2b/`, `phase2b1/`, and `phase2c_pilot/` captures remain untouched. The `NUM_REGS` discrepancy (`12`/`10` vs `16` on earlier kernels) remains deferred to Phase 2D.

## Target & Cooperative Launch Configuration

Added standalone target `cudametry-l2-coop-probe` ([cpp/src/l2_coop_probe_main.cpp](file:///c:/Users/visab/OneDrive/Documents/GitHub/CUDAmetry/cpp/src/l2_coop_probe_main.cpp)) reusing `cudametry_core`, plus optional Driver API symbol loading for `cuLaunchCooperativeKernel` and `cuOccupancyMaxActiveBlocksPerMultiprocessor` in [cuda_driver.hpp](file:///c:/Users/visab/OneDrive/Documents/GitHub/CUDAmetry/cpp/include/cudametry/cuda_driver.hpp) and [cuda_driver.cpp](file:///c:/Users/visab/OneDrive/Documents/GitHub/CUDAmetry/cpp/src/cuda_driver.cpp).

- **GPU:** RTX 2050 Laptop GPU (`GA107`, SM `8.6`, `16` SMs, `4 GiB` VRAM, nominal `1 MiB` L2, WDDM).
- **Grid / Block:** `grid_x = 16`, `block_x = 256` (`4,096` threads total; `16` cooperative CTAs on a `16`-SM GPU — note CUDA does not let applications verify or guarantee one CTA per SM, so this is not described as a verified `16`-SM run).
- **Pre-launch residency checks (enforced in code before launch):**
  - `CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH = 1`
  - `cuOccupancyMaxActiveBlocksPerMultiprocessor = 6` blocks/SM
  - `max_cooperative_blocks_total = 6 * 16 = 96` (`grid_x = 16 <= 96`)
  - Launch API: `cuLaunchCooperativeKernel` (not `cuLaunchKernel`)
- **Partitioning & footprints:**
  - Each CTA reads a distinct, contiguous, `32 B`-aligned `16,384 B` slice (`4,096` floats / `512` `32 B` sectors) and revisits that same slice on Pass 2.
  - `read_footprint_bytes = 262,144` (`8,192` unique `32 B` sectors)
  - `write_footprint_bytes = 16,384` (`512` unique `32 B` sectors; `16 * 256` float accumulators)
  - `total_allocated_bytes = total_touched_bytes = 278,528`
- **Function attributes (`cg`, `--gpu-architecture=compute_86 --std=c++20`):**
  - `CU_FUNC_ATTRIBUTE_NUM_REGS = 18` (NCU `launch__registers_per_thread = 18`)
  - `CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES = 0`
  - `CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES = 0`
  - `CU_FUNC_ATTRIBUTE_PTX_VERSION = 86`, `CU_FUNC_ATTRIBUTE_BINARY_VERSION = 86`
  - *(Note: both Driver API and NCU report `18` here; this does not resolve the earlier `12`/`10` vs `16` discrepancy on Phase 0/Phase 1 kernels, which remains separate in Phase 2D.)*
- **Verified PTX instructions (`cg`, via `--dump-ptx`):**
  - Data load inside `.pragma "nounroll"` pass loop: `ld.global.cg.f32 %f7, [%rd8];`
  - Cooperative grid barrier (`cooperative_groups::this_grid().sync()`): `barrier.sync 0;`, `atom.add.release.gpu.u32 %r32,[%rd3],%r8;`, spin-wait `ld.acquire.gpu.u32 %r34,[%rd3];`, `barrier.sync 0;`
  - Final store: `st.global.f32 [%rd16], %f11;`
  - *(No `bar.sync`-only inter-CTA barrier, spinlock, or improvised atomic barrier used.)*
  - Optional variants `default` (`ld.global.f32`, `NUM_REGS = 19`) and `nc` (`ld.global.nc.f32`, `NUM_REGS = 18`) also compiled and passed exact verification (`correct: true, mismatches: 0`).
- **NCU configuration:** `--replay-mode kernel --cache-control all --clock-control base --launch-skip 0 --launch-count 1 --page raw` (`4` replay passes per capture; `17` requested metrics, `missing_requested_metrics = []`, `warnings = 0`, all 6 normalized JSONs validated against `schemas/ncu_profile_v0.1.0.schema.json`).
- **Capture order:** interleaved `rep1 (p1, p2)`, `rep2 (p1, p2)`, `rep3 (p1, p2)` to limit drift bias.
- **Local artifacts (gitignored):** `benchmarks/results/phase2c_coop/` (6 `.ncu-rep` + `.csv` + `.json` files).
- **Standalone & in-NCU correctness:** `correct: true, mismatches: 0` on standalone `cg p1`, `cg p2`, `default p2`, `nc p2`, and all `6/6` NCU captures; no deadlocks or invalid launches.

## Results (`256 KiB` Read Footprint = `8,192` Unique `32 B` Sectors, `16` CTAs × `256` Threads)

| Capture | `L1_ld` | `L1_hit` | `L1_miss` | `L2_rh` (all) | `L2_rm` (all) | `TEX_rh` | `TEX_rm` | `GCC` | `L2_wh` | `L2_wm` | `fill_dev` | `dram_r` (B) | `dram_w` (B) | `dur` (ns) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cg_16cta_256k_p1_rep1` | `8,208` | `0` | `8,208` | `299` | `8,380` | `16` | **`8,192`** | `400` | `525` | `0` | `8,383` | `268,288` | `17,920` | `11,808` |
| `cg_16cta_256k_p1_rep2` | `8,221` | `0` | `8,221` | `313` | `8,380` | `29` | **`8,192`** | `400` | `525` | `0` | `8,381` | `268,288` | `9,984` | `11,968` |
| `cg_16cta_256k_p1_rep3` | `8,229` | `0` | `8,229` | `319` | `8,380` | `37` | **`8,192`** | `400` | `525` | `0` | `8,381` | `268,160` | `54,784` | `12,384` |
| `cg_16cta_256k_p2_rep1` | `16,424` | `0` | `16,424` | `8,539` | **`8,508`** | `8,232` | **`8,192`** | `400` | `525` | `0` | `8,381` | `268,160` | `43,648` | `16,608` |
| `cg_16cta_256k_p2_rep2` | `16,430` | `0` | `16,430` | `8,541` | `8,380` | `8,238` | **`8,192`** | `400` | `525` | `0` | `8,381` | `268,160` | `13,312` | `16,288` |
| `cg_16cta_256k_p2_rep3` | `16,428` | `0` | `16,428` | `8,541` | `8,380` | `8,236` | **`8,192`** | `400` | `525` | `0` | `8,381` | `268,288` | `18,176` | `16,352` |

*(Metric aliases match [PHASE2C_PILOT_CHECKPOINT.md](file:///c:/Users/visab/OneDrive/Documents/GitHub/CUDAmetry/docs/PHASE2C_PILOT_CHECKPOINT.md): `L1_*` = `l1tex__t_sectors_pipe_lsu_mem_global_op_ld*`, `L2_rh/rm` = `lts__t_sectors_op_read_lookup_{hit,miss}.sum`, `TEX_rh/rm` = `lts__t_sectors_srcunit_tex_op_read_lookup_{hit,miss}.sum`, `GCC` = `lts__t_sectors_srcunit_gcc.sum`, `L2_wh/wm` = `lts__t_sectors_op_write_lookup_{hit,miss}.sum`, `fill_dev` = `lts__d_sectors_fill_device.sum`, `dram_r/w` = `dram__bytes_{read,write}.sum`, `dur` = `gpu__time_duration.sum`. Clocks under `--clock-control base`: SM `1.156–1.159 GHz`, DRAM `6.936–6.973 GHz`.)*

### Paired Differentials (`p2_repK - p1_repK`)

> **Qualification:** Values below are **differential evidence relative to the one-pass control**, not separately isolated second-pass hardware-counter measurements.

| Metric | `rep1` | `rep2` | `rep3` |
|---|---:|---:|---:|
| `L1_ld` (sectors) | `+8,216` | `+8,209` | `+8,199` |
| `L1_hit` (sectors) | `0` | `0` | `0` |
| `L1_miss` (sectors) | `+8,216` | `+8,209` | `+8,199` |
| `TEX_rh` (sectors) | **`+8,216`** | **`+8,209`** | **`+8,199`** |
| `TEX_rm` (sectors) | **`0`** | **`0`** | **`0`** |
| `L2_rh` (all, sectors) | `+8,240` | `+8,228` | `+8,222` |
| `L2_rm` (all, sectors) | `+128` | `0` | `0` |
| `GCC` (sectors) | `0` | `0` | `0` |
| `L2_wh` / `L2_wm` (sectors) | `0 / 0` | `0 / 0` | `0 / 0` |
| `fill_dev` (sectors) | `-2` | `0` | `0` |
| `dram_r` (B) | `-128` | `-128` | `+128` |
| `dram_w` (B) | `+25,728` | `+3,328` | `-36,608` |
| `gpu__time_duration.sum` (ns) | `+4,800` | `+4,320` | `+3,968` |

## Interpretation & Verified Findings

1. **Multi-CTA L2 read reuse confirmed differentially across all 3 repeats:**
   - Every capture (`3/3` `p1`, `3/3` `p2`) measured exactly `TEX_rm = 8,192` sectors (`262,144 / 32`), matching the unique read footprint to the sector.
   - Relative to the one-pass control, the two-pass captures showed **`+8,199` to `+8,216` incremental TEX-source L2 read hits** and **`0` incremental TEX-source read misses** in all three paired repeats.
   - Incremental `dram__bytes_read.sum` was `-128 / -128 / +128 B` (`±4` sectors, `±0.05%` of `~268 KB`), and incremental `lts__d_sectors_fill_device.sum` was `-2 / 0 / 0` sectors — no substantial additional DRAM read traffic attributable to Pass 2 within measurement uncertainty (one repetition recorded `+128 B`; do not publish as literally zero).
   - **Publishable wording:** *A 16-CTA cooperative CUDA kernel processing a 256 KiB read footprint showed approximately 8,192 additional TEX-source L2 read hits on its second in-kernel pass, without a corresponding increase in TEX-source read misses or substantial additional DRAM read traffic.*
2. **Small excess `L1_ld` / `TEX_rh` above `8,192` matches `grid.sync()` polling pattern:**
   - Across all six captures, `TEX_rh = L1_ld - 8,192` identically:
     - `p1`: `+16`, `+29`, `+37` sectors above `0` (and `L1_ld = 8,192 + {16, 29, 37}`).
     - `p2`: `+40`, `+46`, `+44` sectors above `8,192` (and `L1_ld = 16,384 + {40, 46, 44}`).
   - This is consistent with variable spin-wait polling of `ld.acquire.gpu.u32` inside `grid.sync()` across the `16` CTAs (minimum `16` polls per barrier); it is **not** separately isolated from data reads without a zero-data barrier control.
   - Similarly, `L2_wh = 525` (`+13` above `512` unique `out` sectors, constant in `p1` and `p2`) and `GCC = 400` (vs `192` in the single-CTA pilot, constant across `p1` and `p2`) are reported verbatim rather than assigned an unverified internal cause.
3. **Explicit L1 bypass wording:**
   - Explicit `ld.global.cg.f32` loads bypass L1, and observed `L1_hit = 0` (`L1_miss = 8,208–8,229` in `p1`, `16,424–16,430` in `p2`). Because request-source and cache-lookup counters represent different stages, this is **not** described as "zero L1 involvement."
4. **Observed variance preserved verbatim:**
   - `cg_16cta_256k_p2_rep1` recorded `L2_rm = 8,508` (`+128` above the `8,380` baseline in the other five captures) while `TEX_rm` remained `8,192`, `fill_dev` remained `8,381`, and `dram_r` remained `268,160 B` — consistent with transient non-TEX L2 traffic under WDDM.
   - `dram__bytes_write.sum` ranged from `9,984 B` to `54,784 B` across identical runs with a `16,384 B` `out` buffer (`p2 - p1` deltas `+25,728 / +3,328 / -36,608 B`), matching the earlier single-CTA pilot variance (`21.6–143.7 KB`). Note `p1_rep2` (`9,984 B`) is smaller than `out_bytes` (`16,384 B`), confirming NCU kernel-pass DRAM write bytes need not equal total modified buffer bytes when writes hit L2 (`L2_wh = 525`, `L2_wm = 0`) and evict outside the measured kernel pass.
5. **Duration comparison (descriptive only):**
   - `16`-CTA `p1`: `11.8–12.4 µs` (vs `~100.8 µs` single-CTA); `p2 - p1` incremental: `4.0–4.8 µs` (vs `~53.8 µs` single-CTA). Pass 1 includes cold fill, kernel start/epilogue, and `out` store, so the `p1` vs `p2 - p1` ratio is not reported as pure read-only speedup.
6. **PTX extractor note:**
   - `extract_entry_sync_and_mem_ops` in `l2_coop_probe_main.cpp` matches `ld.global`, `st.global`, `barrier.sync`, `bar.sync`, and `atom.add`; the full `--dump-ptx` inspection additionally confirmed `ld.acquire.gpu.u32` inside `$L__BB0_9`.

## Acceptance Criteria Checklist

| Criterion | Status | Evidence |
|---|---|---|
| Exact output correctness | PASS | `correct: true, mismatches: 0` standalone and across all 6 NCU captures |
| Correct PTX instruction | PASS | `ld.global.cg.f32`, `barrier.sync 0`, `atom.add.release.gpu.u32`, `ld.acquire.gpu.u32`, `st.global.f32` |
| Pass 1 completes before Pass 2 | PASS | `cooperative_groups::this_grid().sync()` + `cuLaunchCooperativeKernel` + verified `16 <= 96` co-residency |
| First-pass & incremental second-pass reads | PASS | `TEX_rm = 8,192` in all 6; `p2 - p1` differential `TEX_rh = +8,199..+8,216`, `TEX_rm = 0` |
| L2 counters consistent with unique sectors | PASS | `TEX_rm = 8,192` exact; extra `TEX_rh` equals `L1_ld - 8,192` identically across all 6 |
| No extra Pass 2 DRAM reads within uncertainty | PASS | `p2 - p1` `dram_r = -128 / -128 / +128 B`; `fill_dev = -2 / 0 / 0` |
| No deadlock or invalid cooperative launch | PASS | `6/6` `rc=0`, `warnings=0` |
| Three repeated profiling captures | PASS | Interleaved `rep1..3` for both `p1` and `p2`, all schema-valid |

## Readiness for Phase 2C.5

Cooperative multi-CTA `ld.global.cg` validation passed on `GA107` (`16` CTAs × `256` threads, `256 KiB`). Phase 2C.5 (the working-set sweep across read-only `.cg`, write-only, and copy-add, distinguishing unique read/write footprints, total allocated/touched bytes, unique `32 B` sectors, and repetition count) is **not started** and awaits user review. Keep `NUM_REGS` (`12`/`10` vs `16`) separate in Phase 2D.
