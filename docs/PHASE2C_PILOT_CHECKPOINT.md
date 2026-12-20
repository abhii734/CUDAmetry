# Phase 2C.1 & 2C.2 Pilot Checkpoint — Single-CTA `ld.global.cg` Two-Pass L2 Verification

**Status:** Phase 2C.1, 2C.2, and single-point 2C.3 controls complete; stopped for review before cooperative multi-CTA scaling (2C.4) or full working-set sweep (2C.5).
**Branch:** `phase2/ncu-memory-hierarchy` (built on `0d808f3`; nothing pushed or tagged).
**Preservation:** Phase 1 `cudametry-runner.exe` (`benchmark.cpp`, `kernels.hpp`, `runner.cpp`) and all `phase2b/` + `phase2b1/` captures remain untouched.

## Target & Experimental Protocol

Added standalone target `cudametry-l2-probe` ([cpp/src/l2_probe_main.cpp](file:///c:/Users/visab/OneDrive/Documents/GitHub/CUDAmetry/cpp/src/l2_probe_main.cpp)) reusing `cudametry_core`.

- **Grid / Block:** single CTA (`grid=1`, `block=256`).
- **Inter-pass barrier:** `bar.sync 0` (`__syncthreads()`) between complete passes (`#pragma unroll 1`).
- **Footprints:**
  - Read variants (`cg`, `default`, `nc`): `read_footprint_bytes = 262,144` (`8,192` unique `32 B` sectors), `write_footprint_bytes = 1,024` (`32` sectors), `total_allocated_bytes = total_touched_bytes = 263,168`.
  - Write control (`write_only`): `read_footprint_bytes = 0`, `write_footprint_bytes = 262,144` (`8,192` sectors), `total_allocated_bytes = total_touched_bytes = 262,144`.
- **Verified PTX instructions (`--gpu-architecture=compute_86 --std=c++20`):**
  - `cg`: `ld.global.cg.f32`, `bar.sync 0;`, `st.global.f32` (`correct: true, mismatches: 0`)
  - `default`: `ld.global.f32`, `bar.sync 0;`, `st.global.f32` (`correct: true, mismatches: 0`)
  - `nc`: `ld.global.nc.f32`, `bar.sync 0;`, `st.global.f32` (`correct: true, mismatches: 0`)
  - `write_only`: `st.global.f32`, `bar.sync 0;` (`correct: true, mismatches: 0`)
- **NCU configuration:** `--replay-mode kernel --cache-control all --clock-control base --launch-skip 0 --launch-count 1 --page raw` (`4` replay passes per capture; `missing_requested_metrics=[]`).
- **Local artifacts (gitignored):** `benchmarks/results/phase2c_pilot/` (8 initial captures + 3 `cg` `p2` repeats).

## Results (`256 KiB` = `8,192` unique `32 B` sectors)

| Capture | `L1_ld` | `L1_hit` | `L1_miss` | `L2_rh` (all) | `L2_rm` (all) | `TEX_rh` | `TEX_rm` | `GCC` | `L2_wh` | `fill_dev` | `dram_r` (B) | `dram_w` (B) | `dur` (ns) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cg_256k_p1` | `8,192` | `0` | `8,192` | `526` | `8,285` | **`0`** | **`8,192`** | `192` | `45` | `8,316` | `266,112` | `131,712` | `100,768` |
| `cg_256k_p2` *(anomaly)* | `16,384` | `0` | `16,384` | `8,970` | **`39,309`** | **`8,192`** | **`8,192`** | `192` | `45` | `8,316` | `266,112` | `143,744` | `154,528` |
| `cg_256k_p2_rep1` | `16,384` | `0` | `16,384` | `9,012` | `8,285` | **`8,192`** | **`8,192`** | `192` | — | `8,285` | `265,216` | `21,632` | `154,336` |
| `cg_256k_p2_rep2` | `16,384` | `0` | `16,384` | `8,988` | `8,289` | **`8,192`** | **`8,192`** | `192` | — | `8,329` | `266,624` | `90,240` | `154,592` |
| `cg_256k_p2_rep3` | `16,384` | `0` | `16,384` | `8,975` | `8,285` | **`8,192`** | **`8,192`** | `192` | — | `8,328` | `266,496` | `79,360` | `154,816` |
| `default_256k_p1` | `8,192` | `0` | `8,192` | `531` | `8,285` | **`0`** | **`8,192`** | `192` | `45` | `8,315` | `265,984` | `130,560` | `100,896` |
| `default_256k_p2` | `16,384` | `0` | `16,384` | `8,983` | `8,285` | **`8,192`** | **`8,192`** | `192` | `45` | `8,303` | `265,600` | `25,856` | `154,528` |
| `nc_256k_p1` | `8,192` | `0` | `8,192` | `540` | `8,285` | **`0`** | **`8,192`** | `192` | `45` | `8,315` | `265,984` | `130,560` | `100,928` |
| `nc_256k_p2` | `16,384` | `0` | `16,384` | `8,961` | `8,285` | **`8,192`** | **`8,192`** | `192` | `45` | `8,315` | `266,112` | `143,104` | `154,368` |
| `write_only_256k_p1` | `0` | `0` | `0` | `169` | `97` | `0` | `0` | `192` | `8,205` | `93` | `3,072` | `217,344` | `11,488` |
| `write_only_256k_p2` | `0` | `0` | `0` | `194` | `95` | `0` | `0` | `192` | `16,397` | `111` | `3,584` | `297,856` | `20,768` |

*(Metric aliases: `L1_*` = `l1tex__t_sectors_pipe_lsu_mem_global_op_ld*`, `L2_rh/rm` = `lts__t_sectors_op_read_lookup_{hit,miss}.sum`, `TEX_rh/rm` = `lts__t_sectors_srcunit_tex_op_read_lookup_{hit,miss}.sum`, `GCC` = `lts__t_sectors_srcunit_gcc.sum`, `fill_dev` = `lts__d_sectors_fill_device.sum`, `dram_r/w` = `dram__bytes_{read,write}.sum`, `dur` = `gpu__time_duration.sum`.)*

## What This Proves

1. **Pass 1 misses L2, Pass 2 differential shows L2 hits (explicit L1 bypass; differential evidence):**
   - `cg` Pass 1: `L1_ld = 8,192`, `L1_hit = 0`, `L1_miss = 8,192`, `TEX_rh = 0`, `TEX_rm = 8,192`.
   - `cg` Pass 2 relative to the one-pass control (`p2 - p1` — **differential evidence, not a separately isolated second-pass hardware-counter measurement**): the two-pass capture showed an incremental `8,192` TEX-source L2 read hits (`TEX_rh = +8,192`) and zero incremental TEX-source read misses (`TEX_rm = 0`), with `L1_ld = +8,192`, `L1_hit = 0`, `L1_miss = +8,192`, and no additional measured DRAM read traffic on the initial capture (`dram_r = 0 B`; `fill_dev = 0`; repeats `rep1..3` yielded `dram_r` deltas of `-896 / +512 / +384 B` and `fill_dev` deltas of `-31 / +13 / +12` sectors around `p1`).
   - **L1 counter wording note:** Explicit `ld.global.cg.f32` loads bypass L1, and the observed L1 hit count is zero (`L1_hit = 0`, `L1_miss = 16,384` in two-pass captures). Do not interpret this as "zero L1 involvement": request-source and cache-lookup counters represent different stages.
   - Duration: Pass 1 `~100.8 µs`, Pass 2 incremental `~53.8 µs` (`154.5 - 100.8 µs`, ~`1.87×` shorter when served from L2 on 1 SM).
   - `default` and `nc` matched `cg` on `256 KiB` single-CTA (`L1_hit = 0`) because `256 KiB` exceeds one SM's L1 capacity; `cg` remains required for smaller footprints (`< 128 KiB`) where L1 could serve Pass 2.
2. **The earlier `~2.5–3.3%` extra read-lookup count is resolved:**
   - Distinguish the three quantities explicitly:
     - **Unique read sectors:** `262,144 / 32 = 8,192`.
     - **TEX L2 data read lookups (`srcunit_tex`):** **`8,192` miss in Pass 1, `8,192` hit in Pass 2** (`0`-sector discrepancy).
     - **All-unit L2 read lookups (`lts__t_sectors_op_read_*`):** includes non-TEX traffic (`GCC = 192` sectors constant across all runs including `write_only`; `write_only` itself shows `95–97` non-TEX read misses and `169–194` non-TEX read hits).
     - **Device fills (`lts__d_sectors_fill_device.sum`):** `8,285–8,329` on read runs (`93–111` on `write_only`).
3. **Observed WDDM / background variance preserved honestly (not explained away):**
   - Initial `cg_256k_p2` showed `L2_rm = 39,309` while `TEX_rm` stayed `8,192`, `fill_dev` stayed `8,316`, and `dram_r` stayed `266,112 B`. Three repeats returned `L2_rm = 8,285 / 8,289 / 8,285`, indicating a transient non-TEX spike (original capture retained verbatim).
   - `dram__bytes_write.sum` varied from `21.6 KB` to `143.7 KB` across identical read runs that write only `1,024 B`; cause not assumed (could involve flushed-replay background/dirty writeback traffic under WDDM) — report `dram_w` with replication counts in Phase 2C.5.
4. **Application-preconditioned qualification retained:**
   - Application replay with cache control disabled did **not** demonstrate the expected L2 read reuse on this RTX 2050 / WDDM / Nsight Compute configuration; cause remains unestablished. Existing `phase2b/` and `phase2b1/` captures stay preserved as exploratory evidence.

## Readiness for Phase 2C.4 / 2C.5

With single-CTA `ld.global.cg` two-pass L2 residency verified to the exact sector:
- Next step (**2C.4**): validate a cooperative multi-CTA grid (`cuLaunchCooperativeKernel`, GA107 supports `CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH = 1`) with Cooperative Groups `grid.sync()` so Pass 1 completes globally before Pass 2 begins across SMs (see [PHASE2C4_COOP_CHECKPOINT.md](file:///c:/Users/visab/OneDrive/Documents/GitHub/CUDAmetry/docs/PHASE2C4_COOP_CHECKPOINT.md)), **then** run (**2C.5**) the working-set sweep (`64 KiB` → `256 MiB`, fine spacing `768 / 896 / 1024 / 1152 / 1280 KiB / 1.5–4 MiB`) using `srcunit_tex` read hit/miss counters, `dram_r/w`, `fill_dev`, full footprint fields, and repeated captures to expose transient spikes.
