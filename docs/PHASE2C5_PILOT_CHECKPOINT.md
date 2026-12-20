# Phase 2C.5 Pilot Checkpoint — Barrier Control & L2 Transition Pilot (`256 KiB`–`1.25 MiB`)

**Status:** Pilot complete (`6` barrier-control NCU captures + `63` pilot NCU captures + `6` replay-pass diagnostic captures + `115` unprofiled randomized runs); **stopped for review before expanding to the full `64 KiB`–`256 MiB` sweep.**
**Branch:** `phase2/ncu-memory-hierarchy` (built on `8529433`; nothing pushed or tagged).
**Preservation:** Commits `79b7d1a` and `8529433`, Phase 1 `cudametry-runner.exe` (`benchmark.cpp`, `kernels.hpp`, `runner.cpp`), `cudametry-l2-probe`, `cudametry-l2-coop-probe`, and all `phase2b/`, `phase2b1/`, `phase2c_pilot/`, and `phase2c_coop/` captures remain untouched. The `NUM_REGS` discrepancy (`12`/`10` vs `16`) remains separate in Phase 2D.

## Implementation Added

- **Standalone cooperative sweep probe:** [cpp/src/l2_sweep_main.cpp](file:///c:/Users/visab/OneDrive/Documents/GitHub/CUDAmetry/cpp/src/l2_sweep_main.cpp) (`cudametry-l2-sweep`, compiled with `-Wall -Wextra -Wpedantic -Wshadow -Wconversion`, zero warnings) with three `cuLaunchCooperativeKernel` workloads using `cooperative_groups::this_grid().sync()` (`grid_x = 16`, `block_x = 256`, `max_active_blocks_per_sm = 6`, `max_cooperative_blocks_total = 96`):
  - `barrier_ctrl` (`cudametry_l2_coop_barrier_ctrl`): zero-data cooperative barrier control (`read_fp = 0`, `write_fp = 16,384 B` `out`).
  - `read_cg` (`cudametry_l2_coop_read_cg`): `ld.global.cg.f32` two-pass read (`read_fp = N`, `write_fp = 16,384 B` `out`, `src` initialized with `i & 31` for exact `float32` integer sums through `256 MiB+`).
  - `write_only` (`cudametry_l2_coop_write_only`): `st.global.f32` two-pass write (`read_fp = 0`, `write_fp = N`, distinct per-pass stamp verified via DtoH).
  - Reuses `cudametry::NvmlTelemetry`, `cudametry::QpcClock`, and `cudametry::compute_stats`.
- **Experiment C (`copy_add`):** untouched Phase 1 `cudametry-runner.exe` (`cudametry_streaming_copy_add_f32`, `read_fp = N`, `write_fp = N`, `total_allocated = 2N`), tested at `buf = 256 / 512 / 768 / 1024 / 1280 KiB` (so `total_allocated` covers `512 KiB` → `2.5 MiB`).
- **Randomized sweep harness:** [src/cudametry/profiler/sweep.py](file:///c:/Users/visab/OneDrive/Documents/GitHub/CUDAmetry/src/cudametry/profiler/sweep.py) + unit tests [tests/unit/test_sweep_harness.py](file:///c:/Users/visab/OneDrive/Documents/GitHub/CUDAmetry/tests/unit/test_sweep_harness.py).
- **Pilot & analysis scripts:** [scripts/run_phase2c5_pilot.py](file:///c:/Users/visab/OneDrive/Documents/GitHub/CUDAmetry/scripts/run_phase2c5_pilot.py) and [scripts/analyze_phase2c5_pilot.py](file:///c:/Users/visab/OneDrive/Documents/GitHub/CUDAmetry/scripts/analyze_phase2c5_pilot.py).
- **Local artifacts (gitignored):** `benchmarks/results/phase2c5_pilot/{barrier_ctrl,ncu,unprofiled,diag}/` and generated plot `benchmarks/results/phase2c5_pilot/read_cg_pilot_l2_transition.png`.
- **Wording caveat retained:** All cooperative runs use `16` cooperative CTAs on a `16`-SM GPU; CUDA does not verify or guarantee one CTA per SM, so results are not described as verified `16`-SM participation. All `p2 - p1` metrics are **differential evidence relative to the one-pass control**, not separately isolated second-pass counters.

## 1. Zero-Data Cooperative Barrier Control (`16` CTAs × `256` Threads, Flushed Kernel Replay)

| Metric | `p1` (`rep1 / rep2 / rep3`) | `p2` (`rep1 / rep2 / rep3`) | `p2 - p1` |
|---|---|---|---|
| `L1_ld` (sectors) | `16 / 16 / 16` | `32 / 32 / 32` | `+16 / +16 / +16` |
| `L1_hit` (sectors) | `0 / 0 / 0` | `0 / 0 / 0` | `0 / 0 / 0` |
| `TEX_rh` (sectors) | `16 / 16 / 16` | `32 / 32 / 32` | `+16 / +16 / +16` |
| `TEX_rm` (sectors) | `0 / 0 / 0` | `0 / 0 / 0` | `0 / 0 / 0` |
| `L2_rm` (all, sectors) | `172 / 172 / 236` | `172 / 172 / 172` | `0 / 0 / -64` |
| `GCC` (sectors) | `368 / 368 / 368` | `368 / 368 / 368` | `0 / 0 / 0` |
| `L2_wh` / `L2_wm` | `525 / 0` (all 3) | `525 / 0` (all 3) | `0 / 0` |
| `fill_dev` (sectors) | `173 / 173 / 173` | `173 / 173 / 174` | `0 / 0 / +1` |
| `dram_r` (B) | `5,504 / 5,504 / 5,504` | `5,504 / 5,504 / 5,504` | `0 / 0 / 0` |
| `dram_w` (B) | `4,864 / 12,800 / 20,736` | `19,328 / 9,216 / 2,432` | `+14,464 / -3,584 / -18,304` |
| `gpu__time_duration.sum` (ns) | `5,728 / 5,376 / 5,536` | `6,496 / 6,336 / 6,304` | `+768 / +960 / +768` |

- With zero data skew, each CTA polls `ld.acquire.gpu.u32` once per `grid.sync()` (`16` TEX read hits per pass, `0` TEX read misses, `0 B` incremental `dram_r`). Raw counts are **not** mechanically subtracted from `read_cg` because data-read skew produces variable spin-wait counts.
- `L2_wh = 525` equals `512` `out` sectors `+ 13`; notably, non-cooperative `copy_add` also showed `L2_wh = buf/32 + 13`, so the `+13` offset is **not** specific to `grid.sync()`.

## 2. Experiment A — Cooperative `read_cg` NCU Pilot (`seed = 20261221`, `--clock-control base`, `n = 3` paired reps)

| Read Footprint (`uniq` 32 B sectors) | `alloc` (B) | `p2 - p1` `TEX_rh` (`rep1 / rep2 / rep3`) | `p2 - p1` `TEX_rm` (`rep1 / rep2 / rep3`) | `p2 - p1` `fill_dev` (`rep1 / rep2 / rep3`) | `p2 - p1` `dram_r` (B) (`rep1 / rep2 / rep3`) | `p1` → `p2` med `dur` (ns) |
|---|---:|---|---|---|---|---|
| `256 KiB` (`8,192`) | `278,528` | `+8,213 / +8,255 / +8,198` | `0 / 0 / 0` | `-1,300 / +3,024 / 0` | `-40,704 / +96,640 / 0` | `12,064 → 17,248` (`+4,608`) |
| `768 KiB` (`24,576`) | `802,816` | `+19,591 / +24,585 / +24,652` | `0 / 0 / 0` | `+161 / -315 / +17` | `+4,096 / -10,240 / +640` | `26,624 → 38,400` (`+11,776`) |
| **`1 MiB` (`32,768`)** | `1,064,960` | **`+28,999 / +19,448 / +19,789`** | **`+172 / +172 / +172`** | **`+4,079 / +13,396 / +13,086`** | **`+131,328 / +428,672 / +418,688`** | `32,256 → 53,568` (`+20,320`) |
| `1.25 MiB` (`40,960`) | `1,327,104` | `+36 / +21 / +72` | `+40,960 / +40,960 / +40,960` | `+40,966 / +40,959 / +40,966` | `+1,311,104 / +1,310,720 / +1,310,976` | `39,488 → 72,192` (`+32,704`) |

*(All `read_cg` captures recorded `L1_hit = 0` — explicit `.cg` loads bypass L1 — and `GCC = 400`. `p2 - p1` `dram_r` medians: `0.0 / 0.6 / 408.9 / 1,280.2 KiB`.)*

### Critical Pilot Discovery — Multi-Pass Replay Deficit at the `1 MiB` Boundary

Checking `L1_ld - (TEX_rh + TEX_rm)` exposed a critical measurement artifact **only** where eviction becomes sensitive near nominal L2 capacity:

- At `256 KiB` (`6/6`), `1.25 MiB` (`6/6`), and `768 KiB` (`5/6`), `L1_ld == TEX_rh + TEX_rm` (`0` discrepancy).
- At `768 KiB p2_r1`, `L1_ld - (TEX_rh + TEX_rm) = 5,084` (`TEX_rh = 19,663`, `TEX_rm = 24,576`, `fill_dev = 29,868`, `dram_r = 955,648 B`).
- At **`1 MiB p2`**:
  - `rep1`: `L1_ld - (TEX_rh + TEX_rm) = 3,712` (`TEX_rh = 29,025`, `TEX_rm = 32,940`, `fill_dev = 37,055`, `dram_r = 1,186,432 B`).
  - `rep2`: `L1_ld - (TEX_rh + TEX_rm) = 13,252` (`TEX_rh = 19,495`, `TEX_rm = 32,940`, `fill_dev = 46,401`, `dram_r = 1,484,928 B`).
  - `rep3`: `L1_ld - (TEX_rh + TEX_rm) = 12,912` (`TEX_rh = 19,822`, `TEX_rm = 32,940`, `fill_dev = 46,043`, `dram_r = 1,473,408 B`).
- **Diagnostic verification (`benchmarks/results/phase2c5_pilot/diag/`):** requesting **only** `(TEX_rh, TEX_rm)` still required **`3` replay passes** on `ncu 2025.3.1.0`:
  - `pair r1`: `rh = 32,054`, `rm = 32,916` (`rh + rm = 64,970`)
  - `pair r2`: `rh = 2,660`, `rm = 64,236` (`rh + rm = 66,896`)
  - `pair r3`: `rh = 32,266`, `rm = 32,948` (`rh + rm = 65,214`)
  - `pair r4`: `rh = 30,619`, `rm = 32,924` (`rh + rm = 63,543`)
  - `all r2`: `L1_ld = 65,622`, `rh = 18,982`, `rm = 32,936`, `fill_dev = 46,851`, `dram_r = 1,499,264 B`, `dur = 52,672 ns`.
- **Takeaway for full sweep:** `TEX_rh` and `TEX_rm` are **not** guaranteed to reflect the same replay execution when L2 eviction is sensitive near capacity (note also `7/8` `1 MiB` captures had `TEX_rm = 32,916–32,948` while `TEX_rh` + `(fill_dev - p1_fill)` tracked `~32,900`, and `pair r2` jumped to `TEX_rm = 64,236`; raw attribute `launch__persisting_l2_cache_size = 196,608 B` and `device__attribute_l2s_count = 8` are recorded verbatim without assuming their internal effect on default eviction). Always report **`L1_ld - (TEX_rh + TEX_rm)`** alongside `fill_dev` and `dram_r` in Phase 2C.5.
- **Transient WDDM spikes preserved verbatim:** `256 KiB p1_r1` (`L2_wh = 1,713`, `L2_rm = 11,080`, `fill_dev = 9,714`), `256 KiB p2_r2` (`L2_wh = 3,077`, `L2_rm = 11,188`, `fill_dev = 11,423`), and `768 KiB p1_r1` (`L2_wh = 4,405`, `L2_rm = 27,432`, `fill_dev = 29,707`) show concurrent non-kernel write/read traffic in the same kernel-replay window.

## 3. Experiment B — Cooperative `write_only` NCU Pilot (`read_fp = 0`, `write_fp = N`)

| Write Footprint (`uniq` 32 B sectors) | `p1` `L2_wh` / `L2_wm` | `p2` `L2_wh` / `L2_wm` | `p1` `dram_w` (B) | `p2` `dram_w` (B) | `p2 - p1` `dram_w` (B) | `p1` → `p2` med `dur` (ns) |
|---|---:|---:|---|---|---|---:|
| `256 KiB` (`8,192`) | `8,205–9,281 / 0` | `16,397 / 0` | `149–264 KB` | `249–269 KB` | `-15 / +119 / +60 KB` | `6,784 → 8,928` |
| `768 KiB` (`24,576`) | `24,589 / 0` | `49,165–51,769 / 0` | `662–705 KB` | `1,127–1,388 KB` | `+437 / +727 / +431 KB` | `11,552 → 15,680` |
| `1 MiB` (`32,768`) | `32,781 / 1–2` | `65,549 / 1–451` | `389–985 KB` | `1,926–2,030 KB` | `+1,076 / +941 / +1,545 KB` | `13,792 → 23,904` |
| `1.25 MiB` (`40,960`) | `40,973 / 1–23` | `81,933–82,061 / 1` | `793–1,289 KB` | `2,505–2,556 KB` | `+1,287 / +1,267 / +1,711 KB` | `16,640 → 29,344` |

- `L2_wh` remained `~100%` of written sectors across all four sizes even as `p2` `dram__bytes_write.sum` grew to `~2 × write_fp` at `1 MiB` (`1.93–2.03 MB`) and `1.25 MiB` (`2.50–2.56 MB`), reinforcing that high `L2_wh` does not imply absence of DRAM writebacks.
- `TEX_rm = 0` on all `24` captures; `TEX_rh` (`p1 = 16–24`, `p2 = 32–49`) matches `barrier_ctrl`.
- Outlier preserved verbatim: `write_only_768k_p2_rep2` recorded `fill_dev = 6,159`, `dram_r = 198,272 B`, `L2_wh = 51,769`, `dur = 19,808 ns`.

## 4. Experiment C — Untouched Phase 1 `copy_add` Control (`read_fp = N`, `write_fp = N`, `alloc = 2N`)

| Buffer `N` (`alloc = 2N`) | `TEX_rh` / `TEX_rm` | `L2_wh` / `L2_wm` | `dram_r` (B) | `dram_w` (B) | `dur` (ns) |
|---|---|---|---|---|---|
| `256 KiB` (`512 KiB`) | `0 / 8,192` | `8,205 / 0` | `265–267 KB` | `174–211 KB` | `6,336–6,592` |
| `512 KiB` (`1 MiB`) | `0 / 16,384` | `16,397 / 1–8` | `527–534 KB` | `342–495 KB` | `9,632–11,008` |
| `768 KiB` (`1.5 MiB`) | `0 / 24,576` | `24,589 / 1` | `789–790 KB` | `758–798 KB` | `16,160–16,704` |
| `1 MiB` (`2 MiB`) | `0 / 32,768` | `32,781 / 1` | `1,052 KB` | `1,029–1,062 KB` | `21,280–22,752` |
| `1.25 MiB` (`2.5 MiB`) | `0 / 40,960` | `40,973 / 1` | `1,314–1,318 KB` | `1,290–1,340 KB` | `26,976–27,296` |

- Under flushed kernel replay, single-pass `copy_add` produces `TEX_rh = 0` and exact `TEX_rm = N / 32` at all five sizes; `L2_rm` had one non-TEX outlier (`47,393` vs `41,054/41,057` at `buf = 1280 KiB rep1`).

## 5. Unprofiled Randomized Paired Sweep (`seed = 20261220`, `n = 5` reps, `10` warmup / `20` measured)

- **115/115** runs passed exact correctness. GPU temperature ranged **`48–59 °C`**; only run `idx=000` (`copy_add_buf768k_rep1`) ran at P8 (`SM = 210 MHz`, `43.5 µs` vs `16.4 µs` warm); all other `114` runs ran at `SM >= 1455 MHz` (`1455–1860 MHz`).
- **`read_cg` unprofiled median `stream_elapsed_ns` (`p1` → `p2`):**
  - `256 KiB`: `10.2 → 14.3 µs` (`+4.1 µs`)
  - `768 KiB`: `16.2 → 27.0 µs` (`+10.8 µs`)
  - `1 MiB`: `22.5 → 34.7 µs` (`+12.2 µs`)
  - `1.25 MiB`: `35.2 → 62.5 µs` (`+27.3 µs`, sharp step above `1 MiB`)
- Unprofiled timings (`1455–1860 MHz` boost) and NCU `gpu__time_duration.sum` (`--clock-control base`, `~1.15 GHz`) are reported separately; no overhead ratio is computed.

## Recommendation Before Expanding to Full Sweep (`64 KiB`–`256 MiB`)

Pilot quality is strong and revealed three concrete design refinements for the full sweep:
1. **Always check `L1_ld - (TEX_rh + TEX_rm)` and plot `fill_dev` / `dram_r` alongside `TEX_rh`/`TEX_rm`** because multi-pass replay splits those counters near the `1 MiB` transition region (`768 KiB`–`1.125 MiB`).
2. **Use `>= 5` interleaved NCU reps specifically in the transition region (`768 / 896 / 1024 / 1152 / 1280 KiB`)** while keeping `3` reps outside it, to expose both transition sensitivity and transient WDDM write/read spikes.
3. **Add one short GPU pre-warm step before `idx=000`** in unprofiled sweeps so the first randomized point does not sit at P8 (`210 MHz`).

Stopped here for user review before launching the full `64 KiB`–`256 MiB` sweep.
