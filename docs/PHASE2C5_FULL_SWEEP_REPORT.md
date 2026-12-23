# Phase 2C.5 Part A — Full Unprofiled Working-Set Sweep (`64 KiB`–`256 MiB`)

**Status:** Complete (`460/460` randomized runs passed exact correctness; `0` low-clock runs); stopped for review before any further sweeps or Phase 2D.
**Branch:** `phase2/ncu-memory-hierarchy` (continuing from `117cc85`; nothing pushed or tagged).
**Preservation:** Commits `79b7d1a`, `8529433`, `117cc85`, Phase 1 `cudametry-runner.exe` (`benchmark.cpp`, `kernels.hpp`, `runner.cpp`), and all prior `phase2b/`, `phase2b1/`, `phase2c_pilot/`, `phase2c_coop/`, and `phase2c5_pilot/` artifacts remain untouched.

## Experimental Protocol

- **Script / Seed:** [scripts/run_phase2c5_full_unprofiled.py](../scripts/run_phase2c5_full_unprofiled.py) (`seed = 20261223`, `n = 5` interleaved paired repetitions per configuration, randomized `(p1, p2)` vs `(p2, p1)` pair order inside each replicate).
- **Clock preconditioning:** Executed one disjoint `16 MiB` (`> 1 MiB` nominal L2) `read_cg` scratch process (`20` warmup, `20` measured) before `idx=000`, advancing the GPU from P8 (`210 MHz`, `53 °C`) so **0/460** timed runs started below `1455 MHz`.
  - **Cache-state caveat:** Each timed run executes in a fresh process with HtoD initialization and `10` warmup launches before `20` measured launches. **Do NOT describe these runs as cold-cache measurements.**
- **Workloads & explicit footprint accounting (`grid_x = 16`, `block_x = 256` for cooperative kernels):**
  - `barrier_ctrl` (separate zero-data control group; **never** mechanically subtracted): `read_fp = 0`, `write_fp = 16,384 B` (`512` sectors), `alloc = touched = 16,384 B`.
  - `read_cg` (`ld.global.cg.f32`, `1` & `2` passes): `read_fp = N`, `write_fp = 16,384 B`, `alloc = touched = N + 16,384 B`.
  - `write_only` (`st.global.f32`, `1` & `2` passes): `read_fp = 0`, `write_fp = N`, `alloc = touched = N`.
  - `copy_add` (untouched Phase 1 `cudametry-runner.exe`, `1` pass): `read_fp = N`, `write_fp = N`, `alloc = touched = 2N`.
- **Telemetry across all 460 runs:** Temperature `54–63 °C`, SM clock (before) `1455–1860 MHz` (`0` runs `< 1400 MHz`).
- **Timing separation:** `host_submit`, `stream_elapsed`, and `end_to_end` are preserved separately in every per-run JSON (`benchmarks/results/phase2c5_full/unprofiled/`, gitignored). For small microsecond kernels, idle-stream `stream_elapsed` includes launch/scheduling overhead and must not be substituted for NCU `gpu__time_duration.sum`.
- **Published sanitized evidence:** [unprofiled_460_sanitized.json](../benchmarks/reference/phase2/unprofiled_460_sanitized.json) (includes raw per-launch timing samples across all 460 runs) and [manifest.json](../benchmarks/reference/phase2/manifest.json).
- **Plots:** [unprofiled_working_set_sweep.png](../benchmarks/reference/phase2/plots/unprofiled_working_set_sweep.png) (plotted against **total unique touched footprint** `read_fp + write_fp` with `n = 5` min–max spread bars so `copy_add`'s `2N = 1 MiB` aligns cleanly with the nominal L2 line; `2N` algorithmic traffic for `p2` remains distinct from unique touched footprint) and [timing_distributions_read_cg.png](../benchmarks/reference/phase2/plots/timing_distributions_read_cg.png) (*Phase 2C.5 — Per-Repetition Timing Medians (n=5)*, with median bars and min–max whiskers).
- **Non-fixed-clock caveat:** Observed SM clocks spanned `1455–1860 MHz`; these are not fixed-frequency measurements, and `read_cg p2` dropping from `60.65 GB/s` (`1 MiB`) to `37.79 GB/s` (`1.125 MiB`, **`-37.7%`**) on RTX 2050 `GA107` / SM `8.6` is a workload-specific observation (not a universal L2 boundary result) and should always be read alongside clock/telemetry metadata.

## Key Control & Working-Set Results (Decimal GB/s, Median of `n = 5` Per-Rep Medians)

- **`barrier_ctrl` (separate control group):** `p1` `stream = 8,192 ns [7,936..27,648]`, `host = 3,800 ns`, `e2e = 12,450 ns`; `p2` `stream = 9,056 ns [8,016..22,528]`, `host = 3,600 ns`, `e2e = 12,900 ns`.

| Buffer `N` (`uniq` 32 B sec) | `read_cg p1` `stream` (ns) | `read_cg p1` `N/t` (GB/s) | `read_cg p2` `stream` (ns) | `read_cg p2` `2N/t` (GB/s) | `write_only p1` `stream` (ns) | `write_only p2` `stream` (ns) | `copy_add p1` (`alloc=2N`) `stream` (ns) | `copy_add p1` `2N/t` (GB/s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `64 KiB` (`2,048`) | `21,088` | `3.11` | `10,240` | `12.80` | `9,712` | `17,488` | `6,144` | `21.33` |
| `128 KiB` (`4,096`) | `10,240` | `12.80` | `12,224` | `21.45` | `9,728` | `19,456` | `6,144` | `42.67` |
| `256 KiB` (`8,192`) | `11,744` | `22.32` | `14,336` | `36.57` | `12,288` | `13,312` | `9,232` | `56.79` |
| `512 KiB` (`16,384`) | `15,360` | `34.13` | `20,480` | `51.20` | `14,336` | `19,968` | `9,216` | **`113.78`** |
| `768 KiB` (`24,576`) | `20,240` | `38.86` | `26,624` | `59.08` | `16,832` | `14,336` | **`20,480`** | **`76.80`** |
| `896 KiB` (`28,672`) | `17,408` | `52.71` | `27,648` | **`66.37`** | `15,728` | `23,552` | `23,936` | `76.66` |
| `1 MiB` (`32,768`) | `22,528` | `46.55` | **`34,576`** | **`60.65`** | `24,576` | `28,464` | `27,520` | `76.20` |
| `1.125 MiB` (`36,864`) | `33,792` | `34.91` | **`62,432`** | **`37.79`** | `22,432` | `32,128` | `29,696` | `79.45` |
| `1.25 MiB` (`40,960`) | `37,888` | `34.59` | `65,024` | `40.31` | `20,400` | `34,208` | `31,744` | `82.58` |
| `1.5 MiB` (`49,152`) | `42,992` | `36.59` | `78,752` | `39.94` | `22,528` | `37,888` | `38,400` | `81.92` |
| `2 MiB` (`65,536`) | `57,344` | `36.57` | `94,208` | `44.52` | `28,576` | `48,000` | `48,128` | `87.15` |
| `4 MiB` (`131,072`) | `96,256` | `43.57` | `182,176` | `46.05` | `50,176` | `90,112` | `87,936` | `95.39` |
| `8 MiB` (`262,144`) | `180,224` | `46.55` | `352,256` | `47.63` | `84,992` | `168,960` | `167,920` | `99.91` |
| `16 MiB` (`524,288`) | `354,304` | `47.35` | `694,272` | `48.33` | `163,840` | `321,536` | `327,168` | `102.56` |
| `32 MiB` (`1,048,576`) | `697,296` | `48.12` | `1,381,888` | `48.56` | `316,416` | `623,504` | `647,168` | `103.70` |
| `64 MiB` (`2,097,152`) | `1,314,304` | `51.06` | `2,762,240` | `48.59` | `627,152` | `1,246,208` | `1,300,992` | `103.17` |
| `128 MiB` (`4,194,304`) | `2,449,920` | `54.78` | `5,522,432` | `48.61` | `1,245,184` | `2,475,008` | `2,584,528` | `103.86` |
| `256 MiB` (`8,388,608`) | `5,515,776` | `48.67` | `10,371,968` | `51.76` | `2,493,344` | `4,983,696` | `5,206,544` | `103.11` |

*(Full min/max ranges, `host_submit`, `end_to_end`, `write_only` algorithmic rates, and `read_cg 4 MiB p1` are stored in `benchmarks/results/phase2c5_full/unprofiled_summary.json` and per-run raw JSONs. All algorithmic rates use decimal GB/s = bytes / ns, not measured physical DRAM bandwidth.)*

## Observations (Strictly Separated From Cache-Counter Claims)

1. **`read_cg` transition step aligns with footprint:** `p2` total kernel time jumps from `34.6 µs` (`60.65 GB/s` algorithmic) at `1 MiB` (`alloc = 1.016 MiB`) to `62.4 µs` (`37.79 GB/s`) at `1.125 MiB` (`alloc = 1.141 MiB`). Remember `p2` runs two passes while `p1` runs one, so `p2 - p1` is **not** isolated second-pass cache latency.
2. **`copy_add` transition aligns with `total_allocated = 2N`:** `buf = 512 KiB` (`alloc = 1 MiB`) ran in `9.2 µs` (`113.78 GB/s`), stepping to `20.5 µs` (`76.80 GB/s`) at `buf = 768 KiB` (`alloc = 1.5 MiB`), demonstrating why `read_fp`, `write_fp`, and `total_allocated` must be reported separately. (Under unprofiled warmup, consecutive launches reuse buffers in the same process; flushed-replay NCU counters remain separate.)
3. **Asymptotic DRAM-oriented rates (`32–256 MiB`):**
   - `copy_add`: `103.1–103.9 GB/s` (full grid).
   - `write_only`: `106.1–108.5 GB/s` (`p2` `4,984 µs` vs `p1` `2,493 µs` = `2.00×` at `256 MiB`).
   - `read_cg` (`16` cooperative CTAs, `ld.global.cg.f32`, scalar `float32` accumulation): `48.1–54.8 GB/s` — roughly half of `copy_add`/`write_only`; root cause is not isolated here (CTA count, `.cg` L1 bypass, dependency chain, or instruction mix could all contribute).
4. **Small-size launch/scheduling noise:** At `64 KiB`–`256 KiB`, `stream_elapsed` is close to `barrier_ctrl` (`8.2–9.1 µs`) and shows wide ranges (e.g., `read_cg 64K p1`: `9.1–28.6 µs`). Do not interpret small-size `stream_elapsed` dips as cache behavior without hardware counters.

## Missing / Deferred Note

- Sanitized artifacts for all `460` runs are published in [unprofiled_460_sanitized.json](../benchmarks/reference/phase2/unprofiled_460_sanitized.json); raw unredacted logs remain archived locally in gitignored `benchmarks/results/`.
- Unprofiled runs do not measure hardware DRAM traffic or L2 hit/miss counts; see [PHASE2C5_NCU_TRANSITION_REPORT.md](PHASE2C5_NCU_TRANSITION_REPORT.md).
