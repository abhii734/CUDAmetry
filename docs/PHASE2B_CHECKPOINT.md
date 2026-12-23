# Phase 2A & 2B Checkpoint — Nsight Compute Adapter & Single-Point Validation

**Status:** Phase 2A and Phase 2B complete; stopped for review before Phase 2C (L2→DRAM sweep).
**Branch:** `phase2/ncu-memory-hierarchy`
**NCU baseline:** `C:\Program Files\NVIDIA Corporation\Nsight Compute 2025.3.1\ncu.bat` (`2025.3.1.0`, build `36398880`).
**Phase 1 C++ benchmark code:** unchanged.

## Exact NCU Command Structure

```text
ncu.bat
  --replay-mode {kernel | application}
  --cache-control {all | none}
  --clock-control base
  --kernel-name-base function
  --kernel-name cudametry_streaming_copy_add_f32
  --launch-skip 10
  --launch-count 1
  --target-processes application-only
  --export <report.ncu-rep>
  --force-overwrite
  --metrics gpu__time_duration.sum,lts__t_sector_hit_rate.pct,lts__t_sectors_op_read.sum,lts__t_sectors_op_write.sum,lts__t_bytes.sum,dram__bytes.sum,dram__bytes_read.sum,dram__bytes_write.sum,sm__cycles_elapsed.avg,sm__cycles_elapsed.avg.per_second,dram__cycles_elapsed.avg,dram__cycles_elapsed.avg.per_second,launch__registers_per_thread,launch__grid_size,launch__block_size
  cudametry-runner.exe --output <runner.json> --warmup-batches 10 --measured-batches 1 --launches-per-batch 10 --stream-bytes-per-buffer <B> --stream-iters-per-batch 1
```

Raw CSV is exported separately via:
```text
ncu.bat --import <report.ncu-rep> --page raw --csv --print-units base
```
*(Note: `--print-metric-name` is rejected by `ncu 2025.3.1.0` on `--page raw`; exact metric IDs are already emitted in raw mode.)*

## Phase 2B Single-Point Profiling Results (RTX 2050, GA107)

All four captures returned `rc=0`, `observed_launch_count=1` (`cudametry_streaming_copy_add_f32`, `block=(256,1,1)`, `ctx=1`, `stream=13`), `missing_requested_metrics=[]`, and `reported_pass_count=3` (`profiler__replayer_passes=3.0`).

| Case | Mode (`replay` / `cache` / `clock`) | Wall Time (s) | Runner `stream_elapsed` (ms) | NCU `gpu__time_duration.sum` (ns) | SM / DRAM Clock (GHz) | `lts__t_sector_hit_rate.pct` | `dram__bytes_read.sum` (B) | `dram__bytes_write.sum` (B) | `dram_read / alg_read` | `dram_write / alg_write` | Driver `NUM_REGS` vs NCU `launch__registers_per_thread` |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| `stream_128m_flushed` | `kernel / all / base` | `1.373` | `225.80` | `1,272,672` | `1.162 / 6.986` | `50.01%` | `67,113,216` | `67,017,472` | `1.0001×` | `0.9986×` | `10` vs `16` |
| `stream_128m_app_warmed` | `application / none / base` | `2.557` | `73.26` | `1,278,848` | `1.162 / 6.987` | `53.05%` | `67,160,960` | `67,091,584` | `1.0008×` | `0.9997×` | `10` vs `16` |
| `stream_512k_flushed` | `kernel / all / base` | `1.292` | `210.95` | `6,240` | `1.154 / 6.892` | `50.90%` | `265,728` | `157,952` | `1.0137×` | `0.6025×` | `10` vs `16` |
| `stream_512k_app_warmed` | `application / none / base` | `2.088` | `69.93` | `7,264` | `1.153 / 6.907` | `50.44%` | `265,728` | `214,656` | `1.0137×` | `0.8188×` | `10` vs `16` |

## Overhead & Operational Observations

- `--clock-control base` held SM frequency around `1.153–1.162 GHz` and DRAM around `6.892–6.987 GHz` across all four runs.
- In-process runner `stream_elapsed` inside `ncu` (`~70–226 ms`) and `ncu`'s `gpu__time_duration.sum` (`~1.27 ms` at `128 MiB`, `~6.2–7.3 µs` at `512 KiB`) are separate diagnostic observations with different measurement boundaries under replay, clock control, and instrumentation; **do not compute an overhead ratio between them or compare them directly with unprofiled runner timings**.
- `application_warmed` emitted `==WARNING== Note: Running with uncontrolled GPU caches. Profiling results may be inconsistent.` and executed 3 separate target processes (`Application replay pass 1..3`).
- `unparseable` / `unavailable` entries on `--page raw` came solely from unrequested string metadata columns (`device__attribute_confidential_computing_mode`, `device__attribute_display_name`, `launch__func_cache_config`, `launch__tpc_enabled`, `launch__kernel_name`). All 15/15 requested metrics parsed cleanly with `en-IN` and Western grouping preserved in `raw_value`.

## Blockers / Required Adjustments Before Phase 2C

1. **`512 KiB` `application_warmed` did NOT reduce `dram__bytes_read.sum` (`265,728 B = 1.0137×` algorithmic read):** Do **not** label `application_warmed` as verified L2-warm yet. Before running Phase 2C, determine whether read misses arise from `ncu`'s replay/hook on WDDM, intervening `cuStreamSynchronize` / `cuEventRecord`, or a property of the 2-buffer streaming store+load pattern — and add operation-split L2 lookup hit/miss counters (`lts__t_sectors_op_read_lookup_hit/miss`, `write_lookup_hit/miss` after verifying exact GA107 metric names).
2. **Aggregate `lts__t_sector_hit_rate.pct` (`~50%` at both `128 MiB` and `512 KiB`) hides read vs write behavior:** Do not use aggregate L2 hit rate alone to characterize the L2→DRAM transition region.
3. **`NUM_REGS` discrepancy reproduced:** `cudametry_streaming_copy_add_f32` reports `CU_FUNC_ATTRIBUTE_NUM_REGS = 10` vs NCU `launch__registers_per_thread = 16` (alongside the Phase 0 probe's `12` vs `16`). Leave unresolved until Phase 2D (`cuobjdump` / SASS / PTX `.reg` comparison).
4. **Small-buffer host launch overhead:** Unprofiled small working-set sweeps must report `host_submit` alongside `stream_elapsed` and flag configurations where host submission dominates.

Local artifacts (gitignored) are stored under `benchmarks/results/phase2b/` (`.ncu-rep`, `.csv`, normalized `.json`, and `_runner.json` for all 4 cases).
