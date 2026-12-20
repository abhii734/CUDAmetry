# Phase 2B.1 Checkpoint — Single-Pass Replay, Operation-Split L2, and `512 KiB` Read-Miss Investigation

**Status:** Phase 2B.1 complete; stopped for review before Phase 2C.
**Branch:** `phase2/ncu-memory-hierarchy`
**Preservation:** All four original captures in `benchmarks/results/phase2b/` remain unchanged; new Phase 2B.1 captures are under `benchmarks/results/phase2b1/` (gitignored). Phase 1 C++ benchmark code remains untouched.

## 1. Operation-Specific GA107 L2 Metrics Discovered (`ncu 2025.3.1.0`)

Verified via `ncu --query-metrics --chips ga107 --query-metrics-mode suffix`:
- `lts__t_sector_op_read_hit_rate.pct` (`%`)
- `lts__t_sector_op_write_hit_rate.pct` (`%`)
- `lts__t_sectors_op_read_lookup_hit.sum` (`sector`)
- `lts__t_sectors_op_read_lookup_miss.sum` (`sector`)
- `lts__t_sectors_op_write_lookup_hit.sum` (`sector`)
- `lts__t_sectors_op_write_lookup_miss.sum` (`sector`)
- `lts__d_sectors_fill_device.sum` (`sector`)
- `fbpa__dram_read_bytes`, `fbpa__dram_write_bytes` (base names discovered; not yet collected)

*(Note: `lts__l2_evict*` returned 0 matching base metrics on GA107.)*

## 2. Single-Pass vs Multi-Pass Collection (`512 KiB` `cudametry_streaming_copy_add_f32`)

Target: `cudametry-runner.exe --warmup-batches 10 --measured-batches 1 --launches-per-batch 10 --stream-bytes-per-buffer 262144 --stream-iters-per-batch 1`, selecting `--launch-skip 10 --launch-count 1` (`--clock-control base`, `--page raw`). All runs returned `rc=0` and `missing_requested_metrics=[]`.

| Set | Mode | Passes (`profiler__replayer_passes`) | Key Measured Values |
|---|---|---:|---|
| `setA_dram_dur` | `flushed_kernel_replay` | **`1`** | `dram_r=266,368 B`, `dram_w=165,248 B`, `dur=6,816 ns` |
| `setA_dram_dur` | `application_warmed` | **`1`** | `dram_r=267,776 B`, `dram_w=216,704 B`, `dur=6,848 ns` |
| `setB_l2_ops` | `flushed_kernel_replay` | `3` | `rd_hit=150`, `rd_miss=8,277`, `wr_hit=8,205`, `wr_miss=0` |
| `setB_l2_ops` | `application_warmed` | `3` | `rd_hit=122`, `rd_miss=8,289`, `wr_hit=8,205`, `wr_miss=0` |
| `setC_l2_rates` | `flushed_kernel_replay` | `3` | `rd_hit_rate=1.53%`, `wr_hit_rate=100.0%` |
| `setC_l2_rates` | `application_warmed` | `3` | `rd_hit_rate=1.59%`, `wr_hit_rate=99.88%` |
| `setD_dram_l2ops_dur` | `flushed_kernel_replay` | `3` | `dram_r=264,960 B`, `dram_w=202,752 B`, `rd_hit=150`, `rd_miss=8,277`, `wr_hit=8,205`, `wr_miss=0`, `dur=6,304 ns` |
| `setD_dram_l2ops_dur` | `application_warmed` | `3` | `dram_r=265,856 B`, `dram_w=176,896 B`, `rd_hit=123`, `rd_miss=8,314`, `wr_hit=8,205`, `wr_miss=7`, `dur=6,880 ns` |
| `setE_l2_fill` | `flushed_kernel_replay` | **`1`** | `fill_dev=8,356`, `rd_miss=8,315`, `wr_miss=45` |
| `setE_l2_fill` | `application_warmed` | **`1`** | `fill_dev=8,328`, `rd_miss=8,314`, `wr_miss=17` |

### Key Finding — Aggregate `~50%` L2 Hit Rate Decomposed
On `512 KiB` (`256 KiB / 32 B = 8,192` sectors per buffer):
- **Reads:** `~1.5–1.6%` L2 sector hit rate (`~8,277–8,314` read-lookup misses).
- **Writes:** `~99.9–100.0%` L2 sector hit rate (`8,205` write-lookup hits, `0–45` misses).
- Aggregate `lts__t_sector_hit_rate.pct` (`~50%`) simply averaged near-0% read hits with near-100% write hits. Aggregate hit rate alone cannot detect the L2→DRAM transition.

## 3. Diagnostic Elimination Probe (`256 KiB` per buffer, **1-pass** `setE_l2_fill`, ephemeral temp binary deleted)

PTX inspection of `k_copy_add` (`--gpu-architecture=compute_86 --std=c++20`) showed standard `ld.global.nc.f32` and `st.global.f32` with no explicit eviction hints.

| Case | `launch_skip` | Mode | Passes | `lts__d_sectors_fill_device.sum` | `rd_miss` | `wr_miss` |
|---|---:|---|---:|---:|---:|---:|
| `copy_sync` | `10` | `application_warmed` | `1` | `8,303` | `8,307` | `0` |
| `copy_nosync` | `10` | `application_warmed` | `1` | `8,303` | `8,305` | `0` |
| `copy_nosync` | `0` | `application_warmed` | `1` | `8,316` | `8,313` | `5` |
| `copy_nosync` | `10` | `flushed_kernel_replay` | `1` | `8,319` | `8,313` | `8` |
| `read_only_nosync` | `10` | `application_warmed` | `1` | `8,328` | `8,329` | `1` |
| `read_only_nosync` | `0` | `application_warmed` | `1` | `8,354` | `8,338` | `19` |
| `read_only_nosync` | `10` | `flushed_kernel_replay` | `1` | `8,338` | `8,329` | `11` |
| `read_twice_inkernel` | `0` | `flushed_kernel_replay` | `1` | `8,313` | `8,314` | `2` |
| `write_only_nosync` | `10` | `application_warmed` | `1` | `97` | `99` | `0` |
| `write_only_nosync` | `10` | `flushed_kernel_replay` | `1` | `122` | `112` | `11` |

### What This Rules Out vs What Remains Open
Ruled out for the `512 KiB` `rd_miss ≈ 8,305–8,329` observation:
1. Multi-pass application-replay variance (`setA` and `setE` ran in **1 pass** and still missed ~100% of `src`).
2. Intervening `cuStreamSynchronize` / `cuEventRecord` between launches (`copy_sync`: `8,307` vs `copy_nosync`: `8,305`).
3. Eviction/interference from `dst` writes (`read_only_nosync`: `8,329` at `skip=10` vs `8,338` at `skip=0`).
4. Explicit PTX eviction hints (`ld.global.nc.f32` / `st.global.f32`).

Still unresolved (do **not** guess):
- Whether `ncu`'s profiling hook/serialization on WDDM invalidates L2 before the profiled launch even with `--cache-control none`, or whether Windows WDDM / driver flushes L2 across kernel boundaries.
- In `read_twice_inkernel`, Pass 2 generated no additional L2 fills (`8,313` total fills for 2 passes), **but** because the indexing assigned each thread the same element on both passes (`256 KiB / 16 SMs = 16 KiB/SM`), Pass 2 may have hit **L1/TEX** rather than L2. Distinguishing L1 vs L2 reuse requires cross-SM remapping plus L1 metrics in Phase 2C.

## 4. Operational Recommendation for Phase 2C

1. **Stop calling cross-launch `application_warmed` "warm-cache profiling"** on this WDDM / `ncu 2025.3.1.0` setup — it has **not** established warm L2 reads, even in 1 pass. Treat it strictly as *unverified application-preconditioned profiling*, or focus NCU cache-residency tests on **flushed kernel replay** with in-kernel multi-pass reuse (explicitly separating L1 vs L2 hits via shifted/remapped indices and L1 counters).
2. Always include **operation-split L2 counters** (`setE` for 1-pass fills/misses, or `setC`/`setD` under flushed replay), **never** aggregate `lts__t_sector_hit_rate.pct` alone.
3. Keep the combined `copy_add` control alongside separate **read-focused** and **write-focused** diagnostic kernels (note `write_only_nosync` showed only `97–122` sector fills from device memory vs `8,303+` on `copy_add`/`read_only`).
4. `NUM_REGS` (`12` vs `16` on probe, `10` vs `16` on streaming) stays deferred to **Phase 2D**.
