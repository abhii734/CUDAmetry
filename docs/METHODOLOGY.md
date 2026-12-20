# Methodology (`v0.0.1`)

## 1. Execution & Compilation Separation

All NVRTC runtime compilation (`--gpu-architecture=compute_<CC> --std=c++20`), PTX loading (`cuModuleLoadDataEx`), buffer allocation (`cuMemAlloc_v2`), host initialization, HtoD transfers (`cuMemcpyHtoD_v2`), DtoH readback (`cuMemcpyDtoH_v2`), and full element-by-element host verification happen strictly **outside** the timed region.

No Nsight Compute profiling runs occur during unprofiled timing runs.

## 2. Controlled Windows DLL Loading

CUDA Toolkit 13.0 on Windows places `nvrtc64_130_0.dll` and `nvrtc-builtins64_130.dll` in `<CUDA_PATH>\bin\x64\` (older toolkits use `bin\`). Because `nvrtcCompileProgram` dynamically loads its sibling builtins DLL at compile time, CUDAmetry:

1. Normalizes paths (handling trailing slashes and doubled separators such as `D:\\bin\x64`).
2. Resolves the target DLL strictly from `--nvrtc-path` (no fallback if provided), else `CUDAMETRY_CUDA_PATH`, else process `CUDA_PATH`, else Windows `HKLM` `CUDA_PATH`.
3. Calls `SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_DEFAULT_DIRS)` once per process and registers the NVRTC directory with RAII-scoped `AddDllDirectory` / `RemoveDllDirectory`.
4. Loads the main DLL with `LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_USER_DIRS | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS` and verifies the sibling `nvrtc-builtins64_<maj><min>.dll` exists.
5. Never modifies system `PATH` or legacy process-wide `SetDllDirectoryW`.

## 3. Three-Way Timing Bracket

Each warmup and measured batch executes the exact sequence:

1. `cuStreamSynchronize(stream)` (ensure idle stream boundary).
2. `cuEventRecord(ev_start, stream)`.
3. `t0 = QueryPerformanceCounter()`.
4. `B` back-to-back `cuLaunchKernel` calls (no sync or event calls inside loop).
5. `t1 = QueryPerformanceCounter()`.
6. `cuEventRecord(ev_stop, stream)`.
7. `cuStreamSynchronize(stream)`.
8. `t2 = QueryPerformanceCounter()`.
9. `cuEventElapsedTime(&gpu_ms, ev_start, ev_stop)`.

The three reported quantities remain distinct:

- **`host_submit` (`t1 - t0`):** host CPU API submission time for `B` `cuLaunchKernel` calls only.
- **`stream_elapsed` (`stream_elapsed_ms` / `stream_elapsed` per launch):** elapsed CUDA stream interval between `ev_start` and `ev_stop` divided by `launches_per_batch` (when amortized). For empty kernels where `host_submit` exceeds kernel execution time, `stream_elapsed` tracks inter-launch host-side arrival gaps and must **not** be reported as isolated empty-kernel GPU execution latency. Phase 2 will compare this against per-kernel durations reported by Nsight Compute.
- **`end_to_end` (`t2 - t0`):** wall-clock time from first launch call through trailing `cuEventRecord(ev_stop)` and `cuStreamSynchronize` completion.

Defaults: `warmup_batches = 100`, `measured_batches = 30`, `launches_per_batch = 1000` (empty kernel), `iters_per_batch = 1` (streaming).

## 4. Streaming Copy-Add Byte Accounting

Kernel: `dst[i] = src[i] + 1.0f`, with deterministic input `src[i] = float(i & 1023)` (all values in `[0, 1024]` are exact in IEEE-754 `float`, allowing bit-for-bit verification of every element). `dst` is initialized to `-1.0f` before timing.

Default buffers: `64 MiB` `src` + `64 MiB` `dst` = **`128 MiB` total device buffers** (`128×` the RTX 2050's `1 MiB` L2 cache).

- `algorithmic_bytes_read_per_launch = N * sizeof(float)`
- `algorithmic_bytes_written_per_launch = N * sizeof(float)`
- `algorithmic_total_bytes_per_launch = 2 * N * sizeof(float)`
- `effective_bandwidth_gb_per_s = (algorithmic_total_bytes_per_launch * iters_per_batch) / (stream_elapsed_ms * 1e-3) / 1e9`
- `effective_bandwidth_gib_per_s = (algorithmic_total_bytes_per_launch * iters_per_batch) / (stream_elapsed_ms * 1e-3) / (2^30)`

**Important distinction:** this metric is **stream-interval algorithmic effective bandwidth**, not isolated kernel throughput and not physical DRAM bandwidth. For default `128 MiB` streaming buffers, host submission gaps are relatively small compared with kernel execution, but shorter or L2-resident configurations can include inter-launch gap overhead inside `stream_elapsed`. In addition, cache hits, store-side sector traffic, DRAM write amplification, alignment, and overhead can cause physical DRAM traffic to differ from algorithmic bytes. Physical traffic validation requires hardware counters (`ncu`) in Phase 2.

## 5. Statistics & Raw Sample Preservation

Every summary reports `count`, `min`, `p10`, `median`, `mean`, `p90`, `max`, sample `stddev` (denominator `n - 1`, `0` when `n < 2`), and `mad` (median absolute deviation around the median). Percentiles use linear interpolation at `p * (n - 1)` (matching `numpy.percentile` default). All raw per-batch and per-launch samples are retained verbatim in the JSON output.

## 6. Device Inventory vs Live Telemetry

Static device properties are queried through the CUDA Driver API using official named `CU_DEVICE_ATTRIBUTE_*` constants from `<cuda.h>` (no hardcoded enum integers). Live telemetry (temperature, SM/memory clocks, power, P-state, PCIe link gen/width, clock event reasons bitmask, memory usage) is sampled optionally via `nvml.dll` immediately before and after the benchmark phase so clock ramps or throttling remain visible.

## 7. Schema vs Application Versioning

`app_version` (`0.0.1`) and `schema_version` (`0.1.0`) evolve independently:
- `app_version` identifies the native runner executable.
- `schema_version` identifies the JSON result contract defined by `schemas/result_v0.1.0.schema.json`. Breaking JSON field renames or structural changes increment `schema_version` independently of `app_version`.

## 8. Reference Dataset vs Local Diagnostics

Full unsanitized diagnostic JSONs stay gitignored under `benchmarks/results/`. Sanitized public reference runs (GPU UUID, local paths, and machine-identifying strings redacted while preserving all raw samples and passing schema validation) are committed under `benchmarks/reference/`.
