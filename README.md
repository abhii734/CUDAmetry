# CUDAmetry

GPU Performance Characterization & Bottleneck Diagnosis Toolkit.

**Current milestone:** `v0.0.1` — Native Measurement Prototype (Phase 1 complete).

CUDAmetry complements DeepCore: instead of replacing NVIDIA Nsight Compute or Nsight Systems, it builds a reproducible experimental runner that separates `host_submit`, `stream_elapsed`, and `end_to_end` timing, preserves raw measurement samples, and documents assumptions and limitations explicitly.

## v0.0.1 Scope

Implemented:
- Native C++20 runner (`cudametry-runner.exe`) using dynamically loaded CUDA Driver API (`nvcuda.dll`), NVRTC (`nvrtc64_*.dll` + sibling `nvrtc-builtins64_*.dll`), and optional NVML (`nvml.dll`).
- Zero `nvcc` / MSVC / CUDA import-library dependency (`cuda.lib` / `nvrtc.lib` are not linked).
- Device inventory queried via official named `CU_DEVICE_ATTRIBUTE_*` constants from `<cuda.h>`, separated from live NVML telemetry snapshots before and after runs.
- NVRTC runtime compilation (`--gpu-architecture=compute_86 --std=c++20` by default on SM 8.6) → PTX loading via `cuModuleLoadDataEx` with JIT logs and `CUfunction_attribute` metadata.
- Bit-for-bit verified probe kernel (`cudametry_probe_affine_f32`, `1024` elements).
- Empty-kernel batched launch timing (`host_submit`, `stream_elapsed`, `end_to_end` reported separately — not isolated empty-kernel GPU latency).
- Global-memory streaming copy-add benchmark (`128 MiB` total device buffers default = `128×` GA107 `1 MiB` L2, full element-by-element verification outside timed region, documented algorithmic effective bandwidth).
- Versioned RFC 8259 JSON output (`schema_version: 0.1.0`, versioned independently of `app_version: 0.0.1`) validated against [schemas/result_v0.1.0.schema.json](schemas/result_v0.1.0.schema.json).

Deferred to later phases:
- Nsight Compute (`ncu`) orchestration & metric normalization (Phase 2).
- Full memory-hierarchy sweeps (L2 vs DRAM, strided access), CUDA Graph replay, and host–GPU transfer benchmarks.
- Analysis engine, Roofline model, and automated bottleneck classification.
- Shared-memory bank conflicts, register-pressure/occupancy sweeps, CUPTI, and web dashboard.

## Tested Environment (Frozen Baseline)

- **OS:** Windows 11 Home Single Language x64 (`10.0.26300`, Build `26300`)
- **Host:** HP Victus 15-fa1xxx (`i5-13420H`, `23.65 GiB` RAM)
- **GPU:** `NVIDIA GeForce RTX 2050` Laptop GPU (`GA107`, SM `8.6`, `16` SMs, `4096 MiB` VRAM, `1 MiB` L2, `64`-bit bus, `WDDM`, `50 W` max power)
- **NVIDIA Driver:** `581.83` (CUDA Driver API `13.0`)
- **CUDA Toolkit:** `13.0.3` (installed at `D:\`; `NVRTC 13.0.88`, `bin\x64\` DLL layout)
- **Nsight Compute (baseline for Phase 2):** `2025.3.1.0` (build `36398880`)
- **Host compiler:** WinLibs GCC `16.2.0` (`MinGW-w64 x86_64-ucrt-posix-seh`) — see [docs/LIMITATIONS.md](docs/LIMITATIONS.md)
- **Build tools:** CMake `4.4.4`, Ninja `1.13.2`
- **Python (integration tests):** `3.13.14` (`pytest`, `jsonschema`, `numpy`)

## Build

No hardcoded paths are required; CMake locates `cuda.h` / `nvrtc.h` via `CUDAMETRY_CUDA_PATH`, `CUDA_PATH`, `CUDA_PATH_V13_0`, or the Windows `HKLM` `CUDA_PATH` registry entry.

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++
cmake --build build --parallel
```

Override CUDA headers manually if needed: `-DCUDAMETRY_CUDA_INCLUDE_DIR=<path-to-include>`.

## Run

```powershell
# Full default run (100 warmup batches, 30 measured batches, B=1000 empty launches, 64 MiB/buffer streaming)
.\build\cudametry-runner.exe --output benchmarks\results\session_1.json

# Device inventory only
.\build\cudametry-runner.exe --skip-benchmarks

# Show all flags
.\build\cudametry-runner.exe --help
```

## Tests

```powershell
# C++ unit tests (offline, no GPU required)
ctest --test-dir build --output-on-failure

# Python GPU integration & JSON schema tests (runs on actual GPU)
python -m pytest tests/integration/test_runner_gpu.py -v
```

## Versioning Policy

`app_version` (`0.0.1`) and `schema_version` (`0.1.0`) are versioned independently:
- `app_version` tracks the native runner executable release.
- `schema_version` tracks the JSON result-format contract (`schemas/result_v0.1.0.schema.json`); breaking field changes bump the schema version regardless of whether `app_version` changes.

## Verification Snapshot (RTX 2050, Sanitized Reference Dataset)

Committed sanitized artifacts live in [benchmarks/reference/](benchmarks/reference/) (`session_{1,2,3}_sanitized.json`, captured `2026-12-20T08:19:20Z`–`08:19:23Z` with default config: `warmup=100`, `measured=30`, `B=1000`, `128 MiB` total streaming buffers).

| Session | Telemetry (start → end) | Empty `host_submit` (ns/launch) | Empty `stream_elapsed` (ns/launch) | Empty `end_to_end` (ns/launch) | Streaming `eff_bw` SI (GB/s) / IEC (GiB/s) | Correctness |
|---|---|---:|---:|---:|---:|---|
| 1 | `P0 1500 MHz` → `P0 1500 MHz` (`59→59 C`, `Gen4 x8`) | `6225.8` (`MAD 87.3`) | `6238.8` (`MAD 88.6`) | `6242.9` (`MAD 95.8`) | `104.927` (`MAD 0.384`) / `97.721` | PASS (`16,777,216` elems) |
| 2 | `P0 1500 MHz` → `P0 1852 MHz` (`59→60 C`, `Gen4 x8`) | `5742.6` (`MAD 84.2`) | `5768.7` (`MAD 84.0`) | `5772.0` (`MAD 83.9`) | `104.608` (`MAD 0.405`) / `97.424` | PASS (`16,777,216` elems) |
| 3 | `P0 1852 MHz` → `P0 1852 MHz` (`61→60 C`, `Gen4 x8`) | `5769.6` (`MAD 131.8`) | `5796.9` (`MAD 143.4`) | `5800.1` (`MAD 143.0`) | `104.523` (`MAD 0.508`) / `97.345` | PASS (`16,777,216` elems) |

Values shown are medians across 30 measured batches.

- **Interpretation (launch):** `stream_elapsed` is the amortized CUDA stream event interval across `B = 1000` launches. Because host submission is slower than an empty kernel, `stream_elapsed` tracks `host_submit` (including inter-launch gaps) and must **not** be quoted as isolated empty-kernel GPU execution latency. (An earlier back-to-back batch on the same machine measured `~6.9–7.1 µs/launch` under higher OS/scheduling jitter.)
- **Interpretation (repeatability):** Three preliminary back-to-back benchmark sessions showed consistent algorithmic effective bandwidth under the observed operating conditions. They are not independent replications across cold starts, ambient thermals, or distinct machine states.
- **Interpretation (bandwidth):** Streaming throughput is **stream-interval effective bandwidth** computed from **algorithmic bytes** (`8 B/element/launch`, `128 MiB` total device buffers) divided by `stream_elapsed` (not isolated kernel throughput, and not physical DRAM counter bandwidth). For large default buffers, host submission gaps are small relative to kernel runtime, but short or L2-resident configurations can include gap overhead.

See [docs/METHODOLOGY.md](docs/METHODOLOGY.md) and [docs/LIMITATIONS.md](docs/LIMITATIONS.md).

## License

MIT — see [LICENSE](LICENSE).
