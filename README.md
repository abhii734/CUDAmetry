# CUDAmetry

GPU Performance Characterization & Bottleneck Diagnosis Toolkit.

**Current milestone:** Phase 1 (`v0.0.1`) and Phase 2 (Nsight Compute integration, L2-to-DRAM characterization, and register resource forensics) complete on **`NVIDIA GeForce RTX 2050 Laptop GPU` (`GA107`, SM `8.6`, Windows 11 WDDM)**. Cross-architecture validation is not yet established.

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

Implemented (Phase 2 — Nsight Compute & Memory Hierarchy Characterization):
- Explicit-path Nsight Compute CLI (`ncu 2025.3.1.0`) adapter with `.ncu-rep` and raw CSV preservation, locale-safe CSV parsing (incl. Windows `en-IN` grouping), and schema-validated output ([schemas/ncu_profile_v0.1.0.schema.json](schemas/ncu_profile_v0.1.0.schema.json)).
- Controlled single-CTA (`cudametry-l2-probe`) and cooperative multi-CTA (`cudametry-l2-coop-probe`, `cudametry-l2-sweep`) `ld.global.cg.f32` L2 reuse experiments plus a zero-data cooperative barrier control (`barrier_ctrl`), `write_only` control, and untouched Phase 1 `copy_add` control.
- Full randomized unprofiled working-set sweep (`64 KiB`–`256 MiB`, `460/460` correct, `n = 5` paired reps, disjoint `16 MiB` clock precondition) and `160/160` single-pass (`profiler__replayer_passes = 1.0`) NCU transition-region captures (`768 KiB`–`1.25 MiB`).
- Register forensic tool (`cudametry-reg-probe`) reconciling NVRTC PTX, `ptxas`, `cuobjdump`, `nvdisasm`, Driver API `CU_FUNC_ATTRIBUTE_NUM_REGS`, and NCU register metrics on identical binaries.

Deferred to later phases:
- Phase 3: latency, eligible warps, scheduler issue activity, and occupancy interaction on `GA107`.
- Analysis engine, Roofline model, and automated bottleneck classification.
- CUDA Graph replay, host–GPU transfer benchmarks, shared-memory bank conflicts, CUPTI, and web dashboard.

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

# Python offline unit tests (no GPU required)
$env:PYTHONPATH = "src"
python -m pytest tests/unit -v

# Python GPU integration & JSON schema tests (runs on actual RTX 2050 GPU)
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

## Phase 2 Research Summary (`RTX 2050`, `GA107` / SM `8.6`, WDDM)

Sanitized, auditable evidence lives in [benchmarks/reference/phase2/](benchmarks/reference/phase2/) ([manifest.json](benchmarks/reference/phase2/manifest.json), all `460` unprofiled runs with raw timing samples, all `160` single-pass NCU transition captures, Phase 2D register summary, `5` representative raw CSV fixtures, and `4` plots). Original binary `.ncu-rep` files remain archived locally.

### 1. L2-to-DRAM Working-Set Transition ([Full Unprofiled Report](docs/PHASE2C5_FULL_SWEEP_REPORT.md) · [NCU Transition Report](docs/PHASE2C5_NCU_TRANSITION_REPORT.md))

The RTX 2050's L2 behavior changes progressively around the nominal `1 MiB` capacity depending on workload and access pattern (`16` cooperative CTAs does not verify `16`-SM participation; default context `CU_LIMIT_PERSISTING_L2_CACHE_SIZE = 192 KiB`, `CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW.num_bytes = 0`):
- **`768 KiB`:** mostly L2-resident (`read_H` `p2 - p1`: `99.6–100.2%`, `read_M` `p2 - p1`: `0.0–1.2%`).
- **`896 KiB`:** mostly L2-resident (`read_H`: `99.1–100.1%`, `read_M`: `0.0–3.3%`, plus one flagged non-TEX fill spike at `37.5%`).
- **`1 MiB`:** empirical transition region with partial, run-dependent eviction (`read_H`: `82.6–98.2%` across `5/5` clean captures; `read_M`: `5.8–11.0%` across `4/5` clean captures, plus one flagged spike where `p2_fill = 78,997 > L1_ld = 65,711`).
- **`1.125–1.25 MiB`:** miss-dominated (`20/20` captures at `read_H`: `0.0–0.4%`, `read_M`: `99.8–100.0%`).
- **Workload-specific throughput step:** `read_cg p2` algorithmic rate (decimal GB/s, **not** physical DRAM bandwidth; SM clocks `1455–1860 MHz`) fell from `60.65 GB/s` (`1 MiB`) to `37.79 GB/s` (`1.125 MiB`, **`-37.7%`**). `copy_add` (`alloc = 2N`) stepped between `buf = 512 KiB` (`1 MiB` total touched) and `buf = 768 KiB` (`1.5 MiB` total touched).
- **Large-working-set algorithmic rates (`32–256 MiB`, workload-dependent):** `read_cg` `48–55 GB/s`, `copy_add` `103–104 GB/s`, `write_only` `106–109 GB/s`.
- **Write traffic accounting:** Against **total** algorithmic writes across all passes (`2N` for `p2`), `write_only` measured `0.38–0.97×` `dram__bytes_write.sum` (no `2×` write amplification; bimodal flush clustering preserved as unresolved).
- **Single-pass NCU constraint:** `(TEX_rh, TEX_rm)` and `(L2_wh, L2_wm)` force `3`-pass replay on GA107 and cannot be summed across multi-pass runs near capacity; Phase 2C.5 uses independent `1`-pass streams (`read_H`, `read_M`, `write_WH`, `write_WM`).

![Phase 2C.5 Unprofiled Working-Set Sweep vs Total Touched Footprint](benchmarks/reference/phase2/plots/unprofiled_working_set_sweep.png)

![Phase 2C.5 Single-Pass NCU Transition Study](benchmarks/reference/phase2/plots/ncu_single_pass_transition.png)

### 2. Register Resource Forensics ([Register Report](docs/PHASE2D_REGISTER_REPORT.md))

Tested on `6` kernels using **both** Driver-JIT-from-PTX and identical `ptxas -v -arch=sm_86`-assembled cubins (exact match across both paths):

| Kernel (`grid × block`) | `ptxas` / `EIATTR_REGCOUNT` / Driver `NUM_REGS` | NCU `launch__registers_per_thread` | NCU `launch__registers_per_thread_allocated` | `occ_limit_registers` |
|---|---:|---:|---:|---:|
| `cudametry_empty` (`1×1`) | `4` | `16` | `512` | `128` |
| `cudametry_streaming_copy_add_f32` (`4×256`) | `10` | `16` | `16` | `16` |
| `cudametry_probe_affine_f32` (`4×256`) | `12` | `16` | `16` | `16` |
| `cudametry_l2_coop_barrier_ctrl` (`16×256`) | `15` | `16` | `16` | `16` |
| `cudametry_l2_coop_read_cg` (`16×256`) | `18` | `18` | `24` | `10` |
| `cudametry_l2_coop_read_default` (`16×256`) | `19` | `19` | `24` | `10` |

- `CU_FUNC_ATTRIBUTE_NUM_REGS` (compiler/ELF `EIATTR_REGCOUNT`), `launch__registers_per_thread` (empirically `max(16, EIATTR_REGCOUNT)` across `6/6`), and `launch__registers_per_thread_allocated` (`512` regs/warp minimum, `256` regs/warp step divided by block threads) are **distinct metrics** and are never treated as interchangeable.
- Residual unexplained metadata: `EIATTR_REGCOUNT == max_R_index + 3` (`+2` registers beyond `R0..max_R`) across all `6/6` kernels.

### Phase 2 Checkpoint Reports

- [PHASE2B_CHECKPOINT.md](docs/PHASE2B_CHECKPOINT.md) · [PHASE2B1_CHECKPOINT.md](docs/PHASE2B1_CHECKPOINT.md) · [PHASE2C_PILOT_CHECKPOINT.md](docs/PHASE2C_PILOT_CHECKPOINT.md) · [PHASE2C4_COOP_CHECKPOINT.md](docs/PHASE2C4_COOP_CHECKPOINT.md) · [PHASE2C5_PILOT_CHECKPOINT.md](docs/PHASE2C5_PILOT_CHECKPOINT.md) · [PHASE2C5_FULL_SWEEP_REPORT.md](docs/PHASE2C5_FULL_SWEEP_REPORT.md) · [PHASE2C5_NCU_TRANSITION_REPORT.md](docs/PHASE2C5_NCU_TRANSITION_REPORT.md) · [PHASE2D_REGISTER_REPORT.md](docs/PHASE2D_REGISTER_REPORT.md)

## License

MIT — see [LICENSE](LICENSE).
