# Known Limitations & Environment Caveats (`v0.0.1`)

## 1. Host Compiler: MinGW GCC `16.2.0` (Project-Specific Choice)

NVIDIA's officially supported Windows CUDA host compiler for `nvcc` is **MSVC**, not MinGW GCC. CUDAmetry intentionally avoids `nvcc` and MSVC by using pure C++20 with dynamic loading of `nvcuda.dll`, `nvrtc64_*.dll`, and `nvml.dll`.

- Headers `<cuda.h>`, `<nvrtc.h>`, and `<nvml.h>` from CUDA Toolkit `13.0.3` compile cleanly under WinLibs GCC `16.2.0` with `-std=c++20 -Wall -Wextra -Wpedantic`.
- Because `GetProcAddress` returns `FARPROC`, CUDAmetry casts through `void*` to avoid `-Wcast-function-type` warnings.
- Linking with `-static-libgcc -static-libstdc++ -static` produces a standalone executable with no runtime dependency on WinLibs DLLs.
- MSVC build compatibility has **not** been tested yet (no Visual Studio Build Tools installed on the reference machine).

## 2. Windows WDDM Driver Model & Laptop Variability

Measurements on the reference `RTX 2050 Laptop GPU` run under **WDDM** (not TCC/Linux) with a **50 W** power ceiling, **87 C** target temperature, and **no application clock locking**:

- Empty-kernel amortized timing (`~5.7–6.2 µs/launch` in the committed reference batch; `~6.9–7.1 µs/launch` in an earlier preliminary batch) reflects WDDM host submission and OS scheduling jitter (`stream_elapsed` tracks `host_submit`), **not** isolated empty-kernel GPU execution latency.
- Idle GPU starts in `P8` (`210 MHz` SM / `375 MHz` mem, `PCIe Gen 1 x8`) and ramps during warmup (`1455–1852 MHz` SM / `7001 MHz` mem, `PCIe Gen 4 x8`). Runs that start in `P8` or change SM clock emit warnings automatically.
- Back-to-back sessions on a warm machine are preliminary evidence under the observed operating conditions, not independent replications across cold starts, ambient thermals, or distinct machine states.
- Results from this laptop must not be generalized to other GPUs, drivers, or Linux/TCC environments.

## 3. Unresolved Register Count Observation (Phase 0 Probe)

During Phase 0 validation on `cudametry_probe`:
- Driver API `cuFuncGetAttribute(CU_FUNC_ATTRIBUTE_NUM_REGS)` reported **`12`**.
- Nsight Compute `2025.3.1.0` `Launch Statistics` (`Registers Per Thread`) reported **`16`**.

CUDAmetry records Driver API `CU_FUNC_ATTRIBUTE_NUM_REGS` verbatim and does **not** reconcile or guess the cause of this difference. Controlled side-by-side comparison of PTX, compiled SASS, and NCU metrics is deferred to Phase 2.

## 4. Algorithmic Bandwidth vs Physical DRAM Traffic

The `streaming_copy_add` benchmark reports effective bandwidth derived from algorithmic bytes (`8 B/element/launch`). Hardware-counter verification of actual DRAM/L2 sector traffic is deferred to Phase 2.

## 5. Nsight Compute Baseline & Locale Formatting (for Phase 2)

- The reference machine's baseline Nsight Compute version is **`2025.3.1.0`** (build `36398880`), matching CUDA Toolkit `13.0.3`. (Earlier Phase 0 inspection observed `2026.4.1.0`, which the CUDA `13.0.3` installer replaced.)
- On the reference Windows locale, `ncu --csv` emits `en-IN` lakh/crore comma grouping (e.g., `"6,80,00,00,000"`, `"1,86,944"`). Phase 2's parser must explicitly handle locale-formatted numbers or request raw/locale-neutral output.

## 6. Windows Platform Scope & Workspace Notes

- `v0.0.1` supports Windows x64 only (Win32 `LoadLibraryExW` / `AddDllDirectory` / `QueryPerformanceCounter` / `RegGetValueW`).
- The repository lives inside OneDrive; `build/` and `benchmarks/results/` artifacts are gitignored. For latency-sensitive multi-run studies, prefer writing `--output` outside synced folders if background sync contention is observed.
- Only single-GPU execution (`--device 0` tested) has been validated.
