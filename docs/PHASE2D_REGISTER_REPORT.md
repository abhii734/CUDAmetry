# Phase 2D — Register Resource Discrepancy Investigation (`SM 8.6` / `GA107`)

**Status:** **RESOLVED empirically** across `6` kernels using identical NVRTC PTX and `ptxas`-assembled cubin binaries (`Driver JIT` == `cubin` across every single kernel).
**Branch:** `phase2/ncu-memory-hierarchy` (continuing from `534e5e0`; nothing pushed or tagged).
**Published sanitized evidence:** [phase2d_registers_summary_sanitized.json](../benchmarks/reference/phase2/phase2d_registers_summary_sanitized.json) and [phase2d_probe_affine_cubin.csv](../benchmarks/reference/phase2/csv_fixtures/phase2d_probe_affine_cubin.csv). Raw `.ptx`, `.cubin`, `ptxas.log`, `cuobjdump`, `nvdisasm`, and `.ncu-rep` binaries remain archived locally in gitignored `benchmarks/results/phase2d_regs/`.

## Tool & Compilation Chain (Exact Same Binary Verified)

- **Probe:** [cpp/src/reg_probe_main.cpp](../cpp/src/reg_probe_main.cpp) (`cudametry-reg-probe`, compiled with `-Wall -Wextra -Wpedantic -Wshadow -Wconversion`, zero warnings).
- **Orchestrator:** [scripts/run_phase2d_registers.py](../scripts/run_phase2d_registers.py).
- **Compiler & binary tools:** NVRTC `13.0` (`--gpu-architecture=compute_86 --std=c++20`, trailing NUL from `nvrtcGetPTX` stripped before passing standalone PTX to `ptxas`), `D:\bin\ptxas.exe` (`V13.0.88`, `-v -arch=sm_86`), `D:\bin\cuobjdump.exe` (`V13.0.85`), `D:\bin\nvdisasm.exe` (`V13.0.85`), Driver `581.83`, Nsight Compute `2025.3.1.0` (`--clock-control base`).
- **Identity verification:** Every kernel was executed in **two** modes — `ptx_driver_jit` (exact saved `.ptx` loaded via `cuModuleLoadDataEx`) and `cubin_exact` (exact `ptxas`-assembled `.cubin` loaded via `cuModuleLoadDataEx`). Both passed exact correctness checks and produced **identical** `CU_FUNC_ATTRIBUTE_NUM_REGS`, `launch__registers_per_thread`, and `launch__registers_per_thread_allocated` values on **6/6** kernels.

## Complete Cross-Layer Comparison Table

| Kernel (`grid × block`) | `ptx_sha` / `cub_sha` (12 hex) | PTX `.reg` declarations | SASS `max R` (`UR`) | `ptxas` / `cuobjdump` `REG` / `EIATTR_REGCOUNT` | Driver `NUM_REGS` (PTX & cubin) | NCU `launch__registers_per_thread` | NCU `launch__registers_per_thread_allocated` | NCU `occ_limit_registers` (blocks/SM) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `cudametry_empty` (`1×1`) | `a4c5e554a60c` / `660a1a76d508` | *(none)* | `R1` (`0`) | **`4`** | **`4`** | **`16`** | **`512`** | `128` |
| `cudametry_streaming_copy_add_f32` (`4×256`) | `034046e52789` / `1b0ff017d81b` | `%p<2> %f<4> %r<6> %rd<8>` | `R7` (`1`) | **`10`** | **`10`** | **`16`** | **`16`** | `16` |
| `cudametry_probe_affine_f32` (`4×256`) | `570770751d88` / `a70774bf6955` | `%p<2> %f<4> %r<6> %rd<11>` | `R9` (`1`) | **`12`** | **`12`** | **`16`** | **`16`** | `16` |
| `cudametry_l2_coop_barrier_ctrl` (`16×256`) | `c3bc67fb3434` / `c3c5256a43eb` | `%p<7> %f<2> %r<33> %rd<11>` | `R12` (`3`) | **`15`** | **`15`** | **`16`** | **`16`** | `16` |
| `cudametry_l2_coop_read_cg` (`16×256`) | `c3bc67fb3434` / `c3c5256a43eb` | `%p<9> %f<13> %r<40> %rd<17>` | `R15` (`3`) | **`18`** | **`18`** | **`18`** | **`24`** | `10` |
| `cudametry_l2_coop_read_default` (`16×256`) | `c3bc67fb3434` / `c3c5256a43eb` | `%p<9> %f<13> %r<41> %rd<15>` | `R16` (`3`) | **`19`** | **`19`** | **`19`** | **`24`** | `10` |

*(Note: all three cooperative kernels share the exact same `.ptx` and `.cubin` module. All `6/6` kernels have `STACK:0`, `SHARED:0`, `LOCAL:0`, `EIATTR_MAXREG_COUNT = 0xff`.)*

## What Caused the Earlier `12 vs 16`, `10 vs 16`, and `18 vs 18` Observations

1. **NOT a PTX-vs-cubin or Driver-JIT-vs-`ptxas` compiler difference:**
   - `ptxas`, `cuobjdump --dump-resource-usage`, ELF `EIATTR_REGCOUNT`, Driver-JIT-from-PTX `CU_FUNC_ATTRIBUTE_NUM_REGS`, and exact-cubin `CU_FUNC_ATTRIBUTE_NUM_REGS` agree identically across all **6/6** kernels (`4, 10, 12, 15, 18, 19`).
2. **NOT `8`-register rounding inside `launch__registers_per_thread`:**
   - `coop_read_cg` (`18`) reports `launch__registers_per_thread = 18` (not `24`), and `coop_read_default` (`19`) reports `19` (not `24`).
   - Across all **6/6** kernels, **`launch__registers_per_thread == max(16, EIATTR_REGCOUNT)`** (`4→16`, `10→16`, `12→16`, `15→16`, `18→18`, `19→19`).
3. **Hardware warp-allocation granularity IS reflected in `launch__registers_per_thread_allocated`:**
   - For the five `block_x = 256` (`8`-warp) kernels:
     - `EIATTR_REGCOUNT` `10, 12, 15` → `launch__registers_per_thread_allocated = 16` (`512` regs/warp; `floor(65,536 / (8 * 512)) = 16` blocks/SM, matching `occ_limit_registers = 16`).
     - `EIATTR_REGCOUNT` `18, 19` → `launch__registers_per_thread_allocated = 24` (`768` regs/warp; `floor(65,536 / (8 * 768)) = 10` blocks/SM, matching `occ_limit_registers = 10`).
     - Matches `ceil(max(16, EIATTR_REGCOUNT) / 8) * 8` (`256`-reg/warp granularity with a `512`-reg/warp minimum).
   - For `cudametry_empty` (`block_x = 1`, `thread_count = 1`, `EIATTR_REGCOUNT = 4`):
     - `launch__registers_per_thread_allocated = 512` (`512` regs/warp ÷ `1` thread in the block) and `occ_limit_registers = 128` (`floor(65,536 / 512) = 128` blocks/SM), independently confirming the `512`-register-per-warp minimum allocation on `GA107` (`sm_86`).

## Semantics of Each Measurement

| Measurement | What It Actually Represents |
|---|---|
| PTX `.reg` declarations | Virtual SSA-style register pools before register allocation; unrelated to final hardware register count (e.g., `coop_read_cg` declares `%r<40> %rd<17> %f<13>` yet compiles to `REG:18`). |
| SASS `max R` index | Highest vector register index referenced in disassembled instructions (`R0..max_R`). On all **6/6** kernels, `EIATTR_REGCOUNT == max_R_index + 3` (i.e., `max_R_index + 1` plus `2` additional accounted registers; internal hardware purpose of the `+2` is not assumed here). |
| `ptxas` `"Used N registers"` / `cuobjdump REG:` / ELF `EIATTR_REGCOUNT` | Compiler-emitted per-thread register requirement stored in the cubin metadata. |
| Driver `CU_FUNC_ATTRIBUTE_NUM_REGS` | Matches `EIATTR_REGCOUNT` exactly (`4, 10, 12, 15, 18, 19`) for both PTX Driver-JIT and loaded cubins. |
| NCU `launch__registers_per_thread` | Per-thread register value seen at launch — empirically `max(16, EIATTR_REGCOUNT)` across all 6 kernels on `GA107` (`sm_86`). Does **not** round `18` or `19` up to `24`. |
| NCU `launch__registers_per_thread_allocated` | Actual hardware register-file allocation divided by block thread count (`512` regs/warp minimum, `256` regs/warp step: `16` regs/thread for `10/12/15` at `block=256`, `24` regs/thread for `18/19` at `block=256`, `512` for `empty` at `block=1`). Drives `launch__occupancy_limit_registers`. |
| NCU `tpc__sm_rf_registers_allocated.sum` | Cumulative cycle-weighted hardware register-file allocation counter (`167,936` on `empty`, `29.9M` on `streaming_copy_add`, `30.5M` on `probe_affine`, `1.18B` on `coop_read_cg`). |

## Residual Open Details (Minor, Explicitly Preserved)

- **Why `EIATTR_REGCOUNT == max_R_index + 3` across all 6/6 kernels** (exact `2`-register difference between `0..max_R_index` and `EIATTR_REGCOUNT`): recorded verbatim without asserting an undocumented internal slot assignment.
- **Why NCU `launch__registers_per_thread` applies a floor of `16` on `sm_86`** (even though `EIATTR_REGCOUNT` is `4, 10, 12, 15` and `18/19` remain unrounded): empirically verified on `6/6` kernels; aligns with the `512`-register/warp (`16 × 32`) minimum allocation shown by `empty`, though NVIDIA's internal driver/profiler launch-record mapping is not assumed without source confirmation.
- **Important distinction:** Do **not** describe all NCU register metrics as interchangeable with the rounded compiler count. Preserve `CU_FUNC_ATTRIBUTE_NUM_REGS`, `launch__registers_per_thread`, and `launch__registers_per_thread_allocated` separately alongside launch configuration (`grid`, `block`, `thread_count`).
- **Previously observed `12 vs 16` (`probe_affine`), `10 vs 16` (`streaming_copy_add`), and `18 vs 18` (`coop_read_cg`) discrepancy:** **closed** — the Driver API reports `EIATTR_REGCOUNT` (`12, 10, 18`), NCU `launch__registers_per_thread` reports `max(16, EIATTR_REGCOUNT)` (`16, 16, 18`), and NCU `launch__registers_per_thread_allocated` reflects the `512` regs/warp minimum / `256` regs/warp step divided by block threads (`16, 16, 24` at `block=256`; `512` for `empty` at `block=1`).
- **Residual unexplained metadata:** `EIATTR_REGCOUNT == max_R_index + 3` (`+2` extra registers beyond `R0..max_R`) across all 6/6 kernels remains explicitly unexplained; no undocumented hardware slot assignment is asserted.
