# Phase 2C.5 Part B & C — Single-Pass NCU Transition Validation & Write Accounting

**Status:** Complete (`160/160` captures at `profiler__replayer_passes = 1.0`, `0` non-single-pass captures, `0` missing metrics, all schema-validated); stopped for review before any broader NCU sweep or Phase 2D.
**Branch:** `phase2/ncu-memory-hierarchy` (continuing from `117cc85`; nothing pushed or tagged).
**Published sanitized evidence:** [ncu_transition_160_sanitized.json](../benchmarks/reference/phase2/ncu_transition_160_sanitized.json), representative raw CSV fixtures in [csv_fixtures/](../benchmarks/reference/phase2/csv_fixtures/), [ncu_single_pass_transition.png](../benchmarks/reference/phase2/plots/ncu_single_pass_transition.png), and [write_only_alg_write_ratio.png](../benchmarks/reference/phase2/plots/write_only_alg_write_ratio.png). Original binary `.ncu-rep` files remain archived locally in gitignored `benchmarks/results/`.

## 1. Persisting-L2 Context & Stream Policy Audit

Added optional Driver API symbol loads for `cuCtxGetLimit` and `cuStreamGetAttribute` in [cuda_driver.hpp](../cpp/include/cudametry/cuda_driver.hpp) and [cuda_driver.cpp](../cpp/src/cuda_driver.cpp), and recorded `l2_policy` directly in [l2_sweep_main.cpp](../cpp/src/l2_sweep_main.cpp):

| Query | Value |
|---|---:|
| `CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE` | `1,048,576 B` (`1 MiB`) |
| `CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE` | `720,896 B` (`704 KiB`) |
| `CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE` | `134,213,632 B` (`~128 MiB`) |
| `cuCtxGetLimit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE)` (default ctx) | **`196,608 B` (`192 KiB`)** |
| NCU `launch__persisting_l2_cache_size` | **`196,608 B` (`192 KiB`)** |
| `cuStreamGetAttribute(CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW)` | `base_ptr = 0`, `num_bytes = 0`, `hit_ratio = 0`, `hit_prop = NORMAL`, `miss_prop = NORMAL` |

- The default CUDA context reserves a `192 KiB` persisting-L2 limit with **no** access-policy window configured (`num_bytes = 0`). Per NVIDIA documentation, unused set-aside capacity remains usable by normal/streaming accesses, so `192 KiB` is **not** subtracted from the nominal `1 MiB` L2 capacity.

## 2. Single-Pass vs Multi-Pass Metric-Validity Table (`GA107`, `ncu 2025.3.1.0`, Flushed Kernel Replay, `--clock-control base`)

| Metric / Group | `profiler__replayer_passes` | Status |
|---|---:|---|
| Each of 12 tested metrics individually (`L1_ld`, `TEX_rh`, `TEX_rm`, `fill_dev`, `dram_r`, `dram_w`, `dur`, `sm_clk`, `dram_clk`, `L2_wh`, `L2_wm`, `write_only dram_w`) | **`1.0`** | Valid single-pass stream |
| `(TEX_rh, TEX_rm)` together *(pilot diagnostic)* | `3.0` | **Invalid near capacity** — hit & miss split across different executions |
| `(L2_wh, L2_wm)` together | `3.0` | Multi-pass — split into separate 1-pass streams |
| **Stream `read_H`:** `L1_ld`, `TEX_rh`, `fill_dev`, `dram_r`, `dur`, `persisting_l2`, `sm_clk`, `dram_clk` | **`1.0`** (`50/50`) | **Simultaneous 1-pass stream** |
| **Stream `read_M`:** `L1_ld`, `TEX_rm`, `fill_dev`, `dram_r`, `dur`, `persisting_l2`, `sm_clk`, `dram_clk` | **`1.0`** (`50/50`) | **Simultaneous 1-pass stream** |
| **Stream `write_WH`:** `L2_wh`, `dram_w`, `dur`, `sm_clk`, `dram_clk` | **`1.0`** (`30/30`) | **Simultaneous 1-pass stream** |
| **Stream `write_WM`:** `L2_wm`, `dram_w`, `dur`, `sm_clk`, `dram_clk` | **`1.0`** (`30/30`) | **Simultaneous 1-pass stream** |

- **Critical rule enforced:** `read_H` and `read_M` are independent 1-pass evidence streams (`seed = 20261224`, interleaved paired `(p1, p2)` within each rep). They are **never** combined into a single-execution `TEX_rh + TEX_rm == L1_ld` identity.
- **Same-pass coherence cross-check:** Within `read_H`, `fill_dev - (L1_ld - TEX_rh)` tracks the constant non-TEX baseline (`~201–254` sectors in clean runs). Within `read_M`, `fill_dev - TEX_rm` tracks the same constant non-TEX baseline (`~201–204` sectors in clean runs). Large positive excursions flag concurrent non-TEX fill traffic (e.g., WDDM activity).

## 3. Part B — `read_cg` Transition-Region Distributions (`768 KiB`–`1.25 MiB`, `n = 5` Paired Reps per Stream)

> All `p2 - p1` values below are **differential evidence relative to the one-pass control**, not isolated second-pass counters. `16` cooperative CTAs does not verify `16`-SM participation.

| Read Footprint (`uniq` 32 B sec) | Stream `read_H`: `p2 - p1` `TEX_rh` (`rep1..5`) | Stream `read_H`: `p2_fill - (L1_ld - rh)` | Stream `read_M`: `p2 - p1` `TEX_rm` (`rep1..5`) | Stream `read_M`: `p2_fill - rm` | `p2 - p1` `dram_r` range (B) |
|---|---:|---|---:|---|---|
| `768 KiB` (`24,576`) | `24,634 / 24,622 / 24,479 / 24,619 / 24,606` (`99.6–100.2%`) | `201–293` | `0 / 0 / 0 / 300 / 0` (`0.0–1.2%`) | `201–243` | `H: -3.1..+3.7 KB`; `M: -0.1..+9.6 KB` |
| `896 KiB` (`28,672`) | `28,654 / 28,405 / 28,685 / 28,707 / 28,711` (`99.1–100.1%`) | `201–424` | `0 / 940 / 10,756* / 748 / 204` (`0.0–3.3%`, `*37.5%`) | `201–249`, `*12,565` | `H: -7.2..+17.4 KB`; `M: +1.3..+740.0 KB*` |
| **`1 MiB` (`32,768`)** | **`27,068 / 30,915 / 32,189 / 30,649 / 28,433` (`82.6–98.2%`)** | **`201–254` (all clean)** | **`1,900 / 3,484 / 29,232* / 3,600 / 2,004` (`5.8–11.0%`, `*89.2%`)** | `201–395`, `*16,997` | `H: +20.4..+182.9 KB`; `M: +60.8..+1,474.3 KB*` |
| `1.125 MiB` (`36,864`) | `44 / 62 / 94 / 77 / 161` (`0.1–0.4%`) | `203–543` | `36,776 / 36,840 / 36,852 / 36,804 / 36,844` (`99.8–100.0%`) | `202–229` | `H: +1.17..+1.18 MB`; `M: +1.16..+1.18 MB` |
| `1.25 MiB` (`40,960`) | `15 / 9 / 41 / 42 / 14` (`0.0–0.1%`) | `202–781` | `40,960 × 5` (`100.0%`) | `202–269` | `H: +1.31..+1.33 MB`; `M: +1.31 MB` |

### Key Validated Findings & Anomalies Flagged

1. **Coherent empirical transition band (`1 MiB` → `1.125 MiB`):**
   - `768 KiB` and `896 KiB` (4/5 clean `read_M`, 5/5 clean `read_H`) show near-complete Pass 2 L2 read reuse.
   - At `1 MiB` (`read_fp = 1,024 KiB`, `write_fp = 16 KiB`, `alloc = 1,040 KiB`), **all 5 clean `read_H` captures** show partial eviction (`82.6–98.2%` hits; `p2_fill - (L1_ld - rh) = 201–254`), and **4/5 clean `read_M` captures** show `5.8–11.0%` incremental TEX misses (`+60.8..+121.2 KB` `dram_r`).
   - At `1.125 MiB` (`36,864` sectors) and `1.25 MiB` (`40,960` sectors), **20/20** captures collapse sharply to near-zero hits (`0.0–0.4%`) and `99.8–100.0%` misses (`~1.0× N` extra `dram_r`).
   - **No single-byte L2 threshold is declared:** `1 MiB` exhibits run-dependent partial eviction (`~2–17%` in clean captures, higher under concurrent fill spikes).
2. **Non-TEX fill spikes proved mathematically via `L1_ld` bound (`*` flagged):**
   - `read_M_1024k_p2_rep3`: `TEX_rm = 62,000`, `L1_ld = 65,711` (`TEX_rm + 3,711`), yet **`p2_fill = 78,997 > L1_ld`** (`fill - rm = 16,997` vs `201–204` clean) — at least `13,286` device fills came from outside `L1TEX` during that capture.
   - `read_M_896k_p2_rep3`: `TEX_rm = 39,428`, `p2_fill = 51,993`, `fill - rm = 12,565` (vs `201–202` clean), flagging the same concurrent non-TEX fill phenomenon. Both captures are preserved verbatim and excluded from clean-baseline interpretation.

## 4. Part C — `write_only` Traffic Accounting (Total Algorithmic Writes Across All Passes)

> Logical writes per pass = `N`. Total algorithmic writes across all passes = `passes * N` (`2N` for `p2`). **Do NOT describe `~2N` measured DRAM writes on `p2` as "2× write amplification."**

| `N` | `p1` `alg = N` (B) | `p1` `dram_w / N` (`write_WH`; `write_WM`) | `p2` `alg = 2N` (B) | `p2` `dram_w / 2N` (`write_WH`; `write_WM`) | `L2_wh` (`p1` / `p2`) | `L2_wm` (`p1` / `p2`) |
|---:|---:|---|---:|---|---|---|
| `768 KiB` | `786,432` | `0.430, 0.395, 0.428`; `0.380, 0.436, 0.945` | `1,572,864` | `0.533, 0.554, 0.715`; `0.555, 0.575, 0.552` | `24,589` / `49,165` | `0–2` / `0–1` |
| `896 KiB` | `917,504` | `0.460, 0.463, 0.943`; `0.452, 0.432, 0.441` | `1,835,008` | `0.773, 0.972, 0.935`; `0.745, 0.962, 0.938` | `28,685` / `57,357` | `0–2` / `0–25` |
| `1 MiB` | `1,048,576` | `0.475, 0.489, 0.954`; `0.495, 0.447, 0.965` | `2,097,152` | `0.786, 0.783, 0.954`; `0.782, 0.785, 0.947` | `32,781` / `65,549` | `1–3` / `1–17` |
| `1.125 MiB` | `1,179,648` | `0.578, 0.568, 0.929`; `0.914, 0.605, 0.928` | `2,359,296` | `0.816, 0.821, 0.960`; `0.952, 0.803, 0.970` | `36,877` / `73,741` | `3–25` / `1–3` |
| `1.25 MiB` | `1,310,720` | `0.704, 0.693, 0.953`; `0.702, 0.904, 0.952` | `2,621,440` | `0.826, 0.823, 0.823`; `0.831, 0.847, 0.969` | `40,973` / `81,933` | `4–45` / `1–26` |

- Every single capture (`60/60`) measured **`<= 1.0×` total algorithmic writes** (`0.38–0.97×` of `passes * N`), confirming **zero** write amplification above `1.0×` of logical written bytes.
- `L2_wh` remained `N/32 * passes + 13` identically across all `30` `write_WH` captures (`L2_wm <= 45`).
- **Unresolved bimodal `dram_w` behavior (reported verbatim, cause not guessed):** Both `write_WH` and `write_WM` show a lower cluster that climbs smoothly with `N` (`p1`: `0.38–0.44` → `0.69–0.70`; `p2`: `0.53–0.58` → `0.82–0.85`) and an upper cluster fixed around `0.90–0.97×` of `passes * N`. This reflects whether dirty lines flush inside versus after the measured kernel-pass boundary under flushed replay on WDDM — root trigger is left unresolved.

## 5. Explicit Unresolved Findings

1. Exact internal source of the concurrent non-TEX device fills seen in `read_M_896k_p2_rep3` (`+12,565`) and `read_M_1024k_p2_rep3` (`+16,997`, exceeding `L1_ld`).
2. Exact trigger behind the bimodal `write_only` `dram__bytes_write.sum` clusters (`~0.90–0.97×` vs size-dependent lower branch).
3. Why `16`-CTA `read_cg` plateaus at `48–55 GB/s` on `32–256 MiB` while `copy_add` / `write_only` reach `103–108 GB/s`.
4. Constant `+13` sector offset on `lts__t_sectors_op_write_lookup_hit.sum` observed on both cooperative kernels (`barrier_ctrl`, `read_cg`, `write_only`) and non-cooperative `copy_add`.
5. Earlier `NUM_REGS` discrepancy (`12`/`10` vs `16`) — intentionally deferred to **Phase 2D**.

Stopped here for user review; no diagnosis engine, Roofline model, dashboard, Phase 2D work, push, or tag performed.
