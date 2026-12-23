"""Phase 2D: Forensic register resource investigation across identical PTX & cubin binaries.

For each kernel:
1. Compile once via NVRTC 13.0.88 (--gpu-architecture=compute_86 --std=c++20) and preserve PTX + SHA-256.
2. Parse PTX virtual register declarations (.reg ...).
3. Assemble the exact PTX via D:\\bin\\ptxas.exe -v -arch=sm_86 into a .cubin and preserve SHA-256.
4. Inspect cubin via cuobjdump --dump-resource-usage and nvdisasm --print-resource-usage / SASS header.
5. Load & execute (a) the exact PTX (Driver JIT) AND (b) the exact cubin via cudametry-reg-probe,
   recording CU_FUNC_ATTRIBUTE_* and JIT log.
6. Run NCU (--section LaunchStats + explicit register metrics + --page raw) on BOTH the PTX path
   and the exact cubin path, preserving .ncu-rep and raw CSV.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from cudametry.profiler.ncu_adapter import NcuProfileRequest, discover_ncu, run_ncu_profile  # noqa: E402

OUT_DIR = REPO_ROOT / "benchmarks" / "results" / "phase2d_regs"
PROBE_EXE = REPO_ROOT / "build" / "cudametry-reg-probe.exe"
PTXAS_EXE = Path(r"D:\bin\ptxas.exe")
CUOBJDUMP_EXE = Path(r"D:\bin\cuobjdump.exe")
NVDISASM_EXE = Path(r"D:\bin\nvdisasm.exe")

KERNELS: list[tuple[str, str]] = [
    ("probe_affine", "cudametry_probe_affine_f32"),
    ("streaming_copy_add", "cudametry_streaming_copy_add_f32"),
    ("empty", "cudametry_empty"),
    ("coop_barrier_ctrl", "cudametry_l2_coop_barrier_ctrl"),
    ("coop_read_cg", "cudametry_l2_coop_read_cg"),
    ("coop_read_default", "cudametry_l2_coop_read_default"),
]

REG_METRICS: tuple[str, ...] = (
    "launch__registers_per_thread",
    "launch__registers_per_thread_allocated",
    "launch__occupancy_limit_registers",
    "launch__occupancy_per_register_count",
    "device__attribute_max_registers_per_thread",
    "device__attribute_max_registers_per_multiprocessor",
    "launch__grid_size",
    "launch__block_size",
    "launch__thread_count",
    "launch__barrier_count",
    "launch__shared_mem_per_block",
    "launch__stack_size",
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_ptx_regs(ptx_text: str, entry_name: str) -> dict[str, str]:
    regs: dict[str, str] = {}
    inside = False
    marker = f".visible .entry {entry_name}("
    for line in ptx_text.splitlines():
        if not inside:
            if marker in line:
                inside = True
            continue
        if "}" in line:
            break
        m = re.search(r"\.reg\s+(\.\w+)\s+(%\w+<(\d+)>|%\w+)\s*;", line)
        if m:
            regs[m.group(1)] = m.group(2)
    return regs


def parse_ptxas_regs(log: str, entry_name: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    m_fn = re.search(
        rf"Compiling entry function '{re.escape(entry_name)}'.*?(?=ptxas info\s*:\s*Compiling entry function|\Z)",
        log,
        re.DOTALL,
    )
    if m_fn:
        block = m_fn.group(0)
        m_reg = re.search(r"Used\s+(\d+)\s+registers", block)
        m_bar = re.search(r"(\d+)\s+barriers", block)
        m_smem = re.search(r"(\d+)\s+bytes\s+smem", block)
        m_cmem = re.findall(r"(\d+)\s+bytes\s+cmem\[(\d+)\]", block)
        m_lmem = re.search(r"(\d+)\s+bytes\s+lmem", block)
        out = {
            "registers": int(m_reg.group(1)) if m_reg else None,
            "barriers": int(m_bar.group(1)) if m_bar else None,
            "smem_bytes": int(m_smem.group(1)) if m_smem else 0,
            "lmem_bytes": int(m_lmem.group(1)) if m_lmem else 0,
            "cmem": {f"cmem[{idx}]": int(val) for val, idx in m_cmem},
            "raw_excerpt": block.strip(),
        }
    return out


def parse_max_sass_reg_index(sass_text: str, entry_name: str) -> dict[str, Any]:
    m = re.search(
        rf"Function\s*:\s*{re.escape(entry_name)}\b(.*?)(?=Function\s*:|\Z)",
        sass_text,
        re.DOTALL,
    )
    if not m:
        return {}
    body = m.group(1)
    # Match ordinary vector registers R0..R254 (not RZ, not UR0..UR63 uniform regs!)
    r_nums = [int(x) for x in re.findall(r"(?<![A-Za-z0-9_])R(\d+)(?![A-Za-z0-9_])", body)]
    ur_nums = [int(x) for x in re.findall(r"(?<![A-Za-z0-9_])UR(\d+)(?![A-Za-z0-9_])", body)]
    m_hdr = re.search(r"REG:(\d+)", body)
    return {
        "header_reg": int(m_hdr.group(1)) if m_hdr else None,
        "max_R_index": max(r_nums) if r_nums else None,
        "min_distinct_R_count": len(set(r_nums)),
        "max_UR_index": max(ur_nums) if ur_nums else None,
        "distinct_UR_count": len(set(ur_nums)),
        "r_indices_sorted": sorted(set(r_nums)),
        "ur_indices_sorted": sorted(set(ur_nums)),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ncu = discover_ncu()
    results: list[dict[str, Any]] = []

    for kid, entry in KERNELS:
        kdir = OUT_DIR / kid
        kdir.mkdir(parents=True, exist_ok=True)
        ptx_path = kdir / f"{kid}.ptx"
        cubin_path = kdir / f"{kid}.cubin"

        # 1. Compile once via NVRTC and dump exact PTX.
        c_proc = subprocess.run(
            [str(PROBE_EXE), "--kernel", kid, "--compile-only", "--dump-ptx", str(ptx_path)],
            capture_output=True, text=True, check=True, timeout=60,
        )
        compile_meta = json.loads(c_proc.stdout)
        # nvrtcGetPTX includes a trailing NUL byte; strip NULs for valid standalone PTX text.
        ptx_raw = ptx_path.read_bytes().rstrip(b"\x00")
        ptx_path.write_bytes(ptx_raw)
        ptx_text = ptx_raw.decode("utf-8", errors="replace")
        ptx_regs = parse_ptx_regs(ptx_text, entry)
        ptx_sha = sha256_file(ptx_path)

        # 2. Assemble exact PTX via ptxas -v -arch=sm_86 -> cubin.
        pa_proc = subprocess.run(
            [str(PTXAS_EXE), "-v", "-arch=sm_86", str(ptx_path), "-o", str(cubin_path)],
            capture_output=True, text=True, check=True, timeout=60,
        )
        ptxas_log = (pa_proc.stdout or "") + "\n" + (pa_proc.stderr or "")
        (kdir / "ptxas.log").write_text(ptxas_log, encoding="utf-8")
        ptxas_info = parse_ptxas_regs(ptxas_log, entry)
        cubin_sha = sha256_file(cubin_path)

        # 3. Inspect cubin via cuobjdump --dump-resource-usage and --dump-sass.
        co_res = subprocess.run(
            [str(CUOBJDUMP_EXE), "--dump-resource-usage", str(cubin_path)],
            capture_output=True, text=True, check=True, timeout=60,
        )
        (kdir / "cuobjdump_resources.txt").write_text(co_res.stdout, encoding="utf-8")
        co_sass = subprocess.run(
            [str(CUOBJDUMP_EXE), "--dump-sass", str(cubin_path)],
            capture_output=True, text=True, check=True, timeout=60,
        )
        (kdir / "cuobjdump_sass.txt").write_text(co_sass.stdout, encoding="utf-8")
        sass_info = parse_max_sass_reg_index(co_sass.stdout, entry)

        nv_res = subprocess.run(
            [str(NVDISASM_EXE), "-print-line-info", "-hex", str(cubin_path)],
            capture_output=True, text=True, check=False, timeout=60,
        )
        (kdir / "nvdisasm_info.txt").write_text((nv_res.stdout or "") + (nv_res.stderr or ""), encoding="utf-8")

        # 4. Run Driver API + NCU on BOTH exact .ptx (Driver JIT) and exact .cubin.
        modes: dict[str, Any] = {}
        for mode_label, mod_path in (("ptx_driver_jit", ptx_path), ("cubin_exact", cubin_path)):
            d_proc = subprocess.run(
                [str(PROBE_EXE), "--kernel", kid, "--load-module", str(mod_path)],
                capture_output=True, text=True, check=True, timeout=60,
            )
            driver_meta = json.loads(d_proc.stdout)
            if not driver_meta["correct"]:
                raise RuntimeError(f"Correctness failed on {kid} ({mode_label})")

            req = NcuProfileRequest(
                target_exe=PROBE_EXE,
                target_args=("--kernel", kid, "--load-module", str(mod_path)),
                kernel_name=entry,
                report_path=kdir / f"{mode_label}.ncu-rep",
                raw_csv_path=kdir / f"{mode_label}.csv",
                experimental_mode="flushed_kernel_replay",
                metrics=REG_METRICS,
                launch_skip=0,
                launch_count=1,
                clock_control="base",
                page="raw",
            )
            ncu_res = run_ncu_profile(ncu, req)
            if ncu_res.return_code != 0:
                raise RuntimeError(f"NCU failed on {kid} ({mode_label}): {ncu_res.warnings}")
            (kdir / f"{mode_label}_ncu.json").write_text(json.dumps(ncu_res.to_dict(), indent=2), encoding="utf-8")
            mp = {m.metric_id: m.value for m in ncu_res.parsed_csv.metrics} if ncu_res.parsed_csv else {}
            modes[mode_label] = {
                "driver_num_regs": driver_meta["function_attributes"]["CU_FUNC_ATTRIBUTE_NUM_REGS"],
                "driver_attrs": driver_meta["function_attributes"],
                "jit_info_log": driver_meta["jit_info_log"],
                "ncu_regs_per_thread": mp.get("launch__registers_per_thread"),
                "ncu_regs_per_thread_allocated": mp.get("launch__registers_per_thread_allocated"),
                "ncu_occ_limit_regs": mp.get("launch__occupancy_limit_registers"),
                "ncu_occ_per_reg_count": mp.get("launch__occupancy_per_register_count"),
                "ncu_replayer_passes": mp.get("profiler__replayer_passes"),
                "ncu_metrics_raw": {k: mp.get(k) for k in REG_METRICS},
            }

        row = {
            "kernel_id": kid,
            "entry_name": entry,
            "nvrtc_version": compile_meta["nvrtc_version"],
            "nvrtc_options": compile_meta["nvrtc_options"],
            "ptx_sha256": ptx_sha,
            "cubin_sha256": cubin_sha,
            "ptx_regs": ptx_regs,
            "ptxas_info": ptxas_info,
            "sass_info": sass_info,
            "modes": modes,
        }
        results.append(row)
        print(
            f"{kid:20s} | ptxas={ptxas_info.get('registers')} | "
            f"maxR={sass_info.get('max_R_index')} (nR={sass_info.get('min_distinct_R_count')}) | "
            f"ptx_drv={modes['ptx_driver_jit']['driver_num_regs']} ptx_ncu={modes['ptx_driver_jit']['ncu_regs_per_thread']} ptx_alloc={modes['ptx_driver_jit']['ncu_regs_per_thread_allocated']} | "
            f"cub_drv={modes['cubin_exact']['driver_num_regs']} cub_ncu={modes['cubin_exact']['ncu_regs_per_thread']} cub_alloc={modes['cubin_exact']['ncu_regs_per_thread_allocated']}",
            flush=True,
        )

    # Also capture LaunchStats section description for official NCU wording on probe_affine cubin!
    ls_proc = subprocess.run(
        [
            str(ncu.executable_path),
            "--import",
            str(OUT_DIR / "probe_affine" / "cubin_exact.ncu-rep"),
            "--page",
            "raw",
            "--list-metrics",
            "--section",
            "LaunchStats",
        ],
        capture_output=True, text=True, check=False, timeout=60,
    )
    (OUT_DIR / "launchstats_metrics.txt").write_text((ls_proc.stdout or "") + "\n" + (ls_proc.stderr or ""), encoding="utf-8")

    # Save master JSON summary.
    (OUT_DIR / "phase2d_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved summary: {OUT_DIR / 'phase2d_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
