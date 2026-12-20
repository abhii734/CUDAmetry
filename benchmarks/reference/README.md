# Sanitized Reference Dataset (`v0.0.1`, schema `0.1.0`)

These three files are compact, schema-validated, sanitized outputs from three **preliminary back-to-back executions** of `cudametry-runner.exe` on the reference RTX 2050 laptop (`2026-12-20T08:19:20Z`–`08:19:23Z`):

- `session_1_sanitized.json` (`cm-20261220T081920Z-f9d6475f9fb14bb4`)
- `session_2_sanitized.json` (`cm-20261220T081922Z-0d0d391dca458502`)
- `session_3_sanitized.json` (`cm-20261220T081923Z-4dc6748c005c3bb4`)

All raw per-batch samples, amortized per-launch samples, summary statistics, kernel/PTX metadata, correctness results, live telemetry snapshots, and warnings are preserved verbatim.

## Sanitization Applied

Only machine-identifying fields were replaced before committing (all three files still validate against `schemas/result_v0.1.0.schema.json`):

- `device.static_properties.uuid` → `"REDACTED"`
- `environment.cuda_driver_dll_path` → `"<SYSTEM32>\\nvcuda.dll"`
- `environment.cuda_path_process_env` / `cuda_path_machine_registry` → `"<CUDA_PATH>"` (when non-null)
- `environment.nvrtc.{nvrtc_dll_path,builtins_dll_path}` → `"<CUDA_PATH>\\bin\\x64\\<dll>"`
- `argv` / `reproduction_command` → `cudametry-runner --output <output.json>`

Full unsanitized diagnostic outputs remain gitignored under `benchmarks/results/`.

## Interpretation Caveats

- These three back-to-back runs represent **preliminary evidence under the observed operating conditions**, not independent replication across cold starts, ambient thermals, or distinct machine states.
- `empty_launch.timings.*.stream_elapsed` is the amortized CUDA stream event interval across `B = 1000` back-to-back launches, which tracks `host_submit` when host submission is slower than execution; do **not** read it as isolated empty-kernel GPU latency.
- `streaming_copy_add.effective_bandwidth` is computed from **algorithmic bytes** (`8 B/element/launch`), **not** measured physical DRAM counter traffic.

## Local Reproduction

```powershell
.\build\cudametry-runner.exe --output benchmarks\results\session_1.json
```
