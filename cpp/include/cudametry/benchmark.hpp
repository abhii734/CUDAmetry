#pragma once

#include <cuda.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "cudametry/cuda_driver.hpp"
#include "cudametry/error.hpp"
#include "cudametry/nvrtc_compiler.hpp"
#include "cudametry/timing.hpp"

namespace cudametry {

struct CompiledKernelMetadata {
  std::string kernel_name;
  std::string program_name;
  std::vector<std::string> compile_options;
  std::string compile_log;
  std::size_t ptx_size_bytes = 0;
  std::string ptx_version_directive;
  std::string ptx_target;
  std::string ptx_address_size;
  std::string jit_info_log;
  std::string jit_error_log;
  std::optional<int> num_regs;
  std::optional<int> ptx_version_attr;
  std::optional<int> binary_version_attr;
  std::optional<int> local_size_bytes;
  std::optional<int> shared_size_bytes;
  std::optional<int> max_threads_per_block;
  std::vector<std::string> notes;
};

struct CorrectnessSummary {
  bool passed = false;
  std::size_t elements_checked = 0;
  std::size_t mismatches = 0;
  std::optional<std::size_t> first_mismatch_index;
  std::optional<float> first_mismatch_expected;
  std::optional<float> first_mismatch_actual;
  std::string formula;
};

struct LaunchBatchConfig {
  std::uint32_t warmup_batches = 100;
  std::uint32_t measured_batches = 30;
  std::uint32_t launches_per_batch = 1000;
  std::uint32_t grid_x = 1;
  std::uint32_t block_x = 1;
};

struct StreamingConfig {
  std::size_t bytes_per_buffer = 64ULL * 1024ULL * 1024ULL;  // 64 MiB src + 64 MiB dst = 128 MiB
  std::uint32_t warmup_batches = 100;
  std::uint32_t measured_batches = 30;
  std::uint32_t iters_per_batch = 1;
  std::uint32_t block_size = 256;
};

struct ThreeWayTimingSamples {
  // Raw per-batch values (preserved verbatim).
  std::vector<double> host_submit_ns_per_batch;
  std::vector<double> stream_elapsed_ms_per_batch;
  std::vector<double> end_to_end_ns_per_batch;

  // Amortized per-launch values derived directly from each raw batch value.
  std::vector<double> host_submit_ns_per_launch;
  std::vector<double> stream_elapsed_ns_per_launch;
  std::vector<double> end_to_end_ns_per_launch;

  StatsSummary host_submit_ns_per_launch_stats;
  StatsSummary stream_elapsed_ns_per_launch_stats;
  StatsSummary end_to_end_ns_per_launch_stats;
};

struct ProbeBenchmarkResult {
  CompiledKernelMetadata kernel;
  CorrectnessSummary correctness;
  std::uint32_t grid_x = 0;
  std::uint32_t block_x = 0;
};

struct EmptyLaunchBenchmarkResult {
  CompiledKernelMetadata kernel;
  LaunchBatchConfig config;
  ThreeWayTimingSamples timings;
  bool launch_sequence_ok = false;
  std::string methodology;
};

struct StreamingBenchmarkResult {
  CompiledKernelMetadata kernel;
  StreamingConfig config;
  std::size_t element_count = 0;
  std::uint32_t grid_x = 0;
  std::uint64_t total_device_buffer_bytes = 0;
  std::uint64_t algorithmic_bytes_read_per_launch = 0;
  std::uint64_t algorithmic_bytes_written_per_launch = 0;
  std::uint64_t algorithmic_total_bytes_per_launch = 0;
  std::size_t vram_free_before_alloc_bytes = 0;
  std::size_t vram_total_bytes = 0;
  float bias = 1.0f;
  ThreeWayTimingSamples timings;
  std::vector<double> effective_bandwidth_gb_per_s_samples;   // SI: 1e9 bytes/s (from stream elapsed time)
  std::vector<double> effective_bandwidth_gib_per_s_samples;  // IEC: 2^30 bytes/s (from stream elapsed time)
  StatsSummary effective_bandwidth_gb_per_s_stats;
  StatsSummary effective_bandwidth_gib_per_s_stats;
  CorrectnessSummary correctness;
  std::string methodology;
  std::string caveat;
};

struct LoadedKernel {
  CudaModuleGuard module;
  CUfunction function = nullptr;
  CompiledKernelMetadata metadata;
};

// Compiles CUDA C++ source via NVRTC, loads PTX via cuModuleLoadDataEx with JIT logs,
// resolves kernel_name, and queries CUfunction_attribute metadata.
Result<LoadedKernel> compile_and_load_kernel(const CudaDriverApi& api,
                                             const NvrtcCompiler& compiler,
                                             const std::string& source,
                                             const std::string& program_name,
                                             const std::string& kernel_name,
                                             const std::vector<std::string>& nvrtc_options);

Result<ProbeBenchmarkResult> run_probe_correctness(const CudaDriverApi& api,
                                                   const NvrtcCompiler& compiler,
                                                   const std::vector<std::string>& nvrtc_options,
                                                   CUstream stream);

Result<EmptyLaunchBenchmarkResult> run_empty_launch_benchmark(
    const CudaDriverApi& api, const NvrtcCompiler& compiler,
    const std::vector<std::string>& nvrtc_options, CUstream stream, const QpcClock& clock,
    const LaunchBatchConfig& cfg);

Result<StreamingBenchmarkResult> run_streaming_benchmark(
    const CudaDriverApi& api, const NvrtcCompiler& compiler,
    const std::vector<std::string>& nvrtc_options, CUstream stream, const QpcClock& clock,
    const StreamingConfig& cfg);

}  // namespace cudametry
