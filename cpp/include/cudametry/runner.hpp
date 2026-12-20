#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "cudametry/benchmark.hpp"
#include "cudametry/error.hpp"

namespace cudametry {

struct RunnerOptions {
  int device_index = 0;
  std::optional<std::string> arch_override;  // e.g. "compute_86"; default derived from device CC
  std::optional<std::filesystem::path> output_path;
  std::optional<std::filesystem::path> nvrtc_path;
  std::optional<std::filesystem::path> cuda_driver_path;
  LaunchBatchConfig empty_launch;
  StreamingConfig streaming;
  bool skip_benchmarks = false;
  bool show_help = false;
  bool show_version = false;
  std::vector<std::string> raw_argv;
};

Result<RunnerOptions> parse_runner_options(int argc, char* argv[]);
std::string usage_text();

// Executes the full v0.0.1 native measurement flow and emits structured JSON.
// Returns exit code (0 on success, non-zero matching ErrorCode on failure).
int execute_runner(const RunnerOptions& opts);

}  // namespace cudametry
