#include "cudametry/runner.hpp"

#include <windows.h>

#include <charconv>
#include <chrono>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>

#include "cudametry/cuda_driver.hpp"
#include "cudametry/device.hpp"
#include "cudametry/dll_loader.hpp"
#include "cudametry/json_writer.hpp"
#include "cudametry/nvml_telemetry.hpp"
#include "cudametry/nvrtc_compiler.hpp"

namespace cudametry {

namespace {

std::string generate_session_id() {
  std::random_device rd;
  std::mt19937_64 gen(rd());
  const std::uint64_t r = gen();
  const auto now = std::chrono::system_clock::now();
  const std::time_t tt = std::chrono::system_clock::to_time_t(now);
  std::tm utc{};
  gmtime_s(&utc, &tt);
  std::ostringstream oss;
  oss << "cm-" << std::put_time(&utc, "%Y%m%dT%H%M%SZ") << "-" << std::hex << std::setw(16)
      << std::setfill('0') << r;
  return oss.str();
}

std::string current_timestamp_utc() {
  const auto now = std::chrono::system_clock::now();
  const auto ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()) % 1000;
  const std::time_t tt = std::chrono::system_clock::to_time_t(now);
  std::tm utc{};
  gmtime_s(&utc, &tt);
  std::ostringstream oss;
  oss << std::put_time(&utc, "%Y-%m-%dT%H:%M:%S") << '.' << std::setw(3) << std::setfill('0')
      << ms.count() << 'Z';
  return oss.str();
}

std::string detect_os_version() {
  using RtlGetVersionFn = LONG(WINAPI*)(OSVERSIONINFOW*);
  HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
  if (ntdll) {
    auto fn = reinterpret_cast<RtlGetVersionFn>(
        reinterpret_cast<void*>(GetProcAddress(ntdll, "RtlGetVersion")));
    if (fn) {
      OSVERSIONINFOW info{};
      info.dwOSVersionInfoSize = sizeof(info);
      if (fn(&info) == 0) {
        std::ostringstream oss;
        oss << "Windows " << info.dwMajorVersion << "." << info.dwMinorVersion << " (Build "
            << info.dwBuildNumber << ") x64";
        return oss.str();
      }
    }
  }
  return "Windows x64 (version unknown)";
}

std::string host_compiler_identity() {
#if defined(__GNUC__) && !defined(__clang__)
  std::ostringstream oss;
  oss << "GCC " << __GNUC__ << "." << __GNUC_MINOR__ << "." << __GNUC_PATCHLEVEL__;
#if defined(__MINGW64__)
  oss << " (MinGW-w64 x86_64)";
#endif
  return oss.str();
#elif defined(_MSC_VER)
  return "MSVC " + std::to_string(_MSC_VER);
#elif defined(__clang__)
  return "Clang " __clang_version__;
#else
  return "Unknown C++20 compiler";
#endif
}

std::string format_cuda_version_str(int ver) {
  const int major = ver / 1000;
  const int minor = (ver % 1000) / 10;
  return std::to_string(major) + "." + std::to_string(minor);
}

std::string shell_quote_arg(const std::string& arg) {
  if (arg.find_first_of(" \t\"") == std::string::npos) {
    return arg;
  }
  std::string out = "\"";
  for (char c : arg) {
    if (c == '"') out += "\\\"";
    else out.push_back(c);
  }
  out.push_back('"');
  return out;
}

template <typename UInt>
Result<UInt> parse_uint_arg(const std::string& text, const char* flag) {
  if (text.empty() || text.front() == '-') {
    return make_error(ErrorCode::InvalidArgument, "Expected non-negative integer for " +
                                                      std::string(flag));
  }
  UInt val = 0;
  const char* begin = text.data();
  const char* end = begin + text.size();
  auto [ptr, ec] = std::from_chars(begin, end, val);
  if (ec != std::errc{} || ptr != end) {
    return make_error(ErrorCode::InvalidArgument,
                      "Invalid integer value '" + text + "' for " + std::string(flag));
  }
  return val;
}

void write_stats(JsonWriter& j, const StatsSummary& s) {
  j.begin_object();
  j.key("count");
  j.uint_value(s.count);
  j.key("min");
  j.double_value(s.min);
  j.key("p10");
  j.double_value(s.p10);
  j.key("median");
  j.double_value(s.median);
  j.key("mean");
  j.double_value(s.mean);
  j.key("p90");
  j.double_value(s.p90);
  j.key("max");
  j.double_value(s.max);
  j.key("stddev");
  j.double_value(s.stddev);
  j.key("mad");
  j.double_value(s.mad);
  j.end_object();
}

void write_kernel_metadata(JsonWriter& j, const CompiledKernelMetadata& m) {
  j.begin_object();
  j.key("kernel_name");
  j.string_value(m.kernel_name);
  j.key("program_name");
  j.string_value(m.program_name);
  j.key("compile_options");
  j.string_array(m.compile_options);
  j.key("compile_log");
  j.string_value(m.compile_log);
  j.key("ptx_size_bytes");
  j.uint_value(m.ptx_size_bytes);
  j.key("ptx_version_directive");
  j.string_value(m.ptx_version_directive);
  j.key("ptx_target");
  j.string_value(m.ptx_target);
  j.key("ptx_address_size");
  j.string_value(m.ptx_address_size);
  j.key("jit_info_log");
  j.string_value(m.jit_info_log);
  j.key("jit_error_log");
  j.string_value(m.jit_error_log);
  j.key("function_attributes");
  j.begin_object();
  j.key("CU_FUNC_ATTRIBUTE_NUM_REGS");
  j.opt_int(m.num_regs);
  j.key("CU_FUNC_ATTRIBUTE_PTX_VERSION");
  j.opt_int(m.ptx_version_attr);
  j.key("CU_FUNC_ATTRIBUTE_BINARY_VERSION");
  j.opt_int(m.binary_version_attr);
  j.key("CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES");
  j.opt_int(m.local_size_bytes);
  j.key("CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES");
  j.opt_int(m.shared_size_bytes);
  j.key("CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK");
  j.opt_int(m.max_threads_per_block);
  j.end_object();
  j.key("notes");
  j.string_array(m.notes);
  j.end_object();
}

void write_correctness(JsonWriter& j, const CorrectnessSummary& c) {
  j.begin_object();
  j.key("passed");
  j.bool_value(c.passed);
  j.key("elements_checked");
  j.uint_value(c.elements_checked);
  j.key("mismatches");
  j.uint_value(c.mismatches);
  j.key("formula");
  j.string_value(c.formula);
  j.key("first_mismatch_index");
  j.opt_uint(c.first_mismatch_index);
  j.key("first_mismatch_expected");
  j.opt_double(c.first_mismatch_expected.has_value()
                   ? std::optional<double>(static_cast<double>(*c.first_mismatch_expected))
                   : std::nullopt);
  j.key("first_mismatch_actual");
  j.opt_double(c.first_mismatch_actual.has_value()
                   ? std::optional<double>(static_cast<double>(*c.first_mismatch_actual))
                   : std::nullopt);
  j.end_object();
}

void write_three_way_timings(JsonWriter& j, const ThreeWayTimingSamples& t) {
  j.begin_object();
  j.key("raw_per_batch");
  j.begin_object();
  j.key("host_submit_ns");
  j.double_array(t.host_submit_ns_per_batch);
  j.key("stream_elapsed_ms");
  j.double_array(t.stream_elapsed_ms_per_batch);
  j.key("end_to_end_ns");
  j.double_array(t.end_to_end_ns_per_batch);
  j.end_object();

  j.key("per_launch_ns");
  j.begin_object();
  j.key("host_submit");
  j.double_array(t.host_submit_ns_per_launch);
  j.key("stream_elapsed");
  j.double_array(t.stream_elapsed_ns_per_launch);
  j.key("end_to_end");
  j.double_array(t.end_to_end_ns_per_launch);
  j.end_object();

  j.key("summary_per_launch_ns");
  j.begin_object();
  j.key("host_submit");
  write_stats(j, t.host_submit_ns_per_launch_stats);
  j.key("stream_elapsed");
  write_stats(j, t.stream_elapsed_ns_per_launch_stats);
  j.key("end_to_end");
  write_stats(j, t.end_to_end_ns_per_launch_stats);
  j.end_object();
  j.end_object();
}

void write_live_telemetry(JsonWriter& j, const LiveTelemetry& t) {
  j.begin_object();
  j.key("available");
  j.bool_value(t.available);
  j.key("driver_version");
  j.opt_string(t.driver_version);
  j.key("cuda_driver_version");
  j.opt_int(t.cuda_driver_version);
  j.key("temperature_c");
  j.opt_uint(t.temperature_c);
  j.key("sm_clock_mhz");
  j.opt_uint(t.sm_clock_mhz);
  j.key("memory_clock_mhz");
  j.opt_uint(t.memory_clock_mhz);
  j.key("max_sm_clock_mhz");
  j.opt_uint(t.max_sm_clock_mhz);
  j.key("max_memory_clock_mhz");
  j.opt_uint(t.max_memory_clock_mhz);
  j.key("power_draw_watts");
  j.opt_double(t.power_draw_watts);
  j.key("power_limit_watts");
  j.opt_double(t.power_limit_watts);
  j.key("gpu_utilization_pct");
  j.opt_uint(t.gpu_utilization_pct);
  j.key("memory_utilization_pct");
  j.opt_uint(t.memory_utilization_pct);
  j.key("pstate");
  j.opt_int(t.pstate);
  j.key("pcie_link_gen");
  j.opt_uint(t.pcie_link_gen);
  j.key("pcie_link_width");
  j.opt_uint(t.pcie_link_width);
  j.key("clocks_event_reasons_bitmask");
  j.opt_uint(t.clocks_event_reasons);
  j.key("mem_total_bytes");
  j.opt_uint(t.mem_total_bytes);
  j.key("mem_used_bytes");
  j.opt_uint(t.mem_used_bytes);
  j.key("mem_free_bytes");
  j.opt_uint(t.mem_free_bytes);
  j.key("notes");
  j.string_array(t.notes);
  j.end_object();
}

void write_static_device_props(JsonWriter& j, const DeviceStaticProperties& p) {
  j.begin_object();
  j.key("index");
  j.int_value(p.index);
  j.key("device_count");
  j.int_value(p.device_count);
  j.key("driver_api_version_raw");
  j.int_value(p.driver_api_version);
  j.key("driver_api_version");
  j.string_value(format_cuda_version_str(p.driver_api_version));
  j.key("name");
  j.string_value(p.name);
  j.key("uuid");
  j.string_value(p.uuid);
  j.key("compute_capability_major");
  j.int_value(p.compute_capability_major);
  j.key("compute_capability_minor");
  j.int_value(p.compute_capability_minor);
  j.key("compute_capability");
  j.string_value(std::to_string(p.compute_capability_major) + "." +
                 std::to_string(p.compute_capability_minor));
  j.key("multiprocessor_count");
  j.int_value(p.multiprocessor_count);
  j.key("total_global_mem_bytes");
  j.uint_value(p.total_global_mem_bytes);
  j.key("l2_cache_size_bytes");
  j.opt_int(p.l2_cache_size_bytes);
  j.key("warp_size");
  j.opt_int(p.warp_size);
  j.key("max_threads_per_block");
  j.opt_int(p.max_threads_per_block);
  j.key("max_block_dim");
  j.begin_array();
  j.opt_int(p.max_block_dim_x);
  j.opt_int(p.max_block_dim_y);
  j.opt_int(p.max_block_dim_z);
  j.end_array();
  j.key("max_grid_dim");
  j.begin_array();
  j.opt_int(p.max_grid_dim_x);
  j.opt_int(p.max_grid_dim_y);
  j.opt_int(p.max_grid_dim_z);
  j.end_array();
  j.key("max_threads_per_sm");
  j.opt_int(p.max_threads_per_sm);
  j.key("max_blocks_per_sm");
  j.opt_int(p.max_blocks_per_sm);
  j.key("max_shared_mem_per_block_bytes");
  j.opt_int(p.max_shared_mem_per_block_bytes);
  j.key("max_shared_mem_per_block_optin_bytes");
  j.opt_int(p.max_shared_mem_per_block_optin_bytes);
  j.key("max_shared_mem_per_sm_bytes");
  j.opt_int(p.max_shared_mem_per_sm_bytes);
  j.key("reserved_shared_mem_per_block_bytes");
  j.opt_int(p.reserved_shared_mem_per_block_bytes);
  j.key("max_registers_per_block");
  j.opt_int(p.max_registers_per_block);
  j.key("max_registers_per_sm");
  j.opt_int(p.max_registers_per_sm);
  j.key("total_constant_memory_bytes");
  j.opt_int(p.total_constant_memory_bytes);
  j.key("clock_rate_khz");
  j.opt_int(p.clock_rate_khz);
  j.key("memory_clock_rate_khz");
  j.opt_int(p.memory_clock_rate_khz);
  j.key("global_memory_bus_width_bits");
  j.opt_int(p.global_memory_bus_width_bits);
  j.key("pci_bus_id");
  j.opt_int(p.pci_bus_id);
  j.key("pci_device_id");
  j.opt_int(p.pci_device_id);
  j.key("async_engine_count");
  j.opt_int(p.async_engine_count);
  j.key("tcc_driver");
  j.opt_int(p.tcc_driver);
  j.key("integrated");
  j.opt_int(p.integrated);
  j.key("unified_addressing");
  j.opt_int(p.unified_addressing);
  j.key("concurrent_kernels");
  j.opt_int(p.concurrent_kernels);
  j.key("managed_memory");
  j.opt_int(p.managed_memory);
  j.key("memory_pools_supported");
  j.opt_int(p.memory_pools_supported);
  j.key("cooperative_launch");
  j.opt_int(p.cooperative_launch);
  j.key("cluster_launch");
  j.opt_int(p.cluster_launch);
  j.key("global_l1_cache_supported");
  j.opt_int(p.global_l1_cache_supported);
  j.key("local_l1_cache_supported");
  j.opt_int(p.local_l1_cache_supported);
  j.key("stream_priorities_supported");
  j.opt_int(p.stream_priorities_supported);
  j.key("single_to_double_perf_ratio");
  j.opt_int(p.single_to_double_perf_ratio);
  j.key("compute_preemption_supported");
  j.opt_int(p.compute_preemption_supported);
  j.key("unavailable_attributes");
  j.string_array(p.unavailable_attributes);
  j.end_object();
}

int emit_error_json(const Error& err) {
  JsonWriter j(2);
  j.begin_object();
  j.key("schema_version");
  j.string_value(CUDAMETRY_SCHEMA_VERSION);
  j.key("app_version");
  j.string_value(CUDAMETRY_VERSION);
  j.key("status");
  j.string_value("error");
  j.key("error_code");
  j.string_value(error_code_name(err.code));
  j.key("context");
  j.string_value(err.context);
  j.key("message");
  j.string_value(err.message);
  j.end_object();
  std::cerr << j.str() << "\n";
  return static_cast<int>(err.code);
}

}  // namespace

std::string usage_text() {
  return R"(CUDAmetry v)" CUDAMETRY_VERSION R"( - Native Measurement Prototype (CUDA Driver API + NVRTC)

Usage: cudametry-runner [options]

Options:
  --output <path>                   Write JSON result to file (default: stdout)
  --device <index>                  CUDA device index (default: 0)
  --arch <compute_XX>               NVRTC target arch (default: compute_<CC>)
  --nvrtc-path <dll_or_dir>         Explicit NVRTC DLL or bin directory (strict, no fallback)
  --cuda-driver-path <dll>          Explicit CUDA driver DLL path (strict, no fallback)
  --warmup-batches <N>              Warmup batches for benchmarks (default: 100)
  --measured-batches <N>            Measured batches for benchmarks (default: 30)
  --launches-per-batch <N>          Empty-kernel launches per batch (default: 1000)
  --empty-grid <G>                  Empty-kernel gridDim.x (default: 1)
  --empty-block <B>                 Empty-kernel blockDim.x (default: 1)
  --stream-bytes-per-buffer <B>     Bytes per streaming buffer; total=2*B (default: 67108864)
  --stream-iters-per-batch <N>      Streaming kernel launches per batch (default: 1)
  --stream-block-size <B>           Streaming kernel blockDim.x (default: 256)
  --skip-benchmarks                 Collect environment and device inventory only
  --version                         Print version and exit
  --help                            Show this help text and exit
)";
}

Result<RunnerOptions> parse_runner_options(int argc, char* argv[]) {
  RunnerOptions opts;
  opts.raw_argv.reserve(static_cast<std::size_t>(argc));
  for (int i = 0; i < argc; ++i) {
    opts.raw_argv.emplace_back(argv[i]);
  }

  auto need_val = [&](int& i, const char* flag) -> Result<std::string> {
    if (i + 1 >= argc) {
      return make_error(ErrorCode::InvalidArgument, "Missing value for " + std::string(flag));
    }
    return std::string(argv[++i]);
  };

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--help" || arg == "-h") {
      opts.show_help = true;
    } else if (arg == "--version") {
      opts.show_version = true;
    } else if (arg == "--skip-benchmarks") {
      opts.skip_benchmarks = true;
    } else if (arg == "--output") {
      auto v = need_val(i, "--output");
      if (!v) return v.error();
      opts.output_path = std::filesystem::path(v.value());
    } else if (arg == "--device") {
      auto v = need_val(i, "--device");
      if (!v) return v.error();
      auto n = parse_uint_arg<int>(v.value(), "--device");
      if (!n) return n.error();
      opts.device_index = n.value();
    } else if (arg == "--arch") {
      auto v = need_val(i, "--arch");
      if (!v) return v.error();
      opts.arch_override = v.value();
    } else if (arg == "--nvrtc-path") {
      auto v = need_val(i, "--nvrtc-path");
      if (!v) return v.error();
      opts.nvrtc_path = std::filesystem::path(v.value());
    } else if (arg == "--cuda-driver-path") {
      auto v = need_val(i, "--cuda-driver-path");
      if (!v) return v.error();
      opts.cuda_driver_path = std::filesystem::path(v.value());
    } else if (arg == "--warmup-batches") {
      auto v = need_val(i, "--warmup-batches");
      if (!v) return v.error();
      auto n = parse_uint_arg<std::uint32_t>(v.value(), "--warmup-batches");
      if (!n) return n.error();
      opts.empty_launch.warmup_batches = n.value();
      opts.streaming.warmup_batches = n.value();
    } else if (arg == "--measured-batches") {
      auto v = need_val(i, "--measured-batches");
      if (!v) return v.error();
      auto n = parse_uint_arg<std::uint32_t>(v.value(), "--measured-batches");
      if (!n) return n.error();
      opts.empty_launch.measured_batches = n.value();
      opts.streaming.measured_batches = n.value();
    } else if (arg == "--launches-per-batch") {
      auto v = need_val(i, "--launches-per-batch");
      if (!v) return v.error();
      auto n = parse_uint_arg<std::uint32_t>(v.value(), "--launches-per-batch");
      if (!n) return n.error();
      opts.empty_launch.launches_per_batch = n.value();
    } else if (arg == "--empty-grid") {
      auto v = need_val(i, "--empty-grid");
      if (!v) return v.error();
      auto n = parse_uint_arg<std::uint32_t>(v.value(), "--empty-grid");
      if (!n) return n.error();
      opts.empty_launch.grid_x = n.value();
    } else if (arg == "--empty-block") {
      auto v = need_val(i, "--empty-block");
      if (!v) return v.error();
      auto n = parse_uint_arg<std::uint32_t>(v.value(), "--empty-block");
      if (!n) return n.error();
      opts.empty_launch.block_x = n.value();
    } else if (arg == "--stream-bytes-per-buffer") {
      auto v = need_val(i, "--stream-bytes-per-buffer");
      if (!v) return v.error();
      auto n = parse_uint_arg<std::size_t>(v.value(), "--stream-bytes-per-buffer");
      if (!n) return n.error();
      opts.streaming.bytes_per_buffer = n.value();
    } else if (arg == "--stream-iters-per-batch") {
      auto v = need_val(i, "--stream-iters-per-batch");
      if (!v) return v.error();
      auto n = parse_uint_arg<std::uint32_t>(v.value(), "--stream-iters-per-batch");
      if (!n) return n.error();
      opts.streaming.iters_per_batch = n.value();
    } else if (arg == "--stream-block-size") {
      auto v = need_val(i, "--stream-block-size");
      if (!v) return v.error();
      auto n = parse_uint_arg<std::uint32_t>(v.value(), "--stream-block-size");
      if (!n) return n.error();
      opts.streaming.block_size = n.value();
    } else {
      return make_error(ErrorCode::InvalidArgument, "Unknown option: " + arg);
    }
  }
  return opts;
}

int execute_runner(const RunnerOptions& opts) {
  if (opts.show_help) {
    std::cout << usage_text();
    return 0;
  }
  if (opts.show_version) {
    std::cout << "cudametry-runner " << CUDAMETRY_VERSION << " (schema "
              << CUDAMETRY_SCHEMA_VERSION << ")\n";
    return 0;
  }

  std::vector<std::string> warnings;
  std::vector<std::string> unavailable_fields;

  // 1. Load CUDA Driver API strictly (no silent CPU fallback).
  auto api_res = CudaDriverApi::load(opts.cuda_driver_path);
  if (!api_res) {
    return emit_error_json(api_res.error());
  }
  const auto& api = api_res.value();

  // 2. Discover device inventory using official named constants from <cuda.h>.
  auto dev_res = query_device_inventory(api, opts.device_index);
  if (!dev_res) {
    return emit_error_json(dev_res.error());
  }
  const auto& dev = dev_res.value();
  for (const auto& u : dev.properties.unavailable_attributes) {
    unavailable_fields.push_back("device.static_properties." + u);
  }

  // 3. Optional NVML live telemetry.
  NvmlTelemetry nvml;
  if (!nvml.available()) {
    warnings.push_back("NVML live telemetry unavailable: " + nvml.init_error());
    unavailable_fields.push_back("device.live_telemetry");
  }
  const LiveTelemetry telem_before =
      nvml.sample_by_uuid_or_index(dev.properties.uuid, static_cast<unsigned int>(opts.device_index));

  if (telem_before.pstate.has_value() && *telem_before.pstate >= 8) {
    warnings.push_back(
        "GPU started in idle P-state P" + std::to_string(*telem_before.pstate) +
        " (low idle clocks expected before warmup).");
  }

  // 4. Load NVRTC strictly (no silent fallback) even in skip_benchmarks? Only required for
  //    compilation, unless user explicitly passed --nvrtc-path to test it.
  std::optional<NvrtcCompiler> compiler;
  if (!opts.skip_benchmarks || opts.nvrtc_path.has_value()) {
    auto nvrtc_res = NvrtcCompiler::load(opts.nvrtc_path);
    if (!nvrtc_res) {
      return emit_error_json(nvrtc_res.error());
    }
    compiler.emplace(std::move(nvrtc_res.value()));
  }

  std::optional<ProbeBenchmarkResult> probe_res;
  std::optional<EmptyLaunchBenchmarkResult> empty_res;
  std::optional<StreamingBenchmarkResult> stream_res;
  LiveTelemetry telem_after;

  const QpcClock clock;
  if (clock.frequency_hz() <= 0) {
    return emit_error_json(
        make_error(ErrorCode::Unsupported, "QueryPerformanceFrequency returned non-positive Hz"));
  }

  const std::string arch = opts.arch_override.has_value()
                               ? *opts.arch_override
                               : ("compute_" + std::to_string(dev.properties.compute_capability_major) +
                                  std::to_string(dev.properties.compute_capability_minor));
  const std::vector<std::string> nvrtc_options = {"--gpu-architecture=" + arch, "--std=c++20"};

  if (!opts.skip_benchmarks) {
    if (dev.properties.l2_cache_size_bytes.has_value() &&
        static_cast<std::uint64_t>(opts.streaming.bytes_per_buffer) * 2ULL <=
            static_cast<std::uint64_t>(*dev.properties.l2_cache_size_bytes) * 4ULL) {
      warnings.push_back(
          "Streaming total buffer size is <= 4x device L2 cache size; results may reflect L2 "
          "residency rather than DRAM-dominated streaming.");
    }

    CUcontext raw_ctx = nullptr;
    if (auto s = api.check(api.cuCtxCreate_v2(&raw_ctx, 0, dev.handle), "cuCtxCreate_v2"); !s) {
      return emit_error_json(s.error());
    }
    CudaContextGuard ctx(&api, raw_ctx);

    CUstream raw_stream = nullptr;
    if (auto s = api.check(api.cuStreamCreate(&raw_stream, CU_STREAM_DEFAULT), "cuStreamCreate");
        !s) {
      return emit_error_json(s.error());
    }
    CudaStreamGuard stream(&api, raw_stream);

    auto p = run_probe_correctness(api, *compiler, nvrtc_options, stream.get());
    if (!p) return emit_error_json(p.error());
    probe_res = std::move(p.value());

    auto e = run_empty_launch_benchmark(api, *compiler, nvrtc_options, stream.get(), clock,
                                        opts.empty_launch);
    if (!e) return emit_error_json(e.error());
    empty_res = std::move(e.value());

    auto st = run_streaming_benchmark(api, *compiler, nvrtc_options, stream.get(), clock,
                                      opts.streaming);
    if (!st) return emit_error_json(st.error());
    stream_res = std::move(st.value());

    telem_after = nvml.sample_by_uuid_or_index(dev.properties.uuid,
                                               static_cast<unsigned int>(opts.device_index));

    if (telem_before.sm_clock_mhz.has_value() && telem_after.sm_clock_mhz.has_value() &&
        *telem_before.sm_clock_mhz != *telem_after.sm_clock_mhz) {
      warnings.push_back("SM clock changed between start (" +
                         std::to_string(*telem_before.sm_clock_mhz) + " MHz) and end (" +
                         std::to_string(*telem_after.sm_clock_mhz) + " MHz).");
    }
    if (telem_after.clocks_event_reasons.has_value() && (*telem_after.clocks_event_reasons != 0ULL) &&
        (*telem_after.clocks_event_reasons != 1ULL)) {
      warnings.push_back("Non-idle clock event reason bitmask observed after benchmarks: " +
                         std::to_string(*telem_after.clocks_event_reasons));
    }
  } else {
    telem_after = telem_before;
  }

  warnings.push_back(
      "MinGW GCC host compiler is a project-specific choice for dynamic Driver API + NVRTC "
      "loading (NVIDIA officially supports MSVC for Windows NVCC host builds).");
  if (dev.properties.tcc_driver.has_value() && *dev.properties.tcc_driver == 0) {
    warnings.push_back(
        "WDDM driver model detected: launch latency and host-observed timings include OS scheduler "
        "and display-driver effects not present on Linux/TCC.");
  }

  std::string repro_cmd;
  for (std::size_t i = 0; i < opts.raw_argv.size(); ++i) {
    if (i > 0) repro_cmd.push_back(' ');
    repro_cmd += shell_quote_arg(opts.raw_argv[i]);
  }

  const auto env_cuda_path = get_env_var(L"CUDA_PATH");
  const auto reg_cuda_path = get_machine_env_var(L"CUDA_PATH");

  JsonWriter j(2);
  j.begin_object();
  j.key("schema_version");
  j.string_value(CUDAMETRY_SCHEMA_VERSION);
  j.key("app_version");
  j.string_value(CUDAMETRY_VERSION);
  j.key("status");
  j.string_value("ok");
  j.key("session_id");
  j.string_value(generate_session_id());
  j.key("timestamp_utc");
  j.string_value(current_timestamp_utc());
  j.key("reproduction_command");
  j.string_value(repro_cmd);
  j.key("argv");
  j.string_array(opts.raw_argv);

  j.key("environment");
  j.begin_object();
  j.key("os");
  j.string_value(detect_os_version());
  j.key("host_compiler");
  j.string_value(host_compiler_identity());
  j.key("qpc_frequency_hz");
  j.int_value(clock.frequency_hz());
  j.key("cuda_driver_dll_path");
  j.string_value(api.library_path().string());
  j.key("cuda_driver_api_version_raw");
  j.int_value(dev.properties.driver_api_version);
  j.key("cuda_driver_api_version");
  j.string_value(format_cuda_version_str(dev.properties.driver_api_version));
  j.key("cuda_path_process_env");
  if (env_cuda_path.has_value()) j.string_value(wide_to_utf8(*env_cuda_path));
  else j.null_value();
  j.key("cuda_path_machine_registry");
  if (reg_cuda_path.has_value()) j.string_value(wide_to_utf8(*reg_cuda_path));
  else j.null_value();
  j.key("nvrtc");
  if (compiler.has_value()) {
    const auto& v = compiler->version_info();
    j.begin_object();
    j.key("version");
    j.string_value(std::to_string(v.major) + "." + std::to_string(v.minor));
    j.key("major");
    j.int_value(v.major);
    j.key("minor");
    j.int_value(v.minor);
    j.key("dll_patch");
    j.int_value(v.dll_patch);
    j.key("nvrtc_dll_path");
    j.string_value(v.nvrtc_dll_path.string());
    j.key("builtins_dll_path");
    j.string_value(v.builtins_dll_path.string());
    j.key("target_arch");
    j.string_value(arch);
    j.end_object();
  } else {
    j.null_value();
  }
  j.key("nvml_available");
  j.bool_value(nvml.available());
  j.key("nvml_driver_version");
  j.opt_string(telem_before.driver_version);
  j.end_object();

  j.key("device");
  j.begin_object();
  j.key("static_properties");
  write_static_device_props(j, dev.properties);
  j.key("live_telemetry_before");
  write_live_telemetry(j, telem_before);
  j.key("live_telemetry_after");
  write_live_telemetry(j, telem_after);
  j.end_object();

  j.key("configuration");
  j.begin_object();
  j.key("device_index");
  j.int_value(opts.device_index);
  j.key("skip_benchmarks");
  j.bool_value(opts.skip_benchmarks);
  j.key("nvrtc_options");
  j.string_array(nvrtc_options);
  j.key("empty_launch");
  j.begin_object();
  j.key("warmup_batches");
  j.uint_value(opts.empty_launch.warmup_batches);
  j.key("measured_batches");
  j.uint_value(opts.empty_launch.measured_batches);
  j.key("launches_per_batch");
  j.uint_value(opts.empty_launch.launches_per_batch);
  j.key("grid_x");
  j.uint_value(opts.empty_launch.grid_x);
  j.key("block_x");
  j.uint_value(opts.empty_launch.block_x);
  j.end_object();
  j.key("streaming");
  j.begin_object();
  j.key("bytes_per_buffer");
  j.uint_value(opts.streaming.bytes_per_buffer);
  j.key("warmup_batches");
  j.uint_value(opts.streaming.warmup_batches);
  j.key("measured_batches");
  j.uint_value(opts.streaming.measured_batches);
  j.key("iters_per_batch");
  j.uint_value(opts.streaming.iters_per_batch);
  j.key("block_size");
  j.uint_value(opts.streaming.block_size);
  j.end_object();
  j.end_object();

  j.key("benchmarks");
  j.begin_object();
  j.key("probe_correctness");
  if (probe_res.has_value()) {
    j.begin_object();
    j.key("grid_x");
    j.uint_value(probe_res->grid_x);
    j.key("block_x");
    j.uint_value(probe_res->block_x);
    j.key("kernel");
    write_kernel_metadata(j, probe_res->kernel);
    j.key("correctness");
    write_correctness(j, probe_res->correctness);
    j.end_object();
  } else {
    j.null_value();
  }

  j.key("empty_launch");
  if (empty_res.has_value()) {
    j.begin_object();
    j.key("launch_sequence_ok");
    j.bool_value(empty_res->launch_sequence_ok);
    j.key("methodology");
    j.string_value(empty_res->methodology);
    j.key("kernel");
    write_kernel_metadata(j, empty_res->kernel);
    j.key("timings");
    write_three_way_timings(j, empty_res->timings);
    j.end_object();
  } else {
    j.null_value();
  }

  j.key("streaming_copy_add");
  if (stream_res.has_value()) {
    j.begin_object();
    j.key("element_count");
    j.uint_value(stream_res->element_count);
    j.key("grid_x");
    j.uint_value(stream_res->grid_x);
    j.key("block_size");
    j.uint_value(stream_res->config.block_size);
    j.key("bias");
    j.double_value(static_cast<double>(stream_res->bias));
    j.key("total_device_buffer_bytes");
    j.uint_value(stream_res->total_device_buffer_bytes);
    j.key("vram_free_before_alloc_bytes");
    j.uint_value(stream_res->vram_free_before_alloc_bytes);
    j.key("vram_total_bytes");
    j.uint_value(stream_res->vram_total_bytes);
    j.key("algorithmic_bytes_read_per_launch");
    j.uint_value(stream_res->algorithmic_bytes_read_per_launch);
    j.key("algorithmic_bytes_written_per_launch");
    j.uint_value(stream_res->algorithmic_bytes_written_per_launch);
    j.key("algorithmic_total_bytes_per_launch");
    j.uint_value(stream_res->algorithmic_total_bytes_per_launch);
    j.key("methodology");
    j.string_value(stream_res->methodology);
    j.key("caveat");
    j.string_value(stream_res->caveat);
    j.key("kernel");
    write_kernel_metadata(j, stream_res->kernel);
    j.key("correctness");
    write_correctness(j, stream_res->correctness);
    j.key("timings");
    write_three_way_timings(j, stream_res->timings);
    j.key("effective_bandwidth");
    j.begin_object();
    j.key("raw_gb_per_s");
    j.double_array(stream_res->effective_bandwidth_gb_per_s_samples);
    j.key("raw_gib_per_s");
    j.double_array(stream_res->effective_bandwidth_gib_per_s_samples);
    j.key("summary_gb_per_s");
    write_stats(j, stream_res->effective_bandwidth_gb_per_s_stats);
    j.key("summary_gib_per_s");
    write_stats(j, stream_res->effective_bandwidth_gib_per_s_stats);
    j.key("units_note");
    j.string_value("gb_per_s uses SI 1e9 bytes/s; gib_per_s uses IEC 2^30 bytes/s; derived from CUDA stream_elapsed interval and algorithmic bytes (NOT physical DRAM counter traffic).");
    j.end_object();
    j.end_object();
  } else {
    j.null_value();
  }
  j.end_object();

  j.key("warnings");
  j.string_array(warnings);
  j.key("unavailable_fields");
  j.string_array(unavailable_fields);
  j.end_object();

  const std::string output = j.str() + "\n";
  if (opts.output_path.has_value()) {
    const auto out_path = normalize_windows_path(*opts.output_path);
    std::error_code ec;
    if (!out_path.parent_path().empty()) {
      std::filesystem::create_directories(out_path.parent_path(), ec);
      if (ec) {
        return emit_error_json(
            make_error(ErrorCode::IoError, "Failed to create output directory: " + ec.message(),
                       out_path.parent_path().string()));
      }
    }
    std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
      return emit_error_json(
          make_error(ErrorCode::IoError, "Failed to open output file", out_path.string()));
    }
    ofs.write(output.data(), static_cast<std::streamsize>(output.size()));
    if (!ofs) {
      return emit_error_json(
          make_error(ErrorCode::IoError, "Failed to write output file", out_path.string()));
    }
  } else {
    std::cout << output;
  }

  return 0;
}

}  // namespace cudametry
