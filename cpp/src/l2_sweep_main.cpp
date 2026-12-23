#include <cuda.h>
#include <nvrtc.h>

#include <charconv>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "cudametry/cuda_driver.hpp"
#include "cudametry/device.hpp"
#include "cudametry/dll_loader.hpp"
#include "cudametry/json_writer.hpp"
#include "cudametry/nvml_telemetry.hpp"
#include "cudametry/nvrtc_compiler.hpp"
#include "cudametry/timing.hpp"

namespace {

// Phase 2C.5 cooperative multi-CTA workloads + zero-data cooperative barrier control.
// All kernels use Cooperative Groups grid.sync() and are launched via cuLaunchCooperativeKernel.
constexpr const char* kSweepSource = R"CU(
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

extern "C" __global__ void cudametry_l2_coop_barrier_ctrl(
    float* out,
    unsigned int passes) {
    cg::grid_group grid = cg::this_grid();
    const unsigned int bid = blockIdx.x;
    const unsigned int tid = threadIdx.x;
    #pragma unroll 1
    for (unsigned int p = 0; p < passes; ++p) {
        grid.sync();
    }
    out[bid * blockDim.x + tid] = static_cast<float>(passes);
}

extern "C" __global__ void cudametry_l2_coop_read_cg(
    const float* src,
    float* out,
    unsigned int n,
    unsigned int passes) {
    cg::grid_group grid = cg::this_grid();
    const unsigned int bid = blockIdx.x;
    const unsigned int tid = threadIdx.x;
    const unsigned int slice = n / gridDim.x;
    const unsigned int base = bid * slice;
    float acc = 0.0f;
    #pragma unroll 1
    for (unsigned int p = 0; p < passes; ++p) {
        for (unsigned int i = tid; i < slice; i += blockDim.x) {
            float v;
            asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(src + base + i));
            acc += v;
        }
        grid.sync();
    }
    out[bid * blockDim.x + tid] = acc;
}

extern "C" __global__ void cudametry_l2_coop_write_only(
    float* dst,
    unsigned int n,
    unsigned int passes) {
    cg::grid_group grid = cg::this_grid();
    const unsigned int bid = blockIdx.x;
    const unsigned int tid = threadIdx.x;
    const unsigned int slice = n / gridDim.x;
    const unsigned int base = bid * slice;
    #pragma unroll 1
    for (unsigned int p = 0; p < passes; ++p) {
        const float stamp = static_cast<float>((p + 1u) * 1000u);
        for (unsigned int i = tid; i < slice; i += blockDim.x) {
            const unsigned int idx = base + i;
            dst[idx] = stamp + static_cast<float>(idx & 255u);
        }
        grid.sync();
    }
}
)CU";

struct Options {
  std::string workload = "read_cg";  // barrier_ctrl | read_cg | write_only
  std::size_t bytes = 256ULL * 1024ULL;
  unsigned int grid_x = 16;
  unsigned int block_x = 256;
  unsigned int passes = 2;
  unsigned int warmup = 0;
  unsigned int iters = 1;
  int device_index = 0;
  bool dump_ptx = false;
  bool show_help = false;
};

bool parse_u64(const std::string& s, std::size_t& out) {
  if (s.empty() || s.front() == '-') return false;
  auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), out);
  return ec == std::errc{} && ptr == s.data() + s.size();
}

std::string usage() {
  return "Usage: cudametry-l2-sweep [--workload barrier_ctrl|read_cg|write_only] [--bytes <B>] "
         "[--grid <G>] [--block <T>] [--passes <P>] [--warmup <W>] [--iters <M>] "
         "[--device <idx>] [--dump-ptx]\n";
}

bool parse_args(int argc, char* argv[], Options& opts, std::string& err) {
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::optional<std::string> {
      if (i + 1 >= argc) return std::nullopt;
      return std::string(argv[++i]);
    };
    if (a == "--help" || a == "-h") {
      opts.show_help = true;
    } else if (a == "--dump-ptx") {
      opts.dump_ptx = true;
    } else if (a == "--workload") {
      auto v = next();
      if (!v || (*v != "barrier_ctrl" && *v != "read_cg" && *v != "write_only")) {
        err = "Expected --workload barrier_ctrl|read_cg|write_only";
        return false;
      }
      opts.workload = *v;
    } else if (a == "--bytes") {
      auto v = next();
      std::size_t n = 0;
      if (!v || !parse_u64(*v, n) || n < sizeof(float) || (n % sizeof(float)) != 0) {
        err = "--bytes must be a positive multiple of 4";
        return false;
      }
      opts.bytes = n;
    } else if (a == "--grid") {
      auto v = next();
      std::size_t n = 0;
      if (!v || !parse_u64(*v, n) || n == 0 || n > 1024) {
        err = "--grid must be in [1, 1024]";
        return false;
      }
      opts.grid_x = static_cast<unsigned int>(n);
    } else if (a == "--block") {
      auto v = next();
      std::size_t n = 0;
      if (!v || !parse_u64(*v, n) || n == 0 || n > 1024) {
        err = "--block must be in [1, 1024]";
        return false;
      }
      opts.block_x = static_cast<unsigned int>(n);
    } else if (a == "--passes") {
      auto v = next();
      std::size_t n = 0;
      if (!v || !parse_u64(*v, n) || n == 0 || n > 1024) {
        err = "--passes must be in [1, 1024]";
        return false;
      }
      opts.passes = static_cast<unsigned int>(n);
    } else if (a == "--warmup") {
      auto v = next();
      std::size_t n = 0;
      if (!v || !parse_u64(*v, n) || n > 100000) {
        err = "--warmup must be in [0, 100000]";
        return false;
      }
      opts.warmup = static_cast<unsigned int>(n);
    } else if (a == "--iters") {
      auto v = next();
      std::size_t n = 0;
      if (!v || !parse_u64(*v, n) || n == 0 || n > 10000) {
        err = "--iters must be in [1, 10000]";
        return false;
      }
      opts.iters = static_cast<unsigned int>(n);
    } else if (a == "--device") {
      auto v = next();
      std::size_t n = 0;
      if (!v || !parse_u64(*v, n)) {
        err = "--device must be a non-negative integer";
        return false;
      }
      opts.device_index = static_cast<int>(n);
    } else {
      err = "Unknown argument: " + a;
      return false;
    }
  }
  return true;
}

std::string kernel_name_for(const std::string& workload) {
  if (workload == "barrier_ctrl") return "cudametry_l2_coop_barrier_ctrl";
  if (workload == "read_cg") return "cudametry_l2_coop_read_cg";
  return "cudametry_l2_coop_write_only";
}

std::optional<std::filesystem::path> discover_cuda_include_dir(
    const cudametry::NvrtcVersionInfo& nvrtc_info) {
  std::error_code ec;
  auto try_root = [&ec](const std::filesystem::path& root) -> std::optional<std::filesystem::path> {
    const auto inc = cudametry::normalize_windows_path(root / L"include");
    if (std::filesystem::is_regular_file(inc / L"cooperative_groups.h", ec) && !ec) {
      return inc;
    }
    ec.clear();
    return std::nullopt;
  };
  if (auto p = cudametry::get_env_var(L"CUDAMETRY_CUDA_PATH")) {
    if (auto inc = try_root(*p)) return inc;
  }
  if (auto p = cudametry::get_env_var(L"CUDA_PATH")) {
    if (auto inc = try_root(*p)) return inc;
  }
  if (auto p = cudametry::get_machine_env_var(L"CUDA_PATH")) {
    if (auto inc = try_root(*p)) return inc;
  }
  const auto bin_dir = nvrtc_info.nvrtc_dll_path.parent_path();
  if (auto inc = try_root(bin_dir.parent_path())) return inc;
  if (auto inc = try_root(bin_dir.parent_path().parent_path())) return inc;
  return std::nullopt;
}

std::vector<std::string> extract_entry_ops(const std::string& ptx, const std::string& entry) {
  std::vector<std::string> ops;
  std::istringstream iss(ptx);
  std::string line;
  bool inside = false;
  int brace_depth = 0;
  const std::string marker = ".visible .entry " + entry + "(";
  while (std::getline(iss, line)) {
    if (!inside) {
      if (line.find(marker) != std::string::npos) {
        inside = true;
      }
      continue;
    }
    for (char c : line) {
      if (c == '{') ++brace_depth;
      if (c == '}') --brace_depth;
    }
    if (line.find("ld.global") != std::string::npos ||
        line.find("st.global") != std::string::npos ||
        line.find("ld.acquire") != std::string::npos ||
        line.find("barrier.sync") != std::string::npos ||
        line.find("bar.sync") != std::string::npos ||
        line.find("atom.add") != std::string::npos) {
      auto start = line.find_first_not_of(" \t");
      auto end = line.find_last_not_of(" \t\r\n");
      if (start != std::string::npos && end != std::string::npos) {
        ops.push_back(line.substr(start, end - start + 1));
      }
    }
    if (brace_depth == 0 && line.find('}') != std::string::npos) {
      break;
    }
  }
  return ops;
}

std::optional<int> query_func_attr_opt(const cudametry::CudaDriverApi& api, CUfunction fn,
                                       CUfunction_attribute attr) {
  int val = 0;
  return (api.cuFuncGetAttribute(&val, attr, fn) == CUDA_SUCCESS) ? std::optional<int>(val)
                                                                  : std::nullopt;
}

std::optional<int> query_dev_attr_opt(const cudametry::CudaDriverApi& api, CUdevice dev,
                                      CUdevice_attribute attr) {
  int val = 0;
  return (api.cuDeviceGetAttribute(&val, attr, dev) == CUDA_SUCCESS) ? std::optional<int>(val)
                                                                     : std::nullopt;
}

std::string access_prop_name(CUaccessProperty p) {
  switch (p) {
    case CU_ACCESS_PROPERTY_NORMAL:
      return "NORMAL";
    case CU_ACCESS_PROPERTY_STREAMING:
      return "STREAMING";
    case CU_ACCESS_PROPERTY_PERSISTING:
      return "PERSISTING";
    default:
      return "UNKNOWN(" + std::to_string(static_cast<int>(p)) + ")";
  }
}

void write_l2_policy(cudametry::JsonWriter& j, const cudametry::CudaDriverApi& api, CUdevice dev,
                     CUstream stream) {
  j.begin_object();
  j.key("l2_cache_size_bytes");
  j.opt_int(query_dev_attr_opt(api, dev, CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE));
  j.key("max_persisting_l2_cache_size_bytes");
  j.opt_int(query_dev_attr_opt(api, dev, CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE));
  j.key("max_access_policy_window_size_bytes");
  j.opt_int(query_dev_attr_opt(api, dev, CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE));

  j.key("ctx_persisting_l2_cache_size_limit_bytes");
  if (api.cuCtxGetLimit) {
    size_t lim = 0;
    if (api.cuCtxGetLimit(&lim, CU_LIMIT_PERSISTING_L2_CACHE_SIZE) == CUDA_SUCCESS) {
      j.uint_value(static_cast<std::uint64_t>(lim));
    } else {
      j.null_value();
    }
  } else {
    j.null_value();
  }

  j.key("stream_access_policy_window");
  if (api.cuStreamGetAttribute) {
    CUstreamAttrValue attr_val{};
    if (api.cuStreamGetAttribute(stream, CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW, &attr_val) ==
        CUDA_SUCCESS) {
      const auto& w = attr_val.accessPolicyWindow;
      j.begin_object();
      j.key("base_ptr");
      j.uint_value(reinterpret_cast<std::uintptr_t>(w.base_ptr));
      j.key("num_bytes");
      j.uint_value(static_cast<std::uint64_t>(w.num_bytes));
      j.key("hit_ratio");
      j.double_value(static_cast<double>(w.hitRatio));
      j.key("hit_prop");
      j.string_value(access_prop_name(w.hitProp));
      j.key("miss_prop");
      j.string_value(access_prop_name(w.missProp));
      j.end_object();
    } else {
      j.null_value();
    }
  } else {
    j.null_value();
  }
  j.end_object();
}

void write_telemetry(cudametry::JsonWriter& j, const cudametry::LiveTelemetry& t) {
  j.begin_object();
  j.key("available");
  j.bool_value(t.available);
  j.key("temperature_c");
  j.opt_uint(t.temperature_c);
  j.key("sm_clock_mhz");
  j.opt_uint(t.sm_clock_mhz);
  j.key("memory_clock_mhz");
  j.opt_uint(t.memory_clock_mhz);
  j.key("power_draw_watts");
  j.opt_double(t.power_draw_watts);
  j.key("pstate");
  j.opt_int(t.pstate);
  j.key("gpu_utilization_pct");
  j.opt_uint(t.gpu_utilization_pct);
  j.key("memory_utilization_pct");
  j.opt_uint(t.memory_utilization_pct);
  j.key("clocks_event_reasons");
  if (t.clocks_event_reasons.has_value()) {
    j.uint_value(*t.clocks_event_reasons);
  } else {
    j.null_value();
  }
  j.end_object();
}

void write_stats(cudametry::JsonWriter& j, const cudametry::StatsSummary& s) {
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

}  // namespace

int main(int argc, char* argv[]) {
  Options opts;
  std::string parse_err;
  if (!parse_args(argc, argv, opts, parse_err)) {
    std::cerr << "Error: " << parse_err << "\n" << usage();
    return 1;
  }
  if (opts.show_help) {
    std::cout << usage();
    return 0;
  }

  const bool is_barrier = (opts.workload == "barrier_ctrl");
  const bool is_read = (opts.workload == "read_cg");
  const bool is_write = (opts.workload == "write_only");

  const std::size_t n = is_barrier ? 0 : (opts.bytes / sizeof(float));
  std::size_t slice_elems = 0;
  std::size_t slice_bytes = 0;
  if (!is_barrier) {
    if (n % opts.grid_x != 0) {
      std::cerr << "Error: element count (" << n << ") must be divisible by --grid ("
                << opts.grid_x << ")\n";
      return 1;
    }
    slice_elems = n / opts.grid_x;
    slice_bytes = slice_elems * sizeof(float);
    if ((slice_bytes % 32ULL) != 0) {
      std::cerr << "Error: per-CTA slice bytes (" << slice_bytes
                << ") must be 32-byte sector aligned\n";
      return 1;
    }
    if (opts.bytes > static_cast<std::size_t>(UINT32_MAX) * sizeof(float)) {
      std::cerr << "Error: --bytes exceeds unsigned int element index range\n";
      return 1;
    }
  }

  auto api_res = cudametry::CudaDriverApi::load();
  if (!api_res) {
    std::cerr << "CUDA Driver load error: " << api_res.error().format() << "\n";
    return 2;
  }
  const auto& api = api_res.value();
  if (!api.cuLaunchCooperativeKernel || !api.cuOccupancyMaxActiveBlocksPerMultiprocessor) {
    std::cerr << "Error: CUDA driver missing cooperative launch / occupancy symbols\n";
    return 2;
  }

  auto dev_res = cudametry::query_device_inventory(api, opts.device_index);
  if (!dev_res) {
    std::cerr << "Device query error: " << dev_res.error().format() << "\n";
    return 3;
  }
  const auto& dev = dev_res.value();
  if (!dev.properties.cooperative_launch.has_value() || *dev.properties.cooperative_launch == 0) {
    std::cerr << "Error: device does not support CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH\n";
    return 3;
  }

  auto nvrtc_res = cudametry::NvrtcCompiler::load();
  if (!nvrtc_res) {
    std::cerr << "NVRTC load error: " << nvrtc_res.error().format() << "\n";
    return 4;
  }
  const auto& compiler = nvrtc_res.value();
  const auto inc_dir = discover_cuda_include_dir(compiler.version_info());
  if (!inc_dir.has_value()) {
    std::cerr << "Error: could not locate CUDA include/cooperative_groups.h for NVRTC\n";
    return 4;
  }
  const auto cccl_dir = cudametry::normalize_windows_path(*inc_dir / L"cccl");

  const std::string arch =
      "compute_" + std::to_string(dev.properties.compute_capability_major) +
      std::to_string(dev.properties.compute_capability_minor);
  std::vector<std::string> nvrtc_opts = {
      "--gpu-architecture=" + arch,
      "--std=c++20",
      "-I" + inc_dir->string(),
  };
  std::error_code ec;
  if (std::filesystem::is_directory(cccl_dir, ec) && !ec) {
    nvrtc_opts.push_back("-I" + cccl_dir.string());
  }

  auto comp_res = compiler.compile_to_ptx(kSweepSource, "l2_sweep.cu", nvrtc_opts);
  if (!comp_res) {
    std::cerr << "NVRTC compile error: " << comp_res.error().format() << "\n";
    return 5;
  }
  const auto& comp = comp_res.value();
  if (opts.dump_ptx) {
    std::cout << comp.ptx;
    return 0;
  }

  const std::string kname = kernel_name_for(opts.workload);
  const auto mem_ops = extract_entry_ops(comp.ptx, kname);

  CUcontext raw_ctx = nullptr;
  if (auto s = api.check(api.cuCtxCreate_v2(&raw_ctx, 0, dev.handle), "cuCtxCreate_v2"); !s) {
    std::cerr << s.error().format() << "\n";
    return 6;
  }
  cudametry::CudaContextGuard ctx(&api, raw_ctx);

  CUmodule raw_mod = nullptr;
  if (auto s = api.check(api.cuModuleLoadDataEx(&raw_mod, comp.ptx.data(), 0, nullptr, nullptr),
                         "cuModuleLoadDataEx");
      !s) {
    std::cerr << s.error().format() << "\n";
    return 7;
  }
  cudametry::CudaModuleGuard mod(&api, raw_mod);

  CUfunction fn = nullptr;
  if (auto s = api.check(api.cuModuleGetFunction(&fn, mod.get(), kname.c_str()),
                         "cuModuleGetFunction");
      !s) {
    std::cerr << s.error().format() << "\n";
    return 8;
  }

  int max_blocks_per_sm = 0;
  if (auto s = api.check(api.cuOccupancyMaxActiveBlocksPerMultiprocessor(
                             &max_blocks_per_sm, fn, static_cast<int>(opts.block_x), 0),
                         "cuOccupancyMaxActiveBlocksPerMultiprocessor");
      !s) {
    std::cerr << s.error().format() << "\n";
    return 8;
  }
  const int max_coop_blocks = max_blocks_per_sm * dev.properties.multiprocessor_count;
  if (max_blocks_per_sm <= 0 || static_cast<int>(opts.grid_x) > max_coop_blocks) {
    std::cerr << "Error: cooperative grid_x (" << opts.grid_x << ") exceeds co-residency limit ("
              << max_coop_blocks << ")\n";
    return 8;
  }

  CUstream raw_stream = nullptr;
  if (auto s = api.check(api.cuStreamCreate(&raw_stream, CU_STREAM_DEFAULT), "cuStreamCreate");
      !s) {
    std::cerr << s.error().format() << "\n";
    return 9;
  }
  cudametry::CudaStreamGuard stream(&api, raw_stream);

  const std::size_t out_elems =
      static_cast<std::size_t>(opts.grid_x) * static_cast<std::size_t>(opts.block_x);
  const std::size_t out_bytes = out_elems * sizeof(float);
  const std::size_t read_footprint = is_read ? opts.bytes : 0;
  const std::size_t write_footprint = is_write ? opts.bytes : out_bytes;
  const std::size_t total_allocated = read_footprint + write_footprint;

  // VRAM safety check (leave headroom for driver/CG scratch).
  if (dev.properties.total_global_mem_bytes > 0 &&
      total_allocated > (dev.properties.total_global_mem_bytes * 8ULL) / 10ULL) {
    std::cerr << "Error: requested allocation (" << total_allocated
              << " B) exceeds 80% of device VRAM (" << dev.properties.total_global_mem_bytes
              << " B)\n";
    return 10;
  }

  std::vector<float> h_src;
  std::vector<float> h_out;
  std::vector<float> h_dst;

  CUdeviceptr raw_src = 0, raw_out = 0, raw_dst = 0;
  cudametry::CudaBufferGuard d_src(&api, 0, 0);
  cudametry::CudaBufferGuard d_out(&api, 0, 0);
  cudametry::CudaBufferGuard d_dst(&api, 0, 0);

  if (is_read) {
    h_src.resize(n);
    // Keep values in [0, 31] so accumulated integer sums remain exact in float32 through 256 MiB+.
    for (std::size_t i = 0; i < n; ++i) {
      h_src[i] = static_cast<float>(i & 31ULL);
    }
    if (auto s = api.check(api.cuMemAlloc_v2(&raw_src, opts.bytes), "alloc src"); !s) {
      std::cerr << s.error().format() << "\n";
      return 10;
    }
    d_src = cudametry::CudaBufferGuard(&api, raw_src, opts.bytes);
    if (auto s = api.check(api.cuMemcpyHtoD_v2(d_src.get(), h_src.data(), opts.bytes), "HtoD src");
        !s) {
      std::cerr << s.error().format() << "\n";
      return 10;
    }
  }

  if (is_barrier || is_read) {
    h_out.assign(out_elems, -1.0f);
    if (auto s = api.check(api.cuMemAlloc_v2(&raw_out, out_bytes), "alloc out"); !s) {
      std::cerr << s.error().format() << "\n";
      return 10;
    }
    d_out = cudametry::CudaBufferGuard(&api, raw_out, out_bytes);
    if (auto s = api.check(api.cuMemcpyHtoD_v2(d_out.get(), h_out.data(), out_bytes), "HtoD out");
        !s) {
      std::cerr << s.error().format() << "\n";
      return 10;
    }
  }

  if (is_write) {
    h_dst.assign(n, -1.0f);
    if (auto s = api.check(api.cuMemAlloc_v2(&raw_dst, opts.bytes), "alloc dst"); !s) {
      std::cerr << s.error().format() << "\n";
      return 10;
    }
    d_dst = cudametry::CudaBufferGuard(&api, raw_dst, opts.bytes);
    if (auto s = api.check(api.cuMemcpyHtoD_v2(d_dst.get(), h_dst.data(), opts.bytes), "HtoD dst");
        !s) {
      std::cerr << s.error().format() << "\n";
      return 10;
    }
  }

  CUdeviceptr psrc = d_src.get();
  CUdeviceptr pout = d_out.get();
  CUdeviceptr pdst = d_dst.get();
  unsigned int n_u32 = static_cast<unsigned int>(n);
  unsigned int passes = opts.passes;
  void* params_barrier[] = {&pout, &passes};
  void* params_read[] = {&psrc, &pout, &n_u32, &passes};
  void* params_write[] = {&pdst, &n_u32, &passes};
  void** launch_params = is_barrier ? params_barrier : (is_read ? params_read : params_write);

  cudametry::NvmlTelemetry nvml;
  const auto telemetry_before =
      nvml.sample_by_uuid_or_index(dev.properties.uuid, static_cast<unsigned int>(opts.device_index));

  for (unsigned int w = 0; w < opts.warmup; ++w) {
    if (auto s = api.check(api.cuLaunchCooperativeKernel(fn, opts.grid_x, 1, 1, opts.block_x, 1, 1,
                                                         0, stream.get(), launch_params),
                           "warmup cuLaunchCooperativeKernel");
        !s) {
      std::cerr << s.error().format() << "\n";
      return 11;
    }
  }
  if (opts.warmup > 0) {
    if (auto s = api.check(api.cuStreamSynchronize(stream.get()), "warmup sync"); !s) {
      std::cerr << s.error().format() << "\n";
      return 11;
    }
  }

  CUevent raw_ev_start = nullptr, raw_ev_stop = nullptr;
  if (auto s = api.check(api.cuEventCreate(&raw_ev_start, CU_EVENT_DEFAULT), "ev_start"); !s) {
    std::cerr << s.error().format() << "\n";
    return 11;
  }
  cudametry::CudaEventGuard ev_start(&api, raw_ev_start);
  if (auto s = api.check(api.cuEventCreate(&raw_ev_stop, CU_EVENT_DEFAULT), "ev_stop"); !s) {
    std::cerr << s.error().format() << "\n";
    return 11;
  }
  cudametry::CudaEventGuard ev_stop(&api, raw_ev_stop);

  cudametry::QpcClock clock;
  std::vector<double> host_submit_ns;
  std::vector<double> stream_elapsed_ns;
  std::vector<double> end_to_end_ns;
  host_submit_ns.reserve(opts.iters);
  stream_elapsed_ns.reserve(opts.iters);
  end_to_end_ns.reserve(opts.iters);

  for (unsigned int it = 0; it < opts.iters; ++it) {
    if (auto s = api.check(api.cuEventRecord(ev_start.get(), stream.get()), "record start"); !s) {
      std::cerr << s.error().format() << "\n";
      return 11;
    }
    const auto t0 = clock.now_ticks();
    if (auto s = api.check(api.cuLaunchCooperativeKernel(fn, opts.grid_x, 1, 1, opts.block_x, 1, 1,
                                                         0, stream.get(), launch_params),
                           "cuLaunchCooperativeKernel");
        !s) {
      std::cerr << s.error().format() << "\n";
      return 11;
    }
    const auto t1 = clock.now_ticks();
    if (auto s = api.check(api.cuEventRecord(ev_stop.get(), stream.get()), "record stop"); !s) {
      std::cerr << s.error().format() << "\n";
      return 11;
    }
    if (auto s = api.check(api.cuStreamSynchronize(stream.get()), "cuStreamSynchronize"); !s) {
      std::cerr << s.error().format() << "\n";
      return 11;
    }
    const auto t2 = clock.now_ticks();
    float ev_ms = 0.0f;
    if (auto s = api.check(api.cuEventElapsedTime(&ev_ms, ev_start.get(), ev_stop.get()),
                           "cuEventElapsedTime");
        !s) {
      std::cerr << s.error().format() << "\n";
      return 11;
    }
    host_submit_ns.push_back(clock.elapsed_ns(t0, t1));
    stream_elapsed_ns.push_back(static_cast<double>(ev_ms) * 1.0e6);
    end_to_end_ns.push_back(clock.elapsed_ns(t0, t2));
  }

  const auto telemetry_after =
      nvml.sample_by_uuid_or_index(dev.properties.uuid, static_cast<unsigned int>(opts.device_index));

  std::size_t mismatches = 0;
  if (is_barrier) {
    if (auto s = api.check(api.cuMemcpyDtoH_v2(h_out.data(), d_out.get(), out_bytes), "DtoH out");
        !s) {
      std::cerr << s.error().format() << "\n";
      return 11;
    }
    const float expected = static_cast<float>(opts.passes);
    for (float v : h_out) {
      if (v != expected) ++mismatches;
    }
  } else if (is_read) {
    if (auto s = api.check(api.cuMemcpyDtoH_v2(h_out.data(), d_out.get(), out_bytes), "DtoH out");
        !s) {
      std::cerr << s.error().format() << "\n";
      return 11;
    }
    for (unsigned int bid = 0; bid < opts.grid_x; ++bid) {
      const std::size_t base = static_cast<std::size_t>(bid) * slice_elems;
      for (unsigned int tid = 0; tid < opts.block_x; ++tid) {
        float single_pass = 0.0f;
        for (std::size_t i = tid; i < slice_elems; i += opts.block_x) {
          single_pass += h_src[base + i];
        }
        const float expected = single_pass * static_cast<float>(opts.passes);
        if (h_out[static_cast<std::size_t>(bid) * opts.block_x + tid] != expected) {
          ++mismatches;
        }
      }
    }
  } else {
    if (auto s = api.check(api.cuMemcpyDtoH_v2(h_dst.data(), d_dst.get(), opts.bytes), "DtoH dst");
        !s) {
      std::cerr << s.error().format() << "\n";
      return 11;
    }
    const float stamp = static_cast<float>(opts.passes * 1000u);
    for (std::size_t idx = 0; idx < n; ++idx) {
      const float expected = stamp + static_cast<float>(idx & 255ULL);
      if (h_dst[idx] != expected) ++mismatches;
    }
  }
  const bool correct = (mismatches == 0);

  auto st_host = cudametry::compute_stats(host_submit_ns);
  auto st_stream = cudametry::compute_stats(stream_elapsed_ns);
  auto st_e2e = cudametry::compute_stats(end_to_end_ns);
  if (!st_host || !st_stream || !st_e2e) {
    std::cerr << "Stats error\n";
    return 12;
  }

  cudametry::JsonWriter j(2);
  j.begin_object();
  j.key("workload");
  j.string_value(opts.workload);
  j.key("kernel_name");
  j.string_value(kname);
  j.key("launch_api");
  j.string_value("cuLaunchCooperativeKernel");
  j.key("target_arch");
  j.string_value(arch);
  j.key("sm_count");
  j.int_value(dev.properties.multiprocessor_count);
  j.key("cooperative_launch_supported");
  j.int_value(*dev.properties.cooperative_launch);
  j.key("max_active_blocks_per_sm");
  j.int_value(max_blocks_per_sm);
  j.key("max_cooperative_blocks_total");
  j.int_value(max_coop_blocks);
  j.key("grid_x");
  j.uint_value(opts.grid_x);
  j.key("block_x");
  j.uint_value(opts.block_x);
  j.key("slice_bytes_per_cta");
  j.uint_value(slice_bytes);
  j.key("read_footprint_bytes");
  j.uint_value(read_footprint);
  j.key("write_footprint_bytes");
  j.uint_value(write_footprint);
  j.key("total_allocated_bytes");
  j.uint_value(total_allocated);
  j.key("total_touched_bytes");
  j.uint_value(total_allocated);
  j.key("unique_read_sectors_32b");
  j.uint_value((read_footprint + 31ULL) / 32ULL);
  j.key("unique_write_sectors_32b");
  j.uint_value((write_footprint + 31ULL) / 32ULL);
  j.key("repetition_count");
  j.uint_value(opts.passes);
  j.key("warmup_launches");
  j.uint_value(opts.warmup);
  j.key("measured_launches");
  j.uint_value(opts.iters);
  j.key("src_init_pattern");
  j.string_value(is_read ? "i & 31 (exact integer float32 sums)" : "not_applicable");
  j.key("correct");
  j.bool_value(correct);
  j.key("mismatches");
  j.uint_value(mismatches);
  j.key("timing_caveat");
  j.string_value(
      "host_submit_ns, stream_elapsed_ns, and end_to_end_ns are measured per isolated launch; "
      "for small microsecond kernels, stream_elapsed_ns recorded around an idle stream may "
      "include launch/scheduling overhead. Use NCU gpu__time_duration.sum separately for "
      "profiler-derived hardware kernel duration.");
  j.key("timings_ns");
  j.begin_object();
  j.key("host_submit");
  j.begin_object();
  j.key("summary");
  write_stats(j, st_host.value());
  j.key("samples");
  j.double_array(host_submit_ns);
  j.end_object();
  j.key("stream_elapsed");
  j.begin_object();
  j.key("summary");
  write_stats(j, st_stream.value());
  j.key("samples");
  j.double_array(stream_elapsed_ns);
  j.end_object();
  j.key("end_to_end");
  j.begin_object();
  j.key("summary");
  write_stats(j, st_e2e.value());
  j.key("samples");
  j.double_array(end_to_end_ns);
  j.end_object();
  j.end_object();
  j.key("telemetry_before");
  write_telemetry(j, telemetry_before);
  j.key("telemetry_after");
  write_telemetry(j, telemetry_after);
  j.key("l2_policy");
  write_l2_policy(j, api, dev.handle, stream.get());
  j.key("function_attributes");
  j.begin_object();
  j.key("CU_FUNC_ATTRIBUTE_NUM_REGS");
  j.opt_int(query_func_attr_opt(api, fn, CU_FUNC_ATTRIBUTE_NUM_REGS));
  j.key("CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES");
  j.opt_int(query_func_attr_opt(api, fn, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES));
  j.key("CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES");
  j.opt_int(query_func_attr_opt(api, fn, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES));
  j.key("CU_FUNC_ATTRIBUTE_PTX_VERSION");
  j.opt_int(query_func_attr_opt(api, fn, CU_FUNC_ATTRIBUTE_PTX_VERSION));
  j.key("CU_FUNC_ATTRIBUTE_BINARY_VERSION");
  j.opt_int(query_func_attr_opt(api, fn, CU_FUNC_ATTRIBUTE_BINARY_VERSION));
  j.end_object();
  j.key("ptx_sync_and_mem_ops");
  j.string_array(mem_ops);
  j.end_object();
  std::cout << j.str() << "\n";

  return correct ? 0 : 12;
}
