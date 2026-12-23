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
#include "cudametry/nvrtc_compiler.hpp"

namespace {

// Cooperative multi-CTA L2 probe using NVIDIA Cooperative Groups grid.sync().
// Each CTA owns a distinct contiguous aligned slice of `src` and revisits that same slice
// on every pass after a genuine grid-wide barrier.
constexpr const char* kCoopProbeSource = R"CU(
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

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

extern "C" __global__ void cudametry_l2_coop_read_default(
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
            acc += src[base + i];
        }
        grid.sync();
    }
    out[bid * blockDim.x + tid] = acc;
}

extern "C" __global__ void cudametry_l2_coop_read_nc(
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
            asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(v) : "l"(src + base + i));
            acc += v;
        }
        grid.sync();
    }
    out[bid * blockDim.x + tid] = acc;
}
)CU";

struct Options {
  std::string variant = "cg";
  std::size_t read_bytes = 256ULL * 1024ULL;
  unsigned int grid_x = 16;
  unsigned int block_x = 256;
  unsigned int passes = 2;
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
  return "Usage: cudametry-l2-coop-probe [--variant cg|default|nc] [--bytes <B>] "
         "[--grid <G>] [--block <T>] [--passes <P>] [--device <idx>] [--dump-ptx]\n";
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
    } else if (a == "--variant") {
      auto v = next();
      if (!v || (*v != "cg" && *v != "default" && *v != "nc")) {
        err = "Expected --variant cg|default|nc";
        return false;
      }
      opts.variant = *v;
    } else if (a == "--bytes") {
      auto v = next();
      std::size_t n = 0;
      if (!v || !parse_u64(*v, n) || n < sizeof(float) || (n % sizeof(float)) != 0) {
        err = "--bytes must be a positive multiple of 4";
        return false;
      }
      opts.read_bytes = n;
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

std::string kernel_name_for(const std::string& variant) {
  if (variant == "cg") return "cudametry_l2_coop_read_cg";
  if (variant == "default") return "cudametry_l2_coop_read_default";
  return "cudametry_l2_coop_read_nc";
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
  // Fallback relative to discovered nvrtc64_*.dll (<root>\bin\x64\nvrtc*.dll or <root>\bin\).
  const auto bin_dir = nvrtc_info.nvrtc_dll_path.parent_path();
  if (auto inc = try_root(bin_dir.parent_path())) return inc;
  if (auto inc = try_root(bin_dir.parent_path().parent_path())) return inc;
  return std::nullopt;
}

std::vector<std::string> extract_entry_sync_and_mem_ops(const std::string& ptx,
                                                        const std::string& entry) {
  std::vector<std::string> ops;
  std::istringstream iss(ptx);
  std::string line;
  bool inside = false;
  const std::string marker = ".visible .entry " + entry + "(";
  while (std::getline(iss, line)) {
    if (!inside) {
      if (line.find(marker) != std::string::npos) {
        inside = true;
      }
      continue;
    }
    if (line.find('}') != std::string::npos) {
      break;
    }
    if (line.find("ld.global") != std::string::npos ||
        line.find("st.global") != std::string::npos ||
        line.find("barrier.sync") != std::string::npos ||
        line.find("bar.sync") != std::string::npos ||
        line.find("atom.add") != std::string::npos) {
      auto start = line.find_first_not_of(" \t");
      auto end = line.find_last_not_of(" \t\r\n");
      if (start != std::string::npos && end != std::string::npos) {
        ops.push_back(line.substr(start, end - start + 1));
      }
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

  const std::size_t n = opts.read_bytes / sizeof(float);
  if (n % opts.grid_x != 0) {
    std::cerr << "Error: element count (" << n << ") must be divisible by --grid (" << opts.grid_x
              << ") for aligned per-CTA slices\n";
    return 1;
  }
  const std::size_t slice_elems = n / opts.grid_x;
  const std::size_t slice_bytes = slice_elems * sizeof(float);
  if ((slice_bytes % 32ULL) != 0) {
    std::cerr << "Error: per-CTA slice bytes (" << slice_bytes
              << ") must be 32-byte sector aligned\n";
    return 1;
  }

  auto api_res = cudametry::CudaDriverApi::load();
  if (!api_res) {
    std::cerr << "CUDA Driver load error: " << api_res.error().format() << "\n";
    return 2;
  }
  const auto& api = api_res.value();

  if (!api.cuLaunchCooperativeKernel || !api.cuOccupancyMaxActiveBlocksPerMultiprocessor) {
    std::cerr << "Error: CUDA driver missing cuLaunchCooperativeKernel or "
                 "cuOccupancyMaxActiveBlocksPerMultiprocessor\n";
    return 2;
  }

  auto dev_res = cudametry::query_device_inventory(api, opts.device_index);
  if (!dev_res) {
    std::cerr << "Device query error: " << dev_res.error().format() << "\n";
    return 3;
  }
  const auto& dev = dev_res.value();

  // Precondition 1: verify CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH.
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

  auto comp_res = compiler.compile_to_ptx(kCoopProbeSource, "l2_coop_probe.cu", nvrtc_opts);
  if (!comp_res) {
    std::cerr << "NVRTC compile error: " << comp_res.error().format() << "\n";
    return 5;
  }
  const auto& comp = comp_res.value();

  if (opts.dump_ptx) {
    std::cout << comp.ptx;
    return 0;
  }

  const std::string kname = kernel_name_for(opts.variant);
  const auto mem_ops = extract_entry_sync_and_mem_ops(comp.ptx, kname);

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

  // Precondition 2 & 3: query active blocks per SM and verify full co-residency.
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
              << max_coop_blocks << " = " << max_blocks_per_sm << " blocks/SM * "
              << dev.properties.multiprocessor_count << " SMs)\n";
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

  std::vector<float> h_src(n);
  for (std::size_t i = 0; i < n; ++i) {
    h_src[i] = static_cast<float>(i & 1023ULL);
  }
  std::vector<float> h_out(out_elems, -1.0f);

  CUdeviceptr raw_src = 0, raw_out = 0;
  if (auto s = api.check(api.cuMemAlloc_v2(&raw_src, opts.read_bytes), "alloc src"); !s) {
    std::cerr << s.error().format() << "\n";
    return 10;
  }
  cudametry::CudaBufferGuard d_src(&api, raw_src, opts.read_bytes);
  if (auto s = api.check(api.cuMemAlloc_v2(&raw_out, out_bytes), "alloc out"); !s) {
    std::cerr << s.error().format() << "\n";
    return 10;
  }
  cudametry::CudaBufferGuard d_out(&api, raw_out, out_bytes);

  if (auto s = api.check(api.cuMemcpyHtoD_v2(d_src.get(), h_src.data(), opts.read_bytes),
                         "HtoD src");
      !s) {
    std::cerr << s.error().format() << "\n";
    return 10;
  }
  if (auto s = api.check(api.cuMemcpyHtoD_v2(d_out.get(), h_out.data(), out_bytes), "HtoD out");
      !s) {
    std::cerr << s.error().format() << "\n";
    return 10;
  }

  CUdeviceptr psrc = d_src.get();
  CUdeviceptr pout = d_out.get();
  unsigned int n_u32 = static_cast<unsigned int>(n);
  unsigned int passes = opts.passes;
  void* params[] = {&psrc, &pout, &n_u32, &passes};

  // Precondition 4: launch using cuLaunchCooperativeKernel (not ordinary cuLaunchKernel).
  if (auto s = api.check(api.cuLaunchCooperativeKernel(fn, opts.grid_x, 1, 1, opts.block_x, 1, 1,
                                                       0, stream.get(), params),
                         "cuLaunchCooperativeKernel");
      !s) {
    std::cerr << s.error().format() << "\n";
    return 11;
  }
  if (auto s = api.check(api.cuStreamSynchronize(stream.get()), "cuStreamSynchronize"); !s) {
    std::cerr << s.error().format() << "\n";
    return 11;
  }
  if (auto s = api.check(api.cuMemcpyDtoH_v2(h_out.data(), d_out.get(), out_bytes), "DtoH out");
      !s) {
    std::cerr << s.error().format() << "\n";
    return 11;
  }

  std::size_t mismatches = 0;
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
  const bool correct = (mismatches == 0);

  cudametry::JsonWriter j(2);
  j.begin_object();
  j.key("variant");
  j.string_value(opts.variant);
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
  j.uint_value(opts.read_bytes);
  j.key("write_footprint_bytes");
  j.uint_value(out_bytes);
  j.key("total_allocated_bytes");
  j.uint_value(opts.read_bytes + out_bytes);
  j.key("total_touched_bytes");
  j.uint_value(opts.read_bytes + out_bytes);
  j.key("unique_read_sectors_32b");
  j.uint_value((opts.read_bytes + 31ULL) / 32ULL);
  j.key("unique_write_sectors_32b");
  j.uint_value((out_bytes + 31ULL) / 32ULL);
  j.key("repetition_count");
  j.uint_value(opts.passes);
  j.key("correct");
  j.bool_value(correct);
  j.key("mismatches");
  j.uint_value(mismatches);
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
