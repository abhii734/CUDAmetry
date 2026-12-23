#include <cuda.h>
#include <nvrtc.h>

#include <charconv>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "cudametry/cuda_driver.hpp"
#include "cudametry/device.hpp"
#include "cudametry/dll_loader.hpp"
#include "cudametry/json_writer.hpp"
#include "cudametry/kernels.hpp"
#include "cudametry/nvrtc_compiler.hpp"

namespace {

constexpr const char* kCoopSource = R"CU(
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
)CU";

struct Options {
  std::string kernel_id = "probe_affine";
  std::string dump_ptx_path;
  std::string load_module_path;
  bool compile_only = false;
  int device_index = 0;
  bool show_help = false;
};

struct KernelMeta {
  const char* source;
  const char* filename;
  const char* entry_name;
  bool is_coop;
  bool needs_cccl;
};

std::optional<KernelMeta> lookup_kernel(const std::string& id) {
  if (id == "probe_affine") {
    return KernelMeta{cudametry::kernels::kProbeKernelSource, "probe_affine.cu",
                      cudametry::kernels::kProbeKernelName, false, false};
  }
  if (id == "streaming_copy_add") {
    return KernelMeta{cudametry::kernels::kStreamingKernelSource, "streaming_copy_add.cu",
                      cudametry::kernels::kStreamingKernelName, false, false};
  }
  if (id == "empty") {
    return KernelMeta{cudametry::kernels::kEmptyKernelSource, "empty.cu",
                      cudametry::kernels::kEmptyKernelName, false, false};
  }
  if (id == "coop_read_cg") {
    return KernelMeta{kCoopSource, "coop_kernels.cu", "cudametry_l2_coop_read_cg", true, true};
  }
  if (id == "coop_barrier_ctrl") {
    return KernelMeta{kCoopSource, "coop_kernels.cu", "cudametry_l2_coop_barrier_ctrl", true, true};
  }
  if (id == "coop_read_default") {
    return KernelMeta{kCoopSource, "coop_kernels.cu", "cudametry_l2_coop_read_default", true, true};
  }
  return std::nullopt;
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
    } else if (a == "--compile-only") {
      opts.compile_only = true;
    } else if (a == "--kernel") {
      auto v = next();
      if (!v || !lookup_kernel(*v)) {
        err = "Expected --kernel probe_affine|streaming_copy_add|empty|coop_read_cg|coop_barrier_ctrl|coop_read_default";
        return false;
      }
      opts.kernel_id = *v;
    } else if (a == "--dump-ptx") {
      auto v = next();
      if (!v) { err = "Missing path for --dump-ptx"; return false; }
      opts.dump_ptx_path = *v;
    } else if (a == "--load-module") {
      auto v = next();
      if (!v) { err = "Missing path for --load-module"; return false; }
      opts.load_module_path = *v;
    } else {
      err = "Unknown argument: " + a;
      return false;
    }
  }
  return true;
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

std::optional<int> query_func_attr(const cudametry::CudaDriverApi& api, CUfunction fn,
                                   CUfunction_attribute attr) {
  int val = 0;
  return (api.cuFuncGetAttribute(&val, attr, fn) == CUDA_SUCCESS) ? std::optional<int>(val)
                                                                  : std::nullopt;
}

std::vector<char> read_binary_file(const std::string& path, bool null_terminate) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs) return {};
  const auto size = ifs.tellg();
  if (size <= 0) return {};
  std::vector<char> buf(static_cast<std::size_t>(size) + (null_terminate ? 1ULL : 0ULL), '\0');
  ifs.seekg(0);
  ifs.read(buf.data(), size);
  return buf;
}

}  // namespace

int main(int argc, char* argv[]) {
  Options opts;
  std::string err;
  if (!parse_args(argc, argv, opts, err)) {
    std::cerr << "Error: " << err << "\n";
    return 1;
  }
  if (opts.show_help) {
    std::cout << "Usage: cudametry-reg-probe --kernel <id> [--dump-ptx <path>] "
                 "[--compile-only] [--load-module <ptx_or_cubin>]\n";
    return 0;
  }
  const auto meta = *lookup_kernel(opts.kernel_id);

  std::vector<char> module_bytes;
  std::string module_source_kind = "nvrtc_ptx";
  std::vector<std::string> nvrtc_opts;
  std::string nvrtc_version;
  std::string compile_log;
  std::string target_arch = "compute_86";

  if (opts.load_module_path.empty()) {
    auto nvrtc_res = cudametry::NvrtcCompiler::load();
    if (!nvrtc_res) {
      std::cerr << "NVRTC load error: " << nvrtc_res.error().format() << "\n";
      return 4;
    }
    const auto& compiler = nvrtc_res.value();
    nvrtc_version = std::to_string(compiler.version_info().major) + "." +
                    std::to_string(compiler.version_info().minor);
    nvrtc_opts = {"--gpu-architecture=" + target_arch, "--std=c++20"};
    if (meta.needs_cccl) {
      auto inc_dir = discover_cuda_include_dir(compiler.version_info());
      if (!inc_dir) {
        std::cerr << "Error: could not locate CUDA include/cooperative_groups.h\n";
        return 4;
      }
      nvrtc_opts.push_back("-I" + inc_dir->string());
      const auto cccl_dir = cudametry::normalize_windows_path(*inc_dir / L"cccl");
      std::error_code ec;
      if (std::filesystem::is_directory(cccl_dir, ec) && !ec) {
        nvrtc_opts.push_back("-I" + cccl_dir.string());
      }
    }
    auto comp_res = compiler.compile_to_ptx(meta.source, meta.filename, nvrtc_opts);
    if (!comp_res) {
      std::cerr << "NVRTC compile error: " << comp_res.error().format() << "\n";
      return 5;
    }
    const auto& comp = comp_res.value();
    compile_log = comp.compile_log;
    if (!opts.dump_ptx_path.empty()) {
      std::ofstream ofs(opts.dump_ptx_path, std::ios::binary);
      if (!ofs) {
        std::cerr << "Error: cannot write " << opts.dump_ptx_path << "\n";
        return 5;
      }
      ofs.write(comp.ptx.data(), static_cast<std::streamsize>(comp.ptx.size()));
    }
    module_bytes.assign(comp.ptx.begin(), comp.ptx.end());
    module_bytes.push_back('\0');
    if (opts.compile_only) {
      cudametry::JsonWriter j(2);
      j.begin_object();
      j.key("kernel_id"); j.string_value(opts.kernel_id);
      j.key("entry_name"); j.string_value(meta.entry_name);
      j.key("nvrtc_version"); j.string_value(nvrtc_version);
      j.key("nvrtc_options"); j.string_array(nvrtc_opts);
      j.key("compile_log"); j.string_value(compile_log);
      j.key("ptx_bytes"); j.uint_value(comp.ptx.size());
      j.key("dumped_ptx_path"); j.string_value(opts.dump_ptx_path);
      j.end_object();
      std::cout << j.str() << "\n";
      return 0;
    }
  } else {
    module_source_kind = "external_file";
    const bool is_ptx = (opts.load_module_path.size() >= 4 &&
                         opts.load_module_path.substr(opts.load_module_path.size() - 4) == ".ptx");
    module_bytes = read_binary_file(opts.load_module_path, is_ptx);
    if (module_bytes.empty()) {
      std::cerr << "Error: failed reading module file " << opts.load_module_path << "\n";
      return 5;
    }
  }

  auto api_res = cudametry::CudaDriverApi::load();
  if (!api_res) {
    std::cerr << "CUDA Driver load error: " << api_res.error().format() << "\n";
    return 2;
  }
  const auto& api = api_res.value();
  auto dev_res = cudametry::query_device_inventory(api, opts.device_index);
  if (!dev_res) {
    std::cerr << "Device query error: " << dev_res.error().format() << "\n";
    return 3;
  }
  const auto& dev = dev_res.value();

  CUcontext raw_ctx = nullptr;
  if (auto s = api.check(api.cuCtxCreate_v2(&raw_ctx, 0, dev.handle), "cuCtxCreate_v2"); !s) {
    std::cerr << s.error().format() << "\n";
    return 6;
  }
  cudametry::CudaContextGuard ctx(&api, raw_ctx);

  // Capture Driver JIT info log if loading PTX.
  char jit_info[4096] = {};
  CUjit_option jit_opts[] = {CU_JIT_INFO_LOG_BUFFER, CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES};
  void* jit_vals[] = {jit_info, reinterpret_cast<void*>(static_cast<std::uintptr_t>(sizeof(jit_info)))};

  CUmodule raw_mod = nullptr;
  if (auto s = api.check(api.cuModuleLoadDataEx(&raw_mod, module_bytes.data(), 2, jit_opts, jit_vals),
                         "cuModuleLoadDataEx");
      !s) {
    std::cerr << s.error().format() << "\n";
    return 7;
  }
  cudametry::CudaModuleGuard mod(&api, raw_mod);

  CUfunction fn = nullptr;
  if (auto s = api.check(api.cuModuleGetFunction(&fn, mod.get(), meta.entry_name),
                         "cuModuleGetFunction");
      !s) {
    std::cerr << s.error().format() << "\n";
    return 8;
  }

  CUstream raw_stream = nullptr;
  if (auto s = api.check(api.cuStreamCreate(&raw_stream, CU_STREAM_DEFAULT), "cuStreamCreate"); !s) {
    std::cerr << s.error().format() << "\n";
    return 9;
  }
  cudametry::CudaStreamGuard stream(&api, raw_stream);

  unsigned int grid_x = meta.is_coop ? 16U : 4U;
  unsigned int block_x = 256U;
  bool correct = true;
  if (opts.kernel_id == "probe_affine") {
    constexpr std::size_t kN = 1024;
    constexpr std::size_t kBytes = kN * sizeof(float);
    std::vector<float> h_a(kN), h_b(kN), h_out(kN, 0.0f);
    for (std::size_t i = 0; i < kN; ++i) { h_a[i] = static_cast<float>(i); h_b[i] = static_cast<float>(i * 2); }
    CUdeviceptr ra = 0, rb = 0, ro = 0;
    (void)api.cuMemAlloc_v2(&ra, kBytes); cudametry::CudaBufferGuard da(&api, ra, kBytes);
    (void)api.cuMemAlloc_v2(&rb, kBytes); cudametry::CudaBufferGuard db(&api, rb, kBytes);
    (void)api.cuMemAlloc_v2(&ro, kBytes); cudametry::CudaBufferGuard dout(&api, ro, kBytes);
    (void)api.cuMemcpyHtoD_v2(da.get(), h_a.data(), kBytes);
    (void)api.cuMemcpyHtoD_v2(db.get(), h_b.data(), kBytes);
    CUdeviceptr pa = da.get(), pb = db.get(), po = dout.get();
    unsigned int n_u32 = static_cast<unsigned int>(kN);
    void* params[] = {&pa, &pb, &po, &n_u32};
    if (auto s = api.check(api.cuLaunchKernel(fn, grid_x, 1, 1, block_x, 1, 1, 0, stream.get(), params, nullptr), "launch"); !s) return 11;
    if (auto s = api.check(api.cuStreamSynchronize(stream.get()), "sync"); !s) return 11;
    (void)api.cuMemcpyDtoH_v2(h_out.data(), dout.get(), kBytes);
    for (std::size_t i = 0; i < kN; ++i) if (h_out[i] != h_a[i] * 2.0f + h_b[i]) correct = false;
  } else if (opts.kernel_id == "streaming_copy_add") {
    constexpr std::size_t kN = 1024;
    constexpr std::size_t kBytes = kN * sizeof(float);
    std::vector<float> h_s(kN), h_d(kN, 0.0f);
    for (std::size_t i = 0; i < kN; ++i) h_s[i] = static_cast<float>(i & 1023ULL);
    CUdeviceptr rs = 0, rd = 0;
    (void)api.cuMemAlloc_v2(&rs, kBytes); cudametry::CudaBufferGuard ds(&api, rs, kBytes);
    (void)api.cuMemAlloc_v2(&rd, kBytes); cudametry::CudaBufferGuard dd(&api, rd, kBytes);
    (void)api.cuMemcpyHtoD_v2(ds.get(), h_s.data(), kBytes);
    CUdeviceptr ps = ds.get(), pd = dd.get();
    float bias = 1.0f;
    unsigned int n_u32 = static_cast<unsigned int>(kN);
    void* params[] = {&ps, &pd, &bias, &n_u32};
    if (auto s = api.check(api.cuLaunchKernel(fn, grid_x, 1, 1, block_x, 1, 1, 0, stream.get(), params, nullptr), "launch"); !s) return 11;
    if (auto s = api.check(api.cuStreamSynchronize(stream.get()), "sync"); !s) return 11;
    (void)api.cuMemcpyDtoH_v2(h_d.data(), dd.get(), kBytes);
    for (std::size_t i = 0; i < kN; ++i) if (h_d[i] != h_s[i] + bias) correct = false;
  } else if (opts.kernel_id == "empty") {
    if (auto s = api.check(api.cuLaunchKernel(fn, 1, 1, 1, 1, 1, 1, 0, stream.get(), nullptr, nullptr), "launch"); !s) return 11;
    if (auto s = api.check(api.cuStreamSynchronize(stream.get()), "sync"); !s) return 11;
    grid_x = 1; block_x = 1;
  } else if (opts.kernel_id == "coop_barrier_ctrl") {
    constexpr std::size_t kOutElems = 16 * 256;
    constexpr std::size_t kOutBytes = kOutElems * sizeof(float);
    std::vector<float> h_o(kOutElems, -1.0f);
    CUdeviceptr ro = 0;
    (void)api.cuMemAlloc_v2(&ro, kOutBytes); cudametry::CudaBufferGuard dout(&api, ro, kOutBytes);
    CUdeviceptr po = dout.get();
    unsigned int passes = 1U;
    void* params[] = {&po, &passes};
    if (auto s = api.check(api.cuLaunchCooperativeKernel(fn, grid_x, 1, 1, block_x, 1, 1, 0, stream.get(), params), "coop launch"); !s) return 11;
    if (auto s = api.check(api.cuStreamSynchronize(stream.get()), "sync"); !s) return 11;
    (void)api.cuMemcpyDtoH_v2(h_o.data(), dout.get(), kOutBytes);
    for (float v : h_o) if (v != 1.0f) correct = false;
  } else {
    constexpr std::size_t kN = 65536;
    constexpr std::size_t kBytes = kN * sizeof(float);
    constexpr std::size_t kOutElems = 16 * 256;
    constexpr std::size_t kOutBytes = kOutElems * sizeof(float);
    std::vector<float> h_s(kN), h_o(kOutElems, -1.0f);
    for (std::size_t i = 0; i < kN; ++i) h_s[i] = static_cast<float>(i & 31ULL);
    CUdeviceptr rs = 0, ro = 0;
    (void)api.cuMemAlloc_v2(&rs, kBytes); cudametry::CudaBufferGuard ds(&api, rs, kBytes);
    (void)api.cuMemAlloc_v2(&ro, kOutBytes); cudametry::CudaBufferGuard dout(&api, ro, kOutBytes);
    (void)api.cuMemcpyHtoD_v2(ds.get(), h_s.data(), kBytes);
    CUdeviceptr ps = ds.get(), po = dout.get();
    unsigned int n_u32 = static_cast<unsigned int>(kN);
    unsigned int passes = 1U;
    void* params[] = {&ps, &po, &n_u32, &passes};
    if (auto s = api.check(api.cuLaunchCooperativeKernel(fn, grid_x, 1, 1, block_x, 1, 1, 0, stream.get(), params), "coop launch"); !s) return 11;
    if (auto s = api.check(api.cuStreamSynchronize(stream.get()), "sync"); !s) return 11;
    (void)api.cuMemcpyDtoH_v2(h_o.data(), dout.get(), kOutBytes);
    const std::size_t slice = kN / 16;
    for (unsigned int bid = 0; bid < 16; ++bid) {
      for (unsigned int tid = 0; tid < 256; ++tid) {
        float exp = 0.0f;
        for (std::size_t i = tid; i < slice; i += 256) exp += h_s[bid * slice + i];
        if (h_o[bid * 256 + tid] != exp) correct = false;
      }
    }
  }

  cudametry::JsonWriter j(2);
  j.begin_object();
  j.key("kernel_id"); j.string_value(opts.kernel_id);
  j.key("entry_name"); j.string_value(meta.entry_name);
  j.key("module_source_kind"); j.string_value(module_source_kind);
  j.key("load_module_path"); j.string_value(opts.load_module_path);
  j.key("grid_x"); j.uint_value(grid_x);
  j.key("block_x"); j.uint_value(block_x);
  j.key("correct"); j.bool_value(correct);
  j.key("jit_info_log"); j.string_value(std::string(jit_info));
  j.key("function_attributes");
  j.begin_object();
  j.key("CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK"); j.opt_int(query_func_attr(api, fn, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK));
  j.key("CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES"); j.opt_int(query_func_attr(api, fn, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES));
  j.key("CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES"); j.opt_int(query_func_attr(api, fn, CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES));
  j.key("CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES"); j.opt_int(query_func_attr(api, fn, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES));
  j.key("CU_FUNC_ATTRIBUTE_NUM_REGS"); j.opt_int(query_func_attr(api, fn, CU_FUNC_ATTRIBUTE_NUM_REGS));
  j.key("CU_FUNC_ATTRIBUTE_PTX_VERSION"); j.opt_int(query_func_attr(api, fn, CU_FUNC_ATTRIBUTE_PTX_VERSION));
  j.key("CU_FUNC_ATTRIBUTE_BINARY_VERSION"); j.opt_int(query_func_attr(api, fn, CU_FUNC_ATTRIBUTE_BINARY_VERSION));
  j.key("CU_FUNC_ATTRIBUTE_CACHE_MODE_CA"); j.opt_int(query_func_attr(api, fn, CU_FUNC_ATTRIBUTE_CACHE_MODE_CA));
  j.key("CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES"); j.opt_int(query_func_attr(api, fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES));
  j.end_object();
  j.end_object();
  std::cout << j.str() << "\n";
  return correct ? 0 : 12;
}
