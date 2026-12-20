#include <cuda.h>
#include <nvrtc.h>

#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "cudametry/cuda_driver.hpp"
#include "cudametry/device.hpp"
#include "cudametry/json_writer.hpp"
#include "cudametry/nvrtc_compiler.hpp"

namespace {

constexpr const char* kProbeSource = R"CU(
extern "C" __global__ void cudametry_l2_read_default(
    const float* src,
    float* out,
    unsigned int n,
    unsigned int passes) {
    const unsigned int tid = threadIdx.x;
    float acc = 0.0f;
    #pragma unroll 1
    for (unsigned int p = 0; p < passes; ++p) {
        for (unsigned int i = tid; i < n; i += blockDim.x) {
            acc += src[i];
        }
        __syncthreads();
    }
    out[tid] = acc;
}

extern "C" __global__ void cudametry_l2_read_cg(
    const float* src,
    float* out,
    unsigned int n,
    unsigned int passes) {
    const unsigned int tid = threadIdx.x;
    float acc = 0.0f;
    #pragma unroll 1
    for (unsigned int p = 0; p < passes; ++p) {
        for (unsigned int i = tid; i < n; i += blockDim.x) {
            float v;
            asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(src + i));
            acc += v;
        }
        __syncthreads();
    }
    out[tid] = acc;
}

extern "C" __global__ void cudametry_l2_read_nc(
    const float* src,
    float* out,
    unsigned int n,
    unsigned int passes) {
    const unsigned int tid = threadIdx.x;
    float acc = 0.0f;
    #pragma unroll 1
    for (unsigned int p = 0; p < passes; ++p) {
        for (unsigned int i = tid; i < n; i += blockDim.x) {
            float v;
            asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(v) : "l"(src + i));
            acc += v;
        }
        __syncthreads();
    }
    out[tid] = acc;
}

extern "C" __global__ void cudametry_l2_write_only(
    float* dst,
    unsigned int n,
    unsigned int passes) {
    const unsigned int tid = threadIdx.x;
    #pragma unroll 1
    for (unsigned int p = 0; p < passes; ++p) {
        for (unsigned int i = tid; i < n; i += blockDim.x) {
            dst[i] = static_cast<float>((i + p) & 1023u);
        }
        __syncthreads();
    }
}
)CU";

struct Options {
  std::string variant = "cg";
  std::size_t footprint_bytes = 256ULL * 1024ULL;
  unsigned int passes = 2;
  unsigned int block_x = 256;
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
  return "Usage: cudametry-l2-probe [--variant cg|default|nc|write_only] [--bytes <B>] "
         "[--passes <P>] [--block <T>] [--device <idx>] [--dump-ptx]\n";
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
      if (!v || (*v != "cg" && *v != "default" && *v != "nc" && *v != "write_only")) {
        err = "Expected --variant cg|default|nc|write_only";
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
      opts.footprint_bytes = n;
    } else if (a == "--passes") {
      auto v = next();
      std::size_t n = 0;
      if (!v || !parse_u64(*v, n) || n == 0 || n > 1024) {
        err = "--passes must be in [1, 1024]";
        return false;
      }
      opts.passes = static_cast<unsigned int>(n);
    } else if (a == "--block") {
      auto v = next();
      std::size_t n = 0;
      if (!v || !parse_u64(*v, n) || n == 0 || n > 1024) {
        err = "--block must be in [1, 1024]";
        return false;
      }
      opts.block_x = static_cast<unsigned int>(n);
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
  if (variant == "cg") return "cudametry_l2_read_cg";
  if (variant == "default") return "cudametry_l2_read_default";
  if (variant == "nc") return "cudametry_l2_read_nc";
  return "cudametry_l2_write_only";
}

std::vector<std::string> extract_entry_mem_ops(const std::string& ptx, const std::string& entry) {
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
        line.find("bar.sync") != std::string::npos) {
      auto start = line.find_first_not_of(" \t");
      auto end = line.find_last_not_of(" \t\r\n");
      if (start != std::string::npos && end != std::string::npos) {
        ops.push_back(line.substr(start, end - start + 1));
      }
    }
  }
  return ops;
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

  auto nvrtc_res = cudametry::NvrtcCompiler::load();
  if (!nvrtc_res) {
    std::cerr << "NVRTC load error: " << nvrtc_res.error().format() << "\n";
    return 4;
  }
  const auto& compiler = nvrtc_res.value();

  const std::string arch =
      "compute_" + std::to_string(dev.properties.compute_capability_major) +
      std::to_string(dev.properties.compute_capability_minor);
  const std::vector<std::string> nvrtc_opts = {"--gpu-architecture=" + arch, "--std=c++20"};
  auto comp_res = compiler.compile_to_ptx(kProbeSource, "l2_probe.cu", nvrtc_opts);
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
  const auto mem_ops = extract_entry_mem_ops(comp.ptx, kname);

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

  CUstream raw_stream = nullptr;
  if (auto s = api.check(api.cuStreamCreate(&raw_stream, CU_STREAM_DEFAULT), "cuStreamCreate");
      !s) {
    std::cerr << s.error().format() << "\n";
    return 9;
  }
  cudametry::CudaStreamGuard stream(&api, raw_stream);

  const std::size_t n = opts.footprint_bytes / sizeof(float);
  const unsigned int n_u32 = static_cast<unsigned int>(n);
  unsigned int passes = opts.passes;
  bool correct = true;
  std::size_t read_footprint = 0;
  std::size_t write_footprint = 0;
  std::size_t total_allocated = 0;
  std::size_t total_touched = 0;
  std::size_t mismatches = 0;

  if (opts.variant == "write_only") {
    std::vector<float> h_dst(n, -1.0f);
    CUdeviceptr raw_dst = 0;
    if (auto s = api.check(api.cuMemAlloc_v2(&raw_dst, opts.footprint_bytes), "alloc dst"); !s) {
      std::cerr << s.error().format() << "\n";
      return 10;
    }
    cudametry::CudaBufferGuard d_dst(&api, raw_dst, opts.footprint_bytes);
    if (auto s = api.check(api.cuMemcpyHtoD_v2(d_dst.get(), h_dst.data(), opts.footprint_bytes),
                           "HtoD dst");
        !s) {
      std::cerr << s.error().format() << "\n";
      return 10;
    }
    CUdeviceptr pdst = d_dst.get();
    unsigned int nu = n_u32;
    void* params[] = {&pdst, &nu, &passes};
    if (auto s = api.check(api.cuLaunchKernel(fn, 1, 1, 1, opts.block_x, 1, 1, 0, stream.get(),
                                              params, nullptr),
                           "cuLaunchKernel write_only");
        !s) {
      std::cerr << s.error().format() << "\n";
      return 11;
    }
    if (auto s = api.check(api.cuStreamSynchronize(stream.get()), "sync"); !s) {
      std::cerr << s.error().format() << "\n";
      return 11;
    }
    if (auto s = api.check(api.cuMemcpyDtoH_v2(h_dst.data(), d_dst.get(), opts.footprint_bytes),
                           "DtoH dst");
        !s) {
      std::cerr << s.error().format() << "\n";
      return 11;
    }
    const unsigned int last_p = opts.passes - 1;
    for (std::size_t i = 0; i < n; ++i) {
      const float expected = static_cast<float>((static_cast<unsigned int>(i) + last_p) & 1023u);
      if (h_dst[i] != expected) ++mismatches;
    }
    correct = (mismatches == 0);
    write_footprint = opts.footprint_bytes;
    total_allocated = opts.footprint_bytes;
    total_touched = opts.footprint_bytes;
  } else {
    std::vector<float> h_src(n);
    for (std::size_t i = 0; i < n; ++i) {
      h_src[i] = static_cast<float>(i & 1023ULL);
    }
    const std::size_t out_bytes = static_cast<std::size_t>(opts.block_x) * sizeof(float);
    std::vector<float> h_out(opts.block_x, -1.0f);

    CUdeviceptr raw_src = 0;
    CUdeviceptr raw_out = 0;
    if (auto s = api.check(api.cuMemAlloc_v2(&raw_src, opts.footprint_bytes), "alloc src"); !s) {
      std::cerr << s.error().format() << "\n";
      return 10;
    }
    cudametry::CudaBufferGuard d_src(&api, raw_src, opts.footprint_bytes);
    if (auto s = api.check(api.cuMemAlloc_v2(&raw_out, out_bytes), "alloc out"); !s) {
      std::cerr << s.error().format() << "\n";
      return 10;
    }
    cudametry::CudaBufferGuard d_out(&api, raw_out, out_bytes);

    if (auto s = api.check(api.cuMemcpyHtoD_v2(d_src.get(), h_src.data(), opts.footprint_bytes),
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
    unsigned int nu = n_u32;
    void* params[] = {&psrc, &pout, &nu, &passes};
    if (auto s = api.check(api.cuLaunchKernel(fn, 1, 1, 1, opts.block_x, 1, 1, 0, stream.get(),
                                              params, nullptr),
                           "cuLaunchKernel read");
        !s) {
      std::cerr << s.error().format() << "\n";
      return 11;
    }
    if (auto s = api.check(api.cuStreamSynchronize(stream.get()), "sync"); !s) {
      std::cerr << s.error().format() << "\n";
      return 11;
    }
    if (auto s = api.check(api.cuMemcpyDtoH_v2(h_out.data(), d_out.get(), out_bytes), "DtoH out");
        !s) {
      std::cerr << s.error().format() << "\n";
      return 11;
    }

    for (unsigned int tid = 0; tid < opts.block_x; ++tid) {
      float single_pass = 0.0f;
      for (std::size_t i = tid; i < n; i += opts.block_x) {
        single_pass += h_src[i];
      }
      const float expected = single_pass * static_cast<float>(opts.passes);
      if (h_out[tid] != expected) ++mismatches;
    }
    correct = (mismatches == 0);
    read_footprint = opts.footprint_bytes;
    write_footprint = out_bytes;
    total_allocated = opts.footprint_bytes + out_bytes;
    total_touched = opts.footprint_bytes + out_bytes;
  }

  cudametry::JsonWriter j(2);
  j.begin_object();
  j.key("variant");
  j.string_value(opts.variant);
  j.key("kernel_name");
  j.string_value(kname);
  j.key("target_arch");
  j.string_value(arch);
  j.key("grid_x");
  j.uint_value(1);
  j.key("block_x");
  j.uint_value(opts.block_x);
  j.key("read_footprint_bytes");
  j.uint_value(read_footprint);
  j.key("write_footprint_bytes");
  j.uint_value(write_footprint);
  j.key("total_allocated_bytes");
  j.uint_value(total_allocated);
  j.key("total_touched_bytes");
  j.uint_value(total_touched);
  j.key("unique_read_sectors_32b");
  j.uint_value((read_footprint + 31ULL) / 32ULL);
  j.key("unique_write_sectors_32b");
  j.uint_value((write_footprint + 31ULL) / 32ULL);
  j.key("repetition_count");
  j.uint_value(opts.passes);
  j.key("correct");
  j.bool_value(correct);
  j.key("mismatches");
  j.uint_value(mismatches);
  j.key("ptx_mem_ops");
  j.string_array(mem_ops);
  j.end_object();
  std::cout << j.str() << "\n";

  return correct ? 0 : 12;
}
