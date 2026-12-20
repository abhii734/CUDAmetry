#include "cudametry/benchmark.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

#include "cudametry/kernels.hpp"

namespace cudametry {

namespace {

void query_func_attr(const CudaDriverApi& api, CUfunction fn, CUfunction_attribute attr,
                     const char* name, std::optional<int>& target,
                     std::vector<std::string>& notes) {
  int val = 0;
  const CUresult r = api.cuFuncGetAttribute(&val, attr, fn);
  if (r == CUDA_SUCCESS) {
    target = val;
  } else {
    notes.push_back(std::string("Unavailable ") + name + ": " + api.format_error(r));
  }
}

Result<ThreeWayTimingSamples> finalize_three_way(std::vector<double> host_batch_ns,
                                                 std::vector<double> stream_batch_ms,
                                                 std::vector<double> e2e_batch_ns,
                                                 std::uint32_t launches_per_batch) {
  ThreeWayTimingSamples out;
  const double denom = static_cast<double>(launches_per_batch);
  out.host_submit_ns_per_batch = std::move(host_batch_ns);
  out.stream_elapsed_ms_per_batch = std::move(stream_batch_ms);
  out.end_to_end_ns_per_batch = std::move(e2e_batch_ns);

  out.host_submit_ns_per_launch.reserve(out.host_submit_ns_per_batch.size());
  out.stream_elapsed_ns_per_launch.reserve(out.stream_elapsed_ms_per_batch.size());
  out.end_to_end_ns_per_launch.reserve(out.end_to_end_ns_per_batch.size());

  for (size_t i = 0; i < out.host_submit_ns_per_batch.size(); ++i) {
    out.host_submit_ns_per_launch.push_back(out.host_submit_ns_per_batch[i] / denom);
    out.stream_elapsed_ns_per_launch.push_back((out.stream_elapsed_ms_per_batch[i] * 1.0e6) /
                                               denom);
    out.end_to_end_ns_per_launch.push_back(out.end_to_end_ns_per_batch[i] / denom);
  }

  auto s_host = compute_stats(out.host_submit_ns_per_launch);
  if (!s_host) return s_host.error();
  auto s_stream = compute_stats(out.stream_elapsed_ns_per_launch);
  if (!s_stream) return s_stream.error();
  auto s_e2e = compute_stats(out.end_to_end_ns_per_launch);
  if (!s_e2e) return s_e2e.error();

  out.host_submit_ns_per_launch_stats = s_host.value();
  out.stream_elapsed_ns_per_launch_stats = s_stream.value();
  out.end_to_end_ns_per_launch_stats = s_e2e.value();
  return out;
}

}  // namespace

Result<LoadedKernel> compile_and_load_kernel(const CudaDriverApi& api,
                                             const NvrtcCompiler& compiler,
                                             const std::string& source,
                                             const std::string& program_name,
                                             const std::string& kernel_name,
                                             const std::vector<std::string>& nvrtc_options) {
  auto compile_res = compiler.compile_to_ptx(source, program_name, nvrtc_options);
  if (!compile_res) {
    return compile_res.error();
  }
  const auto& comp = compile_res.value();

  std::array<char, 8192> info_log{};
  std::array<char, 8192> err_log{};
  std::array<CUjit_option, 4> jit_opts = {
      CU_JIT_INFO_LOG_BUFFER,
      CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES,
      CU_JIT_ERROR_LOG_BUFFER,
      CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
  };
  std::array<void*, 4> jit_vals = {
      info_log.data(),
      reinterpret_cast<void*>(info_log.size()),
      err_log.data(),
      reinterpret_cast<void*>(err_log.size()),
  };

  CUmodule raw_mod = nullptr;
  const CUresult load_res =
      api.cuModuleLoadDataEx(&raw_mod, comp.ptx.data(), static_cast<unsigned int>(jit_opts.size()),
                             jit_opts.data(), jit_vals.data());
  if (load_res != CUDA_SUCCESS) {
    std::string msg = api.format_error(load_res);
    if (err_log[0] != '\0') {
      msg += " | jit_error_log: " + std::string(err_log.data());
    }
    return make_error(ErrorCode::CudaDriverError, msg, "cuModuleLoadDataEx(" + kernel_name + ")");
  }
  CudaModuleGuard mod(&api, raw_mod);

  CUfunction fn = nullptr;
  if (auto s = api.check(api.cuModuleGetFunction(&fn, mod.get(), kernel_name.c_str()),
                         "cuModuleGetFunction(" + kernel_name + ")");
      !s) {
    return s.error();
  }

  CompiledKernelMetadata meta;
  meta.kernel_name = kernel_name;
  meta.program_name = comp.program_name;
  meta.compile_options = comp.options;
  meta.compile_log = comp.compile_log;
  meta.ptx_size_bytes = comp.ptx.size();
  meta.ptx_version_directive = comp.ptx_version;
  meta.ptx_target = comp.ptx_target;
  meta.ptx_address_size = comp.ptx_address_size;
  meta.jit_info_log = std::string(info_log.data());
  meta.jit_error_log = std::string(err_log.data());

  query_func_attr(api, fn, CU_FUNC_ATTRIBUTE_NUM_REGS, "CU_FUNC_ATTRIBUTE_NUM_REGS", meta.num_regs,
                  meta.notes);
  query_func_attr(api, fn, CU_FUNC_ATTRIBUTE_PTX_VERSION, "CU_FUNC_ATTRIBUTE_PTX_VERSION",
                  meta.ptx_version_attr, meta.notes);
  query_func_attr(api, fn, CU_FUNC_ATTRIBUTE_BINARY_VERSION, "CU_FUNC_ATTRIBUTE_BINARY_VERSION",
                  meta.binary_version_attr, meta.notes);
  query_func_attr(api, fn, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, "CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES",
                  meta.local_size_bytes, meta.notes);
  query_func_attr(api, fn, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
                  "CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES", meta.shared_size_bytes, meta.notes);
  query_func_attr(api, fn, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                  "CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK", meta.max_threads_per_block, meta.notes);

  meta.notes.push_back(
      "CU_FUNC_ATTRIBUTE_NUM_REGS reports Driver API per-thread register count; Nsight Compute "
      "may report a different allocated-register metric (recorded separately, not reconciled).");

  return LoadedKernel{std::move(mod), fn, std::move(meta)};
}

Result<ProbeBenchmarkResult> run_probe_correctness(const CudaDriverApi& api,
                                                   const NvrtcCompiler& compiler,
                                                   const std::vector<std::string>& nvrtc_options,
                                                   CUstream stream) {
  auto loaded_res = compile_and_load_kernel(api, compiler, kernels::kProbeKernelSource,
                                            "probe_affine.cu", kernels::kProbeKernelName,
                                            nvrtc_options);
  if (!loaded_res) {
    return loaded_res.error();
  }
  auto loaded = std::move(loaded_res.value());

  constexpr unsigned int kN = 1024;
  constexpr unsigned int kBlock = 256;
  constexpr unsigned int kGrid = (kN + kBlock - 1) / kBlock;
  constexpr size_t kBytes = static_cast<size_t>(kN) * sizeof(float);

  std::vector<float> h_a(kN);
  std::vector<float> h_b(kN);
  std::vector<float> h_out(kN, -9999.0f);
  for (unsigned int i = 0; i < kN; ++i) {
    h_a[i] = static_cast<float>(i);
    h_b[i] = static_cast<float>(static_cast<int>(i) * 3 - 7);
  }

  CUdeviceptr raw_a = 0, raw_b = 0, raw_out = 0;
  if (auto s = api.check(api.cuMemAlloc_v2(&raw_a, kBytes), "probe alloc a"); !s) return s.error();
  CudaBufferGuard d_a(&api, raw_a, kBytes);
  if (auto s = api.check(api.cuMemAlloc_v2(&raw_b, kBytes), "probe alloc b"); !s) return s.error();
  CudaBufferGuard d_b(&api, raw_b, kBytes);
  if (auto s = api.check(api.cuMemAlloc_v2(&raw_out, kBytes), "probe alloc out"); !s)
    return s.error();
  CudaBufferGuard d_out(&api, raw_out, kBytes);

  if (auto s = api.check(api.cuMemcpyHtoD_v2(d_a.get(), h_a.data(), kBytes), "probe HtoD a"); !s)
    return s.error();
  if (auto s = api.check(api.cuMemcpyHtoD_v2(d_b.get(), h_b.data(), kBytes), "probe HtoD b"); !s)
    return s.error();
  if (auto s = api.check(api.cuMemcpyHtoD_v2(d_out.get(), h_out.data(), kBytes), "probe HtoD out");
      !s)
    return s.error();

  CUdeviceptr pa = d_a.get();
  CUdeviceptr pb = d_b.get();
  CUdeviceptr pout = d_out.get();
  unsigned int n = kN;
  void* params[] = {&pa, &pb, &pout, &n};

  if (auto s = api.check(
          api.cuLaunchKernel(loaded.function, kGrid, 1, 1, kBlock, 1, 1, 0, stream, params, nullptr),
          "probe cuLaunchKernel");
      !s) {
    return s.error();
  }
  if (auto s = api.check(api.cuStreamSynchronize(stream), "probe cuStreamSynchronize"); !s) {
    return s.error();
  }
  if (auto s = api.check(api.cuMemcpyDtoH_v2(h_out.data(), d_out.get(), kBytes), "probe DtoH out");
      !s) {
    return s.error();
  }

  CorrectnessSummary c;
  c.elements_checked = kN;
  c.formula = "out[i] == a[i] * 2.0f + b[i] (exact bit-for-bit integer-valued floats)";
  for (unsigned int i = 0; i < kN; ++i) {
    const float expected = h_a[i] * 2.0f + h_b[i];
    if (h_out[i] != expected) {
      if (!c.first_mismatch_index.has_value()) {
        c.first_mismatch_index = i;
        c.first_mismatch_expected = expected;
        c.first_mismatch_actual = h_out[i];
      }
      ++c.mismatches;
    }
  }
  c.passed = (c.mismatches == 0);
  if (!c.passed) {
    return make_error(ErrorCode::CorrectnessError,
                      "Probe kernel failed correctness check with " +
                          std::to_string(c.mismatches) + " mismatches");
  }

  return ProbeBenchmarkResult{std::move(loaded.metadata), std::move(c), kGrid, kBlock};
}

Result<EmptyLaunchBenchmarkResult> run_empty_launch_benchmark(
    const CudaDriverApi& api, const NvrtcCompiler& compiler,
    const std::vector<std::string>& nvrtc_options, CUstream stream, const QpcClock& clock,
    const LaunchBatchConfig& cfg) {
  if (cfg.measured_batches == 0 || cfg.launches_per_batch == 0 || cfg.grid_x == 0 ||
      cfg.block_x == 0) {
    return make_error(ErrorCode::InvalidArgument,
                      "Launch benchmark requires measured_batches, launches_per_batch, grid_x, and "
                      "block_x > 0");
  }

  auto loaded_res = compile_and_load_kernel(api, compiler, kernels::kEmptyKernelSource,
                                            "empty.cu", kernels::kEmptyKernelName, nvrtc_options);
  if (!loaded_res) {
    return loaded_res.error();
  }
  auto loaded = std::move(loaded_res.value());

  CUevent raw_start = nullptr, raw_stop = nullptr;
  if (auto s = api.check(api.cuEventCreate(&raw_start, CU_EVENT_DEFAULT), "empty event start"); !s)
    return s.error();
  CudaEventGuard ev_start(&api, raw_start);
  if (auto s = api.check(api.cuEventCreate(&raw_stop, CU_EVENT_DEFAULT), "empty event stop"); !s)
    return s.error();
  CudaEventGuard ev_stop(&api, raw_stop);

  auto run_batch = [&](double& out_host_ns, double& out_gpu_ms, double& out_e2e_ns) -> Status {
    if (auto s = api.check(api.cuStreamSynchronize(stream), "empty pre-batch sync"); !s) return s;
    if (auto s = api.check(api.cuEventRecord(ev_start.get(), stream), "empty record start"); !s)
      return s;

    const std::int64_t t0 = clock.now_ticks();
    for (std::uint32_t j = 0; j < cfg.launches_per_batch; ++j) {
      const CUresult lr = api.cuLaunchKernel(loaded.function, cfg.grid_x, 1, 1, cfg.block_x, 1, 1,
                                             0, stream, nullptr, nullptr);
      if (lr != CUDA_SUCCESS) {
        return api.check(lr, "empty cuLaunchKernel");
      }
    }
    const std::int64_t t1 = clock.now_ticks();

    if (auto s = api.check(api.cuEventRecord(ev_stop.get(), stream), "empty record stop"); !s)
      return s;
    if (auto s = api.check(api.cuStreamSynchronize(stream), "empty post-batch sync"); !s) return s;
    const std::int64_t t2 = clock.now_ticks();

    float gpu_ms = 0.0f;
    if (auto s = api.check(api.cuEventElapsedTime(&gpu_ms, ev_start.get(), ev_stop.get()),
                           "empty cuEventElapsedTime");
        !s) {
      return s;
    }

    out_host_ns = clock.elapsed_ns(t0, t1);
    out_gpu_ms = static_cast<double>(gpu_ms);
    out_e2e_ns = clock.elapsed_ns(t0, t2);
    return Status::success();
  };

  for (std::uint32_t w = 0; w < cfg.warmup_batches; ++w) {
    double h = 0.0, g = 0.0, e = 0.0;
    if (auto s = run_batch(h, g, e); !s) return s.error();
  }

  std::vector<double> host_samples;
  std::vector<double> gpu_samples;
  std::vector<double> e2e_samples;
  host_samples.reserve(cfg.measured_batches);
  gpu_samples.reserve(cfg.measured_batches);
  e2e_samples.reserve(cfg.measured_batches);

  for (std::uint32_t i = 0; i < cfg.measured_batches; ++i) {
    double h = 0.0, g = 0.0, e = 0.0;
    if (auto s = run_batch(h, g, e); !s) return s.error();
    host_samples.push_back(h);
    gpu_samples.push_back(g);
    e2e_samples.push_back(e);
  }

  auto timings_res = finalize_three_way(std::move(host_samples), std::move(gpu_samples),
                                        std::move(e2e_samples), cfg.launches_per_batch);
  if (!timings_res) {
    return timings_res.error();
  }

  EmptyLaunchBenchmarkResult res;
  res.kernel = std::move(loaded.metadata);
  res.config = cfg;
  res.timings = std::move(timings_res.value());
  res.launch_sequence_ok = true;
  res.methodology =
      "Pre-batch cuStreamSynchronize; cuEventRecord(start) on idle stream; t0=QPC; B back-to-back "
      "cuLaunchKernel calls (no sync/events inside loop); t1=QPC; cuEventRecord(stop); "
      "cuStreamSynchronize; t2=QPC; cuEventElapsedTime(start,stop). host_submit=(t1-t0) measures "
      "CPU API submission only; stream_elapsed measures the GPU stream interval between "
      "start/stop events (including inter-launch GPU gaps whenever host submission is slower than "
      "kernel execution — NOT isolated empty-kernel GPU execution latency); and "
      "end_to_end=(t2-t0) includes trailing event record + stream sync. Values are amortized over "
      "launches_per_batch; single-launch empty-kernel timing is not assumed reliable.";
  return res;
}

Result<StreamingBenchmarkResult> run_streaming_benchmark(
    const CudaDriverApi& api, const NvrtcCompiler& compiler,
    const std::vector<std::string>& nvrtc_options, CUstream stream, const QpcClock& clock,
    const StreamingConfig& cfg) {
  if (cfg.measured_batches == 0 || cfg.iters_per_batch == 0 || cfg.block_size == 0) {
    return make_error(ErrorCode::InvalidArgument,
                      "Streaming benchmark requires measured_batches, iters_per_batch, and "
                      "block_size > 0");
  }
  if (cfg.bytes_per_buffer < sizeof(float) || (cfg.bytes_per_buffer % sizeof(float)) != 0) {
    return make_error(ErrorCode::InvalidArgument,
                      "bytes_per_buffer must be a positive multiple of sizeof(float) (4 bytes)");
  }

  const std::uint64_t total_required = static_cast<std::uint64_t>(cfg.bytes_per_buffer) * 2ULL;
  size_t free_bytes = 0;
  size_t total_bytes = 0;
  if (auto s = api.check(api.cuMemGetInfo_v2(&free_bytes, &total_bytes), "cuMemGetInfo_v2"); !s) {
    return s.error();
  }
  // Keep a conservative 128 MiB headroom for WDDM/desktop and CUDA context allocations.
  constexpr std::uint64_t kSafetyHeadroom = 128ULL * 1024ULL * 1024ULL;
  if (total_required + kSafetyHeadroom > static_cast<std::uint64_t>(free_bytes)) {
    return make_error(
        ErrorCode::InsufficientMemory,
        "Requested streaming buffers (" + std::to_string(total_required) +
            " B) plus safety headroom exceed free VRAM (" + std::to_string(free_bytes) + " B)");
  }

  auto loaded_res = compile_and_load_kernel(api, compiler, kernels::kStreamingKernelSource,
                                            "streaming_copy_add.cu",
                                            kernels::kStreamingKernelName, nvrtc_options);
  if (!loaded_res) {
    return loaded_res.error();
  }
  auto loaded = std::move(loaded_res.value());

  const std::size_t n = cfg.bytes_per_buffer / sizeof(float);
  if (n > static_cast<std::size_t>(UINT32_MAX)) {
    return make_error(ErrorCode::InvalidArgument, "Element count exceeds uint32_t kernel index");
  }
  const unsigned int n_u32 = static_cast<unsigned int>(n);
  const unsigned int grid_x =
      static_cast<unsigned int>((n + static_cast<std::size_t>(cfg.block_size) - 1) /
                                static_cast<std::size_t>(cfg.block_size));
  constexpr float kBias = 1.0f;

  // Deterministic integer-valued input in [0, 1023] -> exact IEEE-754 float addition.
  std::vector<float> h_src(n);
  std::vector<float> h_dst_init(n, -1.0f);
  std::vector<float> h_out(n, -1.0f);
  for (std::size_t i = 0; i < n; ++i) {
    h_src[i] = static_cast<float>(i & 1023ULL);
  }

  CUdeviceptr raw_src = 0, raw_dst = 0;
  if (auto s = api.check(api.cuMemAlloc_v2(&raw_src, cfg.bytes_per_buffer), "streaming alloc src");
      !s) {
    return s.error();
  }
  CudaBufferGuard d_src(&api, raw_src, cfg.bytes_per_buffer);

  if (auto s = api.check(api.cuMemAlloc_v2(&raw_dst, cfg.bytes_per_buffer), "streaming alloc dst");
      !s) {
    return s.error();
  }
  CudaBufferGuard d_dst(&api, raw_dst, cfg.bytes_per_buffer);

  // Allocation, host init, and HtoD transfers are strictly outside the timed region.
  if (auto s = api.check(api.cuMemcpyHtoD_v2(d_src.get(), h_src.data(), cfg.bytes_per_buffer),
                         "streaming HtoD src");
      !s) {
    return s.error();
  }
  if (auto s = api.check(api.cuMemcpyHtoD_v2(d_dst.get(), h_dst_init.data(), cfg.bytes_per_buffer),
                         "streaming HtoD dst sentinel");
      !s) {
    return s.error();
  }

  CUevent raw_start = nullptr, raw_stop = nullptr;
  if (auto s = api.check(api.cuEventCreate(&raw_start, CU_EVENT_DEFAULT), "streaming event start");
      !s) {
    return s.error();
  }
  CudaEventGuard ev_start(&api, raw_start);
  if (auto s = api.check(api.cuEventCreate(&raw_stop, CU_EVENT_DEFAULT), "streaming event stop");
      !s) {
    return s.error();
  }
  CudaEventGuard ev_stop(&api, raw_stop);

  CUdeviceptr psrc = d_src.get();
  CUdeviceptr pdst = d_dst.get();
  float bias = kBias;
  unsigned int count = n_u32;
  void* params[] = {&psrc, &pdst, &bias, &count};

  auto run_batch = [&](double& out_host_ns, double& out_gpu_ms, double& out_e2e_ns) -> Status {
    if (auto s = api.check(api.cuStreamSynchronize(stream), "streaming pre-batch sync"); !s)
      return s;
    if (auto s = api.check(api.cuEventRecord(ev_start.get(), stream), "streaming record start"); !s)
      return s;

    const std::int64_t t0 = clock.now_ticks();
    for (std::uint32_t j = 0; j < cfg.iters_per_batch; ++j) {
      const CUresult lr = api.cuLaunchKernel(loaded.function, grid_x, 1, 1, cfg.block_size, 1, 1,
                                             0, stream, params, nullptr);
      if (lr != CUDA_SUCCESS) {
        return api.check(lr, "streaming cuLaunchKernel");
      }
    }
    const std::int64_t t1 = clock.now_ticks();

    if (auto s = api.check(api.cuEventRecord(ev_stop.get(), stream), "streaming record stop"); !s)
      return s;
    if (auto s = api.check(api.cuStreamSynchronize(stream), "streaming post-batch sync"); !s)
      return s;
    const std::int64_t t2 = clock.now_ticks();

    float gpu_ms = 0.0f;
    if (auto s = api.check(api.cuEventElapsedTime(&gpu_ms, ev_start.get(), ev_stop.get()),
                           "streaming cuEventElapsedTime");
        !s) {
      return s;
    }

    out_host_ns = clock.elapsed_ns(t0, t1);
    out_gpu_ms = static_cast<double>(gpu_ms);
    out_e2e_ns = clock.elapsed_ns(t0, t2);
    return Status::success();
  };

  for (std::uint32_t w = 0; w < cfg.warmup_batches; ++w) {
    double h = 0.0, g = 0.0, e = 0.0;
    if (auto s = run_batch(h, g, e); !s) return s.error();
  }

  std::vector<double> host_samples;
  std::vector<double> gpu_samples;
  std::vector<double> e2e_samples;
  host_samples.reserve(cfg.measured_batches);
  gpu_samples.reserve(cfg.measured_batches);
  e2e_samples.reserve(cfg.measured_batches);

  for (std::uint32_t i = 0; i < cfg.measured_batches; ++i) {
    double h = 0.0, g = 0.0, e = 0.0;
    if (auto s = run_batch(h, g, e); !s) return s.error();
    host_samples.push_back(h);
    gpu_samples.push_back(g);
    e2e_samples.push_back(e);
  }

  // Correctness readback and full verification strictly outside the timed region.
  if (auto s = api.check(api.cuMemcpyDtoH_v2(h_out.data(), d_dst.get(), cfg.bytes_per_buffer),
                         "streaming DtoH out");
      !s) {
    return s.error();
  }

  CorrectnessSummary corr;
  corr.elements_checked = n;
  corr.formula = "dst[i] == src[i] + 1.0f where src[i] = float(i & 1023) (exact bit-for-bit)";
  for (std::size_t i = 0; i < n; ++i) {
    const float expected = h_src[i] + kBias;
    if (h_out[i] != expected) {
      if (!corr.first_mismatch_index.has_value()) {
        corr.first_mismatch_index = i;
        corr.first_mismatch_expected = expected;
        corr.first_mismatch_actual = h_out[i];
      }
      ++corr.mismatches;
    }
  }
  corr.passed = (corr.mismatches == 0);
  if (!corr.passed) {
    return make_error(ErrorCode::CorrectnessError,
                      "Streaming kernel failed correctness verification with " +
                          std::to_string(corr.mismatches) + " mismatches");
  }

  auto timings_res = finalize_three_way(std::move(host_samples), std::move(gpu_samples),
                                        std::move(e2e_samples), cfg.iters_per_batch);
  if (!timings_res) {
    return timings_res.error();
  }

  const std::uint64_t bytes_read = static_cast<std::uint64_t>(cfg.bytes_per_buffer);
  const std::uint64_t bytes_written = static_cast<std::uint64_t>(cfg.bytes_per_buffer);
  const std::uint64_t alg_total = bytes_read + bytes_written;

  std::vector<double> bw_gb_samples;
  std::vector<double> bw_gib_samples;
  bw_gb_samples.reserve(cfg.measured_batches);
  bw_gib_samples.reserve(cfg.measured_batches);

  for (double batch_ms : timings_res.value().stream_elapsed_ms_per_batch) {
    if (batch_ms <= 0.0) {
      return make_error(ErrorCode::CudaDriverError,
                        "Non-positive CUDA stream elapsed duration encountered during streaming "
                        "benchmark");
    }
    const double seconds = batch_ms * 1.0e-3;
    const double total_batch_bytes =
        static_cast<double>(alg_total) * static_cast<double>(cfg.iters_per_batch);
    bw_gb_samples.push_back((total_batch_bytes / seconds) / 1.0e9);
    bw_gib_samples.push_back((total_batch_bytes / seconds) / static_cast<double>(1ULL << 30));
  }

  auto bw_gb_stats = compute_stats(bw_gb_samples);
  if (!bw_gb_stats) return bw_gb_stats.error();
  auto bw_gib_stats = compute_stats(bw_gib_samples);
  if (!bw_gib_stats) return bw_gib_stats.error();

  StreamingBenchmarkResult res;
  res.kernel = std::move(loaded.metadata);
  res.config = cfg;
  res.element_count = n;
  res.grid_x = grid_x;
  res.total_device_buffer_bytes = total_required;
  res.algorithmic_bytes_read_per_launch = bytes_read;
  res.algorithmic_bytes_written_per_launch = bytes_written;
  res.algorithmic_total_bytes_per_launch = alg_total;
  res.vram_free_before_alloc_bytes = free_bytes;
  res.vram_total_bytes = total_bytes;
  res.bias = kBias;
  res.timings = std::move(timings_res.value());
  res.effective_bandwidth_gb_per_s_samples = std::move(bw_gb_samples);
  res.effective_bandwidth_gib_per_s_samples = std::move(bw_gib_samples);
  res.effective_bandwidth_gb_per_s_stats = bw_gb_stats.value();
  res.effective_bandwidth_gib_per_s_stats = bw_gib_stats.value();
  res.correctness = std::move(corr);
  res.methodology =
      "Kernel-only timed loop using identical 3-way bracket as launch benchmark (cuEventRecord "
      "start/stop around iters_per_batch launches, QPC host submit and end-to-end). Allocation, "
      "deterministic init, HtoD copy (including dst sentinel -1.0f), compilation, DtoH readback, "
      "and full host verification are outside the timed region. Effective bandwidth uses "
      "stream_elapsed (CUDA event interval) and algorithmic bytes (src read + dst write = "
      "8 B/element/launch).";
  res.caveat =
      "Algorithmic effective bandwidth is NOT physical DRAM bandwidth. Cache effects, write-allocate "
      "/ read-for-ownership transactions, and ECC/alignment can make physical DRAM traffic differ "
      "from algorithmic bytes; verifying physical traffic requires hardware counters (Phase 2).";
  return res;
}

}  // namespace cudametry
