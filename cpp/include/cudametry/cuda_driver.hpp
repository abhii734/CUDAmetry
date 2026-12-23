#pragma once

#include <cuda.h>

#include <cstddef>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

#include "cudametry/dll_loader.hpp"
#include "cudametry/error.hpp"

namespace cudametry {

// Typed wrapper around dynamically loaded nvcuda.dll.
// Uses official CUDA Driver API types and named enum constants from <cuda.h>.
class CudaDriverApi {
 public:
  static Result<CudaDriverApi> load(
      const std::optional<std::filesystem::path>& explicit_driver_path = std::nullopt);

  [[nodiscard]] const std::filesystem::path& library_path() const noexcept { return lib_.path(); }
  [[nodiscard]] std::string format_error(CUresult res) const;
  [[nodiscard]] Status check(CUresult res, std::string_view context) const;

  // Function pointers resolved directly from nvcuda.dll.
  CUresult (*cuInit)(unsigned int) = nullptr;
  CUresult (*cuDriverGetVersion)(int*) = nullptr;
  CUresult (*cuGetErrorName)(CUresult, const char**) = nullptr;
  CUresult (*cuGetErrorString)(CUresult, const char**) = nullptr;

  CUresult (*cuDeviceGetCount)(int*) = nullptr;
  CUresult (*cuDeviceGet)(CUdevice*, int) = nullptr;
  CUresult (*cuDeviceGetName)(char*, int, CUdevice) = nullptr;
  CUresult (*cuDeviceGetUuid)(CUuuid*, CUdevice) = nullptr;  // prefers cuDeviceGetUuid_v2 if present
  CUresult (*cuDeviceTotalMem_v2)(size_t*, CUdevice) = nullptr;
  CUresult (*cuDeviceGetAttribute)(int*, CUdevice_attribute, CUdevice) = nullptr;

  CUresult (*cuCtxCreate_v2)(CUcontext*, unsigned int, CUdevice) = nullptr;
  CUresult (*cuCtxDestroy_v2)(CUcontext) = nullptr;
  CUresult (*cuCtxSynchronize)() = nullptr;

  CUresult (*cuMemGetInfo_v2)(size_t*, size_t*) = nullptr;
  CUresult (*cuMemAlloc_v2)(CUdeviceptr*, size_t) = nullptr;
  CUresult (*cuMemFree_v2)(CUdeviceptr) = nullptr;
  CUresult (*cuMemcpyHtoD_v2)(CUdeviceptr, const void*, size_t) = nullptr;
  CUresult (*cuMemcpyDtoH_v2)(void*, CUdeviceptr, size_t) = nullptr;

  CUresult (*cuModuleLoadDataEx)(CUmodule*, const void*, unsigned int, CUjit_option*, void**) =
      nullptr;
  CUresult (*cuModuleUnload)(CUmodule) = nullptr;
  CUresult (*cuModuleGetFunction)(CUfunction*, CUmodule, const char*) = nullptr;
  CUresult (*cuFuncGetAttribute)(int*, CUfunction_attribute, CUfunction) = nullptr;

  CUresult (*cuStreamCreate)(CUstream*, unsigned int) = nullptr;
  CUresult (*cuStreamSynchronize)(CUstream) = nullptr;
  CUresult (*cuStreamDestroy_v2)(CUstream) = nullptr;

  CUresult (*cuEventCreate)(CUevent*, unsigned int) = nullptr;
  CUresult (*cuEventRecord)(CUevent, CUstream) = nullptr;
  CUresult (*cuEventSynchronize)(CUevent) = nullptr;
  CUresult (*cuEventElapsedTime)(float*, CUevent, CUevent) = nullptr;
  CUresult (*cuEventDestroy_v2)(CUevent) = nullptr;

  CUresult (*cuLaunchKernel)(CUfunction, unsigned int, unsigned int, unsigned int, unsigned int,
                             unsigned int, unsigned int, unsigned int, CUstream, void**,
                             void**) = nullptr;
  CUresult (*cuLaunchCooperativeKernel)(CUfunction, unsigned int, unsigned int, unsigned int,
                                        unsigned int, unsigned int, unsigned int, unsigned int,
                                        CUstream, void**) = nullptr;
  CUresult (*cuOccupancyMaxActiveBlocksPerMultiprocessor)(int*, CUfunction, int,
                                                          size_t) = nullptr;
  CUresult (*cuCtxGetLimit)(size_t*, CUlimit) = nullptr;
  CUresult (*cuStreamGetAttribute)(CUstream, CUstreamAttrID, CUstreamAttrValue*) = nullptr;

 private:
  explicit CudaDriverApi(DynamicLibrary lib) : lib_(std::move(lib)) {}
  DynamicLibrary lib_;
};

// RAII CUDA resource guards.
class CudaContextGuard {
 public:
  CudaContextGuard() = default;
  CudaContextGuard(const CudaDriverApi* api, CUcontext ctx) noexcept : api_(api), ctx_(ctx) {}
  ~CudaContextGuard();

  CudaContextGuard(const CudaContextGuard&) = delete;
  CudaContextGuard& operator=(const CudaContextGuard&) = delete;
  CudaContextGuard(CudaContextGuard&& other) noexcept;
  CudaContextGuard& operator=(CudaContextGuard&& other) noexcept;

  [[nodiscard]] CUcontext get() const noexcept { return ctx_; }
  void reset() noexcept;

 private:
  const CudaDriverApi* api_ = nullptr;
  CUcontext ctx_ = nullptr;
};

class CudaModuleGuard {
 public:
  CudaModuleGuard() = default;
  CudaModuleGuard(const CudaDriverApi* api, CUmodule mod) noexcept : api_(api), mod_(mod) {}
  ~CudaModuleGuard();

  CudaModuleGuard(const CudaModuleGuard&) = delete;
  CudaModuleGuard& operator=(const CudaModuleGuard&) = delete;
  CudaModuleGuard(CudaModuleGuard&& other) noexcept;
  CudaModuleGuard& operator=(CudaModuleGuard&& other) noexcept;

  [[nodiscard]] CUmodule get() const noexcept { return mod_; }
  void reset() noexcept;

 private:
  const CudaDriverApi* api_ = nullptr;
  CUmodule mod_ = nullptr;
};

class CudaBufferGuard {
 public:
  CudaBufferGuard() = default;
  CudaBufferGuard(const CudaDriverApi* api, CUdeviceptr ptr, size_t bytes) noexcept
      : api_(api), ptr_(ptr), bytes_(bytes) {}
  ~CudaBufferGuard();

  CudaBufferGuard(const CudaBufferGuard&) = delete;
  CudaBufferGuard& operator=(const CudaBufferGuard&) = delete;
  CudaBufferGuard(CudaBufferGuard&& other) noexcept;
  CudaBufferGuard& operator=(CudaBufferGuard&& other) noexcept;

  [[nodiscard]] CUdeviceptr get() const noexcept { return ptr_; }
  [[nodiscard]] CUdeviceptr* addr() noexcept { return &ptr_; }
  [[nodiscard]] size_t bytes() const noexcept { return bytes_; }
  void reset() noexcept;

 private:
  const CudaDriverApi* api_ = nullptr;
  CUdeviceptr ptr_ = 0;
  size_t bytes_ = 0;
};

class CudaStreamGuard {
 public:
  CudaStreamGuard() = default;
  CudaStreamGuard(const CudaDriverApi* api, CUstream stream) noexcept
      : api_(api), stream_(stream) {}
  ~CudaStreamGuard();

  CudaStreamGuard(const CudaStreamGuard&) = delete;
  CudaStreamGuard& operator=(const CudaStreamGuard&) = delete;
  CudaStreamGuard(CudaStreamGuard&& other) noexcept;
  CudaStreamGuard& operator=(CudaStreamGuard&& other) noexcept;

  [[nodiscard]] CUstream get() const noexcept { return stream_; }
  void reset() noexcept;

 private:
  const CudaDriverApi* api_ = nullptr;
  CUstream stream_ = nullptr;
};

class CudaEventGuard {
 public:
  CudaEventGuard() = default;
  CudaEventGuard(const CudaDriverApi* api, CUevent event) noexcept : api_(api), event_(event) {}
  ~CudaEventGuard();

  CudaEventGuard(const CudaEventGuard&) = delete;
  CudaEventGuard& operator=(const CudaEventGuard&) = delete;
  CudaEventGuard(CudaEventGuard&& other) noexcept;
  CudaEventGuard& operator=(CudaEventGuard&& other) noexcept;

  [[nodiscard]] CUevent get() const noexcept { return event_; }
  void reset() noexcept;

 private:
  const CudaDriverApi* api_ = nullptr;
  CUevent event_ = nullptr;
};

}  // namespace cudametry
