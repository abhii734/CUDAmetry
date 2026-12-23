#include "cudametry/cuda_driver.hpp"

#include <utility>

namespace cudametry {

Result<CudaDriverApi> CudaDriverApi::load(
    const std::optional<std::filesystem::path>& explicit_driver_path) {
  auto lib_res = (explicit_driver_path.has_value() && !explicit_driver_path->empty())
                     ? DynamicLibrary::load_explicit(*explicit_driver_path)
                     : DynamicLibrary::load_system(L"nvcuda.dll");
  if (!lib_res) {
    return lib_res.error();
  }

  CudaDriverApi api(std::move(lib_res.value()));

#define CUDAMETRY_LOAD_REQ(field, sym)                                    \
  do {                                                                    \
    auto r = api.lib_.get_symbol<decltype(api.field)>(sym);               \
    if (!r) return r.error();                                             \
    api.field = r.value();                                                \
  } while (0)

  CUDAMETRY_LOAD_REQ(cuInit, "cuInit");
  CUDAMETRY_LOAD_REQ(cuDriverGetVersion, "cuDriverGetVersion");
  CUDAMETRY_LOAD_REQ(cuGetErrorName, "cuGetErrorName");
  CUDAMETRY_LOAD_REQ(cuGetErrorString, "cuGetErrorString");

  CUDAMETRY_LOAD_REQ(cuDeviceGetCount, "cuDeviceGetCount");
  CUDAMETRY_LOAD_REQ(cuDeviceGet, "cuDeviceGet");
  CUDAMETRY_LOAD_REQ(cuDeviceGetName, "cuDeviceGetName");
  CUDAMETRY_LOAD_REQ(cuDeviceTotalMem_v2, "cuDeviceTotalMem_v2");
  CUDAMETRY_LOAD_REQ(cuDeviceGetAttribute, "cuDeviceGetAttribute");

  // Prefer cuDeviceGetUuid_v2 (CUDA 11.4+), fall back to cuDeviceGetUuid if absent.
  api.cuDeviceGetUuid =
      api.lib_.get_optional_symbol<decltype(api.cuDeviceGetUuid)>("cuDeviceGetUuid_v2");
  if (!api.cuDeviceGetUuid) {
    CUDAMETRY_LOAD_REQ(cuDeviceGetUuid, "cuDeviceGetUuid");
  }

  CUDAMETRY_LOAD_REQ(cuCtxCreate_v2, "cuCtxCreate_v2");
  CUDAMETRY_LOAD_REQ(cuCtxDestroy_v2, "cuCtxDestroy_v2");
  CUDAMETRY_LOAD_REQ(cuCtxSynchronize, "cuCtxSynchronize");

  CUDAMETRY_LOAD_REQ(cuMemGetInfo_v2, "cuMemGetInfo_v2");
  CUDAMETRY_LOAD_REQ(cuMemAlloc_v2, "cuMemAlloc_v2");
  CUDAMETRY_LOAD_REQ(cuMemFree_v2, "cuMemFree_v2");
  CUDAMETRY_LOAD_REQ(cuMemcpyHtoD_v2, "cuMemcpyHtoD_v2");
  CUDAMETRY_LOAD_REQ(cuMemcpyDtoH_v2, "cuMemcpyDtoH_v2");

  CUDAMETRY_LOAD_REQ(cuModuleLoadDataEx, "cuModuleLoadDataEx");
  CUDAMETRY_LOAD_REQ(cuModuleUnload, "cuModuleUnload");
  CUDAMETRY_LOAD_REQ(cuModuleGetFunction, "cuModuleGetFunction");
  CUDAMETRY_LOAD_REQ(cuFuncGetAttribute, "cuFuncGetAttribute");

  CUDAMETRY_LOAD_REQ(cuStreamCreate, "cuStreamCreate");
  CUDAMETRY_LOAD_REQ(cuStreamSynchronize, "cuStreamSynchronize");
  CUDAMETRY_LOAD_REQ(cuStreamDestroy_v2, "cuStreamDestroy_v2");

  CUDAMETRY_LOAD_REQ(cuEventCreate, "cuEventCreate");
  CUDAMETRY_LOAD_REQ(cuEventRecord, "cuEventRecord");
  CUDAMETRY_LOAD_REQ(cuEventSynchronize, "cuEventSynchronize");
  CUDAMETRY_LOAD_REQ(cuEventElapsedTime, "cuEventElapsedTime");
  CUDAMETRY_LOAD_REQ(cuEventDestroy_v2, "cuEventDestroy_v2");

  CUDAMETRY_LOAD_REQ(cuLaunchKernel, "cuLaunchKernel");
  api.cuLaunchCooperativeKernel =
      api.lib_.get_optional_symbol<decltype(api.cuLaunchCooperativeKernel)>(
          "cuLaunchCooperativeKernel");
  api.cuOccupancyMaxActiveBlocksPerMultiprocessor =
      api.lib_.get_optional_symbol<decltype(api.cuOccupancyMaxActiveBlocksPerMultiprocessor)>(
          "cuOccupancyMaxActiveBlocksPerMultiprocessor");
  api.cuCtxGetLimit =
      api.lib_.get_optional_symbol<decltype(api.cuCtxGetLimit)>("cuCtxGetLimit");
  api.cuStreamGetAttribute =
      api.lib_.get_optional_symbol<decltype(api.cuStreamGetAttribute)>("cuStreamGetAttribute");

#undef CUDAMETRY_LOAD_REQ
  return api;
}

std::string CudaDriverApi::format_error(CUresult res) const {
  const char* name = nullptr;
  const char* desc = nullptr;
  if (cuGetErrorName) {
    cuGetErrorName(res, &name);
  }
  if (cuGetErrorString) {
    cuGetErrorString(res, &desc);
  }
  std::string out = "CUresult(" + std::to_string(static_cast<int>(res)) + ")";
  if (name) {
    out += " ";
    out += name;
  }
  if (desc) {
    out += ": ";
    out += desc;
  }
  return out;
}

Status CudaDriverApi::check(CUresult res, std::string_view context) const {
  if (res == CUDA_SUCCESS) {
    return Status::success();
  }
  return make_error(ErrorCode::CudaDriverError, format_error(res), context);
}

CudaContextGuard::~CudaContextGuard() { reset(); }
CudaContextGuard::CudaContextGuard(CudaContextGuard&& other) noexcept
    : api_(std::exchange(other.api_, nullptr)), ctx_(std::exchange(other.ctx_, nullptr)) {}
CudaContextGuard& CudaContextGuard::operator=(CudaContextGuard&& other) noexcept {
  if (this != &other) {
    reset();
    api_ = std::exchange(other.api_, nullptr);
    ctx_ = std::exchange(other.ctx_, nullptr);
  }
  return *this;
}
void CudaContextGuard::reset() noexcept {
  if (api_ && ctx_ && api_->cuCtxDestroy_v2) {
    (void)api_->cuCtxDestroy_v2(ctx_);
  }
  ctx_ = nullptr;
  api_ = nullptr;
}

CudaModuleGuard::~CudaModuleGuard() { reset(); }
CudaModuleGuard::CudaModuleGuard(CudaModuleGuard&& other) noexcept
    : api_(std::exchange(other.api_, nullptr)), mod_(std::exchange(other.mod_, nullptr)) {}
CudaModuleGuard& CudaModuleGuard::operator=(CudaModuleGuard&& other) noexcept {
  if (this != &other) {
    reset();
    api_ = std::exchange(other.api_, nullptr);
    mod_ = std::exchange(other.mod_, nullptr);
  }
  return *this;
}
void CudaModuleGuard::reset() noexcept {
  if (api_ && mod_ && api_->cuModuleUnload) {
    (void)api_->cuModuleUnload(mod_);
  }
  mod_ = nullptr;
  api_ = nullptr;
}

CudaBufferGuard::~CudaBufferGuard() { reset(); }
CudaBufferGuard::CudaBufferGuard(CudaBufferGuard&& other) noexcept
    : api_(std::exchange(other.api_, nullptr)),
      ptr_(std::exchange(other.ptr_, 0)),
      bytes_(std::exchange(other.bytes_, 0)) {}
CudaBufferGuard& CudaBufferGuard::operator=(CudaBufferGuard&& other) noexcept {
  if (this != &other) {
    reset();
    api_ = std::exchange(other.api_, nullptr);
    ptr_ = std::exchange(other.ptr_, 0);
    bytes_ = std::exchange(other.bytes_, 0);
  }
  return *this;
}
void CudaBufferGuard::reset() noexcept {
  if (api_ && ptr_ != 0 && api_->cuMemFree_v2) {
    (void)api_->cuMemFree_v2(ptr_);
  }
  ptr_ = 0;
  bytes_ = 0;
  api_ = nullptr;
}

CudaStreamGuard::~CudaStreamGuard() { reset(); }
CudaStreamGuard::CudaStreamGuard(CudaStreamGuard&& other) noexcept
    : api_(std::exchange(other.api_, nullptr)), stream_(std::exchange(other.stream_, nullptr)) {}
CudaStreamGuard& CudaStreamGuard::operator=(CudaStreamGuard&& other) noexcept {
  if (this != &other) {
    reset();
    api_ = std::exchange(other.api_, nullptr);
    stream_ = std::exchange(other.stream_, nullptr);
  }
  return *this;
}
void CudaStreamGuard::reset() noexcept {
  if (api_ && stream_ && api_->cuStreamDestroy_v2) {
    (void)api_->cuStreamDestroy_v2(stream_);
  }
  stream_ = nullptr;
  api_ = nullptr;
}

CudaEventGuard::~CudaEventGuard() { reset(); }
CudaEventGuard::CudaEventGuard(CudaEventGuard&& other) noexcept
    : api_(std::exchange(other.api_, nullptr)), event_(std::exchange(other.event_, nullptr)) {}
CudaEventGuard& CudaEventGuard::operator=(CudaEventGuard&& other) noexcept {
  if (this != &other) {
    reset();
    api_ = std::exchange(other.api_, nullptr);
    event_ = std::exchange(other.event_, nullptr);
  }
  return *this;
}
void CudaEventGuard::reset() noexcept {
  if (api_ && event_ && api_->cuEventDestroy_v2) {
    (void)api_->cuEventDestroy_v2(event_);
  }
  event_ = nullptr;
  api_ = nullptr;
}

}  // namespace cudametry
