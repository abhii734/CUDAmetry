#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "cudametry/dll_loader.hpp"

#if CUDAMETRY_HAS_NVML
#include <nvml.h>
#endif

namespace cudametry {

struct LiveTelemetry {
  bool available = false;
  std::optional<std::string> driver_version;
  std::optional<int> cuda_driver_version;
  std::optional<unsigned int> temperature_c;
  std::optional<unsigned int> sm_clock_mhz;
  std::optional<unsigned int> memory_clock_mhz;
  std::optional<unsigned int> max_sm_clock_mhz;
  std::optional<unsigned int> max_memory_clock_mhz;
  std::optional<double> power_draw_watts;
  std::optional<double> power_limit_watts;
  std::optional<unsigned int> gpu_utilization_pct;
  std::optional<unsigned int> memory_utilization_pct;
  std::optional<int> pstate;
  std::optional<unsigned int> pcie_link_gen;
  std::optional<unsigned int> pcie_link_width;
  std::optional<std::uint64_t> clocks_event_reasons;
  std::optional<std::uint64_t> mem_total_bytes;
  std::optional<std::uint64_t> mem_used_bytes;
  std::optional<std::uint64_t> mem_free_bytes;
  std::vector<std::string> notes;
};

// Optional RAII NVML telemetry collector. Missing sensors or nvml.dll never invalidate a benchmark.
class NvmlTelemetry {
 public:
  NvmlTelemetry();
  ~NvmlTelemetry();

  NvmlTelemetry(const NvmlTelemetry&) = delete;
  NvmlTelemetry& operator=(const NvmlTelemetry&) = delete;

  [[nodiscard]] bool available() const noexcept { return initialized_; }
  [[nodiscard]] const std::string& init_error() const noexcept { return init_error_; }
  [[nodiscard]] LiveTelemetry sample_by_uuid_or_index(const std::string& uuid,
                                                      unsigned int fallback_index) const;

 private:
  DynamicLibrary lib_;
  bool initialized_ = false;
  std::string init_error_;

#if CUDAMETRY_HAS_NVML
  nvmlReturn_t (*nvmlInit_v2_)() = nullptr;
  nvmlReturn_t (*nvmlShutdown_)() = nullptr;
  nvmlReturn_t (*nvmlSystemGetDriverVersion_)(char*, unsigned int) = nullptr;
  nvmlReturn_t (*nvmlSystemGetCudaDriverVersion_v2_)(int*) = nullptr;
  nvmlReturn_t (*nvmlDeviceGetHandleByUUID_)(const char*, nvmlDevice_t*) = nullptr;
  nvmlReturn_t (*nvmlDeviceGetHandleByIndex_v2_)(unsigned int, nvmlDevice_t*) = nullptr;
  nvmlReturn_t (*nvmlDeviceGetTemperature_)(nvmlDevice_t, nvmlTemperatureSensors_t,
                                            unsigned int*) = nullptr;
  nvmlReturn_t (*nvmlDeviceGetClockInfo_)(nvmlDevice_t, nvmlClockType_t, unsigned int*) = nullptr;
  nvmlReturn_t (*nvmlDeviceGetMaxClockInfo_)(nvmlDevice_t, nvmlClockType_t,
                                             unsigned int*) = nullptr;
  nvmlReturn_t (*nvmlDeviceGetPowerUsage_)(nvmlDevice_t, unsigned int*) = nullptr;
  nvmlReturn_t (*nvmlDeviceGetPowerManagementLimit_)(nvmlDevice_t, unsigned int*) = nullptr;
  nvmlReturn_t (*nvmlDeviceGetUtilizationRates_)(nvmlDevice_t, nvmlUtilization_t*) = nullptr;
  nvmlReturn_t (*nvmlDeviceGetPerformanceState_)(nvmlDevice_t, nvmlPstates_t*) = nullptr;
  nvmlReturn_t (*nvmlDeviceGetCurrPcieLinkGeneration_)(nvmlDevice_t, unsigned int*) = nullptr;
  nvmlReturn_t (*nvmlDeviceGetCurrPcieLinkWidth_)(nvmlDevice_t, unsigned int*) = nullptr;
  nvmlReturn_t (*nvmlDeviceGetCurrentClocksEventReasons_)(nvmlDevice_t,
                                                          unsigned long long*) = nullptr;
  nvmlReturn_t (*nvmlDeviceGetMemoryInfo_)(nvmlDevice_t, nvmlMemory_t*) = nullptr;
#endif
};

}  // namespace cudametry
