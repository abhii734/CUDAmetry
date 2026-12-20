#include "cudametry/nvml_telemetry.hpp"

#include <array>

namespace cudametry {

NvmlTelemetry::NvmlTelemetry() {
#if !CUDAMETRY_HAS_NVML
  init_error_ = "NVML header unavailable at build time; live telemetry disabled.";
  return;
#else
  auto lib_res = DynamicLibrary::load_system(L"nvml.dll");
  if (!lib_res) {
    init_error_ = "nvml.dll unavailable: " + lib_res.error().format();
    return;
  }
  lib_ = std::move(lib_res.value());
  nvmlInit_v2_ = lib_.get_optional_symbol<decltype(nvmlInit_v2_)>("nvmlInit_v2");
  nvmlShutdown_ = lib_.get_optional_symbol<decltype(nvmlShutdown_)>("nvmlShutdown");
  if (!nvmlInit_v2_ || !nvmlShutdown_) {
    init_error_ = "nvml.dll missing nvmlInit_v2/nvmlShutdown exports.";
    return;
  }
  const nvmlReturn_t r = nvmlInit_v2_();
  if (r != NVML_SUCCESS) {
    init_error_ = "nvmlInit_v2 failed with code " + std::to_string(static_cast<int>(r));
    return;
  }
  initialized_ = true;

  nvmlSystemGetDriverVersion_ =
      lib_.get_optional_symbol<decltype(nvmlSystemGetDriverVersion_)>("nvmlSystemGetDriverVersion");
  nvmlSystemGetCudaDriverVersion_v2_ =
      lib_.get_optional_symbol<decltype(nvmlSystemGetCudaDriverVersion_v2_)>(
          "nvmlSystemGetCudaDriverVersion_v2");
  nvmlDeviceGetHandleByUUID_ =
      lib_.get_optional_symbol<decltype(nvmlDeviceGetHandleByUUID_)>("nvmlDeviceGetHandleByUUID");
  nvmlDeviceGetHandleByIndex_v2_ =
      lib_.get_optional_symbol<decltype(nvmlDeviceGetHandleByIndex_v2_)>(
          "nvmlDeviceGetHandleByIndex_v2");
  nvmlDeviceGetTemperature_ =
      lib_.get_optional_symbol<decltype(nvmlDeviceGetTemperature_)>("nvmlDeviceGetTemperature");
  nvmlDeviceGetClockInfo_ =
      lib_.get_optional_symbol<decltype(nvmlDeviceGetClockInfo_)>("nvmlDeviceGetClockInfo");
  nvmlDeviceGetMaxClockInfo_ =
      lib_.get_optional_symbol<decltype(nvmlDeviceGetMaxClockInfo_)>("nvmlDeviceGetMaxClockInfo");
  nvmlDeviceGetPowerUsage_ =
      lib_.get_optional_symbol<decltype(nvmlDeviceGetPowerUsage_)>("nvmlDeviceGetPowerUsage");
  nvmlDeviceGetPowerManagementLimit_ =
      lib_.get_optional_symbol<decltype(nvmlDeviceGetPowerManagementLimit_)>(
          "nvmlDeviceGetPowerManagementLimit");
  nvmlDeviceGetUtilizationRates_ =
      lib_.get_optional_symbol<decltype(nvmlDeviceGetUtilizationRates_)>(
          "nvmlDeviceGetUtilizationRates");
  nvmlDeviceGetPerformanceState_ =
      lib_.get_optional_symbol<decltype(nvmlDeviceGetPerformanceState_)>(
          "nvmlDeviceGetPerformanceState");
  nvmlDeviceGetCurrPcieLinkGeneration_ =
      lib_.get_optional_symbol<decltype(nvmlDeviceGetCurrPcieLinkGeneration_)>(
          "nvmlDeviceGetCurrPcieLinkGeneration");
  nvmlDeviceGetCurrPcieLinkWidth_ =
      lib_.get_optional_symbol<decltype(nvmlDeviceGetCurrPcieLinkWidth_)>(
          "nvmlDeviceGetCurrPcieLinkWidth");
  nvmlDeviceGetCurrentClocksEventReasons_ =
      lib_.get_optional_symbol<decltype(nvmlDeviceGetCurrentClocksEventReasons_)>(
          "nvmlDeviceGetCurrentClocksEventReasons");
  nvmlDeviceGetMemoryInfo_ =
      lib_.get_optional_symbol<decltype(nvmlDeviceGetMemoryInfo_)>("nvmlDeviceGetMemoryInfo");
#endif
}

NvmlTelemetry::~NvmlTelemetry() {
#if CUDAMETRY_HAS_NVML
  if (initialized_ && nvmlShutdown_) {
    (void)nvmlShutdown_();
    initialized_ = false;
  }
#endif
}

LiveTelemetry NvmlTelemetry::sample_by_uuid_or_index(const std::string& uuid,
                                                     unsigned int fallback_index) const {
  LiveTelemetry t;
#if !CUDAMETRY_HAS_NVML
  (void)uuid;
  (void)fallback_index;
  t.notes.push_back(init_error_);
  return t;
#else
  if (!initialized_) {
    t.notes.push_back(init_error_.empty() ? "NVML not initialized." : init_error_);
    return t;
  }

  nvmlDevice_t dev = nullptr;
  bool found = false;
  if (nvmlDeviceGetHandleByUUID_ && !uuid.empty()) {
    if (nvmlDeviceGetHandleByUUID_(uuid.c_str(), &dev) == NVML_SUCCESS) {
      found = true;
    }
  }
  if (!found && nvmlDeviceGetHandleByIndex_v2_) {
    if (nvmlDeviceGetHandleByIndex_v2_(fallback_index, &dev) == NVML_SUCCESS) {
      found = true;
      t.notes.push_back("NVML handle resolved by fallback index rather than UUID.");
    }
  }
  if (!found) {
    t.notes.push_back("Failed to resolve NVML device handle.");
    return t;
  }

  t.available = true;

  if (nvmlSystemGetDriverVersion_) {
    std::array<char, NVML_SYSTEM_DRIVER_VERSION_BUFFER_SIZE> buf{};
    if (nvmlSystemGetDriverVersion_(buf.data(), static_cast<unsigned int>(buf.size())) ==
        NVML_SUCCESS) {
      t.driver_version = std::string(buf.data());
    }
  }
  if (nvmlSystemGetCudaDriverVersion_v2_) {
    int ver = 0;
    if (nvmlSystemGetCudaDriverVersion_v2_(&ver) == NVML_SUCCESS) {
      t.cuda_driver_version = ver;
    }
  }
  if (nvmlDeviceGetTemperature_) {
    unsigned int val = 0;
    if (nvmlDeviceGetTemperature_(dev, NVML_TEMPERATURE_GPU, &val) == NVML_SUCCESS) {
      t.temperature_c = val;
    }
  }
  if (nvmlDeviceGetClockInfo_) {
    unsigned int val = 0;
    if (nvmlDeviceGetClockInfo_(dev, NVML_CLOCK_SM, &val) == NVML_SUCCESS) {
      t.sm_clock_mhz = val;
    }
    if (nvmlDeviceGetClockInfo_(dev, NVML_CLOCK_MEM, &val) == NVML_SUCCESS) {
      t.memory_clock_mhz = val;
    }
  }
  if (nvmlDeviceGetMaxClockInfo_) {
    unsigned int val = 0;
    if (nvmlDeviceGetMaxClockInfo_(dev, NVML_CLOCK_SM, &val) == NVML_SUCCESS) {
      t.max_sm_clock_mhz = val;
    }
    if (nvmlDeviceGetMaxClockInfo_(dev, NVML_CLOCK_MEM, &val) == NVML_SUCCESS) {
      t.max_memory_clock_mhz = val;
    }
  }
  if (nvmlDeviceGetPowerUsage_) {
    unsigned int mw = 0;
    if (nvmlDeviceGetPowerUsage_(dev, &mw) == NVML_SUCCESS) {
      t.power_draw_watts = static_cast<double>(mw) / 1000.0;
    }
  }
  if (nvmlDeviceGetPowerManagementLimit_) {
    unsigned int mw = 0;
    if (nvmlDeviceGetPowerManagementLimit_(dev, &mw) == NVML_SUCCESS) {
      t.power_limit_watts = static_cast<double>(mw) / 1000.0;
    }
  }
  if (nvmlDeviceGetUtilizationRates_) {
    nvmlUtilization_t util{};
    if (nvmlDeviceGetUtilizationRates_(dev, &util) == NVML_SUCCESS) {
      t.gpu_utilization_pct = util.gpu;
      t.memory_utilization_pct = util.memory;
    }
  }
  if (nvmlDeviceGetPerformanceState_) {
    nvmlPstates_t pstate = NVML_PSTATE_UNKNOWN;
    if (nvmlDeviceGetPerformanceState_(dev, &pstate) == NVML_SUCCESS) {
      t.pstate = static_cast<int>(pstate);
    }
  }
  if (nvmlDeviceGetCurrPcieLinkGeneration_) {
    unsigned int gen = 0;
    if (nvmlDeviceGetCurrPcieLinkGeneration_(dev, &gen) == NVML_SUCCESS) {
      t.pcie_link_gen = gen;
    }
  }
  if (nvmlDeviceGetCurrPcieLinkWidth_) {
    unsigned int width = 0;
    if (nvmlDeviceGetCurrPcieLinkWidth_(dev, &width) == NVML_SUCCESS) {
      t.pcie_link_width = width;
    }
  }
  if (nvmlDeviceGetCurrentClocksEventReasons_) {
    unsigned long long mask = 0;
    if (nvmlDeviceGetCurrentClocksEventReasons_(dev, &mask) == NVML_SUCCESS) {
      t.clocks_event_reasons = static_cast<std::uint64_t>(mask);
    }
  }
  if (nvmlDeviceGetMemoryInfo_) {
    nvmlMemory_t mem{};
    if (nvmlDeviceGetMemoryInfo_(dev, &mem) == NVML_SUCCESS) {
      t.mem_total_bytes = static_cast<std::uint64_t>(mem.total);
      t.mem_used_bytes = static_cast<std::uint64_t>(mem.used);
      t.mem_free_bytes = static_cast<std::uint64_t>(mem.free);
    }
  }

  return t;
#endif
}

}  // namespace cudametry
