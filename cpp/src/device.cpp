#include "cudametry/device.hpp"

#include <array>
#include <cstdio>

namespace cudametry {

std::string format_cuda_uuid(const CUuuid& uuid) {
  std::array<char, 48> buf{};
  const auto* b = reinterpret_cast<const unsigned char*>(uuid.bytes);
  std::snprintf(buf.data(), buf.size(),
                "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
                b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12],
                b[13], b[14], b[15]);
  return std::string(buf.data());
}

namespace {

void query_optional_attr(const CudaDriverApi& api, CUdevice dev, CUdevice_attribute attr,
                         const char* attr_name, std::optional<int>& target,
                         std::vector<std::string>& unavailable) {
  int val = 0;
  const CUresult r = api.cuDeviceGetAttribute(&val, attr, dev);
  if (r == CUDA_SUCCESS) {
    target = val;
  } else {
    unavailable.push_back(std::string(attr_name) + " (" + api.format_error(r) + ")");
  }
}

}  // namespace

Result<DeviceSelection> query_device_inventory(const CudaDriverApi& api, int device_index) {
  if (auto s = api.check(api.cuInit(0), "cuInit"); !s) {
    return s.error();
  }

  int driver_ver = 0;
  if (auto s = api.check(api.cuDriverGetVersion(&driver_ver), "cuDriverGetVersion"); !s) {
    return s.error();
  }

  int count = 0;
  if (auto s = api.check(api.cuDeviceGetCount(&count), "cuDeviceGetCount"); !s) {
    return s.error();
  }
  if (count <= 0) {
    return make_error(ErrorCode::CudaDriverError, "No CUDA-capable GPU devices detected");
  }
  if (device_index < 0 || device_index >= count) {
    return make_error(ErrorCode::InvalidArgument,
                      "Device index " + std::to_string(device_index) +
                          " out of range [0, " + std::to_string(count - 1) + "]");
  }

  CUdevice dev = 0;
  if (auto s = api.check(api.cuDeviceGet(&dev, device_index), "cuDeviceGet"); !s) {
    return s.error();
  }

  DeviceStaticProperties props;
  props.index = device_index;
  props.device_count = count;
  props.driver_api_version = driver_ver;

  std::array<char, 256> name_buf{};
  if (auto s = api.check(api.cuDeviceGetName(name_buf.data(), static_cast<int>(name_buf.size()), dev),
                         "cuDeviceGetName");
      !s) {
    return s.error();
  }
  props.name = std::string(name_buf.data());

  CUuuid uuid{};
  if (auto s = api.check(api.cuDeviceGetUuid(&uuid, dev), "cuDeviceGetUuid"); !s) {
    return s.error();
  }
  props.uuid = format_cuda_uuid(uuid);

  size_t total_mem = 0;
  if (auto s = api.check(api.cuDeviceTotalMem_v2(&total_mem, dev), "cuDeviceTotalMem_v2"); !s) {
    return s.error();
  }
  props.total_global_mem_bytes = static_cast<std::uint64_t>(total_mem);

  if (auto s = api.check(api.cuDeviceGetAttribute(&props.compute_capability_major,
                                                  CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev),
                         "CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR");
      !s) {
    return s.error();
  }
  if (auto s = api.check(api.cuDeviceGetAttribute(&props.compute_capability_minor,
                                                  CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev),
                         "CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR");
      !s) {
    return s.error();
  }
  if (auto s = api.check(api.cuDeviceGetAttribute(&props.multiprocessor_count,
                                                  CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev),
                         "CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT");
      !s) {
    return s.error();
  }

  query_optional_attr(api, dev, CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE,
                      "CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE", props.l2_cache_size_bytes,
                      props.unavailable_attributes);
  query_optional_attr(api, dev, CU_DEVICE_ATTRIBUTE_WARP_SIZE, "CU_DEVICE_ATTRIBUTE_WARP_SIZE",
                      props.warp_size, props.unavailable_attributes);
  query_optional_attr(api, dev, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                      "CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK", props.max_threads_per_block,
                      props.unavailable_attributes);
  query_optional_attr(api, dev, CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X,
                      "CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X", props.max_block_dim_x,
                      props.unavailable_attributes);
  query_optional_attr(api, dev, CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y,
                      "CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y", props.max_block_dim_y,
                      props.unavailable_attributes);
  query_optional_attr(api, dev, CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z,
                      "CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z", props.max_block_dim_z,
                      props.unavailable_attributes);
  query_optional_attr(api, dev, CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X,
                      "CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X", props.max_grid_dim_x,
                      props.unavailable_attributes);
  query_optional_attr(api, dev, CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y,
                      "CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y", props.max_grid_dim_y,
                      props.unavailable_attributes);
  query_optional_attr(api, dev, CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z,
                      "CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z", props.max_grid_dim_z,
                      props.unavailable_attributes);
  query_optional_attr(api, dev, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR,
                      "CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR",
                      props.max_threads_per_sm, props.unavailable_attributes);
  query_optional_attr(api, dev, CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR,
                      "CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR",
                      props.max_blocks_per_sm, props.unavailable_attributes);
  query_optional_attr(api, dev, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK,
                      "CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK",
                      props.max_shared_mem_per_block_bytes, props.unavailable_attributes);
  query_optional_attr(api, dev, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
                      "CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN",
                      props.max_shared_mem_per_block_optin_bytes, props.unavailable_attributes);
  query_optional_attr(api, dev, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR,
                      "CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR",
                      props.max_shared_mem_per_sm_bytes, props.unavailable_attributes);
  query_optional_attr(api, dev, CU_DEVICE_ATTRIBUTE_RESERVED_SHARED_MEMORY_PER_BLOCK,
                      "CU_DEVICE_ATTRIBUTE_RESERVED_SHARED_MEMORY_PER_BLOCK",
                      props.reserved_shared_mem_per_block_bytes, props.unavailable_attributes);
  query_optional_attr(api, dev, CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK,
                      "CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK", props.max_registers_per_block,
                      props.unavailable_attributes);
  query_optional_attr(api, dev, CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR,
                      "CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR",
                      props.max_registers_per_sm, props.unavailable_attributes);
  query_optional_attr(api, dev, CU_DEVICE_ATTRIBUTE_TOTAL_CONSTANT_MEMORY,
                      "CU_DEVICE_ATTRIBUTE_TOTAL_CONSTANT_MEMORY",
                      props.total_constant_memory_bytes, props.unavailable_attributes);
  query_optional_attr(api, dev, CU_DEVICE_ATTRIBUTE_CLOCK_RATE, "CU_DEVICE_ATTRIBUTE_CLOCK_RATE",
                      props.clock_rate_khz, props.unavailable_attributes);
  query_optional_attr(api, dev, CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE,
                      "CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE", props.memory_clock_rate_khz,
                      props.unavailable_attributes);
  query_optional_attr(api, dev, CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH,
                      "CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH",
                      props.global_memory_bus_width_bits, props.unavailable_attributes);
  query_optional_attr(api, dev, CU_DEVICE_ATTRIBUTE_PCI_BUS_ID, "CU_DEVICE_ATTRIBUTE_PCI_BUS_ID",
                      props.pci_bus_id, props.unavailable_attributes);
  query_optional_attr(api, dev, CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID,
                      "CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID", props.pci_device_id,
                      props.unavailable_attributes);
  query_optional_attr(api, dev, CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT,
                      "CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT", props.async_engine_count,
                      props.unavailable_attributes);
  query_optional_attr(api, dev, CU_DEVICE_ATTRIBUTE_TCC_DRIVER, "CU_DEVICE_ATTRIBUTE_TCC_DRIVER",
                      props.tcc_driver, props.unavailable_attributes);
  query_optional_attr(api, dev, CU_DEVICE_ATTRIBUTE_INTEGRATED, "CU_DEVICE_ATTRIBUTE_INTEGRATED",
                      props.integrated, props.unavailable_attributes);
  query_optional_attr(api, dev, CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING,
                      "CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING", props.unified_addressing,
                      props.unavailable_attributes);
  query_optional_attr(api, dev, CU_DEVICE_ATTRIBUTE_CONCURRENT_KERNELS,
                      "CU_DEVICE_ATTRIBUTE_CONCURRENT_KERNELS", props.concurrent_kernels,
                      props.unavailable_attributes);
  query_optional_attr(api, dev, CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY,
                      "CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY", props.managed_memory,
                      props.unavailable_attributes);
  query_optional_attr(api, dev, CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED,
                      "CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED", props.memory_pools_supported,
                      props.unavailable_attributes);
  query_optional_attr(api, dev, CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH,
                      "CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH", props.cooperative_launch,
                      props.unavailable_attributes);
  query_optional_attr(api, dev, CU_DEVICE_ATTRIBUTE_CLUSTER_LAUNCH,
                      "CU_DEVICE_ATTRIBUTE_CLUSTER_LAUNCH", props.cluster_launch,
                      props.unavailable_attributes);
  query_optional_attr(api, dev, CU_DEVICE_ATTRIBUTE_GLOBAL_L1_CACHE_SUPPORTED,
                      "CU_DEVICE_ATTRIBUTE_GLOBAL_L1_CACHE_SUPPORTED",
                      props.global_l1_cache_supported, props.unavailable_attributes);
  query_optional_attr(api, dev, CU_DEVICE_ATTRIBUTE_LOCAL_L1_CACHE_SUPPORTED,
                      "CU_DEVICE_ATTRIBUTE_LOCAL_L1_CACHE_SUPPORTED",
                      props.local_l1_cache_supported, props.unavailable_attributes);
  query_optional_attr(api, dev, CU_DEVICE_ATTRIBUTE_STREAM_PRIORITIES_SUPPORTED,
                      "CU_DEVICE_ATTRIBUTE_STREAM_PRIORITIES_SUPPORTED",
                      props.stream_priorities_supported, props.unavailable_attributes);
  query_optional_attr(api, dev, CU_DEVICE_ATTRIBUTE_SINGLE_TO_DOUBLE_PRECISION_PERF_RATIO,
                      "CU_DEVICE_ATTRIBUTE_SINGLE_TO_DOUBLE_PRECISION_PERF_RATIO",
                      props.single_to_double_perf_ratio, props.unavailable_attributes);
  query_optional_attr(api, dev, CU_DEVICE_ATTRIBUTE_COMPUTE_PREEMPTION_SUPPORTED,
                      "CU_DEVICE_ATTRIBUTE_COMPUTE_PREEMPTION_SUPPORTED",
                      props.compute_preemption_supported, props.unavailable_attributes);

  return DeviceSelection{dev, std::move(props)};
}

}  // namespace cudametry
