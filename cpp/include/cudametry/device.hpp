#pragma once

#include <cuda.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "cudametry/cuda_driver.hpp"
#include "cudametry/error.hpp"

namespace cudametry {

struct DeviceStaticProperties {
  int index = 0;
  int device_count = 0;
  int driver_api_version = 0;
  std::string name;
  std::string uuid;
  int compute_capability_major = 0;
  int compute_capability_minor = 0;
  int multiprocessor_count = 0;
  std::uint64_t total_global_mem_bytes = 0;
  std::optional<int> l2_cache_size_bytes;
  std::optional<int> warp_size;
  std::optional<int> max_threads_per_block;
  std::optional<int> max_block_dim_x;
  std::optional<int> max_block_dim_y;
  std::optional<int> max_block_dim_z;
  std::optional<int> max_grid_dim_x;
  std::optional<int> max_grid_dim_y;
  std::optional<int> max_grid_dim_z;
  std::optional<int> max_threads_per_sm;
  std::optional<int> max_blocks_per_sm;
  std::optional<int> max_shared_mem_per_block_bytes;
  std::optional<int> max_shared_mem_per_block_optin_bytes;
  std::optional<int> max_shared_mem_per_sm_bytes;
  std::optional<int> reserved_shared_mem_per_block_bytes;
  std::optional<int> max_registers_per_block;
  std::optional<int> max_registers_per_sm;
  std::optional<int> total_constant_memory_bytes;
  std::optional<int> clock_rate_khz;
  std::optional<int> memory_clock_rate_khz;
  std::optional<int> global_memory_bus_width_bits;
  std::optional<int> pci_bus_id;
  std::optional<int> pci_device_id;
  std::optional<int> async_engine_count;
  std::optional<int> tcc_driver;
  std::optional<int> integrated;
  std::optional<int> unified_addressing;
  std::optional<int> concurrent_kernels;
  std::optional<int> managed_memory;
  std::optional<int> memory_pools_supported;
  std::optional<int> cooperative_launch;
  std::optional<int> cluster_launch;
  std::optional<int> global_l1_cache_supported;
  std::optional<int> local_l1_cache_supported;
  std::optional<int> stream_priorities_supported;
  std::optional<int> single_to_double_perf_ratio;
  std::optional<int> compute_preemption_supported;
  std::vector<std::string> unavailable_attributes;
};

struct DeviceSelection {
  CUdevice handle = 0;
  DeviceStaticProperties properties;
};

// Initializes CUDA, selects device_index, and collects static hardware properties using
// official named CU_DEVICE_ATTRIBUTE_* constants from <cuda.h>.
Result<DeviceSelection> query_device_inventory(const CudaDriverApi& api, int device_index);

// Formats a 16-byte CUuuid as NVIDIA standard "GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx".
std::string format_cuda_uuid(const CUuuid& uuid);

}  // namespace cudametry
