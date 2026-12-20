#pragma once

namespace cudametry::kernels {

// Minimal embedded CUDA C++ kernels compiled via NVRTC at runtime.
// Separate program strings allow per-kernel PTX metadata, logs, and register inspection.

inline constexpr const char* kProbeKernelName = "cudametry_probe_affine_f32";
inline constexpr const char* kProbeKernelSource = R"CU(
extern "C" __global__ void cudametry_probe_affine_f32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    unsigned int n) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = a[i] * 2.0f + b[i];
    }
}
)CU";

inline constexpr const char* kEmptyKernelName = "cudametry_empty";
inline constexpr const char* kEmptyKernelSource = R"CU(
extern "C" __global__ void cudametry_empty() {}
)CU";

// Deterministic streaming read+write kernel: 1 float read + 1 float write = 8 algorithmic bytes/element.
inline constexpr const char* kStreamingKernelName = "cudametry_streaming_copy_add_f32";
inline constexpr const char* kStreamingKernelSource = R"CU(
extern "C" __global__ void cudametry_streaming_copy_add_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    float bias,
    unsigned int n) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = src[i] + bias;
    }
}
)CU";

}  // namespace cudametry::kernels
