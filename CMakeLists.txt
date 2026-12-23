cmake_minimum_required(VERSION 3.24)

# Pure C++20 project: CUDA Driver API and NVRTC are loaded dynamically at runtime.
# Do NOT enable the CUDA language or require NVCC/MSVC.
project(CUDAmetry VERSION 0.0.1 LANGUAGES CXX)

if(NOT WIN32)
  message(FATAL_ERROR "CUDAmetry v0.0.1 targets Windows x64 (controlled Win32 DLL loading).")
endif()

option(CUDAMETRY_BUILD_TESTS "Build C++ unit tests" ON)
option(CUDAMETRY_STATIC_MINGW_RUNTIME "Statically link libgcc and libstdc++ on MinGW" ON)

# Locate CUDA Toolkit headers strictly for official ABI types and named enum constants.
# No CUDA import libraries (cuda.lib / nvrtc.lib) are linked.
find_path(CUDAMETRY_CUDA_INCLUDE_DIR
  NAMES cuda.h nvrtc.h
  HINTS
    "$ENV{CUDAMETRY_CUDA_PATH}/include"
    "$ENV{CUDA_PATH}/include"
    "$ENV{CUDA_PATH_V13_0}/include"
    "[HKEY_LOCAL_MACHINE\\SYSTEM\\CurrentControlSet\\Control\\Session Manager\\Environment;CUDA_PATH]/include"
  PATH_SUFFIXES include
  NO_DEFAULT_PATH
)

if(NOT CUDAMETRY_CUDA_INCLUDE_DIR)
  message(FATAL_ERROR
    "Could not locate cuda.h and nvrtc.h. Install CUDA Toolkit (13.0.x) or pass "
    "-DCUDAMETRY_CUDA_INCLUDE_DIR=<path-to-cuda-include>."
  )
endif()

if(NOT EXISTS "${CUDAMETRY_CUDA_INCLUDE_DIR}/nvrtc.h")
  message(FATAL_ERROR
    "Found cuda.h at '${CUDAMETRY_CUDA_INCLUDE_DIR}' but nvrtc.h is missing."
  )
endif()

find_path(CUDAMETRY_NVML_INCLUDE_DIR
  NAMES nvml.h
  HINTS "${CUDAMETRY_CUDA_INCLUDE_DIR}"
  NO_DEFAULT_PATH
)

message(STATUS "CUDAmetry v${PROJECT_VERSION}")
message(STATUS "Host compiler: ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}")
message(STATUS "CUDA headers (ABI/enums only, no link libs): ${CUDAMETRY_CUDA_INCLUDE_DIR}")
if(CUDAMETRY_NVML_INCLUDE_DIR)
  message(STATUS "NVML header (optional live telemetry): ${CUDAMETRY_NVML_INCLUDE_DIR}/nvml.h")
else()
  message(STATUS "NVML header not found; optional live telemetry disabled at compile time.")
endif()

if(MINGW)
  message(STATUS
    "Note: MinGW GCC is a project-specific host toolchain for CUDAmetry's dynamic-loading "
    "architecture (NVIDIA officially documents MSVC for Windows NVCC builds)."
  )
endif()

add_library(cudametry_core STATIC
  cpp/src/dll_loader.cpp
  cpp/src/cuda_driver.cpp
  cpp/src/nvrtc_compiler.cpp
  cpp/src/nvml_telemetry.cpp
  cpp/src/device.cpp
  cpp/src/timing.cpp
  cpp/src/benchmark.cpp
  cpp/src/json_writer.cpp
  cpp/src/runner.cpp
)

target_include_directories(cudametry_core
  PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/cpp/include"
)

target_include_directories(cudametry_core
  SYSTEM PUBLIC
    "${CUDAMETRY_CUDA_INCLUDE_DIR}"
)

target_compile_features(cudametry_core PUBLIC cxx_std_20)
set_target_properties(cudametry_core PROPERTIES CXX_EXTENSIONS OFF)

target_compile_definitions(cudametry_core
  PUBLIC
    WIN32_LEAN_AND_MEAN
    NOMINMAX
    CUDAMETRY_VERSION="${PROJECT_VERSION}"
    CUDAMETRY_SCHEMA_VERSION="0.1.0"
    CUDAMETRY_HAS_NVML=$<IF:$<BOOL:${CUDAMETRY_NVML_INCLUDE_DIR}>,1,0>
)

target_link_libraries(cudametry_core PUBLIC advapi32)

if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
  target_compile_options(cudametry_core PRIVATE -Wall -Wextra -Wpedantic -Wshadow -Wconversion)
endif()

add_executable(cudametry-runner cpp/src/main.cpp)
target_link_libraries(cudametry-runner PRIVATE cudametry_core)
target_compile_features(cudametry-runner PRIVATE cxx_std_20)
set_target_properties(cudametry-runner PROPERTIES CXX_EXTENSIONS OFF)

if(MINGW AND CUDAMETRY_STATIC_MINGW_RUNTIME)
  target_link_options(cudametry-runner PRIVATE -static-libgcc -static-libstdc++ -static)
endif()

add_executable(cudametry-l2-probe cpp/src/l2_probe_main.cpp)
target_link_libraries(cudametry-l2-probe PRIVATE cudametry_core)
target_compile_features(cudametry-l2-probe PRIVATE cxx_std_20)
set_target_properties(cudametry-l2-probe PROPERTIES CXX_EXTENSIONS OFF)

if(MINGW AND CUDAMETRY_STATIC_MINGW_RUNTIME)
  target_link_options(cudametry-l2-probe PRIVATE -static-libgcc -static-libstdc++ -static)
endif()

add_executable(cudametry-l2-coop-probe cpp/src/l2_coop_probe_main.cpp)
target_link_libraries(cudametry-l2-coop-probe PRIVATE cudametry_core)
target_compile_features(cudametry-l2-coop-probe PRIVATE cxx_std_20)
set_target_properties(cudametry-l2-coop-probe PROPERTIES CXX_EXTENSIONS OFF)

if(MINGW AND CUDAMETRY_STATIC_MINGW_RUNTIME)
  target_link_options(cudametry-l2-coop-probe PRIVATE -static-libgcc -static-libstdc++ -static)
endif()

add_executable(cudametry-l2-sweep cpp/src/l2_sweep_main.cpp)
target_link_libraries(cudametry-l2-sweep PRIVATE cudametry_core)
target_compile_features(cudametry-l2-sweep PRIVATE cxx_std_20)
set_target_properties(cudametry-l2-sweep PROPERTIES CXX_EXTENSIONS OFF)

if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
  target_compile_options(cudametry-l2-sweep PRIVATE -Wall -Wextra -Wpedantic -Wshadow -Wconversion)
endif()

if(MINGW AND CUDAMETRY_STATIC_MINGW_RUNTIME)
  target_link_options(cudametry-l2-sweep PRIVATE -static-libgcc -static-libstdc++ -static)
endif()

add_executable(cudametry-reg-probe cpp/src/reg_probe_main.cpp)
target_link_libraries(cudametry-reg-probe PRIVATE cudametry_core)
target_compile_features(cudametry-reg-probe PRIVATE cxx_std_20)
set_target_properties(cudametry-reg-probe PROPERTIES CXX_EXTENSIONS OFF)

if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
  target_compile_options(cudametry-reg-probe PRIVATE -Wall -Wextra -Wpedantic -Wshadow -Wconversion)
endif()

if(MINGW AND CUDAMETRY_STATIC_MINGW_RUNTIME)
  target_link_options(cudametry-reg-probe PRIVATE -static-libgcc -static-libstdc++ -static)
endif()

if(CUDAMETRY_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
