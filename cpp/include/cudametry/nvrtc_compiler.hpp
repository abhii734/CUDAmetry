#pragma once

#include <nvrtc.h>

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "cudametry/dll_loader.hpp"
#include "cudametry/error.hpp"

namespace cudametry {

struct NvrtcCompileResult {
  std::string program_name;
  std::vector<std::string> options;
  std::string compile_log;
  std::string ptx;
  std::string ptx_version;
  std::string ptx_target;
  std::string ptx_address_size;
};

struct NvrtcVersionInfo {
  int major = 0;
  int minor = 0;
  int dll_patch = 0;
  std::filesystem::path nvrtc_dll_path;
  std::filesystem::path builtins_dll_path;
};

// Typed wrapper around dynamically loaded nvrtc64_*.dll with explicit builtins verification.
class NvrtcCompiler {
 public:
  static Result<NvrtcCompiler> load(
      const std::optional<std::filesystem::path>& explicit_nvrtc_path = std::nullopt);

  [[nodiscard]] const NvrtcVersionInfo& version_info() const noexcept { return version_; }

  Result<NvrtcCompileResult> compile_to_ptx(const std::string& source,
                                            const std::string& program_name,
                                            const std::vector<std::string>& options) const;

 private:
  NvrtcCompiler(DynamicLibrary lib, NvrtcVersionInfo version)
      : lib_(std::move(lib)), version_(std::move(version)) {}

  [[nodiscard]] std::string format_error(nvrtcResult res) const;

  DynamicLibrary lib_;
  NvrtcVersionInfo version_;

  nvrtcResult (*nvrtcVersion_)(int*, int*) = nullptr;
  const char* (*nvrtcGetErrorString_)(nvrtcResult) = nullptr;
  nvrtcResult (*nvrtcCreateProgram_)(nvrtcProgram*, const char*, const char*, int,
                                     const char* const*, const char* const*) = nullptr;
  nvrtcResult (*nvrtcDestroyProgram_)(nvrtcProgram*) = nullptr;
  nvrtcResult (*nvrtcCompileProgram_)(nvrtcProgram, int, const char* const*) = nullptr;
  nvrtcResult (*nvrtcGetProgramLogSize_)(nvrtcProgram, size_t*) = nullptr;
  nvrtcResult (*nvrtcGetProgramLog_)(nvrtcProgram, char*) = nullptr;
  nvrtcResult (*nvrtcGetPTXSize_)(nvrtcProgram, size_t*) = nullptr;
  nvrtcResult (*nvrtcGetPTX_)(nvrtcProgram, char*) = nullptr;
};

// Parses .version, .target, and .address_size directives from PTX text.
void parse_ptx_header_metadata(const std::string& ptx, std::string& out_version,
                               std::string& out_target, std::string& out_address_size);

}  // namespace cudametry
