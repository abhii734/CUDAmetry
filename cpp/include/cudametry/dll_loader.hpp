#pragma once

#include <windows.h>

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "cudametry/error.hpp"

namespace cudametry {

// RAII wrapper for SetDefaultDllDirectories + AddDllDirectory cookie.
// Avoids modifying process-wide PATH or SetDllDirectoryW legacy search state.
class ScopedDllDirectory {
 public:
  ScopedDllDirectory() = default;
  explicit ScopedDllDirectory(DLL_DIRECTORY_COOKIE cookie) noexcept : cookie_(cookie) {}
  ~ScopedDllDirectory();

  ScopedDllDirectory(const ScopedDllDirectory&) = delete;
  ScopedDllDirectory& operator=(const ScopedDllDirectory&) = delete;
  ScopedDllDirectory(ScopedDllDirectory&& other) noexcept;
  ScopedDllDirectory& operator=(ScopedDllDirectory&& other) noexcept;

  [[nodiscard]] bool valid() const noexcept { return cookie_ != nullptr; }

 private:
  DLL_DIRECTORY_COOKIE cookie_ = nullptr;
};

// RAII wrapper around HMODULE with controlled LoadLibraryExW loading.
class DynamicLibrary {
 public:
  DynamicLibrary() = default;
  ~DynamicLibrary();

  DynamicLibrary(const DynamicLibrary&) = delete;
  DynamicLibrary& operator=(const DynamicLibrary&) = delete;
  DynamicLibrary(DynamicLibrary&& other) noexcept;
  DynamicLibrary& operator=(DynamicLibrary&& other) noexcept;

  // Loads a system DLL (e.g. nvcuda.dll, nvml.dll) from System32.
  static Result<DynamicLibrary> load_system(const std::wstring& dll_name);

  // Loads an explicit DLL path while registering its parent directory via AddDllDirectory
  // so sibling dependent DLLs (e.g. nvrtc-builtins64_130.dll) resolve safely.
  static Result<DynamicLibrary> load_with_directory(const std::filesystem::path& dll_path);

  // Loads a library from an explicit path without fallback (for missing-DLL tests / overrides).
  static Result<DynamicLibrary> load_explicit(const std::filesystem::path& dll_path);

  [[nodiscard]] bool loaded() const noexcept { return handle_ != nullptr; }
  [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }
  [[nodiscard]] HMODULE native_handle() const noexcept { return handle_; }

  template <typename FnPtr>
  Result<FnPtr> get_symbol(const char* name) const {
    if (!handle_) {
      return make_error(ErrorCode::DllNotFound, "Library is not loaded", name);
    }
    FARPROC raw = GetProcAddress(handle_, name);
    if (!raw) {
      return make_error(ErrorCode::SymbolNotFound,
                        "Required symbol not exported: " + std::string(name), path_.string());
    }
    // Cast through void* to avoid GCC -Wcast-function-type warnings on FARPROC.
    return reinterpret_cast<FnPtr>(reinterpret_cast<void*>(raw));
  }

  template <typename FnPtr>
  FnPtr get_optional_symbol(const char* name) const noexcept {
    if (!handle_) {
      return nullptr;
    }
    FARPROC raw = GetProcAddress(handle_, name);
    if (!raw) {
      return nullptr;
    }
    return reinterpret_cast<FnPtr>(reinterpret_cast<void*>(raw));
  }

 private:
  DynamicLibrary(HMODULE handle, std::filesystem::path path, ScopedDllDirectory dir_cookie) noexcept
      : handle_(handle), path_(std::move(path)), dir_cookie_(std::move(dir_cookie)) {}

  HMODULE handle_ = nullptr;
  std::filesystem::path path_;
  ScopedDllDirectory dir_cookie_;
};

// Normalizes Windows paths (strips redundant separators / trailing slashes).
std::filesystem::path normalize_windows_path(const std::filesystem::path& raw);

// Reads an environment variable as UTF-16 if set and non-empty.
std::optional<std::wstring> get_env_var(const wchar_t* name);

// Reads HKLM\SYSTEM\CurrentControlSet\Control\Session Manager\Environment\<name> if present.
// Used only as fallback when process CUDA_PATH was not yet inherited by an already-open shell.
std::optional<std::wstring> get_machine_env_var(const wchar_t* name);

// Returns candidate CUDA Toolkit bin directories to probe, in priority order.
// Checks explicit override (no fallback if non-empty), then CUDA_PATH, then HKLM CUDA_PATH.
std::vector<std::filesystem::path> discover_cuda_bin_dirs(
    const std::optional<std::filesystem::path>& explicit_override);

// Pairs an NVRTC main DLL (e.g. nvrtc64_130_0.dll) with its required sibling builtins DLL
// (e.g. nvrtc-builtins64_130.dll).
struct NvrtcLibraryPair {
  std::filesystem::path nvrtc_dll;
  std::filesystem::path builtins_dll;
  int major = 0;
  int minor = 0;
  int patch = 0;
};

// Finds nvrtc64_*.dll (excluding *.alt.dll and *builtins*) and its matching builtins DLL.
// If explicit_path is provided (file or directory), strictly probes only that location.
Result<NvrtcLibraryPair> find_nvrtc_libraries(
    const std::optional<std::filesystem::path>& explicit_path);

// Converts UTF-16 Windows string to UTF-8 for structured output and errors.
std::string wide_to_utf8(std::wstring_view ws);

// Formats a Win32 GetLastError() code cleanly.
std::string format_win32_error(DWORD err_code);

}  // namespace cudametry
