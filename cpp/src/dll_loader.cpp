#include "cudametry/dll_loader.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <regex>
#include <utility>

namespace cudametry {

const char* error_code_name(ErrorCode code) noexcept {
  switch (code) {
    case ErrorCode::Ok:
      return "ok";
    case ErrorCode::InvalidArgument:
      return "invalid_argument";
    case ErrorCode::DllNotFound:
      return "dll_not_found";
    case ErrorCode::SymbolNotFound:
      return "symbol_not_found";
    case ErrorCode::CudaDriverError:
      return "cuda_driver_error";
    case ErrorCode::NvrtcError:
      return "nvrtc_error";
    case ErrorCode::NvmlError:
      return "nvml_error";
    case ErrorCode::CorrectnessError:
      return "correctness_error";
    case ErrorCode::InsufficientMemory:
      return "insufficient_memory";
    case ErrorCode::IoError:
      return "io_error";
    case ErrorCode::Unsupported:
      return "unsupported";
  }
  return "unknown";
}

namespace {

// Configure safe process-wide default DLL search directories once per process.
bool ensure_default_dll_directories() noexcept {
  static const bool configured = []() -> bool {
    return SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_DEFAULT_DIRS) != 0;
  }();
  return configured;
}

std::string to_lower_ascii(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return s;
}

std::optional<NvrtcLibraryPair> inspect_nvrtc_file(const std::filesystem::path& file_path) {
  const std::string name_lower = to_lower_ascii(file_path.filename().string());
  static const std::regex kNvrtcRe(R"(^nvrtc64_(\d+)(\d)_(\d+)\.dll$)");
  std::smatch m;
  if (!std::regex_match(name_lower, m, kNvrtcRe)) {
    return std::nullopt;
  }
  const int maj = std::stoi(m[1].str());
  const int min = std::stoi(m[2].str());
  const int pat = std::stoi(m[3].str());
  const std::string builtins_name =
      "nvrtc-builtins64_" + m[1].str() + m[2].str() + ".dll";
  const std::filesystem::path builtins_path = file_path.parent_path() / builtins_name;
  return NvrtcLibraryPair{file_path, builtins_path, maj, min, pat};
}

}  // namespace

ScopedDllDirectory::~ScopedDllDirectory() {
  if (cookie_ != nullptr) {
    RemoveDllDirectory(cookie_);
    cookie_ = nullptr;
  }
}

ScopedDllDirectory::ScopedDllDirectory(ScopedDllDirectory&& other) noexcept
    : cookie_(std::exchange(other.cookie_, nullptr)) {}

ScopedDllDirectory& ScopedDllDirectory::operator=(ScopedDllDirectory&& other) noexcept {
  if (this != &other) {
    if (cookie_ != nullptr) {
      RemoveDllDirectory(cookie_);
    }
    cookie_ = std::exchange(other.cookie_, nullptr);
  }
  return *this;
}

DynamicLibrary::~DynamicLibrary() {
  if (handle_ != nullptr) {
    FreeLibrary(handle_);
    handle_ = nullptr;
  }
}

DynamicLibrary::DynamicLibrary(DynamicLibrary&& other) noexcept
    : handle_(std::exchange(other.handle_, nullptr)),
      path_(std::move(other.path_)),
      dir_cookie_(std::move(other.dir_cookie_)) {}

DynamicLibrary& DynamicLibrary::operator=(DynamicLibrary&& other) noexcept {
  if (this != &other) {
    if (handle_ != nullptr) {
      FreeLibrary(handle_);
    }
    handle_ = std::exchange(other.handle_, nullptr);
    path_ = std::move(other.path_);
    dir_cookie_ = std::move(other.dir_cookie_);
  }
  return *this;
}

std::string wide_to_utf8(std::wstring_view ws) {
  if (ws.empty()) {
    return {};
  }
  const int needed = WideCharToMultiByte(CP_UTF8, 0, ws.data(), static_cast<int>(ws.size()),
                                         nullptr, 0, nullptr, nullptr);
  if (needed <= 0) {
    return {};
  }
  std::string out(static_cast<size_t>(needed), '\0');
  WideCharToMultiByte(CP_UTF8, 0, ws.data(), static_cast<int>(ws.size()), out.data(), needed,
                      nullptr, nullptr);
  return out;
}

std::string format_win32_error(DWORD err_code) {
  LPWSTR buf = nullptr;
  const DWORD flags =
      FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS;
  const DWORD len = FormatMessageW(flags, nullptr, err_code, 0, reinterpret_cast<LPWSTR>(&buf), 0,
                                   nullptr);
  std::string msg = "Win32 error " + std::to_string(err_code);
  if (len > 0 && buf != nullptr) {
    std::string text = wide_to_utf8(std::wstring_view(buf, len));
    while (!text.empty() && (text.back() == '\r' || text.back() == '\n' || text.back() == ' ')) {
      text.pop_back();
    }
    if (!text.empty()) {
      msg += " (" + text + ")";
    }
  }
  if (buf != nullptr) {
    LocalFree(buf);
  }
  return msg;
}

std::filesystem::path normalize_windows_path(const std::filesystem::path& raw) {
  std::wstring s = raw.wstring();
  // Strip outer quotes if supplied through env vars.
  if (s.size() >= 2 && s.front() == L'"' && s.back() == L'"') {
    s = s.substr(1, s.size() - 2);
  }
  std::filesystem::path p(s);
  p = p.lexically_normal();
  // Keep root trailing slash (e.g. D:\) intact, strip trailing separator on subdirectories.
  std::wstring norm = p.wstring();
  while (norm.size() > 3 && (norm.back() == L'\\' || norm.back() == L'/')) {
    norm.pop_back();
  }
  return std::filesystem::path(norm);
}

std::optional<std::wstring> get_env_var(const wchar_t* name) {
  const DWORD needed = GetEnvironmentVariableW(name, nullptr, 0);
  if (needed == 0) {
    return std::nullopt;
  }
  std::wstring buf(static_cast<size_t>(needed), L'\0');
  const DWORD written = GetEnvironmentVariableW(name, buf.data(), needed);
  if (written == 0 || written >= needed) {
    return std::nullopt;
  }
  buf.resize(static_cast<size_t>(written));
  return buf.empty() ? std::nullopt : std::optional<std::wstring>(std::move(buf));
}

std::optional<std::wstring> get_machine_env_var(const wchar_t* name) {
  const wchar_t* subkey = L"SYSTEM\\CurrentControlSet\\Control\\Session Manager\\Environment";
  DWORD size_bytes = 0;
  LSTATUS st = RegGetValueW(HKEY_LOCAL_MACHINE, subkey, name, RRF_RT_REG_SZ | RRF_RT_REG_EXPAND_SZ,
                            nullptr, nullptr, &size_bytes);
  if (st != ERROR_SUCCESS || size_bytes <= sizeof(wchar_t)) {
    return std::nullopt;
  }
  std::wstring buf(size_bytes / sizeof(wchar_t), L'\0');
  st = RegGetValueW(HKEY_LOCAL_MACHINE, subkey, name, RRF_RT_REG_SZ | RRF_RT_REG_EXPAND_SZ,
                    nullptr, buf.data(), &size_bytes);
  if (st != ERROR_SUCCESS) {
    return std::nullopt;
  }
  // Remove null terminator(s).
  while (!buf.empty() && buf.back() == L'\0') {
    buf.pop_back();
  }
  return buf.empty() ? std::nullopt : std::optional<std::wstring>(std::move(buf));
}

Result<DynamicLibrary> DynamicLibrary::load_system(const std::wstring& dll_name) {
  if (!ensure_default_dll_directories()) {
    return make_error(ErrorCode::DllNotFound,
                      "SetDefaultDllDirectories failed: " + format_win32_error(GetLastError()),
                      wide_to_utf8(dll_name));
  }
  HMODULE h = LoadLibraryExW(dll_name.c_str(), nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
  if (!h) {
    return make_error(ErrorCode::DllNotFound,
                      "Failed to load system DLL: " + format_win32_error(GetLastError()),
                      wide_to_utf8(dll_name));
  }
  std::array<wchar_t, 32768> full_path{};
  const DWORD n = GetModuleFileNameW(h, full_path.data(), static_cast<DWORD>(full_path.size()));
  std::filesystem::path resolved =
      (n > 0) ? normalize_windows_path(std::wstring_view(full_path.data(), n))
              : std::filesystem::path(dll_name);
  return DynamicLibrary(h, std::move(resolved), ScopedDllDirectory{});
}

Result<DynamicLibrary> DynamicLibrary::load_explicit(const std::filesystem::path& dll_path) {
  const auto norm = normalize_windows_path(dll_path);
  std::error_code ec;
  if (!std::filesystem::exists(norm, ec) || ec) {
    return make_error(ErrorCode::DllNotFound, "Explicit DLL path does not exist", norm.string());
  }
  return load_with_directory(norm);
}

Result<DynamicLibrary> DynamicLibrary::load_with_directory(const std::filesystem::path& dll_path) {
  if (!ensure_default_dll_directories()) {
    return make_error(ErrorCode::DllNotFound,
                      "SetDefaultDllDirectories failed: " + format_win32_error(GetLastError()),
                      dll_path.string());
  }
  const auto norm = normalize_windows_path(dll_path);
  const auto parent = normalize_windows_path(norm.parent_path());
  if (parent.empty()) {
    return make_error(ErrorCode::InvalidArgument, "DLL path has no parent directory",
                      norm.string());
  }
  DLL_DIRECTORY_COOKIE cookie = AddDllDirectory(parent.c_str());
  if (cookie == nullptr) {
    return make_error(ErrorCode::DllNotFound,
                      "AddDllDirectory failed: " + format_win32_error(GetLastError()),
                      parent.string());
  }
  ScopedDllDirectory scoped_dir(cookie);
  // LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS ensures the DLL's own
  // directory (registered above as well for delayed LoadLibrary calls inside NVRTC) and System32
  // are searched without mutating PATH or legacy SetDllDirectoryW state.
  HMODULE h = LoadLibraryExW(
      norm.c_str(), nullptr,
      LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_USER_DIRS |
          LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
  if (!h) {
    return make_error(ErrorCode::DllNotFound,
                      "LoadLibraryExW failed: " + format_win32_error(GetLastError()),
                      norm.string());
  }
  return DynamicLibrary(h, norm, std::move(scoped_dir));
}

std::vector<std::filesystem::path> discover_cuda_bin_dirs(
    const std::optional<std::filesystem::path>& explicit_override) {
  std::vector<std::filesystem::path> dirs;
  auto push_root = [&dirs](const std::filesystem::path& root) {
    const auto base = normalize_windows_path(root);
    // CUDA 13.0+ places Windows x64 DLLs in bin\x64; older toolkits use bin directly.
    dirs.push_back(normalize_windows_path(base / L"bin" / L"x64"));
    dirs.push_back(normalize_windows_path(base / L"bin"));
    // Also allow pointing directly at a bin or bin\x64 directory.
    dirs.push_back(base);
  };

  if (explicit_override.has_value() && !explicit_override->empty()) {
    push_root(*explicit_override);
    return dirs;
  }

  if (auto env_override = get_env_var(L"CUDAMETRY_CUDA_PATH")) {
    push_root(*env_override);
    return dirs;
  }

  if (auto env_cuda = get_env_var(L"CUDA_PATH")) {
    push_root(*env_cuda);
    return dirs;
  }

  if (auto reg_cuda = get_machine_env_var(L"CUDA_PATH")) {
    push_root(*reg_cuda);
  }
  return dirs;
}

Result<NvrtcLibraryPair> find_nvrtc_libraries(
    const std::optional<std::filesystem::path>& explicit_path) {
  std::error_code ec;

  // If explicit path points directly to a DLL file, validate strictly with no fallback.
  if (explicit_path.has_value() && !explicit_path->empty()) {
    const auto norm = normalize_windows_path(*explicit_path);
    if (std::filesystem::is_regular_file(norm, ec) && !ec) {
      auto parsed = inspect_nvrtc_file(norm);
      if (!parsed.has_value()) {
        return make_error(ErrorCode::InvalidArgument,
                          "Explicit NVRTC file does not match nvrtc64_<maj><min>_<patch>.dll",
                          norm.string());
      }
      if (!std::filesystem::exists(parsed->builtins_dll, ec) || ec) {
        return make_error(ErrorCode::DllNotFound,
                          "Missing required sibling NVRTC builtins DLL: " +
                              parsed->builtins_dll.string(),
                          norm.string());
      }
      return *parsed;
    }
    // If it doesn't exist at all, fail explicitly without falling back to registry/CUDA_PATH.
    if (!std::filesystem::exists(norm, ec) || ec) {
      return make_error(ErrorCode::DllNotFound,
                        "Explicit NVRTC path does not exist", norm.string());
    }
  }

  const auto bin_dirs = discover_cuda_bin_dirs(explicit_path);
  if (bin_dirs.empty()) {
    return make_error(
        ErrorCode::DllNotFound,
        "CUDA_PATH is not set in environment or HKLM registry; cannot locate NVRTC DLLs");
  }

  std::vector<NvrtcLibraryPair> candidates;
  std::string missing_builtins_msg;

  for (const auto& dir : bin_dirs) {
    ec.clear();
    if (!std::filesystem::is_directory(dir, ec) || ec) {
      continue;
    }
    for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
      if (ec || !entry.is_regular_file(ec)) {
        continue;
      }
      auto parsed = inspect_nvrtc_file(entry.path());
      if (!parsed.has_value()) {
        continue;
      }
      if (!std::filesystem::exists(parsed->builtins_dll, ec) || ec) {
        missing_builtins_msg =
            "Found " + parsed->nvrtc_dll.string() + " but required sibling builtins DLL is missing: " +
            parsed->builtins_dll.string();
        continue;
      }
      candidates.push_back(std::move(*parsed));
    }
    if (!candidates.empty()) {
      break;
    }
  }

  if (candidates.empty()) {
    if (!missing_builtins_msg.empty()) {
      return make_error(ErrorCode::DllNotFound, missing_builtins_msg);
    }
    std::string searched;
    for (size_t i = 0; i < bin_dirs.size(); ++i) {
      if (i > 0) searched += ", ";
      searched += bin_dirs[i].string();
    }
    return make_error(ErrorCode::DllNotFound,
                      "Could not find nvrtc64_*.dll and sibling nvrtc-builtins64_*.dll in: " +
                          searched);
  }

  std::sort(candidates.begin(), candidates.end(),
            [](const NvrtcLibraryPair& a, const NvrtcLibraryPair& b) {
              if (a.major != b.major) return a.major > b.major;
              if (a.minor != b.minor) return a.minor > b.minor;
              return a.patch > b.patch;
            });
  return candidates.front();
}

}  // namespace cudametry
