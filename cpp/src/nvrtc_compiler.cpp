#include "cudametry/nvrtc_compiler.hpp"

#include <sstream>
#include <utility>

namespace cudametry {

namespace {

class NvrtcProgramGuard {
 public:
  using DestroyFn = nvrtcResult (*)(nvrtcProgram*);
  NvrtcProgramGuard(DestroyFn fn, nvrtcProgram prog) noexcept : fn_(fn), prog_(prog) {}
  ~NvrtcProgramGuard() {
    if (fn_ && prog_) {
      (void)fn_(&prog_);
    }
  }
  NvrtcProgramGuard(const NvrtcProgramGuard&) = delete;
  NvrtcProgramGuard& operator=(const NvrtcProgramGuard&) = delete;

 private:
  DestroyFn fn_ = nullptr;
  nvrtcProgram prog_ = nullptr;
};

std::string trim_copy(std::string_view sv) {
  while (!sv.empty() &&
         (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n')) {
    sv.remove_prefix(1);
  }
  while (!sv.empty() &&
         (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n')) {
    sv.remove_suffix(1);
  }
  return std::string(sv);
}

}  // namespace

void parse_ptx_header_metadata(const std::string& ptx, std::string& out_version,
                               std::string& out_target, std::string& out_address_size) {
  out_version.clear();
  out_target.clear();
  out_address_size.clear();
  std::istringstream iss(ptx);
  std::string line;
  while (std::getline(iss, line)) {
    const std::string t = trim_copy(line);
    if (t.rfind(".version ", 0) == 0 && out_version.empty()) {
      out_version = trim_copy(std::string_view(t).substr(9));
    } else if (t.rfind(".target ", 0) == 0 && out_target.empty()) {
      out_target = trim_copy(std::string_view(t).substr(8));
    } else if (t.rfind(".address_size ", 0) == 0 && out_address_size.empty()) {
      out_address_size = trim_copy(std::string_view(t).substr(14));
    }
    if (!out_version.empty() && !out_target.empty() && !out_address_size.empty()) {
      break;
    }
  }
}

Result<NvrtcCompiler> NvrtcCompiler::load(
    const std::optional<std::filesystem::path>& explicit_nvrtc_path) {
  auto pair_res = find_nvrtc_libraries(explicit_nvrtc_path);
  if (!pair_res) {
    return pair_res.error();
  }
  const auto& pair = pair_res.value();

  // Load main NVRTC DLL with AddDllDirectory on its parent so delayed loading of
  // nvrtc-builtins64_*.dll inside nvrtcCompileProgram succeeds without mutating PATH.
  auto lib_res = DynamicLibrary::load_with_directory(pair.nvrtc_dll);
  if (!lib_res) {
    return lib_res.error();
  }

  NvrtcVersionInfo info;
  info.dll_patch = pair.patch;
  info.nvrtc_dll_path = lib_res.value().path();
  info.builtins_dll_path = pair.builtins_dll;

  NvrtcCompiler compiler(std::move(lib_res.value()), std::move(info));

#define CUDAMETRY_LOAD_NVRTC(field, sym)                        \
  do {                                                          \
    auto r = compiler.lib_.get_symbol<decltype(compiler.field)>(sym); \
    if (!r) return r.error();                                   \
    compiler.field = r.value();                                 \
  } while (0)

  CUDAMETRY_LOAD_NVRTC(nvrtcVersion_, "nvrtcVersion");
  CUDAMETRY_LOAD_NVRTC(nvrtcGetErrorString_, "nvrtcGetErrorString");
  CUDAMETRY_LOAD_NVRTC(nvrtcCreateProgram_, "nvrtcCreateProgram");
  CUDAMETRY_LOAD_NVRTC(nvrtcDestroyProgram_, "nvrtcDestroyProgram");
  CUDAMETRY_LOAD_NVRTC(nvrtcCompileProgram_, "nvrtcCompileProgram");
  CUDAMETRY_LOAD_NVRTC(nvrtcGetProgramLogSize_, "nvrtcGetProgramLogSize");
  CUDAMETRY_LOAD_NVRTC(nvrtcGetProgramLog_, "nvrtcGetProgramLog");
  CUDAMETRY_LOAD_NVRTC(nvrtcGetPTXSize_, "nvrtcGetPTXSize");
  CUDAMETRY_LOAD_NVRTC(nvrtcGetPTX_, "nvrtcGetPTX");

#undef CUDAMETRY_LOAD_NVRTC

  int maj = 0;
  int min = 0;
  const nvrtcResult vr = compiler.nvrtcVersion_(&maj, &min);
  if (vr != NVRTC_SUCCESS) {
    return make_error(ErrorCode::NvrtcError, compiler.format_error(vr), "nvrtcVersion");
  }
  compiler.version_.major = maj;
  compiler.version_.minor = min;
  return compiler;
}

std::string NvrtcCompiler::format_error(nvrtcResult res) const {
  std::string out = "nvrtcResult(" + std::to_string(static_cast<int>(res)) + ")";
  if (nvrtcGetErrorString_) {
    const char* s = nvrtcGetErrorString_(res);
    if (s) {
      out += ": ";
      out += s;
    }
  }
  return out;
}

Result<NvrtcCompileResult> NvrtcCompiler::compile_to_ptx(
    const std::string& source, const std::string& program_name,
    const std::vector<std::string>& options) const {
  nvrtcProgram prog = nullptr;
  nvrtcResult cr = nvrtcCreateProgram_(&prog, source.c_str(), program_name.c_str(), 0, nullptr,
                                       nullptr);
  if (cr != NVRTC_SUCCESS) {
    return make_error(ErrorCode::NvrtcError, format_error(cr), "nvrtcCreateProgram");
  }
  NvrtcProgramGuard guard(nvrtcDestroyProgram_, prog);

  std::vector<const char*> c_opts;
  c_opts.reserve(options.size());
  for (const auto& opt : options) {
    c_opts.push_back(opt.c_str());
  }

  const nvrtcResult compile_res =
      nvrtcCompileProgram_(prog, static_cast<int>(c_opts.size()), c_opts.data());

  std::string log;
  size_t log_size = 0;
  if (nvrtcGetProgramLogSize_(prog, &log_size) == NVRTC_SUCCESS && log_size > 1) {
    log.resize(log_size);
    if (nvrtcGetProgramLog_(prog, log.data()) == NVRTC_SUCCESS) {
      while (!log.empty() && log.back() == '\0') {
        log.pop_back();
      }
      log = trim_copy(log);
    } else {
      log.clear();
    }
  }

  if (compile_res != NVRTC_SUCCESS) {
    std::string msg = format_error(compile_res);
    if (!log.empty()) {
      msg += " | log: " + log;
    }
    return make_error(ErrorCode::NvrtcError, msg, "nvrtcCompileProgram(" + program_name + ")");
  }

  size_t ptx_size = 0;
  const nvrtcResult sz_res = nvrtcGetPTXSize_(prog, &ptx_size);
  if (sz_res != NVRTC_SUCCESS || ptx_size == 0) {
    return make_error(ErrorCode::NvrtcError, format_error(sz_res), "nvrtcGetPTXSize");
  }

  std::string ptx(ptx_size, '\0');
  const nvrtcResult ptx_res = nvrtcGetPTX_(prog, ptx.data());
  if (ptx_res != NVRTC_SUCCESS) {
    return make_error(ErrorCode::NvrtcError, format_error(ptx_res), "nvrtcGetPTX");
  }

  NvrtcCompileResult result;
  result.program_name = program_name;
  result.options = options;
  result.compile_log = std::move(log);
  result.ptx = std::move(ptx);
  parse_ptx_header_metadata(result.ptx, result.ptx_version, result.ptx_target,
                            result.ptx_address_size);
  return result;
}

}  // namespace cudametry
