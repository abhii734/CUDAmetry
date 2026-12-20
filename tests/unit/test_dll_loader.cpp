#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

#include "cudametry/cuda_driver.hpp"
#include "cudametry/dll_loader.hpp"
#include "cudametry/nvrtc_compiler.hpp"
#include "cudametry/runner.hpp"

namespace {

void expect(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

}  // namespace

int main() {
  // 1. Windows path normalization (double slashes, trailing slashes, quoted paths, drive root).
  {
    auto p1 = cudametry::normalize_windows_path(L"D:\\\\bin\\x64\\");
    expect(p1.wstring() == L"D:\\bin\\x64", "double backslash / trailing slash normalize");
    auto p2 = cudametry::normalize_windows_path(L"D:\\");
    expect(p2.wstring() == L"D:\\", "drive root must retain trailing backslash");
    auto p3 = cudametry::normalize_windows_path(L"\"D:\\bin\\x64\"");
    expect(p3.wstring() == L"D:\\bin\\x64", "quoted path normalization");
  }

  // 2. Missing explicit CUDA driver DLL fails cleanly without fallback.
  {
    auto r = cudametry::CudaDriverApi::load(
        std::filesystem::path(R"(C:\nonexistent_cudametry_dir\nvcuda.dll)"));
    expect(!r.ok(), "missing explicit driver DLL must fail");
    expect(r.error().code == cudametry::ErrorCode::DllNotFound, "expected DllNotFound");
  }

  // 3. Missing explicit NVRTC path fails cleanly without fallback to CUDA_PATH/registry.
  {
    auto r = cudametry::NvrtcCompiler::load(
        std::filesystem::path(R"(C:\nonexistent_cudametry_dir\nvrtc64_130_0.dll)"));
    expect(!r.ok(), "missing explicit NVRTC path must fail");
    expect(r.error().code == cudametry::ErrorCode::DllNotFound, "expected DllNotFound");
  }

  // 4. Orphan nvrtc64_*.dll without sibling builtins DLL fails cleanly (resource cleanup path).
  {
    const auto tmp = std::filesystem::temp_directory_path() / "cudametry_orphan_nvrtc_test";
    std::error_code ec;
    std::filesystem::remove_all(tmp, ec);
    std::filesystem::create_directories(tmp, ec);
    const auto fake_dll = tmp / "nvrtc64_130_0.dll";
    {
      std::ofstream ofs(fake_dll, std::ios::binary);
      ofs << "not a real dll";
    }
    auto r = cudametry::find_nvrtc_libraries(fake_dll);
    expect(!r.ok(), "missing sibling builtins DLL must fail");
    expect(r.error().code == cudametry::ErrorCode::DllNotFound,
           "expected DllNotFound for missing builtins");
    expect(r.error().message.find("builtins") != std::string::npos,
           "error message should mention builtins DLL");

    auto bad_name = tmp / "arbitrary.dll";
    {
      std::ofstream ofs(bad_name, std::ios::binary);
      ofs << "x";
    }
    auto r2 = cudametry::find_nvrtc_libraries(bad_name);
    expect(!r2.ok(), "non-matching explicit NVRTC filename must fail");
    expect(r2.error().code == cudametry::ErrorCode::InvalidArgument, "expected InvalidArgument");

    // Directory scan with only orphan nvrtc must fail cleanly too.
    auto r3 = cudametry::find_nvrtc_libraries(tmp);
    expect(!r3.ok(), "directory with orphan NVRTC must fail");
    expect(r3.error().code == cudametry::ErrorCode::DllNotFound, "expected DllNotFound");

    std::filesystem::remove_all(tmp, ec);
  }

  // 5. PTX header metadata parsing.
  {
    std::string ver, target, addr;
    const std::string ptx =
        "// comment\n"
        ".version 9.0\n"
        ".target sm_86\n"
        ".address_size 64\n"
        ".visible .entry foo() { ret; }\n";
    cudametry::parse_ptx_header_metadata(ptx, ver, target, addr);
    expect(ver == "9.0", "PTX .version parsed");
    expect(target == "sm_86", "PTX .target parsed");
    expect(addr == "64", "PTX .address_size parsed");
  }

  // 6. CLI argument validation.
  {
    char arg0[] = "cudametry-runner";
    char arg1[] = "--unknown-flag";
    char* argv[] = {arg0, arg1};
    auto r = cudametry::parse_runner_options(2, argv);
    expect(!r.ok(), "unknown flag must fail");
    expect(r.error().code == cudametry::ErrorCode::InvalidArgument, "expected InvalidArgument");

    char arg2[] = "--measured-batches";
    char arg3[] = "-5";
    char* argv2[] = {arg0, arg2, arg3};
    auto r2 = cudametry::parse_runner_options(3, argv2);
    expect(!r2.ok(), "negative uint arg must fail");
  }

  // 7. Default-constructed RAII guards are safe to destroy and move.
  {
    cudametry::CudaContextGuard c1, c2;
    c2 = std::move(c1);
    cudametry::CudaModuleGuard m1, m2;
    m2 = std::move(m1);
    cudametry::CudaBufferGuard b1, b2;
    b2 = std::move(b1);
    cudametry::CudaStreamGuard s1, s2;
    s2 = std::move(s1);
    cudametry::CudaEventGuard e1, e2;
    e2 = std::move(e1);
    cudametry::ScopedDllDirectory d1, d2;
    d2 = std::move(d1);
    cudametry::DynamicLibrary l1, l2;
    l2 = std::move(l1);
  }

  std::cout << "test_dll_loader: PASS\n";
  return 0;
}
