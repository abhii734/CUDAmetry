#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <variant>

namespace cudametry {

enum class ErrorCode : std::uint32_t {
  Ok = 0,
  InvalidArgument = 1,
  DllNotFound = 2,
  SymbolNotFound = 3,
  CudaDriverError = 4,
  NvrtcError = 5,
  NvmlError = 6,
  CorrectnessError = 7,
  InsufficientMemory = 8,
  IoError = 9,
  Unsupported = 10,
};

struct Error {
  ErrorCode code = ErrorCode::Ok;
  std::string message;
  std::string context;

  [[nodiscard]] std::string format() const {
    if (context.empty()) {
      return message;
    }
    return context + ": " + message;
  }
};

template <typename T>
class Result {
 public:
  Result(T value) : storage_(std::move(value)) {}
  Result(Error err) : storage_(std::move(err)) {}

  [[nodiscard]] bool ok() const noexcept { return std::holds_alternative<T>(storage_); }
  explicit operator bool() const noexcept { return ok(); }

  [[nodiscard]] T& value() & { return std::get<T>(storage_); }
  [[nodiscard]] const T& value() const& { return std::get<T>(storage_); }
  [[nodiscard]] T&& value() && { return std::get<T>(std::move(storage_)); }

  [[nodiscard]] const Error& error() const& { return std::get<Error>(storage_); }
  [[nodiscard]] Error&& error() && { return std::get<Error>(std::move(storage_)); }

 private:
  std::variant<T, Error> storage_;
};

class Status {
 public:
  Status() = default;
  Status(Error err) : error_(std::move(err)) {}

  static Status success() { return Status{}; }

  [[nodiscard]] bool ok() const noexcept { return error_.code == ErrorCode::Ok; }
  explicit operator bool() const noexcept { return ok(); }
  [[nodiscard]] const Error& error() const noexcept { return error_; }

 private:
  Error error_{};
};

[[nodiscard]] inline Error make_error(ErrorCode code, std::string_view message,
                                      std::string_view context = {}) {
  return Error{code, std::string(message), std::string(context)};
}

[[nodiscard]] const char* error_code_name(ErrorCode code) noexcept;

}  // namespace cudametry
