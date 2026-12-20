#pragma once

#include <cstdint>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace cudametry {

// Minimal deterministic RFC 8259 JSON writer with pretty indentation and strict escaping.
// Non-finite floating-point numbers are emitted as null.
class JsonWriter {
 public:
  explicit JsonWriter(int indent_spaces = 2) : indent_spaces_(indent_spaces) {}

  void begin_object();
  void end_object();
  void begin_array();
  void end_array();

  void key(std::string_view k);

  void null_value();
  void bool_value(bool v);
  void int_value(std::int64_t v);
  void uint_value(std::uint64_t v);
  void double_value(double v);
  void string_value(std::string_view s);

  template <typename T>
  void opt_int(const std::optional<T>& v) {
    if (v.has_value()) {
      int_value(static_cast<std::int64_t>(*v));
    } else {
      null_value();
    }
  }

  template <typename T>
  void opt_uint(const std::optional<T>& v) {
    if (v.has_value()) {
      uint_value(static_cast<std::uint64_t>(*v));
    } else {
      null_value();
    }
  }

  void opt_double(const std::optional<double>& v) {
    if (v.has_value()) {
      double_value(*v);
    } else {
      null_value();
    }
  }

  void opt_string(const std::optional<std::string>& v) {
    if (v.has_value()) {
      string_value(*v);
    } else {
      null_value();
    }
  }

  void double_array(const std::vector<double>& values);
  void string_array(const std::vector<std::string>& values);

  [[nodiscard]] std::string str() const;

 private:
  void write_comma_if_needed();
  void write_indent();
  static std::string escape_string(std::string_view s);

  struct Frame {
    bool is_object = false;
    bool needs_comma = false;
    bool expecting_value = false;
    bool empty = true;
  };

  int indent_spaces_ = 2;
  std::ostringstream out_;
  std::vector<Frame> stack_;
};

}  // namespace cudametry
