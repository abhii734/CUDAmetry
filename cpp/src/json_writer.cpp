#include "cudametry/json_writer.hpp"

#include <cmath>
#include <cstdio>
#include <iomanip>
#include <limits>
#include <locale>

namespace cudametry {

std::string JsonWriter::escape_string(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 2);
  out.push_back('"');
  for (unsigned char c : s) {
    switch (c) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\b':
        out += "\\b";
        break;
      case '\f':
        out += "\\f";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(c));
          out += buf;
        } else {
          out.push_back(static_cast<char>(c));
        }
        break;
    }
  }
  out.push_back('"');
  return out;
}

void JsonWriter::write_indent() {
  if (indent_spaces_ <= 0) {
    return;
  }
  for (std::size_t i = 0; i < stack_.size(); ++i) {
    for (int s = 0; s < indent_spaces_; ++s) {
      out_.put(' ');
    }
  }
}

void JsonWriter::write_comma_if_needed() {
  if (stack_.empty()) {
    return;
  }
  Frame& top = stack_.back();
  if (top.expecting_value) {
    top.expecting_value = false;
    return;
  }
  if (top.needs_comma) {
    out_.put(',');
  }
  if (indent_spaces_ > 0) {
    out_.put('\n');
    write_indent();
  }
  top.needs_comma = true;
  top.empty = false;
}

void JsonWriter::begin_object() {
  write_comma_if_needed();
  out_.put('{');
  stack_.push_back(Frame{true, false, false, true});
}

void JsonWriter::end_object() {
  if (stack_.empty()) {
    return;
  }
  const bool was_empty = stack_.back().empty;
  stack_.pop_back();
  if (!was_empty && indent_spaces_ > 0) {
    out_.put('\n');
    write_indent();
  }
  out_.put('}');
}

void JsonWriter::begin_array() {
  write_comma_if_needed();
  out_.put('[');
  stack_.push_back(Frame{false, false, false, true});
}

void JsonWriter::end_array() {
  if (stack_.empty()) {
    return;
  }
  const bool was_empty = stack_.back().empty;
  stack_.pop_back();
  if (!was_empty && indent_spaces_ > 0) {
    out_.put('\n');
    write_indent();
  }
  out_.put(']');
}

void JsonWriter::key(std::string_view k) {
  if (!stack_.empty()) {
    Frame& top = stack_.back();
    if (top.needs_comma) {
      out_.put(',');
    }
    if (indent_spaces_ > 0) {
      out_.put('\n');
      write_indent();
    }
    top.needs_comma = true;
    top.empty = false;
    top.expecting_value = true;
  }
  out_ << escape_string(k);
  out_ << (indent_spaces_ > 0 ? ": " : ":");
}

void JsonWriter::null_value() {
  write_comma_if_needed();
  out_ << "null";
}

void JsonWriter::bool_value(bool v) {
  write_comma_if_needed();
  out_ << (v ? "true" : "false");
}

void JsonWriter::int_value(std::int64_t v) {
  write_comma_if_needed();
  std::ostringstream tmp;
  tmp.imbue(std::locale::classic());
  tmp << v;
  out_ << tmp.str();
}

void JsonWriter::uint_value(std::uint64_t v) {
  write_comma_if_needed();
  std::ostringstream tmp;
  tmp.imbue(std::locale::classic());
  tmp << v;
  out_ << tmp.str();
}

void JsonWriter::double_value(double v) {
  write_comma_if_needed();
  if (!std::isfinite(v)) {
    out_ << "null";
    return;
  }
  // Normalize negative zero to 0.0 for deterministic JSON output.
  if (v == 0.0) {
    v = 0.0;
  }
  std::ostringstream tmp;
  tmp.imbue(std::locale::classic());
  tmp << std::setprecision(std::numeric_limits<double>::max_digits10) << v;
  out_ << tmp.str();
}

void JsonWriter::string_value(std::string_view s) {
  write_comma_if_needed();
  out_ << escape_string(s);
}

void JsonWriter::double_array(const std::vector<double>& values) {
  begin_array();
  for (double v : values) {
    double_value(v);
  }
  end_array();
}

void JsonWriter::string_array(const std::vector<std::string>& values) {
  begin_array();
  for (const auto& s : values) {
    string_value(s);
  }
  end_array();
}

std::string JsonWriter::str() const {
  return out_.str();
}

}  // namespace cudametry
