#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>

#include "cudametry/json_writer.hpp"

namespace {

void expect(bool cond, const char* msg, const std::string& got = {}) {
  if (!cond) {
    std::cerr << "FAIL: " << msg;
    if (!got.empty()) std::cerr << " | got: " << got;
    std::cerr << "\n";
    std::exit(1);
  }
}

}  // namespace

int main() {
  cudametry::JsonWriter j(0);
  j.begin_object();
  j.key("esc");
  j.string_value("a\"b\\c\nd\te\x01");
  j.key("nan");
  j.double_value(std::numeric_limits<double>::quiet_NaN());
  j.key("inf");
  j.double_value(std::numeric_limits<double>::infinity());
  j.key("neg_zero");
  j.double_value(-0.0);
  j.key("flag");
  j.bool_value(true);
  j.key("opt_null");
  j.opt_int(std::optional<int>{});
  j.key("opt_val");
  j.opt_int(std::optional<int>{12});
  j.key("empty_obj");
  j.begin_object();
  j.end_object();
  j.key("empty_arr");
  j.begin_array();
  j.end_array();
  j.key("nums");
  j.double_array({1.5, 2.25});
  j.end_object();

  const std::string out = j.str();
  expect(out.find("\"esc\":\"a\\\"b\\\\c\\nd\\te\\u0001\"") != std::string::npos,
         "string escaping failed", out);
  expect(out.find("\"nan\":null") != std::string::npos, "NaN must emit null", out);
  expect(out.find("\"inf\":null") != std::string::npos, "Inf must emit null", out);
  expect(out.find("\"neg_zero\":0") != std::string::npos &&
             out.find("\"neg_zero\":-0") == std::string::npos,
         "-0.0 must normalize to 0", out);
  expect(out.find("\"flag\":true") != std::string::npos, "bool failed", out);
  expect(out.find("\"opt_null\":null") != std::string::npos, "opt null failed", out);
  expect(out.find("\"opt_val\":12") != std::string::npos, "opt val failed", out);
  expect(out.find("\"empty_obj\":{}") != std::string::npos, "empty obj failed", out);
  expect(out.find("\"empty_arr\":[]") != std::string::npos, "empty arr failed", out);
  expect(out.find("\"nums\":[1.5,2.25]") != std::string::npos, "double array failed", out);

  std::cout << "test_json: PASS\n";
  return 0;
}
