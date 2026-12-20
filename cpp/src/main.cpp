#include <iostream>

#include "cudametry/error.hpp"
#include "cudametry/runner.hpp"

int main(int argc, char* argv[]) {
  auto opts_res = cudametry::parse_runner_options(argc, argv);
  if (!opts_res) {
    std::cerr << "Error [" << cudametry::error_code_name(opts_res.error().code)
              << "]: " << opts_res.error().format() << "\n\n"
              << cudametry::usage_text();
    return static_cast<int>(opts_res.error().code);
  }
  return cudametry::execute_runner(opts_res.value());
}
