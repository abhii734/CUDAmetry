#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <vector>

#include "cudametry/timing.hpp"

namespace {

bool approx(double a, double b, double eps = 1e-9) {
  return std::abs(a - b) <= eps;
}

void expect(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

}  // namespace

int main() {
  // 1. Empty vector rejected.
  {
    auto r = cudametry::compute_stats({});
    expect(!r.ok(), "empty sample set must fail");
    expect(r.error().code == cudametry::ErrorCode::InvalidArgument, "expected InvalidArgument");
  }

  // 2. Non-finite values rejected.
  {
    auto r_nan = cudametry::compute_stats({1.0, std::numeric_limits<double>::quiet_NaN(), 3.0});
    expect(!r_nan.ok(), "NaN sample must fail");
    auto r_inf = cudametry::compute_stats({1.0, std::numeric_limits<double>::infinity()});
    expect(!r_inf.ok(), "Inf sample must fail");
  }

  // 3. Single element.
  {
    auto r = cudametry::compute_stats({42.5});
    expect(r.ok(), "single element must succeed");
    const auto& s = r.value();
    expect(s.count == 1, "count==1");
    expect(approx(s.min, 42.5) && approx(s.max, 42.5), "min/max");
    expect(approx(s.median, 42.5) && approx(s.mean, 42.5), "median/mean");
    expect(approx(s.p10, 42.5) && approx(s.p90, 42.5), "p10/p90");
    expect(approx(s.stddev, 0.0) && approx(s.mad, 0.0), "stddev/mad==0");
  }

  // 4. Unsorted known dataset: [10, 2, 8, 4, 6] -> sorted [2, 4, 6, 8, 10]
  //    mean = 6, sample var = 40/4 = 10 -> stddev = sqrt(10)
  //    abs devs = [0, 2, 2, 4, 4] -> MAD = 2
  //    p10 = 2 + 0.4*(4-2) = 2.8, p90 = 8 + 0.6*(10-8) = 9.2
  {
    auto r = cudametry::compute_stats({10.0, 2.0, 8.0, 4.0, 6.0});
    expect(r.ok(), "odd dataset must succeed");
    const auto& s = r.value();
    expect(s.count == 5, "count==5");
    expect(approx(s.min, 2.0), "min==2");
    expect(approx(s.max, 10.0), "max==10");
    expect(approx(s.median, 6.0), "median==6");
    expect(approx(s.mean, 6.0), "mean==6");
    expect(approx(s.p10, 2.8), "p10==2.8");
    expect(approx(s.p90, 9.2), "p90==9.2");
    expect(approx(s.stddev, std::sqrt(10.0)), "stddev==sqrt(10)");
    expect(approx(s.mad, 2.0), "mad==2");
  }

  // 5. Even dataset: [1, 2, 3, 100] -> median = 2.5, abs devs = [0.5, 0.5, 1.5, 97.5] -> MAD = 1.0
  {
    auto r = cudametry::compute_stats({100.0, 1.0, 3.0, 2.0});
    expect(r.ok(), "even dataset must succeed");
    expect(approx(r.value().median, 2.5), "even median==2.5");
    expect(approx(r.value().mad, 1.0), "even mad==1.0");
  }

  // 6. QPC clock sanity.
  {
    cudametry::QpcClock clk;
    expect(clk.frequency_hz() > 0, "QPC frequency > 0");
    const auto t0 = clk.now_ticks();
    const auto t1 = clk.now_ticks();
    expect(t1 >= t0, "QPC monotonic");
    expect(clk.elapsed_ns(t0, t1) >= 0.0, "elapsed >= 0");
  }

  std::cout << "test_timing: PASS\n";
  return 0;
}
