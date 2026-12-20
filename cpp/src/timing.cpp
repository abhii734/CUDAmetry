#include "cudametry/timing.hpp"

#include <windows.h>

#include <algorithm>
#include <cmath>

namespace cudametry {

namespace {

double linear_percentile(const std::vector<double>& sorted, double p) noexcept {
  if (sorted.empty()) {
    return 0.0;
  }
  if (sorted.size() == 1) {
    return sorted.front();
  }
  const double pos = p * static_cast<double>(sorted.size() - 1);
  const auto lo = static_cast<std::size_t>(std::floor(pos));
  const auto hi = static_cast<std::size_t>(std::ceil(pos));
  const double frac = pos - static_cast<double>(lo);
  return sorted[lo] + frac * (sorted[hi] - sorted[lo]);
}

}  // namespace

QpcClock::QpcClock() {
  LARGE_INTEGER freq{};
  if (QueryPerformanceFrequency(&freq) && freq.QuadPart > 0) {
    freq_hz_ = static_cast<std::int64_t>(freq.QuadPart);
  } else {
    freq_hz_ = 0;
  }
}

std::int64_t QpcClock::now_ticks() const noexcept {
  LARGE_INTEGER counter{};
  QueryPerformanceCounter(&counter);
  return static_cast<std::int64_t>(counter.QuadPart);
}

double QpcClock::elapsed_ns(std::int64_t start_ticks, std::int64_t end_ticks) const noexcept {
  if (freq_hz_ <= 0) {
    return 0.0;
  }
  const std::int64_t delta = end_ticks - start_ticks;
  return (static_cast<double>(delta) * 1.0e9) / static_cast<double>(freq_hz_);
}

Result<StatsSummary> compute_stats(const std::vector<double>& samples) {
  if (samples.empty()) {
    return make_error(ErrorCode::InvalidArgument, "Cannot compute statistics on empty sample set");
  }
  for (double v : samples) {
    if (!std::isfinite(v)) {
      return make_error(ErrorCode::InvalidArgument, "Sample set contains non-finite value");
    }
  }

  std::vector<double> sorted = samples;
  std::sort(sorted.begin(), sorted.end());

  StatsSummary s;
  s.count = sorted.size();
  s.min = sorted.front();
  s.max = sorted.back();
  s.p10 = linear_percentile(sorted, 0.10);
  s.median = linear_percentile(sorted, 0.50);
  s.p90 = linear_percentile(sorted, 0.90);

  double sum = 0.0;
  for (double v : sorted) {
    sum += v;
  }
  s.mean = sum / static_cast<double>(s.count);

  if (s.count >= 2) {
    double sq_diff = 0.0;
    for (double v : sorted) {
      const double d = v - s.mean;
      sq_diff += d * d;
    }
    s.stddev = std::sqrt(sq_diff / static_cast<double>(s.count - 1));
  } else {
    s.stddev = 0.0;
  }

  std::vector<double> abs_devs;
  abs_devs.reserve(s.count);
  for (double v : sorted) {
    abs_devs.push_back(std::abs(v - s.median));
  }
  std::sort(abs_devs.begin(), abs_devs.end());
  s.mad = linear_percentile(abs_devs, 0.50);

  return s;
}

}  // namespace cudametry
