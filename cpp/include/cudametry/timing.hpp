#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "cudametry/error.hpp"

namespace cudametry {

// High-resolution monotonic host clock backed by QueryPerformanceCounter.
class QpcClock {
 public:
  QpcClock();

  [[nodiscard]] std::int64_t frequency_hz() const noexcept { return freq_hz_; }
  [[nodiscard]] std::int64_t now_ticks() const noexcept;
  [[nodiscard]] double elapsed_ns(std::int64_t start_ticks, std::int64_t end_ticks) const noexcept;

 private:
  std::int64_t freq_hz_ = 0;
};

struct StatsSummary {
  std::size_t count = 0;
  double min = 0.0;
  double p10 = 0.0;
  double median = 0.0;
  double mean = 0.0;
  double p90 = 0.0;
  double max = 0.0;
  double stddev = 0.0;  // Sample standard deviation (denominator n - 1; 0 if n < 2).
  double mad = 0.0;     // Median absolute deviation around median.
};

// Computes descriptive statistics using linear-interpolation percentiles (p * (n - 1)).
// Returns InvalidArgument error if samples is empty or contains non-finite values.
Result<StatsSummary> compute_stats(const std::vector<double>& samples);

}  // namespace cudametry
