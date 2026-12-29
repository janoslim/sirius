/** Implementation of the decision between one and two requests per row group. */
#include "op/scan/espresso_join_read_planner.hpp"

#include <numeric>

namespace sirius::op::scan {

namespace {

/// A second request takes 85 us per row group on the cards [measured on eight cards:
/// kernels/espresso_v1222/card_trial/experimental_results/20261229T080822Z-two_steps-patched]. In
/// that time the transfer of one card moves this many bytes, at 3.5 GB/s.
constexpr double SECOND_REQUEST_BYTES = 300'000;
constexpr double BITS_PER_BYTE        = 8;

double bytes_of_all_columns(scan_size const& size)
{
  return std::accumulate(size.bytes_per_row.begin(), size.bytes_per_row.end(), 0.0);
}

}  // namespace

double bytes_at_once(scan_size const& size, double passing_rows)
{
  return passing_rows * bytes_of_all_columns(size);
}

double bytes_key_first(scan_size const& size,
                       double passing_rows,
                       std::size_t key,
                       double kept_share)
{
  double const key_bytes   = size.bytes_per_row[key];
  double const other_bytes = bytes_of_all_columns(size) - key_bytes;
  // The cards send the bitmap of the rows that passed, and get back the bitmap of the kept rows.
  double const bitmaps = 2 * size.rows_per_row_group / BITS_PER_BYTE;
  return passing_rows * (key_bytes + kept_share * other_bytes) + bitmaps + SECOND_REQUEST_BYTES;
}

std::optional<std::size_t> filter_to_read_first(scan_size const& size,
                                                std::vector<std::size_t> const& filter_columns,
                                                join_filter_counts const& counted)
{
  // Without a column besides the key nothing is left for a second request.
  if (size.bytes_per_row.size() < 2) { return std::nullopt; }
  if (counted.row_groups < SAMPLE_ROW_GROUPS || counted.rows == 0) { return std::nullopt; }

  auto const rows         = static_cast<double>(counted.rows);
  auto const passing_rows = rows / static_cast<double>(counted.row_groups);
  std::optional<std::size_t> best;
  double fewest_bytes = bytes_at_once(size, passing_rows);
  for (std::size_t filter = 0; filter < filter_columns.size(); ++filter) {
    double const kept_share = static_cast<double>(counted.kept_by_each[filter]) / rows;
    double const bytes = bytes_key_first(size, passing_rows, filter_columns[filter], kept_share);
    if (bytes < fewest_bytes) {
      fewest_bytes = bytes;
      best         = filter;
    }
  }
  return best;
}

}  // namespace sirius::op::scan
