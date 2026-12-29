/**
 * @file espresso_join_read_planner.hpp
 * @brief Decides whether the cards send a split at once or a join key first.
 *
 * Purpose: some join filters exist only on the GPU, because their build side has too many keys for
 *          the filter on the cards. If the cards send the keys of such a join first, the GPU can
 *          test them, and the cards send the other columns only for the rows that are left. The
 *          cards read and decode the same pages either way, so what this saves is transfer, and the
 *          price is a second request per row group.
 * Input  : sizes of the scan, and how many rows the filters kept in the row groups read so far.
 * Output : the filter whose key to read first, if any. Pure arithmetic: no card, no GPU, no file.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace sirius::op::scan {

/// How large the row groups of a scan are.
struct scan_size {
  double rows_per_row_group = 0;
  std::vector<double> bytes_per_row;  ///< What the cards send for each output column
};

/// What the join filters of a scan keep of the row groups that were counted so far.
struct join_filter_counts {
  std::size_t row_groups = 0;
  std::uint64_t rows     = 0;               ///< Rows that passed the cards' conditions
  std::vector<std::uint64_t> kept_by_each;  ///< Of these, rows that each filter keeps
};

/// Row groups to count before deciding. One alone could be special if the file is sorted.
constexpr std::size_t SAMPLE_ROW_GROUPS = 8;

/// Bytes that the cards send for one row group of which @p passing_rows rows pass their conditions.
[[nodiscard]] double bytes_at_once(scan_size const& size, double passing_rows);

/// The same if the column at position @p key travels first and the others only for @p kept_share of
/// the rows. Includes the price of the second request.
[[nodiscard]] double bytes_key_first(scan_size const& size,
                                     double passing_rows,
                                     std::size_t key,
                                     double kept_share);

/**
 * Position of the join filter whose key the cards should send first, or nullopt to read all columns
 * at once, as long as fewer than SAMPLE_ROW_GROUPS are counted too. It is the filter that leaves
 * the fewest bytes, and only one: another key would travel for every row, but drop few rows that
 * the first one has not dropped.
 * @p filter_columns holds the position of the column that each join filter tests.
 */
[[nodiscard]] std::optional<std::size_t> filter_to_read_first(
  scan_size const& size,
  std::vector<std::size_t> const& filter_columns,
  join_filter_counts const& counted);

}  // namespace sirius::op::scan
