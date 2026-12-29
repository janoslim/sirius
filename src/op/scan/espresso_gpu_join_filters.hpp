/**
 * @file espresso_gpu_join_filters.hpp
 * @brief The join filters that only the GPU has, as a test of join keys for the cards' runtime.
 *
 * Purpose: a join publishes its filters (sirius_dynamic_filter) to the scan of its other side. This
 *          file finds the ones that the cards do not apply themselves and tests keys with them.
 * Result : a filter may keep rows without a partner, but never drops one that has a partner. The
 *          join tests the keys again, so the answer of a query does not depend on this file.
 */
#pragma once

#include "flowcsd/espresso_join_filters.hpp"
#include "flowcsd/espresso_scan_request.hpp"
#include "op/dynamic_filter/sirius_dynamic_filter.hpp"
#include "op/scan/espresso_join_read_planner.hpp"

#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace sirius::op::scan {

/// A join filter on the GPU, and the output column of the scan that it tests.
struct gpu_join_filter {
  std::string column;
  std::shared_ptr<sirius::op::sirius_dynamic_filter const> filter;

  [[nodiscard]] bool operator==(gpu_join_filter const&) const = default;
};

/// The filters in @p published that can test rows on GPU @p device_id. The one over the same keys
/// as @p card_filter is left out: the cards have applied it already. A filter names its column by
/// the position in @p output_columns.
[[nodiscard]] std::vector<gpu_join_filter> join_filters_on_gpu(
  sirius::op::dynamic_filter_snapshot const& published,
  std::vector<std::string> const& output_columns,
  std::optional<flowcsd::espresso_v1222_probe_filter> const& card_filter,
  int device_id);

/// How many of @p rows, which come from @p row_groups row groups, each of @p filters keeps.
/// @p filter_columns holds the position of the column of @p rows that each filter tests.
[[nodiscard]] join_filter_counts count_kept_rows(std::vector<gpu_join_filter> const& filters,
                                                 std::vector<std::size_t> const& filter_columns,
                                                 cudf::table_view const& rows,
                                                 std::size_t row_groups,
                                                 int device_id,
                                                 ::cuda::stream_ref stream,
                                                 rmm::device_async_resource_ref mr);

/// Adds up what the join filters of one scan keep. Its splits are read by several threads.
class join_filter_counter {
 public:
  /// The counts of @p filters so far. Other filters than the last time start at zero again.
  [[nodiscard]] join_filter_counts counts_of(std::vector<gpu_join_filter> const& filters);

  /// Add the rows in @p counts. Ignored if other filters are counted by now.
  void add(std::vector<gpu_join_filter> const& filters, join_filter_counts const& counts);

 private:
  std::mutex _mutex;
  std::vector<gpu_join_filter> _filters;
  join_filter_counts _counts;
};

/// The read that gets the keys of @p filter first and keeps the rows that pass it.
[[nodiscard]] flowcsd::espresso_v1222_key_first_read read_key_first(gpu_join_filter filter,
                                                                    int device_id);

}  // namespace sirius::op::scan
