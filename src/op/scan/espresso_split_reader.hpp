/**
 * @file espresso_split_reader.hpp
 * @brief Reads the splits of one Parquet scan with the SmartSSD cards.
 *
 * Steps per split:
 *   1. Ask the cards for the row groups, with every condition and join filter that they can apply.
 *   2. Evaluate the conditions that they cannot, and bring the columns into output order.
 * The join filters that only the GPU has are applied by the dynamic filter operator behind the
 * scan, as without the cards. It learns from the first splits whether they are worth it. That works
 * because these are read at once: a key is read first only after some row groups were counted.
 * Which condition goes where is decided in espresso_scan_plan.hpp, and whether a join key is read
 * first in espresso_join_read_planner.hpp. parquet_scan_core is the only user; it also limits the
 * size of a split with split_is_full_for_the_cards.
 */
#pragma once

#include "expression_evaluator/query_policy.hpp"
#include "flowcsd/espresso_scan_request.hpp"
#include "op/scan/espresso_gpu_join_filters.hpp"
#include "op/scan/espresso_scan_plan.hpp"
#include "op/scan/owning_table_view.hpp"
#include "op/scan/parquet_scan_types.hpp"

#include <cuda/stream>

#include <cucascade/memory/memory_space.hpp>

#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace sirius {
struct expression_query_caches;
}  // namespace sirius

namespace sirius::op::scan {

/// Whether a split must end before its next row group, because the cards should not get more in one
/// request. @p slices and @p open_row_groups are what the split has so far; @p working_bytes is the
/// GPU memory for decoding it together with the next row group. Always false if the cards are off.
[[nodiscard]] bool split_is_full_for_the_cards(std::span<row_group_slice const> slices,
                                               std::size_t open_row_groups,
                                               std::size_t working_bytes);

class espresso_split_reader {
 public:
  /// Throws if the cards cannot read the scan. @p table holds the conditions as the planner has
  /// pushed them down.
  espresso_split_reader(parquet_ingestible_table_info const& table,
                        parquet_source_kind source_kind);

  /// The output rows of @p files, the part of @p split to read, final except for what the join
  /// filters may still let through. There is at least one row group.
  [[nodiscard]] owning_table_view read(
    parquet_split_info const& split,
    std::vector<flowcsd::espresso_v1222_file_slice> files,
    ::cuda::stream_ref stream,
    cucascade::memory::memory_space const& mem_space,
    bool like_swar_fastpath,
    std::shared_ptr<expression_query_caches const> expression_caches,
    expression_query_policy policy);

 private:
  [[nodiscard]] std::vector<gpu_join_filter> filters_to_read_first(
    std::optional<flowcsd::espresso_v1222_probe_filter> const& card_filter, int device_id) const;
  /// Null: read all columns at once.
  [[nodiscard]] std::optional<flowcsd::espresso_v1222_key_first_read> choose_key_to_read_first(
    parquet_split_info const& split,
    std::vector<gpu_join_filter> const& candidates,
    join_filter_counts const& counted,
    int device_id) const;

  espresso_scan_plan _plan;
  std::vector<std::string> _output_columns;
  std::shared_ptr<sirius::op::sirius_dynamic_filter_set> _join_filters;  ///< Null: no join
  join_filter_counter _counter;
};

}  // namespace sirius::op::scan
