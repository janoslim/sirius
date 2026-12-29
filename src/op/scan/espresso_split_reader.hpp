/**
 * @file espresso_split_reader.hpp
 * @brief Reads one Parquet scan with the SmartSSD cards, on behalf of the tasks of its splits.
 *
 * A file lies on one SSD, and only the card of that SSD reads it. All cards work at the same time
 * only if they have the files of many splits at once. So the cards get all splits as soon as they
 * exist, and the task of a split does not wait for its own files: it takes as many row groups as
 * its split has, from whichever card sends them first. If the cards leave few of their rows, it
 * takes more, up to the size of a batch, and so many less are due from the tasks after it; the last
 * ones may get no row. Every split has a task, so all row groups are taken when the last task ends.
 *
 * Steps per split:
 *   1. Give the cards the splits that they do not have yet, with every condition and join filter
 *      that they can apply, and take row groups. One task at a time does this.
 *   2. Evaluate the conditions that the cards cannot, and bring the columns into output order.
 * A task that runs again after an error has lost its rows. It asks the cards for the same row
 * groups once more, as a scan without the cards reads its files again.
 *
 * The join filters that only the GPU has are applied by the dynamic filter operator behind the
 * scan, as without the cards. It learns from the first splits whether they are worth it. That works
 * because these are read at once: a key is read first only after some row groups were counted.
 * Which condition goes where is decided in espresso_scan_plan.hpp, and whether a join key is read
 * first in espresso_join_read_planner.hpp. parquet_scan_core is the only user.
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

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace sirius {
struct expression_query_caches;
}  // namespace sirius

namespace sirius::op::scan {

/// What the task of one split still gets from the cards. Only espresso_split_reader changes it.
struct espresso_split_share {
  std::vector<row_group_slice> slices;  ///< Of the split itself
  bool is_submitted              = false;
  std::size_t row_groups_to_take = 0;  ///< That are still due. Known once the split is submitted
  /// Taken by an attempt of the task, one entry per row group. If the task comes back, that attempt
  /// has failed and they have to be read again.
  std::vector<flowcsd::espresso_v1222_file_slice> taken;
};

/// The splits of a scan that the cards do not have yet. The scan manager adds them from its own
/// threads.
class espresso_waiting_splits {
 public:
  [[nodiscard]] std::shared_ptr<espresso_split_share> add(std::vector<row_group_slice> slices);
  /// Forgets those that have been submitted since the last call. Only for the task that has the
  /// turn, because no other changes a share.
  [[nodiscard]] std::vector<std::shared_ptr<espresso_split_share>> all();

 private:
  std::mutex _mutex;
  std::vector<std::shared_ptr<espresso_split_share>> _splits;
};

class espresso_split_reader {
 public:
  /// The row groups of a slice that a key range of a join filter leaves; none if it is empty.
  using row_groups_to_read_fn =
    std::function<std::vector<cudf::size_type>(row_group_slice const& slice)>;

  /// Throws if the cards cannot read the scan. @p table holds the conditions as the planner has
  /// pushed them down.
  espresso_split_reader(parquet_ingestible_table_info const& table,
                        parquet_source_kind source_kind);

  /// What the cards filter by, except for the join filters.
  [[nodiscard]] flowcsd::scan_row_conditions const& conditions() const { return _plan.conditions; }

  [[nodiscard]] std::shared_ptr<espresso_waiting_splits> const& waiting_splits() const
  {
    return _waiting;
  }

  /// Output rows for the task of @p share, final except for what the join filters may still let
  /// through. Nullopt if the cards had no row group to read so far, so their columns are unknown.
  [[nodiscard]] std::optional<owning_table_view> read(
    std::shared_ptr<espresso_split_share> const& share,
    row_groups_to_read_fn const& row_groups_to_read,
    ::cuda::stream_ref stream,
    cucascade::memory::memory_space const& mem_space,
    bool like_swar_fastpath,
    std::shared_ptr<expression_query_caches const> expression_caches,
    expression_query_policy policy);

 private:
  /// What a task holds while it alone talks to the cards.
  struct turn;

  [[nodiscard]] std::vector<std::unique_ptr<cudf::table>> take_rows(turn const& now);
  [[nodiscard]] std::vector<std::unique_ptr<cudf::table>> take_alone(
    turn const& now, std::vector<gpu_join_filter> const& candidates);
  [[nodiscard]] std::vector<std::unique_ptr<cudf::table>> take_share(turn const& now,
                                                                     bool submits_all);

  void submit(turn const& now, std::vector<std::shared_ptr<espresso_split_share>> const& splits);
  void submit_again(turn const& now);
  [[nodiscard]] std::vector<std::uint32_t> give_to_cards(
    turn const& now, std::vector<flowcsd::espresso_v1222_file_slice> const& files);
  void finish(espresso_split_share& share, std::vector<std::size_t> const& row_groups);
  void end_flow();

  [[nodiscard]] flowcsd::espresso_v1222_scan_request make_request(turn const& now);
  [[nodiscard]] std::optional<flowcsd::espresso_v1222_probe_filter> find_card_filter() const;
  [[nodiscard]] std::vector<gpu_join_filter> filters_to_read_first(
    std::optional<flowcsd::espresso_v1222_probe_filter> const& card_filter, int device_id) const;
  /// Null: read all columns at once.
  [[nodiscard]] std::optional<flowcsd::espresso_v1222_key_first_read> choose_key_to_read_first(
    row_group_slice const& first_slice,
    std::vector<gpu_join_filter> const& candidates,
    join_filter_counts const& counted,
    int device_id) const;

  espresso_scan_plan _plan;
  std::vector<std::string> _output_columns;
  std::shared_ptr<sirius::op::sirius_dynamic_filter_set> _join_filters;  ///< Null: no join
  std::size_t _batch_bytes;
  std::shared_ptr<espresso_waiting_splits> _waiting;
  join_filter_counter _counter;

  struct submitted_file {
    std::string path;
    std::uint32_t row_groups_left = 0;  ///< That the cards read and have not finished
  };
  struct submitted_row_group {
    std::size_t file        = 0;  ///< Position in _submitted_files
    std::uint32_t row_group = 0;
    bool is_finished        = false;
  };
  // One task at a time talks to the cards. This guards everything below.
  std::mutex _turn;
  std::unique_ptr<flowcsd::espresso_v1222_scan_flow> _flow;  ///< Null: the cards have nothing
  std::vector<submitted_file> _submitted_files;              ///< To _flow
  std::vector<submitted_row_group> _submitted_row_groups;    ///< To _flow, by their number there
  std::size_t _row_groups_left = 0;                          ///< Of all submitted files
  /// By tasks beyond their share. Together with _row_groups_left it is what is due from all tasks.
  std::size_t _row_groups_taken_early = 0;
  std::unique_ptr<cudf::table> _no_rows;  ///< The columns that the cards return, without a row
  // Splits that were read alone, because a join filter of the scan was still to come.
  std::size_t _splits_read_alone = 0;
  std::chrono::nanoseconds _time_alone{0};
};

}  // namespace sirius::op::scan
