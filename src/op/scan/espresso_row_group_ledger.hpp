/**
 * @file espresso_row_group_ledger.hpp
 * @brief Single-responsibility ledger of submitted, borrowed, finished, and retried row groups
 *        across concurrent tasks of one SmartSSD scan.
 *
 * Purpose: tasks of a scan share one card flow and may take more row groups than their own split
 *          share to fill a batch, or fail mid-task (e.g. on out-of-memory) and re-submit the row
 *          groups they took. Keeping this accounting in a pure value/state class lets every
 *          invariant be unit-tested without cards, files, or a GPU.
 * Invariant: sum(share.row_groups_to_take over all submitted splits) - row_groups_taken_early()
 *            == row_groups_left().
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace sirius::op::scan {

/// One file and the row groups requested from it, independent of CUDA/cuDF headers.
struct ledger_file_slice {
  std::string file_path;
  std::vector<std::uint32_t> row_group_indices;

  bool operator==(ledger_file_slice const&) const = default;
};

/// Accounting state of one split's share of row groups.
struct split_share_state {
  bool is_submitted              = false;
  std::size_t row_groups_to_take = 0;
  /// Row groups already taken by the current attempt of this split's task (1 row group per entry).
  std::vector<ledger_file_slice> taken{};
};

class espresso_row_group_ledger {
 public:
  /// Record newly submitted @p files and the @p card_row_group_counts accepted by the cards for
  /// each file. Throws if their sizes differ.
  void record_submitted(std::vector<ledger_file_slice> const& files,
                        std::vector<std::uint32_t> const& card_row_group_counts);

  /// Deduct from @p share any row groups that earlier tasks took beyond their own share.
  void deduct_early_taken(split_share_state& share) noexcept;

  /// Mark the global submission positions @p finished_indices as delivered to @p share. Throws if
  /// @p finished_indices is empty, out of range, exceeds row_groups_left(), or names an already
  /// finished row group.
  void finish(split_share_state& share, std::vector<std::size_t> const& finished_indices);

  /// Restore @p share after a failed task attempt re-submitted `share.taken`, given the
  /// @p resubmitted_counts returned by the cards. Throws unless every re-submitted entry had count 1.
  void reclaim_failed_attempt(split_share_state& share,
                              std::vector<std::uint32_t> const& resubmitted_counts);

  /// Close the current card flow once `row_groups_left() == 0`, clearing submitted file records
  /// while preserving `_row_groups_taken_early` for tasks whose shares were already borrowed.
  void close_flow() noexcept;

  /// Clear all state including `_row_groups_taken_early` when aborting a single-split solo flow.
  void reset() noexcept;

  /// Whether more splits should be submitted now to keep all cards fed without stalling `take()` on
  /// hundreds of file footers while BAR1 output slots fill up.
  [[nodiscard]] bool should_submit_more(bool current_share_is_submitted,
                                        bool has_unsubmitted_splits,
                                        std::size_t low_watermark_row_groups) const noexcept;

  [[nodiscard]] std::size_t row_groups_left() const noexcept { return _row_groups_left; }
  [[nodiscard]] std::size_t row_groups_taken_early() const noexcept
  {
    return _row_groups_taken_early;
  }

 private:
  struct submitted_file {
    std::string path;
    std::uint32_t row_groups_left = 0;
  };
  struct submitted_row_group {
    std::size_t file_index  = 0;
    std::uint32_t row_group = 0;
    bool is_finished        = false;
  };

  std::vector<submitted_file> _submitted_files;
  std::vector<submitted_row_group> _submitted_row_groups;
  std::size_t _row_groups_left        = 0;
  std::size_t _row_groups_taken_early = 0;
};

}  // namespace sirius::op::scan
