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

/// How many unsubmitted splits a task turn should hand to `ScanFlow::submit`.
enum class submission_mode : std::uint8_t {
  NONE,           ///< Do not submit now; drain arrived BAR1 slots immediately via `take()`
  INITIAL_BATCH,  ///< First submission of the flow: send bounded initial files (~32) to start cards
  ALL_REMAINING,  ///< Second (final) submission: send all remaining files in one batched GPU open
};

/// Accounting state of one split's share of row groups.
struct split_share_state {
  bool is_submitted              = false;
  bool has_entered_turn          = false;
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

  /// Claim deferred row groups for @p share; when @p unentered_splits == 0, claims all remaining
  /// deferred row groups so the final split drains the ledger completely.
  void claim_deferred(split_share_state& share, std::size_t unentered_splits) noexcept;

  /// Hand row groups that @p share still has to take to the tasks that have not begun, so that
  /// this task can return its first table without `cudf::concatenate`. At most
  /// @p max_deferred_per_waiting_split row groups per waiting task are ever handed on in total;
  /// what is over stays with @p share. So no task, the last one included, takes more than its own
  /// share plus that many row groups.
  void defer_remaining_share(split_share_state& share,
                             std::size_t unentered_splits,
                             std::size_t max_deferred_per_waiting_split) noexcept;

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

  /**
   * Decides whether this loop iteration submits the initial ~32-file starter batch, submits all
   * remaining files in one shot, or skips submission so `take()` runs immediately (at most 2
   * submissions per flow instead of dozens of mid-scan synchronous footer opens).
   * @p starter_batch_submitted_this_turn is true during the task turn that just issued
   * `INITIAL_BATCH`, preventing that first turn from immediately opening the rest while cards fill
   * BAR1 slots — unless the starter batch itself has already been completely drained.
   */
  [[nodiscard]] submission_mode next_submission_mode(
    bool current_share_is_submitted,
    bool has_unsubmitted_splits,
    bool starter_batch_submitted_this_turn) const noexcept;

  [[nodiscard]] std::size_t submissions_count() const noexcept { return _submissions_count; }

  [[nodiscard]] std::size_t row_groups_left() const noexcept { return _row_groups_left; }
  [[nodiscard]] std::size_t row_groups_taken_early() const noexcept
  {
    return _row_groups_taken_early;
  }
  [[nodiscard]] std::size_t deferred_row_groups() const noexcept { return _deferred_row_groups; }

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
  std::size_t _deferred_row_groups    = 0;
  std::size_t _submissions_count      = 0;
};

}  // namespace sirius::op::scan
