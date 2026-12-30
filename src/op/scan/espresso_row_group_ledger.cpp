/**
 * @file espresso_row_group_ledger.cpp
 * @brief Implementation of espresso_row_group_ledger.
 */
#include "op/scan/espresso_row_group_ledger.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace sirius::op::scan {

namespace {

[[noreturn]] void ledger_fail(std::string const& message)
{
  throw std::runtime_error("[espresso_split_reader] " + message);
}

}  // namespace

void espresso_row_group_ledger::record_submitted(
  std::vector<ledger_file_slice> const& files,
  std::vector<std::uint32_t> const& card_row_group_counts)
{
  if (files.size() != card_row_group_counts.size()) {
    ledger_fail("submitted file count does not match card row-group count");
  }
  if (files.empty()) { return; }

  std::vector<submitted_row_group> added;
  for (std::size_t i = 0; i < files.size(); ++i) {
    for (auto const row_group : files[i].row_group_indices) {
      added.push_back({.file_index = _submitted_files.size() + i, .row_group = row_group});
    }
  }
  _submitted_files.reserve(_submitted_files.size() + files.size());
  _submitted_row_groups.reserve(_submitted_row_groups.size() + added.size());

  for (std::size_t i = 0; i < files.size(); ++i) {
    _submitted_files.push_back({files[i].file_path, card_row_group_counts[i]});
    _row_groups_left += card_row_group_counts[i];
  }
  _submitted_row_groups.insert(_submitted_row_groups.end(), added.begin(), added.end());
  ++_submissions_count;
}

void espresso_row_group_ledger::deduct_early_taken(split_share_state& share) noexcept
{
  std::size_t const deducted = std::min(share.row_groups_to_take, _row_groups_taken_early);
  share.row_groups_to_take -= deducted;
  _row_groups_taken_early -= deducted;
}

void espresso_row_group_ledger::claim_deferred(split_share_state& share,
                                               std::size_t unentered_splits) noexcept
{
  deduct_early_taken(share);
  if (_deferred_row_groups == 0) { return; }
  if (unentered_splits == 0) {
    share.row_groups_to_take += _deferred_row_groups;
    _deferred_row_groups = 0;
    return;
  }
  std::size_t const fair_share =
    (_deferred_row_groups + unentered_splits) / (unentered_splits + 1);
  share.row_groups_to_take += fair_share;
  _deferred_row_groups -= fair_share;
}

void espresso_row_group_ledger::defer_remaining_share(
  split_share_state& share,
  std::size_t unentered_splits,
  std::size_t max_deferred_per_waiting_split) noexcept
{
  deduct_early_taken(share);
  // claim_deferred() takes an equal part per waiting task, so this bound still holds after every
  // claim, and the last task finds at most max_deferred_per_waiting_split.
  std::size_t const most = unentered_splits * max_deferred_per_waiting_split;
  std::size_t const room = most > _deferred_row_groups ? most - _deferred_row_groups : 0;
  std::size_t const moved = std::min(share.row_groups_to_take, room);
  share.row_groups_to_take -= moved;
  _deferred_row_groups += moved;
}

void espresso_row_group_ledger::finish(split_share_state& share,
                                       std::vector<std::size_t> const& finished_indices)
{
  if (finished_indices.empty() || finished_indices.size() > _row_groups_left) {
    ledger_fail("the cards finished " + std::to_string(finished_indices.size()) +
                " row groups, but 1 to " + std::to_string(_row_groups_left) + " are left");
  }
  for (std::size_t const index : finished_indices) {
    if (index >= _submitted_row_groups.size()) {
      ledger_fail("finished row-group index " + std::to_string(index) + " is out of bounds");
    }
    auto& entry = _submitted_row_groups[index];
    auto& file  = _submitted_files[entry.file_index];
    if (entry.is_finished || file.row_groups_left == 0) {
      ledger_fail("the cards returned row group " + std::to_string(entry.row_group) + " of " +
                  file.path + ", which nobody waits for");
    }
    entry.is_finished = true;
    --file.row_groups_left;
    share.taken.push_back({file.path, {entry.row_group}});
  }

  std::size_t const from_own_share = std::min(finished_indices.size(), share.row_groups_to_take);
  share.row_groups_to_take -= from_own_share;
  std::size_t const beyond_own  = finished_indices.size() - from_own_share;
  std::size_t const from_defer  = std::min(beyond_own, _deferred_row_groups);
  _deferred_row_groups -= from_defer;
  _row_groups_taken_early += (beyond_own - from_defer);
  _row_groups_left -= finished_indices.size();
}

void espresso_row_group_ledger::reclaim_failed_attempt(
  split_share_state& share, std::vector<std::uint32_t> const& resubmitted_counts)
{
  if (resubmitted_counts.size() != share.taken.size() ||
      std::ranges::any_of(resubmitted_counts, [](std::uint32_t count) { return count != 1; })) {
    ledger_fail("the cards do not read a row group again that they have read");
  }
  share.row_groups_to_take += share.taken.size();
  share.taken.clear();
}

submission_mode espresso_row_group_ledger::next_submission_mode(
  bool current_share_is_submitted,
  bool has_unsubmitted_splits,
  bool starter_batch_submitted_this_turn) const noexcept
{
  if (!has_unsubmitted_splits && current_share_is_submitted) { return submission_mode::NONE; }
  if (_submissions_count == 0) { return submission_mode::INITIAL_BATCH; }
  if (starter_batch_submitted_this_turn && current_share_is_submitted && _row_groups_left > 0) {
    return submission_mode::NONE;
  }
  return submission_mode::ALL_REMAINING;
}

void espresso_row_group_ledger::close_flow() noexcept
{
  _submitted_files.clear();
  _submitted_row_groups.clear();
  _row_groups_left   = 0;
  _submissions_count = 0;
}

void espresso_row_group_ledger::reset() noexcept
{
  close_flow();
  _row_groups_taken_early = 0;
  _deferred_row_groups    = 0;
}

}  // namespace sirius::op::scan
