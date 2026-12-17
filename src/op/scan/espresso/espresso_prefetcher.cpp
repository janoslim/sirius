/*
 * Copyright 2026, Sirius Contributors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// Card-interleaved split request planner and rolling FIFO prefetcher implementation (see espresso_prefetcher.hpp).

#include "op/scan/espresso/espresso_prefetcher.hpp"

#include "op/scan/espresso/espresso_timeline.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <utility>

namespace sirius::op::scan::espresso_scan {

// ── SplitRequestPlanner ─────────────────────────────────────────────────────────────────────────

split_identity SplitRequestPlanner::identity_of(std::span<row_group_slice const> slices)
{
  split_identity id;
  id.reserve(slices.size());
  for (auto const& slice : slices) {
    id.emplace_back(slice.file_index, slice.row_group_indices);
  }
  return id;
}

std::vector<std::vector<cudf::size_type>> SplitRequestPlanner::planned_indices_of(
  std::span<row_group_slice const> slices)
{
  std::vector<std::vector<cudf::size_type>> planned;
  planned.reserve(slices.size());
  for (auto const& slice : slices) {
    planned.push_back(slice.row_group_indices);
  }
  return planned;
}

PlannedSplitRequests SplitRequestPlanner::build_interleaved(
  scan_state const& state,
  std::span<row_group_slice const> slices,
  std::vector<std::vector<cudf::size_type>> const& kept_row_groups)
{
  PlannedSplitRequests out;
  std::array<std::vector<slice_rt::RowGroupScanRequest>, slice_rt::NUM_SMARTSSD_CARDS> per_card;

  // Step 1: gather surviving (unpruned) row-group requests grouped by owning SmartSSD card.
  for (std::size_t i = 0; i < slices.size(); ++i) {
    auto const& slice = slices[i];
    out.planned_row_groups += slice.row_group_indices.size();
    if (slice.file_index >= state.files.size() || state.files[slice.file_index]->original_path != slice.file_path) {
      throw std::logic_error("Espresso: split file " + slice.file_path + " is not file " +
                             std::to_string(slice.file_index) + " of the scan");
    }
    auto const& file = state.files[slice.file_index];
    for (auto const row_group : kept_row_groups[i]) {
      auto const& predicates = state.predicates[slice.file_index].at(static_cast<std::size_t>(row_group));
      if (!predicates) { continue; }  // pruned by min/max statistics
      slice_rt::RowGroupScanRequest request;
      request.file_meta               = file;
      request.rg_idx                  = static_cast<std::uint32_t>(row_group);
      request.predicates              = *predicates;
      request.projection_leaf_indices = state.projection_leaves;
      request.page_filters            = state.page_filters;
      rg_key const key{file->canonical_path, request.rg_idx};
      out.order.emplace(key, out.order.size());
      per_card.at(file->card_index).push_back(std::move(request));
    }
  }

  // Step 2: interleave requests proportionally by card queue length so all cards finish together.
  std::size_t total = 0;
  for (auto const& queue : per_card) { total += queue.size(); }
  out.requests.reserve(total);
  std::array<std::size_t, slice_rt::NUM_SMARTSSD_CARDS> taken{};
  while (out.requests.size() < total) {
    std::size_t best = slice_rt::NUM_SMARTSSD_CARDS;
    for (std::size_t card = 0; card < per_card.size(); ++card) {
      if (taken[card] >= per_card[card].size()) { continue; }
      if (best == slice_rt::NUM_SMARTSSD_CARDS ||
          taken[card] * per_card[best].size() < taken[best] * per_card[card].size()) {
        best = card;
      }
    }
    out.requests.push_back(std::move(per_card[best][taken[best]++]));
  }
  return out;
}

// ── RollingSplitPrefetcher ──────────────────────────────────────────────────────────────────────

RollingSplitPrefetcher::RollingSplitPrefetcher(std::shared_ptr<scan_state const> state,
                                               std::shared_ptr<GpuReceiveBufferManager> receive_buffers,
                                               std::shared_ptr<IGpuSessionBackend> backend,
                                               std::size_t max_active_heads,
                                               std::size_t head_rgs_per_card)
  : _state(std::move(state)),
    _receive_buffers(std::move(receive_buffers)),
    _backend(std::move(backend)),
    _max_active_heads(max_active_heads),
    _head_rgs_per_card(head_rgs_per_card)
{
  if (!_state || !_receive_buffers || !_backend) {
    throw std::invalid_argument("Espresso prefetcher: state, receive buffer manager, and backend must not be null");
  }
}

RollingSplitPrefetcher::~RollingSplitPrefetcher()
{
  std::map<scan_info const*, PrefetchedHead> to_cancel;
  {
    std::lock_guard lock(_mutex);
    _destroyed = true;
    _pending_queue.clear();
    _pending_keys.clear();
    to_cancel = std::move(_active_heads);
    _active_heads.clear();
  }
  for (auto& [key, started] : to_cancel) {
    if (started.session) { started.session->cancel(); }
  }
}

std::optional<RollingSplitPrefetcher::PendingSplit> RollingSplitPrefetcher::build_head_snapshot(
  parquet_split_info const& split) const
{
  auto all = SplitRequestPlanner::build_interleaved(
    *_state, split.rg_slices, SplitRequestPlanner::planned_indices_of(split.rg_slices));
  std::array<std::size_t, slice_rt::NUM_SMARTSSD_CARDS> per_card{};
  PendingSplit pending;
  pending.key      = static_cast<scan_info const*>(&split);
  pending.identity = SplitRequestPlanner::identity_of(split.rg_slices);

  for (auto& request : all.requests) {
    auto const card = request.file_meta->card_index;
    if (per_card.at(card) >= _head_rgs_per_card) { continue; }
    ++per_card[card];
    pending.row_groups.emplace(request.file_meta->canonical_path, request.rg_idx);
    pending.requests.push_back(std::move(request));
  }
  if (pending.requests.empty()) { return std::nullopt; }
  return pending;
}

RollingSplitPrefetcher::PrefetchedHead RollingSplitPrefetcher::launch_head(PendingSplit&& pending) const
{
  static_cast<void>(_receive_buffers->ensure_registered_for(pending.requests));
  slice_rt::ScanSessionOptions options;
  options.preserve_string_dict  = false;
  options.preserve_numeric_dict = false;
  options.session_class         = slice_rt::ScanSessionClass::BACKGROUND;
  options.allow_materialize     = false;
  options.gpu_landing           = true;
  options.scan_ahead_reason     = "sirius gpu-landing split head prefetch";

  PrefetchedHead started;
  started.identity   = std::move(pending.identity);
  started.row_groups = std::move(pending.row_groups);
  started.started_ns = OverlapTimelineRecorder::now_ns();
  started.session    = _backend->open_session(std::move(pending.requests), options);
  return started;
}

void RollingSplitPrefetcher::refill_active()
{
  while (true) {
    PendingSplit next;
    {
      std::lock_guard lock(_mutex);
      if (_destroyed || _max_active_heads == 0 ||
          _active_heads.size() + _launching_keys.size() >= _max_active_heads || _pending_queue.empty()) {
        return;
      }
      next = std::move(_pending_queue.front());
      _pending_queue.pop_front();
      _pending_keys.erase(next.key);
      _launching_keys.insert(next.key);
    }

    // Launch BAR1 registration and background GPU-landing session outside `_mutex` so `adopt()` never stalls.
    std::optional<PrefetchedHead> started;
    try {
      started = launch_head(std::move(next));
    } catch (...) {
      std::lock_guard lock(_mutex);
      _launching_keys.erase(next.key);
      _adopted_while_launching.erase(next.key);
      throw;
    }

    bool cancel_orphan = false;
    {
      std::lock_guard lock(_mutex);
      _launching_keys.erase(next.key);
      if (_destroyed || _adopted_while_launching.erase(next.key) > 0) {
        cancel_orphan = true;
      } else if (started) {
        _active_heads.emplace(next.key, std::move(*started));
      }
    }
    if (cancel_orphan && started && started->session) { started->session->cancel(); }
  }
}

void RollingSplitPrefetcher::on_split(parquet_split_info const& split, bool readable_ahead)
{
  if (!readable_ahead || _max_active_heads == 0) { return; }
  auto const* key = static_cast<scan_info const*>(&split);

  auto snapshot = build_head_snapshot(split);
  if (!snapshot) { return; }

  {
    std::lock_guard lock(_mutex);
    if (_destroyed || _active_heads.contains(key) || _pending_keys.contains(key) || _launching_keys.contains(key)) {
      return;
    }
    _pending_keys.insert(key);
    _pending_queue.push_back(std::move(*snapshot));
  }
  refill_active();
}

std::optional<RollingSplitPrefetcher::PrefetchedHead> RollingSplitPrefetcher::adopt(
  scan_info const* split,
  std::span<row_group_slice const> slices)
{
  std::optional<PrefetchedHead> adopted;
  {
    std::lock_guard lock(_mutex);
    auto const found = _active_heads.find(split);
    if (found != _active_heads.end()) {
      adopted = std::move(found->second);
      _active_heads.erase(found);
    } else if (_pending_keys.erase(split) > 0) {
      // Sirius reached this split before it was promoted out of the pending FIFO; remove so it is not started late.
      std::erase_if(_pending_queue, [split](PendingSplit const& entry) { return entry.key == split; });
    } else if (_launching_keys.contains(split)) {
      // Another thread is launching this split's head right now; mark it so that thread cancels the orphan.
      _adopted_while_launching.insert(split);
    }
  }

  // Refill immediately so upcoming splits behind @p split begin background CSD prefetch without starving.
  refill_active();

  if (adopted && adopted->identity != SplitRequestPlanner::identity_of(slices)) {
    if (adopted->session) { adopted->session->cancel(); }
    return std::nullopt;
  }
  return adopted;
}

std::size_t RollingSplitPrefetcher::active_head_count() const
{
  std::lock_guard lock(_mutex);
  return _active_heads.size();
}

std::size_t RollingSplitPrefetcher::pending_split_count() const
{
  std::lock_guard lock(_mutex);
  return _pending_queue.size();
}

}  // namespace sirius::op::scan::espresso_scan
