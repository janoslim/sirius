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

#pragma once

// Card-interleaved split request planner and rolling FIFO GPU-landing split prefetcher (SRP / DIP).
//
// Purpose:
//   1. Hold the immutable scan configuration (`scan_state`) installed on a Sirius Parquet scan.
//   2. Build card-interleaved `RowGroupScanRequest`s and split identity keys (`SplitRequestPlanner`).
//   3. Schedule background `gpu_landing = true` head sessions for upcoming `readable_ahead` splits
//      (`RollingSplitPrefetcher`). Unlike a fixed-cap listener that drops splits past the initial
//      window, `RollingSplitPrefetcher` queues all upcoming splits in FIFO order and refills an
//      active head session immediately inside `adopt()` so inter-split CSD prefetch never starves
//      after the first 4 splits.
// Inputs : `scan_state`, Sirius `parquet_split_info` notifications, `GpuReceiveBufferManager`,
//          and `IGpuSessionBackend`.
// Output : Adopted `PrefetchedHead` sessions ready for `GpuSplitDecoder`.

#include "op/scan/espresso/espresso_admission.hpp"
#include "op/scan/espresso/espresso_gpu_receive.hpp"
#include "op/scan/espresso/espresso_interfaces.hpp"
#include "op/scan/parquet_scan_types.hpp"

#include <cudf/types.hpp>

#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace sirius::op::scan::espresso_scan {

/// Unique key of one Parquet row group across files: `(canonical_path, row_group_index)`.
using rg_key = std::pair<std::string, std::uint32_t>;

/// Structural identity of one Sirius split's slices: `[(file_index, row_group_indices), ...]`.
using split_identity = std::vector<std::pair<std::size_t, std::vector<cudf::size_type>>>;

/// Everything the pure-GPU decoder needs about one scan, fixed at install time.
struct scan_state {
  /// Table directory of the scan's files, for logs and telemetry labels.
  std::string label;
  /// Footers in the scan's file order (indexed by `row_group_slice::file_index`).
  std::vector<std::shared_ptr<slice_rt::ParquetFileMeta const>> files;
  /// Per-file, per-row-group card predicates (null entry = pruned by min/max statistics).
  PredicatePlan predicates;
  /// Page-index filters shared across row groups (null: read full column chunks).
  std::shared_ptr<std::vector<slice_rt::PageIndexFilter> const> page_filters;
  /// Parquet leaf index of each Sirius data column, in `scan_plan::data_columns` order.
  std::vector<std::uint32_t> projection_leaves;
  /// Expected cuDF data type for each data column, in the same order.
  std::vector<cudf::data_type> column_types;
  /// True iff every pushed SQL filter is applied exactly on the SmartSSD cards (no residual GPU recheck needed).
  bool filters_exact_on_cards = false;
};

/// Card-interleaved row-group requests of one split plus each row group's original output position.
struct PlannedSplitRequests {
  std::vector<slice_rt::RowGroupScanRequest> requests;
  std::map<rg_key, std::size_t> order;
  std::size_t planned_row_groups = 0;
};

/**
 * @brief Stateless builder of split identities and card-interleaved SmartSSD scan requests.
 */
class SplitRequestPlanner {
 public:
  /// Capture the exact `(file_index, row_group_indices)` fingerprint of a split.
  [[nodiscard]] static split_identity identity_of(std::span<row_group_slice const> slices);

  /// Extract every planned row group index from @p slices without dynamic-filter pruning.
  [[nodiscard]] static std::vector<std::vector<cudf::size_type>> planned_indices_of(
    std::span<row_group_slice const> slices);

  /// Interleave @p kept_row_groups proportionally across active SmartSSD cards so all 8 drives stay busy.
  [[nodiscard]] static PlannedSplitRequests build_interleaved(
    scan_state const& state,
    std::span<row_group_slice const> slices,
    std::vector<std::vector<cudf::size_type>> const& kept_row_groups);
};

/**
 * @brief Thread-safe rolling FIFO scheduler of background GPU-landing head sessions across a scan.
 */
class RollingSplitPrefetcher {
 public:
  /// Default head depth per SmartSSD card and live active head sessions across upcoming splits.
  static constexpr std::size_t k_default_head_rgs_per_card = 4;
  static constexpr std::size_t k_default_max_active_heads  = 4;

  struct PrefetchedHead {
    std::shared_ptr<IGpuRowGroupCursor> session;
    split_identity identity;
    std::set<rg_key> row_groups;
    std::uint64_t started_ns = 0;
  };

  RollingSplitPrefetcher(std::shared_ptr<scan_state const> state,
                         std::shared_ptr<GpuReceiveBufferManager> receive_buffers,
                         std::shared_ptr<IGpuSessionBackend> backend,
                         std::size_t max_active_heads  = k_default_max_active_heads,
                         std::size_t head_rgs_per_card = k_default_head_rgs_per_card);

  RollingSplitPrefetcher(RollingSplitPrefetcher const&)            = delete;
  RollingSplitPrefetcher& operator=(RollingSplitPrefetcher const&) = delete;
  ~RollingSplitPrefetcher();

  /// Queue an upcoming `readable_ahead` split and start background head sessions up to `_max_active_heads`.
  void on_split(parquet_split_info const& split, bool readable_ahead);

  /// Adopt a pre-started head session for @p split and immediately refill the next pending split's head.
  [[nodiscard]] std::optional<PrefetchedHead> adopt(scan_info const* split,
                                                    std::span<row_group_slice const> slices);

  /// Live background head sessions currently active (observability for unit tests).
  [[nodiscard]] std::size_t active_head_count() const;

  /// Upcoming splits queued waiting for an active prefetch slot (observability for unit tests).
  [[nodiscard]] std::size_t pending_split_count() const;

 private:
  struct PendingSplit {
    scan_info const* key = nullptr;
    split_identity identity;
    std::vector<slice_rt::RowGroupScanRequest> requests;
    std::set<rg_key> row_groups;
  };

  [[nodiscard]] std::optional<PendingSplit> build_head_snapshot(parquet_split_info const& split) const;
  [[nodiscard]] PrefetchedHead launch_head(PendingSplit&& pending) const;
  void refill_active();

  std::shared_ptr<scan_state const> _state;
  std::shared_ptr<GpuReceiveBufferManager> _receive_buffers;
  std::shared_ptr<IGpuSessionBackend> _backend;
  std::size_t _max_active_heads  = k_default_max_active_heads;
  std::size_t _head_rgs_per_card = k_default_head_rgs_per_card;

  mutable std::mutex _mutex;
  bool _destroyed = false;
  std::map<scan_info const*, PrefetchedHead> _active_heads;
  std::deque<PendingSplit> _pending_queue;
  std::set<scan_info const*> _pending_keys;
  std::set<scan_info const*> _launching_keys;
  std::set<scan_info const*> _adopted_while_launching;
};

}  // namespace sirius::op::scan::espresso_scan
