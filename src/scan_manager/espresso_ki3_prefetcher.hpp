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

/*
 * Two-stage compact-tile streaming prefetcher for Espresso Key Idea 3 ($ESPRESSO_CSD_KI3=1).
 *
 * Purpose:
 *   Keep all 8 SmartSSDs' NVMe -> FPGA -> XDMA pipelines continuously active across the entire query without stalling
 *   behind downstream GPU SQL operators (`HASH_GROUP_BY`, `HASH_JOIN`, `PARTITION`) and without stealing GPU VRAM on
 *   Spill-heavy queries (`Q17`, `Q21`):
 *     - Four background Stage-A producer threads match `GpuRuntime`'s 4 BAR1 staging slots and 4 BAR4 input slots per
 *       card, draining splits in deterministic scan execution order (`0 .. num_scans - 1`).
 *     - Producers execute Stage A ONLY (`NVMe -> FPGA -> XDMA -> IndexRecord prefix-sum`) and evacuate compact-tile
 *       slabs (`~37 MiB` mean, `~85 MiB` max — `5.4x` to `11.9x` smaller than unpacked `cudf::table`s):
 *         * Tier 1 (Device async pool, `<= 1408 MiB` (`1.375 GiB`, `MAX_DEVICE_EVAC_BYTES`) total and only while
 *           `gpu_space->get_available_memory() >= 6536 MiB` (`~6.38 GiB`, `GPU_TIER_MIN_AVAILABLE_BYTES`) and
 *           `!should_downgrade_memory()`): `~0.18 ms` D2D copy, `0 B` extra PCIe traffic.
 *         * Tier 2 (Reusable Pinned Host slab pool, `0 B` GPU VRAM): used automatically whenever Tier 1 cap is full or
 *           downstream SQL approaches memory pressure, keeping SmartSSDs running at full speed with zero extra Spill.
 *     - Stage B (`GPU Unpack` into `cudf::table`) runs just-in-time on the Sirius worker thread via a high-priority
 *       `UnpackContext` stream right when the split is consumed.
 *
 * Inputs:
 *   - Per-split `scan_operator_input` descriptors registered in deterministic `scan_order`.
 *   - `cucascade::memory::memory_space*` GPU pool queried for free memory headroom before Tier-1 evacuation.
 *
 * Outputs:
 *   - `espresso_claimed_staged_split` holding the evacuated compact-tile payload and an RAII-friendly budget releaser.
 *
 * Build:
 *   Compiled as part of `sirius_objects` (`src/scan_manager/CMakeLists.txt`).
 */

#include <cucascade/memory/memory_space.hpp>
#include <cuda_runtime_api.h>

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

namespace sirius::op::scan {
struct csd_ingestible_staged_split;
class scan_info;
class scan_operator_input;
class sirius_gpu_scan_operator;
}  // namespace sirius::op::scan

namespace sirius::scan_manager {

class espresso_ki3_prefetcher;

enum class espresso_prefetch_state : std::uint8_t {
  pending           = 0,  ///< Queued for Stage-A hardware scan; neither producer nor worker has claimed it
  producer_running  = 1,  ///< Background producer is executing Stage-A SmartSSD scan + compact-tile evacuation
  claimed_by_worker = 2,  ///< Worker claimed a still-pending split (or already consumed the ready compact slab)
  ready             = 3,  ///< Compact-tile slab evacuated and ready for Stage-B just-in-time GPU unpack
  aborted           = 4,  ///< Query teardown cancelled prefetch before consumption
  failed            = 5,  ///< Producer caught an exception (`error` is rethrown on consumption)
};

struct espresso_ki3_prefetch_slot {
  std::weak_ptr<espresso_ki3_prefetcher> owner;
  op::scan::sirius_gpu_scan_operator* scan_op = nullptr;
  std::shared_ptr<op::scan::scan_info> split_metadata;
  std::size_t estimated_bytes = 0;

  std::mutex mtx;
  std::condition_variable cv;
  espresso_prefetch_state state{espresso_prefetch_state::pending};
  std::unique_ptr<op::scan::csd_ingestible_staged_split> staged;
  std::size_t accounted_bytes  = 0;
  std::size_t device_bytes     = 0;
  std::size_t preunpacked_bytes = 0;
  bool is_preunpacked          = false;
  std::exception_ptr error;
};

struct espresso_claimed_staged_split {
  std::unique_ptr<op::scan::csd_ingestible_staged_split> staged;
  std::function<void()> release_budget;
};

class espresso_ki3_prefetcher : public std::enable_shared_from_this<espresso_ki3_prefetcher> {
 public:
  static constexpr std::size_t NUM_PRODUCERS                 = 4;               // matches 4 BAR1 staging + 4 BAR4 input slots
  static constexpr std::size_t MAX_INFLIGHT_AND_READY_SPLITS = 12;              // matched to 16 pre-allocated 160 MiB slabs (2.5 GiB)
  static constexpr std::size_t MAX_INFLIGHT_AND_READY_BYTES  = 1920ULL << 20;   // 1.875 GiB total compact-tile budget (12 x 160 MiB)
  static constexpr std::size_t MAX_DEVICE_EVAC_BYTES         = 1408ULL << 20;   // up to 1.375 GiB (1408 MiB) in cuCascade GDDR6
  static constexpr std::size_t GPU_TIER_MIN_AVAILABLE_BYTES  = 6536ULL << 20;   // >= 6.38 GiB (6536 MiB) free (~1.8 GiB above Spill wall)
  static constexpr std::size_t MAX_PREUNPACKED_SPLITS        = 2;               // bound ready unpacked tables so VRAM never spills
  static constexpr std::size_t MAX_PREUNPACKED_BYTES         = 896ULL << 20;    // <= 896 MiB pre-unpacked `cudf::table` headroom
  static constexpr std::size_t GPU_PREUNPACK_MIN_AVAILABLE_BYTES = 7680ULL << 20;  // >= 7.5 GiB free (~3 GiB above Spill wall)

  /// Allocate and start the four background Stage-A SmartSSD producer threads for a query with `num_scans` Parquet scans.
  [[nodiscard]] static std::shared_ptr<espresso_ki3_prefetcher> create(
    std::size_t num_scans, cucascade::memory::memory_space* gpu_space);

  ~espresso_ki3_prefetcher();

  espresso_ki3_prefetcher(espresso_ki3_prefetcher const&)            = delete;
  espresso_ki3_prefetcher& operator=(espresso_ki3_prefetcher const&) = delete;

  /// Enqueue a newly coalesced Parquet split on queue `scan_order` and attach its `csd_prefetch` slot handle to `input`.
  void register_split(std::size_t scan_order,
                      op::scan::sirius_gpu_scan_operator* scan_op,
                      op::scan::scan_operator_input& input);

  /// Mark scan source `scan_order` as fully enumerated so idle producers exit once all queues drain.
  void mark_source_closed(std::size_t scan_order) noexcept;

  /// Claim a ready compact-tile split for Stage-B worker unpack, or return `std::nullopt` if still `pending` so the
  /// worker runs synchronous `materialize_table` directly (`0%` deadlock possibility).
  [[nodiscard]] static std::optional<espresso_claimed_staged_split> consume_or_claim(
    espresso_ki3_prefetch_slot& slot);

  /// Stop all producer threads, release any unconsumed compact-tile slabs, and quiesce `GpuRuntime` async unpack streams.
  void stop() noexcept;

  [[nodiscard]] bool is_stopping() const noexcept
  {
    return _stopping.load(std::memory_order_acquire);
  }

  /// Return `accounted_bytes` (and `device_bytes` / pre-unpacked credits) to the prefetcher budget upon consumption.
  void release_slot_budget(std::size_t accounted_bytes,
                           std::size_t device_bytes,
                           bool was_preunpacked          = false,
                           std::size_t preunpacked_bytes = 0) noexcept;

  /// Replace a split's initial `old_bytes` estimate with its exact post-Stage-A `new_bytes` compact-tile byte count.
  void adjust_slot_budget(std::size_t old_bytes, std::size_t new_bytes, std::size_t device_bytes) noexcept;

 private:
  espresso_ki3_prefetcher(std::size_t num_scans, cucascade::memory::memory_space* gpu_space);
  void start_workers();
  void worker_loop(std::size_t producer_idx);
  [[nodiscard]] bool try_reserve_preunpack_slot() noexcept;
  void complete_preunpack_reservation(std::size_t old_slab_bytes,
                                      std::size_t old_device_bytes,
                                      std::size_t table_bytes) noexcept;
  void cancel_preunpack_reservation() noexcept;
  [[nodiscard]] std::shared_ptr<espresso_ki3_prefetch_slot> pop_next_admissible_slot(bool& out_allow_device);

  cucascade::memory::memory_space* _gpu_space = nullptr;
  std::atomic<bool> _stopping{false};

  std::mutex _mtx;
  std::condition_variable _cv;
  std::vector<std::deque<std::shared_ptr<espresso_ki3_prefetch_slot>>> _queues;
  std::vector<bool> _source_closed;
  std::vector<std::weak_ptr<espresso_ki3_prefetch_slot>> _all_slots;
  std::size_t _active_splits      = 0;
  std::size_t _active_bytes       = 0;
  std::size_t _device_bytes       = 0;
  std::size_t _preunpacked_splits = 0;
  std::size_t _preunpacked_bytes  = 0;

  std::vector<cudaStream_t> _unpack_streams;
  std::vector<std::thread> _workers;
};

}  // namespace sirius::scan_manager
