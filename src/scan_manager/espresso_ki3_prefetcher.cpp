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

/*
 * Implementation of `espresso_ki3_prefetcher` (`src/scan_manager/espresso_ki3_prefetcher.hpp`).
 *
 * Purpose:
 *   Drive four background Stage-A SmartSSD compact-tile scan producers under bounded byte/split credits, spilling
 *   compact slabs seamlessly from Tier-1 GDDR6 (`<= 1408 MiB` while `>= 6.38 GiB` free) to Tier-2 Pinned Host RAM.
 *
 * Inputs / Outputs:
 *   Consumes `espresso_ki3_prefetch_slot`s queued by `sirius_scan_manager` and produces `espresso_claimed_staged_split`s
 *   for `sirius_gpu_scan_operator::execute`.
 */

#include "scan_manager/espresso_ki3_prefetcher.hpp"

#include "espresso/csd_gpu_runtime.hpp"
#include "op/scan/parquet_gpu_ingestible.hpp"
#include "op/scan/sirius_gpu_scan_operator.hpp"
#include "op/scan/sirius_gpu_scan_operator_data.hpp"

#include <rmm/cuda_device.hpp>

#include <algorithm>
#include <chrono>
#include <utility>

namespace sirius::scan_manager {

namespace {
constexpr std::size_t MIN_ACCOUNTED_SPLIT_BYTES = 16ULL << 20;
constexpr std::size_t MAX_ACCOUNTED_SPLIT_BYTES = 160ULL << 20;
constexpr auto PRODUCER_POLL_INTERVAL           = std::chrono::milliseconds(1);

/// Estimate compact-tile bytes for admission control before Stage A runs.
std::size_t estimate_compact_split_bytes(op::scan::scan_operator_input const& input) noexcept
{
  // High-selectivity splits (`Q01`, `Q09`, `Q18`) emit ~64-88 MiB of compact tiles; `/ 4` tracks actual usage closely.
  std::size_t const uncompressed_est = input.get_estimated_size_in_bytes();
  return std::clamp(uncompressed_est / 4u, MIN_ACCOUNTED_SPLIT_BYTES, MAX_ACCOUNTED_SPLIT_BYTES);
}
}  // namespace

std::shared_ptr<espresso_ki3_prefetcher> espresso_ki3_prefetcher::create(
  std::size_t num_scans, cucascade::memory::memory_space* gpu_space)
{
  if (num_scans == 0 || gpu_space == nullptr) { return nullptr; }
  auto instance = std::shared_ptr<espresso_ki3_prefetcher>(new espresso_ki3_prefetcher(num_scans, gpu_space));
  instance->start_workers();
  return instance;
}

espresso_ki3_prefetcher::espresso_ki3_prefetcher(std::size_t num_scans,
                                                 cucascade::memory::memory_space* gpu_space)
  : _gpu_space(gpu_space), _queues(num_scans), _source_closed(num_scans, false)
{
}

espresso_ki3_prefetcher::~espresso_ki3_prefetcher() { stop(); }

void espresso_ki3_prefetcher::start_workers()
{
  rmm::cuda_set_device_raii device_guard{rmm::cuda_device_id{_gpu_space->get_device_id()}};
  _unpack_streams.resize(NUM_PRODUCERS, nullptr);
  for (std::size_t i = 0; i < NUM_PRODUCERS; ++i) {
    cudaStream_t stream = nullptr;
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess) {
      _unpack_streams[i] = stream;
    }
  }
  _workers.reserve(NUM_PRODUCERS);
  for (std::size_t i = 0; i < NUM_PRODUCERS; ++i) {
    _workers.emplace_back([this, i] { worker_loop(i); });
  }
}

void espresso_ki3_prefetcher::register_split(std::size_t scan_order,
                                             op::scan::sirius_gpu_scan_operator* scan_op,
                                             op::scan::scan_operator_input& input)
{
  if (scan_op == nullptr || !input.has_scan_metadata()) { return; }
  auto const* meta_ptr = std::get_if<std::shared_ptr<op::scan::scan_info>>(&input.materialization_info);
  if (meta_ptr == nullptr || *meta_ptr == nullptr) { return; }

  auto slot             = std::make_shared<espresso_ki3_prefetch_slot>();
  slot->owner           = weak_from_this();
  slot->scan_op         = scan_op;
  slot->split_metadata  = *meta_ptr;
  slot->estimated_bytes = estimate_compact_split_bytes(input);
  input.csd_prefetch    = slot;

  {
    std::lock_guard lk(_mtx);
    if (_stopping.load(std::memory_order_relaxed) || scan_order >= _queues.size()) { return; }
    _queues[scan_order].push_back(slot);
    _all_slots.push_back(slot);
  }
  _cv.notify_one();
}

void espresso_ki3_prefetcher::mark_source_closed(std::size_t scan_order) noexcept
{
  {
    std::lock_guard lk(_mtx);
    if (scan_order < _source_closed.size()) { _source_closed[scan_order] = true; }
  }
  _cv.notify_all();
}

void espresso_ki3_prefetcher::release_slot_budget(std::size_t accounted_bytes,
                                                  std::size_t device_bytes,
                                                  bool was_preunpacked,
                                                  std::size_t preunpacked_bytes) noexcept
{
  {
    std::lock_guard lk(_mtx);
    if (_active_splits > 0) { --_active_splits; }
    _active_bytes = (_active_bytes >= accounted_bytes) ? (_active_bytes - accounted_bytes) : 0;
    _device_bytes = (_device_bytes >= device_bytes) ? (_device_bytes - device_bytes) : 0;
    if (was_preunpacked && _preunpacked_splits > 0) { --_preunpacked_splits; }
    _preunpacked_bytes =
      (_preunpacked_bytes >= preunpacked_bytes) ? (_preunpacked_bytes - preunpacked_bytes) : 0;
  }
  _cv.notify_all();
}

void espresso_ki3_prefetcher::adjust_slot_budget(std::size_t old_bytes,
                                                 std::size_t new_bytes,
                                                 std::size_t device_bytes) noexcept
{
  std::lock_guard lk(_mtx);
  std::size_t const base = (_active_bytes >= old_bytes) ? (_active_bytes - old_bytes) : 0;
  _active_bytes          = base + new_bytes;
  _device_bytes += device_bytes;
}

bool espresso_ki3_prefetcher::try_reserve_preunpack_slot() noexcept
{
  std::lock_guard lk(_mtx);
  if (_stopping.load(std::memory_order_acquire)) { return false; }
  if (_preunpacked_splits >= MAX_PREUNPACKED_SPLITS || _preunpacked_bytes >= MAX_PREUNPACKED_BYTES) {
    return false;
  }
  if (_gpu_space->get_available_memory() < GPU_PREUNPACK_MIN_AVAILABLE_BYTES ||
      _gpu_space->should_downgrade_memory()) {
    return false;
  }
  _preunpacked_splits += 1;
  return true;
}

void espresso_ki3_prefetcher::complete_preunpack_reservation(std::size_t old_slab_bytes,
                                                             std::size_t old_device_bytes,
                                                             std::size_t table_bytes) noexcept
{
  {
    std::lock_guard lk(_mtx);
    // Compact-tile slab was already freed inside `unpack_csd_fpga_ki3`; transfer accounting to pre-unpacked table bytes
    // so subsequent Stage-A producers can continue filling compact slabs without starving behind ready tables.
    _active_bytes = (_active_bytes >= old_slab_bytes) ? (_active_bytes - old_slab_bytes) : 0;
    _device_bytes = (_device_bytes >= old_device_bytes) ? (_device_bytes - old_device_bytes) : 0;
    _preunpacked_bytes += table_bytes;
  }
  _cv.notify_all();
}

void espresso_ki3_prefetcher::cancel_preunpack_reservation() noexcept
{
  {
    std::lock_guard lk(_mtx);
    if (_preunpacked_splits > 0) { --_preunpacked_splits; }
  }
  _cv.notify_all();
}

/// Pop the next admissible split in scan-queue order, setting `out_allow_device` when Tier-1 GDDR6 has room.
std::shared_ptr<espresso_ki3_prefetch_slot> espresso_ki3_prefetcher::pop_next_admissible_slot(
  bool& out_allow_device)
{
  std::unique_lock lk(_mtx);
  while (!_stopping.load(std::memory_order_relaxed)) {
    // Always pop from the lowest-index non-empty scan queue (`0 .. N-1`) immediately without stalling behind a
    // temporarily empty earlier queue (`!_source_closed[q]`), so SmartSSDs keep scanning probe/next-table splits
    // continuously across multi-table join boundaries (`0 ms` inter-table idle gap).
    std::size_t non_empty_q = _queues.size();
    bool any_open_source    = false;
    for (std::size_t q = 0; q < _queues.size(); ++q) {
      if (!_source_closed[q]) { any_open_source = true; }
      if (non_empty_q == _queues.size() && !_queues[q].empty()) {
        non_empty_q = q;
      }
    }

    if (non_empty_q == _queues.size()) {
      if (!any_open_source) { return nullptr; }
      // Why `wait_for(1 ms)` instead of unbounded `wait`: downstream cuCascade operators free GPU memory asynchronously
      // without notifying `_cv`, and scan teardown / external cancellation paths may race with source-close transitions.
      _cv.wait_for(lk, PRODUCER_POLL_INTERVAL);
      continue;
    }

    auto const& front        = _queues[non_empty_q].front();
    std::size_t const est    = front->estimated_bytes;
    bool const has_slot_room = _active_splits < MAX_INFLIGHT_AND_READY_SPLITS;
    bool const has_byte_room = (_active_splits == 0) || (_active_bytes + est <= MAX_INFLIGHT_AND_READY_BYTES);
    if (!has_slot_room || !has_byte_room) {
      _cv.wait_for(lk, PRODUCER_POLL_INTERVAL);
      continue;
    }

    // Use Tier-1 GPU device buffer ONLY when <= 1408 MiB (`MAX_DEVICE_EVAC_BYTES`) is staged on device AND
    // >= 6536 MiB (`~6.38 GiB`, `GPU_TIER_MIN_AVAILABLE_BYTES`) remains free in `_gpu_space` (~1.8 GiB above Spill wall);
    // otherwise overflow to Tier-2 Pinned Host (`0 B` VRAM).
    out_allow_device =
      (_device_bytes + est <= MAX_DEVICE_EVAC_BYTES) &&
      (_gpu_space->get_available_memory() >= GPU_TIER_MIN_AVAILABLE_BYTES) &&
      !_gpu_space->should_downgrade_memory();

    auto slot = std::move(_queues[non_empty_q].front());
    _queues[non_empty_q].pop_front();
    _active_splits += 1;
    _active_bytes += est;
    return slot;
  }
  return nullptr;
}

/// Main loop for each Stage-A/B producer thread: run SmartSSD hardware scan + compact-tile evacuation, and when GPU
/// headroom is ample, overlap Stage-B GPU unpack on the producer's non-blocking stream behind downstream `GPU SQL`.
void espresso_ki3_prefetcher::worker_loop(std::size_t producer_idx)
{
  rmm::cuda_set_device_raii device_guard{rmm::cuda_device_id{_gpu_space->get_device_id()}};
  cudaStream_t const unpack_stream =
    (producer_idx < _unpack_streams.size()) ? _unpack_streams[producer_idx] : nullptr;

  while (!_stopping.load(std::memory_order_relaxed)) {
    bool allow_device = false;
    auto slot         = pop_next_admissible_slot(allow_device);
    if (!slot) { break; }

    std::size_t const est = slot->estimated_bytes;
    {
      std::lock_guard slk(slot->mtx);
      if (slot->state != espresso_prefetch_state::pending) {
        release_slot_budget(est, 0);
        continue;
      }
      slot->state           = espresso_prefetch_state::producer_running;
      slot->accounted_bytes = est;
      slot->device_bytes    = 0;
    }

    std::size_t actual            = est;
    std::size_t dev_used          = 0;
    bool did_preunpack            = false;
    std::size_t preunpacked_bytes = 0;
    bool adjusted                 = false;
    try {
      // Re-verify GPU memory headroom right before evacuation so concurrent SQL reservations never push Q17/Q21 to Spill.
      bool const still_allow_device =
        allow_device &&
        (_gpu_space->get_available_memory() >= GPU_TIER_MIN_AVAILABLE_BYTES) &&
        !_gpu_space->should_downgrade_memory();
      std::optional<rmm::device_async_resource_ref> dev_mr = std::nullopt;
      if (still_allow_device) { dev_mr = _gpu_space->get_default_allocator(); }
      auto staged = slot->scan_op->stage_csd_prefetch_split(*slot->split_metadata, still_allow_device, dev_mr);
      actual      = std::max<std::size_t>(1u, staged->total_slab_bytes());
      dev_used    = staged->gpu_slab_bytes();
      adjust_slot_budget(est, actual, dev_used);
      adjusted = true;

      // Overlap Stage-B GPU unpack asynchronously behind downstream `GPU SQL` whenever free VRAM is comfortably above
      // cuCascade's Spill threshold (`>= 7.5 GiB` free, at most 2 pre-unpacked splits in flight).
      if (unpack_stream != nullptr && !staged->all_slices_pruned && try_reserve_preunpack_slot()) {
        try {
          preunpacked_bytes =
            slot->scan_op->preunpack_csd_prefetch_split(*staged, *_gpu_space, ::cuda::stream_ref{unpack_stream});
          complete_preunpack_reservation(actual, dev_used, preunpacked_bytes);
          actual        = 0;
          dev_used      = 0;
          did_preunpack = true;
        } catch (...) {
          cancel_preunpack_reservation();
          throw;
        }
      }

      bool drop_now = false;
      {
        std::lock_guard slk(slot->mtx);
        slot->accounted_bytes   = actual;
        slot->device_bytes      = dev_used;
        slot->is_preunpacked    = did_preunpack;
        slot->preunpacked_bytes = preunpacked_bytes;
        if (_stopping.load(std::memory_order_acquire)) {
          slot->state = espresso_prefetch_state::aborted;
          drop_now    = true;
        } else {
          slot->staged = std::move(staged);
          slot->state  = espresso_prefetch_state::ready;
        }
        slot->cv.notify_all();
      }
      if (drop_now) {
        staged.reset();
        release_slot_budget(actual, dev_used, did_preunpack, preunpacked_bytes);
      }
    } catch (...) {
      auto err = std::current_exception();
      {
        std::lock_guard slk(slot->mtx);
        slot->error = err;
        slot->state = espresso_prefetch_state::failed;
        slot->cv.notify_all();
      }
      if (adjusted) {
        release_slot_budget(actual, dev_used, did_preunpack, preunpacked_bytes);
      } else {
        release_slot_budget(est, 0);
      }
    }
  }
}

std::optional<espresso_claimed_staged_split> espresso_ki3_prefetcher::consume_or_claim(
  espresso_ki3_prefetch_slot& slot)
{
  std::unique_ptr<op::scan::csd_ingestible_staged_split> staged;
  std::size_t accounted         = 0;
  std::size_t dev_bytes         = 0;
  bool was_preunpacked          = false;
  std::size_t preunpacked_bytes = 0;
  {
    std::unique_lock slk(slot.mtx);
    if (slot.state == espresso_prefetch_state::pending) {
      slot.state = espresso_prefetch_state::claimed_by_worker;
      return std::nullopt;
    }
    if (slot.state == espresso_prefetch_state::producer_running) {
      slot.cv.wait(slk, [&] { return slot.state != espresso_prefetch_state::producer_running; });
    }
    if (slot.state == espresso_prefetch_state::failed) {
      auto err   = slot.error;
      slot.state = espresso_prefetch_state::claimed_by_worker;
      slk.unlock();
      std::rethrow_exception(err);
    }
    if (slot.state != espresso_prefetch_state::ready || !slot.staged) {
      slot.state = espresso_prefetch_state::claimed_by_worker;
      return std::nullopt;
    }
    staged            = std::move(slot.staged);
    accounted         = slot.accounted_bytes;
    dev_bytes         = slot.device_bytes;
    was_preunpacked   = slot.is_preunpacked;
    preunpacked_bytes = slot.preunpacked_bytes;
    slot.state        = espresso_prefetch_state::claimed_by_worker;
  }

  std::weak_ptr<espresso_ki3_prefetcher> weak_owner = slot.owner;
  auto release_fn = [weak_owner, accounted, dev_bytes, was_preunpacked, preunpacked_bytes]() mutable {
    if (accounted == 0 && dev_bytes == 0 && !was_preunpacked && preunpacked_bytes == 0) { return; }
    if (auto owner = weak_owner.lock()) {
      owner->release_slot_budget(accounted, dev_bytes, was_preunpacked, preunpacked_bytes);
    }
    accounted         = 0;
    dev_bytes         = 0;
    was_preunpacked   = false;
    preunpacked_bytes = 0;
  };
  return espresso_claimed_staged_split{std::move(staged), std::move(release_fn)};
}

void espresso_ki3_prefetcher::stop() noexcept
{
  bool expected = false;
  if (!_stopping.compare_exchange_strong(expected, true)) { return; }
  _cv.notify_all();

  for (auto& worker : _workers) {
    if (worker.joinable()) { worker.join(); }
  }
  _workers.clear();

  std::vector<std::weak_ptr<espresso_ki3_prefetch_slot>> tracked;
  {
    std::lock_guard lk(_mtx);
    for (auto& q : _queues) { q.clear(); }
    tracked.swap(_all_slots);
    _active_splits      = 0;
    _active_bytes       = 0;
    _device_bytes       = 0;
    _preunpacked_splits = 0;
    _preunpacked_bytes  = 0;
  }

  for (auto& wp : tracked) {
    if (auto slot = wp.lock()) {
      std::lock_guard slk(slot->mtx);
      if (slot->staged) { slot->staged.reset(); }
      if (slot->state == espresso_prefetch_state::pending || slot->state == espresso_prefetch_state::ready) {
        slot->state = espresso_prefetch_state::aborted;
      }
      slot->cv.notify_all();
    }
  }

  for (cudaStream_t& stream : _unpack_streams) {
    if (stream != nullptr) {
      cudaStreamSynchronize(stream);
      cudaStreamDestroy(stream);
      stream = nullptr;
    }
  }
  _unpack_streams.clear();

  if (::espresso::csd::GpuRuntime::is_open()) {
    try {
      ::espresso::csd::GpuRuntime::get().quiesce_async_unpack();
    } catch (...) {
    }
  }
}

}  // namespace sirius::scan_manager
