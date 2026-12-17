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

// Per-split CSD-GPU overlap telemetry recorder and JSONL writer (SRP).
//
// Purpose:
//   Collect hardware Stage 1-3 timings, host CSD wait times, GPU unpack kernel durations, and
//   prefetch promotion statistics for one decoded split, forward session counters to
//   `IGpuSessionBackend::record_scan_telemetry`, and append one JSONL line when
//   `SIRIUS_ESPRESSO_TIMELINE_JSONL` is configured.
// Inputs : Split metadata, accepted `GpuRowGroupResult` stats, micro-batch GPU timings, sessions.
// Output : Runtime telemetry JSONL entries and optional overlap timeline JSONL records.

#include "op/scan/espresso/espresso_interfaces.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>

namespace sirius::op::scan::espresso_scan {

/**
 * @brief Accumulates CSD-GPU overlap metrics for one Sirius split and serializes telemetry.
 */
class OverlapTimelineRecorder {
 public:
  static constexpr char k_timeline_env[] = "SIRIUS_ESPRESSO_TIMELINE_JSONL";

  /// Host `CLOCK_MONOTONIC` timestamp in nanoseconds matching `SliceHostRuntime` card timelines.
  [[nodiscard]] static std::uint64_t now_ns();

  OverlapTimelineRecorder(std::string label,
                          std::uintptr_t split_id,
                          std::size_t planned_row_groups,
                          std::size_t requested_row_groups);

  /// Mark when the foreground GPU-landing session was submitted.
  void note_foreground_submit(std::uint64_t timestamp_ns) noexcept { _foreground_ns = timestamp_ns; }

  /// Record how many row groups were covered by an adopted prefetch head and when that head started.
  void note_head_adopted(std::size_t head_row_groups, std::uint64_t head_started_ns) noexcept
  {
    _head_adopted    = true;
    _head_row_groups = head_row_groups;
    _head_started_ns = head_started_ns;
  }

  /// Record a row group dropped because a dynamic filter pruned it after the prefetch head started.
  void note_head_unrequested() noexcept { ++_head_unrequested; }

  /// Record blocking wait time spent inside `IGpuRowGroupCursor::next_gpu_row_group()`.
  void add_csd_wait_ns(std::uint64_t wait_ns) noexcept { _csd_wait_ns += wait_ns; }

  /// Record arrival timestamp and per-card hardware timings for one accepted `GpuRowGroupResult`.
  void record_row_group(slice_rt::GpuRowGroupResult const& row_group, std::uint64_t recv_ns) noexcept;

  /// Record one completed GPU micro-batch unpack's row-group count and CUDA kernel timings.
  void record_microbatch(std::size_t row_groups, float decode_ms, float strings_ms) noexcept;

  /// Emit runtime telemetry for @p sessions and write one JSONL overlap line if enabled.
  void finish_and_emit(IGpuSessionBackend& backend,
                       std::span<std::shared_ptr<IGpuRowGroupCursor> const> sessions,
                       std::size_t output_rows,
                       float gpu_concat_ms) const;

 private:
  struct PerCardProfile {
    std::uint64_t rgs           = 0;
    std::uint64_t ssd_ns        = 0;
    std::uint64_t fpga_ns       = 0;
    std::uint64_t xdma_gpu_ns   = 0;
    std::uint64_t emitted_bytes = 0;
  };

  static void append_timeline_line(std::string const& line);

  std::string _label;
  std::uintptr_t _split_id          = 0;
  std::size_t _planned_row_groups   = 0;
  std::size_t _requested_row_groups = 0;
  std::uint64_t _start_ns           = 0;
  std::uint64_t _foreground_ns      = 0;
  std::uint64_t _first_ns           = 0;
  std::uint64_t _last_ns            = 0;
  std::uint64_t _csd_wait_ns        = 0;
  std::uint64_t _gpu_receive_wait_ns = 0;
  double _gpu_unpack_decode_ms      = 0.0;
  double _gpu_unpack_strings_ms     = 0.0;
  std::size_t _microbatches         = 0;
  std::size_t _rgs_unpacked         = 0;
  bool _head_adopted                = false;
  std::size_t _head_row_groups      = 0;
  std::uint64_t _head_started_ns    = 0;
  std::size_t _head_unrequested     = 0;
  std::array<PerCardProfile, slice_rt::NUM_SMARTSSD_CARDS> _cards{};
};

}  // namespace sirius::op::scan::espresso_scan
