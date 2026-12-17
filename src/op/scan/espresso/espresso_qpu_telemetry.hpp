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

// Direct QPU bottleneck & Inter-Scan Gap telemetry bridge for Sirius + Espresso (v62).
//
// Purpose:
//   Forward Sirius GPU-side execution intervals (GPU unpack active per card, stock cuDF fallback scans, host runtime
//   plan/init, GPU relational operator execution, GPU memory reservation waits, dynamic filter publication, actual
//   downstream `task_stream` split consumption, and GPU-to-host CLOCK_MONOTONIC clock calibration) into
//   `espresso::slice_rt::SliceHostRuntime`'s process-wide `ProcessCardStateTracker`.
//   Strictly gated on `SIRIUS_ESPRESSO=1` and non-empty `ESPRESSO_SLICE_QPU_GAP_JSONL`: zero overhead when off.

#pragma once

#include <cuda/stream_ref>
#include <slice_host_runtime.hpp>

#include <cstdint>
#include <memory>
#include <span>
#include <string>

namespace sirius::op::scan::espresso_scan::qpu_telemetry {

/// True iff Espresso is enabled AND `ESPRESSO_SLICE_QPU_GAP_JSONL` is non-empty.
bool enabled() noexcept;

/// Current host `CLOCK_MONOTONIC` timestamp in nanoseconds (same clock as `ProcessCardStateTracker`).
std::uint64_t monotonic_now_ns() noexcept;

/// Record GPU `gpu_unpack` kernel activity for the distinct cards present in `row_groups`.
/// Returns a bitmask of cards marked active (pass to `note_gpu_unpack_end`).
std::uint32_t note_gpu_unpack_begin(
  std::span<std::shared_ptr<::espresso::slice_rt::GpuRowGroupResult> const> row_groups,
  std::uint64_t now_ns) noexcept;

/// End GPU `gpu_unpack` kernel activity for the cards in `card_mask`.
void note_gpu_unpack_end(std::uint32_t card_mask, std::uint64_t now_ns) noexcept;

/// Stash split BAR1 landing and GPU unpack completion stamps on the calling GPU executor thread; completed once
/// `gpu_pipeline_task::execute` finishes downstream relational operators and calls `stream.sync()`.
void note_gpu_split_unpacked(std::string const& scan_label,
                             std::uint64_t split_id,
                             std::uint64_t d2h_bar1_end_ns,
                             std::uint64_t gpu_unpack_end_ns);

/// Finalize any stashed split consumption records after `gpu_pipeline_task::execute`'s `stream.sync()`.
void complete_pending_gpu_splits_after_stream_sync(std::uint64_t consumed_ns);

/// Clear stashed split consumption records on task exception without emitting bogus stamps.
void clear_pending_gpu_splits() noexcept;

/// Record a host-bracketed engine interval (`HOST_RUNTIME_PLAN_INIT`, `QPU_RELATIONAL_OPERATOR`, etc.).
void record_engine_interval(::espresso::slice_rt::EngineIntervalKind kind,
                            std::string const& detail,
                            std::uint64_t start_ns,
                            std::uint64_t end_ns);

/// Enqueue a lightweight `cudaLaunchHostFunc` on `stream` that records `[start_ns, gpu_stream_done_ns)` when the GPU
/// work enqueued before this call finishes on `stream`. Safe because every pipeline task calls `stream.sync()`.
void record_stream_interval_on_done(::cuda::stream_ref stream,
                                    ::espresso::slice_rt::EngineIntervalKind kind,
                                    std::string detail,
                                    std::uint64_t start_ns);

/// RAII query-lifetime scope owned by `sirius_engine::execute()`: calibrates CUDA event time against host
/// `CLOCK_MONOTONIC` at query start/end and flushes `ESPRESSO_SLICE_QPU_GAP_JSONL` after all tasks retire.
class ScopedQueryTelemetry {
 public:
  explicit ScopedQueryTelemetry(std::string query_label);
  ~ScopedQueryTelemetry();

  ScopedQueryTelemetry(ScopedQueryTelemetry const&)            = delete;
  ScopedQueryTelemetry& operator=(ScopedQueryTelemetry const&) = delete;

 private:
  bool _active = false;
  std::string _query_label;
  std::uint64_t _query_start_ns = 0u;
  std::uint64_t _cal_host_start_ns = 0u;
  void* _cal_stream = nullptr;  // cudaStream_t (opaque to keep CUDA runtime headers out of non-CUDA TUs)
  void* _ev_start   = nullptr;  // cudaEvent_t
  void* _ev_end     = nullptr;  // cudaEvent_t
};

}  // namespace sirius::op::scan::espresso_scan::qpu_telemetry
