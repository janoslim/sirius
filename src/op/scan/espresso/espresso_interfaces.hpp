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

// Narrow runtime interfaces for Sirius's pure-GPU Espresso scan path (ISP / DIP).
//
// Purpose:
//   Decouple high-level Espresso scan components (`GpuReceiveBufferManager`, `RollingSplitPrefetcher`,
//   `GpuSplitDecoder`, `OverlapTimelineRecorder`) from the `SliceHostRuntime` singleton so production
//   SmartSSD sessions and card-free GPU unit-test fakes satisfy the exact same narrow contracts.
// Inputs : `espresso::slice_rt` request, option, result, and telemetry types.
// Output : Abstract interfaces (`IGpuReceiveRegistrar`, `IGpuRowGroupCursor`, `IGpuSessionBackend`)
//          and factory functions wiring the production `SliceHostRuntime` adapters.

#include <slice_host_runtime.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace sirius::op::scan::espresso_scan {

namespace slice_rt = ::espresso::slice_rt;

/**
 * @brief Narrow registration sink for per-card physical GPU BAR1 receive arenas.
 *
 * Why separate from `IGpuSessionBackend`: `GpuReceiveBufferManager` only registers BAR1 buffers
 * and must not depend on session lifecycle or telemetry APIs (Interface Segregation Principle).
 */
class IGpuReceiveRegistrar {
 public:
  virtual ~IGpuReceiveRegistrar() = default;

  /// Register one 64 KiB-aligned GPU receive arena for SmartSSD card @p card_index before open.
  virtual void register_gpu_receive_buffer(std::uint32_t card_index,
                                           slice_rt::GpuReceiveBufferSpec const& buffer) = 0;
};

/**
 * @brief Stream cursor yielding GPU-landed logical row groups from one SmartSSD scan session.
 */
class IGpuRowGroupCursor {
 public:
  virtual ~IGpuRowGroupCursor() = default;

  /// Block until the next GPU-landed row group (or EOF) is ready on this session.
  [[nodiscard]] virtual slice_rt::GpuScanWork next_gpu_row_group() = 0;

  /// Non-blocking poll for an already-landed row group (returns `std::nullopt` if none ready).
  [[nodiscard]] virtual std::optional<slice_rt::GpuScanWork> try_next_gpu_row_group() = 0;

  /// Cancel pending card work and wake any waiting consumer promptly.
  virtual void cancel() = 0;

  /// Aggregated hardware stage statistics collected across completed row groups of this session.
  [[nodiscard]] virtual slice_rt::RowGroupScanStats aggregated_stats() const = 0;

  /// Scan-ahead promotion and background-wave counters for prefetch telemetry.
  [[nodiscard]] virtual slice_rt::ScanAheadStats scan_ahead_stats() const = 0;
};

/**
 * @brief Session factory and runtime telemetry sink for pure-GPU SmartSSD scans.
 */
class IGpuSessionBackend {
 public:
  virtual ~IGpuSessionBackend() = default;

  /// Open a scan session executing @p requests under @p options (must land on GPU).
  [[nodiscard]] virtual std::shared_ptr<IGpuRowGroupCursor> open_session(
    std::vector<slice_rt::RowGroupScanRequest> requests,
    slice_rt::ScanSessionOptions const& options) = 0;

  /// Forward one completed session's aggregated hardware counters to runtime telemetry JSONL.
  virtual void record_scan_telemetry(std::string const& label,
                                     slice_rt::RowGroupScanStats const& stats,
                                     double wall_seconds,
                                     std::size_t scanned_row_groups,
                                     std::size_t planned_row_groups,
                                     slice_rt::ScanAheadStats const* scan_ahead) = 0;
};

/// Production `IGpuReceiveRegistrar` backed by `SliceHostRuntime::shared_instance()`.
[[nodiscard]] std::shared_ptr<IGpuReceiveRegistrar> make_runtime_receive_registrar();

/// Production `IGpuSessionBackend` backed by `SliceHostRuntime::shared_instance()`.
[[nodiscard]] std::shared_ptr<IGpuSessionBackend> make_runtime_session_backend();

}  // namespace sirius::op::scan::espresso_scan
