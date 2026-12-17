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

// Pure-GPU direct-landing + GPU-unpack Espresso replacement decoder for Sirius Parquet scans (SRP / DIP).
//
// Purpose:
//   Orchestrate one Sirius `prepared_split` by composing `GpuReceiveBufferManager` (physical BAR1
//   `cudaMalloc`), `RollingSplitPrefetcher` (inter-split background GPU-landing heads),
//   `IGpuSessionBackend` (SmartSSD sessions), `GpuMicrobatchUnpacker` (dedicated non-blocking
//   `unpack_stream` + `gpu_unpack::unpacker`), and `OverlapTimelineRecorder`. Host DRAM payload
//   landing and host CPU unpacking are explicitly refused at runtime.
// Inputs : `scan_state`, optional dynamic-filter `parquet_gpu_ingestible`, and injected dependencies.
// Output : `GpuSplitDecoder` class and Sirius `decode_fn` / `split_listener` factories.

#include "op/scan/espresso/espresso_columns.hpp"
#include "op/scan/espresso/espresso_gpu_receive.hpp"
#include "op/scan/espresso/espresso_interfaces.hpp"
#include "op/scan/espresso/espresso_prefetcher.hpp"
#include "op/scan/parquet_scan_types.hpp"
#include "op/scan/shared_materializer.hpp"

#include <rmm/resource_ref.hpp>

#include <cuda/stream_ref>

#include <cstddef>
#include <memory>

namespace sirius::op::scan {
class parquet_gpu_ingestible;
}

namespace sirius::op::scan::espresso_scan {

/**
 * @brief Pure-GPU split decoder orchestrating CSD GPU-landing sessions and `gpu_unpack` micro-batches.
 */
class GpuSplitDecoder {
 public:
  /// Maximum ready row groups coalesced into one `gpu_unpack` micro-batch launch (one wave across 8 cards).
  static constexpr std::size_t k_max_microbatch_rgs = 8;

  GpuSplitDecoder(std::shared_ptr<scan_state const> state,
                  parquet_gpu_ingestible const* key_ranges,
                  std::shared_ptr<GpuReceiveBufferManager> receive_buffers,
                  std::shared_ptr<IGpuSessionBackend> backend,
                  std::shared_ptr<RollingSplitPrefetcher> prefetcher);

  /// Decode @p split 100% on SmartSSDs + GPU; throws immediately if any non-empty host result appears.
  [[nodiscard]] decode_result decode(prepared_split const& split,
                                     ::cuda::stream_ref task_stream,
                                     rmm::device_async_resource_ref mr) const;

 private:
  void verify_split_columns(prepared_split const& split) const;
  [[nodiscard]] std::vector<std::vector<cudf::size_type>> row_groups_to_read(prepared_split const& split) const;

  std::shared_ptr<scan_state const> _state;
  parquet_gpu_ingestible const* _key_ranges = nullptr;
  std::shared_ptr<GpuReceiveBufferManager> _receive_buffers;
  std::shared_ptr<IGpuSessionBackend> _backend;
  std::shared_ptr<RollingSplitPrefetcher> _prefetcher;
};

/// Create a scan's rolling GPU-landing prefetcher, or null when `SIRIUS_ESPRESSO_PREFETCH=0`.
[[nodiscard]] std::shared_ptr<RollingSplitPrefetcher> make_prefetcher(std::shared_ptr<scan_state const> state);

/// Replacement pure-GPU decoder for one scan wired to the production `SliceHostRuntime` backend.
[[nodiscard]] decode_fn make_decoder(std::shared_ptr<scan_state const> state,
                                     parquet_gpu_ingestible const* key_ranges,
                                     std::shared_ptr<RollingSplitPrefetcher> prefetch);

/// Split listener feeding upcoming `readable_ahead` splits into @p prefetch.
[[nodiscard]] split_listener make_split_listener(std::shared_ptr<RollingSplitPrefetcher> prefetch);

}  // namespace sirius::op::scan::espresso_scan
