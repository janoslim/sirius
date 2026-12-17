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

// Espresso row groups -> one cuDF table (phase 1 of the Espresso integration).
//
// Espresso's host runtime returns each row group it scanned as a RowGroupScanResult: the rows the
// SmartSSD filters kept, decoded by the runtime into pageable host buffers (UnpackedColumn, the
// Arrow-like layout of slice_host_runtime.hpp). This file turns the results of one split into the
// cuDF table Sirius expects for the scan's data columns:
//   1. stage every column once in pinned host memory, converting in the same pass (narrow INT32
//      storage to INT16/INT8, BOOLEAN to BOOL8, INT64 decimal storage to DECIMAL32, rebase string
//      offsets, concatenate validity bitmaps at any bit offset);
//   2. copy each staged buffer to the device once, all copies of the split in one batch;
//   3. wait for the copies, so the pinned staging can serve the next split.
//
// Inputs : the results in output row order, the cuDF type of each projected column, a stream and a
//          device memory resource.
// Output : the table (one column per projected column, in projection order).

#include "op/scan/espresso/gpu_unpack/gpu_unpack.hpp"

#include <slice_host_runtime.hpp>

#include <cudf/table/table.hpp>
#include <cudf/types.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda/stream_ref>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <vector>

namespace sirius::op::scan::espresso_scan {

namespace slice_rt = ::espresso::slice_rt;

/**
 * @brief Reused pinned host buffers that stage one split before its host-to-device copies.
 *
 * Why a pool: cudaHostAlloc of hundreds of MiB pins every page and takes milliseconds, so the
 * decoder keeps released buffers for the next split. Buffers are powers of two (at least 1 MiB) so
 * a split a little larger than the last one still finds a buffer. Idle buffers beyond
 * @ref k_idle_cap_bytes are freed at once, so the pool pins at most the splits in flight plus the
 * cap. The pinned memory lies outside Sirius's own pinned host space.
 */
class pinned_staging_pool {
 public:
  /// Idle bytes the pool keeps: eight concurrent splits of 512 MiB (design 4.3).
  static constexpr std::size_t k_idle_cap_bytes = std::size_t{4} << 30;

  /// One pinned buffer, returned to its pool when the lease is destroyed.
  class lease {
   public:
    lease(pinned_staging_pool& pool, std::byte* data, std::size_t capacity) noexcept
      : _pool(&pool), _data(data), _capacity(capacity)
    {
    }
    lease(lease&& other) noexcept;
    lease& operator=(lease&&) = delete;
    lease(lease const&)       = delete;
    ~lease();

    [[nodiscard]] std::byte* data() const noexcept { return _data; }
    [[nodiscard]] std::size_t capacity() const noexcept { return _capacity; }

   private:
    pinned_staging_pool* _pool;
    std::byte* _data;
    std::size_t _capacity;
  };

  pinned_staging_pool() = default;
  pinned_staging_pool(pinned_staging_pool const&) = delete;
  pinned_staging_pool& operator=(pinned_staging_pool const&) = delete;
  /// Frees every idle buffer. Leases must not outlive the pool.
  ~pinned_staging_pool();

  /// A pinned buffer of at least @p bytes (cudaHostAlloc on a miss).
  [[nodiscard]] lease acquire(std::size_t bytes);

  /// Pinned bytes currently held idle (for tests and diagnosis).
  [[nodiscard]] std::size_t idle_bytes() const;

  /// The process-wide pool of the Espresso decoder (never destroyed: CUDA may already be torn
  /// down when static destructors run).
  static pinned_staging_pool& shared();

 private:
  void release(std::byte* data, std::size_t capacity) noexcept;

  mutable std::mutex _mutex;
  std::multimap<std::size_t, std::byte*> _idle;  // capacity -> buffer
  std::size_t _idle_bytes = 0;
};

/// Whether Espresso storage @p hw_type can convert into cuDF type @p type (both host test helper and GPU unpack).
[[nodiscard]] bool can_convert(slice_rt::HwPhysicalType hw_type, cudf::data_type type);

/// Map Espresso storage @p hw_type and cuDF type @p type to the GPU unpacker's conversion kind.
[[nodiscard]] gpu_unpack::output_kind gpu_output_kind(slice_rt::HwPhysicalType hw_type, cudf::data_type type);

/// GPU kernel durations (milliseconds) measured by CUDA events inside one micro-batch unpack.
struct gpu_batch_timing {
  float decode_ms  = 0.0f;  // fixed-width values, null masks, and string offsets
  float strings_ms = 0.0f;  // string character copy/decompression pass (0 when no string columns)
};

/// Build an empty cuDF table of @p types on @p stream without any host staging.
[[nodiscard]] std::unique_ptr<cudf::table> make_empty_gpu_table(std::span<cudf::data_type const> types,
                                                                ::cuda::stream_ref stream,
                                                                rmm::device_async_resource_ref mr);

/**
 * @brief Unpack one micro-batch of GPU-landed row groups directly into a cuDF table on @p unpack_stream.
 *
 * Every card chunk stays in GPU memory (zero host DRAM payload landing, zero CPU unpacking). Multiple row groups
 * write directly into one target table using advancing `row_base` offsets and chained string offsets
 * (`continue_offsets = 1`), avoiding per-row-group `cudf::concatenate`. Synchronizes @p unpack_stream before
 * returning so the caller may immediately release every `GpuRowGroupResult::keepalive` back to the cards.
 */
[[nodiscard]] std::unique_ptr<cudf::table> gpu_row_groups_to_table(
  std::span<std::shared_ptr<slice_rt::GpuRowGroupResult> const> row_groups,
  std::span<cudf::data_type const> types,
  cudaStream_t unpack_stream,
  rmm::device_async_resource_ref mr,
  rmm::device_buffer& workspace,
  gpu_batch_timing* timing = nullptr);

/// Concatenate micro-batch tables column by column on @p stream; moves @p tables[0] with zero copy when size == 1.
[[nodiscard]] std::unique_ptr<cudf::table> concatenate_tables(std::vector<std::unique_ptr<cudf::table>>& tables,
                                                              std::span<cudf::data_type const> types,
                                                              ::cuda::stream_ref stream,
                                                              rmm::device_async_resource_ref mr,
                                                              float* concat_ms = nullptr);

/**
 * @brief Cohesive owner of the reusable GPU unpack workspace on the task's stream (SRP).
 *
 * Isolates workspace reuse, micro-batch `gpu_unpack::unpacker` execution, and stream handoff/rebinding away from
 * `GpuSplitDecoder`. Borrows `stream` (Sirius's per-task non-blocking `runtime_stream_pool` stream, which holds the
 * task's `cucascade` reservation and outlives every returned `cudf::table`) so returned `rmm::device_buffer`s never
 * reference a destroyed local stream in `cuMemFreeAsync`.
 */
class GpuMicrobatchUnpacker {
 public:
  explicit GpuMicrobatchUnpacker(::cuda::stream_ref stream, rmm::device_async_resource_ref mr);
  GpuMicrobatchUnpacker(GpuMicrobatchUnpacker const&)            = delete;
  GpuMicrobatchUnpacker& operator=(GpuMicrobatchUnpacker const&) = delete;
  ~GpuMicrobatchUnpacker();

  /// Stream executing `gpu_unpack` kernels (typically the caller's per-task `task_stream`).
  [[nodiscard]] cudaStream_t unpack_stream() const noexcept { return _stream.get(); }

  /// Unpack one coalesced micro-batch of GPU-landed row groups directly in VRAM and sync `_stream`.
  [[nodiscard]] std::unique_ptr<cudf::table> unpack_batch(
    std::span<std::shared_ptr<slice_rt::GpuRowGroupResult> const> row_groups,
    std::span<cudf::data_type const> types,
    rmm::device_async_resource_ref mr,
    gpu_batch_timing* timing = nullptr);

  /// Hand off unpacked micro-batch tables to @p task_stream (re-pointing streams via `set_stream` when
  /// `task_stream != _stream`) and join them into one cuDF table.
  [[nodiscard]] std::unique_ptr<cudf::table> handoff_and_join(std::vector<std::unique_ptr<cudf::table>>& tables,
                                                              std::span<cudf::data_type const> types,
                                                              ::cuda::stream_ref task_stream,
                                                              rmm::device_async_resource_ref mr,
                                                              float* concat_ms = nullptr) const;

 private:
  ::cuda::stream_ref _stream;
  rmm::device_buffer _workspace;
};

/**
 * @brief Build one cuDF table from host-decoded RowGroupScanResults (retained for card-free unit tests only).
 *
 * Column j of the table is column j of every result, in the order of @p results; @p types[j] is
 * its cuDF type. Every result must hold one UnpackedColumn per type with @c surviving_rows rows,
 * flat strings (the session runs with preserve_string_dict = false) and plain numeric values
 * (preserve_numeric_dict = false); anything else throws std::invalid_argument. Synchronizes
 * @p stream before returning.
 */
[[nodiscard]] std::unique_ptr<cudf::table> results_to_table(
  std::span<std::shared_ptr<slice_rt::RowGroupScanResult> const> results,
  std::span<cudf::data_type const> types,
  pinned_staging_pool& staging,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr);

}  // namespace sirius::op::scan::espresso_scan
