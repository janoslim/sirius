/*
 * Key Idea 3 end-to-end GPU runtime for the eight mango SmartSSDs ($FLOWCSD_CSD_KI3=1; `main.tex` §4.1 & §4.4.2).
 *
 * Purpose:
 *   Execute Parquet table scans across all eight SmartSSDs without a single host XRT call, host `pread`, or host
 *   Thrift footer parse on the scan critical path:
 *     - Start-up (`open`, once per process; fail-closed, zero fallback to host XRT):
 *         1. Open all 8 SmartSSD FPGAs (`kSmartSsdFpgaBdfs`), load `xclbin_path`, and verify device UUID and the
 *            presence of `lightweight_integrated_kernel` (or `fsc_engine_kernel`).
 *         2. Take exclusive control of `BAR0` compute units (`engine_feeder_1`, `engine_drain_1`, `engine_drain_2`),
 *            map `BAR4` double-buffered input/job windows (`Slot 0`, `Slot 1`, `128 MiB` each) and output windows,
 *            pin `GPU BAR1` output arenas (`snvme`), and pre-build `64 KiB` size-selected `BAR2` XDMA C2H chains.
 *         3. Initialize `GpuNvmeSubsystem`: attach to all 8 `/dev/ssnvme*` controllers, create dedicated per-slot
 *            NVMe queue groups (`QP_0` = queues `0..7` for `Slot 0`, `QP_1` = queues `8..15` for `Slot 1`), map
 *            `BAR4` slot PRPs and the `GPU BAR1` footer-tail arena, and pre-cache `FIEMAP` block extents for all
 *            dataset Parquet files.
 *     - Per-query scan execution:
 *         ① `plan_files_on_gpu`: GPU warps read file tails (`<= 64 KiB`) directly over NVMe (`QP_0`), 1 GPU thread
 *            per file parses Thrift `FileMetaData` and prunes row groups on `min_value`/`max_value`/`null_count`.
 *         ② `scan_split` (producer warps + job stager): coalesces surviving row groups per card into `>= 4 MiB`
 *            (`16 MiB` target, `<= 128 MiB` cap) double-buffered slot batches; GPU job-stager threads build the
 *            `64 B` job descriptor beats (`57-beat` ABI including `LIKE` string-matcher programs and `LOAD`/`AND`
 *            external bitmaps) into `BAR4`, while 768 GPU I/O warps issue `<= 64 KiB` parallel NVMe reads over
 *            `QP_s` into `Slot s` (predicate chunks ahead of projected chunks per row group).
 *         ③ `scan_split` (consumer warp per card): overlapped with opposite-slot NVMe reads, GPU `BAR0` MMIO starts
 *            and polls the slot-batched FPGA scan.
 *         ④ `scan_split` (consumer warp per card): reads the `64 B` drain summaries and triggers size-selected
 *            `64 KiB` `BAR2` XDMA C2H chains into non-overlapping `8 MiB` piece offsets of `GPU BAR1` memory.
 *         ⑤ `scan_split` (GPU directory prefix-sum + single-pass unpack): GPU prefix-sums the `64 B` `IndexRecord`
 *            region directories across all 8 CSDs (`S_tot = sum_r S_r`), allocates one `cudf::table`, and unpacks
 *            compact tiles directly out of `GPU BAR1` in a single pass (`0` `cudf::concatenate`, `0` staging D2D copy).
 */
#pragma once

#include "flowcsd/csd_fpga_runtime.hpp"
#include "flowcsd/csd_gpu_footer.cuh"

#include <cudf/table/table.hpp>
#include <cudf/types.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda/stream>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace sirius::flowcsd::csd {

/// Output of a single-file `GpuRuntime::scan` call (retained for standalone/tool callers).
struct GpuScanOutput {
  rmm::device_buffer main;
  rmm::device_buffer chars;
  std::vector<IndexRecord> index;
  ScanStats stats{};
};

/// One file's selected row groups inside a Sirius scan split (`GpuRuntime::scan_split`).
struct GpuSplitFileSlice {
  std::string path;
  std::vector<RowGroupJob> row_groups;  ///< predicate chunks first, then `unique_types.size()` projected chunks
};

/// Output of `GpuRuntime::scan_split`: a single materialized `cudf::table` (unique columns in order) + row counts.
struct GpuSplitScanResult {
  std::vector<std::unique_ptr<cudf::column>> unique_columns;
  std::uint64_t total_rows      = 0;
  std::uint64_t nvme_read_bytes = 0;
  std::uint64_t nvme_cmd_count  = 0;
};

class GpuRuntime {
 public:
  static GpuRuntime& open(Runtime::Options const& options);
  static GpuRuntime& get();

  /// Step ①: read tails via GPU NVMe (`QP_0`), parse Thrift `FileMetaData` (1 GPU thread/file), and prune row groups
  /// on the GPU (`0` host `pread`, `0` host Thrift parse).
  [[nodiscard]] std::vector<GpuParsedFooter> plan_files_on_gpu(
    std::vector<std::string> const& file_paths,
    GpuStatPruneSpec const& prune_spec);

  /// Look up a pre-cached file's size in bytes without touching the filesystem.
  [[nodiscard]] std::uint64_t cached_file_bytes(std::string const& path) const;

  /// Steps ②–⑤: execute all files/row-groups of one split across all 8 SmartSSDs with double-buffered `QP_0`/`QP_1`
  /// NVMe pipelining, GPU `BAR0` MMIO control, `BAR2` XDMA -> `GPU BAR1` P2P DMA, GPU `IndexRecord` prefix-sum, and
  /// direct single-pass compact-tile unpacking into `unique_columns` (`0` `cudf::concatenate`).
  [[nodiscard]] GpuSplitScanResult scan_split(
    std::vector<GpuSplitFileSlice> const& files,
    std::vector<cudf::data_type> const& unique_types,
    std::vector<std::string> const& unique_names,
    ::cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

  /// Single-file convenience wrapper built on `scan_split`'s hardware pipeline.
  [[nodiscard]] GpuScanOutput scan(FileScanRequest const& request,
                                   ::cuda::stream_ref stream,
                                   rmm::device_async_resource_ref mr);

  ~GpuRuntime();

 private:
  struct Impl;
  explicit GpuRuntime(Runtime::Options const& options);
  std::unique_ptr<Impl> impl_;
};

}  // namespace sirius::flowcsd::csd
