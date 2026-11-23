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

#include <array>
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
  std::uint32_t file_table_idx = 0;     ///< canonical file ordinal in table (`0 .. F-1`) for 64-bit `rowid` generation
};

/// Options controlling optional 1st-pass `rowid` emission and 2nd-pass GPU-bitmap late materialization.
struct GpuSplitScanOptions {
  bool emit_rowids                  = false;    ///< build `UINT64` `(file_idx<<40)|(rg_idx<<32)|row_in_rg` from bitvector
  bool is_late_mat_pass2            = false;    ///< credit Flow 1 / Flow 4 bytes to `late_mat_pass2_*` stats
  std::uint8_t const* d_ext_bitmaps = nullptr;  ///< optional GPU-resident `64 B`-aligned bitmaps (`has_device_bitmap`)
  std::size_t d_ext_bitmaps_bytes   = 0;
};

/// Output of `GpuRuntime::scan_split`: a single materialized `cudf::table` (unique columns in order) + row counts.
struct GpuSplitScanResult {
  std::vector<std::unique_ptr<cudf::column>> unique_columns;
  std::unique_ptr<cudf::column> rowid_column;
  std::array<std::uint64_t, 8> card_rows{};
  std::uint64_t total_rows      = 0;
  std::uint64_t nvme_read_bytes = 0;
  std::uint64_t nvme_cmd_count  = 0;
};

class GpuRuntime {
 public:
  static GpuRuntime& open(Runtime::Options const& options);
  static GpuRuntime& get();

  /// Step ①: read tails via GPU NVMe (`QP_0`), parse Thrift `FileMetaData` (1 GPU thread/file), prune row groups
  /// on the GPU, and compactly D2H only active columns/row groups (`0` host `pread`, `0` host Thrift parse).
  [[nodiscard]] std::vector<GpuHostParsedFooter> plan_files_on_gpu(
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
    rmm::device_async_resource_ref mr,
    GpuSplitScanOptions const& scan_opts = {});

  /// Single-file convenience wrapper built on `scan_split`'s hardware pipeline.
  [[nodiscard]] GpuScanOutput scan(FileScanRequest const& request,
                                   ::cuda::stream_ref stream,
                                   rmm::device_async_resource_ref mr);

  /// SmartSSD card ordinal (`0..7`) hosting `path` (`0` host syscalls — looks up pre-cached `GpuNvmeSubsystem` map).
  [[nodiscard]] std::uint32_t card_of_path(std::string const& path) const;

  ~GpuRuntime();

 private:
  struct Impl;
  explicit GpuRuntime(Runtime::Options const& options);
  std::unique_ptr<Impl> impl_;
};

/// Resolve SmartSSD mount ordinal `0..7` (`/mnt/dpu-olap/lake8/d{0..7}/...`) for `path` (follows symlinks when needed).
[[nodiscard]] std::uint32_t card_index_of_mount_path(std::string const& path);

/// One table row group in canonical `(card_idx, file_table_idx, rg_idx)` ascending order for Pass-2 bitmap building.
struct GpuLateMatTableRg {
  std::uint64_t rg_upper_key   = 0;  ///< `(card_idx << 24) | (file_table_idx << 8) | rg_idx` (`== rowid >> 32`)
  std::uint32_t card_idx       = 0;
  std::uint32_t file_table_idx = 0;
  std::uint32_t rg_idx         = 0;
  std::uint32_t rg_num_rows    = 0;
};

/// One touched row group (`survivor_count > 0`) and its `64 B`-aligned slice inside `GpuLateMatBitmapPlan::bitmaps`.
struct GpuTouchedRgBitmap {
  std::uint32_t card_idx       = 0;
  std::uint32_t file_table_idx = 0;
  std::uint32_t rg_idx         = 0;
  std::uint32_t rg_num_rows    = 0;
  std::uint32_t survivor_count = 0;
  std::uint32_t bitmap_offset  = 0;
};

struct GpuLateMatBitmapPlan {
  rmm::device_buffer bitmaps;
  std::vector<GpuTouchedRgBitmap> touched_rgs;
  std::uint64_t unique_count = 0;
};

/// Build `64 B`-aligned `<= 128 KiB` row-group survival bitmaps on the GPU from sorted unique 64-bit `rowid`s,
/// skipping every `0`-survivor row group (`main.tex` §4.4.2).
[[nodiscard]] GpuLateMatBitmapPlan build_late_mat_rg_bitmaps(
  std::uint64_t const* d_sorted_unique_ids,
  std::int32_t const* d_unique_count,
  std::span<GpuLateMatTableRg const> table_rgs,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr);

/// Host-XRT fallback helper (`FLOWCSD_CSD_KI3=0` + `FLOWCSD_CSD_LATE_MAT=1`): extract 64-bit `rowid`s on GPU from
/// device-staged `REGION_BITVECTOR` regions.
struct GpuHostBitvectorSlice {
  std::uint8_t const* bv_base = nullptr;
  std::uint32_t rg_rows       = 0;
  std::uint32_t surviving     = 0;
  std::uint64_t dst_row       = 0;
  std::uint64_t id_upper      = 0;  ///< `(card_idx << 56) | (file_table_idx << 40) | (rg_idx << 32)`
};

[[nodiscard]] std::unique_ptr<cudf::column> extract_rowids_from_bitvectors(
  std::span<GpuHostBitvectorSlice const> slices,
  std::uint64_t total_rows,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr);

}  // namespace sirius::flowcsd::csd
