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

// Turning a set of parquet row-group slices into a cudf table, by whichever
// route the backend serving them prefers.
//
// Kept in a neutral header (like row_group_metadata.hpp) so the scan operator
// and the io benchmarks can share it without either depending on the other's
// headers -- parquet_gpu_ingestible.hpp pulls in DuckDB, which a benchmark has
// no business including.

#include "io/sirius_datasource.hpp"

#include <cudf/io/experimental/hybrid_scan.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/io/parquet_schema.hpp>
#include <cudf/io/text/byte_range_info.hpp>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>

#include <rmm/resource_ref.hpp>

#include <cuda/stream>

#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace sirius::late_mat {
struct deferred_scan_output;
struct csd_table_origin;
}  // namespace sirius::late_mat

#include "espresso/csd_gpu_runtime.hpp"

namespace sirius::op::scan {

/// One file's contribution to a split: where to read it from, its parsed
/// footer, and which row groups are wanted.  Mirrors the fields of
/// @c row_group_slice that materialization actually needs, without dragging in
/// the estimate/accounting ones.
struct parquet_source {
  std::shared_ptr<io::sirius_datasource> datasource;
  std::shared_ptr<cudf::io::parquet::FileMetaData const> metadata;
  std::vector<cudf::size_type> row_group_indices;
  /// The footer's serialized schema before hybrid_scan_reader rewrites REQUIRED fields to OPTIONAL in
  /// @c metadata; the CSD FPGA path reads each column's repetition from it. Empty where nothing needs it.
  std::span<uint8_t const> original_schema{};
  /// Explicit file path for routes where no host `sirius_datasource` is opened (Key Idea 3 GPU footer path).
  std::string file_path{};
  /// Canonical ordinal of this file in the scan's table file list (`0 .. F-1`) for 64-bit `rowid` generation.
  std::uint32_t file_table_index = 0;
};

/// Column-chunk byte ranges a read fetches for @p row_group_indices, honoring
/// @p options' column projection.  Empty when there are no row groups.
[[nodiscard]] std::vector<cudf::io::text::byte_range_info> column_chunk_ranges(
  cudf::io::parquet::FileMetaData const& metadata,
  cudf::io::parquet_reader_options const& options,
  std::vector<cudf::size_type> const& row_group_indices);

/// @ref column_chunk_ranges over many row-group subsets, keeping the reader of
/// the last file and reader options it was asked about.
///
/// Building a reader copies the whole footer, so a file split into many
/// batches costs one copy instead of one per batch. The kept reader holds that
/// copy until the next file, or until @ref clear.
class column_chunk_range_cache {
 public:
  /// Same result as @ref column_chunk_ranges for @p metadata, @p options and
  /// @p row_group_indices.
  [[nodiscard]] std::vector<cudf::io::text::byte_range_info> ranges(
    std::shared_ptr<cudf::io::parquet::FileMetaData const> const& metadata,
    std::shared_ptr<cudf::io::parquet_reader_options const> const& options,
    std::vector<cudf::size_type> const& row_group_indices);

  /// Release the kept reader and its footer copy.
  void clear() noexcept;

 private:
  std::shared_ptr<cudf::io::parquet::FileMetaData const> _metadata;
  std::shared_ptr<cudf::io::parquet_reader_options const> _options;
  std::unique_ptr<cudf::io::parquet::experimental::hybrid_scan_reader> _reader;
};

/// Footers with their page index (ColumnIndex + OffsetIndex) set up, one per
/// file, kept for the life of one scan: however many splits read a file, its
/// page index is read from storage once per query.
///
/// Thread-safe: a scan's splits materialize concurrently.
class page_index_cache {
 public:
  /// @p src's footer with its page index set up.  The first call for a file
  /// reads the page index through @p src's datasource (one host read, counted
  /// as espresso metadata_read); later and concurrent calls for the same file
  /// share that load.  @p options builds the reader that parses the page index.
  [[nodiscard]] std::shared_ptr<cudf::io::parquet::FileMetaData const> footer_with_page_index(
    parquet_source const& src, cudf::io::parquet_reader_options const& options);

 private:
  struct entry {
    std::once_flag loaded;
    std::shared_ptr<cudf::io::parquet::FileMetaData const> footer;
  };

  std::mutex _mutex;  ///< guards _by_path; each entry's load is guarded by its own once_flag
  std::unordered_map<std::string, std::shared_ptr<entry>> _by_path;
};

/// Materialize @p sources into one table.
///
/// Takes one of three routes, picked from what the backend says it wants:
///
///   bulk    - when every source's backend reports @c prefers_bulk_io().  Each
///             source's column chunks are read in a single vectored device
///             request straight into their own device buffers, and the table is
///             decoded from those buffers by the hybrid scan reader —
///             @c hybrid_scan_reader for one source, @c hybrid_scan_multifile
///             for several.  One round trip per file for the whole split
///             instead of one per chunk, which is what makes this worth doing
///             against an object store.
///
///   page skipping - the bulk route reading only the data pages that can hold
///             a surviving row.  Taken instead of plain bulk when
///             @p page_indexes is given, espresso page skipping is on,
///             @p options carries a filter, and every source has a page index
///             and a flat schema.  Filter columns are read first, pruned by the
///             page statistics; payload columns second, pruned by the rows the
///             filter kept.  Still one vectored request per file and step.
///
///   general - otherwise.  cudf::io::read_parquet over the datasources and
///             their pre-parsed footers, which reads as it decodes.
///
/// Every route honors @p options' row filter at row level exactly as
/// @c read_parquet does, so the route never changes which rows come back.
/// With the reader options Sirius uses, every route also refuses sources whose
/// schemas differ.  The bulk routes record the espresso scan counters.
///
/// @param ranges  column-chunk ranges, one vector per entry of @p sources and in
///                the same order.  Only read on the plain bulk route; any source
///                whose entry is missing or empty has its ranges derived from
///                the metadata.  Pass an empty span to derive them all.
/// @param page_indexes  the scan's page-index cache; null keeps whole chunks.
[[nodiscard]] std::unique_ptr<cudf::table> materialize_parquet(
  std::span<parquet_source const> sources,
  cudf::io::parquet_reader_options const& options,
  std::span<std::vector<cudf::io::text::byte_range_info> const> ranges,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr,
  page_index_cache* page_indexes = nullptr);

/// Whether @c materialize_parquet would take the bulk route for @p sources and
/// @p options.  Exposed so a caller can decide *before* paying to build the
/// ranges.
[[nodiscard]] bool prefers_bulk_materialize(
  std::span<parquet_source const> sources,
  cudf::io::parquet_reader_options const& options) noexcept;

/// Throw unless every entry of @p sources has the same footer schema as the
/// first, compared as cudf::io::read_parquet compares several sources.  The
/// multi-file hybrid scan reader skips that check, so the bulk route calls
/// this first.  Each source must have non-null metadata.
void require_same_parquet_schema(std::span<parquet_source const> sources);

// ---- Key Idea 1 and 2: Parquet scans on the eight SmartSSD FPGAs (espresso fork) ----
//
// Environment: ESPRESSO_CSD_FPGA=1 turns the route on; ESPRESSO_CSD_XCLBIN names the scan engine bitstream;
// ESPRESSO_CSD_CATALOG names board/csd_scan_catalog_ki2.txt (per query and table: the column/string predicates the
// engine evaluates); ESPRESSO_QUERY names the running query (q01..q22). ESPRESSO_CSD_COMPACT=4 adds Key Idea 2: the
// engine sends surviving rows as ROM-FSST + Delta-FOR v5 compact tiles (0xC7) and the GPU unpacks them.
// ESPRESSO_CSD_KI3=1 adds Key Idea 3: the GPU drives NVMe + BAR0 + size-selected XDMA chains directly.

/// True when the Tier-2 thin native SmartSSD scan connector is enabled (`$ESPRESSO_CSD_NATIVE=1`),
/// compiling predicates directly from Sirius's translated AST without `$ESPRESSO_CSD_CATALOG`.
[[nodiscard]] bool csd_native_enabled() noexcept;

/// True when SmartSSD FPGA scan execution is active: either via the catalog-free Tier-2 native
/// connector (`$ESPRESSO_CSD_NATIVE=1`) or via the legacy catalog bypass (`$ESPRESSO_CSD_FPGA=1`
/// with `$ESPRESSO_CSD_LEGACY_CATALOG_BYPASS=1`).
[[nodiscard]] bool csd_fpga_enabled() noexcept;

/// True when Key Idea 3 drives the cards from the GPU (`$ESPRESSO_CSD_KI3=1`, or default-on in
/// `$ESPRESSO_CSD_NATIVE=1` unless `$ESPRESSO_CSD_KI3=0`; needs `csd_fpga_enabled()`).
[[nodiscard]] bool csd_ki3_enabled() noexcept;

/// True when Key Idea 3 reads and parses Parquet footers on the GPU (`csd_ki3_enabled()` and
/// `$ESPRESSO_CSD_KI3_HOST_FOOTER != 1`).
[[nodiscard]] bool csd_ki3_gpu_footer_enabled() noexcept;

/// True when Post-Join Survival-Bitmap CSD Late Materialization is enabled ($ESPRESSO_CSD_LATE_MAT=1 with either
/// drop-in `$ESPRESSO_CSD_ENABLE=1` or `csd_fpga_enabled()`).
[[nodiscard]] bool csd_late_mat_enabled() noexcept;

/// Compiled 4-interval (398-bit) in-CSD streaming string-matcher predicate on one `BYTE_ARRAY` leaf column.
struct csd_native_string_predicate {
  std::string column_name;
  std::vector<::espresso::csd::Interval> intervals;
};

/// Catalog-free native filter pushdown specification lowered from Sirius's scan predicate AST.
struct csd_native_filter_spec {
  cudf::ast::expression const* cudf_filter          = nullptr;  ///< Required cuDF AST filter (or nullptr)
  cudf::ast::expression const* optional_cudf_filter = nullptr;  ///< Sound optional pre-filter (`IN` / dynamic range)
  std::vector<csd_native_string_predicate> string_predicates{};
  bool non_cudf_conjuncts_complete = true;  ///< False when any non-cuDF conjunct could not push to the string matcher

  /// Pre-compiled FPGA predicate plan populated once per scan by `csd_ki3_plan_table_files` so per-split Stage-A
  /// execution avoids re-converting footers or re-reading device AST literal scalars across splits.
  bool has_precompiled_fpga_plan  = false;
  bool precompiled_needs_residual = false;
  std::vector<csd_native_string_predicate> precompiled_fpga_predicates{};
};

/// Execute Pass 1 of a CSD-deferred Parquet scan through drop-in `espresso::cudf_io::read_parquet_with_csd_rowids`
/// using the query's translated cuDF AST filter (zero `$ESPRESSO_CSD_CATALOG`), splicing hardware `UINT64` rowids
/// and `INT8` placeholders at the deferred positions.
[[nodiscard]] std::unique_ptr<cudf::table> materialize_csd_ast_pass1_with_rowids(
  std::span<parquet_source const> sources,
  std::vector<std::string> const& target_column_names,
  late_mat::deferred_scan_output const* deferred,
  cudf::ast::expression const* filter_root,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr);

/// Result of Key Idea 3 GPU parallel footer reading, Thrift parsing, and row-group statistics pruning for one file.
struct csd_ki3_planned_file {
  std::shared_ptr<cudf::io::parquet::FileMetaData const> file_metadata;
  std::vector<uint8_t> original_schema;
  std::vector<uint8_t> original_logical_annotations;
  std::size_t footer_byte_len = 0;
  std::vector<cudf::size_type> retained_row_groups;
};

/// Scalar `IS [NOT] NULL` conjunct passed from `parquet_gpu_ingestible` to `csd_ki3_plan_table_files`.
struct csd_ki3_null_predicate {
  std::string column_name;
  bool expects_null = false;
};

/// Key Idea 3 Step ①: read file tails via GPU NVMe (`QP_0`), parse Thrift `FileMetaData` (1 GPU thread/file),
/// and prune row groups on `min_value`/`max_value`/`null_count` on the GPU (`0` host `pread`, `0` host Thrift).
[[nodiscard]] std::vector<csd_ki3_planned_file> csd_ki3_plan_table_files(
  std::vector<std::string> const& file_paths,
  std::vector<std::string> const& target_column_names,
  std::vector<csd_ki3_null_predicate> const& null_predicates,
  csd_native_filter_spec* native_filter = nullptr);

/// Pre-compile `native_filter` once against a parsed `FileMetaData` (used when `csd_ki3_gpu_footer_enabled()` is off).
void csd_precompile_native_filter_from_footer(
  cudf::io::parquet::FileMetaData const& footer,
  std::span<csd_ki3_null_predicate const> null_predicates,
  csd_native_filter_spec& native_filter);

/// Batch-read and GPU-parse footers for all Parquet files referenced across a multi-table query in one single 8-SSD
/// wave at query preparation start (`0` cross-query caching; populates only the intra-query epoch cache).
void csd_ki3_preplan_query_files(std::vector<std::string> const& file_paths);

/// Open the eight SmartSSD FPGAs once per process: load the bitstream (a no-op when it is already programmed),
/// allocate the card buffers, and pin the output memory. Sirius calls this at extension load; later calls return.
void csd_fpga_open();

/// Materialize @p sources on the SmartSSD FPGAs: each file's selected row groups are read from the file's own
/// SmartSSD into the card's DRAM, decoded, filtered by the catalog predicates, and projected to the unique
/// @p target_column_names there; the surviving rows are copied to the GPU, where one kernel places them into the
/// output columns (dictionary codes looked up, string offsets rebased), or with Key Idea 2 the tile kernels unpack
/// them into the output columns. Columns come back in @p target_column_names order, a repeated name as a copy.
/// Throws on any engine error or format mismatch.
[[nodiscard]] std::unique_ptr<cudf::table> materialize_csd_fpga(
  std::span<parquet_source const> sources,
  std::vector<std::string> const& target_column_names,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr,
  late_mat::deferred_scan_output const* deferred = nullptr,
  csd_native_filter_spec const* native_filter    = nullptr,
  bool* out_needs_residual_gpu_filter            = nullptr);

/// Stage-A compact-tile scan handle for `espresso_ki3_prefetcher`: holds evacuated compact-tile payload + accounting
/// until `unpack_csd_fpga_ki3` runs Stage-B GPU unpack on the Sirius worker thread.
struct csd_fpga_ki3_staged {
  bool all_empty                 = false;
  bool passthrough_to_gpu        = false;
  bool needs_residual_gpu_filter = false;
  std::vector<parquet_source> sources;
  std::vector<std::string> target_column_names;
  std::vector<std::string> kept_target_names;
  std::vector<std::string> unique_cols;
  late_mat::deferred_scan_output const* deferred = nullptr;
  struct AccountingHolder;
  std::shared_ptr<AccountingHolder> accounting;
  ::espresso::csd::GpuStagedSplit runtime_staged;
};

[[nodiscard]] csd_fpga_ki3_staged stage_csd_fpga_ki3(
  std::vector<parquet_source> sources,
  std::vector<std::string> target_column_names,
  late_mat::deferred_scan_output const* deferred,
  ::espresso::csd::GpuStageAEvacOptions const& evac_opts,
  csd_native_filter_spec const* native_filter = nullptr);

[[nodiscard]] std::unique_ptr<cudf::table> unpack_csd_fpga_ki3(
  csd_fpga_ki3_staged&& staged,
  ::cuda::stream_ref worker_stream,
  rmm::device_async_resource_ref mr);

/// Post-join SmartSSD Pass 2 (`main.tex` §4.4.2): sort & deduplicate surviving 64-bit `rowid`s on the GPU, build
/// `64 B`-aligned `<= 128 KiB` row-group survival bitmaps (skipping `0`-survivor row groups), scan only the deferred
/// payload columns on SmartSSD with `BITMAP_LOAD = 1` into compact tiles, and `cudf::gather` by `restore_rank`.
[[nodiscard]] std::vector<std::unique_ptr<cudf::column>> materialize_csd_late_mat_bundle(
  late_mat::csd_table_origin const& origin,
  std::span<std::uint32_t const> col_positions,
  std::span<cudf::data_type const> restored_types,
  cudf::column_view const& rowids,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr);

}  // namespace sirius::op::scan
