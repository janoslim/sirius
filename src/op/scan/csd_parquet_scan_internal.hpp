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
 * Internal Parquet scan accounting and Thrift Compact Protocol helpers shared across
 * `parquet_materialize.cpp`, `csd_parquet_materialize.cpp`, and `parquet_gpu_ingestible.cpp`.
 */

#include "espresso/espresso_stats.hpp"
#include "op/scan/parquet_materialize.hpp"

#include <cudf/table/table_view.hpp>

#include <cstdint>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace sirius::op::scan::detail {

/// Per output column accounting for `decoded_materialized` and per-column scan breakdown.
struct column_accounting {
  std::int64_t rows_decoded       = 0;
  std::int64_t uncompressed_bytes = 0;
  std::int64_t values             = 0;
  ::espresso::column_scan_counters scan;
};

/// Accumulated chunk/page accounting for one materialize call.
struct read_accounting {
  std::unordered_map<std::string, column_accounting> columns;

  void add_chunk(cudf::io::parquet::ColumnChunk const& chunk,
                 std::int64_t rows_decoded,
                 std::uint64_t requested_bytes,
                 std::uint64_t pages_total,
                 std::uint64_t pages_read)
  {
    auto const& meta = chunk.meta_data;
    auto& column     = columns[meta.path_in_schema.front()];
    column.rows_decoded += rows_decoded;
    column.uncompressed_bytes += meta.total_uncompressed_size;
    column.values += meta.num_values;
    column.scan.chunk_bytes_full += static_cast<std::uint64_t>(meta.total_compressed_size);
    column.scan.nvme_read_requested += requested_bytes;
    column.scan.pages_total += pages_total;
    column.scan.pages_read += pages_read;
  }
};

/// Canonical file path of a `parquet_source` (explicit `file_path` or datasource object path).
[[nodiscard]] std::string path_of(parquet_source const& src);

/// File byte offset where `meta`'s chunk starts (dictionary page when present, else data page).
[[nodiscard]] std::int64_t chunk_start_offset(cudf::io::parquet::ColumnChunkMetaData const& meta) noexcept;

/// Number of data pages in `meta` from its encoding statistics (0 when omitted by the writer).
[[nodiscard]] std::uint64_t data_page_count(cudf::io::parquet::ColumnChunkMetaData const& meta) noexcept;

/// Average decoded bytes per row of `column` for `decoded_materialized` accounting.
[[nodiscard]] double decoded_bytes_per_row(cudf::column_view const& column,
                                           column_accounting const& chunks,
                                           ::cuda::stream_ref stream);

/// Record scan byte/page counters into `::espresso` query telemetry for `output`.
void record_scan_counters(read_accounting const& accounting,
                          std::span<parquet_source const> sources,
                          std::vector<std::string> const& output_names,
                          cudf::table_view const& output,
                          ::cuda::stream_ref stream);

/// Extract the raw Thrift Compact Protocol `schema` list slice (field id 2) from a serialized Parquet `FileMetaData`.
[[nodiscard]] std::vector<std::uint8_t> extract_thrift_compact_schema_slice(
  std::span<std::uint8_t const> footer_bytes);

/// Ensure `io_footer_byte_len > 0` and non-empty `io_raw_schema` for `path`, filling any fields omitted by
/// `GpuRuntime::mirror_resident_footers_to_host_cache_locked` from `espresso::csd` host tail cache (`0` syscalls)
/// with a POSIX `pread` fallback for uncached or oversized (`> 64 KiB - 8 B`) footers.
void resolve_parquet_footer_len_and_schema(
  std::string const& path,
  std::uint32_t& io_footer_byte_len,
  std::vector<std::uint8_t>& io_raw_schema);

/// Parse a serialized Thrift Compact `list<SchemaElement>` slice and return the set of OPTIONAL leaf column names.
[[nodiscard]] std::unordered_set<std::string> parse_optional_leaf_columns(
  std::span<std::uint8_t const> serialized_schema);

/// True when the in-CSD FPGA streaming string matcher IP (`$ESPRESSO_CSD_STRING_MATCHER=1`, default-on in native mode)
/// is active for 4-interval `BYTE_ARRAY` pattern pushdown.
[[nodiscard]] bool csd_string_matcher_is_enabled() noexcept;

/// Compile a SQL `LIKE` / `NOT LIKE` pattern (`%` and `_` wildcards, up to 2 literal levels / 32 pattern bytes) into
/// the four 64-bit `(low, high)` register pairs consumed by `fsc_string_matcher`. Returns `std::nullopt` when the
/// pattern exceeds hardware capacity so the caller retains GPU evaluation cleanly.
[[nodiscard]] std::optional<std::vector<::espresso::csd::Interval>> try_compile_csd_like_intervals(
  std::string_view pattern,
  bool negate);

/// Compile a 1-level disjunction of string literals (`contains`, `prefix`, `suffix`, `substring(col, 1, k) IN (...)`,
/// or `col IN (...)`) into four 64-bit `(low, high)` register pairs for `fsc_string_matcher`. Returns `std::nullopt`
/// if any literal contains `%` or total rounded atom slots exceed 32 bytes.
[[nodiscard]] std::optional<std::vector<::espresso::csd::Interval>> try_compile_csd_any_of_intervals(
  std::span<std::string const> literals,
  bool anchored_start,
  bool anchored_end,
  bool negate);

}  // namespace sirius::op::scan::detail
