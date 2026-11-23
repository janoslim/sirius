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

#include "op/scan/parquet_materialize.hpp"

#include "codegen/selection/row_id_space.hpp"
#include "flowcsd/csd_fpga_runtime.hpp"
#include "flowcsd/csd_gpu_runtime.hpp"
#include "flowcsd/flowcsd_config.hpp"
#include "flowcsd/flowcsd_stats.hpp"
#include "io/io_context.hpp"
#include "io/types.hpp"
#include "late_mat/column_origin.hpp"
#include "late_mat/defer_directive.hpp"
#include "memory/managed_gpu_memory.hpp"
#include "op/scan/csd_fpga_assemble.hpp"
#include "op/scan/page_survival.hpp"
#include "telemetry/nvtx.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/io/datasource.hpp>
#include <cudf/io/experimental/hybrid_scan_multifile.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/span.hpp>
#include <cudf/utilities/traits.hpp>

#include <rmm/device_buffer.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <mutex>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace sirius::op::scan {

using hybrid_scan_reader    = cudf::io::parquet::experimental::hybrid_scan_reader;
using hybrid_scan_multifile = cudf::io::parquet::experimental::hybrid_scan_multifile;
using cudf::io::parquet::ColumnChunk;
using cudf::io::parquet::ColumnChunkMetaData;
using cudf::io::parquet::Encoding;
using cudf::io::parquet::FileMetaData;
using cudf::io::parquet::PageType;

std::vector<cudf::io::text::byte_range_info> column_chunk_ranges(
  cudf::io::parquet::FileMetaData const& metadata,
  cudf::io::parquet_reader_options const& options,
  std::vector<cudf::size_type> const& row_group_indices)
{
  if (row_group_indices.empty()) { return {}; }
  nvtx_scoped_range const plan_range{"sirius::metadata::plan_column_chunks"};
  hybrid_scan_reader reader(metadata, options);
  return reader.all_column_chunks_byte_ranges(
    cudf::host_span<cudf::size_type const>(row_group_indices.data(), row_group_indices.size()),
    options);
}

std::vector<cudf::io::text::byte_range_info> column_chunk_range_cache::ranges(
  std::shared_ptr<cudf::io::parquet::FileMetaData const> const& metadata,
  std::shared_ptr<cudf::io::parquet_reader_options const> const& options,
  std::vector<cudf::size_type> const& row_group_indices)
{
  if (row_group_indices.empty()) { return {}; }
  nvtx_scoped_range const plan_range{"sirius::metadata::plan_column_chunks"};
  if (!_reader || _metadata != metadata || _options != options) {
    _reader.reset();
    _reader   = std::make_unique<hybrid_scan_reader>(*metadata, *options);
    _metadata = metadata;
    _options  = options;
  }
  return _reader->all_column_chunks_byte_ranges(
    cudf::host_span<cudf::size_type const>(row_group_indices.data(), row_group_indices.size()),
    *options);
}

void column_chunk_range_cache::clear() noexcept
{
  _reader.reset();
  _metadata.reset();
  _options.reset();
}

bool prefers_bulk_materialize(std::span<parquet_source const> sources,
                              cudf::io::parquet_reader_options const& options) noexcept
{
  if (sources.empty()) { return false; }
  // Every source has to qualify: the decode consumes one flattened chunk-data
  // span covering all of them, so a single file that cannot be read this way
  // takes the whole split to the general route.
  return std::all_of(sources.begin(), sources.end(), [](parquet_source const& src) {
    return src.datasource && src.metadata && !src.row_group_indices.empty() &&
           src.datasource->prefers_bulk_io();
  });
}

namespace {

char const* physical_type_name(cudf::io::parquet::Type type)
{
  switch (type) {
    case cudf::io::parquet::Type::BOOLEAN: return "BOOLEAN";
    case cudf::io::parquet::Type::INT32: return "INT32";
    case cudf::io::parquet::Type::INT64: return "INT64";
    case cudf::io::parquet::Type::INT96: return "INT96";
    case cudf::io::parquet::Type::FLOAT: return "FLOAT";
    case cudf::io::parquet::Type::DOUBLE: return "DOUBLE";
    case cudf::io::parquet::Type::BYTE_ARRAY: return "BYTE_ARRAY";
    case cudf::io::parquet::Type::FIXED_LEN_BYTE_ARRAY: return "FIXED_LEN_BYTE_ARRAY";
    default: return "group";
  }
}

std::string describe(cudf::io::parquet::SchemaElement const& element)
{
  return "'" + element.name + "' " + physical_type_name(element.type);
}

std::string path_of(parquet_source const& src)
{
  if (!src.file_path.empty()) { return src.file_path; }
  return src.datasource ? src.datasource->get_io_object().object_path() : std::string{"<unknown>"};
}

/// Per output column, what flowcsd decoded_materialized and the per-column
/// scan breakdown need.
struct column_accounting {
  std::int64_t rows_decoded       = 0;  ///< rows in the data pages cuDF decodes
  std::int64_t uncompressed_bytes = 0;  ///< encoded size of the column's chunks (width fallback)
  std::int64_t values             = 0;  ///< values in the column's chunks (width fallback)
  flowcsd::column_scan_counters scan;   ///< chunk / requested bytes and pages of this column
};

/// What one materialize call read.  Recorded into the flowcsd counters once the
/// output table exists (@ref record_scan_counters).
struct read_accounting {
  std::unordered_map<std::string, column_accounting> columns;  ///< by top-level column name

  /// Count @p chunk as selected: @p rows_decoded of its rows lie in pages cuDF
  /// decodes, @p requested_bytes of it were asked of the datasource, and
  /// @p pages_read of its @p pages_total data pages were read.
  void add_chunk(ColumnChunk const& chunk,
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

/// A column chunk the reader asked for, found in its source's footer.
struct located_chunk {
  std::size_t source;              ///< index of its source
  ColumnChunk const* chunk;        ///< its footer entry
  std::int64_t file_offset;        ///< where the chunk starts in the file
  std::size_t size;                ///< bytes of the whole chunk
  cudf::size_type first_mask_row;  ///< row-mask row of its first row
  std::int64_t num_rows;           ///< rows of its row group
};

/// Where a column chunk starts in its file: at its dictionary page when it has
/// one.  The rule the hybrid scan reader builds its byte ranges with
/// (hybrid_scan_impl.cpp:461-464), so a range's offset names its chunk.
std::int64_t chunk_start_offset(ColumnChunkMetaData const& meta)
{
  if (meta.dictionary_page_offset == 0) { return meta.data_page_offset; }
  return std::min(meta.data_page_offset, meta.dictionary_page_offset);
}

/// Find @p ranges -- the reader's byte ranges for one source's selected
/// @p row_groups -- in that source's footer.
///
/// The reader lists ranges by row group and then column without naming the
/// column; a chunk's start offset is unique within its file, so it identifies
/// the chunk.  @p first_source_row is the row-mask row of the source's first
/// selected row: the row mask spans every source's selected row groups, in
/// source order and then selection order.
std::vector<located_chunk> locate_chunks(FileMetaData const& footer,
                                         std::vector<cudf::size_type> const& row_groups,
                                         std::span<cudf::io::text::byte_range_info const> ranges,
                                         std::size_t source,
                                         cudf::size_type first_source_row)
{
  // Every selected chunk by start offset, with the mask row its row group starts at.
  std::unordered_map<std::int64_t, located_chunk> by_offset;
  auto mask_row = first_source_row;
  for (auto const rg : row_groups) {
    auto const& row_group = footer.row_groups[rg];
    for (auto const& chunk : row_group.columns) {
      auto const offset = chunk_start_offset(chunk.meta_data);
      auto const size   = static_cast<std::size_t>(chunk.meta_data.total_compressed_size);
      by_offset.emplace(offset,
                        located_chunk{source, &chunk, offset, size, mask_row, row_group.num_rows});
    }
    mask_row += static_cast<cudf::size_type>(row_group.num_rows);
  }

  std::vector<located_chunk> located;
  located.reserve(ranges.size());
  for (auto const& range : ranges) {
    auto const found = by_offset.find(range.offset());
    CUDF_EXPECTS(found != by_offset.end() && std::cmp_equal(found->second.size, range.size()),
                 "[parquet_materialize] a reader byte range matches no selected column chunk");
    located.push_back(found->second);
  }
  return located;
}

/// Data pages of a chunk, from its encoding statistics (0 when the writer
/// recorded none): the whole-chunk route has no page index to count them with.
std::uint64_t data_page_count(ColumnChunkMetaData const& meta)
{
  std::uint64_t pages = 0;
  if (!meta.encoding_stats.has_value()) { return pages; }
  for (auto const& stats : *meta.encoding_stats) {
    if (stats.page_type == PageType::DATA_PAGE || stats.page_type == PageType::DATA_PAGE_V2) {
      pages += static_cast<std::uint64_t>(stats.count);
    }
  }
  return pages;
}

/// Decoded bytes per row of output column @p column, for decoded_materialized:
/// the type width for fixed-width columns, (chars + offsets bytes) / rows for
/// strings, and otherwise -- other types, or strings with no rows to average
/// over -- the encoded bytes per value of the column's chunks.
double decoded_bytes_per_row(cudf::column_view const& column,
                             column_accounting const& chunks,
                             ::cuda::stream_ref stream)
{
  if (cudf::is_fixed_width(column.type())) {
    return static_cast<double>(cudf::size_of(column.type()));
  }
  if (column.type().id() == cudf::type_id::STRING && column.size() > 0) {
    cudf::strings_column_view const strings(column);
    auto const offsets       = strings.offsets();
    auto const offsets_bytes = static_cast<double>(offsets.size()) * cudf::size_of(offsets.type());
    auto const chars_bytes   = static_cast<double>(strings.chars_size(stream));
    return (chars_bytes + offsets_bytes) / column.size();
  }
  if (chunks.values == 0) { return 0.0; }
  return static_cast<double>(chunks.uncompressed_bytes) / static_cast<double>(chunks.values);
}

/// Names of a reader output's columns, in column order.
std::vector<std::string> column_names(cudf::io::table_metadata const& metadata)
{
  std::vector<std::string> names;
  names.reserve(metadata.schema_info.size());
  for (auto const& column : metadata.schema_info) {
    names.push_back(column.name);
  }
  return names;
}

/// Add one materialize call to the flowcsd scan counters.  @p output_names name
/// the columns of @p output, in order.
void record_scan_counters(read_accounting const& accounting,
                          std::span<parquet_source const> sources,
                          std::vector<std::string> const& output_names,
                          cudf::table_view const& output,
                          ::cuda::stream_ref stream)
{
  using flowcsd::byte_counter;
  using flowcsd::event_counter;

  std::uint64_t row_groups = 0;
  for (auto const& src : sources) {
    row_groups += src.row_group_indices.size();
  }

  // decoded_materialized: rows in decoded pages x decoded width, over the output columns.
  double decoded_bytes = 0;
  for (std::size_t c = 0; c < output_names.size(); ++c) {
    auto const found = accounting.columns.find(output_names[c]);
    if (found == accounting.columns.end()) { continue; }
    auto const& column       = output.column(static_cast<cudf::size_type>(c));
    auto const bytes_per_row = decoded_bytes_per_row(column, found->second, stream);
    decoded_bytes += static_cast<double>(found->second.rows_decoded) * bytes_per_row;
  }

  // Totals and the per-(table, column) breakdown.  The study's layout keeps one
  // table per directory ({table}/{table}-NNNNN.parquet), so the directory names it.
  auto const table = std::filesystem::path(path_of(sources.front())).parent_path().filename();
  for (auto const& [name, column] : accounting.columns) {
    flowcsd::add_bytes(byte_counter::chunk_bytes_full, column.scan.chunk_bytes_full);
    flowcsd::add_bytes(byte_counter::nvme_read_requested, column.scan.nvme_read_requested);
    flowcsd::add_count(event_counter::pages_total, column.scan.pages_total);
    flowcsd::add_count(event_counter::pages_read, column.scan.pages_read);
    flowcsd::add_column_scan(table.string() + "." + name, column.scan);
  }
  flowcsd::add_bytes(byte_counter::decoded_materialized, static_cast<std::uint64_t>(decoded_bytes));
  flowcsd::add_count(event_counter::row_groups_read, row_groups);
}

/// Run one cuDF materialize call under the flowcsd decode timer, waiting for its
/// kernels so the interval covers the decode itself.
template <typename Materialize>
cudf::io::table_with_metadata timed_decode(Materialize&& materialize, ::cuda::stream_ref stream)
{
  flowcsd::timed_scope const decode{flowcsd::time_category::decode};
  auto result = materialize();
  stream.sync();
  return result;
}

/// Column chunks resident on the device: one source's, or one page-skipping step's.
struct fetched_chunks {
  /// One buffer per column chunk.  They must outlive the decode; their
  /// stream-ordered deallocation is ordered behind it, so no synchronize is
  /// needed at the hand-off.
  std::vector<rmm::device_buffer> buffers;
  /// One span per chunk, in the order the reader enumerated the ranges -- which
  /// is the order @c materialize_all_columns expects its chunk data in.
  std::vector<cudf::device_span<std::uint8_t const>> spans;
};

/// Read every column chunk of @p src into device memory in ONE vectored
/// request, so a split costs one round trip per file rather than one per chunk.
/// That is the whole point of the bulk route against an object store, where
/// every extra request is another round trip.  Adds the read to @p accounting:
/// whole chunks, every data page.
fetched_chunks fetch_chunks(parquet_source const& src,
                            cudf::io::parquet_reader_options const& options,
                            std::span<cudf::io::text::byte_range_info const> ranges,
                            read_accounting& accounting,
                            ::cuda::stream_ref stream,
                            rmm::device_async_resource_ref mr)
{
  // Derive the ranges when the caller did not already have them.  A caller that
  // fadvised this split does, and passing them avoids re-walking the footer.
  std::vector<cudf::io::text::byte_range_info> owned;
  if (ranges.empty()) {
    owned  = column_chunk_ranges(*src.metadata, options, src.row_group_indices);
    ranges = owned;
  }

  // The row-mask fields of the located chunks are unused here: this route has no row mask.
  for (auto const& located : locate_chunks(*src.metadata, src.row_group_indices, ranges, 0, 0)) {
    auto const pages = data_page_count(located.chunk->meta_data);
    accounting.add_chunk(
      *located.chunk, located.num_rows, static_cast<std::uint64_t>(located.size), pages, pages);
  }

  // cuFile cannot DMA into CUDA managed memory: with sirius.memory.gpu.managed_memory the chunks
  // land in a plain device memory pool, otherwise in the GPU memory space (@p mr) as before.
  auto const read_buffer_mr = sirius::memory::gds_read_buffer_resource(mr);
  fetched_chunks out;
  out.buffers.reserve(ranges.size());
  for (auto const& range : ranges) {
    out.buffers.emplace_back(static_cast<std::size_t>(range.size()), stream, read_buffer_mr);
  }

  std::vector<io::slice> reads;
  reads.reserve(ranges.size());
  for (std::size_t i = 0; i < ranges.size(); ++i) {
    reads.emplace_back(static_cast<std::size_t>(ranges[i].offset()),
                       static_cast<std::size_t>(ranges[i].size()),
                       static_cast<std::uint8_t*>(out.buffers[i].data()));
  }

  {
    std::ignore = src.datasource->device_read_ranges_async(reads, stream).get();
  }

  out.spans.reserve(out.buffers.size());
  for (auto const& buf : out.buffers) {
    out.spans.emplace_back(static_cast<std::uint8_t const*>(buf.data()), buf.size());
  }
  return out;
}

/// Ranges for source @p i, or an empty span when the caller supplied none.
std::span<cudf::io::text::byte_range_info const> ranges_for(
  std::span<std::vector<cudf::io::text::byte_range_info> const> ranges, std::size_t i)
{
  return i < ranges.size() ? std::span<cudf::io::text::byte_range_info const>(ranges[i])
                           : std::span<cudf::io::text::byte_range_info const>{};
}

/// Bulk route: read every source's column chunks, then decode straight out of
/// those device buffers.
std::unique_ptr<cudf::table> materialize_bulk(
  std::span<parquet_source const> sources,
  cudf::io::parquet_reader_options const& options,
  std::span<std::vector<cudf::io::text::byte_range_info> const> ranges,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  read_accounting accounting;
  if (sources.size() == 1) {
    // Single file: the single-source reader, whose chunk data is flat.
    auto const& src   = sources.front();
    auto const chunks = fetch_chunks(src, options, ranges_for(ranges, 0), accounting, stream, mr);

    // Building the reader copies the footer and resolves the column selection on
    // the host, so it gets its own metadata range ahead of the decode.
    auto reader = [&] {
      nvtx_scoped_range const setup_range{"sirius::metadata::setup_reader"};
      return hybrid_scan_reader(*src.metadata, options);
    }();
    auto result = timed_decode(
      [&] {
        return reader.materialize_all_columns(
          cudf::host_span<cudf::size_type const>(src.row_group_indices.data(),
                                                 src.row_group_indices.size()),
          cudf::host_span<cudf::device_span<std::uint8_t const> const>(chunks.spans.data(),
                                                                       chunks.spans.size()),
          options,
          stream,
          mr);
      },
      stream);
    record_scan_counters(
      accounting, sources, column_names(result.metadata), result.tbl->view(), stream);
    return std::move(result.tbl);
  }

  require_same_parquet_schema(sources);

  // Several files in one split: the multi-file reader takes the row groups per
  // source and wants its chunk data flattened in source order, with each
  // source's chunks in the same row-group / column order the single-file reader
  // produces.  Fetching per source and appending in that order is exactly that
  // layout -- and it keeps one vectored request per file, which is the unit the
  // IO backend can coalesce (ranges from different files share no offsets).
  std::vector<cudf::io::parquet::FileMetaData> metadatas;
  std::vector<std::vector<cudf::size_type>> rg_per_src;
  std::vector<rmm::device_buffer> buffers;
  std::vector<cudf::device_span<std::uint8_t const>> spans;
  metadatas.reserve(sources.size());
  rg_per_src.reserve(sources.size());

  for (std::size_t i = 0; i < sources.size(); ++i) {
    auto chunks = fetch_chunks(sources[i], options, ranges_for(ranges, i), accounting, stream, mr);
    spans.insert(spans.end(), chunks.spans.begin(), chunks.spans.end());
    // Moving a device_buffer keeps its device pointer, so the spans stay valid;
    // the buffers just have to outlive the decode.
    std::move(chunks.buffers.begin(), chunks.buffers.end(), std::back_inserter(buffers));
    metadatas.push_back(*sources[i].metadata);
    rg_per_src.push_back(sources[i].row_group_indices);
  }

  auto reader = [&] {
    nvtx_scoped_range const setup_range{"sirius::metadata::setup_reader"};
    return hybrid_scan_multifile(
      cudf::host_span<cudf::io::parquet::FileMetaData const>(metadatas.data(), metadatas.size()),
      options);
  }();
  auto result = timed_decode(
    [&] {
      return reader.materialize_all_columns(
        cudf::host_span<std::vector<cudf::size_type> const>(rg_per_src.data(), rg_per_src.size()),
        cudf::host_span<cudf::device_span<std::uint8_t const> const>(spans.data(), spans.size()),
        options,
        stream,
        mr);
    },
    stream);
  record_scan_counters(
    accounting, sources, column_names(result.metadata), result.tbl->view(), stream);
  return std::move(result.tbl);
}

/// General route: let cudf read as it decodes, over whatever sources there are.
std::unique_ptr<cudf::table> materialize_general(std::span<parquet_source const> sources,
                                                 cudf::io::parquet_reader_options const& options,
                                                 ::cuda::stream_ref stream,
                                                 rmm::device_async_resource_ref mr)
{
  std::vector<std::unique_ptr<cudf::io::datasource>> cudf_sources;
  std::vector<cudf::io::parquet::FileMetaData> metadatas;
  std::vector<std::vector<cudf::size_type>> rg_per_src;
  cudf_sources.reserve(sources.size());
  metadatas.reserve(sources.size());
  rg_per_src.reserve(sources.size());

  for (auto const& src : sources) {
    cudf_sources.push_back(cudf::io::datasource::create(src.datasource.get()));
    metadatas.push_back(*src.metadata);
    rg_per_src.push_back(src.row_group_indices);
  }

  auto opts = options;
  opts.set_row_groups(std::move(rg_per_src));

  auto [table, _] =
    cudf::io::read_parquet(std::move(cudf_sources), std::move(metadatas), opts, stream, mr);
  return std::move(table);
}

// ---- Page-skipping route -----------------------------------------------------
//
// Leans on internals of cuDF's hybrid scan reader (cuDF v26.08.01,
// cpp/src/io/parquet/ and its experimental/ directory; file:line below):
//   * with the page index set up, cuDF parses the header of EVERY page of a
//     chunk at its OffsetIndex location inside the chunk buffer, reading only
//     PageHeader {1 type, 2 uncompressed_page_size, 3 compressed_page_size > 0,
//     5 DataPageHeader {1 num_values, 2 encoding, 3, 4 level encodings}} and
//     requiring a supported encoding (page_hdr.cu:426-507, 742-824;
//     reader_impl_preprocess_utils.cu:444-500);
//   * with use_data_page_mask::YES it neither decompresses nor decodes a page
//     whose OffsetIndex row range holds no true-or-null row of the row mask
//     (page_index_filter.cu:974-1183; reader_impl_chunking_utils.cu:121-146,
//     524-571; the decode kernels in reader_impl.cpp), and nulls those rows
//     before the filter drops them.
// So nothing past a pruned page's header is ever looked at, and a synthesized
// header is all a chunk buffer needs where the page was not read.

/// Whether every column chunk of @p footer records where its ColumnIndex and
/// OffsetIndex live, which loading the page index needs.
bool has_page_index(FileMetaData const& footer)
{
  return std::all_of(footer.row_groups.begin(), footer.row_groups.end(), [](auto const& row_group) {
    return std::all_of(
      row_group.columns.begin(), row_group.columns.end(), [](ColumnChunk const& chunk) {
        return chunk.offset_index_length > 0 && chunk.column_index_length > 0;
      });
  });
}

/// Whether @p footer has no repeated (list) fields: a synthesized header
/// counts one value per row, which holds only without repetition.
bool has_flat_schema(FileMetaData const& footer)
{
  return std::none_of(footer.schema.begin(), footer.schema.end(), [](auto const& element) {
    return element.max_repetition_level > 0;
  });
}

/// Whether the page-skipping route serves a bulk read of @p sources.
bool can_skip_pages(std::span<parquet_source const> sources,
                    cudf::io::parquet_reader_options const& options,
                    page_index_cache const* page_indexes)
{
  if (page_indexes == nullptr || !flowcsd::config().page_skipping) { return false; }
  if (!options.get_filter().has_value()) { return false; }
  return std::all_of(sources.begin(), sources.end(), [](parquet_source const& src) {
    return has_page_index(*src.metadata) && has_flat_schema(*src.metadata);
  });
}

/// @p src's footer with its page index read from the file and parsed in.
std::shared_ptr<FileMetaData const> load_page_index(parquet_source const& src,
                                                    cudf::io::parquet_reader_options const& options)
{
  nvtx_scoped_range const load_range{"sirius::metadata::load_page_index"};
  hybrid_scan_reader const reader(*src.metadata, options);
  auto const range = reader.page_index_byte_range();
  std::vector<std::uint8_t> bytes(static_cast<std::size_t>(range.size()));
  auto const bytes_read =
    src.datasource->host_read(static_cast<std::size_t>(range.offset()), bytes.size(), bytes.data());
  CUDF_EXPECTS(bytes_read == bytes.size(),
               "[parquet_materialize] short page index read from " + path_of(src));

  reader.setup_page_index(cudf::host_span<std::uint8_t const>(bytes.data(), bytes.size()));
  return std::make_shared<FileMetaData const>(reader.parquet_metadata());
}

/// @p src's footer carrying the page index of its selected row groups only.
///
/// The readers copy the footer they are given, and a whole file's page index
/// dwarfs one split's share of it.  cuDF consults the page index of the
/// selected row groups only (page_index_filter_utils.cu:27-168,
/// reader_impl_helpers.cpp:703-841).
FileMetaData with_selected_page_index(parquet_source const& src, FileMetaData const& indexed)
{
  auto footer = *src.metadata;
  for (auto const rg : src.row_group_indices) {
    auto& columns               = footer.row_groups[rg].columns;
    auto const& indexed_columns = indexed.row_groups[rg].columns;
    for (std::size_t c = 0; c < columns.size(); ++c) {
      columns[c].offset_index = indexed_columns[c].offset_index;
      columns[c].column_index = indexed_columns[c].column_index;
    }
  }
  return footer;
}

/// @ref locate_chunks over every source, for byte ranges flattened in source
/// order with @p range_sources naming each range's source -- the multi-file
/// reader's layout.
std::vector<located_chunk> locate_all_chunks(
  std::vector<FileMetaData> const& footers,
  std::vector<std::vector<cudf::size_type>> const& row_groups,
  std::vector<cudf::io::text::byte_range_info> const& ranges,
  std::vector<cudf::size_type> const& range_sources)
{
  std::vector<located_chunk> located;
  located.reserve(ranges.size());
  std::size_t begin                = 0;
  cudf::size_type first_source_row = 0;
  for (std::size_t source = 0; source < footers.size(); ++source) {
    auto end = begin;
    while (end < ranges.size() && std::cmp_equal(range_sources[end], source)) {
      ++end;
    }
    auto const source_ranges = std::span(ranges).subspan(begin, end - begin);
    auto const source_chunks =
      locate_chunks(footers[source], row_groups[source], source_ranges, source, first_source_row);
    located.insert(located.end(), source_chunks.begin(), source_chunks.end());
    for (auto const rg : row_groups[source]) {
      first_source_row += static_cast<cudf::size_type>(footers[source].row_groups[rg].num_rows);
    }
    begin = end;
  }
  CUDF_EXPECTS(begin == ranges.size(),
               "[parquet_materialize] reader byte ranges are not in source order");
  return located;
}

/// The encoding a synthesized header names for a pruned data page of a chunk.
///
/// cuDF never decodes a pruned page, but it rejects unsupported encodings and
/// picks a decode-kernel bit from every page header (page_hdr.cu:211-269,
/// 793-819), so the header names an encoding the chunk's real data pages use:
/// the first data-page entry of encoding_stats or, without them, the encoding
/// list minus the level encodings (RLE, BIT_PACKED) and, for a dictionary
/// chunk, minus the dictionary page's own entry.
Encoding data_page_encoding(ColumnChunkMetaData const& meta, bool has_dictionary_page)
{
  if (meta.encoding_stats.has_value()) {
    for (auto const& stats : *meta.encoding_stats) {
      if (stats.page_type == PageType::DATA_PAGE || stats.page_type == PageType::DATA_PAGE_V2) {
        return stats.encoding;
      }
    }
  }
  auto const& encodings = meta.encodings;
  if (has_dictionary_page) {
    // Dictionary-encoded data pages: RLE_DICTIONARY from format 2 writers,
    // PLAIN_DICTIONARY from format 1 writers.
    bool const rle_dictionary =
      std::find(encodings.begin(), encodings.end(), Encoding::RLE_DICTIONARY) != encodings.end();
    return rle_dictionary ? Encoding::RLE_DICTIONARY : Encoding::PLAIN_DICTIONARY;
  }
  for (auto const encoding : encodings) {
    if (encoding != Encoding::RLE && encoding != Encoding::BIT_PACKED) { return encoding; }
  }
  // Only level encodings listed: an RLE-encoded boolean column.
  return Encoding::RLE;
}

// Thrift compact protocol as cuDF's page header parser reads it
// (page_hdr.cu:78-104, 402-417): a field header byte is
// (field-id delta << 4) | type, an i32 is a zigzag varint, and a struct ends
// with a stop byte.
constexpr std::uint8_t THRIFT_TYPE_I32    = 5;
constexpr std::uint8_t THRIFT_TYPE_STRUCT = 12;
constexpr std::uint8_t THRIFT_STOP        = 0;
/// PageHeader.data_page_header is field 5, two ids after compressed_page_size.
constexpr std::uint8_t DATA_PAGE_HEADER_FIELD_DELTA = 2;
/// Bytes of a synthesized header besides its two page sizes and its row count.
constexpr std::int32_t SYNTHESIZED_HEADER_FIXED_BYTES = 14;

/// Zigzag form of a Thrift i32.
std::uint32_t zigzag(std::int32_t value)
{
  return (static_cast<std::uint32_t>(value) << 1) ^ static_cast<std::uint32_t>(value >> 31);
}

/// Bytes of the shortest varint of @p value's zigzag form.
std::int32_t i32_bytes(std::int32_t value)
{
  auto bits         = zigzag(value);
  std::int32_t size = 1;
  while (bits >= 0x80) {
    bits >>= 7;
    ++size;
  }
  return size;
}

void put_byte(page_header_write& header, std::uint8_t byte) { header.bytes[header.size++] = byte; }

/// Append an i32 field @p field_delta ids after the previous field, its varint
/// padded to @p width bytes (at least the shortest form).  cuDF keeps reading
/// varint bytes while the continuation bit is set (page_hdr.cu:78-87), so a
/// padded varint reads back the same value.
void put_i32_field(page_header_write& header,
                   std::uint8_t field_delta,
                   std::int32_t value,
                   std::int32_t width)
{
  put_byte(header, static_cast<std::uint8_t>((field_delta << 4) | THRIFT_TYPE_I32));
  auto bits = zigzag(value);
  for (std::int32_t i = 1; i < width; ++i) {
    put_byte(header, static_cast<std::uint8_t>((bits & 0x7F) | 0x80));
    bits >>= 7;
  }
  put_byte(header, static_cast<std::uint8_t>(bits));
}

/// Thrift compact-protocol PageHeader standing in for a pruned V1 data page
/// that held @p num_rows rows in @p page_bytes bytes (its OffsetIndex
/// compressed_page_size, header included), to be written at @p destination:
///
///   15 00      PageHeader.type = DATA_PAGE
///   15 <w>     PageHeader.uncompressed_page_size = body
///   15 <w>     PageHeader.compressed_page_size = body
///   2C         PageHeader.data_page_header: struct, field id +2
///   15 <r>       DataPageHeader.num_values = num_rows
///   15 <e>       DataPageHeader.encoding = encoding
///   15 06        DataPageHeader.definition_level_encoding = RLE
///   15 06        DataPageHeader.repetition_level_encoding = RLE
///   00           end of DataPageHeader
///   00         end of PageHeader
///
/// Values are zigzag varints; the two sizes are padded to w, the varint length
/// of page_bytes, so the header length (14 + 2w + r bytes) is known before
/// body = page_bytes - header length is.  Header plus body then fill the page's
/// OffsetIndex extent exactly, so cuDF's sequential header walk
/// (page_hdr.cu:577-647) also lands on the next page.
page_header_write synthesized_page_header(std::uint8_t* destination,
                                          std::int32_t page_bytes,
                                          std::int32_t num_rows,
                                          Encoding encoding)
{
  auto const size_width   = i32_bytes(page_bytes);
  auto const rows_width   = i32_bytes(num_rows);
  auto const header_bytes = SYNTHESIZED_HEADER_FIXED_BYTES + 2 * size_width + rows_width;
  auto const body_bytes   = page_bytes - header_bytes;
  // The page's real header carried these fields too, so only a page of a few
  // bytes could leave no room for a body.
  CUDF_EXPECTS(body_bytes > 0,
               "[parquet_materialize] data page too small for a synthesized header");

  page_header_write header{destination, 0, {}};
  put_i32_field(header, 1, static_cast<std::int32_t>(PageType::DATA_PAGE), 1);
  put_i32_field(header, 1, body_bytes, size_width);
  put_i32_field(header, 1, body_bytes, size_width);
  put_byte(header,
           static_cast<std::uint8_t>((DATA_PAGE_HEADER_FIELD_DELTA << 4) | THRIFT_TYPE_STRUCT));
  put_i32_field(header, 1, num_rows, rows_width);
  put_i32_field(header, 1, static_cast<std::int32_t>(encoding), 1);
  put_i32_field(header, 1, static_cast<std::int32_t>(Encoding::RLE), 1);
  put_i32_field(header, 1, static_cast<std::int32_t>(Encoding::RLE), 1);
  put_byte(header, THRIFT_STOP);
  put_byte(header, THRIFT_STOP);
  CUDF_EXPECTS(std::cmp_equal(header.size, header_bytes),
               "[parquet_materialize] synthesized header length disagrees with its layout");
  return header;
}

/// Row-mask row ranges of the data pages of @p chunks, chunk after chunk.  Page
/// k of a chunk covers rows [first_row_index_k, first_row_index_k+1) of its row
/// group, the last page ending at the row group's row count: the ranges cuDF
/// builds its data page mask from (page_index_filter_utils.cu:118-168).
std::vector<page_row_range> page_row_ranges(std::span<located_chunk const> chunks)
{
  std::vector<page_row_range> ranges;
  for (auto const& chunk : chunks) {
    auto const& locations = chunk.chunk->offset_index.value().page_locations;
    for (std::size_t k = 0; k < locations.size(); ++k) {
      auto const end_row =
        k + 1 < locations.size() ? locations[k + 1].first_row_index : chunk.num_rows;
      ranges.push_back(
        {static_cast<cudf::size_type>(chunk.first_mask_row + locations[k].first_row_index),
         static_cast<cudf::size_type>(chunk.first_mask_row + end_row)});
    }
  }
  return ranges;
}

/// Device buffers the size of whole chunks, one per entry of @p chunks.  The
/// whole size keeps file offsets inside a chunk 1:1 with buffer offsets, which
/// is how cuDF finds each page from the OffsetIndex
/// (reader_impl_preprocess_utils.cu:449-484).
fetched_chunks allocate_chunk_buffers(std::span<located_chunk const> chunks,
                                      ::cuda::stream_ref stream,
                                      rmm::device_async_resource_ref mr)
{
  // Device memory for the same reason as in fetch_chunks: the datasource reads into these buffers.
  auto const read_buffer_mr = sirius::memory::gds_read_buffer_resource(mr);
  fetched_chunks out;
  out.buffers.reserve(chunks.size());
  out.spans.reserve(chunks.size());
  for (auto const& chunk : chunks) {
    auto const& buffer = out.buffers.emplace_back(chunk.size, stream, read_buffer_mr);
    out.spans.emplace_back(static_cast<std::uint8_t const*>(buffer.data()), buffer.size());
  }
  return out;
}

/// Reads and header writes that fill one step's chunk buffers.
struct chunk_fill_plan {
  std::vector<std::vector<io::slice>> reads_per_source;  ///< one vectored read per source
  std::vector<page_header_write> headers;                ///< one per pruned page
};

/// Add to @p plan what fills @p chunk's @p buffer: runs of adjacent bytes to
/// read -- the dictionary region [chunk start, first data page), which cuDF
/// always decodes, then the surviving pages -- and a synthesized header for
/// every pruned page.  The chunk's pages are entries @p first_page onward of
/// @p pages and @p surviving.  Returns the rows in its surviving pages.
std::int64_t plan_chunk_fill(located_chunk const& chunk,
                             std::uint8_t* buffer,
                             std::vector<page_row_range> const& pages,
                             std::vector<bool> const& surviving,
                             std::size_t first_page,
                             chunk_fill_plan& plan)
{
  auto const& locations = chunk.chunk->offset_index.value().page_locations;
  CUDF_EXPECTS(!locations.empty(), "[parquet_materialize] column chunk without data pages");
  bool const has_dictionary = locations.front().offset > chunk.file_offset;
  auto const encoding       = data_page_encoding(chunk.chunk->meta_data, has_dictionary);
  auto& reads               = plan.reads_per_source[chunk.source];
  auto const add_read       = [&](std::int64_t begin, std::int64_t end) {
    if (end <= begin) { return; }
    reads.emplace_back(static_cast<std::size_t>(begin),
                       static_cast<std::size_t>(end - begin),
                       buffer + (begin - chunk.file_offset));
  };

  std::int64_t rows_decoded = 0;
  std::int64_t run_begin    = chunk.file_offset;
  std::int64_t run_end      = locations.front().offset;
  for (std::size_t k = 0; k < locations.size(); ++k) {
    auto const& location = locations[k];
    auto const& rows     = pages[first_page + k];
    auto const page_rows = rows.end_row - rows.first_row;
    auto const page_end  = location.offset + location.compressed_page_size;
    if (!surviving[first_page + k]) {
      // Pruned: end the run here and let a header stand in for the page.
      add_read(run_begin, run_end);
      run_begin = page_end;
      run_end   = page_end;
      plan.headers.push_back(synthesized_page_header(buffer + (location.offset - chunk.file_offset),
                                                     location.compressed_page_size,
                                                     page_rows,
                                                     encoding));
      continue;
    }
    // Surviving: extend the run; pages adjacent in the file share one slice.
    if (location.offset != run_end) {
      add_read(run_begin, run_end);
      run_begin = location.offset;
    }
    run_end = page_end;
    rows_decoded += page_rows;
  }
  add_read(run_begin, run_end);
  return rows_decoded;
}

/// Issue each source's reads as ONE vectored device read and wait for it,
/// source after source as on the plain bulk route.
void read_per_source(std::span<parquet_source const> sources,
                     std::vector<std::vector<io::slice>> const& reads_per_source,
                     ::cuda::stream_ref stream)
{
  for (std::size_t source = 0; source < sources.size(); ++source) {
    auto const& reads = reads_per_source[source];
    if (reads.empty()) { continue; }
    std::ignore = sources[source].datasource->device_read_ranges_async(reads, stream).get();
  }
}

/// Read one step's column chunks (the filter or the payload columns) without
/// the data pages that hold no surviving row of @p row_mask.
///
/// Correctness invariant: the pages read are a superset of the pages cuDF
/// decodes.  With use_data_page_mask::YES cuDF decodes a page iff its
/// OffsetIndex row range holds a true-or-null row of the row mask it is given
/// (page_index_filter.cu:974-1183).  The caller passes this function that same
/// row mask, and pages_with_surviving_rows applies that rule over the same
/// OffsetIndex row ranges.  Every other page keeps a parseable synthesized
/// header, since cuDF parses every page header of a chunk before masking.
fetched_chunks fetch_surviving_pages(std::span<parquet_source const> sources,
                                     std::span<located_chunk const> chunks,
                                     cudf::column_view const& row_mask,
                                     read_accounting& accounting,
                                     ::cuda::stream_ref stream,
                                     rmm::device_async_resource_ref mr)
{
  // Which data pages hold a surviving row.
  auto const pages     = page_row_ranges(chunks);
  auto const surviving = pages_with_surviving_rows(row_mask, pages, stream, mr);
  auto const pages_read = std::count(surviving.begin(), surviving.end(), true);

  // No page survives, so every row is pruned: cuDF then returns an empty table
  // without touching chunk data (hybrid_scan_impl.cpp:527-535, 565-573).
  if (pages_read == 0) {
    for (auto const& chunk : chunks) {
      auto const chunk_pages = chunk.chunk->offset_index.value().page_locations.size();
      accounting.add_chunk(*chunk.chunk, 0, 0, chunk_pages, 0);
    }
    return {};
  }

  // Plan the reads and headers that fill whole-chunk buffers.  A chunk whose
  // pages all survive is one run: a single whole-chunk slice, as on the plain
  // bulk route.
  auto out = allocate_chunk_buffers(chunks, stream, mr);
  chunk_fill_plan plan{std::vector<std::vector<io::slice>>(sources.size()), {}};
  std::size_t first_page = 0;
  for (std::size_t c = 0; c < chunks.size(); ++c) {
    auto* const buffer        = static_cast<std::uint8_t*>(out.buffers[c].data());
    auto const& source_reads  = plan.reads_per_source[chunks[c].source];
    auto const reads_before   = source_reads.size();
    auto const rows_decoded   = plan_chunk_fill(chunks[c], buffer, pages, surviving, first_page, plan);
    std::uint64_t chunk_bytes = 0;  // what this chunk asks of the datasource
    for (auto r = reads_before; r < source_reads.size(); ++r) {
      chunk_bytes += source_reads[r].size();
    }
    auto const chunk_pages = chunks[c].chunk->offset_index.value().page_locations.size();
    auto const chunk_first = surviving.begin() + static_cast<std::ptrdiff_t>(first_page);
    auto const chunk_read =
      std::count(chunk_first, chunk_first + static_cast<std::ptrdiff_t>(chunk_pages), true);
    accounting.add_chunk(*chunks[c].chunk,
                         rows_decoded,
                         chunk_bytes,
                         chunk_pages,
                         static_cast<std::uint64_t>(chunk_read));
    first_page += chunk_pages;
  }

  // Headers and reads fill disjoint bytes of the buffers, so either may go first.
  write_page_headers(plan.headers, stream, mr);
  read_per_source(sources, plan.reads_per_source, stream);
  return out;
}

/// The chunk data of @p chunks as the readers take it.
cudf::host_span<cudf::device_span<std::uint8_t const> const> chunk_data(
  fetched_chunks const& chunks)
{
  return {chunks.spans.data(), chunks.spans.size()};
}

/// The columns @p options reads, in output order: its projection, or every
/// top-level column of the schema when it projects nothing (cuDF's order then,
/// reader_impl_helpers.cpp:2075-2079).
std::vector<std::string> output_column_names(FileMetaData const& footer,
                                             cudf::io::parquet_reader_options const& options)
{
  if (options.get_column_names().has_value()) { return *options.get_column_names(); }
  std::vector<std::string> names;
  for (auto const child : footer.schema.front().children_idx) {
    names.push_back(footer.schema[child].name);
  }
  return names;
}

/// Position of the column named @p name in a reader output, if it is there.
std::optional<std::size_t> column_position(cudf::io::table_metadata const& metadata,
                                           std::string const& name)
{
  auto const& columns = metadata.schema_info;
  auto const found    = std::find_if(
    columns.begin(), columns.end(), [&](auto const& column) { return column.name == name; });
  if (found == columns.end()) { return std::nullopt; }
  return static_cast<std::size_t>(found - columns.begin());
}

/// Whether some output column is not a filter column, i.e. a payload step is needed.
bool has_payload_columns(std::vector<std::string> const& names,
                         cudf::io::table_metadata const& filter_metadata)
{
  return std::any_of(names.begin(), names.end(), [&](auto const& name) {
    return !column_position(filter_metadata, name).has_value();
  });
}

/// The output table: the columns @p names in order, each moved out of the
/// filter or the payload table.  These are the columns, rows and row order
/// materialize_all_columns returns for the same options: both steps decode the
/// same selection and keep, in row order, the rows the filter accepts.  Column
/// selection by index and the prepended index columns, which Sirius never
/// sets, are not handled.
std::unique_ptr<cudf::table> assemble_output(std::vector<std::string> const& names,
                                             cudf::io::table_with_metadata filter,
                                             std::optional<cudf::io::table_with_metadata> payload)
{
  auto filter_columns = filter.tbl->release();
  std::vector<std::unique_ptr<cudf::column>> payload_columns;
  if (payload.has_value()) { payload_columns = payload->tbl->release(); }

  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.reserve(names.size());
  for (auto const& name : names) {
    if (auto const position = column_position(filter.metadata, name); position.has_value()) {
      columns.push_back(std::move(filter_columns[*position]));
      continue;
    }
    auto const position =
      payload.has_value() ? column_position(payload->metadata, name) : std::nullopt;
    CUDF_EXPECTS(position.has_value(),
                 "[parquet_materialize] output column '" + name +
                   "' is in neither the filter nor the payload table");
    columns.push_back(std::move(payload_columns[*position]));
  }
  return std::make_unique<cudf::table>(std::move(columns));
}

/// Page-skipping route (see materialize_parquet): filter columns read without
/// the pages the page statistics rule out, decoded and filtered; then payload
/// columns read without the pages holding no row the filter kept.
std::unique_ptr<cudf::table> materialize_page_skipping(
  std::span<parquet_source const> sources,
  cudf::io::parquet_reader_options const& options,
  page_index_cache& page_indexes,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  using cudf::io::parquet::experimental::use_data_page_mask;
  require_same_parquet_schema(sources);

  // One reader over every source; its footers carry the selected row groups' page index.
  std::vector<FileMetaData> footers;
  std::vector<std::vector<cudf::size_type>> row_groups;
  footers.reserve(sources.size());
  row_groups.reserve(sources.size());
  for (auto const& src : sources) {
    auto const indexed = page_indexes.footer_with_page_index(src, options);
    footers.push_back(with_selected_page_index(src, *indexed));
    row_groups.push_back(src.row_group_indices);
  }
  hybrid_scan_multifile const reader(
    cudf::host_span<FileMetaData const>(footers.data(), footers.size()), options);
  cudf::host_span<std::vector<cudf::size_type> const> const selection(row_groups.data(),
                                                                      row_groups.size());
  read_accounting accounting;

  // Rows the page statistics cannot rule out (null where they cannot decide).
  auto row_mask = reader.build_row_mask_with_page_index_stats(selection, options, stream, mr);

  // Filter step: read and decode the filter columns.  The reader narrows the
  // row mask to the rows the filter keeps.
  auto const [filter_ranges, filter_sources] =
    reader.filter_column_chunks_byte_ranges(selection, options);
  auto const filter_chunks = locate_all_chunks(footers, row_groups, filter_ranges, filter_sources);
  auto const filter_data =
    fetch_surviving_pages(sources, filter_chunks, row_mask->view(), accounting, stream, mr);
  auto row_mask_view = row_mask->mutable_view();
  auto filter_table  = timed_decode(
    [&] {
      return reader.materialize_filter_columns(selection,
                                               chunk_data(filter_data),
                                               row_mask_view,
                                               use_data_page_mask::YES,
                                               options,
                                               stream,
                                               mr);
    },
    stream);
  // The reader left every row of the mask valid (hybrid_scan_preprocess.cu:376-386)
  // but recorded the new null count only in its own copy of the view.
  row_mask->set_null_count(0);

  // Payload step: read and decode the other output columns for the rows the filter kept.
  auto const names = output_column_names(footers.front(), options);
  std::optional<cudf::io::table_with_metadata> payload_table;
  if (has_payload_columns(names, filter_table.metadata)) {
    auto const [payload_ranges, payload_sources] =
      reader.payload_column_chunks_byte_ranges(selection, options);
    auto const payload_chunks =
      locate_all_chunks(footers, row_groups, payload_ranges, payload_sources);
    auto const payload_data =
      fetch_surviving_pages(sources, payload_chunks, row_mask->view(), accounting, stream, mr);
    payload_table = timed_decode(
      [&] {
        return reader.materialize_payload_columns(selection,
                                                  chunk_data(payload_data),
                                                  row_mask->view(),
                                                  use_data_page_mask::YES,
                                                  options,
                                                  stream,
                                                  mr);
      },
      stream);
  }

  auto output = assemble_output(names, std::move(filter_table), std::move(payload_table));
  record_scan_counters(accounting, sources, names, output->view(), stream);
  return output;
}

}  // namespace

std::shared_ptr<FileMetaData const> page_index_cache::footer_with_page_index(
  parquet_source const& src, cudf::io::parquet_reader_options const& options)
{
  std::shared_ptr<entry> file_entry;
  {
    std::lock_guard const lock(_mutex);
    auto& slot = _by_path[path_of(src)];
    if (!slot) { slot = std::make_shared<entry>(); }
    file_entry = slot;
  }
  // Loaded outside the map lock so different files load in parallel; call_once
  // makes concurrent first uses of one file share a single load.
  std::call_once(file_entry->loaded,
                 [&] { file_entry->footer = load_page_index(src, options); });
  return file_entry->footer;
}

void require_same_parquet_schema(std::span<parquet_source const> sources)
{
  if (sources.size() < 2) { return; }
  auto const& first = sources.front().metadata->schema;
  for (auto const& src : sources.subspan(1)) {
    auto const& schema = src.metadata->schema;
    if (schema == first) { continue; }
    std::string const prefix = "[parquet_materialize] All sources must have the same schema: '" +
                               path_of(sources.front()) + "' and '" + path_of(src) + "' ";
    if (schema.size() != first.size()) {
      throw std::runtime_error(prefix + "have " + std::to_string(first.size()) + " and " +
                               std::to_string(schema.size()) +
                               " schema elements (including the root)");
    }
    auto const [lhs, rhs] = std::mismatch(first.begin(), first.end(), schema.begin(), schema.end());
    std::string detail    = describe(*lhs) + " vs " + describe(*rhs);
    if (lhs->name == rhs->name && lhs->type == rhs->type) {
      detail += "; they differ in annotation, width or nesting";
    }
    throw std::runtime_error(prefix + "differ at schema element " +
                             std::to_string(lhs - first.begin()) + " (" + detail + ")");
  }
}

std::unique_ptr<cudf::table> materialize_parquet(
  std::span<parquet_source const> sources,
  cudf::io::parquet_reader_options const& options,
  std::span<std::vector<cudf::io::text::byte_range_info> const> ranges,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr,
  page_index_cache* page_indexes)
{
  if (sources.empty()) { return nullptr; }
  if (prefers_bulk_materialize(sources, options)) {
    if (can_skip_pages(sources, options, page_indexes)) {
      return materialize_page_skipping(sources, options, *page_indexes, stream, mr);
    }
    return materialize_bulk(sources, options, ranges, stream, mr);
  }
  return materialize_general(sources, options, stream, mr);
}

// ---- Key Idea 1: Parquet scans on the eight SmartSSD FPGAs -------------------------------------

namespace {

namespace csd = flowcsd::csd;

constexpr std::size_t CSD_MAX_FILE_WORKERS = 16;  // concurrent file scans of one split (8 cards x 2)

/// One predicate of a CSD catalog scan: either an interval/pattern predicate on a Parquet column (`bitmap_mode == 0`)
/// or an external row-group survival bitmap (`bitmap_mode == 1` LOAD, `2` AND).
struct csd_catalog_predicate {
  std::string column;
  std::uint8_t bitmap_mode = 0;
  std::vector<csd::Interval> intervals;
};

/// One scan of the CSD catalog (board/csd_scan_catalog.txt).
struct csd_catalog_scan {
  std::string query, table, name;
  std::vector<std::string> projected;
  std::vector<csd_catalog_predicate> predicates;
};

[[noreturn]] void csd_fail(std::string const& message)
{
  throw std::runtime_error("[materialize_csd_fpga] " + message);
}

std::string required_env(char const* name)
{
  char const* value = std::getenv(name);
  if (value == nullptr || *value == '\0') { csd_fail(std::string(name) + " is not set"); }
  return value;
}

std::vector<csd_catalog_scan> const& csd_catalog()
{
  static std::vector<csd_catalog_scan> const catalog = [] {
    auto const path = required_env("FLOWCSD_CSD_CATALOG");
    std::ifstream in(path);
    if (!in) { csd_fail("cannot open " + path); }
    std::vector<csd_catalog_scan> scans;
    std::string line;
    while (std::getline(in, line)) {
      std::istringstream fields(line);
      std::string keyword;
      if (!(fields >> keyword) || keyword[0] == '#' || keyword == "end") { continue; }
      if (keyword == "scan") {
        csd_catalog_scan scan;
        std::size_t count = 0;
        fields >> scan.query >> scan.table >> scan.name >> count;
        scan.projected.resize(count);
        for (auto& column : scan.projected) { fields >> column; }
        scans.push_back(std::move(scan));
      } else if (keyword == "pred" && !scans.empty()) {
        std::string column;
        std::size_t count = 0;
        fields >> column >> count;
        std::vector<csd::Interval> intervals(count);
        for (auto& iv : intervals) { fields >> iv.low >> iv.high; }
        scans.back().predicates.push_back({std::move(column), 0, std::move(intervals)});
      } else if (keyword == "pred_bitmap" && !scans.empty()) {
        std::string op, label;
        fields >> op >> label;
        std::uint8_t const mode = (op == "bitmap_load") ? 1 : ((op == "bitmap_and") ? 2 : 0);
        if (mode == 0) { csd_fail("unknown pred_bitmap op '" + op + "' in " + line); }
        scans.back().predicates.push_back({std::move(label), mode, {}});
      } else {
        csd_fail("malformed catalog line: " + line);
      }
      if (fields.fail()) { csd_fail("malformed catalog line: " + line); }
    }
    return scans;
  }();
  return catalog;
}

/// $FLOWCSD_QUERY as q01..q22.
std::string current_flowcsd_query()
{
  auto query = required_env("FLOWCSD_QUERY");
  if (query.size() == 2 && query[0] == 'q') { query = "q0" + query.substr(1); }
  return query;
}

/// Names of the OPTIONAL leaf columns in a footer's serialized schema (the FileMetaData `schema` list in Thrift
/// compact encoding, as `parquet_metadata::original_schema` keeps it). Why not `FileMetaData::schema`:
/// hybrid_scan_reader rewrites every REQUIRED field to OPTIONAL there, and a REQUIRED column has no definition
/// levels in its pages, so the engine must be told the file's own repetition (a wrong level stalled the engine).
std::unordered_set<std::string> csd_optional_columns(std::span<uint8_t const> schema)
{
  if (schema.empty()) { csd_fail("no serialized footer schema to read column repetition from"); }
  std::size_t at = 0;
  auto byte = [&]() -> uint8_t {
    if (at >= schema.size()) { csd_fail("truncated serialized schema"); }
    return schema[at++];
  };
  auto varint = [&]() -> uint64_t {
    uint64_t value = 0;
    for (unsigned shift = 0; shift < 64; shift += 7) {
      auto const b = byte();
      value |= uint64_t(b & 127) << shift;
      if (!(b & 128)) { return value; }
    }
    csd_fail("invalid varint in serialized schema");
  };
  auto zigzag = [](uint64_t z) { return static_cast<int64_t>(z >> 1) ^ -static_cast<int64_t>(z & 1); };
  // Skips one value of compact type `type` (field-header form for booleans when `in_field`).
  std::function<void(unsigned, bool)> skip = [&](unsigned type, bool in_field) {
    switch (type) {
      case 1:
      case 2: if (!in_field) { byte(); } return;
      case 3: byte(); return;
      case 4:
      case 5:
      case 6: varint(); return;
      case 7: at += 8; return;
      case 8: at += varint(); return;
      case 9:
      case 10: {
        auto const header = byte();
        uint64_t count    = header >> 4;
        if (count == 15) { count = varint(); }
        for (uint64_t i = 0; i < count; ++i) { skip(header & 15, false); }
        return;
      }
      case 11: {
        auto const count = varint();
        if (count == 0) { return; }
        auto const types = byte();
        for (uint64_t i = 0; i < count; ++i) {
          skip(types >> 4, false);
          skip(types & 15, false);
        }
        return;
      }
      case 12:
        for (;;) {
          auto const field_header = byte();
          if (field_header == 0) { return; }
          if ((field_header >> 4) == 0) { varint(); }  // long-form field id
          skip(field_header & 15, true);
        }
      default: csd_fail("invalid compact type in serialized schema");
    }
  };
  // list<SchemaElement>: field 3 is repetition_type (1 = OPTIONAL), field 4 the name, field 5 num_children.
  auto const header = byte();
  uint64_t count    = header >> 4;
  if (count == 15) { count = varint(); }
  if ((header & 15) != 12) { csd_fail("serialized schema is not a list of structs"); }
  std::unordered_set<std::string> optional;
  for (uint64_t e = 0; e < count; ++e) {
    int64_t repetition = 0, children = 0;
    std::string name;
    for (int64_t field = 0;;) {
      auto const field_header = byte();
      if (field_header == 0) { break; }
      field = (field_header >> 4) ? field + (field_header >> 4) : zigzag(varint());
      unsigned const type = field_header & 15;
      if (field == 3 && type == 5) {
        repetition = zigzag(varint());
      } else if (field == 4 && type == 8) {
        auto const length = varint();
        if (length > schema.size() - at) { csd_fail("truncated name in serialized schema"); }
        name.assign(reinterpret_cast<char const*>(schema.data() + at), length);
        at += length;
      } else if (field == 5 && type == 5) {
        children = zigzag(varint());
      } else {
        skip(type, true);
      }
    }
    if (e > 0 && children == 0 && repetition == 1) { optional.insert(name); }
  }
  return optional;
}

/// The catalog entry of this query's scan of @p table. Scans of one table in one query share their predicates
/// except Q22 customer, told apart by their projected columns; anything else ambiguous stops the query.
csd_catalog_scan const& csd_matching_scan(
  std::string const& table, std::vector<std::string> const& unique_columns)
{
  auto const query = current_flowcsd_query();
  std::vector<csd_catalog_scan const*> candidates;
  for (auto const& scan : csd_catalog()) {
    if (scan.query == query && scan.table == table) { candidates.push_back(&scan); }
  }
  if (candidates.empty()) { csd_fail("no catalog scan of " + table + " in " + query); }
  auto const same_predicates = [&](csd_catalog_scan const* scan) {
    auto const& a = scan->predicates;
    auto const& b = candidates.front()->predicates;
    return a.size() == b.size() &&
           std::equal(a.begin(), a.end(), b.begin(), [](auto const& x, auto const& y) {
             return x.column == y.column && x.bitmap_mode == y.bitmap_mode &&
                    x.intervals.size() == y.intervals.size() &&
                    std::equal(x.intervals.begin(), x.intervals.end(), y.intervals.begin(),
                               [](auto const& i, auto const& j) { return i.low == j.low && i.high == j.high; });
           });
  };
  if (std::all_of(candidates.begin(), candidates.end(), same_predicates)) {
    return *candidates.front();
  }
  for (auto const* scan : candidates) {
    auto projected = scan->projected;
    auto wanted    = unique_columns;
    std::sort(projected.begin(), projected.end());
    std::sort(wanted.begin(), wanted.end());
    if (projected == wanted) { return *scan; }
  }
  csd_fail("scans of " + table + " in " + query + " differ in predicates and none projects exactly the scan's columns");
}

cudf::data_type csd_cudf_type(FileMetaData const& footer, std::string const& name)
{
  for (auto const& elem : footer.schema) {
    if (elem.name != name) { continue; }
    bool const is_decimal =
      (elem.converted_type.has_value() && *elem.converted_type == cudf::io::parquet::ConvertedType::DECIMAL) ||
      (elem.logical_type.has_value() && elem.logical_type->type == cudf::io::parquet::LogicalType::DECIMAL);
    if (is_decimal) { return cudf::data_type{cudf::type_id::DECIMAL64, -elem.decimal_scale}; }
    bool const is_date =
      (elem.converted_type.has_value() && *elem.converted_type == cudf::io::parquet::ConvertedType::DATE) ||
      (elem.logical_type.has_value() && elem.logical_type->type == cudf::io::parquet::LogicalType::DATE);
    if (is_date) { return cudf::data_type{cudf::type_id::TIMESTAMP_DAYS}; }
    if (elem.logical_type.has_value() && elem.logical_type->type == cudf::io::parquet::LogicalType::TIMESTAMP &&
        elem.logical_type->timestamp_type.has_value()) {
      switch (elem.logical_type->timestamp_type->unit.type) {
        case cudf::io::parquet::TimeUnit::MILLIS: return cudf::data_type{cudf::type_id::TIMESTAMP_MILLISECONDS};
        case cudf::io::parquet::TimeUnit::NANOS: return cudf::data_type{cudf::type_id::TIMESTAMP_NANOSECONDS};
        default: return cudf::data_type{cudf::type_id::TIMESTAMP_MICROSECONDS};
      }
    }
    if (elem.converted_type.has_value()) {
      switch (*elem.converted_type) {
        case cudf::io::parquet::ConvertedType::TIMESTAMP_MILLIS:
          return cudf::data_type{cudf::type_id::TIMESTAMP_MILLISECONDS};
        case cudf::io::parquet::ConvertedType::TIMESTAMP_MICROS:
          return cudf::data_type{cudf::type_id::TIMESTAMP_MICROSECONDS};
        default: break;
      }
    }
    if (elem.logical_type.has_value() && elem.logical_type->type == cudf::io::parquet::LogicalType::INTEGER &&
        elem.logical_type->int_type.has_value()) {
      auto const bw   = elem.logical_type->int_type->bitWidth;
      bool const sign = elem.logical_type->int_type->isSigned;
      if (bw == 8) { return cudf::data_type{sign ? cudf::type_id::INT8 : cudf::type_id::UINT8}; }
      if (bw == 16) { return cudf::data_type{sign ? cudf::type_id::INT16 : cudf::type_id::UINT16}; }
      if (bw == 32) { return cudf::data_type{sign ? cudf::type_id::INT32 : cudf::type_id::UINT32}; }
      if (bw == 64) { return cudf::data_type{sign ? cudf::type_id::INT64 : cudf::type_id::UINT64}; }
    }
    if (elem.converted_type.has_value()) {
      switch (*elem.converted_type) {
        case cudf::io::parquet::ConvertedType::INT_8: return cudf::data_type{cudf::type_id::INT8};
        case cudf::io::parquet::ConvertedType::UINT_8: return cudf::data_type{cudf::type_id::UINT8};
        case cudf::io::parquet::ConvertedType::INT_16: return cudf::data_type{cudf::type_id::INT16};
        case cudf::io::parquet::ConvertedType::UINT_16: return cudf::data_type{cudf::type_id::UINT16};
        case cudf::io::parquet::ConvertedType::INT_32: return cudf::data_type{cudf::type_id::INT32};
        case cudf::io::parquet::ConvertedType::UINT_32: return cudf::data_type{cudf::type_id::UINT32};
        case cudf::io::parquet::ConvertedType::INT_64: return cudf::data_type{cudf::type_id::INT64};
        case cudf::io::parquet::ConvertedType::UINT_64: return cudf::data_type{cudf::type_id::UINT64};
        default: break;
      }
    }
    if (elem.type == cudf::io::parquet::Type::INT32) { return cudf::data_type{cudf::type_id::INT32}; }
    if (elem.type == cudf::io::parquet::Type::INT64) { return cudf::data_type{cudf::type_id::INT64}; }
    if (elem.type == cudf::io::parquet::Type::BYTE_ARRAY) { return cudf::data_type{cudf::type_id::STRING}; }
  }
  csd_fail("column " + name + " has no schema type the scan engine supports");
}

bool chunk_has_dictionary_encoding(ColumnChunkMetaData const& meta)
{
  if (meta.dictionary_page_offset > 0) { return true; }
  return std::any_of(meta.encodings.begin(), meta.encodings.end(), [](Encoding enc) {
    return enc == Encoding::RLE_DICTIONARY || enc == Encoding::PLAIN_DICTIONARY;
  });
}

/// The chunk of @p name in @p row_group, and its engine job fields. @p optional_columns comes from the file's own
/// serialized schema (`csd_optional_columns`): an OPTIONAL column's pages carry definition levels.
csd::ChunkJob csd_chunk_job(FileMetaData const& footer, cudf::size_type row_group, std::string const& name,
                            std::uint32_t chunk_id, bool predicate, std::unordered_set<std::string> const& optional_columns,
                            bool allow_web_raw_override, ColumnChunk const** chunk_out)
{
  auto const& rg = footer.row_groups[static_cast<std::size_t>(row_group)];
  auto const it  = std::find_if(rg.columns.begin(), rg.columns.end(), [&](ColumnChunk const& chunk) {
    return chunk.meta_data.path_in_schema.size() == 1 && chunk.meta_data.path_in_schema.front() == name;
  });
  if (it == rg.columns.end()) { csd_fail("row group has no chunk of " + name); }
  auto const& meta = it->meta_data;
  csd::ChunkJob job;
  job.chunk_id  = chunk_id;
  job.row_group = static_cast<std::uint32_t>(row_group);
  job.rows      = static_cast<std::uint64_t>(rg.num_rows);
  switch (meta.type) {
    case cudf::io::parquet::Type::INT32: job.type = csd::PhysicalType::INT32; break;
    case cudf::io::parquet::Type::INT64: job.type = csd::PhysicalType::INT64; break;
    case cudf::io::parquet::Type::BYTE_ARRAY: job.type = csd::PhysicalType::BYTE_ARRAY; break;
    default: csd_fail("physical type of " + name + " is outside the scan engine");
  }
  if (meta.codec != cudf::io::parquet::Compression::UNCOMPRESSED &&
      meta.codec != cudf::io::parquet::Compression::SNAPPY) {
    csd_fail("codec of " + name + " is outside the scan engine");
  }
  job.snappy = meta.codec == cudf::io::parquet::Compression::SNAPPY;
  job.max_definition_level = optional_columns.count(name) ? 1 : 0;
  job.file_offset          = static_cast<std::uint64_t>(chunk_start_offset(meta));
  job.bytes                = static_cast<std::uint64_t>(meta.total_compressed_size);
  job.uncompressed_bytes   = static_cast<std::uint64_t>(meta.total_uncompressed_size);
  job.predicate            = predicate;
  // Web-scale BYTE_ARRAY columns (`hits` table): non-dictionary chunks can exceed 128 B (`TC_ROM_FSST` limit), and
  // dictionary chunks whose compressed dictionary page exceeds 32 KiB can exceed 65,536 entries (`TC_DICT_BP` 16-bit
  // code limit). Streaming those projected chunks in per-chunk Raw Mode (`compact_tiles_mode_r = 0`) handles arbitrary
  // string lengths and 32-bit dictionary sizes losslessly on the SmartSSD FPGAs while keeping compact tiles on all
  // bounded dictionaries (`MobilePhoneModel`, etc.) and numeric columns.
  if (!predicate && allow_web_raw_override && meta.type == cudf::io::parquet::Type::BYTE_ARRAY) {
    bool const has_dict = chunk_has_dictionary_encoding(meta);
    std::int64_t const dict_comp_bytes =
      (has_dict && meta.dictionary_page_offset > 0 && meta.data_page_offset > meta.dictionary_page_offset)
        ? (meta.data_page_offset - meta.dictionary_page_offset)
        : 0;
    if (!has_dict || dict_comp_bytes > 32768) { job.force_raw_chunk = true; }
  }
  *chunk_out      = &*it;
  return job;
}

/// Compact-tile mode ($FLOWCSD_CSD_COMPACT=1|2 -> mode 2 static FSST; $FLOWCSD_CSD_COMPACT=3 -> mode 3 Len-BP+raw).
std::uint32_t csd_compact_mode() noexcept
{
  char const* env = std::getenv("FLOWCSD_CSD_COMPACT");
  if (env == nullptr || *env == '\0' || std::string_view(env) == "0") { return 0; }
  if (std::string_view(env) == "1" || std::string_view(env) == "2") { return 2; }
  if (std::string_view(env) == "3") { return 3; }
  if (std::string_view(env) == "4") { return 4; }
  if (std::string_view(env) == "5") { return 5; }
  return 0;
}

bool csd_compact_enabled() noexcept { return csd_compact_mode() != 0; }
/// True when the bitstream has the in-CSD streaming string pattern matcher ($FLOWCSD_CSD_STRING_MATCHER=1).
bool csd_string_matcher_enabled() noexcept
{
  char const* env = std::getenv("FLOWCSD_CSD_STRING_MATCHER");
  return env != nullptr && std::string_view(env) == "1";
}

/// Open the eight cards once per process. Marked as start-up work (`gsb::init::`), like cuFile's driver open.
void csd_fpga_open_once()
{
  static std::once_flag opened;
  std::call_once(opened, [] {
    nvtx_scoped_range const range{"gsb::init::csd_fpga_open"};
    csd::Runtime::Options options;
    options.xclbin_path          = required_env("FLOWCSD_CSD_XCLBIN");
    auto const compact_mode      = csd_compact_mode();
    if (compact_mode != 0) {
      options.use_compact_tiles(compact_mode);
      csd_tile_decoder::initialize();
    }
    options.register_host_memory = [](void* data, std::size_t bytes) {
      auto const status = cudaHostRegister(data, bytes, cudaHostRegisterDefault);
      if (status != cudaSuccess) {
        csd_fail(std::string("cudaHostRegister of CSD output memory: ") + cudaGetErrorString(status));
      }
    };
    auto const started = std::chrono::steady_clock::now();
    // Key Idea 3 opens the GPU runtime instead (no host XRT runtime at all, so nothing else holds the compute units
    // or the DMA channel); a failure to open it stops the process rather than falling back to the host path.
    if (csd_ki3_enabled()) {
      std::ignore = csd::GpuRuntime::open(options);
    } else {
      std::ignore = csd::Runtime::open(options);
    }
    auto const ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    std::fprintf(stderr,
                 "[csd_fpga] opened 8 SmartSSD FPGAs (%s, compact mode %u, string matcher %s, %s control) in %.1f ms\n",
                 options.xclbin_path.c_str(), compact_mode, csd_string_matcher_enabled() ? "on" : "off",
                 csd_ki3_enabled() ? "GPU (Key Idea 3)" : "host XRT", ms);
  });
}

/// One file's engine output, staged in device memory, with its index.
struct csd_file_output {
  rmm::device_buffer main;   ///< main data beats
  rmm::device_buffer chars;  ///< chars data beats
  std::vector<csd::IndexRecord> index;
  std::unordered_map<std::uint32_t, std::size_t> column_of_chunk;  ///< projected chunk id -> unique column
};

void check_cuda(cudaError_t status, char const* what)
{
  if (status != cudaSuccess) { csd_fail(std::string(what) + ": " + cudaGetErrorString(status)); }
}

/// One projected region of the split and where its rows start in its output column.
struct csd_placed_region {
  std::size_t source, column;
  csd::IndexRecord const* record;
  std::uint64_t dst_row, dst_chars;
};

/// Key Idea 2: unpack the compact regions of a split on the GPU into the output buffers of its columns. @p data
/// (fixed-width columns) and @p offsets (string columns) are allocated by the caller; the chars buffers of string
/// columns are allocated here, because their sizes are only known after the GPU sums the tiles' string lengths.
void csd_decode_compact_regions(std::vector<csd_placed_region> const& placed,
                                std::vector<csd_file_output> const& outputs,
                                std::vector<cudf::data_type> const& types,
                                std::vector<std::string> const& names,
                                std::vector<rmm::device_buffer>& data,
                                std::vector<rmm::device_buffer>& offsets,
                                ::cuda::stream_ref stream,
                                rmm::device_async_resource_ref mr)
{
  std::vector<csd_tile_region> regions;
  regions.reserve(placed.size());
  std::size_t tiles = 0;
  auto add_region   = [&](csd_placed_region const& p, std::uint32_t string_column) {
    auto const& r    = *p.record;
    bool const text  = types[p.column].id() == cudf::type_id::STRING;
    auto const* base = static_cast<std::uint8_t const*>(outputs[p.source].main.data()) + r.main_offset;
    // A dictionary region starts with its entries (4 or 8 B each, or 4 B end offsets for string dicts); tiles follow.
    bool const v5_tiles          = csd_compact_mode() >= 4;
    std::uint64_t const entry_bytes = (text && v5_tiles) ? 4 : r.width;
    std::uint64_t const dict_bytes  = r.kind == csd::REGION_DICT ? std::uint64_t(r.dict_entries) * entry_bytes : 0;
    if (r.main_bytes < dict_bytes || (!v5_tiles && r.chars_bytes != 0) ||
        (v5_tiles && (!text || r.kind != csd::REGION_DICT) && r.chars_bytes != 0)) {
      csd_fail(names[p.column] + ": malformed compact region");
    }
    csd_tile_region region;
    region.tiles         = base + dict_bytes;
    region.tile_bytes    = r.main_bytes - dict_bytes;
    region.dict          = base;
    region.chars_dict    = (text && r.kind == csd::REGION_DICT && r.chars_bytes != 0)
                             ? static_cast<std::uint8_t const*>(outputs[p.source].chars.data()) + r.chars_offset
                             : nullptr;
    region.dict_entries  = r.dict_entries;
    region.kind          = r.kind;
    region.width         = r.width;
    region.elements      = r.elements;
    region.first_tile    = tiles;
    region.dst           = text ? offsets[p.column].data() : data[p.column].data();
    region.dst_row       = p.dst_row;
    region.string_column = string_column;
    region.dst_width     = text ? 0u : static_cast<std::uint32_t>(cudf::size_of(types[p.column]));
    regions.push_back(region);
    tiles += (r.elements + CSD_TILE_ROWS - 1) / CSD_TILE_ROWS;
  };
  // Tile list: the tiles of all fixed-width and dictionary regions, then the string tiles column by column, so the
  // string tiles of one column are contiguous and their running byte sums give each tile's place in the column.
  for (auto const& p : placed) {
    if (types[p.column].id() != cudf::type_id::STRING) { add_region(p, 0); }
  }
  std::size_t const value_tiles = tiles;
  std::vector<std::size_t> string_columns;       // unique-column index of each string column
  std::vector<std::size_t> column_first_tiles;   // its first tile within the string tiles; then the string tile count
  for (std::size_t u = 0; u < types.size(); ++u) {
    if (types[u].id() != cudf::type_id::STRING) { continue; }
    bool any_compact_for_col = false;
    for (auto const& p : placed) {
      if (p.column == u) {
        if (!any_compact_for_col) {
          column_first_tiles.push_back(tiles - value_tiles);
          any_compact_for_col = true;
        }
        add_region(p, static_cast<std::uint32_t>(string_columns.size()));
      }
    }
    if (any_compact_for_col) { string_columns.push_back(u); }
  }
  column_first_tiles.push_back(tiles - value_tiles);
  if (regions.empty()) { return; }
  if (tiles >= std::uint64_t(std::numeric_limits<std::int32_t>::max())) { csd_fail("too many compact tiles in one split"); }

  csd_tile_decoder decoder(
    regions.data(), regions.size(), value_tiles, tiles - value_tiles, stream, mr, csd_compact_mode() >= 4);
  decoder.locate_tiles();
  decoder.decode_value_tiles();
  if (!string_columns.empty()) {
    auto const bytes_before = decoder.string_bytes_before(column_first_tiles);
    std::vector<csd_string_column> columns(string_columns.size());
    for (std::size_t c = 0; c < string_columns.size(); ++c) {
      auto const u     = string_columns[c];
      auto const bytes = bytes_before[c + 1] - bytes_before[c];
      if (bytes >= std::uint64_t(std::numeric_limits<std::int32_t>::max())) {
        csd_fail(names[u] + " exceeds 32-bit cuDF string offsets");
      }
      data[u]    = rmm::device_buffer(bytes, stream, mr);
      columns[c] = {static_cast<std::uint8_t*>(data[u].data()), bytes_before[c]};
    }
    decoder.decode_string_tiles(columns.data(), columns.size());
  }
  decoder.finish();  // synchronizes: the host descriptors and the staged outputs must outlive the kernels
}

/// Key Idea 1: place the plain regions of a split in the output buffers: one kernel for values, dictionary look-ups
/// and string offsets, and one device copy of the string bytes per region.
void csd_copy_plain_regions(std::vector<csd_placed_region> const& placed,
                            std::vector<csd_file_output> const& outputs,
                            std::vector<cudf::data_type> const& types,
                            std::vector<rmm::device_buffer>& data,
                            std::vector<rmm::device_buffer>& offsets,
                            ::cuda::stream_ref stream,
                            rmm::device_async_resource_ref mr)
{
  std::vector<csd_region_copy> copies;
  copies.reserve(placed.size());
  for (auto const& p : placed) {
    auto const& r        = *p.record;
    auto const* main_ptr = static_cast<std::uint8_t const*>(outputs[p.source].main.data()) + r.main_offset;
    bool const text      = types[p.column].id() == cudf::type_id::STRING;
    if (text && r.chars_bytes) {
      check_cuda(cudaMemcpyAsync(static_cast<std::uint8_t*>(data[p.column].data()) + p.dst_chars,
                                 static_cast<std::uint8_t const*>(outputs[p.source].chars.data()) + r.chars_offset,
                                 r.chars_bytes, cudaMemcpyDeviceToDevice, stream.get()),
                 "string bytes copy");
    }
    copies.push_back({main_ptr, r.kind, r.width, r.elements, r.dict_entries,
                      text ? offsets[p.column].data() : data[p.column].data(), p.dst_row,
                      static_cast<std::int64_t>(p.dst_chars),
                      text ? 0u : static_cast<std::uint32_t>(cudf::size_of(types[p.column]))});
  }
  if (copies.empty()) { return; }
  rmm::device_buffer copies_device(copies.size() * sizeof(csd_region_copy), stream, mr);
  check_cuda(cudaMemcpyAsync(copies_device.data(), copies.data(), copies_device.size(), cudaMemcpyHostToDevice,
                             stream.get()),
             "region descriptors copy");
  launch_csd_region_copies(static_cast<csd_region_copy const*>(copies_device.data()), copies.size(), stream.get());
  stream.sync();  // the descriptors (host and device) and staged outputs must outlive the kernel
}

}  // namespace

void csd_fpga_open() { csd_fpga_open_once(); }

bool csd_fpga_enabled() noexcept
{
  char const* env = std::getenv("FLOWCSD_CSD_FPGA");
  return env != nullptr && std::string_view(env) == "1";
}

bool csd_ki3_enabled() noexcept
{
  if (!csd_fpga_enabled()) { return false; }
  char const* env = std::getenv("FLOWCSD_CSD_KI3");
  return env != nullptr && std::string_view(env) == "1";
}

bool csd_ki3_gpu_footer_enabled() noexcept
{
  if (!csd_ki3_enabled()) { return false; }
  char const* env = std::getenv("FLOWCSD_CSD_KI3_HOST_FOOTER");
  return env == nullptr || std::string_view(env) != "1";
}

bool csd_late_mat_enabled() noexcept
{
  if (!csd_fpga_enabled()) { return false; }
  char const* env = std::getenv("FLOWCSD_CSD_LATE_MAT");
  return env != nullptr && std::string_view(env) == "1";
}

std::vector<csd_ki3_planned_file> csd_ki3_plan_table_files(
  std::vector<std::string> const& file_paths,
  std::vector<std::string> const& target_column_names,
  std::vector<csd_ki3_null_predicate> const& null_predicates)
{
  if (file_paths.empty()) { return {}; }
  csd_fpga_open_once();

  std::vector<std::string> unique_cols;
  for (auto const& name : target_column_names) {
    if (std::find(unique_cols.begin(), unique_cols.end(), name) == unique_cols.end()) {
      unique_cols.push_back(name);
    }
  }
  auto const table         = std::filesystem::path(file_paths.front()).parent_path().filename().string();
  auto const& catalog_scan = csd_matching_scan(table, unique_cols);

  csd::GpuStatPruneSpec spec{};
  for (auto const& pred : catalog_scan.predicates) {
    if (pred.bitmap_mode != 0 || pred.intervals.empty()) { continue; }
    if (spec.count >= csd::GPU_FOOTER_MAX_STAT_PREDS) {
      csd_fail("too many catalog predicates for GPU footer pruner");
    }
    if (pred.column.size() >= csd::GPU_FOOTER_MAX_NAME_BYTES) {
      csd_fail("predicate column name exceeds GPU footer limit: " + pred.column);
    }
    if (pred.intervals.size() > csd::GPU_FOOTER_MAX_INTERVALS) {
      csd_fail("predicate interval count exceeds GPU footer limit: " + pred.column);
    }
    auto& dst = spec.predicates[spec.count++];
    std::memcpy(dst.column_name, pred.column.data(), pred.column.size());
    dst.column_name[pred.column.size()] = '\0';
    dst.kind                            = 0;
    dst.interval_count                  = static_cast<std::uint8_t>(pred.intervals.size());
    for (std::size_t i = 0; i < pred.intervals.size(); ++i) { dst.intervals[i] = pred.intervals[i]; }
  }
  for (auto const& np : null_predicates) {
    if (spec.count >= csd::GPU_FOOTER_MAX_STAT_PREDS) {
      csd_fail("too many null predicates for GPU footer pruner");
    }
    if (np.column_name.size() >= csd::GPU_FOOTER_MAX_NAME_BYTES) {
      csd_fail("null predicate column name exceeds GPU footer limit: " + np.column_name);
    }
    auto& dst = spec.predicates[spec.count++];
    std::memcpy(dst.column_name, np.column_name.data(), np.column_name.size());
    dst.column_name[np.column_name.size()] = '\0';
    dst.kind                               = np.expects_null ? 1 : 2;
    dst.interval_count                     = 0;
  }

  auto const parsed = csd::GpuRuntime::get().plan_files_on_gpu(file_paths, spec);
  std::vector<csd_ki3_planned_file> planned;
  planned.reserve(parsed.size());
  for (std::size_t f = 0; f < parsed.size(); ++f) {
    auto const& gf = parsed[f];
    csd_ki3_planned_file out_file;
    auto meta      = std::make_shared<cudf::io::parquet::FileMetaData>();
    meta->version  = static_cast<int32_t>(gf.version);
    meta->num_rows = static_cast<int64_t>(gf.num_rows);
    meta->schema.resize(1 + gf.num_leaf_cols);
    out_file.original_logical_annotations.reserve(1 + gf.num_leaf_cols);

    auto& root           = meta->schema[0];
    root.type            = cudf::io::parquet::Type::UNDEFINED;
    root.repetition_type = cudf::io::parquet::FieldRepetitionType::REQUIRED;
    root.name            = "schema";
    root.num_children    = static_cast<int32_t>(gf.num_leaf_cols);
    root.children_idx.reserve(gf.num_leaf_cols);
    for (std::uint32_t c = 0; c < gf.num_leaf_cols; ++c) {
      root.children_idx.push_back(static_cast<cudf::size_type>(1 + c));
    }
    out_file.original_logical_annotations.push_back(gf.root_has_logical);

    for (std::uint32_t c = 0; c < gf.num_leaf_cols; ++c) {
      auto const& ls            = gf.leaves[c];
      auto& elem                = meta->schema[1 + c];
      elem.type                 = static_cast<cudf::io::parquet::Type>(ls.physical_type);
      elem.type_length          = ls.type_length;
      elem.repetition_type      = ls.max_definition_level ? cudf::io::parquet::FieldRepetitionType::OPTIONAL
                                                          : cudf::io::parquet::FieldRepetitionType::REQUIRED;
      elem.name                 = ls.name;
      elem.num_children         = 0;
      elem.parent_idx           = 0;
      elem.max_definition_level = ls.max_definition_level;
      elem.max_repetition_level = 0;
      if (ls.converted_type >= 0) {
        elem.converted_type = static_cast<cudf::io::parquet::ConvertedType>(ls.converted_type);
      }
      elem.decimal_scale     = ls.decimal_scale;
      elem.decimal_precision = ls.decimal_precision;
      if (ls.has_field_id) { elem.field_id = ls.field_id; }
      if (ls.has_logical_annotation) {
        switch (ls.logical_kind) {
          case csd::GPU_LOGICAL_UTF8:
            elem.logical_type = cudf::io::parquet::LogicalType(cudf::io::parquet::LogicalType::STRING);
            break;
          case csd::GPU_LOGICAL_DECIMAL:
            elem.logical_type =
              cudf::io::parquet::LogicalType(cudf::io::parquet::DecimalType{ls.decimal_scale, ls.decimal_precision});
            break;
          case csd::GPU_LOGICAL_DATE:
            elem.logical_type = cudf::io::parquet::LogicalType(cudf::io::parquet::LogicalType::DATE);
            break;
          case csd::GPU_LOGICAL_INTEGER:
            elem.logical_type =
              cudf::io::parquet::LogicalType(cudf::io::parquet::IntType{ls.int_bit_width, ls.int_is_signed != 0});
            break;
          case csd::GPU_LOGICAL_TIMESTAMP: {
            auto const unit = ls.ts_unit == 1u   ? cudf::io::parquet::TimeUnit::MILLIS
                              : ls.ts_unit == 3u ? cudf::io::parquet::TimeUnit::NANOS
                                                 : cudf::io::parquet::TimeUnit::MICROS;
            elem.logical_type = cudf::io::parquet::LogicalType(
              cudf::io::parquet::TimestampType{ls.ts_is_utc != 0, cudf::io::parquet::TimeUnit{unit}});
            break;
          }
          default: csd_fail("unsupported Parquet LogicalType in " + file_paths[f]);
        }
      }
      out_file.original_logical_annotations.push_back(ls.has_logical_annotation);
    }

    meta->row_groups.resize(gf.num_row_groups);
    for (std::uint32_t rg = 0; rg < gf.num_row_groups; ++rg) {
      auto& rg_out           = meta->row_groups[rg];
      rg_out.num_rows        = static_cast<int64_t>(gf.rg_rows[rg]);
      rg_out.total_byte_size = static_cast<int64_t>(gf.rg_total_byte_size[rg]);
      rg_out.columns.resize(gf.num_leaf_cols);
      for (std::uint32_t c = 0; c < gf.num_leaf_cols; ++c) {
        auto const& cm                        = gf.chunks[std::size_t(rg) * gf.num_leaf_cols + c];
        auto& col                             = rg_out.columns[c];
        col.schema_idx                        = static_cast<int>(1 + c);
        col.meta_data.type                    = static_cast<cudf::io::parquet::Type>(cm.physical_type);
        col.meta_data.codec                   = static_cast<cudf::io::parquet::Compression>(cm.codec);
        col.meta_data.path_in_schema          = {std::string(gf.leaves[c].name)};
        col.meta_data.num_values              = static_cast<int64_t>(cm.num_values);
        col.meta_data.total_uncompressed_size = static_cast<int64_t>(cm.uncompressed_bytes);
        col.meta_data.total_compressed_size   = static_cast<int64_t>(cm.compressed_bytes);
        col.meta_data.data_page_offset        = cm.data_page_offset != 0 ? cm.data_page_offset : static_cast<int64_t>(cm.file_offset);
        col.meta_data.dictionary_page_offset  = cm.dictionary_page_offset;
        for (unsigned bit = 0; bit < static_cast<unsigned>(cudf::io::parquet::Encoding::NUM_ENCODINGS); ++bit) {
          if (cm.encodings_mask & (1u << bit)) {
            col.meta_data.encodings.push_back(static_cast<cudf::io::parquet::Encoding>(bit));
          }
        }
        if (cm.has_null_count) { col.meta_data.statistics.null_count = cm.null_count; }
        if (cm.pages_total > 0) {
          col.meta_data.encoding_stats = std::vector<cudf::io::parquet::PageEncodingStats>{
            {cudf::io::parquet::PageType::DATA_PAGE,
             cudf::io::parquet::Encoding::PLAIN,
             static_cast<int32_t>(cm.pages_total)}};
        }
        if (cm.unencoded_byte_array_len > 0) {
          cudf::io::parquet::SizeStatistics sz;
          sz.unencoded_byte_array_data_bytes = static_cast<int64_t>(cm.unencoded_byte_array_len);
          col.meta_data.size_statistics      = std::move(sz);
        }
      }
      if ((gf.kept_rg_mask & (1u << rg)) != 0u) {
        out_file.retained_row_groups.push_back(static_cast<cudf::size_type>(rg));
      }
    }

    out_file.file_metadata   = std::move(meta);
    out_file.original_schema = gf.raw_schema;
    out_file.footer_byte_len = gf.footer_byte_len;
    flowcsd::add_count(flowcsd::event_counter::row_groups_total, gf.num_row_groups);
    planned.push_back(std::move(out_file));
  }
  return planned;
}

bool csd_is_gpu_string_filter_scan(std::string const& table_name) noexcept
{
  char const* raw = std::getenv("FLOWCSD_QUERY");
  if (raw == nullptr) { return false; }
  std::string query(raw);
  if (query.size() == 2 && query[0] == 'q') { query = "q0" + query.substr(1); }
  if (table_name == "hits") {
    // Web-scale ClickBench string predicates (`SearchPhrase`, `URL`, `Title`, `Referer`) can exceed the KU15P
    // prototype's 16,384-entry dictionary qualification RAM or use DELTA_LENGTH_BYTE_ARRAY; integer predicates on the
    // same scan (e.g., Q36/Q37) still filter in-CSD while `post_filter_and_project` evaluates the string conjuncts.
    return query == "q12" || query == "q13" || query == "q14" || query == "q20" || query == "q21" ||
           query == "q22" || query == "q23" || query == "q24" || query == "q25" || query == "q26" ||
           query == "q27" || query == "q28" || query == "q30" || query == "q31" || query == "q36" ||
           query == "q37";
  }
  if (csd_string_matcher_enabled()) { return false; }
  return (query == "q09" && table_name == "part") || (query == "q13" && table_name == "orders") ||
         (query == "q16" && table_name == "supplier") || (query == "q20" && table_name == "part");
}

std::unique_ptr<cudf::table> materialize_csd_fpga(std::span<parquet_source const> sources,
                                                  std::vector<std::string> const& target_column_names,
                                                  ::cuda::stream_ref stream,
                                                  rmm::device_async_resource_ref mr,
                                                  late_mat::deferred_scan_output const* deferred,
                                                  std::unique_ptr<cudf::column>* out_unfiltered_rowid)
{
  if (sources.empty()) { return nullptr; }
  require_same_parquet_schema(sources);
  csd_fpga_open_once();

  bool const has_deferral    = deferred != nullptr && !deferred->empty();
  bool const want_raw_rowids = out_unfiltered_rowid != nullptr;
  bool const emit_csd_rowids = has_deferral || want_raw_rowids;
  auto make_scalar_i8_col = [&](std::uint64_t num_rows) {
    cudf::numeric_scalar<std::int8_t> zero(0, true, stream, mr);
    return cudf::make_column_from_scalar(zero, static_cast<cudf::size_type>(num_rows), stream, mr);
  };

  bool const all_empty = std::all_of(
    sources.begin(), sources.end(), [](parquet_source const& s) { return s.row_group_indices.empty(); });
  if (all_empty) {
    if (want_raw_rowids) { *out_unfiltered_rowid = cudf::make_empty_column(cudf::data_type{cudf::type_id::UINT64}); }
    auto const& footer = *sources.front().metadata;
    if (target_column_names.empty()) {
      std::vector<std::unique_ptr<cudf::column>> carrier;
      carrier.push_back(cudf::make_empty_column(cudf::data_type{cudf::type_id::INT8}));
      return std::make_unique<cudf::table>(std::move(carrier));
    }
    std::vector<std::unique_ptr<cudf::column>> empty_cols;
    empty_cols.reserve(target_column_names.size());
    for (std::size_t i = 0; i < target_column_names.size(); ++i) {
      if (has_deferral && deferred->defers(i)) {
        auto const dtype = (i == deferred->rowid_position()) ? cudf::data_type{deferred->rowid_type}
                                                             : cudf::data_type{late_mat::kPlaceholderType};
        empty_cols.push_back(cudf::make_empty_column(dtype));
      } else {
        empty_cols.push_back(cudf::make_empty_column(csd_cudf_type(footer, target_column_names[i])));
      }
    }
    return std::make_unique<cudf::table>(std::move(empty_cols));
  }

  // Match the catalog entry against the scan's FULL projection BEFORE eliding deferred payload columns, so multi-scan
  // disambiguation (e.g., Q22 `customer`) sees the exact catalog column list regardless of `FLOWCSD_CSD_LATE_MAT`.
  std::vector<std::string> full_unique_cols;
  for (auto const& name : target_column_names) {
    if (std::find(full_unique_cols.begin(), full_unique_cols.end(), name) == full_unique_cols.end()) {
      full_unique_cols.push_back(name);
    }
  }
  auto const table            = std::filesystem::path(path_of(sources.front())).parent_path().filename().string();
  bool const allow_web_raw    = (table == "hits");
  auto const& catalog_scan    = csd_matching_scan(table, full_unique_cols);

  std::vector<std::string> kept_target_names;
  kept_target_names.reserve(target_column_names.size());
  for (std::size_t i = 0; i < target_column_names.size(); ++i) {
    if (has_deferral && deferred->defers(i)) { continue; }
    kept_target_names.push_back(target_column_names[i]);
  }
  std::vector<std::string> unique_cols;
  for (auto const& name : kept_target_names) {
    if (std::find(unique_cols.begin(), unique_cols.end(), name) == unique_cols.end()) { unique_cols.push_back(name); }
  }

  auto finish_output_table = [&](std::vector<std::unique_ptr<cudf::column>>&& built_unique,
                                 std::unique_ptr<cudf::column>&& rowid_col,
                                 std::uint64_t total_rows,
                                 read_accounting const& accounting) -> std::unique_ptr<cudf::table> {
    if (want_raw_rowids) {
      if (!rowid_col || static_cast<std::uint64_t>(rowid_col->size()) != total_rows) {
        csd_fail("missing or mis-sized raw rowid column for CSD scan");
      }
      flowcsd::add_bytes(flowcsd::byte_counter::decoded_materialized, total_rows * sizeof(std::uint64_t));
      *out_unfiltered_rowid = std::move(rowid_col);
    }
    if (target_column_names.empty()) {
      std::vector<std::unique_ptr<cudf::column>> carrier;
      carrier.push_back(make_scalar_i8_col(total_rows));
      auto out_table = std::make_unique<cudf::table>(std::move(carrier));
      record_scan_counters(accounting, sources, kept_target_names, out_table->view(), stream);
      return out_table;
    }

    std::vector<std::unique_ptr<cudf::column>> kept_columns;
    kept_columns.reserve(kept_target_names.size());
    std::vector<std::optional<std::size_t>> first_position(unique_cols.size());
    for (auto const& name : kept_target_names) {
      auto const u = static_cast<std::size_t>(
        std::distance(unique_cols.begin(), std::find(unique_cols.begin(), unique_cols.end(), name)));
      if (!first_position[u].has_value()) {
        first_position[u] = kept_columns.size();
        kept_columns.push_back(std::move(built_unique.at(u)));
      } else {
        kept_columns.push_back(std::make_unique<cudf::column>(kept_columns[*first_position[u]]->view(), stream, mr));
      }
    }

    if (!has_deferral) {
      auto out_table = std::make_unique<cudf::table>(std::move(kept_columns));
      record_scan_counters(accounting, sources, kept_target_names, out_table->view(), stream);
      return out_table;
    }

    // Record counters over the physically materialized columns before splicing in the rowid & placeholders.
    {
      std::vector<cudf::column_view> kept_views;
      kept_views.reserve(kept_columns.size());
      for (auto const& c : kept_columns) { kept_views.push_back(c->view()); }
      cudf::table_view const kept_tv(kept_views);
      record_scan_counters(accounting, sources, kept_target_names, kept_tv, stream);
      flowcsd::add_bytes(flowcsd::byte_counter::decoded_materialized, total_rows * sizeof(std::uint64_t));
      flowcsd::add_espresso_flow_bytes(flowcsd::espresso_flow::gpu_materialized, total_rows * sizeof(std::uint64_t));
    }

    if (!rowid_col || static_cast<std::uint64_t>(rowid_col->size()) != total_rows) {
      csd_fail("missing or mis-sized rowid column for deferred CSD scan");
    }
    std::vector<std::unique_ptr<cudf::column>> full_columns;
    full_columns.reserve(target_column_names.size());
    std::size_t kept_cursor = 0;
    for (std::size_t i = 0; i < target_column_names.size(); ++i) {
      if (deferred->defers(i)) {
        if (i == deferred->rowid_position()) {
          full_columns.push_back(std::move(rowid_col));
        } else {
          full_columns.push_back(make_scalar_i8_col(total_rows));
        }
      } else {
        full_columns.push_back(std::move(kept_columns.at(kept_cursor++)));
      }
    }
    return std::make_unique<cudf::table>(std::move(full_columns));
  };

  // 1. Engine requests: per selected row group, predicate chunks in catalog order, then the projected columns.
  std::vector<csd::FileScanRequest> requests(sources.size());
  std::vector<csd_file_output> outputs(sources.size());
  std::vector<std::uint8_t> col_forced_raw(std::max<std::size_t>(1, unique_cols.size()), 0);
  read_accounting accounting;
  for (std::size_t s = 0; s < sources.size(); ++s) {
    auto const& src    = sources[s];
    auto const& footer = *src.metadata;
    requests[s].path   = path_of(src);
    if (src.row_group_indices.empty()) { continue; }
    auto const optional_columns = csd_optional_columns(src.original_schema);
    std::uint32_t chunk_id      = 0;
    for (auto const rg : src.row_group_indices) {
      auto const rg_rows = static_cast<std::uint64_t>(footer.row_groups[static_cast<std::size_t>(rg)].num_rows);
      csd::RowGroupJob job{static_cast<std::uint32_t>(rg), rg_rows, {}};
      std::vector<std::string> counted;
      auto count_chunk = [&](ColumnChunk const* chunk, std::string const& name) {
        if (std::find(counted.begin(), counted.end(), name) != counted.end()) { return; }
        counted.push_back(name);
        auto const pages = data_page_count(chunk->meta_data);
        accounting.add_chunk(*chunk, 0, static_cast<std::uint64_t>(chunk->meta_data.total_compressed_size), pages,
                             pages);
      };
      for (auto const& pred : catalog_scan.predicates) {
        if (pred.bitmap_mode != 0) {
          auto const bm_root               = std::filesystem::path(required_env("FLOWCSD_CSD_BITMAP_DIR"));
          auto const stem                  = std::filesystem::path(requests[s].path).stem().string();
          auto const bm_path               = bm_root / catalog_scan.name / (stem + "." + pred.column + ".rg" + std::to_string(rg) + ".bm");
          std::uint64_t const needed_bytes = (rg_rows + 7) / 8;
          std::ifstream bm_in(bm_path, std::ios::binary);
          if (!bm_in) { csd_fail("cannot open external bitmap " + bm_path.string()); }
          csd::ChunkJob bm_job;
          bm_job.chunk_id             = chunk_id++;
          bm_job.row_group            = static_cast<std::uint32_t>(rg);
          bm_job.rows                 = rg_rows;
          bm_job.type                 = csd::PhysicalType::BYTE_ARRAY;
          bm_job.snappy               = false;
          bm_job.max_definition_level = 0;
          bm_job.bytes                = ((needed_bytes + 63) / 64) * 64;
          bm_job.predicate            = true;
          bm_job.bitmap_mode          = pred.bitmap_mode;
          bm_job.external_bitmap.resize(needed_bytes, 0);
          bm_in.read(reinterpret_cast<char*>(bm_job.external_bitmap.data()), static_cast<std::streamsize>(needed_bytes));
          if (!bm_in) { csd_fail("short read from external bitmap " + bm_path.string()); }
          job.chunks.push_back(std::move(bm_job));
          continue;
        }
        ColumnChunk const* chunk = nullptr;
        job.chunks.push_back(csd_chunk_job(footer, rg, pred.column, chunk_id++, true, optional_columns, false, &chunk));
        job.chunks.back().intervals = pred.intervals;
        count_chunk(chunk, pred.column);
      }
      for (std::size_t u = 0; u < unique_cols.size(); ++u) {
        ColumnChunk const* chunk             = nullptr;
        outputs[s].column_of_chunk[chunk_id] = u;
        job.chunks.push_back(
          csd_chunk_job(footer, rg, unique_cols[u], chunk_id++, false, optional_columns, allow_web_raw, &chunk));
        if (job.chunks.back().force_raw_chunk) { col_forced_raw[u] = 1u; }
        count_chunk(chunk, unique_cols[u]);
      }
      requests[s].row_groups.push_back(std::move(job));
    }
  }

  // Key Idea 3 (`FLOWCSD_CSD_KI3=1`): execute the whole split across all 8 SmartSSDs in one pipelined GPU launch.
  if (csd_ki3_enabled()) {
    auto const& footer = *sources.front().metadata;
    std::vector<cudf::data_type> types;
    types.reserve(unique_cols.size());
    for (auto const& name : unique_cols) { types.push_back(csd_cudf_type(footer, name)); }

    std::vector<csd::GpuSplitFileSlice> split_files;
    split_files.reserve(requests.size());
    for (std::size_t s = 0; s < requests.size(); ++s) {
      if (requests[s].row_groups.empty()) { continue; }
      split_files.push_back({std::move(requests[s].path), std::move(requests[s].row_groups), sources[s].file_table_index});
    }

    csd::GpuSplitScanOptions scan_opts{};
    scan_opts.emit_rowids = emit_csd_rowids;
    auto scanned          = csd::GpuRuntime::get().scan_split(split_files, types, unique_cols, stream, mr, scan_opts);
    for (std::size_t u = 0; u < unique_cols.size(); ++u) {
      accounting.columns[unique_cols[u]].rows_decoded += static_cast<std::int64_t>(scanned.total_rows);
    }
    return finish_output_table(
      std::move(scanned.unique_columns), std::move(scanned.rowid_column), scanned.total_rows, accounting);
  }

  // 2. Host-XRT path (`+KI1` / `+KI2`): file scans on the cards, staged to GPU memory.
  flowcsd::espresso_scan_cpu_scope const main_cpu_scope{};
  std::atomic<std::size_t> next{0};
  std::exception_ptr first_error;
  std::mutex error_mutex;
  auto worker = [&] {
    flowcsd::espresso_scan_cpu_scope const worker_cpu_scope{};
    cudaEvent_t copied{};
    check_cuda(cudaEventCreateWithFlags(&copied, cudaEventDisableTiming), "cudaEventCreate");
    for (std::size_t s = next++; s < sources.size(); s = next++) {
      try {
        if (requests[s].row_groups.empty()) { continue; }
        auto const result = csd::Runtime::get().scan(requests[s]);
        nvtx_scoped_range const range{"flowcsd::csd_host_to_gpu"};
        auto const main_bytes  = result->stats().main_data_beats * 64;
        auto const chars_bytes = result->stats().chars_data_beats * 64;
        auto const idx_bytes   = static_cast<std::uint64_t>(result->stats().index_records) * 64;
        {
          flowcsd::espresso_stage_scope const h2d_scope{flowcsd::espresso_stage::pcie_transfer};
          outputs[s].main  = rmm::device_buffer(main_bytes, stream, mr);
          outputs[s].chars = rmm::device_buffer(chars_bytes, stream, mr);
          if (main_bytes) {
            check_cuda(cudaMemcpyAsync(outputs[s].main.data(), result->main(), main_bytes, cudaMemcpyHostToDevice,
                                       stream.get()),
                       "main output copy");
          }
          if (chars_bytes) {
            check_cuda(cudaMemcpyAsync(outputs[s].chars.data(), result->chars(), chars_bytes, cudaMemcpyHostToDevice,
                                       stream.get()),
                       "chars output copy");
          }
          check_cuda(cudaEventRecord(copied, stream.get()), "cudaEventRecord");
          check_cuda(cudaEventSynchronize(copied), "cudaEventSynchronize");
        }
        flowcsd::add_espresso_flow_bytes(flowcsd::espresso_flow::pcie_to_gpu, main_bytes + chars_bytes + idx_bytes);
        outputs[s].index = result->index();
      } catch (...) {
        std::lock_guard const lock(error_mutex);
        if (!first_error) { first_error = std::current_exception(); }
      }
    }
    cudaEventDestroy(copied);
  };
  {
    std::vector<std::thread> workers;
    auto const count = std::min(sources.size(), CSD_MAX_FILE_WORKERS);
    for (std::size_t w = 0; w < count; ++w) { workers.emplace_back(worker); }
    for (auto& thread : workers) { thread.join(); }
  }
  if (first_error) { std::rethrow_exception(first_error); }

  // 3. Output sizes per column, `REGION_BITVECTOR` row totals, and region placement.
  auto const& footer = *sources.front().metadata;
  std::vector<cudf::data_type> types;
  for (auto const& name : unique_cols) { types.push_back(csd_cudf_type(footer, name)); }
  std::vector<std::uint64_t> rows(unique_cols.size(), 0), chars(unique_cols.size(), 0);
  std::uint64_t total_bv_rows = 0;
  std::vector<csd::GpuHostBitvectorSlice> bv_slices;
  bool const compact = csd_compact_enabled();
  std::vector<csd_placed_region> placed_compact, placed_plain;
  std::vector<std::vector<csd_raw_string_region>> raw_str_regions(unique_cols.size());
  for (std::size_t s = 0; s < sources.size(); ++s) {
    std::size_t seen        = 0;
    std::size_t bv_rg_ord   = 0;
    std::uint32_t const cid = emit_csd_rowids ? csd::card_index_of_mount_path(path_of(sources[s])) : 0u;
    for (auto const& r : outputs[s].index) {
      if (r.kind == csd::REGION_BITVECTOR) {
        if (emit_csd_rowids && bv_rg_ord < sources[s].row_group_indices.size()) {
          auto const rg_idx = static_cast<std::uint32_t>(sources[s].row_group_indices[bv_rg_ord]);
          auto const* bv_ptr = static_cast<std::uint8_t const*>(outputs[s].main.data()) + r.main_offset;
          std::uint64_t const id_up = (std::uint64_t(cid) << 56) |
                                      (std::uint64_t(sources[s].file_table_index) << 40) |
                                      (std::uint64_t(rg_idx) << 32);
          bv_slices.push_back({bv_ptr, r.elements, r.selected, total_bv_rows, id_up});
        }
        total_bv_rows += r.selected;
        ++bv_rg_ord;
        continue;
      }
      auto const found = outputs[s].column_of_chunk.find(r.chunk_id);
      if (found == outputs[s].column_of_chunk.end()) { csd_fail("index names a chunk the request did not project"); }
      auto const u          = found->second;
      bool const text       = types[u].id() == cudf::type_id::STRING;
      bool const expect_cmp = compact && (col_forced_raw[u] == 0u);
      if (r.kind == csd::REGION_DICT && (r.flags & csd::FLAG_PLAIN_VALUES)) {
        csd_fail(unique_cols[u] + ": dictionary chunk with plain pages in " + path_of(sources[s]));
      }
      if (text ? !(r.kind == csd::REGION_STRING || (r.kind == csd::REGION_DICT && r.width == 0))
               : !(r.kind == csd::REGION_FIXED || r.kind == csd::REGION_DICT)) {
        csd_fail(unique_cols[u] + ": region kind " + std::to_string(r.kind) + " does not fit its cuDF type");
      }
      if (!text) {
        auto const expected_fpga_width = cudf::size_of(types[u]) == 8 ? 8u : 4u;
        if (r.width != expected_fpga_width) {
          csd_fail(unique_cols[u] + ": " + std::to_string(r.width) + "-byte values for a " +
                   std::to_string(cudf::size_of(types[u])) + "-byte cuDF type");
        }
      }
      if (((r.flags & csd::FLAG_COMPACT_TILES) != 0) != expect_cmp) {
        csd_fail(unique_cols[u] + ": the region's compact-tile flag does not match FLOWCSD_CSD_COMPACT");
      }
      if (expect_cmp) {
        placed_compact.push_back({s, u, &r, rows[u], chars[u]});
      } else if (text) {
        auto const* m_ptr = static_cast<std::uint8_t const*>(outputs[s].main.data()) + r.main_offset;
        auto const* c_ptr = r.chars_bytes != 0ULL
                              ? (static_cast<std::uint8_t const*>(outputs[s].chars.data()) + r.chars_offset)
                              : nullptr;
        raw_str_regions[u].push_back({m_ptr, c_ptr, r.chars_bytes, r.kind, r.elements, r.dict_entries, rows[u]});
      } else {
        placed_plain.push_back({s, u, &r, rows[u], chars[u]});
      }
      rows[u] += r.elements;
      chars[u] += r.chars_bytes;
      ++seen;
    }
    if (seen != outputs[s].column_of_chunk.size()) { csd_fail("index lacks a projected chunk of " + path_of(sources[s])); }
  }

  for (std::size_t u = 0; u < unique_cols.size(); ++u) {
    accounting.columns[unique_cols[u]].rows_decoded += static_cast<std::int64_t>(rows[u]);
  }

  // 4. Output buffers and GPU region unpacking.
  std::vector<rmm::device_buffer> data(unique_cols.size()), offsets(unique_cols.size());
  for (std::size_t u = 0; u < unique_cols.size(); ++u) {
    if (rows[u] >= std::uint64_t(std::numeric_limits<cudf::size_type>::max())) {
      csd_fail(unique_cols[u] + " exceeds 32-bit cuDF row count");
    }
    if (types[u].id() == cudf::type_id::STRING) {
      offsets[u] = rmm::device_buffer((rows[u] + 1) * sizeof(std::int32_t), stream, mr);
      check_cuda(cudaMemsetAsync(offsets[u].data(), 0, sizeof(std::int32_t), stream.get()), "offsets[0]");
    } else {
      data[u] = rmm::device_buffer(rows[u] * cudf::size_of(types[u]), stream, mr);
    }
  }
  {
    flowcsd::espresso_stage_scope const unpack_scope{flowcsd::espresso_stage::gpu_unpack};
    if (!placed_compact.empty()) {
      csd_decode_compact_regions(placed_compact, outputs, types, unique_cols, data, offsets, stream, mr);
    }
    if (!placed_plain.empty()) {
      csd_copy_plain_regions(placed_plain, outputs, types, data, offsets, stream, mr);
    }
    for (std::size_t u = 0; u < unique_cols.size(); ++u) {
      if (raw_str_regions[u].empty()) { continue; }
      rmm::device_uvector<csd_raw_string_region> d_regs(raw_str_regions[u].size(), stream, mr);
      check_cuda(cudaMemcpyAsync(d_regs.data(), raw_str_regions[u].data(),
                                 raw_str_regions[u].size() * sizeof(csd_raw_string_region),
                                 cudaMemcpyHostToDevice, stream.get()),
                 "raw string region descriptors copy");
      data[u] = unpack_csd_raw_string_column(
        d_regs.data(), raw_str_regions[u].size(), rows[u], static_cast<std::int32_t*>(offsets[u].data()),
        stream, mr, mr);
    }
  }

  std::unique_ptr<cudf::column> rowid_col;
  if (emit_csd_rowids) {
    rowid_col = csd::extract_rowids_from_bitvectors(bv_slices, total_bv_rows, stream, mr);
  }

  // 5. Materialize unique `cudf::column`s and splice any carrier / deferred outputs.
  std::vector<std::unique_ptr<cudf::column>> built(unique_cols.size());
  for (std::size_t u = 0; u < unique_cols.size(); ++u) {
    auto const n = static_cast<cudf::size_type>(rows[u]);
    if (n == 0) {
      built[u] = cudf::make_empty_column(types[u]);
      continue;
    }
    if (types[u].id() == cudf::type_id::STRING) {
      auto offsets_column = std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::INT32}, n + 1,
                                                           std::move(offsets[u]), rmm::device_buffer{}, 0);
      built[u] = cudf::make_strings_column(n, std::move(offsets_column), std::move(data[u]), 0, rmm::device_buffer{});
    } else {
      built[u] = std::make_unique<cudf::column>(types[u], n, std::move(data[u]), rmm::device_buffer{}, 0);
    }
  }
  std::uint64_t const final_rows = !unique_cols.empty() ? rows[0] : total_bv_rows;
  return finish_output_table(std::move(built), std::move(rowid_col), final_rows, accounting);
}

std::vector<std::unique_ptr<cudf::column>> materialize_csd_late_mat_bundle(
  late_mat::csd_table_origin const& origin,
  std::span<std::uint32_t const> col_positions,
  std::span<cudf::data_type const> restored_types,
  cudf::column_view const& rowids,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  if (col_positions.size() != restored_types.size()) {
    csd_fail("materialize_csd_late_mat_bundle: col_positions and restored_types size mismatch");
  }
  if (rowids.type().id() != cudf::type_id::UINT64) {
    csd_fail("materialize_csd_late_mat_bundle: expected UINT64 rowids");
  }

  auto const original_count = static_cast<std::int64_t>(rowids.size());
  std::vector<std::unique_ptr<cudf::column>> out_cols;
  out_cols.reserve(col_positions.size());
  if (original_count == 0) {
    for (auto const& dt : restored_types) { out_cols.push_back(cudf::make_empty_column(dt)); }
    return out_cols;
  }
  if (origin.file_paths.empty() || origin.file_paths.size() != origin.file_metadatas.size() ||
      origin.file_paths.size() != origin.original_schemas.size()) {
    csd_fail("materialize_csd_late_mat_bundle: malformed csd_table_origin metadata");
  }

  csd_fpga_open_once();
  flowcsd::add_espresso_count(flowcsd::espresso_count::late_mat_pass2_calls, 1);

  // 1. Sort & deduplicate the surviving 64-bit `(card_idx, file_idx, rg_idx, row_in_rg)` rowids on the GPU.
  auto const sorted = sirius::codegen::sort_unique_global_ids(rowids.data<std::uint64_t>(), original_count, stream, mr);

  // 2. Enumerate the table's row groups in canonical `(card_idx, file_idx, rg_idx)` ascending order so the GPU binary
  //    search and the Pass-2 `GpuRuntime::scan_split` output share identical row ordering.
  std::vector<csd::GpuLateMatTableRg> table_rgs;
  for (std::size_t f = 0; f < origin.file_paths.size(); ++f) {
    std::uint32_t const cid = csd_ki3_enabled() ? csd::GpuRuntime::get().card_of_path(origin.file_paths[f])
                                                : csd::card_index_of_mount_path(origin.file_paths[f]);
    auto const& footer      = *origin.file_metadatas[f];
    for (std::size_t rg = 0; rg < footer.row_groups.size(); ++rg) {
      std::uint64_t const upper = (std::uint64_t(cid) << 24) | (std::uint64_t(f) << 8) | std::uint64_t(rg);
      table_rgs.push_back({upper, cid, std::uint32_t(f), std::uint32_t(rg),
                           std::uint32_t(footer.row_groups[rg].num_rows)});
    }
  }
  std::sort(table_rgs.begin(), table_rgs.end(), [](auto const& a, auto const& b) {
    return a.rg_upper_key < b.rg_upper_key;
  });

  // 3. Build `64 B`-aligned `<= 128 KiB` row-group survival bitmaps on the GPU, skipping all `0`-survivor row groups.
  auto bm_plan = csd::build_late_mat_rg_bitmaps(
    static_cast<std::uint64_t const*>(sorted.ids.data()),
    static_cast<std::int32_t const*>(sorted.count_dev.data()),
    table_rgs,
    stream,
    mr);
  if (bm_plan.unique_count == 0 || bm_plan.touched_rgs.empty()) {
    csd_fail("materialize_csd_late_mat_bundle: non-empty rowids produced zero touched row groups");
  }
  flowcsd::add_espresso_count(flowcsd::espresso_count::late_mat_pass2_rgs, bm_plan.touched_rgs.size());
  flowcsd::add_espresso_count(flowcsd::espresso_count::late_mat_pass2_rows, bm_plan.unique_count);

  // 4. Resolve unique deferred column names and build Pass-2 `BITMAP_LOAD = 1` requests ONLY for touched row groups.
  std::vector<std::string> requested_names;
  requested_names.reserve(col_positions.size());
  std::vector<std::string> unique_cols;
  for (auto const pos : col_positions) {
    if (pos >= origin.column_names.size()) { csd_fail("deferred column_pos out of range in csd_table_origin"); }
    auto const& name = origin.column_names[pos];
    requested_names.push_back(name);
    if (std::find(unique_cols.begin(), unique_cols.end(), name) == unique_cols.end()) {
      unique_cols.push_back(name);
    }
  }
  auto const& first_footer = *origin.file_metadatas.front();
  std::vector<cudf::data_type> unique_types;
  unique_types.reserve(unique_cols.size());
  for (auto const& name : unique_cols) { unique_types.push_back(csd_cudf_type(first_footer, name)); }
  bool const allow_web_raw = (origin.table_name == "hits");

  read_accounting accounting;
  std::vector<csd::GpuSplitFileSlice> split_files;
  std::unordered_map<std::uint32_t, std::unordered_set<std::string>> opt_cache;
  for (std::size_t idx = 0; idx < bm_plan.touched_rgs.size();) {
    std::uint32_t const f   = bm_plan.touched_rgs[idx].file_table_idx;
    std::uint32_t const cid = bm_plan.touched_rgs[idx].card_idx;
    auto const& footer      = *origin.file_metadatas[f];
    auto opt_it             = opt_cache.find(f);
    if (opt_it == opt_cache.end()) {
      opt_it = opt_cache.emplace(f, csd_optional_columns(origin.original_schemas[f])).first;
    }

    csd::GpuSplitFileSlice fslice;
    fslice.path           = origin.file_paths[f];
    fslice.file_table_idx = f;
    while (idx < bm_plan.touched_rgs.size() && bm_plan.touched_rgs[idx].card_idx == cid &&
           bm_plan.touched_rgs[idx].file_table_idx == f) {
      auto const& trg = bm_plan.touched_rgs[idx++];
      csd::RowGroupJob rg_job{trg.rg_idx, trg.rg_num_rows, {}, trg.survivor_count};

      // Predicate chunk 0: external GPU-built row-group survival bitmap (`BITMAP_LOAD = 1`).
      std::uint64_t const needed  = (std::uint64_t(trg.rg_num_rows) + 7ULL) / 8ULL;
      std::uint64_t const aligned = ((needed + 63ULL) / 64ULL) * 64ULL;
      csd::ChunkJob bm_job;
      bm_job.chunk_id             = 0;
      bm_job.row_group            = trg.rg_idx;
      bm_job.rows                 = trg.rg_num_rows;
      bm_job.type                 = csd::PhysicalType::BYTE_ARRAY;
      bm_job.snappy               = false;
      bm_job.max_definition_level = 0;
      bm_job.bytes                = aligned;
      bm_job.predicate            = true;
      bm_job.bitmap_mode          = 1;  // BITMAP_LOAD = 1
      bm_job.has_device_bitmap    = true;
      bm_job.device_bitmap_offset = trg.bitmap_offset;
      rg_job.chunks.push_back(std::move(bm_job));

      std::uint32_t chunk_id = 1;
      for (std::size_t u = 0; u < unique_cols.size(); ++u) {
        ColumnChunk const* chunk = nullptr;
        rg_job.chunks.push_back(csd_chunk_job(
          footer, static_cast<cudf::size_type>(trg.rg_idx), unique_cols[u], chunk_id++, false, opt_it->second,
          allow_web_raw, &chunk));
        auto const pages = data_page_count(chunk->meta_data);
        accounting.add_chunk(*chunk, static_cast<std::int64_t>(trg.survivor_count),
                             static_cast<std::uint64_t>(chunk->meta_data.total_compressed_size), pages, pages);
      }
      fslice.row_groups.push_back(std::move(rg_job));
    }
    split_files.push_back(std::move(fslice));
  }

  // 5. Execute SmartSSD Pass 2 into compact tiles & unpack unique surviving rows directly into GPU memory.
  std::vector<std::unique_ptr<cudf::column>> unique_decoded;
  if (csd_ki3_enabled()) {
    csd::GpuSplitScanOptions scan_opts{};
    scan_opts.is_late_mat_pass2    = true;
    scan_opts.d_ext_bitmaps        = static_cast<std::uint8_t const*>(bm_plan.bitmaps.data());
    scan_opts.d_ext_bitmaps_bytes  = bm_plan.bitmaps.size();
    auto scanned                   = csd::GpuRuntime::get().scan_split(split_files, unique_types, unique_cols, stream, mr, scan_opts);
    if (scanned.total_rows != bm_plan.unique_count) {
      csd_fail("late_mat Pass 2 returned " + std::to_string(scanned.total_rows) + " rows, expected " +
               std::to_string(bm_plan.unique_count));
    }
    unique_decoded = std::move(scanned.unique_columns);
  } else {
    // Host-XRT fallback when testing `FLOWCSD_CSD_LATE_MAT=1` without `FLOWCSD_CSD_KI3=1`: copy bitmaps to host.
    std::vector<std::uint8_t> h_bm(bm_plan.bitmaps.size());
    check_cuda(cudaMemcpyAsync(h_bm.data(), bm_plan.bitmaps.data(), h_bm.size(), cudaMemcpyDeviceToHost, stream.get()),
               "copy pass2 bitmaps to host");
    stream.sync();
    std::vector<csd_file_output> outputs(split_files.size());
    std::vector<std::uint8_t> col_forced_raw(std::max<std::size_t>(1, unique_cols.size()), 0);
    for (std::size_t s = 0; s < split_files.size(); ++s) {
      csd::FileScanRequest req{split_files[s].path, split_files[s].row_groups};
      for (auto& rg : req.row_groups) {
        std::size_t u = 0;
        for (auto& ch : rg.chunks) {
          if (ch.bitmap_mode != 0 && ch.has_device_bitmap) {
            std::uint64_t const needed = (ch.rows + 7ULL) / 8ULL;
            ch.external_bitmap.assign(h_bm.data() + ch.device_bitmap_offset,
                                      h_bm.data() + ch.device_bitmap_offset + needed);
            ch.has_device_bitmap = false;
          } else if (!ch.predicate) {
            if (ch.force_raw_chunk) { col_forced_raw[u] = 1u; }
            outputs[s].column_of_chunk[ch.chunk_id] = u++;
          }
        }
      }
      auto const result      = csd::Runtime::get().scan(req);
      auto const main_bytes  = result->stats().main_data_beats * 64;
      auto const chars_bytes = result->stats().chars_data_beats * 64;
      auto const idx_bytes   = static_cast<std::uint64_t>(result->stats().index_records) * 64;
      {
        flowcsd::espresso_stage_scope const h2d_scope{flowcsd::espresso_stage::pcie_transfer};
        outputs[s].main  = rmm::device_buffer(main_bytes, stream, mr);
        outputs[s].chars = rmm::device_buffer(chars_bytes, stream, mr);
        if (main_bytes) {
          check_cuda(cudaMemcpyAsync(outputs[s].main.data(), result->main(), main_bytes, cudaMemcpyHostToDevice,
                                     stream.get()),
                     "pass2 main copy");
        }
        if (chars_bytes) {
          check_cuda(cudaMemcpyAsync(outputs[s].chars.data(), result->chars(), chars_bytes, cudaMemcpyHostToDevice,
                                     stream.get()),
                     "pass2 chars copy");
        }
        stream.sync();
      }
      flowcsd::add_espresso_flow_bytes(flowcsd::espresso_flow::pcie_to_gpu, main_bytes + chars_bytes + idx_bytes);
      flowcsd::add_espresso_flow_bytes(flowcsd::espresso_flow::late_mat_pass2_pcie, main_bytes + chars_bytes + idx_bytes);
      outputs[s].index = result->index();
    }
    std::vector<std::uint64_t> rows(unique_cols.size(), 0), chars(unique_cols.size(), 0);
    bool const compact = csd_compact_enabled();
    std::vector<csd_placed_region> placed_compact, placed_plain;
    for (std::size_t s = 0; s < split_files.size(); ++s) {
      for (auto const& r : outputs[s].index) {
        if (r.kind == csd::REGION_BITVECTOR) { continue; }
        auto const u          = outputs[s].column_of_chunk.at(r.chunk_id);
        bool const expect_cmp = compact && (col_forced_raw[u] == 0u);
        if (expect_cmp) {
          placed_compact.push_back({s, u, &r, rows[u], chars[u]});
        } else {
          placed_plain.push_back({s, u, &r, rows[u], chars[u]});
        }
        rows[u] += r.elements;
        chars[u] += r.chars_bytes;
      }
    }
    if (!rows.empty() && rows[0] != bm_plan.unique_count) {
      csd_fail("late_mat host Pass 2 returned " + std::to_string(rows[0]) + " rows, expected " +
               std::to_string(bm_plan.unique_count));
    }
    std::vector<rmm::device_buffer> data(unique_cols.size()), offsets(unique_cols.size());
    for (std::size_t u = 0; u < unique_cols.size(); ++u) {
      bool const expect_cmp = compact && (col_forced_raw[u] == 0u);
      if (unique_types[u].id() == cudf::type_id::STRING) {
        offsets[u] = rmm::device_buffer((rows[u] + 1) * sizeof(std::int32_t), stream, mr);
        if (!expect_cmp) { data[u] = rmm::device_buffer(chars[u], stream, mr); }
        check_cuda(cudaMemsetAsync(offsets[u].data(), 0, sizeof(std::int32_t), stream.get()), "pass2 offsets[0]");
      } else {
        data[u] = rmm::device_buffer(rows[u] * cudf::size_of(unique_types[u]), stream, mr);
      }
    }
    {
      flowcsd::espresso_stage_scope const unpack_scope{flowcsd::espresso_stage::gpu_unpack};
      if (!placed_compact.empty()) {
        csd_decode_compact_regions(placed_compact, outputs, unique_types, unique_cols, data, offsets, stream, mr);
      }
      if (!placed_plain.empty()) {
        csd_copy_plain_regions(placed_plain, outputs, unique_types, data, offsets, stream, mr);
      }
    }
    unique_decoded.resize(unique_cols.size());
    for (std::size_t u = 0; u < unique_cols.size(); ++u) {
      auto const n = static_cast<cudf::size_type>(rows[u]);
      if (unique_types[u].id() == cudf::type_id::STRING) {
        auto off_col      = std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::INT32}, n + 1,
                                                      std::move(offsets[u]), rmm::device_buffer{}, 0);
        unique_decoded[u] = cudf::make_strings_column(n, std::move(off_col), std::move(data[u]), 0, rmm::device_buffer{});
      } else {
        unique_decoded[u] = std::make_unique<cudf::column>(unique_types[u], n, std::move(data[u]), rmm::device_buffer{}, 0);
      }
    }
  }

  // Record Pass-2 scan counters (chunk_bytes_full, nvme_read_requested, decoded_materialized).
  {
    std::vector<cudf::column_view> views;
    views.reserve(unique_decoded.size());
    for (auto const& c : unique_decoded) { views.push_back(c->view()); }
    cudf::table_view const unique_tv(views);
    double dec_bytes = 0.0;
    for (std::size_t u = 0; u < unique_cols.size(); ++u) {
      auto const& acc  = accounting.columns[unique_cols[u]];
      double const bpr = decoded_bytes_per_row(unique_tv.column(static_cast<cudf::size_type>(u)), acc, stream);
      dec_bytes += static_cast<double>(acc.rows_decoded) * bpr;
      flowcsd::add_bytes(flowcsd::byte_counter::chunk_bytes_full, acc.scan.chunk_bytes_full);
      flowcsd::add_bytes(flowcsd::byte_counter::nvme_read_requested, acc.scan.nvme_read_requested);
      flowcsd::add_count(flowcsd::event_counter::pages_total, acc.scan.pages_total);
      flowcsd::add_count(flowcsd::event_counter::pages_read, acc.scan.pages_read);
      flowcsd::add_column_scan(origin.table_name + "." + unique_cols[u], acc.scan);
    }
    flowcsd::add_bytes(flowcsd::byte_counter::decoded_materialized, static_cast<std::uint64_t>(dec_bytes));
    flowcsd::add_count(flowcsd::event_counter::row_groups_read, bm_plan.touched_rgs.size());
  }

  // 6. Reorder unique columns back to caller order & `cudf::gather` by `restore_rank` to restore join row order/fan-out.
  cudf::column_view const rank_view(cudf::data_type{cudf::type_id::INT32},
                                    static_cast<cudf::size_type>(original_count),
                                    sorted.restore_rank.data(),
                                    nullptr,
                                    0);
  std::vector<cudf::column_view> gather_src_views;
  gather_src_views.reserve(unique_decoded.size());
  for (auto const& c : unique_decoded) { gather_src_views.push_back(c->view()); }
  std::unique_ptr<cudf::table> gathered;
  {
    flowcsd::espresso_stage_scope const gather_scope{flowcsd::espresso_stage::gpu_unpack};
    gathered = cudf::gather(
      cudf::table_view{gather_src_views}, rank_view, cudf::out_of_bounds_policy::DONT_CHECK, stream, mr);
    stream.sync();
  }
  auto gathered_cols = gathered->release();

  std::vector<std::optional<std::size_t>> first_out(unique_cols.size());
  for (auto const& name : requested_names) {
    auto const u = static_cast<std::size_t>(
      std::distance(unique_cols.begin(), std::find(unique_cols.begin(), unique_cols.end(), name)));
    if (!first_out[u].has_value()) {
      first_out[u] = out_cols.size();
      out_cols.push_back(std::move(gathered_cols.at(u)));
    } else {
      out_cols.push_back(std::make_unique<cudf::column>(out_cols[*first_out[u]]->view(), stream, mr));
    }
  }
  return out_cols;
}

}  // namespace sirius::op::scan
