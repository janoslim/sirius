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

// Card-free tests of the Espresso decoder (src/op/scan/espresso). No SmartSSD is opened: the
// RowGroupScanResults come from Espresso's own host reader (decode_chunk_on_host_for_test, the
// reader the runtime uses for chunks it keeps off the cards), which fills the same UnpackedColumn
// layout as the card path.
//
//   1. results_to_table: every type of phase 1, NULLs, empty strings, several row groups, kept-row
//      subsets at odd bit offsets; compared value by value with cuDF's own Parquet reader. Files
//      in SIRIUS_ESPRESSO_TEST_PARQUET_DIR (real dataset samples) are compared the same way.
//   2. results_to_table on hand-made columns: INT64 decimal storage to DECIMAL32, empty pieces, an
//      all-NULL piece.
//   3. The decode override: an UNFILTERED Espresso table with fewer rows passes Sirius's shared
//      materializer and Sirius re-checks the scan filter on the GPU; ROW_FILTERED skips it; splits
//      of a decoder that reads its own files carry no read-ahead hints.
//   4. The switch: unset, 0, or on for files off the SmartSSD mounts, a scan stays official.
//
// Run: sirius_unittest "[espresso]" (needs one GPU).

#include "helper/type_conversions.hpp"
#include "op/scan/espresso/espresso_columns.hpp"
#include "op/scan/espresso/espresso_scan.hpp"
#include "op/scan/parquet_gpu_ingestible.hpp"
#include "op/scan/parquet_scan_core.hpp"
#include "op/scan/shared_materializer.hpp"
#include "sirius_context.hpp"
#include "util/env_guard.hpp"

#include <slice_host_runtime.hpp>
#include <table_filter_lowering.hpp>

#include <cudf/io/parquet.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/utilities/bit.hpp>

#include <rmm/cuda_device.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/mr/per_device_resource.hpp>

#include <catch.hpp>
#include <duckdb.hpp>
#include <utils/gpu_execution_fixture.hpp>
#include <utils/local_ioctx.hpp>
#include <utils/parquet_fixture_utils.hpp>
#include <utils/table_filter_test_utils.hpp>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

namespace {

namespace scan     = sirius::op::scan;
namespace es       = sirius::op::scan::espresso_scan;
namespace slice_rt = ::espresso::slice_rt;
namespace lowering = ::espresso::table_filter_lowering;

using keep_fn = std::function<bool(uint32_t row_group, uint64_t row)>;

/// Every row of every row group survives.
bool keep_all(uint32_t, uint64_t) { return true; }

/// A pattern that leaves survivors at odd bit offsets in every row group.
bool keep_some(uint32_t row_group, uint64_t row) { return (row * 7 + row_group) % 3 != 0; }

// ── Inputs ─────────────────────────────────────────────────────────────────────────────────────

/// The bytes of the file at @p path.
std::vector<uint8_t> read_file(std::string const& path)
{
  std::ifstream in(path, std::ios::binary);
  REQUIRE(in.good());
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

/// A Parquet file of every column type phase 1 decodes, written by plain DuckDB with row groups
/// of 2048 rows (its writer flushes whole vectors) and a short last row group.
void write_typed_file(std::string const& path)
{
  sirius::test::scoped_sirius_disable disable_guard;
  duckdb::DuckDB db(nullptr);
  duckdb::Connection con(db);
  auto result = con.Query(
    "COPY (SELECT i::INTEGER AS i32, (i * 1000003)::BIGINT AS i64,"
    " (i % 30000 - 15000)::SMALLINT AS i16, (i % 200 - 100)::TINYINT AS i8,"
    " (i % 60000)::USMALLINT AS u16, (i % 250)::UTINYINT AS u8, (i * 7)::UINTEGER AS u32,"
    " (i * 11)::UBIGINT AS u64, DATE '1992-01-01' + (i % 2500)::INTEGER AS d,"
    " (i * 1.25)::DECIMAL(7,2) AS dec7, (i * 3.5 - 900)::DECIMAL(15,2) AS dec15,"
    " TIMESTAMP '2020-01-01 00:00:00' + to_microseconds(i * 1234567) AS ts,"
    " (TIMESTAMP '2020-01-01 00:00:00' + to_milliseconds(i))::TIMESTAMP_MS AS ts_ms,"
    " (i % 3 = 0) AS flag, 'row-' || i AS label,"
    " CASE i % 4 WHEN 0 THEN 'alpha' WHEN 1 THEN 'beta' WHEN 2 THEN '' ELSE 'delta' END AS dict_label,"
    " CASE WHEN i % 7 = 0 THEN NULL ELSE i END::INTEGER AS i32_nulls,"
    " CASE WHEN i % 5 = 0 THEN NULL ELSE 'v' || (i % 13) END AS str_nulls,"
    " CASE WHEN i % 11 = 0 THEN NULL ELSE (i % 9 = 0) END AS flag_nulls"
    " FROM range(10000) t(i)) TO " +
    sirius::test::sql_literal(path) + " (FORMAT PARQUET, ROW_GROUP_SIZE 2048)");
  INFO((result->HasError() ? result->GetError() : std::string()));
  REQUIRE_FALSE(result->HasError());
}

/// Espresso's results for every row group of @p file, read by the runtime's host reader: column j
/// is leaf @p leaves[j], and only the rows @p keep accepts survive.
std::vector<std::shared_ptr<slice_rt::RowGroupScanResult>> host_decoded_results(
  std::vector<uint8_t> const& file,
  slice_rt::ParquetFileMeta const& meta,
  std::vector<uint32_t> const& leaves,
  keep_fn const& keep)
{
  std::vector<std::shared_ptr<slice_rt::RowGroupScanResult>> results;
  for (uint32_t rg = 0; rg < meta.row_groups.size(); ++rg) {
    auto const& group = meta.row_groups[rg];
    // The survivor bitmap: LSB first, padded to whole 64-bit words.
    std::vector<uint8_t> survivors((group.num_rows + 63) / 64 * 8, 0);
    uint64_t kept = 0;
    for (uint64_t row = 0; row < group.num_rows; ++row) {
      if (!keep(rg, row)) continue;
      survivors[row / 8] |= static_cast<uint8_t>(1u << (row % 8));
      ++kept;
    }
    auto result            = std::make_shared<slice_rt::RowGroupScanResult>();
    result->file_path      = meta.original_path;
    result->rg_idx         = group.row_group_idx;
    result->rg_rows        = group.num_rows;
    result->surviving_rows = kept;
    for (auto const leaf : leaves) {
      auto const& chunk = group.columns.at(leaf);
      slice_rt::UnpackedColumn column;
      slice_rt::decode_chunk_on_host_for_test(meta,
                                              rg,
                                              leaf,
                                              kept == group.num_rows ? nullptr : survivors.data(),
                                              kept,
                                              file.data() + chunk.start_offset,
                                              static_cast<std::size_t>(chunk.total_compressed_size),
                                              /*preserve_string_dict=*/false,
                                              /*preserve_numeric_dict=*/false,
                                              &column);
      result->columns.push_back(std::move(column));
    }
    results.push_back(std::move(result));
  }
  return results;
}

/// The cuDF type Sirius expects for a leaf: Espresso's DuckDB type of it, mapped as Sirius maps
/// a scan's DuckDB schema (the install-time check compares exactly these).
cudf::data_type sirius_type_of(slice_rt::ParquetLeafSchema const& leaf)
{
  return sirius::require_cudf_type(sirius::from_duckdb(lowering::map_parquet_leaf_to_duckdb(leaf)));
}

// ── Comparison ─────────────────────────────────────────────────────────────────────────────────

/// One column on the host: per row, whether it is valid and its bytes (a fixed-width value, or
/// the characters of a string; empty for a NULL row).
struct host_column {
  cudf::data_type type{cudf::type_id::EMPTY};
  std::vector<bool> valid;
  std::vector<std::string> cells;
};

/// Copy @p column (offset 0) to the host.
host_column to_host(cudf::column_view const& column, ::cuda::stream_ref stream)
{
  REQUIRE(column.offset() == 0);
  host_column out;
  out.type        = column.type();
  auto const rows = static_cast<std::size_t>(column.size());
  std::vector<cudf::bitmask_type> mask;
  if (column.nullable()) {
    mask.resize(cudf::num_bitmask_words(column.size()));
    REQUIRE(cudaMemcpyAsync(mask.data(), column.null_mask(), mask.size() * sizeof(cudf::bitmask_type),
                            cudaMemcpyDeviceToHost, stream.get()) == cudaSuccess);
  }
  std::vector<int64_t> offsets(rows + 1, 0);
  std::vector<char> bytes;
  if (column.type().id() == cudf::type_id::STRING) {
    cudf::strings_column_view strings(column);
    auto const offset_view = strings.offsets();
    if (offset_view.type().id() == cudf::type_id::INT64) {
      REQUIRE(cudaMemcpyAsync(offsets.data(), offset_view.head<int64_t>(), offsets.size() * sizeof(int64_t),
                              cudaMemcpyDeviceToHost, stream.get()) == cudaSuccess);
    } else {
      std::vector<int32_t> narrow(rows + 1, 0);
      if (rows != 0)
        REQUIRE(cudaMemcpyAsync(narrow.data(), offset_view.head<int32_t>(), narrow.size() * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, stream.get()) == cudaSuccess);
      stream.sync();
      std::copy(narrow.begin(), narrow.end(), offsets.begin());
    }
    stream.sync();
    bytes.resize(static_cast<std::size_t>(offsets[rows]));
    if (!bytes.empty())
      REQUIRE(cudaMemcpyAsync(bytes.data(), strings.chars_begin(stream), bytes.size(), cudaMemcpyDeviceToHost,
                              stream.get()) == cudaSuccess);
  } else {
    auto const width = static_cast<std::size_t>(cudf::size_of(column.type()));
    for (std::size_t row = 0; row <= rows; ++row) {
      offsets[row] = static_cast<int64_t>(row * width);
    }
    bytes.resize(rows * width);
    if (!bytes.empty())
      REQUIRE(cudaMemcpyAsync(bytes.data(), column.head<char>(), bytes.size(), cudaMemcpyDeviceToHost,
                              stream.get()) == cudaSuccess);
  }
  stream.sync();
  for (std::size_t row = 0; row < rows; ++row) {
    bool const valid = !column.nullable() || cudf::bit_is_set(mask.data(), static_cast<cudf::size_type>(row));
    out.valid.push_back(valid);
    out.cells.push_back(valid ? std::string(bytes.data() + offsets[row], bytes.data() + offsets[row + 1])
                              : std::string());
  }
  return out;
}

/// The rows of @p reference (one whole file, in row-group order) that @p keep accepts.
host_column kept_rows(host_column const& reference,
                      slice_rt::ParquetFileMeta const& meta,
                      keep_fn const& keep)
{
  host_column out;
  out.type        = reference.type;
  std::size_t row = 0;
  for (uint32_t rg = 0; rg < meta.row_groups.size(); ++rg) {
    for (uint64_t local = 0; local < meta.row_groups[rg].num_rows; ++local, ++row) {
      if (!keep(rg, local)) continue;
      out.valid.push_back(reference.valid.at(row));
      out.cells.push_back(reference.cells.at(row));
    }
  }
  REQUIRE(row == reference.cells.size());
  return out;
}

/// Compare one column value by value; @p name labels a failure.
void check_same_column(host_column const& expected, host_column const& actual, std::string const& name)
{
  INFO("column " << name);
  CHECK(actual.type == expected.type);
  REQUIRE(actual.cells.size() == expected.cells.size());
  std::size_t mismatches = 0;
  for (std::size_t row = 0; row < expected.cells.size(); ++row) {
    if (actual.valid[row] != expected.valid[row] || actual.cells[row] != expected.cells[row]) {
      if (mismatches++ < 5) {
        UNSCOPED_INFO("row " << row << ": valid " << actual.valid[row] << " vs " << expected.valid[row]);
      }
    }
  }
  CHECK(mismatches == 0);
}

/// Convert the Espresso results of @p path with results_to_table and compare every leaf with
/// cuDF's own reader of the same file, for all rows and for a kept subset.
void check_file_against_cudf(std::string const& path)
{
  INFO("file " << path);
  rmm::cuda_stream stream;
  auto mr         = rmm::mr::get_current_device_resource_ref();
  auto const file = read_file(path);
  auto meta       = slice_rt::parse_parquet_metadata_from_memory_for_test(file.data(), file.size());
  REQUIRE(meta);
  REQUIRE_FALSE(meta->row_groups.empty());

  // Every leaf, as the types Sirius expects for them.
  std::vector<uint32_t> leaves;
  std::vector<cudf::data_type> types;
  std::vector<std::string> names;
  for (uint32_t leaf = 0; leaf < meta->leaves.size(); ++leaf) {
    leaves.push_back(leaf);
    types.push_back(sirius_type_of(meta->leaves[leaf]));
    names.push_back(meta->leaves[leaf].name);
  }

  // cuDF's reader of the whole file is the reference.
  auto options   = cudf::io::parquet_reader_options::builder(cudf::io::source_info{path}).column_names(names).build();
  auto reference = cudf::io::read_parquet(options, stream, mr).tbl;
  REQUIRE(reference->num_columns() == static_cast<cudf::size_type>(leaves.size()));

  for (bool const subset : {false, true}) {
    INFO((subset ? "kept subset" : "all rows"));
    keep_fn const keep = subset ? keep_fn(keep_some) : keep_fn(keep_all);
    auto const results = host_decoded_results(file, *meta, leaves, keep);
    auto table = es::results_to_table(results, types, es::pinned_staging_pool::shared(), stream, mr);
    REQUIRE(table->num_columns() == reference->num_columns());
    for (std::size_t j = 0; j < leaves.size(); ++j) {
      auto const expected = kept_rows(to_host(reference->view().column(j), stream), *meta, keep);
      check_same_column(expected, to_host(table->view().column(j), stream), names[j]);
    }
  }
}

// ── Decode override fixture ────────────────────────────────────────────────────────────────────

/// A scan of the first @p columns of @p path (all BIGINT), with `id > 100` pushed on column 0.
std::unique_ptr<scan::parquet_ingestible_table_info> bigint_scan_of(std::string const& path,
                                                                     std::vector<std::string> const& columns)
{
  auto info                 = std::make_unique<scan::parquet_ingestible_table_info>();
  info->resolved_file_paths = {path};
  for (auto const& name : columns) {
    info->column_ids.emplace_back(info->names.size());
    info->names.push_back(name);
    info->returned_types.push_back(sirius::logical_type::make(sirius::type_id::BIGINT));
  }
  info->projected_output_count = columns.size();
  info->table_filters          = duckdb::make_uniq<duckdb::TableFilterSet>();
  info->table_filters->PushFilter(
    duckdb::ProjectionIndex(0),
    sirius::test::constant_filter(duckdb::ExpressionType::COMPARE_GREATERTHAN, duckdb::Value::BIGINT(100)));
  return info;
}

/// The splits of @p ingestible, as the scan manager would emit them. They are held in shared
/// pointers, as the scan operator holds them (sirius_gpu_scan_operator_data): only then does
/// parquet_scan_core hand the decoder the split's own scan_info (prepared_split::info comes from
/// weak_from_this), which the Espresso decoder needs for the dynamic filters' key ranges.
template <class Ingestible>
std::vector<std::shared_ptr<scan::scan_info>> splits_of(Ingestible& ingestible)
{
  auto ioctx     = sirius::test::make_test_local_ioctx();
  auto prepare   = ingestible.next_split_provider([ioctx](std::string_view) { return ioctx; });
  auto coalescer = ingestible.create_batch_coalescer();
  auto emitted   = coalescer->push(prepare({}));
  for (auto& split : coalescer->flush()) {
    emitted.push_back(std::move(split));
  }
  std::vector<std::shared_ptr<scan::scan_info>> splits;
  for (auto& split : emitted) {
    splits.push_back(std::shared_ptr<scan::scan_info>(std::move(split)));
  }
  return splits;
}

/// Bytes the splits ask the read-ahead for.
std::size_t hinted_bytes(std::vector<std::shared_ptr<scan::scan_info>> const& splits)
{
  std::size_t bytes = 0;
  for (auto const& split : splits) {
    for (auto const& hint : split->fadvise_hints()) {
      for (auto const& range : hint.ranges) {
        bytes += static_cast<std::size_t>(range.size());
      }
    }
  }
  return bytes;
}

/// The scan output of every split of @p ingestible, one column of ids on the host.
template <class Ingestible>
std::vector<int64_t> scan_ids(Ingestible& ingestible,
                              std::vector<std::shared_ptr<scan::scan_info>> const& splits,
                              cucascade::memory::memory_space& space,
                              rmm::cuda_stream& stream)
{
  std::vector<int64_t> ids;
  for (auto const& split : splits) {
    auto batch  = ingestible.materialize_metadata_to_table(*split, space, stream, false, nullptr);
    auto output = ingestible.post_filter_and_project(std::move(batch), space, stream, false, nullptr, nullptr, {});
    auto column = output->view().column(0);
    std::vector<int64_t> part(column.size());
    if (!part.empty())
      REQUIRE(cudaMemcpyAsync(part.data(), column.template data<int64_t>(), part.size() * sizeof(int64_t),
                              cudaMemcpyDeviceToHost, stream.value()) == cudaSuccess);
    stream.synchronize();
    ids.insert(ids.end(), part.begin(), part.end());
  }
  return ids;
}

}  // namespace

TEST_CASE("Espresso results become the table cuDF's Parquet reader returns", "[espresso][scan]")
{
  sirius::test::scratch_dir dir("espresso_types");
  auto const path = dir.file("types.parquet");
  write_typed_file(path);
  check_file_against_cudf(path);
}

TEST_CASE("Espresso results of dataset samples match cuDF's Parquet reader", "[espresso][scan]")
{
  char const* samples = std::getenv("SIRIUS_ESPRESSO_TEST_PARQUET_DIR");
  if (samples == nullptr || samples[0] == '\0') SKIP("SIRIUS_ESPRESSO_TEST_PARQUET_DIR is not set");
  std::size_t files = 0;
  for (auto const& entry : std::filesystem::directory_iterator(samples)) {
    if (entry.path().extension() != ".parquet") continue;
    check_file_against_cudf(entry.path().string());
    ++files;
  }
  REQUIRE(files > 0);
}

TEST_CASE("Espresso results_to_table handles narrowing, empty pieces and NULL pieces", "[espresso][scan]")
{
  rmm::cuda_stream stream;
  auto mr = rmm::mr::get_current_device_resource_ref();
  // One INT64-stored DECIMAL(9,2) column in three pieces: 5 rows with NULLs, an empty piece, and
  // 3 rows that are all NULL, so the second NULL run starts at bit 5.
  auto piece = [](std::vector<int64_t> const& values, std::vector<bool> const& valid) {
    auto result            = std::make_shared<slice_rt::RowGroupScanResult>();
    result->surviving_rows = values.size();
    slice_rt::UnpackedColumn column;
    column.hw_type   = slice_rt::HwPhysicalType::INT64;
    column.row_count = static_cast<uint32_t>(values.size());
    column.buf_values.resize_uninit(values.size() * sizeof(int64_t));
    if (!values.empty()) std::memcpy(column.buf_values.data(), values.data(), values.size() * sizeof(int64_t));
    column.has_nulls = !valid.empty();
    if (column.has_nulls) {
      column.buf_validity.resize_uninit((values.size() + 7) / 8);
      std::memset(column.buf_validity.data(), 0, column.buf_validity.size());
      for (std::size_t row = 0; row < valid.size(); ++row) {
        if (valid[row]) column.buf_validity.data()[row / 8] |= static_cast<uint8_t>(1u << (row % 8));
      }
    }
    result->columns.push_back(std::move(column));
    return result;
  };
  std::vector<std::shared_ptr<slice_rt::RowGroupScanResult>> results{
    piece({101, -202, 303, 404, 505}, {true, false, true, true, false}),
    piece({}, {}),
    piece({7, 8, 9}, {false, false, false})};
  std::vector<cudf::data_type> const types{cudf::data_type{cudf::type_id::DECIMAL32, -2}};
  auto table = es::results_to_table(results, types, es::pinned_staging_pool::shared(), stream, mr);
  auto host  = to_host(table->view().column(0), stream);
  CHECK(table->view().column(0).null_count() == 5);
  std::vector<bool> const valid{true, false, true, true, false, false, false, false};
  std::vector<int32_t> const values{101, 0, 303, 404, 0, 0, 0, 0};
  REQUIRE(host.valid == valid);
  for (std::size_t row = 0; row < valid.size(); ++row) {
    if (!valid[row]) continue;
    int32_t value = 0;
    std::memcpy(&value, host.cells[row].data(), sizeof(value));
    CHECK(value == values[row]);
  }

  // No result at all still gives a table of the right types: an empty string column has one offset.
  auto empty = es::results_to_table({}, std::vector<cudf::data_type>{cudf::data_type{cudf::type_id::STRING}},
                                    es::pinned_staging_pool::shared(), stream, mr);
  CHECK(empty->num_rows() == 0);
  CHECK(empty->view().column(0).type().id() == cudf::type_id::STRING);

  // A dictionary-coded column breaks the session contract and is refused, not misread.
  auto coded = piece({1}, {});
  coded->columns[0].is_dict_encoded = true;
  std::vector<std::shared_ptr<slice_rt::RowGroupScanResult>> const refused{coded};
  CHECK_THROWS_AS(es::results_to_table(refused, types, es::pinned_staging_pool::shared(), stream, mr),
                  std::invalid_argument);
}

TEST_CASE_METHOD(sirius::test::GpuExecutionFixture,
                 "Espresso-shaped decodes pass the shared materializer and keep Sirius's filter",
                 "[espresso][scan][integration]")
{
  sirius::test::scratch_dir dir("espresso_override");
  auto const path = dir.file("ids.parquet");
  run_ok("COPY (SELECT i::BIGINT id, (i % 7)::BIGINT k FROM range(5000) t(i)) TO " + dir.file_literal("ids.parquet") +
         " (FORMAT PARQUET, ROW_GROUP_SIZE 2048)");
  auto context = sirius::test::get_registered_sirius_context(*con);
  auto* space  = context->get_memory_manager().get_memory_space(cucascade::memory::Tier::GPU,
                                                               rmm::get_current_cuda_device().value());
  REQUIRE(space);
  rmm::cuda_stream stream;

  // Official baseline: the cuDF reader with `id > 100`.
  scan::parquet_scan_core official(bigint_scan_of(path, {"id", "k"}));
  auto official_splits = splits_of(official);
  REQUIRE(hinted_bytes(official_splits) > 0);
  auto const expected_all = scan_ids(official, official_splits, *space, stream);
  REQUIRE(expected_all.size() == 4899);

  // The Espresso decoder's shape: rows decoded by Espresso's host reader, every even id kept
  // (including ids <= 100 that the pushed filter rejects), handed over without lineage.
  auto const file = read_file(path);
  auto meta       = slice_rt::parse_parquet_metadata_from_memory_for_test(file.data(), file.size());
  REQUIRE(meta);
  auto const even = [](uint32_t rg, uint64_t row) { return (rg * 2048 + row) % 2 == 0; };
  auto const state = GENERATE(scan::filter_state::UNFILTERED, scan::filter_state::ROW_FILTERED);
  scan::parquet_scan_core core(bigint_scan_of(path, {"id", "k"}));
  core.set_decoder_reads_files();
  int calls = 0;
  core.set_decode_override([&](scan::prepared_split const& split, scan::materializer_inputs const&, auto const&,
                               ::cuda::stream_ref s, rmm::device_async_resource_ref mr) {
    ++calls;
    // Without dynamic filters the key ranges leave every planned row group.
    auto const* physical = dynamic_cast<scan::parquet_split_info const*>(split.info.get());
    REQUIRE(physical);
    auto const kept = core.key_range_row_groups(*physical);
    REQUIRE(kept.size() == physical->rg_slices.size());
    for (std::size_t i = 0; i < kept.size(); ++i) {
      CHECK(kept[i] == physical->rg_slices[i].row_group_indices);
    }
    auto results = host_decoded_results(file, *meta, {0, 1}, even);
    std::vector<cudf::data_type> const types(2, cudf::data_type{cudf::type_id::INT64});
    scan::decode_result decoded;
    decoded.batch.table = scan::owning_table_view{
      es::results_to_table(results, types, es::pinned_staging_pool::shared(), s, mr)};
    decoded.batch.state = state;
    return decoded;
  });
  auto splits = splits_of(core);
  REQUIRE(splits.size() == 1);
  // A decoder that reads its own files gets splits without read-ahead hints.
  CHECK(hinted_bytes(splits) == 0);
  auto const ids = scan_ids(core, splits, *space, stream);
  CHECK(calls == 1);
  std::vector<int64_t> expected;
  for (int64_t id = 0; id < 5000; id += 2) {
    // UNFILTERED: Sirius re-checks `id > 100` on the GPU. ROW_FILTERED: it trusts the decoder.
    if (state == scan::filter_state::ROW_FILTERED || id > 100) expected.push_back(id);
  }
  CHECK(ids == expected);
}

TEST_CASE_METHOD(sirius::test::GpuExecutionFixture,
                 "Espresso switch off or a scan off the SmartSSD mounts leaves the scan official",
                 "[espresso][scan][integration]")
{
  sirius::test::scratch_dir dir("espresso_switch");
  auto const path = dir.file("ids.parquet");
  run_ok("COPY (SELECT i::BIGINT id, (i % 7)::BIGINT k FROM range(5000) t(i)) TO " + dir.file_literal("ids.parquet") +
         " (FORMAT PARQUET, ROW_GROUP_SIZE 2048)");
  auto context = sirius::test::get_registered_sirius_context(*con);
  auto* space  = context->get_memory_manager().get_memory_space(cucascade::memory::Tier::GPU,
                                                               rmm::get_current_cuda_device().value());
  REQUIRE(space);
  rmm::cuda_stream stream;

  auto official        = scan::make_ingestible(bigint_scan_of(path, {"id", "k"}));
  auto official_splits = splits_of(*official);
  auto const expected  = scan_ids(*official, official_splits, *space, stream);

  struct setting {
    std::optional<std::string> value;
    std::string reason;
  };
  auto const [value, reason] = GENERATE(setting{std::nullopt, "SIRIUS_ESPRESSO is off"},
                                        setting{std::string("0"), "SIRIUS_ESPRESSO is off"},
                                        setting{std::string("off"), "SIRIUS_ESPRESSO is off"},
                                        setting{std::string("1"), "file not on a SmartSSD mount: "});
  INFO("SIRIUS_ESPRESSO=" << value.value_or("<unset>"));
  sirius::util::env_guard guard("SIRIUS_ESPRESSO", value);
  auto scan_under_test = scan::make_ingestible(bigint_scan_of(path, {"id", "k"}));
  CHECK(es::install_decoder(*scan_under_test).starts_with(reason));
  auto splits = splits_of(*scan_under_test);
  CHECK(splits.size() == official_splits.size());
  CHECK(hinted_bytes(splits) == hinted_bytes(official_splits));
  CHECK(scan_ids(*scan_under_test, splits, *space, stream) == expected);
}

TEST_CASE("Espresso switch refuses a value it does not know", "[espresso][scan]")
{
  sirius::util::env_guard guard("SIRIUS_ESPRESSO", std::string("maybe"));
  CHECK_THROWS(es::enabled());
}
