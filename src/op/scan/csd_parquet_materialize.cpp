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

/*
 * SmartSSD Computational Storage Drive (CSD) Parquet scan and post-join late-materialization execution.
 *
 * Purpose:
 *   Execute Espresso Key Ideas 1, 2, and 3 on the eight SmartSSD FPGAs from Sirius's Parquet scan operator:
 *     - Key Idea 1 (`ESPRESSO_CSD_FPGA=1`): in-SSD Parquet Snappy/Dictionary/Delta decoding, multi-interval and
 *       streaming string predicate evaluation, and column projection.
 *     - Key Idea 2 (`ESPRESSO_CSD_COMPACT=4`): ROM-FSST + Delta-FOR v5 compact-tile transcoding (`0xC7` magic) and
 *       GPU tile unpacking (`::espresso::scan::csd_tile_decoder`).
 *     - Key Idea 3 (`ESPRESSO_CSD_KI3=1`): GPU-initiated NVMe + BAR0 + XDMA pipelined streaming (`GpuRuntime`),
 *       parallel GPU Parquet footer parsing & statistics pruning (`csd_ki3_plan_table_files`), Stage-A / Stage-B
 *       decoupled prefetching (`stage_csd_fpga_ki3` / `unpack_csd_fpga_ki3`), and survival-bitmap Pass 2
 *       (`materialize_csd_late_mat_bundle`).
 *
 * Inputs:
 *   - `parquet_source` slices with parsed Parquet metadata and raw Thrift `original_schema`.
 *   - Per-query scan catalog (`$ESPRESSO_CSD_CATALOG`) and active query tag (`$ESPRESSO_QUERY`).
 *
 * Outputs:
 *   - Materialized `cudf::table`s (Pass 1 / full scans) or `std::vector<std::unique_ptr<cudf::column>>` (Pass 2).
 *
 * Build:
 *   Compiled as part of `sirius_objects` (`src/op/CMakeLists.txt`).
 */

#include "op/scan/csd_parquet_scan_internal.hpp"
#include "op/scan/parquet_materialize.hpp"

#include "codegen/selection/row_id_space.hpp"
#include "espresso/csd_fpga_assemble.hpp"
#include "espresso/csd_fpga_runtime.hpp"
#include "espresso/csd_gpu_runtime.hpp"
#include "espresso/cudf_io.hpp"
#include "espresso/espresso_config.hpp"
#include "espresso/espresso_stats.hpp"
#include "late_mat/column_origin.hpp"
#include "late_mat/defer_directive.hpp"
#include "telemetry/nvtx.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/utilities/span.hpp>
#include <cudf/utilities/traits.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>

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
#include <limits>
#include <mutex>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace sirius::op::scan {

using cudf::io::parquet::ColumnChunk;
using cudf::io::parquet::ColumnChunkMetaData;
using cudf::io::parquet::FileMetaData;
using detail::chunk_start_offset;
using detail::data_page_count;
using detail::decoded_bytes_per_row;
using detail::parse_optional_leaf_columns;
using detail::path_of;
using detail::read_accounting;
using detail::record_scan_counters;

namespace detail {

namespace {

/// Minimal cursor over Thrift Compact Protocol bytes shared by footer `schema` slice extraction and leaf repetition
/// inspection. Avoids duplicating varint, zigzag, and recursive compact-value skipping across translation units.
struct thrift_compact_cursor {
  std::span<std::uint8_t const> bytes;
  std::size_t pos = 0;

  std::uint8_t read_byte()
  {
    if (pos >= bytes.size()) {
      throw std::runtime_error("[csd_parquet_materialize] truncated Thrift Compact stream");
    }
    return bytes[pos++];
  }

  std::uint64_t read_varint()
  {
    std::uint64_t value = 0;
    for (unsigned shift = 0; shift < 64; shift += 7) {
      auto const b = read_byte();
      value |= std::uint64_t(b & 0x7fu) << shift;
      if ((b & 0x80u) == 0u) { return value; }
    }
    throw std::runtime_error("[csd_parquet_materialize] invalid varint in Thrift Compact stream");
  }

  static std::int64_t decode_zigzag(std::uint64_t z) noexcept
  {
    return static_cast<std::int64_t>(z >> 1) ^ -static_cast<std::int64_t>(z & 1u);
  }

  /// Skip one Thrift Compact value of `type_code` (`in_struct_field` indicates boolean values encoded in the header).
  void skip_value(unsigned type_code, bool in_struct_field)
  {
    switch (type_code) {
      case 1:
      case 2:
        if (!in_struct_field) { std::ignore = read_byte(); }
        return;
      case 3:
        std::ignore = read_byte();
        return;
      case 4:
      case 5:
      case 6:
        std::ignore = read_varint();
        return;
      case 7:
        if (bytes.size() - pos < 8u) {
          throw std::runtime_error("[csd_parquet_materialize] truncated 8-byte Thrift value");
        }
        pos += 8u;
        return;
      case 8: {
        auto const len = read_varint();
        if (len > bytes.size() - pos) {
          throw std::runtime_error("[csd_parquet_materialize] truncated binary Thrift value");
        }
        pos += static_cast<std::size_t>(len);
        return;
      }
      case 9:
      case 10: {
        auto const header = read_byte();
        std::uint64_t cnt = header >> 4;
        if (cnt == 15u) { cnt = read_varint(); }
        for (std::uint64_t i = 0; i < cnt; ++i) { skip_value(header & 0x0fu, false); }
        return;
      }
      case 11: {
        auto const cnt = read_varint();
        if (cnt == 0u) { return; }
        auto const kv = read_byte();
        for (std::uint64_t i = 0; i < cnt; ++i) {
          skip_value(kv >> 4, false);
          skip_value(kv & 0x0fu, false);
        }
        return;
      }
      case 12:
        for (;;) {
          auto const field_header = read_byte();
          if (field_header == 0u) { return; }
          if ((field_header >> 4) == 0u) { std::ignore = read_varint(); }
          skip_value(field_header & 0x0fu, true);
        }
      default:
        throw std::runtime_error("[csd_parquet_materialize] invalid Thrift Compact type code");
    }
  }
};

}  // namespace

std::vector<std::uint8_t> extract_thrift_compact_schema_slice(std::span<std::uint8_t const> footer_bytes)
{
  thrift_compact_cursor cur{footer_bytes, 0};
  std::int64_t field_id = 0;
  for (;;) {
    auto const header = cur.read_byte();
    if (header == 0u) { break; }
    if ((header >> 4) != 0u) {
      field_id += static_cast<std::int64_t>(header >> 4);
    } else {
      field_id = thrift_compact_cursor::decode_zigzag(cur.read_varint());
    }
    std::size_t const start = cur.pos;
    cur.skip_value(header & 0x0fu, true);
    if (field_id == 2) {
      return std::vector<std::uint8_t>(footer_bytes.begin() + static_cast<std::ptrdiff_t>(start),
                                       footer_bytes.begin() + static_cast<std::ptrdiff_t>(cur.pos));
    }
  }
  return {};
}

std::unordered_set<std::string> parse_optional_leaf_columns(std::span<std::uint8_t const> serialized_schema)
{
  if (serialized_schema.empty()) {
    throw std::runtime_error("[materialize_csd_fpga] no serialized footer schema to read column repetition from");
  }
  // Why not `FileMetaData::schema`: `hybrid_scan_reader` rewrites every REQUIRED field to OPTIONAL there, and a
  // REQUIRED Parquet column has no definition levels in its pages, so the FPGA engine must be given the file's true
  // repetition (`repetition_type == 1` OPTIONAL on leaf `SchemaElement`s with `num_children == 0`).
  thrift_compact_cursor cur{serialized_schema, 0};
  auto const list_header = cur.read_byte();
  std::uint64_t count    = list_header >> 4;
  if (count == 15u) { count = cur.read_varint(); }
  if ((list_header & 0x0fu) != 12u) {
    throw std::runtime_error("[materialize_csd_fpga] serialized schema is not a Thrift list of structs");
  }

  std::unordered_set<std::string> optional_leaves;
  for (std::uint64_t elem_idx = 0; elem_idx < count; ++elem_idx) {
    std::int64_t repetition = 0;
    std::int64_t children   = 0;
    std::string name;
    for (std::int64_t field = 0;;) {
      auto const field_header = cur.read_byte();
      if (field_header == 0u) { break; }
      field = ((field_header >> 4) != 0u)
                ? (field + static_cast<std::int64_t>(field_header >> 4))
                : thrift_compact_cursor::decode_zigzag(cur.read_varint());
      unsigned const type = field_header & 0x0fu;
      if (field == 3 && type == 5u) {
        repetition = thrift_compact_cursor::decode_zigzag(cur.read_varint());
      } else if (field == 4 && type == 8u) {
        auto const length = cur.read_varint();
        if (length > serialized_schema.size() - cur.pos) {
          throw std::runtime_error("[materialize_csd_fpga] truncated column name in serialized schema");
        }
        name.assign(reinterpret_cast<char const*>(serialized_schema.data() + cur.pos),
                    static_cast<std::size_t>(length));
        cur.pos += static_cast<std::size_t>(length);
      } else if (field == 5 && type == 5u) {
        children = thrift_compact_cursor::decode_zigzag(cur.read_varint());
      } else {
        cur.skip_value(type, true);
      }
    }
    if (elem_idx > 0u && children == 0 && repetition == 1) {
      optional_leaves.insert(std::move(name));
    }
  }
  return optional_leaves;
}

}  // namespace detail

namespace {

namespace csd      = ::espresso::csd;
namespace csd_scan = ::espresso::scan;

constexpr std::size_t CSD_MAX_FILE_WORKERS              = 16;   // concurrent file scans on host-XRT path (8 cards x 2)
constexpr std::uint64_t AXI_BEAT_BYTES                  = 64;   // 512-bit SmartSSD AXI beat / index record width
constexpr std::size_t KI3_FOOTER_PARALLEL_MIN_FILES     = 8;    // parallelize host FileMetaData build at >= 8 files
constexpr std::size_t KI3_FOOTER_MAX_BUILD_WORKERS      = 16;   // max CPU threads building cached FileMetaData entries
constexpr std::uint32_t RG_UPPER_KEY_CARD_SHIFT         = 24;   // [31:24] card_idx in 32-bit `(card, file, rg)` key
constexpr std::uint32_t RG_UPPER_KEY_FILE_SHIFT         = 8;    // [23:8]  file_idx in 32-bit `(card, file, rg)` key

/// One predicate of a CSD catalog scan: either a column interval/pattern predicate (`bitmap_mode == 0`)
/// or an external row-group survival bitmap (`bitmap_mode == 1` LOAD, `2` AND).
struct csd_catalog_predicate {
  std::string column;
  std::uint8_t bitmap_mode = 0;
  std::vector<csd::Interval> intervals;
};

/// One scan entry parsed from `$ESPRESSO_CSD_CATALOG`.
struct csd_catalog_scan {
  std::string query;
  std::string table;
  std::string name;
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

/// Load and memoize the scan catalog named by `$ESPRESSO_CSD_CATALOG`.
std::vector<csd_catalog_scan> const& csd_catalog()
{
  static std::vector<csd_catalog_scan> const catalog = [] {
    auto const path = required_env("ESPRESSO_CSD_CATALOG");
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

/// Normalize `$ESPRESSO_QUERY` into canonical `q01..q22` form.
std::string current_espresso_query()
{
  auto query = required_env("ESPRESSO_QUERY");
  if (query.size() == 2 && query[0] == 'q') { query = "q0" + query.substr(1); }
  return query;
}

/// Resolve the catalog entry for `table` in the active query, disambiguating multi-scan tables (Q22 `customer`) by
/// exact projected column set.
csd_catalog_scan const& csd_matching_scan(
  std::string const& table, std::vector<std::string> const& unique_columns)
{
  auto const query = current_espresso_query();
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

/// Map a Parquet leaf `SchemaElement` in `footer` named `name` to the `cudf::data_type` unpacked on the GPU.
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

/// Build the `ChunkJob` descriptor for `name` in `row_group`, populating `*chunk_out` with its footer entry.
csd::ChunkJob csd_chunk_job(FileMetaData const& footer,
                            cudf::size_type row_group,
                            std::string const& name,
                            std::uint32_t chunk_id,
                            bool predicate,
                            std::unordered_set<std::string> const& optional_columns,
                            ColumnChunk const** chunk_out)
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
  job.snappy                = meta.codec == cudf::io::parquet::Compression::SNAPPY;
  job.max_definition_level  = optional_columns.count(name) ? 1 : 0;
  job.file_offset           = static_cast<std::uint64_t>(chunk_start_offset(meta));
  job.bytes                 = static_cast<std::uint64_t>(meta.total_compressed_size);
  job.uncompressed_bytes    = static_cast<std::uint64_t>(meta.total_uncompressed_size);
  job.predicate             = predicate;
  *chunk_out                = &*it;
  return job;
}

/// Active compact-tile mode from `$ESPRESSO_CSD_COMPACT`: `0` (raw stream) or `4` (ROM-FSST + Delta-FOR v5 tiles).
/// Fails explicitly on retired modes (`1, 2, 3, 5`) rather than silently falling back.
std::uint32_t csd_compact_mode()
{
  char const* env = std::getenv("ESPRESSO_CSD_COMPACT");
  if (env == nullptr || *env == '\0' || std::string_view(env) == "0") {
    return csd::COMPACT_TILES_OFF;
  }
  if (std::string_view(env) == "4") {
    return csd::COMPACT_TILES_DELTA_FOR_V5;
  }
  csd_fail("unsupported ESPRESSO_CSD_COMPACT='" + std::string(env) +
           "' (only 0 [raw] and 4 [ROM-FSST + Delta-FOR v5] are supported; legacy modes 1/2/3/5 were removed)");
}

bool csd_compact_enabled() { return csd_compact_mode() != csd::COMPACT_TILES_OFF; }

bool csd_string_matcher_enabled() noexcept
{
  char const* env = std::getenv("ESPRESSO_CSD_STRING_MATCHER");
  return env != nullptr && std::string_view(env) == "1";
}

/// Open the eight SmartSSD FPGAs once per process (`GpuRuntime` when `ESPRESSO_CSD_KI3=1`, else host XRT `Runtime`).
void csd_fpga_open_once()
{
  static std::once_flag opened;
  std::call_once(opened, [] {
    nvtx_scoped_range const range{"gsb::init::csd_fpga_open"};
    csd::Runtime::Options options;
    options.xclbin_path     = required_env("ESPRESSO_CSD_XCLBIN");
    auto const compact_mode = csd_compact_mode();
    if (compact_mode != csd::COMPACT_TILES_OFF) {
      options.use_compact_tiles(compact_mode);
      csd_scan::csd_tile_decoder::initialize();
    }
    options.register_host_memory = [](void* data, std::size_t bytes) {
      auto const status = cudaHostRegister(data, bytes, cudaHostRegisterDefault);
      if (status != cudaSuccess) {
        csd_fail(std::string("cudaHostRegister of CSD output memory: ") + cudaGetErrorString(status));
      }
    };
    auto const started = std::chrono::steady_clock::now();
    if (csd_ki3_enabled()) {
      std::ignore = csd::GpuRuntime::open(options);
    } else {
      std::ignore = csd::Runtime::open(options);
    }
    auto const ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    std::fprintf(stderr,
                 "[csd_fpga] opened 8 SmartSSD FPGAs (%s, compact mode %u, string matcher %s, %s control) in %.1f ms\n",
                 options.xclbin_path.c_str(),
                 compact_mode,
                 csd_string_matcher_enabled() ? "on" : "off",
                 csd_ki3_enabled() ? "GPU (Key Idea 3)" : "host XRT",
                 ms);
  });
}

struct csd_file_output {
  rmm::device_buffer main;
  rmm::device_buffer chars;
  std::vector<csd::IndexRecord> index;
  std::unordered_map<std::uint32_t, std::size_t> column_of_chunk;
};

void check_cuda(cudaError_t status, char const* what)
{
  if (status != cudaSuccess) { csd_fail(std::string(what) + ": " + cudaGetErrorString(status)); }
}

struct csd_placed_region {
  std::size_t source;
  std::size_t column;
  csd::IndexRecord const* record;
  std::uint64_t dst_row;
  std::uint64_t dst_chars;
};

/// Unpack v5 compact-tile regions on the GPU into `data` (fixed-width / string chars) and `offsets` (string offsets).
void csd_decode_compact_regions(std::vector<csd_placed_region> const& placed,
                                std::vector<csd_file_output> const& outputs,
                                std::vector<cudf::data_type> const& types,
                                std::vector<std::string> const& names,
                                std::vector<rmm::device_buffer>& data,
                                std::vector<rmm::device_buffer>& offsets,
                                ::cuda::stream_ref stream,
                                rmm::device_async_resource_ref mr)
{
  std::vector<csd_scan::csd_tile_region> regions;
  regions.reserve(placed.size());
  std::size_t tiles = 0;
  auto add_region   = [&](csd_placed_region const& p, std::uint32_t string_column) {
    auto const& r    = *p.record;
    bool const text  = types[p.column].id() == cudf::type_id::STRING;
    auto const* base = static_cast<std::uint8_t const*>(outputs[p.source].main.data()) + r.main_offset;
    // In v5 compact mode, string dictionary regions store 4 B end offsets in `main` and raw dictionary bytes in `chars`;
    // all other compact regions carry `0` bytes in `chars`.
    std::uint64_t const entry_bytes = text ? sizeof(std::uint32_t) : r.width;
    std::uint64_t const dict_bytes  = r.kind == csd::REGION_DICT ? std::uint64_t(r.dict_entries) * entry_bytes : 0;
    bool const allows_dict_chars    = text && (r.kind == csd::REGION_DICT);
    if (r.main_bytes < dict_bytes || (!allows_dict_chars && r.chars_bytes != 0)) {
      csd_fail(names[p.column] + ": malformed compact region");
    }
    csd_scan::csd_tile_region region;
    region.tiles         = base + dict_bytes;
    region.tile_bytes    = r.main_bytes - dict_bytes;
    region.dict          = base;
    region.chars_dict    = (allows_dict_chars && r.chars_bytes != 0)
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
    tiles += (r.elements + csd_scan::CSD_TILE_ROWS - 1) / csd_scan::CSD_TILE_ROWS;
  };

  for (auto const& p : placed) {
    if (types[p.column].id() != cudf::type_id::STRING) { add_region(p, 0); }
  }
  std::size_t const value_tiles = tiles;
  std::vector<std::size_t> string_columns;
  std::vector<std::size_t> column_first_tiles;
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
  if (tiles >= std::uint64_t(std::numeric_limits<std::int32_t>::max())) {
    csd_fail("too many compact tiles in one split");
  }

  csd_scan::csd_tile_decoder decoder(
    regions.data(), regions.size(), value_tiles, tiles - value_tiles, stream, mr);
  decoder.locate_tiles();
  decoder.decode_value_tiles();
  if (!string_columns.empty()) {
    auto const bytes_before = decoder.string_bytes_before(column_first_tiles);
    std::vector<csd_scan::csd_string_column> columns(string_columns.size());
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
  decoder.finish();
}

/// Place Key Idea 1 plain fixed-width and dictionary regions on the GPU.
void csd_copy_plain_regions(std::vector<csd_placed_region> const& placed,
                            std::vector<csd_file_output> const& outputs,
                            std::vector<cudf::data_type> const& types,
                            std::vector<rmm::device_buffer>& data,
                            std::vector<rmm::device_buffer>& offsets,
                            ::cuda::stream_ref stream,
                            rmm::device_async_resource_ref mr)
{
  std::vector<csd_scan::csd_region_copy> copies;
  copies.reserve(placed.size());
  for (auto const& p : placed) {
    auto const& r        = *p.record;
    auto const* main_ptr = static_cast<std::uint8_t const*>(outputs[p.source].main.data()) + r.main_offset;
    bool const text      = types[p.column].id() == cudf::type_id::STRING;
    if (text && r.chars_bytes) {
      check_cuda(cudaMemcpyAsync(static_cast<std::uint8_t*>(data[p.column].data()) + p.dst_chars,
                                 static_cast<std::uint8_t const*>(outputs[p.source].chars.data()) + r.chars_offset,
                                 r.chars_bytes,
                                 cudaMemcpyDeviceToDevice,
                                 stream.get()),
                 "string bytes copy");
    }
    copies.push_back({main_ptr,
                      r.kind,
                      r.width,
                      r.elements,
                      r.dict_entries,
                      text ? offsets[p.column].data() : data[p.column].data(),
                      p.dst_row,
                      static_cast<std::int64_t>(p.dst_chars),
                      text ? 0u : static_cast<std::uint32_t>(cudf::size_of(types[p.column]))});
  }
  if (copies.empty()) { return; }
  rmm::device_buffer copies_device(copies.size() * sizeof(csd_scan::csd_region_copy), stream, mr);
  check_cuda(cudaMemcpyAsync(copies_device.data(), copies.data(), copies_device.size(), cudaMemcpyHostToDevice,
                             stream.get()),
             "region descriptors copy");
  csd_scan::launch_csd_region_copies(
    static_cast<csd_scan::csd_region_copy const*>(copies_device.data()), copies.size(), stream.get());
  stream.sync();
}

/// Shared split request assembly result used by both `stage_csd_fpga_ki3` and `materialize_csd_fpga`.
struct csd_prepared_split_requests {
  std::vector<std::string> kept_target_names;
  std::vector<std::string> unique_cols;
  std::vector<csd::FileScanRequest> file_requests;
  std::vector<std::unordered_map<std::uint32_t, std::size_t>> column_of_chunk_per_source;
  read_accounting accounting;
};

/// Build per-file `RowGroupJob` and `ChunkJob` lists (including external `$ESPRESSO_CSD_BITMAP_DIR` bitmaps) and
/// record chunk/page accounting once for a split.
csd_prepared_split_requests build_csd_split_requests(
  std::span<parquet_source const> sources,
  std::vector<std::string> const& target_column_names,
  late_mat::deferred_scan_output const* deferred)
{
  csd_prepared_split_requests prep;
  bool const has_deferral = deferred != nullptr && !deferred->empty();

  // Match the catalog entry against the scan's full projection BEFORE eliding deferred payload columns so multi-scan
  // disambiguation (e.g., Q22 `customer`) sees the exact catalog column list regardless of `ESPRESSO_CSD_LATE_MAT`.
  std::vector<std::string> full_unique_cols;
  for (auto const& name : target_column_names) {
    if (std::find(full_unique_cols.begin(), full_unique_cols.end(), name) == full_unique_cols.end()) {
      full_unique_cols.push_back(name);
    }
  }
  auto const table         = std::filesystem::path(path_of(sources.front())).parent_path().filename().string();
  auto const& catalog_scan = csd_matching_scan(table, full_unique_cols);

  prep.kept_target_names.reserve(target_column_names.size());
  for (std::size_t i = 0; i < target_column_names.size(); ++i) {
    if (has_deferral && deferred->defers(i)) { continue; }
    prep.kept_target_names.push_back(target_column_names[i]);
  }
  for (auto const& name : prep.kept_target_names) {
    if (std::find(prep.unique_cols.begin(), prep.unique_cols.end(), name) == prep.unique_cols.end()) {
      prep.unique_cols.push_back(name);
    }
  }

  prep.file_requests.resize(sources.size());
  prep.column_of_chunk_per_source.resize(sources.size());
  for (std::size_t s = 0; s < sources.size(); ++s) {
    auto const& src            = sources[s];
    auto const& footer         = *src.metadata;
    prep.file_requests[s].path = path_of(src);
    if (src.row_group_indices.empty()) { continue; }
    auto const optional_columns = parse_optional_leaf_columns(src.original_schema);
    std::uint32_t chunk_id      = 0;
    for (auto const rg : src.row_group_indices) {
      auto const rg_rows = static_cast<std::uint64_t>(footer.row_groups[static_cast<std::size_t>(rg)].num_rows);
      csd::RowGroupJob job{static_cast<std::uint32_t>(rg), rg_rows, {}};
      std::vector<std::string> counted;
      auto count_chunk = [&](ColumnChunk const* chunk, std::string const& name) {
        if (std::find(counted.begin(), counted.end(), name) != counted.end()) { return; }
        counted.push_back(name);
        auto const pages = data_page_count(chunk->meta_data);
        prep.accounting.add_chunk(
          *chunk, 0, static_cast<std::uint64_t>(chunk->meta_data.total_compressed_size), pages, pages);
      };
      for (auto const& pred : catalog_scan.predicates) {
        if (pred.bitmap_mode != 0) {
          auto const bm_root = std::filesystem::path(required_env("ESPRESSO_CSD_BITMAP_DIR"));
          auto const stem    = std::filesystem::path(prep.file_requests[s].path).stem().string();
          auto const bm_path =
            bm_root / catalog_scan.name / (stem + "." + pred.column + ".rg" + std::to_string(rg) + ".bm");
          std::uint64_t const needed_bytes = (rg_rows + 7ULL) / 8ULL;
          std::ifstream bm_in(bm_path, std::ios::binary);
          if (!bm_in) { csd_fail("cannot open external bitmap " + bm_path.string()); }
          csd::ChunkJob bm_job;
          bm_job.chunk_id             = chunk_id++;
          bm_job.row_group            = static_cast<std::uint32_t>(rg);
          bm_job.rows                 = rg_rows;
          bm_job.type                 = csd::PhysicalType::BYTE_ARRAY;
          bm_job.snappy               = false;
          bm_job.max_definition_level = 0;
          bm_job.bytes                = ((needed_bytes + AXI_BEAT_BYTES - 1ULL) / AXI_BEAT_BYTES) * AXI_BEAT_BYTES;
          bm_job.predicate            = true;
          bm_job.bitmap_mode          = pred.bitmap_mode;
          bm_job.external_bitmap.resize(needed_bytes, 0);
          bm_in.read(reinterpret_cast<char*>(bm_job.external_bitmap.data()),
                     static_cast<std::streamsize>(needed_bytes));
          if (!bm_in) { csd_fail("short read from external bitmap " + bm_path.string()); }
          job.chunks.push_back(std::move(bm_job));
          continue;
        }
        ColumnChunk const* chunk = nullptr;
        job.chunks.push_back(csd_chunk_job(footer, rg, pred.column, chunk_id++, true, optional_columns, &chunk));
        job.chunks.back().intervals = pred.intervals;
        count_chunk(chunk, pred.column);
      }
      for (std::size_t u = 0; u < prep.unique_cols.size(); ++u) {
        ColumnChunk const* chunk                       = nullptr;
        prep.column_of_chunk_per_source[s][chunk_id]   = u;
        job.chunks.push_back(
          csd_chunk_job(footer, rg, prep.unique_cols[u], chunk_id++, false, optional_columns, &chunk));
        count_chunk(chunk, prep.unique_cols[u]);
      }
      prep.file_requests[s].row_groups.push_back(std::move(job));
    }
  }
  return prep;
}

/// Build an empty schema-matching `cudf::table` when every slice in a split was statistics-pruned to zero row groups.
std::unique_ptr<cudf::table> make_empty_csd_output_table(
  FileMetaData const& footer,
  std::vector<std::string> const& target_column_names,
  late_mat::deferred_scan_output const* deferred)
{
  bool const has_deferral = deferred != nullptr && !deferred->empty();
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

/// Shared output-table assembly for `unpack_csd_fpga_ki3` and `materialize_csd_fpga`: duplicates repeated projected
/// columns, records scan counters, and splices 64-bit hardware `rowid` + zero `INT8` placeholders when `deferred` is set.
std::unique_ptr<cudf::table> finish_csd_output_table(
  std::span<parquet_source const> sources,
  std::vector<std::string> const& target_column_names,
  std::vector<std::string> const& kept_target_names,
  std::vector<std::string> const& unique_cols,
  late_mat::deferred_scan_output const* deferred,
  std::vector<std::unique_ptr<cudf::column>>&& built_unique,
  std::unique_ptr<cudf::column>&& rowid_col,
  std::uint64_t total_rows,
  read_accounting const& accounting,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  bool const has_deferral = deferred != nullptr && !deferred->empty();
  auto make_scalar_i8_col = [&](std::uint64_t num_rows) {
    cudf::numeric_scalar<std::int8_t> zero(0, true, stream, mr);
    return cudf::make_column_from_scalar(zero, static_cast<cudf::size_type>(num_rows), stream, mr);
  };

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
  // Why no `add_espresso_flow_bytes(gpu_materialized, ...)`: `csd_gpu_runtime.cu` already accounts for the
  // materialized `rowid` column bytes during Pass-1 unpack; adding them again here would double-count.
  {
    std::vector<cudf::column_view> kept_views;
    kept_views.reserve(kept_columns.size());
    for (auto const& c : kept_columns) { kept_views.push_back(c->view()); }
    cudf::table_view const kept_tv(kept_views);
    record_scan_counters(accounting, sources, kept_target_names, kept_tv, stream);
    ::espresso::add_bytes(::espresso::byte_counter::decoded_materialized, total_rows * sizeof(std::uint64_t));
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
}

/// Read Parquet footers via GPU NVMe (`QP_0`), parse Thrift `FileMetaData` on the GPU, populate the intra-query epoch
/// cache, and prune row groups against catalog interval predicates and `null_predicates`.
std::vector<csd_ki3_planned_file> csd_ki3_plan_table_files_impl(
  std::vector<std::string> const& file_paths,
  std::vector<std::string> const& target_column_names,
  std::vector<csd_ki3_null_predicate> const& null_predicates,
  bool preplan_only)
{
  if (file_paths.empty()) { return {}; }
  csd_fpga_open_once();

  csd::GpuStatPruneSpec spec{};
  if (!preplan_only) {
    std::vector<std::string> unique_cols;
    for (auto const& name : target_column_names) {
      if (std::find(unique_cols.begin(), unique_cols.end(), name) == unique_cols.end()) {
        unique_cols.push_back(name);
      }
    }
    auto const table         = std::filesystem::path(file_paths.front()).parent_path().filename().string();
    auto const& catalog_scan = csd_matching_scan(table, unique_cols);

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
  }

  struct Ki3IntraQueryCachedFile {
    csd::GpuHostParsedFooter raw_footer;
    std::shared_ptr<cudf::io::parquet::FileMetaData const> file_metadata;
    std::vector<uint8_t> original_schema;
    std::vector<uint8_t> original_logical_annotations;
    std::size_t footer_byte_len = 0;
  };
  static std::mutex g_ki3_query_cache_mutex;
  static std::uint64_t g_ki3_cached_epoch = 0;
  static std::unordered_map<std::string, std::shared_ptr<Ki3IntraQueryCachedFile const>> g_ki3_file_cache;

  auto build_cached_entry = [](csd::GpuHostParsedFooter&& gf, std::string const& path) {
    auto entry     = std::make_shared<Ki3IntraQueryCachedFile>();
    auto meta      = std::make_shared<cudf::io::parquet::FileMetaData>();
    meta->version  = static_cast<int32_t>(gf.version);
    meta->num_rows = static_cast<int64_t>(gf.num_rows);
    meta->schema.resize(1 + gf.num_leaf_cols);
    entry->original_logical_annotations.reserve(1 + gf.num_leaf_cols);

    auto& root           = meta->schema[0];
    root.type            = cudf::io::parquet::Type::UNDEFINED;
    root.repetition_type = cudf::io::parquet::FieldRepetitionType::REQUIRED;
    root.name            = "schema";
    root.num_children    = static_cast<int32_t>(gf.num_leaf_cols);
    root.children_idx.reserve(gf.num_leaf_cols);
    for (std::uint32_t c = 0; c < gf.num_leaf_cols; ++c) {
      root.children_idx.push_back(static_cast<cudf::size_type>(1 + c));
    }
    entry->original_logical_annotations.push_back(gf.root_has_logical);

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
          default: csd_fail("unsupported Parquet LogicalType in " + path);
        }
      }
      entry->original_logical_annotations.push_back(ls.has_logical_annotation);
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
        col.meta_data.data_page_offset =
          cm.data_page_offset != 0 ? cm.data_page_offset : static_cast<int64_t>(cm.file_offset);
        col.meta_data.dictionary_page_offset = cm.dictionary_page_offset;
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
    }

    entry->file_metadata   = std::move(meta);
    entry->original_schema = gf.raw_schema;
    entry->footer_byte_len = gf.footer_byte_len;
    entry->raw_footer      = std::move(gf);
    return std::shared_ptr<Ki3IntraQueryCachedFile const>(std::move(entry));
  };

  std::uint64_t const cur_epoch = ::espresso::active_query_epoch();
  std::vector<std::shared_ptr<Ki3IntraQueryCachedFile const>> entries(file_paths.size());
  if (cur_epoch != 0u) {
    // Intra-query cache: wiped automatically on every new `::espresso::begin_query`; disabled outside queries.
    std::lock_guard const lk(g_ki3_query_cache_mutex);
    if (g_ki3_cached_epoch != cur_epoch) {
      g_ki3_file_cache.clear();
      g_ki3_cached_epoch = cur_epoch;
    }
    std::vector<std::string> missing_paths;
    std::vector<std::size_t> missing_indices;
    for (std::size_t i = 0; i < file_paths.size(); ++i) {
      auto const it = g_ki3_file_cache.find(file_paths[i]);
      if (it != g_ki3_file_cache.end()) {
        entries[i] = it->second;
      } else {
        missing_paths.push_back(file_paths[i]);
        missing_indices.push_back(i);
      }
    }
    if (!missing_paths.empty()) {
      auto parsed_missing     = csd::GpuRuntime::get().plan_files_on_gpu(missing_paths, spec);
      std::size_t const m_cnt = missing_paths.size();
      std::vector<std::shared_ptr<Ki3IntraQueryCachedFile const>> built_vec(m_cnt);
      if (m_cnt >= KI3_FOOTER_PARALLEL_MIN_FILES) {
        std::size_t const n_workers = std::min<std::size_t>(KI3_FOOTER_MAX_BUILD_WORKERS, m_cnt);
        std::atomic<std::size_t> next_m{0};
        std::vector<std::thread> workers;
        workers.reserve(n_workers);
        for (std::size_t w = 0; w < n_workers; ++w) {
          workers.emplace_back([&]() {
            while (true) {
              std::size_t const m = next_m.fetch_add(1u, std::memory_order_relaxed);
              if (m >= m_cnt) { break; }
              built_vec[m] = build_cached_entry(std::move(parsed_missing[m]), missing_paths[m]);
            }
          });
        }
        for (auto& th : workers) { th.join(); }
      } else {
        for (std::size_t m = 0; m < m_cnt; ++m) {
          built_vec[m] = build_cached_entry(std::move(parsed_missing[m]), missing_paths[m]);
        }
      }
      for (std::size_t m = 0; m < m_cnt; ++m) {
        g_ki3_file_cache[missing_paths[m]] = built_vec[m];
        entries[missing_indices[m]]        = std::move(built_vec[m]);
      }
    }
  } else {
    auto parsed_all = csd::GpuRuntime::get().plan_files_on_gpu(file_paths, spec);
    for (std::size_t i = 0; i < file_paths.size(); ++i) {
      entries[i] = build_cached_entry(std::move(parsed_all[i]), file_paths[i]);
    }
  }

  if (preplan_only) { return {}; }

  std::vector<csd_ki3_planned_file> planned(entries.size());
  std::uint64_t total_rgs_count = 0;
  for (std::size_t f = 0; f < entries.size(); ++f) {
    auto const& ce     = *entries[f];
    std::uint32_t mask = 0;
    if (!csd::prune_host_parsed_footer(spec, ce.raw_footer, mask)) {
      csd_fail("predicate column missing in cached Parquet footer of " + file_paths[f]);
    }
    auto& out_file                        = planned[f];
    out_file.file_metadata                = ce.file_metadata;
    out_file.original_schema              = ce.original_schema;
    out_file.original_logical_annotations = ce.original_logical_annotations;
    out_file.footer_byte_len              = ce.footer_byte_len;
    for (std::uint32_t rg = 0; rg < ce.raw_footer.num_row_groups; ++rg) {
      if ((mask & (1u << rg)) != 0u) { out_file.retained_row_groups.push_back(static_cast<cudf::size_type>(rg)); }
    }
    total_rgs_count += ce.raw_footer.num_row_groups;
  }
  ::espresso::add_count(::espresso::event_counter::row_groups_total, total_rgs_count);
  return planned;
}

}  // namespace

void csd_fpga_open() { csd_fpga_open_once(); }

bool csd_fpga_enabled() noexcept
{
  char const* env = std::getenv("ESPRESSO_CSD_FPGA");
  if (env == nullptr || std::string_view(env) != "1") { return false; }
  // Deprecated catalog bypass: disabled by default so unmodified Sirius routes through drop-in `libcudf.so`
  // AST filter pushdown (`ESPRESSO_CSD_ENABLE=1`). Only reachable with explicit `ESPRESSO_CSD_LEGACY_CATALOG_BYPASS=1`.
  char const* legacy = std::getenv("ESPRESSO_CSD_LEGACY_CATALOG_BYPASS");
  if (legacy != nullptr && std::string_view(legacy) == "1") { return true; }
  static std::once_flag warned;
  std::call_once(warned, [] {
    std::fprintf(stderr,
                 "[sirius-eval] WARNING: ESPRESSO_CSD_FPGA=1 catalog bypass is deprecated and disabled by default "
                 "(set ESPRESSO_CSD_ENABLE=1 with drop-in libcudf.so for AST pushdown, or set "
                 "ESPRESSO_CSD_LEGACY_CATALOG_BYPASS=1 only for legacy ablation reproduction).\n");
  });
  return false;
}

bool csd_ki3_enabled() noexcept
{
  if (!csd_fpga_enabled()) { return false; }
  char const* env = std::getenv("ESPRESSO_CSD_KI3");
  return env != nullptr && std::string_view(env) == "1";
}

bool csd_ki3_gpu_footer_enabled() noexcept
{
  if (!csd_ki3_enabled()) { return false; }
  char const* env = std::getenv("ESPRESSO_CSD_KI3_HOST_FOOTER");
  return env == nullptr || std::string_view(env) != "1";
}

bool csd_late_mat_enabled() noexcept
{
  char const* lm = std::getenv("ESPRESSO_CSD_LATE_MAT");
  if (lm == nullptr || std::string_view(lm) != "1") { return false; }
  if (csd_fpga_enabled()) { return true; }
  char const* enable = std::getenv("ESPRESSO_CSD_ENABLE");
  return enable != nullptr && std::string_view(enable) == "1";
}

std::unique_ptr<cudf::table> materialize_csd_ast_pass1_with_rowids(
  std::span<parquet_source const> sources,
  std::vector<std::string> const& target_column_names,
  late_mat::deferred_scan_output const* deferred,
  cudf::ast::expression const* filter_root,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  if (sources.empty()) { return nullptr; }
  bool const has_deferral = deferred != nullptr && !deferred->empty();
  bool const all_empty    = std::all_of(
    sources.begin(), sources.end(), [](parquet_source const& s) { return s.row_group_indices.empty(); });
  if (all_empty) {
    return make_empty_csd_output_table(*sources.front().metadata, target_column_names, deferred);
  }

  std::vector<std::string> kept_target_names;
  kept_target_names.reserve(target_column_names.size());
  for (std::size_t i = 0; i < target_column_names.size(); ++i) {
    if (has_deferral && deferred->defers(i)) { continue; }
    kept_target_names.push_back(target_column_names[i]);
  }

  std::vector<std::string> file_paths;
  std::vector<std::vector<cudf::size_type>> rg_per_src;
  std::vector<std::uint32_t> file_ordinals;
  file_paths.reserve(sources.size());
  rg_per_src.reserve(sources.size());
  file_ordinals.reserve(sources.size());
  for (auto const& src : sources) {
    if (src.row_group_indices.empty()) { continue; }
    file_paths.push_back(path_of(src));
    rg_per_src.push_back(src.row_group_indices);
    file_ordinals.push_back(src.file_table_index);
  }

  // Pass 1 routes through `espresso::cudf_io::read_parquet_with_csd_rowids` (resolved into `LD_PRELOAD`ed
  // `libcudf.so`'s single `GpuRuntime` singleton) so filter predicates compile directly from cuDF AST with zero catalog.
  auto opts = cudf::io::parquet_reader_options::builder(cudf::io::source_info{file_paths})
                .row_groups(std::move(rg_per_src))
                .columns(kept_target_names)
                .build();
  if (filter_root != nullptr) { opts.set_filter(*filter_root); }

  ::espresso::cudf_io::csd_scan_options scan_opts{};
  scan_opts.emit_rowids          = has_deferral;
  scan_opts.magic_tag_rowid      = false;
  scan_opts.prepend_rowid_column = false;
  scan_opts.strict_csd           = true;
  scan_opts.file_table_ordinals  = std::move(file_ordinals);
  // Reuse Sirius's already-parsed `FileMetaData`s so Pass-1 avoids NVMe footer re-reads and GPU Thrift re-parsing.
  {
    std::vector<::espresso::csd::GpuHostParsedFooter> pre_footers;
    pre_footers.reserve(file_paths.size());
    bool all_converted = true;
    for (auto const& src : sources) {
      if (src.row_group_indices.empty()) { continue; }
      if (!src.metadata) {
        all_converted = false;
        break;
      }
      auto converted = ::espresso::cudf_io::try_convert_file_metadata(*src.metadata);
      if (!converted.has_value()) {
        all_converted = false;
        break;
      }
      pre_footers.push_back(std::move(*converted));
    }
    if (all_converted && pre_footers.size() == file_paths.size()) {
      scan_opts.pre_parsed_footers = std::move(pre_footers);
    }
  }

  auto result = ::espresso::cudf_io::read_parquet_with_csd_rowids(
    opts, scan_opts, rmm::cuda_stream_view{stream.get()}, mr);
  auto returned_cols = result.tbl->release();

  if (!has_deferral) { return std::make_unique<cudf::table>(std::move(returned_cols)); }
  if (returned_cols.size() != kept_target_names.size() + 1u) {
    csd_fail("materialize_csd_ast_pass1_with_rowids: unexpected returned column count");
  }

  auto rowid_col = std::move(returned_cols.back());
  returned_cols.pop_back();
  auto const total_rows = static_cast<cudf::size_type>(rowid_col->size());

  auto make_scalar_i8_col = [&](cudf::size_type num_rows) {
    cudf::numeric_scalar<std::int8_t> zero(0, true, stream, mr);
    return cudf::make_column_from_scalar(zero, num_rows, stream, mr);
  };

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
      full_columns.push_back(std::move(returned_cols.at(kept_cursor++)));
    }
  }
  return std::make_unique<cudf::table>(std::move(full_columns));
}

std::vector<csd_ki3_planned_file> csd_ki3_plan_table_files(
  std::vector<std::string> const& file_paths,
  std::vector<std::string> const& target_column_names,
  std::vector<csd_ki3_null_predicate> const& null_predicates)
{
  return csd_ki3_plan_table_files_impl(file_paths, target_column_names, null_predicates, false);
}

void csd_ki3_preplan_query_files(std::vector<std::string> const& file_paths)
{
  if (!csd_ki3_gpu_footer_enabled() || file_paths.empty()) { return; }
  std::vector<std::string> unique_paths;
  unique_paths.reserve(file_paths.size());
  std::unordered_set<std::string> seen;
  seen.reserve(file_paths.size());
  for (auto const& p : file_paths) {
    if (seen.insert(p).second) { unique_paths.push_back(p); }
  }
  (void)csd_ki3_plan_table_files_impl(unique_paths, {}, {}, true);
}

bool csd_is_gpu_string_filter_scan(std::string const& table_name) noexcept
{
  if (csd_string_matcher_enabled()) { return false; }
  char const* raw = std::getenv("ESPRESSO_QUERY");
  if (raw == nullptr) { return false; }
  std::string query(raw);
  if (query.size() == 2 && query[0] == 'q') { query = "q0" + query.substr(1); }
  return (query == "q09" && table_name == "part") || (query == "q13" && table_name == "orders") ||
         (query == "q16" && table_name == "supplier") || (query == "q20" && table_name == "part");
}

struct csd_fpga_ki3_staged::AccountingHolder {
  read_accounting value;
};

csd_fpga_ki3_staged stage_csd_fpga_ki3(
  std::vector<parquet_source> sources,
  std::vector<std::string> target_column_names,
  late_mat::deferred_scan_output const* deferred,
  csd::GpuStageAEvacOptions const& evac_opts)
{
  csd_fpga_ki3_staged out;
  out.sources             = std::move(sources);
  out.target_column_names = std::move(target_column_names);
  out.deferred            = deferred;
  if (out.sources.empty()) {
    out.all_empty = true;
    return out;
  }
  require_same_parquet_schema(out.sources);
  csd_fpga_open_once();

  bool const has_deferral = deferred != nullptr && !deferred->empty();
  out.all_empty           = std::all_of(
    out.sources.begin(), out.sources.end(), [](parquet_source const& s) { return s.row_group_indices.empty(); });
  if (out.all_empty) { return out; }

  auto prep             = build_csd_split_requests(out.sources, out.target_column_names, deferred);
  out.kept_target_names = std::move(prep.kept_target_names);
  out.unique_cols       = std::move(prep.unique_cols);
  out.accounting        = std::make_shared<csd_fpga_ki3_staged::AccountingHolder>(
    csd_fpga_ki3_staged::AccountingHolder{std::move(prep.accounting)});

  std::vector<csd::GpuSplitFileSlice> split_files;
  split_files.reserve(prep.file_requests.size());
  for (std::size_t s = 0; s < prep.file_requests.size(); ++s) {
    if (prep.file_requests[s].row_groups.empty()) { continue; }
    split_files.push_back(
      {std::move(prep.file_requests[s].path), std::move(prep.file_requests[s].row_groups), out.sources[s].file_table_index});
  }

  auto const& footer = *out.sources.front().metadata;
  std::vector<cudf::data_type> types;
  types.reserve(out.unique_cols.size());
  for (auto const& name : out.unique_cols) { types.push_back(csd_cudf_type(footer, name)); }

  csd::GpuSplitScanOptions scan_opts{};
  scan_opts.emit_rowids = has_deferral;
  out.runtime_staged =
    csd::GpuRuntime::get().scan_split_stage_a(split_files, types, out.unique_cols, scan_opts, evac_opts);
  return out;
}

std::unique_ptr<cudf::table> unpack_csd_fpga_ki3(
  csd_fpga_ki3_staged&& staged,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  if (staged.sources.empty()) { return nullptr; }
  if (staged.all_empty) {
    return make_empty_csd_output_table(*staged.sources.front().metadata, staged.target_column_names, staged.deferred);
  }

  auto scanned     = csd::GpuRuntime::get().unpack_split_stage_b(std::move(staged.runtime_staged), stream, mr);
  auto& accounting = staged.accounting->value;
  for (std::size_t u = 0; u < staged.unique_cols.size(); ++u) {
    accounting.columns[staged.unique_cols[u]].rows_decoded += static_cast<std::int64_t>(scanned.total_rows);
  }
  return finish_csd_output_table(staged.sources,
                                 staged.target_column_names,
                                 staged.kept_target_names,
                                 staged.unique_cols,
                                 staged.deferred,
                                 std::move(scanned.unique_columns),
                                 std::move(scanned.rowid_column),
                                 scanned.total_rows,
                                 accounting,
                                 stream,
                                 mr);
}

std::unique_ptr<cudf::table> materialize_csd_fpga(std::span<parquet_source const> sources,
                                                  std::vector<std::string> const& target_column_names,
                                                  ::cuda::stream_ref stream,
                                                  rmm::device_async_resource_ref mr,
                                                  late_mat::deferred_scan_output const* deferred)
{
  if (sources.empty()) { return nullptr; }
  require_same_parquet_schema(sources);
  csd_fpga_open_once();

  bool const has_deferral = deferred != nullptr && !deferred->empty();
  bool const all_empty    = std::all_of(
    sources.begin(), sources.end(), [](parquet_source const& s) { return s.row_group_indices.empty(); });
  if (all_empty) {
    return make_empty_csd_output_table(*sources.front().metadata, target_column_names, deferred);
  }

  // 1. Build per-file engine requests and chunk accounting once.
  auto prep = build_csd_split_requests(sources, target_column_names, deferred);

  // Key Idea 3 (`ESPRESSO_CSD_KI3=1`): execute the whole split across all 8 SmartSSDs in one pipelined GPU launch.
  if (csd_ki3_enabled()) {
    auto const& footer = *sources.front().metadata;
    std::vector<cudf::data_type> types;
    types.reserve(prep.unique_cols.size());
    for (auto const& name : prep.unique_cols) { types.push_back(csd_cudf_type(footer, name)); }

    std::vector<csd::GpuSplitFileSlice> split_files;
    split_files.reserve(prep.file_requests.size());
    for (std::size_t s = 0; s < prep.file_requests.size(); ++s) {
      if (prep.file_requests[s].row_groups.empty()) { continue; }
      split_files.push_back(
        {std::move(prep.file_requests[s].path), std::move(prep.file_requests[s].row_groups), sources[s].file_table_index});
    }

    csd::GpuSplitScanOptions scan_opts{};
    scan_opts.emit_rowids = has_deferral;
    auto scanned          = csd::GpuRuntime::get().scan_split(split_files, types, prep.unique_cols, stream, mr, scan_opts);
    for (std::size_t u = 0; u < prep.unique_cols.size(); ++u) {
      prep.accounting.columns[prep.unique_cols[u]].rows_decoded += static_cast<std::int64_t>(scanned.total_rows);
    }
    return finish_csd_output_table(sources,
                                   target_column_names,
                                   prep.kept_target_names,
                                   prep.unique_cols,
                                   deferred,
                                   std::move(scanned.unique_columns),
                                   std::move(scanned.rowid_column),
                                   scanned.total_rows,
                                   prep.accounting,
                                   stream,
                                   mr);
  }

  // 2. Host-XRT path (`+KI1` / `+KI2` breakdown baselines): run file scans on the cards and stage into GPU memory.
  std::vector<csd_file_output> outputs(sources.size());
  for (std::size_t s = 0; s < sources.size(); ++s) {
    outputs[s].column_of_chunk = std::move(prep.column_of_chunk_per_source[s]);
  }
  ::espresso::espresso_scan_cpu_scope const main_cpu_scope{};
  std::atomic<std::size_t> next{0};
  std::exception_ptr first_error;
  std::mutex error_mutex;
  auto worker = [&] {
    ::espresso::espresso_scan_cpu_scope const worker_cpu_scope{};
    cudaEvent_t copied{};
    check_cuda(cudaEventCreateWithFlags(&copied, cudaEventDisableTiming), "cudaEventCreate");
    for (std::size_t s = next++; s < sources.size(); s = next++) {
      try {
        if (prep.file_requests[s].row_groups.empty()) { continue; }
        auto const result = csd::Runtime::get().scan(prep.file_requests[s]);
        nvtx_scoped_range const range{"espresso::csd_host_to_gpu"};
        auto const main_bytes  = result->stats().main_data_beats * AXI_BEAT_BYTES;
        auto const chars_bytes = result->stats().chars_data_beats * AXI_BEAT_BYTES;
        auto const idx_bytes   = static_cast<std::uint64_t>(result->stats().index_records) * AXI_BEAT_BYTES;
        {
          ::espresso::espresso_stage_scope const h2d_scope{::espresso::espresso_stage::pcie_transfer};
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
        ::espresso::add_espresso_flow_bytes(::espresso::espresso_flow::pcie_to_gpu, main_bytes + chars_bytes + idx_bytes);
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
  types.reserve(prep.unique_cols.size());
  for (auto const& name : prep.unique_cols) { types.push_back(csd_cudf_type(footer, name)); }
  std::vector<std::uint64_t> rows(prep.unique_cols.size(), 0), chars(prep.unique_cols.size(), 0);
  std::uint64_t total_bv_rows = 0;
  std::vector<csd::GpuHostBitvectorSlice> bv_slices;
  bool const compact = csd_compact_enabled();
  std::vector<csd_placed_region> placed_compact, placed_plain;
  std::vector<std::vector<csd_scan::csd_raw_string_region>> raw_str_regions(prep.unique_cols.size());
  for (std::size_t s = 0; s < sources.size(); ++s) {
    std::size_t seen        = 0;
    std::size_t bv_rg_ord   = 0;
    std::uint32_t const cid = has_deferral ? csd::card_index_of_mount_path(path_of(sources[s])) : 0u;
    for (auto const& r : outputs[s].index) {
      if (r.kind == csd::REGION_BITVECTOR) {
        if (has_deferral && bv_rg_ord < sources[s].row_group_indices.size()) {
          auto const rg_idx  = static_cast<std::uint32_t>(sources[s].row_group_indices[bv_rg_ord]);
          auto const* bv_ptr = static_cast<std::uint8_t const*>(outputs[s].main.data()) + r.main_offset;
          std::uint64_t const id_up =
            csd::pack_rowid_upper(/*magic_tag_rowid=*/false, cid, sources[s].file_table_index, rg_idx);
          bv_slices.push_back({bv_ptr, r.elements, r.selected, total_bv_rows, id_up});
        }
        total_bv_rows += r.selected;
        ++bv_rg_ord;
        continue;
      }
      auto const found = outputs[s].column_of_chunk.find(r.chunk_id);
      if (found == outputs[s].column_of_chunk.end()) { csd_fail("index names a chunk the request did not project"); }
      auto const u    = found->second;
      bool const text = types[u].id() == cudf::type_id::STRING;
      if (r.kind == csd::REGION_DICT && (r.flags & csd::FLAG_PLAIN_VALUES)) {
        csd_fail(prep.unique_cols[u] + ": dictionary chunk with plain pages in " + path_of(sources[s]));
      }
      bool const kind_matches_type =
        text ? (r.kind == csd::REGION_STRING || (r.kind == csd::REGION_DICT && r.width == 0))
             : (r.kind == csd::REGION_FIXED || r.kind == csd::REGION_DICT);
      if (!kind_matches_type) {
        csd_fail(prep.unique_cols[u] + ": region kind " + std::to_string(r.kind) + " does not fit its cuDF type");
      }
      if (!text) {
        auto const expected_fpga_width = cudf::size_of(types[u]) == 8 ? 8u : 4u;
        if (r.width != expected_fpga_width) {
          csd_fail(prep.unique_cols[u] + ": " + std::to_string(r.width) + "-byte values for a " +
                   std::to_string(cudf::size_of(types[u])) + "-byte cuDF type");
        }
      }
      if (((r.flags & csd::FLAG_COMPACT_TILES) != 0) != compact) {
        csd_fail(prep.unique_cols[u] + ": the region's compact-tile flag does not match ESPRESSO_CSD_COMPACT");
      }
      if (compact) {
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
    if (seen != outputs[s].column_of_chunk.size()) {
      csd_fail("index lacks a projected chunk of " + path_of(sources[s]));
    }
  }

  for (std::size_t u = 0; u < prep.unique_cols.size(); ++u) {
    prep.accounting.columns[prep.unique_cols[u]].rows_decoded += static_cast<std::int64_t>(rows[u]);
  }

  // 4. Output buffers and GPU region unpacking.
  std::vector<rmm::device_buffer> data(prep.unique_cols.size()), offsets(prep.unique_cols.size());
  for (std::size_t u = 0; u < prep.unique_cols.size(); ++u) {
    if (rows[u] >= std::uint64_t(std::numeric_limits<cudf::size_type>::max())) {
      csd_fail(prep.unique_cols[u] + " exceeds 32-bit cuDF row count");
    }
    if (types[u].id() == cudf::type_id::STRING) {
      offsets[u] = rmm::device_buffer((rows[u] + 1) * sizeof(std::int32_t), stream, mr);
      check_cuda(cudaMemsetAsync(offsets[u].data(), 0, sizeof(std::int32_t), stream.get()), "offsets[0]");
    } else {
      data[u] = rmm::device_buffer(rows[u] * cudf::size_of(types[u]), stream, mr);
    }
  }
  {
    ::espresso::espresso_stage_scope const unpack_scope{::espresso::espresso_stage::gpu_unpack};
    if (!placed_compact.empty()) {
      csd_decode_compact_regions(placed_compact, outputs, types, prep.unique_cols, data, offsets, stream, mr);
    }
    if (!placed_plain.empty()) {
      csd_copy_plain_regions(placed_plain, outputs, types, data, offsets, stream, mr);
    }
    for (std::size_t u = 0; u < prep.unique_cols.size(); ++u) {
      if (raw_str_regions[u].empty()) { continue; }
      rmm::device_uvector<csd_scan::csd_raw_string_region> d_regs(raw_str_regions[u].size(), stream, mr);
      check_cuda(cudaMemcpyAsync(d_regs.data(),
                                 raw_str_regions[u].data(),
                                 raw_str_regions[u].size() * sizeof(csd_scan::csd_raw_string_region),
                                 cudaMemcpyHostToDevice,
                                 stream.get()),
                 "raw string region descriptors copy");
      data[u] = csd_scan::unpack_csd_raw_string_column(
        d_regs.data(), raw_str_regions[u].size(), rows[u], static_cast<std::int32_t*>(offsets[u].data()),
        stream, mr, mr);
    }
  }

  std::unique_ptr<cudf::column> rowid_col;
  if (has_deferral) {
    rowid_col = csd::extract_rowids_from_bitvectors(bv_slices, total_bv_rows, stream, mr);
  }

  // 5. Materialize unique `cudf::column`s and splice any carrier / deferred outputs.
  std::vector<std::unique_ptr<cudf::column>> built(prep.unique_cols.size());
  for (std::size_t u = 0; u < prep.unique_cols.size(); ++u) {
    auto const n = static_cast<cudf::size_type>(rows[u]);
    if (n == 0) {
      built[u] = cudf::make_empty_column(types[u]);
      continue;
    }
    if (types[u].id() == cudf::type_id::STRING) {
      auto offsets_column = std::make_unique<cudf::column>(
        cudf::data_type{cudf::type_id::INT32}, n + 1, std::move(offsets[u]), rmm::device_buffer{}, 0);
      built[u] = cudf::make_strings_column(n, std::move(offsets_column), std::move(data[u]), 0, rmm::device_buffer{});
    } else {
      built[u] = std::make_unique<cudf::column>(types[u], n, std::move(data[u]), rmm::device_buffer{}, 0);
    }
  }
  std::uint64_t const final_rows = !prep.unique_cols.empty() ? rows[0] : total_bv_rows;
  return finish_csd_output_table(sources,
                                 target_column_names,
                                 prep.kept_target_names,
                                 prep.unique_cols,
                                 deferred,
                                 std::move(built),
                                 std::move(rowid_col),
                                 final_rows,
                                 prep.accounting,
                                 stream,
                                 mr);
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

  // Zero-catalog drop-in LM mode (`ESPRESSO_CSD_ENABLE=1` + `ESPRESSO_CSD_LATE_MAT=1` without legacy bypass):
  // route Pass 2 directly into `espresso::cudf_io::read_parquet_by_rowids` inside `LD_PRELOAD`ed `libcudf.so` so
  // Pass 1 and Pass 2 share the single `GpuRuntime` singleton and unified `espresso_stats`.
  if (!csd_fpga_enabled()) {
    if (origin.file_paths.empty()) {
      csd_fail("materialize_csd_late_mat_bundle: empty file_paths in csd_table_origin");
    }
    std::vector<std::string> requested_names;
    requested_names.reserve(col_positions.size());
    for (auto const pos : col_positions) {
      if (pos >= origin.column_names.size()) { csd_fail("deferred column_pos out of range in csd_table_origin"); }
      requested_names.push_back(origin.column_names[pos]);
    }
    auto pass2_opts = cudf::io::parquet_reader_options::builder(cudf::io::source_info{origin.file_paths})
                        .columns(std::move(requested_names))
                        .build();
    ::espresso::cudf_io::csd_late_materialization_options late_opts{};
    late_opts.rowids_are_sorted_unique = false;
    late_opts.emit_rowids              = false;
    auto result = ::espresso::cudf_io::read_parquet_by_rowids(
      pass2_opts, rowids, late_opts, rmm::cuda_stream_view{stream.get()}, mr);
    return result.tbl->release();
  }

  if (!csd_ki3_enabled()) {
    csd_fail("materialize_csd_late_mat_bundle requires ESPRESSO_CSD_KI3=1");
  }
  if (origin.file_paths.empty() || origin.file_paths.size() != origin.file_metadatas.size() ||
      origin.file_paths.size() != origin.original_schemas.size()) {
    csd_fail("materialize_csd_late_mat_bundle: malformed csd_table_origin metadata");
  }

  csd_fpga_open_once();
  ::espresso::add_espresso_count(::espresso::espresso_count::late_mat_pass2_calls, 1);

  // 1. Sort & deduplicate the surviving 64-bit `(card_idx, file_idx, rg_idx, row_in_rg)` rowids on the GPU.
  auto const sorted =
    sirius::codegen::sort_unique_global_ids(rowids.data<std::uint64_t>(), original_count, stream, mr);

  // 2. Enumerate the table's row groups in canonical `(card_idx, file_idx, rg_idx)` ascending order so the GPU binary
  //    search and the Pass-2 `GpuRuntime::scan_split` output share identical row ordering.
  std::vector<csd::GpuLateMatTableRg> table_rgs;
  for (std::size_t f = 0; f < origin.file_paths.size(); ++f) {
    std::uint32_t const cid = csd::GpuRuntime::get().card_of_path(origin.file_paths[f]);
    auto const& footer      = *origin.file_metadatas[f];
    for (std::size_t rg = 0; rg < footer.row_groups.size(); ++rg) {
      std::uint64_t const upper =
        (std::uint64_t(cid) << RG_UPPER_KEY_CARD_SHIFT) | (std::uint64_t(f) << RG_UPPER_KEY_FILE_SHIFT) | std::uint64_t(rg);
      table_rgs.push_back(
        {upper, cid, std::uint32_t(f), std::uint32_t(rg), std::uint32_t(footer.row_groups[rg].num_rows)});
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
  ::espresso::add_espresso_count(::espresso::espresso_count::late_mat_pass2_rgs, bm_plan.touched_rgs.size());
  ::espresso::add_espresso_count(::espresso::espresso_count::late_mat_pass2_rows, bm_plan.unique_count);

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

  read_accounting accounting;
  std::vector<csd::GpuSplitFileSlice> split_files;
  std::unordered_map<std::uint32_t, std::unordered_set<std::string>> opt_cache;
  for (std::size_t idx = 0; idx < bm_plan.touched_rgs.size();) {
    std::uint32_t const f   = bm_plan.touched_rgs[idx].file_table_idx;
    std::uint32_t const cid = bm_plan.touched_rgs[idx].card_idx;
    auto const& footer      = *origin.file_metadatas[f];
    auto opt_it             = opt_cache.find(f);
    if (opt_it == opt_cache.end()) {
      opt_it = opt_cache.emplace(f, parse_optional_leaf_columns(origin.original_schemas[f])).first;
    }

    csd::GpuSplitFileSlice fslice;
    fslice.path           = origin.file_paths[f];
    fslice.file_table_idx = f;
    while (idx < bm_plan.touched_rgs.size() && bm_plan.touched_rgs[idx].card_idx == cid &&
           bm_plan.touched_rgs[idx].file_table_idx == f) {
      auto const& trg = bm_plan.touched_rgs[idx++];
      csd::RowGroupJob rg_job{trg.rg_idx, trg.rg_num_rows, {}, trg.survivor_count};

      std::uint64_t const needed  = (std::uint64_t(trg.rg_num_rows) + 7ULL) / 8ULL;
      std::uint64_t const aligned = ((needed + AXI_BEAT_BYTES - 1ULL) / AXI_BEAT_BYTES) * AXI_BEAT_BYTES;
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
          footer, static_cast<cudf::size_type>(trg.rg_idx), unique_cols[u], chunk_id++, false, opt_it->second, &chunk));
        auto const pages = data_page_count(chunk->meta_data);
        accounting.add_chunk(*chunk,
                             static_cast<std::int64_t>(trg.survivor_count),
                             static_cast<std::uint64_t>(chunk->meta_data.total_compressed_size),
                             pages,
                             pages);
      }
      fslice.row_groups.push_back(std::move(rg_job));
    }
    split_files.push_back(std::move(fslice));
  }

  // 5. Execute SmartSSD Pass 2 via `GpuRuntime::scan_split` into compact tiles & unpack unique surviving rows on GPU.
  csd::GpuSplitScanOptions scan_opts{};
  scan_opts.is_late_mat_pass2   = true;
  scan_opts.d_ext_bitmaps       = static_cast<std::uint8_t const*>(bm_plan.bitmaps.data());
  scan_opts.d_ext_bitmaps_bytes = bm_plan.bitmaps.size();
  auto scanned =
    csd::GpuRuntime::get().scan_split(split_files, unique_types, unique_cols, stream, mr, scan_opts);
  if (scanned.total_rows != bm_plan.unique_count) {
    csd_fail("late_mat Pass 2 returned " + std::to_string(scanned.total_rows) + " rows, expected " +
             std::to_string(bm_plan.unique_count));
  }
  auto unique_decoded = std::move(scanned.unique_columns);

  // Record Pass-2 scan counters (`chunk_bytes_full`, `nvme_read_requested`, `decoded_materialized`).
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
      ::espresso::add_bytes(::espresso::byte_counter::chunk_bytes_full, acc.scan.chunk_bytes_full);
      ::espresso::add_bytes(::espresso::byte_counter::nvme_read_requested, acc.scan.nvme_read_requested);
      ::espresso::add_count(::espresso::event_counter::pages_total, acc.scan.pages_total);
      ::espresso::add_count(::espresso::event_counter::pages_read, acc.scan.pages_read);
      ::espresso::add_column_scan(origin.table_name + "." + unique_cols[u], acc.scan);
    }
    ::espresso::add_bytes(::espresso::byte_counter::decoded_materialized, static_cast<std::uint64_t>(dec_bytes));
    ::espresso::add_count(::espresso::event_counter::row_groups_read, bm_plan.touched_rgs.size());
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
    ::espresso::espresso_stage_scope const gather_scope{::espresso::espresso_stage::gpu_unpack};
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
