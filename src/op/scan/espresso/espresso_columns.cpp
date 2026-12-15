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

#include "op/scan/espresso/espresso_columns.hpp"

#include "cuda/device_copy_batch.hpp"
#include "cudf/column_data_buffer.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/traits.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>

namespace sirius::op::scan::espresso_scan {

namespace {

/// Smallest pinned buffer the pool hands out; smaller requests share its size class.
constexpr std::size_t k_min_staging_bytes = std::size_t{1} << 20;
/// Start of every staged buffer inside the split's staging, so each copy source is aligned.
constexpr std::size_t k_staging_alignment = 256;

std::size_t align_up(std::size_t bytes, std::size_t alignment)
{
  return (bytes + alignment - 1) / alignment * alignment;
}

// ── Pinned staging pool ─────────────────────────────────────────────────────────────────────────

}  // namespace

pinned_staging_pool::lease::lease(lease&& other) noexcept
  : _pool(other._pool), _data(other._data), _capacity(other._capacity)
{
  other._data = nullptr;
}

pinned_staging_pool::lease::~lease()
{
  if (_data != nullptr) { _pool->release(_data, _capacity); }
}

pinned_staging_pool::~pinned_staging_pool()
{
  for (auto const& [capacity, data] : _idle) {
    cudaFreeHost(data);
  }
}

pinned_staging_pool::lease pinned_staging_pool::acquire(std::size_t bytes)
{
  auto const capacity = std::bit_ceil(std::max(bytes, k_min_staging_bytes));
  {
    std::lock_guard lock(_mutex);
    auto const found = _idle.find(capacity);
    if (found != _idle.end()) {
      auto* data = found->second;
      _idle.erase(found);
      _idle_bytes -= capacity;
      return lease(*this, data, capacity);
    }
  }
  void* data = nullptr;
  CUDF_CUDA_TRY(cudaHostAlloc(&data, capacity, cudaHostAllocPortable));
  return lease(*this, static_cast<std::byte*>(data), capacity);
}

std::size_t pinned_staging_pool::idle_bytes() const
{
  std::lock_guard lock(_mutex);
  return _idle_bytes;
}

pinned_staging_pool& pinned_staging_pool::shared()
{
  // Never destroyed on purpose: freeing pinned memory after the CUDA runtime shut down fails.
  static auto* pool = new pinned_staging_pool();
  return *pool;
}

void pinned_staging_pool::release(std::byte* data, std::size_t capacity) noexcept
{
  {
    std::lock_guard lock(_mutex);
    if (_idle_bytes + capacity <= k_idle_cap_bytes) {
      _idle.emplace(capacity, data);
      _idle_bytes += capacity;
      return;
    }
  }
  cudaFreeHost(data);
}

namespace {

// ── Conversion rules ────────────────────────────────────────────────────────────────────────────

/// How the values of one Espresso column become the bytes of its cuDF column.
enum class value_copy {
  same_width,      // INT32/INT64 storage read as a cuDF type of the same width (also DATE, DECIMAL, TIMESTAMP)
  int32_to_int16,  // SMALLINT / USMALLINT stored as Parquet INT32
  int32_to_int8,   // TINYINT / UTINYINT stored as Parquet INT32
  int64_to_int32,  // DECIMAL(p <= 9) stored as Parquet INT64, which Sirius carries as DECIMAL32
  bool_to_bool8,   // BOOLEAN: the runtime keeps one int32 0/1 per row, cuDF one byte
  strings,         // flat BYTE_ARRAY: uint32 offsets [n + 1] and characters
};

std::string describe(slice_rt::HwPhysicalType hw_type)
{
  switch (hw_type) {
    case slice_rt::HwPhysicalType::INT32: return "INT32";
    case slice_rt::HwPhysicalType::INT64: return "INT64";
    case slice_rt::HwPhysicalType::BYTE_ARRAY: return "BYTE_ARRAY";
    case slice_rt::HwPhysicalType::BOOLEAN: return "BOOLEAN";
  }
  return "unknown";
}

/// The copy rule from Espresso storage @p hw_type to cuDF type @p type, if there is one.
std::optional<value_copy> find_copy_rule(slice_rt::HwPhysicalType hw_type, cudf::data_type type)
{
  auto const width = cudf::is_fixed_width(type) ? cudf::size_of(type) : 0;
  using hw         = slice_rt::HwPhysicalType;
  if (hw_type == hw::BYTE_ARRAY && type.id() == cudf::type_id::STRING) return value_copy::strings;
  if (hw_type == hw::BOOLEAN && type.id() == cudf::type_id::BOOL8) return value_copy::bool_to_bool8;
  if (hw_type == hw::INT32 && type.id() != cudf::type_id::BOOL8) {
    if (width == 4) return value_copy::same_width;
    if (width == 2) return value_copy::int32_to_int16;
    if (width == 1) return value_copy::int32_to_int8;
  }
  if (hw_type == hw::INT64 && width == 8) return value_copy::same_width;
  if (hw_type == hw::INT64 && type.id() == cudf::type_id::DECIMAL32) return value_copy::int64_to_int32;
  return std::nullopt;
}

/// The copy rule from Espresso storage @p hw_type to cuDF type @p type; throws for a pair the
/// scan setup never admits.
value_copy copy_rule(slice_rt::HwPhysicalType hw_type, cudf::data_type type)
{
  auto const rule = find_copy_rule(hw_type, type);
  if (!rule)
    throw std::invalid_argument("Espresso: a " + describe(hw_type) +
                                " column cannot become cuDF type id " +
                                std::to_string(static_cast<int>(type.id())));
  return *rule;
}

/// Bytes the runtime stores per row for a fixed-width column.
std::size_t source_width(slice_rt::HwPhysicalType hw_type)
{
  return hw_type == slice_rt::HwPhysicalType::INT64 ? 8 : 4;
}

/// Narrow @p rows values from @p source (Source each) to @p destination (Target each).
template <typename Source, typename Target>
void narrow_values(std::byte* destination, uint8_t const* source, std::size_t rows)
{
  auto const* in = reinterpret_cast<Source const*>(source);
  auto* out      = reinterpret_cast<Target*>(destination);
  for (std::size_t row = 0; row < rows; ++row) {
    out[row] = static_cast<Target>(in[row]);
  }
}

// ── Validity bitmaps ────────────────────────────────────────────────────────────────────────────

/// Set bits [first, first + count) of the zeroed LSB-first bitmap @p mask to the first @p count
/// bits of @p validity (LSB-first), or to 1 when @p validity is null. Returns the null rows among
/// them. Works a source byte at a time, so a piece may start at any bit.
std::size_t append_validity(uint8_t* mask, std::size_t first, std::size_t count, uint8_t const* validity)
{
  std::size_t valid_rows = 0;
  for (std::size_t done = 0; done < count; done += 8) {
    auto const bits     = std::min<std::size_t>(8, count - done);
    auto const keep     = static_cast<uint8_t>(bits == 8 ? 0xFFu : (1u << bits) - 1u);
    auto const source   = validity == nullptr ? keep : static_cast<uint8_t>(validity[done / 8] & keep);
    auto const position = first + done;
    auto const shift    = position % 8;
    mask[position / 8] |= static_cast<uint8_t>(source << shift);
    if (shift != 0 && bits > 8 - shift) {
      mask[position / 8 + 1] |= static_cast<uint8_t>(source >> (8 - shift));
    }
    valid_rows += static_cast<std::size_t>(std::popcount(source));
  }
  return count - valid_rows;
}

// ── One column of the split ─────────────────────────────────────────────────────────────────────

/// Where one column's buffers lie in the split's staging, and what goes into them.
struct column_layout {
  cudf::data_type type;
  value_copy rule        = value_copy::same_width;
  std::size_t rows       = 0;
  bool nullable          = false;  // some piece has NULL rows
  std::size_t chars      = 0;      // string bytes
  std::size_t data_bytes = 0;      // fixed-width values, or int32 string offsets [rows + 1]
  std::size_t mask_bytes = 0;      // cuDF bitmask allocation (padded), 0 without NULLs
  std::size_t data_at = 0, chars_at = 0, mask_at = 0;  // offsets inside the staging
};

/// Check that column @p j of every result is one consistent piece and measure the column.
column_layout measure_column(std::span<std::shared_ptr<slice_rt::RowGroupScanResult> const> results,
                             std::size_t j,
                             cudf::data_type type)
{
  column_layout layout;
  layout.type = type;
  std::optional<slice_rt::HwPhysicalType> hw_type;
  for (auto const& result : results) {
    if (j >= result->columns.size())
      throw std::invalid_argument("Espresso: result of " + result->file_path + " row group " +
                                  std::to_string(result->rg_idx) + " has " +
                                  std::to_string(result->columns.size()) + " columns, column " +
                                  std::to_string(j) + " expected");
    auto const& column = result->columns[j];
    if (column.row_count != result->surviving_rows)
      throw std::invalid_argument("Espresso: column " + std::to_string(j) + " of " +
                                  result->file_path + " row group " +
                                  std::to_string(result->rg_idx) + " has " +
                                  std::to_string(column.row_count) + " rows, the row group kept " +
                                  std::to_string(result->surviving_rows));
    if (column.row_count == 0) continue;
    if (column.is_dict_encoded)
      throw std::invalid_argument(
        "Espresso: column " + std::to_string(j) +
        " arrived dictionary-coded; the session must run without kept dictionaries");
    if (hw_type && *hw_type != column.hw_type)
      throw std::invalid_argument("Espresso: column " + std::to_string(j) +
                                  " changes its storage type between row groups");
    hw_type = column.hw_type;
    layout.rows += column.row_count;
    layout.nullable |= column.has_nulls;
    if (column.hw_type == slice_rt::HwPhysicalType::BYTE_ARRAY) {
      auto const* offsets = column.str_offsets_data();
      if (offsets[0] != 0 || offsets[column.row_count] > column.str_data_bytes())
        throw std::invalid_argument("Espresso: string column " + std::to_string(j) +
                                    " has offsets outside its characters");
      layout.chars += offsets[column.row_count];
    }
  }
  if (layout.rows > static_cast<std::size_t>(std::numeric_limits<cudf::size_type>::max()))
    throw std::invalid_argument("Espresso: a split of " + std::to_string(layout.rows) +
                                " rows exceeds cuDF's column size");
  // A column without rows still needs the string layout (one offset) when it is a string column.
  if (hw_type) {
    layout.rule = copy_rule(*hw_type, type);
  } else if (type.id() == cudf::type_id::STRING) {
    layout.rule = value_copy::strings;
  }
  if (type.id() == cudf::type_id::STRING) {
    if (layout.chars > static_cast<std::size_t>(std::numeric_limits<int32_t>::max()))
      throw std::invalid_argument("Espresso: a split string column of " +
                                  std::to_string(layout.chars) +
                                  " bytes exceeds 32-bit cuDF offsets");
    layout.data_bytes = (layout.rows + 1) * sizeof(int32_t);
  } else {
    layout.data_bytes = layout.rows * cudf::size_of(type);
  }
  if (layout.nullable)
    layout.mask_bytes = cudf::bitmask_allocation_size_bytes(static_cast<cudf::size_type>(layout.rows));
  return layout;
}

/// Write column @p j of every result into its staged buffers; return its null count.
std::size_t stage_column(std::span<std::shared_ptr<slice_rt::RowGroupScanResult> const> results,
                         std::size_t j,
                         column_layout const& layout,
                         std::byte* staging)
{
  auto* data  = staging + layout.data_at;
  auto* chars = staging + layout.chars_at;
  auto* mask  = reinterpret_cast<uint8_t*>(staging + layout.mask_at);
  if (layout.nullable) std::memset(mask, 0, layout.mask_bytes);
  auto* out_offsets = reinterpret_cast<int32_t*>(data);
  if (layout.rule == value_copy::strings) out_offsets[0] = 0;

  std::size_t row        = 0;  // first row of the current piece in the split
  std::size_t char_base  = 0;  // first character of the current piece in the split
  std::size_t null_count = 0;
  auto const target      = cudf::is_fixed_width(layout.type) ? cudf::size_of(layout.type) : 0;
  for (auto const& result : results) {
    auto const& column = result->columns[j];
    auto const rows    = static_cast<std::size_t>(column.row_count);
    if (rows == 0) continue;
    auto const* values = column.buf_values.data();
    // Step 1: the values (or the string offsets and characters) of this piece.
    switch (layout.rule) {
      case value_copy::same_width:
        std::memcpy(data + row * target, values, rows * source_width(column.hw_type));
        break;
      case value_copy::int32_to_int16:
        narrow_values<int32_t, int16_t>(data + row * 2, values, rows);
        break;
      case value_copy::int32_to_int8:
        narrow_values<int32_t, int8_t>(data + row * 1, values, rows);
        break;
      case value_copy::int64_to_int32:
        narrow_values<int64_t, int32_t>(data + row * 4, values, rows);
        break;
      case value_copy::bool_to_bool8:
        narrow_values<int32_t, uint8_t>(data + row * 1, values, rows);
        break;
      case value_copy::strings: {
        auto const* offsets = column.str_offsets_data();
        auto const bytes    = static_cast<std::size_t>(offsets[rows]);
        std::memcpy(chars + char_base, column.str_data_ptr(), bytes);
        // The piece's offsets start at 0; shift them past the characters already staged.
        for (std::size_t i = 1; i <= rows; ++i) {
          out_offsets[row + i] = static_cast<int32_t>(char_base + offsets[i]);
        }
        char_base += bytes;
        break;
      }
    }
    // Step 2: its validity, at whatever bit the piece starts.
    if (layout.nullable) {
      null_count += append_validity(mask, row, rows, column.has_nulls ? column.validity_data() : nullptr);
    }
    row += rows;
  }
  return null_count;
}

/// Lay out every column in one staging buffer; return the bytes it needs.
std::size_t plan_staging(std::vector<column_layout>& layouts)
{
  std::size_t bytes = 0;
  for (auto& layout : layouts) {
    layout.data_at = bytes;
    bytes          = align_up(bytes + layout.data_bytes, k_staging_alignment);
    layout.chars_at = bytes;
    bytes           = align_up(bytes + layout.chars, k_staging_alignment);
    layout.mask_at  = bytes;
    bytes           = align_up(bytes + layout.mask_bytes, k_staging_alignment);
  }
  return bytes;
}

}  // namespace

bool can_convert(slice_rt::HwPhysicalType hw_type, cudf::data_type type)
{
  return find_copy_rule(hw_type, type).has_value();
}

std::unique_ptr<cudf::table> results_to_table(
  std::span<std::shared_ptr<slice_rt::RowGroupScanResult> const> results,
  std::span<cudf::data_type const> types,
  pinned_staging_pool& staging,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  // Step 1: measure every column and lay all of them out in one pinned staging buffer.
  std::vector<column_layout> layouts;
  layouts.reserve(types.size());
  for (std::size_t j = 0; j < types.size(); ++j) {
    layouts.push_back(measure_column(results, j, types[j]));
  }
  auto const staging_bytes = plan_staging(layouts);
  auto buffer              = staging.acquire(staging_bytes);

  // Step 2: convert each column into the staging, then allocate its device buffers and queue one
  // copy per staged buffer; the column objects take the buffers as they are built.
  sirius::cuda::device_copy_batch copies;
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.reserve(layouts.size());
  for (std::size_t j = 0; j < layouts.size(); ++j) {
    auto const& layout    = layouts[j];
    auto const null_count = stage_column(results, j, layout, buffer.data());
    auto const rows       = static_cast<cudf::size_type>(layout.rows);
    auto mask = cudf::create_null_mask(
      rows, layout.nullable ? cudf::mask_state::UNINITIALIZED : cudf::mask_state::UNALLOCATED, stream, mr);
    if (layout.nullable) copies.add(mask.data(), buffer.data() + layout.mask_at, layout.mask_bytes);
    if (layout.rule == value_copy::strings) {
      auto offsets = cudf::make_fixed_width_column(
        cudf::data_type{cudf::type_id::INT32}, rows + 1, cudf::mask_state::UNALLOCATED, stream, mr);
      copies.add(offsets->mutable_view().head<uint8_t>(), buffer.data() + layout.data_at, layout.data_bytes);
      auto chars = sirius::make_column_data_buffer(layout.chars, stream, mr);
      copies.add(chars.data(), buffer.data() + layout.chars_at, layout.chars);
      columns.push_back(cudf::make_strings_column(rows,
                                                  std::move(offsets),
                                                  sirius::strings_data_buffer(std::move(chars)),
                                                  static_cast<cudf::size_type>(null_count),
                                                  std::move(mask)));
    } else {
      auto column = cudf::make_fixed_width_column(layout.type, rows, cudf::mask_state::UNALLOCATED, stream, mr);
      copies.add(column->mutable_view().head<uint8_t>(), buffer.data() + layout.data_at, layout.data_bytes);
      column->set_null_mask(std::move(mask), static_cast<cudf::size_type>(null_count));
      columns.push_back(std::move(column));
    }
  }

  // Step 3: one batch of host-to-device copies, then wait: the staging goes back to the pool when
  // this function returns, so the copies must have read it by then.
  CUDF_CUDA_TRY(copies.enqueue(stream));
  stream.sync();
  return std::make_unique<cudf::table>(std::move(columns));
}

}  // namespace sirius::op::scan::espresso_scan
