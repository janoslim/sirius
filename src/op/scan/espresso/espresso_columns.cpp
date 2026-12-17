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
#include <cudf/concatenate.hpp>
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

gpu_unpack::output_kind gpu_output_kind(slice_rt::HwPhysicalType hw_type, cudf::data_type type)
{
  switch (copy_rule(hw_type, type)) {
    case value_copy::same_width:
      return hw_type == slice_rt::HwPhysicalType::INT64 ? gpu_unpack::output_kind::int64
                                                        : gpu_unpack::output_kind::int32;
    case value_copy::int32_to_int16: return gpu_unpack::output_kind::int32_to_int16;
    case value_copy::int32_to_int8: return gpu_unpack::output_kind::int32_to_int8;
    case value_copy::int64_to_int32: return gpu_unpack::output_kind::int64_to_int32;
    case value_copy::bool_to_bool8: return gpu_unpack::output_kind::boolean_to_bool8;
    case value_copy::strings: return gpu_unpack::output_kind::string;
  }
  throw std::invalid_argument("Espresso: unsupported GPU output conversion");
}

namespace {

/// RAII wrapper for a timing-enabled CUDA event so exceptions never leak event handles.
struct scoped_cuda_event {
  cudaEvent_t handle = nullptr;
  scoped_cuda_event() { CUDF_CUDA_TRY(cudaEventCreate(&handle)); }
  ~scoped_cuda_event()
  {
    if (handle != nullptr) cudaEventDestroy(handle);
  }
  scoped_cuda_event(scoped_cuda_event const&)            = delete;
  scoped_cuda_event& operator=(scoped_cuda_event const&) = delete;
};

}  // namespace

std::unique_ptr<cudf::table> make_empty_gpu_table(std::span<cudf::data_type const> types,
                                                  ::cuda::stream_ref stream,
                                                  rmm::device_async_resource_ref mr)
{
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.reserve(types.size());
  for (auto const& type : types) {
    if (type.id() == cudf::type_id::STRING) {
      auto offsets = cudf::make_fixed_width_column(
        cudf::data_type{cudf::type_id::INT32}, 1, cudf::mask_state::UNALLOCATED, stream, mr);
      CUDF_CUDA_TRY(cudaMemsetAsync(offsets->mutable_view().head<uint8_t>(), 0, sizeof(int32_t), stream.get()));
      auto chars = sirius::make_column_data_buffer(0, stream, mr);
      auto empty_mask = cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream, mr);
      columns.push_back(cudf::make_strings_column(0,
                                                  std::move(offsets),
                                                  sirius::strings_data_buffer(std::move(chars)),
                                                  0,
                                                  std::move(empty_mask)));
    } else {
      columns.push_back(cudf::make_fixed_width_column(type, 0, cudf::mask_state::UNALLOCATED, stream, mr));
    }
  }
  return std::make_unique<cudf::table>(std::move(columns));
}

std::unique_ptr<cudf::table> gpu_row_groups_to_table(
  std::span<std::shared_ptr<slice_rt::GpuRowGroupResult> const> row_groups,
  std::span<cudf::data_type const> types,
  cudaStream_t unpack_stream,
  rmm::device_async_resource_ref mr,
  rmm::device_buffer& workspace,
  gpu_batch_timing* timing)
{
  ::cuda::stream_ref const stream_ref{unpack_stream};
  auto const num_cols = types.size();
  if (timing != nullptr) { *timing = {}; }

  // Step 1: validate directories, sum surviving rows across the micro-batch, and detect nullable/string columns.
  std::uint64_t total_rows = 0;
  std::vector<gpu_unpack::output_kind> kinds(num_cols);
  std::vector<bool> kind_set(num_cols, false);
  std::vector<bool> any_nullable(num_cols, false);
  std::vector<std::size_t> ws_offsets;
  ws_offsets.reserve(row_groups.size());
  std::size_t total_ws_bytes = 0;

  for (auto const& rg : row_groups) {
    if (!rg) throw std::invalid_argument("Espresso GPU unpack: null GpuRowGroupResult");
    auto const& dir = rg->directory;
    if (dir.flags != 0u) {
      throw std::runtime_error("Espresso GPU unpack: row group requires unsupported host work (flags=" +
                               std::to_string(dir.flags) + ")");
    }
    if (dir.column_count != num_cols) {
      throw std::invalid_argument("Espresso GPU unpack: row group has " + std::to_string(dir.column_count) +
                                  " columns, expected " + std::to_string(num_cols));
    }
    total_rows += dir.surviving_rows;
    if (total_rows > static_cast<std::uint64_t>(std::numeric_limits<cudf::size_type>::max())) {
      throw std::invalid_argument("Espresso GPU unpack: micro-batch rows exceed cuDF column limit");
    }
    for (std::size_t c = 0; c < num_cols; ++c) {
      auto const& col   = dir.columns[c];
      auto const hw     = static_cast<slice_rt::HwPhysicalType>(col.hw_type);
      auto const kind   = gpu_output_kind(hw, types[c]);
      if (kind_set[c] && kinds[c] != kind) {
        throw std::invalid_argument("Espresso GPU unpack: column " + std::to_string(c) +
                                    " changed physical storage type within micro-batch");
      }
      kinds[c]    = kind;
      kind_set[c] = true;
      for (std::uint32_t s = 0; s < col.segment_count; ++s) {
        if (dir.segments[col.first_segment + s].is_nullable != 0u) { any_nullable[c] = true; }
      }
    }
    ws_offsets.push_back(total_ws_bytes);
    total_ws_bytes += align_up(gpu_unpack::unpacker::workspace_bytes(dir), k_staging_alignment);
  }

  if (total_rows == 0) { return make_empty_gpu_table(types, stream_ref, mr); }

  // Step 2: allocate target cuDF buffers once for the entire micro-batch and resize the reusable GPU workspace.
  auto const batch_rows = static_cast<cudf::size_type>(total_rows);
  using null_mask_buf   = decltype(cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream_ref, mr));
  using char_data_buf   = decltype(sirius::make_column_data_buffer(0, stream_ref, mr));
  std::vector<std::unique_ptr<cudf::column>> fixed_cols(num_cols);
  std::vector<std::unique_ptr<cudf::column>> str_offsets(num_cols);
  std::vector<std::optional<null_mask_buf>> masks(num_cols);
  bool has_strings = false;

  for (std::size_t c = 0; c < num_cols; ++c) {
    if (any_nullable[c]) {
      masks[c].emplace(cudf::create_null_mask(batch_rows, cudf::mask_state::ALL_VALID, stream_ref, mr));
    }
    if (types[c].id() == cudf::type_id::STRING) {
      has_strings    = true;
      str_offsets[c] = cudf::make_fixed_width_column(
        cudf::data_type{cudf::type_id::INT32}, batch_rows + 1, cudf::mask_state::UNALLOCATED, stream_ref, mr);
    } else {
      fixed_cols[c] =
        cudf::make_fixed_width_column(types[c], batch_rows, cudf::mask_state::UNALLOCATED, stream_ref, mr);
    }
  }

  if (workspace.size() < total_ws_bytes) {
    workspace.resize(total_ws_bytes, stream_ref);
  }

  // Step 3: construct one GPU unpacker per row group writing directly at advancing row_base offsets.
  std::vector<std::vector<gpu_unpack::column_output>> per_rg_outputs(row_groups.size());
  std::vector<std::unique_ptr<gpu_unpack::unpacker>> unpackers;
  unpackers.reserve(row_groups.size());
  std::vector<std::size_t> result_offsets;
  result_offsets.reserve(row_groups.size());
  std::size_t total_result_bytes = 0;
  std::uint64_t row_base         = 0;

  for (std::size_t i = 0; i < row_groups.size(); ++i) {
    auto const& dir = row_groups[i]->directory;
    auto& outputs   = per_rg_outputs[i];
    outputs.resize(num_cols);
    for (std::size_t c = 0; c < num_cols; ++c) {
      auto& out            = outputs[c];
      out.kind             = kinds[c];
      out.row_base         = row_base;
      out.null_mask        = any_nullable[c] ? static_cast<uint32_t*>(masks[c]->data()) : nullptr;
      if (types[c].id() == cudf::type_id::STRING) {
        out.continue_offsets = (i > 0) ? 1u : 0u;
        out.offsets          = str_offsets[c]->mutable_view().head<int32_t>();
      } else {
        out.values = fixed_cols[c]->mutable_view().head<void>();
      }
    }
    auto* ws_ptr    = static_cast<std::byte*>(workspace.data()) + ws_offsets[i];
    auto const ws_sz = gpu_unpack::unpacker::workspace_bytes(dir);
    unpackers.push_back(std::make_unique<gpu_unpack::unpacker>(dir, outputs, ws_ptr, ws_sz));
    result_offsets.push_back(total_result_bytes);
    total_result_bytes += align_up(unpackers.back()->results_bytes(), 16);
    row_base += dir.surviving_rows;
  }

  // Step 4: enqueue decode kernels for the whole micro-batch, copy all tiny result blocks back once, and wait.
  auto host_results_lease = pinned_staging_pool::shared().acquire(total_result_bytes);
  scoped_cuda_event ev_dec_start;
  scoped_cuda_event ev_dec_end;
  CUDF_CUDA_TRY(cudaEventRecord(ev_dec_start.handle, unpack_stream));
  for (std::size_t i = 0; i < unpackers.size(); ++i) {
    unpackers[i]->enqueue_decode(unpack_stream);
    CUDF_CUDA_TRY(cudaMemcpyAsync(host_results_lease.data() + result_offsets[i],
                                  unpackers[i]->device_results(),
                                  unpackers[i]->results_bytes(),
                                  cudaMemcpyDeviceToHost,
                                  unpack_stream));
  }
  CUDF_CUDA_TRY(cudaEventRecord(ev_dec_end.handle, unpack_stream));
  CUDF_CUDA_TRY(cudaEventSynchronize(ev_dec_end.handle));
  if (timing != nullptr) {
    CUDF_CUDA_TRY(cudaEventElapsedTime(&timing->decode_ms, ev_dec_start.handle, ev_dec_end.handle));
  }

  std::vector<std::uint64_t> null_counts(num_cols, 0);
  std::vector<std::uint64_t> total_chars(num_cols, 0);
  for (std::size_t i = 0; i < unpackers.size(); ++i) {
    auto const parsed = unpackers[i]->parse_results(host_results_lease.data() + result_offsets[i]);
    if (!parsed.ok()) {
      throw std::runtime_error("Espresso GPU unpack failed (decode pass): " + parsed.message());
    }
    for (std::size_t c = 0; c < num_cols; ++c) {
      null_counts[c] += parsed.columns[c].null_count;
      if (types[c].id() == cudf::type_id::STRING) { total_chars[c] = parsed.columns[c].char_end; }
    }
  }

  // Step 5: for string columns, allocate one character buffer for the entire micro-batch and copy/decompress on GPU.
  std::vector<std::optional<char_data_buf>> str_chars(num_cols);
  if (has_strings) {
    for (std::size_t c = 0; c < num_cols; ++c) {
      if (types[c].id() != cudf::type_id::STRING) continue;
      if (total_chars[c] > static_cast<std::uint64_t>(std::numeric_limits<int32_t>::max())) {
        throw std::invalid_argument("Espresso GPU unpack: micro-batch string bytes exceed 32-bit cuDF offsets");
      }
      str_chars[c].emplace(sirius::make_column_data_buffer(total_chars[c], stream_ref, mr));
      auto* ptr    = reinterpret_cast<uint8_t*>(str_chars[c]->data());
      for (auto& outputs : per_rg_outputs) {
        outputs[c].chars          = ptr;
        outputs[c].chars_capacity = total_chars[c];
      }
    }

    scoped_cuda_event ev_str_start;
    scoped_cuda_event ev_str_end;
    CUDF_CUDA_TRY(cudaEventRecord(ev_str_start.handle, unpack_stream));
    for (std::size_t i = 0; i < unpackers.size(); ++i) {
      unpackers[i]->enqueue_string_characters(per_rg_outputs[i], unpack_stream);
      CUDF_CUDA_TRY(cudaMemcpyAsync(host_results_lease.data() + result_offsets[i],
                                    unpackers[i]->device_results(),
                                    unpackers[i]->results_bytes(),
                                    cudaMemcpyDeviceToHost,
                                    unpack_stream));
    }
    CUDF_CUDA_TRY(cudaEventRecord(ev_str_end.handle, unpack_stream));
    CUDF_CUDA_TRY(cudaEventSynchronize(ev_str_end.handle));
    if (timing != nullptr) {
      CUDF_CUDA_TRY(cudaEventElapsedTime(&timing->strings_ms, ev_str_start.handle, ev_str_end.handle));
    }

    for (std::size_t i = 0; i < unpackers.size(); ++i) {
      auto const parsed = unpackers[i]->parse_results(host_results_lease.data() + result_offsets[i]);
      if (!parsed.ok()) {
        throw std::runtime_error("Espresso GPU unpack failed (string characters pass): " + parsed.message());
      }
    }
  }

  // Step 6: assemble cuDF columns, dropping null masks when null_count == 0 for fast downstream GPU operators.
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.reserve(num_cols);
  for (std::size_t c = 0; c < num_cols; ++c) {
    auto const n_nulls = static_cast<cudf::size_type>(null_counts[c]);
    auto mask = (n_nulls > 0 && masks[c].has_value())
                  ? std::move(*masks[c])
                  : cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream_ref, mr);
    if (types[c].id() == cudf::type_id::STRING) {
      columns.push_back(cudf::make_strings_column(batch_rows,
                                                  std::move(str_offsets[c]),
                                                  sirius::strings_data_buffer(std::move(*str_chars[c])),
                                                  n_nulls,
                                                  std::move(mask)));
    } else {
      fixed_cols[c]->set_null_mask(std::move(mask), n_nulls);
      columns.push_back(std::move(fixed_cols[c]));
    }
  }
  return std::make_unique<cudf::table>(std::move(columns));
}

std::unique_ptr<cudf::table> concatenate_tables(std::vector<std::unique_ptr<cudf::table>>& tables,
                                                std::span<cudf::data_type const> types,
                                                ::cuda::stream_ref stream,
                                                rmm::device_async_resource_ref mr,
                                                float* concat_ms)
{
  if (concat_ms != nullptr) { *concat_ms = 0.0f; }
  if (tables.empty()) { return make_empty_gpu_table(types, stream, mr); }
  if (tables.size() == 1) { return std::move(tables.front()); }

  // Join column by column and release each piece immediately to minimize peak VRAM.
  std::vector<std::vector<std::unique_ptr<cudf::column>>> parts;
  parts.reserve(tables.size());
  for (auto& table : tables) {
    parts.push_back(table->release());
  }
  tables.clear();

  scoped_cuda_event ev_start;
  scoped_cuda_event ev_end;
  if (concat_ms != nullptr) { CUDF_CUDA_TRY(cudaEventRecord(ev_start.handle, stream.get())); }
  std::vector<std::unique_ptr<cudf::column>> joined;
  joined.reserve(types.size());
  for (std::size_t c = 0; c < types.size(); ++c) {
    std::vector<cudf::column_view> views;
    views.reserve(parts.size());
    for (auto const& cols : parts) {
      views.push_back(cols[c]->view());
    }
    joined.push_back(cudf::concatenate(views, stream, mr));
    for (auto& cols : parts) {
      cols[c].reset();
    }
  }
  if (concat_ms != nullptr) {
    CUDF_CUDA_TRY(cudaEventRecord(ev_end.handle, stream.get()));
    CUDF_CUDA_TRY(cudaEventSynchronize(ev_end.handle));
    CUDF_CUDA_TRY(cudaEventElapsedTime(concat_ms, ev_start.handle, ev_end.handle));
  }
  return std::make_unique<cudf::table>(std::move(joined));
}

// ── GpuMicrobatchUnpacker ───────────────────────────────────────────────────────────────────────

namespace {

/// Recursively rebind every `rmm::device_buffer` of `col` (`data`, `null_mask`, and child columns such as
/// `STRING` offsets) to `target_stream` so downstream asynchronous frees never target an unrelated stream.
std::unique_ptr<cudf::column> rebind_column_stream(std::unique_ptr<cudf::column> col, ::cuda::stream_ref target_stream)
{
  if (!col) { return col; }
  auto const type = col->type();
  auto const size = col->size();
  auto const nc   = col->null_count();
  auto contents   = col->release();
  if (contents.data) { contents.data->set_stream(target_stream); }
  auto null_mask = contents.null_mask ? std::move(*contents.null_mask)
                                      : cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED);
  null_mask.set_stream(target_stream);
  std::vector<std::unique_ptr<cudf::column>> children;
  children.reserve(contents.children.size());
  for (auto& ch : contents.children) {
    children.push_back(rebind_column_stream(std::move(ch), target_stream));
  }
  return std::make_unique<cudf::column>(
    type, size, std::move(*contents.data), std::move(null_mask), nc, std::move(children));
}

std::unique_ptr<cudf::table> rebind_table_stream(std::unique_ptr<cudf::table> table, ::cuda::stream_ref target_stream)
{
  if (!table) { return table; }
  auto cols = table->release();
  for (auto& col : cols) {
    col = rebind_column_stream(std::move(col), target_stream);
  }
  return std::make_unique<cudf::table>(std::move(cols));
}

}  // namespace

GpuMicrobatchUnpacker::GpuMicrobatchUnpacker(::cuda::stream_ref stream, rmm::device_async_resource_ref mr)
  : _stream(stream),
    _workspace(0, _stream, mr)
{
}

GpuMicrobatchUnpacker::~GpuMicrobatchUnpacker()
{
  // Release workspace capacity back to `mr` on the borrowed stream without destroying the stream itself.
  _workspace.resize(0, _stream);
  _workspace.shrink_to_fit(_stream);
}

std::unique_ptr<cudf::table> GpuMicrobatchUnpacker::unpack_batch(
  std::span<std::shared_ptr<slice_rt::GpuRowGroupResult> const> row_groups,
  std::span<cudf::data_type const> types,
  rmm::device_async_resource_ref mr,
  gpu_batch_timing* timing)
{
  return gpu_row_groups_to_table(row_groups, types, _stream.get(), mr, _workspace, timing);
}

std::unique_ptr<cudf::table> GpuMicrobatchUnpacker::handoff_and_join(
  std::vector<std::unique_ptr<cudf::table>>& tables,
  std::span<cudf::data_type const> types,
  ::cuda::stream_ref task_stream,
  rmm::device_async_resource_ref mr,
  float* concat_ms) const
{
  if (task_stream.get() != _stream.get()) {
    // Order `task_stream` after `_stream` and rebind every piece to `task_stream` before concatenation or return so
    // both `tables.size() == 1` zero-copy returns and `tables.size() > 1` intermediate frees run on `task_stream`.
    cudaEvent_t handoff_ev = nullptr;
    CUDF_CUDA_TRY(cudaEventCreateWithFlags(&handoff_ev, cudaEventDisableTiming));
    CUDF_CUDA_TRY(cudaEventRecord(handoff_ev, _stream.get()));
    CUDF_CUDA_TRY(cudaStreamWaitEvent(task_stream.get(), handoff_ev, 0));
    CUDF_CUDA_TRY(cudaEventDestroy(handoff_ev));
    for (auto& tbl : tables) {
      tbl = rebind_table_stream(std::move(tbl), task_stream);
    }
  }
  return concatenate_tables(tables, types, task_stream, mr, concat_ms);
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
