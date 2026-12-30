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

#include "op/scan/parquet_footer_narrowing.hpp"

#include "cudf/cudf_utils.hpp"
#include "helper/type_conversions.hpp"
#include "io/parquet_helpers.hpp"
#include "op/scan/parquet_schema_mapping.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>

namespace sirius::op::scan {

namespace {

namespace pq = cudf::io::parquet;

static_assert(std::endian::native == std::endian::little);

// Exclude INT32_MIN (-2147483648) so negated values and signed magnitude checks never overflow 32b.
constexpr std::int64_t MIN_SAFE_INT32_CARRIER =
  static_cast<std::int64_t>(std::numeric_limits<std::int32_t>::min()) + 1;
constexpr std::int64_t MAX_SAFE_INT32_CARRIER =
  static_cast<std::int64_t>(std::numeric_limits<std::int32_t>::max());

struct signed_chunk_bounds {
  std::int64_t low  = 0;
  std::int64_t high = 0;
};

template <typename IntT>
[[nodiscard]] std::optional<std::int64_t> decode_plain_little_endian(
  std::vector<std::uint8_t> const& bytes) noexcept
{
  if (bytes.size() != sizeof(IntT)) { return std::nullopt; }
  IntT value{};
  std::memcpy(&value, bytes.data(), sizeof(IntT));
  return static_cast<std::int64_t>(value);
}

[[nodiscard]] std::optional<std::int64_t> decode_signed_bound(
  std::optional<std::vector<std::uint8_t>> const& bytes, pq::Type physical_type) noexcept
{
  if (!bytes.has_value()) { return std::nullopt; }
  if (physical_type == pq::Type::INT32) { return decode_plain_little_endian<std::int32_t>(*bytes); }
  if (physical_type == pq::Type::INT64) { return decode_plain_little_endian<std::int64_t>(*bytes); }
  return std::nullopt;
}

[[nodiscard]] bool has_type_order(pq::FileMetaData const& footer, std::size_t leaf_index) noexcept
{
  return footer.column_orders.has_value() && leaf_index < footer.column_orders->size() &&
         (*footer.column_orders)[leaf_index].type == pq::ColumnOrder::TYPE_ORDER;
}

[[nodiscard]] std::optional<signed_chunk_bounds> read_trusted_chunk_bounds(
  pq::Statistics const& stats, pq::Type physical_type, bool is_type_ordered) noexcept
{
  auto const decode_pair =
    [physical_type](std::optional<std::vector<std::uint8_t>> const& min_bytes,
                    std::optional<std::vector<std::uint8_t>> const& max_bytes)
    -> std::optional<signed_chunk_bounds> {
    auto const low  = decode_signed_bound(min_bytes, physical_type);
    auto const high = decode_signed_bound(max_bytes, physical_type);
    if (!low.has_value() || !high.has_value() || *low > *high) { return std::nullopt; }
    return signed_chunk_bounds{.low = *low, .high = *high};
  };

  if (is_type_ordered) {
    if (auto const modern = decode_pair(stats.min_value, stats.max_value)) { return modern; }
  }
  return decode_pair(stats.min, stats.max);
}

[[nodiscard]] const pq::SchemaElement* find_top_level_leaf(pq::FileMetaData const& footer,
                                                           std::string const& column_name)
{
  std::vector<std::size_t> top_level;
  try {
    top_level = sirius::io::parquet_helpers::top_level_schema_indices(footer);
  } catch (...) {
    return nullptr;
  }
  for (std::size_t const schema_idx : top_level) {
    if (schema_idx >= footer.schema.size()) { continue; }
    auto const& element = footer.schema[schema_idx];
    if (element.name != column_name) { continue; }
    if (element.num_children != 0 ||
        element.repetition_type == pq::FieldRepetitionType::REPEATED ||
        element.arrow_type.has_value()) {
      return nullptr;
    }
    return &element;
  }
  return nullptr;
}

[[nodiscard]] bool schema_leaf_matches_logical_target(pq::SchemaElement const& leaf,
                                                      sirius::logical_type const& logical,
                                                      cudf::data_type native_type) noexcept
{
  if (leaf.type != pq::Type::INT32 && leaf.type != pq::Type::INT64) { return false; }

  if (native_type.id() == cudf::type_id::DECIMAL64) {
    std::int32_t const expected_scale = static_cast<std::int32_t>(logical.decimal_scale());
    if (leaf.logical_type.has_value() && leaf.logical_type->type != pq::LogicalType::UNDEFINED) {
      return leaf.logical_type->type == pq::LogicalType::DECIMAL &&
             leaf.logical_type->decimal_type.has_value() &&
             leaf.logical_type->decimal_type->scale == expected_scale;
    }
    return leaf.converted_type.has_value() && *leaf.converted_type == pq::ConvertedType::DECIMAL &&
           leaf.decimal_scale == expected_scale;
  }

  if (native_type.id() == cudf::type_id::INT64) {
    if (leaf.logical_type.has_value() && leaf.logical_type->type != pq::LogicalType::UNDEFINED) {
      return leaf.logical_type->type == pq::LogicalType::INTEGER &&
             leaf.logical_type->int_type.has_value() && leaf.logical_type->int_type->isSigned;
    }
    if (leaf.converted_type.has_value()) {
      switch (*leaf.converted_type) {
        case pq::ConvertedType::INT_8:
        case pq::ConvertedType::INT_16:
        case pq::ConvertedType::INT_32:
        case pq::ConvertedType::INT_64: return true;
        default: return false;
      }
    }
    return true;
  }

  return false;
}

[[nodiscard]] std::optional<cudf::data_type> candidate_int32_carrier(cudf::data_type native) noexcept
{
  if (native.id() == cudf::type_id::DECIMAL64) {
    return cudf::data_type{cudf::type_id::DECIMAL32, native.scale()};
  }
  if (native.id() == cudf::type_id::INT64) {
    return cudf::data_type{cudf::type_id::INT32};
  }
  return std::nullopt;
}

[[nodiscard]] bool column_fits_int32_across_all_footers(
  std::span<std::shared_ptr<pq::FileMetaData const> const> footers,
  std::string const& column_name,
  sirius::logical_type const& logical,
  cudf::data_type native_type)
{
  bool saw_bounded_non_null_chunk = false;

  for (auto const& footer_ptr : footers) {
    if (!footer_ptr) { return false; }
    auto const& footer = *footer_ptr;
    auto const* leaf   = find_top_level_leaf(footer, column_name);
    if (leaf == nullptr || !schema_leaf_matches_logical_target(*leaf, logical, native_type)) {
      return false;
    }

    std::vector<std::size_t> leaf_indices;
    try {
      leaf_indices = detail::leaf_indices_for_column(footer, column_name);
    } catch (...) {
      return false;
    }
    if (leaf_indices.size() != 1) { return false; }
    std::size_t const leaf_idx  = leaf_indices.front();
    bool const is_type_ordered  = has_type_order(footer, leaf_idx);

    for (auto const& row_group : footer.row_groups) {
      if (row_group.num_rows < 0) { return false; }
      if (row_group.num_rows == 0) { continue; }
      if (leaf_idx >= row_group.columns.size()) { return false; }

      auto const& chunk = row_group.columns[leaf_idx].meta_data;
      if (chunk.type != leaf->type || chunk.num_values != row_group.num_rows) { return false; }
      if (!chunk.path_in_schema.empty() &&
          (chunk.path_in_schema.size() != 1 || chunk.path_in_schema.front() != column_name)) {
        return false;
      }

      // Min/max bound only live values, never the bits in a NULL slot. For a flat REQUIRED
      // leaf the schema proves validity; otherwise every chunk must explicitly prove zero NULLs.
      auto const null_count = chunk.statistics.null_count;
      if (null_count && *null_count != 0) { return false; }
      if (!null_count && leaf->repetition_type != pq::FieldRepetitionType::REQUIRED) {
        return false;
      }

      auto const bounds = read_trusted_chunk_bounds(chunk.statistics, chunk.type, is_type_ordered);
      if (!bounds.has_value()) { return false; }
      if (bounds->low < MIN_SAFE_INT32_CARRIER || bounds->high > MAX_SAFE_INT32_CARRIER) {
        return false;
      }
      saw_bounded_non_null_chunk = true;
    }
  }

  return saw_bounded_non_null_chunk;
}

}  // namespace

std::vector<cudf::data_type> prove_parquet_int32_carriers(
  std::span<std::shared_ptr<pq::FileMetaData const> const> footers,
  std::span<std::string const> column_names,
  std::span<sirius::logical_type const> logical_types,
  std::vector<bool> const& gpu_filtered_outputs)
{
  if (footers.empty() || column_names.empty() || column_names.size() != logical_types.size()) {
    return {};
  }
  if (!gpu_filtered_outputs.empty() && gpu_filtered_outputs.size() != column_names.size()) {
    return {};
  }
  for (auto const& footer : footers) {
    if (!footer) { return {}; }
  }

  std::vector<cudf::data_type> carriers;
  carriers.reserve(column_names.size());
  bool any_narrowed = false;

  for (std::size_t col = 0; col < column_names.size(); ++col) {
    auto const native = sirius::get_cudf_type(logical_types[col]);
    if (!native.has_value()) { return {}; }
    carriers.push_back(*native);

    if (!gpu_filtered_outputs.empty() && gpu_filtered_outputs[col]) { continue; }
    auto const candidate = candidate_int32_carrier(*native);
    if (!candidate.has_value() || column_names[col].empty()) { continue; }

    if (column_fits_int32_across_all_footers(footers, column_names[col], logical_types[col], *native)) {
      carriers.back() = *candidate;
      any_narrowed    = true;
    }
  }

  return any_narrowed ? carriers : std::vector<cudf::data_type>{};
}

}  // namespace sirius::op::scan
