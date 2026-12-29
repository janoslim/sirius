/** Implementation of espresso_split_reader. */
#include "op/scan/espresso_split_reader.hpp"

#include "expression_evaluator/expression_evaluator.hpp"
#include "expression_evaluator/query_caches.hpp"
#include "flowcsd/espresso_settings.hpp"
#include "op/scan/parquet_schema_mapping.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace sirius::op::scan {

namespace {

espresso_scan_plan make_plan(parquet_ingestible_table_info const& table,
                             parquet_source_kind source_kind)
{
  if (source_kind != parquet_source_kind::PLAIN_PARQUET) {
    throw std::runtime_error(
      "[espresso_split_reader] The SmartSSD cards read plain Parquet tables only, not Iceberg");
  }
  return make_espresso_scan_plan(table, flowcsd::espresso_cards_accept);
}

/// The number in a footer statistic of an INT32 or INT64 column.
std::int64_t stored_number(std::vector<std::uint8_t> const& bytes)
{
  if (bytes.size() == sizeof(std::int32_t)) {
    std::int32_t number;
    std::memcpy(&number, bytes.data(), sizeof(number));
    return number;
  }
  std::int64_t number;
  std::memcpy(&number, bytes.data(), sizeof(number));
  return number;
}

/// Bytes that the cards send per value of a column chunk [estimate]. They send a number as its
/// distance to a nearby smaller one, so its bytes follow from the range of the values, not from the
/// stored size: a column of 10 million different suppliers can store 0.1 bytes per value, but
/// travels with 4. Text travels in blocks that are about as large as the stored ones.
double sent_bytes_per_value(cudf::io::parquet::ColumnChunkMetaData const& chunk)
{
  auto const& [smallest, largest] =
    std::tie(chunk.statistics.min_value, chunk.statistics.max_value);
  bool const is_number =
    chunk.type == cudf::io::parquet::Type::INT32 || chunk.type == cudf::io::parquet::Type::INT64;
  if (!is_number || !smallest || !largest) {
    return static_cast<double>(chunk.total_compressed_size) / static_cast<double>(chunk.num_values);
  }
  auto const range = static_cast<std::uint64_t>(stored_number(*largest)) -
                     static_cast<std::uint64_t>(stored_number(*smallest));
  for (int const bytes : {1, 2, 4}) {
    if (std::bit_width(range) <= 8 * bytes) { return bytes; }
  }
  return 8;
}

/// Sizes of the output columns @p columns in the first row group of @p slice, which stands for the
/// whole scan.
scan_size size_of_first_row_group(row_group_slice const& slice,
                                  std::vector<std::string> const& columns)
{
  auto const& footer    = *slice.file_metadata;
  auto const& row_group = footer.row_groups.at(slice.row_group_indices.front());
  scan_size size{.rows_per_row_group = static_cast<double>(row_group.num_rows)};
  for (auto const& column : columns) {
    double bytes = 0;
    for (auto const leaf : detail::leaf_indices_for_column(footer, column)) {
      bytes += sent_bytes_per_value(row_group.columns[leaf].meta_data);
    }
    size.bytes_per_row.push_back(bytes);
  }
  return size;
}

std::size_t number_of_row_groups(std::vector<flowcsd::espresso_v1222_file_slice> const& files)
{
  std::size_t row_groups = 0;
  for (auto const& file : files) {
    row_groups += file.row_group_indices.size();
  }
  return row_groups;
}

std::vector<std::size_t> column_positions(std::vector<gpu_join_filter> const& filters,
                                          std::vector<std::string> const& columns)
{
  std::vector<std::size_t> positions;
  for (auto const& filter : filters) {
    auto const place = std::ranges::find(columns, filter.column);
    positions.push_back(static_cast<std::size_t>(place - columns.begin()));
  }
  return positions;
}

}  // namespace

bool split_is_full_for_the_cards(std::span<row_group_slice const> slices,
                                 std::size_t open_row_groups,
                                 std::size_t working_bytes)
{
  if (!flowcsd::espresso_v1222_enabled()) { return false; }
  auto row_groups = open_row_groups;
  for (auto const& slice : slices) {
    row_groups += slice.row_group_indices.size();
  }
  if (row_groups == 0) { return false; }  // one row group always fits
  return row_groups + 1 > ESPRESSO_MAX_ROW_GROUPS_PER_SPLIT ||
         working_bytes > ESPRESSO_MAX_WORKING_BYTES_PER_SPLIT;
}

espresso_split_reader::espresso_split_reader(parquet_ingestible_table_info const& table,
                                             parquet_source_kind source_kind)
  : _plan(make_plan(table, source_kind)),
    _output_columns(output_column_names(_plan.columns)),
    _join_filters(table.sirius_dynamic_filters)
{
}

owning_table_view espresso_split_reader::read(
  parquet_split_info const& split,
  std::vector<flowcsd::espresso_v1222_file_slice> files,
  ::cuda::stream_ref stream,
  cucascade::memory::memory_space const& mem_space,
  bool like_swar_fastpath,
  std::shared_ptr<expression_query_caches const> expression_caches,
  expression_query_policy policy)
{
  auto const device_id = mem_space.get_device_id();
  ::cuda::mr::device_resource_ref const mr(mem_space.get_default_allocator());

  // Step 1. The join filters on the GPU are looked up after the cards' filter, which is published
  // first: so the one over the same keys is always recognized.
  flowcsd::espresso_v1222_scan_request request{
    .file_slices       = std::move(files),
    .projected_columns = _plan.columns.data_column_names(),
    .row_filter        = {
             .conditions  = _plan.conditions,
             .join_filter = flowcsd::find_espresso_join_filter(_join_filters.get(), _output_columns)}};
  auto const candidates = filters_to_read_first(request.row_filter.join_filter, device_id);
  auto const counted    = _counter.counts_of(candidates);
  request.key_first     = choose_key_to_read_first(split, candidates, counted, device_id);
  owning_table_view rows{flowcsd::dispatch_espresso_v1222_scan(request, stream, mr)};
  if (!candidates.empty() && counted.row_groups < SAMPLE_ROW_GROUPS) {
    _counter.add(candidates,
                 count_kept_rows(candidates,
                                 column_positions(candidates, request.projected_columns),
                                 rows.view(),
                                 number_of_row_groups(request.file_slices),
                                 device_id,
                                 stream,
                                 mr));
  }

  // Step 2.
  if (auto const predicate = _plan.kept.against({})) {
    expression_evaluator evaluator(filter_set_predicate{predicate.get()},
                                   mr,
                                   stream,
                                   policy,
                                   expression_evaluator::default_min_ast_size,
                                   like_swar_fastpath,
                                   std::move(expression_caches));
    rows = owning_table_view{evaluator.select(rows.view())};
  }
  return assemble_scan_output(_plan.columns, std::move(rows), /*partition_values=*/{}, stream, mr);
}

/// The join filters whose key the cards may send first: all that only the GPU can apply.
std::vector<gpu_join_filter> espresso_split_reader::filters_to_read_first(
  std::optional<flowcsd::espresso_v1222_probe_filter> const& card_filter, int device_id) const
{
  bool const is_on =
    flowcsd::espresso_v1222_filtering_joins() == flowcsd::espresso_filtering_joins::SMALL_AND_LARGE;
  if (!is_on || !_join_filters) { return {}; }
  return join_filters_on_gpu(_join_filters->snapshot(), _output_columns, card_filter, device_id);
}

std::optional<flowcsd::espresso_v1222_key_first_read>
espresso_split_reader::choose_key_to_read_first(parquet_split_info const& split,
                                                std::vector<gpu_join_filter> const& candidates,
                                                join_filter_counts const& counted,
                                                int device_id) const
{
  auto const columns = _plan.columns.data_column_names();
  auto const first = filter_to_read_first(size_of_first_row_group(split.rg_slices.front(), columns),
                                          column_positions(candidates, columns),
                                          counted);
  if (!first) { return std::nullopt; }
  return read_key_first(candidates[*first], device_id);
}

}  // namespace sirius::op::scan
