/** Implementation of the key test with Sirius's join filters. */
#include "op/scan/espresso_gpu_join_filters.hpp"

#include <cudf/aggregation.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/reduction.hpp>
#include <cudf/scalar/scalar.hpp>

#include <cstdint>
#include <utility>

namespace sirius::op::scan {

namespace {

/// One BOOL8 value per key: whether @p filter keeps the row. Null: the filter cannot read this key
/// type and keeps every row.
std::unique_ptr<cudf::column> mask_of(gpu_join_filter const& filter,
                                      cudf::column_view const& keys,
                                      int device_id,
                                      ::cuda::stream_ref stream,
                                      rmm::device_async_resource_ref mr)
{
  auto const& test = dynamic_cast<sirius::op::sirius_mask_applicable const&>(*filter.filter);
  return test.compute_mask(keys, device_id, stream, mr);
}

std::uint64_t count_true(cudf::column_view const& mask,
                         ::cuda::stream_ref stream,
                         rmm::device_async_resource_ref mr)
{
  auto const sum = cudf::reduce(mask,
                                *cudf::make_sum_aggregation<cudf::reduce_aggregation>(),
                                cudf::data_type{cudf::type_id::INT64},
                                stream,
                                mr);
  return static_cast<std::uint64_t>(
    static_cast<cudf::numeric_scalar<std::int64_t> const&>(*sum).value(stream));
}

}  // namespace

std::vector<gpu_join_filter> join_filters_on_gpu(
  sirius::op::dynamic_filter_snapshot const& published,
  std::vector<std::string> const& output_columns,
  std::optional<flowcsd::espresso_v1222_probe_filter> const& card_filter,
  int device_id)
{
  std::vector<gpu_join_filter> filters;
  for (auto const& [column_index, filter] : published.entries()) {
    bool const tests_rows =
      dynamic_cast<sirius::op::sirius_mask_applicable const*>(filter.get()) != nullptr;
    bool const same_as_card = card_filter && card_filter->bloom->same_keys_on_gpu == filter;
    if (!tests_rows || same_as_card || !filter->is_available_on_device(device_id)) { continue; }
    filters.push_back({output_columns.at(column_index), filter});
  }
  return filters;
}

join_filter_counts count_kept_rows(std::vector<gpu_join_filter> const& filters,
                                   std::vector<std::size_t> const& filter_columns,
                                   cudf::table_view const& rows,
                                   std::size_t row_groups,
                                   int device_id,
                                   ::cuda::stream_ref stream,
                                   rmm::device_async_resource_ref mr)
{
  auto const row_count = static_cast<std::uint64_t>(rows.num_rows());
  join_filter_counts counts{.row_groups = row_groups, .rows = row_count};
  for (std::size_t f = 0; f < filters.size(); ++f) {
    auto const keys       = rows.column(static_cast<cudf::size_type>(filter_columns[f]));
    auto const mask       = mask_of(filters[f], keys, device_id, stream, mr);
    std::uint64_t const k = mask && row_count > 0 ? count_true(*mask, stream, mr) : row_count;
    counts.kept_by_each.push_back(k);
    counts.active_row_groups_by_each.push_back(k > 0 ? row_groups : 0);
  }
  return counts;
}

join_filter_counts join_filter_counter::counts_of(std::vector<gpu_join_filter> const& filters)
{
  std::lock_guard const lock(_mutex);
  if (_filters != filters) {
    _filters = filters;
    _counts  = {.kept_by_each              = std::vector<std::uint64_t>(filters.size(), 0),
                .active_row_groups_by_each = std::vector<std::size_t>(filters.size(), 0)};
  }
  return _counts;
}

void join_filter_counter::add(std::vector<gpu_join_filter> const& filters,
                              join_filter_counts const& counts)
{
  std::lock_guard const lock(_mutex);
  if (_filters != filters) { return; }
  _counts.row_groups += counts.row_groups;
  _counts.rows += counts.rows;
  for (std::size_t f = 0; f < counts.kept_by_each.size(); ++f) {
    _counts.kept_by_each[f] += counts.kept_by_each[f];
    if (f < counts.active_row_groups_by_each.size() &&
        f < _counts.active_row_groups_by_each.size()) {
      _counts.active_row_groups_by_each[f] += counts.active_row_groups_by_each[f];
    }
  }
}

flowcsd::espresso_v1222_key_first_read read_key_first(gpu_join_filter filter, int device_id)
{
  std::vector<std::string> const key_columns{filter.column};
  // The function owns the filter, so it lives as long as the cards' runtime may call it.
  auto rows_to_keep = [filter = std::move(filter), device_id](cudf::table_view const& keys,
                                                              ::cuda::stream_ref stream,
                                                              rmm::device_async_resource_ref mr) {
    if (auto mask = mask_of(filter, keys.column(0), device_id, stream, mr)) { return mask; }
    cudf::numeric_scalar<bool> const yes(true, true, stream, mr);
    return cudf::make_column_from_scalar(yes, keys.num_rows(), stream, mr);
  };
  return {.key_columns = key_columns, .rows_to_keep = std::move(rows_to_keep)};
}

}  // namespace sirius::op::scan
