/** Implementation of espresso_split_reader. */
#include "op/scan/espresso_split_reader.hpp"

#include "expression_evaluator/expression_evaluator.hpp"
#include "expression_evaluator/query_caches.hpp"
#include "flowcsd/espresso_settings.hpp"

#include <stdexcept>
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
  std::vector<flowcsd::espresso_v1222_file_slice> files,
  ::cuda::stream_ref stream,
  cucascade::memory::memory_space const& mem_space,
  bool like_swar_fastpath,
  std::shared_ptr<expression_query_caches const> expression_caches,
  expression_query_policy policy) const
{
  ::cuda::mr::device_resource_ref const mr(mem_space.get_default_allocator());

  // Step 1.
  flowcsd::espresso_v1222_scan_request request{
    .file_slices       = std::move(files),
    .projected_columns = _plan.columns.data_column_names(),
    .row_filter        = {
             .conditions  = _plan.conditions,
             .join_filter = flowcsd::find_espresso_join_filter(_join_filters.get(), _output_columns)}};
  owning_table_view rows{flowcsd::dispatch_espresso_v1222_scan(request, stream, mr)};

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

}  // namespace sirius::op::scan
