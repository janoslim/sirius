/** Implementation of make_espresso_scan_plan. */
#include "op/scan/espresso_scan_plan.hpp"

#include "expression/ast/from_duckdb.hpp"
#include "expression/ast/node.hpp"
#include "log/logging.hpp"
#include "op/scan/parquet_gpu_ingestible.hpp"
#include "op/scan/scan_utils.hpp"

#include <duckdb/planner/expression/bound_conjunction_expression.hpp>
#include <duckdb/planner/filter/expression_filter.hpp>

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace sirius::op::scan {

namespace {

void refuse_columns_outside_the_file(parquet_ingestible_table_info const& table)
{
  if (table.has_requested_user_virtual_columns() || !table.partition_indices.empty()) {
    throw std::runtime_error(
      "[espresso_scan_plan] The Espresso card scan does not support virtual Parquet columns "
      "(filename, file_index, file_row_number) and hive partitions");
  }
}

bool engine_can_evaluate(duckdb::Expression const& condition)
{
  return duckdb::ExpressionFilter::IsOptionalExpression(condition) ||
         sirius::ast::from_duckdb(condition) != nullptr;
}

/// Add the parts of the conjunction @p condition that the engine can evaluate to @p result.
void push_evaluable_parts(duckdb::Expression const& condition,
                          duckdb::ProjectionIndex column,
                          duckdb::TableFilterSet& result)
{
  if (engine_can_evaluate(condition)) {
    result.PushFilter(column, duckdb::make_uniq<duckdb::ExpressionFilter>(condition.Copy()));
  } else if (condition.GetExpressionType() == duckdb::ExpressionType::CONJUNCTION_AND) {
    for (auto const& part : condition.Cast<duckdb::BoundConjunctionExpression>().GetChildren()) {
      push_evaluable_parts(*part, column, result);
    }
  }
}

/// Positions in column_ids that the conditions in @p filters read.
std::unordered_set<std::size_t> filtered_columns(duckdb::TableFilterSet const& filters)
{
  std::unordered_set<std::size_t> columns;
  for (auto const& entry : filters) {
    columns.insert(entry.GetIndex().GetIndex());
  }
  for (auto const& entry : filters.GetMultiColumnFilters()) {
    auto const& filter = duckdb::ExpressionFilter::GetExpressionFilter(*entry, "Espresso scan");
    for (auto const& index : filter.column_indexes) {
      columns.insert(index.GetIndex());
    }
  }
  return columns;
}

/// The scan's columns without the filter-only ones that no condition in @p kept reads.
scan_plan needed_columns(parquet_ingestible_table_info const& table,
                         duckdb::TableFilterSet const& kept)
{
  auto const outputs = std::min(table.projected_output_count, table.projection_ids.size());
  // The output columns come first; the columns after them serve the filter only.
  duckdb::vector<duckdb::idx_t> needed(table.projection_ids.begin(),
                                       table.projection_ids.begin() + outputs);
  auto const still_filtered = filtered_columns(kept);
  std::copy_if(table.projection_ids.begin() + outputs,
               table.projection_ids.end(),
               std::back_inserter(needed),
               [&](duckdb::idx_t column) { return still_filtered.contains(column); });
  // A scan without output still has to tell its number of rows, which takes one column.
  if (needed.empty() && !table.projection_ids.empty()) {
    needed.push_back(table.projection_ids.front());
  }
  return build_scan_plan(table.column_ids,
                         needed,
                         table.names,
                         table.returned_types,
                         table.projected_output_count,
                         /*partition_indices=*/{});
}

void log_division(flowcsd::translated_scan_filter const& filter, scan_plan const& columns)
{
  SIRIUS_LOG_INFO(
    "[espresso_scan_plan] The cards evaluate {} range(s), {} string condition(s), "
    "{} not-null test(s) and return {} column(s)",
    filter.for_device.number_ranges.size(),
    filter.for_device.string_matches.size(),
    filter.for_device.not_null_columns.size(),
    columns.data_columns.size());
  for (auto const& entry : filter.kept) {
    SIRIUS_LOG_INFO("[espresso_scan_plan] The GPU evaluates {}",
                    duckdb::ExpressionFilter::GetExpressionFilter(entry.Filter(), "Espresso scan")
                      .expr->ToString());
  }
  for (auto const& entry : filter.kept.GetMultiColumnFilters()) {
    SIRIUS_LOG_INFO(
      "[espresso_scan_plan] The GPU evaluates {}",
      duckdb::ExpressionFilter::GetExpressionFilter(*entry, "Espresso scan").expr->ToString());
  }
}

}  // namespace

espresso_scan_plan make_espresso_scan_plan(parquet_ingestible_table_info const& table,
                                           flowcsd::device_accepts_fn const& cards_accept)
{
  refuse_columns_outside_the_file(table);

  flowcsd::translated_scan_filter filter;
  if (table.table_filters) {
    filter = flowcsd::translate_scan_filter(
      *table.table_filters, table.column_ids, table.names, table.returned_types, cards_accept);
  }
  auto columns = needed_columns(table, filter.kept);
  log_division(filter, columns);

  auto kept = decompose_table_filters(
    filter.kept, table.column_ids, table.returned_types, columns.batch_position_by_column_id);
  return {.conditions = std::move(filter.for_device),
          .columns    = std::move(columns),
          .kept       = residual_filter(std::move(kept), {})};
}

duckdb::TableFilterSet conditions_for_the_engine(duckdb::TableFilterSet const& filters)
{
  duckdb::TableFilterSet result;
  for (auto const& entry : filters) {
    auto const& filter =
      duckdb::ExpressionFilter::GetExpressionFilter(entry.Filter(), "Espresso scan");
    push_evaluable_parts(*filter.expr, entry.GetIndex(), result);
  }
  // The planner refuses a condition over several columns that the engine cannot evaluate.
  for (auto const& entry : filters.GetMultiColumnFilters()) {
    result.PushMultiColumnFilter(
      duckdb::ExpressionFilter::GetExpressionFilter(*entry, "Espresso scan").Copy());
  }
  return result;
}

std::vector<std::string> output_column_names(scan_plan const& plan)
{
  std::vector<std::string> names;
  for (auto const& output : plan.output_layout) {
    names.push_back(plan.data_columns.at(output.idx).name);
  }
  return names;
}

}  // namespace sirius::op::scan
