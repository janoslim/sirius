/** Implementation of make_espresso_scan_plan. */
#include "op/scan/espresso_scan_plan.hpp"

#include "cudf/cudf_utils.hpp"
#include "expression/ast/from_duckdb.hpp"
#include "expression/ast/node.hpp"
#include "helper/numeric_narrowing.hpp"
#include "helper/type_conversions.hpp"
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

/// True for fixed-width column types that the SmartSSD cards can decode as a row-count carrier.
bool card_supports_fixed_width_carrier(sirius::logical_type const& type)
{
  switch (type.id()) {
    case sirius::type_id::TINYINT:
    case sirius::type_id::SMALLINT:
    case sirius::type_id::INTEGER:
    case sirius::type_id::BIGINT:
    case sirius::type_id::UTINYINT:
    case sirius::type_id::USMALLINT:
    case sirius::type_id::DATE:
    case sirius::type_id::TIMESTAMP: return true;
    case sirius::type_id::DECIMAL:
      return type.decimal_precision() <= sirius::logical_type::decimal_max_precision_int64;
    default: return false;
  }
}

/// Narrowest card-supported fixed-width column among @p candidates (`column_ids` indices).
std::optional<duckdb::idx_t> narrowest_fixed_width_carrier(
  parquet_ingestible_table_info const& table,
  std::vector<duckdb::idx_t> const& candidates)
{
  std::optional<duckdb::idx_t> best_column;
  std::size_t best_width = 0;
  for (duckdb::idx_t const c : candidates) {
    if (c >= table.column_ids.size() || table.column_ids[c].IsVirtualColumn()) { continue; }
    auto const primary_idx = table.column_ids[c].GetPrimaryIndex();
    if (primary_idx >= table.returned_types.size()) { continue; }
    auto const& type = table.returned_types[primary_idx];
    if (!card_supports_fixed_width_carrier(type) || !type.is_fixed_width()) { continue; }
    auto const width = type.fixed_width_byte_size();
    if (width > 0 && (!best_column || width < best_width)) {
      best_column = c;
      best_width  = width;
    }
  }
  return best_column;
}

/// Prefer a fixed-width numeric column that the card already reads for a filter (`projection_ids`),
/// avoiding an extra SSD column read; if all filtered columns are strings, pick the narrowest
/// fixed-width numeric column in `column_ids`, falling back to `projection_ids.front()`.
std::optional<duckdb::idx_t> choose_row_count_carrier_column(
  parquet_ingestible_table_info const& table)
{
  std::vector<duckdb::idx_t> const projected(table.projection_ids.begin(),
                                             table.projection_ids.end());
  if (auto const already_filtered = narrowest_fixed_width_carrier(table, projected)) {
    return already_filtered;
  }

  std::vector<duckdb::idx_t> all_columns(table.column_ids.size());
  for (std::size_t c = 0; c < table.column_ids.size(); ++c) {
    all_columns[c] = static_cast<duckdb::idx_t>(c);
  }
  if (auto const schema_numeric = narrowest_fixed_width_carrier(table, all_columns)) {
    return schema_numeric;
  }
  if (!table.projection_ids.empty()) { return table.projection_ids.front(); }
  if (!table.column_ids.empty()) { return duckdb::idx_t{0}; }
  return std::nullopt;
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
  // A scan without output (e.g. COUNT(*)) still needs one carrier column for its row count; prefer
  // the narrowest card-supported fixed-width numeric column over a wide filtered VARCHAR column.
  if (needed.empty()) {
    if (auto const carrier = choose_row_count_carrier_column(table)) {
      needed.push_back(*carrier);
    }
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

  std::vector<cudf::data_type> data_column_physical_types;
  if (!table.planned_output_physical_types.empty() &&
      table.planned_output_physical_types.size() == columns.output_layout.size()) {
    for (std::size_t out_idx = 0; out_idx < columns.output_layout.size(); ++out_idx) {
      auto const& entry = columns.output_layout[out_idx];
      if (entry.source != scan_plan::output_entry::DATA || entry.idx >= columns.data_columns.size()) {
        continue;
      }
      auto const planned = table.planned_output_physical_types[out_idx];
      if (planned.id() != cudf::type_id::INT32 && planned.id() != cudf::type_id::DECIMAL32) {
        continue;
      }
      auto const primary_idx = columns.data_columns[entry.idx].primary_idx;
      auto const native = sirius::require_cudf_type(table.returned_types.at(primary_idx));
      if (!sirius::can_narrow_to(native, planned)) { continue; }

      // The cards label raw values without converting them. EMPTY preserves the selected
      // file's own type (including its decimal scale) for every other column.
      if (data_column_physical_types.empty()) {
        data_column_physical_types.resize(columns.data_columns.size(),
                                          cudf::data_type{cudf::type_id::EMPTY});
      }
      data_column_physical_types[entry.idx] = planned;
    }
  }

  auto kept = decompose_table_filters(
    filter.kept, table.column_ids, table.returned_types, columns.batch_position_by_column_id);
  return {.conditions                 = std::move(filter.for_device),
          .columns                    = std::move(columns),
          .data_column_physical_types = std::move(data_column_physical_types),
          .kept                       = residual_filter(std::move(kept), {})};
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
