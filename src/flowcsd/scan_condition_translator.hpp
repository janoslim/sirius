/**
 * Translate a scan's pushed-down DuckDB filter into row conditions a scan device can evaluate.
 *
 * Purpose: decide, per condition, whether the device gives exactly the SQL answer. Those conditions
 *          are translated; every other condition is returned as "kept". Pure functions: they know
 *          DuckDB expressions and Sirius types, but no card, session or file.
 * Exact  : comparisons and BETWEEN on integer, DATE, TIMESTAMP and DECIMAL(<=18) columns against
 *          a constant; IS NOT NULL; string =, <>, IN, NOT IN, LIKE, ILIKE, prefix, suffix, contains
 *          and their negations; OR of accepted strings of one column; AND of these.
 * Kept   : everything else, for example IS NULL, other ORs, conditions over two columns, string
 *          length, number <> and IN, unsigned 32/64-bit columns.
 * Hints  : DuckDB leaves `string IN (...)` in a filter above the scan and gives the scan an
 *          optional copy. No row that fails the copy can pass the plan, so it is translated like
 *          the rest; an untranslatable hint is dropped, because the filter above does its work.
 * Caller : evaluates only the kept conditions after the scan, so both a wrongly translated and a
 *          forgotten condition would give a wrong answer.
 */
#pragma once

#include "flowcsd/scan_row_conditions.hpp"
#include "helper/logical_type.hpp"

#include <duckdb/common/column_index.hpp>
#include <duckdb/common/vector.hpp>
#include <duckdb/planner/expression.hpp>
#include <duckdb/planner/table_filter_set.hpp>

#include <functional>
#include <string>

namespace sirius::flowcsd {

struct translated_scan_filter {
  scan_row_conditions for_device;
  /// Conditions the device cannot evaluate exactly, addressed like the input filter set.
  duckdb::TableFilterSet kept;
};

/// Whether the device has room for a string condition, which depends on its pattern memory.
using device_accepts_fn = std::function<bool(string_match_condition const&)>;

/// @p names and @p types are the table's columns; @p filters addresses them through @p column_ids.
[[nodiscard]] translated_scan_filter translate_scan_filter(
  duckdb::TableFilterSet const& filters,
  duckdb::vector<duckdb::ColumnIndex> const& column_ids,
  duckdb::vector<std::string> const& names,
  duckdb::vector<sirius::logical_type> const& types,
  device_accepts_fn const& device_accepts);

}  // namespace sirius::flowcsd
