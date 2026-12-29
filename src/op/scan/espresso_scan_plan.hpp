/**
 * What one Parquet scan asks from the SmartSSD cards and what the engine still does with the
 * answer.
 *
 * Purpose: divide the work of a scan once, before it starts: conditions that the cards evaluate
 *          exactly go to the cards; the engine evaluates the rest, and only the columns that the
 *          output or a remaining condition needs travel from the cards to the GPU.
 * Input  : the scan's bind information (columns, output, pushed-down filter).
 * Output : espresso_scan_plan. It depends on no card, session or file.
 */
#pragma once

#include "flowcsd/scan_condition_translator.hpp"
#include "flowcsd/scan_row_conditions.hpp"
#include "op/scan/scan_filter_analysis.hpp"
#include "op/scan/scan_plan.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace sirius::op::scan {

class parquet_ingestible_table_info;

/// Limits of one split, that is, of one scan request to the cards. Eight cards with two result
/// slots each can hold 16 row groups at a time, so more would only wait. The second limit is the
/// estimated GPU memory for decoding the split; it keeps the tables that one task holds small.
constexpr std::size_t ESPRESSO_MAX_ROW_GROUPS_PER_SPLIT    = 16;
constexpr std::size_t ESPRESSO_MAX_WORKING_BYTES_PER_SPLIT = 256ULL << 20;

struct espresso_scan_plan {
  /// The cards return only rows that pass all of these.
  flowcsd::scan_row_conditions conditions;
  /// The columns that the cards return, and the scan output made of them.
  scan_plan columns;
  /// The conditions left for the engine, over `columns`. Empty: the rows are final.
  residual_filter kept;
};

/// Throws when the scan needs something that is not a column of the file (file names, hive
/// partitions).
[[nodiscard]] espresso_scan_plan make_espresso_scan_plan(
  parquet_ingestible_table_info const& table, flowcsd::device_accepts_fn const& cards_accept);

/// @p filters without the conditions that the engine has no expression for, such as ILIKE.
[[nodiscard]] duckdb::TableFilterSet conditions_for_the_engine(
  duckdb::TableFilterSet const& filters);

/// Column names by output ordinal, the numbering that join filters are published under.
[[nodiscard]] std::vector<std::string> output_column_names(scan_plan const& plan);

}  // namespace sirius::op::scan
