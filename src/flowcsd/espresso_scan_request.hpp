/**
 * What the engine asks the SmartSSD cards for, and the one function that starts a scan on them.
 *
 * Purpose: keep the engine and the card runtime apart. The engine fills an
 *          espresso_v1222_scan_request, opens an espresso_v1222_scan_flow with it, submits files
 * and takes rows. Whoever can execute scans registers itself: EspressoScanService with real cards,
 * a double in the tests.
 */
#pragma once

#include "flowcsd/espresso_join_filters.hpp"
#include "flowcsd/scan_row_conditions.hpp"

#include <cudf/column/column.hpp>
#include <cudf/table/table.hpp>

#include <rmm/resource_ref.hpp>

#include <cuda/stream>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace sirius::flowcsd {

struct espresso_v1222_file_slice {
  std::string file_path;
  std::vector<std::uint32_t> row_group_indices;  // ascending, at least one
};

/** Which rows a scan has to return; all parts are joined with AND. */
struct espresso_v1222_row_filter {
  scan_row_conditions conditions;
  /// A Bloom filter also lets some wrong rows pass, so the join still has to test the key.
  std::optional<espresso_v1222_probe_filter> join_filter;
};

/** Whether the cards can evaluate a string condition (the size of their pattern memory). */
[[nodiscard]] bool espresso_cards_accept(string_match_condition const& condition);

/** Asks the cards for some columns first, and for the others only in the rows that the GPU keeps.
 */
struct espresso_v1222_key_first_read {
  std::vector<std::string> key_columns;  // some of the projected columns, but not all
  // Called once per arrived key batch with the rows that passed the cards' conditions. Returns one
  // BOOL8 value per row, never NULL.
  std::function<std::unique_ptr<cudf::column>(
    cudf::table_view const& keys, ::cuda::stream_ref stream, rmm::device_async_resource_ref mr)>
    rows_to_keep;
  // Non-key output columns chosen by the physical bottleneck planner to accompany `key_columns` in
  // step 1. Empty vector means accompany none; nullopt uses the runtime standalone default.
  std::optional<std::vector<std::string>> extra_first_columns{};
};

/** What a scan wants from each of its row groups. */
struct espresso_v1222_scan_request {
  std::vector<std::string> projected_columns;  // empty = all columns
  espresso_v1222_row_filter row_filter;
  std::optional<espresso_v1222_key_first_read> key_first;  // empty = all columns at once
  std::vector<cudf::data_type> override_output_types;      // optional 1-to-1 with projected_columns
};

/** Rows of whole row groups. */
struct espresso_v1222_scan_batch {
  std::unique_ptr<cudf::table> rows;  // the projected columns; may have no row
  // Where the rows come from, and the row groups of which no row has passed. Every row group that
  // the cards read is finished once. The numbers count the row groups of all files in the order of
  // submit().
  std::vector<std::size_t> finished_row_groups;
};

/**
 * One scan that is going on. The cards read ahead of the engine and stop when their results wait
 * for it. Destroying the flow ends the scan at any point. Not for several threads at a time.
 */
class espresso_v1222_scan_flow {
 public:
  virtual ~espresso_v1222_scan_flow() = default;

  /** Adds files, at least one, and returns how many row groups of each the cards will read: the
   * file footers can rule some out. After an exception none is added. */
  [[nodiscard]] virtual std::vector<std::uint32_t> submit(
    std::vector<espresso_v1222_file_slice> const& files) = 0;

  /**
   * Waits for the next row groups, from whichever cards send them first. Finishes at least one and
   * at most @p max_row_groups, and no more than are needed for about @p target_bytes of rows.
   * There must be one left. After an exception all that take() has not returned are still there.
   */
  [[nodiscard]] virtual espresso_v1222_scan_batch take(std::size_t max_row_groups,
                                                       std::size_t target_bytes,
                                                       ::cuda::stream_ref stream,
                                                       rmm::device_async_resource_ref mr) = 0;
};

/** Starts a scan. The memory resource serves the scan itself and must outlive it. */
using espresso_v1222_scan_opener_fn = std::function<std::unique_ptr<espresso_v1222_scan_flow>(
  espresso_v1222_scan_request const& request, rmm::device_async_resource_ref mr)>;

/** Set the function that starts scans; an empty function removes it. */
void register_espresso_v1222_scan_opener(espresso_v1222_scan_opener_fn opener);

/** Start a scan with the registered function. Throws if there is none: reading the files without
 * the cards instead would hide that. */
[[nodiscard]] std::unique_ptr<espresso_v1222_scan_flow> open_espresso_v1222_scan(
  espresso_v1222_scan_request const& request, rmm::device_async_resource_ref mr);

}  // namespace sirius::flowcsd
