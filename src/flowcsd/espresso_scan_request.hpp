/**
 * What the engine asks the SmartSSD cards for, and the one function that answers it.
 *
 * Purpose: keep the engine and the card runtime apart. The engine fills an
 *          espresso_v1222_scan_request and calls dispatch_espresso_v1222_scan. Whoever can execute
 *          scans registers itself: EspressoScanService with real cards, a double in the tests.
 */
#pragma once

#include "flowcsd/espresso_join_filters.hpp"
#include "flowcsd/scan_row_conditions.hpp"

#include <cudf/column/column.hpp>
#include <cudf/table/table.hpp>

#include <rmm/resource_ref.hpp>

#include <cuda/stream>

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace sirius::flowcsd {

struct espresso_v1222_file_slice {
  std::string file_path;
  std::vector<std::uint32_t> row_group_indices;  // empty = all row groups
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
  // Called once per row group with its rows that passed the cards' conditions. Returns one BOOL8
  // value per row, never NULL.
  std::function<std::unique_ptr<cudf::column>(
    cudf::table_view const& keys, ::cuda::stream_ref stream, rmm::device_async_resource_ref mr)>
    rows_to_keep;
};

struct espresso_v1222_scan_request {
  std::vector<espresso_v1222_file_slice> file_slices;
  std::vector<std::string> projected_columns;  // empty = all columns
  espresso_v1222_row_filter row_filter;
  std::optional<espresso_v1222_key_first_read> key_first;  // empty = all columns at once
};

/** Returns the projected columns of the rows that pass everything in the request, or throws. */
using espresso_v1222_scan_dispatcher_fn =
  std::function<std::unique_ptr<cudf::table>(espresso_v1222_scan_request const& request,
                                             ::cuda::stream_ref stream,
                                             rmm::device_async_resource_ref mr)>;

/** Set the function that executes scans; an empty function removes it. */
void register_espresso_v1222_scan_dispatcher(espresso_v1222_scan_dispatcher_fn dispatcher);

/** Execute a scan with the registered function. Throws if there is none: reading the files without
 * the cards instead would hide that. */
[[nodiscard]] std::unique_ptr<cudf::table> dispatch_espresso_v1222_scan(
  espresso_v1222_scan_request const& request,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr);

}  // namespace sirius::flowcsd
