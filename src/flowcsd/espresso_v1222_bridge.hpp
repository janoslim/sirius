/**
 * Bridge between Sirius (branch espresso-v1222-ki3) and the Espresso v1222 Option A runtime.
 *
 * Purpose: Gate the three our-path hooks (async pipeline execution without per-operator
 *          stream.sync(), single-partition BUILD_PROBE probe-side CONCAT passthrough, and
 *          dynamic-filter publication of 1 MiB JF_HASH v1 Bloom or windowed key-first bitmap
 *          two-pass mode) on a single explicit switch (ESPRESSO_V1222_RUNTIME) with fail-closed
 *          behavior and zero effect on unmodified official Sirius baseline builds. The engine only
 *          knows this header: it fills an espresso_v1222_scan_request and calls
 *          dispatch_espresso_v1222_scan; EspressoScanService registers itself as the dispatcher.
 * Input  : Environment variable ESPRESSO_V1222_RUNTIME and dynamic-filter build key columns.
 * Output : Mode flags, published join-filter registry entries, and fail-closed scan dispatch.
 * Build  : Compiled into sirius_objects via src/flowcsd/CMakeLists.txt on mango inside Slurm.
 */
#pragma once

#include "flowcsd/espresso_settings.hpp"  // espresso_v1222_enabled()
#include "flowcsd/scan_row_conditions.hpp"

#include <cudf/column/column_view.hpp>
#include <cudf/table/table.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda/stream>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace sirius::flowcsd {

constexpr std::uint64_t ESPRESSO_V1222_MAX_BLOOM_BUILD_KEYS = 1'500'000ULL;
constexpr std::size_t ESPRESSO_V1222_BLOOM_BYTES = 1024ULL * 1024ULL;  // 1 MiB JF_HASH v1

enum class espresso_join_filter_mode : std::uint8_t {
  NONE                      = 0,
  BLOOM_ONE_PASS            = 1,
  KEY_FIRST_BITMAP_TWO_PASS = 2,
};

struct published_espresso_join_filter {
  std::uint64_t publication_id    = 0;  // monotonic ID preventing pointer-reuse ABA collisions
  espresso_join_filter_mode mode  = espresso_join_filter_mode::NONE;
  std::uint64_t build_rows        = 0;
  std::uint64_t valid_build_keys  = 0;
  std::uint32_t build_key_ordinal = 0;
  int device_id                   = -1;
  // Populated strictly when mode == BLOOM_ONE_PASS (1 MiB JF_HASH v1 bitset in GPU memory).
  std::shared_ptr<rmm::device_buffer> jf_bloom_1mib;
};

/** Select BLOOM_ONE_PASS (<= max_bloom_keys) or KEY_FIRST_BITMAP_TWO_PASS (> max_bloom_keys). */
[[nodiscard]] espresso_join_filter_mode choose_espresso_join_filter_mode(
  std::uint64_t valid_build_keys,
  std::uint64_t max_bloom_keys = ESPRESSO_V1222_MAX_BLOOM_BUILD_KEYS) noexcept;

/**
 * Build a 1 MiB JF_HASH v1 Bloom filter (Mode 1) or a Mode 2 descriptor WITHOUT publishing it
 * globally yet, so callers register it only after stream.sync() and cancellation checks pass.
 */
[[nodiscard]] std::shared_ptr<published_espresso_join_filter> build_espresso_join_filter(
  cudf::column_view const& build_key_col,
  std::uint32_t build_key_ordinal,
  std::uint64_t build_rows,
  std::uint64_t valid_build_keys,
  int device_id,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr,
  std::uint64_t max_bloom_keys = ESPRESSO_V1222_MAX_BLOOM_BUILD_KEYS);

/** Registry key of the join filter on output column @p output_ordinal of the scan that owns
 * @p dynamic_filter_set. A filter is published for one scan column only, never for a table. */
[[nodiscard]] std::string espresso_join_filter_key(void const* dynamic_filter_set,
                                                   std::size_t output_ordinal);

/** Atomically publish already-synchronized filters into the active query registry. */
void register_espresso_join_filters(
  std::vector<std::pair<std::string, std::shared_ptr<published_espresso_join_filter>>> const&
    entries);

/** A published Bloom filter and the probe column it tests. Its mode is always BLOOM_ONE_PASS. */
struct espresso_v1222_probe_filter {
  std::string probe_column;
  std::shared_ptr<published_espresso_join_filter> bloom;
};

/** The Bloom filter published for one scan: for the owner of @p dynamic_filter_set, on one of its
 * @p output_columns (names by output ordinal). Of several, the one with the fewest build keys,
 * because the card tests one per scan. Filters published for other scans are never returned; nor
 * are Mode 2 descriptors, so a large join scans without a join filter. */
[[nodiscard]] std::optional<espresso_v1222_probe_filter> find_espresso_join_filter(
  void const* dynamic_filter_set, std::vector<std::string> const& output_columns);

void clear_espresso_join_filters() noexcept;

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

struct espresso_v1222_scan_request {
  std::vector<espresso_v1222_file_slice> file_slices;
  std::vector<std::string> projected_columns;  // empty = all columns
  espresso_v1222_row_filter row_filter;
};

/** Returns the projected columns of exactly the rows that pass all conditions (and the Bloom
 * filter), or throws. */
using espresso_v1222_scan_dispatcher_fn =
  std::function<std::unique_ptr<cudf::table>(espresso_v1222_scan_request const& request,
                                             ::cuda::stream_ref stream,
                                             rmm::device_async_resource_ref mr)>;

/** Set the function that executes scans; an empty function removes it. */
void register_espresso_v1222_scan_dispatcher(espresso_v1222_scan_dispatcher_fn dispatcher);

/** Fail-closed dispatch when ESPRESSO_V1222_RUNTIME=1; throws if no M = 1 session is registered. */
[[nodiscard]] std::unique_ptr<cudf::table> dispatch_espresso_v1222_scan(
  espresso_v1222_scan_request const& request,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr);

}  // namespace sirius::flowcsd
