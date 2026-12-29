/**
 * The join filters that the SmartSSD cards apply themselves.
 *
 * Purpose: after a join has read its build side, it makes a Bloom filter over the keys and
 *          publishes it for the scan of the other side. The cards then drop most rows without a
 *          partner before they send anything. Published filters live until the query ends.
 * Input  : build-side key columns, and the scan column that has to match them.
 * Output : for each scan at most one filter, because a card tests one per request.
 */
#pragma once

#include <cudf/column/column_view.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda/stream>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace sirius::flowcsd {

/// The filter has a fixed size of 1 MiB, so it lets more rows pass the more keys it holds. With 1.5
/// million keys 8% of the rows without a partner pass, with 3 million a third [calculated from the
/// four bits that the cards' hash sets per key].
constexpr std::uint64_t ESPRESSO_V1222_MAX_BLOOM_BUILD_KEYS = 1'500'000ULL;

struct published_espresso_join_filter {
  std::uint64_t publication_id   = 0;  // names the image, so that the cards load it only once
  std::uint64_t valid_build_keys = 0;
  std::shared_ptr<rmm::device_buffer> jf_bloom_1mib;  // the filter in GPU memory
  // Sirius's own GPU filter over the same keys, or null: it has nothing to add to this one.
  std::shared_ptr<void const> same_keys_on_gpu;
};

/**
 * Build the filter, or return null if there is no build key, if there are more than
 * @p max_bloom_keys, or if the cards cannot hash their type. Not published yet: callers register it
 * only after stream.sync() and their cancellation checks.
 */
[[nodiscard]] std::shared_ptr<published_espresso_join_filter> build_espresso_join_filter(
  cudf::column_view const& build_key_col,
  std::uint64_t valid_build_keys,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr,
  std::uint64_t max_bloom_keys = ESPRESSO_V1222_MAX_BLOOM_BUILD_KEYS);

/** Registry key of the join filter on output column @p output_ordinal of the scan that owns
 * @p dynamic_filter_set. A filter is published for one scan column only, never for a table. */
[[nodiscard]] std::string espresso_join_filter_key(void const* dynamic_filter_set,
                                                   std::size_t output_ordinal);

using espresso_join_filter_entry =
  std::pair<std::string, std::shared_ptr<published_espresso_join_filter>>;

/** Atomically publish already-synchronized filters, each under its registry key. */
void register_espresso_join_filters(std::vector<espresso_join_filter_entry> const& entries);

/** A published Bloom filter and the probe column it tests. */
struct espresso_v1222_probe_filter {
  std::string probe_column;
  std::shared_ptr<published_espresso_join_filter> bloom;
};

/** The Bloom filter published for one scan: for the owner of @p dynamic_filter_set, on one of its
 * @p output_columns (names by output ordinal). Of several, the one with the fewest build keys.
 * Filters published for other scans are never returned. */
[[nodiscard]] std::optional<espresso_v1222_probe_filter> find_espresso_join_filter(
  void const* dynamic_filter_set, std::vector<std::string> const& output_columns);

void clear_espresso_join_filters() noexcept;

}  // namespace sirius::flowcsd
