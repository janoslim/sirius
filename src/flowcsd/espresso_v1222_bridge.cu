/**
 * Implementation of the Sirius -> Espresso v1222 Option A bridge and JF_HASH v1 Bloom builder.
 *
 * Purpose: Reuse espresso::v1222::build_jf_bloom_filter_async from espresso/runtime_v1222 so
 *          Bloom filters published by Sirius's dynamic_filter_publisher match the SmartSSD
 *          M = 1 hardware bit-for-bit, manage adaptive Mode 1 / Mode 2 descriptors, and enforce
 *          fail-closed scan dispatch behind ESPRESSO_V1222_RUNTIME.
 * Input  : Build-key cudf::column_view, target_key, ESPRESSO_V1222_RUNTIME, CUDA stream.
 * Output : Published 1 MiB JF_HASH v1 bitsets (Mode 1) or Mode 2 metadata descriptors.
 * Build  : Compiled into sirius_objects via src/flowcsd/CMakeLists.txt on mango inside Slurm.
 */
#include "espresso_v1222/like_program.hpp"
#include "espresso_v1222/microbatch_column_builder.hpp"
#include "flowcsd/espresso_v1222_bridge.hpp"

#include <cudf/types.hpp>

#include <atomic>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace sirius::flowcsd {

namespace {

std::mutex g_registry_mutex;
std::atomic<std::uint64_t> g_next_publication_id{1};
std::unordered_map<std::string, std::shared_ptr<published_espresso_join_filter>> g_filter_registry;
espresso_v1222_scan_dispatcher_fn g_scan_dispatcher;

bool key_type_supported_for_jf_bloom(cudf::type_id id) noexcept
{
  // Keep in sync with build_jf_bloom_filter_async so unsupported key types choose Mode 2.
  return id == cudf::type_id::INT32 || id == cudf::type_id::UINT32 || id == cudf::type_id::INT64 ||
         id == cudf::type_id::UINT64 || id == cudf::type_id::TIMESTAMP_DAYS ||
         id == cudf::type_id::TIMESTAMP_MICROSECONDS || id == cudf::type_id::DECIMAL32 ||
         id == cudf::type_id::DECIMAL64;
}

}  // namespace

espresso_join_filter_mode choose_espresso_join_filter_mode(std::uint64_t valid_build_keys,
                                                           std::uint64_t max_bloom_keys) noexcept
{
  if (valid_build_keys == 0ULL) { return espresso_join_filter_mode::NONE; }
  if (valid_build_keys <= max_bloom_keys) { return espresso_join_filter_mode::BLOOM_ONE_PASS; }
  return espresso_join_filter_mode::KEY_FIRST_BITMAP_TWO_PASS;
}

std::shared_ptr<published_espresso_join_filter> build_espresso_join_filter(
  cudf::column_view const& build_key_col,
  std::uint32_t build_key_ordinal,
  std::uint64_t build_rows,
  std::uint64_t valid_build_keys,
  int device_id,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr,
  std::uint64_t max_bloom_keys)
{
  auto entry               = std::make_shared<published_espresso_join_filter>();
  entry->publication_id    = g_next_publication_id.fetch_add(1, std::memory_order_relaxed);
  entry->build_rows        = build_rows;
  entry->valid_build_keys  = valid_build_keys;
  entry->build_key_ordinal = build_key_ordinal;
  entry->device_id         = device_id;
  entry->mode              = choose_espresso_join_filter_mode(valid_build_keys, max_bloom_keys);

  // Switch unsupported key families (e.g., wide DECIMAL128 / STRING) cleanly to Mode 2 bitmap.
  if (entry->mode == espresso_join_filter_mode::BLOOM_ONE_PASS &&
      !key_type_supported_for_jf_bloom(build_key_col.type().id())) {
    entry->mode = espresso_join_filter_mode::KEY_FIRST_BITMAP_TWO_PASS;
  }

  if (entry->mode == espresso_join_filter_mode::BLOOM_ONE_PASS) {
    auto bloom = std::make_shared<rmm::device_buffer>(ESPRESSO_V1222_BLOOM_BYTES, stream, mr);
    espresso::v1222::build_jf_bloom_filter_async(
      build_key_col,
      static_cast<std::uint64_t*>(bloom->data()),
      espresso::v1222::BloomPartitionMode::BLOOM_PART_1MIB,
      0u,
      0u,
      stream.get(),
      true);
    entry->jf_bloom_1mib = std::move(bloom);
  }
  return entry;
}

std::string espresso_join_filter_key(void const* dynamic_filter_set, std::size_t output_ordinal)
{
  return std::to_string(reinterpret_cast<std::uintptr_t>(dynamic_filter_set)) + ":" +
         std::to_string(output_ordinal);
}

void register_espresso_join_filters(
  std::vector<std::pair<std::string, std::shared_ptr<published_espresso_join_filter>>> const&
    entries)
{
  if (entries.empty()) { return; }
  std::lock_guard<std::mutex> lock(g_registry_mutex);
  for (auto const& [target_key, entry] : entries) {
    g_filter_registry[target_key] = entry;
  }
}

std::optional<espresso_v1222_probe_filter> find_espresso_join_filter(
  void const* dynamic_filter_set, std::vector<std::string> const& output_columns)
{
  std::optional<espresso_v1222_probe_filter> best;
  std::lock_guard<std::mutex> lock(g_registry_mutex);
  for (std::size_t ordinal = 0; ordinal < output_columns.size(); ++ordinal) {
    auto const it = g_filter_registry.find(espresso_join_filter_key(dynamic_filter_set, ordinal));
    if (it == g_filter_registry.end() ||
        it->second->mode != espresso_join_filter_mode::BLOOM_ONE_PASS) {
      continue;
    }
    if (!best || it->second->valid_build_keys < best->bloom->valid_build_keys) {
      best = {output_columns[ordinal], it->second};
    }
  }
  return best;
}

bool espresso_cards_accept(string_match_condition const& condition)
{
  return espresso::v1222::card_supports_string_predicate({.like_patterns = condition.like_patterns,
                                                          .negate        = condition.negate,
                                                          .fold_case     = condition.fold_case});
}

void clear_espresso_join_filters() noexcept
{
  std::lock_guard<std::mutex> lock(g_registry_mutex);
  g_filter_registry.clear();
}

void register_espresso_v1222_scan_dispatcher(espresso_v1222_scan_dispatcher_fn dispatcher)
{
  std::lock_guard<std::mutex> lock(g_registry_mutex);
  g_scan_dispatcher = std::move(dispatcher);
}

std::unique_ptr<cudf::table> dispatch_espresso_v1222_scan(
  espresso_v1222_scan_request const& request,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  espresso_v1222_scan_dispatcher_fn dispatcher;
  {
    std::lock_guard<std::mutex> lock(g_registry_mutex);
    dispatcher = g_scan_dispatcher;
  }
  if (!dispatcher) {
    throw std::runtime_error(
      "[espresso_v1222_bridge] ESPRESSO_V1222_RUNTIME=1 is set but no M = 1 card session "
      "dispatcher is registered (fail-closed; refusing silent libcudf fallback)");
  }
  return dispatcher(request, stream, mr);
}

}  // namespace sirius::flowcsd
