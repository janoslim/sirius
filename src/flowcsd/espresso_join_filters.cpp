/** Implementation of the join filters for the cards: how to build, publish and find them. */
#include "flowcsd/espresso_join_filters.hpp"

#include "espresso_v1222/bloom_filter_builder.hpp"

#include <atomic>
#include <mutex>
#include <unordered_map>

namespace sirius::flowcsd {

namespace {

std::mutex g_registry_mutex;
std::unordered_map<std::string, std::shared_ptr<published_espresso_join_filter>> g_filter_registry;
std::atomic<std::uint64_t> g_next_publication_id{1};

}  // namespace

std::shared_ptr<published_espresso_join_filter> build_espresso_join_filter(
  cudf::column_view const& build_key_col,
  std::uint64_t valid_build_keys,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr,
  std::uint64_t max_bloom_keys)
{
  if (valid_build_keys == 0 || valid_build_keys > max_bloom_keys ||
      !espresso::v1222::can_build_jf_bloom_filter(build_key_col.type())) {
    return nullptr;
  }
  auto entry              = std::make_shared<published_espresso_join_filter>();
  entry->publication_id   = g_next_publication_id.fetch_add(1, std::memory_order_relaxed);
  entry->valid_build_keys = valid_build_keys;
  entry->jf_bloom_1mib =
    std::make_shared<rmm::device_buffer>(espresso::v1222::BLOOM_FILTER_BYTES, stream, mr);
  espresso::v1222::build_jf_bloom_filter_async(
    build_key_col, static_cast<std::uint64_t*>(entry->jf_bloom_1mib->data()), stream.get());
  return entry;
}

std::string espresso_join_filter_key(void const* dynamic_filter_set, std::size_t output_ordinal)
{
  return std::to_string(reinterpret_cast<std::uintptr_t>(dynamic_filter_set)) + ":" +
         std::to_string(output_ordinal);
}

void register_espresso_join_filters(std::vector<espresso_join_filter_entry> const& entries)
{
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
    if (it == g_filter_registry.end()) { continue; }
    if (!best || it->second->valid_build_keys < best->bloom->valid_build_keys) {
      best = {output_columns[ordinal], it->second};
    }
  }
  return best;
}

void clear_espresso_join_filters() noexcept
{
  std::lock_guard<std::mutex> lock(g_registry_mutex);
  g_filter_registry.clear();
}

}  // namespace sirius::flowcsd
