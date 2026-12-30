/** Implementation of the way from the engine to whoever executes scans on the cards. */
#include "flowcsd/espresso_scan_request.hpp"

#include "espresso_v1222/like_program.hpp"

#include <mutex>
#include <stdexcept>
#include <utility>

namespace sirius::flowcsd {

namespace {

std::mutex g_opener_mutex;
espresso_v1222_scan_opener_fn g_scan_opener;

}  // namespace

bool espresso_cards_accept(string_match_condition const& condition)
{
  return espresso::v1222::card_supports_string_predicate({.like_patterns = condition.like_patterns,
                                                          .negate        = condition.negate,
                                                          .fold_case     = condition.fold_case,
                                                          .least_bytes   = condition.least_bytes,
                                                          .most_bytes    = condition.most_bytes});
}

void register_espresso_v1222_scan_opener(espresso_v1222_scan_opener_fn opener)
{
  std::lock_guard<std::mutex> lock(g_opener_mutex);
  g_scan_opener = std::move(opener);
}

std::unique_ptr<espresso_v1222_scan_flow> open_espresso_v1222_scan(
  espresso_v1222_scan_request const& request, rmm::device_async_resource_ref mr)
{
  espresso_v1222_scan_opener_fn opener;
  {
    std::lock_guard<std::mutex> lock(g_opener_mutex);
    opener = g_scan_opener;
  }
  if (!opener) {
    throw std::runtime_error(
      "[espresso_scan_request] ESPRESSO_V1222_RUNTIME=1 is set, but nothing that executes card "
      "scans is registered");
  }
  return opener(request, mr);
}

}  // namespace sirius::flowcsd
