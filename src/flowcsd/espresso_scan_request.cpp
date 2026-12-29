/** Implementation of the way from the engine to whoever executes scans on the cards. */
#include "flowcsd/espresso_scan_request.hpp"

#include "espresso_v1222/like_program.hpp"

#include <mutex>
#include <stdexcept>
#include <utility>

namespace sirius::flowcsd {

namespace {

std::mutex g_dispatcher_mutex;
espresso_v1222_scan_dispatcher_fn g_scan_dispatcher;

}  // namespace

bool espresso_cards_accept(string_match_condition const& condition)
{
  return espresso::v1222::card_supports_string_predicate({.like_patterns = condition.like_patterns,
                                                          .negate        = condition.negate,
                                                          .fold_case     = condition.fold_case});
}

void register_espresso_v1222_scan_dispatcher(espresso_v1222_scan_dispatcher_fn dispatcher)
{
  std::lock_guard<std::mutex> lock(g_dispatcher_mutex);
  g_scan_dispatcher = std::move(dispatcher);
}

std::unique_ptr<cudf::table> dispatch_espresso_v1222_scan(
  espresso_v1222_scan_request const& request,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  espresso_v1222_scan_dispatcher_fn dispatcher;
  {
    std::lock_guard<std::mutex> lock(g_dispatcher_mutex);
    dispatcher = g_scan_dispatcher;
  }
  if (!dispatcher) {
    throw std::runtime_error(
      "[espresso_scan_request] ESPRESSO_V1222_RUNTIME=1 is set, but nothing that executes card "
      "scans is registered");
  }
  return dispatcher(request, stream, mr);
}

}  // namespace sirius::flowcsd
