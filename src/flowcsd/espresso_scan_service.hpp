/**
 * EspressoScanService: owns the SmartSSD cards of this process and executes the engine's scans on
 * them.
 *
 * Purpose: the one place that knows both the engine's request (espresso_v1222_bridge.hpp) and the
 *          card runtime (espresso/runtime_v1222). It decides the order of start and stop: open the
 *          cards, then the scan session, then register as the bridge's dispatcher; the destructor
 *          undoes these in reverse.
 * Owner  : SiriusContext holds the only instance. It creates it after the memory resources and
 *          destroys it when no scan can run any more, before the memory resources and CUDA go away.
 */
#pragma once

#include "flowcsd/espresso_settings.hpp"
#include "flowcsd/espresso_v1222_bridge.hpp"

#include <memory>
#include <mutex>

namespace espresso::v1222 {
class LiveSmartSsdSession;
class SiriusScanSession;
}  // namespace espresso::v1222

namespace sirius::flowcsd {

class EspressoScanService {
 public:
  /// Open the cards (load the image, read all footers) and start serving scans on the current GPU.
  explicit EspressoScanService(EspressoSettings const& settings);
  ~EspressoScanService();

  EspressoScanService(EspressoScanService const&)            = delete;
  EspressoScanService& operator=(EspressoScanService const&) = delete;

 private:
  [[nodiscard]] std::unique_ptr<cudf::table> scan(espresso_v1222_scan_request const& request,
                                                  ::cuda::stream_ref stream,
                                                  rmm::device_async_resource_ref mr);

  // Members are destroyed in reverse order: the scan session uses the cards.
  std::unique_ptr<espresso::v1222::LiveSmartSsdSession> _cards;
  std::unique_ptr<espresso::v1222::SiriusScanSession> _scan_session;
  /// Scan tasks run on several threads, but the session has one set of staging buffers.
  std::mutex _scan_mutex;
};

}  // namespace sirius::flowcsd
