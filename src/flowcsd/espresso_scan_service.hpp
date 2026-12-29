/**
 * EspressoScanService: owns the SmartSSD cards of this process and executes the engine's scans on
 * them.
 *
 * Purpose: the one place that knows both the engine's request (espresso_scan_request.hpp) and the
 *          card runtime (espresso/runtime_v1222). It decides the order of start and stop: open the
 *          cards, then the scan session, then register as the dispatcher of the requests; the
 *          destructor undoes these in reverse.
 * Owner  : SiriusContext holds the only instance. It creates it after the memory resources and
 *          destroys it when no scan can run any more, before the memory resources and CUDA go away.
 */
#pragma once

#include "flowcsd/espresso_scan_request.hpp"
#include "flowcsd/espresso_settings.hpp"

#include <functional>
#include <memory>
#include <shared_mutex>

namespace espresso::v1222 {
class LiveSmartSsdSession;
class SiriusScanSession;
}  // namespace espresso::v1222

namespace sirius::flowcsd {

class EspressoStageLog;

class EspressoScanService {
 public:
  /// Open the cards (load the image, read all footers) and start serving scans on the current GPU.
  explicit EspressoScanService(EspressoSettings const& settings);
  ~EspressoScanService();

  EspressoScanService(EspressoScanService const&)            = delete;
  EspressoScanService& operator=(EspressoScanService const&) = delete;

  /// Run @p work, which waits for the whole GPU, if no scan is open; new scans wait until it is
  /// done. During a scan nothing happens, because the kernel that serves the cards runs then.
  void run_if_no_scan_is_open(std::function<void()> const& work);

 private:
  /// Called by several scan tasks at the same time; their requests share the cards.
  [[nodiscard]] std::unique_ptr<cudf::table> scan(espresso_v1222_scan_request const& request,
                                                  ::cuda::stream_ref stream,
                                                  rmm::device_async_resource_ref mr);

  std::shared_mutex _open_scans;  ///< Held shared by every scan.
  // Members are destroyed in reverse order: the scan session uses the cards, and the log writes its
  // file while the cards are still open.
  std::unique_ptr<espresso::v1222::LiveSmartSsdSession> _cards;
  std::unique_ptr<espresso::v1222::SiriusScanSession> _scan_session;
  std::unique_ptr<EspressoStageLog> _stage_log;  ///< Null without ESPRESSO_V1222_STAGE_LOG
};

}  // namespace sirius::flowcsd
