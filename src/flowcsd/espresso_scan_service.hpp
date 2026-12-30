/**
 * EspressoScanService: owns the SmartSSD cards of this process and runs the engine's scans on
 * them.
 *
 * Purpose: the one place that knows both the engine's request (espresso_scan_request.hpp) and the
 *          card runtime (espresso/runtime_v1222). It decides the order of start and stop: open the
 *          cards, then the scan session, then register as the opener of scans; the
 *          destructor undoes these in reverse.
 * Owner  : SiriusContext holds the only instance. It creates it after the memory resources and
 *          destroys it when no scan can run any more, before the memory resources and CUDA go away.
 */
#pragma once

#include "flowcsd/espresso_open_scans.hpp"
#include "flowcsd/espresso_scan_request.hpp"
#include "flowcsd/espresso_settings.hpp"
#include "memory/defragmenter_oom_policy.hpp"

#include <rmm/cuda_stream_pool.hpp>

#include <functional>
#include <memory>
#include <vector>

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
  EspressoOpenScans _open_scans;
  // Members are destroyed in reverse order: the scan session uses the cards, and the log writes its
  // file while the cards are still open.
  std::unique_ptr<espresso::v1222::LiveSmartSsdSession> _cards;
  std::unique_ptr<espresso::v1222::SiriusScanSession> _scan_session;
  std::unique_ptr<EspressoStageLog> _stage_log;  ///< Null without ESPRESSO_V1222_STAGE_LOG
  /// For the short work of the scans themselves; scans may share one. All exist from the start: a
  /// new one could wait for the GPU kernel that serves the cards, and that one runs until the last
  /// scan ends.
  rmm::cuda_stream_pool _streams;
  /// Registers `_streams` (never the card resident-kernel streams) with OOM recovery so async frees
  /// of SurvivingRows and JobPlan buffers on scan streams are reclaimed before pool trimming.
  std::vector<std::unique_ptr<sirius::memory::running_task_stream>> _registered_scan_streams{};
};

}  // namespace sirius::flowcsd
