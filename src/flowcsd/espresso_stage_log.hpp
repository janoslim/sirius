/**
 * Log of what the devices of the SmartSSD cards did for every request of a query, and when.
 *
 * Purpose: the counters of the kernel driver and the GPU profiler see neither the reads that the
 *          GPU sends to the SSDs nor the work of the card circuit. The controllers on the GPU stamp
 *          these with the GPU clock. This log converts the stamps to CLOCK_MONOTONIC, the clock of
 *          the query window and of the GPU trace.
 * Input  : CardRequestRecord values of the finished scans.
 * Output : one CSV line per request, written when the log is destroyed:
 *          card, <stage>_begin_ns and <stage>_end_ns for ssd_read, engine and transfer,
 *          ssd_read_bytes, transferred_bytes, then request arrival, input reservation, read completion,
 *          output reservation, result sizing and the first blocked GPU slot check (0 if never blocked).
 */
#pragma once

#include "espresso_v1222/scan_stats.hpp"

#include <cstdint>
#include <fstream>
#include <mutex>
#include <string>
#include <vector>

namespace sirius::flowcsd {

/// The same moment on both clocks, in ns.
struct ClockPair {
  std::uint64_t gpu;   ///< globaltimer
  std::uint64_t host;  ///< CLOCK_MONOTONIC
};

/// Read both clocks. The error is at most half of the time between two looks of the host, a few us.
[[nodiscard]] ClockPair read_both_clocks();

class EspressoStageLog {
 public:
  /// Throws if @p path cannot be written. Make the log when the cards are open, outside the query.
  explicit EspressoStageLog(std::string const& path);
  /// Writes the file. Destroy the log after the last scan and before the cards are closed.
  ~EspressoStageLog();
  EspressoStageLog(EspressoStageLog const&)            = delete;
  EspressoStageLog& operator=(EspressoStageLog const&) = delete;

  /// Add the requests of one finished scan. Several threads may call this at the same time.
  void append(std::vector<espresso::v1222::CardRequestRecord> const& requests);

 private:
  std::ofstream _file;
  ClockPair _start;
  std::mutex _mutex;
  std::vector<espresso::v1222::CardRequestRecord> _requests;
};

}  // namespace sirius::flowcsd
