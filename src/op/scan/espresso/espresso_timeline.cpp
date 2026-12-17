/*
 * Copyright 2026, Sirius Contributors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// Per-split CSD-GPU overlap telemetry recorder implementation (see espresso_timeline.hpp).

#include "op/scan/espresso/espresso_timeline.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace sirius::op::scan::espresso_scan {

std::uint64_t OverlapTimelineRecorder::now_ns()
{
  return static_cast<std::uint64_t>(
    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
}

OverlapTimelineRecorder::OverlapTimelineRecorder(std::string label,
                                                 std::uintptr_t split_id,
                                                 std::size_t planned_row_groups,
                                                 std::size_t requested_row_groups)
  : _label(std::move(label)),
    _split_id(split_id),
    _planned_row_groups(planned_row_groups),
    _requested_row_groups(requested_row_groups),
    _start_ns(now_ns())
{
}

void OverlapTimelineRecorder::record_row_group(slice_rt::GpuRowGroupResult const& row_group,
                                               std::uint64_t recv_ns) noexcept
{
  if (_first_ns == 0) { _first_ns = recv_ns; }
  _last_ns = recv_ns;

  if (row_group.card_index < slice_rt::NUM_SMARTSSD_CARDS) {
    auto& card = _cards[row_group.card_index];
    ++card.rgs;
    card.ssd_ns += row_group.stats.stage1_flash_ns;
    card.fpga_ns += row_group.stats.stage2_kernel_ns;
    card.xdma_gpu_ns += row_group.stats.stage3_d2h_ns;
    card.emitted_bytes += row_group.stats.emitted_bytes;
  }
  _gpu_receive_wait_ns += row_group.stats.stage3_host_receive_wait_ns;
}

void OverlapTimelineRecorder::record_microbatch(std::size_t row_groups, float decode_ms, float strings_ms) noexcept
{
  ++_microbatches;
  _rgs_unpacked += row_groups;
  _gpu_unpack_decode_ms += static_cast<double>(decode_ms);
  _gpu_unpack_strings_ms += static_cast<double>(strings_ms);
}

void OverlapTimelineRecorder::append_timeline_line(std::string const& line)
{
  static std::mutex mutex;
  char const* path = std::getenv(k_timeline_env);
  if (path == nullptr || path[0] == '\0') { return; }
  std::lock_guard lock(mutex);
  std::FILE* file = std::fopen(path, "a");
  if (file == nullptr) { throw std::runtime_error(std::string("cannot append to ") + path); }
  std::fputs(line.c_str(), file);
  std::fputc('\n', file);
  if (std::fclose(file) != 0) { throw std::runtime_error(std::string("cannot write ") + path); }
}

void OverlapTimelineRecorder::finish_and_emit(IGpuSessionBackend& backend,
                                              std::span<std::shared_ptr<IGpuRowGroupCursor> const> sessions,
                                              std::size_t output_rows,
                                              float gpu_concat_ms) const
{
  std::uint64_t const end_ns = now_ns();
  double const wall_seconds  = static_cast<double>(end_ns - _start_ns) / 1e9;

  // Step 1: format the split's overlap timeline summary JSONL record.
  std::ostringstream line;
  line << std::fixed << std::setprecision(3) << "{\"label\":\"" << _label << "\",\"split\":" << _split_id
       << ",\"mode\":\"gpu_direct_unpack\",\"start_ns\":" << _start_ns << ",\"foreground_ns\":" << _foreground_ns
       << ",\"first_ns\":" << _first_ns << ",\"last_ns\":" << _last_ns << ",\"end_ns\":" << end_ns
       << ",\"planned_row_groups\":" << _planned_row_groups << ",\"head_row_groups\":" << _head_row_groups
       << ",\"head_unrequested\":" << _head_unrequested << ",\"microbatches\":" << _microbatches
       << ",\"rgs_unpacked\":" << _rgs_unpacked << ",\"rows\":" << output_rows << ",\"csd_wait_ns\":" << _csd_wait_ns
       << ",\"gpu_receive_wait_ns\":" << _gpu_receive_wait_ns << ",\"gpu_unpack_decode_ms\":" << _gpu_unpack_decode_ms
       << ",\"gpu_unpack_strings_ms\":" << _gpu_unpack_strings_ms << ",\"gpu_concat_ms\":" << gpu_concat_ms;

  // Step 2: report each session's aggregated hardware stats to runtime telemetry and append prefetch metadata.
  for (std::size_t s = 0; s < sessions.size(); ++s) {
    bool const is_head = _head_adopted && s == 0;
    auto const ahead   = sessions[s]->scan_ahead_stats();
    backend.record_scan_telemetry(_label,
                                  sessions[s]->aggregated_stats(),
                                  wall_seconds,
                                  _requested_row_groups,
                                  _planned_row_groups,
                                  is_head ? &ahead : nullptr);
    if (is_head) {
      line << ",\"head\":{\"started_ns\":" << _head_started_ns << ",\"prefetch_start_ns\":" << ahead.prefetch_start_ns
           << ",\"promote_ns\":" << ahead.promote_ns << ",\"background_waves\":" << ahead.background_waves
           << ",\"ssd_bytes_before_promotion\":" << ahead.ssd_bytes_before_promotion
           << ",\"ahead_cap_refusals\":" << ahead.ahead_cap_refusals << "}";
    }
  }

  // Step 3: append active per-card [card, rgs, ssd_ns, fpga_ns, xdma_gpu_ns, emitted_bytes] tuples.
  line << ",\"cards\":[";
  bool first_card = true;
  for (std::size_t c = 0; c < _cards.size(); ++c) {
    if (_cards[c].rgs == 0) { continue; }
    line << (first_card ? "" : ",") << "[" << c << "," << _cards[c].rgs << "," << _cards[c].ssd_ns << ","
         << _cards[c].fpga_ns << "," << _cards[c].xdma_gpu_ns << "," << _cards[c].emitted_bytes << "]";
    first_card = false;
  }
  line << "]}";
  append_timeline_line(line.str());
}

}  // namespace sirius::op::scan::espresso_scan
