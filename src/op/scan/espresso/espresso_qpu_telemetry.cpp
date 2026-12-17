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

// Direct QPU bottleneck & Inter-Scan Gap telemetry bridge implementation (see espresso_qpu_telemetry.hpp).

#include "op/scan/espresso/espresso_qpu_telemetry.hpp"

#include "op/scan/espresso/espresso_scan.hpp"

#include <cuda_runtime_api.h>
#include <time.h>

#include <cmath>
#include <cstdlib>
#include <memory>
#include <utility>
#include <vector>

namespace sirius::op::scan::espresso_scan::qpu_telemetry {

namespace {

thread_local std::vector<::espresso::slice_rt::GpuSplitConsumptionRecord> tl_pending_splits;

struct StreamDonePayload {
  ::espresso::slice_rt::EngineIntervalKind kind;
  std::string detail;
  std::uint64_t start_ns;
};

void CUDART_CB on_stream_interval_done(void* raw_payload)
{
  std::unique_ptr<StreamDonePayload> payload(static_cast<StreamDonePayload*>(raw_payload));
  if (!payload) { return; }
  std::uint64_t const done_ns = monotonic_now_ns();
  try {
    auto& rt = ::espresso::slice_rt::SliceHostRuntime::shared_instance();
    if (rt.qpu_gap_telemetry_enabled()) {
      rt.record_engine_interval(payload->kind, payload->detail, payload->start_ns, done_ns);
    }
  } catch (...) {}
}

}  // namespace

bool enabled() noexcept
{
  if (!espresso_scan::enabled()) { return false; }
  char const* path = std::getenv("ESPRESSO_SLICE_QPU_GAP_JSONL");
  return path != nullptr && path[0] != '\0';
}

std::uint64_t monotonic_now_ns() noexcept
{
  timespec ts{};
  ::clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<std::uint64_t>(ts.tv_sec) * 1'000'000'000ull + static_cast<std::uint64_t>(ts.tv_nsec);
}

std::uint32_t note_gpu_unpack_begin(
  std::span<std::shared_ptr<::espresso::slice_rt::GpuRowGroupResult> const> row_groups,
  std::uint64_t now_ns) noexcept
{
  if (!enabled()) { return 0u; }
  std::uint32_t mask = 0u;
  for (auto const& rg : row_groups) {
    if (rg && rg->card_index < ::espresso::slice_rt::NUM_SMARTSSD_CARDS) { mask |= (1u << rg->card_index); }
  }
  if (mask == 0u) { return 0u; }
  auto& rt = ::espresso::slice_rt::SliceHostRuntime::shared_instance();
  for (std::uint32_t c = 0u; c < ::espresso::slice_rt::NUM_SMARTSSD_CARDS; ++c) {
    if ((mask & (1u << c)) != 0u) { rt.note_external_unpack_begin(c, now_ns); }
  }
  return mask;
}

void note_gpu_unpack_end(std::uint32_t card_mask, std::uint64_t now_ns) noexcept
{
  if (card_mask == 0u || !enabled()) { return; }
  auto& rt = ::espresso::slice_rt::SliceHostRuntime::shared_instance();
  for (std::uint32_t c = 0u; c < ::espresso::slice_rt::NUM_SMARTSSD_CARDS; ++c) {
    if ((card_mask & (1u << c)) != 0u) { rt.note_external_unpack_end(c, now_ns); }
  }
}

void note_gpu_split_unpacked(std::string const& scan_label,
                             std::uint64_t split_id,
                             std::uint64_t d2h_bar1_end_ns,
                             std::uint64_t gpu_unpack_end_ns)
{
  if (!enabled()) { return; }
  ::espresso::slice_rt::GpuSplitConsumptionRecord rec;
  rec.scan_label                   = scan_label;
  rec.split_id                     = split_id;
  rec.d2h_bar1_end_ns              = d2h_bar1_end_ns;
  rec.gpu_unpack_end_ns            = gpu_unpack_end_ns;
  rec.gpu_task_stream_consumed_ns  = 0u;
  tl_pending_splits.push_back(std::move(rec));
}

void complete_pending_gpu_splits_after_stream_sync(std::uint64_t consumed_ns)
{
  if (tl_pending_splits.empty()) { return; }
  if (enabled()) {
    auto& rt = ::espresso::slice_rt::SliceHostRuntime::shared_instance();
    for (auto& rec : tl_pending_splits) {
      rec.gpu_task_stream_consumed_ns = consumed_ns;
      rt.record_gpu_split_consumption(rec);
    }
  }
  tl_pending_splits.clear();
}

void clear_pending_gpu_splits() noexcept { tl_pending_splits.clear(); }

void record_engine_interval(::espresso::slice_rt::EngineIntervalKind kind,
                            std::string const& detail,
                            std::uint64_t start_ns,
                            std::uint64_t end_ns)
{
  if (!enabled()) { return; }
  ::espresso::slice_rt::SliceHostRuntime::shared_instance().record_engine_interval(kind, detail, start_ns, end_ns);
}

void record_stream_interval_on_done(::cuda::stream_ref stream,
                                    ::espresso::slice_rt::EngineIntervalKind kind,
                                    std::string detail,
                                    std::uint64_t start_ns)
{
  if (!enabled()) { return; }
  auto payload = std::make_unique<StreamDonePayload>(StreamDonePayload{kind, std::move(detail), start_ns});
  cudaError_t const err = cudaLaunchHostFunc(stream.get(), &on_stream_interval_done, payload.get());
  if (err == cudaSuccess) {
    payload.release();  // ownership transferred to CUDA host callback
  } else {
    // Fallback if stream callback could not be enqueued: stamp current host time so no interval leaks.
    record_engine_interval(kind, payload->detail, start_ns, monotonic_now_ns());
  }
}

ScopedQueryTelemetry::ScopedQueryTelemetry(std::string query_label) : _query_label(std::move(query_label))
{
  if (!enabled()) { return; }
  _active         = true;
  _query_start_ns = monotonic_now_ns();

  // Calibrate CUDA GPU clock against host CLOCK_MONOTONIC across the query window.
  cudaStream_t cal_stream = nullptr;
  cudaEvent_t ev_start    = nullptr;
  cudaEvent_t ev_end      = nullptr;
  if (cudaStreamCreateWithFlags(&cal_stream, cudaStreamNonBlocking) == cudaSuccess &&
      cudaEventCreate(&ev_start) == cudaSuccess && cudaEventCreate(&ev_end) == cudaSuccess) {
    if (cudaEventRecord(ev_start, cal_stream) == cudaSuccess && cudaEventSynchronize(ev_start) == cudaSuccess) {
      _cal_host_start_ns = monotonic_now_ns();
      _cal_stream        = cal_stream;
      _ev_start          = ev_start;
      _ev_end            = ev_end;
      return;
    }
  }
  if (ev_end != nullptr) { cudaEventDestroy(ev_end); }
  if (ev_start != nullptr) { cudaEventDestroy(ev_start); }
  if (cal_stream != nullptr) { cudaStreamDestroy(cal_stream); }
}

ScopedQueryTelemetry::~ScopedQueryTelemetry()
{
  if (!_active) { return; }
  std::uint64_t const query_end_ns = monotonic_now_ns();
  try {
    auto& rt = ::espresso::slice_rt::SliceHostRuntime::shared_instance();
    if (_cal_stream != nullptr && _ev_start != nullptr && _ev_end != nullptr) {
      auto* cal_stream = static_cast<cudaStream_t>(_cal_stream);
      auto* ev_start   = static_cast<cudaEvent_t>(_ev_start);
      auto* ev_end     = static_cast<cudaEvent_t>(_ev_end);
      float elapsed_ms = 0.0f;
      if (cudaEventRecord(ev_end, cal_stream) == cudaSuccess && cudaEventSynchronize(ev_end) == cudaSuccess &&
          cudaEventElapsedTime(&elapsed_ms, ev_start, ev_end) == cudaSuccess) {
        std::uint64_t const cal_host_end_ns = monotonic_now_ns();
        std::uint64_t const cuda_elapsed_ns =
          elapsed_ms > 0.0f ? static_cast<std::uint64_t>(std::llround(static_cast<double>(elapsed_ms) * 1e6)) : 0u;
        std::uint64_t const host_elapsed_ns =
          cal_host_end_ns > _cal_host_start_ns ? (cal_host_end_ns - _cal_host_start_ns) : 0u;
        double const drift_ppm =
          host_elapsed_ns > 0u
            ? ((static_cast<double>(cuda_elapsed_ns) - static_cast<double>(host_elapsed_ns)) * 1e6 /
               static_cast<double>(host_elapsed_ns))
            : 0.0;
        rt.record_gpu_clock_calibration({_cal_host_start_ns, cal_host_end_ns, cuda_elapsed_ns, drift_ppm});
      }
      cudaEventDestroy(ev_end);
      cudaEventDestroy(ev_start);
      cudaStreamDestroy(cal_stream);
    }
    if (rt.qpu_gap_telemetry_enabled()) {
      rt.note_query_window("sirius", _query_start_ns, query_end_ns);
      rt.flush_qpu_gap_report_jsonl(_query_label);
    }
  } catch (...) {}
}

}  // namespace sirius::op::scan::espresso_scan::qpu_telemetry
