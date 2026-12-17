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

// Pure-GPU direct-landing + GPU-unpack split decoder implementation (see espresso_decoder.hpp).

#include "op/scan/espresso/espresso_decoder.hpp"

#include "op/scan/espresso/espresso_qpu_telemetry.hpp"
#include "op/scan/espresso/espresso_timeline.hpp"
#include "op/scan/parquet_gpu_ingestible.hpp"

#include <config/env_flags.hpp>

#include <rmm/error.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <utility>
#include <vector>

namespace sirius::op::scan::espresso_scan {

namespace {

constexpr char k_prefetch_env[] = "SIRIUS_ESPRESSO_PREFETCH";

/// Production cursor adapter wrapping one `espresso::slice_rt::ScanSession`.
class RuntimeGpuRowGroupCursor final : public IGpuRowGroupCursor {
 public:
  explicit RuntimeGpuRowGroupCursor(std::shared_ptr<slice_rt::ScanSession> session) : _session(std::move(session)) {}

  slice_rt::GpuScanWork next_gpu_row_group() override { return _session->next_gpu_row_group(); }

  std::optional<slice_rt::GpuScanWork> try_next_gpu_row_group() override { return _session->try_next_gpu_row_group(); }

  void cancel() override { _session->cancel(); }

  slice_rt::RowGroupScanStats aggregated_stats() const override { return _session->aggregated_stats(); }

  slice_rt::ScanAheadStats scan_ahead_stats() const override { return _session->scan_ahead_stats(); }

 private:
  std::shared_ptr<slice_rt::ScanSession> _session;
};

/// Production session backend delegating to `SliceHostRuntime::shared_instance()`.
class RuntimeGpuSessionBackend final : public IGpuSessionBackend {
 public:
  std::shared_ptr<IGpuRowGroupCursor> open_session(std::vector<slice_rt::RowGroupScanRequest> requests,
                                                   slice_rt::ScanSessionOptions const& options) override
  {
    auto session =
      slice_rt::SliceHostRuntime::shared_instance().create_scan_session(std::move(requests), options);
    return std::make_shared<RuntimeGpuRowGroupCursor>(std::move(session));
  }

  void record_scan_telemetry(std::string const& label,
                             slice_rt::RowGroupScanStats const& stats,
                             double wall_seconds,
                             std::size_t scanned_row_groups,
                             std::size_t planned_row_groups,
                             slice_rt::ScanAheadStats const* scan_ahead) override
  {
    slice_rt::SliceHostRuntime::shared_instance().append_scan_telemetry_jsonl(
      label, stats, wall_seconds, scanned_row_groups, planned_row_groups, nullptr, nullptr, scan_ahead);
  }
};

/// Sum the GPU chunk bytes held by one `GpuRowGroupResult` (used to cap micro-batch occupancy of the receive ring).
std::uint64_t gpu_row_group_landed_bytes(slice_rt::GpuRowGroupResult const& rg) noexcept
{
  std::uint64_t bytes = 0;
  for (auto const& seg : rg.segments) {
    bytes += seg.chunk_bytes;
  }
  return bytes;
}

}  // namespace

std::shared_ptr<IGpuSessionBackend> make_runtime_session_backend()
{
  return std::make_shared<RuntimeGpuSessionBackend>();
}

// ── GpuSplitDecoder ─────────────────────────────────────────────────────────────────────────────

GpuSplitDecoder::GpuSplitDecoder(std::shared_ptr<scan_state const> state,
                                 parquet_gpu_ingestible const* key_ranges,
                                 std::shared_ptr<GpuReceiveBufferManager> receive_buffers,
                                 std::shared_ptr<IGpuSessionBackend> backend,
                                 std::shared_ptr<RollingSplitPrefetcher> prefetcher)
  : _state(std::move(state)),
    _key_ranges(key_ranges),
    _receive_buffers(std::move(receive_buffers)),
    _backend(std::move(backend)),
    _prefetcher(std::move(prefetcher))
{
  if (!_state || !_receive_buffers || !_backend) {
    throw std::invalid_argument("Espresso decoder: state, receive buffer manager, and backend must not be null");
  }
}

void GpuSplitDecoder::verify_split_columns(prepared_split const& split) const
{
  auto const& columns = split.plan->data_columns;
  if (columns.size() != _state->projection_leaves.size()) {
    throw std::logic_error("Espresso: split reads " + std::to_string(columns.size()) +
                           " data columns, the decoder was installed for " +
                           std::to_string(_state->projection_leaves.size()));
  }
  for (std::size_t d = 0; d < columns.size(); ++d) {
    if (columns[d].primary_idx != _state->projection_leaves[d]) {
      throw std::logic_error("Espresso: data column " + columns[d].name + " moved after install");
    }
  }
}

std::vector<std::vector<cudf::size_type>> GpuSplitDecoder::row_groups_to_read(prepared_split const& split) const
{
  auto const* physical = dynamic_cast<parquet_split_info const*>(split.info.get());
  if (physical != nullptr && _key_ranges != nullptr) { return _key_ranges->key_range_row_groups(*physical); }
  return SplitRequestPlanner::planned_indices_of(split.slices);
}

decode_result GpuSplitDecoder::decode(prepared_split const& split,
                                      ::cuda::stream_ref task_stream,
                                      rmm::device_async_resource_ref mr) const
{
  // Step 1: validate split column order and build card-interleaved requests.
  std::uint64_t const decode_entry_ns = qpu_telemetry::enabled() ? qpu_telemetry::monotonic_now_ns() : 0u;
  verify_split_columns(split);
  auto requested = SplitRequestPlanner::build_interleaved(*_state, split.slices, row_groups_to_read(split));
  OverlapTimelineRecorder timeline(_state->label,
                                   reinterpret_cast<std::uintptr_t>(split.info.get()),
                                   requested.planned_row_groups,
                                   requested.order.size());

  // Step 2: adopt any pre-started GPU-landing head session (refilling the next queued split's prefetch)
  //         and submit the foreground GPU-landing session for remaining row groups.
  std::optional<RollingSplitPrefetcher::PrefetchedHead> head;
  if (_prefetcher && split.info) { head = _prefetcher->adopt(split.info.get(), split.slices); }

  std::vector<std::shared_ptr<IGpuRowGroupCursor>> sessions;
  if (head) {
    sessions.push_back(head->session);
    timeline.note_head_adopted(head->row_groups.size(), head->started_ns);
    std::vector<slice_rt::RowGroupScanRequest> remaining;
    for (auto& request : requested.requests) {
      if (!head->row_groups.contains({request.file_meta->canonical_path, request.rg_idx})) {
        remaining.push_back(std::move(request));
      }
    }
    requested.requests = std::move(remaining);
  }

  std::uint64_t receive_bytes_per_card = _receive_buffers->bytes_per_card();
  if (!requested.requests.empty()) {
    receive_bytes_per_card = _receive_buffers->ensure_registered_for(requested.requests);
    slice_rt::ScanSessionOptions options;
    options.preserve_string_dict  = false;
    options.preserve_numeric_dict = false;
    options.allow_materialize     = false;
    options.gpu_landing           = true;
    sessions.push_back(_backend->open_session(std::move(requested.requests), options));
    std::uint64_t const submit_ns = OverlapTimelineRecorder::now_ns();
    timeline.note_foreground_submit(submit_ns);
    if (decode_entry_ns != 0u && submit_ns > decode_entry_ns) {
      qpu_telemetry::record_engine_interval(
        slice_rt::EngineIntervalKind::HOST_RUNTIME_PLAN_INIT, "sirius_split_open:" + _state->label, decode_entry_ns,
        submit_ns);
    }
  }

  // Cancel all GPU-landing sessions promptly if Sirius aborts this split.
  std::stop_callback cancel_on_stop(split.stop, [&sessions] {
    for (auto const& session : sessions) {
      session->cancel();
    }
  });

  // Step 3: drain ready `GpuRowGroupResult`s in non-blocking micro-batches and unpack 100% on GPU.
  GpuMicrobatchUnpacker unpacker(task_stream, mr);
  std::vector<std::unique_ptr<cudf::table>> batch_tables;
  std::uint64_t last_bar1_landed_ns = 0u;
  // Cap per-card held wave bytes in one micro-batch to half the receive ring so Stage 3 never stalls.
  std::uint64_t const max_held_per_card = std::max<std::uint64_t>(1, receive_bytes_per_card / 2);

  auto accept_work = [&](slice_rt::GpuScanWork&& work,
                         std::vector<std::pair<std::size_t, std::shared_ptr<slice_rt::GpuRowGroupResult>>>& batch,
                         std::array<std::uint64_t, slice_rt::NUM_SMARTSSD_CARDS>& held_per_card) {
    std::uint64_t const recv_ns = OverlapTimelineRecorder::now_ns();
    if (recv_ns > last_bar1_landed_ns) { last_bar1_landed_ns = recv_ns; }
    if (work.host) {
      // Pure-GPU mandate: 0-row pruned RGs carry no data; any non-empty host-unpacked RG is an explicit error.
      if (work.host->surviving_rows == 0) { return; }
      throw std::runtime_error("Espresso Sirius refuses host-unpacked row group (" + work.host->file_path + " rg " +
                               std::to_string(work.host->rg_idx) + ", rows=" +
                               std::to_string(work.host->surviving_rows) + ")");
    }
    if (!work.gpu) { return; }

    auto rg          = std::move(work.gpu);
    auto const key   = rg_key{rg->file_path, rg->directory.rg_idx};
    auto const found = requested.order.find(key);
    if (found == requested.order.end()) {
      if (head && head->row_groups.contains(key)) {
        timeline.note_head_unrequested();
        return;  // drops `rg` immediately, returning GPU receive extent
      }
      throw std::logic_error("Espresso returned row group " + std::to_string(rg->directory.rg_idx) + " of " +
                             rg->file_path + ", which the split did not request");
    }

    timeline.record_row_group(*rg, recv_ns);
    if (rg->card_index < slice_rt::NUM_SMARTSSD_CARDS) {
      held_per_card[rg->card_index] += gpu_row_group_landed_bytes(*rg);
    }
    if (rg->directory.surviving_rows == 0) {
      return;  // drops `rg` immediately, releasing GPU receive extent without launching kernels
    }
    batch.emplace_back(found->second, std::move(rg));
  };

  for (auto const& session : sessions) {
    while (true) {
      if (split.stop.stop_requested()) {
        for (auto const& s : sessions) { s->cancel(); }
        throw std::runtime_error("scan materialization cancelled");
      }
      std::uint64_t const wait_start_ns = OverlapTimelineRecorder::now_ns();
      auto first                        = session->next_gpu_row_group();
      timeline.add_csd_wait_ns(OverlapTimelineRecorder::now_ns() - wait_start_ns);
      if (first.eof()) { break; }

      std::vector<std::pair<std::size_t, std::shared_ptr<slice_rt::GpuRowGroupResult>>> batch;
      batch.reserve(k_max_microbatch_rgs);
      std::array<std::uint64_t, slice_rt::NUM_SMARTSSD_CARDS> held_per_card{};
      accept_work(std::move(first), batch, held_per_card);

      // Greedily coalesce additional already-landed row groups with zero blocking wait.
      while (batch.size() < k_max_microbatch_rgs) {
        bool const near_cap = std::any_of(
          held_per_card.begin(), held_per_card.end(), [&](std::uint64_t held) { return held >= max_held_per_card; });
        if (near_cap) { break; }
        auto extra = session->try_next_gpu_row_group();
        if (!extra || extra->eof()) { break; }
        accept_work(std::move(*extra), batch, held_per_card);
      }

      if (batch.empty()) { continue; }
      std::sort(batch.begin(), batch.end(), [](auto const& a, auto const& b) { return a.first < b.first; });
      std::vector<std::shared_ptr<slice_rt::GpuRowGroupResult>> ordered;
      ordered.reserve(batch.size());
      for (auto& [pos, rg] : batch) { ordered.push_back(std::move(rg)); }

      gpu_batch_timing timing{};
      std::uint32_t const unpack_card_mask =
        qpu_telemetry::note_gpu_unpack_begin(ordered, qpu_telemetry::monotonic_now_ns());
      struct ScopedGpuUnpackEnd {
        std::uint32_t mask;
        ~ScopedGpuUnpackEnd() { qpu_telemetry::note_gpu_unpack_end(mask, qpu_telemetry::monotonic_now_ns()); }
      } gpu_unpack_end_guard{unpack_card_mask};
      auto table = unpacker.unpack_batch(ordered, _state->column_types, mr, &timing);
      // `unpack_batch` synchronized `_unpack_stream`: drop `ordered` now to free GPU receive extents.
      std::size_t const unpacked_count = ordered.size();
      ordered.clear();
      batch.clear();

      timeline.record_microbatch(unpacked_count, timing.decode_ms, timing.strings_ms);
      batch_tables.push_back(std::move(table));
    }
  }

  // Step 4: hand unpacked columns to Sirius's `task_stream` (zero-copy when <= 1 micro-batch) and emit telemetry.
  float gpu_concat_ms = 0.0f;
  decode_result decoded;
  decoded.batch.table =
    owning_table_view{unpacker.handoff_and_join(batch_tables, _state->column_types, task_stream, mr, &gpu_concat_ms)};
  decoded.batch.state = _state->filters_exact_on_cards ? filter_state::ROW_FILTERED : filter_state::UNFILTERED;
  if (qpu_telemetry::enabled()) {
    qpu_telemetry::note_gpu_split_unpacked(_state->label,
                                           reinterpret_cast<std::uintptr_t>(split.info.get()),
                                           last_bar1_landed_ns,
                                           qpu_telemetry::monotonic_now_ns());
  }
  timeline.finish_and_emit(*_backend, sessions, static_cast<std::size_t>(decoded.batch.table.view().num_rows()),
                           gpu_concat_ms);
  return decoded;
}

// ── Production wiring factories ─────────────────────────────────────────────────────────────────

std::shared_ptr<RollingSplitPrefetcher> make_prefetcher(std::shared_ptr<scan_state const> state)
{
  if (!slice_rt::env_switch(k_prefetch_env, /*unset_value=*/true)) { return nullptr; }
  return std::make_shared<RollingSplitPrefetcher>(
    std::move(state), GpuReceiveBufferManager::shared(), make_runtime_session_backend());
}

decode_fn make_decoder(std::shared_ptr<scan_state const> state,
                       parquet_gpu_ingestible const* key_ranges,
                       std::shared_ptr<RollingSplitPrefetcher> prefetch)
{
  auto decoder = std::make_shared<GpuSplitDecoder>(
    state, key_ranges, GpuReceiveBufferManager::shared(), make_runtime_session_backend(), std::move(prefetch));
  return [label = state->label, decoder = std::move(decoder)](prepared_split const& split,
                                                              materializer_inputs const&,
                                                              cucascade::memory::memory_space const&,
                                                              ::cuda::stream_ref stream,
                                                              rmm::device_async_resource_ref mr) {
    try {
      return decoder->decode(split, stream, mr);
    } catch (rmm::out_of_memory const&) {
      throw;  // Sirius retries a task that ran out of GPU memory; preserve the exception type.
    } catch (std::exception const& error) {
      throw std::runtime_error("Espresso GPU scan of " + label + " failed: " + error.what());
    }
  };
}

split_listener make_split_listener(std::shared_ptr<RollingSplitPrefetcher> prefetch)
{
  return [prefetch = std::move(prefetch)](parquet_split_info const& split, bool readable_ahead) {
    try {
      prefetch->on_split(split, readable_ahead);
    } catch (std::exception const& error) {
      std::fprintf(stderr, "sirius_espresso: GPU-landing prefetch not started (%s)\n", error.what());
    }
  };
}

}  // namespace sirius::op::scan::espresso_scan
