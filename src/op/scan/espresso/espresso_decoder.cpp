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

#include "op/scan/espresso/espresso_decoder.hpp"

#include "op/scan/espresso/espresso_columns.hpp"
#include "op/scan/espresso/espresso_gpu_landing_check.hpp"
#include "op/scan/parquet_gpu_ingestible.hpp"
#include "op/scan/parquet_scan_types.hpp"

#include <rmm/error.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <exception>
#include <map>
#include <mutex>
#include <stdexcept>
#include <stop_token>
#include <thread>
#include <utility>

namespace sirius::op::scan::espresso_scan {

namespace {

/// The requests of one split, interleaved across cards, and where each row group sits in the
/// split's own order (the order the table's rows follow).
struct split_requests {
  std::vector<slice_rt::RowGroupScanRequest> requests;
  std::map<std::pair<std::string, uint32_t>, std::size_t> order;  // (canonical path, row group)
  std::size_t planned_row_groups = 0;  // row groups of the split before any pruning
};

/// Row groups of each slice that a read takes once the dynamic filters' key ranges ruled row
/// groups out (the cuDF reader makes the same choice at decode time).
std::vector<std::vector<cudf::size_type>> row_groups_to_read(prepared_split const& split,
                                                             parquet_gpu_ingestible const* key_ranges)
{
  auto const* physical = dynamic_cast<parquet_split_info const*>(split.info.get());
  if (physical != nullptr && key_ranges != nullptr) { return key_ranges->key_range_row_groups(*physical); }
  // A standalone split without retained scan info: read what the split planned.
  std::vector<std::vector<cudf::size_type>> planned;
  for (auto const& slice : split.slices) {
    planned.push_back(slice.row_group_indices);
  }
  return planned;
}

/// One request per row group left, with the scan's card predicates, interleaved across cards in
/// proportion to their row groups so the cards finish together (as the DuckDB extension does).
split_requests build_requests(scan_state const& state,
                              prepared_split const& split,
                              std::vector<std::vector<cudf::size_type>> const& kept)
{
  split_requests out;
  std::array<std::vector<slice_rt::RowGroupScanRequest>, slice_rt::NUM_SMARTSSD_CARDS> per_card;
  for (std::size_t i = 0; i < split.slices.size(); ++i) {
    auto const& slice = split.slices[i];
    out.planned_row_groups += slice.row_group_indices.size();
    if (slice.file_index >= state.files.size() || state.files[slice.file_index]->original_path != slice.file_path)
      throw std::logic_error("Espresso: split file " + slice.file_path + " is not file " +
                             std::to_string(slice.file_index) + " of the scan");
    auto const& file = state.files[slice.file_index];
    for (auto const row_group : kept[i]) {
      auto const& predicates = state.predicates[slice.file_index].at(static_cast<std::size_t>(row_group));
      if (!predicates) continue;  // Espresso's min/max pruning: no row of it can match
      slice_rt::RowGroupScanRequest request;
      request.file_meta               = file;
      request.rg_idx                  = static_cast<uint32_t>(row_group);
      request.predicates              = *predicates;
      request.projection_leaf_indices = state.projection_leaves;
      request.page_filters            = state.page_filters;
      out.order.emplace(std::pair{file->canonical_path, request.rg_idx}, out.order.size());
      per_card.at(file->card_index).push_back(std::move(request));
    }
  }
  std::size_t total = 0;
  for (auto const& queue : per_card) {
    total += queue.size();
  }
  out.requests.reserve(total);
  std::array<std::size_t, slice_rt::NUM_SMARTSSD_CARDS> taken{};
  while (out.requests.size() < total) {
    // Take next from the card that has issued the smallest share of its row groups.
    std::size_t best = slice_rt::NUM_SMARTSSD_CARDS;
    for (std::size_t card = 0; card < per_card.size(); ++card) {
      if (taken[card] >= per_card[card].size()) continue;
      if (best == slice_rt::NUM_SMARTSSD_CARDS ||
          taken[card] * per_card[best].size() < taken[best] * per_card[card].size()) {
        best = card;
      }
    }
    out.requests.push_back(std::move(per_card[best][taken[best]++]));
  }
  return out;
}

/// Every result of @p session, unpacked by @p threads threads (the calling one included). A stop
/// request cancels the session; a failure of any thread cancels it and is rethrown here.
std::vector<std::shared_ptr<slice_rt::RowGroupScanResult>> drain(slice_rt::ScanSession& session,
                                                                 unsigned threads,
                                                                 std::stop_token stop)
{
  std::mutex mutex;
  std::vector<std::shared_ptr<slice_rt::RowGroupScanResult>> results;
  std::exception_ptr failure;
  std::stop_callback cancel_on_stop(stop, [&session] { session.cancel(); });
  auto unpack = [&] {
    try {
      while (auto result = session.next_row_group()) {
        std::lock_guard lock(mutex);
        results.push_back(std::move(result));
      }
    } catch (...) {
      {
        std::lock_guard lock(mutex);
        if (!failure) failure = std::current_exception();
      }
      session.cancel();
    }
  };
  {
    std::vector<std::jthread> helpers;
    for (unsigned i = 1; i < threads; ++i) {
      helpers.emplace_back(unpack);
    }
    unpack();
  }  // joins the helpers
  if (failure) std::rethrow_exception(failure);
  if (stop.stop_requested()) throw std::runtime_error("scan materialization cancelled");
  return results;
}

/// Put the results in split order, so the table's rows follow the split's row groups.
void sort_by_split_order(std::vector<std::shared_ptr<slice_rt::RowGroupScanResult>>& results,
                         std::map<std::pair<std::string, uint32_t>, std::size_t> const& order)
{
  auto position = [&](slice_rt::RowGroupScanResult const& result) {
    auto const found = order.find({result.file_path, result.rg_idx});
    if (found == order.end())
      throw std::logic_error("Espresso returned row group " + std::to_string(result.rg_idx) + " of " +
                             result.file_path + ", which the split did not request");
    return found->second;
  };
  for (auto const& result : results) {
    static_cast<void>(position(*result));  // reject an unknown row group before sorting
  }
  std::stable_sort(results.begin(), results.end(), [&](auto const& a, auto const& b) {
    return position(*a) < position(*b);
  });
}

/// Decode one split on the SmartSSDs; see espresso_decoder.hpp.
decode_result decode_split(scan_state const& state,
                           parquet_gpu_ingestible const* key_ranges,
                           prepared_split const& split,
                           ::cuda::stream_ref stream,
                           rmm::device_async_resource_ref mr)
{
  // Step 1: the split must read the data columns the decoder was installed for.
  auto const& columns = split.plan->data_columns;
  if (columns.size() != state.projection_leaves.size())
    throw std::logic_error("Espresso: split reads " + std::to_string(columns.size()) +
                           " data columns, the decoder was installed for " +
                           std::to_string(state.projection_leaves.size()));
  for (std::size_t d = 0; d < columns.size(); ++d) {
    if (columns[d].primary_idx != state.projection_leaves[d])
      throw std::logic_error("Espresso: data column " + columns[d].name + " moved after install");
  }

  // Step 2: requests for the row groups left, one session over them, all results in split order.
  auto const requested = build_requests(state, split, row_groups_to_read(split, key_ranges));
  std::vector<std::shared_ptr<slice_rt::RowGroupScanResult>> results;
  if (!requested.requests.empty()) {
    auto const started = std::chrono::steady_clock::now();
    // Card check mode (SIRIUS_ESPRESSO_GPU_LANDING_CHECK): lend the GPU buffers before the first session opens a card.
    prepare_gpu_landing_check(stream, mr);
    auto& runtime      = slice_rt::SliceHostRuntime::shared_instance();
    auto session       = runtime.create_scan_session(requested.requests,
                                               /*preserve_string_dict=*/false,
                                               /*preserve_numeric_dict=*/false);
    results            = drain(*session, state.unpack_threads, split.stop);
    std::chrono::duration<double> const wall = std::chrono::steady_clock::now() - started;
    runtime.append_scan_telemetry_jsonl(state.label,
                                        session->aggregated_stats(),
                                        wall.count(),
                                        requested.requests.size(),
                                        requested.planned_row_groups);
    sort_by_split_order(results, requested.order);
  }

  // Step 3: one cuDF table; the cards applied every pushed filter exactly only when the scan
  // setup said so, otherwise Sirius evaluates the whole filter on the GPU.
  decode_result decoded;
  decoded.batch.table =
    owning_table_view{results_to_table(results, state.column_types, pinned_staging_pool::shared(), stream, mr)};
  decoded.batch.state = state.filters_exact_on_cards ? filter_state::ROW_FILTERED : filter_state::UNFILTERED;
  return decoded;
}

}  // namespace

decode_fn make_decoder(std::shared_ptr<scan_state const> state, parquet_gpu_ingestible const* key_ranges)
{
  return [state = std::move(state), key_ranges](prepared_split const& split,
                                                materializer_inputs const&,
                                                cucascade::memory::memory_space const&,
                                                ::cuda::stream_ref stream,
                                                rmm::device_async_resource_ref mr) {
    try {
      return decode_split(*state, key_ranges, split, stream, mr);
    } catch (rmm::out_of_memory const&) {
      throw;  // Sirius retries a task that ran out of GPU memory; keep the type it retries on.
    } catch (std::exception const& error) {
      throw std::runtime_error("Espresso scan of " + state->label + " failed: " + error.what());
    }
  };
}

}  // namespace sirius::op::scan::espresso_scan
