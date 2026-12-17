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

// Install Espresso's pure-GPU direct-landing + GPU-unpack decoder on eligible Sirius Parquet scans.
//
// Purpose:
//   Compose `GpuScanAdmissionPolicy` (structure, schema, filter lowering, GPU chunk checks) with
//   `make_prefetcher`, `make_split_listener`, and `make_decoder` so eligible SmartSSD scans execute
//   100% on SmartSSDs + GPU unpack while ineligible scans stay on Sirius's GPU cuDF Parquet reader.
// Inputs : `parquet_gpu_ingestible` bound by Sirius's physical plan generator.
// Output : Empty string when installed, or the diagnostic reason for staying on Sirius's cuDF reader.

#include "op/scan/espresso/espresso_scan.hpp"

#include "cudf/cudf_utils.hpp"
#include "helper/type_conversions.hpp"
#include "op/scan/espresso/espresso_admission.hpp"
#include "op/scan/espresso/espresso_columns.hpp"
#include "op/scan/espresso/espresso_decoder.hpp"
#include "op/scan/espresso/espresso_gpu_receive.hpp"
#include "op/scan/espresso/espresso_qpu_telemetry.hpp"
#include "op/scan/parquet_gpu_ingestible.hpp"

#include <config/env_flags.hpp>
#include <slice_host_runtime.hpp>
#include <table_filter_lowering.hpp>

#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace sirius::op::scan::espresso_scan {

namespace {

namespace lowering = ::espresso::table_filter_lowering;

constexpr char k_switch_env[] = "SIRIUS_ESPRESSO";
constexpr char k_off_reason[] = "SIRIUS_ESPRESSO is off";

/// Directory of the scan's first file: the table label of logs and telemetry lines.
std::string table_label(std::vector<std::string> const& paths)
{
  if (paths.empty()) { return "<no files>"; }
  return std::filesystem::path(paths.front()).parent_path().string();
}

/// Print why a scan stays on Sirius's GPU cuDF reader.
void report_cudf_reader(std::string const& label, std::string const& reason)
{
  std::fprintf(stderr, "sirius_espresso: scan of %s stays on Sirius's cuDF Parquet reader (%s)\n",
               label.c_str(), reason.c_str());
}

}  // namespace

bool enabled() { return slice_rt::env_switch(k_switch_env, /*unset_value=*/false); }

bool on_smartssd_mount(std::string_view path) { return path.starts_with(slice_rt::kLakePrefix); }

std::string install_decoder(parquet_gpu_ingestible& ingestible)
{
  if (!enabled()) { return k_off_reason; }
  std::uint64_t const install_start_ns = qpu_telemetry::enabled() ? qpu_telemetry::monotonic_now_ns() : 0u;
  struct InstallPlanGuard {
    std::uint64_t start_ns;
    std::string const* label_ptr = nullptr;
    ~InstallPlanGuard()
    {
      if (start_ns != 0u && qpu_telemetry::enabled()) {
        qpu_telemetry::record_engine_interval(
          slice_rt::EngineIntervalKind::HOST_RUNTIME_PLAN_INIT,
          "sirius_install_decoder:" + (label_ptr ? *label_ptr : std::string("unknown")),
          start_ns,
          qpu_telemetry::monotonic_now_ns());
      }
    }
  } install_plan_guard{install_start_ns, nullptr};
  auto const& info = dynamic_cast<parquet_ingestible_table_info const&>(ingestible.table_info());
  auto const& plan = ingestible.plan();
  auto const label = table_label(info.resolved_file_paths);
  install_plan_guard.label_ptr = &label;
  GpuScanAdmissionPolicy const policy;

  // Step 1: validate scan structure and match Parquet footers against Sirius's bound schema.
  auto reason = policy.evaluate_structure(info, plan);
  if (!reason.empty()) {
    report_cudf_reader(label, reason);
    return reason;
  }
  auto files = slice_rt::parse_parquet_metadata_batch(info.resolved_file_paths);
  reason     = policy.evaluate_schema(info, files);

  // Step 2: verify every projected column has a direct GPU-unpack conversion into its cuDF type.
  auto state   = std::make_shared<scan_state>();
  state->label = label;
  for (auto const& column : plan.data_columns) {
    if (!reason.empty()) { break; }
    auto const leaf = static_cast<std::uint32_t>(column.primary_idx);
    auto const type = sirius::require_cudf_type(info.returned_types.at(column.primary_idx));
    if (!can_convert(files.front()->leaves.at(leaf).hw_type, type)) {
      reason = "column " + column.name + " has no Espresso-to-cuDF conversion";
      break;
    }
    state->projection_leaves.push_back(leaf);
    state->column_types.push_back(type);
  }
  if (!reason.empty()) {
    report_cudf_reader(label, reason);
    return reason;
  }

  // Step 3: lower filters (never deferring string predicates to host CPU) and check pure-GPU chunk admission.
  std::vector<duckdb::LogicalType> leaf_types;
  leaf_types.reserve(files.front()->leaves.size());
  for (auto const& leaf : files.front()->leaves) {
    leaf_types.push_back(lowering::map_parquet_leaf_to_duckdb(leaf));
  }
  duckdb::vector<duckdb::column_t> column_ids;
  column_ids.reserve(info.column_ids.size());
  for (auto const& column : info.column_ids) {
    column_ids.push_back(column.GetPrimaryIndex());
  }
  lowering::ScanSchema const schema{files, files.front()->leaves, leaf_types};
  state->predicates   = policy.lower_card_predicates(info, schema, column_ids, state->filters_exact_on_cards);
  state->page_filters = lowering::build_page_index_filters(info.table_filters.get(), column_ids, schema);

  reason = policy.evaluate_gpu_chunks(files, state->projection_leaves, state->predicates);
  if (!reason.empty()) {
    report_cudf_reader(label, reason);
    return reason;
  }
  state->files = std::move(files);

  // Step 4: install pure-GPU direct-landing decoder and rolling GPU-landing split-head prefetcher.
  std::fprintf(stderr,
               "sirius_espresso: scan of %s decoded by Espresso pure-GPU direct+unpack (%zu files, %zu data columns, filters %s)\n",
               label.c_str(),
               state->files.size(),
               state->projection_leaves.size(),
               state->filters_exact_on_cards ? "exact on the cards" : "rechecked on the GPU");
  ingestible.set_decoder_reads_files();
  std::shared_ptr<scan_state const> shared_state = std::move(state);
  auto prefetch                                  = make_prefetcher(shared_state);
  if (prefetch) { ingestible.set_split_listener(make_split_listener(prefetch)); }
  ingestible.set_decode_override(make_decoder(std::move(shared_state), &ingestible, std::move(prefetch)));
  return {};
}

void on_extension_load()
{
  if (!enabled()) { return; }
  // When `SIRIUS_ESPRESSO_EAGER_CARDS` is set (e.g. `0,1,2,3,4,5,6,7` with `ESPRESSO_SLICE_EAGER_INIT=0` and
  // `ESPRESSO_SLICE_ACTIVE_CARDS` unset), register physical BAR1 GPU receive buffers first and then open each card
  // outside the timed query window so card lease/XRT/BAR1 setup never charges query latency.
  if (char const* cards = std::getenv("SIRIUS_ESPRESSO_EAGER_CARDS"); cards != nullptr && cards[0] != '\0') {
    auto manager  = GpuReceiveBufferManager::shared();
    auto& runtime = slice_rt::SliceHostRuntime::shared_instance();
    std::vector<std::uint32_t> eager_cards;
    std::string_view rem(cards);
    while (!rem.empty()) {
      std::size_t const sep = rem.find(',');
      std::string_view const tok = sep == std::string_view::npos ? rem : rem.substr(0, sep);
      if (!tok.empty()) {
        std::uint32_t card      = 0;
        auto const [end, error] = std::from_chars(tok.data(), tok.data() + tok.size(), card);
        if (error != std::errc{} || end != tok.data() + tok.size() || card >= slice_rt::NUM_SMARTSSD_CARDS) {
          throw std::runtime_error("SIRIUS_ESPRESSO_EAGER_CARDS: invalid card index '" + std::string(tok) + "'");
        }
        eager_cards.push_back(card);
      }
      if (sep == std::string_view::npos) { break; }
      rem.remove_prefix(sep + 1);
    }
    for (std::uint32_t const card : eager_cards) { static_cast<void>(manager->ensure_registered_card(card)); }
    for (std::uint32_t const card : eager_cards) { runtime.ensure_card_open(card); }
    return;
  }
  if (slice_rt::env_switch(slice_rt::EAGER_INIT_ENV, /*unset_value=*/false)) {
    static_cast<void>(slice_rt::SliceHostRuntime::shared_instance());
  }
}

}  // namespace sirius::op::scan::espresso_scan
