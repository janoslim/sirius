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

#include "op/scan/espresso/espresso_scan.hpp"

#include "cudf/cudf_utils.hpp"
#include "helper/type_conversions.hpp"
#include "op/scan/espresso/espresso_columns.hpp"
#include "op/scan/espresso/espresso_decoder.hpp"
#include "op/scan/parquet_gpu_ingestible.hpp"
#include "op/scan/parquet_scan_types.hpp"

#include <config/env_flags.hpp>
#include <slice_host_runtime.hpp>
#include <table_filter_lowering.hpp>

#include <duckdb/common/constants.hpp>

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace sirius::op::scan::espresso_scan {

namespace {

namespace lowering = ::espresso::table_filter_lowering;

constexpr char k_switch_env[]         = "SIRIUS_ESPRESSO";
constexpr char k_unpack_threads_env[] = "SIRIUS_ESPRESSO_UNPACK_THREADS";
constexpr unsigned k_default_unpack_threads = 4;  // design 4.4: K helper threads, measured in phase 1
constexpr unsigned k_max_unpack_threads     = 64;
constexpr char k_off_reason[]         = "SIRIUS_ESPRESSO is off";

/// SIRIUS_ESPRESSO_UNPACK_THREADS, or the default when unset; throws for anything but 1..64.
unsigned unpack_threads()
{
  char const* text = std::getenv(k_unpack_threads_env);
  if (text == nullptr || text[0] == '\0') return k_default_unpack_threads;
  std::string_view const value(text);
  unsigned threads = 0;
  auto const [end, error] = std::from_chars(value.data(), value.data() + value.size(), threads);
  if (error != std::errc{} || end != value.data() + value.size() || threads == 0 ||
      threads > k_max_unpack_threads)
    throw std::runtime_error(std::string(k_unpack_threads_env) + " must be 1.." +
                             std::to_string(k_max_unpack_threads) + ", got '" + text + "'");
  return threads;
}

/// Directory of the scan's first file: the table label of logs and telemetry lines.
std::string table_label(std::vector<std::string> const& paths)
{
  if (paths.empty()) return "<no files>";
  return std::filesystem::path(paths.front()).parent_path().string();
}

/// Why the scan's shape keeps the cuDF reader, from the plan and the bind data alone (no I/O);
/// empty when Espresso may read it. Mirrors the DuckDB extension's `native_route_reason`.
std::string structural_reason(parquet_ingestible_table_info const& info, scan_plan const& plan)
{
  if (!plan.virtual_columns.empty()) return "virtual column";
  if (plan.has_partitions()) return "hive partition column";
  if (plan.data_columns.empty() || plan.carrier_batch_index) return "no data column (row count only)";
  if (info.field_mapping_requirements || info.physical_schema) return "field-id mapped schema";
  for (auto const& column : info.column_ids) {
    if (column.HasChildren() || column.IsPushdownExtract()) return "nested column";
    if (column.IsVirtualColumn() && column.GetPrimaryIndex() != duckdb::COLUMN_IDENTIFIER_EMPTY)
      return "virtual column " + std::to_string(column.GetPrimaryIndex());
  }
  if (info.resolved_file_paths.empty()) return "no files";
  for (auto const& path : info.resolved_file_paths) {
    if (!on_smartssd_mount(path)) return "file not on a SmartSSD mount: " + path;
  }
  return {};
}

/// Why the files' footers do not match Sirius's schema column for column (name and type); empty
/// when every file matches. Mirrors the DuckDB extension's `schema_mismatch_reason`, file by file.
std::string schema_reason(parquet_ingestible_table_info const& info,
                          std::vector<std::shared_ptr<slice_rt::ParquetFileMeta const>> const& files)
{
  for (auto const& file : files) {
    if (file->leaves.size() != info.names.size())
      return file->original_path + " has " + std::to_string(file->leaves.size()) + " columns, Sirius " +
             std::to_string(info.names.size());
    for (std::size_t i = 0; i < file->leaves.size(); ++i) {
      auto const& leaf = file->leaves[i];
      if (leaf.name != info.names[i]) return "column " + info.names[i] + " is " + leaf.name + " in " + file->original_path;
      auto const espresso_type = lowering::map_parquet_leaf_to_duckdb(leaf);
      auto const sirius_type   = sirius::to_duckdb(info.returned_types[i]);
      if (espresso_type != sirius_type)
        return "column " + leaf.name + " is " + espresso_type.ToString() + " for Espresso and " +
               sirius_type.ToString() + " for Sirius";
    }
  }
  return {};
}

/// Card predicates per file and Parquet row group, from the module the DuckDB extension also uses;
/// sets @p exact when every pushed filter is applied exactly on the cards.
std::vector<std::vector<std::shared_ptr<std::vector<slice_rt::PredicateChunkSpec> const>>> lower_filters(
  parquet_ingestible_table_info const& info,
  lowering::ScanSchema const& schema,
  duckdb::vector<duckdb::column_t> const& column_ids,
  bool& exact)
{
  std::vector<std::vector<std::shared_ptr<std::vector<slice_rt::PredicateChunkSpec> const>>> predicates(
    schema.files.size());
  for (std::size_t f = 0; f < schema.files.size(); ++f) {
    predicates[f].resize(schema.files[f]->row_groups.size());
  }
  // Phase 1 has no join filters: DuckDB's optional join filters are neither lowered nor kept as
  // post-scan filters, so the lowering reports only what the required filters need.
  lowering::LoweringOptions options;
  options.host_join_filter_lookups = false;
  auto lowered = lowering::lower_table_filters(info.table_filters.get(), column_ids, schema, options);
  if (!lowered.always_false) {
    lowering::plan_row_group_predicates(lowered, column_ids, info.projection_ids, schema);
  }
  if (lowered.always_false) {
    exact = true;  // no row group is read, so nothing is left to check
    return predicates;
  }
  for (auto& row_group : lowered.row_groups) {
    auto const& file = *schema.files[row_group.file_index];
    auto const parquet_index = file.row_groups[row_group.rg_pos].row_group_idx;
    predicates[row_group.file_index].at(parquet_index) =
      std::make_shared<std::vector<slice_rt::PredicateChunkSpec> const>(std::move(row_group.predicates));
  }
  auto const is_exact = [](lowering::FilterCheck check) { return check == lowering::FilterCheck::ExactOnCard; };
  exact = lowered.post_filters.entries.empty() && lowered.multi_column_residuals.empty() &&
          std::all_of(lowered.column_filter_checks.begin(), lowered.column_filter_checks.end(),
                      [&](auto const& filter) { return is_exact(filter.check); }) &&
          std::all_of(lowered.multi_column_filter_checks.begin(), lowered.multi_column_filter_checks.end(), is_exact);
  return predicates;
}

/// Print why a scan keeps the cuDF reader, the way the DuckDB extension reports a native scan.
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
  if (!enabled()) return k_off_reason;
  auto const& info  = dynamic_cast<parquet_ingestible_table_info const&>(ingestible.table_info());
  auto const& plan  = ingestible.plan();
  auto const label  = table_label(info.resolved_file_paths);

  // Step 1: the scan's shape, then the files' own footers against Sirius's schema.
  auto reason = structural_reason(info, plan);
  if (!reason.empty()) {
    report_cudf_reader(label, reason);
    return reason;
  }
  auto files = slice_rt::parse_parquet_metadata_batch(info.resolved_file_paths);
  reason     = schema_reason(info, files);

  // Step 2: the data columns Sirius reads, as leaves and as the cuDF types it expects.
  auto state   = std::make_shared<scan_state>();
  state->label = label;
  for (auto const& column : plan.data_columns) {
    if (!reason.empty()) break;
    auto const leaf = static_cast<uint32_t>(column.primary_idx);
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

  // Step 3: the pushed filters as card predicates, page filters and the exactness verdict.
  std::vector<duckdb::LogicalType> leaf_types;
  for (auto const& leaf : files.front()->leaves) {
    leaf_types.push_back(lowering::map_parquet_leaf_to_duckdb(leaf));
  }
  duckdb::vector<duckdb::column_t> column_ids;
  for (auto const& column : info.column_ids) {
    column_ids.push_back(column.GetPrimaryIndex());
  }
  lowering::ScanSchema const schema{files, files.front()->leaves, leaf_types};
  state->predicates     = lower_filters(info, schema, column_ids, state->filters_exact_on_cards);
  state->page_filters   = lowering::build_page_index_filters(info.table_filters.get(), column_ids, schema);
  state->unpack_threads = unpack_threads();
  state->files          = std::move(files);

  // Step 4: hand the splits to Espresso, and keep the scan manager from reading their bytes ahead.
  std::fprintf(stderr,
               "sirius_espresso: scan of %s decoded by Espresso (%zu files, %zu data columns, filters %s)\n",
               label.c_str(), state->files.size(), state->projection_leaves.size(),
               state->filters_exact_on_cards ? "exact on the cards" : "rechecked on the GPU");
  ingestible.set_decoder_reads_files();
  ingestible.set_decode_override(make_decoder(std::move(state), &ingestible));
  return {};
}

void on_extension_load()
{
  if (!enabled()) return;
  if (slice_rt::env_switch(slice_rt::EAGER_INIT_ENV, /*unset_value=*/false)) {
    static_cast<void>(slice_rt::SliceHostRuntime::shared_instance());
  }
}

}  // namespace sirius::op::scan::espresso_scan
