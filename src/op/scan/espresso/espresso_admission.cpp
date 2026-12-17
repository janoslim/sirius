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

// Pure-GPU scan admission and predicate lowering implementation (see espresso_admission.hpp).

#include "op/scan/espresso/espresso_admission.hpp"

#include "helper/type_conversions.hpp"
#include "op/scan/espresso/espresso_scan.hpp"

#include <dual_ring_program.hpp>

#include <duckdb/common/constants.hpp>

#include <algorithm>
#include <set>

namespace sirius::op::scan::espresso_scan {

namespace {

namespace dr = ::verilator_slice::dual_ring;

/// True when @p intervals encodes a compiled Dual-Ring string matcher bytecode program.
bool is_dual_ring_program(std::vector<slice_rt::Interval64> const& intervals) noexcept
{
  return !intervals.empty() && (static_cast<std::uint64_t>(intervals[0].low) & 0xFFFFull) == dr::DUAL_RING_STR_MAGIC;
}

/// Mirror `host_string_predicates.hpp` empty-string guard: non-dictionary byte-reading Dual-Ring programs
/// that can match empty strings are deferred by the runtime unless min-max stats prove empty strings absent.
bool needs_empty_string_guard(slice_rt::ParquetColumnChunkMeta const& chunk,
                              slice_rt::PredicateChunkSpec const& predicate) noexcept
{
  if (predicate.host_only) { return true; }
  if (!predicate.is_string_matcher) { return false; }
  if (chunk.has_dictionary_page) { return false; }
  if (chunk.has_min_max && !chunk.min_bytes.empty()) { return false; }
  if (!is_dual_ring_program(predicate.intervals)) { return true; }
  auto const hdr = dr::unpack_str_header({predicate.intervals[0].low, predicate.intervals[0].high});
  bool const reads_no_bytes =
    hdr.empty_impossible || hdr.str_op == dr::STR_OP_LEN_ONLY || hdr.str_op == dr::STR_OP_MATCH_ALL;
  return !reads_no_bytes;
}

/// True when @p predicate uses the ring-NFA string matcher with possible empty-string sensitivity.
bool is_ring_nfa_program(slice_rt::PredicateChunkSpec const& predicate) noexcept
{
  if (!predicate.is_string_matcher || predicate.host_only || !is_dual_ring_program(predicate.intervals)) {
    return false;
  }
  auto const hdr = dr::unpack_str_header({predicate.intervals[0].low, predicate.intervals[0].high});
  return hdr.str_op == dr::STR_OP_RING_NFA && !hdr.empty_impossible;
}

}  // namespace

std::string GpuScanAdmissionPolicy::evaluate_structure(parquet_ingestible_table_info const& info,
                                                       scan_plan const& plan) const
{
  if (!plan.virtual_columns.empty()) { return "virtual column"; }
  if (plan.has_partitions()) { return "hive partition column"; }
  if (plan.data_columns.empty() || plan.carrier_batch_index) { return "no data column (row count only)"; }
  if (info.field_mapping_requirements || info.physical_schema) { return "field-id mapped schema"; }
  for (auto const& column : info.column_ids) {
    if (column.HasChildren() || column.IsPushdownExtract()) { return "nested column"; }
    if (column.IsVirtualColumn() && column.GetPrimaryIndex() != duckdb::COLUMN_IDENTIFIER_EMPTY) {
      return "virtual column " + std::to_string(column.GetPrimaryIndex());
    }
  }
  if (info.resolved_file_paths.empty()) { return "no files"; }
  for (auto const& path : info.resolved_file_paths) {
    if (!on_smartssd_mount(path)) { return "file not on a SmartSSD mount: " + path; }
  }
  return {};
}

std::string GpuScanAdmissionPolicy::evaluate_schema(
  parquet_ingestible_table_info const& info,
  std::span<std::shared_ptr<slice_rt::ParquetFileMeta const> const> files) const
{
  for (auto const& file : files) {
    if (file->leaves.size() != info.names.size()) {
      return file->original_path + " has " + std::to_string(file->leaves.size()) + " columns, Sirius " +
             std::to_string(info.names.size());
    }
    for (std::size_t i = 0; i < file->leaves.size(); ++i) {
      auto const& leaf = file->leaves[i];
      if (leaf.name != info.names[i]) {
        return "column " + info.names[i] + " is " + leaf.name + " in " + file->original_path;
      }
      auto const espresso_type = lowering::map_parquet_leaf_to_duckdb(leaf);
      auto const sirius_type   = sirius::to_duckdb(info.returned_types[i]);
      if (espresso_type != sirius_type) {
        return "column " + leaf.name + " is " + espresso_type.ToString() + " for Espresso and " +
               sirius_type.ToString() + " for Sirius";
      }
    }
  }
  return {};
}

bool GpuScanAdmissionPolicy::would_defer_predicate_to_host(
  slice_rt::ParquetRowGroupMeta const& row_group,
  std::span<slice_rt::PredicateChunkSpec const> predicates,
  slice_rt::PredicateChunkSpec const& candidate) noexcept
{
  if (candidate.leaf_idx >= row_group.columns.size()) { return false; }
  auto const& chunk = row_group.columns[candidate.leaf_idx];
  if (needs_empty_string_guard(chunk, candidate)) { return true; }
  if (chunk.has_dictionary_page || !is_ring_nfa_program(candidate)) { return false; }
  for (auto const& other : predicates) {
    if (&other == &candidate || other.leaf_idx >= row_group.columns.size()) { continue; }
    auto const& other_chunk = row_group.columns[other.leaf_idx];
    bool const other_on_host =
      needs_empty_string_guard(other_chunk, other) ||
      (!other_chunk.has_dictionary_page && is_ring_nfa_program(other));
    if (!other_on_host) { return true; }
  }
  return false;
}

PredicatePlan GpuScanAdmissionPolicy::lower_card_predicates(
  parquet_ingestible_table_info const& info,
  lowering::ScanSchema const& schema,
  duckdb::vector<duckdb::column_t> const& column_ids,
  bool& filters_exact_on_cards) const
{
  PredicatePlan predicates(schema.files.size());
  for (std::size_t f = 0; f < schema.files.size(); ++f) {
    predicates[f].resize(schema.files[f]->row_groups.size());
  }

  // Step 1: lower DuckDB TableFilterSet via Espresso's shared lowering library (no host join lookups).
  lowering::LoweringOptions options;
  options.host_join_filter_lookups = false;
  auto lowered                     = lowering::lower_table_filters(info.table_filters.get(), column_ids, schema, options);
  if (!lowered.always_false) {
    lowering::plan_row_group_predicates(lowered, column_ids, info.projection_ids, schema);
  }
  if (lowered.always_false) {
    filters_exact_on_cards = true;
    return predicates;
  }

  // Step 2: strip predicates the host runtime would defer to CPU so directory.flags stays 0 and Sirius runs
  // the residual filter on the GPU (`filter_state::UNFILTERED`).
  bool stripped_host_deferred = false;
  for (auto& row_group : lowered.row_groups) {
    auto const& file         = *schema.files[row_group.file_index];
    auto const& rg_meta      = file.row_groups[row_group.rg_pos];
    auto const parquet_index = rg_meta.row_group_idx;

    std::vector<slice_rt::PredicateChunkSpec> hw_only;
    hw_only.reserve(row_group.predicates.size());
    for (auto& predicate : row_group.predicates) {
      if (would_defer_predicate_to_host(rg_meta, row_group.predicates, predicate)) {
        stripped_host_deferred = true;
      } else {
        hw_only.push_back(std::move(predicate));
      }
    }
    predicates[row_group.file_index].at(parquet_index) =
      std::make_shared<std::vector<slice_rt::PredicateChunkSpec> const>(std::move(hw_only));
  }

  auto const is_exact = [](lowering::FilterCheck check) { return check == lowering::FilterCheck::ExactOnCard; };
  filters_exact_on_cards =
    !stripped_host_deferred && lowered.post_filters.entries.empty() && lowered.multi_column_residuals.empty() &&
    std::all_of(lowered.column_filter_checks.begin(),
                lowered.column_filter_checks.end(),
                [&](auto const& filter) { return is_exact(filter.check); }) &&
    std::all_of(lowered.multi_column_filter_checks.begin(), lowered.multi_column_filter_checks.end(), is_exact);
  return predicates;
}

std::string GpuScanAdmissionPolicy::evaluate_gpu_chunks(
  std::span<std::shared_ptr<slice_rt::ParquetFileMeta const> const> files,
  std::span<std::uint32_t const> projection_leaves,
  PredicatePlan const& predicates) const
{
  for (std::size_t f = 0; f < files.size(); ++f) {
    auto const& file = *files[f];
    for (auto const& rg : file.row_groups) {
      auto const& rg_preds = predicates[f].at(rg.row_group_idx);
      if (!rg_preds) { continue; }  // pruned by min/max statistics
      std::set<std::uint32_t> active_leaves(projection_leaves.begin(), projection_leaves.end());
      for (auto const& ps : *rg_preds) {
        active_leaves.insert(ps.leaf_idx);
      }
      std::int64_t total_rg_compressed = 0;
      for (std::uint32_t leaf : active_leaves) {
        auto const& chunk = rg.columns.at(leaf);
        total_rg_compressed += chunk.total_compressed_size;
        if (chunk.codec != slice_rt::PARQUET_CODEC_UNCOMPRESSED && chunk.codec != slice_rt::PARQUET_CODEC_SNAPPY) {
          return "column " + file.leaves[leaf].name + " uses unsupported codec " + std::to_string(chunk.codec);
        }
        if ((chunk.encodings_mask & k_unsupported_encoding_mask) != 0u) {
          return "column " + file.leaves[leaf].name + " uses unsupported Parquet encoding";
        }
        if (slice_rt::unproven_dictionary_chunk(chunk)) {
          return "column " + file.leaves[leaf].name + " has unproven dictionary pages (needs GPU cuDF reader)";
        }
        if (!rg_preds->empty() && !chunk.has_dictionary_page &&
            chunk.total_uncompressed_size > k_max_nondict_predicate_uncompressed_bytes) {
          return "column " + file.leaves[leaf].name + " exceeds single-pass card page limit under predicates";
        }
      }
      if (!rg_preds->empty() && total_rg_compressed > k_max_predicate_rg_compressed_bytes) {
        return "row group compressed input exceeds single-slot card limit under predicates";
      }
    }
  }
  return {};
}

}  // namespace sirius::op::scan::espresso_scan
