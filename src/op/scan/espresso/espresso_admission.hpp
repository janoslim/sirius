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

#pragma once

// Pure-GPU admission and predicate lowering policy for Sirius Espresso scans (SRP / OCP).
//
// Purpose:
//   Decide upfront whether a Sirius Parquet scan can execute 100% on SmartSSDs + GPU unpack with
//   zero host-CPU fallback, and lower pushed SQL filters into card predicates while stripping any
//   string predicate the host runtime would defer to the host CPU (`UNFILTERED` -> Sirius GPU filter).
// Inputs : Sirius table bind info, scan plan, parsed Parquet file footers, projection leaves.
// Output : Empty reason string when admitted (or diagnostic reason explaining why the scan stays on
//          Sirius's GPU cuDF Parquet reader) and per-file, per-row-group card predicate lists.

#include "op/scan/parquet_scan_types.hpp"

#include <slice_host_runtime.hpp>
#include <table_filter_lowering.hpp>

#include <duckdb/common/vector.hpp>

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace sirius::op::scan::espresso_scan {

namespace slice_rt = ::espresso::slice_rt;
namespace lowering = ::espresso::table_filter_lowering;

/// Per-file, per-row-group card predicates (null entry = row group pruned by min/max statistics).
using PredicatePlan =
  std::vector<std::vector<std::shared_ptr<std::vector<slice_rt::PredicateChunkSpec> const>>>;

/**
 * @brief Stateless pure-GPU scan admission and filter-lowering policy.
 */
class GpuScanAdmissionPolicy {
 public:
  /// Parquet encoding bits unsupported by SmartSSD + GPU unpack (`DELTA_BYTE_ARRAY=7`, `BYTE_STREAM_SPLIT=9`).
  static constexpr std::uint32_t k_unsupported_encoding_mask = (1u << 7) | (1u << 9);
  /// Uncompressed chunk bound beyond which non-dictionary columns under predicates enter host `complex_rgs`.
  static constexpr std::int64_t k_max_nondict_predicate_uncompressed_bytes = 40ll << 20;
  /// Compressed row-group bound beyond which single-slot predicate waves enter host `complex_rgs`.
  static constexpr std::int64_t k_max_predicate_rg_compressed_bytes = 60ll << 20;

  /// Evaluate scan structure and SmartSSD mount paths without touching Parquet footers.
  [[nodiscard]] std::string evaluate_structure(parquet_ingestible_table_info const& info,
                                               scan_plan const& plan) const;

  /// Verify every file's Parquet leaf names and DuckDB-mapped types match Sirius's bound schema.
  [[nodiscard]] std::string evaluate_schema(
    parquet_ingestible_table_info const& info,
    std::span<std::shared_ptr<slice_rt::ParquetFileMeta const> const> files) const;

  /// True iff the host runtime would defer @p candidate to host CPU (`GPU_RG_HOST_DEFERRED_STRING_PREDICATES`).
  [[nodiscard]] static bool would_defer_predicate_to_host(
    slice_rt::ParquetRowGroupMeta const& row_group,
    std::span<slice_rt::PredicateChunkSpec const> predicates,
    slice_rt::PredicateChunkSpec const& candidate) noexcept;

  /// Lower pushed DuckDB filters into hardware-only card predicates; strips host-deferred string predicates.
  [[nodiscard]] PredicatePlan lower_card_predicates(parquet_ingestible_table_info const& info,
                                                    lowering::ScanSchema const& schema,
                                                    duckdb::vector<duckdb::column_t> const& column_ids,
                                                    bool& filters_exact_on_cards) const;

  /// Verify every active column chunk is executable on SmartSSDs + GPU unpack without host CPU fallback.
  [[nodiscard]] std::string evaluate_gpu_chunks(
    std::span<std::shared_ptr<slice_rt::ParquetFileMeta const> const> files,
    std::span<std::uint32_t const> projection_leaves,
    PredicatePlan const& predicates) const;
};

}  // namespace sirius::op::scan::espresso_scan
