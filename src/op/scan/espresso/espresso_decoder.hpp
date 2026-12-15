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

// The Espresso replacement decoder of one Parquet scan (phase 1: filters and decode, no join
// filters). parquet_scan_core calls it in place of the cuDF reader for every split of the scan:
//   1. one RowGroupScanRequest per row group of the split that the dynamic filters' key ranges and
//      Espresso's own min/max pruning leave, with the scan's card predicates and page filters;
//   2. one Espresso ScanSession over those requests, drained by a few helper threads;
//   3. the results, in split order, staged and copied to the GPU (espresso_columns.hpp).
// The table goes back UNFILTERED, so Sirius evaluates the scan's whole filter on the GPU, unless
// every pushed filter was applied exactly on the cards (ROW_FILTERED).
//
// Inputs : the scan state built once when the decoder is installed (espresso_scan.cpp).
// Output : a decode_fn for parquet_scan_core::set_decode_override.

#include "op/scan/shared_materializer.hpp"

#include <slice_host_runtime.hpp>

#include <cudf/types.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace sirius::op::scan {
class parquet_gpu_ingestible;
}

namespace sirius::op::scan::espresso_scan {

namespace slice_rt = ::espresso::slice_rt;

/// Everything the decoder needs about one scan, fixed when the decoder is installed.
struct scan_state {
  /// Table directory of the scan's files, for logs and telemetry labels.
  std::string label;
  /// Footers in the scan's file order (Sirius's resolved_file_paths order, so
  /// row_group_slice::file_index indexes them).
  std::vector<std::shared_ptr<slice_rt::ParquetFileMeta const>> files;
  /// For file i and Parquet row group g: the card predicates of that row group, or no entry when
  /// Espresso's min/max pruning proved that it holds no matching row.
  std::vector<std::vector<std::shared_ptr<std::vector<slice_rt::PredicateChunkSpec> const>>> predicates;
  /// Page-index filters shared by every row group (null: read whole column chunks).
  std::shared_ptr<std::vector<slice_rt::PageIndexFilter> const> page_filters;
  /// Parquet leaf of each of Sirius's data columns, in scan_plan::data_columns order.
  std::vector<uint32_t> projection_leaves;
  /// cuDF type Sirius expects for each data column, in the same order.
  std::vector<cudf::data_type> column_types;
  /// Every pushed filter is applied exactly on the cards, so the batch is ROW_FILTERED.
  bool filters_exact_on_cards = false;
  /// Threads that unpack the session's row groups (`ESPRESSO_SIRIUS_UNPACK_THREADS`, design 4.4).
  unsigned unpack_threads = 4;
};

/**
 * @brief The replacement decoder of one scan.
 *
 * @p key_ranges names the scan's ingestible: the decoder asks it which row groups the dynamic
 * filters' key ranges leave, as the cuDF reader does. The ingestible owns the decoder, so the raw
 * pointer never dangles.
 */
[[nodiscard]] decode_fn make_decoder(std::shared_ptr<scan_state const> state,
                                     parquet_gpu_ingestible const* key_ranges);

}  // namespace sirius::op::scan::espresso_scan
