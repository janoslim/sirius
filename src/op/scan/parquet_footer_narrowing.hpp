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

/**
 * @file parquet_footer_narrowing.hpp
 * @brief Plan-time proof of 4-byte INT32 / DECIMAL32 scan carriers from Parquet footer statistics.
 *
 * Purpose: when an unpinned Parquet scan projects a 64-bit DECIMAL(p, s) or BIGINT column whose
 *          values are proven non-null and whose bounds across every file and every non-empty row
 *          group lie within `[INT32_MIN + 1, INT32_MAX]`, the SmartSSD card unpacker can emit a 4-byte
 *          `DECIMAL32(-s)` or `INT32` column directly into GPU HBM — cutting scan HBM write traffic
 *          and downstream projection/aggregation HBM read traffic by 50% without any intermediate
 *          8-byte materialization or column-name hardcoding.
 */

#pragma once

#include "helper/logical_type.hpp"

#include <cudf/io/parquet_schema.hpp>
#include <cudf/types.hpp>

#include <memory>
#include <span>
#include <string>
#include <vector>

namespace sirius::op::scan {

/**
 * @brief Prove which projected output columns of a Parquet scan safely fit in 4-byte `DECIMAL32`
 *        or `INT32` carriers across every file and row group in @p footers.
 *
 * Safety contract (zero column/table/query hardcoding):
 * - Every entry of @p footers must be non-null, and @p footers must be non-empty.
 * - Columns marked true in @p gpu_filtered_outputs (evaluated by a GPU residual filter inside the
 *   scan reader) retain their native carrier.
 * - Only top-level, non-repeated `INT32` or `INT64` Parquet leaves whose logical/converted decimal
 *   scale (for `DECIMAL64`) or signed-integer annotation (for `INT64`) matches @p logical_types are
 *   eligible.
 * - Every non-empty row group must have one slot per row and zero NULLs. A missing `null_count`
 *   is accepted only for a top-level REQUIRED leaf. All-null chunks also veto narrowing.
 * - Each such group needs signed `min_value`/`max_value` (with `ColumnOrder::TYPE_ORDER`) or
 *   signed `min`/`max` within `[INT32_MIN + 1, INT32_MAX]`. At least one group must be non-empty.
 *   These bounds cover referenced values only, not unused dictionary entries.
 *
 * @return Vector of one `cudf::data_type` per output column when at least one column narrows, or an
 *         empty vector when all columns keep their native carrier.
 */
[[nodiscard]] std::vector<cudf::data_type> prove_parquet_int32_carriers(
  std::span<std::shared_ptr<cudf::io::parquet::FileMetaData const> const> footers,
  std::span<std::string const> column_names,
  std::span<sirius::logical_type const> logical_types,
  std::vector<bool> const& gpu_filtered_outputs = {});

}  // namespace sirius::op::scan
