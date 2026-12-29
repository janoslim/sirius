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
 * @file espresso_row_group_pruning.hpp
 * @brief Leaves out row groups in which no row can pass what the SmartSSD cards filter by.
 *
 * It compares the conditions with the smallest and largest value of the column in the file footer.
 * Without the cards cuDF does this on the GPU. A scan of the cards keeps the GPU busy, and there
 * the few kernels took 3 ms per file, one file after the other, while the cards waited for files.
 */
#pragma once

#include "flowcsd/scan_row_conditions.hpp"

#include <cudf/io/parquet_schema.hpp>
#include <cudf/types.hpp>

#include <vector>

namespace sirius::op::scan {

/// The row groups of @p row_groups that may hold a row which passes all @p conditions. Conditions
/// that these statistics cannot answer (negated, other than a prefix, ignoring case) keep all but
/// those with nothing but NULL in the column.
[[nodiscard]] std::vector<cudf::size_type> row_groups_that_may_pass(
  cudf::io::parquet::FileMetaData const& footer,
  std::vector<cudf::size_type> const& row_groups,
  flowcsd::scan_row_conditions const& conditions);

}  // namespace sirius::op::scan
