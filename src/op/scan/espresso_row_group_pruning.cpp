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

#include "op/scan/espresso_row_group_pruning.hpp"

#include "op/scan/key_range_pruning.hpp"
#include "op/scan/parquet_schema_mapping.hpp"

#include <algorithm>
#include <optional>
#include <string>
#include <string_view>

namespace sirius::op::scan {

namespace {

namespace pq = cudf::io::parquet;

/// What a LIKE pattern says about the beginning of a string.
struct pattern_start {
  std::string text;      ///< Up to the first wildcard
  bool is_whole = true;  ///< There is none, so the string equals the text
};

pattern_start start_of(std::string const& pattern)
{
  pattern_start start;
  for (std::size_t i = 0; i < pattern.size(); ++i) {
    if (pattern[i] == '%' || pattern[i] == '_') {
      start.is_whole = false;
      break;
    }
    if (pattern[i] == '\\' && i + 1 < pattern.size()) { ++i; }
    start.text += pattern[i];
  }
  return start;
}

/// Whether a string between @p bounds can match @p pattern.
bool may_match(text_bounds const& bounds, std::string const& pattern)
{
  auto const start = start_of(pattern);
  // Strings with this beginning lie between the beginning itself and all that continue it.
  bool const is_after_low = start.is_whole ? bounds.low <= start.text
                                           : bounds.low.substr(0, start.text.size()) <= start.text;
  return is_after_low && start.text <= bounds.high;
}

bool may_match(pq::FileMetaData const& footer,
               pq::RowGroup const& row_group,
               std::size_t chunk,
               flowcsd::string_match_condition const& condition)
{
  if (condition.negate || condition.fold_case) { return true; }
  auto const bounds = chunk_text_bounds(footer, row_group, chunk);
  return !bounds || std::ranges::any_of(condition.like_patterns, [&](auto const& pattern) {
    return may_match(*bounds, pattern);
  });
}

bool may_match(pq::FileMetaData const& footer,
               pq::RowGroup const& row_group,
               std::size_t chunk,
               flowcsd::number_range_condition const& condition)
{
  auto const bounds = chunk_bounds(footer, row_group, chunk);
  return !bounds || (bounds->low <= condition.high && condition.low <= bounds->high);
}

/// NULL passes no condition.
bool has_only_nulls(pq::RowGroup const& row_group, std::size_t chunk)
{
  return row_group.columns.at(chunk).meta_data.statistics.null_count == row_group.num_rows;
}

}  // namespace

std::vector<cudf::size_type> row_groups_that_may_pass(
  pq::FileMetaData const& footer,
  std::vector<cudf::size_type> const& row_groups,
  flowcsd::scan_row_conditions const& conditions)
{
  auto kept             = row_groups;
  auto const drop_where = [&](auto const& condition) {
    auto const chunks = detail::leaf_indices_for_column(footer, condition.column);
    if (chunks.size() != 1) { return; }  // no such column, or one that is not a plain value
    std::erase_if(kept, [&](cudf::size_type index) {
      auto const& row_group = footer.row_groups.at(index);
      return has_only_nulls(row_group, chunks.front()) ||
             !may_match(footer, row_group, chunks.front(), condition);
    });
  };
  std::ranges::for_each(conditions.number_ranges, drop_where);
  std::ranges::for_each(conditions.string_matches, drop_where);
  return kept;
}

}  // namespace sirius::op::scan
