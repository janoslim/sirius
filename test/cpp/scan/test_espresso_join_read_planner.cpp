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

// When the cards send the join keys first. Numbers in, decision out: no card and no GPU.

#include <catch.hpp>
#include <op/scan/espresso_join_read_planner.hpp>

#include <vector>

namespace {

using namespace sirius::op::scan;
using positions = std::vector<std::size_t>;

/// A million rows per row group: a key of 1 byte, a second key of 4 bytes, and 8 bytes of others.
scan_size const LINEITEM{.rows_per_row_group = 1'000'000, .bytes_per_row = {1, 4, 8}};
positions const ONE_FILTER{0};
positions const TWO_FILTERS{0, 1};

/// Counts of a sample in which every row passes the cards and each filter keeps the given share.
join_filter_counts sample(std::vector<double> const& kept_by_each)
{
  join_filter_counts counts;
  counts.row_groups = SAMPLE_ROW_GROUPS;
  counts.rows       = SAMPLE_ROW_GROUPS * 1'000'000;
  for (double const kept : kept_by_each) {
    counts.kept_by_each.push_back(static_cast<std::uint64_t>(kept * 8e6));
  }
  return counts;
}

}  // namespace

TEST_CASE("Espresso join read: without a join filter all columns come at once",
          "[scan][espresso_v1222]")
{
  CHECK_FALSE(filter_to_read_first(LINEITEM, {}, sample({})));
}

TEST_CASE("Espresso join read: with nothing but the key to read, a second request has no use",
          "[scan][espresso_v1222]")
{
  scan_size const only_key{.rows_per_row_group = 1'000'000, .bytes_per_row = {4}};
  CHECK_FALSE(filter_to_read_first(only_key, ONE_FILTER, sample({0.1})));
}

TEST_CASE("Espresso join read: a filter that drops most rows is read first, once it is counted",
          "[scan][espresso_v1222]")
{
  auto counts = sample({0.1});
  CHECK(filter_to_read_first(LINEITEM, ONE_FILTER, counts) == 0);
  counts.row_groups = SAMPLE_ROW_GROUPS - 1;
  CHECK_FALSE(filter_to_read_first(LINEITEM, ONE_FILTER, counts));
}

TEST_CASE("Espresso join read: a filter that keeps nearly everything does not pay a second request",
          "[scan][espresso_v1222]")
{
  // 12 MB of other columns, bitmaps and the second request together 0.55 MB: worth it below 95.4%.
  CHECK_FALSE(filter_to_read_first(LINEITEM, ONE_FILTER, sample({0.96})));
  CHECK(filter_to_read_first(LINEITEM, ONE_FILTER, sample({0.95})));
}

TEST_CASE("Espresso join read: few rows after the cards' conditions are not worth two requests",
          "[scan][espresso_v1222]")
{
  auto counts         = sample({0.1});
  counts.rows         = SAMPLE_ROW_GROUPS * 1'000;
  counts.kept_by_each = {SAMPLE_ROW_GROUPS * 100};
  CHECK_FALSE(filter_to_read_first(LINEITEM, ONE_FILTER, counts));

  counts.rows = counts.kept_by_each[0] = 0;
  CHECK_FALSE(filter_to_read_first(LINEITEM, ONE_FILTER, counts));
}

TEST_CASE("Espresso join read: of two keys the one that leaves fewer bytes is read first",
          "[scan][espresso_v1222]")
{
  CHECK(filter_to_read_first(LINEITEM, TWO_FILTERS, sample({0.1, 0.9})) == 0);
  CHECK(filter_to_read_first(LINEITEM, TWO_FILTERS, sample({0.9, 0.1})) == 1);
  // The second key drops more rows, but its 4 bytes travel for every row.
  CHECK(filter_to_read_first(LINEITEM, TWO_FILTERS, sample({0.05, 0.01})) == 0);
}

TEST_CASE("Espresso join read: bytes of one row group", "[scan][espresso_v1222]")
{
  CHECK(bytes_at_once(LINEITEM, 500'000) == 6'500'000);
  // 0.5 MB of keys, a tenth of 6 MB, two bitmaps of 125 kB, 300 kB for the second request.
  CHECK(bytes_key_first(LINEITEM, 500'000, 0, 0.1) == Approx(1'650'000));
}
