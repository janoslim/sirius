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
 * Unit tests for the four-stage physical bottleneck two-step join read planner.
 *
 * Purpose: verify pre-sampling gate (`can_two_step_ever_win`), Parquet chunk/page survival physics
 *          (`p_rg` full-chunk SSD reads and `p_page` page decoding at `s = 4%, p_rg = 99%`), BAR1
 *          16-slot turnaround ceiling (~2,000+ us/RG/card), and the >=15% speedup + >=2 MiB/RG
 *          transfer-saving thresholds with zero query/table/column hardcoding.
 */

#include <catch.hpp>
#include <op/scan/espresso_join_read_planner.hpp>

#include <cmath>
#include <cstdint>
#include <vector>

namespace {

using namespace sirius::op::scan;
using positions = std::vector<std::size_t>;

constexpr double ONE_MILLION_ROWS = 1'000'000.0;

column_read_profile make_numeric_column(double compressed_bytes,
                                        double uncompressed_bytes,
                                        double sent_bytes_per_row,
                                        bool has_card_condition = false)
{
  return {.compressed_bytes   = compressed_bytes,
          .uncompressed_bytes = uncompressed_bytes,
          .sent_bytes_per_row = sent_bytes_per_row,
          .is_string          = false,
          .has_card_condition = has_card_condition};
}

column_read_profile make_string_column(double compressed_bytes,
                                       double uncompressed_bytes,
                                       double sent_bytes_per_row,
                                       bool has_card_condition = false)
{
  return {.compressed_bytes   = compressed_bytes,
          .uncompressed_bytes = uncompressed_bytes,
          .sent_bytes_per_row = sent_bytes_per_row,
          .is_string          = true,
          .has_card_condition = has_card_condition};
}

/// Narrow ~5 MB/RG numeric scan (1 B/row key + two 2 B/row dates): transfer is ~2.1 ms, well below
/// the two-step BAR1 16-slot turnaround ceiling.
scan_read_profile make_narrow_4mb_numeric_scan()
{
  return {
    .rows_per_row_group     = ONE_MILLION_ROWS,
    .condition_only_columns = {},
    .output_columns         = {
      make_numeric_column(330'000.0, 650'000.0, 1.0),
      make_numeric_column(1'510'000.0, 1'510'000.0, 2.0),
      make_numeric_column(1'520'000.0, 1'520'000.0, 2.0),
    }};
}

/// Moderate ~9.5 MB/RG numeric scan (1 B/row key + 8.5 B/row payload): 1-step transfer (~4.04 ms)
/// matches the two-step BAR1 slot turnaround (~4.02 ms), so speedup is < 15% when p_rg = 99%.
scan_read_profile make_moderate_8mb_numeric_scan()
{
  return {
    .rows_per_row_group     = ONE_MILLION_ROWS,
    .condition_only_columns = {},
    .output_columns         = {
      make_numeric_column(330'000.0, 650'000.0, 1.0),
      make_numeric_column(3'140'000.0, 3'140'000.0, 4.0),
      make_numeric_column(3'060'000.0, 3'060'000.0, 4.0),
      make_numeric_column(500'000.0, 500'000.0, 0.5),
    }};
}

/// Wide ~15 MB/RG multi-column numeric scan (4 B/row key + 5 payload columns = 14.7 MB/RG sent):
/// 1-step PCIe transfer (~6.26 ms) far exceeds the ~4.04 ms two-step ceiling (> 34% speedup).
scan_read_profile make_wide_15mb_numeric_scan()
{
  return {
    .rows_per_row_group     = ONE_MILLION_ROWS,
    .condition_only_columns = {},
    .output_columns         = {
      make_numeric_column(3'660'000.0, 3'660'000.0, 4.0),
      make_numeric_column(3'140'000.0, 3'140'000.0, 4.0),
      make_numeric_column(3'060'000.0, 3'060'000.0, 4.0),
      make_numeric_column(330'000.0, 650'000.0, 1.0),
      make_numeric_column(760'000.0, 760'000.0, 1.0),
      make_numeric_column(500'000.0, 500'000.0, 0.7),
    }};
}

/// Wide ~51 MB/RG string payload scan (tiny key + two 25-26 MB compressed text columns).
scan_read_profile make_wide_string_payload_scan()
{
  return {
    .rows_per_row_group     = ONE_MILLION_ROWS,
    .condition_only_columns = {},
    .output_columns         = {
      make_numeric_column(20'000.0, 150'000.0, 0.2),
      make_string_column(25'000'000.0, 60'000'000.0, 25.0),
      make_string_column(26'000'000.0, 70'000'000.0, 26.0),
    }};
}

join_filter_counts make_sample(double passing_share,
                               std::vector<double> const& kept_share_by_filter,
                               std::size_t sampled_row_groups = SAMPLE_ROW_GROUPS,
                               double active_rg_fraction      = 1.0)
{
  join_filter_counts counts;
  counts.row_groups = sampled_row_groups;
  auto const passed = static_cast<std::uint64_t>(
    static_cast<double>(sampled_row_groups) * ONE_MILLION_ROWS * passing_share);
  counts.rows = passed;
  auto const active_rgs =
    static_cast<std::size_t>(std::ceil(static_cast<double>(sampled_row_groups) * active_rg_fraction));
  for (double const share : kept_share_by_filter) {
    counts.kept_by_each.push_back(static_cast<std::uint64_t>(static_cast<double>(passed) * share));
    counts.active_row_groups_by_each.push_back(share > 0.0 ? active_rgs : 0);
  }
  return counts;
}

}  // namespace

TEST_CASE("Espresso join read: guards reject missing filters, single-column scans, and short samples",
          "[scan][espresso_v1222]")
{
  auto const scan = make_wide_15mb_numeric_scan();
  CHECK_FALSE(can_two_step_ever_win(scan, {}));
  CHECK_FALSE(filter_to_read_first(scan, {}, make_sample(1.0, {})));

  scan_read_profile const key_only{
    .rows_per_row_group     = ONE_MILLION_ROWS,
    .condition_only_columns = {},
    .output_columns         = {make_numeric_column(330'000.0, 650'000.0, 1.0)}};
  CHECK_FALSE(can_two_step_ever_win(key_only, positions{0}));
  CHECK_FALSE(filter_to_read_first(key_only, positions{0}, make_sample(1.0, {0.04})));

  CHECK_FALSE(
    filter_to_read_first(scan, positions{0}, make_sample(1.0, {0.04}, SAMPLE_ROW_GROUPS - 1)));
  CHECK_FALSE(filter_to_read_first(scan, positions{0}, make_sample(0.0, {0.0})));
}

TEST_CASE("Espresso join read: pre-sampling gate skips take_alone when even 0% survival cannot win",
          "[scan][espresso_v1222]")
{
  // Narrow ~5 MB/RG scan and SSD-bound filtered scan cannot win even at kept_share = 0, so
  // can_two_step_ever_win returns false and all 8 cards start immediately without take_alone.
  CHECK_FALSE(can_two_step_ever_win(make_narrow_4mb_numeric_scan(), positions{0}));

  scan_read_profile const ssd_bound_with_filter{
    .rows_per_row_group     = ONE_MILLION_ROWS,
    .condition_only_columns = {make_numeric_column(1'520'000.0, 1'520'000.0, 2.0, true)},
    .output_columns         = {
      make_numeric_column(330'000.0, 650'000.0, 1.0),
      make_numeric_column(3'060'000.0, 3'060'000.0, 4.0),
      make_numeric_column(500'000.0, 500'000.0, 0.5),
    }};
  CHECK_FALSE(can_two_step_ever_win(ssd_bound_with_filter, positions{0}));

  // Wide ~15 MB/RG numeric and ~51 MB/RG string scans CAN win, so sampling is allowed.
  CHECK(can_two_step_ever_win(make_wide_15mb_numeric_scan(), positions{0}));
  CHECK(can_two_step_ever_win(make_wide_string_payload_scan(), positions{0}));
}

TEST_CASE("Espresso join read: at s=4% and p_rg=99%, narrow/moderate numeric scans stay one-step while wide 15MB+ scans choose two-step",
          "[scan][espresso_v1222]")
{
  // 1. Narrow ~5 MB/RG numeric scan at s = 4%, p_rg = 99%: 2nd request reads full compressed chunks
  //    on 99% of row groups and hits the BAR1 slot turnaround ceiling -> stays 1-step.
  auto const narrow   = make_narrow_4mb_numeric_scan();
  auto const narrow_1 = estimate_one_step_times_us(narrow, ONE_MILLION_ROWS);
  auto const narrow_2 = estimate_two_step_card_times_us(narrow, ONE_MILLION_ROWS, 0, 0.04, {}, 0.99);
  CHECK(narrow_2.ssd_read_us >= 0.98 * narrow_1.ssd_read_us);
  CHECK_FALSE(filter_to_read_first(narrow, positions{0}, make_sample(1.0, {0.04}, 8, 0.99)));

  // 2. Moderate ~9.5 MB/RG numeric scan at s = 4%, p_rg = 99%: BAR1 turnaround (~4.02 ms) leaves
  //    < 15% speedup against 1-step (~4.04 ms) -> stays 1-step.
  auto const moderate = make_moderate_8mb_numeric_scan();
  CHECK_FALSE(filter_to_read_first(moderate, positions{0}, make_sample(1.0, {0.04}, 8, 0.99)));

  // 3. Wide ~15 MB/RG multi-column numeric scan at s = 4%, p_rg = 99%: 1-step transfer (~6.26 ms)
  //    is cut by > 34% (>= 15%) and saves > 9 MiB/RG (>= 2 MiB/RG) -> selects 2-step!
  auto const wide_num   = make_wide_15mb_numeric_scan();
  double const num_t1   = estimate_one_step_time_us(wide_num, ONE_MILLION_ROWS);
  double const num_t2   = estimate_two_step_time_us(wide_num, ONE_MILLION_ROWS, 0, 0.04, {}, 0.99);
  CHECK(num_t2 <= 0.85 * num_t1);
  CHECK(filter_to_read_first(wide_num, positions{0}, make_sample(1.0, {0.04}, 8, 0.99)) == 0);

  // 4. Wide ~51 MB/RG string payload scan at s = 4%, p_rg = 99%: string transcoding + PCIe transfer
  //    shrinks by > 25% and saves > 45 MiB/RG -> selects 2-step!
  auto const wide_str = make_wide_string_payload_scan();
  double const str_t1 = estimate_one_step_time_us(wide_str, ONE_MILLION_ROWS);
  double const str_t2 = estimate_two_step_time_us(wide_str, ONE_MILLION_ROWS, 0, 0.04, {}, 0.99);
  CHECK(str_t2 <= 0.85 * str_t1);
  CHECK(filter_to_read_first(wide_str, positions{0}, make_sample(1.0, {0.04}, 8, 0.99)) == 0);
}

TEST_CASE("Espresso join read: SSD-bound scan after selective card filter stays one-step",
          "[scan][espresso_v1222]")
{
  auto scan = make_wide_15mb_numeric_scan();
  scan.condition_only_columns.push_back(make_numeric_column(1'520'000.0, 1'520'000.0, 2.0, true));

  // Only 7% pass the card filter -> 1-step transfer is ~0.44 ms while SSD read is ~4.3 ms.
  CHECK_FALSE(filter_to_read_first(scan, positions{0}, make_sample(0.07, {0.05})));
}

TEST_CASE("Espresso join read: high join survival stays one-step when < 15% faster",
          "[scan][espresso_v1222]")
{
  auto const scan = make_wide_15mb_numeric_scan();
  CHECK(filter_to_read_first(scan, positions{0}, make_sample(1.0, {0.05})) == 0);
  // At 80% join survival, remaining transfer is still ~5.3 ms (< 15% faster than 6.26 ms).
  CHECK_FALSE(filter_to_read_first(scan, positions{0}, make_sample(1.0, {0.80})));
}

TEST_CASE("Espresso join read: numeric condition output column accompanies key only when faster",
          "[scan][espresso_v1222]")
{
  // Case A: SSD-dominated 2-step where column 1 is 3.5 MB on SSD and only 300k rows pass the card
  // filter -> accompanying column 1 in step 1 eliminates 3.5 MB SSD re-read and lowers bottleneck.
  scan_read_profile const ssd_helped_scan{
    .rows_per_row_group     = ONE_MILLION_ROWS,
    .condition_only_columns = {},
    .output_columns         = {
      make_numeric_column(330'000.0, 650'000.0, 1.0, false),
      make_numeric_column(3'500'000.0, 3'500'000.0, 2.0, true),
      make_string_column(12'000'000.0, 30'000'000.0, 25.0, false),
    }};
  CHECK(choose_extra_first_columns(ssd_helped_scan, 300'000.0, 0, 0.02, {}, 0.99) == positions{1});

  // Case B: 1M rows pass the card filter, join keeps 1%, and column 1 is tiny on SSD (50 KB) but
  // wide on PCIe (8 B/row = 8 MB) -> accompanying it in step 1 inflates PCIe transfer above BAR1
  // turnaround, so the planner leaves column 1 for step 2.
  scan_read_profile const transfer_hurt_scan{
    .rows_per_row_group     = ONE_MILLION_ROWS,
    .condition_only_columns = {},
    .output_columns         = {
      make_numeric_column(100'000.0, 400'000.0, 1.0, false),
      make_numeric_column(50'000.0, 400'000.0, 8.0, true),
      make_numeric_column(2'000'000.0, 4'000'000.0, 12.0, false),
    }};
  CHECK(choose_extra_first_columns(transfer_hurt_scan, ONE_MILLION_ROWS, 0, 0.01, {}, 0.99).empty());
}

TEST_CASE("Espresso join read: among two candidate keys, faster bottleneck or lower transfer wins",
          "[scan][espresso_v1222]")
{
  // Key 0 is 1 B/row, key 1 is 4 B/row, plus 15 B/row payload (~20 MB/RG total).
  scan_read_profile const scan{
    .rows_per_row_group     = ONE_MILLION_ROWS,
    .condition_only_columns = {},
    .output_columns         = {
      make_numeric_column(330'000.0, 650'000.0, 1.0),
      make_numeric_column(3'140'000.0, 3'140'000.0, 4.0),
      make_numeric_column(5'000'000.0, 8'000'000.0, 8.0),
      make_numeric_column(5'000'000.0, 8'000'000.0, 7.0),
    }};

  // Filter 0 keeps 85% while filter 1 keeps 3%: filter 1 wins.
  CHECK(filter_to_read_first(scan, positions{0, 1}, make_sample(1.0, {0.85, 0.03})) == 1);

  // Filter 0 (1 B/row, 3% keep) vs filter 1 (4 B/row, 15% keep): both hit the same SSD/turnaround
  // bottleneck ceiling, so tie-breaking picks filter 0 for smaller PCIe transfer.
  CHECK(filter_to_read_first(scan, positions{0, 1}, make_sample(1.0, {0.03, 0.15})) == 0);
}
