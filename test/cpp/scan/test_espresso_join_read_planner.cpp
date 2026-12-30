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
 * Unit tests for the physical bottleneck two-step join read planner.
 *
 * Purpose: verify that two-step reading is chosen strictly from general physical quantities
 *          (compressed/uncompressed bytes, numeric vs string decode rates, PCIe transfer bytes,
 *          and filter selectivity) without any query, table, or column name hardcoding.
 * Input  : synthetic scan_read_profile shapes and join_filter_counts samples.
 * Output : Catch2 assertions on stage times and one-step vs two-step decisions.
 */

#include <catch.hpp>
#include <op/scan/espresso_join_read_planner.hpp>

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

/// Transfer-bound numeric scan: 1M rows, compact sorted key (1 B/row) + wide numeric payload
/// (3 columns totaling 8.5 B/row sent, 6.7 MB compressed).
scan_read_profile make_transfer_bound_numeric_scan()
{
  return {
    .rows_per_row_group = ONE_MILLION_ROWS,
    .condition_only_columns = {},
    .output_columns = {
      make_numeric_column(330'000.0, 650'000.0, 1.0),
      make_numeric_column(3'140'000.0, 3'140'000.0, 4.0),
      make_numeric_column(3'060'000.0, 3'060'000.0, 4.0),
      make_numeric_column(500'000.0, 500'000.0, 0.5),
    }};
}

/// Wide string payload scan: 1M rows, tiny key + two large text columns (~50 MB compressed total).
scan_read_profile make_wide_string_payload_scan()
{
  return {
    .rows_per_row_group = ONE_MILLION_ROWS,
    .condition_only_columns = {},
    .output_columns = {
      make_numeric_column(20'000.0, 150'000.0, 0.2),
      make_string_column(25'000'000.0, 60'000'000.0, 25.0),
      make_string_column(26'000'000.0, 70'000'000.0, 26.0),
    }};
}

/// Sample counts across SAMPLE_ROW_GROUPS row groups with a given card pass share and join shares.
join_filter_counts make_sample(double passing_share,
                               std::vector<double> const& kept_share_by_filter,
                               std::size_t sampled_row_groups = SAMPLE_ROW_GROUPS)
{
  join_filter_counts counts;
  counts.row_groups = sampled_row_groups;
  auto const passed = static_cast<std::uint64_t>(
    static_cast<double>(sampled_row_groups) * ONE_MILLION_ROWS * passing_share);
  counts.rows = passed;
  for (double const share : kept_share_by_filter) {
    counts.kept_by_each.push_back(static_cast<std::uint64_t>(static_cast<double>(passed) * share));
  }
  return counts;
}

}  // namespace

TEST_CASE("Espresso join read: guards reject missing filters, single-column scans, and short samples",
          "[scan][espresso_v1222]")
{
  auto const scan = make_transfer_bound_numeric_scan();
  CHECK_FALSE(filter_to_read_first(scan, {}, make_sample(1.0, {})));

  scan_read_profile const key_only{
    .rows_per_row_group = ONE_MILLION_ROWS,
    .condition_only_columns = {},
    .output_columns = {make_numeric_column(330'000.0, 650'000.0, 1.0)}};
  CHECK_FALSE(filter_to_read_first(key_only, positions{0}, make_sample(1.0, {0.05})));

  CHECK_FALSE(
    filter_to_read_first(scan, positions{0}, make_sample(1.0, {0.05}, SAMPLE_ROW_GROUPS - 1)));
  CHECK_FALSE(filter_to_read_first(scan, positions{0}, make_sample(0.0, {0.0})));
}

TEST_CASE("Espresso join read: wide string payload with low survival selects two-step read",
          "[scan][espresso_v1222]")
{
  // Arrange: 51 MB of compressed text columns; join keeps 4% of 1M rows.
  auto const scan = make_wide_string_payload_scan();

  // Act
  auto const one_step_times = estimate_one_step_times_us(scan, ONE_MILLION_ROWS);
  auto const one_step_us    = estimate_one_step_time_us(scan, ONE_MILLION_ROWS);
  auto const two_step_us    = estimate_two_step_time_us(scan, ONE_MILLION_ROWS, 0, 0.04);
  auto const chosen         = filter_to_read_first(scan, positions{0}, make_sample(1.0, {0.04}));

  // Assert: skipping 96% of string transcoding and PCIe transfer lowers the bottleneck by >5 ms.
  CHECK(one_step_times.engine_decode_us > 20'000.0);
  CHECK(one_step_times.pcie_transfer_us > 20'000.0);
  CHECK(two_step_us + 5'000.0 < one_step_us);
  CHECK(chosen == 0);
}

TEST_CASE("Espresso join read: transfer-bound numeric payload with low survival selects two-step",
          "[scan][espresso_v1222]")
{
  // Arrange: 9.5 MB sent at 2.35 GB/s (~4.04 ms) dominates SSD (~2.34 ms) and engine (~1.46 ms).
  auto const scan = make_transfer_bound_numeric_scan();

  // Act
  auto const one_step = estimate_one_step_times_us(scan, ONE_MILLION_ROWS);
  auto const two_step = estimate_two_step_card_times_us(scan, ONE_MILLION_ROWS, 0, 0.03);
  auto const chosen   = filter_to_read_first(scan, positions{0}, make_sample(1.0, {0.03}));

  // Assert: transfer is the 1-step bottleneck, and 2-step drops transfer below SSD read time.
  CHECK(one_step.pcie_transfer_us > one_step.ssd_read_us);
  CHECK(one_step.pcie_transfer_us > one_step.engine_decode_us);
  CHECK(two_step.pcie_transfer_us < two_step.ssd_read_us);
  CHECK(estimate_two_step_time_us(scan, ONE_MILLION_ROWS, 0, 0.03) < one_step.bottleneck_us());
  CHECK(chosen == 0);
}

TEST_CASE("Espresso join read: narrow engine-bound payload stays one-step even at 2% survival",
          "[scan][espresso_v1222]")
{
  // Arrange: key (1 B/row, 40 KB compressed) + tiny dictionary column (0.5 B/row, 380 KB
  // compressed). Engine decode (~0.70 ms) exceeds PCIe transfer (~0.64 ms).
  scan_read_profile const narrow_engine_bound{
    .rows_per_row_group = ONE_MILLION_ROWS,
    .condition_only_columns = {},
    .output_columns = {
      make_numeric_column(40'000.0, 650'000.0, 1.0),
      make_string_column(380'000.0, 380'000.0, 0.5),
    }};

  // Act
  auto const one_step = estimate_one_step_times_us(narrow_engine_bound, ONE_MILLION_ROWS);
  auto const chosen =
    filter_to_read_first(narrow_engine_bound, positions{0}, make_sample(1.0, {0.02}));

  // Assert: 1-step is already engine-bound, so paying a second request + round-trip is slower.
  CHECK(one_step.engine_decode_us > one_step.pcie_transfer_us);
  CHECK(estimate_two_step_time_us(narrow_engine_bound, ONE_MILLION_ROWS, 0, 0.02) >
        one_step.bottleneck_us());
  CHECK_FALSE(chosen);
}

TEST_CASE("Espresso join read: SSD-bound scan after selective card filter stays one-step",
          "[scan][espresso_v1222]")
{
  // Arrange: 10.7 MB of compressed columns read from SSD (~3.57 ms), while a card filter already
  // drops 93% of rows so 1-step PCIe transfer is only ~0.40 ms.
  auto scan = make_transfer_bound_numeric_scan();
  scan.condition_only_columns.push_back(make_numeric_column(3'660'000.0, 3'660'000.0, 4.0, true));

  // Act: 7% pass the card, and the GPU join filter keeps 6% of those.
  auto const one_step = estimate_one_step_times_us(scan, 70'000.0);
  auto const chosen   = filter_to_read_first(scan, positions{0}, make_sample(0.07, {0.06}));

  // Assert: although transferred bytes shrink, SSD read dominates both 1-step and 2-step.
  CHECK(one_step.ssd_read_us > 3'000.0);
  CHECK(one_step.pcie_transfer_us < 600.0);
  CHECK_FALSE(chosen);
}

TEST_CASE("Espresso join read: survival boundary switches from two-step to one-step near high keep",
          "[scan][espresso_v1222]")
{
  auto const scan = make_transfer_bound_numeric_scan();

  // At 50% survival, saving half of 8.5 MB transfer (~1.81 ms saved) beats the ~0.26 ms bitmap +
  // round-trip cost; at 95% survival (~0.18 ms saved) the overhead outweighs the saving.
  CHECK(filter_to_read_first(scan, positions{0}, make_sample(1.0, {0.50})) == 0);
  CHECK_FALSE(filter_to_read_first(scan, positions{0}, make_sample(1.0, {0.95})));
}

TEST_CASE("Espresso join read: numeric condition output column accompanies key only when faster",
          "[scan][espresso_v1222]")
{
  // Case A (SSD-bound two-step): column 1 is 1.52 MB on SSD and only 200k rows pass the card
  // filter, so sending column 1 in step 1 saves 0.51 ms of SSD re-read and lowers the bottleneck.
  scan_read_profile const ssd_helped_scan{
    .rows_per_row_group = ONE_MILLION_ROWS,
    .condition_only_columns = {},
    .output_columns = {
      make_numeric_column(330'000.0, 650'000.0, 1.0, false),
      make_numeric_column(1'520'000.0, 1'520'000.0, 2.0, true),
      make_numeric_column(3'060'000.0, 3'060'000.0, 8.0, false),
    }};
  CHECK(choose_extra_first_columns(ssd_helped_scan, 200'000.0, 0, 0.05) == positions{1});
  auto const one_step = estimate_one_step_times_us(ssd_helped_scan, 200'000.0);
  auto const two_step = estimate_two_step_card_times_us(ssd_helped_scan, 200'000.0, 0, 0.05);
  CHECK(two_step.ssd_read_us == Approx(one_step.ssd_read_us));

  // Case B (transfer-inflated accompaniment): 950k rows pass the card filter while the GPU join
  // keeps only 1%, and column 1 is tiny on SSD (100 KB) but wide on PCIe (4 B/row = 3.8 MB).
  // Accompanying column 1 in step 1 would inflate PCIe transfer beyond SSD/engine time, so the
  // planner leaves column 1 for step 2.
  scan_read_profile const transfer_hurt_scan{
    .rows_per_row_group = ONE_MILLION_ROWS,
    .condition_only_columns = {},
    .output_columns = {
      make_numeric_column(100'000.0, 400'000.0, 1.0, false),
      make_numeric_column(100'000.0, 400'000.0, 4.0, true),
      make_numeric_column(1'500'000.0, 3'000'000.0, 8.0, false),
    }};
  CHECK(choose_extra_first_columns(transfer_hurt_scan, 950'000.0, 0, 0.01).empty());
  auto const choice =
    plan_two_step_read(transfer_hurt_scan, positions{0}, make_sample(0.95, {0.01}));
  REQUIRE(choice.has_value());
  CHECK(choice->filter_index == 0);
  CHECK(choice->extra_first_columns.empty());
}

TEST_CASE("Espresso join read: among two candidate keys, faster bottleneck or lower transfer wins",
          "[scan][espresso_v1222]")
{
  auto const scan = make_transfer_bound_numeric_scan();

  // Filter 0 (1 B/row key) keeps 85% while filter 1 (4 B/row key) keeps 5%: filter 1 saves much
  // more transfer and wins.
  CHECK(filter_to_read_first(scan, positions{0, 1}, make_sample(1.0, {0.85, 0.05})) == 1);

  // Filter 0 (1 B/row key, 3% keep) vs filter 1 (4 B/row key, 20% keep): both drop transfer below
  // the 2.34 ms SSD bottleneck, so tie-breaking picks filter 0 for sending far fewer bytes.
  CHECK(filter_to_read_first(scan, positions{0, 1}, make_sample(1.0, {0.03, 0.20})) == 0);
}
