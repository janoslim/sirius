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

// The key test that decides which rows the cards still have to send. It may keep too many rows, but
// a row that has a partner must never be dropped.

#include <cudf/column/column_factories.hpp>
#include <cudf/filling.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/search.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <catch.hpp>
#include <op/scan/espresso_gpu_join_filters.hpp>

#include <cstdint>
#include <memory>
#include <vector>

namespace {

using namespace sirius::op;
using namespace sirius::op::scan;
using sirius::flowcsd::espresso_v1222_probe_filter;
using sirius::flowcsd::published_espresso_join_filter;

constexpr int THIS_GPU = 0;
/// More build keys than the filter on the cards can hold.
constexpr cudf::size_type BUILD_KEYS = 2'000'000;

/// first, first + step, ...
std::unique_ptr<cudf::column> number_sequence(std::int64_t first,
                                              std::int64_t step,
                                              cudf::size_type rows)
{
  return cudf::sequence(
    rows, cudf::numeric_scalar<std::int64_t>(first), cudf::numeric_scalar<std::int64_t>(step));
}

std::shared_ptr<sirius_dynamic_filter const> bloom_over(cudf::column_view const& keys)
{
  return std::make_shared<sirius_dynamic_bloom_filter>(
    keys, cudf::get_default_stream(), cudf::get_current_device_resource_ref());
}

std::vector<std::uint8_t> to_host(cudf::column_view const& answers)
{
  std::vector<std::uint8_t> values(static_cast<std::size_t>(answers.size()));
  REQUIRE(cudaMemcpy(values.data(), answers.head(), values.size(), cudaMemcpyDeviceToHost) ==
          cudaSuccess);
  return values;
}

std::vector<std::uint8_t> test_keys(sirius::flowcsd::espresso_v1222_key_first_read const& read,
                                    std::vector<cudf::column_view> const& keys)
{
  auto const answers = read.rows_to_keep(
    cudf::table_view(keys), cudf::get_default_stream(), cudf::get_current_device_resource_ref());
  cudf::get_default_stream().sync();
  REQUIRE_FALSE(answers->nullable());
  return to_host(answers->view());
}

}  // namespace

TEST_CASE("Espresso key test: no row with a partner is dropped, and few others are kept",
          "[scan][espresso_v1222]")
{
  // Every third number is a build key; the probe side asks for all of them.
  auto const build  = number_sequence(0, 3, BUILD_KEYS);
  auto const probe  = number_sequence(0, 1, 3 * BUILD_KEYS);
  auto const read   = read_key_first({"l_orderkey", bloom_over(*build)}, THIS_GPU);
  auto const answer = test_keys(read, {*probe});
  CHECK(read.key_columns == std::vector<std::string>{"l_orderkey"});

  std::size_t dropped_with_partner = 0;
  std::size_t kept_without_partner = 0;
  for (std::size_t key = 0; key < answer.size(); ++key) {
    bool const has_partner = key % 3 == 0;
    if (has_partner && answer[key] == 0) { ++dropped_with_partner; }
    if (!has_partner && answer[key] != 0) { ++kept_without_partner; }
  }
  CHECK(dropped_with_partner == 0);
  double const false_share = static_cast<double>(kept_without_partner) / (2.0 * BUILD_KEYS);
  WARN("Rows without a partner that pass the GPU's filter: " << 100 * false_share << "%");
  CHECK(false_share < 0.02);
}

TEST_CASE("Espresso key test: every filter of a scan is counted", "[scan][espresso_v1222]")
{
  constexpr cudf::size_type ROWS = 30'000;
  auto const orders              = number_sequence(0, 2, ROWS);
  auto const parts               = number_sequence(0, 3, ROWS);
  auto const probe               = number_sequence(0, 1, ROWS);
  std::vector<gpu_join_filter> const filters{{"l_orderkey", bloom_over(*orders)},
                                             {"l_partkey", bloom_over(*parts)}};
  join_filter_counter counter;
  REQUIRE(counter.counts_of(filters).row_groups == 0);
  // The order key is the last column of the scan, the part key the first.
  auto const one_split = count_kept_rows(filters,
                                         {1, 0},
                                         cudf::table_view({*probe, *probe}),
                                         3,
                                         THIS_GPU,
                                         cudf::get_default_stream(),
                                         cudf::get_current_device_resource_ref());
  counter.add(filters, one_split);
  counter.add(filters, one_split);
  auto const counts = counter.counts_of(filters);
  CHECK(counts.row_groups == 6);
  CHECK(counts.rows == 2 * ROWS);
  // Half and a third of the keys have a partner; few others pass.
  CHECK(counts.kept_by_each[0] >= ROWS);
  CHECK(counts.kept_by_each[0] < ROWS * 1.05);
  CHECK(counts.kept_by_each[1] >= 2 * ROWS / 3);
  CHECK(counts.kept_by_each[1] < ROWS * 0.7);

  // A new filter arrives: the old counts say nothing about it, and late reports are ignored.
  auto more = filters;
  more.push_back({"l_suppkey", bloom_over(*parts)});
  CHECK(counter.counts_of(more).row_groups == 0);
  counter.add(filters, counts);
  CHECK(counter.counts_of(more).row_groups == 0);
}

TEST_CASE("Espresso key test: the filter that the cards apply is not tested again",
          "[scan][espresso_v1222]")
{
  auto const keys         = number_sequence(0, 1, 100);
  auto const on_the_cards = bloom_over(*keys);
  auto const only_on_gpu  = bloom_over(*keys);
  sirius_dynamic_filter_set published;
  auto producer = published.register_producer({0, 1});
  REQUIRE(producer.push_filter(0, on_the_cards));
  REQUIRE(producer.push_filter(1, only_on_gpu));

  auto card_filter              = std::make_shared<published_espresso_join_filter>();
  card_filter->same_keys_on_gpu = on_the_cards;
  auto const left               = join_filters_on_gpu(published.snapshot(),
                                                      {"l_orderkey", "l_partkey"},
                                        espresso_v1222_probe_filter{"l_orderkey", card_filter},
                                        THIS_GPU);
  REQUIRE(left.size() == 1);
  CHECK(left[0].column == "l_partkey");
  CHECK(left[0].filter == only_on_gpu);
  CHECK(
    join_filters_on_gpu(published.snapshot(), {"l_orderkey", "l_partkey"}, {}, THIS_GPU).size() ==
    2);
}
