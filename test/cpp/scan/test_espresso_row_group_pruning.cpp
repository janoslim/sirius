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

#include <cudf/io/parquet_schema.hpp>

#include <catch.hpp>
#include <duckdb.hpp>
#include <op/scan/espresso_row_group_pruning.hpp>
#include <op/scan/parquet_gpu_ingestible.hpp>
#include <operator/operator_test_utils.hpp>
#include <util/env_guard.hpp>
#include <utils/local_ioctx.hpp>
#include <utils/parquet_fixture_utils.hpp>
#include <utils/table_filter_test_utils.hpp>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

namespace pq     = cudf::io::parquet;
using row_groups = std::vector<cudf::size_type>;
using sirius::flowcsd::scan_row_conditions;
using sirius::op::scan::row_groups_that_may_pass;

std::vector<std::uint8_t> stored(std::string const& text) { return {text.begin(), text.end()}; }

std::vector<std::uint8_t> stored(std::int64_t number)
{
  std::vector<std::uint8_t> bytes(sizeof(number));
  std::memcpy(bytes.data(), &number, sizeof(number));
  return bytes;
}

template <typename Value>
pq::ColumnChunk chunk(std::string const& name, pq::Type type, Value low, Value high)
{
  pq::ColumnChunk chunk;
  chunk.meta_data.type                 = type;
  chunk.meta_data.path_in_schema       = {name};
  chunk.meta_data.statistics.min_value = stored(low);
  chunk.meta_data.statistics.max_value = stored(high);
  return chunk;
}

/// Three row groups: day 0 to 9, 10 to 19, 20 to 29, and city A.. to F.., G.. to M.., N.. to Z...
pq::FileMetaData sorted_file()
{
  pq::FileMetaData footer;
  std::vector<std::string> const cities{"Aachen", "Fulda", "Gera", "Mainz", "Neuss", "Zwickau"};
  for (int i = 0; i < 3; ++i) {
    pq::RowGroup row_group;
    row_group.columns.push_back(chunk<std::int64_t>("day", pq::Type::INT64, 10 * i, 10 * i + 9));
    row_group.columns.push_back(
      chunk<std::string>("city", pq::Type::BYTE_ARRAY, cities[2 * i], cities[2 * i + 1]));
    footer.row_groups.push_back(row_group);
  }
  footer.column_orders.emplace(2, pq::ColumnOrder{pq::ColumnOrder::TYPE_ORDER});
  return footer;
}

row_groups left_by_city(std::vector<std::string> patterns, bool negate = false, bool fold = false)
{
  scan_row_conditions conditions;
  conditions.string_matches.push_back({"city", std::move(patterns), negate, fold});
  return row_groups_that_may_pass(sorted_file(), {0, 1, 2}, conditions);
}

}  // namespace

TEST_CASE("Espresso pruning: a range leaves out the row groups beside it", "[scan][espresso_v1222]")
{
  auto const left = [](std::int64_t low, std::int64_t high) {
    scan_row_conditions conditions;
    conditions.number_ranges.push_back({"day", low, high});
    return row_groups_that_may_pass(sorted_file(), {0, 1, 2}, conditions);
  };
  CHECK(left(9, 10) == row_groups{0, 1});
  CHECK(left(20, INT64_MAX) == row_groups{2});
  CHECK(left(30, 40).empty());
}

TEST_CASE("Espresso pruning: a string is looked for between the bounds", "[scan][espresso_v1222]")
{
  CHECK(left_by_city({"Hamm"}) == row_groups{1});
  CHECK(left_by_city({"Aachen", "Zwickau"}) == row_groups{0, 2});  // the bounds themselves
  CHECK(left_by_city({"100\\%"}).empty());                         // the text 100%
}

TEST_CASE("Espresso pruning: a pattern is looked for by its beginning", "[scan][espresso_v1222]")
{
  CHECK(left_by_city({"Ge%"}) == row_groups{1});
  CHECK(left_by_city({"G%"}) == row_groups{1});
  CHECK(left_by_city({"Fu_da"}) == row_groups{0});
  CHECK(left_by_city({"%burg"}) == row_groups{0, 1, 2});
}

TEST_CASE("Espresso pruning: all row groups stay if the bounds prove nothing",
          "[scan][espresso_v1222]")
{
  row_groups const all{0, 1, 2};
  CHECK(left_by_city({"Hamm"}, /*negate=*/true) == all);
  CHECK(left_by_city({"hamm"}, /*negate=*/false, /*fold=*/true) == all);

  scan_row_conditions conditions;
  conditions.string_matches.push_back({"city", {"Hamm"}});
  auto footer = sorted_file();
  footer.column_orders.reset();  // the order of the bounds is unknown
  CHECK(row_groups_that_may_pass(footer, all, conditions) == all);
}

namespace {

namespace scan   = sirius::op::scan;
using filter_ptr = duckdb::unique_ptr<duckdb::TableFilter>;
using duckdb::ExpressionType;
using sirius::test::constant_filter;

enum class pruned_by { CUDF_ON_THE_GPU, THE_CARDS_PATH };

/// A file of four row groups whose values all grow with the row number. In the second one, every
/// `sparse` is NULL.
class sorted_file_fixture {
 public:
  sorted_file_fixture()
  {
    sirius::test::scoped_sirius_disable disable_guard;
    duckdb::DuckDB db(nullptr);
    duckdb::Connection connection(db);
    auto const written = connection.Query(
      "COPY (SELECT i AS id, (i * 0.01)::DECIMAL(15,2) AS price, (i * 0.01)::DECIMAL(9,2) AS "
      "quantity, DATE '1992-01-01' + (i // 100)::INTEGER AS day, CASE WHEN i // 2048 <> 1 THEN i "
      "END AS sparse, printf('%08d', i) AS name FROM range(8192) t(i)) TO " +
      _directory.file_literal("sorted.parquet") + " (FORMAT PARQUET, ROW_GROUP_SIZE 2048)");
    REQUIRE_FALSE(written->HasError());
  }

  /// The row groups that a scan with @p filter on column @p column reads.
  row_groups left_by(std::string const& column, filter_ptr filter, pruned_by who)
  {
    using sirius::logical_type;
    sirius::util::env_guard const cards("ESPRESSO_V1222_RUNTIME",
                                        who == pruned_by::THE_CARDS_PATH ? "1" : "0");
    auto info            = std::make_unique<scan::parquet_ingestible_table_info>();
    info->names          = {"id", "price", "quantity", "day", "sparse", "name"};
    info->returned_types = {logical_type::make(sirius::type_id::BIGINT),
                            logical_type::make_decimal(15, 2),
                            logical_type::make_decimal(9, 2),
                            logical_type::make(sirius::type_id::DATE),
                            logical_type::make(sirius::type_id::BIGINT),
                            logical_type::make(sirius::type_id::VARCHAR)};
    for (duckdb::idx_t i = 0; i < info->names.size(); ++i) {
      info->column_ids.emplace_back(i);
      info->projection_ids.push_back(i);
    }
    info->projected_output_count = info->names.size();
    info->resolved_file_paths    = {_directory.file("sorted.parquet")};
    info->table_filters          = duckdb::make_uniq<duckdb::TableFilterSet>();
    auto const position          = std::ranges::find(info->names, column) - info->names.begin();
    info->table_filters->PushFilter(duckdb::ProjectionIndex(position), std::move(filter));

    auto const ingestible = scan::make_ingestible(std::move(info));
    auto const ioctx      = sirius::test::make_test_local_ioctx();
    auto const file       = ingestible->next_split_provider(
      [ioctx](std::string_view) -> std::shared_ptr<cucascade::io::ioctx> { return ioctx; })({});
    row_groups left;
    for (auto const& row_group : dynamic_cast<scan::parquet_file_scan_info&>(*file).row_groups) {
      left.push_back(row_group.index);
    }
    return left;
  }

 private:
  std::unique_ptr<sirius::memory::sirius_memory_reservation_manager> _memory =
    sirius::test::operator_utils::initialize_memory_manager();
  sirius::test::scratch_dir _directory{"espresso_pruning"};
};

}  // namespace

TEST_CASE_METHOD(sorted_file_fixture,
                 "Espresso pruning: the cards read the row groups that cuDF would leave",
                 "[scan][espresso_v1222]")
{
  auto const decimal = [](std::int64_t cents, int width) {
    return duckdb::Value::DECIMAL(cents, width, 2);
  };
  auto const day  = duckdb::Value::DATE(1992, 2, 20);  // row 5000
  using case_type = std::pair<std::string, std::function<filter_ptr()>>;
  std::vector<case_type> const cases{
    {"id",
     [] { return constant_filter(ExpressionType::COMPARE_LESSTHAN, duckdb::Value::BIGINT(2048)); }},
    {"id",
     [] {
       return constant_filter(ExpressionType::COMPARE_LESSTHANOREQUALTO,
                              duckdb::Value::BIGINT(2048));
     }},
    {"price",
     [&] {
       return constant_filter(ExpressionType::COMPARE_GREATERTHANOREQUALTO, decimal(5000, 15));
     }},
    {"price", [&] { return constant_filter(ExpressionType::COMPARE_EQUAL, decimal(100, 15)); }},
    {"quantity",
     [&] { return constant_filter(ExpressionType::COMPARE_LESSTHAN, decimal(1000, 9)); }},
    {"day", [&] { return constant_filter(ExpressionType::COMPARE_EQUAL, day); }},
    {"day", [&] { return constant_filter(ExpressionType::COMPARE_GREATERTHAN, day); }},
    {"sparse",
     [] {
       return constant_filter(ExpressionType::COMPARE_GREATERTHAN, duckdb::Value::BIGINT(5000));
     }},
    {"name",
     [] { return constant_filter(ExpressionType::COMPARE_EQUAL, duckdb::Value("00005000")); }},
    {"name",
     [] {
       return sirius::test::in_filter({duckdb::Value("00000001"), duckdb::Value("00008000")});
     }},
  };
  for (std::size_t i = 0; i < cases.size(); ++i) {
    auto const& [column, filter] = cases[i];
    INFO("condition " << i << " on " << column);
    auto const by_cudf  = left_by(column, filter(), pruned_by::CUDF_ON_THE_GPU);
    auto const by_cards = left_by(column, filter(), pruned_by::THE_CARDS_PATH);
    CHECK(by_cards == by_cudf);
    CHECK(by_cards.size() < 4);
  }
}
