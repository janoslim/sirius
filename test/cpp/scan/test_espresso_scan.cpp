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

// How a Parquet scan divides its work between the SmartSSD cards and the GPU, with a double in
// place of the cards.

#include <cudf/filling.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <catch.hpp>
#include <duckdb.hpp>
#include <flowcsd/espresso_scan_request.hpp>
#include <op/dynamic_filter/sirius_dynamic_filter.hpp>
#include <op/scan/espresso_scan_plan.hpp>
#include <op/scan/parquet_gpu_ingestible.hpp>
#include <operator/operator_test_utils.hpp>
#include <util/env_guard.hpp>
#include <utils/espresso_card_double.hpp>
#include <utils/local_ioctx.hpp>
#include <utils/parquet_fixture_utils.hpp>
#include <utils/table_filter_test_utils.hpp>

#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace scan = sirius::op::scan;
using namespace sirius::flowcsd;
using sirius::op::scan::filter_state;
using strings = std::vector<std::string>;

// Positions of the columns in the test table, which are also their positions in column_ids.
constexpr duckdb::idx_t KEY       = 0;
constexpr duckdb::idx_t SHIP_DAY  = 1;
constexpr duckdb::idx_t NOTE      = 2;
constexpr duckdb::idx_t OTHER_DAY = 3;

bool accept_all(string_match_condition const&) { return true; }

/// A scan of the test table that outputs the first @p outputs of @p columns; the rest only serve
/// the filter.
std::unique_ptr<scan::parquet_ingestible_table_info> scan_of(
  std::vector<duckdb::idx_t> const& columns, std::size_t outputs)
{
  auto info            = std::make_unique<scan::parquet_ingestible_table_info>();
  info->names          = {"key", "ship_day", "note", "other_day"};
  info->returned_types = {sirius::logical_type::make(sirius::type_id::BIGINT),
                          sirius::logical_type::make(sirius::type_id::BIGINT),
                          sirius::logical_type::make(sirius::type_id::VARCHAR),
                          sirius::logical_type::make(sirius::type_id::BIGINT)};
  for (duckdb::idx_t column = 0; column < info->names.size(); ++column) {
    info->column_ids.emplace_back(column);
  }
  info->projection_ids.assign(columns.begin(), columns.end());
  info->projected_output_count = outputs;
  info->table_filters          = duckdb::make_uniq<duckdb::TableFilterSet>();
  return info;
}

/// ship_day < @p day, which the cards evaluate.
void add_day_filter(scan::parquet_ingestible_table_info& info, std::int64_t day)
{
  info.table_filters->PushFilter(
    duckdb::ProjectionIndex(SHIP_DAY),
    sirius::test::constant_filter(duckdb::ExpressionType::COMPARE_LESSTHAN,
                                  duckdb::Value::BIGINT(day)));
}

/// column ILIKE @p pattern, as DuckDB binds it.
duckdb::unique_ptr<duckdb::ExpressionFilter> ilike_filter(std::string const& pattern)
{
  auto const text = duckdb::LogicalType::VARCHAR;
  duckdb::vector<duckdb::unique_ptr<duckdb::Expression>> arguments;
  arguments.push_back(duckdb::make_uniq<duckdb::BoundReferenceExpression>(text, 0ULL));
  arguments.push_back(duckdb::make_uniq<duckdb::BoundConstantExpression>(duckdb::Value(pattern)));
  duckdb::BoundScalarFunction ilike(duckdb::ScalarFunction(
    "~~*", {text, text}, duckdb::LogicalType::BOOLEAN, /*function=*/nullptr));
  return duckdb::make_uniq<duckdb::ExpressionFilter>(
    duckdb::make_uniq<duckdb::BoundFunctionExpression>(
      std::move(ilike), std::move(arguments), nullptr));
}

/// note > 'n', which the cards cannot evaluate: they have no order of strings.
void add_note_filter(scan::parquet_ingestible_table_info& info)
{
  info.table_filters->PushFilter(
    duckdb::ProjectionIndex(NOTE),
    sirius::test::constant_filter(duckdb::ExpressionType::COMPARE_GREATERTHAN, duckdb::Value("n")));
}

}  // namespace

TEST_CASE("Espresso scan: a column that only the cards filter does not travel to the GPU",
          "[scan][espresso_v1222]")
{
  auto info = scan_of({KEY, SHIP_DAY}, 1);
  add_day_filter(*info, 10);
  auto const plan = scan::make_espresso_scan_plan(*info, accept_all);
  CHECK(plan.columns.data_column_names() == strings{"key"});
  CHECK(scan::output_column_names(plan.columns) == strings{"key"});
  REQUIRE(plan.conditions.number_ranges.size() == 1);
  CHECK(plan.conditions.number_ranges[0].column == "ship_day");
  CHECK(plan.kept.empty());
}

TEST_CASE("Espresso scan: a filtered column that is also output stays", "[scan][espresso_v1222]")
{
  auto info = scan_of({SHIP_DAY, KEY}, 2);
  add_day_filter(*info, 10);
  auto const plan = scan::make_espresso_scan_plan(*info, accept_all);
  CHECK(plan.columns.data_column_names() == strings{"ship_day", "key"});
  CHECK(plan.kept.empty());
}

TEST_CASE("Espresso scan: only the columns of the remaining conditions come along",
          "[scan][espresso_v1222]")
{
  auto info = scan_of({KEY, SHIP_DAY, NOTE}, 1);
  add_day_filter(*info, 10);
  add_note_filter(*info);
  auto const plan = scan::make_espresso_scan_plan(*info, accept_all);
  CHECK(plan.columns.data_column_names() == strings{"key", "note"});
  CHECK(scan::output_column_names(plan.columns) == strings{"key"});
  CHECK(plan.conditions.number_ranges.size() == 1);
  CHECK_FALSE(plan.kept.empty());
}

TEST_CASE("Espresso scan: a string condition that the cards refuse stays with its column",
          "[scan][espresso_v1222]")
{
  auto info = scan_of({KEY, NOTE}, 1);
  info->table_filters->PushFilter(
    duckdb::ProjectionIndex(NOTE),
    sirius::test::constant_filter(duckdb::ExpressionType::COMPARE_EQUAL, duckdb::Value("x")));
  auto const refuse_all = [](string_match_condition const&) { return false; };
  auto const plan       = scan::make_espresso_scan_plan(*info, refuse_all);
  CHECK(plan.columns.data_column_names() == strings{"key", "note"});
  CHECK(plan.conditions.string_matches.empty());
  CHECK_FALSE(plan.kept.empty());
}

TEST_CASE("Espresso scan: a condition over two columns brings both", "[scan][espresso_v1222]")
{
  auto info       = scan_of({KEY, SHIP_DAY, OTHER_DAY}, 1);
  auto const type = duckdb::LogicalType::BIGINT;
  info->table_filters->PushMultiColumnFilter(duckdb::make_uniq<duckdb::ExpressionFilter>(
    duckdb::BoundComparisonExpression::Create(
      duckdb::ExpressionType::COMPARE_LESSTHAN,
      duckdb::make_uniq<duckdb::BoundReferenceExpression>(type, 0ULL),
      duckdb::make_uniq<duckdb::BoundReferenceExpression>(type, 1ULL)),
    duckdb::vector<duckdb::ProjectionIndex>{duckdb::ProjectionIndex(SHIP_DAY),
                                            duckdb::ProjectionIndex(OTHER_DAY)}));
  auto const plan = scan::make_espresso_scan_plan(*info, accept_all);
  CHECK(plan.columns.data_column_names() == strings{"key", "ship_day", "other_day"});
  CHECK_FALSE(plan.kept.empty());
}

TEST_CASE("Espresso scan: a scan without output keeps one column for its number of rows",
          "[scan][espresso_v1222]")
{
  auto info = scan_of({SHIP_DAY}, 0);
  add_day_filter(*info, 10);
  auto const plan = scan::make_espresso_scan_plan(*info, accept_all);
  CHECK(plan.columns.data_column_names() == strings{"ship_day"});
  CHECK(plan.columns.output_layout.empty());
}

TEST_CASE("Espresso join filters: a scan gets only the filter published for its own column",
          "[scan][espresso_v1222]")
{
  auto const published = [](std::uint64_t keys) {
    auto filter              = std::make_shared<published_espresso_join_filter>();
    filter->valid_build_keys = keys;
    return filter;
  };
  // Any two addresses: a scan is identified by the address of its dynamic filter set.
  int const lineitem     = 0;
  int const orders       = 0;
  int const customer     = 0;
  auto const for_parts   = published(500);
  auto const for_orders  = published(100);
  auto const for_clients = published(50);
  register_espresso_join_filters({{espresso_join_filter_key(&lineitem, 1), for_parts},
                                  {espresso_join_filter_key(&lineitem, 0), for_orders},
                                  {espresso_join_filter_key(&orders, 1), for_clients}});

  // The smaller of the two filters on lineitem, not the still smaller one of the other table.
  auto const on_lineitem = find_espresso_join_filter(&lineitem, {"l_orderkey", "l_partkey"});
  REQUIRE(on_lineitem);
  CHECK(on_lineitem->probe_column == "l_orderkey");
  CHECK(on_lineitem->bloom == for_orders);

  auto const on_orders = find_espresso_join_filter(&orders, {"o_orderkey", "o_custkey"});
  REQUIRE(on_orders);
  CHECK(on_orders->probe_column == "o_custkey");
  CHECK(on_orders->bloom == for_clients);

  CHECK_FALSE(find_espresso_join_filter(&customer, {"c_custkey", "c_name"}));

  clear_espresso_join_filters();
  CHECK_FALSE(find_espresso_join_filter(&orders, {"o_orderkey", "o_custkey"}));
}

namespace {

constexpr int ROWS_PER_ROW_GROUP = 122'880;  // as DuckDB writes them

/// Writes the test table and runs one scan as the scan operator does. The table has
/// key = other_day = 0, 1, 2, ..., ship_day = key % 100, and note = 'a' or 'z' by turns.
class card_scan_fixture {
  // First, so that it is destroyed last: the requests that `cards` keeps own filters in GPU memory.
  std::unique_ptr<sirius::memory::sirius_memory_reservation_manager> _memory;

 public:
  card_scan_fixture()
    : _memory(sirius::test::operator_utils::initialize_memory_manager()),
      _path(_directory.file("table.parquet"))
  {
    write_table(1'000);
  }

  /// Replaces the table by one of @p rows rows.
  void write_table(std::int64_t rows)
  {
    sirius::test::scoped_sirius_disable disable_guard;
    duckdb::DuckDB db(nullptr);
    duckdb::Connection connection(db);
    auto const written = connection.Query(
      "COPY (SELECT i AS key, i % 100 AS ship_day, CASE WHEN i % 2 = 0 THEN 'a' ELSE 'z' END AS "
      "note, "
      "i AS other_day FROM range(" +
      std::to_string(rows) + ") t(i)) TO " + sirius::test::sql_literal(_path) +
      " (FORMAT PARQUET)");
    REQUIRE_FALSE(written->HasError());
  }

  struct outcome {
    filter_state state;
    std::unique_ptr<cudf::table> output;
  };

  /// For a table that fits in one split.
  outcome run(std::unique_ptr<scan::parquet_ingestible_table_info> info)
  {
    auto outcomes = run_splits(std::move(info));
    REQUIRE(outcomes.size() == 1);
    return std::move(outcomes.front());
  }

  /// The splits of the scan, one after the other.
  std::vector<outcome> run_splits(std::unique_ptr<scan::parquet_ingestible_table_info> info)
  {
    info->resolved_file_paths = {_path};
    auto ingestible           = scan::make_ingestible(std::move(info));
    auto const ioctx          = sirius::test::make_test_local_ioctx();
    auto file                 = ingestible->next_split_provider(
      [ioctx](std::string_view) -> std::shared_ptr<cucascade::io::ioctx> { return ioctx; })({});
    auto coalescer = ingestible->create_batch_coalescer();
    auto splits    = coalescer->push(std::move(file));
    for (auto& split : coalescer->flush()) {
      splits.push_back(std::move(split));
    }

    auto& space = *_memory->get_memory_space(cucascade::memory::Tier::GPU, 0);
    std::vector<outcome> outcomes;
    for (auto const& split : splits) {
      auto rows = ingestible->materialize_metadata_to_table(
        *split, space, _stream, /*like_swar_fastpath=*/false, nullptr);
      auto const state = rows.state;
      auto output      = state == filter_state::ROW_FILTERED_AND_PROJECTED
                           ? rows.table.release(_stream, space.get_default_allocator())
                           : ingestible->post_filter_and_project(
                          std::move(rows), space, _stream, false, nullptr, nullptr, {});
      _stream.synchronize();
      outcomes.push_back({state, std::move(output)});
    }
    return outcomes;
  }

  sirius::test::espresso_card_double cards;

 private:
  sirius::test::espresso_path_on _path_on;
  sirius::test::scratch_dir _directory{"espresso_scan"};
  std::string _path;
  rmm::cuda_stream _stream;
};

}  // namespace

TEST_CASE_METHOD(card_scan_fixture,
                 "Espresso scan: rows that the cards filtered are not filtered again",
                 "[scan][espresso_v1222]")
{
  auto info = scan_of({KEY, SHIP_DAY}, 1);
  add_day_filter(*info, 10);
  auto const result = run(std::move(info));
  REQUIRE(cards.requests.size() == 1);
  CHECK(cards.requests[0].projected_columns == strings{"key"});
  CHECK(result.state == filter_state::ROW_FILTERED_AND_PROJECTED);
  CHECK(result.output->num_columns() == 1);
  CHECK(result.output->num_rows() == 100);  // 10 of 100 days
}

TEST_CASE_METHOD(card_scan_fixture,
                 "Espresso scan: the GPU evaluates the conditions that the cards cannot",
                 "[scan][espresso_v1222]")
{
  auto info = scan_of({KEY, SHIP_DAY, NOTE}, 1);
  add_day_filter(*info, 10);
  add_note_filter(*info);
  auto const result = run(std::move(info));
  REQUIRE(cards.requests.size() == 1);
  CHECK(cards.requests[0].projected_columns == strings{"key", "note"});
  CHECK(result.output->num_columns() == 1);
  CHECK(result.output->num_rows() == 50);  // every second row of those 10 days
}

namespace {

/// A join filter with nothing but the range of its keys.
struct key_range_only final : sirius::op::sirius_dynamic_filter {
  [[nodiscard]] sirius::op::sirius_dynamic_filter_kind kind() const override
  {
    return sirius::op::sirius_dynamic_filter_kind::IN_LIST;
  }
};

/// The scan of other_day, key and ship_day where ship_day < 90, behind a join filter on the GPU
/// that keeps the keys 0, 10'000, 20'000, ..., all with ship_day 0.
std::unique_ptr<scan::parquet_ingestible_table_info> scan_behind_join_filter()
{
  auto const build_keys = cudf::sequence(
    300, cudf::numeric_scalar<std::int64_t>(0), cudf::numeric_scalar<std::int64_t>(10'000));
  auto join_filters = std::make_shared<sirius::op::sirius_dynamic_filter_set>();
  auto producer     = join_filters->register_producer({1});
  REQUIRE(producer.push_filter(
    1,
    std::make_shared<sirius::op::sirius_dynamic_in_list_filter>(
      *build_keys, cudf::get_default_stream(), cudf::get_current_device_resource_ref())));
  cudf::get_default_stream().sync();

  auto info                    = scan_of({OTHER_DAY, KEY, SHIP_DAY}, 3);
  info->sirius_dynamic_filters = join_filters;
  add_day_filter(*info, 90);
  return info;
}

}  // namespace

TEST_CASE_METHOD(card_scan_fixture,
                 "Espresso scan: the cards get no row group that a join's key range rules out",
                 "[scan][espresso_v1222]")
{
  write_table(4 * ROWS_PER_ROW_GROUP);
  auto info                    = scan_of({KEY}, 1);
  info->sirius_dynamic_filters = std::make_shared<sirius::op::sirius_dynamic_filter_set>();
  auto producer                = info->sirius_dynamic_filters->register_producer({0});
  auto filter                  = std::make_shared<key_range_only>();
  filter->set_key_range({2 * ROWS_PER_ROW_GROUP + 10,
                         2 * ROWS_PER_ROW_GROUP + 20,
                         sirius::op::membership_key_family::signed_int});
  REQUIRE(producer.push_filter(0, filter));

  auto const result = run(std::move(info));
  REQUIRE(cards.requests.size() == 1);
  REQUIRE(cards.requests[0].file_slices.size() == 1);
  CHECK(cards.requests[0].file_slices[0].row_group_indices == std::vector<std::uint32_t>{2});
  CHECK(result.output->num_rows() == ROWS_PER_ROW_GROUP);  // the join tests the keys themselves
}

TEST_CASE_METHOD(
  card_scan_fixture,
  "Espresso scan: once a join filter has been seen to drop rows, its keys come first",
  "[scan][espresso_v1222]")
{
  constexpr int ROW_GROUPS = scan::ESPRESSO_MAX_ROW_GROUPS_PER_SPLIT + 4;
  write_table(ROW_GROUPS * ROWS_PER_ROW_GROUP);
  auto const results = run_splits(scan_behind_join_filter());
  REQUIRE(results.size() == 2);

  // The first split is read at once and counted. The operator behind the scan filters it.
  CHECK_FALSE(cards.requests[0].key_first);
  CHECK(cards.rows[0].returned == cards.rows[0].passed_cards);
  CHECK(results[0].output->num_rows() == cards.rows[0].passed_cards);

  REQUIRE(cards.requests[1].key_first);
  CHECK(cards.requests[1].key_first->key_columns == strings{"key"});
  CHECK(cards.requests[1].projected_columns == strings{"other_day", "key", "ship_day"});
  CHECK(cards.rows[1].passed_cards == 442'360);  // ship_day < 90, keys from 1,966,080 on
  CHECK(cards.rows[1].returned == 49);           // 1,970,000 to 2,450,000
  CHECK(results[1].output->num_columns() == 3);
  CHECK(results[1].output->num_rows() == 49);
}

TEST_CASE_METHOD(card_scan_fixture,
                 "Espresso scan: without key-first reads the operator behind the scan filters",
                 "[scan][espresso_v1222]")
{
  sirius::util::env_guard const setting("ESPRESSO_V1222_JOIN_FILTERS", "small");
  auto const result = run(scan_behind_join_filter());
  REQUIRE(cards.requests.size() == 1);
  CHECK_FALSE(cards.requests[0].key_first);
  CHECK(result.output->num_rows() == 900);  // ship_day < 90
}

TEST_CASE_METHOD(card_scan_fixture,
                 "Espresso scan: ILIKE, which the GPU cannot evaluate, runs on the cards",
                 "[scan][espresso_v1222]")
{
  auto info = scan_of({KEY, NOTE}, 1);
  info->table_filters->PushFilter(duckdb::ProjectionIndex(NOTE), ilike_filter("A"));
  auto const result = run(std::move(info));
  REQUIRE(cards.requests.size() == 1);
  CHECK(cards.requests[0].projected_columns == strings{"key"});
  CHECK(result.output->num_rows() == 500);
}
