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

#include <rmm/error.hpp>

#include <cuda_runtime.h>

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

#include <algorithm>
#include <filesystem>
#include <functional>
#include <iterator>
#include <memory>
#include <numeric>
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

TEST_CASE("Espresso scan: only a narrowed output overrides the file's physical type",
          "[scan][espresso_v1222][parquet_footer_narrowing]")
{
  auto info = scan_of({SHIP_DAY, KEY, NOTE}, 2);
  // An output-only decimal can have a different scale in the selected file. The card must
  // preserve that scale until the reader converts the values to the declared type.
  info->returned_types[SHIP_DAY] = sirius::logical_type::make_decimal(16, 3);
  add_note_filter(*info);
  auto const decimal = cudf::data_type{cudf::type_id::DECIMAL64, -3};
  auto const narrow  = cudf::data_type{cudf::type_id::INT32};
  auto const file_type = cudf::data_type{cudf::type_id::EMPTY};
  info->planned_output_physical_types = {decimal, narrow};
  auto const plan = scan::make_espresso_scan_plan(*info, accept_all);
  REQUIRE(plan.columns.data_column_names() == strings{"ship_day", "key", "note"});
  CHECK(plan.data_column_physical_types ==
        std::vector<cudf::data_type>{file_type, narrow, file_type});

  info->planned_output_physical_types[1] = cudf::data_type{cudf::type_id::INT64};
  CHECK(scan::make_espresso_scan_plan(*info, accept_all).data_column_physical_types.empty());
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

  // When a COUNT(*) scan filters only a VARCHAR column (`note`), it must pick a fixed-width numeric
  // carrier column (`key`) from the schema rather than transferring the wide VARCHAR column.
  auto text_filtered_count = scan_of({NOTE}, 0);
  text_filtered_count->table_filters->PushFilter(duckdb::ProjectionIndex(NOTE), ilike_filter("A"));
  auto const carrier_plan = scan::make_espresso_scan_plan(*text_filtered_count, accept_all);
  CHECK(carrier_plan.columns.data_column_names() == strings{"key"});
  CHECK(carrier_plan.columns.output_layout.empty());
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

/// Of a row group with @p columns BIGINT columns, once decoded.
constexpr std::size_t bytes_of_row_group(std::size_t columns)
{
  return columns * ROWS_PER_ROW_GROUP * sizeof(std::int64_t);
}

/// Writes the test table and runs one scan as the scan operator does. The table has
/// key = other_day = 0, 1, 2, ..., ship_day = key % 100, and note = 'a' or 'z' by turns. It is one
/// file, or several that are spread over the eight cards of the double.
class card_scan_fixture {
  // First, so that it is destroyed last: the requests that `cards` keeps own filters in GPU memory.
  std::unique_ptr<sirius::memory::sirius_memory_reservation_manager> _memory;

 public:
  card_scan_fixture() : _memory(sirius::test::operator_utils::initialize_memory_manager())
  {
    write_table(1'000);
  }

  /// Replaces the table by one of @p rows rows in each of @p files files.
  void write_table(std::int64_t rows, int files = 1)
  {
    sirius::test::scoped_sirius_disable disable_guard;
    duckdb::DuckDB db(nullptr);
    duckdb::Connection connection(db);
    _paths.clear();
    for (int file = 0; file < files; ++file) {
      auto const card = "d" + std::to_string(file % 8);
      std::filesystem::create_directories(_directory.path() / card);
      _paths.push_back(_directory.file(card + "/table-" + std::to_string(file) + ".parquet"));
      auto const written = connection.Query(
        "COPY (SELECT i AS key, i % 100 AS ship_day, CASE WHEN i % 2 = 0 THEN 'a' ELSE 'z' END AS "
        "note, "
        "i AS other_day FROM range(" +
        std::to_string(file * rows) + ", " + std::to_string((file + 1) * rows) + ") t(i)) TO " +
        sirius::test::sql_literal(_paths.back()) + " (FORMAT PARQUET)");
      REQUIRE_FALSE(written->HasError());
    }
  }

  /// Writes a wide 9-column table (`key`, `ship_day`, `note`, `other_day`, plus five full-width
  /// 64-bit payload columns `p1..p5` totaling > 4.5 MiB/row-group sent over PCIe) so two-step
  /// reading physically saves >= 2 MiB/row-group and beats the BAR1 slot-turnaround ceiling by
  /// >= 15%.
  void write_wide_payload_table(std::int64_t rows)
  {
    sirius::test::scoped_sirius_disable disable_guard;
    duckdb::DuckDB db(nullptr);
    duckdb::Connection connection(db);
    _paths = {_directory.file("d0/wide-table.parquet")};
    std::filesystem::create_directories(_directory.path() / "d0");
    auto const written = connection.Query(
      "COPY (SELECT i AS key, i % 100 AS ship_day, "
      "CASE WHEN i % 2 = 0 THEN 'a' ELSE 'z' END AS note, "
      "(i % 2) * 5000000000 + i AS other_day, "
      "(i % 2) * 5000000000 + 100000000 + i AS p1, "
      "(i % 2) * 5000000000 + 200000000 + i AS p2, "
      "(i % 2) * 5000000000 + 300000000 + i AS p3, "
      "(i % 2) * 5000000000 + 400000000 + i AS p4, "
      "(i % 2) * 5000000000 + 500000000 + i AS p5 "
      "FROM range(" +
      std::to_string(rows) + ") t(i)) TO " + sirius::test::sql_literal(_paths.back()) +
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

  /// The splits of the scan, one after the other. @p before_split is called with the number of the
  /// split before each attempt of its task.
  std::vector<outcome> run_splits(
    std::unique_ptr<scan::parquet_ingestible_table_info> info,
    int attempts                                  = 1,
    std::function<void(std::size_t)> before_split = [](std::size_t) {})
  {
    info->resolved_file_paths = _paths;
    auto ingestible           = scan::make_ingestible(std::move(info));
    auto const ioctx          = sirius::test::make_test_local_ioctx();
    auto coalescer            = ingestible->create_batch_coalescer();
    std::vector<std::unique_ptr<scan::scan_info>> splits;
    auto const keep = [&](std::vector<std::unique_ptr<scan::scan_info>> more) {
      std::ranges::move(more, std::back_inserter(splits));
    };
    for (std::size_t file = 0; file < _paths.size(); ++file) {
      keep(coalescer->push(ingestible->next_split_provider(
        [ioctx](std::string_view) -> std::shared_ptr<cucascade::io::ioctx> { return ioctx; })({})));
    }
    keep(coalescer->flush());

    auto& space            = *_memory->get_memory_space(cucascade::memory::Tier::GPU, 0);
    auto const materialize = [&](scan::scan_info const& split) {
      return ingestible->materialize_metadata_to_table(
        split, space, _stream, /*like_swar_fastpath=*/false, nullptr);
    };
    std::vector<outcome> outcomes;
    for (std::size_t number = 0; number < splits.size(); ++number) {
      auto const& split = splits[number];
      for (int failed = 0; failed + 1 < attempts; ++failed) {
        before_split(number);
        try {
          (void)materialize(*split);  // the operator fails after this, and the rows are gone
        } catch (rmm::out_of_memory const&) {
        }
      }
      before_split(number);
      auto rows        = materialize(*split);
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
  std::vector<std::string> _paths;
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
  REQUIRE(cards.scans.size() == 1);
  CHECK(cards.scans[0].request.projected_columns == strings{"key"});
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
  REQUIRE(cards.scans.size() == 1);
  CHECK(cards.scans[0].request.projected_columns == strings{"key", "note"});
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

std::unique_ptr<scan::parquet_ingestible_table_info> wide_scan_behind_join_filter()
{
  auto const build_keys = cudf::sequence(
    300, cudf::numeric_scalar<std::int64_t>(0), cudf::numeric_scalar<std::int64_t>(10'000));
  auto join_filters = std::make_shared<sirius::op::sirius_dynamic_filter_set>();
  auto producer     = join_filters->register_producer({1});
  join_filters->freeze_registration();
  REQUIRE(producer.push_filter(
    1,
    std::make_shared<sirius::op::sirius_dynamic_in_list_filter>(
      *build_keys, cudf::get_default_stream(), cudf::get_current_device_resource_ref())));
  cudf::get_default_stream().sync();

  auto info            = std::make_unique<scan::parquet_ingestible_table_info>();
  info->names          = {"key", "ship_day", "note", "other_day", "p1", "p2", "p3", "p4", "p5"};
  info->returned_types = {sirius::logical_type::make(sirius::type_id::BIGINT),
                          sirius::logical_type::make(sirius::type_id::BIGINT),
                          sirius::logical_type::make(sirius::type_id::VARCHAR),
                          sirius::logical_type::make(sirius::type_id::BIGINT),
                          sirius::logical_type::make(sirius::type_id::BIGINT),
                          sirius::logical_type::make(sirius::type_id::BIGINT),
                          sirius::logical_type::make(sirius::type_id::BIGINT),
                          sirius::logical_type::make(sirius::type_id::BIGINT),
                          sirius::logical_type::make(sirius::type_id::BIGINT)};
  for (duckdb::idx_t col = 0; col < info->names.size(); ++col) {
    info->column_ids.emplace_back(col);
  }
  info->projection_ids         = {OTHER_DAY, KEY, SHIP_DAY, 4, 5, 6, 7, 8};
  info->projected_output_count = 8;
  info->table_filters          = duckdb::make_uniq<duckdb::TableFilterSet>();
  info->sirius_dynamic_filters = join_filters;
  add_day_filter(*info, 90);
  return info;
}

/// The scan of other_day, key and ship_day where ship_day < 90, behind a join filter on the GPU
/// that keeps the keys 0, 10'000, 20'000, ..., all with ship_day 0.
std::unique_ptr<scan::parquet_ingestible_table_info> scan_behind_join_filter()
{
  auto const build_keys = cudf::sequence(
    300, cudf::numeric_scalar<std::int64_t>(0), cudf::numeric_scalar<std::int64_t>(10'000));
  auto join_filters = std::make_shared<sirius::op::sirius_dynamic_filter_set>();
  auto producer     = join_filters->register_producer({1});
  join_filters->freeze_registration();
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
  REQUIRE(cards.scans.size() == 1);
  REQUIRE(cards.scans[0].files.size() == 1);
  CHECK(cards.scans[0].files[0].row_group_indices == std::vector<std::uint32_t>{2});
  CHECK(result.output->num_rows() == ROWS_PER_ROW_GROUP);  // the join tests the keys themselves
}

TEST_CASE_METHOD(
  card_scan_fixture,
  "Espresso scan: once a join filter drops enough wide payload bytes, its keys come first",
  "[scan][espresso_v1222]")
{
  constexpr std::int64_t ROWS = 20 * ROWS_PER_ROW_GROUP;
  write_wide_payload_table(ROWS);
  auto info                    = wide_scan_behind_join_filter();
  info->approximate_batch_size = 12 * bytes_of_row_group(8);
  auto const results           = run_splits(std::move(info));
  REQUIRE(results.size() == 2);
  REQUIRE(cards.scans.size() == 2);

  // The first split is read alone and at once, and counted. The operator behind the scan filters
  // it.
  CHECK_FALSE(cards.scans[0].request.key_first);
  CHECK(cards.scans[0].rows.returned == cards.scans[0].rows.passed_cards);
  CHECK(results[0].output->num_rows() == cards.scans[0].rows.passed_cards);

  auto const first_key = static_cast<std::int64_t>(cards.scans[0].rows.in_row_groups);
  REQUIRE(cards.scans[1].request.key_first);
  CHECK(cards.scans[1].request.key_first->key_columns == strings{"key"});
  REQUIRE(cards.scans[1].request.key_first->extra_first_columns.has_value());
  CHECK(cards.scans[1].request.projected_columns ==
        strings{"other_day", "key", "ship_day", "p1", "p2", "p3", "p4", "p5"});
  CHECK(cards.scans[1].rows.passed_cards > 100'000);  // ship_day < 90
  // The build side has every key that is a multiple of 10'000.
  auto const partners = (ROWS - 1) / 10'000 - (first_key - 1) / 10'000;
  CHECK(cards.scans[1].rows.returned == partners);
  CHECK(results[1].output->num_columns() == 8);
  CHECK(results[1].output->num_rows() == partners);
}

TEST_CASE_METHOD(
  card_scan_fixture,
  "Espresso scan: narrow join-filtered scan skips take_alone and launches all cards in one step",
  "[scan][espresso_v1222]")
{
  // Narrow 3-column numeric scan (~1.4 MiB/RG < 2 MiB threshold and below BAR1 turnaround ceiling):
  // pre-gate `can_two_step_ever_win` returns false, so split 0 does NOT run alone — all splits
  // share a single one-step card flow immediately!
  constexpr std::int64_t ROWS = 20 * ROWS_PER_ROW_GROUP;
  write_table(ROWS);
  auto info                    = scan_behind_join_filter();
  info->approximate_batch_size = 12 * bytes_of_row_group(3);
  auto const results           = run_splits(std::move(info));
  REQUIRE(results.size() == 2);
  REQUIRE(cards.scans.size() == 1);
  CHECK_FALSE(cards.scans[0].request.key_first);
}

TEST_CASE_METHOD(card_scan_fixture,
                 "Espresso scan: without key-first reads the operator behind the scan filters",
                 "[scan][espresso_v1222]")
{
  sirius::util::env_guard const setting("ESPRESSO_V1222_JOIN_FILTERS", "small");
  auto const result = run(scan_behind_join_filter());
  REQUIRE(cards.scans.size() == 1);
  CHECK_FALSE(cards.scans[0].request.key_first);
  CHECK(result.output->num_rows() == 900);  // ship_day < 90
}

namespace {

/// The first column of all @p results, sorted.
std::vector<std::int64_t> sorted_keys(std::vector<card_scan_fixture::outcome> const& results)
{
  std::vector<std::int64_t> keys;
  for (auto const& result : results) {
    auto const column = result.output->view().column(0);
    auto const first  = keys.size();
    keys.resize(first + column.size());
    REQUIRE(cudaMemcpy(keys.data() + first,
                       column.data<std::int64_t>(),
                       column.size() * sizeof(std::int64_t),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
  }
  std::ranges::sort(keys);
  return keys;
}

/// The keys 0 to @p rows - 1 with a ship_day below @p day: none is missing, and none comes twice.
bool are_all_keys_once(std::vector<std::int64_t> const& keys, std::int64_t rows, int day = 100)
{
  std::vector<std::int64_t> expected(rows);
  std::iota(expected.begin(), expected.end(), 0);
  std::erase_if(expected, [&](std::int64_t key) { return key % 100 >= day; });
  return keys == expected;
}

constexpr int FILES             = 24;  // three per card
constexpr int ROWS_OF_ALL_FILES = FILES * ROWS_PER_ROW_GROUP;

}  // namespace

TEST_CASE_METHOD(card_scan_fixture,
                 "Espresso scan: all cards have work until the last files",
                 "[scan][espresso_v1222]")
{
  write_table(ROWS_PER_ROW_GROUP, FILES);
  auto info                    = scan_of({KEY}, 1);
  info->approximate_batch_size = 2 * bytes_of_row_group(1);
  auto const results           = run_splits(std::move(info));

  CHECK(results.size() >= FILES / 2);  // a split has the files of one or two cards
  REQUIRE(cards.scans.size() == 1);
  CHECK(cards.scans[0].files.size() == FILES);
  CHECK(cards.mean_cards_with_work(cards.scans[0]) >= 7.5);
  CHECK(are_all_keys_once(sorted_keys(results), ROWS_OF_ALL_FILES));
}

TEST_CASE_METHOD(card_scan_fixture,
                 "Espresso scan: the few rows that pass come in few tables",
                 "[scan][espresso_v1222]")
{
  write_table(ROWS_PER_ROW_GROUP, FILES);
  auto info                    = scan_of({KEY, SHIP_DAY}, 1);
  info->approximate_batch_size = 2 * bytes_of_row_group(1);
  add_day_filter(*info, 20);  // a fifth of the rows
  auto const results = run_splits(std::move(info));

  auto const has_rows = [](outcome const& result) { return result.output->num_rows() > 0; };
  REQUIRE(results.size() >= FILES / 2);
  // The first task borrowed the second task's entire share, but did not drain the cards.
  CHECK(results.front().output->num_rows() > 0);
  CHECK(results[1].output->num_rows() == 0);
  // A fifth of 24 row groups fills at most two tables and a half.
  CHECK(std::ranges::count_if(results, has_rows) >= 2);
  CHECK(std::ranges::count_if(results, has_rows) <= 3);
  CHECK(results.back().output->num_columns() == 1);
  CHECK(are_all_keys_once(sorted_keys(results), ROWS_OF_ALL_FILES, 20));
}

TEST_CASE_METHOD(card_scan_fixture,
                 "Espresso scan: a task that runs again loses no row and brings none twice",
                 "[scan][espresso_v1222]")
{
  write_table(ROWS_PER_ROW_GROUP, FILES);
  int const day = GENERATE(100, 20);  // 20: a task takes more than its share
  auto info     = scan_of({KEY, SHIP_DAY}, 1);
  add_day_filter(*info, day);
  info->approximate_batch_size = 5 * bytes_of_row_group(1);
  SECTION("because an operator after the scan failed")
  {
    auto const results    = run_splits(std::move(info), 2);
    std::size_t rows_read = 0;
    for (auto const& scan : cards.scans) {
      rows_read += scan.rows.in_row_groups;
    }
    CHECK(rows_read > ROWS_OF_ALL_FILES);  // some were read again
    CHECK(are_all_keys_once(sorted_keys(results), ROWS_OF_ALL_FILES, day));
  }
  SECTION("because the scan itself found no memory")
  {
    auto const no_memory = [&, attempt = 0](std::size_t) mutable {
      cards.takes_without_memory = attempt++ % 2 == 0 ? 1 : 0;
    };
    auto const results = run_splits(std::move(info), 2, no_memory);
    CHECK(are_all_keys_once(sorted_keys(results), ROWS_OF_ALL_FILES, day));
  }
}

TEST_CASE_METHOD(card_scan_fixture,
                 "Espresso scan: a row group that comes twice is an error",
                 "[scan][espresso_v1222]")
{
  write_table(ROWS_PER_ROW_GROUP, FILES);
  cards.repeats_a_row_group = true;
  CHECK_THROWS_WITH(run_splits(scan_of({KEY}, 1)),
                    Catch::Matchers::ContainsSubstring("which nobody waits for"));
}

TEST_CASE_METHOD(card_scan_fixture,
                 "Espresso scan: before the last join filter has come a task reads only its split",
                 "[scan][espresso_v1222]")
{
  write_table(ROWS_PER_ROW_GROUP, FILES);
  auto info                    = scan_of({KEY}, 1);
  info->approximate_batch_size = 2 * bytes_of_row_group(1);
  info->sirius_dynamic_filters = std::make_shared<sirius::op::sirius_dynamic_filter_set>();
  auto producer                = info->sirius_dynamic_filters->register_producer({0});
  info->sirius_dynamic_filters->freeze_registration();

  constexpr std::size_t FIRST_WITH_FILTER = 2;
  auto const results                      = run_splits(std::move(info), 1, [&](std::size_t split) {
    if (split == FIRST_WITH_FILTER) { producer.finish(); }
  });
  REQUIRE(cards.scans.size() == FIRST_WITH_FILTER + 1);
  auto const first  = cards.scans[0].files.size();
  auto const second = cards.scans[1].files.size();
  CHECK(first <= 2);
  CHECK(second <= 2);
  CHECK(cards.scans[2].files.size() == FILES - first - second);  // all others at once
  CHECK(are_all_keys_once(sorted_keys(results), ROWS_OF_ALL_FILES));
}

TEST_CASE_METHOD(card_scan_fixture,
                 "Espresso scan: ILIKE, which the GPU cannot evaluate, runs on the cards",
                 "[scan][espresso_v1222]")
{
  auto info = scan_of({KEY, NOTE}, 1);
  info->table_filters->PushFilter(duckdb::ProjectionIndex(NOTE), ilike_filter("A"));
  auto const result = run(std::move(info));
  REQUIRE(cards.scans.size() == 1);
  CHECK(cards.scans[0].request.projected_columns == strings{"key"});
  CHECK(result.output->num_rows() == 500);
}

TEST_CASE_METHOD(card_scan_fixture,
                 "Espresso scan: many files are submitted in two stages (starter 32, then all rest)",
                 "[scan][espresso_v1222]")
{
  constexpr int MANY_FILES          = 96;
  constexpr int ROWS_PER_SMALL_FILE = 1'000;
  write_table(ROWS_PER_SMALL_FILE, MANY_FILES);
  auto info                    = scan_of({KEY}, 1);
  info->approximate_batch_size = 2 * ROWS_PER_SMALL_FILE * sizeof(std::int64_t);

  std::size_t submitted_after_first_split  = 0;
  std::size_t submitted_after_second_split = 0;
  auto const results                       = run_splits(std::move(info), 1, [&](std::size_t split) {
    if (split == 1 && !cards.scans.empty()) {
      submitted_after_first_split = cards.scans[0].files.size();
    }
    if (split == 2 && !cards.scans.empty()) {
      submitted_after_second_split = cards.scans[0].files.size();
    }
  });

  REQUIRE(cards.scans.size() == 1);
  // Stage 1: first task submitted only the 32-file starter batch and immediately returned its rows.
  CHECK(submitted_after_first_split == 32);
  // Stage 2: second task submitted all remaining 64 files in one bulk call (96 total).
  CHECK(submitted_after_second_split == MANY_FILES);
  CHECK(cards.scans[0].files.size() == MANY_FILES);
  CHECK(are_all_keys_once(sorted_keys(results), MANY_FILES * ROWS_PER_SMALL_FILE));
}

TEST_CASE_METHOD(card_scan_fixture,
                 "Espresso scan: a large first take returns only the planned share in one table",
                 "[scan][espresso_v1222]")
{
  // All eight cards have work. Return one full share without borrowing the next group.
  constexpr std::size_t budget = std::size_t{20} << 20;
  constexpr std::size_t group_bytes = bytes_of_row_group(3);
  write_table(4 * ROWS_PER_ROW_GROUP, FILES);
  auto info                    = scan_of({KEY, SHIP_DAY, OTHER_DAY}, 3);
  info->approximate_batch_size = budget;

  std::size_t takes_after_first_split = 0;
  auto const results                  = run_splits(std::move(info), 1, [&](std::size_t split) {
    if (split == 1 && !cards.scans.empty()) {
      takes_after_first_split = cards.scans[0].takes.size();
    }
  });
  REQUIRE_FALSE(results.empty());
  CHECK(takes_after_first_split == 1);
  auto const& first = *results.front().output;
  CHECK(first.num_rows() % ROWS_PER_ROW_GROUP == 0);
  CHECK(first.alloc_size() <= budget);
  CHECK(first.alloc_size() + group_bytes > budget);
  CHECK(are_all_keys_once(sorted_keys(results), 4 * ROWS_OF_ALL_FILES));
}

TEST_CASE_METHOD(card_scan_fixture,
                 "Espresso scan: finishing a large share does not start borrowing again",
                 "[scan][espresso_v1222]")
{
  // Two shares of 12 groups. After the first eight, only two can be deferred to the last
  // task. The required second take must not turn the first task into a small-result coalescer.
  write_table(ROWS_PER_ROW_GROUP, FILES);
  auto info                    = scan_of({KEY, SHIP_DAY, OTHER_DAY}, 3);
  info->approximate_batch_size = std::size_t{35} << 20;

  auto const results = run_splits(std::move(info));
  REQUIRE(results.size() == 2);
  CHECK(results.front().output->num_rows() == 10 * ROWS_PER_ROW_GROUP);
  CHECK(results.back().output->num_rows() == 14 * ROWS_PER_ROW_GROUP);
  CHECK(are_all_keys_once(sorted_keys(results), ROWS_OF_ALL_FILES));
}

TEST_CASE_METHOD(card_scan_fixture,
                 "Espresso scan: coalesced batch size is capped at 64 MiB for early downstream start",
                 "[scan][espresso_v1222]")
{
  // 24 files * 4 row groups = 96 row groups; with 50% surviving (`ship_day < 50`), total 3-column
  // BIGINT output is ~135 MiB across multiple 90 MiB planner splits. Without the 64 MiB cap the
  // first task would coalesce >= 90 MiB before emitting; with the cap it stops right past 64 MiB.
  write_table(4 * ROWS_PER_ROW_GROUP, FILES);
  auto info = scan_of({KEY, SHIP_DAY, OTHER_DAY}, 3);
  add_day_filter(*info, 50);
  info->approximate_batch_size = std::size_t{90} << 20;

  auto const results = run_splits(std::move(info));
  REQUIRE_FALSE(results.empty());
  CHECK(results.front().output->alloc_size() >= (std::size_t{64} << 20));
  CHECK(results.front().output->alloc_size() <= (std::size_t{72} << 20));
  CHECK(are_all_keys_once(sorted_keys(results), 4 * ROWS_OF_ALL_FILES, 50));
}
