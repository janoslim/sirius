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

// translate_scan_filter: SQL condition in, device conditions out. DuckDB itself binds the SQL, so
// the expressions have the shapes that real queries produce. A translated condition must keep
// exactly the rows SQL keeps; everything else has to come back in `kept`.

#include <catch.hpp>
#include <duckdb.hpp>
#include <duckdb/common/types/date.hpp>
#include <duckdb/planner/expression/bound_between_expression.hpp>
#include <duckdb/planner/expression/bound_columnref_expression.hpp>
#include <duckdb/planner/expression/bound_conjunction_expression.hpp>
#include <duckdb/planner/expression/bound_reference_expression.hpp>
#include <duckdb/planner/expression_iterator.hpp>
#include <duckdb/planner/filter/expression_filter.hpp>
#include <duckdb/planner/operator/logical_filter.hpp>
#include <duckdb/planner/operator/logical_get.hpp>
#include <flowcsd/scan_condition_translator.hpp>
#include <helper/type_conversions.hpp>
#include <utils/table_filter_test_utils.hpp>

#include <cstdint>
#include <limits>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace {

using sirius::flowcsd::string_match_condition;
using sirius::flowcsd::translated_scan_filter;

bool accept_all(string_match_condition const&) { return true; }

std::size_t count_conjuncts(duckdb::Expression const& expression)
{
  if (expression.GetExpressionType() != duckdb::ExpressionType::CONJUNCTION_AND) { return 1; }
  std::size_t count = 0;
  for (auto const& part : expression.Cast<duckdb::BoundConjunctionExpression>().GetChildren()) {
    count += count_conjuncts(*part);
  }
  return count;
}

/// How many conditions the engine still has to evaluate.
std::size_t kept_count(translated_scan_filter const& result)
{
  std::size_t count = result.kept.GetMultiColumnFilters().size();
  for (auto const& entry : result.kept) {
    count += count_conjuncts(*entry.Filter().Cast<duckdb::ExpressionFilter>().expr);
  }
  return count;
}

constexpr std::int64_t kInt64Min = std::numeric_limits<std::int64_t>::min();
constexpr std::int64_t kInt64Max = std::numeric_limits<std::int64_t>::max();

std::int64_t days(int year, int month, int day)
{
  return duckdb::Date::FromDate(year, month, day).days;
}

std::set<duckdb::idx_t> referenced_columns(duckdb::Expression const& expression)
{
  std::set<duckdb::idx_t> columns;
  duckdb::ExpressionIterator::VisitExpression<duckdb::BoundReferenceExpression>(
    expression,
    [&](duckdb::BoundReferenceExpression const& reference) { columns.insert(reference.Index()); });
  return columns;
}

/// A single-column table filter calls its column number 0, whichever column it is.
void renumber_only_column(duckdb::unique_ptr<duckdb::Expression>& expression)
{
  duckdb::ExpressionIterator::VisitExpressionMutable<duckdb::BoundReferenceExpression>(
    expression,
    [](duckdb::BoundReferenceExpression& reference, duckdb::unique_ptr<duckdb::Expression>&) {
      reference.IndexMutable() = 0;
    });
}

/// Move the conjuncts of the plan's WHERE clause into the filter set a scan would receive.
void push_where_clause(duckdb::LogicalOperator& plan, duckdb::TableFilterSet& filters)
{
  if (plan.type == duckdb::LogicalOperatorType::LOGICAL_FILTER) {
    for (auto& conjunct : plan.expressions) {
      auto const columns = referenced_columns(*conjunct);
      if (columns.size() == 1) {
        renumber_only_column(conjunct);
        filters.PushFilter(duckdb::ProjectionIndex(*columns.begin()),
                           duckdb::make_uniq<duckdb::ExpressionFilter>(std::move(conjunct)));
      } else {
        filters.PushMultiColumnFilter(duckdb::make_uniq<duckdb::ExpressionFilter>(
          std::move(conjunct),
          duckdb::vector<duckdb::ProjectionIndex>(columns.begin(), columns.end())));
      }
    }
  }
  for (auto& child : plan.children) {
    push_where_clause(*child, filters);
  }
}

/// The columns of the test table, one per type that behaves differently.
std::vector<std::pair<std::string, duckdb::LogicalType>> const& table_columns()
{
  using duckdb::LogicalType;
  static std::vector<std::pair<std::string, LogicalType>> const columns{
    {"small", LogicalType::SMALLINT},
    {"i", LogicalType::INTEGER},
    {"b", LogicalType::BIGINT},
    {"u", LogicalType::UINTEGER},
    {"d", LogicalType::DATE},
    {"ts", LogicalType::TIMESTAMP},
    {"money", LogicalType::DECIMAL(15, 2)},
    {"wide", LogicalType::DECIMAL(30, 2)},
    {"f", LogicalType::DOUBLE},
    {"s", LogicalType::VARCHAR},
    {"s2", LogicalType::VARCHAR}};
  return columns;
}

/// The translation of `SELECT * FROM t WHERE <condition>`.
translated_scan_filter translate(std::string const& condition)
{
  std::string column_list;
  duckdb::vector<std::string> names;
  duckdb::vector<sirius::logical_type> types;
  for (auto const& [name, type] : table_columns()) {
    column_list += (column_list.empty() ? "" : ", ") + name + " " + type.ToString();
    names.push_back(name);
    types.push_back(sirius::from_duckdb(type));
  }

  duckdb::DuckDB db(nullptr);
  duckdb::Connection connection(db);
  REQUIRE_FALSE(connection.Query("CREATE TABLE t(" + column_list + ")")->HasError());
  // Keep the conditions in one LogicalFilter over a scan of all columns: the table is empty, so its
  // statistics would remove them. Sirius disables in_clause itself. Other rewrites (constant
  // folding, LIKE to prefix/contains) stay on.
  REQUIRE_FALSE(
    connection
      .Query("SET disabled_optimizers = "
             "'filter_pushdown,filter_pullup,statistics_propagation,unused_columns,in_clause'")
      ->HasError());
  auto plan = connection.ExtractPlan("SELECT * FROM t WHERE " + condition);
  REQUIRE(plan);
  duckdb::TableFilterSet filters;
  push_where_clause(*plan, filters);
  // The filter's column numbers count the columns that the scan below it returns.
  auto const* scan = plan.get();
  while (!scan->children.empty()) {
    scan = scan->children.front().get();
  }
  auto const& get = scan->Cast<duckdb::LogicalGet>();
  REQUIRE(get.projection_ids.empty());
  return sirius::flowcsd::translate_scan_filter(
    filters, get.GetColumnIds(), names, types, accept_all);
}

void expect_range(std::string const& condition,
                  std::string const& column,
                  std::int64_t low,
                  std::int64_t high)
{
  INFO(condition);
  auto const result = translate(condition);
  CHECK(kept_count(result) == 0);
  CHECK(result.for_device.string_matches.empty());
  REQUIRE(result.for_device.number_ranges.size() == 1);
  auto const& range = result.for_device.number_ranges.front();
  CHECK(range.column == column);
  CHECK(range.low == low);
  CHECK(range.high == high);
}

/// A condition no row can satisfy; how the empty range is written does not matter.
void expect_nothing_selected(std::string const& condition)
{
  INFO(condition);
  auto const result = translate(condition);
  CHECK(kept_count(result) == 0);
  REQUIRE(result.for_device.number_ranges.size() == 1);
  CHECK(result.for_device.number_ranges.front().low > result.for_device.number_ranges.front().high);
}

void expect_match(std::string const& condition,
                  std::set<std::string> const& patterns,
                  bool negate    = false,
                  bool fold_case = false)
{
  INFO(condition);
  auto const result = translate(condition);
  CHECK(kept_count(result) == 0);
  CHECK(result.for_device.number_ranges.empty());
  REQUIRE(result.for_device.string_matches.size() == 1);
  auto const& match = result.for_device.string_matches.front();
  CHECK(match.column == "s");
  CHECK(std::set<std::string>(match.like_patterns.begin(), match.like_patterns.end()) == patterns);
  CHECK(match.negate == negate);
  CHECK(match.fold_case == fold_case);
}

void expect_kept(std::string const& condition, std::size_t kept_conditions = 1)
{
  INFO(condition);
  auto const result = translate(condition);
  CHECK(kept_count(result) == kept_conditions);
  CHECK(result.for_device.number_ranges.empty());
  CHECK(result.for_device.string_matches.empty());
  CHECK(result.for_device.not_null_columns.empty());
}

}  // namespace

TEST_CASE("translate_scan_filter: integer comparisons become inclusive ranges",
          "[scan][espresso_v1222]")
{
  expect_range("b = 7", "b", 7, 7);
  expect_range("b >= 7", "b", 7, kInt64Max);
  expect_range("b > 7", "b", 8, kInt64Max);
  expect_range("b <= 7", "b", kInt64Min, 7);
  expect_range("b < 7", "b", kInt64Min, 6);
  expect_range("7 < b", "b", 8, kInt64Max);
  expect_range("b < -7", "b", kInt64Min, -8);
  expect_range("b BETWEEN 3 AND 9", "b", 3, 9);
  expect_range("i BETWEEN 3 AND 9", "i", 3, 9);
  expect_range("small < 100", "small", kInt64Min, 99);
  // Two conditions on one column are one range, so the card reads the column once.
  expect_range("b >= 3 AND b < 9", "b", 3, 8);
}

TEST_CASE("translate_scan_filter: strict bounds at the ends of the 64-bit domain do not wrap",
          "[scan][espresso_v1222]")
{
  expect_range("b >= 9223372036854775807", "b", kInt64Max, kInt64Max);
  expect_nothing_selected("b > 9223372036854775807");
  expect_nothing_selected("b < (-9223372036854775808)::BIGINT");
  expect_nothing_selected("b > 9 AND b < 3");
}

TEST_CASE("translate_scan_filter: dates are day counts", "[scan][espresso_v1222]")
{
  auto const first = days(1994, 1, 1);
  auto const last  = days(1995, 1, 1);
  expect_range("d >= DATE '1994-01-01' AND d < DATE '1995-01-01'", "d", first, last - 1);
  expect_range("d = DATE '1969-12-31'", "d", -1, -1);
  // DuckDB turns DATE - INTERVAL into a comparison of CAST(d AS TIMESTAMP).
  expect_range("d <= DATE '1998-12-01' - INTERVAL '90' DAY", "d", kInt64Min, days(1998, 9, 2));
  // Noon lies between two days: day 1994-01-01 starts before it.
  expect_range("d < TIMESTAMP '1994-01-01 12:00:00'", "d", kInt64Min, first);
}

TEST_CASE("translate_scan_filter: timestamps are microseconds", "[scan][espresso_v1222]")
{
  expect_range("ts >= TIMESTAMP '1970-01-01 00:00:01'", "ts", 1'000'000, kInt64Max);
  expect_range("ts > TIMESTAMP '1970-01-01 00:00:01'", "ts", 1'000'001, kInt64Max);
  expect_range("ts < TIMESTAMP '1969-12-31 23:59:59.999999'", "ts", kInt64Min, -2);
}

TEST_CASE("translate_scan_filter: decimals are unscaled integers at the column's scale",
          "[scan][espresso_v1222]")
{
  expect_range("money BETWEEN 0.05 AND 0.07", "money", 5, 7);
  expect_range("money < 24", "money", kInt64Min, 2399);
  expect_range("money >= 1", "money", 100, kInt64Max);
  expect_range("money > -0.01", "money", 0, kInt64Max);
}

TEST_CASE("translate_scan_filter: a decimal constant finer than the column rounds to the kept side",
          "[scan][espresso_v1222]")
{
  // The binder widens the column for such constants, so the condition is built directly.
  auto const translate_direct = [](duckdb::ExpressionType comparison) {
    duckdb::TableFilterSet filters;
    filters.PushFilter(duckdb::ProjectionIndex(0),
                       sirius::test::constant_filter(comparison,
                                                     duckdb::Value::DECIMAL(int64_t{1005}, 15, 3),
                                                     duckdb::LogicalType::DECIMAL(15, 2)));
    duckdb::vector<duckdb::ColumnIndex> column_ids;
    column_ids.emplace_back(0ULL);
    return sirius::flowcsd::translate_scan_filter(
      filters, column_ids, {"money"}, {sirius::logical_type::make_decimal(15, 2)}, accept_all);
  };
  using duckdb::ExpressionType;
  auto const above = translate_direct(ExpressionType::COMPARE_GREATERTHAN);  // > 1.005
  REQUIRE(above.for_device.number_ranges.size() == 1);
  CHECK(above.for_device.number_ranges[0].low == 101);
  auto const below = translate_direct(ExpressionType::COMPARE_LESSTHANOREQUALTO);  // <= 1.005
  REQUIRE(below.for_device.number_ranges.size() == 1);
  CHECK(below.for_device.number_ranges[0].high == 100);
  auto const equal = translate_direct(ExpressionType::COMPARE_EQUAL);  // = 1.005: no such value
  REQUIRE(equal.for_device.number_ranges.size() == 1);
  CHECK(equal.for_device.number_ranges[0].low > equal.for_device.number_ranges[0].high);
}

TEST_CASE("translate_scan_filter: BETWEEN as one expression keeps its open ends",
          "[scan][espresso_v1222]")
{
  // The binder splits BETWEEN into two comparisons; the optimizer can join them again.
  auto between = duckdb::BoundBetweenExpression::Create(
    duckdb::make_uniq<duckdb::BoundReferenceExpression>(duckdb::LogicalType::BIGINT, 0ULL),
    duckdb::make_uniq<duckdb::BoundConstantExpression>(duckdb::Value::BIGINT(3)),
    duckdb::make_uniq<duckdb::BoundConstantExpression>(duckdb::Value::BIGINT(9)),
    /*lower_inclusive=*/false,
    /*upper_inclusive=*/true);
  duckdb::TableFilterSet filters;
  filters.PushFilter(duckdb::ProjectionIndex(0),
                     duckdb::make_uniq<duckdb::ExpressionFilter>(std::move(between)));
  duckdb::vector<duckdb::ColumnIndex> column_ids;
  column_ids.emplace_back(0ULL);
  auto const result = sirius::flowcsd::translate_scan_filter(
    filters, column_ids, {"b"}, {sirius::logical_type::make(sirius::type_id::BIGINT)}, accept_all);
  CHECK(kept_count(result) == 0);
  REQUIRE(result.for_device.number_ranges.size() == 1);
  CHECK(result.for_device.number_ranges[0].low == 4);
  CHECK(result.for_device.number_ranges[0].high == 9);
}

TEST_CASE("translate_scan_filter: string conditions become patterns", "[scan][espresso_v1222]")
{
  expect_match("s = 'WatchEvent'", {"WatchEvent"});
  expect_match("s <> 'torvalds/linux'", {"torvalds/linux"}, /*negate=*/true);
  expect_match("s <> ''", {""}, /*negate=*/true);
  expect_match("s IN ('MAIL', 'SHIP')", {"MAIL", "SHIP"});
  expect_match("s NOT IN ('MAIL', 'SHIP')", {"MAIL", "SHIP"}, /*negate=*/true);
  expect_match("s LIKE 'PROMO%'", {"PROMO%"});
  expect_match("s LIKE '%BRASS'", {"%BRASS"});
  expect_match("s LIKE '%green%'", {"%green%"});
  expect_match("s LIKE '%special%requests%'", {"%special%requests%"});
  expect_match("s NOT LIKE '%special%requests%'", {"%special%requests%"}, /*negate=*/true);
  expect_match("s NOT LIKE 'MEDIUM POLISHED%'", {"MEDIUM POLISHED%"}, /*negate=*/true);
  expect_match("starts_with(s, 'a')", {"a%"});
  expect_match("contains(s, 'a')", {"%a%"});
  // DuckDB turns a comparison of the first characters into a prefix test.
  expect_match("substring(s, 1, 2) = '13'", {"13%"});
}

TEST_CASE("translate_scan_filter: OR of accepted strings of one column is one list",
          "[scan][espresso_v1222]")
{
  expect_match("s = 'a' OR s IN ('b', 'c') OR s LIKE 'd%'", {"a", "b", "c", "d%"});
  expect_kept("s = 'a' OR s <> 'b'");
  expect_kept("s = 'a' OR s ILIKE 'b'");
  expect_kept("s = 'a' OR s IS NULL");
}

TEST_CASE("translate_scan_filter: a repeated string condition is sent once",
          "[scan][espresso_v1222]")
{
  // TPC-H Q19 gives its scan of `part` the same list twice.
  auto const result = translate("(s = 'a' OR s = 'b') AND s2 = 'a' AND s IN ('a', 'b')");
  CHECK(kept_count(result) == 0);
  CHECK(result.for_device.string_matches.size() == 2);
}

TEST_CASE("translate_scan_filter: string bounds one letter apart are a prefix",
          "[scan][espresso_v1222]")
{
  expect_match("s >= 'forest' AND s < 'foresu'", {"forest%"});  // DuckDB's form of LIKE 'forest%'
  expect_match("s >= '50$' AND s < '50%'", {"50$%"});
  expect_match("s >= '50%' AND s < '50&'", {"50\\%%"});
  expect_kept("s >= 'forest' AND s < 'foresv'", 2);
  expect_kept("s > 'forest' AND s < 'foresu'", 2);
  expect_kept("s >= 'forest' AND s <= 'foresu'", 2);
}

TEST_CASE("translate_scan_filter: wildcard letters in a constant stay letters",
          "[scan][espresso_v1222]")
{
  expect_match("s = 'a_b'", {"a\\_b"});
  expect_match("s = '100%'", {"100\\%"});
  expect_match("s = 'a\\b'", {"a\\\\b"});
  expect_match("s IN ('a_b', '100%', 'a\\b')", {"a\\_b", "100\\%", "a\\\\b"});
  expect_match("starts_with(s, 'a_b')", {"a\\_b%"});
  expect_match("contains(s, '100%')", {"%100\\%%"});
  // SQL LIKE has no escape character by default, so its backslash is a letter too.
  expect_match("s LIKE 'a\\b%c'", {"a\\\\b%c"});
  expect_match("s LIKE '100%'", {"100%"});
}

TEST_CASE("translate_scan_filter: ESCAPE names the character that makes a wildcard a letter",
          "[scan][espresso_v1222]")
{
  expect_match("s LIKE '100$%%' ESCAPE '$'", {"100\\%%"});
  expect_match("s LIKE 'a\\_b%c' ESCAPE '\\'", {"a\\_b%c"});
  expect_match("s NOT LIKE 'a$$b%c' ESCAPE '$'", {"a$b%c"}, /*negate=*/true);
  expect_match("s LIKE 'a\\b%c' ESCAPE '$'", {"a\\\\b%c"});
  expect_match("s LIKE 'a$b%c' ESCAPE ''", {"a$b%c"});
  expect_kept("s LIKE 'a_b%$_' ESCAPE '$'");  // the first `_` is still a wildcard
}

TEST_CASE("translate_scan_filter: `_` is sent only where one byte equals one character",
          "[scan][espresso_v1222]")
{
  expect_match("s LIKE '%_/_%'", {"%_/_%"});  // GitHub Events Q52
  expect_kept("s LIKE 'a_b'");                // one byte would miss a two-byte letter
  expect_kept("s LIKE '%__b'");               // one two-byte letter would count as two
  expect_kept("s LIKE '_%_b'");
}

TEST_CASE("translate_scan_filter: ILIKE covers the letters outside ASCII that fold to i and k",
          "[scan][espresso_v1222]")
{
  // The device folds A-Z only, so every other character that DuckDB folds to an ASCII letter needs
  // a spelling of its own. Ask DuckDB for all of them (without the surrogates, which are none).
  duckdb::DuckDB db(nullptr);
  duckdb::Connection connection(db);
  auto const folded = connection.Query(
    "SELECT string_agg(chr(i::INTEGER), '' ORDER BY i) FROM range(128, 1114112) t(i) "
    "WHERE i NOT BETWEEN 55296 AND 57343 AND ascii(lower(chr(i::INTEGER))) < 128");
  REQUIRE_FALSE(folded->HasError());
  CHECK(folded->Collection().GetValue(0, 0).ToString() == "\u0130\u212A");

  expect_match("s ILIKE '%Abc%'", {"%Abc%"}, /*negate=*/false, /*fold_case=*/true);
  expect_match("s NOT ILIKE '%ok%'", {"%ok%", "%o\u212A%"}, /*negate=*/true, /*fold_case=*/true);
  expect_match("s ILIKE '%ClickHouse%'",
               {"%ClickHouse%", "%Cl\u0130ckHouse%", "%Clic\u212AHouse%", "%Cl\u0130c\u212AHouse%"},
               /*negate=*/false,
               /*fold_case=*/true);
  expect_kept("s ILIKE '%caf\u00E9%'");
  expect_kept("s ILIKE 'kkkkk'");  // 32 spellings, more than one condition should carry
}

TEST_CASE("translate_scan_filter: IS NOT NULL names the column", "[scan][espresso_v1222]")
{
  auto const result = translate("b IS NOT NULL AND s IS NOT NULL");
  CHECK(kept_count(result) == 0);
  CHECK(result.for_device.not_null_columns == std::vector<std::string>{"b", "s"});
}

TEST_CASE("translate_scan_filter: conditions the device cannot answer exactly are kept",
          "[scan][espresso_v1222]")
{
  expect_kept("b IS NULL");
  expect_kept("b <> 7");
  expect_kept("b IN (1, 5, 9)");
  expect_kept("b = 1 OR b = 5");
  expect_kept("b % 2 = 0");
  expect_kept("u > 10");  // values from 2^31 look negative to a signed comparison
  expect_kept("wide > 10");
  expect_kept("f > 0.5");
  expect_kept("length(s) >= 0");
  expect_kept("substring(s, 2, 2) = '13'");
  expect_kept("s > 'a'");
  expect_kept("s < s2");
  expect_kept("s = 'a' OR s2 = 'b'");
}

TEST_CASE("translate_scan_filter: a string condition that the device refuses is kept",
          "[scan][espresso_v1222]")
{
  duckdb::TableFilterSet filters;
  filters.PushFilter(
    duckdb::ProjectionIndex(0),
    sirius::test::constant_filter(duckdb::ExpressionType::COMPARE_EQUAL, duckdb::Value("x")));
  duckdb::vector<duckdb::ColumnIndex> column_ids;
  column_ids.emplace_back(0ULL);
  auto const result =
    sirius::flowcsd::translate_scan_filter(filters,
                                           column_ids,
                                           {"s"},
                                           {sirius::logical_type::make(sirius::type_id::VARCHAR)},
                                           [](string_match_condition const&) { return false; });
  CHECK(kept_count(result) == 1);
  CHECK(result.for_device.string_matches.empty());
}

TEST_CASE("translate_scan_filter: a kept condition does not hold back the others",
          "[scan][espresso_v1222]")
{
  auto const result = translate("b > 10 AND length(s) < 100 AND s = 'x' AND i IS NULL");
  CHECK(kept_count(result) == 2);
  REQUIRE(result.for_device.number_ranges.size() == 1);
  CHECK(result.for_device.number_ranges[0].column == "b");
  // Both `s = 'x'` and the UTF-8 byte-length prefilter `[0, 396]` go to the device.
  CHECK(result.for_device.string_matches.size() == 2);
}

TEST_CASE("translate_scan_filter: string length comparisons push sound byte-length bounds",
          "[scan][espresso_v1222]")
{
  // UTF-8 code points occupy 1..4 bytes, so `length(s) < 100` (<= 99 characters) sends the sound
  // byte-length superset `[0, 396]` as a positive `LIKE '%'` pass while keeping `length(s) < 100`
  // in `kept` for exact GPU evaluation on multilingual strings.
  {
    auto const q80_like = translate("s <> '' AND length(s) < 100");
    CHECK(kept_count(q80_like) == 1);
    REQUIRE(q80_like.for_device.string_matches.size() == 2);
    auto const& not_empty = q80_like.for_device.string_matches[0];
    CHECK(not_empty.column == "s");
    CHECK(not_empty.like_patterns == std::vector<std::string>{""});
    CHECK(not_empty.negate);
    CHECK(not_empty.least_bytes == 0);
    CHECK_FALSE(not_empty.most_bytes.has_value());

    auto const& byte_bound = q80_like.for_device.string_matches[1];
    CHECK(byte_bound.column == "s");
    CHECK(byte_bound.like_patterns == std::vector<std::string>{"%"});
    CHECK_FALSE(byte_bound.negate);
    CHECK(byte_bound.least_bytes == 0);
    REQUIRE(byte_bound.most_bytes.has_value());
    CHECK(*byte_bound.most_bytes == 396);
  }

  // Reversed comparison (`100 > length(s)`) and `char_length` produce the same `[0, 396]` bound.
  for (char const* sql : {"100 > length(s)", "char_length(s) <= 99"}) {
    INFO(sql);
    auto const result = translate(sql);
    CHECK(kept_count(result) == 1);
    REQUIRE(result.for_device.string_matches.size() == 1);
    CHECK(result.for_device.string_matches[0].least_bytes == 0);
    CHECK(result.for_device.string_matches[0].most_bytes == std::optional<std::uint32_t>{396});
  }

  // Lower and upper length bounds on the same column merge into one positive `LIKE '%'` pass.
  {
    auto const merged = translate("length(s) > 10 AND length(s) <= 50");
    CHECK(kept_count(merged) == 2);
    REQUIRE(merged.for_device.string_matches.size() == 1);
    CHECK(merged.for_device.string_matches[0].least_bytes == 11);
    CHECK(merged.for_device.string_matches[0].most_bytes == std::optional<std::uint32_t>{200});
  }

  // Lower bound exceeding the 20-bit hardware `text_least_len` field (1,048,575) clamps soundly.
  {
    auto const clamped = translate("length(s) >= 2000000");
    CHECK(kept_count(clamped) == 1);
    REQUIRE(clamped.for_device.string_matches.size() == 1);
    CHECK(clamped.for_device.string_matches[0].least_bytes == (1u << 20) - 1u);
    CHECK_FALSE(clamped.for_device.string_matches[0].most_bytes.has_value());
  }

  // Contradictory negative length (`length(s) < 0`) becomes an empty byte range (`[1, 0]`).
  {
    auto const empty = translate("length(s) < 0");
    CHECK(kept_count(empty) == 0);
    REQUIRE(empty.for_device.string_matches.size() == 1);
    REQUIRE(empty.for_device.string_matches[0].most_bytes.has_value());
    CHECK(empty.for_device.string_matches[0].least_bytes >
          *empty.for_device.string_matches[0].most_bytes);
  }

  // `strlen(s)` counts UTF-8 bytes directly, so within hardware limits it needs no GPU residual.
  {
    auto const exact_bytes = translate("strlen(s) >= 5 AND strlen(s) < 80");
    CHECK(kept_count(exact_bytes) == 0);
    REQUIRE(exact_bytes.for_device.string_matches.size() == 1);
    CHECK(exact_bytes.for_device.string_matches[0].least_bytes == 5);
    CHECK(exact_bytes.for_device.string_matches[0].most_bytes == std::optional<std::uint32_t>{79});
  }
}

TEST_CASE("translate_scan_filter: a hint is translated, or dropped when it cannot be",
          "[scan][espresso_v1222]")
{
  auto const translate_hint = [](duckdb::ExpressionType comparison) {
    duckdb::TableFilterSet filters;
    filters.PushFilter(duckdb::ProjectionIndex(0),
                       sirius::test::optional_filter(
                         sirius::test::constant_filter(comparison, duckdb::Value::BIGINT(1)),
                         duckdb::LogicalType::BIGINT));
    duckdb::vector<duckdb::ColumnIndex> column_ids;
    column_ids.emplace_back(0ULL);
    return sirius::flowcsd::translate_scan_filter(
      filters,
      column_ids,
      {"b"},
      {sirius::logical_type::make(sirius::type_id::BIGINT)},
      accept_all);
  };

  auto const equal = translate_hint(duckdb::ExpressionType::COMPARE_EQUAL);
  CHECK(kept_count(equal) == 0);
  REQUIRE(equal.for_device.number_ranges.size() == 1);

  auto const not_equal = translate_hint(duckdb::ExpressionType::COMPARE_NOTEQUAL);
  CHECK(kept_count(not_equal) == 0);
  CHECK(not_equal.for_device.number_ranges.empty());
}
