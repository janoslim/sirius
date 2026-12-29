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

// Whole queries on the Espresso path, from SQL to the answer, with a double in place of the cards.
// The double drops every row that fails a condition it was given, so a condition or join filter
// that reaches the wrong scan or column changes the answer.

#include <catch.hpp>
#include <util/env_guard.hpp>
#include <utils/espresso_card_double.hpp>
#include <utils/gpu_execution_fixture.hpp>
#include <utils/parquet_fixture_utils.hpp>
#include <utils/tpch_queries.hpp>

#include <filesystem>
#include <set>
#include <string>

namespace {

class espresso_query_fixture : public sirius::test::GpuExecutionFixture {
 public:
  /// The switch goes on after the engine started, so the engine does not look for cards.
  espresso_query_fixture() : _switch("ESPRESSO_V1222_RUNTIME", "1")
  {
    auto const directory =
      std::filesystem::path(SIRIUS_PROJECT_ROOT) / "test/cpp/integration/data/parquet";
    for (auto const* table :
         {"customer", "lineitem", "nation", "orders", "part", "partsupp", "region", "supplier"}) {
      auto const file = (directory / (std::string(table) + ".parquet")).string();
      run_ok("CREATE VIEW " + std::string(table) + " AS SELECT * FROM read_parquet(" +
             sirius::test::sql_literal(file) + ")");
    }
  }

  sirius::test::espresso_card_double cards;

 private:
  sirius::util::env_guard _switch;
};

}  // namespace

TEST_CASE_METHOD(espresso_query_fixture,
                 "Espresso path answers TPC-H like DuckDB",
                 "[integration][espresso_v1222]")
{
  for (auto const& query : sirius::test::kTpchQueries) {
    INFO("TPC-H Q" << query.number);
    cards.requests.clear();
    // Q1 averages doubles; every other answer must agree exactly.
    std::string const sql(query.sql);
    if (query.float_tolerance) {
      compare_gpu_vs_cpu_approx(sql, {2, 3, 4, 5, 6, 7, 8}, *query.float_tolerance);
    } else {
      compare_gpu_vs_cpu(sql);
    }
    CHECK_FALSE(cards.requests.empty());
  }
  // Some join must have sent its Bloom filter, or this test says nothing about them.
  CHECK(cards.rows_dropped_by_join_filters > 0);
}

TEST_CASE_METHOD(espresso_query_fixture,
                 "Espresso path runs ILIKE, which only the cards can evaluate",
                 "[integration][espresso_v1222]")
{
  compare_gpu_vs_cpu("SELECT count(*), min(p_partkey) FROM part WHERE p_name ILIKE '%GREEN%'");
  compare_gpu_vs_cpu(
    "SELECT count(*) FROM part WHERE p_name NOT ILIKE '%Green%' AND length(p_name) < 30");
}
