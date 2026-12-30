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

#include "codegen/jit/nvrtc_compiler.hpp"

#include <catch.hpp>
#include <util/env_guard.hpp>
#include <utils/espresso_card_double.hpp>
#include <utils/gpu_execution_fixture.hpp>
#include <utils/parquet_fixture_utils.hpp>
#include <utils/tpch_queries.hpp>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <string>

namespace {

class espresso_query_fixture : public sirius::test::GpuExecutionFixture {
 public:
  espresso_query_fixture()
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

  /// Runs the 22 queries and compares every answer with DuckDB's.
  void check_tpch_answers()
  {
    for (auto const& query : sirius::test::kTpchQueries) {
      INFO("TPC-H Q" << query.number);
      auto const scans_before = cards.scans.size();
      // Q1 averages doubles; every other answer must agree exactly.
      auto const sql = query.sql();
      if (query.float_tolerance) {
        compare_gpu_vs_cpu_approx(sql, {2, 3, 4, 5, 6, 7, 8}, *query.float_tolerance);
      } else {
        compare_gpu_vs_cpu(sql);
      }
      CHECK(cards.scans.size() > scans_before);
    }
  }

  [[nodiscard]] std::size_t scans_with_keys_first() const
  {
    return static_cast<std::size_t>(std::ranges::count_if(
      cards.scans, [](auto const& scan) { return scan.request.key_first.has_value(); }));
  }

  sirius::test::espresso_card_double cards;

 private:
  sirius::test::espresso_path_on _path_on;
};

}  // namespace

TEST_CASE_METHOD(espresso_query_fixture,
                 "Espresso path answers TPC-H like DuckDB",
                 "[integration][espresso_v1222]")
{
  check_tpch_answers();
  // Some join must have sent its Bloom filter, or this test says nothing about that.
  CHECK(cards.rows_dropped_by_join_filters > 0);
}

TEST_CASE_METHOD(espresso_query_fixture,
                 "Espresso path compiles and loads no kernel while it answers TPC-H",
                 "[integration][espresso_v1222]")
{
  // The card kernels run while a query is answered. A kernel that is compiled or loaded then
  // (nvrtcCompileProgram, cuLibraryLoadData) would wait for them, and each query is a new process.
  auto const before = codegen::jit::compile_stats();
  check_tpch_answers();
  auto const after = codegen::jit::compile_stats();
  CHECK(after.compiles == before.compiles);
  CHECK(after.loads == before.loads);

  auto const narrowed_scans = std::ranges::count_if(
    cards.scans, [](auto const& scan) { return !scan.request.override_output_types.empty(); });
  WARN("scans that asked the cards for 4-byte columns: " << narrowed_scans << " of "
                                                         << cards.scans.size());
}

TEST_CASE_METHOD(espresso_query_fixture,
                 "Espresso narrows comparison and decimal inputs only without expression JIT",
                 "[integration][espresso_v1222][parquet_footer_narrowing]")
{
  sirius::test::scratch_dir const directory("espresso_carriers");
  auto const file = directory.file_literal("values.parquet");
  run_ok("COPY (SELECT i AS k, ((i - 8) * 1000000)::DECIMAL(15,2) AS amount "
         "FROM range(16) t(i)) TO " + file + " (FORMAT PARQUET)");
  std::string const strategy = GENERATE("ast_interpret", "materialize", "ast_jit", "nvrtc_jit");
  CAPTURE(strategy);
  run_ok("SET expression_evaluator_strategy = '" + strategy + "'");
  run_ok("SET enable_compressed_materialization = true");
  cards.scans.clear();

  // The comparison is projected, not a pushed-down scan predicate. Each decimal fits INT32
  // unscaled but the sums on both sides exceed that width.
  compare_gpu_vs_cpu("SELECT k < 8 AS small_key, sum(amount), min(amount), max(amount) "
                     "FROM read_parquet(" + file + ") GROUP BY k < 8");
  REQUIRE(cards.scans.size() == 1);
  auto const& carriers = cards.scans.front().request.override_output_types;
  if (strategy == "ast_jit" || strategy == "nvrtc_jit") {
    CHECK(carriers.empty());
  } else {
    CHECK(std::ranges::count(carriers, cudf::data_type{cudf::type_id::INT32}) == 1);
    CHECK(std::ranges::count(carriers, cudf::data_type{cudf::type_id::DECIMAL32, -2}) == 1);
  }
}

TEST_CASE_METHOD(espresso_query_fixture,
                 "Espresso waits for all footer bounds and preserves a wide decimal beside a narrow one",
                 "[integration][espresso_v1222][parquet_footer_narrowing]")
{
  sirius::test::scratch_dir const directory("espresso_parallel_bounds");
  // Eight files trigger parallel footer reads. Only the last file vetoes narrowing of v.
  std::string files;
  for (int i = 0; i < 8; ++i) {
    auto const path = directory.file_literal(std::to_string(i) + ".parquet");
    auto const offset = i == 7 ? "3000000" : "0";
    run_ok("COPY (SELECT (i % 2)::INTEGER AS g, i::DECIMAL(15,2) AS amount, (i + " +
           std::string(offset) + ")::DECIMAL(16,3) AS v FROM range(4) t(i)) TO " +
           path + " (FORMAT PARQUET)");
    files += (i == 0 ? "" : ", ") + path;
  }
  run_ok("SET expression_evaluator_strategy = 'ast_interpret'");
  run_ok("SET enable_compressed_materialization = true");
  cards.scans.clear();
  compare_gpu_vs_cpu("SELECT g, sum(amount), max(v) FROM read_parquet([" + files + "]) GROUP BY g");
  REQUIRE_FALSE(cards.scans.empty());
  for (auto const& scan : cards.scans) {
    auto const& carriers = scan.request.override_output_types;
    CHECK(std::ranges::count(carriers, cudf::data_type{cudf::type_id::DECIMAL32, -2}) == 1);
    CHECK(std::ranges::count(carriers, cudf::data_type{cudf::type_id::EMPTY}) == 2);
  }
}

TEST_CASE_METHOD(espresso_query_fixture,
                 "Espresso path answers TPC-H like DuckDB without join filters on the cards",
                 "[integration][espresso_v1222]")
{
  sirius::util::env_guard const setting("ESPRESSO_V1222_JOIN_FILTERS", "none");
  check_tpch_answers();
  CHECK(cards.rows_dropped_by_join_filters == 0);
}

TEST_CASE_METHOD(espresso_query_fixture,
                 "Espresso path reads the keys of a large join first",
                 "[integration][espresso_v1222]")
{
  // 100 row groups, 2.5 million build keys (exceeding the 1 MiB card Bloom filter), and four
  // full-width 64-bit payload columns (~3.75 MiB/RG deferred payload) so two-step reading saves
  // >= 2 MiB/row-group and beats the BAR1 turnaround ceiling by >= 15%.
  sirius::test::scratch_dir const directory("espresso_large_join");
  run_ok("COPY (SELECT i AS k, "
         "(i % 2) * 5000000000 + i AS a, "
         "(i % 2) * 5000000000 + 100000000 + i AS b, "
         "(i % 2) * 5000000000 + 200000000 + i AS c, "
         "(i % 2) * 5000000000 + 300000000 + i AS d "
         "FROM range(12288000) t(i)) TO " +
         directory.file_literal("facts.parquet") + " (FORMAT PARQUET)");
  run_ok("COPY (SELECT i AS k, i % 10 AS kind FROM range(12288000) t(i)) TO " +
         directory.file_literal("dimension.parquet") + " (FORMAT PARQUET)");
  std::string const query =
    "SELECT count(*), sum(f.a), sum(f.b), sum(f.c), sum(f.d) FROM read_parquet(" +
    directory.file_literal("facts.parquet") + ") f JOIN read_parquet(" +
    directory.file_literal("dimension.parquet") + ") d ON f.k = d.k WHERE d.kind < 2";
  auto const* const joins = GENERATE("small", "small_and_large");
  INFO("ESPRESSO_V1222_JOIN_FILTERS=" << joins);
  run_ok("SET scan_task_batch_size = 33554432");  // so that the scan has more than its first split
  sirius::util::env_guard const setting("ESPRESSO_V1222_JOIN_FILTERS", joins);
  compare_gpu_vs_cpu(query);
  CHECK((scans_with_keys_first() > 0) == (std::string(joins) == "small_and_large"));
}

TEST_CASE_METHOD(espresso_query_fixture,
                 "Espresso path keeps all cards at work while a scan goes on",
                 "[integration][espresso_v1222]")
{
  constexpr int FILES         = 160;
  constexpr int ROWS_PER_FILE = 4 * 122'880;  // four row groups
  sirius::test::scratch_dir const directory("espresso_all_cards");
  std::string files;
  for (int file = 0; file < FILES; ++file) {
    auto const card = "d" + std::to_string(file % 8);
    std::filesystem::create_directories(directory.path() / card);
    auto const name = card + "/lineitem-" + std::to_string(file) + ".parquet";
    run_ok("COPY (SELECT i AS k, i % 1000 AS price, i % 7 AS kind FROM range(" +
           std::to_string(file * ROWS_PER_FILE) + ", " +
           std::to_string((file + 1) * ROWS_PER_FILE) + ") t(i)) TO " +
           directory.file_literal(name) + " (FORMAT PARQUET)");
    files += (file == 0 ? "" : ", ") + directory.file_literal(name);
  }
  run_ok("SET scan_task_batch_size = 33554432");
  cards.time_per_row_group = std::chrono::milliseconds(5);
  compare_gpu_vs_cpu("SELECT kind, count(*), sum(k), sum(price) FROM read_parquet([" + files +
                     "]) WHERE price < 900 GROUP BY kind ORDER BY kind");

  auto const largest =
    std::ranges::max_element(cards.scans, {}, [](auto const& scan) { return scan.files.size(); });
  REQUIRE(largest != cards.scans.end());
  INFO(cards.scans.size() << " scan(s), the largest has " << largest->files.size() << " files and "
                          << largest->takes.size() << " takes");
  CHECK(cards.mean_cards_with_work(*largest) >= 7.5);
}

TEST_CASE_METHOD(espresso_query_fixture,
                 "Espresso path runs ILIKE, which only the cards can evaluate",
                 "[integration][espresso_v1222]")
{
  compare_gpu_vs_cpu("SELECT count(*), min(p_partkey) FROM part WHERE p_name ILIKE '%GREEN%'");
  compare_gpu_vs_cpu(
    "SELECT count(*) FROM part WHERE p_name NOT ILIKE '%Green%' AND length(p_name) < 30");
}

TEST_CASE_METHOD(espresso_query_fixture,
                 "Espresso path prefilters UTF-8 string lengths on the cards without losing multilingual answers",
                 "[integration][espresso_v1222]")
{
  sirius::test::scratch_dir const directory("espresso_utf8_length");
  // Six rows exercising every UTF-8 byte/character boundary for `body <> '' AND LENGTH(body) < 100`:
  //   0: ''                 (0 chars, 0 bytes)   -> dropped on card
  //   1: 'abc'              (3 chars, 3 bytes)   -> kept on card & GPU
  //   2: 99 x U+AC00 ('가') (99 chars, 297 bytes)-> kept on card & GPU
  //   3: 100 x U+AC00 ('가')(100 chars, 300 bytes)-> kept on card (<= 396 B), dropped by GPU residual
  //   4: 99 x U+1F600       (99 chars, 396 bytes)-> kept on card & GPU
  //   5: 500 x 'x'          (500 chars, 500 bytes)-> dropped on card (> 396 B) before reaching GPU
  run_ok("COPY (SELECT * FROM (VALUES "
         "(''), "
         "('abc'), "
         "(repeat('가', 99)), "
         "(repeat('가', 100)), "
         "(repeat('\xF0\x9F\x98\x80', 99)), "
         "(repeat('x', 500))"
         ") AS t(body)) TO " +
         directory.file_literal("comments.parquet") + " (FORMAT PARQUET)");

  cards.scans.clear();
  compare_gpu_vs_cpu("SELECT body, COUNT(*) AS cnt FROM read_parquet(" +
                     directory.file_literal("comments.parquet") +
                     ") WHERE body <> '' AND LENGTH(body) < 100 "
                     "GROUP BY body ORDER BY cnt DESC, body ASC");
  REQUIRE(cards.scans.size() == 1);
  CHECK(cards.scans.front().rows.in_row_groups == 6);
  // Both '' and the 500-byte string are dropped on the card; only the 4 strings in [1..396] bytes arrive.
  CHECK(cards.scans.front().rows.passed_cards == 4);
}
