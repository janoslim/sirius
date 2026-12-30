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
 * TDD verification for general Parquet-footer-statistics-verified 4-byte DECIMAL32 / INT32 scan
 * unpacking:
 *   1. Table-wide footer min_value / max_value bounds across all files and all row groups
 *      (zero column-name hardcoding).
 *   2. Physical schema pass preservation into PROJECTION and HASH_GROUP_BY without inserting
 *      redundant 8-byte carrier_restore casts, while pruning immediate join/order restores.
 *   3. CRITICAL OVERFLOW GATE: 6,000,000+ rows computing SUM(price * (1 - discount) * (1 + tax))
 *      where price = 10,494,950 cents reaches ~1.133e11 > INT32_MAX (2.147e9) per row and ~6.2e17
 *      across the batch, reading 4-byte DECIMAL32 directly in registers with zero 8-byte casts.
 */

#include "catch.hpp"
#include "cudf/cudf_utils.hpp"
#include "data/data_batch_utils.hpp"
#include "expression/aggregate_id.hpp"
#include "expression/ast/node.hpp"
#include "expression/function_id.hpp"
#include "expression/value.hpp"
#include "expression_evaluator/expression_evaluator.hpp"
#include "helper/logical_type.hpp"
#include "op/aggregate/gpu_aggregate_impl.hpp"
#include "op/aggregate/low_cardinality_groupby.hpp"
#include "op/scan/parquet_footer_narrowing.hpp"
#include "op/sirius_physical_grouped_aggregate.hpp"
#include "op/sirius_physical_order.hpp"
#include "op/sirius_physical_projection.hpp"
#include "op/sirius_physical_table_scan.hpp"
#include "planner/sirius_plan_compressed_schema.hpp"

#include <cudf/aggregation.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/fixed_point/fixed_point.hpp>
#include <cudf/io/parquet_schema.hpp>
#include <cudf/reduction.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cucascade/memory/memory_reservation_manager.hpp>
#include <cuda_runtime_api.h>
#include <duckdb/planner/bound_result_modifier.hpp>

#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace pq = cudf::io::parquet;

constexpr std::int64_t MAX_SAFE_INT32 = std::numeric_limits<std::int32_t>::max();
constexpr std::int64_t MIN_SAFE_INT32 =
  static_cast<std::int64_t>(std::numeric_limits<std::int32_t>::min()) + 1;

std::vector<std::uint8_t> plain_i64_bytes(std::int64_t value)
{
  std::vector<std::uint8_t> bytes(sizeof(value));
  std::memcpy(bytes.data(), &value, sizeof(value));
  return bytes;
}

pq::SchemaElement make_root_element(std::int32_t num_children)
{
  pq::SchemaElement root;
  root.name         = "schema";
  root.num_children = num_children;
  return root;
}

pq::SchemaElement make_decimal_leaf(std::string const& name,
                                    std::int32_t precision,
                                    std::int32_t scale,
                                    pq::Type physical = pq::Type::INT64)
{
  pq::SchemaElement leaf;
  leaf.name            = name;
  leaf.type            = physical;
  leaf.num_children    = 0;
  leaf.repetition_type = pq::FieldRepetitionType::OPTIONAL;
  leaf.logical_type    = pq::LogicalType(pq::DecimalType{scale, precision});
  return leaf;
}

pq::SchemaElement make_int64_leaf(std::string const& name, bool is_signed = true)
{
  pq::SchemaElement leaf;
  leaf.name            = name;
  leaf.type            = pq::Type::INT64;
  leaf.num_children    = 0;
  leaf.repetition_type = pq::FieldRepetitionType::OPTIONAL;
  leaf.logical_type    = pq::LogicalType(pq::IntType{64, is_signed});
  return leaf;
}

pq::SchemaElement make_string_leaf(std::string const& name)
{
  pq::SchemaElement leaf;
  leaf.name            = name;
  leaf.type            = pq::Type::BYTE_ARRAY;
  leaf.num_children    = 0;
  leaf.repetition_type = pq::FieldRepetitionType::OPTIONAL;
  leaf.logical_type    = pq::LogicalType(pq::LogicalType::STRING);
  return leaf;
}

pq::ColumnChunk make_i64_chunk(std::string const& name,
                               std::optional<std::int64_t> min_val,
                               std::optional<std::int64_t> max_val,
                               std::int64_t num_values = 1000,
                               std::optional<std::int64_t> null_count = 0)
{
  pq::ColumnChunk chunk;
  chunk.meta_data.type           = pq::Type::INT64;
  chunk.meta_data.path_in_schema = {name};
  chunk.meta_data.num_values     = num_values;
  if (min_val.has_value()) { chunk.meta_data.statistics.min_value = plain_i64_bytes(*min_val); }
  if (max_val.has_value()) { chunk.meta_data.statistics.max_value = plain_i64_bytes(*max_val); }
  chunk.meta_data.statistics.null_count = null_count;
  return chunk;
}

pq::ColumnChunk make_string_chunk(std::string const& name)
{
  pq::ColumnChunk chunk;
  chunk.meta_data.type           = pq::Type::BYTE_ARRAY;
  chunk.meta_data.path_in_schema = {name};
  chunk.meta_data.num_values     = 1000;
  return chunk;
}

std::shared_ptr<pq::FileMetaData> make_four_column_footer(
  std::int64_t alpha_min,
  std::int64_t alpha_max,
  std::optional<std::int64_t> beta_min,
  std::optional<std::int64_t> beta_max,
  std::int64_t count_min,
  std::int64_t count_max,
  bool include_type_order = true,
  bool middle_rg_all_null = false,
  std::int32_t alpha_parquet_scale = 2)
{
  auto footer = std::make_shared<pq::FileMetaData>();
  footer->schema.push_back(make_root_element(4));
  footer->schema.push_back(make_decimal_leaf("col_alpha", 15, alpha_parquet_scale));
  footer->schema.push_back(make_decimal_leaf("col_beta", 15, 2));
  footer->schema.push_back(make_int64_leaf("col_count", true));
  footer->schema.push_back(make_string_leaf("col_label"));

  for (int rg_idx = 0; rg_idx < 3; ++rg_idx) {
    pq::RowGroup rg;
    rg.num_rows = 1000;
    if (middle_rg_all_null && rg_idx == 1) {
      rg.columns.push_back(make_i64_chunk("col_alpha", std::nullopt, std::nullopt, 1000, 1000));
      rg.columns.push_back(make_i64_chunk("col_beta", std::nullopt, std::nullopt, 1000, 1000));
      rg.columns.push_back(make_i64_chunk("col_count", std::nullopt, std::nullopt, 1000, 1000));
    } else {
      rg.columns.push_back(make_i64_chunk("col_alpha", alpha_min, alpha_max));
      rg.columns.push_back(make_i64_chunk("col_beta", beta_min, beta_max));
      rg.columns.push_back(make_i64_chunk("col_count", count_min, count_max));
    }
    rg.columns.push_back(make_string_chunk("col_label"));
    footer->row_groups.push_back(std::move(rg));
  }
  if (include_type_order) {
    footer->column_orders.emplace(4, pq::ColumnOrder{pq::ColumnOrder::TYPE_ORDER});
  }
  return footer;
}

std::unique_ptr<sirius::ast::node> make_ref(std::uint32_t idx, sirius::logical_type type)
{
  return std::make_unique<sirius::ast::node>(sirius::ast::reference{idx, std::move(type)});
}

std::unique_ptr<sirius::ast::node> make_dec64_const(std::int64_t unscaled, std::uint8_t scale)
{
  return std::make_unique<sirius::ast::node>(
    sirius::ast::constant{sirius::value{sirius::decimal64{unscaled, scale}},
                          sirius::logical_type::make_decimal(15, scale)});
}

std::unique_ptr<sirius::ast::node> make_binop(sirius::function_id fn,
                                              std::unique_ptr<sirius::ast::node> lhs,
                                              std::unique_ptr<sirius::ast::node> rhs,
                                              sirius::logical_type ret)
{
  std::vector<std::unique_ptr<sirius::ast::node>> args;
  args.push_back(std::move(lhs));
  args.push_back(std::move(rhs));
  return std::make_unique<sirius::ast::node>(
    sirius::ast::function_call{fn, std::move(args), std::move(ret)});
}

bool has_cuda_gpu()
{
  int count = 0;
  return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

}  // namespace

TEST_CASE(
  "Parquet footer narrowing proves table-wide INT32/DECIMAL32 bounds without column-name hardcoding",
  "[scan][parquet_footer_narrowing]")
{
  using sirius::logical_type;
  using sirius::type_id;
  using sirius::op::scan::prove_parquet_int32_carriers;

  std::vector<std::string> const names{"col_alpha", "col_beta", "col_count", "col_label"};
  std::vector<logical_type> const types{logical_type::make_decimal(15, 2),
                                        logical_type::make_decimal(15, 2),
                                        logical_type::make(type_id::BIGINT),
                                        logical_type::make(type_id::VARCHAR)};

  SECTION("All files and row groups within [INT32_MIN + 1, INT32_MAX] narrow DECIMAL64->DECIMAL32 and BIGINT->INT32")
  {
    std::vector<std::shared_ptr<pq::FileMetaData const>> footers = {
      make_four_column_footer(-99'999, 10'494'950, 0, 10, MIN_SAFE_INT32, MAX_SAFE_INT32),
      make_four_column_footer(100, 9'500'000, 0, 8, -500'000, 2'000'000'000, true, false),
      make_four_column_footer(0, MAX_SAFE_INT32, MIN_SAFE_INT32, 0, 0, 42, true, false),
    };
    auto const carriers = prove_parquet_int32_carriers(footers, names, types);
    REQUIRE(carriers.size() == 4);
    CHECK(carriers[0] == cudf::data_type{cudf::type_id::DECIMAL32, -2});
    CHECK(carriers[1] == cudf::data_type{cudf::type_id::DECIMAL32, -2});
    CHECK(carriers[2] == cudf::data_type{cudf::type_id::INT32});
    CHECK(carriers[3] == cudf::data_type{cudf::type_id::STRING});
  }

  SECTION("A single all-null row group vetoes narrowing even beside bounded groups")
  {
    std::vector<std::shared_ptr<pq::FileMetaData const>> footers{
      make_four_column_footer(0, 1, 0, 1, 0, 1),
      make_four_column_footer(0, 1, 0, 1, 0, 1, true, true)};
    CHECK(prove_parquet_int32_carriers(footers, names, types).empty());
  }

  SECTION("Optional columns require zero nulls and one value slot per row in every chunk")
  {
    auto file = make_four_column_footer(0, 1, 0, 1, 0, 1);
    auto& columns = file->row_groups[1].columns;
    columns[0].meta_data.statistics.null_count = 1;
    columns[2].meta_data.statistics.null_count.reset();
    std::vector<std::shared_ptr<pq::FileMetaData const>> footers{file};
    auto const carriers = prove_parquet_int32_carriers(footers, names, types);
    REQUIRE(carriers.size() == names.size());
    CHECK(carriers[0] == cudf::data_type{cudf::type_id::DECIMAL64, -2});
    CHECK(carriers[1] == cudf::data_type{cudf::type_id::DECIMAL32, -2});
    CHECK(carriers[2] == cudf::data_type{cudf::type_id::INT64});

    columns[1].meta_data.num_values = 0;
    CHECK(prove_parquet_int32_carriers(footers, names, types).empty());
  }

  SECTION("A flat REQUIRED leaf proves validity unless the statistics contradict it")
  {
    auto file = make_four_column_footer(0, 1, 0, 1, 0, 1);
    file->schema[3].repetition_type = pq::FieldRepetitionType::REQUIRED;
    auto& null_count = file->row_groups.back().columns[2].meta_data.statistics.null_count;
    null_count.reset();
    std::vector<std::shared_ptr<pq::FileMetaData const>> footers{file};
    auto const carriers = prove_parquet_int32_carriers(footers, names, types);
    REQUIRE(carriers.size() == names.size());
    CHECK(carriers[2] == cudf::data_type{cudf::type_id::INT32});

    null_count = 1;
    auto const conflicting = prove_parquet_int32_carriers(footers, names, types);
    REQUIRE(conflicting.size() == names.size());
    CHECK(conflicting[2] == cudf::data_type{cudf::type_id::INT64});
  }

  SECTION("Out-of-range max_value (INT32_MAX + 1) or min_value (INT32_MIN) in one later file refuses only that column")
  {
    std::vector<std::shared_ptr<pq::FileMetaData const>> footers = {
      make_four_column_footer(0, 10'494'950, 0, 10, 0, 1000),
      make_four_column_footer(0, MAX_SAFE_INT32 + 1, 0, 10, MIN_SAFE_INT32 - 1, 1000),
    };
    auto const carriers = prove_parquet_int32_carriers(footers, names, types);
    REQUIRE(carriers.size() == 4);
    CHECK(carriers[0] == cudf::data_type{cudf::type_id::DECIMAL64, -2});
    CHECK(carriers[1] == cudf::data_type{cudf::type_id::DECIMAL32, -2});
    CHECK(carriers[2] == cudf::data_type{cudf::type_id::INT64});
    CHECK(carriers[3] == cudf::data_type{cudf::type_id::STRING});
  }

  SECTION("Missing statistics, missing TYPE_ORDER, scale mismatch, or GPU-residual-filtered column refuses narrowing")
  {
    // Missing min/max on col_beta in file 1 -> col_beta stays DECIMAL64 while col_alpha narrows.
    std::vector<std::shared_ptr<pq::FileMetaData const>> missing_stats = {
      make_four_column_footer(0, 10'494'950, 0, 10, 0, 100),
      make_four_column_footer(0, 10'494'950, std::nullopt, 10, 0, 100),
    };
    auto const carriers_missing = prove_parquet_int32_carriers(missing_stats, names, types);
    REQUIRE(carriers_missing.size() == 4);
    CHECK(carriers_missing[0] == cudf::data_type{cudf::type_id::DECIMAL32, -2});
    CHECK(carriers_missing[1] == cudf::data_type{cudf::type_id::DECIMAL64, -2});

    // Missing TYPE_ORDER -> all native (returns empty vector).
    std::vector<std::shared_ptr<pq::FileMetaData const>> untyped_order = {
      make_four_column_footer(0, 10'494'950, 0, 10, 0, 100, /*include_type_order=*/false),
    };
    CHECK(prove_parquet_int32_carriers(untyped_order, names, types).empty());

    // Parquet scale 4 vs logical scale 2 on col_alpha -> col_alpha refused.
    std::vector<std::shared_ptr<pq::FileMetaData const>> bad_scale = {
      make_four_column_footer(0, 10'494'950, 0, 10, 0, 100, true, false, /*alpha_parquet_scale=*/4),
    };
    auto const carriers_scale = prove_parquet_int32_carriers(bad_scale, names, types);
    REQUIRE(carriers_scale.size() == 4);
    CHECK(carriers_scale[0] == cudf::data_type{cudf::type_id::DECIMAL64, -2});
    CHECK(carriers_scale[1] == cudf::data_type{cudf::type_id::DECIMAL32, -2});

    // GPU-filtered column mask keeps col_alpha native while narrowing col_beta and col_count.
    std::vector<std::shared_ptr<pq::FileMetaData const>> valid = {
      make_four_column_footer(0, 10'494'950, 0, 10, 0, 100),
    };
    std::vector<bool> const gpu_filtered{true, false, false, false};
    auto const carriers_filtered = prove_parquet_int32_carriers(valid, names, types, gpu_filtered);
    REQUIRE(carriers_filtered.size() == 4);
    CHECK(carriers_filtered[0] == cudf::data_type{cudf::type_id::DECIMAL64, -2});
    CHECK(carriers_filtered[1] == cudf::data_type{cudf::type_id::DECIMAL32, -2});
    CHECK(carriers_filtered[2] == cudf::data_type{cudf::type_id::INT32});
  }
}

TEST_CASE(
  "Parquet footer narrowing keeps 4 bytes only for columns that no expression reads",
  "[scan][parquet_footer_narrowing]")
{
  using sirius::logical_type;
  using sirius::type_id;

  auto const varchar_t = logical_type::make(type_id::VARCHAR);
  auto const dec15_2   = logical_type::make_decimal(15, 2);
  auto const dec16_2   = logical_type::make_decimal(16, 2);
  auto const dec32_4   = logical_type::make_decimal(32, 4);
  auto const dec38_2   = logical_type::make_decimal(38, 2);
  auto const dec38_6   = logical_type::make_decimal(38, 6);

  // TABLE_SCAN(flag, amount, price, disc, tax): the footers proved that the four numbers fit 4 bytes.
  enum : std::uint32_t { FLAG, AMOUNT, PRICE, DISC, TAX, SCAN_COLUMNS };
  duckdb::vector<logical_type> scan_types{varchar_t, dec15_2, dec15_2, dec15_2, dec15_2};
  duckdb::vector<duckdb::LogicalType> duckdb_scan_types{duckdb::LogicalType::VARCHAR};
  for (std::size_t i = 1; i < SCAN_COLUMNS; ++i) {
    duckdb_scan_types.push_back(duckdb::LogicalType::DECIMAL(15, 2));
  }
  duckdb::vector<duckdb::ColumnIndex> col_ids;
  duckdb::vector<std::size_t> proj_ids;
  duckdb::vector<std::string> names{"col_flag", "col_amount", "col_price", "col_disc", "col_tax"};
  for (std::size_t i = 0; i < SCAN_COLUMNS; ++i) {
    col_ids.emplace_back(i);
    proj_ids.push_back(i);
  }
  duckdb::TableFunction test_fn("test_scan", {}, nullptr, nullptr);
  auto scan = duckdb::make_uniq<sirius::op::sirius_physical_table_scan>(
    scan_types,
    duckdb::BoundTableFunction(std::move(test_fn)),
    nullptr,
    scan_types,
    col_ids,
    proj_ids,
    names,
    nullptr,
    6'000'000,
    duckdb::ExtraOperatorInfo{},
    duckdb::vector<duckdb::Value>{},
    duckdb::virtual_column_map_t{},
    SCAN_COLUMNS,
    duckdb_scan_types);

  auto const dec32_carrier = cudf::data_type{cudf::type_id::DECIMAL32, -2};
  auto const dec64_native  = cudf::data_type{cudf::type_id::DECIMAL64, -2};
  scan->set_physical_types({cudf::data_type{cudf::type_id::STRING},
                            dec32_carrier,
                            dec32_carrier,
                            dec32_carrier,
                            dec32_carrier});
  auto* scan_ptr = scan.get();

  // PROJECTION: [flag, amount, price, charge = price * (1 - disc) * (1 + tax)]
  auto one_minus_disc = make_binop(
    sirius::function_id::sub, make_dec64_const(100, 2), make_ref(DISC, dec15_2), dec16_2);
  auto disc_price = make_binop(
    sirius::function_id::mul, make_ref(PRICE, dec15_2), std::move(one_minus_disc), dec32_4);
  auto one_plus_tax =
    make_binop(sirius::function_id::add, make_dec64_const(100, 2), make_ref(TAX, dec15_2), dec16_2);
  auto charge =
    make_binop(sirius::function_id::mul, std::move(disc_price), std::move(one_plus_tax), dec38_6);

  duckdb::vector<std::unique_ptr<sirius::ast::node>> proj_exprs;
  proj_exprs.push_back(make_ref(FLAG, varchar_t));
  proj_exprs.push_back(make_ref(AMOUNT, dec15_2));
  proj_exprs.push_back(make_ref(PRICE, dec15_2));
  proj_exprs.push_back(std::move(charge));
  duckdb::vector<logical_type> proj_types{varchar_t, dec15_2, dec15_2, dec38_6};
  auto projection = duckdb::make_uniq<sirius::op::sirius_physical_projection>(
    proj_types, std::move(proj_exprs), 6'000'000);
  projection->children.push_back(std::move(scan));

  // HASH_GROUP_BY: GROUP BY flag, SUM(amount), SUM(price), SUM(charge)
  duckdb::vector<std::unique_ptr<sirius::ast::node>> groups;
  groups.push_back(make_ref(0, varchar_t));
  auto make_sum = [](std::uint32_t col, logical_type in_t, logical_type out_t) {
    std::vector<std::unique_ptr<sirius::ast::node>> args;
    args.push_back(make_ref(col, std::move(in_t)));
    return std::make_unique<sirius::ast::node>(sirius::ast::aggregate{
      sirius::aggregate_id::sum, std::move(args), std::move(out_t), false, {}});
  };
  duckdb::vector<std::unique_ptr<sirius::ast::node>> aggs;
  aggs.push_back(make_sum(1, dec15_2, dec38_2));
  aggs.push_back(make_sum(2, dec15_2, dec38_2));
  aggs.push_back(make_sum(3, dec38_6, dec38_6));
  duckdb::vector<logical_type> agg_types{varchar_t, dec38_2, dec38_2, dec38_6};

  duckdb::unique_ptr<sirius::op::sirius_physical_operator> root =
    duckdb::make_uniq<sirius::op::sirius_physical_grouped_aggregate>(
      agg_types, std::move(aggs), std::move(groups), 4);
  root->children.push_back(std::move(projection));

  bool const gpu_pin = GENERATE(false, true);
  scan_ptr->sidecar_from_parquet_footer = !gpu_pin;
  scan_ptr->sidecar_from_gpu_tier_pin   = gpu_pin;
  sirius::planner::apply_compressed_schema_passes(root);
  if (gpu_pin) {
    // Ordinary GPU pins retain the native input boundary for value-sensitive aggregates.
    CHECK_FALSE(scan_ptr->has_physical_overrides());
    return;
  }

  // No projection that restores carriers stands between the projection and the aggregate.
  REQUIRE(root->type == sirius::op::SiriusPhysicalOperatorType::HASH_GROUP_BY);
  REQUIRE(root->children.size() == 1);
  CHECK(root->children[0]->type == sirius::op::SiriusPhysicalOperatorType::PROJECTION);
  CHECK(root->children[0]->children[0].get() == scan_ptr);

  // amount is only passed on and summed: it stays 4 bytes. price, disc and tax are read by the
  // expression, so they are native again: no 8-byte copy and no kernel compiled at run time.
  REQUIRE(scan_ptr->has_physical_overrides());
  auto const& final_scan_phys = scan_ptr->get_physical_types();
  REQUIRE(final_scan_phys.size() == SCAN_COLUMNS);
  CHECK(final_scan_phys[AMOUNT] == dec32_carrier);
  CHECK(final_scan_phys[PRICE] == dec64_native);
  CHECK(final_scan_phys[DISC] == dec64_native);
  CHECK(final_scan_phys[TAX] == dec64_native);
}

TEST_CASE(
  "Parquet footer DECIMAL32 overflow gate: 6,000,000+ rows of 4-byte prices sum far past INT32 without loss",
  "[scan][parquet_footer_narrowing][overflow_gate]")
{
  constexpr std::size_t NUM_ROWS   = 6'000'123;
  constexpr std::int32_t MAX_PRICE = 10'494'950;  // $104,949.50 in cents

  // Step 1: exact 128-bit host ground truth (runs on both CPU-only presto and GPU mango).
  std::vector<std::int32_t> h_price(NUM_ROWS);
  std::vector<std::int32_t> h_disc(NUM_ROWS);
  std::vector<std::int32_t> h_tax(NUM_ROWS);
  __int128_t expected_charge_sum = 0;
  __int128_t expected_price_sum  = 0;
  __int128_t max_row_charge      = 0;

  for (std::size_t i = 0; i < NUM_ROWS; ++i) {
    h_price[i] = MAX_PRICE - static_cast<std::int32_t>(i % 1000);
    h_disc[i]  = static_cast<std::int32_t>(i % 11);  // 0.00 .. 0.10
    h_tax[i]   = static_cast<std::int32_t>(8 - (i % 9));  // 0.08 .. 0.00 -> row 0 hits 1.08!
    __int128_t const row_charge =
      static_cast<__int128_t>(h_price[i]) * (100 - h_disc[i]) * (100 + h_tax[i]);
    if (row_charge > max_row_charge) { max_row_charge = row_charge; }
    expected_charge_sum += row_charge;
    expected_price_sum += h_price[i];
  }

  // Row 0 must reach 10,494,950 * 100 * 108 = 113,345,460,000 (~1.133e11 >> INT32_MAX = 2.147e9).
  REQUIRE(max_row_charge == static_cast<__int128_t>(113'345'460'000LL));
  REQUIRE(max_row_charge > static_cast<__int128_t>(std::numeric_limits<std::int32_t>::max()) * 50);
  REQUIRE(expected_price_sum > static_cast<__int128_t>(std::numeric_limits<std::int32_t>::max()) * 25'000);

  if (!has_cuda_gpu()) {
    SKIP("CUDA GPU required for the 6,000,123-row group-by");
  }

  auto const stream    = cudf::get_default_stream();
  auto const mr        = cudf::get_current_device_resource_ref();
  auto const dec32_t   = cudf::data_type{cudf::type_id::DECIMAL32, -2};
  auto const rows_cudf = static_cast<cudf::size_type>(NUM_ROWS);

  auto upload_dec32 = [&](std::vector<std::int32_t> const& host) {
    auto col = cudf::make_fixed_point_column(dec32_t, rows_cudf, cudf::mask_state::UNALLOCATED, stream, mr);
    REQUIRE(cudaMemcpyAsync(col->mutable_view().data<std::int32_t>(),
                            host.data(),
                            host.size() * sizeof(std::int32_t),
                            cudaMemcpyHostToDevice,
                            stream.get()) == cudaSuccess);
    return col;
  };

  auto d_price = upload_dec32(h_price);
  auto d_disc  = upload_dec32(h_disc);
  auto d_tax   = upload_dec32(h_tax);

  // Step 2: an expression over these columns is not evaluated at 4 bytes. The plan keeps a column
  // that an expression reads at its native width (see the plan test above), so that no 8-byte copy
  // is made and no kernel is compiled while the query runs.

  // Step 4: verify low_cardinality_groupby sums 4-byte DECIMAL32 price across 6,000,123 rows
  // into 128-bit output without overflowing INT32 (~6.30e13 cents >> INT32_MAX).
  std::vector<char> h_key_chars(NUM_ROWS, 'A');
  std::vector<std::int32_t> h_key_offsets(NUM_ROWS + 1);
  for (std::size_t i = 0; i <= NUM_ROWS; ++i) {
    h_key_offsets[i] = static_cast<std::int32_t>(i);
  }
  rmm::device_uvector<std::int32_t> d_offsets(NUM_ROWS + 1, stream, mr);
  rmm::device_buffer d_chars(h_key_chars.data(), h_key_chars.size(), stream, mr);
  REQUIRE(cudaMemcpyAsync(d_offsets.data(),
                          h_key_offsets.data(),
                          h_key_offsets.size() * sizeof(std::int32_t),
                          cudaMemcpyHostToDevice,
                          stream.get()) == cudaSuccess);
  auto offsets_col = std::make_unique<cudf::column>(
    std::move(d_offsets), cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED), 0);
  auto key_col = cudf::make_strings_column(
    rows_cudf, std::move(offsets_col), std::move(d_chars), 0, cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED));

  auto const input = cudf::table_view({key_col->view(), d_price->view()});
  // A native DECIMAL32 SUM must still take the original path (DECIMAL64 partial).
  CHECK(sirius::op::try_low_cardinality_groupby(
          input, {0}, {cudf::aggregation::Kind::SUM}, {1}, stream, mr) == nullptr);
  std::vector<cudf::data_type> const partial_types{cudf::data_type{cudf::type_id::DECIMAL128, -2}};
  auto grouped = sirius::op::try_low_cardinality_groupby(
    input, {0}, {cudf::aggregation::Kind::SUM}, {1}, stream, mr, partial_types);
  REQUIRE(grouped != nullptr);
  REQUIRE(grouped->num_rows() == 1);
  CHECK(grouped->view().column(1).type() == cudf::data_type{cudf::type_id::DECIMAL128, -2});
  __int128_t got_grouped_price_sum = 0;
  REQUIRE(cudaMemcpyAsync(&got_grouped_price_sum,
                          grouped->view().column(1).data<__int128_t>(),
                          sizeof(__int128_t),
                          cudaMemcpyDeviceToHost,
                          stream.get()) == cudaSuccess);
  stream.sync();
  CHECK(got_grouped_price_sum == expected_price_sum);
}
