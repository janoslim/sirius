#include <op/scan/csd_parquet_scan_internal.hpp>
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

#include "op/scan/parquet_gpu_ingestible.hpp"

// sirius
#include "op/scan/gpu_ingestible_types.hpp"
#include "op/scan/owning_table_view.hpp"

#include <expression/ast/from_duckdb.hpp>
#include <expression/ast/utils.hpp>
#include <expression_evaluator/expression_evaluator.hpp>
#include <expression_evaluator/gpu_expression_translator_internal.hpp>
#include <espresso/csd_gpu_runtime.hpp>
#include <espresso/espresso_stats.hpp>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <helper/type_conversions.hpp>
#include <io/io_context.hpp>
#include <io/io_errors.hpp>
#include <io/parquet_helpers.hpp>
#include <io/sirius_datasource.hpp>
#include <log/logging.hpp>
#include <memory/size_arithmetic.hpp>
#include <op/dynamic_filter/sirius_dynamic_filter.hpp>
#include <op/scan/dynamic_filter_merge.hpp>
#include <op/scan/parquet_batch_layout.hpp>
#include <op/scan/parquet_materialize.hpp>
#include <op/scan/parquet_metadata.hpp>
#include <op/scan/scan_utils.hpp>
#include <op/scan/sirius_gpu_scan_operator_data.hpp>
#include <scan_manager/sirius_scan_manager.hpp>
#include <telemetry/nvtx.hpp>
#include <transparent/read_view_registry.hpp>

// cudf
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/io/datasource.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/io/parquet_io_utils.hpp>
#include <cudf/io/parquet_schema.hpp>
#include <cudf/io/text/byte_range_info.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/strings/utilities.hpp>
#include <cudf/table/table.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>
#include <cudf/version_config.hpp>

#include <cuda/std/utility>

// rmm
#include <rmm/device_buffer.hpp>

// cucascade
#include <cucascade/memory/memory_space.hpp>

// duckdb
#include <duckdb/common/exception.hpp>
#include <duckdb/common/hive_partitioning.hpp>
#include <duckdb/planner/expression/bound_conjunction_expression.hpp>
#include <duckdb/planner/expression/bound_operator_expression.hpp>
#include <duckdb/planner/expression/bound_reference_expression.hpp>
#include <duckdb/planner/expression_iterator.hpp>
#include <duckdb/planner/filter/conjunction_filter.hpp>
#include <duckdb/planner/filter/expression_filter.hpp>
#include <duckdb/planner/filter/null_filter.hpp>

// uring_reactor MUST be included last among sirius headers: liburing.h,
// pulled in transitively, defines a BLOCK_SIZE macro that collides with the
// BLOCK_SIZE static member in <blockingconcurrentqueue.h>.
#include <io/uring/uring_reactor.hpp>

// standard library
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <filesystem>
#include <future>
#include <iterator>
#include <memory>
#include <new>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace sirius::op::scan {

namespace {

/// True when @p expr contains an IS NULL / IS NOT NULL predicate anywhere.
///
/// cuDF's row-group statistics filter rewrites every column reference into that
/// row group's (min, max) pair. A null test has no min/max analogue — only
/// null_count answers it — and handing one to filter_row_groups_with_stats
/// faults rather than merely mis-pruning.
///
/// IS NOT NULL counts: it lowers to IS_NULL + NOT in the cuDF AST.
bool expression_has_null_predicate(duckdb::Expression const& expr)
{
  auto const expr_type = expr.GetExpressionType();
  if (expr_type == duckdb::ExpressionType::OPERATOR_IS_NULL ||
      expr_type == duckdb::ExpressionType::OPERATOR_IS_NOT_NULL) {
    return true;
  }
  bool found = false;
  duckdb::ExpressionIterator::EnumerateChildren(expr, [&found](duckdb::Expression const& child) {
    if (!found) { found = expression_has_null_predicate(child); }
  });
  return found;
}

/// True when @p expr cannot be handed to cuDF's row-group statistics filter as
/// a predicate in its own right.
///
/// Two shapes fault there, both because the stats rewrite replaces each column
/// reference with that row group's (min, max) pair:
///
///   - a null test, which has no min/max analogue (only null_count answers it);
///   - a BARE column reference used directly as the predicate, e.g.
///     `WHERE flag` on a BOOLEAN column, where the rewrite leaves a pair of
///     stats columns with no comparison to evaluate over them.
///
/// The bare-reference case is only unsafe when the reference IS the predicate.
/// `WHERE flag AND v > 5000` prunes fine, as do `NOT flag`, IN and BETWEEN, so
/// this deliberately does not recurse — over-rejecting would forfeit pruning
/// that demonstrably works.
bool is_unsafe_for_stats_filter(duckdb::Expression const& expr)
{
  return expr.GetExpressionType() == duckdb::ExpressionType::BOUND_REF ||
         expression_has_null_predicate(expr);
}

/// True when the parquet reader's bloom filter probe hashes literals as the
/// column's parquet physical type: cuDF 26.12 and later (rapidsai/cudf#24320).
constexpr bool cudf_bloom_filter_probe_is_fixed = CUDF_VERSION_MAJOR > 26 ||
                                                  (CUDF_VERSION_MAJOR == 26 &&
                                                   CUDF_VERSION_MINOR >= 12);

/// True when the bloom filter probe of the cuDF we build against is unreliable
/// for a column of @p type. Always false from cuDF 26.12.
///
/// Before 26.12, the probe hashes the literal as the cuDF type instead of the
/// column's parquet physical type (rapidsai/cudf#24319). 8 and 16-bit integers
/// (stored as INT32), TIME(MILLIS) and INT96 timestamps drop row groups that
/// hold the value, a float `0.0` misses `-0.0`, and DECIMAL and BOOLEAN probes
/// throw. Timestamps are listed because an INT96 column has the same DuckDB
/// type as an INT64 one.
bool has_unreliable_bloom_filter_probe(duckdb::LogicalType const& type)
{
  if constexpr (cudf_bloom_filter_probe_is_fixed) { return false; }
  switch (type.id()) {
    case duckdb::LogicalTypeId::BOOLEAN:
    case duckdb::LogicalTypeId::TINYINT:
    case duckdb::LogicalTypeId::SMALLINT:
    case duckdb::LogicalTypeId::UTINYINT:
    case duckdb::LogicalTypeId::USMALLINT:
    case duckdb::LogicalTypeId::DECIMAL:
    case duckdb::LogicalTypeId::FLOAT:
    case duckdb::LogicalTypeId::DOUBLE:
    case duckdb::LogicalTypeId::TIME:
    case duckdb::LogicalTypeId::TIME_NS:
    case duckdb::LogicalTypeId::TIMESTAMP:
    case duckdb::LogicalTypeId::TIMESTAMP_SEC:
    case duckdb::LogicalTypeId::TIMESTAMP_MS:
    case duckdb::LogicalTypeId::TIMESTAMP_NS:
    case duckdb::LogicalTypeId::TIMESTAMP_TZ: return true;
    default: return false;
  }
}

/// True when @p expr references a column for which has_unreliable_bloom_filter_probe holds.
bool references_unreliable_bloom_filter_column(duckdb::Expression const& expr)
{
  if (expr.GetExpressionType() == duckdb::ExpressionType::BOUND_REF) {
    return has_unreliable_bloom_filter_probe(expr.GetReturnType());
  }
  bool found = false;
  duckdb::ExpressionIterator::EnumerateChildren(expr, [&found](duckdb::Expression const& child) {
    if (!found) { found = references_unreliable_bloom_filter_column(child); }
  });
  return found;
}

/// True when @p expr contains an equality that cuDF's parquet reader would probe
/// in a bloom filter of a column for which has_unreliable_bloom_filter_probe holds.
bool has_unreliable_bloom_filter_equality(duckdb::Expression const& expr)
{
  auto const expr_type = expr.GetExpressionType();
  if ((expr_type == duckdb::ExpressionType::COMPARE_EQUAL ||
       expr_type == duckdb::ExpressionType::COMPARE_NOT_DISTINCT_FROM) &&
      references_unreliable_bloom_filter_column(expr)) {
    return true;
  }
  bool found = false;
  duckdb::ExpressionIterator::EnumerateChildren(expr, [&found](duckdb::Expression const& child) {
    if (!found) { found = has_unreliable_bloom_filter_equality(child); }
  });
  return found;
}

/// @p expr minus every top-level AND conjunct for which @p is_dropped holds;
/// nullptr when none survive. A non-AND @p expr is a single conjunct.
///
/// Sound because pruning on part of a conjunction can only keep extra row
/// groups, never drop wanted ones: nothing failing `id > 3000` can satisfy
/// `v IS NULL AND id > 3000`. The caller must still apply the full predicate
/// post-decode.
///
/// Only the top level is split: a compound conjunct (an OR, or a nested AND)
/// for which @p is_dropped holds is dropped whole. Conservative, not wrong.
template <typename Predicate>
duckdb::unique_ptr<duckdb::Expression> conjuncts_without(duckdb::Expression const& expr,
                                                         Predicate is_dropped)
{
  if (expr.GetExpressionType() != duckdb::ExpressionType::CONJUNCTION_AND) {
    return is_dropped(expr) ? nullptr : expr.Copy();
  }

  auto const& conjunction = expr.Cast<duckdb::BoundConjunctionExpression>();
  duckdb::vector<duckdb::unique_ptr<duckdb::Expression>> kept;
  for (auto const& child : conjunction.GetChildren()) {
    if (!is_dropped(*child)) { kept.push_back(child->Copy()); }
  }
  if (kept.empty()) { return nullptr; }
  if (kept.size() == 1) { return std::move(kept[0]); }

  auto out =
    duckdb::make_uniq<duckdb::BoundConjunctionExpression>(duckdb::ExpressionType::CONJUNCTION_AND);
  for (auto& child : kept) {
    out->GetChildrenMutable().push_back(std::move(child));
  }
  return out;
}

/// Every `<col> IS [NOT] NULL` filter usable for null_count row-group pruning.
///
/// Read from the TableFilterSet independently of min/max pruning. Null-count
/// pruning only eliminates whole row groups; mixed groups still require the
/// row-level predicate after decoding.
///
/// Both a top-level filter and one nested in a conjunction qualify. A
/// conjunction is an AND of per-column filters, so each null test in it must
/// hold independently -- unlike an OR, where the other branch could still
/// match, so those are not collected.
std::vector<null_prune_predicate> collect_null_prune_predicates(
  duckdb::TableFilterSet const& filters,
  duckdb::vector<duckdb::ColumnIndex> const& column_ids,
  std::vector<std::optional<std::size_t>> const& batch_position_by_column_id,
  std::unordered_set<std::size_t> const& skip_primary_indices)
{
  std::vector<null_prune_predicate> out;

  for (auto const& entry : filters) {
    auto const column_index = entry.GetIndex().GetIndex();
    if (column_index >= column_ids.size() || column_ids[column_index].IsVirtualColumn()) {
      continue;
    }
    auto const column = sirius::op::resolve_filtered_column(
      column_index, column_ids, batch_position_by_column_id, skip_primary_indices);
    if (column.status != sirius::op::filter_column_status::usable) { continue; }
    auto const& filter =
      duckdb::ExpressionFilter::GetExpressionFilter(entry.Filter(), "parquet null pruning");
    std::function<void(duckdb::Expression const&)> collect = [&](duckdb::Expression const& expr) {
      if (expr.GetExpressionType() == duckdb::ExpressionType::CONJUNCTION_AND &&
          expr.GetExpressionClass() == duckdb::ExpressionClass::BOUND_CONJUNCTION) {
        for (auto const& child : expr.Cast<duckdb::BoundConjunctionExpression>().GetChildren()) {
          collect(*child);
        }
        return;
      }
      if (expr.GetExpressionClass() != duckdb::ExpressionClass::BOUND_OPERATOR ||
          (expr.GetExpressionType() != duckdb::ExpressionType::OPERATOR_IS_NULL &&
           expr.GetExpressionType() != duckdb::ExpressionType::OPERATOR_IS_NOT_NULL)) {
        return;
      }
      auto const& args = expr.Cast<duckdb::BoundOperatorExpression>().GetChildren();
      if (args.size() != 1 || args[0]->GetExpressionClass() != duckdb::ExpressionClass::BOUND_REF ||
          args[0]->Cast<duckdb::BoundReferenceExpression>().Index() != 0) {
        return;
      }
      out.push_back({static_cast<duckdb::idx_t>(column.batch_position),
                     expr.GetExpressionType() == duckdb::ExpressionType::OPERATOR_IS_NULL});
    };
    collect(*filter.expr);
  }

  return out;
}

bool has_uri_scheme(std::string const& p) { return p.find("://") != std::string::npos; }

// Strip a leading, case-insensitive "file://" scheme, if present.
std::string strip_file_uri(std::string const& p)
{
  static constexpr std::string_view kFile = "file://";
  if (p.size() > kFile.size()) {
    bool is_file_uri = true;
    for (std::size_t i = 0; i < kFile.size(); ++i) {
      if (std::tolower(static_cast<unsigned char>(p[i])) != static_cast<unsigned char>(kFile[i])) {
        is_file_uri = false;
        break;
      }
    }
    if (is_file_uri) { return p.substr(kFile.size()); }
  }
  return p;
}

std::vector<std::vector<cudf::io::text::byte_range_info>> slice_column_chunk_ranges(
  std::span<row_group_slice const> slices,
  std::shared_ptr<cudf::io::parquet_reader_options const> const& reader_options,
  column_chunk_range_cache& cache);
std::vector<scan_info::fadvise_entry> parquet_fadvise_entries(
  std::span<row_group_slice const> slices,
  std::span<std::vector<cudf::io::text::byte_range_info> const> per_slice_ranges);

//===----------------------------------------------------------------------===//
// parquet_batch_coalescer
//===----------------------------------------------------------------------===//
/**
 * @brief Coalesces per-file metadata units into data-batch splits.
 *
 * Receives one @c parquet_file_scan_info per file (each already pruned and
 * byte-accounted by the metadata-scan task) and accumulates their row groups
 * into @c parquet_split_info batches sized to @c approximate_batch_size. A
 * single large file spans multiple splits (each with its own row_group_slice),
 * and several small files bundle into one split. Bundling across files is only
 * safe when they share hive-partition values and the same pushdown decision, so
 * a mismatch on either forces a flush.
 */
class parquet_batch_coalescer : public batch_coalescer {
 public:
  parquet_batch_coalescer(std::size_t cap,
                          std::shared_ptr<cudf::io::parquet_reader_options> reader_options,
                          std::shared_ptr<scan_plan const> plan,
                          scan_contract_id contract_id,
                          std::shared_ptr<physical_check_counters> counters)
    : _cap(cap),
      _reader_options(std::move(reader_options)),
      _plan(std::move(plan)),
      _needs_assembly(needs_output_assembly(*_plan)),
      _contract_id(contract_id),
      _counters(std::move(counters))
  {
  }

  std::vector<std::unique_ptr<scan_info>> push(std::unique_ptr<scan_info> info) override
  {
    std::vector<std::unique_ptr<scan_info>> out;
    if (!info) return out;
    size_t cursor = 0;
    for (;;) {
      auto step = advance(*info, cursor, std::numeric_limits<size_t>::max());
      if (step.batch) out.push_back(std::move(step.batch));
      if (step.finished) return out;
    }
  }
  std::unique_ptr<scan_info> partial_emit() override
  {
    if (_slices.empty()) return {};
    return emit_current();
  }
  cursor_step advance(scan_info& input, size_t& cursor, size_t quantum) override
  {
    auto* file = dynamic_cast<parquet_file_scan_info*>(&input);
    if (file == nullptr) { return {nullptr, true}; }

    // Reject invalid ownership or coverage before recording a fallback or flushing pending work.
    if (file->contract_id() != _contract_id) {
      throw std::invalid_argument("parquet file contract does not match coalescer contract");
    }
    if (file->certificates().size() != 1 || file->dependencies().size() != 1) {
      throw std::invalid_argument("parquet file requires one certificate and dependency");
    }

    // Remember the first fully-pruned file. If the WHOLE source coalesces to
    // nothing, flush() emits one empty split built from it — zero splits mean
    // zero tasks, and the pipeline-completion accounting only fires from task
    // completion, hanging sirius_engine::execute().
    if (file->row_groups.empty() && !_empty_split_fallback) {
      _empty_split_fallback = fallback_file{
        file->file_metadata,
        file->file_path,
        file->datasource ? std::shared_ptr<io::sirius_datasource>(file->datasource->duplicate())
                         : std::shared_ptr<io::sirius_datasource>{},
        file->partition_values,
        file->disable_filter_pushdown,
        file->reader_options,
        file->file_index,
        std::vector<split_materializer_certificate>(file->certificates().begin(),
                                                    file->certificates().end()),
        std::vector<split_dependencies>(file->dependencies().begin(), file->dependencies().end())};
    }

    // A pruned file supplies an EOS fallback, but cannot change a live batch or its deadline.
    if (file->row_groups.empty()) return {nullptr, true};

    bool const schema_changed =
      !file->row_groups.empty() && !_slices.empty() &&
      (_run_original_schema != file->original_schema || _run_arrow_schema != file->arrow_schema);
    if (!_slices.empty() && (schema_changed || _partition_values != file->partition_values ||
                             _disable_pushdown != file->disable_filter_pushdown ||
                             _run_reader_options != file->reader_options)) {
      auto batch = emit_current();
      if (schema_changed && _counters)
        _counters->split_flushed_for_schema.fetch_add(1, std::memory_order_relaxed);
      return {std::move(batch), false};
    }
    if (!file->row_groups.empty()) {
      _run_original_schema = file->original_schema;
      _run_arrow_schema    = file->arrow_schema;
    }
    _run_reader_options = file->reader_options;
    _partition_values   = file->partition_values;
    _disable_pushdown   = file->disable_filter_pushdown;

    std::vector<cudf::size_type> cur_rgs;
    std::size_t cur_output      = 0;
    std::size_t cur_working     = 0;
    std::size_t cur_comp        = 0;
    int64_t cur_rows            = 0;
    auto const continuing_input = cursor != 0;
    auto seal_file              = [&]() {
      if (cur_rgs.empty()) { return; }
      auto const run_count = cur_rgs.size();
      // A file's row groups can span multiple splits, each sealed into its own
      // slice. fadvise stores a per-scan prefetch handle on the datasource, so
      // each slice gets its own datasource (sharing the io_object) — otherwise
      // a later split's fadvise would stomp an earlier one's handle.
      // A control quantum is not a batch boundary. Extend this input's prior slice,
      // preserving the legacy reader/certificate shape until a real cap/deadline flush.
      bool const continuation = continuing_input && !_slices.empty() &&
                                _slices.back().file_index == file->file_index &&
                                _slices.back().file_path == file->file_path &&
                                _slices.back().file_metadata == file->file_metadata;
      if (continuation) {
        auto& slice = _slices.back();
        slice.row_group_indices.insert(
          slice.row_group_indices.end(), cur_rgs.begin(), cur_rgs.end());
        slice.estimated_output_bytes =
          memory::saturating_add(slice.estimated_output_bytes, cur_output);
        slice.estimated_decode_working_bytes =
          memory::saturating_add(slice.estimated_decode_working_bytes, cur_working);
        slice.reserved_compressed_bytes =
          memory::saturating_add(slice.reserved_compressed_bytes, cur_comp);
      } else {
        auto slice_ds = file->datasource
                                       ? std::shared_ptr<io::sirius_datasource>(file->datasource->duplicate())
                                       : std::shared_ptr<io::sirius_datasource>{};
        _slices.emplace_back(file->file_metadata,
                             file->file_path,
                             std::move(cur_rgs),
                             cur_output,
                             cur_working,
                             cur_comp,
                             std::move(slice_ds),
                             file->file_index);
        _slices.back().original_schema = file->original_schema;
        auto certificate     = file->certificates().front();
        certificate.split_id = _next_split_id++;
        _certificates.push_back(std::move(certificate));
        _dependencies.push_back(file->dependencies().front());
      }
      _produced_any      = true;
      _acc_output_bytes  = memory::saturating_add(_acc_output_bytes, cur_output);
      _acc_working_bytes = memory::saturating_add(_acc_working_bytes, cur_working);
      _acc_comp_bytes    = memory::saturating_add(_acc_comp_bytes, cur_comp);
      _acc_run_count     = memory::saturating_add(_acc_run_count, run_count);
      _acc_rows += cur_rows;
      cur_rgs.clear();
      cur_output  = 0;
      cur_working = 0;
      cur_comp    = 0;
      cur_rows    = 0;
    };

    // cuDF tables are limited to cudf::size_type (int32_t) rows per call.
    static constexpr int64_t cudf_max_rows = std::numeric_limits<cudf::size_type>::max();

    size_t processed = 0;
    for (; cursor < file->row_groups.size() && processed < quantum; ++cursor, ++processed) {
      auto const& rg                = file->row_groups[cursor];
      auto const prospective_output = memory::saturating_add(
        memory::saturating_add(_acc_output_bytes, cur_output), rg.output_bytes);
      auto const prospective_working = memory::saturating_add(
        memory::saturating_add(_acc_working_bytes, cur_working), rg.decode_working_bytes);
      auto const prospective_comp = memory::saturating_add(
        memory::saturating_add(_acc_comp_bytes, cur_comp), rg.compressed_bytes);
      auto const prospective_runs = memory::saturating_add(
        memory::saturating_add(_acc_run_count, cur_rgs.size()), std::size_t{1});
      auto const prospective_peak = _plan->has_user_virtual_columns() && prospective_runs > 1
                                      ? memory::saturating_mul(prospective_working, std::size_t{2})
                                      : prospective_working;
      // Uniform 8-drive aligned split cap (~256 MiB output, 16..32 RGs) shared identically by SmartSSD KI3
      // (`csd_ki3_enabled()`) and the Control #1 GDS run (`ESPRESSO_SIRIUS_GDS_CONTROL=1`) with no selective inflation.
      static bool const gds_control_aligned = [] {
        char const* env = std::getenv("ESPRESSO_SIRIUS_GDS_CONTROL");
        return env != nullptr && std::string_view(env) == "1";
      }();
      bool const use_aligned_8ssd_splits = csd_ki3_enabled() || gds_control_aligned;
      bool const byte_cap_hit =
        !use_aligned_8ssd_splits && (!_slices.empty() || !cur_rgs.empty()) && _cap > 0 && prospective_peak > _cap;
      bool const row_cap_hit = (!_slices.empty() || !cur_rgs.empty()) &&
                               _acc_rows + cur_rows + rg.num_rows > cudf_max_rows;
      constexpr std::size_t kKi3CardsPerStripe          = 8u;
      constexpr std::size_t kKi3MinAlignedRuns          = 16u;
      constexpr std::size_t kKi3SoftMaxRuns             = 32u;
      constexpr std::size_t kKi3SoftMaxCompBytes        = 320ULL << 20;
      constexpr std::size_t kKi3SoftMaxOutputBytes      = 256ULL << 20;
      constexpr std::size_t kKi3SoftMaxVirtualWorkBytes = 512ULL << 20;
      constexpr std::size_t kKi3HardMaxRuns             = 64u;
      constexpr std::size_t kKi3HardMaxCompBytes        = 640ULL << 20;
      constexpr std::size_t kKi3HardMaxOutputBytes      = 768ULL << 20;
      constexpr std::size_t kKi3HardMaxPeakBytes        = 1792ULL << 20;
      std::size_t const prev_runs = memory::saturating_add(_acc_run_count, cur_rgs.size());
      bool const ki3_soft_hit =
        prospective_runs > kKi3SoftMaxRuns || prospective_comp > kKi3SoftMaxCompBytes ||
        prospective_output > kKi3SoftMaxOutputBytes ||
        (_plan->has_user_virtual_columns() && prospective_working > kKi3SoftMaxVirtualWorkBytes);
      bool const ki3_hard_hit =
        prospective_runs > kKi3HardMaxRuns || prospective_comp > kKi3HardMaxCompBytes ||
        prospective_output > kKi3HardMaxOutputBytes || prospective_peak > kKi3HardMaxPeakBytes;
      bool const ki3_cap_hit =
        use_aligned_8ssd_splits && prev_runs > 0u &&
        (ki3_hard_hit || (ki3_soft_hit && prev_runs >= kKi3MinAlignedRuns && (prev_runs % kKi3CardsPerStripe) == 0u));
      if (byte_cap_hit || row_cap_hit || ki3_cap_hit) {
        seal_file();
        return {emit_current(), false};
      }
      note_retained();
      cur_output  = memory::saturating_add(cur_output, rg.output_bytes);
      cur_working = memory::saturating_add(cur_working, rg.decode_working_bytes);
      cur_comp    = memory::saturating_add(cur_comp, rg.compressed_bytes);
      cur_rgs.push_back(rg.index);
      cur_rows += rg.num_rows;
    }
    seal_file();
    return {nullptr, cursor == file->row_groups.size()};
  }

  std::vector<std::unique_ptr<scan_info>> flush() override
  {
    std::vector<std::unique_ptr<scan_info>> out;
    if (!_slices.empty()) { out.push_back(emit_current()); }
    // Every file was stats-pruned to zero row groups: emit exactly one split
    // with a single zero-row-group slice so the scan still creates one task
    // (materialize_metadata_to_table short-circuits it to a schema-correct
    // empty table). Partial prunes never reach here — any surviving slice sets
    // _produced_any. Zero splits would mean zero tasks, and pipeline-completion
    // accounting only fires from task completion, hanging the query.
    if (!_produced_any && _empty_split_fallback) {
      _slices.emplace_back(_empty_split_fallback->file_metadata,
                           _empty_split_fallback->file_path,
                           std::vector<cudf::size_type>{},
                           /*estimated_output_bytes=*/0,
                           /*estimated_decode_working_bytes=*/0,
                           /*reserved_compressed_bytes=*/0,
                           _empty_split_fallback->datasource,
                           _empty_split_fallback->file_index);
      _partition_values   = _empty_split_fallback->partition_values;
      _disable_pushdown   = _empty_split_fallback->disable_filter_pushdown;
      _run_reader_options = _empty_split_fallback->reader_options;
      _certificates       = _empty_split_fallback->certificates;
      _dependencies       = _empty_split_fallback->dependencies;
      for (auto& certificate : _certificates) {
        certificate.split_id = _next_split_id++;
      }
      _produced_any = true;
      out.push_back(emit_current());
    }
    _ranges_cache.clear();
    return out;
  }

 private:
  std::unique_ptr<scan_info> emit_current()
  {
    auto reader_options = _run_reader_options ? _run_reader_options : _reader_options;
    std::vector<std::vector<cudf::io::text::byte_range_info>> per_slice_ranges;
    std::vector<scan_info::fadvise_entry> hints;
    if (!csd_ki3_enabled()) {
      per_slice_ranges = slice_column_chunk_ranges(_slices, reader_options, _ranges_cache);
      hints            = parquet_fadvise_entries(_slices, per_slice_ranges);
    }
    auto split            = std::make_unique<parquet_split_info>(std::move(hints));
    split->rg_slices      = std::move(_slices);
    split->reader_options = std::move(reader_options);
    split->set_column_chunk_byte_ranges(std::move(per_slice_ranges));
    split->plan                    = _plan;
    split->disable_filter_pushdown = _disable_pushdown;
    split->needs_assembly          = _needs_assembly;
    split->partition_values        = _partition_values;
    split->set_contract_payload(_contract_id, std::move(_certificates), std::move(_dependencies));
    _slices.clear();
    _certificates.clear();
    _dependencies.clear();
    _acc_output_bytes  = 0;
    _acc_working_bytes = 0;
    _acc_comp_bytes    = 0;
    _acc_run_count     = 0;
    _acc_rows          = 0;
    clear_retained();
    return split;
  }

  const std::size_t _cap;
  std::shared_ptr<cudf::io::parquet_reader_options> _reader_options;
  std::shared_ptr<scan_plan const> _plan;
  const bool _needs_assembly;
  const scan_contract_id _contract_id;
  std::shared_ptr<physical_check_counters> _counters;
  std::vector<uint8_t> _run_original_schema;
  std::string _run_arrow_schema;

  std::vector<row_group_slice> _slices;
  std::vector<split_materializer_certificate> _certificates;
  std::vector<split_dependencies> _dependencies;
  uint64_t _next_split_id        = 1;
  std::size_t _acc_output_bytes  = 0;
  std::size_t _acc_working_bytes = 0;
  std::size_t _acc_comp_bytes    = 0;
  std::size_t _acc_run_count     = 0;
  int64_t _acc_rows              = 0;
  std::vector<std::string> _partition_values;
  bool _disable_pushdown = false;
  /// Reader options of the current run. Projected and natural reads cannot share
  /// a split.
  std::shared_ptr<cudf::io::parquet_reader_options> _run_reader_options;
  column_chunk_range_cache _ranges_cache;

  /// First fully-pruned file, kept as the source for flush()'s empty-split
  /// fallback when the whole scan produced no slice.
  struct fallback_file {
    std::shared_ptr<cudf::io::parquet::FileMetaData const> file_metadata;
    std::string file_path;
    std::shared_ptr<io::sirius_datasource> datasource;
    std::vector<std::string> partition_values;
    bool disable_filter_pushdown;
    std::shared_ptr<cudf::io::parquet_reader_options> reader_options;
    std::size_t file_index;
    std::vector<split_materializer_certificate> certificates;
    std::vector<split_dependencies> dependencies;
  };
  std::optional<fallback_file> _empty_split_fallback;
  bool _produced_any = false;
};

/// @ref column_chunk_ranges for every slice of a batch, in slice order.
///
/// Kept parallel to the slices (rather than dropping the empties the way the
/// fadvise hints do) because materialization indexes it by slice: the hybrid
/// scan hands cuDF one chunk-data span per range, in exactly the order the
/// reader enumerated them.
std::vector<std::vector<cudf::io::text::byte_range_info>> slice_column_chunk_ranges(
  std::span<row_group_slice const> slices,
  std::shared_ptr<cudf::io::parquet_reader_options const> const& reader_options,
  column_chunk_range_cache& cache)
{
  std::vector<std::vector<cudf::io::text::byte_range_info>> per_slice(slices.size());
  for (std::size_t i = 0; i < slices.size(); ++i) {
    if (!slices[i].file_metadata) { continue; }
    per_slice[i] =
      cache.ranges(slices[i].file_metadata, reader_options, slices[i].row_group_indices);
  }
  return per_slice;
}

std::vector<scan_info::fadvise_entry> parquet_fadvise_entries(
  std::span<row_group_slice const> slices,
  std::span<std::vector<cudf::io::text::byte_range_info> const> per_slice_ranges)
{
  std::vector<scan_info::fadvise_entry> entries;
  entries.reserve(slices.size());
  for (std::size_t i = 0; i < slices.size(); ++i) {
    if (!slices[i].datasource || per_slice_ranges[i].empty()) { continue; }
    entries.push_back({slices[i].datasource, per_slice_ranges[i]});
  }
  return entries;
}

}  // namespace

std::string canonical_scan_file_path(std::string const& raw)
{
  std::string p = strip_file_uri(raw);
  if (has_uri_scheme(p)) { return p; }  // s3://, gs://, http(s):// — local canon N/A
  std::error_code ec;
  auto c = std::filesystem::weakly_canonical(std::filesystem::path(p), ec);
  return ec ? std::filesystem::path(p).lexically_normal().string() : c.string();
}

void canonicalize_scan_file_paths(std::vector<std::string>& paths)
{
  for (auto& p : paths) {
    p = canonical_scan_file_path(p);
  }
}

filename_column_size_estimate estimate_filename_column_size(std::size_t rows,
                                                            std::size_t path_bytes)
{
  if (rows == 0) { return {0, 0}; }
  auto const chars = memory::saturating_mul(rows, path_bytes);
  auto const large_offsets =
    cudf::strings::is_large_strings_enabled() &&
    chars >= static_cast<std::size_t>(cudf::strings::get_offset64_threshold());
  auto const offset_width = large_offsets ? sizeof(std::int64_t) : sizeof(std::int32_t);
  auto const offsets      = memory::saturating_mul(memory::saturating_add(rows, 1), offset_width);
  auto const output       = memory::saturating_add(chars, offsets);
  // make_column_from_scalar keeps string_index_pair (pointer + size_type) entries alive
  // while constructing the offsets and character buffer. Match cuDF's pair type without
  // including its CUDA-only strings_column_factories.cuh in this host translation unit.
  auto const pairs =
    memory::saturating_mul(rows, sizeof(::cuda::std::pair<char const*, cudf::size_type>));
  return {output, memory::saturating_add(output, pairs)};
}

//===----------------------------------------------------------------------===//
// parquet_ingestible_table_info::has_requested_user_virtual_columns
//===----------------------------------------------------------------------===//
bool parquet_ingestible_table_info::has_requested_user_virtual_columns() const
{
  for (auto const& column : column_ids) {
    if (!column.HasPrimaryIndex()) { continue; }
    auto const id = column.GetPrimaryIndex();
    if ((column.IsVirtualColumn() || std::any_of(virtual_columns.begin(),
                                                 virtual_columns.end(),
                                                 [id](auto const& virtual_column) {
                                                   return virtual_column.column_id == id;
                                                 })) &&
        id != duckdb::COLUMN_IDENTIFIER_ROW_ID && id != duckdb::COLUMN_IDENTIFIER_EMPTY) {
      return true;
    }
  }
  return false;
}

//===----------------------------------------------------------------------===//
// parquet_ingestible_table_info::make_ingestible
//===----------------------------------------------------------------------===//
std::shared_ptr<parquet_gpu_ingestible> make_ingestible(
  std::unique_ptr<parquet_ingestible_table_info> info)
{
  return std::make_shared<parquet_gpu_ingestible>(std::move(info));
}

//===----------------------------------------------------------------------===//
// parquet_gpu_ingestible — construction
//===----------------------------------------------------------------------===//
parquet_gpu_ingestible::parquet_gpu_ingestible(std::unique_ptr<parquet_ingestible_table_info> info)
  : _info(std::move(info))
{
  auto const& bind = static_cast<parquet_ingestible_table_info const&>(table_info());

  // Any non-trivial scan shape — reader-side projection (incl. a pruned/reordered
  // column_ids with empty projection_ids, the no-pushdown sirius_read_parquet
  // case), filter pushdown, or hive-partition injection — needs column names.
  bool const needs_names = !bind.projection_ids.empty() ||
                           (bind.table_filters && (bind.table_filters->HasFilters() ||
                                                   bind.table_filters->HasMultiColumnFilters())) ||
                           !bind.partition_indices.empty() ||
                           column_ids_need_reader_projection(bind.column_ids, bind.names.size());
  if (needs_names && bind.names.empty()) {
    throw sirius::internal_exception(
      "[parquet_gpu_ingestible] Projection, filter pushdown, or hive partitions "
      "require column names to be provided.");
  }

  _plan = std::make_shared<scan_plan const>(build_scan_plan(bind.column_ids,
                                                            bind.projection_ids,
                                                            bind.names,
                                                            bind.returned_types,
                                                            bind.projected_output_count,
                                                            bind.partition_indices,
                                                            bind.virtual_columns));
  for (auto const& column : bind.virtual_columns) {
    _virtual_types.emplace(column.column_id, column.type);
  }

  // AST translation deferred to materialize_table so a task-local stream is used.
  // Filters on hive-partition columns are dropped — those columns aren't in the
  // parquet file (DuckDB prunes them at the file-list level already).
  if (bind.table_filters &&
      (bind.table_filters->HasFilters() || bind.table_filters->HasMultiColumnFilters())) {
    for (auto const& entry : *bind.table_filters) {
      auto const column_index = entry.GetIndex().GetIndex();
      if (column_index < bind.column_ids.size() &&
          _virtual_types.contains(bind.column_ids[column_index].GetPrimaryIndex())) {
        _has_virtual_filter = true;
      }
    }
    for (auto const& filter : bind.table_filters->GetMultiColumnFilters()) {
      auto const& expr_filter =
        duckdb::ExpressionFilter::GetExpressionFilter(*filter, "parquet virtual filter");
      for (auto index : expr_filter.column_indexes) {
        if (index.GetIndex() < bind.column_ids.size() &&
            _virtual_types.contains(bind.column_ids[index.GetIndex()].GetPrimaryIndex())) {
          _has_virtual_filter = true;
        }
      }
    }
    // Collected from the filters themselves, not the expression built below --
    // see collect_null_prune_predicates. Independent of whether any part of the
    // predicate survives into reader-side pushdown.
    _null_prune_predicates = collect_null_prune_predicates(*bind.table_filters,
                                                           bind.column_ids,
                                                           _plan->batch_position_by_column_id,
                                                           _plan->partition_primary_indices);

    auto duckdb_expression =
      sirius::op::convert_table_filters_to_expression(*bind.table_filters,
                                                      bind.column_ids,
                                                      bind.returned_types,
                                                      _plan->batch_position_by_column_id,
                                                      _plan->partition_primary_indices,
                                                      _virtual_types);
    if (duckdb_expression) {
      // Validate before scan tasks retranslate and dereference the predicate.
      if (sirius::ast::from_duckdb(*duckdb_expression) == nullptr) {
        throw duckdb::InvalidInputException(
          "parquet scan: cannot evaluate pushed-down predicate on GPU: %s",
          duckdb_expression->ToString());
      }
      _duckdb_filter_expression = std::move(duckdb_expression);

      // Keep virtual predicates for the residual; prune only on physical conjuncts.
      std::shared_ptr<duckdb::Expression> stats_candidate = _duckdb_filter_expression;
      if (_has_virtual_filter) {
        duckdb::TableFilterSet physical_filters;
        for (auto const& entry : *bind.table_filters) {
          auto const column_index = entry.GetIndex().GetIndex();
          if (column_index >= bind.column_ids.size() ||
              _virtual_types.contains(bind.column_ids[column_index].GetPrimaryIndex())) {
            continue;
          }
          physical_filters.PushFilter(entry.GetIndex(),
                                      duckdb::ExpressionFilter::GetExpressionFilter(
                                        entry.Filter(), "parquet physical pruning")
                                        .Copy());
        }
        stats_candidate =
          sirius::op::convert_table_filters_to_expression(physical_filters,
                                                          bind.column_ids,
                                                          bind.returned_types,
                                                          _plan->batch_position_by_column_id,
                                                          _plan->partition_primary_indices);
        _static_pushdown_is_complete = false;
      }

      if (stats_candidate && !is_unsafe_for_stats_filter(*stats_candidate)) {
        _static_pushdown_expression = std::move(stats_candidate);
      } else if (stats_candidate) {
        _static_pushdown_is_complete = false;
        _static_pushdown_expression  = conjuncts_without(
          *stats_candidate,
          [](duckdb::Expression const& conjunct) { return is_unsafe_for_stats_filter(conjunct); });
        // Whatever survives must itself be safe, or the crash returns.
        D_ASSERT(!_static_pushdown_expression ||
                 !is_unsafe_for_stats_filter(*_static_pushdown_expression));
        SIRIUS_LOG_DEBUG(
          "[parquet_gpu_ingestible] Predicate is unsupported by the row-group stats filter; "
          "pushing only the safe conjuncts ({}), full predicate applied post-decode: {}",
          _static_pushdown_expression ? _static_pushdown_expression->ToString() : "none",
          _duckdb_filter_expression->ToString());
      }

      _reader_pushdown_expression  = _static_pushdown_expression;
      _reader_pushdown_is_complete = _static_pushdown_is_complete;
      if (_static_pushdown_expression &&
          has_unreliable_bloom_filter_equality(*_static_pushdown_expression)) {
        _reader_pushdown_is_complete = false;
        _reader_pushdown_expression =
          conjuncts_without(*_static_pushdown_expression, [](duckdb::Expression const& conjunct) {
            return has_unreliable_bloom_filter_equality(conjunct);
          });
        SIRIUS_LOG_DEBUG(
          "[parquet_gpu_ingestible] Predicate has an equality on a column with an unreliable "
          "bloom filter probe. Pushing only the other conjuncts into the reader ({}), full "
          "predicate applied post-decode: {}",
          _reader_pushdown_expression ? _reader_pushdown_expression->ToString() : "none",
          _duckdb_filter_expression->ToString());
      }
    }

    // Digest the pushed-down filter once: which pure-filter string columns a
    // dictionary-compressed source could answer without decoding them, and
    // which conjuncts a decoder could use to drop rows. This records only what
    // the scan is WILLING to accept; whether a given batch actually took the
    // offer is decided per batch (post_filter_and_project).
    //
    // Pure-filter columns only for the equality answers: the answer REPLACES
    // the column's values, which a projected column could not survive.
    if (_duckdb_filter_expression) {
      std::unordered_set<std::size_t> filter_only;
      std::unordered_set<std::size_t> answerable_positions;
      for (auto const batch_pos : _plan->filter_only_batch_positions()) {
        auto const primary_idx = _plan->data_columns.at(batch_pos).primary_idx;
        if (_plan->partition_primary_indices.count(primary_idx)) { continue; }
        filter_only.insert(primary_idx);
      }
      _filter_analysis = sirius::op::analyze_scan_filters(*bind.table_filters,
                                                          bind.column_ids,
                                                          bind.returned_types,
                                                          _plan->partition_primary_indices,
                                                          filter_only);
      for (auto const batch_pos : _plan->filter_only_batch_positions()) {
        auto const primary_idx = _plan->data_columns.at(batch_pos).primary_idx;
        if (_filter_analysis.equality_sets.count(primary_idx)) {
          answerable_positions.insert(batch_pos);
        }
      }
      // The residual the scan evaluates after the decode, decomposed now so no
      // batch has to rebuild a filter expression: each conjunct is lowered to
      // Sirius AST once, and a conjunct whose column can arrive as the answer
      // records where to read it instead.
      _residual = sirius::op::residual_filter(
        sirius::op::decompose_table_filters(*bind.table_filters,
                                            bind.column_ids,
                                            bind.returned_types,
                                            _plan->batch_position_by_column_id,
                                            _plan->partition_primary_indices,
                                            _virtual_types),
        answerable_positions);
    }

    // Extract static (non-dynamic) `OPTIONAL_FILTER` conjuncts (e.g., `Q02` `p_type IN (...)`, `Q16` `p_type`/`p_size`)
    // bound in P-space (`bind.names[primary_idx]`) so native SmartSSD scans push them to hardware comparators even when
    // DuckDB omits optional-only columns from `projection_ids`.
    {
      std::vector<duckdb::unique_ptr<duckdb::Expression>> opt_conjuncts;
      std::function<void(duckdb::Expression const&, std::vector<duckdb::unique_ptr<duckdb::Expression>>&)> unwrap_opt =
        [&](duckdb::Expression const& expr, std::vector<duckdb::unique_ptr<duckdb::Expression>>& out) {
          if (duckdb::ExpressionFilter::IsRootOptionalExpression(expr)) {
            if (auto child = duckdb::ExpressionFilter::GetOptionalFilterChild(expr)) { unwrap_opt(*child, out); }
            return;
          }
          if (expr.GetExpressionClass() == duckdb::ExpressionClass::BOUND_CONJUNCTION &&
              expr.GetExpressionType() == duckdb::ExpressionType::CONJUNCTION_AND) {
            for (auto const& ch : expr.Cast<duckdb::BoundConjunctionExpression>().GetChildren()) {
              if (ch) { unwrap_opt(*ch, out); }
            }
            return;
          }
          out.push_back(expr.Copy());
        };

      for (auto const& entry : *bind.table_filters) {
        auto const col_idx = entry.GetIndex().GetIndex();
        if (col_idx >= bind.column_ids.size()) { continue; }
        auto const p_idx = static_cast<std::size_t>(bind.column_ids[col_idx].GetPrimaryIndex());
        if (duckdb::IsVirtualColumn(p_idx) || _virtual_types.contains(p_idx) ||
            _plan->partition_primary_indices.count(p_idx) > 0 || p_idx >= bind.returned_types.size() ||
            p_idx >= bind.names.size()) {
          continue;
        }
        auto const& ef = duckdb::ExpressionFilter::GetExpressionFilter(entry.Filter(), "optional scan filter");
        if (!duckdb::ExpressionFilter::IsOptionalFilter(ef) ||
            duckdb::ExpressionFilter::GetOptionalDynamicFilterData(ef) != nullptr || !ef.expr) {
          continue;
        }
        auto col_ref = duckdb::make_uniq<duckdb::BoundReferenceExpression>(
          sirius::to_duckdb(bind.returned_types[p_idx]), static_cast<duckdb::idx_t>(p_idx));
        std::vector<duckdb::unique_ptr<duckdb::Expression>> leaves;
        unwrap_opt(*ef.expr, leaves);
        for (auto& leaf : leaves) {
          duckdb::ExpressionFilter::ReplaceExpressionRecursive(leaf, *col_ref);
          if (sirius::ast::from_duckdb(*leaf) != nullptr) { opt_conjuncts.push_back(std::move(leaf)); }
        }
      }

      for (auto const& mc_entry : bind.table_filters->GetMultiColumnFilters()) {
        auto const& ef = duckdb::ExpressionFilter::GetExpressionFilter(*mc_entry, "optional multi-col filter");
        if (!duckdb::ExpressionFilter::IsOptionalFilter(ef) ||
            duckdb::ExpressionFilter::GetOptionalDynamicFilterData(ef) != nullptr || !ef.expr) {
          continue;
        }
        std::vector<duckdb::unique_ptr<duckdb::Expression>> leaves;
        unwrap_opt(*ef.expr, leaves);
        for (auto& leaf : leaves) {
          bool valid = true;
          std::function<void(duckdb::Expression&)> remap_p = [&](duckdb::Expression& node) {
            if (!valid) { return; }
            if (node.GetExpressionClass() == duckdb::ExpressionClass::BOUND_REF) {
              auto& ref = node.Cast<duckdb::BoundReferenceExpression>();
              if (ref.Index() >= ef.column_indexes.size()) {
                valid = false;
                return;
              }
              auto const s_idx = ef.column_indexes[ref.Index()].GetIndex();
              if (s_idx >= bind.column_ids.size()) {
                valid = false;
                return;
              }
              auto const p_idx = static_cast<std::size_t>(bind.column_ids[s_idx].GetPrimaryIndex());
              if (duckdb::IsVirtualColumn(p_idx) || _virtual_types.contains(p_idx) ||
                  _plan->partition_primary_indices.count(p_idx) > 0 || p_idx >= bind.names.size()) {
                valid = false;
                return;
              }
              ref.IndexMutable() = static_cast<duckdb::idx_t>(p_idx);
            }
            duckdb::ExpressionIterator::EnumerateChildren(
              node, [&](duckdb::unique_ptr<duckdb::Expression>& ch) { remap_p(*ch); });
          };
          remap_p(*leaf);
          if (valid && sirius::ast::from_duckdb(*leaf) != nullptr) { opt_conjuncts.push_back(std::move(leaf)); }
        }
      }

      if (opt_conjuncts.size() == 1u) {
        _optional_primary_filter_expression = std::shared_ptr<duckdb::Expression>(std::move(opt_conjuncts.front()));
      } else if (opt_conjuncts.size() > 1u) {
        auto conj = duckdb::make_uniq<duckdb::BoundConjunctionExpression>(duckdb::ExpressionType::CONJUNCTION_AND);
        for (auto& c : opt_conjuncts) { conj->GetChildrenMutable().push_back(std::move(c)); }
        _optional_primary_filter_expression = std::shared_ptr<duckdb::Expression>(std::move(conj));
      }
    }
  }

  // Shared reader options — column projection only. set_filter is never applied
  // here: it is a per-split decision (FLBA files disable it) made in
  // materialize_table on a copy of these options.
  _natural_reader_options = std::make_shared<cudf::io::parquet_reader_options>(
    cudf::io::parquet_reader_options::builder().build());
  _reader_options = std::make_shared<cudf::io::parquet_reader_options>(*_natural_reader_options);
  // Never hand cuDF an empty column list — a zero-column read over live row groups
  // hangs. is_projected() already excludes it; this pins the invariant here.
  if (_plan->is_projected() && !_plan->data_columns.empty()) {
    _reader_options->set_column_names(_plan->data_column_names());
  }

  _sirius_dynamic_filters = bind.sirius_dynamic_filters;

  // Hive-partition columns are path-derived constants, not decoded parquet columns, so they must
  // not receive post-decode dynamic filters.
  if (_sirius_dynamic_filters && _plan->has_partitions()) {
    std::vector<std::size_t> partition_cols;
    for (std::size_t i = 0; i < _plan->output_layout.size(); ++i) {
      if (_plan->output_layout[i].source == scan_plan::output_entry::PARTITION) {
        partition_cols.push_back(i);
      }
    }
    _sirius_dynamic_filters->ignore_columns(partition_cols);
  }

  _file_paths = bind.resolved_file_paths;
}

parquet_gpu_ingestible::~parquet_gpu_ingestible() = default;

//===----------------------------------------------------------------------===//
// coalescer / post-filter factories
//===----------------------------------------------------------------------===//
std::unique_ptr<batch_coalescer> parquet_gpu_ingestible::create_batch_coalescer() const
{
  return std::make_unique<parquet_batch_coalescer>(_info->approximate_batch_size,
                                                   _reader_options,
                                                   _plan,
                                                   _info->contract_id,
                                                   _info->profiles->counters);
}

void parquet_gpu_ingestible::ensure_metadata_prepared()
{
  if (!csd_late_mat_enabled() || _file_paths.empty()) { return; }
  if (csd_ki3_gpu_footer_enabled()) {
    ensure_ki3_files_planned();
    return;
  }
  // Why: in drop-in LM mode (`ESPRESSO_CSD_ENABLE=1`, `ESPRESSO_CSD_LATE_MAT=1`, `!csd_fpga_enabled()`),
  // calling `cudf::io::datasource::create()` here opens KvikIO/cuFile (`cuFileDriverOpen()`) inside the query
  // measurement window (+2.0 s/query) even on single-table queries (Q01/Q06) that never install late-mat.
  // Drop-in LM populates table row counts and schema lazily via `prepare_csd_dropin_origin_metadata()` instead.
  if (!csd_fpga_enabled()) { return; }
  std::call_once(_csd_meta_once, [this] {
    ::espresso::espresso_scan_cpu_scope const cpu_scope{};
    ::espresso::espresso_stage_scope const meta_scope{::espresso::espresso_stage::metadata};
    std::size_t const nfiles = _file_paths.size();
    _csd_file_metadatas.resize(nfiles);
    _csd_original_schemas.resize(nfiles);
    std::vector<std::uint64_t> file_rows(nfiles, 0);

    auto read_one = [&](std::size_t i) {
      auto ds     = cudf::io::datasource::create(_file_paths[i]);
      auto footer = fetch_plaintext_parquet_footer(*ds, _info->contract_id, _file_paths[i]);
      cudf::io::parquet::experimental::hybrid_scan_reader reader(
        cudf::host_span<std::uint8_t const>(footer->data(), footer->size()), *_natural_reader_options);
      auto parsed = std::make_shared<cudf::io::parquet::FileMetaData const>(reader.parquet_metadata());
      auto raw_schema = detail::extract_thrift_compact_schema_slice(
        std::span<std::uint8_t const>(footer->data(), footer->size()));
      file_rows[i]             = static_cast<std::uint64_t>(parsed->num_rows);
      _csd_file_metadatas[i]   = std::move(parsed);
      _csd_original_schemas[i] = std::move(raw_schema);
    };

    if (nfiles < 16u) {
      for (std::size_t i = 0; i < nfiles; ++i) { read_one(i); }
    } else {
      constexpr std::size_t kMaxFooterWorkers = 16u;
      std::size_t const n_workers = std::min<std::size_t>(kMaxFooterWorkers, nfiles);
      std::atomic<std::size_t> next_i{0};
      std::mutex err_mtx;
      std::exception_ptr first_err;
      std::vector<std::thread> workers;
      workers.reserve(n_workers);
      for (std::size_t w = 0; w < n_workers; ++w) {
        workers.emplace_back([&]() {
          for (;;) {
            std::size_t const i = next_i.fetch_add(1u, std::memory_order_relaxed);
            if (i >= nfiles) { break; }
            try {
              read_one(i);
            } catch (...) {
              std::lock_guard const lk(err_mtx);
              if (!first_err) { first_err = std::current_exception(); }
              next_i.store(nfiles, std::memory_order_relaxed);
              break;
            }
          }
        });
      }
      for (auto& th : workers) { th.join(); }
      if (first_err) { std::rethrow_exception(first_err); }
    }

    std::uint64_t total_rows = 0;
    for (auto const r : file_rows) { total_rows += r; }
    _csd_total_table_rows = total_rows;
    if (csd_native_enabled() && !_csd_file_metadatas.empty() && _csd_file_metadatas.front()) {
      if (auto* spec = ensure_native_csd_filter_prepared()) {
        csd_precompile_native_filter_from_footer(*_csd_file_metadatas.front(), collect_csd_null_predicates(), *spec);
      }
    }
  });
}

void parquet_gpu_ingestible::prepare_csd_dropin_origin_metadata()
{
  if (!csd_late_mat_enabled() || csd_fpga_enabled() || _file_paths.empty()) { return; }
  if (_plan->has_partitions() || _plan->has_user_virtual_columns() || _plan->output_layout.empty()) { return; }
  if (!filter_is_ast_pushdown_complete()) { return; }

  std::call_once(_csd_meta_once, [this] {
    ::espresso::espresso_scan_cpu_scope const cpu_scope{};
    ::espresso::espresso_stage_scope const meta_scope{::espresso::espresso_stage::metadata};
    std::size_t const nfiles = _file_paths.size();

    // Fast path: when `GpuRuntime` is already open (normal KI3 drop-in `ESPRESSO_CSD_EAGER_INIT=post_rmm`),
    // read all footers in parallel over GPU NVMe (~1-2 ms, zero KvikIO `cuFileDriverOpen()`), warming the
    // process-wide `plan_files_on_gpu` footer cache for Pass-2 `read_parquet_by_rowids`.
    if (::espresso::csd::GpuRuntime::is_open()) {
      ::espresso::csd::GpuStatPruneSpec const empty_spec{};
      auto const footers = ::espresso::csd::GpuRuntime::get().plan_files_on_gpu(_file_paths, empty_spec);
      std::uint64_t total_rows = 0;
      for (auto const& f : footers) { total_rows += f.num_rows; }
      _csd_total_table_rows = total_rows;
      if (!footers.empty()) {
        std::uint32_t flen = footers.front().footer_byte_len;
        auto raw_schema    = footers.front().raw_schema;
        detail::resolve_parquet_footer_len_and_schema(_file_paths.front(), flen, raw_schema);
        _csd_original_schemas.push_back(std::move(raw_schema));
      }
      return;
    }

    // Fallback (host-XRT / runtime not yet opened): read Parquet footers with plain POSIX `pread` (never KvikIO).
    std::vector<std::uint64_t> file_rows(nfiles, 0);
    auto read_posix_footer = [&](std::size_t i) -> std::vector<std::uint8_t> {
      int const fd = ::open(_file_paths[i].c_str(), O_RDONLY | O_CLOEXEC);
      if (fd < 0) { throw std::runtime_error("prepare_csd_dropin_origin_metadata: open failed on " + _file_paths[i]); }
      struct stat st{};
      if (::fstat(fd, &st) != 0 || st.st_size < 12) {
        ::close(fd);
        throw std::runtime_error("prepare_csd_dropin_origin_metadata: invalid file size on " + _file_paths[i]);
      }
      std::uint8_t tail[8]{};
      if (::pread(fd, tail, 8, st.st_size - 8) != 8 || std::memcmp(tail + 4, "PAR1", 4) != 0) {
        ::close(fd);
        throw std::runtime_error("prepare_csd_dropin_origin_metadata: missing PAR1 magic on " + _file_paths[i]);
      }
      std::uint32_t const flen = std::uint32_t(tail[0]) | (std::uint32_t(tail[1]) << 8) |
                                 (std::uint32_t(tail[2]) << 16) | (std::uint32_t(tail[3]) << 24);
      if (std::int64_t(flen) + 8 > st.st_size) {
        ::close(fd);
        throw std::runtime_error("prepare_csd_dropin_origin_metadata: truncated footer on " + _file_paths[i]);
      }
      std::vector<std::uint8_t> buf(flen);
      ssize_t const got = ::pread(fd, buf.data(), flen, st.st_size - 8 - std::int64_t(flen));
      ::close(fd);
      if (got != static_cast<ssize_t>(flen)) {
        throw std::runtime_error("prepare_csd_dropin_origin_metadata: short footer read on " + _file_paths[i]);
      }
      return buf;
    };

    auto parse_one = [&](std::size_t i) {
      auto const footer_bytes = read_posix_footer(i);
      cudf::io::parquet::experimental::hybrid_scan_reader reader(
        cudf::host_span<std::uint8_t const>(footer_bytes.data(), footer_bytes.size()), *_natural_reader_options);
      auto const parsed = reader.parquet_metadata();
      file_rows[i]      = static_cast<std::uint64_t>(parsed.num_rows);
      if (i == 0u) {
        _csd_original_schemas.push_back(detail::extract_thrift_compact_schema_slice(
          std::span<std::uint8_t const>(footer_bytes.data(), footer_bytes.size())));
      }
    };

    parse_one(0u);
    for (std::size_t i = 1; i < nfiles; ++i) { parse_one(i); }
    std::uint64_t total_rows = 0;
    for (auto const r : file_rows) { total_rows += r; }
    _csd_total_table_rows = total_rows;
  });
}

std::vector<std::size_t> parquet_gpu_ingestible::filter_referenced_output_positions() const
{
  std::vector<std::size_t> out;
  if (!_duckdb_filter_expression || !_plan) { return out; }

  // Collect M-space batch column indices referenced by the Pass-1 `WHERE` expression.
  std::unordered_set<std::size_t> filter_batch_indices;
  std::function<void(duckdb::Expression const&)> collect_refs = [&](duckdb::Expression const& expr) {
    if (expr.GetExpressionClass() == duckdb::ExpressionClass::BOUND_REF) {
      filter_batch_indices.insert(
        static_cast<std::size_t>(expr.Cast<duckdb::BoundReferenceExpression>().Index()));
    }
    duckdb::ExpressionIterator::EnumerateChildren(expr, collect_refs);
  };
  collect_refs(*_duckdb_filter_expression);

  for (std::size_t out_pos = 0; out_pos < _plan->output_layout.size(); ++out_pos) {
    auto const& entry = _plan->output_layout[out_pos];
    if (entry.source == scan_plan::output_entry::DATA && filter_batch_indices.count(entry.idx) > 0) {
      out.push_back(out_pos);
    }
  }
  return out;
}

double parquet_gpu_ingestible::estimated_pass1_filter_selectivity() const noexcept
{
  if (!_duckdb_filter_expression) { return 1.0; }
  std::unique_ptr<sirius::ast::node> root;
  try {
    root = sirius::ast::from_duckdb(*_duckdb_filter_expression);
  } catch (...) {
    return 1.0;
  }
  if (!root) { return 1.0; }

  // System-R per-column selectivity factors for local scan predicates (grouped by column index so
  // `col >= lo AND col <= hi` counts as one range predicate rather than squaring `0.25`).
  constexpr double kEqSelectivity    = 0.10;
  constexpr double kRangeSelectivity = 0.25;
  constexpr double kNeqSelectivity   = 0.50;
  constexpr double kLikeSelectivity  = 0.10;
  constexpr double kMinSelectivity   = 0.001;

  auto extract_ref_idx = [](sirius::ast::node const& n) -> std::optional<std::size_t> {
    if (auto const* ref = std::get_if<sirius::ast::reference>(&n.v)) {
      return static_cast<std::size_t>(ref->column_index);
    }
    return std::nullopt;
  };

  std::function<double(sirius::ast::node const&)> estimate_node;
  auto estimate_conjunction = [&](sirius::ast::node const& n) -> double {
    std::vector<sirius::ast::node const*> conjs;
    std::function<void(sirius::ast::node const&)> flatten_and = [&](sirius::ast::node const& e) {
      if (auto const* c = std::get_if<sirius::ast::conjunction>(&e.v);
          c != nullptr && c->op == sirius::ast::conjunction::kind::op_and) {
        for (auto const& ch : c->children) {
          if (ch) { flatten_and(*ch); }
        }
        return;
      }
      conjs.push_back(&e);
    };
    flatten_and(n);

    std::unordered_map<std::size_t, double> per_col_sel;
    double extra_sel = 1.0;
    auto update_col  = [&](std::size_t col, double sel) {
      auto it = per_col_sel.find(col);
      if (it == per_col_sel.end()) {
        per_col_sel.emplace(col, sel);
      } else {
        it->second = std::min(it->second, sel);
      }
    };

    for (auto const* c : conjs) {
      if (auto const* conj = std::get_if<sirius::ast::conjunction>(&c->v);
          conj != nullptr && conj->op == sirius::ast::conjunction::kind::op_or) {
        extra_sel *= estimate_node(*c);
      } else if (auto const* cmp = std::get_if<sirius::ast::comparison>(&c->v)) {
        std::optional<std::size_t> col;
        if (cmp->left) { col = extract_ref_idx(*cmp->left); }
        if (!col.has_value() && cmp->right) { col = extract_ref_idx(*cmp->right); }
        double sel = 1.0;
        switch (cmp->op) {
          case sirius::comparison_type::equal:
          case sirius::comparison_type::not_distinct_from: sel = kEqSelectivity; break;
          case sirius::comparison_type::lt:
          case sirius::comparison_type::le:
          case sirius::comparison_type::gt:
          case sirius::comparison_type::ge: sel = kRangeSelectivity; break;
          case sirius::comparison_type::not_equal:
          case sirius::comparison_type::distinct_from: sel = kNeqSelectivity; break;
          default: sel = 1.0; break;
        }
        if (col.has_value()) {
          update_col(*col, sel);
        } else {
          extra_sel *= sel;
        }
      } else if (auto const* bt = std::get_if<sirius::ast::between>(&c->v)) {
        if (bt->input) {
          if (auto col = extract_ref_idx(*bt->input); col.has_value()) {
            update_col(*col, kRangeSelectivity);
            continue;
          }
        }
        extra_sel *= kRangeSelectivity;
      } else if (auto const* inl = std::get_if<sirius::ast::in_list>(&c->v)) {
        std::size_t const k = std::max<std::size_t>(1u, inl->values.size());
        double const sel    = inl->negated ? kNeqSelectivity : std::min(0.50, kEqSelectivity * static_cast<double>(k));
        if (inl->probe) {
          if (auto col = extract_ref_idx(*inl->probe); col.has_value()) {
            update_col(*col, sel);
            continue;
          }
        }
        extra_sel *= sel;
      } else if (auto const* fn = std::get_if<sirius::ast::function_call>(&c->v)) {
        using enum sirius::function_id;
        auto const fid = fn->function();
        if (fid == contains || fid == prefix || fid == suffix || fid == like) {
          extra_sel *= kLikeSelectivity;
        } else if (fid == not_like) {
          extra_sel *= kNeqSelectivity;
        }
      }
    }
    double total = extra_sel;
    for (auto const& [_, s] : per_col_sel) { total *= s; }
    return std::clamp(total, kMinSelectivity, 1.0);
  };

  estimate_node = [&](sirius::ast::node const& n) -> double {
    if (auto const* disj = std::get_if<sirius::ast::conjunction>(&n.v);
        disj != nullptr && disj->op == sirius::ast::conjunction::kind::op_or) {
      double sum_sel = 0.0;
      for (auto const& ch : disj->children) {
        if (ch) { sum_sel += estimate_node(*ch); }
      }
      return std::clamp(sum_sel, kMinSelectivity, 1.0);
    }
    return estimate_conjunction(n);
  };

  return estimate_node(*root);
}

bool parquet_gpu_ingestible::filter_is_ast_pushdown_complete() const
{
  if (!_duckdb_filter_expression) { return true; }
  if (!_reader_pushdown_is_complete || !_reader_pushdown_expression) { return false; }
  auto sirius_ast = sirius::ast::from_duckdb(*_reader_pushdown_expression);
  if (!sirius_ast) { return false; }
  auto name_resolver = [this](duckdb::idx_t ref_index) -> std::string {
    return _plan->batch_column_name(ref_index);
  };
  gpu_expression_translator translator(cudf::get_default_stream(), cudf::get_current_device_resource_ref());
  return translator.translate_expression_with_names(*sirius_ast, name_resolver).has_value();
}

struct parquet_gpu_ingestible::csd_cached_native_filter_state {
  std::optional<gpu_expression_translator::translated_expression> cudf_ast;
  std::optional<gpu_expression_translator::translated_expression> optional_ast;
  csd_native_filter_spec spec;
};

namespace {

/// Dedicated non-blocking CUDA stream used once per scan when lowering literal scalars into cuDF AST nodes.
::cuda::stream_ref native_ast_translate_stream()
{
  static cudaStream_t const s = [] {
    cudaStream_t raw{};
    if (cudaStreamCreateWithFlags(&raw, cudaStreamNonBlocking) != cudaSuccess) {
      throw std::runtime_error("[parquet_gpu_ingestible] cudaStreamCreateWithFlags failed");
    }
    return raw;
  }();
  return ::cuda::stream_ref{s};
}

sirius::ast::node const* peel_ast_casts(sirius::ast::node const* n) noexcept
{
  while (n != nullptr) {
    if (auto const* c = std::get_if<sirius::ast::cast>(&n->v)) {
      n = c->child.get();
    } else {
      break;
    }
  }
  return n;
}

std::optional<std::string> extract_ast_string_literal(sirius::ast::node const* n)
{
  n = peel_ast_casts(n);
  if (n == nullptr) { return std::nullopt; }
  if (auto const* c = std::get_if<sirius::ast::constant>(&n->v)) {
    if (auto const* s = std::get_if<std::string>(&c->payload)) { return *s; }
  }
  return std::nullopt;
}

std::optional<std::int64_t> extract_ast_int64_literal(sirius::ast::node const* n) noexcept
{
  n = peel_ast_casts(n);
  if (n == nullptr) { return std::nullopt; }
  auto const* c = std::get_if<sirius::ast::constant>(&n->v);
  if (c == nullptr) { return std::nullopt; }
  return std::visit(
    [](auto const& v) -> std::optional<std::int64_t> {
      using T = std::decay_t<decltype(v)>;
      if constexpr (std::is_same_v<T, std::int8_t> || std::is_same_v<T, std::int16_t> ||
                    std::is_same_v<T, std::int32_t> || std::is_same_v<T, std::int64_t> ||
                    std::is_same_v<T, std::uint8_t> || std::is_same_v<T, std::uint16_t> ||
                    std::is_same_v<T, std::uint32_t>) {
        return static_cast<std::int64_t>(v);
      } else if constexpr (std::is_same_v<T, std::uint64_t>) {
        if (v <= static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
          return static_cast<std::int64_t>(v);
        }
        return std::nullopt;
      } else {
        return std::nullopt;
      }
    },
    c->payload);
}

std::optional<std::size_t> extract_ast_ref_index(sirius::ast::node const* n) noexcept
{
  n = peel_ast_casts(n);
  if (n == nullptr) { return std::nullopt; }
  if (auto const* r = std::get_if<sirius::ast::reference>(&n->v)) {
    return static_cast<std::size_t>(r->column_index);
  }
  return std::nullopt;
}

/// Match `substring(col, 1, prefix_len)` (`1 <= prefix_len <= 16`) and return `(col_idx, prefix_len)`.
std::optional<std::pair<std::size_t, std::size_t>> match_ast_substring_prefix1(sirius::ast::node const* n) noexcept
{
  n = peel_ast_casts(n);
  if (n == nullptr) { return std::nullopt; }
  auto const* fn = std::get_if<sirius::ast::function_call>(&n->v);
  if (fn == nullptr || fn->function() != sirius::function_id::substring || fn->arguments().size() != 3u) {
    return std::nullopt;
  }
  auto const col_idx = extract_ast_ref_index(fn->arguments()[0].get());
  auto const start   = extract_ast_int64_literal(fn->arguments()[1].get());
  auto const len     = extract_ast_int64_literal(fn->arguments()[2].get());
  if (!col_idx.has_value() || !start.has_value() || !len.has_value() || *start != 1 || *len < 1 || *len > 16) {
    return std::nullopt;
  }
  return std::pair<std::size_t, std::size_t>{*col_idx, static_cast<std::size_t>(*len)};
}

/// True when `(lo_str, hi_str)` forms DuckDB's exact prefix-LIKE rewrite `col >= P AND col < P_next` (`Q20` `forest%`).
bool is_exact_prefix_range_pair(std::string const& lo_str, std::string const& hi_str) noexcept
{
  if (lo_str.empty() || lo_str.size() != hi_str.size() || lo_str.find('%') != std::string::npos) { return false; }
  std::size_t const last = lo_str.size() - 1u;
  for (std::size_t i = 0; i < last; ++i) {
    if (lo_str[i] != hi_str[i]) { return false; }
  }
  auto const lo_b = static_cast<std::uint8_t>(lo_str[last]);
  auto const hi_b = static_cast<std::uint8_t>(hi_str[last]);
  return lo_b < 0xFFu && hi_b == static_cast<std::uint8_t>(lo_b + 1u);
}

/// Try to compile one Sirius AST conjunct (`LIKE`, `NOT LIKE`, `CONTAINS`, `PREFIX`, `SUFFIX`, `IN`, or
/// `substring(col, 1, k) [NOT] IN (...)`) into a 4-interval 398-bit SmartSSD `fsc_string_matcher` program.
template <typename ColNameFn, typename IsVarcharFn>
std::optional<csd_native_string_predicate> try_compile_ast_string_conjunct(
  sirius::ast::node const& raw_expr,
  ColNameFn&& resolve_col_name,
  IsVarcharFn&& is_varchar_col)
{
  bool outer_negate         = false;
  sirius::ast::node const* e = &raw_expr;
  while (e != nullptr) {
    if (auto const* u = std::get_if<sirius::ast::unary_op>(&e->v);
        u != nullptr && u->op == sirius::ast::unary_op::kind::op_not && u->child != nullptr) {
      outer_negate = !outer_negate;
      e            = u->child.get();
    } else {
      break;
    }
  }
  if (e == nullptr) { return std::nullopt; }

  if (auto const* fn = std::get_if<sirius::ast::function_call>(&e->v)) {
    if (fn->arguments().size() != 2u) { return std::nullopt; }
    auto const col_idx = extract_ast_ref_index(fn->arguments()[0].get());
    auto const pat     = extract_ast_string_literal(fn->arguments()[1].get());
    if (!col_idx.has_value() || !pat.has_value() || !is_varchar_col(*col_idx)) { return std::nullopt; }
    auto const col_name = resolve_col_name(*col_idx);
    if (!col_name.has_value()) { return std::nullopt; }

    using enum sirius::function_id;
    std::optional<std::vector<::espresso::csd::Interval>> ivs;
    switch (fn->function()) {
      case like: ivs = detail::try_compile_csd_like_intervals(*pat, outer_negate); break;
      case not_like: ivs = detail::try_compile_csd_like_intervals(*pat, !outer_negate); break;
      case contains:
        if (pat->find_first_of("%_") == std::string::npos) {
          ivs = detail::try_compile_csd_like_intervals("%" + *pat + "%", outer_negate);
        }
        break;
      case prefix: {
        std::vector<std::string> const one{*pat};
        ivs = detail::try_compile_csd_any_of_intervals(one, true, false, outer_negate);
        break;
      }
      case suffix:
        if (pat->find_first_of("%_") == std::string::npos) {
          ivs = detail::try_compile_csd_like_intervals("%" + *pat, outer_negate);
        }
        break;
      default: break;
    }
    if (!ivs.has_value()) { return std::nullopt; }
    return csd_native_string_predicate{*col_name, std::move(*ivs)};
  }

  if (auto const* inl = std::get_if<sirius::ast::in_list>(&e->v)) {
    if (!inl->probe || inl->values.empty()) { return std::nullopt; }
    std::optional<std::size_t> col_idx = extract_ast_ref_index(inl->probe.get());
    std::optional<std::size_t> req_len;
    bool anchored_end = true;
    if (!col_idx.has_value()) {
      if (auto const sub = match_ast_substring_prefix1(inl->probe.get()); sub.has_value()) {
        col_idx      = sub->first;
        req_len      = sub->second;
        anchored_end = false;
      }
    }
    if (!col_idx.has_value() || !is_varchar_col(*col_idx)) { return std::nullopt; }
    auto const col_name = resolve_col_name(*col_idx);
    if (!col_name.has_value()) { return std::nullopt; }

    std::vector<std::string> lits;
    lits.reserve(inl->values.size());
    for (auto const& val : inl->values) {
      auto const s = extract_ast_string_literal(val.get());
      if (!s.has_value() || (req_len.has_value() && s->size() != *req_len)) { return std::nullopt; }
      lits.push_back(*s);
    }
    auto ivs = detail::try_compile_csd_any_of_intervals(lits, true, anchored_end, inl->negated != outer_negate);
    if (!ivs.has_value()) { return std::nullopt; }
    return csd_native_string_predicate{*col_name, std::move(*ivs)};
  }

  if (auto const* cmp = std::get_if<sirius::ast::comparison>(&e->v)) {
    if (cmp->op != sirius::comparison_type::equal && cmp->op != sirius::comparison_type::not_equal) {
      return std::nullopt;
    }
    auto try_sides = [&](sirius::ast::node const* lhs,
                         sirius::ast::node const* rhs) -> std::optional<csd_native_string_predicate> {
      auto const lit = extract_ast_string_literal(rhs);
      if (!lit.has_value()) { return std::nullopt; }
      std::optional<std::size_t> col_idx = extract_ast_ref_index(lhs);
      bool anchored_end                  = true;
      if (!col_idx.has_value()) {
        if (auto const sub = match_ast_substring_prefix1(lhs); sub.has_value() && lit->size() == sub->second) {
          col_idx      = sub->first;
          anchored_end = false;
        }
      }
      if (!col_idx.has_value() || !is_varchar_col(*col_idx)) { return std::nullopt; }
      auto const col_name = resolve_col_name(*col_idx);
      if (!col_name.has_value()) { return std::nullopt; }
      std::vector<std::string> const one{*lit};
      bool const neg = (cmp->op == sirius::comparison_type::not_equal) != outer_negate;
      auto ivs       = detail::try_compile_csd_any_of_intervals(one, true, anchored_end, neg);
      if (!ivs.has_value()) { return std::nullopt; }
      return csd_native_string_predicate{*col_name, std::move(*ivs)};
    };
    if (auto p = try_sides(cmp->left.get(), cmp->right.get())) { return p; }
    if (auto p = try_sides(cmp->right.get(), cmp->left.get())) { return p; }
  }
  return std::nullopt;
}

/// Extract `(col_idx, is_ge_lower, str_lit)` from a `col >= 'forest'` or `col < 'foresu'` comparison on a VARCHAR column.
template <typename IsVarcharFn>
std::optional<std::tuple<std::size_t, bool, std::string>> match_varchar_prefix_bound(
  sirius::ast::node const& n,
  IsVarcharFn&& is_varchar_col)
{
  auto const* cmp = std::get_if<sirius::ast::comparison>(&n.v);
  if (cmp == nullptr) { return std::nullopt; }
  if (auto const col = extract_ast_ref_index(cmp->left.get()); col.has_value() && is_varchar_col(*col)) {
    if (auto const lit = extract_ast_string_literal(cmp->right.get()); lit.has_value()) {
      if (cmp->op == sirius::comparison_type::ge) { return std::tuple{*col, true, *lit}; }
      if (cmp->op == sirius::comparison_type::lt) { return std::tuple{*col, false, *lit}; }
    }
  }
  if (auto const col = extract_ast_ref_index(cmp->right.get()); col.has_value() && is_varchar_col(*col)) {
    if (auto const lit = extract_ast_string_literal(cmp->left.get()); lit.has_value()) {
      if (cmp->op == sirius::comparison_type::le) { return std::tuple{*col, true, *lit}; }
      if (cmp->op == sirius::comparison_type::gt) { return std::tuple{*col, false, *lit}; }
    }
  }
  return std::nullopt;
}

}  // namespace

void parquet_gpu_ingestible::attach_csd_parent_filter_hints(sirius::ast::node const& filter_expr)
{
  if (!detail::csd_string_matcher_is_enabled() || !_plan || _plan->output_layout.empty()) { return; }

  std::vector<sirius::ast::node const*> conjs;
  std::function<void(sirius::ast::node const&)> flatten = [&](sirius::ast::node const& n) {
    if (auto const* c = std::get_if<sirius::ast::conjunction>(&n.v);
        c != nullptr && c->op == sirius::ast::conjunction::kind::op_and) {
      for (auto const& ch : c->children) {
        if (ch) { flatten(*ch); }
      }
      return;
    }
    conjs.push_back(&n);
  };
  flatten(filter_expr);

  auto out_col_name = [this](std::size_t out_pos) -> std::optional<std::string> {
    if (out_pos >= _plan->output_layout.size()) { return std::nullopt; }
    auto const& ent = _plan->output_layout[out_pos];
    if (ent.source != scan_plan::output_entry::DATA || ent.idx >= _plan->data_columns.size()) {
      return std::nullopt;
    }
    return _plan->data_columns[ent.idx].name;
  };
  auto out_col_varchar = [this](std::size_t out_pos) -> bool {
    if (out_pos >= _plan->output_layout.size()) { return false; }
    auto const& ent = _plan->output_layout[out_pos];
    if (ent.source != scan_plan::output_entry::DATA || ent.idx >= _plan->data_columns.size()) { return false; }
    auto const p_idx = _plan->data_columns[ent.idx].primary_idx;
    return p_idx < _info->returned_types.size() && _info->returned_types[p_idx].id() == sirius::type_id::VARCHAR;
  };
  auto add_hint = [this](csd_native_string_predicate&& pred) {
    for (auto const& cur : _parent_filter_string_hints) {
      if (cur.column_name == pred.column_name) { return false; }
    }
    _parent_filter_string_hints.push_back(std::move(pred));
    return true;
  };

  std::vector<bool> used(conjs.size(), false);
  for (std::size_t i = 0; i < conjs.size(); ++i) {
    if (used[i]) { continue; }
    auto const b_i = match_varchar_prefix_bound(*conjs[i], out_col_varchar);
    if (!b_i.has_value() || !std::get<1>(*b_i)) { continue; }
    for (std::size_t j = 0; j < conjs.size(); ++j) {
      if (i == j || used[j]) { continue; }
      auto const b_j = match_varchar_prefix_bound(*conjs[j], out_col_varchar);
      if (!b_j.has_value() || std::get<1>(*b_j) || std::get<0>(*b_j) != std::get<0>(*b_i)) { continue; }
      if (!is_exact_prefix_range_pair(std::get<2>(*b_i), std::get<2>(*b_j))) { continue; }
      auto const cname = out_col_name(std::get<0>(*b_i));
      std::vector<std::string> const one{std::get<2>(*b_i)};
      auto ivs = detail::try_compile_csd_any_of_intervals(one, true, false, false);
      if (cname.has_value() && ivs.has_value() && add_hint({*cname, std::move(*ivs)})) {
        used[i] = true;
        used[j] = true;
      }
      break;
    }
  }
  for (std::size_t i = 0; i < conjs.size(); ++i) {
    if (used[i]) { continue; }
    if (auto sp = try_compile_ast_string_conjunct(*conjs[i], out_col_name, out_col_varchar)) {
      add_hint(std::move(*sp));
    }
  }
}

std::vector<csd_ki3_null_predicate> parquet_gpu_ingestible::collect_csd_null_predicates() const
{
  std::vector<csd_ki3_null_predicate> null_preds;
  for (auto const& pred : _null_prune_predicates) {
    auto const batch_index = static_cast<std::size_t>(pred.batch_index);
    if (batch_index >= _plan->data_columns.size()) { continue; }
    auto const primary_idx = _plan->data_columns[batch_index].primary_idx;
    if (primary_idx >= _info->returned_types.size()) { continue; }
    auto const& column_type = _info->returned_types[primary_idx];
    if (column_type.id() == sirius::type_id::LIST || column_type.id() == sirius::type_id::ARRAY ||
        column_type.id() == sirius::type_id::STRUCT) {
      continue;
    }
    null_preds.push_back({_plan->batch_column_name(pred.batch_index), pred.expects_null});
  }
  return null_preds;
}

csd_native_filter_spec* parquet_gpu_ingestible::ensure_native_csd_filter_prepared()
{
  std::call_once(_csd_native_filter_once, [this] {
    auto state = std::make_shared<csd_cached_native_filter_state>();
    state->spec.non_cudf_conjuncts_complete = !_has_virtual_filter && _null_prune_predicates.empty();

    auto has_str_col = [&](std::string_view col) noexcept {
      return std::any_of(state->spec.string_predicates.begin(),
                         state->spec.string_predicates.end(),
                         [&](auto const& p) { return p.column_name == col; });
    };
    auto flatten_duckdb_and = [](duckdb::Expression const& root) {
      std::vector<duckdb::Expression const*> out;
      std::function<void(duckdb::Expression const&)> walk = [&](duckdb::Expression const& e) {
        if (e.GetExpressionClass() == duckdb::ExpressionClass::BOUND_CONJUNCTION &&
            e.GetExpressionType() == duckdb::ExpressionType::CONJUNCTION_AND) {
          for (auto const& ch : e.Cast<duckdb::BoundConjunctionExpression>().GetChildren()) {
            if (ch) { walk(*ch); }
          }
          return;
        }
        out.push_back(&e);
      };
      walk(root);
      return out;
    };

    auto const stream = native_ast_translate_stream();
    auto const mr     = cudf::get_current_device_resource_ref();
    bool const sm_on  = detail::csd_string_matcher_is_enabled();

    // 1. Lower required scan conjuncts (`_duckdb_filter_expression`, bound in M-space `_plan->data_columns`).
    if (_duckdb_filter_expression) {
      auto batch_col_name = [this](std::size_t idx) -> std::optional<std::string> {
        if (idx >= _plan->data_columns.size()) { return std::nullopt; }
        return _plan->data_columns[idx].name;
      };
      auto batch_col_varchar = [this](std::size_t idx) -> bool {
        if (idx >= _plan->data_columns.size()) { return false; }
        auto const p_idx = _plan->data_columns[idx].primary_idx;
        return p_idx < _info->returned_types.size() && _info->returned_types[p_idx].id() == sirius::type_id::VARCHAR;
      };
      auto batch_resolver = [this](duckdb::idx_t idx) -> std::string { return _plan->batch_column_name(idx); };

      auto const d_conjs = flatten_duckdb_and(*_duckdb_filter_expression);
      std::vector<std::unique_ptr<sirius::ast::node>> s_conjs(d_conjs.size());
      std::vector<bool> handled(d_conjs.size(), false);
      for (std::size_t i = 0; i < d_conjs.size(); ++i) {
        s_conjs[i] = sirius::ast::from_duckdb(*d_conjs[i]);
        if (!s_conjs[i]) {
          state->spec.non_cudf_conjuncts_complete = false;
          handled[i]                              = true;
        }
      }

      if (sm_on) {
        for (std::size_t i = 0; i < s_conjs.size(); ++i) {
          if (handled[i]) { continue; }
          auto const b_i = match_varchar_prefix_bound(*s_conjs[i], batch_col_varchar);
          if (!b_i.has_value() || !std::get<1>(*b_i)) { continue; }
          for (std::size_t j = 0; j < s_conjs.size(); ++j) {
            if (i == j || handled[j]) { continue; }
            auto const b_j = match_varchar_prefix_bound(*s_conjs[j], batch_col_varchar);
            if (!b_j.has_value() || std::get<1>(*b_j) || std::get<0>(*b_j) != std::get<0>(*b_i)) { continue; }
            if (!is_exact_prefix_range_pair(std::get<2>(*b_i), std::get<2>(*b_j))) { continue; }
            auto const cname = batch_col_name(std::get<0>(*b_i));
            std::vector<std::string> const one{std::get<2>(*b_i)};
            auto ivs = detail::try_compile_csd_any_of_intervals(one, true, false, false);
            if (cname.has_value() && ivs.has_value() && !has_str_col(*cname)) {
              state->spec.string_predicates.push_back({*cname, std::move(*ivs)});
              handled[i] = true;
              handled[j] = true;
            }
            break;
          }
        }
        for (std::size_t i = 0; i < s_conjs.size(); ++i) {
          if (handled[i]) { continue; }
          if (auto sp = try_compile_ast_string_conjunct(*s_conjs[i], batch_col_name, batch_col_varchar);
              sp.has_value() && !has_str_col(sp->column_name)) {
            state->spec.string_predicates.push_back(std::move(*sp));
            handled[i] = true;
          }
        }
      }

      gpu_expression_translator probe_tr(stream, mr);
      std::vector<std::unique_ptr<sirius::ast::node>> cudf_nodes;
      for (std::size_t i = 0; i < s_conjs.size(); ++i) {
        if (handled[i]) { continue; }
        if (probe_tr.translate_expression_with_names(*s_conjs[i], batch_resolver).has_value()) {
          cudf_nodes.push_back(std::move(s_conjs[i]));
        } else {
          state->spec.non_cudf_conjuncts_complete = false;
        }
      }
      if (!cudf_nodes.empty()) {
        std::unique_ptr<sirius::ast::node> combined;
        if (cudf_nodes.size() == 1u) {
          combined = std::move(cudf_nodes.front());
        } else {
          combined = std::make_unique<sirius::ast::node>(
            sirius::ast::conjunction{sirius::ast::conjunction::kind::op_and, std::move(cudf_nodes)});
        }
        gpu_expression_translator final_tr(stream, mr);
        state->cudf_ast = final_tr.translate_expression_with_names(*combined, batch_resolver);
        if (state->cudf_ast.has_value()) {
          state->spec.cudf_filter = &state->cudf_ast->back();
        } else {
          state->spec.non_cudf_conjuncts_complete = false;
        }
      }
    }

    // 2. Lower static optional table filters (`_optional_primary_filter_expression`, bound in P-space `bind.names`).
    if (_optional_primary_filter_expression) {
      auto prim_col_name = [this](std::size_t p_idx) -> std::optional<std::string> {
        if (p_idx >= _info->names.size()) { return std::nullopt; }
        return _info->names[p_idx];
      };
      auto prim_col_varchar = [this](std::size_t p_idx) -> bool {
        return p_idx < _info->returned_types.size() && _info->returned_types[p_idx].id() == sirius::type_id::VARCHAR;
      };
      auto prim_resolver = [this](duckdb::idx_t p_idx) -> std::string { return _info->names.at(p_idx); };

      auto const opt_d = flatten_duckdb_and(*_optional_primary_filter_expression);
      gpu_expression_translator probe_tr(stream, mr);
      std::vector<std::unique_ptr<sirius::ast::node>> opt_cudf_nodes;
      for (auto const* dc : opt_d) {
        auto sc = sirius::ast::from_duckdb(*dc);
        if (!sc) { continue; }
        if (sm_on) {
          if (auto sp = try_compile_ast_string_conjunct(*sc, prim_col_name, prim_col_varchar);
              sp.has_value() && !has_str_col(sp->column_name)) {
            state->spec.string_predicates.push_back(std::move(*sp));
            continue;
          }
        }
        if (probe_tr.translate_expression_with_names(*sc, prim_resolver).has_value()) {
          opt_cudf_nodes.push_back(std::move(sc));
        }
      }
      if (!opt_cudf_nodes.empty()) {
        std::unique_ptr<sirius::ast::node> combined;
        if (opt_cudf_nodes.size() == 1u) {
          combined = std::move(opt_cudf_nodes.front());
        } else {
          combined = std::make_unique<sirius::ast::node>(
            sirius::ast::conjunction{sirius::ast::conjunction::kind::op_and, std::move(opt_cudf_nodes)});
        }
        gpu_expression_translator opt_tr(stream, mr);
        state->optional_ast = opt_tr.translate_expression_with_names(*combined, prim_resolver);
        if (state->optional_ast.has_value()) {
          state->spec.optional_cudf_filter = &state->optional_ast->back();
        }
      }
    }

    // 3. Append safe parent `FILTER` string hints (`Q22` `substring(c_phone, 1, 2) IN (...)`).
    if (sm_on) {
      for (auto const& hint : _parent_filter_string_hints) {
        if (!has_str_col(hint.column_name)) { state->spec.string_predicates.push_back(hint); }
      }
    }

    cudaStreamSynchronize(stream.get());
    _csd_native_filter_state = std::move(state);
  });
  return _csd_native_filter_state ? &_csd_native_filter_state->spec : nullptr;
}

bool parquet_gpu_ingestible::native_csd_needs_residual() const noexcept
{
  if (_csd_native_filter_state && _csd_native_filter_state->spec.has_precompiled_fpga_plan) {
    return _csd_native_filter_state->spec.precompiled_needs_residual;
  }
  return _has_virtual_filter || !_null_prune_predicates.empty() ||
         (_csd_native_filter_state && !_csd_native_filter_state->spec.non_cudf_conjuncts_complete);
}

std::shared_ptr<late_mat::csd_table_origin const> parquet_gpu_ingestible::build_csd_table_origin() const
{
  if (_file_paths.empty()) { return nullptr; }
  if (csd_fpga_enabled()) {
    if (_csd_file_metadatas.size() != _file_paths.size() || _csd_original_schemas.size() != _file_paths.size()) {
      return nullptr;
    }
  } else {
    // Drop-in LM Pass 2 delegates to `espresso::cudf_io::read_parquet_by_rowids(file_paths, ...)` and only needs
    // `_csd_original_schemas.front()` for the NOT-NULL schema eligibility check at deferral install time.
    if (_csd_original_schemas.empty()) { return nullptr; }
  }
  if (_plan->has_partitions() || _plan->has_user_virtual_columns() || _plan->output_layout.empty()) {
    return nullptr;
  }
  auto const table_name =
    std::filesystem::path(_file_paths.front()).parent_path().filename().string();
  bool const needs_residual = csd_native_enabled() && native_csd_needs_residual();
  if (csd_fpga_enabled() && needs_residual) {
    return nullptr;
  }
  if (!csd_fpga_enabled() && !filter_is_ast_pushdown_complete()) {
    return nullptr;
  }

  auto origin              = std::make_shared<late_mat::csd_table_origin>();
  origin->table_name       = table_name;
  origin->file_paths       = _file_paths;
  origin->file_metadatas   = _csd_file_metadatas;
  origin->original_schemas = _csd_original_schemas;
  origin->column_names.reserve(_plan->output_layout.size());
  for (auto const& entry : _plan->output_layout) {
    if (entry.source != scan_plan::output_entry::DATA || entry.idx >= _plan->data_columns.size()) {
      return nullptr;
    }
    origin->column_names.push_back(_plan->data_columns[entry.idx].name);
  }
  return origin;
}

//===----------------------------------------------------------------------===//
// split-provider interface
//===----------------------------------------------------------------------===//
bool parquet_gpu_ingestible::has_processed_all_metadata() const
{
  return _next_file_idx.load(std::memory_order_relaxed) >= _file_paths.size();
}

std::function<std::unique_ptr<op::scan::scan_info>()> parquet_gpu_ingestible::next_split_provider(
  io::ioctx_resolver resolve)
{
  if (!resolve) { throw std::runtime_error("parquet_gpu_ingestible: no scan_manager is wired."); }
  auto const idx = _next_file_idx.fetch_add(1, std::memory_order_relaxed);
  if (idx >= _file_paths.size()) { return nullptr; }  // lost the race for the final file

  if (csd_ki3_gpu_footer_enabled()) {
    return [this, idx]() -> std::unique_ptr<scan_info> {
      ensure_ki3_files_planned();
      return std::move(_ki3_planned_files.at(idx));
    };
  }

  // Route each file to its own backend (s3:// -> rest, local -> uring/kvikio) so a
  // mixed-scheme scan opens every file on the right ioctx.  One metadata-scan task
  // per file; row-group chunking and file bundling happen downstream in
  // parquet_batch_coalescer.
  auto const& file_path = _file_paths[idx];
  // The resolver returns a valid ioctx or throws if no backend supports the path.
  return [this, file_path, idx, resolve = std::move(resolve)]() -> std::unique_ptr<scan_info> {
    auto io_ctx = resolve(file_path);
    try {
      return build_file_scan_info(file_path, idx, io_ctx);
    } catch (unsupported_physical_input const&) {
      throw;
    } catch (transparent::classified_execution_error const&) {
      throw;
    } catch (duckdb::IOException const& error) {
      throw transparent::classified_execution_error(transparent::late_failure_cause::reader_io,
                                                    error.what());
    } catch (io::credential_error const& error) {
      throw transparent::classified_execution_error(transparent::late_failure_cause::reader_io,
                                                    error.what());
    } catch (std::system_error const& error) {
      throw transparent::classified_execution_error(transparent::late_failure_cause::reader_io,
                                                    error.what());
    } catch (cudf::logic_error const& error) {
      throw transparent::classified_execution_error(transparent::late_failure_cause::reader_io,
                                                    error.what());
    } catch (duckdb::InterruptException const&) {
      throw;
    } catch (std::bad_alloc const&) {
      throw;
    }
  };
}

void parquet_gpu_ingestible::ensure_ki3_files_planned()
{
  std::call_once(_ki3_planned_once, [this] {
    try {
      if (_file_paths.empty()) { return; }
      nvtx_scoped_range const plan_range{"sirius::metadata::ki3_gpu_plan_files"};

      auto const table_name =
        std::filesystem::path(_file_paths.front()).parent_path().filename().string();
      csd_native_filter_spec* native_spec = csd_native_enabled() ? ensure_native_csd_filter_prepared() : nullptr;
      bool const gpu_string_filter = csd_native_enabled() && native_csd_needs_residual();
      std::vector<std::string> target_cols;
      if (gpu_string_filter || _plan->output_layout.empty()) {
        target_cols = _plan->data_column_names();
      } else {
        target_cols.reserve(_plan->output_layout.size());
        for (auto const& entry : _plan->output_layout) {
          if (entry.source == scan_plan::output_entry::DATA) {
            target_cols.push_back(_plan->data_columns.at(entry.idx).name);
          }
        }
      }

      auto const null_preds = collect_csd_null_predicates();
      auto planned          = csd_ki3_plan_table_files(_file_paths, target_cols, null_preds, native_spec);
      std::size_t const nfiles = planned.size();
      _ki3_planned_files.resize(nfiles);
      _csd_file_metadatas.resize(nfiles);
      _csd_original_schemas.resize(nfiles);
      std::uint64_t total_rows = 0;
      for (std::size_t idx = 0; idx < nfiles; ++idx) {
        total_rows += static_cast<std::uint64_t>(planned[idx].file_metadata->num_rows);
        _csd_file_metadatas[idx]   = planned[idx].file_metadata;
        _csd_original_schemas[idx] = planned[idx].original_schema;
      }

      auto finalize_one = [&](std::size_t idx) {
        auto const& fp = _file_paths[idx];
        if (_info->profiles->counters) {
          _info->profiles->counters->parquet_phase(fp, true);
          _info->profiles->counters->parquet_metadata(fp, false);
        }
        auto& pf = planned[idx];
        parquet_encryption_evidence const encryption{false, false, true};
        _ki3_planned_files[idx] = finalize_file_scan_info(fp,
                                                          idx,
                                                          /*sirius_ds=*/nullptr,
                                                          std::move(pf.file_metadata),
                                                          std::move(pf.original_schema),
                                                          /*arrow_schema=*/std::string{},
                                                          pf.original_logical_annotations,
                                                          encryption,
                                                          pf.footer_byte_len,
                                                          std::move(pf.retained_row_groups));
      };

      if (nfiles < 16u) {
        for (std::size_t idx = 0; idx < nfiles; ++idx) { finalize_one(idx); }
      } else {
        std::size_t const hw_threads  = std::max<std::size_t>(1u, std::thread::hardware_concurrency());
        std::size_t const num_workers = std::min<std::size_t>({nfiles / 4u, std::size_t{32}, hw_threads});
        std::atomic<std::size_t> next_idx{0};
        std::mutex err_mutex;
        std::exception_ptr first_err;
        std::vector<std::thread> workers;
        workers.reserve(num_workers);
        for (std::size_t w = 0; w < num_workers; ++w) {
          workers.emplace_back([&]() {
            ::espresso::espresso_scan_cpu_scope const worker_cpu_scope{};
            for (;;) {
              std::size_t const idx = next_idx.fetch_add(1u, std::memory_order_relaxed);
              if (idx >= nfiles) { break; }
              try {
                finalize_one(idx);
              } catch (...) {
                std::lock_guard const lk(err_mutex);
                if (!first_err) { first_err = std::current_exception(); }
                next_idx.store(nfiles, std::memory_order_relaxed);
                break;
              }
            }
          });
        }
        for (auto& t : workers) { t.join(); }
        if (first_err) { std::rethrow_exception(first_err); }
      }
      _csd_total_table_rows = total_rows;
    } catch (...) {
      _ki3_plan_error = std::current_exception();
    }
  });
  if (_ki3_plan_error) { std::rethrow_exception(_ki3_plan_error); }
}

//===----------------------------------------------------------------------===//
// build_file_scan_info — per-file footer read + row-group pruning
//===----------------------------------------------------------------------===//
std::unique_ptr<scan_info> parquet_gpu_ingestible::build_file_scan_info(
  std::string const& file_path, std::size_t file_index, std::shared_ptr<io::ioctx> const& io_ctx)
{
  ::espresso::espresso_scan_cpu_scope const cpu_scope{};
  ::espresso::espresso_stage_scope const meta_scope{::espresso::espresso_stage::metadata};
  if (_execution_completion && _execution_completion->injections &&
      _execution_completion->injections->hold_footer_index == file_index + 1) {
    _execution_completion->hold_footer_for_testing(file_index + 1);
  }
  if (_info->profiles->counters) _info->profiles->counters->parquet_phase(file_path, true);

  // Resolve the file to a sirius_datasource (own io backend, prefetch cache and
  // cached metadata). The parquet_footer_probe hint collapses the S3 footer read
  // to one suffix-range GET that resolves the size and stashes the footer, so
  // cuDF's footer reads are served locally (no HEAD, no separate trailer/body
  // GETs). Fall back to a plain cudf datasource only for local paths no sirius
  // backend claims.
  // Probe only when the footer will probably be read: once the metadata store
  // holds a parsed footer for this path, a suffix GET would most likely download
  // bytes nothing consumes, and the open only needs the size; the exact
  // generation lookup below decides reuse. Mirrors describe_parquet.
  bool const footer_cached = io_ctx->metadata_store().has_path(file_path);
  auto sirius_ds           = io_ctx->open_datasource(
    file_path, footer_cached ? io::open_hint::generic : io::open_hint::parquet_footer_probe);
  if (!sirius_ds && has_uri_scheme(file_path)) {
    throw std::runtime_error("[parquet_gpu_ingestible] no backend supports path: " + file_path);
  }

  auto opts = *_reader_options;

  // Obtain footer metadata — from the datasource's cached parquet_metadata when
  // present, else by fetching and parsing the footer.
  std::shared_ptr<cudf::io::parquet::FileMetaData const> file_metadata;
  parquet_encryption_evidence encryption;
  std::shared_ptr<parquet_metadata> resolved_metadata;
  std::size_t footer_len = 0;
  try {
    // The carrier projection is only known to match after parsing this footer.
    bool cache_hit = false;
    resolved_metadata =
      resolve_parquet_metadata(*sirius_ds,
                               _info->contract_id,
                               file_path,
                               _plan->carrier_batch_index ? *_natural_reader_options : opts,
                               &cache_hit);
    if (_info->profiles->counters)
      _info->profiles->counters->parquet_metadata(file_path, cache_hit);
    file_metadata = resolved_metadata->file_metadata();
    encryption    = resolved_metadata->encryption_evidence;
    footer_len    = resolved_metadata->footer_byte_len();
  } catch (unsupported_physical_input const& error) {
    if (_info->profiles->counters && !_info->physical_schema)
      _info->profiles->counters->record(error.reason);
    throw;
  } catch (duckdb::IOException const&) {
    throw;
  } catch (io::credential_error const&) {
    throw;
  } catch (std::system_error const&) {
    throw;
  } catch (duckdb::InterruptException const&) {
    throw;
  } catch (std::bad_alloc const&) {
    throw;
  } catch (std::logic_error const&) {
    throw;
  } catch (std::exception const& error) {
    if (_info->physical_schema && !_info->physical_schema->fields.empty()) {
      if (_info->profiles->counters)
        _info->profiles->counters->record(verdict_reason::iceberg_schema_footers_unreadable);
      throw unsupported_physical_input(
        _info->contract_id,
        file_path,
        verdict_reason::iceberg_schema_footers_unreadable,
        "iceberg_scan declines the GPU scan path: the iceberg schema probe could not read this "
        "table's data-file footers (" +
          std::string(error.what()) +
          "), so the files could not be proven to carry the table's current schema");
    }
    throw;
  }
  return finalize_file_scan_info(file_path,
                                 file_index,
                                 std::move(sirius_ds),
                                 std::move(file_metadata),
                                 resolved_metadata->original_schema,
                                 resolved_metadata->arrow_schema,
                                 resolved_metadata->original_logical_annotations,
                                 encryption,
                                 footer_len,
                                 std::nullopt);
}

std::unique_ptr<scan_info> parquet_gpu_ingestible::finalize_file_scan_info(
  std::string const& file_path,
  std::size_t file_index,
  std::shared_ptr<io::sirius_datasource> sirius_ds,
  std::shared_ptr<cudf::io::parquet::FileMetaData const> file_metadata,
  std::vector<uint8_t> original_schema,
  std::string arrow_schema,
  std::span<uint8_t const> original_logical_annotations,
  parquet_encryption_evidence encryption,
  std::size_t footer_len,
  std::optional<std::vector<cudf::size_type>> prepruned_row_groups)
{
  auto stream = cudf::get_default_stream();
  auto opts   = *_reader_options;
  // Everything after the footer up to the return plans this file's row groups:
  // schema checks, filter translation, statistics pruning (cuDF
  // filter_row_groups_with_stats, which runs GPU kernels) and size estimates.
  nvtx_scoped_range const plan_range{"sirius::metadata::plan_row_groups"};
  // Mutate a private descriptor, never the published metadata store or file.
  if (!_info->injections.synthetic_parquet_codec.empty()) {
    auto copy = std::make_shared<cudf::io::parquet::FileMetaData>(*file_metadata);
    for (auto& group : copy->row_groups) {
      for (auto& column : group.columns)
        column.meta_data.codec = cudf::io::parquet::Compression::LZO;
      if (_info->injections.synthetic_parquet_codec == "LZO:first_row_group") break;
    }
    file_metadata = std::move(copy);
  }
  if (_info->injections.strip_encryption_evidence) encryption = {};
  auto const& metadata = *file_metadata;
  std::unordered_map<std::string, std::vector<std::size_t>> leaves_by_name;
  if (!metadata.row_groups.empty()) {
    auto const& columns = metadata.row_groups.front().columns;
    for (std::size_t leaf = 0; leaf < columns.size(); ++leaf) {
      auto const& path = columns[leaf].meta_data.path_in_schema;
      if (!path.empty()) leaves_by_name[path.front()].push_back(leaf);
    }
  }
  auto leaves_for = [&](std::string const& name) -> std::vector<std::size_t> const& {
    static std::vector<std::size_t> const empty;
    auto found = leaves_by_name.find(name);
    return found == leaves_by_name.end() ? empty : found->second;
  };
  validation_set schema_validation;
  if (_info->physical_schema) {
    auto checked = check_iceberg_file_schema(metadata,
                                             *_info->physical_schema,
                                             file_path,
                                             original_logical_annotations);
    if (!checked.approved) {
      if (_info->profiles->counters) _info->profiles->counters->record(checked.reason);
      throw unsupported_physical_input(_info->contract_id, file_path, checked.reason, checked.text);
    }
    schema_validation = checked.validation;
  }
  // An encrypted ColumnMetaData is opaque: names/statistics needed to resolve
  // the working set are absent. The store already retained the raw evidence;
  // refuse this prerequisite without misreporting an absent projection column.
  if (encryption.columns_encrypted &&
      std::any_of(metadata.row_groups.begin(), metadata.row_groups.end(), [](auto const& group) {
        return std::any_of(group.columns.begin(), group.columns.end(), [](auto const& column) {
          return column.meta_data.path_in_schema.empty();
        });
      })) {
    if (_info->profiles->counters)
      _info->profiles->counters->record(verdict_reason::parquet_encrypted);
    throw unsupported_physical_input(
      _info->contract_id,
      file_path,
      verdict_reason::parquet_encrypted,
      "Encrypted Parquet column metadata is not GPU-decodable: " + file_path);
  }

  // The carrier is chosen from the bind schema; a file that lacks it (schema
  // evolution) or has no row groups to resolve it against reads its natural
  // batch.
  bool const carrier_unavailable =
    _plan->carrier_batch_index.has_value() &&
    leaves_for(_plan->data_columns[*_plan->carrier_batch_index].name).empty();
  if (carrier_unavailable) { opts = *_natural_reader_options; }
  bool const file_projected = _plan->is_projected() && !carrier_unavailable;

  effective_reader_projection effective;
  effective.natural_read = !file_projected;
  for (std::size_t d = 0; d < _plan->data_columns.size(); ++d) {
    auto const& column = _plan->data_columns[d];
    effective.names.push_back(column.name);
    effective.bound_types.push_back(
      _info->bound_types.empty() ? sirius::to_duckdb(_info->returned_types.at(column.primary_idx))
                                 : _info->bound_types.at(column.primary_idx));
    effective.projected.push_back(static_cast<uint32_t>(d));
  }
  auto physical_contract        = _info->physical_contract;
  physical_contract.contract_id = _info->contract_id;
  physical_contract.profiles    = _info->profiles;

  // Statistics are typed by the predicate's bound input. Check those types
  // before handing statistics to cuDF; checking only retained groups would let
  // a mismatched predicate incorrectly prune the very group that must refuse.
  std::set<std::size_t> pruning_columns;
  std::function<void(duckdb::Expression const&)> collect = [&](auto const& expression) {
    if (expression.GetExpressionClass() == duckdb::ExpressionClass::BOUND_REF) {
      pruning_columns.insert(expression.template Cast<duckdb::BoundReferenceExpression>().Index());
    }
    duckdb::ExpressionIterator::EnumerateChildren(expression, collect);
  };
  if (_static_pushdown_expression) collect(*_static_pushdown_expression);
  for (auto const& predicate : _null_prune_predicates)
    pruning_columns.insert(predicate.batch_index);
  if (!pruning_columns.empty() && !metadata.row_groups.empty()) {
    auto schema = sirius::io::parquet_helpers::extract_schema(
      metadata, true, original_logical_annotations);
    for (auto d : pruning_columns) {
      if (d >= effective.names.size()) continue;  // virtual predicate, never footer-pruned
      auto found = std::find(schema.names.begin(), schema.names.end(), effective.names[d]);
      if (found == schema.names.end() ||
          schema.types[std::distance(schema.names.begin(), found)] != effective.bound_types[d]) {
        if (_info->profiles->counters)
          _info->profiles->counters->record(verdict_reason::parquet_type_unqualified, 1);
        throw unsupported_physical_input(
          _info->contract_id,
          file_path,
          verdict_reason::parquet_type_unqualified,
          "Parquet pruning column '" + effective.names[d] + "' has unqualified type drift");
      }
    }
  }

  // FLBA-decimal pushdown probe: cudf's row-group stats filter cannot compare a
  // fixed_point_scalar AST literal against FLBA / BYTE_ARRAY decimal stats, so
  // reader-side pushdown is disabled when such a decimal is among the columns
  // this scan reads (the filter still applies post-decode).
  bool const restrict_to_scanned = file_projected;
  std::unordered_set<std::string> scanned_column_names;
  if (restrict_to_scanned) {
    auto const names = _plan->data_column_names();
    scanned_column_names.insert(names.begin(), names.end());
  }
  bool stats_filter_unsafe = false;
  for (auto const& elem : metadata.schema) {
    if (restrict_to_scanned && !scanned_column_names.contains(elem.name)) { continue; }
    bool const is_decimal = (elem.converted_type.has_value() &&
                             *elem.converted_type == cudf::io::parquet::ConvertedType::DECIMAL) ||
                            (elem.logical_type.has_value() &&
                             elem.logical_type->type == cudf::io::parquet::LogicalType::DECIMAL);
    if (!is_decimal) { continue; }
    if (elem.type == cudf::io::parquet::Type::FIXED_LEN_BYTE_ARRAY ||
        elem.type == cudf::io::parquet::Type::BYTE_ARRAY) {
      stats_filter_unsafe = true;
      break;
    }
  }
  bool const disable_filter_pushdown = _plan->has_user_virtual_columns() || stats_filter_unsafe;

  // Translate the filter for reader-side row-group pruning unless disabled or already GPU-pruned
  // by Key Idea 3 (`prepruned_row_groups`).
  std::optional<gpu_expression_translator::translated_expression> ast_expression = std::nullopt;
  if (!prepruned_row_groups.has_value() && _static_pushdown_expression && !stats_filter_unsafe) {
    auto name_resolver = [this](duckdb::idx_t ref_index) -> std::string {
      return _plan->batch_column_name(ref_index);
    };
    gpu_expression_translator translator(stream, cudf::get_current_device_resource_ref());
    auto sirius_filter_ast = sirius::ast::from_duckdb(*_static_pushdown_expression);
    D_ASSERT(sirius_filter_ast != nullptr);
    ast_expression = translator.translate_expression_with_names(*sirius_filter_ast, name_resolver);
    if (ast_expression) { opts.set_filter(ast_expression->back()); }
  }

  // Per-file leaf-column selection for byte accounting. Pure-filter columns are
  // part of the decode working set but not the projected-column estimate.

  // DuckDB schema types (P-space), indexed by scan_plan::data_column::primary_idx.
  // Used below to estimate the decoded (GPU-resident) byte size of each projected
  // column when partitioning row groups into batches — see rg_contribution.
  auto const& returned_types   = _info->returned_types;
  auto const data_column_names = _plan->data_column_names();
  // A file read without its carrier keeps every file column. rg_contribution
  // uses bind-type widths for known, non-partition top-level columns and
  // metadata estimates for the rest; a partition name's bind type is the
  // partition's, not the file column's.
  std::unordered_map<std::string, std::size_t> primary_by_name;
  if (carrier_unavailable) {
    for (std::size_t p = 0; p < _info->names.size() && p < returned_types.size(); ++p) {
      if (_plan->partition_primary_indices.count(p) > 0) { continue; }
      primary_by_name.emplace(_info->names[p], p);
    }
  }
  std::vector<std::size_t> selected_chunk_indices;
  // Parallel to selected_chunk_indices: the decoded (GPU) byte width of each
  // selected leaf chunk's column, or 0 for VARCHAR / nested / unknown types
  // (which fall back to the parquet encoded-uncompressed size in rg_contribution).
  std::vector<std::size_t> selected_chunk_decoded_width;
  std::unordered_set<std::size_t> pure_filter_chunk_indices;
  if (file_projected) {
    auto const filter_only_positions = _plan->filter_only_batch_positions();
    bool const has_data_output = std::ranges::any_of(_plan->columns.data_roles, [](auto role) {
      return role == scan_column_layout::data_role::OUTPUT;
    });
    selected_chunk_indices.reserve(data_column_names.size());
    selected_chunk_decoded_width.reserve(data_column_names.size());
    for (std::size_t k = 0; k < data_column_names.size(); ++k) {
      auto const& leaves = leaves_for(data_column_names[k]);
      if (leaves.empty()) {
        if (_info->profiles->counters)
          _info->profiles->counters->record(verdict_reason::parquet_type_unqualified);
        throw unsupported_physical_input(_info->contract_id,
                                         file_path,
                                         verdict_reason::parquet_type_unqualified,
                                         "[parquet_gpu_ingestible] Projected column '" +
                                           data_column_names[k] +
                                           "' not found in parquet file: " + file_path);
      }
      // Decoded byte width for this data column: fixed-width types use their
      // cuDF decoded width; VARCHAR (fixed_width_byte_size()==0) and nested
      // types (which throw) get 0, signalling rg_contribution to fall back to
      // the encoded-uncompressed byte size.
      std::size_t decoded_width = 0;
      if (k < _plan->data_columns.size()) {
        auto const primary_idx = _plan->data_columns[k].primary_idx;
        if (primary_idx < returned_types.size()) {
          try {
            decoded_width = returned_types[primary_idx].fixed_width_byte_size();
          } catch (...) {
            decoded_width = 0;  // VARCHAR/LIST/STRUCT/etc — fall back to encoded size
          }
        }
      }
      // When no data column is projected, use the decoded columns as a nonzero
      // history basis. This covers count-style and partition-only outputs.
      bool const is_pure_filter = has_data_output && filter_only_positions.count(k);
      for (auto const leaf : leaves) {
        selected_chunk_indices.push_back(leaf);
        selected_chunk_decoded_width.push_back(decoded_width);
        if (is_pure_filter) { pure_filter_chunk_indices.insert(leaf); }
      }
    }
  }

  std::vector<cudf::size_type> row_group_indices;
  if (prepruned_row_groups.has_value()) {
    row_group_indices = std::move(*prepruned_row_groups);
  } else {
    // espresso row_groups_total: every footer row group, once per file of this scan
    // (this metadata scan runs once per file).
    ::espresso::add_count(::espresso::event_counter::row_groups_total, metadata.row_groups.size());
    hybrid_scan_reader reader(metadata, opts);
    row_group_indices = reader.all_row_groups(opts);
    // Virtual columns are not available to the reader, but physical footer pruning is.
    if (ast_expression) {
      auto const rgs_before = row_group_indices.size();
      row_group_indices     = reader.filter_row_groups_with_stats(row_group_indices, opts, stream);
      SIRIUS_LOG_DEBUG("[parquet_gpu_ingestible] Row group pruning {}: {} -> {} row group(s)",
                       file_path,
                       rgs_before,
                       row_group_indices.size());
    }

    // Prune from null_count for the conjuncts cuDF could not take. `IS NULL`
    // excludes a row group whose column has no nulls; `IS NOT NULL` excludes one
    // that is entirely null. Both are exact, so this loses no matching rows.
    //
    // null_count is optional in the parquet spec — an absent value means unknown,
    // never zero, so the row group is kept.
    if (!_null_prune_predicates.empty() && !row_group_indices.empty()) {
      struct resolved_predicate {
        std::size_t chunk_index;
        bool expects_null;
      };
      std::vector<resolved_predicate> resolved;
      resolved.reserve(_null_prune_predicates.size());
      for (auto const& pred : _null_prune_predicates) {
        auto const batch_index = static_cast<std::size_t>(pred.batch_index);
        if (batch_index >= _plan->data_columns.size()) { continue; }
        auto const primary_idx = _plan->data_columns[batch_index].primary_idx;
        if (primary_idx >= _info->returned_types.size()) { continue; }
        auto const& column_type = _info->returned_types[primary_idx];
        if (column_type.id() == sirius::type_id::LIST || column_type.id() == sirius::type_id::ARRAY ||
            column_type.id() == sirius::type_id::STRUCT) {
          continue;
        }

        auto const& leaves = leaves_for(_plan->batch_column_name(pred.batch_index));
        if (leaves.size() != 1) { continue; }
        auto const chunk_index = leaves.front();
        auto const& first_rg   = metadata.row_groups.front();
        if (chunk_index >= first_rg.columns.size() ||
            first_rg.columns[chunk_index].meta_data.path_in_schema.size() != 1) {
          continue;
        }
        resolved.push_back({chunk_index, pred.expects_null});
      }

      if (!resolved.empty()) {
        auto const rgs_before = row_group_indices.size();
        auto kept             = decltype(row_group_indices){};
        kept.reserve(row_group_indices.size());
        for (auto const rg_idx : row_group_indices) {
          auto const& rg_meta = metadata.row_groups[static_cast<std::size_t>(rg_idx)];
          bool keep           = true;
          for (auto const& pred : resolved) {
            if (pred.chunk_index >= rg_meta.columns.size()) { continue; }
            auto const& null_count =
              rg_meta.columns[pred.chunk_index].meta_data.statistics.null_count;
            if (!null_count.has_value()) { continue; }
            bool const provably_empty =
              pred.expects_null ? (*null_count == 0) : (*null_count == rg_meta.num_rows);
            if (provably_empty) {
              keep = false;
              break;
            }
          }
          if (keep) { kept.push_back(rg_idx); }
        }
        row_group_indices = std::move(kept);
        if (row_group_indices.size() != rgs_before) {
          SIRIUS_LOG_DEBUG(
            "[parquet_gpu_ingestible] null_count row group pruning {}: {} -> {} row group(s)",
            file_path,
            rgs_before,
            row_group_indices.size());
        }
      }
    }
  }

  std::vector<std::size_t> retained(row_group_indices.begin(), row_group_indices.end());
  auto profile = check_parquet_split_profile(metadata,
                                             encryption,
                                             physical_contract,
                                             effective,
                                             retained,
                                             _info->semantic_columns,
                                             original_logical_annotations);
  if (_info->profiles->counters)
    _info->profiles->counters->record(profile.reason, profile.type_mismatches);
  profile.validation |= schema_validation;
  if (!profile.approved)
    throw unsupported_physical_input(_info->contract_id, file_path, profile.reason, profile.text);

  // Hive partition values for this file, in scan_plan::partition_columns order.
  // Each split synthesizes one scalar-backed column per entry, so every row of
  // the file also pays their width on top of the decoded batch.
  std::vector<std::string> partition_values;
  std::size_t partition_row_bytes = 0;
  if (!_plan->partition_columns.empty()) {
    partition_values.reserve(_plan->partition_columns.size());
    auto parsed = duckdb::HivePartitioning::Parse(file_path);
    for (auto const& pc : _plan->partition_columns) {
      auto it = parsed.find(pc.name);
      partition_values.push_back(it != parsed.end() ? it->second : std::string{});
      partition_row_bytes +=
        pc.type.is_fixed_width()
          ? pc.type.fixed_width_byte_size()
          : duckdb::HivePartitioning::Unescape(partition_values.back()).size() +
              sizeof(cudf::size_type);
    }
  }

  struct row_group_size_estimate {
    std::size_t output_bytes         = 0;
    std::size_t decode_working_bytes = 0;
    std::size_t compressed_bytes     = 0;
  };

  // Estimate the decoded output and full decode working set for one row group.
  auto rg_contribution = [&](cudf::io::parquet::RowGroup const& row_group) {
    row_group_size_estimate estimate;
    auto const row_count = static_cast<std::size_t>(row_group.num_rows);
    auto add_chunk       = [&](cudf::io::parquet::ColumnChunk const& chunk,
                         bool is_pure_filter,
                         std::size_t decoded_width) {
      auto const& column_metadata = chunk.meta_data;
      std::size_t decoded_bytes   = 0;
      if (decoded_width > 0) {
        // Fixed-width column: row_count x decoded width, plus a validity mask.
        decoded_bytes = row_count * decoded_width + row_count / 8;
      } else {
        // VARCHAR / nested / unknown. Dictionary/RLE encoding can make the
        // encoded chunk many times smaller than its decoded char buffer, so
        // prefer SizeStatistics::unencoded_byte_array_data_bytes (the exact
        // decoded BYTE_ARRAY size) when the writer recorded it, else fall back
        // to the encoded-uncompressed size (under-counts dictionary data).
        std::size_t const char_bytes =
          (column_metadata.size_statistics &&
           column_metadata.size_statistics->unencoded_byte_array_data_bytes)
                  ? static_cast<std::size_t>(
                *column_metadata.size_statistics->unencoded_byte_array_data_bytes)
                  : static_cast<std::size_t>(column_metadata.total_uncompressed_size);
        // Plus the cuDF string column's offsets (one int32 per row) and validity.
        decoded_bytes = char_bytes + row_count * sizeof(std::uint32_t) + row_count / 8;
      }
      estimate.decode_working_bytes += decoded_bytes;
      if (!is_pure_filter) { estimate.output_bytes += decoded_bytes; }
      estimate.compressed_bytes += static_cast<std::size_t>(column_metadata.total_compressed_size);
    };
    if (file_projected) {
      for (std::size_t i = 0; i < selected_chunk_indices.size(); ++i) {
        auto const chunk_idx = selected_chunk_indices[i];
        add_chunk(row_group.columns[chunk_idx],
                  pure_filter_chunk_indices.contains(chunk_idx),
                  selected_chunk_decoded_width[i]);
      }
    } else if (carrier_unavailable) {
      for (auto const& chunk : row_group.columns) {
        std::size_t decoded_width = 0;
        auto const& path          = chunk.meta_data.path_in_schema;
        if (path.size() == 1) {
          auto const it = primary_by_name.find(path.front());
          if (it != primary_by_name.end()) {
            try {
              decoded_width = returned_types[it->second].fixed_width_byte_size();
            } catch (...) {
              decoded_width = 0;
            }
          }
        }
        add_chunk(chunk, /*is_pure_filter=*/false, decoded_width);
      }
    } else if (returned_types.size() == row_group.columns.size()) {
      // Unprojected (identity) scan: the reader materializes every file column
      // in order, so column ci aligns 1:1 with returned_types[ci]. Estimate
      // decoded bytes per column the same way as the projected path — fixed
      // widths from the type, VARCHAR/nested falling back to encoded size.
      for (std::size_t ci = 0; ci < row_group.columns.size(); ++ci) {
        std::size_t decoded_width = 0;
        try {
          decoded_width = returned_types[ci].fixed_width_byte_size();
        } catch (...) {
          decoded_width = 0;
        }
        add_chunk(row_group.columns[ci], /*is_pure_filter=*/false, decoded_width);
      }
    } else {
      // Column count does not match returned_types (cannot safely align types to
      // chunks): keep the original parquet encoded-uncompressed sizing.
      for (auto const& chunk : row_group.columns) {
        auto const uncompressed = static_cast<std::size_t>(chunk.meta_data.total_uncompressed_size);
        estimate.output_bytes += uncompressed;
        estimate.decode_working_bytes += uncompressed;
        estimate.compressed_bytes +=
          static_cast<std::size_t>(chunk.meta_data.total_compressed_size);
      }
    }
    auto const partition_bytes = row_count * partition_row_bytes;
    estimate.output_bytes += partition_bytes;
    estimate.decode_working_bytes += partition_bytes;
    for (auto const& virtual_column : _plan->virtual_columns) {
      std::size_t bytes         = 0;
      std::size_t working_bytes = 0;
      if (virtual_column.kind == scan_plan::parquet_virtual_column_kind::FILENAME) {
        auto const filename = estimate_filename_column_size(row_count, file_path.size());
        bytes               = filename.output_bytes;
        working_bytes       = filename.working_bytes;
      } else {
        bytes         = memory::saturating_mul(row_count, sizeof(std::uint64_t));
        working_bytes = bytes;
      }
      estimate.decode_working_bytes =
        memory::saturating_add(estimate.decode_working_bytes, working_bytes);
      bool const appears_in_output = std::any_of(
        _plan->output_layout.begin(), _plan->output_layout.end(), [&](auto const& entry) {
          return entry.source == scan_plan::output_entry::DATA &&
                 entry.idx == virtual_column.materialized_idx;
        });
      if (appears_in_output) {
        estimate.output_bytes = memory::saturating_add(estimate.output_bytes, bytes);
      }
    }
    return estimate;
  };

  // On ClickBench `hits`, isolate files with non-dictionary BYTE_ARRAY chunks (`hits-00002`, `hits-00054`) into their
  // own coalesced splits so every split keeps uniform compact vs per-chunk-raw mode per projected column.
  if (csd_fpga_enabled() && !metadata.row_groups.empty() &&
      std::filesystem::path(file_path).parent_path().filename() == "hits") {
    auto const& cols = metadata.row_groups.front().columns;
    for (std::size_t c = 0; c < cols.size(); ++c) {
      auto const& cm = cols[c].meta_data;
      if (cm.type != cudf::io::parquet::Type::BYTE_ARRAY) { continue; }
      bool const has_dict =
        cm.dictionary_page_offset > 0 ||
        std::any_of(cm.encodings.begin(), cm.encodings.end(), [](cudf::io::parquet::Encoding enc) {
          return enc == cudf::io::parquet::Encoding::RLE_DICTIONARY ||
                 enc == cudf::io::parquet::Encoding::PLAIN_DICTIONARY;
        });
      if (!has_dict) { arrow_schema += "|rawba=" + std::to_string(c); }
    }
  }

  auto out                     = std::make_unique<parquet_file_scan_info>();
  out->file_metadata           = file_metadata;
  out->original_schema         = std::move(original_schema);
  out->arrow_schema            = std::move(arrow_schema);
  out->file_path               = file_path;
  out->file_index              = file_index;
  out->datasource              = std::move(sirius_ds);
  out->reader_options          = carrier_unavailable ? _natural_reader_options : _reader_options;
  out->carrier_unavailable     = carrier_unavailable;
  out->disable_filter_pushdown = disable_filter_pushdown;
  out->row_groups.reserve(row_group_indices.size());
  for (auto const rg_idx : row_group_indices) {
    auto const estimate = rg_contribution(metadata.row_groups[rg_idx]);
    out->row_groups.push_back({rg_idx,
                               estimate.output_bytes,
                               estimate.decode_working_bytes,
                               estimate.compressed_bytes,
                               metadata.row_groups[rg_idx].num_rows});
  }

  out->partition_values = std::move(partition_values);
  auto input_identity   = file_path + "|footer=" + std::to_string(footer_len);
  if (_info->read_views && _info->contract_id != 0) {
    auto const& entry = _info->read_views->entry(_info->contract_id);
    if (auto const& evidence = entry.physical_evidence) {
      std::call_once(_evidence_index_once, [this] {
        _evidence_index_by_file = make_read_view_evidence_index(_file_paths);
      });
      auto const evidence_index =
        _evidence_index_by_file.empty() ? file_index : _evidence_index_by_file[file_index];
      if (evidence_index >= evidence->size.size() ||
          evidence_index >= evidence->last_modified.size() ||
          evidence_index >= evidence->size_present.size() ||
          evidence_index >= evidence->last_modified_present.size() ||
          evidence_index >= evidence->etag.size()) {
        throw std::logic_error(
          "physical read-view evidence does not match the bound file inventory");
      }
      if (evidence->size_present[evidence_index]) {
        input_identity += "|size=" + std::to_string(evidence->size[evidence_index]);
      }
      if (evidence->last_modified_present[evidence_index]) {
        input_identity +=
          "|last_modified=" + std::to_string(evidence->last_modified[evidence_index]);
      }
      if (!evidence->etag[evidence_index].empty()) {
        input_identity += "|etag=" + evidence->etag[evidence_index];
      }
    }
  }
  out->set_contract_payload(
    _info->contract_id,
    {{_info->contract_id, 0, std::move(input_identity), profile.profile, profile.validation}},
    {{file_metadata,
      out->datasource,
      std::nullopt,
      _info->profiles,
      std::make_shared<parquet_input_approval const>(
        parquet_input_approval{footer_len, std::move(retained)})}});

  return out;
}

//===----------------------------------------------------------------------===//
// materialize_table — ports read_table_from_metadata
//===----------------------------------------------------------------------===//
std::unique_ptr<cudf::table> parquet_gpu_ingestible::append_virtual_columns(
  std::unique_ptr<cudf::table> decoded,
  cudf::io::parquet_reader_options const& reader_options,
  std::string const& file_path,
  std::size_t file_index,
  std::int64_t file_row_offset,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr) const
{
  if (_plan->carrier_batch_index && !reader_options.get_column_names().has_value()) {
    auto const rows = decoded->num_rows();
    decoded.reset();
    cudf::numeric_scalar<int8_t> value(0, true, stream, mr);
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(cudf::make_column_from_scalar(value, rows, stream, mr));
    decoded = std::make_unique<cudf::table>(std::move(columns));
  }
  return append_parquet_virtual_columns(
    std::move(decoded), *_plan, file_path, file_index, file_row_offset, stream, mr);
}

/// Whether gathering output DATA positions preserves the position contract expected by
/// assemble_scan_output. Virtual and duplicate layouts need the complete M-space table; a simple
/// layout is safe only when its gathered DATA columns retain the same leading positions.
bool parquet_gpu_ingestible::can_project_during_filter() const noexcept
{
  if (_plan->has_user_virtual_columns()) { return false; }
  std::size_t gathered_position = 0;
  for (auto const& entry : _plan->output_layout) {
    if (entry.source != scan_plan::output_entry::DATA) { continue; }
    if (entry.idx != gathered_position) { return false; }
    ++gathered_position;
  }
  return true;
}

filtered_table parquet_gpu_ingestible::materialize_metadata_to_table(
  op::scan::scan_info const& info,
  const cucascade::memory::memory_space& mem_space,
  ::cuda::stream_ref stream,
  bool like_swar_fastpath,
  std::shared_ptr<const like_multiliteral_cache> like_cache)
{
  auto const& split = static_cast<parquet_split_info const&>(info);
  // All-pruned fallback split (parquet_batch_coalescer::flush): every slice
  // carries zero row groups.
  // Don't express that via set_row_groups — the meaning of an empty per-source
  // vector has flipped between cudf versions ("all row groups" vs "none").
  // Instead bound the read to zero rows against the footer metadata alone:
  // cudf builds the schema-correct empty table without touching data pages,
  // and it flows through the normal filter / partition / projection assembly
  // below.
  bool const all_slices_pruned =
    !split.rg_slices.empty() &&
    std::all_of(split.rg_slices.begin(), split.rg_slices.end(), [](row_group_slice const& s) {
      return s.row_group_indices.empty();
    });
  auto opts = *split.reader_options;
  if (all_slices_pruned) { opts.set_num_rows(0); }

  // Key Idea 1 / 2 / 3: decode, filter, and project on the SmartSSD FPGAs. Also handles the all-pruned zero-row
  // fallback split directly without opening a host datasource (Key Idea 3 has `slice.datasource == nullptr`).
  if (csd_fpga_enabled()) {
    rmm::device_async_resource_ref mr_ref(mem_space.get_default_allocator());
    std::vector<parquet_source> sources;
    sources.reserve(split.rg_slices.size());
    for (auto const& slice : split.rg_slices) {
      sources.push_back(parquet_source{slice.datasource,
                                       slice.file_metadata,
                                       slice.row_group_indices,
                                       slice.original_schema,
                                       slice.file_path,
                                       static_cast<std::uint32_t>(slice.file_index)});
      if (!all_slices_pruned && _info->profiles->counters) {
        _info->profiles->counters->reader_call(slice.file_path);
      }
    }
    auto const table_name =
      std::filesystem::path(split.rg_slices.front().file_path).parent_path().filename().string();
    csd_native_filter_spec* native_spec = csd_native_enabled() ? ensure_native_csd_filter_prepared() : nullptr;
    if (native_spec != nullptr && !native_spec->has_precompiled_fpga_plan && !sources.empty() &&
        sources.front().metadata) {
      csd_precompile_native_filter_from_footer(*sources.front().metadata, collect_csd_null_predicates(), *native_spec);
    }
    bool gpu_string_filter = csd_native_enabled() && native_csd_needs_residual();

    std::vector<std::string> target_cols;
    if (gpu_string_filter) {
      target_cols = _plan->data_column_names();
    } else if (!_plan->output_layout.empty()) {
      target_cols.reserve(_plan->output_layout.size());
      for (auto const& entry : _plan->output_layout) {
        if (entry.source == scan_plan::output_entry::DATA) {
          target_cols.push_back(_plan->data_columns.at(entry.idx).name);
        }
      }
    }
    bool split_needs_residual = false;
    auto table = materialize_csd_fpga(sources,
                                      target_cols,
                                      stream,
                                      mr_ref,
                                      gpu_string_filter ? nullptr : _csd_deferred_output,
                                      native_spec,
                                      &split_needs_residual);
    gpu_string_filter = gpu_string_filter || split_needs_residual;
    if (!all_slices_pruned) {
      for (auto const& slice : split.rg_slices) {
        if (_info->profiles->counters) {
          _info->profiles->counters->parquet_phase(slice.file_path, false);
        }
      }
    }
    auto const state = gpu_string_filter ? op::scan::filter_state::UNFILTERED
                                         : op::scan::filter_state::ROW_FILTERED_AND_PROJECTED;
    return op::scan::filtered_table{owning_table_view{std::move(table)}, state};
  }
  // Per-task AST translation for reader-side row-group + row pushdown. set_filter
  // is gated on translation success AND on the per-batch disable_filter_pushdown
  // flag (set when the FLBA-decimal probe failed). When pushdown does not engage
  // — disabled, translation fails, or the split is the all-pruned zero-row
  // fallback (zero rows need no reader filter; skipping keeps GPU AST
  // translation off that path) — the row filter is left for
  // post_filter_and_project to apply post-decode. The translated cuDF AST
  // (`ast_expression`) must outlive read_parquet; the borrowed Sirius AST and
  // the translator are only needed during translation.
  std::optional<gpu_expression_translator::translated_expression> ast_expression = std::nullopt;
  std::optional<gpu_expression_translator::translated_expression> dynamic_ast_expression =
    std::nullopt;
  cudf::ast::expression const* reader_filter_root = nullptr;
  sirius::op::dynamic_filter_snapshot dynamic_snapshot;

  // Null-free conjuncts only; the dynamic-filter block below is unaffected.
  if (_reader_pushdown_expression && !split.disable_filter_pushdown && !all_slices_pruned) {
    auto sirius_filter_ast = sirius::ast::from_duckdb(*_reader_pushdown_expression);
    D_ASSERT(sirius_filter_ast != nullptr);
    auto name_resolver = [plan = split.plan](duckdb::idx_t ref_index) -> std::string {
      return plan->batch_column_name(ref_index);
    };
    gpu_expression_translator translator(stream, cudf::get_current_device_resource_ref());
    ast_expression = translator.translate_expression_with_names(*sirius_filter_ast, name_resolver);
    if (ast_expression) { reader_filter_root = &ast_expression->back(); }
  }

  if (!split.disable_filter_pushdown && _sirius_dynamic_filters &&
      _sirius_dynamic_filters->has_filters()) {
    dynamic_snapshot = _sirius_dynamic_filters->snapshot();
    if (ast_expression) {
      reader_filter_root = merge_dynamic_filters_into_ast(ast_expression->tree,
                                                          reader_filter_root,
                                                          dynamic_snapshot,
                                                          *split.plan,
                                                          mem_space.get_device_id());
    } else {
      dynamic_ast_expression.emplace();
      reader_filter_root = merge_dynamic_filters_into_ast(dynamic_ast_expression->tree,
                                                          /*existing_root=*/nullptr,
                                                          dynamic_snapshot,
                                                          *split.plan,
                                                          mem_space.get_device_id());
      if (!reader_filter_root) { dynamic_ast_expression.reset(); }
    }
  }

  if (reader_filter_root) { opts.set_filter(*reader_filter_root); }

  rmm::device_async_resource_ref mr_ref(mem_space.get_default_allocator());

  // Zero-catalog AST-driven Pass 1 for CSD Late Materialization (`ESPRESSO_CSD_ENABLE=1` + `ESPRESSO_CSD_LATE_MAT=1`
  // without legacy `ESPRESSO_CSD_FPGA` catalog bypass): compiles `reader_filter_root` directly via `espresso::cudf_io::
  // read_parquet_with_csd_rowids` in `LD_PRELOAD`ed `libcudf.so` and splices hardware `UINT64` rowids.
  if (csd_late_mat_enabled() && _csd_deferred_output != nullptr && !_csd_deferred_output->empty() &&
      !_plan->has_partitions() && !_plan->has_user_virtual_columns() && !_plan->output_layout.empty()) {
    std::vector<parquet_source> sources;
    sources.reserve(split.rg_slices.size());
    for (auto const& slice : split.rg_slices) {
      sources.push_back(parquet_source{slice.datasource,
                                       slice.file_metadata,
                                       slice.row_group_indices,
                                       slice.original_schema,
                                       slice.file_path,
                                       static_cast<std::uint32_t>(slice.file_index)});
      if (!all_slices_pruned && _info->profiles->counters) {
        _info->profiles->counters->reader_call(slice.file_path);
      }
    }
    std::vector<std::string> target_cols;
    target_cols.reserve(_plan->output_layout.size());
    for (auto const& entry : _plan->output_layout) {
      if (entry.source == scan_plan::output_entry::DATA) {
        target_cols.push_back(_plan->data_columns.at(entry.idx).name);
      }
    }
    auto deferred_table = materialize_csd_ast_pass1_with_rowids(
      sources, target_cols, _csd_deferred_output, reader_filter_root, stream, mr_ref);
    if (!all_slices_pruned && _info->profiles->counters) {
      for (auto const& slice : split.rg_slices) {
        _info->profiles->counters->parquet_phase(slice.file_path, false);
      }
    }
    return op::scan::filtered_table{owning_table_view{std::move(deferred_table)},
                                    op::scan::filter_state::ROW_FILTERED_AND_PROJECTED};
  }

  std::unique_ptr<cudf::table> table;
  if (_plan->has_user_virtual_columns() && !all_slices_pruned) {
    // Preserve provenance without relying on multi-source output order.
    auto const layout     = build_batch_layout(split);
    std::size_t run_index = 0;
    std::vector<std::unique_ptr<cudf::table>> pieces;
    for (auto const& slice : split.rg_slices) {
      for (auto const rg_index : slice.row_group_indices) {
        auto const& run = layout.at(run_index++);
        std::vector<std::unique_ptr<cudf::io::datasource>> one_source;
        one_source.push_back(slice.datasource ? cudf::io::datasource::create(slice.datasource.get())
                                              : cudf::io::datasource::create(slice.file_path));
        std::vector<cudf::io::parquet::FileMetaData> one_metadata{*slice.file_metadata};
        auto one_opts = *split.reader_options;
        one_opts.set_row_groups({{rg_index}});
        if (_info->profiles->counters) _info->profiles->counters->reader_call(slice.file_path);
        if (reader_filter_root) { one_opts.set_filter(*reader_filter_root); }
        auto [decoded, metadata] = cudf::io::read_parquet(
          std::move(one_source), std::move(one_metadata), one_opts, stream, mr_ref);
        if (_info->profiles->counters)
          _info->profiles->counters->parquet_phase(slice.file_path, false);
        if (decoded->num_rows() != run.num_rows) {
          throw sirius::internal_exception(
            "parquet virtual scan: decoded row count does not match footer");
        }
        pieces.push_back(append_virtual_columns(std::move(decoded),
                                                *split.reader_options,
                                                run.data_file_path,
                                                run.file_index,
                                                run.file_row_offset,
                                                stream,
                                                mr_ref));
      }
    }
    if (run_index != layout.size()) {
      throw sirius::internal_exception(
        "parquet virtual scan: provenance layout does not match selected row groups");
    }
    if (pieces.empty()) {
      throw sirius::internal_exception(
        "parquet virtual scan: non-pruned split produced no row-group pieces");
    }
    if (pieces.size() == 1) {
      table = std::move(pieces.front());
    } else {
      std::vector<cudf::table_view> views;
      views.reserve(pieces.size());
      for (auto const& piece : pieces) {
        views.push_back(piece->view());
      }
      table = cudf::concatenate(views, stream, mr_ref);
    }
  } else {
    // materialize_parquet picks the route: a bulk hybrid scan (hybrid_scan_reader
    // for one file, hybrid_scan_multifile for several) when every slice's backend
    // prefers it, otherwise read_parquet.  Both routes apply `opts`' row filter
    // identically, so `reader_applied_full_filter` below stays route-independent.
    // The all-pruned split is left to read_parquet: it has no row groups to
    // enumerate, and set_num_rows(0) already builds the schema-correct empty
    // table without touching a data page.
    std::vector<parquet_source> sources;
    sources.reserve(split.rg_slices.size());
    for (auto const& slice : split.rg_slices) {
      sources.push_back(
        parquet_source{slice.datasource, slice.file_metadata, slice.row_group_indices, slice.original_schema});
    }
    if (!all_slices_pruned && _info->profiles->counters)
      for (auto const& slice : split.rg_slices)
        _info->profiles->counters->reader_call(slice.file_path);
    bool const bulk = !all_slices_pruned && prefers_bulk_materialize(sources, opts);
    if (bulk) {
      table = materialize_parquet(
        sources, opts, split.column_chunk_byte_ranges(), stream, mr_ref, &_page_indexes);
    } else {
      std::vector<std::unique_ptr<cudf::io::datasource>> cudf_sources;
      std::vector<cudf::io::parquet::FileMetaData> metadatas;
      std::vector<std::vector<cudf::size_type>> rg_per_src;
      cudf_sources.reserve(split.rg_slices.size());
      metadatas.reserve(split.rg_slices.size());
      rg_per_src.reserve(split.rg_slices.size());
      for (auto const& slice : split.rg_slices) {
        cudf_sources.push_back(slice.datasource
                                 ? cudf::io::datasource::create(slice.datasource.get())
                                 : cudf::io::datasource::create(slice.file_path));
        metadatas.push_back(*slice.file_metadata);
        rg_per_src.push_back(slice.row_group_indices);
      }
      // The general route reads as it decodes, so it needs the row-group selection
      // on the options; the hybrid readers take it as a call argument instead.
      if (!all_slices_pruned) { opts.set_row_groups(std::move(rg_per_src)); }
      table = std::move(
        cudf::io::read_parquet(std::move(cudf_sources), std::move(metadatas), opts, stream, mr_ref)
          .tbl);
    }
    if (_plan->has_user_virtual_columns()) {
      auto const& slice = split.rg_slices.front();
      table             = append_virtual_columns(std::move(table),
                                     *split.reader_options,
                                     slice.file_path,
                                     slice.file_index,
                                     0,
                                     stream,
                                     mr_ref);
    }
    if (!all_slices_pruned && _info->profiles->counters)
      for (auto const& slice : split.rg_slices)
        _info->profiles->counters->parquet_phase(slice.file_path, false);
  }

  // Hive-partition scans assemble inline here: partition_values are per-split
  // (carried on parquet_split_info) and do not travel to the pipeline-shared
  // post_filter info. Apply the row filter first when pushdown did not, then
  // inject the partition columns and project to the output layout, so the
  // result is fully ROW_FILTERED_AND_PROJECTED and post_filter_and_project is
  // skipped. `sirius_filter_ast` must outlive `exec` — the evaluator borrows it.

  // The reader discharged the row filter only if it pushed the WHOLE predicate.
  // After a partial push the dropped conjuncts still have to be applied below.
  bool const reader_applied_full_filter =
    ast_expression.has_value() && _reader_pushdown_is_complete;

  if (_plan->has_partitions()) {
    owning_table_view view{std::move(table)};
    if (!reader_applied_full_filter && _duckdb_filter_expression) {
      auto sirius_filter_ast = sirius::ast::from_duckdb(*_duckdb_filter_expression);
      sirius::expression_evaluator exec(sirius_filter_ast.get(),
                                        mr_ref,
                                        stream,
                                        strategy_from_config(),
                                        sirius::expression_evaluator::default_min_ast_size,
                                        like_swar_fastpath,
                                        like_cache);
      auto const data_positions = output_data_positions(*_plan);
      bool const project_output = !data_positions.empty() && can_project_during_filter();
      view = project_output ? owning_table_view{exec.select(view.view(), data_positions)}
                            : owning_table_view{exec.select(view.view())};
    }
    auto assembled = assemble_scan_output(*_plan, std::move(view), split.partition_values, stream);
    return op::scan::filtered_table{std::move(assembled),
                                    op::scan::filter_state::ROW_FILTERED_AND_PROJECTED};
  }

  auto const state = reader_applied_full_filter ? op::scan::filter_state::ROW_FILTERED
                                                : op::scan::filter_state::UNFILTERED;
  return op::scan::filtered_table{owning_table_view{std::move(table)}, state};
}

//===----------------------------------------------------------------------===//
// post_filter_and_project — post-decode filter + non-partition projection
//===----------------------------------------------------------------------===//
// Hive-partition scans are fully assembled in materialize_table (it owns the
// per-split partition values) and return ROW_FILTERED_AND_PROJECTED, so they
// never reach here. This path therefore only applies a pending row filter and a
// non-partition projection; partition injection is unreachable.

namespace {

/// Positions of `width` minus `elided`, ascending. Empty when nothing would be
/// left: a zero-column table carries no row count, and the rowid needs one.
std::vector<std::size_t> kept_positions(std::size_t width, std::span<std::size_t const> elided)
{
  if (elided.empty() || elided.size() >= width) { return {}; }
  std::vector<std::size_t> kept;
  kept.reserve(width - elided.size());
  for (std::size_t pos = 0; pos < width; ++pos) {
    if (std::find(elided.begin(), elided.end(), pos) == elided.end()) { kept.push_back(pos); }
  }
  return kept;
}

}  // namespace

std::unique_ptr<cudf::table> parquet_gpu_ingestible::post_filter_and_project(
  filtered_table&& input,
  ::cucascade::memory::memory_space const& mem_space,
  ::cuda::stream_ref stream,
  bool like_swar_fastpath,
  std::shared_ptr<const like_multiliteral_cache> like_cache,
  std::unique_ptr<cudf::column>* survivors,
  std::span<std::size_t const> elided)
{
  rmm::device_async_resource_ref mr_ref(mem_space.get_default_allocator());

  // Apply the row filter post-decode when materialization did not — reader-side
  // pushdown was disabled (FLBA-decimal file) or AST translation failed. A
  // ROW_FILTERED / ROW_FILTERED_AND_PROJECTED state means the reader already
  // applied it. `sirius_filter_ast` must outlive `exec` — the evaluator only
  // borrows the AST.
  if (input.state != filter_state::ROW_FILTERED &&
      input.state != filter_state::ROW_FILTERED_AND_PROJECTED && !_residual.empty()) {
    // The decoder may have answered some pure-filter columns for this batch.
    // Where it also APPLIED those answers, the surviving rows already satisfy
    // the conjunct and it leaves the residual entirely; where it only answered
    // them, the conjunct becomes a reference to the BOOL8 rather than a
    // re-comparison. The residual owns the per-conjunct forms and must outlive
    // `exec`, which only borrows the AST.
    auto sirius_filter_ast = _residual.against(input.predicate_columns, input.predicates_enforced);
    if (sirius_filter_ast) {
      sirius::expression_evaluator exec(sirius_filter_ast.get(),
                                        mr_ref,
                                        stream,
                                        strategy_from_config(),
                                        sirius::expression_evaluator::default_min_ast_size,
                                        like_swar_fastpath,
                                        std::move(like_cache));
      std::unique_ptr<cudf::table> filtered;
      auto const data_positions = output_data_positions(*_plan);
      bool const project_output = !data_positions.empty() && can_project_during_filter();
      if (survivors != nullptr && input.table.view().num_columns() > 0) {
        // A deferral rides on this batch: it needs to know WHICH rows survived,
        // because its rowid addresses the pinned chunk and the batch no longer
        // holds that chunk's rows in order.
        if (project_output) {
          filtered = exec.select_with_survivors(input.table.view(), data_positions, *survivors);
        } else {
          std::vector<cudf::size_type> identity(
            static_cast<std::size_t>(input.table.view().num_columns()));
          std::iota(identity.begin(), identity.end(), cudf::size_type{0});
          filtered = exec.select_with_survivors(input.table.view(), identity, *survivors);
        }
      } else {
        filtered = project_output ? exec.select(input.table.view(), data_positions)
                                  : exec.select(input.table.view());
      }
      // The select only enqueued its reads; record before the reassignment drops the read lock.
      input.table.record_reader_event(stream);
      input = filtered_table{owning_table_view{std::move(filtered)}, filter_state::ROW_FILTERED};
      SIRIUS_LOG_DEBUG(
        "[parquet_gpu_ingestible::post_filter_and_project] Applied the residual filter "
        "post-decode.");
    } else {
      // Nothing left to evaluate: the decode enforced every conjunct of this
      // scan's filter, so these rows are already the answer. NOT "no filtering
      // needed" — the rows were filtered, just not here.
      input.state = filter_state::ROW_FILTERED;
      SIRIUS_LOG_DEBUG(
        "[parquet_gpu_ingestible::post_filter_and_project] The decode applied every conjunct; "
        "no residual filter to run.");
    }
  }

  // Project / reorder the materialized M-order batch to the plan's output layout.
  // Unique outputs use a non-owning selection; duplicate outputs need copies.
  // No partitions reach this path, so partition_values is unused. The release
  // below moves the surviving column buffers out.
  auto assembled =
    assemble_scan_output(*_plan, std::move(input.table), /*partition_values=*/{}, stream);
  SIRIUS_LOG_DEBUG(
    "[parquet_gpu_ingestible::post_filter_and_project] Assembled scan output to plan layout.");
  if (auto const kept =
        kept_positions(static_cast<std::size_t>(assembled.view().num_columns()), elided);
      !kept.empty()) {
    assembled.select_columns(kept);
  }
  return assembled.release(stream, mr_ref);
}

bool parquet_gpu_ingestible::output_assembly_is_leading_identity() const noexcept
{
  // output_is_leading_prefix means assemble_scan_output only keeps a leading prefix: no partition
  // columns to synthesize and output_layout reads data columns 0..N-1 in order, with any
  // pure-filter columns trailing. (Its other false case, the empty count(*) layout, can never reach
  // the transactional steal: such scans have no carrier targets.)
  return output_is_leading_prefix(*_plan);
}

std::optional<std::size_t> parquet_gpu_ingestible::output_prefix_width() const noexcept
{
  return scan::output_prefix_width(*_plan);
}

//===----------------------------------------------------------------------===//
// materialized_column_order
//===----------------------------------------------------------------------===//
std::vector<std::size_t> parquet_gpu_ingestible::materialized_column_order() const
{
  return _plan->columns.materialized_primary_indices;
}

std::unique_ptr<csd_ingestible_staged_split> parquet_gpu_ingestible::stage_csd_ki3_split(
  scan_info const& info,
  bool allow_device_tier,
  std::optional<rmm::device_async_resource_ref> device_tier_mr)
{
  auto const& split = static_cast<parquet_split_info const&>(info);
  auto out          = std::make_unique<csd_ingestible_staged_split>();
  out->all_slices_pruned =
    !split.rg_slices.empty() &&
    std::all_of(split.rg_slices.begin(), split.rg_slices.end(), [](row_group_slice const& s) {
      return s.row_group_indices.empty();
    });

  std::vector<parquet_source> sources;
  sources.reserve(split.rg_slices.size());
  out->slice_paths.reserve(split.rg_slices.size());
  for (auto const& slice : split.rg_slices) {
    sources.push_back(parquet_source{slice.datasource,
                                     slice.file_metadata,
                                     slice.row_group_indices,
                                     slice.original_schema,
                                     slice.file_path,
                                     static_cast<std::uint32_t>(slice.file_index)});
    out->slice_paths.push_back(slice.file_path);
    if (!out->all_slices_pruned && _info->profiles->counters) {
      _info->profiles->counters->reader_call(slice.file_path);
    }
  }

  auto const table_name = std::filesystem::path(split.rg_slices.front().file_path).parent_path().filename().string();
  csd_native_filter_spec* native_spec = csd_native_enabled() ? ensure_native_csd_filter_prepared() : nullptr;
  if (native_spec != nullptr && !native_spec->has_precompiled_fpga_plan && !sources.empty() &&
      sources.front().metadata) {
    csd_precompile_native_filter_from_footer(*sources.front().metadata, collect_csd_null_predicates(), *native_spec);
  }
  out->gpu_string_filter = csd_native_enabled() && native_csd_needs_residual();
  ::espresso::csd::GpuStageAEvacOptions evac_opts{};
  evac_opts.allow_device_tier = allow_device_tier;
  evac_opts.device_tier_mr    = device_tier_mr;

  std::vector<std::string> target_cols;
  if (out->gpu_string_filter) {
    target_cols = _plan->data_column_names();
  } else if (!_plan->output_layout.empty()) {
    target_cols.reserve(_plan->output_layout.size());
    for (auto const& entry : _plan->output_layout) {
      if (entry.source == scan_plan::output_entry::DATA) {
        target_cols.push_back(_plan->data_columns.at(entry.idx).name);
      }
    }
  }
  out->fpga_staged = stage_csd_fpga_ki3(std::move(sources),
                                        std::move(target_cols),
                                        out->gpu_string_filter ? nullptr : _csd_deferred_output,
                                        evac_opts,
                                        native_spec);
  out->gpu_string_filter = out->gpu_string_filter || out->fpga_staged.needs_residual_gpu_filter;
  return out;
}

op::scan::filtered_table parquet_gpu_ingestible::unpack_staged_csd_ki3_split(
  std::unique_ptr<csd_ingestible_staged_split> staged,
  cucascade::memory::memory_space const& mem_space,
  ::cuda::stream_ref stream,
  bool /*like_swar_fastpath*/,
  std::shared_ptr<const sirius::like_multiliteral_cache> /*like_cache*/,
  std::function<void()> on_slab_released)
{
  rmm::device_async_resource_ref mr_ref(mem_space.get_default_allocator());
  auto table = unpack_csd_fpga_ki3(std::move(staged->fpga_staged), stream, mr_ref);
  if (on_slab_released) { on_slab_released(); }
  if (!staged->all_slices_pruned) {
    for (auto const& path : staged->slice_paths) {
      if (_info->profiles->counters) { _info->profiles->counters->parquet_phase(path, false); }
    }
  }
  auto const state = staged->gpu_string_filter ? op::scan::filter_state::UNFILTERED
                                               : op::scan::filter_state::ROW_FILTERED_AND_PROJECTED;
  return op::scan::filtered_table{owning_table_view{std::move(table)}, state};
}

std::size_t parquet_gpu_ingestible::preunpack_staged_csd_ki3_split(
  csd_ingestible_staged_split& staged,
  cucascade::memory::memory_space const& mem_space,
  ::cuda::stream_ref unpack_stream)
{
  rmm::device_async_resource_ref mr_ref(mem_space.get_default_allocator());
  auto table = unpack_csd_fpga_ki3(std::move(staged.fpga_staged), unpack_stream, mr_ref);
  // Synchronize the producer's dedicated non-blocking stream before returning so:
  //   1. the compact-tile slab has been fully consumed before its memory is returned to the prefetcher pool, and
  //   2. every `cudf::table` buffer is visible on any downstream SQL worker stream without cross-stream races.
  unpack_stream.sync();
  std::size_t const table_bytes = table ? table->alloc_size() : 0u;
  if (!staged.all_slices_pruned && _info->profiles->counters) {
    for (auto const& path : staged.slice_paths) {
      _info->profiles->counters->parquet_phase(path, false);
    }
  }
  auto const state = staged.gpu_string_filter ? op::scan::filter_state::UNFILTERED
                                              : op::scan::filter_state::ROW_FILTERED_AND_PROJECTED;
  staged.preunpacked.emplace(owning_table_view{std::move(table)}, state);
  return table_bytes;
}

}  // namespace sirius::op::scan
