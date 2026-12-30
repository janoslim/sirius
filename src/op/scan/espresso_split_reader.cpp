/** Implementation of espresso_split_reader. */
#include "op/scan/espresso_split_reader.hpp"

#include "expression_evaluator/expression_evaluator.hpp"
#include "expression_evaluator/query_caches.hpp"
#include "flowcsd/espresso_settings.hpp"
#include "log/logging.hpp"
#include "memory/size_arithmetic.hpp"
#include "op/scan/parquet_schema_mapping.hpp"

#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <unordered_set>
#include <utility>

namespace sirius::op::scan {

namespace {

espresso_scan_plan make_plan(parquet_ingestible_table_info const& table,
                             parquet_source_kind source_kind)
{
  if (source_kind != parquet_source_kind::PLAIN_PARQUET) {
    throw std::runtime_error(
      "[espresso_split_reader] The SmartSSD cards read plain Parquet tables only, not Iceberg");
  }
  return make_espresso_scan_plan(table, flowcsd::espresso_cards_accept);
}

/// Two-stage file submission constants: stage 1 submits 32 files (4 per card across 8 cards) so
/// cards start streaming in ~15 ms without overflowing the 16 BAR1 slots; stage 2 submits all
/// remaining waiting files in one batched open on the next worker entry (max 2 submissions total).
constexpr std::size_t INITIAL_SUBMISSION_MAX_FILES = 32;
constexpr std::size_t ALL_REMAINING_FILES          = std::numeric_limits<std::size_t>::max();

/// Zero-copy vs small-batch coalescing thresholds:
/// - When the first `_flow->take` table already holds >= 512K rows or >= 16 MiB (and covers this
///   split's own due row groups), return it directly with 0 GPU `concatenated()` copies.
/// - The first unpack targets the split's planned decode working set, capped at 128 MiB.
/// - Only small post-filter chunks (< 512K rows and < 16 MiB) coalesce across splits up to 64 MiB.
constexpr cudf::size_type MIN_ZERO_COPY_BATCH_ROWS  = 524'288;
constexpr std::size_t MIN_ZERO_COPY_BATCH_BYTES     = std::size_t{16} << 20;
constexpr std::size_t MAX_SINGLE_UNPACK_BATCH_BYTES = std::size_t{128} << 20;
constexpr std::size_t MAX_COALESCED_BATCH_BYTES     = std::size_t{64} << 20;

/// How many row groups a task may hand on per task that has not begun (see
/// espresso_row_group_ledger::defer_remaining_share). One take() returns two to three row groups
/// [reported by Main from the CUPTI trace of job 6986], so a later task takes at most about one
/// take() more than its own share, and never the hundreds that an unbounded hand-over would leave
/// to the last task.
constexpr std::size_t MAX_DEFERRED_ROW_GROUPS_PER_WAITING_SPLIT = 2;

/// Use the coalescer's per-slice estimates. The cards return whole groups in completion order,
/// so this byte target is approximate even when the group count is exact.
std::size_t first_unpack_bytes(espresso_split_share const& share, std::size_t limit)
{
  std::size_t planned_bytes = 0;
  for (auto const& slice : share.slices) {
    planned_bytes = memory::saturating_add(planned_bytes, slice.estimated_decode_working_bytes);
  }
  return planned_bytes == 0 ? limit : std::min(limit, planned_bytes);
}

/// Ratio between FOR tile payload + descriptor bytes and uncompressed delta/dictionary bytes on
/// sorted or locally clustered numeric columns [calibrated on simulated_kernel_18.tsv].
constexpr double TILE_LOCALITY_BYTES_FACTOR = 1.35;

/// The integer stored in a footer statistic of an INT32 or INT64 column, or nullopt if the byte
/// length does not match the physical type.
std::optional<std::int64_t> stored_number(cudf::io::parquet::Type physical_type,
                                          std::vector<std::uint8_t> const& bytes)
{
  if (physical_type == cudf::io::parquet::Type::INT32 && bytes.size() == sizeof(std::int32_t)) {
    std::int32_t number = 0;
    std::memcpy(&number, bytes.data(), sizeof(number));
    return number;
  }
  if (physical_type == cudf::io::parquet::Type::INT64 && bytes.size() == sizeof(std::int64_t)) {
    std::int64_t number = 0;
    std::memcpy(&number, bytes.data(), sizeof(number));
    return number;
  }
  return std::nullopt;
}

/// Bytes that the cards send per surviving value of a column chunk [estimate]. Numbers travel as
/// per-1024-row Frame-of-Reference tiles bounded both by the chunk's min/max span and by local
/// uncompressed page density; text travels in transcoded blocks about as large as the stored ones.
double sent_bytes_per_value(cudf::io::parquet::ColumnChunkMetaData const& chunk)
{
  if (chunk.num_values <= 0) { return 0.0; }
  auto const values = static_cast<double>(chunk.num_values);

  auto const& [smallest, largest] =
    std::tie(chunk.statistics.min_value, chunk.statistics.max_value);
  if (!smallest || !largest) { return static_cast<double>(chunk.total_compressed_size) / values; }

  auto const low  = stored_number(chunk.type, *smallest);
  auto const high = stored_number(chunk.type, *largest);
  if (!low || !high) { return static_cast<double>(chunk.total_compressed_size) / values; }

  auto const range = static_cast<std::uint64_t>(*high) - static_cast<std::uint64_t>(*low);
  double range_bytes = 8.0;
  for (int const bytes : {1, 2, 4}) {
    if (std::bit_width(range) <= 8 * bytes) {
      range_bytes = static_cast<double>(bytes);
      break;
    }
  }
  double const uncompressed_per_value = static_cast<double>(chunk.total_uncompressed_size) / values;
  return std::min(range_bytes, TILE_LOCALITY_BYTES_FACTOR * uncompressed_per_value);
}

/// True if any leaf chunk of @p column_name in @p row_group has nulls or lacks a null_count stat.
/// Matches runtime RowGroupRequestBuilder::add_filters(), which skips IS NOT NULL passes when the
/// footer proves null_count == 0.
bool column_may_contain_nulls(cudf::io::parquet::FileMetaData const& footer,
                              cudf::io::parquet::RowGroup const& row_group,
                              std::string const& column_name)
{
  for (auto const leaf : detail::leaf_indices_for_column(footer, column_name)) {
    auto const& null_count = row_group.columns[leaf].meta_data.statistics.null_count;
    if (!null_count.has_value() || *null_count != 0) { return true; }
  }
  return false;
}

/// Names of all columns that the card actually executes a filter pass on in @p row_group.
std::unordered_set<std::string> collect_active_card_condition_columns(
  cudf::io::parquet::FileMetaData const& footer,
  cudf::io::parquet::RowGroup const& row_group,
  flowcsd::scan_row_conditions const& conditions,
  std::optional<flowcsd::espresso_v1222_probe_filter> const& card_filter)
{
  std::unordered_set<std::string> names;
  for (auto const& range : conditions.number_ranges) {
    names.insert(range.column);
  }
  for (auto const& match : conditions.string_matches) {
    names.insert(match.column);
  }
  if (card_filter) { names.insert(card_filter->probe_column); }
  for (auto const& column : conditions.not_null_columns) {
    if (!names.contains(column) && column_may_contain_nulls(footer, row_group, column)) {
      names.insert(column);
    }
  }
  return names;
}

column_read_profile column_profile_of(cudf::io::parquet::FileMetaData const& footer,
                                      cudf::io::parquet::RowGroup const& row_group,
                                      std::string const& column_name,
                                      bool has_card_condition)
{
  column_read_profile profile{.has_card_condition = has_card_condition};
  for (auto const leaf : detail::leaf_indices_for_column(footer, column_name)) {
    auto const& chunk = row_group.columns[leaf].meta_data;
    profile.compressed_bytes += static_cast<double>(chunk.total_compressed_size);
    profile.uncompressed_bytes += static_cast<double>(chunk.total_uncompressed_size);
    profile.sent_bytes_per_row += sent_bytes_per_value(chunk);
    if (chunk.type == cudf::io::parquet::Type::BYTE_ARRAY) { profile.is_string = true; }
  }
  return profile;
}

/// Physical read profile of the scan from the first row group of @p slice.
scan_read_profile read_profile_of_first_row_group(
  row_group_slice const& slice,
  std::vector<std::string> const& output_columns,
  flowcsd::scan_row_conditions const& conditions,
  std::optional<flowcsd::espresso_v1222_probe_filter> const& card_filter)
{
  auto const& footer    = *slice.file_metadata;
  auto const& row_group = footer.row_groups.at(slice.row_group_indices.front());
  auto const conditioned =
    collect_active_card_condition_columns(footer, row_group, conditions, card_filter);

  scan_read_profile profile{.rows_per_row_group = static_cast<double>(row_group.num_rows)};
  std::unordered_set<std::string> output_set(output_columns.begin(), output_columns.end());

  profile.output_columns.reserve(output_columns.size());
  for (auto const& column : output_columns) {
    profile.output_columns.push_back(
      column_profile_of(footer, row_group, column, conditioned.contains(column)));
  }
  for (auto const& column : conditioned) {
    if (!output_set.contains(column)) {
      profile.condition_only_columns.push_back(column_profile_of(footer, row_group, column, true));
    }
  }
  return profile;
}

std::vector<flowcsd::espresso_v1222_file_slice> to_flow_slices(
  std::vector<ledger_file_slice> const& files)
{
  std::vector<flowcsd::espresso_v1222_file_slice> converted;
  converted.reserve(files.size());
  for (auto const& file : files) {
    converted.push_back({file.file_path, file.row_group_indices});
  }
  return converted;
}

std::vector<std::size_t> column_positions(std::vector<gpu_join_filter> const& filters,
                                          std::vector<std::string> const& columns)
{
  std::vector<std::size_t> positions;
  for (auto const& filter : filters) {
    auto const place = std::ranges::find(columns, filter.column);
    positions.push_back(static_cast<std::size_t>(place - columns.begin()));
  }
  return positions;
}

/// @p parts as one table; null without parts. It is made column by column, and the parts of a
/// column are freed before the next one, because the GPU memory may not hold all rows twice.
std::unique_ptr<cudf::table> concatenated(std::vector<std::unique_ptr<cudf::table>> parts,
                                          ::cuda::stream_ref stream,
                                          rmm::device_async_resource_ref mr)
{
  if (parts.empty()) { return nullptr; }
  if (parts.size() == 1) { return std::move(parts.front()); }

  std::vector<std::vector<std::unique_ptr<cudf::column>>> columns_of_parts;
  for (auto const& part : parts) {
    columns_of_parts.push_back(part->release());
  }
  std::vector<std::unique_ptr<cudf::column>> whole_columns;
  for (std::size_t i = 0; i < columns_of_parts.front().size(); ++i) {
    std::vector<cudf::column_view> views;
    for (auto const& columns : columns_of_parts) {
      views.push_back(columns[i]->view());
    }
    whole_columns.push_back(cudf::concatenate(views, stream, mr));
    for (auto& columns : columns_of_parts) {
      columns[i].reset();
    }
  }
  return std::make_unique<cudf::table>(std::move(whole_columns));
}

[[noreturn]] void fail(std::string const& message)
{
  throw std::runtime_error("[espresso_split_reader] " + message);
}

}  // namespace

std::shared_ptr<espresso_split_share> espresso_waiting_splits::add(
  std::vector<row_group_slice> slices)
{
  auto split    = std::make_shared<espresso_split_share>();
  split->slices = std::move(slices);
  std::lock_guard const lock(_mutex);
  _splits.push_back(split);
  ++_unentered_splits;
  return split;
}

void espresso_waiting_splits::mark_entered(espresso_split_share& share) noexcept
{
  if (share.state.has_entered_turn) { return; }
  share.state.has_entered_turn = true;
  std::lock_guard const lock(_mutex);
  if (_unentered_splits > 0) { --_unentered_splits; }
}

std::size_t espresso_waiting_splits::unentered_count() noexcept
{
  std::lock_guard const lock(_mutex);
  return _unentered_splits;
}

bool espresso_waiting_splits::has_unsubmitted()
{
  std::lock_guard const lock(_mutex);
  std::erase_if(_splits, [](auto const& split) { return split->state.is_submitted; });
  return !_splits.empty();
}

std::vector<std::shared_ptr<espresso_split_share>> espresso_waiting_splits::next_batch(
  std::shared_ptr<espresso_split_share> const& required_first, std::size_t max_files)
{
  std::lock_guard const lock(_mutex);
  std::erase_if(_splits, [](auto const& split) { return split->state.is_submitted; });

  std::vector<std::shared_ptr<espresso_split_share>> batch;
  std::size_t files = 0;
  if (required_first && !required_first->state.is_submitted) {
    batch.push_back(required_first);
    files += required_first->slices.size();
  }
  for (auto const& split : _splits) {
    if (split == required_first) { continue; }
    if (!batch.empty() && files >= max_files) { break; }
    batch.push_back(split);
    files += split->slices.size();
  }
  return batch;
}

struct espresso_split_reader::task_turn {
  std::shared_ptr<espresso_split_share> const& share;
  row_groups_to_read_fn const& row_groups_to_read;
  ::cuda::stream_ref stream;
  rmm::device_async_resource_ref mr;
  int device_id;
};

espresso_split_reader::espresso_split_reader(parquet_ingestible_table_info const& table,
                                             parquet_source_kind source_kind)
  : _plan(make_plan(table, source_kind)),
    _output_columns(output_column_names(_plan.columns)),
    _join_filters(table.sirius_dynamic_filters),
    _split_unpack_bytes(std::min(table.approximate_batch_size, MAX_SINGLE_UNPACK_BATCH_BYTES)),
    _coalesce_batch_bytes(std::min(table.approximate_batch_size, MAX_COALESCED_BATCH_BYTES)),
    _waiting(std::make_shared<espresso_waiting_splits>())
{
}

std::optional<owning_table_view> espresso_split_reader::read(
  std::shared_ptr<espresso_split_share> const& share,
  row_groups_to_read_fn const& row_groups_to_read,
  ::cuda::stream_ref stream,
  cucascade::memory::memory_space const& mem_space,
  bool like_swar_fastpath,
  std::shared_ptr<expression_query_caches const> expression_caches,
  expression_query_policy policy)
{
  ::cuda::mr::device_resource_ref const mr(mem_space.get_default_allocator());

  // Step 1.
  std::vector<std::unique_ptr<cudf::table>> parts;
  {
    std::lock_guard const lock(_turn_mutex);
    parts = take_rows({share, row_groups_to_read, stream, mr, mem_space.get_device_id()});
  }
  if (parts.empty()) { return std::nullopt; }
  owning_table_view rows{concatenated(std::move(parts), stream, mr)};

  // Step 2.
  if (auto const predicate = _plan.kept.against({})) {
    expression_evaluator evaluator(filter_set_predicate{predicate.get()},
                                   mr,
                                   stream,
                                   policy,
                                   expression_evaluator::default_min_ast_size,
                                   like_swar_fastpath,
                                   std::move(expression_caches));
    rows = owning_table_view{evaluator.select(rows.view())};
  }
  return assemble_scan_output(_plan.columns, std::move(rows), /*partition_values=*/{}, stream, mr);
}

//===----------------------------------------------------------------------===//
// The turn of one task
//===----------------------------------------------------------------------===//

/// The row groups for the task of @p now as one or more tables; empty if none is left for it.
std::vector<std::unique_ptr<cudf::table>> espresso_split_reader::take_rows(task_turn const& now)
{
  _waiting->mark_entered(*now.share);
  if (!now.share->state.taken.empty()) { submit_again(now); }

  // The conditions of a flow are fixed when it begins. So the cards get all splits only after the
  // last join filter has come, and after it is known whether the keys of a join are read first.
  bool const filters_are_complete =
    !_join_filters || !_join_filters->has_producers() || _join_filters->snapshot().terminal();
  auto const card_filter = find_card_filter();
  auto const candidates  = filters_to_read_first(card_filter, now.device_id);
  bool const must_count  = !candidates.empty() &&
                          _counter.counts_of(candidates).row_groups < SAMPLE_ROW_GROUPS &&
                          !now.share->slices.empty() &&
                          should_sample_for_two_step(now.share->slices.front(), card_filter, candidates);
  bool const may_submit_all = filters_are_complete && !must_count;
  if (may_submit_all || _flow || now.share->state.is_submitted) {
    return take_share(now, may_submit_all);
  }

  auto const begin = std::chrono::steady_clock::now();
  auto parts       = take_alone(now, candidates);
  if (!filters_are_complete) {
    ++_splits_read_alone;
    _time_alone += std::chrono::steady_clock::now() - begin;
  }
  return parts;
}

/// Reads only the split of the task, in a flow of its own, and counts what the join filters
/// @p candidates keep of it.
std::vector<std::unique_ptr<cudf::table>> espresso_split_reader::take_alone(
  task_turn const& now, std::vector<gpu_join_filter> const& candidates)
{
  std::vector<std::unique_ptr<cudf::table>> parts;
  try {
    parts.push_back(concatenated(take_share(now, /*submits_all=*/false), now.stream, now.mr));
    if (!parts.front()) { parts.clear(); }
    if (!candidates.empty() && !parts.empty()) {
      _counter.add(candidates,
                   count_kept_rows(candidates,
                                   column_positions(candidates, _plan.columns.data_column_names()),
                                   parts.front()->view(),
                                   now.share->state.taken.size(),
                                   now.device_id,
                                   now.stream,
                                   now.mr));
    }
  } catch (...) {
    // The flow holds nothing but this split, so the next attempt begins anew.
    _flow.reset();
    _ledger.reset();
    bool const entered                  = now.share->state.has_entered_turn;
    now.share->state                    = {};
    now.share->state.has_entered_turn   = entered;
    throw;
  }
  return parts;
}

/// Start with the task's settled share. Only a small first table may borrow from later tasks.
/// Submit files in stages so `take()` can drain BAR1 slots before all footers have been read.
std::vector<std::unique_ptr<cudf::table>> espresso_split_reader::take_share(task_turn const& now,
                                                                            bool submits_all)
{
  std::vector<std::unique_ptr<cudf::table>> parts;
  auto& state                     = now.share->state;
  std::size_t bytes               = 0;
  bool first_table_is_small       = false;
  std::size_t const zero_copy_min_bytes =
    std::min(_coalesce_batch_bytes, MIN_ZERO_COPY_BATCH_BYTES);
  bool submitted_starter_this_turn = false;

  while (true) {
    if (submits_all) {
      auto const mode = _ledger.next_submission_mode(
        now.share->state.is_submitted, _waiting->has_unsubmitted(), submitted_starter_this_turn);
      if (mode == submission_mode::INITIAL_BATCH) {
        submit(now, _waiting->next_batch(now.share, INITIAL_SUBMISSION_MAX_FILES));
        submitted_starter_this_turn = true;
      } else if (mode == submission_mode::ALL_REMAINING) {
        submit(now, _waiting->next_batch(now.share, ALL_REMAINING_FILES));
      }
    } else if (!now.share->state.is_submitted) {
      submit(now, {now.share});
    }

    // A retry requeues lost groups and clears taken. Claim once per attempt, even if a take
    // returns no rows. The last task must claim all deferred groups even in a sampling turn.
    bool const first_take = state.taken.empty();
    if (first_take) { _ledger.claim_deferred(state, _waiting->unentered_count()); }

    // An already borrowed share has no first take. A large first table may still owe groups
    // that did not fit in the handover bound; finishing them must not enable borrowing.
    bool const coalescing = first_table_is_small && bytes < _coalesce_batch_bytes;
    auto const at_most    = coalescing ? _ledger.row_groups_left() : state.row_groups_to_take;
    if (at_most == 0) { break; }

    std::size_t unpack_target_bytes = _coalesce_batch_bytes;
    if (first_take) {
      unpack_target_bytes = first_unpack_bytes(*now.share, _split_unpack_bytes);
    } else if (coalescing) {
      unpack_target_bytes -= bytes;
    }
    auto batch = _flow->take(at_most, unpack_target_bytes, now.stream, now.mr);
    _ledger.finish(state, batch.finished_row_groups);
    if (!_no_rows) { _no_rows = cudf::empty_like(batch.rows->view()); }
    if (batch.rows->num_rows() == 0) { continue; }

    bytes += batch.rows->alloc_size();
    if (parts.empty()) {
      bool const enough_rows = batch.rows->num_rows() >= MIN_ZERO_COPY_BATCH_ROWS &&
                               _coalesce_batch_bytes >= MIN_ZERO_COPY_BATCH_BYTES;
      first_table_is_small = bytes < zero_copy_min_bytes && !enough_rows;
      // A solo flow must drain its own share; a shared flow can pass on a bounded remainder
      // to return the first table without a concatenate.
      if (submits_all && !first_table_is_small) {
        _ledger.defer_remaining_share(
          state, _waiting->unentered_count(), MAX_DEFERRED_ROW_GROUPS_PER_WAITING_SPLIT);
      }
    }
    parts.push_back(std::move(batch.rows));
  }
  bool const all_splits_submitted = !submits_all || !_waiting->has_unsubmitted();
  if (_flow && _ledger.row_groups_left() == 0 && all_splits_submitted) { end_flow(); }
  if (parts.empty() && _no_rows) { parts.push_back(cudf::empty_like(_no_rows->view())); }
  return parts;
}

//===----------------------------------------------------------------------===//
// What the cards have, and what they have finished
//===----------------------------------------------------------------------===//

/// Gives the cards the row groups of @p splits, and every split its share.
void espresso_split_reader::submit(task_turn const& now,
                                   std::vector<std::shared_ptr<espresso_split_share>> const& splits)
{
  if (splits.empty()) { return; }
  std::vector<ledger_file_slice> files;
  std::vector<std::size_t> end_of_split;
  for (auto const& split : splits) {
    for (auto const& slice : split->slices) {
      auto const row_groups = now.row_groups_to_read(slice);
      if (!row_groups.empty()) {
        files.push_back({slice.file_path, {row_groups.begin(), row_groups.end()}});
      }
    }
    end_of_split.push_back(files.size());
  }
  auto const row_groups = give_to_cards(now, files);
  std::size_t file      = 0;
  for (std::size_t i = 0; i < splits.size(); ++i) {
    splits[i]->state.row_groups_to_take = 0;
    for (; file < end_of_split[i]; ++file) {
      splits[i]->state.row_groups_to_take += row_groups[file];
    }
    splits[i]->state.is_submitted = true;
  }
}

/// The attempt of the task that took these row groups has failed, and its rows are gone.
void espresso_split_reader::submit_again(task_turn const& now)
{
  auto& state           = now.share->state;
  std::size_t const lost = state.taken.size();
  auto const row_groups = give_to_cards(now, state.taken);
  _ledger.reclaim_failed_attempt(state, row_groups);
  SIRIUS_LOG_INFO(
    "[espresso_split_reader] a task runs again: {} row group(s) are read once more", lost);
}

/// Submits @p files, opening a flow if needed, and records them in `_ledger`. If file opening,
/// page-form inspection, or request validation throws before `ScanFlow::submit` commits, no row
/// groups are added to the run; an allocation failure during initial request dispatch keeps the row
/// groups queued inside the run so a later `take()` dispatches them without a duplicate `submit()`.
std::vector<std::uint32_t> espresso_split_reader::give_to_cards(
  task_turn const& now, std::vector<ledger_file_slice> const& files)
{
  if (files.empty()) { return {}; }

  auto opened     = _flow ? nullptr : flowcsd::open_espresso_v1222_scan(make_request(now), now.mr);
  auto& flow      = opened ? *opened : *_flow;
  auto row_groups = flow.submit(to_flow_slices(files));
  if (opened) { _flow = std::move(opened); }

  _ledger.record_submitted(files, row_groups);
  return row_groups;
}

/// All row groups submitted to `_flow` are finished; close `_flow` while keeping any early-borrowed
/// credit in `_ledger` for tasks whose shares were already consumed.
void espresso_split_reader::end_flow()
{
  if (_splits_read_alone > 0) {
    SIRIUS_LOG_INFO(
      "[espresso_split_reader] {} split(s) were read one by one in {} ms, because a join filter of "
      "the scan was still to come",
      _splits_read_alone,
      std::chrono::duration_cast<std::chrono::milliseconds>(_time_alone).count());
  }
  _flow.reset();
  _ledger.close_flow();
}

//===----------------------------------------------------------------------===//
// What the cards are asked for
//===----------------------------------------------------------------------===//

/// The join filters on the GPU are looked up after the cards' filter, which is published first: so
/// the one over the same keys is always recognized.
flowcsd::espresso_v1222_scan_request espresso_split_reader::make_request(task_turn const& now)
{
  flowcsd::espresso_v1222_scan_request request{
    .projected_columns     = _plan.columns.data_column_names(),
    .row_filter            = {.conditions = _plan.conditions, .join_filter = find_card_filter()},
    .override_output_types = _plan.data_column_physical_types};
  auto const candidates = filters_to_read_first(request.row_filter.join_filter, now.device_id);
  request.key_first     = choose_key_to_read_first(now.share->slices.front(),
                                               request.row_filter.join_filter,
                                               candidates,
                                               _counter.counts_of(candidates),
                                               now.device_id);
  return request;
}

std::optional<flowcsd::espresso_v1222_probe_filter> espresso_split_reader::find_card_filter() const
{
  return flowcsd::find_espresso_join_filter(_join_filters.get(), _output_columns);
}

/// The join filters whose key the cards may send first: all that only the GPU can apply.
std::vector<gpu_join_filter> espresso_split_reader::filters_to_read_first(
  std::optional<flowcsd::espresso_v1222_probe_filter> const& card_filter, int device_id) const
{
  bool const is_on =
    flowcsd::espresso_v1222_filtering_joins() == flowcsd::espresso_filtering_joins::SMALL_AND_LARGE;
  if (!is_on || !_join_filters) { return {}; }
  return join_filters_on_gpu(_join_filters->snapshot(), _output_columns, card_filter, device_id);
}

bool espresso_split_reader::should_sample_for_two_step(
  row_group_slice const& first_slice,
  std::optional<flowcsd::espresso_v1222_probe_filter> const& card_filter,
  std::vector<gpu_join_filter> const& candidates) const
{
  if (first_slice.row_group_indices.empty() || !first_slice.file_metadata) { return false; }
  auto const columns = _plan.columns.data_column_names();
  auto const profile =
    read_profile_of_first_row_group(first_slice, columns, _plan.conditions, card_filter);
  return can_two_step_ever_win(profile, column_positions(candidates, columns));
}

std::optional<flowcsd::espresso_v1222_key_first_read>
espresso_split_reader::choose_key_to_read_first(
  row_group_slice const& first_slice,
  std::optional<flowcsd::espresso_v1222_probe_filter> const& card_filter,
  std::vector<gpu_join_filter> const& candidates,
  join_filter_counts const& counted,
  int device_id) const
{
  auto const columns = _plan.columns.data_column_names();
  auto const profile =
    read_profile_of_first_row_group(first_slice, columns, _plan.conditions, card_filter);
  auto const choice =
    plan_two_step_read(profile, column_positions(candidates, columns), counted);
  if (!choice) { return std::nullopt; }

  auto key_read = read_key_first(candidates[choice->filter_index], device_id);
  std::vector<std::string> extra_names;
  extra_names.reserve(choice->extra_first_columns.size());
  for (std::size_t const index : choice->extra_first_columns) {
    extra_names.push_back(columns[index]);
  }
  key_read.extra_first_columns = std::move(extra_names);
  return key_read;
}

}  // namespace sirius::op::scan
