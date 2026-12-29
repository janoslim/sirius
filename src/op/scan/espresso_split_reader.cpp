/** Implementation of espresso_split_reader. */
#include "op/scan/espresso_split_reader.hpp"

#include "expression_evaluator/expression_evaluator.hpp"
#include "expression_evaluator/query_caches.hpp"
#include "flowcsd/espresso_settings.hpp"
#include "log/logging.hpp"
#include "op/scan/parquet_schema_mapping.hpp"

#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <tuple>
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

/// The number in a footer statistic of an INT32 or INT64 column.
std::int64_t stored_number(std::vector<std::uint8_t> const& bytes)
{
  if (bytes.size() == sizeof(std::int32_t)) {
    std::int32_t number;
    std::memcpy(&number, bytes.data(), sizeof(number));
    return number;
  }
  std::int64_t number;
  std::memcpy(&number, bytes.data(), sizeof(number));
  return number;
}

/// Bytes that the cards send per value of a column chunk [estimate]. They send a number as its
/// distance to a nearby smaller one, so its bytes follow from the range of the values, not from the
/// stored size: a column of 10 million different suppliers can store 0.1 bytes per value, but
/// travels with 4. Text travels in blocks that are about as large as the stored ones.
double sent_bytes_per_value(cudf::io::parquet::ColumnChunkMetaData const& chunk)
{
  auto const& [smallest, largest] =
    std::tie(chunk.statistics.min_value, chunk.statistics.max_value);
  bool const is_number =
    chunk.type == cudf::io::parquet::Type::INT32 || chunk.type == cudf::io::parquet::Type::INT64;
  if (!is_number || !smallest || !largest) {
    return static_cast<double>(chunk.total_compressed_size) / static_cast<double>(chunk.num_values);
  }
  auto const range = static_cast<std::uint64_t>(stored_number(*largest)) -
                     static_cast<std::uint64_t>(stored_number(*smallest));
  for (int const bytes : {1, 2, 4}) {
    if (std::bit_width(range) <= 8 * bytes) { return bytes; }
  }
  return 8;
}

/// Sizes of the output columns @p columns in the first row group of @p slice, which stands for the
/// whole scan.
scan_size size_of_first_row_group(row_group_slice const& slice,
                                  std::vector<std::string> const& columns)
{
  auto const& footer    = *slice.file_metadata;
  auto const& row_group = footer.row_groups.at(slice.row_group_indices.front());
  scan_size size{.rows_per_row_group = static_cast<double>(row_group.num_rows)};
  for (auto const& column : columns) {
    double bytes = 0;
    for (auto const leaf : detail::leaf_indices_for_column(footer, column)) {
      bytes += sent_bytes_per_value(row_group.columns[leaf].meta_data);
    }
    size.bytes_per_row.push_back(bytes);
  }
  return size;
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
  return split;
}

std::vector<std::shared_ptr<espresso_split_share>> espresso_waiting_splits::all()
{
  std::lock_guard const lock(_mutex);
  std::erase_if(_splits, [](auto const& split) { return split->is_submitted; });
  return _splits;
}

struct espresso_split_reader::turn {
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
    _batch_bytes(table.approximate_batch_size),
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
    std::lock_guard const lock(_turn);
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
std::vector<std::unique_ptr<cudf::table>> espresso_split_reader::take_rows(turn const& now)
{
  if (!now.share->taken.empty()) { submit_again(now); }

  // The conditions of a flow are fixed when it begins. So the cards get all splits only after the
  // last join filter has come, and after it is known whether the keys of a join are read first.
  bool const filters_are_complete =
    !_join_filters || !_join_filters->has_producers() || _join_filters->snapshot().terminal();
  auto const candidates = filters_to_read_first(find_card_filter(), now.device_id);
  bool const must_count =
    !candidates.empty() && _counter.counts_of(candidates).row_groups < SAMPLE_ROW_GROUPS;
  bool const may_submit_all = filters_are_complete && !must_count;
  if (may_submit_all || _flow || now.share->is_submitted) {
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
  turn const& now, std::vector<gpu_join_filter> const& candidates)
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
                                   now.share->taken.size(),
                                   now.device_id,
                                   now.stream,
                                   now.mr));
    }
  } catch (...) {
    // The flow holds nothing but this split, so the next attempt begins anew.
    _flow.reset();
    _submitted_files.clear();
    _submitted_row_groups.clear();
    _row_groups_left              = 0;
    now.share->is_submitted       = false;
    now.share->row_groups_to_take = 0;
    now.share->taken.clear();
    throw;
  }
  return parts;
}

/// Takes at least the share of the task, and more until its table is as large as a batch: the cards
/// may leave few rows of a row group. Meanwhile the cards get all splits that exist by now, or else
/// only the one of the task.
std::vector<std::unique_ptr<cudf::table>> espresso_split_reader::take_share(turn const& now,
                                                                            bool submits_all)
{
  std::vector<std::unique_ptr<cudf::table>> parts;
  std::size_t bytes = 0;
  while (true) {
    if (submits_all) {
      submit(now, _waiting->all());
    } else if (!now.share->is_submitted) {
      submit(now, {now.share});
    }
    // What other tasks have taken beyond their share is no longer due from this one.
    auto const taken_by_others = std::min(now.share->row_groups_to_take, _row_groups_taken_early);
    now.share->row_groups_to_take -= taken_by_others;
    _row_groups_taken_early -= taken_by_others;

    bool const is_full = bytes >= _batch_bytes;
    auto const at_most = is_full ? now.share->row_groups_to_take : _row_groups_left;
    if (at_most == 0) { break; }
    auto batch =
      _flow->take(at_most, is_full ? _batch_bytes : _batch_bytes - bytes, now.stream, now.mr);
    finish(*now.share, batch.finished_row_groups);
    if (!_no_rows) { _no_rows = cudf::empty_like(batch.rows->view()); }
    if (batch.rows->num_rows() > 0) {
      bytes += batch.rows->alloc_size();
      parts.push_back(std::move(batch.rows));
    }
  }
  if (_flow && _row_groups_left == 0) { end_flow(); }
  if (parts.empty() && _no_rows) { parts.push_back(cudf::empty_like(_no_rows->view())); }
  return parts;
}

//===----------------------------------------------------------------------===//
// What the cards have, and what they have finished
//===----------------------------------------------------------------------===//

/// Gives the cards the row groups of @p splits, and every split its share.
void espresso_split_reader::submit(turn const& now,
                                   std::vector<std::shared_ptr<espresso_split_share>> const& splits)
{
  std::vector<flowcsd::espresso_v1222_file_slice> files;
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
    splits[i]->row_groups_to_take = 0;
    for (; file < end_of_split[i]; ++file) {
      splits[i]->row_groups_to_take += row_groups[file];
    }
    splits[i]->is_submitted = true;
  }
}

/// The attempt of the task that took these row groups has failed, and its rows are gone.
void espresso_split_reader::submit_again(turn const& now)
{
  auto& share           = *now.share;
  auto const row_groups = give_to_cards(now, share.taken);
  if (std::ranges::any_of(row_groups, [](std::uint32_t count) { return count != 1; })) {
    fail("the cards do not read a row group again that they have read");
  }
  SIRIUS_LOG_INFO("[espresso_split_reader] a task runs again: {} row group(s) are read once more",
                  share.taken.size());
  share.row_groups_to_take += share.taken.size();
  share.taken.clear();
}

/// Submits @p files, and begins a flow if there is none. Returns how many row groups of each file
/// the cards will read. After an exception the cards do not have the files.
std::vector<std::uint32_t> espresso_split_reader::give_to_cards(
  turn const& now, std::vector<flowcsd::espresso_v1222_file_slice> const& files)
{
  if (files.empty()) { return {}; }
  std::vector<submitted_row_group> added;
  for (std::size_t i = 0; i < files.size(); ++i) {
    for (auto const row_group : files[i].row_group_indices) {
      added.push_back({.file = _submitted_files.size() + i, .row_group = row_group});
    }
  }
  _submitted_files.reserve(_submitted_files.size() + files.size());
  _submitted_row_groups.reserve(_submitted_row_groups.size() + added.size());

  auto opened     = _flow ? nullptr : flowcsd::open_espresso_v1222_scan(make_request(now), now.mr);
  auto& flow      = opened ? *opened : *_flow;
  auto row_groups = flow.submit(files);
  if (opened) { _flow = std::move(opened); }

  for (std::size_t i = 0; i < files.size(); ++i) {
    _submitted_files.push_back({files[i].file_path, row_groups.at(i)});
    _row_groups_left += row_groups[i];
  }
  _submitted_row_groups.insert(_submitted_row_groups.end(), added.begin(), added.end());
  return row_groups;
}

/// Notes the row groups that the task has got. Each one may come only once.
void espresso_split_reader::finish(espresso_split_share& share,
                                   std::vector<std::size_t> const& row_groups)
{
  if (row_groups.empty() || row_groups.size() > _row_groups_left) {
    fail("the cards finished " + std::to_string(row_groups.size()) + " row groups, but 1 to " +
         std::to_string(_row_groups_left) + " are left");
  }
  for (auto const number : row_groups) {
    auto& one  = _submitted_row_groups.at(number);
    auto& file = _submitted_files[one.file];
    if (one.is_finished || file.row_groups_left == 0) {
      fail("the cards returned row group " + std::to_string(one.row_group) + " of " + file.path +
           ", which nobody waits for");
    }
    one.is_finished = true;
    --file.row_groups_left;
    share.taken.push_back({file.path, {one.row_group}});
  }
  auto const of_the_share = std::min(row_groups.size(), share.row_groups_to_take);
  share.row_groups_to_take -= of_the_share;
  _row_groups_taken_early += row_groups.size() - of_the_share;
  _row_groups_left -= row_groups.size();
}

/// All row groups that the cards had to read are finished: each once, or finish() had thrown.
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
  _submitted_files.clear();
  _submitted_row_groups.clear();
}

//===----------------------------------------------------------------------===//
// What the cards are asked for
//===----------------------------------------------------------------------===//

/// The join filters on the GPU are looked up after the cards' filter, which is published first: so
/// the one over the same keys is always recognized.
flowcsd::espresso_v1222_scan_request espresso_split_reader::make_request(turn const& now)
{
  flowcsd::espresso_v1222_scan_request request{
    .projected_columns = _plan.columns.data_column_names(),
    .row_filter        = {.conditions = _plan.conditions, .join_filter = find_card_filter()}};
  auto const candidates = filters_to_read_first(request.row_filter.join_filter, now.device_id);
  request.key_first     = choose_key_to_read_first(
    now.share->slices.front(), candidates, _counter.counts_of(candidates), now.device_id);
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

std::optional<flowcsd::espresso_v1222_key_first_read>
espresso_split_reader::choose_key_to_read_first(row_group_slice const& first_slice,
                                                std::vector<gpu_join_filter> const& candidates,
                                                join_filter_counts const& counted,
                                                int device_id) const
{
  auto const columns = _plan.columns.data_column_names();
  auto const first   = filter_to_read_first(
    size_of_first_row_group(first_slice, columns), column_positions(candidates, columns), counted);
  if (!first) { return std::nullopt; }
  return read_key_first(candidates[*first], device_id);
}

}  // namespace sirius::op::scan
