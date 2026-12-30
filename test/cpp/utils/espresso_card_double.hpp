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

#pragma once

/**
 * @file espresso_card_double.hpp
 * @brief Stands in for the SmartSSD cards behind ESPRESSO_V1222_RUNTIME=1, without any card.
 *
 * Registers itself as the opener of scans and answers as the cards do: it reads the submitted row
 * groups with cuDF, keeps the rows that pass every range, string condition, IS NOT NULL test and
 * the Bloom filter, asks a key-first read which of them to keep, and returns the requested columns.
 *
 * It stands for eight cards. A file below a directory d0 to d7 belongs to that card, any other file
 * to card 0. The cards finish their row groups in turn, one each, and take() gets them in this
 * order, at most one from each card. So they come in another order than they were submitted in.
 */

#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/strings/attributes.hpp>
#include <cudf/strings/case.hpp>
#include <cudf/strings/contains.hpp>
#include <cudf/table/table.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <rmm/error.hpp>

#include <cuda_runtime.h>

#include <espresso_v1222/tile_contract.hpp>
#include <flowcsd/espresso_scan_request.hpp>
#include <util/env_guard.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace sirius::test {

/// Turns the Espresso path on, with every join filter. Made after the engine has started, or the
/// engine looks for cards.
struct espresso_path_on {
  util::env_guard runtime{"ESPRESSO_V1222_RUNTIME", "1"};
  util::env_guard join_filters{"ESPRESSO_V1222_JOIN_FILTERS", "small_and_large"};
};

class espresso_card_double {
 public:
  static constexpr std::size_t CARDS = 8;

  espresso_card_double()
  {
    flowcsd::register_espresso_v1222_scan_opener(
      [this](auto const& request, auto /*mr*/) { return open(request); });
  }
  ~espresso_card_double() { flowcsd::register_espresso_v1222_scan_opener({}); }
  espresso_card_double(espresso_card_double const&)            = delete;
  espresso_card_double& operator=(espresso_card_double const&) = delete;

  /// What became of the rows of one scan.
  struct row_counts {
    std::size_t in_row_groups = 0;
    std::size_t passed_cards  = 0;  ///< Conditions and the cards' Bloom filter
    std::size_t returned      = 0;  ///< Without a key-first read the same as passed_cards
  };

  /// The cards at one take().
  struct cards_at_take {
    std::size_t with_work           = 0;  ///< Cards that had a row group to read
    std::size_t finished_row_groups = 0;  ///< Of the scan, before this take
  };

  struct scan {
    flowcsd::espresso_v1222_scan_request request;
    std::vector<flowcsd::espresso_v1222_file_slice> files;
    row_counts rows;
    std::vector<cards_at_take> takes;
  };

  std::unique_ptr<flowcsd::espresso_v1222_scan_flow> open(
    flowcsd::espresso_v1222_scan_request const& request)
  {
    std::lock_guard<std::mutex> lock(_mutex);
    scans.push_back({.request = request});
    return std::make_unique<flow>(*this, scans.back());
  }

  /// The mean number of cards that had a row group to read, from the first take of @p one until
  /// fewer row groups of the whole scan are left than there are cards.
  static double mean_cards_with_work(scan const& one)
  {
    std::size_t row_groups = 0;
    for (auto const& file : one.files) {
      row_groups += file.row_group_indices.size();
    }
    std::size_t takes = 0;
    std::size_t cards = 0;
    for (auto const& take : one.takes) {
      if (take.finished_row_groups + CARDS > row_groups) { break; }
      ++takes;
      cards += take.with_work;
    }
    return static_cast<double>(cards) / static_cast<double>(takes);
  }

  std::deque<scan> scans;  ///< In the order in which they were opened
  /// Rows that passed all other conditions and were dropped by a Bloom filter.
  std::size_t rows_dropped_by_join_filters = 0;
  /// How long the cards take for one row group.
  std::chrono::milliseconds time_per_row_group{0};
  /// So many calls of take() from now on fail for lack of GPU memory.
  std::size_t takes_without_memory = 0;
  /// The next row group comes twice, as no card should do it.
  bool repeats_a_row_group = false;

 private:
  using column_ptr = std::unique_ptr<cudf::column>;

  /// The columns of the file that a request reads, by name.
  struct file_rows {
    std::vector<std::string> names;
    std::unique_ptr<cudf::table> table;

    [[nodiscard]] cudf::column_view operator[](std::string const& name) const
    {
      auto const position = std::ranges::find(names, name) - names.begin();
      return table->view().column(static_cast<cudf::size_type>(position));
    }
    [[nodiscard]] cudf::table_view select(std::vector<std::string> const& columns) const
    {
      std::vector<cudf::column_view> selected;
      for (auto const& name : columns) {
        selected.push_back((*this)[name]);
      }
      return cudf::table_view(selected);
    }
  };

  class flow final : public flowcsd::espresso_v1222_scan_flow {
   public:
    flow(espresso_card_double& cards, scan& one) : _cards(cards), _scan(one) {}

    std::vector<std::uint32_t> submit(
      std::vector<flowcsd::espresso_v1222_file_slice> const& files) override
    {
      std::vector<std::uint32_t> row_groups;
      for (auto const& file : files) {
        _scan.files.push_back(file);
        for (auto const row_group : file.row_group_indices) {
          _waiting[card_of(file.file_path)].push_back({_submitted++, file.file_path, row_group});
        }
        row_groups.push_back(static_cast<std::uint32_t>(file.row_group_indices.size()));
      }
      return row_groups;
    }

    flowcsd::espresso_v1222_scan_batch take(std::size_t max_row_groups,
                                            std::size_t /*target_bytes*/,
                                            ::cuda::stream_ref stream,
                                            rmm::device_async_resource_ref mr) override
    {
      std::this_thread::sleep_for(_cards.time_per_row_group);
      std::lock_guard<std::mutex> lock(_cards._mutex);
      if (_cards.takes_without_memory > 0) {
        --_cards.takes_without_memory;
        throw rmm::out_of_memory("espresso_card_double: no memory for a result");
      }
      auto const with_work =
        std::ranges::count_if(_waiting, [](auto const& row_groups) { return !row_groups.empty(); });
      _scan.takes.push_back({static_cast<std::size_t>(with_work), _finished});

      std::vector<std::size_t> cards;  // whose next row group is finished
      for (std::size_t j = 0; j < CARDS && cards.size() < max_row_groups; ++j) {
        auto const card = (_next_card + j) % CARDS;
        if (!_waiting[card].empty()) { cards.push_back(card); }
      }
      if (cards.empty()) { throw std::runtime_error("espresso_card_double: no row group left"); }

      flowcsd::espresso_v1222_scan_batch batch;
      std::vector<std::unique_ptr<cudf::table>> tables;
      std::vector<cudf::table_view> views;
      for (auto const card : cards) {
        auto const& [number, path, row_group] = _waiting[card].front();
        batch.finished_row_groups.push_back(number);
        tables.push_back(_cards.answer_row_group(
          _scan, path, static_cast<cudf::size_type>(row_group), stream, mr));
        views.push_back(tables.back()->view());
      }
      batch.rows = cudf::concatenate(views, stream, mr);

      // Only now, because nothing may be lost when the memory was not enough.
      for (auto const card : cards) {
        if (!std::exchange(_cards.repeats_a_row_group, false)) { _waiting[card].pop_front(); }
      }
      _next_card = (cards.back() + 1) % CARDS;
      _finished += cards.size();
      return batch;
    }

   private:
    struct waiting_row_group {
      std::size_t number;
      std::string path;
      std::uint32_t row_group;
    };

    static std::size_t card_of(std::string const& path)
    {
      for (std::size_t card = 0; card < CARDS; ++card) {
        if (path.find("/d" + std::to_string(card) + "/") != std::string::npos) { return card; }
      }
      return 0;
    }

    espresso_card_double& _cards;
    scan& _scan;
    std::array<std::deque<waiting_row_group>, CARDS> _waiting;
    std::size_t _next_card = 0;
    std::size_t _submitted = 0;
    std::size_t _finished  = 0;
  };

  std::unique_ptr<cudf::table> answer_row_group(scan& one,
                                                std::string const& path,
                                                cudf::size_type row_group,
                                                ::cuda::stream_ref stream,
                                                rmm::device_async_resource_ref mr)
  {
    auto const& request = one.request;
    auto const file     = read(request, path, row_group, stream, mr);
    auto const pass     = passing_rows(request.row_filter, file, stream, mr);
    auto passed =
      cudf::apply_boolean_mask(file.select(request.projected_columns), *pass, stream, mr);
    one.rows.in_row_groups += file.table->num_rows();
    one.rows.passed_cards += passed->num_rows();
    if (request.key_first && passed->num_rows() > 0) {
      file_rows const left{.names = request.projected_columns, .table = std::move(passed)};
      auto const keep =
        request.key_first->rows_to_keep(left.select(request.key_first->key_columns), stream, mr);
      if (keep->size() != left.table->num_rows() || keep->has_nulls()) {
        throw std::runtime_error("espresso_card_double: the answer does not fit the keys");
      }
      passed = cudf::apply_boolean_mask(left.table->view(), *keep, stream, mr);
    }
    if (!request.override_output_types.empty()) {
      if (request.override_output_types.size() != static_cast<std::size_t>(passed->num_columns())) {
        throw std::runtime_error("espresso_card_double: override_output_types width mismatch");
      }
      auto cols = passed->release();
      for (std::size_t i = 0; i < cols.size(); ++i) {
        auto const target = request.override_output_types[i];
        if (target.id() != cudf::type_id::EMPTY && cols[i]->type() != target) {
          cols[i] = cudf::cast(cols[i]->view(), target, stream, mr);
        }
      }
      passed = std::make_unique<cudf::table>(std::move(cols));
    }
    one.rows.returned += passed->num_rows();
    return passed;
  }

  static file_rows read(flowcsd::espresso_v1222_scan_request const& request,
                        std::string const& path,
                        cudf::size_type row_group,
                        ::cuda::stream_ref stream,
                        rmm::device_async_resource_ref mr)
  {
    file_rows file{.names = request.projected_columns};
    for (auto const& range : request.row_filter.conditions.number_ranges) {
      file.names.push_back(range.column);
    }
    for (auto const& match : request.row_filter.conditions.string_matches) {
      file.names.push_back(match.column);
    }
    for (auto const& column : request.row_filter.conditions.not_null_columns) {
      file.names.push_back(column);
    }
    if (request.row_filter.join_filter) {
      file.names.push_back(request.row_filter.join_filter->probe_column);
    }
    std::ranges::sort(file.names);
    file.names.erase(std::ranges::unique(file.names).begin(), file.names.end());

    auto const options = cudf::io::parquet_reader_options::builder(cudf::io::source_info(path))
                           .column_names(file.names)
                           .row_groups({{row_group}})
                           .build();
    file.table = cudf::io::read_parquet(options, stream, mr).tbl;
    return file;
  }

  column_ptr passing_rows(flowcsd::espresso_v1222_row_filter const& filter,
                          file_rows const& file,
                          ::cuda::stream_ref stream,
                          rmm::device_async_resource_ref mr)
  {
    auto const all_rows = cudf::numeric_scalar<bool>(true, true, stream);
    auto keep       = cudf::make_column_from_scalar(all_rows, file.table->num_rows(), stream, mr);
    auto const also = [&](column_ptr condition) {
      keep = combine(cudf::binary_operator::LOGICAL_AND, *keep, *condition, stream, mr);
    };
    for (auto const& range : filter.conditions.number_ranges) {
      also(in_range(file[range.column], range, stream, mr));
    }
    for (auto const& match : filter.conditions.string_matches) {
      also(matches(file[match.column], match, stream, mr));
    }
    for (auto const& column : filter.conditions.not_null_columns) {
      also(cudf::is_valid(file[column], stream, mr));
    }
    if (filter.join_filter) {
      auto const before = count_true(*keep, stream);
      also(in_bloom_filter(
        file[filter.join_filter->probe_column], *filter.join_filter->bloom, stream, mr));
      rows_dropped_by_join_filters += before - count_true(*keep, stream);
    }
    return keep;
  }

  static column_ptr combine(cudf::binary_operator operation,
                            cudf::column_view const& left,
                            cudf::column_view const& right,
                            ::cuda::stream_ref stream,
                            rmm::device_async_resource_ref mr)
  {
    return cudf::binary_operation(
      left, right, operation, cudf::data_type{cudf::type_id::BOOL8}, stream, mr);
  }

  /// @p column as the integers that the file stores: day counts, microseconds, unscaled decimals.
  static column_ptr stored_integers(cudf::column_view const& column,
                                    ::cuda::stream_ref stream,
                                    rmm::device_async_resource_ref mr)
  {
    auto const integer =
      cudf::size_of(column.type()) == 8 ? cudf::type_id::INT64 : cudf::type_id::INT32;
    cudf::column_view const integers(cudf::data_type{integer},
                                     column.size(),
                                     column.head(),
                                     column.null_mask(),
                                     column.null_count(),
                                     column.offset());
    return cudf::cast(integers, cudf::data_type{cudf::type_id::INT64}, stream, mr);
  }

  static column_ptr in_range(cudf::column_view const& column,
                             flowcsd::number_range_condition const& range,
                             ::cuda::stream_ref stream,
                             rmm::device_async_resource_ref mr)
  {
    auto const values  = stored_integers(column, stream, mr);
    auto const boolean = cudf::data_type{cudf::type_id::BOOL8};
    auto const low =
      cudf::binary_operation(*values,
                             cudf::numeric_scalar<std::int64_t>(range.low, true, stream),
                             cudf::binary_operator::GREATER_EQUAL,
                             boolean,
                             stream,
                             mr);
    auto const high =
      cudf::binary_operation(*values,
                             cudf::numeric_scalar<std::int64_t>(range.high, true, stream),
                             cudf::binary_operator::LESS_EQUAL,
                             boolean,
                             stream,
                             mr);
    return combine(cudf::binary_operator::LOGICAL_AND, *low, *high, stream, mr);
  }

  static column_ptr matches(cudf::column_view const& column,
                            flowcsd::string_match_condition const& match,
                            ::cuda::stream_ref stream,
                            rmm::device_async_resource_ref mr)
  {
    // The tests hold ASCII text only, where folding all letters equals folding A-Z.
    auto const folded = match.fold_case ? cudf::strings::to_lower(column, stream, mr) : nullptr;
    auto const text   = cudf::strings_column_view(folded ? folded->view() : column);
    column_ptr any;
    for (auto pattern : match.like_patterns) {
      if (match.fold_case) {
        std::ranges::transform(pattern, pattern.begin(), [](unsigned char byte) {
          return byte < 0x80 ? static_cast<char>(std::tolower(byte)) : static_cast<char>(byte);
        });
      }
      auto one = cudf::strings::like(text, pattern, "\\", stream, mr);
      any =
        any ? combine(cudf::binary_operator::LOGICAL_OR, *any, *one, stream, mr) : std::move(one);
    }
    if (match.least_bytes > 0u || match.most_bytes.has_value()) {
      auto const byte_counts =
        cudf::strings::count_bytes(cudf::strings_column_view(column), stream, mr);
      auto const boolean = cudf::data_type{cudf::type_id::BOOL8};
      if (match.least_bytes > 0u) {
        auto const at_least = cudf::binary_operation(
          *byte_counts,
          cudf::numeric_scalar<cudf::size_type>(
            static_cast<cudf::size_type>(match.least_bytes), true, stream),
          cudf::binary_operator::GREATER_EQUAL,
          boolean,
          stream,
          mr);
        any = combine(cudf::binary_operator::LOGICAL_AND, *any, *at_least, stream, mr);
      }
      if (match.most_bytes.has_value()) {
        auto const at_most = cudf::binary_operation(
          *byte_counts,
          cudf::numeric_scalar<cudf::size_type>(
            static_cast<cudf::size_type>(*match.most_bytes), true, stream),
          cudf::binary_operator::LESS_EQUAL,
          boolean,
          stream,
          mr);
        any = combine(cudf::binary_operator::LOGICAL_AND, *any, *at_most, stream, mr);
      }
    }
    return match.negate ? cudf::unary_operation(*any, cudf::unary_operator::NOT, stream, mr)
                        : std::move(any);
  }

  static column_ptr in_bloom_filter(cudf::column_view const& column,
                                    flowcsd::published_espresso_join_filter const& filter,
                                    ::cuda::stream_ref stream,
                                    rmm::device_async_resource_ref mr)
  {
    namespace card        = espresso::v1222;
    auto const keys       = to_host<std::int64_t>(*stored_integers(column, stream, mr), stream);
    auto const bloom_view = cudf::column_view(cudf::data_type{cudf::type_id::UINT64},
                                              card::BLOOM_FILTER_WORDS64,
                                              filter.jf_bloom_1mib->data(),
                                              nullptr,
                                              0);
    auto const bloom      = to_host<std::uint64_t>(bloom_view, stream);
    std::vector<std::uint8_t> passes(keys.size());
    std::ranges::transform(keys, passes.begin(), [&](std::int64_t key) {
      auto const place = card::jf_hash_lookup(static_cast<std::uint64_t>(key));
      return card::jf_word_passes(bloom[place.global_word], place.places) ? 1 : 0;
    });
    auto result = cudf::make_numeric_column(cudf::data_type{cudf::type_id::BOOL8},
                                            column.size(),
                                            cudf::mask_state::UNALLOCATED,
                                            stream,
                                            mr);
    copy(result->mutable_view().head(), passes.data(), passes.size(), stream);
    return result;
  }

  static std::size_t count_true(cudf::column_view const& column, ::cuda::stream_ref stream)
  {
    return static_cast<std::size_t>(std::ranges::count(to_host<std::uint8_t>(column, stream), 1));
  }

  template <typename T>
  static std::vector<T> to_host(cudf::column_view const& column, ::cuda::stream_ref stream)
  {
    std::vector<T> values(static_cast<std::size_t>(column.size()));
    copy(values.data(), column.head(), values.size() * sizeof(T), stream);
    return values;
  }

  static void copy(void* to, void const* from, std::size_t bytes, ::cuda::stream_ref stream)
  {
    if (cudaMemcpyAsync(to, from, bytes, cudaMemcpyDefault, stream.get()) != cudaSuccess) {
      throw std::runtime_error("espresso_card_double: copy failed");
    }
    stream.sync();
  }

  std::mutex _mutex;  // scan tasks run on several threads
};

}  // namespace sirius::test
