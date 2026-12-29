/** Implementation of EspressoScanService: life of the card session and request translation. */
#include "flowcsd/espresso_scan_service.hpp"

#include "espresso_v1222/gpu_filesystem.hpp"
#include "espresso_v1222/sirius_scan_session.hpp"
#include "log/logging.hpp"

#include <rmm/cuda_stream_view.hpp>

#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <utility>

namespace sirius::flowcsd {

namespace {

namespace card = espresso::v1222;

std::unique_ptr<card::LiveSmartSsdSession> open_cards(EspressoSettings const& settings)
{
  card::LiveSmartSsdSession::Options options;
  options.xclbin_path               = settings.xclbin_path;
  options.dataset_file_paths        = settings.dataset_files;
  options.page_encoding_index_paths = settings.page_encoding_files;
  options.active_cards              = settings.active_cards;
  return std::make_unique<card::LiveSmartSsdSession>(options);
}

/// Position of a column in the schema of one file, which is how the runtime addresses columns.
class file_columns {
 public:
  file_columns(card::GpuFilesystem const& filesystem, std::string const& file_path)
    : _filesystem(filesystem), _file_id(filesystem.find_file_id(file_path))
  {
  }

  [[nodiscard]] std::uint32_t index_of(std::string const& column) const
  {
    auto const count = _filesystem.host_file_header(_file_id).num_leaf_cols;
    for (std::uint32_t index = 0; index < count; ++index) {
      if (column == _filesystem.host_leaf_column(_file_id, index).name) { return index; }
    }
    throw std::runtime_error("[EspressoScanService] column '" + column + "' is not in " +
                             _filesystem.canonical_path(_file_id));
  }

 private:
  card::GpuFilesystem const& _filesystem;
  std::uint32_t _file_id;
};

std::vector<card::ScanFileSlice> to_file_slices(espresso_v1222_scan_request const& request)
{
  std::vector<card::ScanFileSlice> slices;
  slices.reserve(request.file_slices.size());
  for (auto const& slice : request.file_slices) {
    slices.push_back({slice.file_path, slice.row_group_indices});
  }
  return slices;
}

std::vector<card::QueryColumnPredicate> to_number_predicates(scan_row_conditions const& conditions,
                                                             file_columns const& columns)
{
  std::vector<card::QueryColumnPredicate> predicates;
  for (auto const& range : conditions.number_ranges) {
    predicates.push_back(
      {columns.index_of(range.column), card::PredicateKind::RANGE_I64, range.low, range.high});
  }
  for (auto const& column : conditions.not_null_columns) {
    predicates.push_back({columns.index_of(column), card::PredicateKind::IS_NOT_NULL});
  }
  return predicates;
}

std::vector<card::StringColumnPredicate> to_string_predicates(scan_row_conditions const& conditions,
                                                              file_columns const& columns)
{
  std::vector<card::StringColumnPredicate> predicates;
  for (auto const& match : conditions.string_matches) {
    predicates.push_back(
      {columns.index_of(match.column), match.like_patterns, match.negate, match.fold_case});
  }
  return predicates;
}

card::PublishedJoinFilterView to_join_filter(espresso_v1222_probe_filter const& filter,
                                             file_columns const& columns)
{
  card::PublishedJoinFilterView view;
  view.mode              = card::JoinPushdownMode::BLOOM_ONE_PASS;
  view.probe_key_col_idx = columns.index_of(filter.probe_column);
  view.d_jf_bloom_1mib   = static_cast<std::uint64_t const*>(filter.bloom->jf_bloom_1mib->data());
  return view;
}

card::ScanDispatchRequest to_dispatch_request(espresso_v1222_scan_request const& request,
                                              card::GpuFilesystem const& filesystem)
{
  // The runtime refuses a scan whose files differ in a column that it uses.
  file_columns const columns(filesystem, request.file_slices.front().file_path);
  auto const& row_filter = request.row_filter;

  card::ScanDispatchRequest dispatch;
  dispatch.file_slices       = to_file_slices(request);
  dispatch.projected_columns = request.projected_columns;
  dispatch.predicates        = to_number_predicates(row_filter.conditions, columns);
  dispatch.string_predicates = to_string_predicates(row_filter.conditions, columns);
  if (row_filter.join_filter) {
    dispatch.join_filters.push_back(to_join_filter(*row_filter.join_filter, columns));
  }
  return dispatch;
}

/// Rows of all row groups that the scan reads, before any condition.
std::uint64_t rows_to_scan(card::ScanDispatchRequest const& dispatch,
                           card::GpuFilesystem const& filesystem)
{
  std::uint64_t rows = 0;
  for (auto const& slice : dispatch.file_slices) {
    auto const file             = filesystem.find_file_id(slice.file_path);
    auto const& wanted          = slice.row_group_indices;
    auto const row_groups       = filesystem.host_file_header(file).num_row_groups;
    std::uint32_t const scanned = wanted.empty() ? row_groups : wanted.size();
    for (std::uint32_t i = 0; i < scanned; ++i) {
      rows += filesystem.host_row_group_rows(file, wanted.empty() ? i : wanted[i]);
    }
  }
  return rows;
}

/// One line per scan. Whether a join filter reached the cards shows nowhere else: without it the
/// answer is right as well, only slower.
void log_scan(espresso_v1222_scan_request const& request,
              card::ScanDispatchRequest const& dispatch,
              card::ScanSessionStats const& stats,
              std::uint64_t rows_read)
{
  auto const& join_filter = request.row_filter.join_filter;
  SIRIUS_LOG_INFO(
    "[EspressoScanService] scan of {} (+{} files): {} request(s), {} rows in, {} rows out, {} number "
    "and {} string condition(s), join filter: {}",
    std::filesystem::path(dispatch.file_slices.front().file_path).filename().string(),
    dispatch.file_slices.size() - 1,
    stats.executed_batches,
    rows_read,
    stats.output_rows,
    dispatch.predicates.size(),
    dispatch.string_predicates.size(),
    join_filter ? "on " + join_filter->probe_column + ", in every request" : "NONE");
}

}  // namespace

EspressoScanService::EspressoScanService(EspressoSettings const& settings)
  : _cards(open_cards(settings)),
    _scan_session(std::make_unique<card::SiriusScanSession>(_cards.get()))
{
  register_espresso_v1222_scan_dispatcher(
    [this](espresso_v1222_scan_request const& request,
           ::cuda::stream_ref stream,
           rmm::device_async_resource_ref mr) { return scan(request, stream, mr); });
  SIRIUS_LOG_INFO("[EspressoScanService] {} card(s) open with {}, {} Parquet file(s) registered",
                  settings.active_cards.size(),
                  settings.xclbin_path,
                  settings.dataset_files.size());
}

EspressoScanService::~EspressoScanService() { register_espresso_v1222_scan_dispatcher({}); }

std::unique_ptr<cudf::table> EspressoScanService::scan(espresso_v1222_scan_request const& request,
                                                       ::cuda::stream_ref stream,
                                                       rmm::device_async_resource_ref mr)
{
  auto const dispatch = to_dispatch_request(request, _cards->filesystem());
  // The result stays ordered on the caller's stream, so the next scan may start while the GPU still
  // unpacks this one: the runtime reuses an output slot only after the caller's stream released it.
  std::lock_guard<std::mutex> lock(_scan_mutex);
  auto table = _scan_session->execute_scan(dispatch, rmm::cuda_stream_view{stream.get()}, mr);
  log_scan(request,
           dispatch,
           _scan_session->last_stats(),
           rows_to_scan(dispatch, _cards->filesystem()));
  return table;
}

}  // namespace sirius::flowcsd
