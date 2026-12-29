/** Implementation of EspressoScanService: life of the card session and request translation. */
#include "flowcsd/espresso_scan_service.hpp"

#include "espresso_v1222/card_controller.hpp"
#include "espresso_v1222/gpu_filesystem.hpp"
#include "espresso_v1222/live_card_session.hpp"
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

/// CUDA reads the settings that the cards need only once, at the first CUDA call of the process.
/// That comes long before the cards are opened, so they are set when this library is loaded. With
/// the cards off nothing changes, and Sirius runs as it does without this library.
__attribute__((constructor)) void prepare_cuda_for_the_cards()
{
  if (espresso_v1222_enabled()) { card::prepare_cuda_for_resident_kernels(); }
}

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

card::JoinBloomFilter to_bloom_filter(espresso_v1222_probe_filter const& filter,
                                      file_columns const& columns)
{
  return {.key_column = columns.index_of(filter.probe_column),
          .d_image    = static_cast<std::uint8_t const*>(filter.bloom->jf_bloom_1mib->data()),
          .image_id   = filter.bloom->publication_id};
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
  if (row_filter.join_filter) { dispatch.bloom = to_bloom_filter(*row_filter.join_filter, columns); }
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
    stats.cards.executed_requests,
    rows_read,
    stats.output_rows,
    dispatch.predicates.size(),
    dispatch.string_predicates.size(),
    join_filter ? "on " + join_filter->probe_column + ", in every request" : "NONE");
}

}  // namespace

EspressoScanService::EspressoScanService(EspressoSettings const& settings)
  : _cards(open_cards(settings)),
    _scan_session(std::make_unique<card::SiriusScanSession>(_cards->card_access()))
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
  card::ScanSessionStats stats;
  auto table = _scan_session->execute_scan(dispatch, rmm::cuda_stream_view{stream.get()}, mr, &stats);
  log_scan(request, dispatch, stats, rows_to_scan(dispatch, _cards->filesystem()));
  return table;
}

}  // namespace sirius::flowcsd
