/** Implementation of EspressoScanService: life of the card session and request translation. */
#include "flowcsd/espresso_scan_service.hpp"

#include "espresso_v1222/card_controller.hpp"
#include "espresso_v1222/live_card_session.hpp"
#include "espresso_v1222/sirius_scan_session.hpp"
#include "flowcsd/espresso_stage_log.hpp"
#include "log/logging.hpp"

#include <nvtx3/nvtx3.hpp>

#include <cstdint>
#include <filesystem>
#include <mutex>
#include <optional>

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

std::unique_ptr<EspressoStageLog> open_stage_log(std::string const& path)
{
  return path.empty() ? nullptr : std::make_unique<EspressoStageLog>(path);
}

std::vector<card::ScanFileSlice> to_file_slices(espresso_v1222_scan_request const& request)
{
  std::vector<card::ScanFileSlice> slices;
  slices.reserve(request.file_slices.size());
  for (auto const& slice : request.file_slices) {
    slices.push_back({slice.file_path, slice.row_group_indices});
  }
  return slices;
}

std::vector<card::NamedColumnPredicate> to_number_predicates(scan_row_conditions const& conditions)
{
  std::vector<card::NamedColumnPredicate> predicates;
  for (auto const& range : conditions.number_ranges) {
    predicates.push_back({range.column, card::PredicateKind::RANGE_I64, range.low, range.high});
  }
  for (auto const& column : conditions.not_null_columns) {
    predicates.push_back({column, card::PredicateKind::IS_NOT_NULL});
  }
  return predicates;
}

std::vector<card::NamedStringPredicate> to_string_predicates(scan_row_conditions const& conditions)
{
  std::vector<card::NamedStringPredicate> predicates;
  for (auto const& match : conditions.string_matches) {
    predicates.push_back({match.column, match.like_patterns, match.negate, match.fold_case});
  }
  return predicates;
}

std::optional<card::NamedJoinBloomFilter> to_bloom_filter(
  std::optional<espresso_v1222_probe_filter> const& filter)
{
  if (!filter) { return std::nullopt; }
  return card::NamedJoinBloomFilter{
    .key_column = filter->probe_column,
    .d_image    = static_cast<std::uint8_t const*>(filter->bloom->jf_bloom_1mib->data()),
    .image_id   = filter->bloom->publication_id};
}

std::optional<card::NamedKeyFirstRead> to_key_first_read(
  std::optional<espresso_v1222_key_first_read> const& read)
{
  if (!read) { return std::nullopt; }
  return card::NamedKeyFirstRead{
    .key_columns = read->key_columns,
    .is_needed   = [rows_to_keep = read->rows_to_keep](cudf::table_view const& keys,
                                                     ::cuda::stream_ref stream,
                                                     rmm::device_async_resource_ref mr) {
      return rows_to_keep(keys, stream, mr);
    }};
}

card::ScanDispatchRequest to_dispatch_request(espresso_v1222_scan_request const& request)
{
  card::ScanDispatchRequest dispatch;
  dispatch.file_slices       = to_file_slices(request);
  dispatch.projected_columns = request.projected_columns;
  dispatch.predicates        = to_number_predicates(request.row_filter.conditions);
  dispatch.string_predicates = to_string_predicates(request.row_filter.conditions);
  dispatch.bloom             = to_bloom_filter(request.row_filter.join_filter);
  dispatch.key_first         = to_key_first_read(request.key_first);
  return dispatch;
}

/// One line per scan. Whether a join filter reached the cards shows nowhere else: without it the
/// answer is right as well, only slower.
void log_scan(espresso_v1222_scan_request const& request, card::ScanSessionStats const& stats)
{
  auto const& conditions = request.row_filter.conditions;
  SIRIUS_LOG_INFO(
    "[EspressoScanService] scan of {} (+{} files): {} request(s), {} bytes from the cards, {} rows "
    "out, {} number, {} not-NULL and {} string condition(s)",
    std::filesystem::path(request.file_slices.front().file_path).filename().string(),
    request.file_slices.size() - 1,
    stats.cards.executed_requests,
    stats.cards.transferred_bytes,
    stats.output_rows,
    conditions.number_ranges.size(),
    conditions.not_null_columns.size(),
    conditions.string_matches.size());
  if (auto const& filter = request.row_filter.join_filter) {
    SIRIUS_LOG_INFO("[EspressoScanService]   join filter of {} keys on {}",
                    filter->bloom->valid_build_keys,
                    filter->probe_column);
  }
  if (request.key_first) {
    SIRIUS_LOG_INFO(
      "[EspressoScanService]   {} read first: {} rows passed the cards, {} of them the GPU, {} "
      "second request(s)",
      request.key_first->key_columns.front(),
      stats.two_step.passed_rows,
      stats.two_step.surviving_rows,
      stats.two_step.second_requests);
  }
}

}  // namespace

EspressoScanService::EspressoScanService(EspressoSettings const& settings)
  : _cards(open_cards(settings)),
    _scan_session(std::make_unique<card::SiriusScanSession>(_cards->card_access())),
    _stage_log(open_stage_log(settings.stage_log_path))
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

void EspressoScanService::run_if_no_scan_is_open(std::function<void()> const& work)
{
  std::unique_lock const no_scan(_open_scans, std::try_to_lock);
  if (no_scan) { work(); }
}

std::unique_ptr<cudf::table> EspressoScanService::scan(espresso_v1222_scan_request const& request,
                                                       ::cuda::stream_ref stream,
                                                       rmm::device_async_resource_ref mr)
{
  // Named for the GPU profiler: it tells which kernels unpack results of the cards.
  nvtx3::scoped_range nvtx_range{"EspressoScanService::scan"};
  std::shared_lock const open_scan(_open_scans);
  auto const dispatch = to_dispatch_request(request);
  card::ScanSessionStats stats;
  // The result is ordered on the caller's stream: the GPU may still unpack it when this returns.
  auto rows = _scan_session->execute_scan(dispatch, stream, mr, &stats);
  if (_stage_log) { _stage_log->append(stats.cards.requests); }
  log_scan(request, stats);
  return rows;
}

}  // namespace sirius::flowcsd
