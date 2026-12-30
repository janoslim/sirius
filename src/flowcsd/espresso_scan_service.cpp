/** Implementation of EspressoScanService: life of the card session and request translation. */
#include "flowcsd/espresso_scan_service.hpp"

#include "espresso_v1222/card_controller.hpp"
#include "espresso_v1222/live_card_session.hpp"
#include "espresso_v1222/sirius_scan_session.hpp"
#include "flowcsd/espresso_stage_log.hpp"
#include "log/logging.hpp"
#include "telemetry/nvtx.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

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
  options.xclbin_path  = settings.xclbin_path;
  options.active_cards = settings.active_cards;
  return std::make_unique<card::LiveSmartSsdSession>(options);
}

std::unique_ptr<EspressoStageLog> open_stage_log(std::string const& path)
{
  return path.empty() ? nullptr : std::make_unique<EspressoStageLog>(path);
}

std::vector<card::ScanFileSlice> to_file_slices(std::vector<espresso_v1222_file_slice> const& files)
{
  std::vector<card::ScanFileSlice> slices;
  for (auto const& file : files) {
    slices.push_back({file.file_path, file.row_group_indices});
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
    predicates.push_back({match.column,
                          match.like_patterns,
                          match.negate,
                          match.fold_case,
                          match.least_bytes,
                          match.most_bytes});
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
    },
    .extra_first_columns = read->extra_first_columns};
}

card::ScanDispatchRequest to_dispatch_request(espresso_v1222_scan_request const& request,
                                              std::vector<espresso_v1222_file_slice> const& files)
{
  card::ScanDispatchRequest dispatch;
  dispatch.file_slices       = to_file_slices(files);
  dispatch.projected_columns = request.projected_columns;
  dispatch.predicates        = to_number_predicates(request.row_filter.conditions);
  dispatch.string_predicates = to_string_predicates(request.row_filter.conditions);
  dispatch.bloom                 = to_bloom_filter(request.row_filter.join_filter);
  dispatch.key_first             = to_key_first_read(request.key_first);
  dispatch.override_output_types = request.override_output_types;
  return dispatch;
}

std::size_t number_of_cards(card::CardScanStats const& stats)
{
  std::set<std::uint32_t> cards;
  for (auto const& request : stats.requests) {
    cards.insert(request.card_id);
  }
  return cards.size();
}

/// A scan on the real cards.
class card_scan_flow final : public espresso_v1222_scan_flow {
 public:
  card_scan_flow(EspressoOpenScans& open_scans,
                 card::SiriusScanSession& session,
                 EspressoStageLog* stage_log,
                 ::cuda::stream_ref stream,
                 espresso_v1222_scan_request request,
                 rmm::device_async_resource_ref mr)
    : _open_scan(open_scans),
      _session(session),
      _stage_log(stage_log),
      _stream(stream),
      _request(std::move(request)),
      _mr(mr)
  {
  }

  ~card_scan_flow() override
  {
    if (!_flow) { return; }
    try {
      auto const stats = _flow->stats();
      log_scan(stats);
      if (_stage_log) { _stage_log->append(stats.cards.requests); }
    } catch (std::exception const& error) {
      SIRIUS_LOG_ERROR("[EspressoScanService] the record of a scan is lost: {}", error.what());
    }
  }

  std::vector<std::uint32_t> submit(std::vector<espresso_v1222_file_slice> const& files) override
  {
    // Named for the GPU profiler: attributes footer parsing and request planning to scan time.
    nvtx_scoped_range nvtx_range{"EspressoScanService::submit"};
    if (_flow) {
      _flow->submit(to_file_slices(files));
    } else {
      _flow       = _session.open_flow(to_dispatch_request(_request, files), _stream, _mr);
      _first_file = files.front().file_path;
    }
    _files += files.size();
    auto const row_groups = _flow->row_groups_to_read();
    return {row_groups.end() - static_cast<std::ptrdiff_t>(files.size()), row_groups.end()};
  }

  espresso_v1222_scan_batch take(std::size_t max_row_groups,
                                 std::size_t target_bytes,
                                 ::cuda::stream_ref stream,
                                 rmm::device_async_resource_ref mr) override
  {
    // Named for the GPU profiler: it tells which kernels unpack results of the cards.
    nvtx_scoped_range nvtx_range{"EspressoScanService::take"};
    auto batch = _flow->take(target_bytes, stream, mr, max_row_groups);
    if (!batch) {
      throw std::runtime_error(
        "[EspressoScanService] the cards have no row group left, but one is missing");
    }
    return {std::move(batch->table), std::move(batch->finished_row_groups)};
  }

 private:
  /// Whether a join filter reached the cards shows nowhere else: without it the answer is right as
  /// well, only slower. The same is true for the number of cards that had work.
  void log_scan(card::ScanSessionStats const& stats) const
  {
    auto const& conditions = _request.row_filter.conditions;
    SIRIUS_LOG_INFO(
      "[EspressoScanService] scan of {} (+{} files): {} request(s) on {} card(s) in {} ms, {} "
      "repeated, {} bytes from the cards, {} rows out, {} number, {} not-NULL and {} string "
      "condition(s)",
      std::filesystem::path(_first_file).filename().string(),
      _files - 1,
      stats.cards.executed_requests,
      number_of_cards(stats.cards),
      std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() -
                                                            _begin)
        .count(),
      stats.cards.repeated_requests,
      stats.cards.transferred_bytes,
      stats.output_rows,
      conditions.number_ranges.size(),
      conditions.not_null_columns.size(),
      conditions.string_matches.size());
    SIRIUS_LOG_INFO(
      "[EspressoScanService]   {} new file(s) in {} submission(s): footers {:.0f} ms, page headers "
      "{:.0f} ms, first requests {:.0f} ms",
      stats.opening.new_files,
      stats.opening.submissions,
      stats.opening.files_ms,
      stats.opening.page_headers_ms,
      stats.opening.requests_ms);
    if (auto const& filter = _request.row_filter.join_filter) {
      SIRIUS_LOG_INFO("[EspressoScanService]   join filter of {} keys on {}",
                      filter->bloom->valid_build_keys,
                      filter->probe_column);
    }
    if (_request.key_first) {
      SIRIUS_LOG_INFO(
        "[EspressoScanService]   {} read first: {} rows passed the cards, {} of them the GPU, {} "
        "second request(s)",
        _request.key_first->key_columns.front(),
        stats.two_step.passed_rows,
        stats.two_step.surviving_rows,
        stats.two_step.second_requests);
    }
  }

  EspressoOpenScans::Scan const _open_scan;  ///< Ends after everything below
  card::SiriusScanSession& _session;
  EspressoStageLog* _stage_log;  ///< Null: no log
  std::chrono::steady_clock::time_point const _begin = std::chrono::steady_clock::now();
  std::string _first_file;
  std::size_t _files = 0;
  // The flow uses all of these until it ends, so it is the last member.
  ::cuda::stream_ref _stream;
  espresso_v1222_scan_request _request;  ///< Holds the image of the join filter
  rmm::device_async_resource_ref _mr;
  std::unique_ptr<card::ScanFlow> _flow;  ///< Null until the first files come
};

constexpr std::size_t STREAMS_OF_SCANS = 4;

}  // namespace

EspressoScanService::EspressoScanService(EspressoSettings const& settings)
  : _cards(open_cards(settings)),
    _scan_session(std::make_unique<card::SiriusScanSession>(_cards->card_access())),
    _stage_log(open_stage_log(settings.stage_log_path)),
    _streams(STREAMS_OF_SCANS)
{
  _registered_scan_streams.reserve(STREAMS_OF_SCANS);
  for (std::size_t i = 0; i < STREAMS_OF_SCANS; ++i) {
    _registered_scan_streams.push_back(
      std::make_unique<sirius::memory::running_task_stream>(_streams.get_stream(i)));
  }
  register_espresso_v1222_scan_opener(
    [this](espresso_v1222_scan_request const& request, rmm::device_async_resource_ref mr) {
      return std::make_unique<card_scan_flow>(
        _open_scans, *_scan_session, _stage_log.get(), _streams.get_stream(), request, mr);
    });
  SIRIUS_LOG_INFO("[EspressoScanService] {} card(s) open with {}",
                  settings.active_cards.size(),
                  settings.xclbin_path);
}

EspressoScanService::~EspressoScanService() { register_espresso_v1222_scan_opener({}); }

void EspressoScanService::run_if_no_scan_is_open(std::function<void()> const& work)
{
  _open_scans.run_if_none(work);
}

}  // namespace sirius::flowcsd
