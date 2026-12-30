/**
 * @file espresso_join_read_planner.cpp
 * @brief Four-stage SmartSSD + GPU BAR1 slot-turnaround bottleneck model for choosing one-step vs
 *        two-step Parquet reads.
 */
#include "op/scan/espresso_join_read_planner.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

namespace sirius::op::scan {

namespace {

constexpr double BITS_PER_BYTE  = 8.0;
constexpr double ONE_MILLION    = 1'000'000.0;
constexpr double TIE_EPSILON_US = 1e-6;

/// Probability `1 - (1 - s)^n` computed stably without underflow for small `s` and large `n`.
double at_least_one_survives_probability(double row_survival_rate, double group_rows)
{
  double const clamped_s = std::clamp(row_survival_rate, 0.0, 1.0);
  if (clamped_s <= 0.0 || group_rows <= 0.0) { return 0.0; }
  if (clamped_s >= 1.0) { return 1.0; }
  return -std::expm1(group_rows * std::log1p(-clamped_s));
}

/// Conservative fraction of row groups requiring a second request: max(observed, 1 - (1 - s)^R).
double active_row_group_share(double row_survival_rate,
                              double rows_per_row_group,
                              double observed_share)
{
  double const binomial_share =
    at_least_one_survives_probability(row_survival_rate, rows_per_row_group);
  return std::clamp(std::max(observed_share, binomial_share), 0.0, 1.0);
}

/// Decode time (us) of one column pass on the card engine over @p active_page_share of the row
/// group's pages, emitting @p output_row_share of the rows when @p emits_output is true.
double column_pass_engine_us(column_read_profile const& column,
                             double rows_per_row_group,
                             double active_page_share,
                             double output_row_share,
                             bool emits_output,
                             card_pipeline_rates const& rates)
{
  double const active_million_rows = (rows_per_row_group / ONE_MILLION) * active_page_share;
  if (column.is_string) {
    double decode_us = rates.string_pass_us_per_million_rows * active_million_rows +
                       (column.compressed_bytes * active_page_share) /
                         rates.string_input_decode_bytes_per_us;
    if (emits_output) {
      // Only surviving string slices are block-transcoded and written to card DRAM.
      double const output_string_bytes =
        (rows_per_row_group * output_row_share) * column.sent_bytes_per_row;
      decode_us += output_string_bytes / rates.string_output_write_bytes_per_us;
    }
    return decode_us;
  }
  return rates.number_pass_us_per_million_rows * active_million_rows +
         (column.uncompressed_bytes * active_page_share) / rates.number_decode_bytes_per_us;
}

/// Engine time (us) of a card request that runs condition passes first and output passes second.
double card_request_engine_us(std::vector<column_read_profile const*> const& condition_passes,
                              std::vector<column_read_profile const*> const& output_passes,
                              double rows_per_row_group,
                              double active_page_share,
                              double output_row_share,
                              card_pipeline_rates const& rates)
{
  if (condition_passes.empty() && output_passes.empty()) { return 0.0; }

  double const active_million_rows = (rows_per_row_group / ONE_MILLION) * active_page_share;
  double total_us                  = rates.engine_request_setup_us +
                    rates.engine_request_us_per_million_rows * active_million_rows;

  for (column_read_profile const* column : condition_passes) {
    total_us += column_pass_engine_us(
      *column, rows_per_row_group, active_page_share, output_row_share, false, rates);
  }
  for (column_read_profile const* column : output_passes) {
    total_us += column_pass_engine_us(
      *column, rows_per_row_group, active_page_share, output_row_share, true, rates);
  }
  return total_us;
}

std::vector<column_read_profile const*> collect_condition_passes(scan_read_profile const& profile)
{
  std::vector<column_read_profile const*> passes;
  for (auto const& column : profile.condition_only_columns) {
    passes.push_back(&column);
  }
  for (auto const& column : profile.output_columns) {
    if (column.has_card_condition) { passes.push_back(&column); }
  }
  return passes;
}

std::vector<bool> make_first_step_mask(std::size_t column_count,
                                       std::size_t key_column_index,
                                       std::vector<std::size_t> const& extra_first_columns)
{
  std::vector<bool> in_first_step(column_count, false);
  in_first_step[key_column_index] = true;
  std::size_t first_step_count    = 1;
  for (std::size_t const index : extra_first_columns) {
    if (index < column_count && !in_first_step[index] && first_step_count + 1 < column_count) {
      in_first_step[index] = true;
      ++first_step_count;
    }
  }
  return in_first_step;
}

bool is_faster_or_lighter_tie(pipeline_stage_times_us const& candidate,
                              pipeline_stage_times_us const& baseline)
{
  double const diff_us = candidate.bottleneck_us() - baseline.bottleneck_us();
  if (std::abs(diff_us) <= TIE_EPSILON_US) {
    return candidate.pcie_transfer_us + TIE_EPSILON_US < baseline.pcie_transfer_us;
  }
  return diff_us < 0.0;
}

bool meets_benefit_thresholds(double one_step_us,
                              double two_step_us,
                              double saved_transfer_bytes,
                              card_pipeline_rates const& rates)
{
  double const max_allowed_us = one_step_us * (1.0 - rates.min_speedup_fraction);
  return (two_step_us <= max_allowed_us + TIE_EPSILON_US) &&
         (saved_transfer_bytes + 1e-3 >= rates.min_saved_transfer_bytes);
}

}  // namespace

pipeline_stage_times_us estimate_one_step_times_us(scan_read_profile const& profile,
                                                   double passing_rows,
                                                   card_pipeline_rates const& rates)
{
  if (profile.rows_per_row_group <= 0.0 || profile.output_columns.empty()) { return {}; }

  double const clamped_passing = std::clamp(passing_rows, 0.0, profile.rows_per_row_group);
  double const passing_share   = clamped_passing / profile.rows_per_row_group;

  double ssd_bytes          = 0.0;
  double sent_bytes_per_row = 0.0;
  for (auto const& column : profile.condition_only_columns) {
    ssd_bytes += column.compressed_bytes;
  }
  std::vector<column_read_profile const*> output_passes;
  output_passes.reserve(profile.output_columns.size());
  for (auto const& column : profile.output_columns) {
    ssd_bytes += column.compressed_bytes;
    sent_bytes_per_row += column.sent_bytes_per_row;
    output_passes.push_back(&column);
  }

  auto const condition_passes = collect_condition_passes(profile);
  double const engine_us      = card_request_engine_us(
    condition_passes, output_passes, profile.rows_per_row_group, 1.0, passing_share, rates);
  double const transfer_bytes = clamped_passing * sent_bytes_per_row;

  return {.ssd_read_us        = ssd_bytes / rates.ssd_read_bytes_per_us,
          .engine_decode_us   = engine_us,
          .pcie_transfer_us   = transfer_bytes / rates.pcie_transfer_bytes_per_us,
          .bar1_turnaround_us = 0.0};
}

double estimate_saved_transfer_bytes(scan_read_profile const& profile,
                                     double passing_rows,
                                     std::size_t key_column_index,
                                     std::vector<std::size_t> const& extra_first_columns,
                                     double kept_share,
                                     double observed_active_row_group_share)
{
  std::size_t const column_count = profile.output_columns.size();
  if (profile.rows_per_row_group <= 0.0 || column_count < 2 || key_column_index >= column_count) {
    return 0.0;
  }

  double const clamped_passing = std::clamp(passing_rows, 0.0, profile.rows_per_row_group);
  double const clamped_kept    = std::clamp(kept_share, 0.0, 1.0);
  double const surviving_rows  = clamped_passing * clamped_kept;
  double const row_survival_s  = surviving_rows / profile.rows_per_row_group;
  double const p_rg            = active_row_group_share(
    row_survival_s, profile.rows_per_row_group, observed_active_row_group_share);

  auto const in_first_step         = make_first_step_mask(column_count, key_column_index, extra_first_columns);
  double all_sent_bytes_per_row    = 0.0;
  double first_sent_bytes_per_row  = 0.0;
  double second_sent_bytes_per_row = 0.0;
  for (std::size_t i = 0; i < column_count; ++i) {
    double const sent = profile.output_columns[i].sent_bytes_per_row;
    all_sent_bytes_per_row += sent;
    if (in_first_step[i]) {
      first_sent_bytes_per_row += sent;
    } else {
      second_sent_bytes_per_row += sent;
    }
  }

  double const one_step_bytes = clamped_passing * all_sent_bytes_per_row;
  double const bitmap_bytes   = (1.0 + p_rg) * (profile.rows_per_row_group / BITS_PER_BYTE);
  double const two_step_bytes = clamped_passing * first_sent_bytes_per_row +
                                surviving_rows * second_sent_bytes_per_row + bitmap_bytes;
  return one_step_bytes - two_step_bytes;
}

pipeline_stage_times_us estimate_two_step_card_times_us(
  scan_read_profile const& profile,
  double passing_rows,
  std::size_t key_column_index,
  std::vector<std::size_t> const& extra_first_columns,
  double kept_share,
  card_pipeline_rates const& rates,
  double observed_active_row_group_share)
{
  std::size_t const column_count = profile.output_columns.size();
  if (profile.rows_per_row_group <= 0.0 || column_count < 2 || key_column_index >= column_count) {
    return {};
  }

  double const clamped_passing = std::clamp(passing_rows, 0.0, profile.rows_per_row_group);
  double const clamped_kept    = std::clamp(kept_share, 0.0, 1.0);
  double const passing_share   = clamped_passing / profile.rows_per_row_group;
  double const surviving_rows  = clamped_passing * clamped_kept;
  double const row_survival_s  = surviving_rows / profile.rows_per_row_group;

  // Step 1: Partition output columns into step 1 (key + chosen extras) and step 2 (the rest).
  auto const in_first_step =
    make_first_step_mask(column_count, key_column_index, extra_first_columns);

  std::vector<column_read_profile const*> first_output_passes;
  std::vector<column_read_profile const*> second_output_passes;
  double first_sent_bytes_per_row  = 0.0;
  double second_sent_bytes_per_row = 0.0;
  double first_ssd_bytes           = 0.0;
  double second_ssd_bytes          = 0.0;

  for (auto const& column : profile.condition_only_columns) {
    first_ssd_bytes += column.compressed_bytes;
  }
  for (std::size_t i = 0; i < column_count; ++i) {
    auto const& column = profile.output_columns[i];
    if (in_first_step[i]) {
      first_output_passes.push_back(&column);
      first_sent_bytes_per_row += column.sent_bytes_per_row;
      first_ssd_bytes += column.compressed_bytes;
    } else {
      second_output_passes.push_back(&column);
      second_sent_bytes_per_row += column.sent_bytes_per_row;
      if (column.has_card_condition) { first_ssd_bytes += column.compressed_bytes; }
      second_ssd_bytes += column.compressed_bytes;
    }
  }

  // Step 2: Parquet chunk & page survival physics.
  // Any non-empty row group (p_rg) reads the full step-2 compressed chunks from SSD; the FPGA
  // page worker decodes every page containing >= 1 surviving row (p_page = 1 - (1 - s)^P).
  double const p_rg = active_row_group_share(
    row_survival_s, profile.rows_per_row_group, observed_active_row_group_share);
  double const page_rows = std::min(profile.rows_per_row_group, rates.parquet_page_rows);
  double const p_page    = at_least_one_survives_probability(row_survival_s, page_rows);
  double const p_page_given_rg =
    p_rg > 0.0 ? std::min(1.0, p_page / p_rg) : 0.0;
  double const output_share_given_rg =
    p_rg > 0.0 ? std::min(1.0, row_survival_s / p_rg) : 0.0;

  double const ssd_bytes       = first_ssd_bytes + p_rg * second_ssd_bytes;
  auto const condition_passes  = collect_condition_passes(profile);
  double const step1_engine_us = card_request_engine_us(
    condition_passes, first_output_passes, profile.rows_per_row_group, 1.0, passing_share, rates);
  double const step2_engine_us = card_request_engine_us({},
                                                        second_output_passes,
                                                        profile.rows_per_row_group,
                                                        p_page_given_rg,
                                                        output_share_given_rg,
                                                        rates);
  double const engine_us = step1_engine_us + p_rg * step2_engine_us;

  // Step 3: Only PCIe transfer payload (and surviving string DRAM writes above) scales with `s`.
  double const bitmap_bytes   = (1.0 + p_rg) * (profile.rows_per_row_group / BITS_PER_BYTE);
  double const transfer_bytes = clamped_passing * first_sent_bytes_per_row +
                                surviving_rows * second_sent_bytes_per_row + bitmap_bytes;

  // Step 4: BAR1 16-slot GPU key-wave & second-request slot-turnaround ceiling (per card).
  double const turnaround_us =
    rates.bar1_turnaround_fixed_us +
    rates.bar1_turnaround_us_per_million_passing_rows * (clamped_passing / ONE_MILLION) +
    p_rg * rates.second_step_slot_turnaround_us_per_million_rows *
      (profile.rows_per_row_group / ONE_MILLION);

  return {.ssd_read_us        = ssd_bytes / rates.ssd_read_bytes_per_us,
          .engine_decode_us   = engine_us,
          .pcie_transfer_us   = transfer_bytes / rates.pcie_transfer_bytes_per_us,
          .bar1_turnaround_us = turnaround_us};
}

std::vector<std::size_t> choose_extra_first_columns(scan_read_profile const& profile,
                                                    double passing_rows,
                                                    std::size_t key_column_index,
                                                    double kept_share,
                                                    card_pipeline_rates const& rates,
                                                    double observed_active_row_group_share)
{
  std::vector<std::size_t> chosen;
  std::size_t const column_count = profile.output_columns.size();
  if (column_count < 3 || key_column_index >= column_count) { return chosen; }

  auto current_times = estimate_two_step_card_times_us(
    profile, passing_rows, key_column_index, chosen, kept_share, rates, observed_active_row_group_share);

  for (std::size_t i = 0; i < column_count && (1 + chosen.size() + 1 < column_count); ++i) {
    auto const& column = profile.output_columns[i];
    if (i == key_column_index || column.is_string || !column.has_card_condition) { continue; }

    auto trial_extra = chosen;
    trial_extra.push_back(i);
    auto const trial_times = estimate_two_step_card_times_us(profile,
                                                             passing_rows,
                                                             key_column_index,
                                                             trial_extra,
                                                             kept_share,
                                                             rates,
                                                             observed_active_row_group_share);
    if (is_faster_or_lighter_tie(trial_times, current_times)) {
      chosen        = std::move(trial_extra);
      current_times = trial_times;
    }
  }
  return chosen;
}

pipeline_stage_times_us estimate_two_step_card_times_us(scan_read_profile const& profile,
                                                        double passing_rows,
                                                        std::size_t key_column_index,
                                                        double kept_share,
                                                        card_pipeline_rates const& rates,
                                                        double observed_active_row_group_share)
{
  auto const extras = choose_extra_first_columns(
    profile, passing_rows, key_column_index, kept_share, rates, observed_active_row_group_share);
  return estimate_two_step_card_times_us(
    profile, passing_rows, key_column_index, extras, kept_share, rates, observed_active_row_group_share);
}

double estimate_one_step_time_us(scan_read_profile const& profile,
                                 double passing_rows,
                                 card_pipeline_rates const& rates)
{
  return estimate_one_step_times_us(profile, passing_rows, rates).bottleneck_us();
}

double estimate_two_step_time_us(scan_read_profile const& profile,
                                 double passing_rows,
                                 std::size_t key_column_index,
                                 double kept_share,
                                 card_pipeline_rates const& rates,
                                 double observed_active_row_group_share)
{
  double const clamped_passing = std::clamp(passing_rows, 0.0, profile.rows_per_row_group);
  auto const card_times        = estimate_two_step_card_times_us(
    profile, clamped_passing, key_column_index, kept_share, rates, observed_active_row_group_share);
  return card_times.bottleneck_us() + rates.two_step_serial_roundtrip_us;
}

bool can_two_step_ever_win(scan_read_profile const& profile,
                           std::vector<std::size_t> const& filter_columns,
                           card_pipeline_rates const& rates)
{
  if (profile.output_columns.size() < 2 || profile.rows_per_row_group <= 0.0 ||
      filter_columns.empty()) {
    return false;
  }

  // Test the upper-bound scenario most favorable to two-step reading: 100% of rows pass the card
  // conditions (maximizing 1-step transfer) and 0% survive the GPU join filter (p_rg = 0).
  double const max_passing_rows = profile.rows_per_row_group;
  double const one_step_us      = estimate_one_step_time_us(profile, max_passing_rows, rates);

  for (std::size_t const key_column : filter_columns) {
    if (key_column >= profile.output_columns.size()) { continue; }
    auto const extras     = choose_extra_first_columns(profile, max_passing_rows, key_column, 0.0, rates, 0.0);
    auto const card_times = estimate_two_step_card_times_us(
      profile, max_passing_rows, key_column, extras, 0.0, rates, 0.0);
    double const two_step_us = card_times.bottleneck_us() + rates.two_step_serial_roundtrip_us;
    double const saved_bytes =
      estimate_saved_transfer_bytes(profile, max_passing_rows, key_column, extras, 0.0, 0.0);
    if (meets_benefit_thresholds(one_step_us, two_step_us, saved_bytes, rates)) { return true; }
  }
  return false;
}

std::optional<two_step_read_choice> plan_two_step_read(
  scan_read_profile const& profile,
  std::vector<std::size_t> const& filter_columns,
  join_filter_counts const& counted,
  card_pipeline_rates const& rates)
{
  if (profile.output_columns.size() < 2 || profile.rows_per_row_group <= 0.0) {
    return std::nullopt;
  }
  if (filter_columns.empty() || counted.kept_by_each.size() < filter_columns.size()) {
    return std::nullopt;
  }
  if (counted.row_groups < SAMPLE_ROW_GROUPS || counted.rows == 0) { return std::nullopt; }

  double const sampled_rows = static_cast<double>(counted.rows);
  double const passing_rows = std::clamp(
    sampled_rows / static_cast<double>(counted.row_groups), 0.0, profile.rows_per_row_group);
  double const one_step_us = estimate_one_step_time_us(profile, passing_rows, rates);

  std::optional<two_step_read_choice> best_choice;
  double best_total_us    = std::numeric_limits<double>::infinity();
  double best_transfer_us = std::numeric_limits<double>::infinity();

  for (std::size_t filter_idx = 0; filter_idx < filter_columns.size(); ++filter_idx) {
    std::size_t const key_column = filter_columns[filter_idx];
    if (key_column >= profile.output_columns.size()) { continue; }

    double const kept_share =
      std::clamp(static_cast<double>(counted.kept_by_each[filter_idx]) / sampled_rows, 0.0, 1.0);
    double const observed_p_rg =
      (filter_idx < counted.active_row_groups_by_each.size() && counted.row_groups > 0)
        ? std::clamp(static_cast<double>(counted.active_row_groups_by_each[filter_idx]) /
                       static_cast<double>(counted.row_groups),
                     0.0,
                     1.0)
        : 0.0;

    auto const extras = choose_extra_first_columns(
      profile, passing_rows, key_column, kept_share, rates, observed_p_rg);
    auto const card_times = estimate_two_step_card_times_us(
      profile, passing_rows, key_column, extras, kept_share, rates, observed_p_rg);
    double const two_step_us = card_times.bottleneck_us() + rates.two_step_serial_roundtrip_us;
    double const saved_bytes = estimate_saved_transfer_bytes(
      profile, passing_rows, key_column, extras, kept_share, observed_p_rg);

    if (!meets_benefit_thresholds(one_step_us, two_step_us, saved_bytes, rates)) { continue; }

    bool const is_better =
      !best_choice ||
      (two_step_us + TIE_EPSILON_US < best_total_us) ||
      (std::abs(two_step_us - best_total_us) <= TIE_EPSILON_US &&
       card_times.pcie_transfer_us + TIE_EPSILON_US < best_transfer_us);

    if (is_better) {
      best_total_us    = two_step_us;
      best_transfer_us = card_times.pcie_transfer_us;
      best_choice =
        two_step_read_choice{.filter_index = filter_idx, .extra_first_columns = extras};
    }
  }
  return best_choice;
}

std::optional<std::size_t> filter_to_read_first(scan_read_profile const& profile,
                                                std::vector<std::size_t> const& filter_columns,
                                                join_filter_counts const& counted,
                                                card_pipeline_rates const& rates)
{
  auto const choice = plan_two_step_read(profile, filter_columns, counted, rates);
  if (!choice) { return std::nullopt; }
  return choice->filter_index;
}

}  // namespace sirius::op::scan
