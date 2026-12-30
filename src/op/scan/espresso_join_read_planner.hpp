/**
 * @file espresso_join_read_planner.hpp
 * @brief Chooses between reading a row group in one request or reading a join key first, using a
 *        four-stage SmartSSD + GPU BAR1 slot-turnaround bottleneck model.
 *
 * Purpose: join filters whose build side exceeds the card's 1 MiB Bloom filter live on the GPU.
 *          Two-step reading sends the join key first so the GPU can filter rows before reading the
 *          remaining columns, at the price of a second card request and GPU BAR1 slot turnaround.
 *          In Parquet, any non-empty surviving row group (fraction p_rg) still reads the entire
 *          compressed column chunks of step 2 from SSD, and the FPGA page engine still decodes
 *          every page containing at least one surviving row (p_page = 1 - (1 - s)^P, ~100% even at
 *          s = 4% with P = 16,384 rows/page). Only PCIe transfer bytes and surviving string block
 *          writes shrink by s, while the 16 BAR1 slots across 8 cards impose a turnaround ceiling
 *          of ~3.8-4.0 ms/row-group/card. Two-step reading is therefore chosen only when it beats
 *          the one-step bottleneck by at least 15% and saves at least 2 MiB of PCIe transfer per
 *          row group.
 * Input  : physical column sizes and types from the Parquet footer (scan_read_profile), and the
 *          observed survival counts of candidate GPU join filters (join_filter_counts). Zero query,
 *          table, or column name hardcoding.
 * Output : pre-sampling gate (can_two_step_ever_win) and post-sampling choice (plan_two_step_read /
 *          filter_to_read_first). Pure arithmetic: no card, no GPU, no file I/O.
 */
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace sirius::op::scan {

/// Physical properties of one Parquet column in a row group, taken from its footer metadata.
struct column_read_profile {
  double compressed_bytes   = 0.0;  ///< Bytes read from the SSD into card DRAM for this chunk
  double uncompressed_bytes = 0.0;  ///< Uncompressed page bytes decoded by the card engine
  double sent_bytes_per_row = 0.0;  ///< Estimated bytes sent over PCIe per surviving row
  bool is_string            = false;  ///< True for variable-length BYTE_ARRAY text columns
  bool has_card_condition   = false;  ///< True when the card executes an active filter pass on it
};

/// Physical shape of one row group of a scan, independent of table or column names.
struct scan_read_profile {
  double rows_per_row_group = 0.0;
  /// Columns read and decoded only for card-side predicates (never returned to the GPU).
  std::vector<column_read_profile> condition_only_columns;
  /// Columns returned to the GPU by the scan.
  std::vector<column_read_profile> output_columns;
};

/// Estimated per-row-group work (in microseconds per card) across the overlapped pipeline stages.
struct pipeline_stage_times_us {
  double ssd_read_us        = 0.0;
  double engine_decode_us   = 0.0;
  double pcie_transfer_us   = 0.0;
  double bar1_turnaround_us = 0.0;  ///< Per-card BAR1 2-slot key-wave & 2nd-request turnaround ceiling

  /// Steady-state inverse throughput per row group on one card when stages overlap.
  [[nodiscard]] double bottleneck_us() const noexcept
  {
    return std::max({ssd_read_us, engine_decode_us, pcie_transfer_us, bar1_turnaround_us});
  }
};

/**
 * Calibrated throughput, page-size, BAR1 turnaround, and benefit threshold constants of one
 * SmartSSD card with kernel_18 at 150 MHz when eight cards stream into one GPU concurrently
 * [calibrated against 8-card runs 6871, 6930, and 6965 (550,665 requests)].
 */
struct card_pipeline_rates {
  /// Sequential SSD read rate into card DRAM: 3.0 GB/s [window-6871/6965 median on >=2 MB chunks].
  double ssd_read_bytes_per_us = 3'000.0;

  /// Effective per-card PCIe P2P transfer rate when 8 cards write to one GPU BAR1 concurrently:
  /// 2.35 GB/s per card (~18.8 GB/s total) [window-6871/6930 card_stages.csv].
  double pcie_transfer_bytes_per_us = 2'350.0;

  /// Fixed engine command startup/completion time (~750 clocks @ 150 MHz = 5 us) plus per-request
  /// row-bitmap sweep cost (80 us per 1M rows -> 85 us extra engine work per full 1M-row request).
  double engine_request_setup_us            = 5.0;
  double engine_request_us_per_million_rows = 80.0;

  /// kernel_18 numeric column pass scan floor and uncompressed numeric byte rate (12.0 GB/s,
  /// 1.58x faster than kernel_17).
  double number_pass_us_per_million_rows = 190.0;
  double number_decode_bytes_per_us      = 12'000.0;

  /// String column pass scan floor, compressed input decode rate (3.2 GB/s), and surviving-row
  /// block-transcoder DRAM write rate (6.4 GB/s).
  double string_pass_us_per_million_rows  = 190.0;
  double string_input_decode_bytes_per_us = 3'200.0;
  double string_output_write_bytes_per_us = 6'400.0;

  /// Typical rows per Parquet data page (~16,384) for page-level survival p_page = 1 - (1 - s)^P.
  double parquet_page_rows = 16'384.0;

  /// Per-card BAR1 2-slot turnaround ceiling (8 cards * ~225-250 us/RG wall key-wave unpack, hash
  /// probe, bitmap scatter, and replan sync + second-step slot hold) plus serial round-trip cost
  /// [measured in 8-card run 6965 across 550,665 requests: ~3.8-4.0 ms/RG/card ceiling at 1M rows].
  double bar1_turnaround_fixed_us                       = 400.0;
  double bar1_turnaround_us_per_million_passing_rows    = 1'800.0;
  double second_step_slot_turnaround_us_per_million_rows = 1'600.0;
  double two_step_serial_roundtrip_us                   = 220.0;

  /// Minimum required relative speedup (15%) and minimum saved PCIe transfer per row group (2 MiB)
  /// before enabling two-step reading.
  double min_speedup_fraction     = 0.15;
  double min_saved_transfer_bytes = 2.0 * 1024.0 * 1024.0;
};

/// Observed row and active-row-group counts from the initial sampled row groups of a scan.
struct join_filter_counts {
  std::size_t row_groups = 0;
  std::uint64_t rows     = 0;               ///< Rows that passed the cards' own conditions
  std::vector<std::uint64_t> kept_by_each;  ///< Subset of `rows` kept by each candidate join filter
  /// Number of sampled row groups in which each filter kept >= 1 row (optional; empty = use 1-(1-s)^R).
  std::vector<std::size_t> active_row_groups_by_each{};
};

/// Chosen two-step join filter and any numeric card-condition output columns worth accompanying it.
struct two_step_read_choice {
  std::size_t filter_index = 0;  ///< Position in `filter_columns` of the chosen join filter
  /// Positions in `scan_read_profile::output_columns` of numeric card-condition columns whose
  /// inclusion in step 1 lowers the two-step bottleneck time (or ties with smaller PCIe transfer).
  std::vector<std::size_t> extra_first_columns;
};

/// Number of row groups sampled before choosing, avoiding bias from a single sorted row group.
constexpr std::size_t SAMPLE_ROW_GROUPS = 8;

/**
 * Pre-sampling gate: true if at least one candidate in @p filter_columns could beat the one-step
 * bottleneck by `rates.min_speedup_fraction` and save `rates.min_saved_transfer_bytes` under the
 * ideal upper bound (`passing_rows = rows_per_row_group`, `kept_share = 0`, `p_rg = 0`). When
 * false, the scan skips `take_alone` sampling and launches all 8 cards immediately.
 */
[[nodiscard]] bool can_two_step_ever_win(scan_read_profile const& profile,
                                         std::vector<std::size_t> const& filter_columns,
                                         card_pipeline_rates const& rates = {});

/// Picks which numeric card-condition output columns should accompany @p key_column_index in step 1.
[[nodiscard]] std::vector<std::size_t> choose_extra_first_columns(
  scan_read_profile const& profile,
  double passing_rows,
  std::size_t key_column_index,
  double kept_share,
  card_pipeline_rates const& rates       = {},
  double observed_active_row_group_share = 0.0);

/// Estimated card stage times (us) per row group when reading all output columns in one request.
[[nodiscard]] pipeline_stage_times_us estimate_one_step_times_us(
  scan_read_profile const& profile,
  double passing_rows,
  card_pipeline_rates const& rates = {});

/// Estimated card + BAR1 turnaround stage times (us) per row group for an explicit step-1 split.
[[nodiscard]] pipeline_stage_times_us estimate_two_step_card_times_us(
  scan_read_profile const& profile,
  double passing_rows,
  std::size_t key_column_index,
  std::vector<std::size_t> const& extra_first_columns,
  double kept_share,
  card_pipeline_rates const& rates       = {},
  double observed_active_row_group_share = 0.0);

/// Estimated card + BAR1 turnaround stage times (us) per row group using choose_extra_first_columns().
[[nodiscard]] pipeline_stage_times_us estimate_two_step_card_times_us(
  scan_read_profile const& profile,
  double passing_rows,
  std::size_t key_column_index,
  double kept_share,
  card_pipeline_rates const& rates       = {},
  double observed_active_row_group_share = 0.0);

/// PCIe transfer bytes saved per row group by two-step reading (negative if two-step sends more).
[[nodiscard]] double estimate_saved_transfer_bytes(
  scan_read_profile const& profile,
  double passing_rows,
  std::size_t key_column_index,
  std::vector<std::size_t> const& extra_first_columns,
  double kept_share,
  double observed_active_row_group_share = 0.0);

/// Expected per-row-group bottleneck time (us) of a one-step read.
[[nodiscard]] double estimate_one_step_time_us(scan_read_profile const& profile,
                                               double passing_rows,
                                               card_pipeline_rates const& rates = {});

/// Expected per-row-group time (us) of a two-step read (4-stage bottleneck + serial round-trip).
[[nodiscard]] double estimate_two_step_time_us(
  scan_read_profile const& profile,
  double passing_rows,
  std::size_t key_column_index,
  double kept_share,
  card_pipeline_rates const& rates       = {},
  double observed_active_row_group_share = 0.0);

/**
 * Full two-step choice (chosen join filter + beneficial step-1 accompaniment columns), or
 * std::nullopt when no candidate achieves >= 15% speedup and >= 2 MiB/row-group transfer savings.
 */
[[nodiscard]] std::optional<two_step_read_choice> plan_two_step_read(
  scan_read_profile const& profile,
  std::vector<std::size_t> const& filter_columns,
  join_filter_counts const& counted,
  card_pipeline_rates const& rates = {});

[[nodiscard]] std::optional<std::size_t> filter_to_read_first(
  scan_read_profile const& profile,
  std::vector<std::size_t> const& filter_columns,
  join_filter_counts const& counted,
  card_pipeline_rates const& rates = {});

}  // namespace sirius::op::scan
