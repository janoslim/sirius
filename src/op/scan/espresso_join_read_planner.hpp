/**
 * @file espresso_join_read_planner.hpp
 * @brief Chooses between reading a row group in one request or reading a join key first, using a
 *        three-stage card pipeline bottleneck model.
 *
 * Purpose: join filters with too many build keys for the card's 1 MiB Bloom filter live on the GPU.
 *          Reading a join key first lets the GPU test the keys and skip sending the remaining
 *          columns for rejected rows, at the cost of a second card request and a GPU key-test
 *          round-trip. Because each SmartSSD card overlaps SSD reads, FPGA engine decoding, and
 *          PCIe transfers across row groups, two-step reading helps only when it lowers the
 *          bottleneck stage time max(T_ssd, T_engine, T_transfer) by more than its round-trip
 *          overhead.
 * Input  : physical column sizes and types from the Parquet footer (scan_read_profile), and the
 *          observed survival counts of candidate GPU join filters (join_filter_counts). No query,
 *          table, or column name is ever inspected.
 * Output : index of the join filter whose key should be read first, or std::nullopt to read all
 *          columns in one request. Pure arithmetic: no card, no GPU, no file I/O.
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
  bool has_card_condition   = false;  ///< True when the card also evaluates a filter on this column
};

/// Physical shape of one row group of a scan, independent of table or column names.
struct scan_read_profile {
  double rows_per_row_group = 0.0;
  /// Columns read and decoded only for card-side predicates (never returned to the GPU).
  std::vector<column_read_profile> condition_only_columns;
  /// Columns returned to the GPU by the scan.
  std::vector<column_read_profile> output_columns;
};

/// Estimated per-row-group work (in microseconds) on the three overlapped stages of one card.
struct pipeline_stage_times_us {
  double ssd_read_us      = 0.0;
  double engine_decode_us = 0.0;
  double pcie_transfer_us = 0.0;

  /// Steady-state inverse throughput per row group when the three card stages overlap.
  [[nodiscard]] double bottleneck_us() const noexcept
  {
    return std::max({ssd_read_us, engine_decode_us, pcie_transfer_us});
  }
};

/**
 * Calibrated throughput and overhead constants of one SmartSSD card with kernel_18 at 150 MHz when
 * eight cards stream into one GPU concurrently. Kept in one value object so they can be checked
 * directly against card_stages.csv measurements.
 */
struct card_pipeline_rates {
  /// Sequential SSD read rate into card DRAM: 3.0 GB/s [measured median on >=2 MB chunks,
  /// window-6871 card_stages.csv].
  double ssd_read_bytes_per_us = 3'000.0;

  /// Effective per-card PCIe P2P transfer rate when 8 cards write to one GPU BAR1 concurrently:
  /// 2.35 GB/s per card (~18.8 GB/s total) [measured median, window-6871 card_stages.csv].
  double pcie_transfer_bytes_per_us = 2'350.0;

  /// Fixed engine command startup/completion time per request: ~750 clocks at 150 MHz = 5 us
  /// [simulated_kernel_18.tsv tiny-row-group corner cases: 4-5 us].
  double engine_request_setup_us = 5.0;

  /// Per-request row-bitmap sweep cost across the active rows of a request: 80 us per 1M rows, so
  /// adding a second full-row-group request costs 5 + 80 = 85 us [card_trial sec. 9: 84-86 us].
  double engine_request_us_per_million_rows = 80.0;

  /// kernel_18 numeric column pass scan floor (up to 32 rows/clock at 150 MHz plus page headers and
  /// card DRAM sharing) and uncompressed numeric byte rate (12.0 GB/s, 1.58x faster than kernel_17)
  /// [calibrated on simulated_kernel_18.tsv + window-6871 DRAM contention factor].
  double number_pass_us_per_million_rows = 190.0;
  double number_decode_bytes_per_us      = 12'000.0;

  /// String column pass scan floor, compressed input decode rate (3.2 GB/s, unchanged from
  /// kernel_17), and surviving-row block-transcoder DRAM write rate (6.4 GB/s) [calibrated on
  /// simulated_kernel_18.tsv and window-6871 one-step vs two-step string scans].
  double string_pass_us_per_million_rows  = 190.0;
  double string_input_decode_bytes_per_us = 3'200.0;
  double string_output_write_bytes_per_us = 6'400.0;

  /// Amortized per-row-group GPU batch key-test launch/synchronization cost (when arrived key
  /// batches are tested together) plus per-row GPU key unpack, hash probe, and bitmap build cost.
  double two_step_fixed_overhead_us       = 35.0;
  double gpu_key_test_us_per_million_rows = 95.0;

  /// Typical rows per Parquet data page, used to estimate page skipping in the second request when
  /// very few rows survive the join filter [card_trial sec. 9: skipping appears below ~0.1%].
  double parquet_page_rows = 8'192.0;
};

/// Observed row counts from the initial sampled row groups of a scan.
struct join_filter_counts {
  std::size_t row_groups = 0;
  std::uint64_t rows     = 0;               ///< Rows that passed the cards' own conditions
  std::vector<std::uint64_t> kept_by_each;  ///< Subset of `rows` kept by each candidate join filter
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

/// Picks which numeric card-condition output columns should accompany @p key_column_index in step 1
/// so that two-step card bottleneck time (and on ties, PCIe transfer time) is minimized while
/// leaving at least one output column for step 2.
[[nodiscard]] std::vector<std::size_t> choose_extra_first_columns(
  scan_read_profile const& profile,
  double passing_rows,
  std::size_t key_column_index,
  double kept_share,
  card_pipeline_rates const& rates = {});

/// Estimated card stage times (us) per row group when reading all output columns in one request.
[[nodiscard]] pipeline_stage_times_us estimate_one_step_times_us(
  scan_read_profile const& profile,
  double passing_rows,
  card_pipeline_rates const& rates = {});

/// Estimated card stage times (us) per row group for an explicit step-1 column split
/// (@p key_column_index plus @p extra_first_columns).
[[nodiscard]] pipeline_stage_times_us estimate_two_step_card_times_us(
  scan_read_profile const& profile,
  double passing_rows,
  std::size_t key_column_index,
  std::vector<std::size_t> const& extra_first_columns,
  double kept_share,
  card_pipeline_rates const& rates = {});

/// Estimated card stage times (us) per row group using choose_extra_first_columns().
[[nodiscard]] pipeline_stage_times_us estimate_two_step_card_times_us(
  scan_read_profile const& profile,
  double passing_rows,
  std::size_t key_column_index,
  double kept_share,
  card_pipeline_rates const& rates = {});

/// Expected per-row-group bottleneck time (us) of a one-step read: max(T_ssd_1, T_engine_1, T_tx_1).
[[nodiscard]] double estimate_one_step_time_us(scan_read_profile const& profile,
                                               double passing_rows,
                                               card_pipeline_rates const& rates = {});

/// Expected per-row-group time (us) of a two-step read:
/// max(T_ssd_2, T_engine_2, T_tx_2) + round-trip and GPU key-test cost.
[[nodiscard]] double estimate_two_step_time_us(scan_read_profile const& profile,
                                               double passing_rows,
                                               std::size_t key_column_index,
                                               double kept_share,
                                               card_pipeline_rates const& rates = {});

/**
 * Full two-step choice (chosen join filter + beneficial step-1 accompaniment columns), or
 * std::nullopt when reading all columns in one request is at least as fast. Picks the candidate
 * with the lowest two-step time strictly below the one-step bottleneck time (breaking ties by
 * smaller two-step PCIe transfer time).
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
