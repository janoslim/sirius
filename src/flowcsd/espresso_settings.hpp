/**
 * Settings of the Espresso v1222 SmartSSD scan path. This is the only place that reads its
 * environment variables:
 *
 *   ESPRESSO_V1222_RUNTIME=1   turn the path on (unset, empty or 0: off, nothing below is read)
 *   ESPRESSO_V1222_XCLBIN      card image file
 *   ESPRESSO_V1222_CARDS       cards to open, 0 to 7, comma separated ("0" or "0,1,2")
 *   ESPRESSO_V1222_DATASET     Parquet files or directories, colon separated; directories are
 *                              searched for *.parquet. It must name every file that a query reads,
 *                              all on opened cards, because the GPU reads all footers at the start
 *   ESPRESSO_V1222_PAGE_ENCODINGS
 *                              page encoding indexes of that data, colon separated: the .tsv files
 *                              in espresso/runtime_v1222/page_encodings
 *   ESPRESSO_V1222_JOIN_FILTERS
 *                              which joins filter the rows that the cards send:
 *                              none             no join
 *                              small            joins whose keys fit the cards' Bloom filter
 *                              small_and_large  also larger ones: the cards send the key columns
 *                                               first and the GPU tests them
 *                              The engine's own join filters on the GPU stay on in all three
 *   ESPRESSO_V1222_STAGE_LOG   optional: CSV file with the times of every card request
 *                              (espresso_stage_log.hpp)
 *
 * There are no defaults. A missing or wrong value stops the engine start with the variable's name.
 */
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace sirius::flowcsd {

/// Which joins filter the rows that the cards send (ESPRESSO_V1222_JOIN_FILTERS).
enum class espresso_filtering_joins { NONE, SMALL, SMALL_AND_LARGE };

struct EspressoSettings {
  std::string xclbin_path;
  std::vector<std::uint32_t> active_cards;
  std::vector<std::string> dataset_files;  ///< sorted, without duplicates
  std::vector<std::string> page_encoding_files;
  std::string stage_log_path;  ///< empty: no log

  /// The checked settings, or nullopt when the path is off. Throws std::runtime_error naming the
  /// variable that is missing or wrong.
  [[nodiscard]] static std::optional<EspressoSettings> from_environment();
};

/// True when ESPRESSO_V1222_RUNTIME=1.
[[nodiscard]] bool espresso_v1222_enabled() noexcept;

/// Throws std::runtime_error if the variable is missing or wrong.
[[nodiscard]] espresso_filtering_joins espresso_v1222_filtering_joins();

}  // namespace sirius::flowcsd
