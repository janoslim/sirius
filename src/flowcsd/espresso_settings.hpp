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
 *   CUDA_MODULE_LOADING, CUDA_DEVICE_MAX_CONNECTIONS
 *                              the card runtime sets EAGER and 32 when this library loads; another
 *                              value in the environment is an error
 *
 * There are no defaults. A missing or wrong value stops the engine start with the variable's name.
 */
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace sirius::flowcsd {

struct EspressoSettings {
  std::string xclbin_path;
  std::vector<std::uint32_t> active_cards;
  std::vector<std::string> dataset_files;  ///< sorted, without duplicates
  std::vector<std::string> page_encoding_files;

  /// The checked settings, or nullopt when the path is off. Throws std::runtime_error naming the
  /// variable that is missing or wrong.
  [[nodiscard]] static std::optional<EspressoSettings> from_environment();
};

/// True when ESPRESSO_V1222_RUNTIME=1.
[[nodiscard]] bool espresso_v1222_enabled() noexcept;

}  // namespace sirius::flowcsd
