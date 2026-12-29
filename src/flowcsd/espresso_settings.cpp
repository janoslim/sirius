/** Implementation of EspressoSettings: one small parser per environment variable. */
#include "flowcsd/espresso_settings.hpp"

#include "espresso_v1222/tile_contract.hpp"

#include <cstdlib>
#include <filesystem>
#include <set>
#include <sstream>
#include <stdexcept>

namespace sirius::flowcsd {

namespace {

namespace fs = std::filesystem;

constexpr char const* RUNTIME_SWITCH = "ESPRESSO_V1222_RUNTIME";
constexpr char const* XCLBIN         = "ESPRESSO_V1222_XCLBIN";
constexpr char const* CARDS          = "ESPRESSO_V1222_CARDS";
constexpr char const* DATASET        = "ESPRESSO_V1222_DATASET";
constexpr char const* PAGE_ENCODINGS = "ESPRESSO_V1222_PAGE_ENCODINGS";
constexpr char const* JOIN_FILTERS   = "ESPRESSO_V1222_JOIN_FILTERS";
constexpr char const* STAGE_LOG      = "ESPRESSO_V1222_STAGE_LOG";
constexpr int CARD_COUNT             = espresso::v1222::NUM_SMARTSSD_CARDS;

[[noreturn]] void fail(std::string const& variable, std::string const& problem)
{
  throw std::runtime_error("[espresso settings] " + variable + " " + problem);
}

/// The variable's value; empty when it is unset.
std::string value_of(char const* variable)
{
  char const* value = std::getenv(variable);
  return value == nullptr ? "" : value;
}

std::string required(char const* variable)
{
  auto value = value_of(variable);
  if (value.empty()) { fail(variable, "is not set"); }
  return value;
}

bool runtime_requested()
{
  auto const value = value_of(RUNTIME_SWITCH);
  if (value.empty() || value == "0") { return false; }
  if (value == "1") { return true; }
  fail(RUNTIME_SWITCH, "must be 0 or 1, but is " + value);
}

std::vector<std::string> split(std::string const& text, char separator)
{
  std::vector<std::string> parts;
  std::istringstream stream(text);
  for (std::string part; std::getline(stream, part, separator);) {
    parts.push_back(part);
  }
  return parts;
}

void require_file(char const* variable, std::string const& path)
{
  if (!fs::is_regular_file(path)) { fail(variable, "names a missing file: '" + path + "'"); }
}

std::string read_xclbin_path()
{
  auto path = required(XCLBIN);
  require_file(XCLBIN, path);
  return path;
}

std::vector<std::string> read_page_encoding_files()
{
  auto files = split(required(PAGE_ENCODINGS), ':');
  for (auto const& file : files) {
    require_file(PAGE_ENCODINGS, file);
  }
  return files;
}

std::vector<std::uint32_t> read_active_cards()
{
  std::set<std::uint32_t> cards;
  for (auto const& card : split(required(CARDS), ',')) {
    // One digit is the whole valid form, so "08", "+1" or " 1" are typing mistakes.
    if (card.size() != 1 || card[0] < '0' || card[0] >= '0' + CARD_COUNT) {
      fail(CARDS, "has the wrong entry '" + card + "'; expected numbers 0 to 7 with commas");
    }
    if (!cards.insert(static_cast<std::uint32_t>(card[0] - '0')).second) {
      fail(CARDS, "names card " + card + " twice");
    }
  }
  return {cards.begin(), cards.end()};
}

std::vector<std::string> parquet_files_below(fs::path const& directory)
{
  std::vector<std::string> files;
  for (auto const& entry : fs::recursive_directory_iterator(directory)) {
    if (entry.path().extension() == ".parquet" && entry.is_regular_file()) {
      files.push_back(entry.path().string());
    }
  }
  return files;
}

std::vector<std::string> read_dataset_files()
{
  std::set<std::string> files;
  for (auto const& path : split(required(DATASET), ':')) {
    if (fs::is_regular_file(path)) {
      files.insert(path);
      continue;
    }
    if (!fs::is_directory(path)) { fail(DATASET, "names a missing path: '" + path + "'"); }
    auto const found = parquet_files_below(path);
    if (found.empty()) { fail(DATASET, "names a directory without *.parquet files: " + path); }
    files.insert(found.begin(), found.end());
  }
  return {files.begin(), files.end()};
}

}  // namespace

std::optional<EspressoSettings> EspressoSettings::from_environment()
{
  if (!runtime_requested()) { return std::nullopt; }
  static_cast<void>(
    espresso_v1222_filtering_joins());  // the engine reads it per split; check it now
  return EspressoSettings{.xclbin_path         = read_xclbin_path(),
                          .active_cards        = read_active_cards(),
                          .dataset_files       = read_dataset_files(),
                          .page_encoding_files = read_page_encoding_files(),
                          .stage_log_path      = value_of(STAGE_LOG)};
}

bool espresso_v1222_enabled() noexcept { return value_of(RUNTIME_SWITCH) == "1"; }

espresso_filtering_joins espresso_v1222_filtering_joins()
{
  auto const value = required(JOIN_FILTERS);
  if (value == "none") { return espresso_filtering_joins::NONE; }
  if (value == "small") { return espresso_filtering_joins::SMALL; }
  if (value == "small_and_large") { return espresso_filtering_joins::SMALL_AND_LARGE; }
  fail(JOIN_FILTERS, "must be none, small or small_and_large, but is " + value);
}

}  // namespace sirius::flowcsd
