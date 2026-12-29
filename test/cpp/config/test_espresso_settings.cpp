/*
 * Copyright 2026, Sirius Contributors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// EspressoSettings::from_environment: a card run must start with the intended card, image and
// files, or stop and name the variable to fix.

#include <catch.hpp>
#include <compression/spill_compression.hpp>
#include <flowcsd/espresso_settings.hpp>
#include <sirius_config.hpp>
#include <util/env_guard.hpp>

#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using sirius::flowcsd::EspressoSettings;

/// A directory with one card image and a table directory like the ones the queries use.
class dataset_directory {
 public:
  dataset_directory() : _root(fs::temp_directory_path() / "sirius_espresso_settings_test")
  {
    fs::remove_all(_root);
    fs::create_directories(_root / "table");
    for (auto const* name :
         {"card.xclbin", "index.tsv", "table/b.parquet", "table/a.parquet", "table/.schema"}) {
      std::ofstream(_root / name) << "x";
    }
  }
  ~dataset_directory() { fs::remove_all(_root); }
  dataset_directory(dataset_directory const&)            = delete;
  dataset_directory& operator=(dataset_directory const&) = delete;

  [[nodiscard]] std::string path(std::string const& name) const { return (_root / name).string(); }

 private:
  fs::path _root;
};

/// The settings read from a complete, correct environment with @p changes applied ("" = unset).
std::optional<EspressoSettings> read_with(dataset_directory const& data,
                                          std::map<std::string, std::string> const& changes)
{
  std::map<std::string, std::string> variables{
    {"ESPRESSO_V1222_RUNTIME", "1"},
    {"ESPRESSO_V1222_XCLBIN", data.path("card.xclbin")},
    {"ESPRESSO_V1222_CARDS", "0"},
    {"ESPRESSO_V1222_DATASET", data.path("table")},
    {"ESPRESSO_V1222_PAGE_ENCODINGS", data.path("index.tsv")},
    {"ESPRESSO_V1222_JOIN_FILTERS", "none"}};
  for (auto const& [name, value] : changes) {
    variables[name] = value;
  }
  std::vector<sirius::util::env_guard> guards;
  for (auto const& [name, value] : variables) {
    guards.emplace_back(name, value.empty() ? std::nullopt : std::optional<std::string>(value));
  }
  return EspressoSettings::from_environment();
}

}  // namespace

TEST_CASE("EspressoSettings: a complete environment gives cards and files",
          "[config][espresso_v1222]")
{
  dataset_directory const data;
  auto const settings = read_with(data, {{"ESPRESSO_V1222_CARDS", "3,0"}});
  REQUIRE(settings);
  CHECK(settings->xclbin_path == data.path("card.xclbin"));
  CHECK(settings->active_cards == std::vector<std::uint32_t>{0, 3});
  CHECK(settings->dataset_files ==
        std::vector<std::string>{data.path("table/a.parquet"), data.path("table/b.parquet")});
  CHECK(settings->page_encoding_files == std::vector<std::string>{data.path("index.tsv")});
}

TEST_CASE("EspressoSettings: a file named twice is registered once", "[config][espresso_v1222]")
{
  dataset_directory const data;
  auto const settings = read_with(
    data, {{"ESPRESSO_V1222_DATASET", data.path("table/a.parquet") + ":" + data.path("table")}});
  REQUIRE(settings);
  CHECK(settings->dataset_files.size() == 2);
}

TEST_CASE("EspressoSettings: nothing is read while the path is off", "[config][espresso_v1222]")
{
  dataset_directory const data;
  CHECK_FALSE(read_with(data, {{"ESPRESSO_V1222_RUNTIME", ""}, {"ESPRESSO_V1222_CARDS", "x"}}));
  CHECK_FALSE(read_with(data, {{"ESPRESSO_V1222_RUNTIME", "0"}, {"ESPRESSO_V1222_CARDS", "x"}}));
}

TEST_CASE("EspressoSettings: the error names the wrong variable", "[config][espresso_v1222]")
{
  dataset_directory const data;
  auto const [name, value] = GENERATE_REF(table<std::string, std::string>(
    {{"ESPRESSO_V1222_RUNTIME", "true"},
     {"ESPRESSO_V1222_XCLBIN", ""},
     {"ESPRESSO_V1222_XCLBIN", "/no/such/image.xclbin"},
     {"ESPRESSO_V1222_CARDS", ""},
     {"ESPRESSO_V1222_CARDS", "8"},
     {"ESPRESSO_V1222_CARDS", "0,,1"},
     {"ESPRESSO_V1222_CARDS", "0,0"},
     {"ESPRESSO_V1222_CARDS", "all"},
     {"ESPRESSO_V1222_DATASET", ""},
     {"ESPRESSO_V1222_DATASET", "/no/such/directory"},
     {"ESPRESSO_V1222_DATASET", data.path("table/.schema") + ":/no/such/file"},
     {"ESPRESSO_V1222_PAGE_ENCODINGS", ""},
     {"ESPRESSO_V1222_PAGE_ENCODINGS", data.path("index.tsv") + ":/no/such/index.tsv"},
     {"ESPRESSO_V1222_JOIN_FILTERS", ""},
     {"ESPRESSO_V1222_JOIN_FILTERS", "large"}}));
  INFO(name << "=" << value);
  CHECK_THROWS_WITH(read_with(data, {{name, value}}), Catch::Matchers::ContainsSubstring(name));
}

TEST_CASE("Espresso cards refuse spill compression, which would block them forever",
          "[config][espresso_v1222]")
{
  sirius::util::env_guard const cards_on{"ESPRESSO_V1222_RUNTIME", "1"};
  auto const before = sirius::compression::get_spill_compression_settings();
  sirius::compression_config config;
  config.enable_spill_compression = true;
  CHECK_THROWS_WITH(sirius::compression::apply_spill_compression_config(config),
                    Catch::Matchers::ContainsSubstring("enable_spill_compression"));
  CHECK(sirius::compression::get_spill_compression_settings().enabled == before.enabled);
}
