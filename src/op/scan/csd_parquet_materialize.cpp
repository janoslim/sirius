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

/*
 * SmartSSD Computational Storage Drive (CSD) Parquet scan and post-join late-materialization execution.
 *
 * Purpose:
 *   Execute Espresso Key Ideas 1, 2, and 3 on the eight SmartSSD FPGAs from Sirius's Parquet scan operator:
 *     - Catalog-free Tier-2 native mode (`ESPRESSO_CSD_NATIVE=1`): compiles Sirius's translated `cudf::ast::expression`
 *       predicates (`espresso::cudf_io::compile_ast_filter_intervals`) and SQL `LIKE` / prefix / substring predicates
 *       (4-interval 398-bit `fsc_string_matcher` programs) directly into SmartSSD hardware jobs without `$ESPRESSO_CSD_CATALOG`,
 *       keeps parsed Parquet footers warm across queries, and delegates unfiltered tiny / high-compression-string splits
 *       to 8-SSD `snvme -> BAR4 -> XDMA P2P -> GPU` cuDF decode when the physical cost model favors GPU decode.
 *     - Legacy catalog mode (`ESPRESSO_CSD_FPGA=1` + `ESPRESSO_CSD_LEGACY_CATALOG_BYPASS=1`): retains `$ESPRESSO_CSD_CATALOG`
 *       support for historical ablation reproduction.
 *     - Compact-tile modes (`ESPRESSO_CSD_COMPACT` in `{0, 4, 5}`; defaults to `5` Value-FOR v5 in native mode):
 *       ROM-FSST + Value-FOR/Delta-FOR v5 compact-tile transcoding (`0xC7` magic) and GPU tile unpacking.
 *     - Key Idea 3 (`ESPRESSO_CSD_KI3=1`, default-on in native mode): GPU-initiated NVMe + BAR0 + XDMA pipelined
 *       streaming (`GpuRuntime`), parallel GPU Parquet footer parsing & statistics pruning (`csd_ki3_plan_table_files`),
 *       Stage-A / Stage-B decoupled prefetching (`stage_csd_fpga_ki3` / `unpack_csd_fpga_ki3`), and survival-bitmap
 *       Pass 2 (`materialize_csd_late_mat_bundle`).
 *
 * Inputs:
 *   - `parquet_source` slices with parsed Parquet metadata and raw Thrift `original_schema`.
 *   - Translated `csd_native_filter_spec` (native mode) or per-query scan catalog (`$ESPRESSO_CSD_CATALOG`, legacy mode).
 *
 * Outputs:
 *   - Materialized `cudf::table`s (Pass 1 / full scans) or `std::vector<std::unique_ptr<cudf::column>>` (Pass 2).
 *
 * Build:
 *   Compiled as part of `sirius_objects` (`src/op/CMakeLists.txt`).
 */

#include "op/scan/csd_parquet_scan_internal.hpp"
#include "op/scan/parquet_materialize.hpp"

#include "codegen/selection/row_id_space.hpp"
#include "espresso/csd_fpga_assemble.hpp"
#include "espresso/csd_fpga_runtime.hpp"
#include "espresso/csd_gpu_runtime.hpp"
#include "espresso/cudf_io.hpp"
#include "espresso/espresso_config.hpp"
#include "espresso/espresso_stats.hpp"
#include "late_mat/column_origin.hpp"
#include "late_mat/defer_directive.hpp"
#include "telemetry/nvtx.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/utilities/span.hpp>
#include <cudf/utilities/traits.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>

#include <cuda_runtime.h>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace sirius::op::scan {

using cudf::io::parquet::ColumnChunk;
using cudf::io::parquet::ColumnChunkMetaData;
using cudf::io::parquet::FileMetaData;
using detail::chunk_start_offset;
using detail::data_page_count;
using detail::decoded_bytes_per_row;
using detail::parse_optional_leaf_columns;
using detail::path_of;
using detail::read_accounting;
using detail::record_scan_counters;

namespace detail {

namespace {

/// Minimal cursor over Thrift Compact Protocol bytes shared by footer `schema` slice extraction and leaf repetition
/// inspection. Avoids duplicating varint, zigzag, and recursive compact-value skipping across translation units.
struct thrift_compact_cursor {
  std::span<std::uint8_t const> bytes;
  std::size_t pos = 0;

  std::uint8_t read_byte()
  {
    if (pos >= bytes.size()) {
      throw std::runtime_error("[csd_parquet_materialize] truncated Thrift Compact stream");
    }
    return bytes[pos++];
  }

  std::uint64_t read_varint()
  {
    std::uint64_t value = 0;
    for (unsigned shift = 0; shift < 64; shift += 7) {
      auto const b = read_byte();
      value |= std::uint64_t(b & 0x7fu) << shift;
      if ((b & 0x80u) == 0u) { return value; }
    }
    throw std::runtime_error("[csd_parquet_materialize] invalid varint in Thrift Compact stream");
  }

  static std::int64_t decode_zigzag(std::uint64_t z) noexcept
  {
    return static_cast<std::int64_t>(z >> 1) ^ -static_cast<std::int64_t>(z & 1u);
  }

  /// Skip one Thrift Compact value of `type_code` (`in_struct_field` indicates boolean values encoded in the header).
  void skip_value(unsigned type_code, bool in_struct_field)
  {
    switch (type_code) {
      case 1:
      case 2:
        if (!in_struct_field) { std::ignore = read_byte(); }
        return;
      case 3:
        std::ignore = read_byte();
        return;
      case 4:
      case 5:
      case 6:
        std::ignore = read_varint();
        return;
      case 7:
        if (bytes.size() - pos < 8u) {
          throw std::runtime_error("[csd_parquet_materialize] truncated 8-byte Thrift value");
        }
        pos += 8u;
        return;
      case 8: {
        auto const len = read_varint();
        if (len > bytes.size() - pos) {
          throw std::runtime_error("[csd_parquet_materialize] truncated binary Thrift value");
        }
        pos += static_cast<std::size_t>(len);
        return;
      }
      case 9:
      case 10: {
        auto const header = read_byte();
        std::uint64_t cnt = header >> 4;
        if (cnt == 15u) { cnt = read_varint(); }
        for (std::uint64_t i = 0; i < cnt; ++i) { skip_value(header & 0x0fu, false); }
        return;
      }
      case 11: {
        auto const cnt = read_varint();
        if (cnt == 0u) { return; }
        auto const kv = read_byte();
        for (std::uint64_t i = 0; i < cnt; ++i) {
          skip_value(kv >> 4, false);
          skip_value(kv & 0x0fu, false);
        }
        return;
      }
      case 12:
        for (;;) {
          auto const field_header = read_byte();
          if (field_header == 0u) { return; }
          if ((field_header >> 4) == 0u) { std::ignore = read_varint(); }
          skip_value(field_header & 0x0fu, true);
        }
      default:
        throw std::runtime_error("[csd_parquet_materialize] invalid Thrift Compact type code");
    }
  }
};

}  // namespace

std::vector<std::uint8_t> extract_thrift_compact_schema_slice(std::span<std::uint8_t const> footer_bytes)
{
  thrift_compact_cursor cur{footer_bytes, 0};
  std::int64_t field_id = 0;
  for (;;) {
    auto const header = cur.read_byte();
    if (header == 0u) { break; }
    if ((header >> 4) != 0u) {
      field_id += static_cast<std::int64_t>(header >> 4);
    } else {
      field_id = thrift_compact_cursor::decode_zigzag(cur.read_varint());
    }
    std::size_t const start = cur.pos;
    cur.skip_value(header & 0x0fu, true);
    if (field_id == 2) {
      return std::vector<std::uint8_t>(footer_bytes.begin() + static_cast<std::ptrdiff_t>(start),
                                       footer_bytes.begin() + static_cast<std::ptrdiff_t>(cur.pos));
    }
  }
  return {};
}

void resolve_parquet_footer_len_and_schema(
  std::string const& path,
  std::uint32_t& io_footer_byte_len,
  std::vector<std::uint8_t>& io_raw_schema)
{
  if (io_footer_byte_len > 0u && !io_raw_schema.empty()) { return; }

  // Fast path (`0` syscalls, `0` NVMe I/O): `warm_footer_fingerprints_from_env()` populates the process-wide host
  // fingerprint + raw-tail cache at the same time `mirror_resident_footers_to_host_cache_locked` mirrors resident GPU
  // footers without `footer_byte_len` or `raw_schema`. Recover both directly from that host RAM cache.
  if (io_footer_byte_len == 0u) {
    if (auto const fp = ::espresso::csd::lookup_cached_file_fingerprint(path); fp.has_value() && fp->first > 0u) {
      io_footer_byte_len = fp->first;
    }
  }
  std::uint64_t cached_fsize = 0;
  std::size_t cached_tlen    = 0;
  if (::espresso::csd::lookup_cached_file_tail(path, 0u, 0u, nullptr, &cached_fsize, &cached_tlen) &&
      cached_fsize >= 12u) {
    if (io_footer_byte_len == 0u && cached_tlen >= 8u) {
      std::uint8_t trailer[8]{};
      std::size_t copied = 0;
      if (::espresso::csd::lookup_cached_file_tail(path, cached_fsize - 8u, 8u, trailer, nullptr, &copied) &&
          copied == 8u && std::memcmp(trailer + 4, "PAR1", 4) == 0) {
        std::uint32_t flen = 0;
        std::memcpy(&flen, trailer, sizeof(std::uint32_t));
        if (flen > 0u && static_cast<std::uint64_t>(flen) + 12u <= cached_fsize) { io_footer_byte_len = flen; }
      }
    }
    if (io_raw_schema.empty() && io_footer_byte_len > 0u &&
        static_cast<std::uint64_t>(io_footer_byte_len) + 8u <= cached_fsize) {
      std::vector<std::uint8_t> footer_buf(io_footer_byte_len);
      std::size_t copied = 0;
      if (::espresso::csd::lookup_cached_file_tail(
            path, cached_fsize - 8u - io_footer_byte_len, io_footer_byte_len, footer_buf.data(), nullptr, &copied) &&
          copied == io_footer_byte_len) {
        io_raw_schema = extract_thrift_compact_schema_slice(footer_buf);
      }
    }
  }

  // Fallback for paths outside `$ESPRESSO_CSD_VIEW_ROOT` or footers larger than the 64 KiB cached tail window.
  if (io_footer_byte_len == 0u || io_raw_schema.empty()) {
    int const fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
      throw std::runtime_error("[csd_parquet_materialize] open failed while resolving footer of " + path);
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < 12) {
      ::close(fd);
      throw std::runtime_error("[csd_parquet_materialize] invalid Parquet file size on " + path);
    }
    std::uint8_t trailer[8]{};
    if (::pread(fd, trailer, 8, st.st_size - 8) != 8 || std::memcmp(trailer + 4, "PAR1", 4) != 0) {
      ::close(fd);
      throw std::runtime_error("[csd_parquet_materialize] missing PAR1 trailer magic on " + path);
    }
    std::uint32_t flen = 0;
    std::memcpy(&flen, trailer, sizeof(std::uint32_t));
    if (flen == 0u || static_cast<std::int64_t>(flen) + 12 > st.st_size) {
      ::close(fd);
      throw std::runtime_error("[csd_parquet_materialize] malformed Parquet footer length on " + path);
    }
    io_footer_byte_len = flen;
    if (io_raw_schema.empty()) {
      std::vector<std::uint8_t> footer_buf(flen);
      ssize_t const got = ::pread(fd, footer_buf.data(), flen, st.st_size - 8 - static_cast<std::int64_t>(flen));
      if (got != static_cast<ssize_t>(flen)) {
        ::close(fd);
        throw std::runtime_error("[csd_parquet_materialize] short Parquet footer read on " + path);
      }
      io_raw_schema = extract_thrift_compact_schema_slice(footer_buf);
    }
    ::close(fd);
  }

  if (io_footer_byte_len == 0u || io_raw_schema.empty()) {
    throw std::runtime_error("[csd_parquet_materialize] unresolved footer_byte_len or original_schema on " + path);
  }
}

std::unordered_set<std::string> parse_optional_leaf_columns(std::span<std::uint8_t const> serialized_schema)
{
  if (serialized_schema.empty()) {
    throw std::runtime_error("[materialize_csd_fpga] no serialized footer schema to read column repetition from");
  }
  // Why not `FileMetaData::schema`: `hybrid_scan_reader` rewrites every REQUIRED field to OPTIONAL there, and a
  // REQUIRED Parquet column has no definition levels in its pages, so the FPGA engine must be given the file's true
  // repetition (`repetition_type == 1` OPTIONAL on leaf `SchemaElement`s with `num_children == 0`).
  thrift_compact_cursor cur{serialized_schema, 0};
  auto const list_header = cur.read_byte();
  std::uint64_t count    = list_header >> 4;
  if (count == 15u) { count = cur.read_varint(); }
  if ((list_header & 0x0fu) != 12u) {
    throw std::runtime_error("[materialize_csd_fpga] serialized schema is not a Thrift list of structs");
  }

  std::unordered_set<std::string> optional_leaves;
  for (std::uint64_t elem_idx = 0; elem_idx < count; ++elem_idx) {
    std::int64_t repetition = 0;
    std::int64_t children   = 0;
    std::string name;
    for (std::int64_t field = 0;;) {
      auto const field_header = cur.read_byte();
      if (field_header == 0u) { break; }
      field = ((field_header >> 4) != 0u)
                ? (field + static_cast<std::int64_t>(field_header >> 4))
                : thrift_compact_cursor::decode_zigzag(cur.read_varint());
      unsigned const type = field_header & 0x0fu;
      if (field == 3 && type == 5u) {
        repetition = thrift_compact_cursor::decode_zigzag(cur.read_varint());
      } else if (field == 4 && type == 8u) {
        auto const length = cur.read_varint();
        if (length > serialized_schema.size() - cur.pos) {
          throw std::runtime_error("[materialize_csd_fpga] truncated column name in serialized schema");
        }
        name.assign(reinterpret_cast<char const*>(serialized_schema.data() + cur.pos),
                    static_cast<std::size_t>(length));
        cur.pos += static_cast<std::size_t>(length);
      } else if (field == 5 && type == 5u) {
        children = thrift_compact_cursor::decode_zigzag(cur.read_varint());
      } else {
        cur.skip_value(type, true);
      }
    }
    if (elem_idx > 0u && children == 0 && repetition == 1) {
      optional_leaves.insert(std::move(name));
    }
  }
  return optional_leaves;
}

namespace {

// Hardware parameters of the in-CSD `fsc_string_matcher` IP (`lightweight_string_matcher.sv`).
constexpr int STRING_MATCHER_ATOMS       = 8;   // 8 x 4 B = 32 pattern byte slots per lane
constexpr int STRING_MATCHER_LEVELS      = 2;   // up to 2 '%'-separated literal terms
constexpr int STRING_ATOM_BYTES          = 4;   // bytes per leaf atom
constexpr int STRING_MAX_LEVEL_BACK      = 31;  // 5-bit (length - 1) register for level >= 2

enum StringSlotMode : std::uint8_t {
  STR_SLOT_ANY        = 0,
  STR_SLOT_CARE_ANY   = 1,
  STR_SLOT_CARE_INNER = 2,
  STR_SLOT_CARE_FIRST = 3,
  STR_SLOT_WILD_INNER = 4,
  STR_SLOT_WILD_FIRST = 5,
};

struct leveled_string_term {
  std::string_view text;
  int level = 1;
};

int matcher_atoms_for_length(std::size_t length) noexcept
{
  int atoms = 1;
  while (std::size_t(atoms) * STRING_ATOM_BYTES < length) { atoms *= 2; }
  return atoms;
}

int matcher_node_index(int tree_level, int index) noexcept
{
  return 2 * STRING_MATCHER_ATOMS - ((2 * STRING_MATCHER_ATOMS) >> tree_level) + index;
}

/// Pack placed pattern slots and level registers into the four 64-bit `(low, high)` interval pairs wired to
/// `fsc_string_matcher` in `fsc_engine_kernel.sv` (exact bit mirror of `model/string_matcher.hpp`).
std::optional<std::vector<::espresso::csd::Interval>> pack_matcher_program(
  std::span<leveled_string_term const> terms,
  bool anchored_start,
  std::array<std::uint8_t, STRING_MATCHER_LEVELS> const& level_anchor_end,
  std::array<std::uint8_t, STRING_MATCHER_LEVELS> const& level_back,
  int used_levels,
  bool negate)
{
  constexpr int kTotalSlots = STRING_MATCHER_ATOMS * STRING_ATOM_BYTES;
  constexpr int kTotalNodes = 2 * STRING_MATCHER_ATOMS - 1;
  std::array<std::uint8_t, kTotalSlots> slot_value{};
  std::array<std::uint8_t, kTotalSlots> slot_mode{};
  std::array<std::uint8_t, kTotalNodes> node_level{};

  // Place largest atom blocks first so every block begins at a natural power-of-two atom alignment.
  int next_atom = 0;
  for (int block = STRING_MATCHER_ATOMS; block >= 1; block /= 2) {
    for (auto const& term : terms) {
      if (matcher_atoms_for_length(term.text.size()) != block) { continue; }
      if (next_atom + block > STRING_MATCHER_ATOMS) { return std::nullopt; }
      int tree_level = 0;
      while ((1 << tree_level) < block) { ++tree_level; }
      node_level[std::size_t(matcher_node_index(tree_level, next_atom / block))] = std::uint8_t(term.level);
      int const block_slots = block * STRING_ATOM_BYTES;
      int const first_slot  = next_atom * STRING_ATOM_BYTES + block_slots - int(term.text.size());
      bool const start_anch = anchored_start && (term.level == 1);
      for (std::size_t i = 0; i < term.text.size(); ++i) {
        bool const wild = (term.text[i] == '_');
        std::uint8_t const mode =
          (i == 0u) ? (start_anch ? (wild ? STR_SLOT_WILD_FIRST : STR_SLOT_CARE_FIRST)
                                  : (wild ? STR_SLOT_ANY : STR_SLOT_CARE_ANY))
                    : (wild ? STR_SLOT_WILD_INNER : STR_SLOT_CARE_INNER);
        slot_mode[std::size_t(first_slot) + i]  = mode;
        slot_value[std::size_t(first_slot) + i] = wild ? std::uint8_t{0} : std::uint8_t(term.text[i]);
      }
      next_atom += block;
    }
  }

  std::array<std::uint64_t, 8> words{};
  auto put_bits = [&](int bit_offset, int width, std::uint64_t value) noexcept {
    for (int b = 0; b < width; ++b) {
      if ((value >> b) & 1ULL) {
        int const pos = bit_offset + b;
        words[std::size_t(pos / 64)] |= (1ULL << (pos % 64));
      }
    }
  };
  for (int s = 0; s < kTotalSlots; ++s) {
    put_bits(s * 8, 8, slot_value[std::size_t(s)]);
    put_bits(256 + s * 3, 3, slot_mode[std::size_t(s)]);
  }
  for (int l = 0; l < STRING_MATCHER_LEVELS; ++l) {
    for (int n = 0; n < kTotalNodes; ++n) {
      if (node_level[std::size_t(n)] == l + 1) { put_bits(352 + l * kTotalNodes + n, 1, 1ULL); }
    }
    put_bits(382 + l, 1, level_anchor_end[std::size_t(l)] & 1u);
    put_bits(384 + l * 5, 5, level_back[std::size_t(l)] & 31u);
  }
  put_bits(394, 2, 1ULL << (used_levels - 1));
  put_bits(396, 1, negate ? 1ULL : 0ULL);
  put_bits(397, 1, negate ? 1ULL : 0ULL);  // non-empty literal terms never match "", so only NOT LIKE accepts ""

  std::vector<::espresso::csd::Interval> out(4);
  for (std::size_t k = 0; k < 4; ++k) {
    out[k] = {static_cast<std::int64_t>(words[2 * k]), static_cast<std::int64_t>(words[2 * k + 1])};
  }
  return out;
}

}  // namespace

bool csd_string_matcher_is_enabled() noexcept
{
  char const* env = std::getenv("ESPRESSO_CSD_STRING_MATCHER");
  if (env != nullptr && *env != '\0') { return std::string_view(env) == "1"; }
  return csd_native_enabled();
}

std::optional<std::vector<::espresso::csd::Interval>> try_compile_csd_like_intervals(
  std::string_view pattern,
  bool negate)
{
  std::vector<std::string_view> pieces;
  std::size_t start = 0;
  for (std::size_t i = 0; i <= pattern.size(); ++i) {
    if (i == pattern.size() || pattern[i] == '%') {
      if (i > start) { pieces.push_back(pattern.substr(start, i - start)); }
      start = i + 1;
    }
  }
  if (pieces.empty() || int(pieces.size()) > STRING_MATCHER_LEVELS) { return std::nullopt; }
  for (std::size_t i = 0; i < pieces.size(); ++i) {
    if (pieces[i].size() > std::size_t(STRING_MATCHER_ATOMS * STRING_ATOM_BYTES)) { return std::nullopt; }
    if (i >= 1u && pieces[i].size() > std::size_t(STRING_MAX_LEVEL_BACK + 1)) { return std::nullopt; }
  }

  std::vector<leveled_string_term> leveled;
  leveled.reserve(pieces.size());
  for (std::size_t i = 0; i < pieces.size(); ++i) { leveled.push_back({pieces[i], int(i) + 1}); }
  std::array<std::uint8_t, STRING_MATCHER_LEVELS> anchor_end{};
  std::array<std::uint8_t, STRING_MATCHER_LEVELS> level_back{};
  for (std::size_t i = 1; i < pieces.size(); ++i) { level_back[i] = std::uint8_t(pieces[i].size() - 1u); }
  anchor_end[pieces.size() - 1u] = (!pattern.empty() && pattern.back() != '%') ? 1u : 0u;
  bool const anchored_start      = !pattern.empty() && pattern.front() != '%';
  return pack_matcher_program(leveled, anchored_start, anchor_end, level_back, int(pieces.size()), negate);
}

std::optional<std::vector<::espresso::csd::Interval>> try_compile_csd_any_of_intervals(
  std::span<std::string const> literals,
  bool anchored_start,
  bool anchored_end,
  bool negate)
{
  if (literals.empty()) { return std::nullopt; }
  std::vector<leveled_string_term> leveled;
  leveled.reserve(literals.size());
  for (auto const& lit : literals) {
    if (lit.empty() || lit.find('%') != std::string::npos ||
        lit.size() > std::size_t(STRING_MATCHER_ATOMS * STRING_ATOM_BYTES)) {
      return std::nullopt;
    }
    leveled.push_back({lit, 1});
  }
  std::array<std::uint8_t, STRING_MATCHER_LEVELS> anchor_end{};
  std::array<std::uint8_t, STRING_MATCHER_LEVELS> level_back{};
  anchor_end[0] = anchored_end ? 1u : 0u;
  return pack_matcher_program(leveled, anchored_start, anchor_end, level_back, 1, negate);
}

}  // namespace detail

namespace {

namespace csd      = ::espresso::csd;
namespace csd_scan = ::espresso::scan;

constexpr std::size_t CSD_MAX_FILE_WORKERS              = 16;   // concurrent file scans on host-XRT path (8 cards x 2)
constexpr std::uint64_t AXI_BEAT_BYTES                  = 64;   // 512-bit SmartSSD AXI beat / index record width
constexpr std::size_t KI3_FOOTER_PARALLEL_MIN_FILES     = 8;    // parallelize host FileMetaData build at >= 8 files
constexpr std::size_t KI3_FOOTER_MAX_BUILD_WORKERS      = 16;   // max CPU threads building cached FileMetaData entries
constexpr std::uint32_t RG_UPPER_KEY_CARD_SHIFT         = 24;   // [31:24] card_idx in 32-bit `(card, file, rg)` key
constexpr std::uint32_t RG_UPPER_KEY_FILE_SHIFT         = 8;    // [23:8]  file_idx in 32-bit `(card, file, rg)` key

/// One predicate of a CSD catalog scan: either a column interval/pattern predicate (`bitmap_mode == 0`)
/// One FPGA column predicate compiled directly from Sirius's translated AST (`csd_native_filter_spec`).
struct csd_catalog_predicate {
  std::string column;
  std::uint8_t bitmap_mode = 0;
  std::vector<csd::Interval> intervals;
};

[[noreturn]] void csd_fail(std::string const& message)
{
  throw std::runtime_error("[materialize_csd_fpga] " + message);
}

std::string required_env(char const* name)
{
  char const* value = std::getenv(name);
  if (value == nullptr || *value == '\0') { csd_fail(std::string(name) + " is not set"); }
  return value;
}

/// Map a Parquet leaf `SchemaElement` in `footer` named `name` to the `cudf::data_type` unpacked on the GPU.
cudf::data_type csd_cudf_type(FileMetaData const& footer, std::string const& name)
{
  for (auto const& elem : footer.schema) {
    if (elem.name != name) { continue; }
    bool const is_decimal =
      (elem.converted_type.has_value() && *elem.converted_type == cudf::io::parquet::ConvertedType::DECIMAL) ||
      (elem.logical_type.has_value() && elem.logical_type->type == cudf::io::parquet::LogicalType::DECIMAL);
    if (is_decimal) { return cudf::data_type{cudf::type_id::DECIMAL64, -elem.decimal_scale}; }
    bool const is_date =
      (elem.converted_type.has_value() && *elem.converted_type == cudf::io::parquet::ConvertedType::DATE) ||
      (elem.logical_type.has_value() && elem.logical_type->type == cudf::io::parquet::LogicalType::DATE);
    if (is_date) { return cudf::data_type{cudf::type_id::TIMESTAMP_DAYS}; }
    if (elem.logical_type.has_value() && elem.logical_type->type == cudf::io::parquet::LogicalType::TIMESTAMP &&
        elem.logical_type->timestamp_type.has_value()) {
      switch (elem.logical_type->timestamp_type->unit.type) {
        case cudf::io::parquet::TimeUnit::MILLIS: return cudf::data_type{cudf::type_id::TIMESTAMP_MILLISECONDS};
        case cudf::io::parquet::TimeUnit::NANOS: return cudf::data_type{cudf::type_id::TIMESTAMP_NANOSECONDS};
        default: return cudf::data_type{cudf::type_id::TIMESTAMP_MICROSECONDS};
      }
    }
    if (elem.converted_type.has_value()) {
      switch (*elem.converted_type) {
        case cudf::io::parquet::ConvertedType::TIMESTAMP_MILLIS:
          return cudf::data_type{cudf::type_id::TIMESTAMP_MILLISECONDS};
        case cudf::io::parquet::ConvertedType::TIMESTAMP_MICROS:
          return cudf::data_type{cudf::type_id::TIMESTAMP_MICROSECONDS};
        default: break;
      }
    }
    if (elem.logical_type.has_value() && elem.logical_type->type == cudf::io::parquet::LogicalType::INTEGER &&
        elem.logical_type->int_type.has_value()) {
      auto const bw   = elem.logical_type->int_type->bitWidth;
      bool const sign = elem.logical_type->int_type->isSigned;
      if (bw == 8) { return cudf::data_type{sign ? cudf::type_id::INT8 : cudf::type_id::UINT8}; }
      if (bw == 16) { return cudf::data_type{sign ? cudf::type_id::INT16 : cudf::type_id::UINT16}; }
      if (bw == 32) { return cudf::data_type{sign ? cudf::type_id::INT32 : cudf::type_id::UINT32}; }
      if (bw == 64) { return cudf::data_type{sign ? cudf::type_id::INT64 : cudf::type_id::UINT64}; }
    }
    if (elem.converted_type.has_value()) {
      switch (*elem.converted_type) {
        case cudf::io::parquet::ConvertedType::INT_8: return cudf::data_type{cudf::type_id::INT8};
        case cudf::io::parquet::ConvertedType::UINT_8: return cudf::data_type{cudf::type_id::UINT8};
        case cudf::io::parquet::ConvertedType::INT_16: return cudf::data_type{cudf::type_id::INT16};
        case cudf::io::parquet::ConvertedType::UINT_16: return cudf::data_type{cudf::type_id::UINT16};
        case cudf::io::parquet::ConvertedType::INT_32: return cudf::data_type{cudf::type_id::INT32};
        case cudf::io::parquet::ConvertedType::UINT_32: return cudf::data_type{cudf::type_id::UINT32};
        case cudf::io::parquet::ConvertedType::INT_64: return cudf::data_type{cudf::type_id::INT64};
        case cudf::io::parquet::ConvertedType::UINT_64: return cudf::data_type{cudf::type_id::UINT64};
        default: break;
      }
    }
    if (elem.type == cudf::io::parquet::Type::INT32) { return cudf::data_type{cudf::type_id::INT32}; }
    if (elem.type == cudf::io::parquet::Type::INT64) { return cudf::data_type{cudf::type_id::INT64}; }
    if (elem.type == cudf::io::parquet::Type::BYTE_ARRAY) { return cudf::data_type{cudf::type_id::STRING}; }
  }
  csd_fail("column " + name + " has no schema type the scan engine supports");
}

/// Build the `ChunkJob` descriptor for `name` in `row_group`, populating `*chunk_out` with its footer entry.
csd::ChunkJob csd_chunk_job(FileMetaData const& footer,
                            cudf::size_type row_group,
                            std::string const& name,
                            std::uint32_t chunk_id,
                            bool predicate,
                            std::unordered_set<std::string> const& optional_columns,
                            ColumnChunk const** chunk_out)
{
  auto const& rg = footer.row_groups[static_cast<std::size_t>(row_group)];
  auto const it  = std::find_if(rg.columns.begin(), rg.columns.end(), [&](ColumnChunk const& chunk) {
    return chunk.meta_data.path_in_schema.size() == 1 && chunk.meta_data.path_in_schema.front() == name;
  });
  if (it == rg.columns.end()) { csd_fail("row group has no chunk of " + name); }
  auto const& meta = it->meta_data;
  csd::ChunkJob job;
  job.chunk_id  = chunk_id;
  job.row_group = static_cast<std::uint32_t>(row_group);
  job.rows      = static_cast<std::uint64_t>(rg.num_rows);
  switch (meta.type) {
    case cudf::io::parquet::Type::INT32: job.type = csd::PhysicalType::INT32; break;
    case cudf::io::parquet::Type::INT64: job.type = csd::PhysicalType::INT64; break;
    case cudf::io::parquet::Type::BYTE_ARRAY: job.type = csd::PhysicalType::BYTE_ARRAY; break;
    default: csd_fail("physical type of " + name + " is outside the scan engine");
  }
  if (meta.codec != cudf::io::parquet::Compression::UNCOMPRESSED &&
      meta.codec != cudf::io::parquet::Compression::SNAPPY) {
    csd_fail("codec of " + name + " is outside the scan engine");
  }
  job.snappy                = meta.codec == cudf::io::parquet::Compression::SNAPPY;
  job.max_definition_level  = optional_columns.count(name) ? 1 : 0;
  job.file_offset           = static_cast<std::uint64_t>(chunk_start_offset(meta));
  job.bytes                 = static_cast<std::uint64_t>(meta.total_compressed_size);
  job.uncompressed_bytes    = static_cast<std::uint64_t>(meta.total_uncompressed_size);
  job.predicate             = predicate;
  if (!predicate && job.type == csd::PhysicalType::BYTE_ARRAY) {
    // Bypass the FPGA's 128 B compact-tile transcoder on long strings (`avg > 96 B`, e.g., `ps_comment`) or
    // oversized dictionary pages (`> 32 KiB` compressed), matching `should_force_raw_string_chunk`.
    bool const has_dict =
      meta.dictionary_page_offset > 0 ||
      std::any_of(meta.encodings.begin(), meta.encodings.end(), [](cudf::io::parquet::Encoding enc) {
        return enc == cudf::io::parquet::Encoding::PLAIN_DICTIONARY ||
               enc == cudf::io::parquet::Encoding::RLE_DICTIONARY;
      });
    std::int64_t const dict_comp_bytes =
      (has_dict && meta.dictionary_page_offset > 0 && meta.data_page_offset > meta.dictionary_page_offset)
        ? (meta.data_page_offset - meta.dictionary_page_offset)
        : 0;
    std::uint64_t const unenc_len =
      (meta.size_statistics && meta.size_statistics->unencoded_byte_array_data_bytes)
        ? static_cast<std::uint64_t>(*meta.size_statistics->unencoded_byte_array_data_bytes)
        : 0ULL;
    job.force_raw_chunk = dict_comp_bytes > csd::MAX_COMPACT_DICT_COMPRESSED_BYTES ||
                          (unenc_len > 0ULL && meta.num_values > 0 &&
                           unenc_len / static_cast<std::uint64_t>(meta.num_values) > csd::MAX_COMPACT_AVG_STRING_BYTES);
  }
  *chunk_out                = &*it;
  return job;
}

/// Active compact-tile mode from `$ESPRESSO_CSD_COMPACT`: `0` (raw stream), `4` (ROM-FSST + Delta-FOR v5; default),
/// or `5` (ROM-FSST + Value-FOR v5). Fails explicitly on retired modes (`1, 2, 3`).
std::uint32_t csd_compact_mode()
{
  char const* env = std::getenv("ESPRESSO_CSD_COMPACT");
  if (env == nullptr || *env == '\0') {
    return csd::COMPACT_TILES_DELTA_FOR_V5;
  }
  std::string_view const mode_sv(env);
  if (mode_sv == "0") { return csd::COMPACT_TILES_OFF; }
  if (mode_sv == "4") { return csd::COMPACT_TILES_DELTA_FOR_V5; }
  if (mode_sv == "5") { return csd::COMPACT_TILES_VALUE_FOR_V5; }
  csd_fail("unsupported ESPRESSO_CSD_COMPACT='" + std::string(env) +
           "' (only 0 [raw], 4 [Delta-FOR v5], and 5 [Value-FOR v5] are supported; legacy modes 1/2/3 were removed)");
}

bool csd_compact_enabled() { return csd_compact_mode() != csd::COMPACT_TILES_OFF; }

bool csd_string_matcher_enabled() noexcept { return detail::csd_string_matcher_is_enabled(); }

/// Open the eight SmartSSD FPGAs once per process (`GpuRuntime` when `csd_ki3_enabled()`, else host XRT `Runtime`),
/// reusing the already-open singleton when `espresso_csd_eager_open_from_env()` ran during cold initialization.
void csd_fpga_open_once()
{
  static std::once_flag opened;
  std::call_once(opened, [] {
    nvtx_scoped_range const range{"gsb::init::csd_fpga_open"};
    auto const compact_mode = csd_compact_mode();
    if (compact_mode != csd::COMPACT_TILES_OFF) {
      csd_scan::csd_tile_decoder::initialize();
    }
    if (csd_ki3_enabled() && csd::GpuRuntime::is_open()) {
      if (csd_native_enabled()) { (void)csd::warm_footer_fingerprints_from_env(); }
      return;
    }
    if (!csd_ki3_enabled() && csd::Runtime::is_open()) { return; }

    csd::Runtime::Options options;
    options.xclbin_path = required_env("ESPRESSO_CSD_XCLBIN");
    if (compact_mode != csd::COMPACT_TILES_OFF) { options.use_compact_tiles(compact_mode); }
    if (char const* view_roots = std::getenv("ESPRESSO_CSD_VIEW_ROOT"); view_roots != nullptr && *view_roots != '\0') {
      std::string_view rem(view_roots);
      while (!rem.empty()) {
        std::size_t const pos  = rem.find(':');
        std::string const item = std::string(pos == std::string_view::npos ? rem : rem.substr(0, pos));
        if (!item.empty()) { options.dataset_roots.push_back(item); }
        if (pos == std::string_view::npos) { break; }
        rem.remove_prefix(pos + 1);
      }
    }
    options.register_host_memory = [](void* data, std::size_t bytes) {
      auto const status = cudaHostRegister(data, bytes, cudaHostRegisterDefault);
      if (status != cudaSuccess) {
        csd_fail(std::string("cudaHostRegister of CSD output memory: ") + cudaGetErrorString(status));
      }
    };
    auto const started = std::chrono::steady_clock::now();
    if (csd_ki3_enabled()) {
      std::ignore = csd::GpuRuntime::open(options);
      if (csd_native_enabled()) { (void)csd::warm_footer_fingerprints_from_env(); }
    } else {
      std::ignore = csd::Runtime::open(options);
    }
    auto const ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    std::fprintf(stderr,
                 "[csd_fpga] opened 8 SmartSSD FPGAs (%s, compact mode %u, string matcher %s, %s control) in %.1f ms\n",
                 options.xclbin_path.c_str(),
                 compact_mode,
                 csd_string_matcher_enabled() ? "on" : "off",
                 csd_ki3_enabled() ? "GPU (Key Idea 3)" : "host XRT",
                 ms);
  });
}

struct csd_file_output {
  rmm::device_buffer main;
  rmm::device_buffer chars;
  std::vector<csd::IndexRecord> index;
  std::unordered_map<std::uint32_t, std::size_t> column_of_chunk;
};

void check_cuda(cudaError_t status, char const* what)
{
  if (status != cudaSuccess) { csd_fail(std::string(what) + ": " + cudaGetErrorString(status)); }
}

struct csd_placed_region {
  std::size_t source;
  std::size_t column;
  csd::IndexRecord const* record;
  std::uint64_t dst_row;
  std::uint64_t dst_chars;
};

/// Unpack v5 compact-tile regions on the GPU into `data` (fixed-width / string chars) and `offsets` (string offsets).
void csd_decode_compact_regions(std::vector<csd_placed_region> const& placed,
                                std::vector<csd_file_output> const& outputs,
                                std::vector<cudf::data_type> const& types,
                                std::vector<std::string> const& names,
                                std::vector<rmm::device_buffer>& data,
                                std::vector<rmm::device_buffer>& offsets,
                                ::cuda::stream_ref stream,
                                rmm::device_async_resource_ref mr)
{
  std::vector<csd_scan::csd_tile_region> regions;
  regions.reserve(placed.size());
  std::size_t tiles = 0;
  auto add_region   = [&](csd_placed_region const& p, std::uint32_t string_column) {
    auto const& r    = *p.record;
    bool const text  = types[p.column].id() == cudf::type_id::STRING;
    auto const* base = static_cast<std::uint8_t const*>(outputs[p.source].main.data()) + r.main_offset;
    // In v5 compact mode, string dictionary regions store 4 B end offsets in `main` and raw dictionary bytes in `chars`;
    // all other compact regions carry `0` bytes in `chars`.
    std::uint64_t const entry_bytes = text ? sizeof(std::uint32_t) : r.width;
    std::uint64_t const dict_bytes  = r.kind == csd::REGION_DICT ? std::uint64_t(r.dict_entries) * entry_bytes : 0;
    bool const allows_dict_chars    = text && (r.kind == csd::REGION_DICT);
    if (r.main_bytes < dict_bytes || (!allows_dict_chars && r.chars_bytes != 0)) {
      csd_fail(names[p.column] + ": malformed compact region");
    }
    csd_scan::csd_tile_region region;
    region.tiles         = base + dict_bytes;
    region.tile_bytes    = r.main_bytes - dict_bytes;
    region.dict          = base;
    region.chars_dict    = (allows_dict_chars && r.chars_bytes != 0)
                             ? static_cast<std::uint8_t const*>(outputs[p.source].chars.data()) + r.chars_offset
                             : nullptr;
    region.dict_entries  = r.dict_entries;
    region.kind          = r.kind;
    region.width         = r.width;
    region.elements      = r.elements;
    region.first_tile    = tiles;
    region.dst           = text ? offsets[p.column].data() : data[p.column].data();
    region.dst_row       = p.dst_row;
    region.string_column = string_column;
    region.dst_width     = text ? 0u : static_cast<std::uint32_t>(cudf::size_of(types[p.column]));
    regions.push_back(region);
    tiles += (r.elements + csd_scan::CSD_TILE_ROWS - 1) / csd_scan::CSD_TILE_ROWS;
  };

  for (auto const& p : placed) {
    if (types[p.column].id() != cudf::type_id::STRING) { add_region(p, 0); }
  }
  std::size_t const value_tiles = tiles;
  std::vector<std::size_t> string_columns;
  std::vector<std::size_t> column_first_tiles;
  for (std::size_t u = 0; u < types.size(); ++u) {
    if (types[u].id() != cudf::type_id::STRING) { continue; }
    bool any_compact_for_col = false;
    for (auto const& p : placed) {
      if (p.column == u) {
        if (!any_compact_for_col) {
          column_first_tiles.push_back(tiles - value_tiles);
          any_compact_for_col = true;
        }
        add_region(p, static_cast<std::uint32_t>(string_columns.size()));
      }
    }
    if (any_compact_for_col) { string_columns.push_back(u); }
  }
  column_first_tiles.push_back(tiles - value_tiles);
  if (regions.empty()) { return; }
  if (tiles >= std::uint64_t(std::numeric_limits<std::int32_t>::max())) {
    csd_fail("too many compact tiles in one split");
  }

  csd_scan::csd_tile_decoder decoder(
    regions.data(), regions.size(), value_tiles, tiles - value_tiles, stream, mr);
  decoder.locate_tiles();
  decoder.decode_value_tiles();
  if (!string_columns.empty()) {
    auto const bytes_before = decoder.string_bytes_before(column_first_tiles);
    std::vector<csd_scan::csd_string_column> columns(string_columns.size());
    for (std::size_t c = 0; c < string_columns.size(); ++c) {
      auto const u     = string_columns[c];
      auto const bytes = bytes_before[c + 1] - bytes_before[c];
      if (bytes >= std::uint64_t(std::numeric_limits<std::int32_t>::max())) {
        csd_fail(names[u] + " exceeds 32-bit cuDF string offsets");
      }
      data[u]    = rmm::device_buffer(bytes, stream, mr);
      columns[c] = {static_cast<std::uint8_t*>(data[u].data()), bytes_before[c]};
    }
    decoder.decode_string_tiles(columns.data(), columns.size());
  }
  decoder.finish();
}

/// Place Key Idea 1 plain fixed-width and dictionary regions on the GPU.
void csd_copy_plain_regions(std::vector<csd_placed_region> const& placed,
                            std::vector<csd_file_output> const& outputs,
                            std::vector<cudf::data_type> const& types,
                            std::vector<rmm::device_buffer>& data,
                            std::vector<rmm::device_buffer>& offsets,
                            ::cuda::stream_ref stream,
                            rmm::device_async_resource_ref mr)
{
  std::vector<csd_scan::csd_region_copy> copies;
  copies.reserve(placed.size());
  for (auto const& p : placed) {
    auto const& r        = *p.record;
    auto const* main_ptr = static_cast<std::uint8_t const*>(outputs[p.source].main.data()) + r.main_offset;
    bool const text      = types[p.column].id() == cudf::type_id::STRING;
    if (text && r.chars_bytes) {
      check_cuda(cudaMemcpyAsync(static_cast<std::uint8_t*>(data[p.column].data()) + p.dst_chars,
                                 static_cast<std::uint8_t const*>(outputs[p.source].chars.data()) + r.chars_offset,
                                 r.chars_bytes,
                                 cudaMemcpyDeviceToDevice,
                                 stream.get()),
                 "string bytes copy");
    }
    copies.push_back({main_ptr,
                      r.kind,
                      r.width,
                      r.elements,
                      r.dict_entries,
                      text ? offsets[p.column].data() : data[p.column].data(),
                      p.dst_row,
                      static_cast<std::int64_t>(p.dst_chars),
                      text ? 0u : static_cast<std::uint32_t>(cudf::size_of(types[p.column]))});
  }
  if (copies.empty()) { return; }
  rmm::device_buffer copies_device(copies.size() * sizeof(csd_scan::csd_region_copy), stream, mr);
  check_cuda(cudaMemcpyAsync(copies_device.data(), copies.data(), copies_device.size(), cudaMemcpyHostToDevice,
                             stream.get()),
             "region descriptors copy");
  csd_scan::launch_csd_region_copies(
    static_cast<csd_scan::csd_region_copy const*>(copies_device.data()), copies.size(), stream.get());
  stream.sync();
}

/// Compiled native pushdown bundle shared between GPU footer planning and split request construction.
struct native_compiled_predicates {
  csd::GpuStatPruneSpec prune_spec{};
  std::vector<csd_catalog_predicate> fpga_predicates;
  bool needs_residual_gpu_filter = false;
};

/// Dedicated non-blocking CUDA stream for reading scalar literals during AST predicate compilation so plan-time
/// compilation never touches CUDA legacy stream `0` (`cudaStreamSynchronize(0)` would stall concurrent GPU pipelines).
rmm::cuda_stream_view ast_compile_stream()
{
  static cudaStream_t const s = [] {
    cudaStream_t raw{};
    check_cuda(cudaStreamCreateWithFlags(&raw, cudaStreamNonBlocking), "cudaStreamCreateWithFlags(ast_compile_stream)");
    return raw;
  }();
  return rmm::cuda_stream_view{s};
}

/// Compile `native_filter` and `null_predicates` against `leaves` without `$ESPRESSO_CSD_CATALOG`.
native_compiled_predicates compile_native_csd_predicates(
  csd_native_filter_spec const* native_filter,
  std::span<csd_ki3_null_predicate const> null_predicates,
  std::vector<csd::GpuLeafSchema> const& leaves)
{
  native_compiled_predicates out;
  auto has_prune_col = [&](std::string_view col) noexcept {
    for (std::uint32_t i = 0; i < out.prune_spec.count; ++i) {
      if (col == out.prune_spec.predicates[i].column_name) { return true; }
    }
    return false;
  };
  auto has_fpga_col = [&](std::string_view col) noexcept {
    return std::any_of(out.fpga_predicates.begin(), out.fpga_predicates.end(), [&](auto const& p) {
      return p.column == col;
    });
  };

  if (native_filter != nullptr && native_filter->cudf_filter != nullptr) {
    auto compiled =
      ::espresso::cudf_io::compile_ast_filter_intervals(*native_filter->cudf_filter, leaves, true, ast_compile_stream());
    out.prune_spec                = compiled.prune_spec;
    out.needs_residual_gpu_filter = compiled.needs_residual_gpu_filter;
    out.fpga_predicates.reserve(compiled.fpga_predicates.size());
    for (auto& fp : compiled.fpga_predicates) {
      out.fpga_predicates.push_back({std::move(fp.column_name), 0, std::move(fp.intervals)});
    }
  }

  // Merge optional pre-filters (DuckDB `optional:` `IN` / range pushdowns and ready dynamic join bounds):
  // sound supersets enforced again upstream, so they prune row groups and FPGA rows without forcing residual re-eval.
  if (native_filter != nullptr && native_filter->optional_cudf_filter != nullptr) {
    auto opt_comp = ::espresso::cudf_io::compile_ast_filter_intervals(
      *native_filter->optional_cudf_filter, leaves, true, ast_compile_stream());
    for (std::uint32_t i = 0; i < opt_comp.prune_spec.count; ++i) {
      auto const& sp = opt_comp.prune_spec.predicates[i];
      if (out.prune_spec.count < csd::GPU_FOOTER_MAX_STAT_PREDS && !has_prune_col(sp.column_name)) {
        out.prune_spec.predicates[out.prune_spec.count++] = sp;
      }
    }
    for (auto& fp : opt_comp.fpga_predicates) {
      if (!has_fpga_col(fp.column_name)) {
        out.fpga_predicates.push_back({std::move(fp.column_name), 0, std::move(fp.intervals)});
      }
    }
  }

  if (native_filter != nullptr) {
    if (!native_filter->non_cudf_conjuncts_complete) { out.needs_residual_gpu_filter = true; }
    if (!native_filter->string_predicates.empty()) {
      if (csd_string_matcher_enabled()) {
        for (auto const& sp : native_filter->string_predicates) {
          if (!has_fpga_col(sp.column_name)) {
            out.fpga_predicates.push_back({sp.column_name, 0, sp.intervals});
          } else {
            out.needs_residual_gpu_filter = true;
          }
        }
      } else {
        out.needs_residual_gpu_filter = true;
      }
    }
  }

  for (auto const& np : null_predicates) {
    out.needs_residual_gpu_filter = true;
    if (out.prune_spec.count >= csd::GPU_FOOTER_MAX_STAT_PREDS ||
        np.column_name.size() >= csd::GPU_FOOTER_MAX_NAME_BYTES || has_prune_col(np.column_name)) {
      continue;
    }
    auto& dst = out.prune_spec.predicates[out.prune_spec.count++];
    std::memcpy(dst.column_name, np.column_name.data(), np.column_name.size());
    dst.column_name[np.column_name.size()] = '\0';
    dst.kind                               = np.expects_null ? 1 : 2;
    dst.interval_count                     = 0;
  }
  return out;
}

/// Evaluate whether an unfiltered non-rowid split should bypass the 141 MHz FPGA transcoder and stream directly over
/// `snvme -> BAR4 -> XDMA P2P -> GPU` cuDF decode (explicitly opt-in via `ESPRESSO_CSD_PASSTHROUGH=1` in native mode).
bool should_passthrough_split_to_snvme_gpu(
  std::span<parquet_source const> sources,
  std::vector<std::string> const& unique_cols,
  std::size_t num_fpga_predicates,
  bool has_deferral)
{
  if (!csd_native_enabled() || !csd_ki3_enabled() || has_deferral || num_fpga_predicates != 0u || unique_cols.empty() ||
      ::espresso::cudf_io::is_csd_strict_mode()) {
    return false;
  }
  // Why opt-in only in native mode: foreground `cudf::io::read_parquet` skips background `espresso_ki3_prefetcher`
  // Stage-A prefetch and incurs pixi `libcudf` `sm_80 -> sm_86` PTX JIT inside the timed query window (`~185-416 ms`).
  if (char const* pt_env = std::getenv("ESPRESSO_CSD_PASSTHROUGH");
      pt_env == nullptr || std::string_view(pt_env) != "1") {
    return false;
  }
  if (char const* cm_env = std::getenv("ESPRESSO_CSD_COST_MODEL");
      cm_env != nullptr && std::string_view(cm_env) == "0") {
    return false;
  }

  auto& gpu_rt                        = csd::GpuRuntime::get();
  std::uint32_t total_input_rgs       = 0u;
  std::uint32_t surviving_stat_rgs    = 0u;
  std::uint64_t split_proj_comp_bytes = 0ULL;
  std::uint64_t split_est_unc_bytes   = 0ULL;
  std::uint64_t split_mat_unc_bytes   = 0ULL;
  std::uint32_t split_card_mask       = 0u;
  bool has_reexpand_snappy_str        = false;
  std::size_t non_empty_files         = 0u;
  std::string first_non_empty_path;

  for (auto const& src : sources) {
    if (src.row_group_indices.empty() || !src.metadata) { continue; }
    std::string const fp = path_of(src);
    if (first_non_empty_path.empty()) { first_non_empty_path = fp; }
    ++non_empty_files;
    try {
      split_card_mask |= (1u << (gpu_rt.card_of_path(fp) % 8u));
    } catch (...) {
      return false;
    }

    auto const& footer = *src.metadata;
    total_input_rgs += static_cast<std::uint32_t>(footer.row_groups.size());
    surviving_stat_rgs += static_cast<std::uint32_t>(src.row_group_indices.size());
    for (cudf::size_type const rg_idx : src.row_group_indices) {
      auto const& rg = footer.row_groups[static_cast<std::size_t>(rg_idx)];
      for (auto const& col_name : unique_cols) {
        auto const it = std::find_if(rg.columns.begin(), rg.columns.end(), [&](ColumnChunk const& ch) {
          return ch.meta_data.path_in_schema.size() == 1u && ch.meta_data.path_in_schema.front() == col_name;
        });
        if (it == rg.columns.end()) { continue; }
        auto const& meta       = it->meta_data;
        auto const comp_bytes  = static_cast<std::uint64_t>(std::max<std::int64_t>(0, meta.total_compressed_size));
        auto const unc_bytes   = static_cast<std::uint64_t>(std::max<std::int64_t>(0, meta.total_uncompressed_size));
        bool const is_str_col  = (meta.type == cudf::io::parquet::Type::BYTE_ARRAY);
        std::uint64_t const row_mat_bytes =
          is_str_col
            ? ((meta.size_statistics && meta.size_statistics->unencoded_byte_array_data_bytes)
                 ? (static_cast<std::uint64_t>(*meta.size_statistics->unencoded_byte_array_data_bytes) +
                    static_cast<std::uint64_t>(rg.num_rows) * sizeof(cudf::size_type))
                 : unc_bytes)
            : (static_cast<std::uint64_t>(rg.num_rows) *
               static_cast<std::uint64_t>(cudf::size_of(csd_cudf_type(footer, col_name))));
        if (is_str_col && meta.codec == cudf::io::parquet::Compression::SNAPPY &&
            unique_cols.size() <= ::espresso::cudf_io::MAX_REEXPAND_PROJECTED_COLS &&
            unc_bytes >= ::espresso::cudf_io::MIN_REEXPAND_CHUNK_UNC_BYTES &&
            ::espresso::cudf_io::is_high_compression_snappy_string_chunk(comp_bytes, unc_bytes)) {
          has_reexpand_snappy_str = true;
        }
        split_proj_comp_bytes += comp_bytes;
        split_est_unc_bytes += unc_bytes;
        split_mat_unc_bytes += std::max<std::uint64_t>(unc_bytes, row_mat_bytes);
      }
    }
  }
  if (non_empty_files == 0u) { return false; }

  std::size_t eff_table_files   = non_empty_files;
  std::uint32_t dir_card_mask   = split_card_mask;
  try {
    std::uint32_t const sample_fid = gpu_rt.file_id_of_path(first_non_empty_path);
    auto const& dir_files          = gpu_rt.cached_files_in_dir(gpu_rt.logical_dir_of_file_id(sample_fid));
    if (!dir_files.empty()) {
      eff_table_files = std::max<std::size_t>(eff_table_files, dir_files.size());
      for (auto const& dp : dir_files) {
        dir_card_mask |= (1u << (gpu_rt.card_of_file_id(gpu_rt.file_id_of_path(dp)) % 8u));
      }
    }
  } catch (...) {
    return false;
  }

  std::uint64_t const tbl_scan_comp = (split_proj_comp_bytes * eff_table_files) / non_empty_files;
  std::uint64_t const tbl_mat_unc   = (split_mat_unc_bytes * eff_table_files) / non_empty_files;
  if (has_reexpand_snappy_str && tbl_mat_unc >= ::espresso::cudf_io::MIN_REEXPAND_TABLE_UNC_BYTES) {
    return true;
  }
  std::size_t const active_cards = std::max<std::size_t>(1u, static_cast<std::size_t>(std::popcount(dir_card_mask)));
  if (active_cards <= 2u && tbl_scan_comp <= (96ULL << 20)) {
    return true;
  }
  auto const decision = ::espresso::cudf_io::evaluate_physical_scan_passthrough_cost(
    /*strict_csd=*/false,
    /*emit_rowids=*/false,
    /*is_late_mat_pass2=*/false,
    total_input_rgs,
    surviving_stat_rgs,
    /*num_fpga_predicates=*/0u,
    tbl_scan_comp,
    tbl_mat_unc,
    split_proj_comp_bytes,
    split_est_unc_bytes,
    ::espresso::cudf_io::configured_min_offload_bytes());
  return decision.passthrough;
}

/// Forward declaration for empty-table fallback when a passthrough split has zero surviving row groups.
std::unique_ptr<cudf::table> make_empty_csd_output_table(
  FileMetaData const& footer,
  std::vector<std::string> const& target_column_names,
  late_mat::deferred_scan_output const* deferred);

/// Execute a passthrough-selected split via `espresso::cudf_io::try_read_parquet` (`snvme -> BAR4 -> XDMA P2P -> GPU`).
std::unique_ptr<cudf::table> execute_snvme_p2p_passthrough_split(
  std::span<parquet_source const> sources,
  std::vector<std::string> const& target_column_names,
  std::vector<std::string> const& kept_target_names,
  std::vector<std::string> const& unique_cols,
  late_mat::deferred_scan_output const* deferred,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  std::vector<std::string> file_paths;
  std::vector<std::vector<cudf::size_type>> rg_per_src;
  std::vector<std::uint32_t> file_ordinals;
  std::vector<csd::GpuHostParsedFooter> pre_footers;
  bool all_converted = true;

  for (auto const& src : sources) {
    if (src.row_group_indices.empty()) { continue; }
    file_paths.push_back(path_of(src));
    rg_per_src.push_back(src.row_group_indices);
    file_ordinals.push_back(src.file_table_index);
    if (all_converted && src.metadata) {
      if (auto converted = ::espresso::cudf_io::try_convert_file_metadata(*src.metadata); converted.has_value()) {
        pre_footers.push_back(std::move(*converted));
      } else {
        all_converted = false;
      }
    } else {
      all_converted = false;
    }
  }
  if (file_paths.empty()) {
    return make_empty_csd_output_table(*sources.front().metadata, target_column_names, deferred);
  }

  auto opts = cudf::io::parquet_reader_options::builder(cudf::io::source_info{file_paths})
                .row_groups(std::move(rg_per_src))
                .column_names(unique_cols)
                .build();
  ::espresso::cudf_io::csd_scan_options scan_opts{};
  scan_opts.emit_rowids         = false;
  scan_opts.strict_csd          = false;
  scan_opts.file_table_ordinals = std::move(file_ordinals);
  if (all_converted && pre_footers.size() == file_paths.size()) {
    scan_opts.pre_parsed_footers = std::move(pre_footers);
  }

  auto result = ::espresso::cudf_io::try_read_parquet(opts, scan_opts, rmm::cuda_stream_view{stream.get()}, mr);
  if (!result.has_value() || !result->tbl) {
    csd_fail("snvme P2P GPU passthrough returned empty result for SmartSSD split");
  }
  auto built_unique = result->tbl->release();
  if (built_unique.size() != unique_cols.size()) {
    csd_fail("snvme P2P GPU passthrough returned mismatched column count");
  }

  std::vector<std::unique_ptr<cudf::column>> kept_columns;
  kept_columns.reserve(kept_target_names.size());
  std::vector<std::optional<std::size_t>> first_position(unique_cols.size());
  for (auto const& name : kept_target_names) {
    auto const u = static_cast<std::size_t>(
      std::distance(unique_cols.begin(), std::find(unique_cols.begin(), unique_cols.end(), name)));
    if (!first_position[u].has_value()) {
      first_position[u] = kept_columns.size();
      kept_columns.push_back(std::move(built_unique.at(u)));
    } else {
      kept_columns.push_back(std::make_unique<cudf::column>(kept_columns[*first_position[u]]->view(), stream, mr));
    }
  }
  return std::make_unique<cudf::table>(std::move(kept_columns));
}

/// Shared split request assembly result used by both `stage_csd_fpga_ki3` and `materialize_csd_fpga`.
struct csd_prepared_split_requests {
  std::vector<std::string> kept_target_names;
  std::vector<std::string> unique_cols;
  std::vector<csd::FileScanRequest> file_requests;
  std::vector<std::unordered_map<std::uint32_t, std::size_t>> column_of_chunk_per_source;
  read_accounting accounting;
  std::size_t num_fpga_predicates = 0;
  bool passthrough_to_gpu         = false;
  bool needs_residual_gpu_filter  = false;
};

/// Build per-file `RowGroupJob` and `ChunkJob` lists (from `native_filter` in native mode, or `$ESPRESSO_CSD_CATALOG`
/// in legacy mode) and record chunk/page accounting once for a split.
csd_prepared_split_requests build_csd_split_requests(
  std::span<parquet_source const> sources,
  std::vector<std::string> const& target_column_names,
  late_mat::deferred_scan_output const* deferred,
  csd_native_filter_spec const* native_filter)
{
  csd_prepared_split_requests prep;
  bool const has_deferral = deferred != nullptr && !deferred->empty();

  prep.kept_target_names.reserve(target_column_names.size());
  for (std::size_t i = 0; i < target_column_names.size(); ++i) {
    if (has_deferral && deferred->defers(i)) { continue; }
    prep.kept_target_names.push_back(target_column_names[i]);
  }
  for (auto const& name : prep.kept_target_names) {
    if (std::find(prep.unique_cols.begin(), prep.unique_cols.end(), name) == prep.unique_cols.end()) {
      prep.unique_cols.push_back(name);
    }
  }

  std::vector<csd_catalog_predicate> active_predicates;
  if (!csd_native_enabled()) {
    csd_fail("sirius-eval CSD scan requires ESPRESSO_CSD_NATIVE=1 (legacy per-query catalog path was removed)");
  }
  if (native_filter != nullptr && native_filter->has_precompiled_fpga_plan) {
    prep.needs_residual_gpu_filter = native_filter->precompiled_needs_residual;
    active_predicates.reserve(native_filter->precompiled_fpga_predicates.size());
    for (auto const& sp : native_filter->precompiled_fpga_predicates) {
      active_predicates.push_back({sp.column_name, 0, sp.intervals});
    }
  } else {
    FileMetaData const* sample_meta = nullptr;
    for (auto const& src : sources) {
      if (src.metadata) {
        sample_meta = src.metadata.get();
        break;
      }
    }
    if (sample_meta == nullptr) { csd_fail("native CSD split has no Parquet FileMetaData"); }
    auto const converted = ::espresso::cudf_io::try_convert_file_metadata(*sample_meta);
    if (!converted.has_value()) { csd_fail("native CSD split has unsupported nested/wide Parquet schema"); }
    auto compiled                  = compile_native_csd_predicates(native_filter, {}, converted->leaves);
    prep.needs_residual_gpu_filter = compiled.needs_residual_gpu_filter;
    active_predicates              = std::move(compiled.fpga_predicates);
  }
  prep.num_fpga_predicates = active_predicates.size();
  if (should_passthrough_split_to_snvme_gpu(sources, prep.unique_cols, prep.num_fpga_predicates, has_deferral)) {
    prep.passthrough_to_gpu = true;
    return prep;
  }

  prep.file_requests.resize(sources.size());
  prep.column_of_chunk_per_source.resize(sources.size());
  for (std::size_t s = 0; s < sources.size(); ++s) {
    auto const& src            = sources[s];
    auto const& footer         = *src.metadata;
    prep.file_requests[s].path = path_of(src);
    if (src.row_group_indices.empty()) { continue; }
    auto const optional_columns = parse_optional_leaf_columns(src.original_schema);
    std::uint32_t chunk_id      = 0;
    for (auto const rg : src.row_group_indices) {
      auto const rg_rows = static_cast<std::uint64_t>(footer.row_groups[static_cast<std::size_t>(rg)].num_rows);
      csd::RowGroupJob job{static_cast<std::uint32_t>(rg), rg_rows, {}};
      std::vector<std::string> counted;
      auto count_chunk = [&](ColumnChunk const* chunk, std::string const& name) {
        if (std::find(counted.begin(), counted.end(), name) != counted.end()) { return; }
        counted.push_back(name);
        auto const pages = data_page_count(chunk->meta_data);
        prep.accounting.add_chunk(
          *chunk, 0, static_cast<std::uint64_t>(chunk->meta_data.total_compressed_size), pages, pages);
      };
      for (auto const& pred : active_predicates) {
        ColumnChunk const* chunk = nullptr;
        job.chunks.push_back(csd_chunk_job(footer, rg, pred.column, chunk_id++, true, optional_columns, &chunk));
        job.chunks.back().intervals = pred.intervals;
        count_chunk(chunk, pred.column);
      }
      for (std::size_t u = 0; u < prep.unique_cols.size(); ++u) {
        ColumnChunk const* chunk                       = nullptr;
        prep.column_of_chunk_per_source[s][chunk_id]   = u;
        job.chunks.push_back(
          csd_chunk_job(footer, rg, prep.unique_cols[u], chunk_id++, false, optional_columns, &chunk));
        count_chunk(chunk, prep.unique_cols[u]);
      }
      prep.file_requests[s].row_groups.push_back(std::move(job));
    }
  }
  return prep;
}

/// Build an empty schema-matching `cudf::table` when every slice in a split was statistics-pruned to zero row groups.
std::unique_ptr<cudf::table> make_empty_csd_output_table(
  FileMetaData const& footer,
  std::vector<std::string> const& target_column_names,
  late_mat::deferred_scan_output const* deferred)
{
  bool const has_deferral = deferred != nullptr && !deferred->empty();
  if (target_column_names.empty()) {
    std::vector<std::unique_ptr<cudf::column>> carrier;
    carrier.push_back(cudf::make_empty_column(cudf::data_type{cudf::type_id::INT8}));
    return std::make_unique<cudf::table>(std::move(carrier));
  }
  std::vector<std::unique_ptr<cudf::column>> empty_cols;
  empty_cols.reserve(target_column_names.size());
  for (std::size_t i = 0; i < target_column_names.size(); ++i) {
    if (has_deferral && deferred->defers(i)) {
      auto const dtype = (i == deferred->rowid_position()) ? cudf::data_type{deferred->rowid_type}
                                                           : cudf::data_type{late_mat::kPlaceholderType};
      empty_cols.push_back(cudf::make_empty_column(dtype));
    } else {
      empty_cols.push_back(cudf::make_empty_column(csd_cudf_type(footer, target_column_names[i])));
    }
  }
  return std::make_unique<cudf::table>(std::move(empty_cols));
}

/// Shared output-table assembly for `unpack_csd_fpga_ki3` and `materialize_csd_fpga`: duplicates repeated projected
/// columns, records scan counters, and splices 64-bit hardware `rowid` + zero `INT8` placeholders when `deferred` is set.
std::unique_ptr<cudf::table> finish_csd_output_table(
  std::span<parquet_source const> sources,
  std::vector<std::string> const& target_column_names,
  std::vector<std::string> const& kept_target_names,
  std::vector<std::string> const& unique_cols,
  late_mat::deferred_scan_output const* deferred,
  std::vector<std::unique_ptr<cudf::column>>&& built_unique,
  std::unique_ptr<cudf::column>&& rowid_col,
  std::uint64_t total_rows,
  read_accounting const& accounting,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  bool const has_deferral = deferred != nullptr && !deferred->empty();
  auto make_scalar_i8_col = [&](std::uint64_t num_rows) {
    cudf::numeric_scalar<std::int8_t> zero(0, true, stream, mr);
    return cudf::make_column_from_scalar(zero, static_cast<cudf::size_type>(num_rows), stream, mr);
  };

  if (target_column_names.empty()) {
    std::vector<std::unique_ptr<cudf::column>> carrier;
    carrier.push_back(make_scalar_i8_col(total_rows));
    auto out_table = std::make_unique<cudf::table>(std::move(carrier));
    record_scan_counters(accounting, sources, kept_target_names, out_table->view(), stream);
    return out_table;
  }

  std::vector<std::unique_ptr<cudf::column>> kept_columns;
  kept_columns.reserve(kept_target_names.size());
  std::vector<std::optional<std::size_t>> first_position(unique_cols.size());
  for (auto const& name : kept_target_names) {
    auto const u = static_cast<std::size_t>(
      std::distance(unique_cols.begin(), std::find(unique_cols.begin(), unique_cols.end(), name)));
    if (!first_position[u].has_value()) {
      first_position[u] = kept_columns.size();
      kept_columns.push_back(std::move(built_unique.at(u)));
    } else {
      kept_columns.push_back(std::make_unique<cudf::column>(kept_columns[*first_position[u]]->view(), stream, mr));
    }
  }

  if (!has_deferral) {
    auto out_table = std::make_unique<cudf::table>(std::move(kept_columns));
    record_scan_counters(accounting, sources, kept_target_names, out_table->view(), stream);
    return out_table;
  }

  // Record counters over the physically materialized columns before splicing in the rowid & placeholders.
  // Why no `add_espresso_flow_bytes(gpu_materialized, ...)`: `csd_gpu_runtime.cu` already accounts for the
  // materialized `rowid` column bytes during Pass-1 unpack; adding them again here would double-count.
  {
    std::vector<cudf::column_view> kept_views;
    kept_views.reserve(kept_columns.size());
    for (auto const& c : kept_columns) { kept_views.push_back(c->view()); }
    cudf::table_view const kept_tv(kept_views);
    record_scan_counters(accounting, sources, kept_target_names, kept_tv, stream);
    ::espresso::add_bytes(::espresso::byte_counter::decoded_materialized, total_rows * sizeof(std::uint64_t));
  }

  if (!rowid_col || static_cast<std::uint64_t>(rowid_col->size()) != total_rows) {
    csd_fail("missing or mis-sized rowid column for deferred CSD scan");
  }
  std::vector<std::unique_ptr<cudf::column>> full_columns;
  full_columns.reserve(target_column_names.size());
  std::size_t kept_cursor = 0;
  for (std::size_t i = 0; i < target_column_names.size(); ++i) {
    if (deferred->defers(i)) {
      if (i == deferred->rowid_position()) {
        full_columns.push_back(std::move(rowid_col));
      } else {
        full_columns.push_back(make_scalar_i8_col(total_rows));
      }
    } else {
      full_columns.push_back(std::move(kept_columns.at(kept_cursor++)));
    }
  }
  return std::make_unique<cudf::table>(std::move(full_columns));
}

/// Read Parquet footers via GPU NVMe (`QP_0`), parse Thrift `FileMetaData` on the GPU, populate the persistent footer
/// cache (unless `ESPRESSO_CSD_CLEAR_FOOTER_CACHE=1`), and prune row groups against AST/catalog intervals and nulls.
std::vector<csd_ki3_planned_file> csd_ki3_plan_table_files_impl(
  std::vector<std::string> const& file_paths,
  std::vector<std::string> const& target_column_names,
  std::vector<csd_ki3_null_predicate> const& null_predicates,
  csd_native_filter_spec* native_filter,
  bool preplan_only)
{
  if (file_paths.empty()) { return {}; }
  csd_fpga_open_once();

  struct Ki3IntraQueryCachedFile {
    csd::GpuHostParsedFooter raw_footer;
    std::shared_ptr<cudf::io::parquet::FileMetaData const> file_metadata;
    std::vector<uint8_t> original_schema;
    std::vector<uint8_t> original_logical_annotations;
    std::size_t footer_byte_len = 0;
  };
  static std::mutex g_ki3_query_cache_mutex;
  static std::uint64_t g_ki3_cached_epoch = 0;
  static std::unordered_map<std::string, std::shared_ptr<Ki3IntraQueryCachedFile const>> g_ki3_file_cache;

  auto build_cached_entry = [](csd::GpuHostParsedFooter&& gf, std::string const& path) {
    auto entry     = std::make_shared<Ki3IntraQueryCachedFile>();
    auto meta      = std::make_shared<cudf::io::parquet::FileMetaData>();
    meta->version  = static_cast<int32_t>(gf.version);
    meta->num_rows = static_cast<int64_t>(gf.num_rows);
    meta->schema.resize(1 + gf.num_leaf_cols);
    entry->original_logical_annotations.reserve(1 + gf.num_leaf_cols);

    auto& root           = meta->schema[0];
    root.type            = cudf::io::parquet::Type::UNDEFINED;
    root.repetition_type = cudf::io::parquet::FieldRepetitionType::REQUIRED;
    root.name            = "schema";
    root.num_children    = static_cast<int32_t>(gf.num_leaf_cols);
    root.children_idx.reserve(gf.num_leaf_cols);
    for (std::uint32_t c = 0; c < gf.num_leaf_cols; ++c) {
      root.children_idx.push_back(static_cast<cudf::size_type>(1 + c));
    }
    entry->original_logical_annotations.push_back(gf.root_has_logical);

    for (std::uint32_t c = 0; c < gf.num_leaf_cols; ++c) {
      auto const& ls            = gf.leaves[c];
      auto& elem                = meta->schema[1 + c];
      elem.type                 = static_cast<cudf::io::parquet::Type>(ls.physical_type);
      elem.type_length          = ls.type_length;
      elem.repetition_type      = ls.max_definition_level ? cudf::io::parquet::FieldRepetitionType::OPTIONAL
                                                          : cudf::io::parquet::FieldRepetitionType::REQUIRED;
      elem.name                 = ls.name;
      elem.num_children         = 0;
      elem.parent_idx           = 0;
      elem.max_definition_level = ls.max_definition_level;
      elem.max_repetition_level = 0;
      if (ls.converted_type >= 0) {
        elem.converted_type = static_cast<cudf::io::parquet::ConvertedType>(ls.converted_type);
      }
      elem.decimal_scale     = ls.decimal_scale;
      elem.decimal_precision = ls.decimal_precision;
      if (ls.has_field_id) { elem.field_id = ls.field_id; }
      if (ls.has_logical_annotation) {
        switch (ls.logical_kind) {
          case csd::GPU_LOGICAL_UTF8:
            elem.logical_type = cudf::io::parquet::LogicalType(cudf::io::parquet::LogicalType::STRING);
            break;
          case csd::GPU_LOGICAL_DECIMAL:
            elem.logical_type =
              cudf::io::parquet::LogicalType(cudf::io::parquet::DecimalType{ls.decimal_scale, ls.decimal_precision});
            break;
          case csd::GPU_LOGICAL_DATE:
            elem.logical_type = cudf::io::parquet::LogicalType(cudf::io::parquet::LogicalType::DATE);
            break;
          case csd::GPU_LOGICAL_INTEGER:
            elem.logical_type =
              cudf::io::parquet::LogicalType(cudf::io::parquet::IntType{ls.int_bit_width, ls.int_is_signed != 0});
            break;
          case csd::GPU_LOGICAL_TIMESTAMP: {
            auto const unit = ls.ts_unit == 1u   ? cudf::io::parquet::TimeUnit::MILLIS
                              : ls.ts_unit == 3u ? cudf::io::parquet::TimeUnit::NANOS
                                                 : cudf::io::parquet::TimeUnit::MICROS;
            elem.logical_type = cudf::io::parquet::LogicalType(
              cudf::io::parquet::TimestampType{ls.ts_is_utc != 0, cudf::io::parquet::TimeUnit{unit}});
            break;
          }
          default: csd_fail("unsupported Parquet LogicalType in " + path);
        }
      }
      entry->original_logical_annotations.push_back(ls.has_logical_annotation);
    }

    meta->row_groups.resize(gf.num_row_groups);
    for (std::uint32_t rg = 0; rg < gf.num_row_groups; ++rg) {
      auto& rg_out           = meta->row_groups[rg];
      rg_out.num_rows        = static_cast<int64_t>(gf.rg_rows[rg]);
      rg_out.total_byte_size = static_cast<int64_t>(gf.rg_total_byte_size[rg]);
      rg_out.columns.resize(gf.num_leaf_cols);
      for (std::uint32_t c = 0; c < gf.num_leaf_cols; ++c) {
        auto const& cm                        = gf.chunks[std::size_t(rg) * gf.num_leaf_cols + c];
        auto& col                             = rg_out.columns[c];
        col.schema_idx                        = static_cast<int>(1 + c);
        col.meta_data.type                    = static_cast<cudf::io::parquet::Type>(cm.physical_type);
        col.meta_data.codec                   = static_cast<cudf::io::parquet::Compression>(cm.codec);
        col.meta_data.path_in_schema          = {std::string(gf.leaves[c].name)};
        col.meta_data.num_values              = static_cast<int64_t>(cm.num_values);
        col.meta_data.total_uncompressed_size = static_cast<int64_t>(cm.uncompressed_bytes);
        col.meta_data.total_compressed_size   = static_cast<int64_t>(cm.compressed_bytes);
        col.meta_data.data_page_offset =
          cm.data_page_offset != 0 ? cm.data_page_offset : static_cast<int64_t>(cm.file_offset);
        col.meta_data.dictionary_page_offset = cm.dictionary_page_offset;
        for (unsigned bit = 0; bit < static_cast<unsigned>(cudf::io::parquet::Encoding::NUM_ENCODINGS); ++bit) {
          if (cm.encodings_mask & (1u << bit)) {
            col.meta_data.encodings.push_back(static_cast<cudf::io::parquet::Encoding>(bit));
          }
        }
        if (cm.has_null_count) { col.meta_data.statistics.null_count = cm.null_count; }
        if (cm.pages_total > 0) {
          col.meta_data.encoding_stats = std::vector<cudf::io::parquet::PageEncodingStats>{
            {cudf::io::parquet::PageType::DATA_PAGE,
             cudf::io::parquet::Encoding::PLAIN,
             static_cast<int32_t>(cm.pages_total)}};
        }
        if (cm.unencoded_byte_array_len > 0) {
          cudf::io::parquet::SizeStatistics sz;
          sz.unencoded_byte_array_data_bytes = static_cast<int64_t>(cm.unencoded_byte_array_len);
          col.meta_data.size_statistics      = std::move(sz);
        }
      }
    }

    detail::resolve_parquet_footer_len_and_schema(path, gf.footer_byte_len, gf.raw_schema);
    gf.raw_schema_len      = static_cast<std::uint32_t>(gf.raw_schema.size());
    entry->file_metadata   = std::move(meta);
    entry->original_schema = gf.raw_schema;
    entry->footer_byte_len = gf.footer_byte_len;
    entry->raw_footer      = std::move(gf);
    return std::shared_ptr<Ki3IntraQueryCachedFile const>(std::move(entry));
  };

  std::uint64_t const cur_epoch = ::espresso::active_query_epoch();
  std::vector<std::shared_ptr<Ki3IntraQueryCachedFile const>> entries(file_paths.size());
  {
    // Persistent immutable Parquet footer cache (`0.00 ms` repeat parsing); only wiped when
    // `ESPRESSO_CSD_CLEAR_FOOTER_CACHE=1` explicitly requests per-query cache eviction.
    std::lock_guard const lk(g_ki3_query_cache_mutex);
    char const* clear_env = std::getenv("ESPRESSO_CSD_CLEAR_FOOTER_CACHE");
    if (clear_env != nullptr && std::string_view(clear_env) == "1" && g_ki3_cached_epoch != cur_epoch) {
      g_ki3_file_cache.clear();
      g_ki3_cached_epoch = cur_epoch;
    }
    std::vector<std::string> missing_paths;
    std::vector<std::size_t> missing_indices;
    for (std::size_t i = 0; i < file_paths.size(); ++i) {
      auto const it = g_ki3_file_cache.find(file_paths[i]);
      if (it != g_ki3_file_cache.end()) {
        entries[i] = it->second;
      } else {
        missing_paths.push_back(file_paths[i]);
        missing_indices.push_back(i);
      }
    }
    if (!missing_paths.empty()) {
      // Parse with an empty prune spec so every row group's metadata is cached completely for multi-scan reuse.
      csd::GpuStatPruneSpec const unpruned_spec{};
      auto parsed_missing     = csd::GpuRuntime::get().plan_files_on_gpu(missing_paths, unpruned_spec);
      std::size_t const m_cnt = missing_paths.size();
      std::vector<std::shared_ptr<Ki3IntraQueryCachedFile const>> built_vec(m_cnt);
      if (m_cnt >= KI3_FOOTER_PARALLEL_MIN_FILES) {
        std::size_t const n_workers = std::min<std::size_t>(KI3_FOOTER_MAX_BUILD_WORKERS, m_cnt);
        std::atomic<std::size_t> next_m{0};
        std::vector<std::thread> workers;
        workers.reserve(n_workers);
        for (std::size_t w = 0; w < n_workers; ++w) {
          workers.emplace_back([&]() {
            while (true) {
              std::size_t const m = next_m.fetch_add(1u, std::memory_order_relaxed);
              if (m >= m_cnt) { break; }
              built_vec[m] = build_cached_entry(std::move(parsed_missing[m]), missing_paths[m]);
            }
          });
        }
        for (auto& th : workers) { th.join(); }
      } else {
        for (std::size_t m = 0; m < m_cnt; ++m) {
          built_vec[m] = build_cached_entry(std::move(parsed_missing[m]), missing_paths[m]);
        }
      }
      for (std::size_t m = 0; m < m_cnt; ++m) {
        g_ki3_file_cache[missing_paths[m]] = built_vec[m];
        entries[missing_indices[m]]        = std::move(built_vec[m]);
      }
    }
  }

  if (preplan_only) { return {}; }

  csd::GpuStatPruneSpec spec{};
  {
    auto compiled = compile_native_csd_predicates(native_filter, null_predicates, entries.front()->raw_footer.leaves);
    spec          = compiled.prune_spec;
    if (native_filter != nullptr) {
      native_filter->has_precompiled_fpga_plan  = true;
      native_filter->precompiled_needs_residual = compiled.needs_residual_gpu_filter;
      native_filter->precompiled_fpga_predicates.clear();
      native_filter->precompiled_fpga_predicates.reserve(compiled.fpga_predicates.size());
      for (auto& fp : compiled.fpga_predicates) {
        native_filter->precompiled_fpga_predicates.push_back({std::move(fp.column), std::move(fp.intervals)});
      }
    }
  }

  std::vector<csd_ki3_planned_file> planned(entries.size());
  std::uint64_t total_rgs_count = 0;
  for (std::size_t f = 0; f < entries.size(); ++f) {
    auto const& ce = *entries[f];
    if (ce.footer_byte_len == 0u || ce.original_schema.empty()) {
      csd_fail("cached Parquet footer entry missing approval bytes or schema for " + file_paths[f]);
    }
    std::uint32_t mask = 0;
    if (!csd::prune_host_parsed_footer(spec, ce.raw_footer, mask)) {
      csd_fail("predicate column missing in cached Parquet footer of " + file_paths[f]);
    }
    auto& out_file                        = planned[f];
    out_file.file_metadata                = ce.file_metadata;
    out_file.original_schema              = ce.original_schema;
    out_file.original_logical_annotations = ce.original_logical_annotations;
    out_file.footer_byte_len              = ce.footer_byte_len;
    for (std::uint32_t rg = 0; rg < ce.raw_footer.num_row_groups; ++rg) {
      if ((mask & (1u << rg)) != 0u) { out_file.retained_row_groups.push_back(static_cast<cudf::size_type>(rg)); }
    }
    total_rgs_count += ce.raw_footer.num_row_groups;
  }
  ::espresso::add_count(::espresso::event_counter::row_groups_total, total_rgs_count);
  return planned;
}

}  // namespace

void csd_fpga_open()
{
  csd_fpga_open_once();
  if (!csd_native_enabled() || !csd_ki3_gpu_footer_enabled()) { return; }
  char const* clear_env = std::getenv("ESPRESSO_CSD_CLEAR_FOOTER_CACHE");
  if (clear_env != nullptr && std::string_view(clear_env) == "1") { return; }
  char const* view_roots = std::getenv("ESPRESSO_CSD_VIEW_ROOT");
  if (view_roots == nullptr || *view_roots == '\0') { return; }

  // Pre-build `g_ki3_file_cache` for configured view roots during cold engine initialization so the first query window
  // hits already-constructed `FileMetaData` descriptors in memory (`0.00 ms` footer I/O and host metadata build).
  static std::once_flag warm_view_cache_once;
  std::call_once(warm_view_cache_once, [view_roots] {
    std::vector<std::string> warm_files;
    std::string_view rem(view_roots);
    while (!rem.empty()) {
      std::size_t const pos  = rem.find(':');
      std::string const root = std::string(pos == std::string_view::npos ? rem : rem.substr(0, pos));
      if (!root.empty()) {
        std::error_code ec;
        for (auto const& ent : std::filesystem::recursive_directory_iterator(root, ec)) {
          if (ec) { break; }
          if (ent.path().extension() == ".parquet") {
            warm_files.push_back(ent.path().lexically_normal().string());
          }
        }
      }
      if (pos == std::string_view::npos) { break; }
      rem.remove_prefix(pos + 1);
    }
    if (!warm_files.empty()) {
      std::sort(warm_files.begin(), warm_files.end());
      csd_ki3_preplan_query_files(warm_files);
    }
  });
}

bool csd_native_enabled() noexcept
{
  char const* env = std::getenv("ESPRESSO_CSD_NATIVE");
  return env != nullptr && std::string_view(env) == "1";
}

bool csd_fpga_enabled() noexcept
{
  return csd_native_enabled();
}

bool csd_ki3_enabled() noexcept
{
  if (!csd_fpga_enabled()) { return false; }
  char const* env = std::getenv("ESPRESSO_CSD_KI3");
  if (env == nullptr || *env == '\0') { return csd_native_enabled(); }
  return std::string_view(env) == "1";
}

bool csd_ki3_gpu_footer_enabled() noexcept
{
  if (!csd_ki3_enabled()) { return false; }
  char const* env = std::getenv("ESPRESSO_CSD_KI3_HOST_FOOTER");
  return env == nullptr || std::string_view(env) != "1";
}

bool csd_late_mat_enabled() noexcept
{
  char const* lm = std::getenv("ESPRESSO_CSD_LATE_MAT");
  if (lm == nullptr || std::string_view(lm) != "1") { return false; }
  if (csd_fpga_enabled()) { return true; }
  char const* enable = std::getenv("ESPRESSO_CSD_ENABLE");
  return enable != nullptr && std::string_view(enable) == "1";
}

std::unique_ptr<cudf::table> materialize_csd_ast_pass1_with_rowids(
  std::span<parquet_source const> sources,
  std::vector<std::string> const& target_column_names,
  late_mat::deferred_scan_output const* deferred,
  cudf::ast::expression const* filter_root,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  if (sources.empty()) { return nullptr; }
  bool const has_deferral = deferred != nullptr && !deferred->empty();
  bool const all_empty    = std::all_of(
    sources.begin(), sources.end(), [](parquet_source const& s) { return s.row_group_indices.empty(); });
  if (all_empty) {
    return make_empty_csd_output_table(*sources.front().metadata, target_column_names, deferred);
  }

  std::vector<std::string> kept_target_names;
  kept_target_names.reserve(target_column_names.size());
  for (std::size_t i = 0; i < target_column_names.size(); ++i) {
    if (has_deferral && deferred->defers(i)) { continue; }
    kept_target_names.push_back(target_column_names[i]);
  }

  std::vector<std::string> file_paths;
  std::vector<std::vector<cudf::size_type>> rg_per_src;
  std::vector<std::uint32_t> file_ordinals;
  file_paths.reserve(sources.size());
  rg_per_src.reserve(sources.size());
  file_ordinals.reserve(sources.size());
  for (auto const& src : sources) {
    if (src.row_group_indices.empty()) { continue; }
    file_paths.push_back(path_of(src));
    rg_per_src.push_back(src.row_group_indices);
    file_ordinals.push_back(src.file_table_index);
  }

  // Pass 1 routes through `espresso::cudf_io::read_parquet_with_csd_rowids` (resolved into `LD_PRELOAD`ed
  // `libcudf.so`'s single `GpuRuntime` singleton) so filter predicates compile directly from cuDF AST with zero catalog.
  auto opts = cudf::io::parquet_reader_options::builder(cudf::io::source_info{file_paths})
                .row_groups(std::move(rg_per_src))
                .column_names(kept_target_names)
                .build();
  if (filter_root != nullptr) { opts.set_filter(*filter_root); }

  ::espresso::cudf_io::csd_scan_options scan_opts{};
  scan_opts.emit_rowids          = has_deferral;
  scan_opts.magic_tag_rowid      = false;
  scan_opts.prepend_rowid_column = false;
  scan_opts.strict_csd           = true;
  scan_opts.file_table_ordinals  = std::move(file_ordinals);
  // Reuse Sirius's already-parsed `FileMetaData`s so Pass-1 avoids NVMe footer re-reads and GPU Thrift re-parsing.
  {
    std::vector<::espresso::csd::GpuHostParsedFooter> pre_footers;
    pre_footers.reserve(file_paths.size());
    bool all_converted = true;
    for (auto const& src : sources) {
      if (src.row_group_indices.empty()) { continue; }
      if (!src.metadata) {
        all_converted = false;
        break;
      }
      auto converted = ::espresso::cudf_io::try_convert_file_metadata(*src.metadata);
      if (!converted.has_value()) {
        all_converted = false;
        break;
      }
      pre_footers.push_back(std::move(*converted));
    }
    if (all_converted && pre_footers.size() == file_paths.size()) {
      scan_opts.pre_parsed_footers = std::move(pre_footers);
    }
  }

  auto result = ::espresso::cudf_io::read_parquet_with_csd_rowids(
    opts, scan_opts, rmm::cuda_stream_view{stream.get()}, mr);
  auto returned_cols = result.tbl->release();

  if (!has_deferral) { return std::make_unique<cudf::table>(std::move(returned_cols)); }
  if (returned_cols.size() != kept_target_names.size() + 1u) {
    csd_fail("materialize_csd_ast_pass1_with_rowids: unexpected returned column count");
  }

  auto rowid_col = std::move(returned_cols.back());
  returned_cols.pop_back();
  auto const total_rows = static_cast<cudf::size_type>(rowid_col->size());

  auto make_scalar_i8_col = [&](cudf::size_type num_rows) {
    cudf::numeric_scalar<std::int8_t> zero(0, true, stream, mr);
    return cudf::make_column_from_scalar(zero, num_rows, stream, mr);
  };

  std::vector<std::unique_ptr<cudf::column>> full_columns;
  full_columns.reserve(target_column_names.size());
  std::size_t kept_cursor = 0;
  for (std::size_t i = 0; i < target_column_names.size(); ++i) {
    if (deferred->defers(i)) {
      if (i == deferred->rowid_position()) {
        full_columns.push_back(std::move(rowid_col));
      } else {
        full_columns.push_back(make_scalar_i8_col(total_rows));
      }
    } else {
      full_columns.push_back(std::move(returned_cols.at(kept_cursor++)));
    }
  }
  return std::make_unique<cudf::table>(std::move(full_columns));
}

std::vector<csd_ki3_planned_file> csd_ki3_plan_table_files(
  std::vector<std::string> const& file_paths,
  std::vector<std::string> const& target_column_names,
  std::vector<csd_ki3_null_predicate> const& null_predicates,
  csd_native_filter_spec* native_filter)
{
  return csd_ki3_plan_table_files_impl(file_paths, target_column_names, null_predicates, native_filter, false);
}

void csd_precompile_native_filter_from_footer(
  cudf::io::parquet::FileMetaData const& footer,
  std::span<csd_ki3_null_predicate const> null_predicates,
  csd_native_filter_spec& native_filter)
{
  if (native_filter.has_precompiled_fpga_plan) { return; }
  auto const converted = ::espresso::cudf_io::try_convert_file_metadata(footer);
  if (!converted.has_value()) { csd_fail("native CSD scan has unsupported nested/wide Parquet schema"); }
  auto compiled = compile_native_csd_predicates(&native_filter, null_predicates, converted->leaves);
  native_filter.has_precompiled_fpga_plan  = true;
  native_filter.precompiled_needs_residual = compiled.needs_residual_gpu_filter;
  native_filter.precompiled_fpga_predicates.clear();
  native_filter.precompiled_fpga_predicates.reserve(compiled.fpga_predicates.size());
  for (auto& fp : compiled.fpga_predicates) {
    native_filter.precompiled_fpga_predicates.push_back({std::move(fp.column), std::move(fp.intervals)});
  }
}

void csd_ki3_preplan_query_files(std::vector<std::string> const& file_paths)
{
  if (!csd_ki3_gpu_footer_enabled() || file_paths.empty()) { return; }
  std::vector<std::string> unique_paths;
  unique_paths.reserve(file_paths.size());
  std::unordered_set<std::string> seen;
  seen.reserve(file_paths.size());
  for (auto const& p : file_paths) {
    if (seen.insert(p).second) { unique_paths.push_back(p); }
  }
  (void)csd_ki3_plan_table_files_impl(unique_paths, {}, {}, nullptr, true);
}

struct csd_fpga_ki3_staged::AccountingHolder {
  read_accounting value;
};

csd_fpga_ki3_staged stage_csd_fpga_ki3(
  std::vector<parquet_source> sources,
  std::vector<std::string> target_column_names,
  late_mat::deferred_scan_output const* deferred,
  csd::GpuStageAEvacOptions const& evac_opts,
  csd_native_filter_spec const* native_filter)
{
  csd_fpga_ki3_staged out;
  out.sources             = std::move(sources);
  out.target_column_names = std::move(target_column_names);
  out.deferred            = deferred;
  if (out.sources.empty()) {
    out.all_empty = true;
    return out;
  }
  require_same_parquet_schema(out.sources);
  csd_fpga_open_once();

  bool const has_deferral = deferred != nullptr && !deferred->empty();
  out.all_empty           = std::all_of(
    out.sources.begin(), out.sources.end(), [](parquet_source const& s) { return s.row_group_indices.empty(); });
  if (out.all_empty) { return out; }

  auto prep                     = build_csd_split_requests(out.sources, out.target_column_names, deferred, native_filter);
  out.kept_target_names         = std::move(prep.kept_target_names);
  out.unique_cols               = std::move(prep.unique_cols);
  out.passthrough_to_gpu        = prep.passthrough_to_gpu;
  out.needs_residual_gpu_filter = prep.needs_residual_gpu_filter;
  if (out.passthrough_to_gpu) { return out; }

  out.accounting = std::make_shared<csd_fpga_ki3_staged::AccountingHolder>(
    csd_fpga_ki3_staged::AccountingHolder{std::move(prep.accounting)});

  std::vector<csd::GpuSplitFileSlice> split_files;
  split_files.reserve(prep.file_requests.size());
  for (std::size_t s = 0; s < prep.file_requests.size(); ++s) {
    if (prep.file_requests[s].row_groups.empty()) { continue; }
    split_files.push_back(
      {std::move(prep.file_requests[s].path), std::move(prep.file_requests[s].row_groups), out.sources[s].file_table_index});
  }

  auto const& footer = *out.sources.front().metadata;
  std::vector<cudf::data_type> types;
  types.reserve(out.unique_cols.size());
  for (auto const& name : out.unique_cols) { types.push_back(csd_cudf_type(footer, name)); }

  csd::GpuSplitScanOptions scan_opts{};
  scan_opts.emit_rowids = has_deferral;
  out.runtime_staged =
    csd::GpuRuntime::get().scan_split_stage_a(split_files, types, out.unique_cols, scan_opts, evac_opts);
  return out;
}

std::unique_ptr<cudf::table> unpack_csd_fpga_ki3(
  csd_fpga_ki3_staged&& staged,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  if (staged.sources.empty()) { return nullptr; }
  if (staged.all_empty) {
    return make_empty_csd_output_table(*staged.sources.front().metadata, staged.target_column_names, staged.deferred);
  }
  if (staged.passthrough_to_gpu) {
    return execute_snvme_p2p_passthrough_split(staged.sources,
                                               staged.target_column_names,
                                               staged.kept_target_names,
                                               staged.unique_cols,
                                               staged.deferred,
                                               stream,
                                               mr);
  }

  auto scanned     = csd::GpuRuntime::get().unpack_split_stage_b(std::move(staged.runtime_staged), stream, mr);
  auto& accounting = staged.accounting->value;
  for (std::size_t u = 0; u < staged.unique_cols.size(); ++u) {
    accounting.columns[staged.unique_cols[u]].rows_decoded += static_cast<std::int64_t>(scanned.total_rows);
  }
  return finish_csd_output_table(staged.sources,
                                 staged.target_column_names,
                                 staged.kept_target_names,
                                 staged.unique_cols,
                                 staged.deferred,
                                 std::move(scanned.unique_columns),
                                 std::move(scanned.rowid_column),
                                 scanned.total_rows,
                                 accounting,
                                 stream,
                                 mr);
}

std::unique_ptr<cudf::table> materialize_csd_fpga(std::span<parquet_source const> sources,
                                                  std::vector<std::string> const& target_column_names,
                                                  ::cuda::stream_ref stream,
                                                  rmm::device_async_resource_ref mr,
                                                  late_mat::deferred_scan_output const* deferred,
                                                  csd_native_filter_spec const* native_filter,
                                                  bool* out_needs_residual_gpu_filter)
{
  if (sources.empty()) { return nullptr; }
  require_same_parquet_schema(sources);
  csd_fpga_open_once();

  bool const has_deferral = deferred != nullptr && !deferred->empty();
  bool const all_empty    = std::all_of(
    sources.begin(), sources.end(), [](parquet_source const& s) { return s.row_group_indices.empty(); });
  if (all_empty) {
    if (out_needs_residual_gpu_filter != nullptr) { *out_needs_residual_gpu_filter = false; }
    return make_empty_csd_output_table(*sources.front().metadata, target_column_names, deferred);
  }

  // 1. Build per-file engine requests and chunk accounting once.
  auto prep = build_csd_split_requests(sources, target_column_names, deferred, native_filter);
  if (out_needs_residual_gpu_filter != nullptr) {
    *out_needs_residual_gpu_filter = prep.needs_residual_gpu_filter;
  }
  if (prep.passthrough_to_gpu) {
    return execute_snvme_p2p_passthrough_split(
      sources, target_column_names, prep.kept_target_names, prep.unique_cols, deferred, stream, mr);
  }

  // Key Idea 3 (`ESPRESSO_CSD_KI3=1`): execute the whole split across all 8 SmartSSDs in one pipelined GPU launch.
  if (csd_ki3_enabled()) {
    auto const& footer = *sources.front().metadata;
    std::vector<cudf::data_type> types;
    types.reserve(prep.unique_cols.size());
    for (auto const& name : prep.unique_cols) { types.push_back(csd_cudf_type(footer, name)); }

    std::vector<csd::GpuSplitFileSlice> split_files;
    split_files.reserve(prep.file_requests.size());
    for (std::size_t s = 0; s < prep.file_requests.size(); ++s) {
      if (prep.file_requests[s].row_groups.empty()) { continue; }
      split_files.push_back(
        {std::move(prep.file_requests[s].path), std::move(prep.file_requests[s].row_groups), sources[s].file_table_index});
    }

    csd::GpuSplitScanOptions scan_opts{};
    scan_opts.emit_rowids = has_deferral;
    auto scanned          = csd::GpuRuntime::get().scan_split(split_files, types, prep.unique_cols, stream, mr, scan_opts);
    for (std::size_t u = 0; u < prep.unique_cols.size(); ++u) {
      prep.accounting.columns[prep.unique_cols[u]].rows_decoded += static_cast<std::int64_t>(scanned.total_rows);
    }
    return finish_csd_output_table(sources,
                                   target_column_names,
                                   prep.kept_target_names,
                                   prep.unique_cols,
                                   deferred,
                                   std::move(scanned.unique_columns),
                                   std::move(scanned.rowid_column),
                                   scanned.total_rows,
                                   prep.accounting,
                                   stream,
                                   mr);
  }

  // 2. Host-XRT path (`+KI1` / `+KI2` breakdown baselines): run file scans on the cards and stage into GPU memory.
  std::vector<csd_file_output> outputs(sources.size());
  for (std::size_t s = 0; s < sources.size(); ++s) {
    outputs[s].column_of_chunk = std::move(prep.column_of_chunk_per_source[s]);
  }
  ::espresso::espresso_scan_cpu_scope const main_cpu_scope{};
  std::atomic<std::size_t> next{0};
  std::exception_ptr first_error;
  std::mutex error_mutex;
  auto worker = [&] {
    ::espresso::espresso_scan_cpu_scope const worker_cpu_scope{};
    cudaEvent_t copied{};
    check_cuda(cudaEventCreateWithFlags(&copied, cudaEventDisableTiming), "cudaEventCreate");
    for (std::size_t s = next++; s < sources.size(); s = next++) {
      try {
        if (prep.file_requests[s].row_groups.empty()) { continue; }
        auto const result = csd::Runtime::get().scan(prep.file_requests[s]);
        nvtx_scoped_range const range{"espresso::csd_host_to_gpu"};
        auto const main_bytes  = result->stats().main_data_beats * AXI_BEAT_BYTES;
        auto const chars_bytes = result->stats().chars_data_beats * AXI_BEAT_BYTES;
        auto const idx_bytes   = static_cast<std::uint64_t>(result->stats().index_records) * AXI_BEAT_BYTES;
        {
          ::espresso::espresso_stage_scope const h2d_scope{::espresso::espresso_stage::pcie_transfer};
          outputs[s].main  = rmm::device_buffer(main_bytes, stream, mr);
          outputs[s].chars = rmm::device_buffer(chars_bytes, stream, mr);
          if (main_bytes) {
            check_cuda(cudaMemcpyAsync(outputs[s].main.data(), result->main(), main_bytes, cudaMemcpyHostToDevice,
                                       stream.get()),
                       "main output copy");
          }
          if (chars_bytes) {
            check_cuda(cudaMemcpyAsync(outputs[s].chars.data(), result->chars(), chars_bytes, cudaMemcpyHostToDevice,
                                       stream.get()),
                       "chars output copy");
          }
          check_cuda(cudaEventRecord(copied, stream.get()), "cudaEventRecord");
          check_cuda(cudaEventSynchronize(copied), "cudaEventSynchronize");
        }
        ::espresso::add_espresso_flow_bytes(::espresso::espresso_flow::pcie_to_gpu, main_bytes + chars_bytes + idx_bytes);
        outputs[s].index = result->index();
      } catch (...) {
        std::lock_guard const lock(error_mutex);
        if (!first_error) { first_error = std::current_exception(); }
      }
    }
    cudaEventDestroy(copied);
  };
  {
    std::vector<std::thread> workers;
    auto const count = std::min(sources.size(), CSD_MAX_FILE_WORKERS);
    for (std::size_t w = 0; w < count; ++w) { workers.emplace_back(worker); }
    for (auto& thread : workers) { thread.join(); }
  }
  if (first_error) { std::rethrow_exception(first_error); }

  // 3. Output sizes per column, `REGION_BITVECTOR` row totals, and region placement.
  auto const& footer = *sources.front().metadata;
  std::vector<cudf::data_type> types;
  types.reserve(prep.unique_cols.size());
  for (auto const& name : prep.unique_cols) { types.push_back(csd_cudf_type(footer, name)); }
  std::vector<std::uint64_t> rows(prep.unique_cols.size(), 0), chars(prep.unique_cols.size(), 0);
  std::uint64_t total_bv_rows = 0;
  std::vector<csd::GpuHostBitvectorSlice> bv_slices;
  bool const compact = csd_compact_enabled();
  std::vector<csd_placed_region> placed_compact, placed_plain;
  std::vector<std::vector<csd_scan::csd_raw_string_region>> raw_str_regions(prep.unique_cols.size());
  for (std::size_t s = 0; s < sources.size(); ++s) {
    std::size_t seen        = 0;
    std::size_t bv_rg_ord   = 0;
    std::uint32_t const cid = has_deferral ? csd::card_index_of_mount_path(path_of(sources[s])) : 0u;
    for (auto const& r : outputs[s].index) {
      if (r.kind == csd::REGION_BITVECTOR) {
        if (has_deferral && bv_rg_ord < sources[s].row_group_indices.size()) {
          auto const rg_idx  = static_cast<std::uint32_t>(sources[s].row_group_indices[bv_rg_ord]);
          auto const* bv_ptr = static_cast<std::uint8_t const*>(outputs[s].main.data()) + r.main_offset;
          std::uint64_t const id_up =
            csd::pack_rowid_upper(/*magic_tag_rowid=*/false, cid, sources[s].file_table_index, rg_idx);
          bv_slices.push_back({bv_ptr, r.elements, r.selected, total_bv_rows, id_up});
        }
        total_bv_rows += r.selected;
        ++bv_rg_ord;
        continue;
      }
      auto const found = outputs[s].column_of_chunk.find(r.chunk_id);
      if (found == outputs[s].column_of_chunk.end()) { csd_fail("index names a chunk the request did not project"); }
      auto const u    = found->second;
      bool const text = types[u].id() == cudf::type_id::STRING;
      if (r.kind == csd::REGION_DICT && (r.flags & csd::FLAG_PLAIN_VALUES)) {
        csd_fail(prep.unique_cols[u] + ": dictionary chunk with plain pages in " + path_of(sources[s]));
      }
      bool const kind_matches_type =
        text ? (r.kind == csd::REGION_STRING || (r.kind == csd::REGION_DICT && r.width == 0))
             : (r.kind == csd::REGION_FIXED || r.kind == csd::REGION_DICT);
      if (!kind_matches_type) {
        csd_fail(prep.unique_cols[u] + ": region kind " + std::to_string(r.kind) + " does not fit its cuDF type");
      }
      if (!text) {
        auto const expected_fpga_width = cudf::size_of(types[u]) == 8 ? 8u : 4u;
        if (r.width != expected_fpga_width) {
          csd_fail(prep.unique_cols[u] + ": " + std::to_string(r.width) + "-byte values for a " +
                   std::to_string(cudf::size_of(types[u])) + "-byte cuDF type");
        }
      }
      if (((r.flags & csd::FLAG_COMPACT_TILES) != 0) != compact) {
        csd_fail(prep.unique_cols[u] + ": the region's compact-tile flag does not match ESPRESSO_CSD_COMPACT");
      }
      if (compact) {
        placed_compact.push_back({s, u, &r, rows[u], chars[u]});
      } else if (text) {
        auto const* m_ptr = static_cast<std::uint8_t const*>(outputs[s].main.data()) + r.main_offset;
        auto const* c_ptr = r.chars_bytes != 0ULL
                              ? (static_cast<std::uint8_t const*>(outputs[s].chars.data()) + r.chars_offset)
                              : nullptr;
        raw_str_regions[u].push_back({m_ptr, c_ptr, r.chars_bytes, r.kind, r.elements, r.dict_entries, rows[u]});
      } else {
        placed_plain.push_back({s, u, &r, rows[u], chars[u]});
      }
      rows[u] += r.elements;
      chars[u] += r.chars_bytes;
      ++seen;
    }
    if (seen != outputs[s].column_of_chunk.size()) {
      csd_fail("index lacks a projected chunk of " + path_of(sources[s]));
    }
  }

  for (std::size_t u = 0; u < prep.unique_cols.size(); ++u) {
    prep.accounting.columns[prep.unique_cols[u]].rows_decoded += static_cast<std::int64_t>(rows[u]);
  }

  // 4. Output buffers and GPU region unpacking.
  std::vector<rmm::device_buffer> data(prep.unique_cols.size()), offsets(prep.unique_cols.size());
  for (std::size_t u = 0; u < prep.unique_cols.size(); ++u) {
    if (rows[u] >= std::uint64_t(std::numeric_limits<cudf::size_type>::max())) {
      csd_fail(prep.unique_cols[u] + " exceeds 32-bit cuDF row count");
    }
    if (types[u].id() == cudf::type_id::STRING) {
      offsets[u] = rmm::device_buffer((rows[u] + 1) * sizeof(std::int32_t), stream, mr);
      check_cuda(cudaMemsetAsync(offsets[u].data(), 0, sizeof(std::int32_t), stream.get()), "offsets[0]");
    } else {
      data[u] = rmm::device_buffer(rows[u] * cudf::size_of(types[u]), stream, mr);
    }
  }
  {
    ::espresso::espresso_stage_scope const unpack_scope{::espresso::espresso_stage::gpu_unpack};
    if (!placed_compact.empty()) {
      csd_decode_compact_regions(placed_compact, outputs, types, prep.unique_cols, data, offsets, stream, mr);
    }
    if (!placed_plain.empty()) {
      csd_copy_plain_regions(placed_plain, outputs, types, data, offsets, stream, mr);
    }
    for (std::size_t u = 0; u < prep.unique_cols.size(); ++u) {
      if (raw_str_regions[u].empty()) { continue; }
      rmm::device_uvector<csd_scan::csd_raw_string_region> d_regs(raw_str_regions[u].size(), stream, mr);
      check_cuda(cudaMemcpyAsync(d_regs.data(),
                                 raw_str_regions[u].data(),
                                 raw_str_regions[u].size() * sizeof(csd_scan::csd_raw_string_region),
                                 cudaMemcpyHostToDevice,
                                 stream.get()),
                 "raw string region descriptors copy");
      data[u] = csd_scan::unpack_csd_raw_string_column(
        d_regs.data(), raw_str_regions[u].size(), rows[u], static_cast<std::int32_t*>(offsets[u].data()),
        stream, mr, mr);
    }
  }

  std::unique_ptr<cudf::column> rowid_col;
  if (has_deferral) {
    rowid_col = csd::extract_rowids_from_bitvectors(bv_slices, total_bv_rows, stream, mr);
  }

  // 5. Materialize unique `cudf::column`s and splice any carrier / deferred outputs.
  std::vector<std::unique_ptr<cudf::column>> built(prep.unique_cols.size());
  for (std::size_t u = 0; u < prep.unique_cols.size(); ++u) {
    auto const n = static_cast<cudf::size_type>(rows[u]);
    if (n == 0) {
      built[u] = cudf::make_empty_column(types[u]);
      continue;
    }
    if (types[u].id() == cudf::type_id::STRING) {
      auto offsets_column = std::make_unique<cudf::column>(
        cudf::data_type{cudf::type_id::INT32}, n + 1, std::move(offsets[u]), rmm::device_buffer{}, 0);
      built[u] = cudf::make_strings_column(n, std::move(offsets_column), std::move(data[u]), 0, rmm::device_buffer{});
    } else {
      built[u] = std::make_unique<cudf::column>(types[u], n, std::move(data[u]), rmm::device_buffer{}, 0);
    }
  }
  std::uint64_t const final_rows = !prep.unique_cols.empty() ? rows[0] : total_bv_rows;
  return finish_csd_output_table(sources,
                                 target_column_names,
                                 prep.kept_target_names,
                                 prep.unique_cols,
                                 deferred,
                                 std::move(built),
                                 std::move(rowid_col),
                                 final_rows,
                                 prep.accounting,
                                 stream,
                                 mr);
}

std::vector<std::unique_ptr<cudf::column>> materialize_csd_late_mat_bundle(
  late_mat::csd_table_origin const& origin,
  std::span<std::uint32_t const> col_positions,
  std::span<cudf::data_type const> restored_types,
  cudf::column_view const& rowids,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  if (col_positions.size() != restored_types.size()) {
    csd_fail("materialize_csd_late_mat_bundle: col_positions and restored_types size mismatch");
  }
  if (rowids.type().id() != cudf::type_id::UINT64) {
    csd_fail("materialize_csd_late_mat_bundle: expected UINT64 rowids");
  }

  auto const original_count = static_cast<std::int64_t>(rowids.size());
  std::vector<std::unique_ptr<cudf::column>> out_cols;
  out_cols.reserve(col_positions.size());
  if (original_count == 0) {
    for (auto const& dt : restored_types) { out_cols.push_back(cudf::make_empty_column(dt)); }
    return out_cols;
  }

  // Zero-catalog drop-in LM mode (`ESPRESSO_CSD_ENABLE=1` + `ESPRESSO_CSD_LATE_MAT=1` without legacy bypass):
  // route Pass 2 directly into `espresso::cudf_io::read_parquet_by_rowids` inside `LD_PRELOAD`ed `libcudf.so` so
  // Pass 1 and Pass 2 share the single `GpuRuntime` singleton and unified `espresso_stats`.
  if (!csd_fpga_enabled()) {
    if (origin.file_paths.empty()) {
      csd_fail("materialize_csd_late_mat_bundle: empty file_paths in csd_table_origin");
    }
    std::vector<std::string> requested_names;
    requested_names.reserve(col_positions.size());
    for (auto const pos : col_positions) {
      if (pos >= origin.column_names.size()) { csd_fail("deferred column_pos out of range in csd_table_origin"); }
      requested_names.push_back(origin.column_names[pos]);
    }
    auto pass2_opts = cudf::io::parquet_reader_options::builder(cudf::io::source_info{origin.file_paths})
                        .column_names(std::move(requested_names))
                        .build();
    ::espresso::cudf_io::csd_late_materialization_options late_opts{};
    late_opts.rowids_are_sorted_unique = false;
    late_opts.emit_rowids              = false;
    auto result = ::espresso::cudf_io::read_parquet_by_rowids(
      pass2_opts, rowids, late_opts, rmm::cuda_stream_view{stream.get()}, mr);
    return result.tbl->release();
  }

  if (!csd_ki3_enabled()) {
    csd_fail("materialize_csd_late_mat_bundle requires ESPRESSO_CSD_KI3=1");
  }
  if (origin.file_paths.empty() || origin.file_paths.size() != origin.file_metadatas.size() ||
      origin.file_paths.size() != origin.original_schemas.size()) {
    csd_fail("materialize_csd_late_mat_bundle: malformed csd_table_origin metadata");
  }

  csd_fpga_open_once();
  ::espresso::add_espresso_count(::espresso::espresso_count::late_mat_pass2_calls, 1);

  // 1. Sort & deduplicate the surviving 64-bit `(card_idx, file_idx, rg_idx, row_in_rg)` rowids on the GPU.
  auto const sorted =
    sirius::codegen::sort_unique_global_ids(rowids.data<std::uint64_t>(), original_count, stream, mr);

  // 2. Look up or memoize the table's row groups in canonical `(card_idx, file_idx, rg_idx)` ascending order so the
  //    GPU binary search and Pass-2 `GpuRuntime::scan_split` share identical row ordering without repeated host sorts.
  static std::mutex g_table_rgs_mtx;
  static std::unordered_map<std::string, std::shared_ptr<std::vector<csd::GpuLateMatTableRg> const>> g_table_rgs_cache;
  std::string const cache_key = origin.file_paths.front() + "#" + std::to_string(origin.file_paths.size());
  std::shared_ptr<std::vector<csd::GpuLateMatTableRg> const> table_rgs_ptr;
  {
    std::lock_guard const lk(g_table_rgs_mtx);
    if (auto const it = g_table_rgs_cache.find(cache_key); it != g_table_rgs_cache.end()) {
      table_rgs_ptr = it->second;
    }
  }
  if (!table_rgs_ptr) {
    auto built = std::make_shared<std::vector<csd::GpuLateMatTableRg>>();
    for (std::size_t f = 0; f < origin.file_paths.size(); ++f) {
      std::uint32_t const cid = csd::GpuRuntime::get().card_of_path(origin.file_paths[f]);
      auto const& footer      = *origin.file_metadatas[f];
      for (std::size_t rg = 0; rg < footer.row_groups.size(); ++rg) {
        std::uint64_t const upper =
          (std::uint64_t(cid) << RG_UPPER_KEY_CARD_SHIFT) | (std::uint64_t(f) << RG_UPPER_KEY_FILE_SHIFT) | std::uint64_t(rg);
        built->push_back(
          {upper, cid, std::uint32_t(f), std::uint32_t(rg), std::uint32_t(footer.row_groups[rg].num_rows)});
      }
    }
    std::sort(built->begin(), built->end(), [](auto const& a, auto const& b) {
      return a.rg_upper_key < b.rg_upper_key;
    });
    std::lock_guard const lk(g_table_rgs_mtx);
    table_rgs_ptr = g_table_rgs_cache.emplace(cache_key, std::move(built)).first->second;
  }
  auto const& table_rgs = *table_rgs_ptr;

  // 3. Build `64 B`-aligned `<= 128 KiB` row-group survival bitmaps on the GPU, skipping all `0`-survivor row groups.
  auto bm_plan = csd::build_late_mat_rg_bitmaps(
    static_cast<std::uint64_t const*>(sorted.ids.data()),
    static_cast<std::int32_t const*>(sorted.count_dev.data()),
    table_rgs,
    stream,
    mr);
  if (bm_plan.unique_count == 0 || bm_plan.touched_rgs.empty()) {
    csd_fail("materialize_csd_late_mat_bundle: non-empty rowids produced zero touched row groups");
  }
  ::espresso::add_espresso_count(::espresso::espresso_count::late_mat_pass2_rgs, bm_plan.touched_rgs.size());
  ::espresso::add_espresso_count(::espresso::espresso_count::late_mat_pass2_rows, bm_plan.unique_count);

  // 4. Resolve unique deferred column names and build Pass-2 `BITMAP_LOAD = 1` requests ONLY for touched row groups.
  std::vector<std::string> requested_names;
  requested_names.reserve(col_positions.size());
  std::vector<std::string> unique_cols;
  for (auto const pos : col_positions) {
    if (pos >= origin.column_names.size()) { csd_fail("deferred column_pos out of range in csd_table_origin"); }
    auto const& name = origin.column_names[pos];
    requested_names.push_back(name);
    if (std::find(unique_cols.begin(), unique_cols.end(), name) == unique_cols.end()) {
      unique_cols.push_back(name);
    }
  }
  auto const& first_footer = *origin.file_metadatas.front();
  std::vector<cudf::data_type> unique_types;
  unique_types.reserve(unique_cols.size());
  for (auto const& name : unique_cols) { unique_types.push_back(csd_cudf_type(first_footer, name)); }

  read_accounting accounting;
  std::vector<csd::GpuSplitFileSlice> split_files;
  std::unordered_map<std::uint32_t, std::unordered_set<std::string>> opt_cache;
  for (std::size_t idx = 0; idx < bm_plan.touched_rgs.size();) {
    std::uint32_t const f   = bm_plan.touched_rgs[idx].file_table_idx;
    std::uint32_t const cid = bm_plan.touched_rgs[idx].card_idx;
    auto const& footer      = *origin.file_metadatas[f];
    auto opt_it             = opt_cache.find(f);
    if (opt_it == opt_cache.end()) {
      opt_it = opt_cache.emplace(f, parse_optional_leaf_columns(origin.original_schemas[f])).first;
    }

    csd::GpuSplitFileSlice fslice;
    fslice.path           = origin.file_paths[f];
    fslice.file_table_idx = f;
    while (idx < bm_plan.touched_rgs.size() && bm_plan.touched_rgs[idx].card_idx == cid &&
           bm_plan.touched_rgs[idx].file_table_idx == f) {
      auto const& trg = bm_plan.touched_rgs[idx++];
      csd::RowGroupJob rg_job{trg.rg_idx, trg.rg_num_rows, {}, trg.survivor_count};

      std::uint64_t const needed  = (std::uint64_t(trg.rg_num_rows) + 7ULL) / 8ULL;
      std::uint64_t const aligned = ((needed + AXI_BEAT_BYTES - 1ULL) / AXI_BEAT_BYTES) * AXI_BEAT_BYTES;
      csd::ChunkJob bm_job;
      bm_job.chunk_id             = 0;
      bm_job.row_group            = trg.rg_idx;
      bm_job.rows                 = trg.rg_num_rows;
      bm_job.type                 = csd::PhysicalType::BYTE_ARRAY;
      bm_job.snappy               = false;
      bm_job.max_definition_level = 0;
      bm_job.bytes                = aligned;
      bm_job.predicate            = true;
      bm_job.bitmap_mode          = 1;  // BITMAP_LOAD = 1
      bm_job.has_device_bitmap    = true;
      bm_job.device_bitmap_offset = trg.bitmap_offset;
      rg_job.chunks.push_back(std::move(bm_job));

      std::uint32_t chunk_id = 1;
      for (std::size_t u = 0; u < unique_cols.size(); ++u) {
        ColumnChunk const* chunk = nullptr;
        rg_job.chunks.push_back(csd_chunk_job(
          footer, static_cast<cudf::size_type>(trg.rg_idx), unique_cols[u], chunk_id++, false, opt_it->second, &chunk));
        auto const pages = data_page_count(chunk->meta_data);
        accounting.add_chunk(*chunk,
                             static_cast<std::int64_t>(trg.survivor_count),
                             static_cast<std::uint64_t>(chunk->meta_data.total_compressed_size),
                             pages,
                             pages);
      }
      fslice.row_groups.push_back(std::move(rg_job));
    }
    split_files.push_back(std::move(fslice));
  }

  // 5. Execute SmartSSD Pass 2 via `GpuRuntime::scan_split` into compact tiles & unpack unique surviving rows on GPU.
  csd::GpuSplitScanOptions scan_opts{};
  scan_opts.is_late_mat_pass2   = true;
  scan_opts.d_ext_bitmaps       = static_cast<std::uint8_t const*>(bm_plan.bitmaps.data());
  scan_opts.d_ext_bitmaps_bytes = bm_plan.bitmaps.size();
  auto scanned =
    csd::GpuRuntime::get().scan_split(split_files, unique_types, unique_cols, stream, mr, scan_opts);
  if (scanned.total_rows != bm_plan.unique_count) {
    csd_fail("late_mat Pass 2 returned " + std::to_string(scanned.total_rows) + " rows, expected " +
             std::to_string(bm_plan.unique_count));
  }
  auto unique_decoded = std::move(scanned.unique_columns);

  // Record Pass-2 scan counters (`chunk_bytes_full`, `nvme_read_requested`, `decoded_materialized`).
  {
    std::vector<cudf::column_view> views;
    views.reserve(unique_decoded.size());
    for (auto const& c : unique_decoded) { views.push_back(c->view()); }
    cudf::table_view const unique_tv(views);
    double dec_bytes = 0.0;
    for (std::size_t u = 0; u < unique_cols.size(); ++u) {
      auto const& acc  = accounting.columns[unique_cols[u]];
      double const bpr = decoded_bytes_per_row(unique_tv.column(static_cast<cudf::size_type>(u)), acc, stream);
      dec_bytes += static_cast<double>(acc.rows_decoded) * bpr;
      ::espresso::add_bytes(::espresso::byte_counter::chunk_bytes_full, acc.scan.chunk_bytes_full);
      ::espresso::add_bytes(::espresso::byte_counter::nvme_read_requested, acc.scan.nvme_read_requested);
      ::espresso::add_count(::espresso::event_counter::pages_total, acc.scan.pages_total);
      ::espresso::add_count(::espresso::event_counter::pages_read, acc.scan.pages_read);
      ::espresso::add_column_scan(origin.table_name + "." + unique_cols[u], acc.scan);
    }
    ::espresso::add_bytes(::espresso::byte_counter::decoded_materialized, static_cast<std::uint64_t>(dec_bytes));
    ::espresso::add_count(::espresso::event_counter::row_groups_read, bm_plan.touched_rgs.size());
  }

  // 6. Reorder unique columns back to caller order & `cudf::gather` by `restore_rank` to restore join row order/fan-out.
  cudf::column_view const rank_view(cudf::data_type{cudf::type_id::INT32},
                                    static_cast<cudf::size_type>(original_count),
                                    sorted.restore_rank.data(),
                                    nullptr,
                                    0);
  std::vector<cudf::column_view> gather_src_views;
  gather_src_views.reserve(unique_decoded.size());
  for (auto const& c : unique_decoded) { gather_src_views.push_back(c->view()); }
  std::unique_ptr<cudf::table> gathered;
  {
    ::espresso::espresso_stage_scope const gather_scope{::espresso::espresso_stage::gpu_unpack};
    gathered = cudf::gather(
      cudf::table_view{gather_src_views}, rank_view, cudf::out_of_bounds_policy::DONT_CHECK, stream, mr);
    stream.sync();
  }
  auto gathered_cols = gathered->release();

  std::vector<std::optional<std::size_t>> first_out(unique_cols.size());
  for (auto const& name : requested_names) {
    auto const u = static_cast<std::size_t>(
      std::distance(unique_cols.begin(), std::find(unique_cols.begin(), unique_cols.end(), name)));
    if (!first_out[u].has_value()) {
      first_out[u] = out_cols.size();
      out_cols.push_back(std::move(gathered_cols.at(u)));
    } else {
      out_cols.push_back(std::make_unique<cudf::column>(out_cols[*first_out[u]]->view(), stream, mr));
    }
  }
  return out_cols;
}

}  // namespace sirius::op::scan
