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

// Card output test vectors and the host CPU unpacker's answers (see test_vectors.hpp).
//
// Build: g++ -std=c++20 with the runtime's scan-runtime/, the format model directory and DuckDB's vendored Snappy
// on the include path; link the format model (cpu_scatter_unpack.cpp), Snappy and libslice_host_runtime.so.
// Each case is a logical row group of one or more columns, each column one chunk per MiniRG (segment); all columns
// of a MiniRG share its survivor bitmap, as on the card. Page plans cycle through the output encodings and lane
// layouts; survival is set by row stripes, so some pages keep every row, some none, some a few.

#include "test_vectors.hpp"

#include <cpu_scatter_unpack.hpp>
#include <slice_contract.hpp>
#include <slice_host_runtime.hpp>
#include <snappy.h>
#include <snappy_string_rebuild.hpp>

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <sstream>
#include <random>
#include <stdexcept>

namespace gpu_unpack_test {

namespace vs = ::verilator_slice;
namespace rt = ::espresso::slice_rt;

namespace {

// ── Parquet encoders (test only) ────────────────────────────────────────────────────────────────────────────────

constexpr int32_t k_plain = 0, k_rle = 3, k_dbp = 5, k_dlba = 6, k_rle_dictionary = 8;
constexpr int32_t k_uncompressed = 0, k_snappy = 1;

void put_uleb(std::vector<uint8_t>& out, uint64_t v)
{
  while (v >= 0x80u) {
    out.push_back(static_cast<uint8_t>(v | 0x80u));
    v >>= 7;
  }
  out.push_back(static_cast<uint8_t>(v));
}

void put_u32(std::vector<uint8_t>& out, uint32_t v)
{
  for (int i = 0; i < 4; ++i) { out.push_back(static_cast<uint8_t>(v >> (8 * i))); }
}

uint64_t zigzag(int64_t v) { return (static_cast<uint64_t>(v) << 1) ^ static_cast<uint64_t>(v >> 63); }

uint32_t bits_for(uint64_t v)
{
  uint32_t w = 0;
  while (w < 64 && (v >> w) != 0) { ++w; }
  return w;
}

/// Append `values` (each `width` bits, LSB first) to `out`, padded to a whole byte.
void put_bits(std::vector<uint8_t>& out, std::vector<uint64_t> const& values, uint32_t width)
{
  size_t const start = out.size();
  out.resize(start + (values.size() * width + 7) / 8, 0);
  uint64_t bit = 0;
  for (uint64_t v : values) {
    for (uint32_t b = 0; b < width; ++b, ++bit) {
      if ((v >> b) & 1u) { out[start + bit / 8] |= static_cast<uint8_t>(1u << (bit % 8)); }
    }
  }
}

/// RLE/bit-packed hybrid: runs of 8 or more equal values as RLE runs, the rest as bit-packed groups.
std::vector<uint8_t> rle_hybrid(std::vector<uint32_t> const& values, uint32_t width)
{
  std::vector<uint8_t> out;
  size_t i = 0;
  while (i < values.size()) {
    size_t run = 1;
    while (i + run < values.size() && values[i + run] == values[i]) { ++run; }
    if (run >= 8) {
      put_uleb(out, static_cast<uint64_t>(run) << 1);
      for (uint32_t b = 0; b < (width + 7) / 8; ++b) { out.push_back(static_cast<uint8_t>(values[i] >> (8 * b))); }
      i += run;
      continue;
    }
    // Bit-pack up to 64 values or until a long run starts.
    size_t take = 0;
    while (i + take < values.size() && take < 64) {
      size_t r = 1;
      while (i + take + r < values.size() && values[i + take + r] == values[i + take]) { ++r; }
      if (r >= 8 && take > 0) { break; }
      take += std::min<size_t>(r, 64 - take);
    }
    // Every group of a bit-packed run holds 8 values the decoder reads, so only the stream's last run may end in
    // padding: round the run up to whole groups with the values that follow.
    take = std::min(((take + 7) / 8) * 8, values.size() - i);
    size_t const groups = (take + 7) / 8;
    put_uleb(out, (static_cast<uint64_t>(groups) << 1) | 1u);
    std::vector<uint64_t> packed(groups * 8, 0);
    for (size_t k = 0; k < take; ++k) { packed[k] = values[i + k]; }
    put_bits(out, packed, width);
    i += take;
  }
  return out;
}

/// DELTA_BINARY_PACKED with blocks of 128 values in 4 miniblocks of 32; the deltas of an INT32 stream wrap at 32 bits.
std::vector<uint8_t> delta_binary_packed(std::vector<int64_t> const& values, bool narrow)
{
  std::vector<uint8_t> out;
  put_uleb(out, 128);
  put_uleb(out, 4);
  put_uleb(out, values.size());
  put_uleb(out, zigzag(values.empty() ? 0 : values[0]));
  for (size_t start = 1; start < values.size(); start += 128) {
    size_t const count = std::min<size_t>(128, values.size() - start);
    std::vector<int64_t> deltas(count);
    for (size_t k = 0; k < count; ++k) {
      int64_t const d = values[start + k] - values[start + k - 1];
      deltas[k]       = narrow ? static_cast<int64_t>(static_cast<int32_t>(static_cast<uint32_t>(d))) : d;
    }
    int64_t const min_delta = *std::min_element(deltas.begin(), deltas.end());
    put_uleb(out, zigzag(min_delta));
    std::vector<uint32_t> widths(4, 0);
    for (size_t mb = 0; mb < 4; ++mb) {
      for (size_t k = mb * 32; k < std::min(count, (mb + 1) * 32); ++k) {
        uint64_t const span = narrow ? static_cast<uint32_t>(deltas[k] - min_delta)
                                     : static_cast<uint64_t>(deltas[k]) - static_cast<uint64_t>(min_delta);
        widths[mb] = std::max(widths[mb], bits_for(span));
      }
    }
    for (uint32_t w : widths) { out.push_back(static_cast<uint8_t>(w)); }
    for (size_t mb = 0; mb < 4 && mb * 32 < count; ++mb) {
      std::vector<uint64_t> packed(32, 0);
      for (size_t k = mb * 32; k < std::min(count, (mb + 1) * 32); ++k) {
        packed[k - mb * 32] = narrow ? static_cast<uint32_t>(deltas[k] - min_delta)
                                     : static_cast<uint64_t>(deltas[k]) - static_cast<uint64_t>(min_delta);
      }
      put_bits(out, packed, widths[mb]);
    }
  }
  return out;
}

std::vector<uint8_t> snappy_compress(std::vector<uint8_t> const& raw)
{
  std::vector<uint8_t> out(duckdb_snappy::MaxCompressedLength(raw.size()));
  size_t length = 0;
  duckdb_snappy::RawCompress(reinterpret_cast<char const*>(raw.data()), raw.size(), reinterpret_cast<char*>(out.data()), &length);
  out.resize(length);
  return out;
}

// ── Column data ─────────────────────────────────────────────────────────────────────────────────────────────────

constexpr uint8_t k_int32 = 0, k_int64 = 1, k_byte_array = 2, k_boolean = 3;

/// How one page is emitted.
struct page_plan {
  int kind;           // vs::EncKind (ENC_RAW_BYPASS: the stored Parquet page)
  uint8_t mode = vs::VEC_AVX512_512;
  bool miniblocks = false;
  bool packed_lengths = false;
};

/// One column of a case.
struct column_spec {
  uint8_t type = k_int32;
  bool nullable = false;
  int dictionary = 0;          // 0 none, 1 hardware section, 2 bypassed PLAIN page, 3 bypassed + Snappy
  int32_t raw_encoding = k_plain;
  int32_t codec = k_snappy;
  bool single_v1 = true;       // false: a raw page needs the file header (the GPU path's limit)
  std::vector<uint32_t> page_sizes;
  std::vector<page_plan> plans;  // cycled over the pages
  uint64_t seed = 1;
};

/// Values of one column in one MiniRG.
struct column_rows {
  std::vector<int64_t> values;       // fixed width
  std::vector<std::string> strings;  // BYTE_ARRAY
  std::vector<uint32_t> codes;       // dictionary columns
  std::vector<bool> valid;
};

std::vector<int64_t> fixed_dictionary(uint8_t type, uint64_t seed)
{
  std::mt19937_64 rng(seed);
  std::vector<int64_t> d(type == k_int64 ? 300 : 37);
  for (auto& v : d) {
    v = type == k_int64 ? static_cast<int64_t>(rng()) : static_cast<int64_t>(static_cast<int32_t>(rng()));
  }
  return d;
}

std::vector<std::string> string_dictionary(uint64_t seed)
{
  std::mt19937_64 rng(seed);
  std::vector<std::string> d;
  d.push_back("");
  for (int i = 1; i < 50; ++i) {
    size_t const length = i % 7 == 0 ? 40 + rng() % 80 : rng() % 16;
    std::string s;
    for (size_t k = 0; k < length; ++k) { s.push_back(static_cast<char>('A' + (rng() % 26))); }
    d.push_back(s + std::to_string(i));
  }
  return d;
}

column_rows make_rows(column_spec const& spec, uint32_t rows, uint64_t seed)
{
  std::mt19937_64 rng(seed);
  column_rows out;
  out.valid.assign(rows, true);
  if (spec.nullable) {
    for (uint32_t r = 0; r < rows; ++r) {
      uint32_t const stripe = (r / 700) % 4;  // stripes with no NULL, a few, many, all
      double const p        = stripe == 0 ? 0.0 : stripe == 1 ? 0.05 : stripe == 2 ? 0.5 : 1.0;
      out.valid[r]          = (rng() % 1000) >= p * 1000;
    }
  }
  if (spec.dictionary) {
    uint32_t const entries = spec.type == k_byte_array ? 50 : (spec.type == k_int64 ? 300 : 37);
    out.codes.resize(rows);
    for (uint32_t r = 0; r < rows; ++r) {
      // Constant stretches (RLE runs) alternate with random codes (bit-packed runs).
      out.codes[r] = ((r / 97) % 3 == 0) ? (r / 97) % entries : static_cast<uint32_t>(rng() % entries);
    }
    return out;
  }
  if (spec.type == k_byte_array) {
    out.strings.resize(rows);
    for (uint32_t r = 0; r < rows; ++r) {
      uint32_t const kind = (r / 211) % 4;
      size_t const length = kind == 0 ? rng() % 12 : kind == 1 ? 20 + rng() % 60 : kind == 2 ? 0 : 60 + rng() % 140;
      std::string s;
      for (size_t k = 0; k < length; ++k) {
        // Repeating text (Snappy copies, overlapping ones too) mixed with random letters (literals).
        s.push_back(kind == 3 && k > 8 ? s[k % 7] : static_cast<char>('a' + (rng() % (kind == 1 ? 4 : 26))));
      }
      out.strings[r] = s;
    }
    return out;
  }
  out.values.resize(rows);
  for (uint32_t r = 0; r < rows; ++r) {
    uint32_t const stripe = (r / 300) % 6;
    int64_t v             = 0;
    if (spec.type == k_boolean) {
      v = stripe == 0 ? 1 : static_cast<int64_t>(rng() & 1u);
    } else if (spec.type == k_int32) {
      static int64_t const ranges[] = {1, 13, 1000, 1 << 20, 0, 77777};
      int64_t const range = ranges[stripe];
      v = range == 0 ? static_cast<int64_t>(static_cast<int32_t>(rng())) : -500 + static_cast<int64_t>(rng() % range);
    } else {
      static uint64_t const ranges[] = {1, 1ull << 33, 1000, 1ull << 62, 0, 1ull << 40};
      uint64_t const range = ranges[stripe];
      v = range == 0 ? static_cast<int64_t>(rng()) : static_cast<int64_t>(1234567890123ll + (rng() % range));
    }
    out.values[r] = v;
  }
  return out;
}

/// Survival by stripes of 1024 rows (column-independent, so all columns of a MiniRG share it).
std::vector<uint8_t> make_survivors(uint32_t rows, uint64_t seed, int pattern)
{
  std::mt19937_64 rng(seed);
  std::vector<uint8_t> bitmap(((rows + 7) / 8 + 63) / 64 * 64, 0);
  static double const stripes[][6] = {{1.0, 0.5, 0.0, 0.07, 1.0, 0.98}, {1.0, 1.0, 1.0, 1.0, 1.0, 1.0}};
  for (uint32_t r = 0; r < rows; ++r) {
    double const p = stripes[pattern][(r / 1024) % 6];
    if ((rng() % 1000) < p * 1000) { bitmap[r / 8] |= static_cast<uint8_t>(1u << (r % 8)); }
  }
  return bitmap;
}

bool bit_of(std::vector<uint8_t> const& bitmap, uint32_t r) { return (bitmap[r / 8] >> (r % 8)) & 1u; }

/// The dictionary section bytes and chunk flags of a dictionary column.
std::pair<std::vector<uint8_t>, uint16_t> dictionary_section(column_spec const& spec, uint64_t seed)
{
  if (!spec.dictionary) { return {{}, 0}; }
  std::vector<uint8_t> body;
  if (spec.type == k_byte_array) {
    std::vector<std::string> const d = string_dictionary(seed);
    if (spec.dictionary == 1) { return {vs::pack_string_dictionary(d), 0}; }
    for (auto const& s : d) {
      put_u32(body, static_cast<uint32_t>(s.size()));
      body.insert(body.end(), s.begin(), s.end());
    }
  } else {
    std::vector<int64_t> const d = fixed_dictionary(spec.type, seed);
    if (spec.type == k_int64) {
      body = vs::pack_fixed_dictionary_i64(d);
    } else {
      std::vector<int32_t> d32(d.begin(), d.end());
      body = vs::pack_fixed_dictionary_i32(d32);
    }
    if (spec.dictionary == 1) { return {body, 0}; }
  }
  if (spec.dictionary == 3) { return {snappy_compress(body), vs::CHUNK_FLAG_DICT_RAW_BYPASS | vs::CHUNK_FLAG_DICT_SNAPPY}; }
  return {body, vs::CHUNK_FLAG_DICT_RAW_BYPASS};
}

/// The stored DATA_PAGE V1 body of page rows [first, first + count).
std::vector<uint8_t> raw_page_body(column_spec const& spec, column_rows const& data, uint32_t first, uint32_t count)
{
  std::vector<uint8_t> body;
  if (spec.nullable) {
    std::vector<uint32_t> levels(count);
    for (uint32_t k = 0; k < count; ++k) { levels[k] = data.valid[first + k] ? 1u : 0u; }
    std::vector<uint8_t> const runs = rle_hybrid(levels, 1);
    put_u32(body, static_cast<uint32_t>(runs.size()));
    body.insert(body.end(), runs.begin(), runs.end());
  }
  std::vector<uint32_t> idx;
  for (uint32_t k = 0; k < count; ++k) {
    if (data.valid[first + k]) { idx.push_back(first + k); }
  }
  if (spec.dictionary) {
    uint32_t const entries = spec.type == k_byte_array ? 50 : (spec.type == k_int64 ? 300 : 37);
    uint32_t const width   = bits_for(entries - 1);
    std::vector<uint32_t> codes;
    for (uint32_t r : idx) { codes.push_back(data.codes[r]); }
    body.push_back(static_cast<uint8_t>(width));
    std::vector<uint8_t> const runs = rle_hybrid(codes, width);
    body.insert(body.end(), runs.begin(), runs.end());
  } else if (spec.type == k_byte_array) {
    if (spec.raw_encoding == k_dlba) {
      std::vector<int64_t> lengths;
      for (uint32_t r : idx) { lengths.push_back(static_cast<int64_t>(data.strings[r].size())); }
      std::vector<uint8_t> const head = delta_binary_packed(lengths, true);
      body.insert(body.end(), head.begin(), head.end());
      for (uint32_t r : idx) { body.insert(body.end(), data.strings[r].begin(), data.strings[r].end()); }
    } else {
      for (uint32_t r : idx) {
        put_u32(body, static_cast<uint32_t>(data.strings[r].size()));
        body.insert(body.end(), data.strings[r].begin(), data.strings[r].end());
      }
    }
  } else if (spec.type == k_boolean) {
    std::vector<uint32_t> bits;
    for (uint32_t r : idx) { bits.push_back(static_cast<uint32_t>(data.values[r])); }
    if (spec.raw_encoding == k_rle) {
      std::vector<uint8_t> const runs = rle_hybrid(bits, 1);
      put_u32(body, static_cast<uint32_t>(runs.size()));
      body.insert(body.end(), runs.begin(), runs.end());
    } else {
      put_bits(body, std::vector<uint64_t>(bits.begin(), bits.end()), 1);
    }
  } else if (spec.raw_encoding == k_dbp) {
    std::vector<int64_t> values;
    for (uint32_t r : idx) { values.push_back(data.values[r]); }
    std::vector<uint8_t> const stream = delta_binary_packed(values, spec.type == k_int32);
    body.insert(body.end(), stream.begin(), stream.end());
  } else {
    for (uint32_t r : idx) {
      int64_t const v = data.values[r];
      for (int b = 0; b < (spec.type == k_int64 ? 8 : 4); ++b) { body.push_back(static_cast<uint8_t>(v >> (8 * b))); }
    }
  }
  return spec.codec == k_snappy ? snappy_compress(body) : body;
}

/// LSB-first bitmap of `bits`.
std::vector<uint8_t> pack_bitmap(std::vector<bool> const& bits)
{
  std::vector<uint8_t> out((bits.size() + 7) / 8, 0);
  for (size_t i = 0; i < bits.size(); ++i) {
    if (bits[i]) { out[i / 8] |= static_cast<uint8_t>(1u << (i % 8)); }
  }
  return out;
}

/// A name for the kind of page `p` is, for the coverage tally: output encoding, lane layout or Parquet encoding,
/// codec, NULLs, survival.
std::string page_variant(column_spec const& spec, vs::EncodedPageInput const& p)
{
  static char const* types[] = {"INT32", "INT64", "BYTE_ARRAY", "BOOLEAN"};
  static char const* modes[] = {"scalar", "AVX2", "AVX-512"};
  std::string v = std::string(types[spec.type]) + " " + gpu_unpack_test::encoding_name(p.meta.enc_kind);
  if (p.meta.enc_kind == vs::ENC_EMPTY) { return v; }
  if (p.meta.enc_kind == vs::ENC_RAW_BYPASS) {
    int32_t const e = spec.dictionary ? k_rle_dictionary : spec.raw_encoding;
    v += e == k_plain ? " PLAIN" : e == k_rle ? " RLE" : e == k_dbp ? " DELTA_BINARY_PACKED" : e == k_dlba ? " DELTA_LENGTH_BYTE_ARRAY" : " RLE_DICTIONARY";
    v += spec.codec == k_snappy ? " snappy" : " uncompressed";
  } else if (p.meta.enc_kind != vs::ENC_STR_STREAM && p.meta.enc_kind != vs::ENC_SNAPPY_STR) {
    v += std::string(" ") + modes[p.meta.vector_width_mode];
  }
  if (p.meta.flags & vs::FLAG_HAS_MINIBLOCK_TABLE) { v += " miniblocks"; }
  if (p.meta.flags & vs::FLAG_PACKED_STR_LENGTHS) { v += " length-groups"; }
  if (spec.dictionary) { v += spec.dictionary == 1 ? " dict=hardware" : spec.dictionary == 2 ? " dict=bypassed" : " dict=bypassed+snappy"; }
  if (spec.nullable) { v += " nullable"; }
  v += (p.meta.flags & vs::FLAG_ALL_SURVIVE) ? " all-rows-survive" : " some-rows-survive";
  return v;
}

/// Pages of a finished chunk.
uint32_t footer_pages(segment_vector const& segment)
{
  vs::ChunkFooter f{};
  std::memcpy(&f, segment.chunk.data() + segment.chunk.size() - sizeof(f), sizeof(f));
  return f.page_count;
}

/// Build one column chunk of card output; count its pages into `c`'s tallies.
segment_vector build_segment(column_spec const& spec,
                             column_rows const& data,
                             std::vector<uint8_t> const& survivors,
                             uint32_t rows,
                             uint64_t seed,
                             uint32_t plan_offset,
                             case_vector* c)
{
  std::vector<vs::EncodedPageInput> pages;
  bool const is_32bit   = spec.type != k_int64;
  constexpr uint32_t k_stored = 1u << 24;  // large enough that no packed page falls back to raw
  uint32_t first = 0, page = 0;
  while (first < rows) {
    uint32_t const count = std::min(spec.page_sizes[page % spec.page_sizes.size()], rows - first);
    // The plans continue across the MiniRGs of a column (`plan_offset`), so short chunks still reach every plan.
    page_plan const& plan = spec.plans[(page + plan_offset) % spec.plans.size()];
    // Survivors and their dense (non-NULL) values.
    std::vector<bool> survivor_valid;
    std::vector<int64_t> dense_values;
    std::vector<std::string> dense_strings;
    for (uint32_t r = first; r < first + count; ++r) {
      if (!bit_of(survivors, r)) { continue; }
      survivor_valid.push_back(data.valid[r]);
      if (!data.valid[r]) { continue; }
      if (spec.dictionary) {
        dense_values.push_back(data.codes[r]);
      } else if (spec.type == k_byte_array) {
        dense_strings.push_back(data.strings[r]);
      } else {
        dense_values.push_back(data.values[r]);
      }
    }
    uint32_t const surviving = static_cast<uint32_t>(survivor_valid.size());
    std::vector<uint8_t> const validity = spec.nullable ? pack_bitmap(survivor_valid) : std::vector<uint8_t>{};
    vs::EncodedPageInput p{};
    if (surviving == 0) {
      p = vs::pack_fixed_page(page, first, count, 0, vs::ENC_EMPTY, vs::VEC_AVX512_512, is_32bit, false, {}, 0, {}, k_stored, {});
    } else if (plan.kind == vs::ENC_RAW_BYPASS) {
      std::vector<uint8_t> const body = raw_page_body(spec, data, first, count);
      p.meta.magic              = vs::PAGE_DIR_MAGIC;
      p.meta.enc_kind           = vs::ENC_RAW_BYPASS;
      p.meta.vector_width_mode  = vs::VEC_AVX512_512;
      p.meta.flags              = static_cast<uint16_t>((surviving == count ? vs::FLAG_ALL_SURVIVE : 0) | (is_32bit ? vs::FLAG_IS_32BIT : 0));
      p.meta.page_idx           = page;
      p.meta.first_row          = first;
      p.meta.page_rows          = count;
      p.meta.surviving_rows     = surviving;
      p.meta.non_null_survivors = static_cast<uint32_t>(spec.type == k_byte_array && !spec.dictionary ? dense_strings.size() : dense_values.size());
      p.meta.stored_page_bytes  = static_cast<uint32_t>(body.size());
      p.vec_payload             = body;
      p.meta.vec_bytes          = static_cast<uint32_t>(body.size());
    } else if (spec.type == k_byte_array && !spec.dictionary) {
      if (plan.kind == vs::ENC_SNAPPY_STR) {
        std::vector<uint8_t> concat;
        std::vector<uint32_t> lengths;
        for (auto const& s : dense_strings) {
          concat.insert(concat.end(), s.begin(), s.end());
          lengths.push_back(static_cast<uint32_t>(s.size()));
        }
        p = vs::pack_snappy_string_page(page, first, count, 0, snappy_compress(concat), lengths, k_stored, {});
      } else {
        p = vs::pack_string_page(page, first, count, 0, dense_strings, surviving, validity, k_stored, {});
        if (plan.packed_lengths) {
          // Replace the 32-bit lengths with length groups (FLAG_PACKED_STR_LENGTHS), keeping the validity bitmap.
          std::vector<uint32_t> lengths;
          for (auto const& s : dense_strings) { lengths.push_back(static_cast<uint32_t>(s.size())); }
          std::vector<uint8_t> aux;
          for (uint32_t w : ::slice_rebuild::pack_length_words(lengths)) { put_u32(aux, w); }
          aux.insert(aux.end(), validity.begin(), validity.end());
          p.aux_payload    = aux;
          p.meta.aux_bytes = static_cast<uint32_t>(aux.size());
          p.meta.flags |= vs::FLAG_PACKED_STR_LENGTHS;
        }
      }
    } else {
      // Fixed-width card pages, and dictionary codes of string columns (DICT_BP, full-width FIXED_PLAIN).
      bool const page_32bit = spec.type == k_byte_array ? (plan.kind != vs::ENC_FIXED_PLAIN) : is_32bit;
      p = vs::pack_fixed_page(page, first, count, 0, static_cast<vs::EncKind>(plan.kind), static_cast<vs::VectorWidthMode>(plan.mode),
                              page_32bit, plan.miniblocks, dense_values, surviving, validity, k_stored, {});
    }
    ++c->page_kinds[p.meta.enc_kind];
    ++c->page_variants[page_variant(spec, p)];
    pages.push_back(p);
    first += count;
    ++page;
  }
  // Pages arrive in slice completion order: lay their sections out shuffled.
  std::mt19937_64 rng(seed);
  std::shuffle(pages.begin(), pages.end(), rng);
  auto const [section, flags] = dictionary_section(spec, spec.seed);
  segment_vector seg;
  seg.chunk                   = vs::finalize_chunk_buffer(pages, section, k_stored, 0, flags);
  seg.bitmap                  = survivors;
  seg.bitmap_rows             = rows;
  seg.single_v1_encoding      = spec.single_v1 ? (spec.dictionary ? k_rle_dictionary : spec.raw_encoding) : -1;
  seg.codec                   = spec.codec;
  seg.nullable                = spec.nullable;
  seg.dictionary_pages_proven = spec.dictionary != 0;
  seg.hw_type                 = spec.type;
  return seg;
}

// ── The CPU unpacker's answer ───────────────────────────────────────────────────────────────────────────────────

/// Unpack every segment of every column with the runtime's production entry and join the segments in order.
bool cpu_unpack(case_vector* c)
{
  c->expected.clear();
  for (auto const& col : c->columns) {
    expected_column out;
    for (auto const& seg : col.segments) {
      rt::ParquetColumnChunkMeta cm{};
      cm.codec = seg.codec;
      if (seg.dictionary_pages_proven) {
        cm.has_dictionary_page      = true;
        cm.encodings_mask           = (1u << rt::PARQUET_ENC_RLE_DICTIONARY) | (1u << rt::PARQUET_ENC_PLAIN) | (1u << rt::PARQUET_ENC_RLE);
        cm.has_encoding_stats       = true;
        cm.data_pages_all_dictionary = true;
      }
      rt::FpgaChunkUnpackerForTest unpacker(cm, static_cast<rt::HwPhysicalType>(seg.hw_type), seg.nullable,
                                            "/nonexistent/gpu-unpack-test.parquet", seg.single_v1_encoding,
                                            /*preserve_dict=*/false);
      rt::UnpackedColumn piece;
      std::string error;
      bool ok = false;
      try {
        ok = unpacker.unpack_pages(seg.chunk.data(), seg.chunk.size(), seg.bitmap.data(), seg.bitmap_rows, 0u, ~0u,
                                   false, &piece, &error);
      } catch (std::exception const& e) {
        error = std::string("exception: ") + e.what();
      }
      if (!ok) {
        c->cpu_ok    = false;
        c->cpu_error = error;
        return false;
      }
      if (piece.is_dict_encoded) {
        c->cpu_ok    = false;
        c->cpu_error = "CPU kept dictionary codes although preserve_dict is false";
        return false;
      }
      // Join: values, validity (bits of NULL-free pieces set), string offsets shifted by the characters before.
      uint32_t const before = out.rows;
      uint32_t const rows   = piece.row_count;
      std::vector<bool> bits(before + rows, true);
      for (uint32_t r = 0; r < before; ++r) { bits[r] = !out.has_nulls || ((out.validity[r / 8] >> (r % 8)) & 1u); }
      for (uint32_t r = 0; r < rows; ++r) {
        bits[before + r] = !piece.has_nulls || ((piece.buf_validity.data()[r / 8] >> (r % 8)) & 1u);
      }
      out.has_nulls = out.has_nulls || piece.has_nulls;
      out.validity  = pack_bitmap(bits);
      out.rows += rows;
      if (seg.hw_type == k_byte_array) {
        if (out.offsets.empty()) { out.offsets.push_back(0); }
        uint32_t const base = static_cast<uint32_t>(out.chars.size());
        for (uint32_t r = 0; r < rows; ++r) { out.offsets.push_back(base + piece.str_offsets_data()[r + 1]); }
        out.chars.insert(out.chars.end(), piece.buf_str_data.data(), piece.buf_str_data.data() + piece.str_data_bytes());
      } else {
        size_t const width = seg.hw_type == k_int64 ? 8 : 4;
        out.values.insert(out.values.end(), piece.buf_values.data(), piece.buf_values.data() + rows * width);
      }
    }
    if (col.hw_type == k_byte_array && out.offsets.empty()) { out.offsets.push_back(0); }
    if (!out.has_nulls) { out.validity.clear(); }
    c->expected.push_back(std::move(out));
  }
  c->cpu_ok = true;
  return true;
}

// ── Cases ───────────────────────────────────────────────────────────────────────────────────────────────────────

struct case_spec {
  std::string name;
  std::string covers;
  std::vector<column_spec> columns;
  std::vector<uint32_t> segment_rows = {6144, 4000};
  int survivor_pattern = 0;
  /// Corrupt the built case so the CPU must reject it (malformed-input cases).
  std::function<void(case_vector&)> corrupt;
  /// A limit of the GPU path: the GPU must report this `error_code` value (0: none).
  int32_t expected_gpu_error;
};

/// A well-formed case: two MiniRGs (6144 and 4000 rows), striped survivors, no corruption.
case_spec well_formed(std::string name, std::string covers, std::vector<column_spec> columns)
{
  return case_spec{std::move(name), std::move(covers), std::move(columns), {6144, 4000}, 0, nullptr, 0};
}

/// A malformed case: one MiniRG of 6144 rows, `corrupt` makes the CPU reject it.
case_spec malformed(std::string name, std::string covers, column_spec column, std::function<void(case_vector&)> corrupt)
{
  return case_spec{std::move(name), std::move(covers), {std::move(column)}, {6144}, 0, std::move(corrupt), 0};
}

/// A case the GPU path refuses by design with `code`.
case_spec gpu_limit(std::string name, std::string covers, column_spec column, int32_t code)
{
  return case_spec{std::move(name), std::move(covers), {std::move(column)}, {6144}, 0, nullptr, code};
}

case_vector build_case(case_spec const& spec, uint64_t seed)
{
  case_vector c;
  c.name   = spec.name;
  c.covers = spec.covers;
  c.page_kinds.assign(7, 0);
  c.columns.resize(spec.columns.size());
  for (size_t col = 0; col < spec.columns.size(); ++col) { c.columns[col].hw_type = spec.columns[col].type; }
  std::vector<uint32_t> plan_offset(spec.columns.size(), 0);
  for (size_t s = 0; s < spec.segment_rows.size(); ++s) {
    uint32_t const rows = spec.segment_rows[s];
    std::vector<uint8_t> const survivors = make_survivors(rows, seed * 131 + s, spec.survivor_pattern);
    for (uint32_t r = 0; r < rows; ++r) { c.surviving_rows += bit_of(survivors, r); }
    for (size_t col = 0; col < spec.columns.size(); ++col) {
      column_spec const& cs  = spec.columns[col];
      column_rows const data = make_rows(cs, rows, seed * 977 + col * 31 + s);
      segment_vector seg     = build_segment(cs, data, survivors, rows, seed + col * 7 + s, plan_offset[col], &c);
      plan_offset[col] += static_cast<uint32_t>(footer_pages(seg));
      seg.leaf_idx           = static_cast<uint32_t>(col);
      c.columns[col].segments.push_back(std::move(seg));
    }
  }
  if (spec.corrupt) { spec.corrupt(c); }
  c.expected_gpu_error = spec.expected_gpu_error;
  c.expect_cpu_reject  = static_cast<bool>(spec.corrupt);
  cpu_unpack(&c);
  return c;
}

page_plan card(int kind, uint8_t mode = vs::VEC_AVX512_512) { return page_plan{kind, mode, false, false}; }
page_plan miniblock(uint8_t mode) { return page_plan{vs::ENC_DELTA_FOR, mode, true, false}; }
page_plan packed_stream() { return page_plan{vs::ENC_STR_STREAM, vs::VEC_SCALAR, false, true}; }
page_plan raw() { return page_plan{vs::ENC_RAW_BYPASS}; }

/// Every lane layout of a fixed-width output encoding, plus raw pages in between.
std::vector<page_plan> fixed_card_plans()
{
  return {card(vs::ENC_FIXED_PLAIN, vs::VEC_SCALAR), raw(), card(vs::ENC_FIXED_PLAIN, vs::VEC_AVX2_256),
          card(vs::ENC_FIXED_PLAIN, vs::VEC_AVX512_512), card(vs::ENC_DELTA_FOR, vs::VEC_SCALAR),
          card(vs::ENC_DELTA_FOR, vs::VEC_AVX2_256), card(vs::ENC_DELTA_FOR, vs::VEC_AVX512_512),
          miniblock(vs::VEC_SCALAR), miniblock(vs::VEC_AVX2_256), miniblock(vs::VEC_AVX512_512), raw()};
}

std::vector<page_plan> dictionary_plans()
{
  return {card(vs::ENC_DICT_BP, vs::VEC_SCALAR), card(vs::ENC_DICT_BP, vs::VEC_AVX2_256),
          card(vs::ENC_DICT_BP, vs::VEC_AVX512_512), card(vs::ENC_FIXED_PLAIN, vs::VEC_AVX512_512),
          card(vs::ENC_FIXED_PLAIN, vs::VEC_AVX2_256), raw()};
}

column_spec fixed_column(uint8_t type, bool nullable, int32_t raw_encoding, int32_t codec, uint64_t seed)
{
  column_spec c;
  c.type         = type;
  c.nullable     = nullable;
  c.raw_encoding = raw_encoding;
  c.codec        = codec;
  c.page_sizes   = {512, 1024, 333, 700, 256, 1500, 8192};
  c.plans        = fixed_card_plans();
  c.seed         = seed;
  return c;
}

column_spec dictionary_column(uint8_t type, bool nullable, int dictionary, int32_t codec, uint64_t seed)
{
  column_spec c;
  c.type       = type;
  c.nullable   = nullable;
  c.dictionary = dictionary;
  c.codec      = codec;
  c.page_sizes = {1024, 512, 777, 256, 2048};
  c.plans      = dictionary_plans();
  c.seed       = seed;
  return c;
}

column_spec string_column(bool nullable, int32_t raw_encoding, int32_t codec, uint64_t seed)
{
  column_spec c;
  c.type         = k_byte_array;
  c.nullable     = nullable;
  c.raw_encoding = raw_encoding;
  c.codec        = codec;
  c.page_sizes   = {256, 300, 128, 290};
  c.plans        = {card(vs::ENC_STR_STREAM, vs::VEC_SCALAR), packed_stream(), raw()};
  if (!nullable) { c.plans.push_back(card(vs::ENC_SNAPPY_STR, vs::VEC_SCALAR)); }
  c.seed = seed;
  return c;
}

/// First page directory entry of `segment` whose encoding is `kind`, or nullptr.
vs::PageDirectoryEntry* find_page(segment_vector& segment, int kind)
{
  vs::ChunkFooter footer{};
  std::memcpy(&footer, segment.chunk.data() + segment.chunk.size() - sizeof(footer), sizeof(footer));
  auto* dir = reinterpret_cast<vs::PageDirectoryEntry*>(segment.chunk.data() + footer.dir_offset);
  for (uint32_t p = 0; p < footer.page_count; ++p) {
    if (dir[p].enc_kind == kind) { return &dir[p]; }
  }
  return nullptr;
}

vs::ChunkFooter footer_of(segment_vector const& segment)
{
  vs::ChunkFooter footer{};
  std::memcpy(&footer, segment.chunk.data() + segment.chunk.size() - sizeof(footer), sizeof(footer));
  return footer;
}

}  // namespace

std::vector<case_vector> build_cases()
{
  std::vector<case_spec> specs;

  // Well-formed cases: every output encoding, lane layout, raw Parquet encoding, NULLs, empty pages, two segments.
  specs.push_back(well_formed("fixed_card_and_raw_int32",
                   "INT32: ENC_FIXED_PLAIN, ENC_DELTA_FOR (single width, 256-row miniblocks) x scalar/AVX2/AVX-512 lanes; "
                   "raw PLAIN (uncompressed) and DELTA_BINARY_PACKED (Snappy); ENC_EMPTY",
                   {fixed_column(k_int32, false, k_plain, k_uncompressed, 11),
                    fixed_column(k_int32, false, k_dbp, k_snappy, 12)}));
  specs.push_back(well_formed("fixed_card_and_raw_int64",
                   "INT64 incl. deltas above 32 bits: ENC_FIXED_PLAIN, ENC_DELTA_FOR x lanes; raw DELTA_BINARY_PACKED "
                   "(Snappy) and PLAIN (Snappy)",
                   {fixed_column(k_int64, false, k_dbp, k_snappy, 21), fixed_column(k_int64, false, k_plain, k_snappy, 22)}));
  specs.push_back(well_formed("fixed_nullable",
                   "nullable INT32/INT64/BOOLEAN: validity bitmaps on card pages, definition levels on raw pages",
                   {fixed_column(k_int32, true, k_dbp, k_snappy, 31), fixed_column(k_int64, true, k_plain, k_uncompressed, 32),
                    fixed_column(k_boolean, true, k_rle, k_snappy, 33)}));
  specs.push_back(well_formed("boolean",
                   "BOOLEAN: card pages, raw PLAIN (bit-packed) and RLE",
                   {fixed_column(k_boolean, false, k_plain, k_snappy, 41), fixed_column(k_boolean, false, k_rle, k_uncompressed, 42)}));
  specs.push_back(well_formed("fixed_dictionary",
                   "INT32/INT64 dictionary chunks: ENC_DICT_BP x lanes, full-width ENC_FIXED_PLAIN codes, raw "
                   "RLE_DICTIONARY (kept-row path); hardware, bypassed and bypassed+Snappy dictionary sections",
                   {dictionary_column(k_int32, false, 1, k_snappy, 51), dictionary_column(k_int64, false, 2, k_snappy, 52),
                    dictionary_column(k_int32, false, 3, k_uncompressed, 53)}));
  specs.push_back(well_formed("fixed_dictionary_nullable",
                   "nullable dictionary chunks: codes with validity bitmaps, raw RLE_DICTIONARY with levels",
                   {dictionary_column(k_int32, true, 1, k_snappy, 61), dictionary_column(k_int64, true, 3, k_snappy, 62)}));
  specs.push_back(well_formed("string_card_and_raw",
                   "BYTE_ARRAY: ENC_STR_STREAM (32-bit and grouped lengths), ENC_SNAPPY_STR, raw "
                   "DELTA_LENGTH_BYTE_ARRAY (Snappy) and PLAIN (uncompressed)",
                   {string_column(false, k_dlba, k_snappy, 71), string_column(false, k_plain, k_uncompressed, 72)}));
  specs.push_back(well_formed("string_nullable",
                   "nullable BYTE_ARRAY: validity bitmaps on stream pages, levels on raw DLBA/PLAIN pages",
                   {string_column(true, k_dlba, k_snappy, 81), string_column(true, k_plain, k_snappy, 82)}));
  specs.push_back(well_formed("string_dictionary",
                   "string dictionary chunks: ENC_DICT_BP x lanes, ENC_FIXED_PLAIN 64-bit codes, raw RLE_DICTIONARY; "
                   "hardware, bypassed PLAIN and bypassed+Snappy dictionaries; nullable variant",
                   {dictionary_column(k_byte_array, false, 1, k_snappy, 91), dictionary_column(k_byte_array, false, 2, k_snappy, 92),
                    dictionary_column(k_byte_array, true, 3, k_snappy, 93)}));
  {
    case_spec all_survive = well_formed("every_row_survives",
                          "every row survives: raw pages take the all-survive path; mixed table of all column kinds",
                          {fixed_column(k_int32, false, k_dbp, k_snappy, 101), fixed_column(k_int64, true, k_plain, k_snappy, 102),
                           dictionary_column(k_int32, false, 1, k_snappy, 103), string_column(false, k_dlba, k_snappy, 104),
                           dictionary_column(k_byte_array, false, 3, k_snappy, 105)});
    all_survive.survivor_pattern = 1;
    specs.push_back(all_survive);
  }

  // Malformed cases: the CPU rejects each, so the GPU must report an error too.
  specs.push_back(malformed("bad_footer_magic", "malformed: footer magic", fixed_column(k_int32, false, k_dbp, k_snappy, 201), [](case_vector& c) { c.columns[0].segments[0].chunk[c.columns[0].segments[0].chunk.size() - 64] ^= 0xFF; }));
  specs.push_back(malformed("bad_dictionary_code", "malformed: ENC_DICT_BP code past a truncated hardware dictionary",
                   dictionary_column(k_int32, false, 1, k_snappy, 202), [](case_vector& c) {
                     // Shrink the dictionary by one entry (4 bytes); the codes keep reaching the last entry.
                     auto& seg = c.columns[0].segments[0];
                     vs::ChunkFooter f = footer_of(seg);
                     f.dict_bytes -= 4;
                     std::memcpy(seg.chunk.data() + seg.chunk.size() - 64, &f, 64);
                   }));
  specs.push_back(malformed("bad_string_lengths", "malformed: ENC_STR_STREAM lengths not adding up to the string bytes",
                   string_column(false, k_dlba, k_snappy, 203), [](case_vector& c) {
                     auto& seg = c.columns[0].segments[0];
                     vs::PageDirectoryEntry* e = find_page(seg, vs::ENC_STR_STREAM);
                     vs::ChunkFooter f = footer_of(seg);
                     if (e != nullptr && !(e->flags & vs::FLAG_PACKED_STR_LENGTHS)) { seg.chunk[f.aux_offset + e->aux_offset] += 1; }
                   }));
  specs.push_back(malformed("bad_snappy_string", "malformed: ENC_SNAPPY_STR stream whose first tag copies before the output",
                   string_column(false, k_dlba, k_snappy, 204), [](case_vector& c) {
                     auto& seg = c.columns[0].segments[0];
                     vs::PageDirectoryEntry* e = find_page(seg, vs::ENC_SNAPPY_STR);
                     vs::ChunkFooter f = footer_of(seg);
                     if (e == nullptr) { return; }
                     uint8_t* stream = seg.chunk.data() + f.vec_offset + e->vec_offset;
                     size_t head = 0;
                     while (stream[head] & 0x80u) { ++head; }
                     stream[head + 1] = 0x01;  // copy-1 tag, offset high bits 0: offset = next byte, before any output
                   }));
  specs.push_back(malformed("bad_raw_snappy", "malformed: raw page Snappy stream cut short",
                   fixed_column(k_int32, false, k_dbp, k_snappy, 205), [](case_vector& c) {
                     auto& seg = c.columns[0].segments[0];
                     vs::PageDirectoryEntry* e = find_page(seg, vs::ENC_RAW_BYPASS);
                     vs::ChunkFooter f = footer_of(seg);
                     if (e == nullptr) { return; }
                     uint8_t* stream = seg.chunk.data() + f.vec_offset + e->vec_offset;
                     stream[0] = static_cast<uint8_t>(stream[0] + 1);  // declared length one byte longer
                   }));
  specs.push_back(malformed("bad_validity_popcount", "malformed: validity bitmap marking one row more than non_null_survivors",
                   fixed_column(k_int32, true, k_dbp, k_snappy, 206), [](case_vector& c) {
                     auto& seg = c.columns[0].segments[0];
                     vs::ChunkFooter f = footer_of(seg);
                     auto* dir = reinterpret_cast<vs::PageDirectoryEntry*>(seg.chunk.data() + f.dir_offset);
                     for (uint32_t p = 0; p < f.page_count; ++p) {
                       vs::PageDirectoryEntry& e = dir[p];
                       if ((e.flags & vs::FLAG_HAS_VALIDITY_BITMAP) && e.non_null_survivors < e.surviving_rows &&
                           e.enc_kind == vs::ENC_FIXED_PLAIN) {
                         uint8_t* bitmap = seg.chunk.data() + f.aux_offset + e.aux_offset + e.aux_bytes - (e.surviving_rows + 7) / 8;
                         for (uint32_t r = 0; r < e.surviving_rows; ++r) {
                           if (!((bitmap[r / 8] >> (r % 8)) & 1u)) {
                             bitmap[r / 8] |= static_cast<uint8_t>(1u << (r % 8));
                             return;
                           }
                         }
                       }
                     }
                   }));
  column_spec miniblock_pages = fixed_column(k_int64, false, k_dbp, k_snappy, 207);
  miniblock_pages.plans       = {miniblock(vs::VEC_AVX512_512), miniblock(vs::VEC_AVX2_256)};
  specs.push_back(malformed("bad_miniblock_offset", "malformed: ENC_DELTA_FOR miniblock offset off by 64 bytes",
                   miniblock_pages, [](case_vector& c) {
                     auto& seg = c.columns[0].segments[0];
                     vs::ChunkFooter f = footer_of(seg);
                     auto* dir = reinterpret_cast<vs::PageDirectoryEntry*>(seg.chunk.data() + f.dir_offset);
                     for (uint32_t p = 0; p < f.page_count; ++p) {
                       vs::PageDirectoryEntry& e = dir[p];
                       if ((e.flags & vs::FLAG_HAS_MINIBLOCK_TABLE) && e.non_null_survivors > 256) {
                         uint8_t* meta = seg.chunk.data() + f.aux_offset + e.aux_offset + 16;  // second miniblock
                         uint32_t offset = 0;
                         std::memcpy(&offset, meta + 8, 4);
                         offset += 64;
                         std::memcpy(meta + 8, &offset, 4);
                         return;
                       }
                     }
                   }));
  specs.push_back(malformed("bad_raw_survivors", "malformed: raw page whose directory survivors disagree with the bitmap",
                   fixed_column(k_int32, false, k_plain, k_uncompressed, 208), [](case_vector& c) {
                     auto& seg = c.columns[0].segments[0];
                     vs::ChunkFooter f = footer_of(seg);
                     auto* dir = reinterpret_cast<vs::PageDirectoryEntry*>(seg.chunk.data() + f.dir_offset);
                     for (uint32_t p = 0; p < f.page_count; ++p) {
                       vs::PageDirectoryEntry& e = dir[p];
                       if (e.enc_kind == vs::ENC_RAW_BYPASS && e.surviving_rows < e.page_rows && e.surviving_rows > 1) {
                         // Clear one survivor bit of the page; the directory still counts it.
                         for (uint32_t r = e.first_row; r < e.first_row + e.page_rows; ++r) {
                           if ((seg.bitmap[r / 8] >> (r % 8)) & 1u) {
                             seg.bitmap[r / 8] &= static_cast<uint8_t>(~(1u << (r % 8)));
                             return;
                           }
                         }
                       }
                     }
                   }));
  {
    column_spec no_header = fixed_column(k_int32, false, k_dbp, k_snappy, 209);
    no_header.single_v1   = false;
    specs.push_back(gpu_limit("raw_page_needs_file_header",
                              "GPU limit: raw page in a chunk without a single DATA_PAGE V1 encoding (the CPU reads the "
                              "header from the file, which this test does not have)",
                              no_header, 19));
    column_spec big_pages = string_column(false, k_dlba, k_snappy, 210);
    big_pages.page_sizes  = {4000};
    big_pages.plans       = {raw()};
    specs.push_back(gpu_limit("raw_page_over_staging",
                              "GPU limit: a raw page decompressing to more than the 72 KiB shared-memory staging",
                              big_pages, 22));
  }

  std::vector<case_vector> cases;
  uint64_t seed = 1;
  for (auto const& spec : specs) { cases.push_back(build_case(spec, seed++)); }
  return cases;
}

namespace {

/// The whole file at `path`.
std::vector<uint8_t> read_file(std::filesystem::path const& path)
{
  std::ifstream in(path, std::ios::binary);
  if (!in) { throw std::runtime_error("cannot read " + path.string()); }
  return std::vector<uint8_t>((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

/// Rows of a tab-separated file with a header line, as name -> value maps.
std::vector<std::map<std::string, std::string>> read_table(std::filesystem::path const& path)
{
  std::ifstream in(path);
  if (!in) { throw std::runtime_error("cannot read " + path.string()); }
  std::string line;
  std::vector<std::string> header;
  std::vector<std::map<std::string, std::string>> rows;
  auto split = [](std::string const& text) {
    std::vector<std::string> fields;
    std::stringstream stream(text);
    std::string field;
    while (std::getline(stream, field, '\t')) { fields.push_back(field); }
    return fields;
  };
  if (std::getline(in, line)) { header = split(line); }
  while (std::getline(in, line)) {
    std::vector<std::string> const fields = split(line);
    if (fields.size() != header.size()) { throw std::runtime_error("malformed line in " + path.string()); }
    std::map<std::string, std::string> row;
    for (size_t i = 0; i < fields.size(); ++i) { row[header[i]] = fields[i]; }
    rows.push_back(row);
  }
  return rows;
}

/// Tally the pages of a captured chunk by variant (type, output encoding, lane layout or Parquet encoding, flags).
void tally_captured_pages(segment_vector const& seg, case_vector* c)
{
  static char const* types[] = {"INT32", "INT64", "BYTE_ARRAY", "BOOLEAN"};
  static char const* modes[] = {"scalar", "AVX2", "AVX-512"};
  vs::ChunkFooter f{};
  std::memcpy(&f, seg.chunk.data() + seg.chunk.size() - sizeof(f), sizeof(f));
  if (f.magic != vs::CHUNK_FOOTER_MAGIC) { return; }
  auto const* dir = reinterpret_cast<vs::PageDirectoryEntry const*>(seg.chunk.data() + f.dir_offset);
  for (uint32_t p = 0; p < f.page_count; ++p) {
    vs::PageDirectoryEntry const& e = dir[p];
    if (e.enc_kind > vs::ENC_SNAPPY_STR) { continue; }
    ++c->page_kinds[e.enc_kind];
    std::string v = std::string(types[seg.hw_type & 3u]) + " " + encoding_name(e.enc_kind);
    if (e.enc_kind == vs::ENC_RAW_BYPASS) {
      int32_t const enc = seg.single_v1_encoding;
      v += enc == k_plain ? " PLAIN" : enc == k_rle ? " RLE" : enc == k_dbp ? " DELTA_BINARY_PACKED"
           : enc == k_dlba ? " DELTA_LENGTH_BYTE_ARRAY" : enc == k_rle_dictionary ? " RLE_DICTIONARY"
           : enc == 2 ? " PLAIN_DICTIONARY" : " needs-file-header";
      v += seg.codec == k_snappy ? " snappy" : " uncompressed";
    } else if (e.enc_kind != vs::ENC_EMPTY && e.enc_kind != vs::ENC_STR_STREAM && e.enc_kind != vs::ENC_SNAPPY_STR) {
      v += std::string(" ") + modes[e.vector_width_mode % 3u];
    }
    if (e.flags & vs::FLAG_HAS_MINIBLOCK_TABLE) { v += " miniblocks"; }
    if (e.flags & vs::FLAG_PACKED_STR_LENGTHS) { v += " length-groups"; }
    if (e.flags & vs::FLAG_HAS_VALIDITY_BITMAP) { v += " validity"; }
    if (e.enc_kind != vs::ENC_EMPTY) {
      v += (e.flags & vs::FLAG_ALL_SURVIVE) ? " all-rows-survive" : " some-rows-survive";
    }
    if (f.dict_bytes > 0) {
      v += (f.chunk_flags & vs::CHUNK_FLAG_DICT_RAW_BYPASS)
             ? ((f.chunk_flags & vs::CHUNK_FLAG_DICT_SNAPPY) ? " dict=bypassed+snappy" : " dict=bypassed")
             : " dict=hardware";
    }
    ++c->page_variants[v];
  }
}

}  // namespace

std::vector<case_vector> load_captured_cases(std::vector<std::string> const& roots)
{
  namespace fs = std::filesystem;
  std::vector<fs::path> groups;
  for (auto const& root : roots) {
    for (auto const& entry : fs::recursive_directory_iterator(root)) {
      if (entry.is_directory() && entry.path().filename().string().rfind("rg-", 0) == 0) { groups.push_back(entry.path()); }
    }
  }
  std::sort(groups.begin(), groups.end());
  std::vector<case_vector> cases;
  for (fs::path const& group : groups) {
    case_vector c;
    c.name = group.parent_path().filename().string() + "/" + group.filename().string();
    c.page_kinds.assign(7, 0);
    std::map<std::string, std::string> rg;
    {
      std::ifstream in(group / "row_group.tsv");
      std::string key, value;
      while (in >> key >> value) { rg[key] = value; }
    }
    c.covers = "captured card output: " + rg["file_path"] + " row group " + rg["rg_idx"] + ", rows " + rg["total_rows"] +
               ", deferred string predicates " + rg["deferred_str_preds"] + ", preunpacked columns " +
               rg["preunpacked_cols"] + ", key pass " + rg["key_pass"];
    bool needs_header = false;
    for (auto const& row : read_table(group / "segments.tsv")) {
      size_t const column = std::stoul(row.at("column"));
      if (c.columns.size() <= column) { c.columns.resize(column + 1); }
      segment_vector seg;
      seg.chunk                   = read_file(group / row.at("chunk_file"));
      seg.bitmap                  = read_file(group / row.at("bitmap_file"));
      seg.bitmap_rows             = static_cast<uint32_t>(std::stoul(row.at("bitmap_rows")));
      seg.single_v1_encoding      = row.at("single_v1_ok") == "1" ? std::stoi(row.at("single_v1_encoding")) : -1;
      seg.codec                   = std::stoi(row.at("codec"));
      seg.nullable                = std::stoi(row.at("max_def")) > 0;
      seg.dictionary_pages_proven = row.at("dictionary_pages_proven") == "1";
      seg.hw_type                 = static_cast<uint8_t>(std::stoi(row.at("hw_type")));
      seg.leaf_idx                = static_cast<uint32_t>(std::stoul(row.at("leaf_idx")));
      if (seg.chunk.size() != std::stoull(row.at("chunk_bytes")) || seg.bitmap.size() != std::stoull(row.at("bitmap_bytes"))) {
        throw std::runtime_error(group.string() + ": file sizes differ from segments.tsv");
      }
      c.columns[column].hw_type = seg.hw_type;
      tally_captured_pages(seg, &c);
      // A raw page of a chunk without the Stage-1 single-encoding proof needs the file's page header.
      if (seg.single_v1_encoding < 0) {
        vs::ChunkFooter f{};
        std::memcpy(&f, seg.chunk.data() + seg.chunk.size() - sizeof(f), sizeof(f));
        auto const* dir = reinterpret_cast<vs::PageDirectoryEntry const*>(seg.chunk.data() + f.dir_offset);
        for (uint32_t p = 0; p < f.page_count; ++p) {
          if (dir[p].enc_kind == vs::ENC_RAW_BYPASS && dir[p].surviving_rows > 0) { needs_header = true; }
        }
      }
      c.columns[column].segments.push_back(std::move(seg));
    }
    // The CPU reference: every column of the captured row group, joined over its segments.
    cpu_unpack(&c);
    c.surviving_rows = c.cpu_ok && !c.expected.empty() ? c.expected[0].rows : std::stoull(rg["surviving_rows"]);
    for (auto const& e : c.expected) {
      if (e.rows != c.surviving_rows) {
        c.cpu_ok    = false;
        c.cpu_error = "columns of the captured row group have different row counts";
      }
    }
    if (needs_header) { c.expected_gpu_error = 19; }
    cases.push_back(std::move(c));
  }
  return cases;
}

}  // namespace gpu_unpack_test
