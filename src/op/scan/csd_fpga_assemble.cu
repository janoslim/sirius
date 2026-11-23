/*
 * GPU kernels that turn the SmartSSD scan engine's output into cuDF column buffers (csd_fpga_assemble.hpp).
 *
 * Key Idea 1: one kernel for all output regions of a split: blockIdx.y picks the region, blockIdx.x and threadIdx.x
 * stride over its rows. Region starts in the staged streams are 64-byte aligned, so 4- and 8-byte loads are aligned.
 *
 * Key Idea 2 (compact tiles; layout: `CompactTileTranscoder::build_tile` in gpu-smartssd-olap
 * fpga-offloading/five-stage-page-core/model/compact_tile_transcoder.cpp):
 *   word0: [1:0] mode (0 DICT_BP, 1 VALUE_FOR, 2 DELTA_FOR, 3 LEN_FSST), [2] 8-byte values (LEN_FSST: raw string
 *          bytes), [9:3] bit width, [20:10] rows, [31:21] LEN_FSST minimum length bits [10:0]
 *   DICT_BP  : word0, packed codes
 *   VALUE_FOR: word0, base (4 or 8 B), packed (value - base)
 *   DELTA_FOR: word0, first value, minimum delta (both 4 or 8 B; no minimum delta for a 1-row tile), packed
 *              (delta - minimum delta), row 0 packed as 0
 *   LEN_FSST : word0, word1 ([23:0] string payload bytes, [31:24] minimum length bits [18:11]), packed
 *              (length - minimum length), payload (FSST codes or raw bytes) padded to 4 B
 *   "packed": value i sits at bit i * width of a little-endian bit stream, padded to 4 B.
 * Every tile starts on a 4-byte boundary but not on an 8-byte one, so tiles are read as 32-bit words.
 * One block of 256 threads decodes one tile; each thread handles 4 of its 1,024 rows.
 */
#include "op/scan/csd_fpga_assemble.hpp"

#include "flowcsd/csd_fsst_static_table.hpp"
#include "flowcsd/csd_rom_fsst_v5_table.hpp"

#include <rmm/exec_policy.hpp>

#include <thrust/scan.h>

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>
#include <string>

namespace sirius::op::scan {
namespace {

constexpr unsigned THREADS_PER_BLOCK = 256;
constexpr unsigned BLOCKS_PER_REGION = 64;
constexpr std::size_t MAX_REGIONS_PER_LAUNCH = 65535;  // gridDim.y limit
constexpr std::uint32_t KIND_FIXED = 1, KIND_DICT = 2, KIND_STRING = 3;

__device__ inline void store_narrow(void* dst, std::uint32_t dst_w, std::uint64_t row, std::uint64_t value)
{
  if (dst_w == 8u) {
    static_cast<std::uint64_t*>(dst)[row] = value;
  } else if (dst_w == 2u) {
    static_cast<std::uint16_t*>(dst)[row] = std::uint16_t(value);
  } else if (dst_w == 1u) {
    static_cast<std::uint8_t*>(dst)[row] = std::uint8_t(value);
  } else {
    static_cast<std::uint32_t*>(dst)[row] = std::uint32_t(value);
  }
}

__global__ void region_copy_kernel(csd_region_copy const* regions)
{
  csd_region_copy const r   = regions[blockIdx.y];
  std::uint64_t const first = std::uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  std::uint64_t const step  = std::uint64_t(gridDim.x) * blockDim.x;
  std::uint32_t const dst_w = r.dst_width != 0u ? r.dst_width : r.width;
  if (r.kind == KIND_FIXED) {
    if (r.width == 8) {
      auto const* src = reinterpret_cast<std::uint64_t const*>(r.src_main);
      for (std::uint64_t k = first; k < r.elements; k += step) { store_narrow(r.dst, dst_w, r.dst_row + k, src[k]); }
    } else {
      auto const* src = reinterpret_cast<std::uint32_t const*>(r.src_main);
      for (std::uint64_t k = first; k < r.elements; k += step) { store_narrow(r.dst, dst_w, r.dst_row + k, src[k]); }
    }
  } else if (r.kind == KIND_DICT) {
    auto const* codes = reinterpret_cast<std::uint32_t const*>(r.src_main + r.dict_entries * r.width);
    if (r.width == 8) {
      auto const* entries = reinterpret_cast<std::uint64_t const*>(r.src_main);
      for (std::uint64_t k = first; k < r.elements; k += step) {
        store_narrow(r.dst, dst_w, r.dst_row + k, entries[codes[k]]);
      }
    } else {
      auto const* entries = reinterpret_cast<std::uint32_t const*>(r.src_main);
      for (std::uint64_t k = first; k < r.elements; k += step) {
        store_narrow(r.dst, dst_w, r.dst_row + k, entries[codes[k]]);
      }
    }
  } else if (r.kind == KIND_STRING) {
    auto const* ends = reinterpret_cast<std::uint32_t const*>(r.src_main);
    auto* offsets    = static_cast<std::int32_t*>(r.dst) + r.dst_row + 1;
    for (std::uint64_t k = first; k < r.elements; k += step) {
      offsets[k] = static_cast<std::int32_t>(r.dst_chars_offset + std::int64_t(ends[k]));
    }
  }
}

/// Write per-row byte lengths of each raw string region (`REGION_STRING` or `REGION_DICT` with `width == 0`) into
/// `row_lengths[1 + dst_row + k]` prior to a single split-wide inclusive prefix sum.
__global__ void raw_string_lengths_kernel(csd_raw_string_region const* regions,
                                          std::uint64_t* row_lengths,
                                          std::uint32_t* error)
{
  csd_raw_string_region const r = regions[blockIdx.y];
  if (r.elements == 0u) { return; }
  std::uint64_t const first = std::uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  std::uint64_t const step  = std::uint64_t(gridDim.x) * blockDim.x;
  if (r.kind == KIND_STRING) {
    auto const* ends = reinterpret_cast<std::uint32_t const*>(r.src_main);
    for (std::uint64_t k = first; k < r.elements; k += step) {
      std::uint32_t const cur  = ends[k];
      std::uint32_t const prev = k == 0ULL ? 0u : ends[k - 1ULL];
      row_lengths[1ULL + r.dst_row + k] = std::uint64_t(cur - prev);
    }
  } else if (r.kind == KIND_DICT) {
    auto const* dict_ends = reinterpret_cast<std::uint32_t const*>(r.src_main);
    auto const* codes     = dict_ends + r.dict_entries;
    for (std::uint64_t k = first; k < r.elements; k += step) {
      std::uint32_t const c = codes[k];
      if (c >= r.dict_entries) {
        atomicCAS(error, 0u, 3u);
        row_lengths[1ULL + r.dst_row + k] = 0ULL;
      } else {
        std::uint32_t const begin         = c == 0u ? 0u : dict_ends[c - 1u];
        row_lengths[1ULL + r.dst_row + k] = std::uint64_t(dict_ends[c] - begin);
      }
    }
  }
}

/// Narrow verified 64-bit cumulative offsets (`< INT32_MAX`) into cuDF's 32-bit `offsets` array.
__global__ void narrow_offsets_u64_to_i32_kernel(std::uint64_t const* in_u64,
                                                 std::int32_t* out_i32,
                                                 std::uint64_t count)
{
  std::uint64_t const idx = std::uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < count) { out_i32[idx] = static_cast<std::int32_t>(in_u64[idx]); }
}

/// Copy surviving string bytes (`REGION_STRING` contiguous stream or `REGION_DICT` dictionary lookup) into `out_chars`
/// using all `BLOCKS_PER_REGION * THREADS_PER_BLOCK` GPU threads per region.
__global__ void raw_string_gather_chars_kernel(csd_raw_string_region const* regions,
                                               std::int32_t const* offsets,
                                               std::uint8_t* out_chars)
{
  csd_raw_string_region const r = regions[blockIdx.y];
  if (r.elements == 0u) { return; }
  std::uint64_t const first = std::uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  std::uint64_t const step  = std::uint64_t(gridDim.x) * blockDim.x;
  if (r.kind == KIND_STRING) {
    if (r.src_chars == nullptr || r.chars_bytes == 0ULL) { return; }
    std::uint8_t* dst       = out_chars + static_cast<std::uint32_t>(offsets[r.dst_row]);
    std::uint8_t const* src = r.src_chars;
    for (std::uint64_t b = first; b < r.chars_bytes; b += step) { dst[b] = __ldcg(src + b); }
  } else if (r.kind == KIND_DICT) {
    if (r.src_chars == nullptr) { return; }
    auto const* dict_ends = reinterpret_cast<std::uint32_t const*>(r.src_main);
    auto const* codes     = dict_ends + r.dict_entries;
    for (std::uint64_t k = first; k < r.elements; k += step) {
      std::uint32_t const c = codes[k];
      if (c >= r.dict_entries) { continue; }
      std::uint32_t const src_off = c == 0u ? 0u : dict_ends[c - 1u];
      std::uint32_t const dst_off = static_cast<std::uint32_t>(offsets[r.dst_row + k]);
      std::uint32_t const len     = static_cast<std::uint32_t>(offsets[r.dst_row + k + 1ULL]) - dst_off;
      std::uint8_t const* src     = r.src_chars + src_off;
      std::uint8_t* dst           = out_chars + dst_off;
      for (std::uint32_t b = 0u; b < len; ++b) { dst[b] = __ldcg(src + b); }
    }
  }
}

// ── Key Idea 2: compact tiles ────────────────────────────────────────────────────────────────────
constexpr unsigned TILE_THREADS         = 256;
constexpr unsigned ROWS_PER_THREAD      = CSD_TILE_ROWS / TILE_THREADS;
constexpr std::uint32_t MODE_DICT_BP    = 0, MODE_VALUE_FOR = 1, MODE_DELTA_FOR = 2, MODE_LEN_FSST = 3;
constexpr std::uint32_t FSST_SYMBOL_CODES = 256;  // table size on the device; code 255 is the escape
// First error a kernel met (0 = none), reported by `csd_tile_decoder::finish`.
constexpr std::uint32_t ERROR_TILE_HEADER = 1;   // invalid header, wrong mode or row count, or tile past its region
constexpr std::uint32_t ERROR_REGION_BYTES = 2;  // the tiles do not fill their region exactly
constexpr std::uint32_t ERROR_DICT_CODE    = 3;  // dictionary code beyond the dictionary
constexpr std::uint32_t ERROR_STRING_BYTES = 4;  // string payload decodes to a different size than the lengths say

struct tile_header {
  std::uint32_t mode;
  std::uint32_t wide;  ///< header bit 2: 8-byte values (VALUE_FOR, DELTA_FOR) or raw string bytes (LEN_FSST)
  std::uint32_t bit_width, rows;
};

__device__ tile_header read_tile_header(std::uint32_t word0)
{
  return {word0 & 0x3u, (word0 >> 2) & 0x1u, (word0 >> 3) & 0x7Fu, (word0 >> 10) & 0x7FFu};
}

/// Bytes of `rows` packed values of `bit_width` bits.
__device__ std::uint64_t packed_bytes(std::uint32_t rows, std::uint32_t bit_width)
{
  return (std::uint64_t(rows) * bit_width + 31) / 32 * 4;
}

/// Value `index` of a packed stream that starts at `words`. A value of up to 64 bits spans at most three words.
__device__ std::uint64_t unpack_bits(std::uint32_t const* words, std::uint32_t index, std::uint32_t bit_width)
{
  if (bit_width == 0) { return 0; }
  std::uint64_t const bit   = std::uint64_t(index) * bit_width;
  std::uint32_t const word  = std::uint32_t(bit >> 5);
  std::uint32_t const shift = std::uint32_t(bit & 31);
  std::uint64_t value       = std::uint64_t(words[word]) >> shift;
  std::uint32_t have        = 32 - shift;
  if (have < bit_width) {
    value |= std::uint64_t(words[word + 1]) << have;
    have += 32;
  }
  if (have < bit_width) { value |= std::uint64_t(words[word + 2]) << have; }
  return bit_width == 64 ? value : value & ((std::uint64_t(1) << bit_width) - 1);
}

/// A tile's base value: 8 bytes, or 4 bytes sign-extended (the transcoder's arithmetic is 64-bit).
__device__ std::uint64_t load_base(std::uint32_t const* words, bool wide)
{
  if (wide) { return std::uint64_t(words[0]) | (std::uint64_t(words[1]) << 32); }
  return std::uint64_t(std::int64_t(std::int32_t(words[0])));
}

__device__ void store_value(csd_tile_region const& region, std::uint64_t row, std::uint64_t value)
{
  std::uint32_t const dst_w = region.dst_width != 0u ? region.dst_width : region.width;
  store_narrow(region.dst, dst_w, row, value);
}

/// Inclusive prefix sums of the 1,024 values of a tile in shared memory (Hillis-Steele; needs TILE_THREADS threads).
template <typename T>
__device__ void tile_prefix_sum(T* values)
{
  for (unsigned distance = 1; distance < CSD_TILE_ROWS; distance <<= 1) {
    T add[ROWS_PER_THREAD];
    for (unsigned k = 0; k < ROWS_PER_THREAD; ++k) {
      unsigned const i = threadIdx.x + k * TILE_THREADS;
      add[k]           = i >= distance ? values[i - distance] : T(0);
    }
    __syncthreads();
    for (unsigned k = 0; k < ROWS_PER_THREAD; ++k) { values[threadIdx.x + k * TILE_THREADS] += add[k]; }
    __syncthreads();
  }
}

/// One thread per region walks its tile headers and records every tile's address. A tile's size follows from its
/// header alone. Tiles after a malformed one get a null address, so the decode kernels skip them.
__global__ void locate_tiles_kernel(csd_tile_region const* regions,
                                    std::size_t region_count,
                                    csd_tile_ref* tiles,
                                    std::uint32_t* error)
{
  std::size_t const index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= region_count) { return; }
  csd_tile_region const region  = regions[index];
  std::uint64_t const tile_count = (region.elements + CSD_TILE_ROWS - 1) / CSD_TILE_ROWS;
  std::uint64_t at               = 0;
  bool ok                        = true;
  for (std::uint64_t t = 0; t < tile_count; ++t) {
    csd_tile_ref ref{nullptr, std::uint32_t(index), std::uint32_t(t)};
    if (ok && at + 4 > region.tile_bytes) { ok = false; }
    if (ok) {
      auto const* words        = reinterpret_cast<std::uint32_t const*>(region.tiles + at);
      tile_header const header = read_tile_header(words[0]);
      std::uint64_t const rows = t + 1 < tile_count ? CSD_TILE_ROWS : region.elements - t * CSD_TILE_ROWS;
      bool const mode_fits =
        region.kind == KIND_DICT
          ? header.mode == MODE_DICT_BP
          : (region.kind == KIND_STRING
               ? header.mode == MODE_LEN_FSST
               : ((header.mode == MODE_VALUE_FOR || header.mode == MODE_DELTA_FOR) &&
                  header.wide == (region.width == 8 ? 1u : 0u)));
      std::uint64_t size             = 0;
      std::uint64_t const value_bytes = header.wide ? 8 : 4;
      std::uint64_t const packed      = packed_bytes(header.rows, header.bit_width);
      if (header.mode == MODE_DICT_BP) {
        size = 4 + packed;
      } else if (header.mode == MODE_VALUE_FOR) {
        size = 4 + value_bytes + packed;
      } else if (header.mode == MODE_DELTA_FOR) {
        size = 4 + (header.rows == 1 ? 1 : 2) * value_bytes + packed;
      } else if (at + 8 <= region.tile_bytes) {
        size = 8 + packed + (std::uint64_t(words[1] & 0xFFFFFFu) + 3) / 4 * 4;
      }
      ok = mode_fits && header.rows == rows && header.bit_width <= 64 && size != 0 &&
           at + size <= region.tile_bytes;
      if (ok) {
        ref.src = region.tiles + at;
        at += size;
      }
    }
    tiles[region.first_tile + t] = ref;
  }
  if (!ok) {
    atomicCAS(error, 0u, ERROR_TILE_HEADER);
  } else if (at != region.tile_bytes) {
    atomicCAS(error, 0u, ERROR_REGION_BYTES);
  }
}

/// One block per fixed-width or dictionary tile: unpack its rows into the output column.
__global__ void decode_value_tiles_kernel(csd_tile_ref const* tiles,
                                          csd_tile_region const* regions,
                                          std::uint32_t* error)
{
  __shared__ std::uint64_t s_sum[CSD_TILE_ROWS];  // DELTA_FOR: running sums of (delta - minimum delta)
  csd_tile_ref const ref = tiles[blockIdx.x];
  if (ref.src == nullptr) { return; }
  csd_tile_region const region = regions[ref.region];
  auto const* words            = reinterpret_cast<std::uint32_t const*>(ref.src);
  tile_header const header     = read_tile_header(words[0]);
  std::uint64_t const row0     = region.dst_row + std::uint64_t(ref.tile_in_region) * CSD_TILE_ROWS;
  std::uint32_t const value_words = header.wide ? 2 : 1;

  if (header.mode == MODE_DICT_BP) {
    for (std::uint32_t i = threadIdx.x; i < header.rows; i += TILE_THREADS) {
      std::uint64_t const code = unpack_bits(words + 1, i, header.bit_width);
      if (code >= region.dict_entries) {
        atomicCAS(error, 0u, ERROR_DICT_CODE);
        continue;
      }
      // Dictionary entries start at the region's 64-byte-aligned start, so 8-byte loads are aligned.
      std::uint64_t const value = region.width == 8
                                    ? reinterpret_cast<std::uint64_t const*>(region.dict)[code]
                                    : reinterpret_cast<std::uint32_t const*>(region.dict)[code];
      store_value(region, row0 + i, value);
    }
  } else if (header.mode == MODE_VALUE_FOR) {
    std::uint64_t const base  = load_base(words + 1, header.wide);
    std::uint32_t const* packed = words + 1 + value_words;
    for (std::uint32_t i = threadIdx.x; i < header.rows; i += TILE_THREADS) {
      store_value(region, row0 + i, base + unpack_bits(packed, i, header.bit_width));
    }
  } else {
    // value[i] = first + i * minimum delta + sum of the packed residuals of rows 1..i (64-bit wrap-around, as the
    // transcoder computes them).
    std::uint64_t const first = load_base(words + 1, header.wide);
    bool const has_deltas     = header.rows > 1;
    std::uint64_t const delta_min = has_deltas ? load_base(words + 1 + value_words, header.wide) : 0;
    std::uint32_t const* packed   = words + 1 + (has_deltas ? 2 : 1) * value_words;
    for (std::uint32_t i = threadIdx.x; i < CSD_TILE_ROWS; i += TILE_THREADS) {
      s_sum[i] = (i > 0 && i < header.rows) ? unpack_bits(packed, i, header.bit_width) : 0;
    }
    __syncthreads();
    tile_prefix_sum(s_sum);
    for (std::uint32_t i = threadIdx.x; i < header.rows; i += TILE_THREADS) {
      store_value(region, row0 + i, first + std::uint64_t(i) * delta_min + s_sum[i]);
    }
  }
}

/// Minimum string length of a LEN_FSST tile (19 bits split over its two header words).
__device__ std::uint32_t string_min_length(std::uint32_t word0, std::uint32_t word1)
{
  return ((word0 >> 21) & 0x7FFu) | (((word1 >> 24) & 0xFFu) << 11);
}

/// One block per string tile: the decoded bytes of its strings (the sum of their lengths).
__global__ void string_tile_bytes_kernel(csd_tile_ref const* tiles, std::uint64_t* tile_bytes)
{
  __shared__ std::uint64_t s_part[TILE_THREADS];
  csd_tile_ref const ref = tiles[blockIdx.x];
  std::uint64_t part     = 0;
  if (ref.src != nullptr) {
    auto const* words          = reinterpret_cast<std::uint32_t const*>(ref.src);
    tile_header const header   = read_tile_header(words[0]);
    std::uint32_t const minimum = string_min_length(words[0], words[1]);
    for (std::uint32_t i = threadIdx.x; i < header.rows; i += TILE_THREADS) {
      part += minimum + unpack_bits(words + 2, i, header.bit_width);
    }
  }
  s_part[threadIdx.x] = part;
  __syncthreads();
  for (unsigned half = TILE_THREADS / 2; half > 0; half >>= 1) {
    if (threadIdx.x < half) { s_part[threadIdx.x] += s_part[threadIdx.x + half]; }
    __syncthreads();
  }
  if (threadIdx.x == 0) { tile_bytes[blockIdx.x] = s_part[0]; }
}

/// Decode the FSST codes in[begin, end): a code is a symbol of 1..8 bytes, the escape code makes the next byte a
/// literal. `literal` says whether in[begin] is such a literal. Returns the decoded size; writes it to `out` unless
/// `out` is null.
__device__ std::uint32_t decode_fsst_piece(std::uint8_t const* in,
                                           std::uint32_t begin,
                                           std::uint32_t end,
                                           bool literal,
                                           std::uint64_t const* symbol_bytes,
                                           std::uint8_t const* symbol_lengths,
                                           std::uint8_t* out)
{
  std::uint32_t produced = 0;
  for (std::uint32_t p = begin; p < end; ++p) {
    std::uint8_t const code = in[p];
    if (literal) {
      if (out != nullptr) { out[produced] = code; }
      ++produced;
      literal = false;
    } else if (code == flowcsd::csd::FSST_ESCAPE_CODE) {
      literal = true;  // the literal may be the first byte of the next piece
    } else {
      std::uint32_t const length = symbol_lengths[code];
      if (out != nullptr) {
        std::uint64_t const bytes = symbol_bytes[code];
        for (std::uint32_t b = 0; b < length; ++b) { out[produced + b] = std::uint8_t(bytes >> (8 * b)); }
      }
      produced += length;
    }
  }
  return produced;
}

/// One block per string tile: string end offsets into the offsets column, string bytes into the chars buffer.
/// The strings of a tile are decoded back to back, so only the byte stream has to be decoded, not each string:
/// every thread decodes one piece of the FSST payload, first to size it, then (after the sizes of the pieces before
/// it are known) to write it.
__global__ void decode_string_tiles_kernel(csd_tile_ref const* tiles,
                                           csd_tile_region const* regions,
                                           std::uint64_t const* tile_starts,
                                           csd_string_column const* columns,
                                           std::uint64_t const* symbol_bytes,
                                           std::uint8_t const* symbol_lengths,
                                           std::uint32_t* error)
{
  __shared__ std::uint32_t s_end[CSD_TILE_ROWS];          // end offset of each string within the tile
  __shared__ std::uint32_t s_piece_bytes[TILE_THREADS];   // decoded size of each thread's payload piece
  csd_tile_ref const ref = tiles[blockIdx.x];
  if (ref.src == nullptr) { return; }
  csd_tile_region const region  = regions[ref.region];
  csd_string_column const column = columns[region.string_column];
  auto const* words              = reinterpret_cast<std::uint32_t const*>(ref.src);
  tile_header const header       = read_tile_header(words[0]);
  std::uint32_t const minimum    = string_min_length(words[0], words[1]);
  std::uint32_t const payload_bytes = words[1] & 0xFFFFFFu;

  // String end offsets: running sums of the lengths.
  for (std::uint32_t i = threadIdx.x; i < CSD_TILE_ROWS; i += TILE_THREADS) {
    s_end[i] = i < header.rows ? minimum + std::uint32_t(unpack_bits(words + 2, i, header.bit_width)) : 0;
  }
  __syncthreads();
  tile_prefix_sum(s_end);
  std::uint64_t const tile_start = tile_starts[blockIdx.x] - column.first_tile_start;  // column bytes before the tile
  auto* offsets = static_cast<std::int32_t*>(region.dst) + region.dst_row +
                  std::uint64_t(ref.tile_in_region) * CSD_TILE_ROWS + 1;
  for (std::uint32_t i = threadIdx.x; i < header.rows; i += TILE_THREADS) {
    offsets[i] = std::int32_t(tile_start + s_end[i]);
  }

  std::uint32_t const decoded_bytes = s_end[header.rows - 1];
  std::uint8_t const* payload       = ref.src + 8 + packed_bytes(header.rows, header.bit_width);
  std::uint8_t* chars               = column.chars + tile_start;
  bool const raw_bytes = header.wide != 0;
  if (raw_bytes) {
    // Raw string bytes (the transcoder keeps them when FSST would not shrink the tile).
    if (payload_bytes != decoded_bytes) {
      atomicCAS(error, 0u, ERROR_STRING_BYTES);
      return;
    }
    for (std::uint32_t p = threadIdx.x; p < payload_bytes; p += TILE_THREADS) { chars[p] = payload[p]; }
    return;
  }
  std::uint32_t const piece = (payload_bytes + TILE_THREADS - 1) / TILE_THREADS;
  std::uint32_t const begin = min(threadIdx.x * piece, payload_bytes);
  std::uint32_t const end   = min(begin + piece, payload_bytes);
  // The piece starts with a literal if an odd number of escape bytes ends right before it: the first escape byte of
  // a run is an escape code (the byte before it is not), the second its literal, and so on.
  bool literal = false;
  for (std::uint32_t p = begin; p > 0 && payload[p - 1] == flowcsd::csd::FSST_ESCAPE_CODE; --p) { literal = !literal; }
  s_piece_bytes[threadIdx.x] =
    decode_fsst_piece(payload, begin, end, literal, symbol_bytes, symbol_lengths, nullptr);
  __syncthreads();
  std::uint32_t before = 0;
  for (unsigned k = 0; k < threadIdx.x; ++k) { before += s_piece_bytes[k]; }
  std::uint32_t const after = before + s_piece_bytes[threadIdx.x];
  if (threadIdx.x == TILE_THREADS - 1 && after != decoded_bytes) { atomicCAS(error, 0u, ERROR_STRING_BYTES); }
  // A payload that decodes to more bytes than the lengths say must not write past the tile's bytes.
  if (after <= decoded_bytes) {
    decode_fsst_piece(payload, begin, end, literal, symbol_bytes, symbol_lengths, chars + before);
  }
}

void check_launch(char const* kernel)
{
  auto const status = cudaGetLastError();
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string("[csd_fpga] ") + kernel + " launch: " + cudaGetErrorString(status));
  }
}

void check_cuda_call(cudaError_t status, char const* what)
{
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string("[csd_fpga] ") + what + ": " + cudaGetErrorString(status));
  }
}

// The static FSST table on the device (process lifetime): symbol bytes and lengths by code (v3/v4 and v5 ROM-FSST).
std::uint64_t* g_symbol_bytes     = nullptr;
std::uint8_t* g_symbol_lengths    = nullptr;
std::uint64_t* g_v5_symbol_bytes  = nullptr;
std::uint8_t* g_v5_symbol_lengths = nullptr;

// ── Key Idea 2 v5 (`0xC7` 32-lane warp tiles) ───────────────────────────────────────────────────────
constexpr std::uint32_t TILE_V5_MAGIC      = 0xC7;
constexpr std::uint32_t BEAT_BYTES_V5      = 64;
constexpr std::uint32_t MODE_V5_VALUE_FOR  = 0, MODE_V5_DELTA_FOR = 1, MODE_V5_DICT_BP = 2, MODE_V5_ROM_FSST = 3;

struct tile_v5_header {
  std::uint32_t magic;
  std::uint32_t mode;
  std::uint32_t width_b;
  std::uint32_t width_clen;
  std::uint32_t rows;
  std::uint32_t code_beats;
  std::uint64_t base_b;
  std::uint64_t second_word;
};

__device__ tile_v5_header read_v5_header(std::uint32_t const* w)
{
  std::uint32_t const w0 = w[0], w1 = w[1];
  tile_v5_header h;
  h.magic       = w0 & 0xFFu;
  h.mode        = (w0 >> 8) & 0x3u;
  h.width_b     = (w0 >> 16) & 0x7Fu;
  h.width_clen  = (w0 >> 24) & 0x7Fu;
  h.rows        = w1 & 0xFFFFu;
  h.code_beats  = w1 >> 16;
  h.base_b      = std::uint64_t(w[2]) | (std::uint64_t(w[3]) << 32);
  h.second_word = std::uint64_t(w[4]) | (std::uint64_t(w[5]) << 32);
  return h;
}

/// Unpack row `row` (`0..1023`) from a 32-lane v5 half-warp pass starting at `pass` (`2 * width` 64-byte beats).
__device__ std::uint64_t unpack_v5_lane(std::uint32_t const* pass, std::uint32_t row, std::uint32_t width)
{
  if (width == 0) { return 0; }
  std::uint32_t const lane     = row & 31u;
  std::uint32_t const group    = row >> 5;
  std::uint32_t const bit_pos  = group * width;
  std::uint32_t const word_idx = bit_pos >> 5;
  std::uint32_t const bit_off  = bit_pos & 31u;
  // Lane `0..15` resides in beat `2*w` (`+32*w + lane`), lane `16..31` in beat `2*w+1` (`+32*w + lane`).
  std::uint64_t val            = std::uint64_t(pass[32u * word_idx + lane]) >> bit_off;
  std::uint32_t have           = 32u - bit_off;
  if (have < width && word_idx + 1u < width) {
    val |= std::uint64_t(pass[32u * (word_idx + 1u) + lane]) << have;
    have += 32u;
  }
  if (have < width && word_idx + 2u < width) {
    val |= std::uint64_t(pass[32u * (word_idx + 2u) + lane]) << have;
  }
  return width >= 64u ? val : (val & ((std::uint64_t(1) << width) - 1u));
}

__global__ void locate_tiles_v5_kernel(csd_tile_region const* regions,
                                       std::size_t region_count,
                                       csd_tile_ref* tiles,
                                       std::uint32_t* error)
{
  std::size_t const index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= region_count) { return; }
  csd_tile_region const region   = regions[index];
  std::uint64_t const tile_count = (region.elements + CSD_TILE_ROWS - 1) / CSD_TILE_ROWS;
  std::uint64_t at               = 0;
  bool ok                        = true;
  for (std::uint64_t t = 0; t < tile_count; ++t) {
    csd_tile_ref ref{nullptr, std::uint32_t(index), std::uint32_t(t)};
    if (ok && at + BEAT_BYTES_V5 > region.tile_bytes) { ok = false; }
    if (ok) {
      auto const* words        = reinterpret_cast<std::uint32_t const*>(region.tiles + at);
      tile_v5_header const h   = read_v5_header(words);
      std::uint64_t const rows = t + 1 < tile_count ? CSD_TILE_ROWS : region.elements - t * CSD_TILE_ROWS;
      bool const is_text_dict  = (region.kind == KIND_DICT && region.chars_dict != nullptr);
      bool const mode_fits =
        (region.kind == KIND_DICT)
          ? (h.mode == MODE_V5_DICT_BP)
          : (region.kind == KIND_STRING
               ? (h.mode == MODE_V5_ROM_FSST)
               : (h.mode == MODE_V5_VALUE_FOR || h.mode == MODE_V5_DELTA_FOR));
      bool const is_str_tile   = (h.mode == MODE_V5_ROM_FSST);
      std::uint64_t const beats = 1ULL + 2ULL * h.width_b + (is_str_tile ? (2ULL * h.width_clen + h.code_beats) : 0ULL);
      std::uint64_t const size  = beats * BEAT_BYTES_V5;
      ok = (h.magic == TILE_V5_MAGIC) && mode_fits && (h.rows == rows) && (h.width_b <= 64u) &&
           (h.width_clen <= 64u) && (at + size <= region.tile_bytes) && (!is_text_dict || h.width_b <= 16u);
      if (ok) {
        ref.src = region.tiles + at;
        at += size;
      }
    }
    tiles[region.first_tile + t] = ref;
  }
  if (!ok) {
    atomicCAS(error, 0u, ERROR_TILE_HEADER);
  } else if (at != region.tile_bytes) {
    atomicCAS(error, 0u, ERROR_REGION_BYTES);
  }
}

__global__ void decode_value_tiles_v5_kernel(csd_tile_ref const* tiles,
                                              csd_tile_region const* regions,
                                              std::uint32_t* error)
{
  __shared__ std::uint64_t s_sum[CSD_TILE_ROWS];
  csd_tile_ref const ref = tiles[blockIdx.x];
  if (ref.src == nullptr) { return; }
  csd_tile_region const region = regions[ref.region];
  auto const* words            = reinterpret_cast<std::uint32_t const*>(ref.src);
  tile_v5_header const h       = read_v5_header(words);
  std::uint32_t const* pass    = words + 16;
  std::uint64_t const row0     = region.dst_row + std::uint64_t(ref.tile_in_region) * CSD_TILE_ROWS;

  if (h.mode == MODE_V5_DICT_BP) {
    for (std::uint32_t i = threadIdx.x; i < h.rows; i += TILE_THREADS) {
      std::uint64_t const code = unpack_v5_lane(pass, i, h.width_b);
      if (code >= region.dict_entries) {
        atomicCAS(error, 0u, ERROR_DICT_CODE);
        continue;
      }
      std::uint64_t const value = region.width == 8
                                    ? reinterpret_cast<std::uint64_t const*>(region.dict)[code]
                                    : reinterpret_cast<std::uint32_t const*>(region.dict)[code];
      store_value(region, row0 + i, value);
    }
  } else if (h.mode == MODE_V5_VALUE_FOR) {
    for (std::uint32_t i = threadIdx.x; i < h.rows; i += TILE_THREADS) {
      store_value(region, row0 + i, h.base_b + unpack_v5_lane(pass, i, h.width_b));
    }
  } else {
    // Delta-FOR: `value[i] = first_val + i * min_delta + sum_{k=1..i} residual[k]` (`residual[0] == 0`).
    for (std::uint32_t i = threadIdx.x; i < CSD_TILE_ROWS; i += TILE_THREADS) {
      s_sum[i] = (i > 0 && i < h.rows) ? unpack_v5_lane(pass, i, h.width_b) : 0;
    }
    __syncthreads();
    tile_prefix_sum(s_sum);
    for (std::uint32_t i = threadIdx.x; i < h.rows; i += TILE_THREADS) {
      store_value(region, row0 + i, h.second_word + std::uint64_t(i) * h.base_b + s_sum[i]);
    }
  }
}

__global__ void string_tile_bytes_v5_kernel(csd_tile_ref const* tiles,
                                            csd_tile_region const* regions,
                                            std::uint64_t* tile_bytes)
{
  __shared__ std::uint64_t s_part[TILE_THREADS];
  csd_tile_ref const ref = tiles[blockIdx.x];
  std::uint64_t part     = 0;
  if (ref.src != nullptr) {
    csd_tile_region const region = regions[ref.region];
    auto const* words            = reinterpret_cast<std::uint32_t const*>(ref.src);
    tile_v5_header const h       = read_v5_header(words);
    std::uint32_t const* pass    = words + 16;
    if (h.mode == MODE_V5_DICT_BP) {
      auto const* ends = reinterpret_cast<std::uint32_t const*>(region.dict);
      for (std::uint32_t i = threadIdx.x; i < h.rows; i += TILE_THREADS) {
        std::uint64_t const code = unpack_v5_lane(pass, i, h.width_b);
        if (code < region.dict_entries) {
          std::uint32_t const begin = code ? ends[code - 1] : 0;
          part += ends[code] - begin;
        }
      }
    } else {
      for (std::uint32_t i = threadIdx.x; i < h.rows; i += TILE_THREADS) {
        part += h.base_b + unpack_v5_lane(pass, i, h.width_b);
      }
    }
  }
  s_part[threadIdx.x] = part;
  __syncthreads();
  for (unsigned half = TILE_THREADS / 2; half > 0; half >>= 1) {
    if (threadIdx.x < half) { s_part[threadIdx.x] += s_part[threadIdx.x + half]; }
    __syncthreads();
  }
  if (threadIdx.x == 0) { tile_bytes[blockIdx.x] = s_part[0]; }
}

__global__ void decode_string_tiles_v5_kernel(csd_tile_ref const* tiles,
                                              csd_tile_region const* regions,
                                              std::uint64_t const* tile_starts,
                                              csd_string_column const* columns,
                                              std::uint64_t const* symbol_bytes,
                                              std::uint8_t const* symbol_lengths,
                                              std::uint32_t* error)
{
  __shared__ std::uint32_t s_end[CSD_TILE_ROWS];
  __shared__ std::uint32_t s_clen[CSD_TILE_ROWS];
  __shared__ std::uint32_t s_row_cstart[CSD_TILE_ROWS];
  __shared__ std::uint32_t s_lane_words[32];
  __shared__ std::uint32_t s_quad_beat[4];

  csd_tile_ref const ref = tiles[blockIdx.x];
  if (ref.src == nullptr) { return; }
  csd_tile_region const region   = regions[ref.region];
  csd_string_column const column = columns[region.string_column];
  auto const* words              = reinterpret_cast<std::uint32_t const*>(ref.src);
  tile_v5_header const h         = read_v5_header(words);
  std::uint32_t const* orig_pass = words + 16;
  std::uint64_t const tile_start = tile_starts[blockIdx.x] - column.first_tile_start;
  auto* offsets = static_cast<std::int32_t*>(region.dst) + region.dst_row +
                  std::uint64_t(ref.tile_in_region) * CSD_TILE_ROWS + 1;
  std::uint8_t* chars = column.chars + tile_start;

  if (h.mode == MODE_V5_DICT_BP) {
    auto const* ends = reinterpret_cast<std::uint32_t const*>(region.dict);
    for (std::uint32_t i = threadIdx.x; i < CSD_TILE_ROWS; i += TILE_THREADS) {
      std::uint32_t begin = 0, len = 0;
      if (i < h.rows) {
        std::uint64_t const code = unpack_v5_lane(orig_pass, i, h.width_b);
        if (code >= region.dict_entries) {
          atomicCAS(error, 0u, ERROR_DICT_CODE);
        } else {
          begin = code ? ends[code - 1] : 0;
          len   = ends[code] - begin;
        }
      }
      s_end[i]  = len;
      s_clen[i] = begin;
    }
    __syncthreads();
    tile_prefix_sum(s_end);
    for (std::uint32_t i = threadIdx.x; i < h.rows; i += TILE_THREADS) {
      std::uint32_t const start_off = i == 0 ? 0u : s_end[i - 1];
      std::uint32_t const len       = s_end[i] - start_off;
      offsets[i]                    = std::int32_t(tile_start + s_end[i]);
      if (region.chars_dict != nullptr) {
        std::uint8_t const* src = region.chars_dict + s_clen[i];
        std::uint8_t* dst       = chars + start_off;
        for (std::uint32_t b = 0; b < len; ++b) { dst[b] = src[b]; }
      }
    }
    return;
  }

  std::uint32_t const* clen_pass = orig_pass + 32u * h.width_b;
  std::uint8_t const* codes      = reinterpret_cast<std::uint8_t const*>(clen_pass + 32u * h.width_clen);
  for (std::uint32_t i = threadIdx.x; i < CSD_TILE_ROWS; i += TILE_THREADS) {
    s_end[i]  = i < h.rows ? std::uint32_t(h.base_b + unpack_v5_lane(orig_pass, i, h.width_b)) : 0u;
    s_clen[i] = i < h.rows ? std::uint32_t(h.second_word + unpack_v5_lane(clen_pass, i, h.width_clen)) : 0u;
  }
  __syncthreads();
  tile_prefix_sum(s_end);
  for (std::uint32_t i = threadIdx.x; i < h.rows; i += TILE_THREADS) {
    offsets[i] = std::int32_t(tile_start + s_end[i]);
  }
  // Compute each row's byte offset inside its lane (`row % 32`) using 32 lane threads, then quadrant beat bases.
  if (threadIdx.x < 32u) {
    std::uint32_t acc = 0;
    for (std::uint32_t r = threadIdx.x; r < h.rows; r += 32u) {
      s_row_cstart[r] = acc;
      acc += s_clen[r];
    }
    s_lane_words[threadIdx.x] = (acc + 7u) >> 3;
  }
  __syncthreads();
  if (threadIdx.x == 0u) {
    std::uint32_t cursor = 0;
    for (unsigned q = 0; q < 4u; ++q) {
      s_quad_beat[q]   = cursor;
      std::uint32_t mx = 0;
      for (unsigned s = 0; s < 8u; ++s) { mx = max(mx, s_lane_words[8u * q + s]); }
      cursor += mx;
    }
    if (cursor != h.code_beats) { atomicCAS(error, 0u, ERROR_STRING_BYTES); }
  }
  __syncthreads();

  for (std::uint32_t r = threadIdx.x; r < h.rows; r += TILE_THREADS) {
    std::uint32_t const start_off = r == 0 ? 0u : s_end[r - 1];
    std::uint32_t const orig_len  = s_end[r] - start_off;
    std::uint32_t const clen      = s_clen[r];
    std::uint32_t const cstart    = s_row_cstart[r];
    std::uint32_t const quad      = (r & 31u) >> 3;
    std::uint32_t const sub       = r & 7u;
    std::uint32_t const qbeat     = s_quad_beat[quad];
    std::uint8_t* dst             = chars + start_off;
    std::uint32_t pos             = 0;
    bool literal                  = false;
    for (std::uint32_t k = 0; k < clen; ++k) {
      std::uint32_t const lb   = cstart + k;
      std::uint32_t const code = codes[(std::size_t(qbeat + (lb >> 3)) * 64u) + sub * 8u + (lb & 7u)];
      if (literal) {
        if (pos < orig_len) { dst[pos] = std::uint8_t(code); }
        ++pos;
        literal = false;
      } else if (code == flowcsd::csd::ROM_FSST_V5_ESCAPE_CODE) {
        literal = true;
      } else {
        std::uint32_t const symlen = symbol_lengths[code];
        std::uint64_t const sym    = symbol_bytes[code];
        for (std::uint32_t b = 0; b < symlen; ++b) {
          if (pos + b < orig_len) { dst[pos + b] = std::uint8_t(sym >> (8u * b)); }
        }
        pos += symlen;
      }
    }
    if (literal || pos != orig_len) { atomicCAS(error, 0u, ERROR_STRING_BYTES); }
  }
}

}  // namespace

void launch_csd_region_copies(csd_region_copy const* regions, std::size_t count, cudaStream_t stream)
{
  for (std::size_t done = 0; done < count; done += MAX_REGIONS_PER_LAUNCH) {
    auto const batch = std::min(count - done, MAX_REGIONS_PER_LAUNCH);
    dim3 const grid(BLOCKS_PER_REGION, static_cast<unsigned>(batch));
    region_copy_kernel<<<grid, THREADS_PER_BLOCK, 0, stream>>>(regions + done);
    auto const status = cudaGetLastError();
    if (status != cudaSuccess) {
      throw std::runtime_error(std::string("[csd_fpga] region copy kernel launch: ") + cudaGetErrorString(status));
    }
  }
}

rmm::device_buffer unpack_csd_raw_string_column(csd_raw_string_region const* d_regions,
                                                std::size_t region_count,
                                                std::uint64_t total_rows,
                                                std::int32_t* d_offsets,
                                                ::cuda::stream_ref stream,
                                                rmm::device_async_resource_ref mr,
                                                rmm::device_async_resource_ref scratch_mr)
{
  check_cuda_call(cudaMemsetAsync(d_offsets, 0, sizeof(std::int32_t), stream.get()), "raw string offsets[0]");
  if (total_rows == 0 || region_count == 0) { return rmm::device_buffer(0, stream, mr); }

  rmm::device_uvector<std::uint64_t> d_off64(total_rows + 1ULL, stream, scratch_mr);
  rmm::device_uvector<std::uint32_t> d_err(1, stream, scratch_mr);
  check_cuda_call(cudaMemsetAsync(d_off64.data(), 0, sizeof(std::uint64_t), stream.get()), "raw string off64[0]");
  check_cuda_call(cudaMemsetAsync(d_err.data(), 0, sizeof(std::uint32_t), stream.get()), "raw string err");

  for (std::size_t done = 0; done < region_count; done += MAX_REGIONS_PER_LAUNCH) {
    auto const batch = std::min(region_count - done, MAX_REGIONS_PER_LAUNCH);
    dim3 const grid(BLOCKS_PER_REGION, static_cast<unsigned>(batch));
    raw_string_lengths_kernel<<<grid, THREADS_PER_BLOCK, 0, stream.get()>>>(
      d_regions + done, d_off64.data(), d_err.data());
    check_launch("raw_string_lengths_kernel");
  }

  thrust::inclusive_scan(rmm::exec_policy_nosync(stream, scratch_mr), d_off64.begin(), d_off64.end(), d_off64.begin());

  std::uint64_t total_chars = 0;
  std::uint32_t err         = 0;
  check_cuda_call(cudaMemcpyAsync(&total_chars, d_off64.data() + total_rows, sizeof(total_chars),
                                  cudaMemcpyDeviceToHost, stream.get()),
                  "raw string total_chars copy");
  check_cuda_call(cudaMemcpyAsync(&err, d_err.data(), sizeof(err), cudaMemcpyDeviceToHost, stream.get()),
                  "raw string error copy");
  stream.sync();
  if (err != 0) {
    throw std::runtime_error("[csd_fpga] dictionary code out of range in raw string region");
  }
  if (total_chars >= static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
    throw std::runtime_error("[csd_fpga] raw string column exceeds 32-bit cuDF string offsets (" +
                             std::to_string(total_chars) + " B)");
  }

  std::uint64_t const off_count = total_rows + 1ULL;
  unsigned const narrow_blocks  = static_cast<unsigned>((off_count + THREADS_PER_BLOCK - 1ULL) / THREADS_PER_BLOCK);
  narrow_offsets_u64_to_i32_kernel<<<narrow_blocks, THREADS_PER_BLOCK, 0, stream.get()>>>(
    d_off64.data(), d_offsets, off_count);
  check_launch("narrow_offsets_u64_to_i32_kernel");

  rmm::device_buffer chars_buf(total_chars, stream, mr);
  if (total_chars > 0ULL) {
    auto* dst_chars = static_cast<std::uint8_t*>(chars_buf.data());
    for (std::size_t done = 0; done < region_count; done += MAX_REGIONS_PER_LAUNCH) {
      auto const batch = std::min(region_count - done, MAX_REGIONS_PER_LAUNCH);
      dim3 const grid(BLOCKS_PER_REGION, static_cast<unsigned>(batch));
      raw_string_gather_chars_kernel<<<grid, THREADS_PER_BLOCK, 0, stream.get()>>>(
        d_regions + done, d_offsets, dst_chars);
      check_launch("raw_string_gather_chars_kernel");
    }
  }
  stream.sync();
  return chars_buf;
}

void csd_tile_decoder::initialize()
{
  if (g_symbol_bytes == nullptr) {
    std::array<std::uint64_t, FSST_SYMBOL_CODES> bytes{};
    std::array<std::uint8_t, FSST_SYMBOL_CODES> lengths{};  // length 0: no such code
    for (std::size_t code = 0; code < flowcsd::csd::kFsstStaticSymbols.size(); ++code) {
      bytes[code]   = flowcsd::csd::kFsstStaticSymbols[code].bytes;
      lengths[code] = flowcsd::csd::kFsstStaticSymbols[code].length;
    }
    check_cuda_call(cudaMalloc(&g_symbol_bytes, sizeof(bytes)), "cudaMalloc of the FSST symbols");
    check_cuda_call(cudaMalloc(&g_symbol_lengths, sizeof(lengths)), "cudaMalloc of the FSST symbol lengths");
    check_cuda_call(cudaMemcpy(g_symbol_bytes, bytes.data(), sizeof(bytes), cudaMemcpyHostToDevice), "FSST symbols copy");
    check_cuda_call(cudaMemcpy(g_symbol_lengths, lengths.data(), sizeof(lengths), cudaMemcpyHostToDevice),
                    "FSST symbol lengths copy");
  }
  if (g_v5_symbol_bytes == nullptr) {
    std::array<std::uint64_t, FSST_SYMBOL_CODES> bytes{};
    std::array<std::uint8_t, FSST_SYMBOL_CODES> lengths{};
    for (std::size_t code = 0; code < flowcsd::csd::kRomFsstV5Symbols.size(); ++code) {
      bytes[code]   = flowcsd::csd::kRomFsstV5Symbols[code].bytes;
      lengths[code] = flowcsd::csd::kRomFsstV5Symbols[code].length;
    }
    check_cuda_call(cudaMalloc(&g_v5_symbol_bytes, sizeof(bytes)), "cudaMalloc of the v5 ROM-FSST symbols");
    check_cuda_call(cudaMalloc(&g_v5_symbol_lengths, sizeof(lengths)), "cudaMalloc of the v5 ROM-FSST symbol lengths");
    check_cuda_call(cudaMemcpy(g_v5_symbol_bytes, bytes.data(), sizeof(bytes), cudaMemcpyHostToDevice),
                    "v5 ROM-FSST symbols copy");
    check_cuda_call(cudaMemcpy(g_v5_symbol_lengths, lengths.data(), sizeof(lengths), cudaMemcpyHostToDevice),
                    "v5 ROM-FSST symbol lengths copy");
  }
}

csd_tile_decoder::csd_tile_decoder(csd_tile_region const* regions,
                                   std::size_t region_count,
                                   std::size_t value_tiles,
                                   std::size_t string_tiles,
                                   ::cuda::stream_ref stream,
                                   rmm::device_async_resource_ref mr,
                                   bool v5_tiles)
  : stream_(stream),
    mr_(mr),
    region_count_(region_count),
    value_tiles_(value_tiles),
    string_tiles_(string_tiles),
    v5_tiles_(v5_tiles),
    regions_(region_count, stream, mr),
    tiles_(value_tiles + string_tiles, stream, mr),
    string_tile_starts_(string_tiles + 1, stream, mr),
    string_columns_(0, stream, mr),
    error_(1, stream, mr)
{
  check_cuda_call(cudaMemcpyAsync(regions_.data(), regions, region_count * sizeof(csd_tile_region),
                                  cudaMemcpyHostToDevice, stream_.get()),
                  "tile region descriptors copy");
  check_cuda_call(cudaMemsetAsync(error_.data(), 0, sizeof(std::uint32_t), stream_.get()), "tile error word");
}

csd_tile_decoder::csd_tile_decoder(rmm::device_uvector<csd_tile_region>&& device_regions,
                                   std::size_t region_count,
                                   std::size_t value_tiles,
                                   std::size_t string_tiles,
                                   ::cuda::stream_ref stream,
                                   rmm::device_async_resource_ref mr,
                                   bool v5_tiles)
  : stream_(stream),
    mr_(mr),
    region_count_(region_count),
    value_tiles_(value_tiles),
    string_tiles_(string_tiles),
    v5_tiles_(v5_tiles),
    regions_(std::move(device_regions)),
    tiles_(value_tiles + string_tiles, stream, mr),
    string_tile_starts_(string_tiles + 1, stream, mr),
    string_columns_(0, stream, mr),
    error_(1, stream, mr)
{
  check_cuda_call(cudaMemsetAsync(error_.data(), 0, sizeof(std::uint32_t), stream_.get()), "tile error word");
}

void csd_tile_decoder::locate_tiles()
{
  if (region_count_ == 0) { return; }
  auto const blocks = static_cast<unsigned>((region_count_ + TILE_THREADS - 1) / TILE_THREADS);
  if (v5_tiles_) {
    locate_tiles_v5_kernel<<<blocks, TILE_THREADS, 0, stream_.get()>>>(regions_.data(), region_count_, tiles_.data(),
                                                                       error_.data());
    check_launch("locate_tiles_v5_kernel");
    return;
  }
  locate_tiles_kernel<<<blocks, TILE_THREADS, 0, stream_.get()>>>(regions_.data(), region_count_, tiles_.data(),
                                                                  error_.data());
  check_launch("locate_tiles_kernel");
}

void csd_tile_decoder::decode_value_tiles()
{
  if (value_tiles_ == 0) { return; }
  if (v5_tiles_) {
    decode_value_tiles_v5_kernel<<<static_cast<unsigned>(value_tiles_), TILE_THREADS, 0, stream_.get()>>>(
      tiles_.data(), regions_.data(), error_.data());
    check_launch("decode_value_tiles_v5_kernel");
    return;
  }
  decode_value_tiles_kernel<<<static_cast<unsigned>(value_tiles_), TILE_THREADS, 0, stream_.get()>>>(
    tiles_.data(), regions_.data(), error_.data());
  check_launch("decode_value_tiles_kernel");
}

std::vector<std::uint64_t> csd_tile_decoder::string_bytes_before(std::vector<std::size_t> const& boundaries)
{
  // Decoded bytes of each string tile, a 0 after the last one, then running sums in place: element i becomes the
  // bytes before tile i and the last element the total.
  check_cuda_call(cudaMemsetAsync(string_tile_starts_.data() + string_tiles_, 0, sizeof(std::uint64_t), stream_.get()),
                  "string tile sizes");
  if (string_tiles_ > 0) {
    if (v5_tiles_) {
      string_tile_bytes_v5_kernel<<<static_cast<unsigned>(string_tiles_), TILE_THREADS, 0, stream_.get()>>>(
        tiles_.data() + value_tiles_, regions_.data(), string_tile_starts_.data());
      check_launch("string_tile_bytes_v5_kernel");
    } else {
      string_tile_bytes_kernel<<<static_cast<unsigned>(string_tiles_), TILE_THREADS, 0, stream_.get()>>>(
        tiles_.data() + value_tiles_, string_tile_starts_.data());
      check_launch("string_tile_bytes_kernel");
    }
  }
  thrust::exclusive_scan(rmm::exec_policy_nosync(stream_, mr_), string_tile_starts_.begin(), string_tile_starts_.end(),
                         string_tile_starts_.begin());
  std::vector<std::uint64_t> before(boundaries.size());
  for (std::size_t k = 0; k < boundaries.size(); ++k) {
    if (boundaries[k] > string_tiles_) { throw std::runtime_error("[csd_fpga] string tile boundary out of range"); }
    check_cuda_call(cudaMemcpyAsync(&before[k], string_tile_starts_.data() + boundaries[k], sizeof(std::uint64_t),
                                    cudaMemcpyDeviceToHost, stream_.get()),
                    "string tile boundary copy");
  }
  stream_.sync();
  return before;
}

void csd_tile_decoder::decode_string_tiles(csd_string_column const* columns, std::size_t column_count)
{
  if (string_tiles_ == 0) { return; }
  if (g_symbol_bytes == nullptr || g_v5_symbol_bytes == nullptr) {
    throw std::runtime_error("[csd_fpga] csd_tile_decoder::initialize has not run");
  }
  // Keep `string_columns_` owned by the decoder so `finish()` performs the single final stream sync.
  string_columns_.resize(column_count, stream_);
  check_cuda_call(cudaMemcpyAsync(string_columns_.data(), columns, column_count * sizeof(csd_string_column),
                                  cudaMemcpyHostToDevice, stream_.get()),
                  "string column descriptors copy");
  if (v5_tiles_) {
    decode_string_tiles_v5_kernel<<<static_cast<unsigned>(string_tiles_), TILE_THREADS, 0, stream_.get()>>>(
      tiles_.data() + value_tiles_, regions_.data(), string_tile_starts_.data(), string_columns_.data(),
      g_v5_symbol_bytes, g_v5_symbol_lengths, error_.data());
    check_launch("decode_string_tiles_v5_kernel");
    return;
  }
  decode_string_tiles_kernel<<<static_cast<unsigned>(string_tiles_), TILE_THREADS, 0, stream_.get()>>>(
    tiles_.data() + value_tiles_, regions_.data(), string_tile_starts_.data(), string_columns_.data(), g_symbol_bytes,
    g_symbol_lengths, error_.data());
  check_launch("decode_string_tiles_kernel");
}

void csd_tile_decoder::finish()
{
  std::uint32_t error = 0;
  check_cuda_call(cudaMemcpyAsync(&error, error_.data(), sizeof(error), cudaMemcpyDeviceToHost, stream_.get()),
                  "tile error word copy");
  stream_.sync();
  if (error != 0) {
    throw std::runtime_error("[csd_fpga] malformed compact tile (error " + std::to_string(error) +
                             ": 1 tile header, 2 region size, 3 dictionary code, 4 string bytes)");
  }
}

}  // namespace sirius::op::scan
