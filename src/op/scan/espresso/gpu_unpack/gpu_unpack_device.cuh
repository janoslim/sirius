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

#pragma once

// Device building blocks of the GPU unpacker (gpu_unpack.cu): the workspace records the kernels share, error
// reporting, byte and bit loads, block scans, the FPGA lane layout, Snappy, the Parquet RLE/bit-packed hybrid and
// DELTA_BINARY_PACKED cursors and the string length groups.
//
// Every decoder restates a host decoder of cpu-smartssd-olap (named at each function) with the same accept/reject
// rules, so a chunk the CPU unpacker rejects is rejected here too and every byte the GPU writes equals the CPU's.
// Every read is bounds-checked against the buffer it belongs to; nothing reads past a slot or section on bad input.

#include "op/scan/espresso/gpu_unpack/gpu_unpack.hpp"

#include <slice_contract.hpp>

#include <cuda_runtime.h>

#include <cstdint>

namespace sirius::op::scan::espresso_scan::gpu_unpack::detail {

using verilator_slice::ChunkFooter;
using verilator_slice::PageDirectoryEntry;

// ── Constants ───────────────────────────────────────────────────────────────────────────────────────────────────

/// Threads per block of every page and segment kernel (8 warps); the tile loops step this many rows.
inline constexpr uint32_t k_block_threads = 256u;
inline constexpr uint32_t k_warps_per_block = k_block_threads / 32u;
inline constexpr unsigned k_full_warp = 0xFFFFFFFFu;

/// Parquet codes (Parquet format `Encoding` and `CompressionCodec`, as `slice_host_runtime.hpp` defines them).
inline constexpr int32_t k_encoding_plain = 0;
inline constexpr int32_t k_encoding_plain_dictionary = 2;
inline constexpr int32_t k_encoding_rle = 3;
inline constexpr int32_t k_encoding_delta_binary_packed = 5;
inline constexpr int32_t k_encoding_delta_length_byte_array = 6;
inline constexpr int32_t k_encoding_rle_dictionary = 8;
inline constexpr int32_t k_codec_snappy = 1;

/// `HwPhysicalType` values.
inline constexpr uint8_t k_type_int32 = 0u;
inline constexpr uint8_t k_type_int64 = 1u;
inline constexpr uint8_t k_type_byte_array = 2u;
inline constexpr uint8_t k_type_boolean = 3u;

/// Most rows of one raw-bypass page (the shared-memory validity bitmap holds this many bits).
inline constexpr uint32_t k_max_raw_page_rows = 65536u;
/// Entries of the run / miniblock table of one tile: a tile asks for at most k_block_threads values, each entry holds
/// at least one value, and one entry may reach back before the tile.
inline constexpr uint32_t k_table_capacity = k_block_threads + 8u;
/// Most string length groups (256 lengths each) of one page.
inline constexpr uint32_t k_max_length_groups = 256u;
/// `slice_rebuild::LENGTH_GROUP_VALUES` and `LENGTH_GROUP_HEADER_WORDS`.
inline constexpr uint32_t k_length_group_values = 256u;
inline constexpr uint32_t k_length_group_header_words = 4u;

/// Bytes of the Snappy decompression bound of `compressed` input bytes: a valid stream expands at most 64 bytes per
/// 3-byte copy tag, so it never declares more than this (used to size dictionary scratch on the host).
__host__ __device__ inline uint64_t snappy_output_bound(uint64_t compressed)
{
  return (compressed * 64u + 2u) / 3u + 64u;
}

// ── Workspace records ───────────────────────────────────────────────────────────────────────────────────────────

/// One directory segment and what the host derived for it.
struct device_segment {
  directory::GpuChunkSegment desc;
  uint32_t column;               // index of the column the segment belongs to
  uint32_t first_page;           // global page index of the segment's page 0
  uint64_t dict_scratch_offset;  // workspace offset of the segment's dictionary scratch (0 bytes: none)
  uint64_t dict_scratch_bytes;   // three regions of dict_scratch_bytes / 3: body, entry starts, entry lengths
};

/// One projected column, its output and its page range.
struct device_column {
  column_output out;
  uint64_t expected_rows;  // the row group's surviving rows
  uint32_t first_segment;
  uint32_t segment_count;
  uint32_t first_page;
  uint32_t page_count;
  uint8_t hw_type;
  uint8_t is_string;
  uint8_t reserved[6];
};

/// How a parsed chunk dictionary is stored.
enum dictionary_kind : uint8_t {
  dictionary_none           = 0,
  dictionary_fixed          = 1,  // little-endian values of the column width
  dictionary_string_offsets = 2,  // hardware layout: entries + 1 offsets into the string bytes
  dictionary_string_table   = 3,  // bypassed PLAIN page: entry start and length tables in the scratch
};

/// What the segment kernels found in one chunk (written by plan and dictionary kernels, read by the page kernels).
struct segment_state {
  uint32_t page_count;
  uint32_t total_rows;          // footer total_rows (page row bounds)
  uint32_t dict_bytes;          // footer dict_bytes
  uint32_t vec_section_bytes;   // footer
  uint32_t aux_section_bytes;   // footer
  uint16_t chunk_flags;         // footer
  uint8_t valid;                // plan and dictionary passed
  uint8_t dict_kind;            // dictionary_kind
  uint32_t rows;                // surviving rows of all pages
  uint32_t dict_entries;
  uint64_t row_base;            // first row of the segment within the row group (finalize kernel)
  uint64_t dict_value_bytes;    // fixed dictionary bytes
  uint8_t const* dict_data;     // fixed values or string bytes
  uint8_t const* dict_offsets;  // string offsets (hardware layout, little-endian u32)
  uint32_t const* dict_starts;  // string table
  uint32_t const* dict_lengths;
};

/// Per-column state of the finalize and string kernels.
struct column_state {
  uint32_t valid;
  uint32_t reserved;
  uint64_t char_base;  // characters before this row group (offsets[row_base])
};

/// One global page: its first row within its segment and its segment.
struct page_entry {
  uint32_t row_start;
  uint32_t segment;
};

/// How a raw-bypass string page was cached in `workspace` between `raw_pages_kernel(1)` and `raw_pages_kernel(2)`.
enum raw_cache_mode : uint32_t {
  raw_cache_none              = 0u,
  raw_cache_compacted_chars   = 1u,  // raw_cache[offset .. offset + size) holds the page's surviving characters
  raw_cache_decompressed_body = 2u,  // raw_cache[offset .. offset + size) holds the Snappy-decompressed page body
};

/// Per-page cache descriptor bridging pass 1 (lengths) and pass 2 (characters) of `raw_pages_kernel`.
struct raw_page_cache {
  uint64_t offset;
  uint32_t size;
  uint32_t mode;
};

/// The result block's header in device memory (the host parses it, `unpacker::parse_results`).
struct results_header {
  int32_t code;
  uint32_t column;
  uint32_t segment;
  uint32_t page;
  unsigned long long detail;
  unsigned long long reserved;
};

/// Per-column results in device memory; the same layout as `column_result`.
struct device_column_result {
  unsigned long long null_count;
  unsigned long long char_end;
};

static_assert(sizeof(results_header) == 32u);
static_assert(sizeof(device_column_result) == sizeof(column_result));

/// Device pointers into the workspace and the counts, passed to every kernel by value.
struct kernel_context {
  results_header* results;
  device_column_result* column_results;
  device_segment const* segments;
  device_column const* columns;
  segment_state* segment_states;
  column_state* column_states;
  page_entry* pages;
  unsigned long long* page_chars;       // pass A: characters of each string page
  unsigned long long* page_char_bases;  // characters before each string page in its column (absolute)
  raw_page_cache* raw_caches;           // pass 1 -> pass 2 cache descriptors for raw-bypass string pages
  unsigned long long* raw_cache_used;   // bump allocator cursor inside `raw_cache`
  uint8_t* raw_cache;                   // bounded device cache for raw-bypass string pages
  uint64_t raw_cache_capacity;          // bytes available in `raw_cache`
  uint8_t* workspace;
  uint32_t segment_count;
  uint32_t column_count;
  uint32_t page_count;
  uint32_t staging_bytes;  // raw-page shared-memory staging
};

// ── Error reporting ─────────────────────────────────────────────────────────────────────────────────────────────

/// Record the first error of the launch sequence; later ones are dropped (the caller only needs one to fail).
__device__ inline void report_error(
  kernel_context const& ctx, error_code code, uint32_t column, uint32_t segment, uint32_t page, uint64_t detail)
{
  if (atomicCAS(&ctx.results->code, 0, static_cast<int32_t>(code)) == 0) {
    ctx.results->column  = column;
    ctx.results->segment = segment;
    ctx.results->page    = page;
    ctx.results->detail  = detail;
  }
}

/// Whether an earlier kernel (or block) already failed the row group; later work is skipped then.
__device__ inline bool already_failed(kernel_context const& ctx)
{
  return *reinterpret_cast<int32_t const volatile*>(&ctx.results->code) != 0;
}

// ── Loads and bits ──────────────────────────────────────────────────────────────────────────────────────────────

/// Little-endian 32-bit load from any address (card slots need not be word aligned).
__device__ inline uint32_t load_u32(uint8_t const* p)
{
  if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) { return *reinterpret_cast<uint32_t const*>(p); }
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) | (static_cast<uint32_t>(p[2]) << 16) |
         (static_cast<uint32_t>(p[3]) << 24);
}

/// Little-endian 64-bit load from any address.
__device__ inline uint64_t load_u64(uint8_t const* p)
{
  if ((reinterpret_cast<uintptr_t>(p) & 7u) == 0u) { return *reinterpret_cast<uint64_t const*>(p); }
  return static_cast<uint64_t>(load_u32(p)) | (static_cast<uint64_t>(load_u32(p + 4)) << 32);
}

/// Mask of the low `width` bits (width 0..64).
__device__ inline uint64_t low_bits(uint32_t width)
{
  return width >= 64u ? ~0ull : ((1ull << width) - 1ull);
}

/// Bits [bit_pos, bit_pos + width) (width <= 64) of the LSB-first stream `src`; bytes at or beyond `avail_bytes` read
/// as zero (`load_window_zero_padded` and `unpack_packed_bits_u32_avx512` of the host).
__device__ inline uint64_t read_bits(uint8_t const* src, uint64_t avail_bytes, uint64_t bit_pos, uint32_t width)
{
  if (width == 0u) { return 0u; }
  uint64_t const first_byte = bit_pos >> 3;
  uint32_t const shift      = static_cast<uint32_t>(bit_pos & 7u);
  uint32_t const bytes      = (shift + width + 7u) >> 3;  // 1..9
  uint64_t low              = 0u;
  for (uint32_t k = 0; k < bytes && k < 8u; ++k) {
    uint64_t const at = first_byte + k;
    uint64_t const b  = at < avail_bytes ? src[at] : 0u;
    low |= b << (8u * k);
  }
  uint64_t value = low >> shift;
  if (bytes == 9u) {
    uint64_t const at = first_byte + 8u;
    uint64_t const b  = at < avail_bytes ? src[at] : 0u;
    value |= b << (64u - shift);
  }
  return value & low_bits(width);
}

/// Bit `bit` of an LSB-first bitmap of `bytes` bytes (0 past its end).
__device__ inline uint32_t bitmap_bit(uint8_t const* bitmap, uint64_t bytes, uint64_t bit)
{
  uint64_t const at = bit >> 3;
  return at < bytes ? (bitmap[at] >> (bit & 7u)) & 1u : 0u;
}

// ── Block scans ─────────────────────────────────────────────────────────────────────────────────────────────────

/// Exclusive prefix sum of `value` over the block (k_block_threads threads, all must call). `*total` receives the
/// block sum. `scratch` holds k_warps_per_block values in shared memory.
template <typename T>
__device__ inline T block_exclusive_scan(T value, T* total, T* scratch)
{
  uint32_t const lane = threadIdx.x & 31u;
  uint32_t const warp = threadIdx.x >> 5;
  T inclusive         = value;
#pragma unroll
  for (uint32_t offset = 1; offset < 32u; offset <<= 1) {
    T const other = __shfl_up_sync(k_full_warp, inclusive, offset);
    if (lane >= offset) { inclusive += other; }
  }
  if (lane == 31u) { scratch[warp] = inclusive; }
  __syncthreads();
  if (warp == 0) {
    T warp_sum = lane < k_warps_per_block ? scratch[lane] : T{0};
#pragma unroll
    for (uint32_t offset = 1; offset < k_warps_per_block; offset <<= 1) {
      T const other = __shfl_up_sync(k_full_warp, warp_sum, offset);
      if (lane >= offset) { warp_sum += other; }
    }
    if (lane < k_warps_per_block) { scratch[lane] = warp_sum; }
  }
  __syncthreads();
  T const before = warp == 0 ? T{0} : scratch[warp - 1];
  *total         = scratch[k_warps_per_block - 1];
  __syncthreads();  // `scratch` may be reused by the next call
  return before + inclusive - value;
}

/// Sum of `value` over the block.
template <typename T>
__device__ inline T block_sum(T value, T* scratch)
{
  T total{};
  (void)block_exclusive_scan<T>(value, &total, scratch);
  return total;
}

// ── FPGA lane layout (model `cpu_scatter_unpack.cpp` `resolve_simd_geometry`, `packed_vector_bytes`) ─────────────

/// Lanes and lane width of a vector mode for `bit_width`-bit values.
__device__ inline void lane_geometry(uint32_t bit_width, uint8_t mode, bool force_64bit, uint32_t* lanes, uint32_t* lane_bits)
{
  bool const wide = force_64bit || bit_width > 32u;
  *lane_bits      = wide ? 64u : 32u;
  if (mode == verilator_slice::VEC_AVX2_256) {
    *lanes = wide ? 4u : 8u;
  } else {
    *lanes = wide ? 8u : 16u;
  }
}

/// `packed_vector_bytes(count, bit_width, mode, force_64bit)`.
__device__ inline uint64_t packed_vector_bytes(uint32_t count, uint32_t bit_width, uint8_t mode, bool force_64bit)
{
  if (count == 0u || bit_width == 0u) { return 0u; }
  if (mode == verilator_slice::VEC_SCALAR) { return (static_cast<uint64_t>(count) * bit_width + 7u) >> 3; }
  uint32_t lanes = 0, lane_bits = 0;
  lane_geometry(bit_width, mode, force_64bit, &lanes, &lane_bits);
  uint64_t const groups         = (static_cast<uint64_t>(count) + lanes - 1u) / lanes;
  uint64_t const words_per_lane = (groups * bit_width + lane_bits - 1u) / lane_bits;
  return words_per_lane * lanes * (lane_bits / 8u);
}

/// Value `index` of a lane-packed vector (`unpack_vector_lanes` and the AVX-512 unpackers of the host): scalar mode is
/// one LSB-first bitstream; the vector modes give value i to lane i mod lanes, each lane its own LSB-first stream of
/// words, word k of every lane side by side. The caller sized the slot with `packed_vector_bytes`.
__device__ inline uint64_t lane_value(uint8_t const* src, uint32_t index, uint32_t bit_width, uint8_t mode, bool force_64bit)
{
  if (bit_width == 0u) { return 0u; }
  if (mode == verilator_slice::VEC_SCALAR) {
    return read_bits(src, ~0ull, static_cast<uint64_t>(index) * bit_width, bit_width);
  }
  uint32_t lanes = 0, lane_bits = 0;
  lane_geometry(bit_width, mode, force_64bit, &lanes, &lane_bits);
  uint64_t const group     = index / lanes;
  uint64_t const lane      = index % lanes;
  uint64_t const bit_pos   = group * bit_width;
  uint64_t const word      = bit_pos / lane_bits;
  uint32_t const bit       = static_cast<uint32_t>(bit_pos % lane_bits);
  uint32_t const word_size = lane_bits / 8u;
  uint64_t value           = 0u;
  if (lane_bits == 32u) {
    value = load_u32(src + (word * lanes + lane) * word_size) >> bit;
    if (bit + bit_width > 32u) {
      value |= static_cast<uint64_t>(load_u32(src + ((word + 1u) * lanes + lane) * word_size)) << (32u - bit);
    }
  } else {
    value = load_u64(src + (word * lanes + lane) * word_size) >> bit;
    if (bit + bit_width > 64u) { value |= load_u64(src + ((word + 1u) * lanes + lane) * word_size) << (64u - bit); }
  }
  return value & low_bits(bit_width);
}

// ── Varints ─────────────────────────────────────────────────────────────────────────────────────────────────────

/// `read_uleb128` (parquet/varint.hpp): at most 10 bytes; false when cut off or longer.
__device__ inline bool read_uleb128(uint8_t const* bytes, uint64_t size, uint64_t* pos, uint64_t* value)
{
  uint64_t decoded = 0u;
  for (uint32_t group = 0; group < 10u; ++group) {
    if (*pos >= size) { return false; }
    uint32_t const byte = bytes[(*pos)++];
    decoded |= static_cast<uint64_t>(byte & 0x7Fu) << (7u * group);
    if ((byte & 0x80u) == 0u) {
      *value = decoded;
      return true;
    }
  }
  return false;
}

/// `zigzag_decode`.
__device__ inline int64_t zigzag_decode(uint64_t encoded)
{
  return static_cast<int64_t>(encoded >> 1) ^ -static_cast<int64_t>(encoded & 1u);
}

// ── Snappy (Google snappy `RawUncompress`, which the host runtime links as duckdb_snappy) ───────────────────────

enum snappy_status : int32_t { snappy_ok = 0, snappy_malformed = 1, snappy_too_large = 2 };

/// The length preamble (`Varint::Parse32WithLimit`: at most 5 bytes, the fifth below 16). Returns the bytes it took,
/// 0 when malformed.
__device__ inline uint32_t snappy_preamble(uint8_t const* src, uint64_t size, uint32_t* length)
{
  uint32_t result = 0u;
  for (uint32_t i = 0; i < 5u; ++i) {
    if (i >= size) { return 0u; }
    uint32_t const b = src[i];
    if (i < 4u) {
      result |= (b & 127u) << (7u * i);
      if (b < 128u) {
        *length = result;
        return i + 1u;
      }
    } else {
      result |= (b & 127u) << 28;
      if (b < 16u) {
        *length = result;
        return 5u;
      }
    }
  }
  return 0u;
}

/**
 * Decompress one raw Snappy block with one warp (all 32 lanes call; the result is the same in every lane).
 *
 * Accepts exactly what the host accepts: `GetUncompressedLength` then, for a non-zero length, `RawUncompress`, which
 * fails when a tag runs past the input, a copy reaches before the output start or has offset 0, the output would
 * exceed the declared length, or the input ends before the declared length was produced. A declared length of 0
 * succeeds without reading further (the host skips `RawUncompress` then). `*declared` gets the preamble's length
 * whenever the preamble parses; more than `capacity` returns `snappy_too_large` before anything is written.
 * Lane 0 decodes the tags; the warp copies each literal or match.
 */
__device__ inline int32_t warp_snappy_decompress(
  uint8_t const* src, uint64_t size, uint8_t* dst, uint64_t capacity, uint32_t* declared)
{
  uint32_t const lane = threadIdx.x & 31u;
  uint32_t length     = 0u;
  uint32_t const head = snappy_preamble(src, size, &length);
  if (head == 0u) { return snappy_malformed; }
  *declared = length;
  if (length == 0u) { return snappy_ok; }
  if (length > capacity) { return snappy_too_large; }

  uint64_t produced = 0u;
  uint64_t in       = head;  // lane 0's input position
  while (true) {
    // Step 1: lane 0 decodes one tag: 0 end, 1 literal (arg = input position), 2 copy (arg = offset), 3 malformed.
    uint32_t kind = 0u;
    uint64_t span = 0u;
    uint64_t arg  = 0u;
    if (lane == 0u && in < size) {
      uint32_t const tag  = src[in++];
      uint32_t const type = tag & 3u;
      if (type == 0u) {
        uint64_t literal = tag >> 2;
        kind             = 1u;
        if (literal < 60u) {
          literal += 1u;
        } else {
          uint32_t const extra = static_cast<uint32_t>(literal - 59u);
          if (in + extra > size) {
            kind = 3u;
          } else {
            literal = 0u;
            for (uint32_t i = 0; i < extra; ++i) { literal |= static_cast<uint64_t>(src[in + i]) << (8u * i); }
            in += extra;
            literal += 1u;
          }
        }
        if (kind == 1u) {
          if (literal > size - in) {
            kind = 3u;
          } else {
            span = literal;
            arg  = in;
            in += literal;
          }
        }
      } else {
        kind = 2u;
        if (type == 1u) {
          if (in >= size) {
            kind = 3u;
          } else {
            span = ((tag >> 2) & 7u) + 4u;
            arg  = (static_cast<uint64_t>(tag & 0xE0u) << 3) | src[in];
            in += 1u;
          }
        } else if (type == 2u) {
          if (in + 2u > size) {
            kind = 3u;
          } else {
            span = (tag >> 2) + 1u;
            arg  = static_cast<uint64_t>(src[in]) | (static_cast<uint64_t>(src[in + 1u]) << 8);
            in += 2u;
          }
        } else {
          if (in + 4u > size) {
            kind = 3u;
          } else {
            span = (tag >> 2) + 1u;
            arg  = static_cast<uint64_t>(src[in]) | (static_cast<uint64_t>(src[in + 1u]) << 8) |
                  (static_cast<uint64_t>(src[in + 2u]) << 16) | (static_cast<uint64_t>(src[in + 3u]) << 24);
            in += 4u;
          }
        }
      }
    }
    kind = __shfl_sync(k_full_warp, kind, 0);
    span = __shfl_sync(k_full_warp, span, 0);
    arg  = __shfl_sync(k_full_warp, arg, 0);
    if (kind == 0u) { break; }
    if (kind == 3u || produced + span > length) { return snappy_malformed; }

    // Step 2: the warp writes the bytes. A copy whose offset is below its length repeats the last `offset` bytes,
    // so it goes in rounds of `offset` bytes, each reading only bytes earlier rounds wrote.
    if (kind == 1u) {
      for (uint64_t i = lane; i < span; i += 32u) { dst[produced + i] = src[arg + i]; }
    } else {
      if (arg == 0u || arg > produced) { return snappy_malformed; }
      for (uint64_t round = 0; round < span; round += arg) {
        uint64_t const piece = span - round < arg ? span - round : arg;
        for (uint64_t i = lane; i < piece; i += 32u) {
          dst[produced + round + i] = dst[produced + round + i - arg];
        }
        __syncwarp();
      }
    }
    produced += span;
    __syncwarp();
  }
  return produced == length ? snappy_ok : snappy_malformed;
}

// ── RLE/bit-packed hybrid cursor (`decode_rle_bp_hybrid_direct`) ─────────────────────────────────────────────────

/// One run of the hybrid stream: values [first, first + count).
struct rle_run {
  uint64_t first;
  uint64_t count;
  uint64_t data_pos;  // bit-packed: byte position of the run's packed values
  uint32_t value;     // RLE: the repeated value (its ceil(bw / 8) little-endian bytes, unmasked like the host)
  uint32_t packed;
};

/// State of one hybrid stream, in shared memory; only thread 0 advances it.
struct rle_cursor {
  uint8_t const* data;
  uint64_t size;
  uint64_t pos;
  uint64_t written;  // values the parsed runs cover
  uint32_t bit_width;
  uint32_t value_bytes;
  uint32_t run_count;
  uint32_t failed;
};

/// Start a stream of `bit_width`-bit values (the host rejects widths above 32).
__device__ inline void rle_start(rle_cursor* c, uint8_t const* data, uint64_t size, uint32_t bit_width)
{
  c->data        = data;
  c->size        = size;
  c->pos         = 0u;
  c->written     = 0u;
  c->bit_width   = bit_width;
  c->value_bytes = (bit_width + 7u) / 8u;
  c->run_count   = 0u;
  c->failed      = bit_width > 32u ? 1u : 0u;
}

/// Thread 0 only: drop the runs ending at or before value `first_needed`, then parse runs until they cover
/// `end_needed` values. Parses the runs in the host's order and with its checks (a header longer than 10 bytes or cut
/// off, an RLE value or packed run past the stream, the stream ending first), so it fails exactly when the host's
/// decode of `end_needed` values fails.
__device__ inline void rle_fill(rle_cursor* c, rle_run* runs, uint64_t first_needed, uint64_t end_needed)
{
  uint32_t kept = 0;
  for (uint32_t i = 0; i < c->run_count; ++i) {
    if (runs[i].first + runs[i].count > first_needed) { runs[kept++] = runs[i]; }
  }
  c->run_count = kept;
  while (c->failed == 0u && c->written < end_needed) {
    if (c->pos >= c->size || c->run_count >= k_table_capacity) {
      c->failed = 1u;
      break;
    }
    uint64_t header = 0u;
    if (!read_uleb128(c->data, c->size, &c->pos, &header)) {
      c->failed = 1u;
      break;
    }
    if ((header & 1u) == 0u) {
      uint64_t const run = header >> 1;
      if (c->value_bytes > c->size - c->pos) {
        c->failed = 1u;
        break;
      }
      uint32_t value = 0u;
      for (uint32_t b = 0; b < c->value_bytes; ++b) { value |= static_cast<uint32_t>(c->data[c->pos++]) << (8u * b); }
      if (run > 0u) { runs[c->run_count++] = rle_run{c->written, run, 0u, value, 0u}; }
      c->written += run;
    } else {
      uint64_t const groups     = header >> 1;
      uint64_t const bytes_left = c->size - c->pos;
      if (c->bit_width != 0u && (groups > bytes_left || groups * c->bit_width > bytes_left)) {
        c->failed = 1u;
        break;
      }
      // Bounded by the bytes left (width > 0) or by the 10-byte header (width 0), so no overflow below.
      uint64_t const count = groups * 8u;
      if (count > 0u) { runs[c->run_count++] = rle_run{c->written, count, c->pos, 0u, 1u}; }
      c->written += count;
      c->pos += groups * c->bit_width;
    }
  }
}

/// Value `index` of the stream, which the runs cover (`rle_fill` succeeded for it).
__device__ inline uint32_t rle_value(rle_cursor const& c, rle_run const* runs, uint64_t index)
{
  uint32_t lo = 0, hi = c.run_count;  // the last run with first <= index
  while (hi - lo > 1u) {
    uint32_t const mid = (lo + hi) / 2u;
    if (runs[mid].first <= index) { lo = mid; } else { hi = mid; }
  }
  rle_run const& run = runs[lo];
  if (!run.packed) { return run.value; }
  return static_cast<uint32_t>(
    read_bits(c.data + run.data_pos, c.size - run.data_pos, (index - run.first) * c.bit_width, c.bit_width));
}

// ── DELTA_BINARY_PACKED cursor (`decode_delta_binary_packed_direct_i64` / `_u32`) ─────────────────────────────────

/// One miniblock: values [first, first + count) are deltas of `width` bits plus `min_delta`.
struct delta_miniblock {
  uint64_t first;
  uint64_t count;
  uint64_t data_pos;
  uint64_t min_delta;
  uint32_t width;
  uint32_t reserved;
};

/// State of one DELTA_BINARY_PACKED stream, in shared memory; only thread 0 advances it.
struct delta_cursor {
  uint8_t const* data;
  uint64_t size;
  uint64_t pos;
  uint64_t total;          // header value count
  uint64_t first_value;    // header first value (zigzag decoded, as u64)
  uint64_t values_per_mb;  // block_size / num_miniblocks
  uint64_t num_miniblocks;
  uint64_t widths_pos;
  uint64_t mb_index;       // next miniblock of the current block (num_miniblocks: read a block header first)
  uint64_t min_delta;
  uint64_t written;        // values covered (value 0 is the header's first value)
  uint64_t carry;          // the value before the next tile
  uint32_t width_limit;    // 32 (u32 decoder) or 64
  uint32_t narrow;         // 1: values wrap modulo 2^32 (u32 decoder)
  uint32_t entry_count;
  uint32_t failed;
};

/// Read the header (four varints). `expected` is compared with the count when `check_expected`. Thread 0 only.
__device__ inline void delta_start(
  delta_cursor* c, uint8_t const* data, uint64_t size, bool narrow, uint64_t expected, bool check_expected)
{
  c->data        = data;
  c->size        = size;
  c->pos         = 0u;
  c->narrow      = narrow ? 1u : 0u;
  c->width_limit = narrow ? 32u : 64u;
  c->entry_count = 0u;
  c->failed      = 0u;
  c->written     = 0u;
  c->carry       = 0u;
  uint64_t block_size = 0, first_zigzag = 0;
  if (!read_uleb128(data, size, &c->pos, &block_size) || !read_uleb128(data, size, &c->pos, &c->num_miniblocks) ||
      !read_uleb128(data, size, &c->pos, &c->total) || !read_uleb128(data, size, &c->pos, &first_zigzag)) {
    c->failed = 1u;
    return;
  }
  if (c->num_miniblocks == 0u || (check_expected && c->total != expected)) {
    c->failed = 1u;
    return;
  }
  if (c->total == 0u) { return; }
  int64_t const first = zigzag_decode(first_zigzag);
  c->first_value      = narrow ? static_cast<uint64_t>(static_cast<uint32_t>(static_cast<int32_t>(first)))
                               : static_cast<uint64_t>(first);
  c->written          = 1u;
  c->values_per_mb    = block_size / c->num_miniblocks;
  if (c->values_per_mb > 0xFFFFFFFFull) {
    c->failed = 1u;
    return;
  }
  c->mb_index = c->num_miniblocks;  // a block header comes next
}

/// Thread 0 only: drop the miniblocks ending at or before `first_needed`, then parse miniblocks until values
/// [0, end_needed) are covered. With `record` false nothing is stored (a walk that only checks the stream and finds
/// where it ends). Same order and checks as the host decoder.
__device__ inline void delta_fill(
  delta_cursor* c, delta_miniblock* entries, uint64_t first_needed, uint64_t end_needed, bool record)
{
  if (record) {
    uint32_t kept = 0;
    for (uint32_t i = 0; i < c->entry_count; ++i) {
      if (entries[i].first + entries[i].count > first_needed) { entries[kept++] = entries[i]; }
    }
    c->entry_count = kept;
  }
  while (c->failed == 0u && c->written < end_needed && c->written < c->total) {
    if (c->mb_index >= c->num_miniblocks) {
      uint64_t zigzag = 0u;
      if (!read_uleb128(c->data, c->size, &c->pos, &zigzag)) {
        c->failed = 1u;
        break;
      }
      uint64_t const min_delta = static_cast<uint64_t>(zigzag_decode(zigzag));
      c->min_delta             = c->narrow ? static_cast<uint64_t>(static_cast<uint32_t>(min_delta)) : min_delta;
      if (c->num_miniblocks > c->size - c->pos) {
        c->failed = 1u;
        break;
      }
      c->widths_pos = c->pos;
      c->pos += c->num_miniblocks;
      c->mb_index = 0u;
    }
    uint32_t const width = c->data[c->widths_pos + c->mb_index];
    if (width > c->width_limit) {
      c->failed = 1u;
      break;
    }
    uint64_t const mb_bytes = (c->values_per_mb * width) / 8u;
    if (mb_bytes > c->size - c->pos) {
      c->failed = 1u;
      break;
    }
    uint64_t const left = c->total - c->written;
    uint64_t const take = c->values_per_mb < left ? c->values_per_mb : left;
    if (record && take > 0u) {
      if (c->entry_count >= k_table_capacity) {
        c->failed = 1u;
        break;
      }
      entries[c->entry_count++] = delta_miniblock{c->written, take, c->pos, c->min_delta, width, 0u};
    }
    c->written += take;
    c->pos += mb_bytes;
    ++c->mb_index;
  }
  if (c->written < end_needed) { c->failed = 1u; }
}

/// Term `index` of the stream: the first value for index 0, else delta + min_delta (wrapping), for the prefix sum.
__device__ inline uint64_t delta_term(delta_cursor const& c, delta_miniblock const* entries, uint64_t index)
{
  if (index == 0u) { return c.first_value; }
  uint32_t lo = 0, hi = c.entry_count;
  while (hi - lo > 1u) {
    uint32_t const mid = (lo + hi) / 2u;
    if (entries[mid].first <= index) { lo = mid; } else { hi = mid; }
  }
  delta_miniblock const& mb = entries[lo];
  // The host reads a miniblock's deltas with every byte up to the stream end available (zero beyond it).
  uint64_t const delta = read_bits(c.data + mb.data_pos, c.size - mb.data_pos, (index - mb.first) * mb.width, mb.width);
  uint64_t const term  = delta + mb.min_delta;
  return c.narrow ? (term & 0xFFFFFFFFull) : term;
}

// ── String length groups (`slice_rebuild::try_unpack_length_words`) ─────────────────────────────────────────────

/// One group of up to 256 lengths: minimum + `width`-bit deltas from word `word` of the length words.
struct length_group {
  uint32_t word;
  uint32_t minimum;
  uint32_t width;
  uint32_t packed_words;
};

/// Thread 0 only: check the groups of `value_count` lengths in `word_count` little-endian words at `words` and fill
/// `groups`. Returns 0, `error_code::string_lengths` or `error_code::string_length_groups_over_limit`.
__device__ inline error_code parse_length_groups(uint8_t const* words, uint64_t word_count, uint64_t value_count, length_group* groups)
{
  uint64_t cursor = 0u;
  uint64_t done   = 0u;
  uint32_t group  = 0u;
  while (done < value_count) {
    if (group >= k_max_length_groups) { return error_code::string_length_groups_over_limit; }
    if (word_count - cursor < k_length_group_header_words) { return error_code::string_lengths; }
    uint32_t const minimum      = load_u32(words + 4u * cursor);
    uint32_t const shape        = load_u32(words + 4u * (cursor + 1u));
    uint32_t const packed_words = load_u32(words + 4u * (cursor + 2u));
    uint32_t const reserved     = load_u32(words + 4u * (cursor + 3u));
    uint32_t const width        = shape & 0xFFu;
    uint32_t const count        = shape >> 16;
    uint64_t const remaining    = value_count - done;
    uint64_t const expected     = remaining < k_length_group_values ? remaining : k_length_group_values;
    if ((shape & 0xFF00u) != 0u || reserved != 0u || width > 32u || count != expected) {
      return error_code::string_lengths;
    }
    if (packed_words != (width * count + 31u) / 32u) { return error_code::string_lengths; }
    cursor += k_length_group_header_words;
    if (word_count - cursor < packed_words) { return error_code::string_lengths; }
    // Padding bits above the last delta must be zero.
    uint32_t const used_in_last = (width * count) % 32u;
    if (used_in_last != 0u && (load_u32(words + 4u * (cursor + packed_words - 1u)) >> used_in_last) != 0u) {
      return error_code::string_lengths;
    }
    groups[group++] = length_group{static_cast<uint32_t>(cursor), minimum, width, packed_words};
    cursor += packed_words;
    done += count;
  }
  return cursor == word_count ? error_code::ok : error_code::string_lengths;
}

/// Length `index` (groups parsed). Returns false when minimum + delta exceeds 32 bits (the host rejects it).
__device__ inline bool length_at(uint8_t const* words, length_group const* groups, uint64_t index, uint32_t* length)
{
  length_group const& g = groups[index / k_length_group_values];
  uint64_t delta        = 0u;
  if (g.width > 0u) {
    uint64_t const bit_position = (index % k_length_group_values) * g.width;
    uint64_t const word         = bit_position / 32u;
    uint32_t const shift        = static_cast<uint32_t>(bit_position % 32u);
    uint64_t window             = load_u32(words + 4u * (g.word + word));
    if (word + 1u < g.packed_words) { window |= static_cast<uint64_t>(load_u32(words + 4u * (g.word + word + 1u))) << 32; }
    delta = (window >> shift) & low_bits(g.width);
  }
  uint64_t const value = static_cast<uint64_t>(g.minimum) + delta;
  if (value > 0xFFFFFFFFull) { return false; }
  *length = static_cast<uint32_t>(value);
  return true;
}

// ── Output writes ───────────────────────────────────────────────────────────────────────────────────────────────

/// Store one fixed-width value (the column's storage value, 32- or 64-bit) with the output conversion.
__device__ inline void store_value(column_output const& out, uint64_t row, uint64_t value)
{
  switch (out.kind) {
    case output_kind::int32:
      static_cast<int32_t*>(out.values)[row] = static_cast<int32_t>(static_cast<uint32_t>(value));
      break;
    case output_kind::int64: static_cast<int64_t*>(out.values)[row] = static_cast<int64_t>(value); break;
    case output_kind::int32_to_int16:
      static_cast<int16_t*>(out.values)[row] = static_cast<int16_t>(static_cast<int32_t>(static_cast<uint32_t>(value)));
      break;
    case output_kind::int32_to_int8:
      static_cast<int8_t*>(out.values)[row] = static_cast<int8_t>(static_cast<int32_t>(static_cast<uint32_t>(value)));
      break;
    case output_kind::int64_to_int32:
      static_cast<int32_t*>(out.values)[row] = static_cast<int32_t>(static_cast<int64_t>(value));
      break;
    case output_kind::boolean_to_bool8:
      static_cast<uint8_t*>(out.values)[row] = static_cast<uint8_t>(static_cast<int32_t>(static_cast<uint32_t>(value)));
      break;
    case output_kind::string: break;
  }
}

/// Copy `bytes` from `src` to `dst` on a single thread using 32-bit aligned stores for medium/long strings.
__device__ inline void copy_bytes_unaligned(uint8_t* dst, uint8_t const* src, uint64_t bytes)
{
  if (bytes < 8u) {
    for (uint64_t i = 0; i < bytes; ++i) { dst[i] = src[i]; }
    return;
  }
  uint64_t const head = (4u - (reinterpret_cast<uintptr_t>(dst) & 3u)) & 3u;
  for (uint64_t i = 0; i < head; ++i) { dst[i] = src[i]; }
  uint64_t const remain   = bytes - head;
  uint64_t const words    = remain >> 2;
  uint32_t* dst_words     = reinterpret_cast<uint32_t*>(dst + head);
  uint8_t const* src_word = src + head;
  for (uint64_t w = 0; w < words; ++w) { dst_words[w] = load_u32(src_word + 4u * w); }
  uint64_t const done = head + (words << 2);
  for (uint64_t i = done; i < bytes; ++i) { dst[i] = src[i]; }
}

/// Copy `bytes` from `src` to `dst` cooperatively with all `k_block_threads` threads (coalesced 32-bit writes).
__device__ inline void copy_bytes_block(uint8_t* dst, uint8_t const* src, uint64_t bytes)
{
  if (bytes == 0u) { return; }
  uint64_t const misalign = (4u - (reinterpret_cast<uintptr_t>(dst) & 3u)) & 3u;
  uint64_t const head     = misalign < bytes ? misalign : bytes;
  if (threadIdx.x < head) { dst[threadIdx.x] = src[threadIdx.x]; }
  uint64_t const remain   = bytes - head;
  uint64_t const words    = remain >> 2;
  uint32_t* dst_words     = reinterpret_cast<uint32_t*>(dst + head);
  uint8_t const* src_word = src + head;
  for (uint64_t w = threadIdx.x; w < words; w += k_block_threads) {
    dst_words[w] = load_u32(src_word + 4u * w);
  }
  uint64_t const done = head + (words << 2);
  if (done + threadIdx.x < bytes) { dst[done + threadIdx.x] = src[done + threadIdx.x]; }
}

/// Set (valid) or clear (NULL) the null-mask bits of the calling lanes' rows; every lane of the warp calls, `active`
/// lanes have a row. Lanes whose rows share a mask word combine into one atomicOr and one atomicAnd.
__device__ inline void store_validity_warp(uint32_t* mask, bool active, uint64_t row, bool valid)
{
  uint64_t const word  = active ? (row >> 5) : ~0ull;
  uint32_t const bit   = active ? (1u << (row & 31u)) : 0u;
  uint32_t const group = __match_any_sync(k_full_warp, word);
  uint32_t const set   = __reduce_or_sync(group, valid ? bit : 0u);
  uint32_t const clear = __reduce_or_sync(group, valid ? 0u : bit);
  uint32_t const lane  = threadIdx.x & 31u;
  if (active && lane == static_cast<uint32_t>(__ffs(group) - 1)) {
    if (set != 0u) { atomicOr(mask + word, set); }
    if (clear != 0u) { atomicAnd(mask + word, ~clear); }
  }
}

}  // namespace sirius::op::scan::espresso_scan::gpu_unpack::detail
