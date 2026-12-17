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

// GPU unpacking of SmartSSD card output: kernels and the host `unpacker` (see gpu_unpack.hpp and README.md).
//
// Kernel sequence of one logical row group (all on the caller's stream):
//   enqueue_decode:
//     1. upload      the segment and column tables (kernel parameters, so no host buffer must outlive the call)
//     2. plan        one block per chunk: footer and section checks, `check_page_layout` of every page, each page's
//                    first row within its chunk                       (host `open_output_chunk`, `check_slice_pages`)
//     3. dictionary  one warp per chunk: parse the dictionary section (`ensure_parsed_chunk_dict`)
//     4. finalize    each column's chunks in order, rows checked against the row group's surviving rows
//     5. fixed       one block per card page of a fixed-width column  (`fast_unpack_fixed_chunk_impl`)
//     6. raw         one block per raw-bypass page of a fixed-width column (`decode_lazy_raw_fixed_page_direct`)
//     7. strings A   one block per string page: lengths into the offsets slots, null masks
//                    (`fast_unpack_string_chunk_impl`, `decode_lazy_raw_string_page_direct`), card and raw pages
//     8. bases       one block per string column: characters before each page, the column's character end
//     9. offsets     one block per string page: lengths -> end offsets
//   enqueue_string_characters:
//    10. strings B   one block per string page: copy the characters (card and raw pages)
// Every kernel skips its work once an earlier one recorded an error (the result block's first error).

#include "op/scan/espresso/gpu_unpack/gpu_unpack.hpp"

#include "op/scan/espresso/gpu_unpack/gpu_unpack_device.cuh"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

namespace sirius::op::scan::espresso_scan::gpu_unpack {

namespace detail {

namespace vs = ::verilator_slice;

// ── Page layout check (`check_page_layout`, decode/chunk_contract.cpp) ──────────────────────────────────────────

/// `validity_bitmap_bytes`.
__device__ inline uint32_t bitmap_bytes_of(uint32_t rows) { return static_cast<uint32_t>((static_cast<uint64_t>(rows) + 7u) / 8u); }

/// Return 0 when page `e` passes the host's `check_page_layout`, else the number of the failed rule (error detail).
__device__ inline uint32_t check_page_layout(PageDirectoryEntry const& e, segment_state const& s)
{
  // Rule 1-2: a known encoding, consistent row counts, rows inside the chunk.
  if (e.enc_kind > vs::ENC_SNAPPY_STR || e.vector_width_mode > vs::VEC_AVX512_512) { return 1u; }
  uint32_t const non_null = e.non_null_survivors;
  if (non_null > e.surviving_rows || e.surviving_rows > e.page_rows ||
      static_cast<uint64_t>(e.first_row) + e.page_rows > s.total_rows) {
    return 2u;
  }
  // Rule 3-4: slots inside their sections.
  if (e.vec_bytes > 0u && static_cast<uint64_t>(e.vec_offset) + e.vec_bytes > s.vec_section_bytes) { return 3u; }
  if (e.aux_bytes > 0u && static_cast<uint64_t>(e.aux_offset) + e.aux_bytes > s.aux_section_bytes) { return 4u; }
  // Rule 5-14: the slot sizes of the encoding.
  bool const has_validity     = (e.flags & vs::FLAG_HAS_VALIDITY_BITMAP) != 0u;
  bool const is_32bit         = (e.flags & vs::FLAG_IS_32BIT) != 0u;
  bool const has_miniblocks   = (e.flags & vs::FLAG_HAS_MINIBLOCK_TABLE) != 0u;
  bool const packed_lengths   = (e.flags & vs::FLAG_PACKED_STR_LENGTHS) != 0u;
  uint32_t const bitmap_bytes = has_validity ? bitmap_bytes_of(e.surviving_rows) : 0u;
  uint8_t const mode          = e.vector_width_mode;
  if (packed_lengths && e.enc_kind != vs::ENC_STR_STREAM) { return 5u; }
  uint64_t aux_prefix = 0u;
  switch (e.enc_kind) {
    case vs::ENC_EMPTY:
      if (e.surviving_rows != 0u || e.vec_bytes != 0u || e.aux_bytes != 0u || has_validity) { return 6u; }
      return 0u;
    case vs::ENC_RAW_BYPASS:
      if (e.vec_bytes != e.stored_page_bytes || e.aux_bytes != 0u || has_validity) { return 7u; }
      return 0u;
    case vs::ENC_FIXED_PLAIN: {
      uint32_t const width = is_32bit ? 32u : 64u;
      if (e.bit_width != width || e.vec_bytes != packed_vector_bytes(non_null, width, mode, !is_32bit)) { return 8u; }
      break;
    }
    case vs::ENC_DICT_BP:
      if (e.bit_width > 32u || e.vec_bytes != packed_vector_bytes(non_null, e.bit_width, mode, false)) { return 9u; }
      break;
    case vs::ENC_DELTA_FOR:
      if (has_miniblocks) {
        aux_prefix = static_cast<uint64_t>((non_null + vs::MINIBLOCK_ROWS - 1u) / vs::MINIBLOCK_ROWS) * sizeof(vs::MiniblockMeta);
      } else if (e.bit_width > (is_32bit ? 32u : 64u) ||
                 e.vec_bytes != packed_vector_bytes(non_null, e.bit_width, mode, false)) {
        return 10u;
      }
      break;
    case vs::ENC_STR_STREAM:
    case vs::ENC_SNAPPY_STR: {
      bool const snappy = e.enc_kind == vs::ENC_SNAPPY_STR;
      if (snappy && (has_validity || is_32bit || has_miniblocks || e.bit_width != 0u || non_null == 0u)) { return 11u; }
      if (e.aux_bytes < bitmap_bytes) { return 12u; }
      aux_prefix = e.aux_bytes - bitmap_bytes;
      if (snappy || packed_lengths) {
        uint64_t const max_lengths = (aux_prefix / 4u / k_length_group_header_words) * k_length_group_values;
        if ((aux_prefix % 4u) != 0u || non_null > max_lengths) { return 13u; }
      } else if (aux_prefix != static_cast<uint64_t>(non_null) * 4u) {
        return 14u;
      }
      break;
    }
    default: return 1u;
  }
  // Rule 15-16: the aux slot is the prefix plus the bitmap; without a bitmap every survivor is non-NULL.
  if (e.aux_bytes != aux_prefix + bitmap_bytes) { return 15u; }
  if (!has_validity && non_null != e.surviving_rows) { return 16u; }
  return 0u;
}

// ── Shared page prologue ────────────────────────────────────────────────────────────────────────────────────────

/// What a page kernel needs about its page, filled by thread 0.
struct page_context {
  PageDirectoryEntry entry;
  uint8_t const* vec;      // the page's vector slot
  uint8_t const* aux;      // the page's tables slot
  uint8_t const* bitmap;   // the MiniRG survivor bitmap
  uint64_t bitmap_bytes;
  uint64_t out_row0;       // output row of the page's first surviving row
  uint32_t segment;
  uint32_t column;
  uint32_t local_page;
  uint32_t skip;
};

/// The chunk of a segment in GPU memory.
__device__ inline uint8_t const* chunk_of(device_segment const& ds)
{
  return reinterpret_cast<uint8_t const*>(ds.desc.extent_address + ds.desc.chunk_offset);
}

/// Thread 0: locate global page `page`; `skip` when the row group already failed or the page's chunk or column did.
__device__ inline void load_page(kernel_context const& ctx, uint32_t page, page_context* pc)
{
  pc->skip = 1u;
  if (already_failed(ctx)) { return; }
  page_entry const pe = ctx.pages[page];
  if (pe.segment >= ctx.segment_count) { return; }
  device_segment const& ds = ctx.segments[pe.segment];
  segment_state const& st  = ctx.segment_states[pe.segment];
  if (!st.valid || !ctx.column_states[ds.column].valid) { return; }
  uint8_t const* chunk = chunk_of(ds);
  pc->local_page       = page - ds.first_page;
  pc->entry            = reinterpret_cast<PageDirectoryEntry const*>(chunk + ds.desc.dir_offset)[pc->local_page];
  pc->vec              = chunk + ds.desc.vec_offset + pc->entry.vec_offset;
  pc->aux              = chunk + ds.desc.aux_offset + pc->entry.aux_offset;
  pc->bitmap           = reinterpret_cast<uint8_t const*>(ds.desc.extent_address + ds.desc.bitmap_offset);
  pc->bitmap_bytes     = ds.desc.bitmap_bytes;
  pc->out_row0         = ctx.columns[ds.column].out.row_base + st.row_base + pe.row_start;
  pc->segment          = pe.segment;
  pc->column           = ds.column;
  pc->skip             = 0u;
}

/// Count the set bits [0, rows) of an LSB-first bitmap with the whole block.
__device__ inline uint32_t block_count_bits(uint8_t const* bitmap, uint64_t bytes, uint64_t first, uint32_t rows,
                                            uint32_t* scratch)
{
  uint32_t count = 0u;
  for (uint32_t r = threadIdx.x; r < rows; r += k_block_threads) { count += bitmap_bit(bitmap, bytes, first + r); }
  return block_sum<uint32_t>(count, scratch);
}

/// Entry `code` of a string dictionary.
__device__ inline void string_entry(segment_state const& st, uint32_t code, uint8_t const** bytes, uint32_t* length)
{
  if (st.dict_kind == dictionary_string_offsets) {
    uint32_t const start = load_u32(st.dict_offsets + 4u * code);
    *bytes               = st.dict_data + start;
    *length              = load_u32(st.dict_offsets + 4u * (code + 1u)) - start;
  } else {
    *bytes  = st.dict_data + st.dict_starts[code];
    *length = st.dict_lengths[code];
  }
}

/// Fixed-width dictionary value `code` (the caller checked it against the entries).
__device__ inline uint64_t fixed_entry(segment_state const& st, uint64_t code, bool is_32bit)
{
  return is_32bit ? load_u32(st.dict_data + 4u * code) : load_u64(st.dict_data + 8u * code);
}

// ── Kernels: tables, plan, dictionaries, rows ───────────────────────────────────────────────────────────────────

/// Records per upload launch: the batch stays under the classic 4 KiB kernel parameter limit.
template <typename T>
inline constexpr uint32_t k_upload_records = static_cast<uint32_t>((4000u - 16u) / sizeof(T));

template <typename T>
struct upload_batch {
  T records[k_upload_records<T>];
  uint32_t first;
  uint32_t count;
};

template <typename T>
__global__ void upload_kernel(upload_batch<T> batch, T* table)
{
  for (uint32_t i = threadIdx.x; i < batch.count; i += blockDim.x) { table[batch.first + i] = batch.records[i]; }
}

/// One block per chunk: footer, sections, page layouts and page first rows.
__global__ void __launch_bounds__(k_block_threads) plan_kernel(kernel_context ctx)
{
  uint32_t const segment = blockIdx.x;
  device_segment const& ds = ctx.segments[segment];
  segment_state* st        = &ctx.segment_states[segment];
  uint8_t const* chunk     = chunk_of(ds);
  __shared__ int32_t failed;
  __shared__ uint32_t bad_pages;
  __shared__ unsigned long long scan_scratch[k_warps_per_block];

  // Step 1: the footer is the chunk's last 64 bytes; its sections must lie in order inside the chunk, at the landed
  // offsets the directory gives (the footer's own section offsets are ignored, see gpu_unpack_directory.hpp).
  if (threadIdx.x == 0) {
    failed    = 0;
    bad_pages = 0u;
    st->valid = 0u;
    st->dict_kind = dictionary_none;
    error_code code = error_code::ok;
    uint64_t detail = 0u;
    if (ds.desc.chunk_bytes < sizeof(ChunkFooter)) {
      code = error_code::footer_magic;
    } else {
      uint8_t const* f = chunk + ds.desc.chunk_bytes - sizeof(ChunkFooter);
      uint32_t const magic      = load_u32(f + 0);
      st->page_count            = load_u32(f + 4);
      st->total_rows            = load_u32(f + 8);
      st->dict_bytes            = load_u32(f + 20);
      st->vec_section_bytes     = load_u32(f + 24);
      st->aux_section_bytes     = load_u32(f + 28);
      st->chunk_flags           = static_cast<uint16_t>(load_u32(f + 44) >> 16);
      if (magic != vs::CHUNK_FOOTER_MAGIC) {
        code = error_code::footer_magic;
        detail = magic;
      } else if (st->page_count != ds.desc.page_count) {
        code = error_code::footer_page_count;
        detail = st->page_count;
      } else if (st->dict_bytes > ds.desc.vec_offset ||
                 static_cast<uint64_t>(ds.desc.vec_offset) + st->vec_section_bytes > ds.desc.aux_offset ||
                 static_cast<uint64_t>(ds.desc.aux_offset) + st->aux_section_bytes > ds.desc.dir_offset ||
                 static_cast<uint64_t>(ds.desc.dir_offset) + static_cast<uint64_t>(st->page_count) * sizeof(PageDirectoryEntry) >
                   ds.desc.chunk_bytes - sizeof(ChunkFooter)) {
        code = error_code::footer_sections;
      } else if (st->dict_bytes > ds.desc.dict_section_bytes) {
        // Stage 3 rejects this too (`tally_emitted_pages`); here it would also overrun the dictionary scratch.
        code = error_code::dictionary_scratch_too_small;
        detail = st->dict_bytes;
      }
    }
    if (code != error_code::ok) {
      report_error(ctx, code, ds.column, segment, 0u, detail);
      failed = 1;
    }
  }
  __syncthreads();
  if (failed) { return; }

  // Step 2: every page's layout and its first row within the chunk (an exclusive scan of surviving rows).
  uint32_t const pages            = st->page_count;
  PageDirectoryEntry const* dir   = reinterpret_cast<PageDirectoryEntry const*>(chunk + ds.desc.dir_offset);
  segment_state const state_view  = *st;
  unsigned long long carry        = 0u;
  for (uint32_t base = 0; base < pages; base += k_block_threads) {
    uint32_t const p   = base + threadIdx.x;
    unsigned long long rows = 0u;
    if (p < pages) {
      PageDirectoryEntry const e = dir[p];
      uint32_t const rule        = check_page_layout(e, state_view);
      if (rule != 0u) {
        report_error(ctx, error_code::page_layout, ds.column, segment, p, rule);
        atomicAdd(&bad_pages, 1u);
      }
      rows = e.surviving_rows;
    }
    unsigned long long tile_total = 0u;
    unsigned long long const before = block_exclusive_scan<unsigned long long>(rows, &tile_total, scan_scratch);
    if (p < pages) { ctx.pages[ds.first_page + p] = page_entry{static_cast<uint32_t>(carry + before), segment}; }
    carry += tile_total;
  }
  if (threadIdx.x == 0) {
    // The host unpacker keeps a chunk 16 rows below 2^32 (its 16-lane loops may round past the last row).
    if (carry > 0xFFFFFFFFull - 16u) {
      report_error(ctx, error_code::row_capacity, ds.column, segment, 0u, carry);
      return;
    }
    st->rows  = static_cast<uint32_t>(carry);
    st->valid = bad_pages == 0u ? 1u : 0u;
  }
}

/// One warp per chunk: parse the dictionary section (`ensure_parsed_chunk_dict`, decode/fpga_output_dictionary.cpp).
__global__ void dictionary_kernel(kernel_context ctx)
{
  uint32_t const segment = blockIdx.x;
  uint32_t const lane    = threadIdx.x & 31u;
  device_segment const& ds = ctx.segments[segment];
  segment_state* st        = &ctx.segment_states[segment];
  if (!st->valid || st->dict_bytes == 0u) { return; }
  device_column const& col = ctx.columns[ds.column];
  uint8_t const* section   = chunk_of(ds);  // the dictionary section starts the chunk
  uint32_t const bytes     = st->dict_bytes;
  bool const raw_page      = (st->chunk_flags & vs::CHUNK_FLAG_DICT_RAW_BYPASS) != 0u;
  bool const snappy        = (st->chunk_flags & vs::CHUNK_FLAG_DICT_SNAPPY) != 0u;
  uint64_t const region    = ds.dict_scratch_bytes / 3u;  // body, entry starts, entry lengths
  uint8_t* scratch         = ctx.workspace + ds.dict_scratch_offset;

  auto fail = [&](error_code code, uint64_t detail) {
    if (lane == 0) {
      report_error(ctx, code, ds.column, segment, 0u, detail);
      st->valid = 0u;
    }
  };

  // Step 1: the body: the section itself, or the Snappy-decompressed bypassed dictionary page.
  uint8_t const* body = section;
  uint64_t body_bytes = bytes;
  if (raw_page && snappy) {
    uint32_t declared  = 0u;
    int32_t const status = warp_snappy_decompress(section, bytes, scratch, region, &declared);
    if (status == snappy_too_large) { return fail(error_code::dictionary_scratch_too_small, declared); }
    if (status != snappy_ok) { return fail(error_code::dictionary_snappy, 0u); }
    body       = scratch;
    body_bytes = declared;
  }

  // Step 2a: fixed width: little-endian values (`parse_fixed_dictionary`).
  if (!col.is_string) {
    if (lane == 0) {
      uint32_t const width = col.hw_type == k_type_int64 ? 8u : 4u;
      st->dict_kind        = dictionary_fixed;
      st->dict_data        = body;
      st->dict_value_bytes = body_bytes;
      st->dict_entries     = static_cast<uint32_t>(body_bytes / width);
    }
    return;
  }

  // Step 2b: a bypassed PLAIN string dictionary: 4-byte length + bytes per entry, ending exactly at the body end
  // (`parse_plain_string_dictionary`). Lane 0 walks it; the tables go to the scratch's second and third regions.
  if (raw_page) {
    if (lane == 0) {
      uint32_t* starts  = reinterpret_cast<uint32_t*>(scratch + region);
      uint32_t* lengths = reinterpret_cast<uint32_t*>(scratch + 2u * region);
      uint64_t const capacity = region / 4u;
      uint64_t pos = 0u, entries = 0u;
      bool ok = body_bytes <= 0xFFFFFFFFull;
      while (ok && pos < body_bytes) {
        if (body_bytes - pos < 4u || entries >= capacity) {
          ok = false;
          break;
        }
        uint32_t const length = load_u32(body + pos);
        pos += 4u;
        if (length > body_bytes - pos) {
          ok = false;
          break;
        }
        starts[entries]  = static_cast<uint32_t>(pos);
        lengths[entries] = length;
        ++entries;
        pos += length;
      }
      if (!ok) {
        report_error(ctx, error_code::dictionary_malformed, ds.column, segment, 0u, 1u);
        st->valid = 0u;
      } else {
        st->dict_kind    = dictionary_string_table;
        st->dict_data    = body;
        st->dict_starts  = starts;
        st->dict_lengths = lengths;
        st->dict_entries = static_cast<uint32_t>(entries);
      }
    }
    return;
  }

  // Step 2c: the hardware layout [u32 entries][entries + 1 u32 offsets][bytes]; offsets must not decrease and must
  // stay inside the bytes (`parse_string_dictionary`, `index_string_dictionary`).
  if (bytes < 8u) { return fail(error_code::dictionary_malformed, 2u); }
  uint32_t const entries      = load_u32(section);
  uint64_t const offset_bytes = (static_cast<uint64_t>(entries) + 1u) * 4u;
  if (4u + offset_bytes > bytes) { return fail(error_code::dictionary_malformed, 3u); }
  uint8_t const* offsets    = section + 4u;
  uint64_t const data_bytes = bytes - 4u - offset_bytes;
  if (entries > 0u && load_u32(offsets + 4u * static_cast<uint64_t>(entries)) > data_bytes) {
    return fail(error_code::dictionary_malformed, 4u);
  }
  bool decreasing = false;
  for (uint64_t c = lane; c < entries; c += 32u) {
    if (load_u32(offsets + 4u * (c + 1u)) < load_u32(offsets + 4u * c)) { decreasing = true; }
  }
  if (__any_sync(k_full_warp, decreasing)) { return fail(error_code::dictionary_malformed, 5u); }
  if (lane == 0) {
    st->dict_kind    = dictionary_string_offsets;
    st->dict_data    = offsets + offset_bytes;
    st->dict_offsets = offsets;
    st->dict_entries = entries;
  }
}

/// Each column's chunks in order: their first rows, and the rows checked against the row group's surviving rows.
__global__ void finalize_kernel(kernel_context ctx)
{
  for (uint32_t c = threadIdx.x; c < ctx.column_count; c += blockDim.x) {
    device_column const& col = ctx.columns[c];
    bool valid               = true;
    uint64_t rows            = 0u;
    for (uint32_t s = col.first_segment; s < col.first_segment + col.segment_count; ++s) {
      segment_state* st = &ctx.segment_states[s];
      if (!st->valid) { valid = false; }
      st->row_base = rows;
      rows += st->rows;
    }
    if (valid && rows != col.expected_rows) {
      report_error(ctx, error_code::row_count_mismatch, c, col.first_segment, 0u, rows);
      valid = false;
    }
    ctx.column_states[c].valid = valid ? 1u : 0u;
  }
}

// ── Kernel: card pages of fixed-width columns (`fast_unpack_fixed_chunk_impl`) ─────────────────────────────────

__global__ void __launch_bounds__(k_block_threads) fixed_pages_kernel(kernel_context ctx)
{
  __shared__ page_context pc;
  __shared__ int32_t code;
  __shared__ unsigned long long detail;
  __shared__ uint32_t scan_scratch[k_warps_per_block];
  __shared__ uint32_t null_rows;
  __shared__ uint32_t out_of_range;
  __shared__ uint32_t missing_mask;
  if (threadIdx.x == 0) {
    load_page(ctx, blockIdx.x, &pc);
    code         = 0;
    detail       = 0u;
    null_rows    = 0u;
    out_of_range = 0u;
    missing_mask = 0u;
  }
  __syncthreads();
  if (pc.skip) { return; }
  device_column const& col     = ctx.columns[pc.column];
  segment_state const& st      = ctx.segment_states[pc.segment];
  device_segment const& ds     = ctx.segments[pc.segment];
  PageDirectoryEntry const& e  = pc.entry;
  if (col.is_string || e.enc_kind == vs::ENC_EMPTY || e.surviving_rows == 0u || e.enc_kind == vs::ENC_RAW_BYPASS) {
    return;
  }
  bool const is_32bit       = col.hw_type != k_type_int64;
  uint32_t const type_bits  = is_32bit ? 32u : 64u;
  bool const has_validity   = (e.flags & vs::FLAG_HAS_VALIDITY_BITMAP) != 0u;
  bool const has_miniblocks = (e.flags & vs::FLAG_HAS_MINIBLOCK_TABLE) != 0u;
  uint32_t const non_null   = e.non_null_survivors;
  uint32_t const rows       = e.surviving_rows;
  uint8_t const mode        = e.vector_width_mode;
  bool const has_dictionary = st.dict_kind == dictionary_fixed;
  uint32_t const bitmap_len = bitmap_bytes_of(rows);
  uint8_t const* validity   = has_validity ? pc.aux + e.aux_bytes - bitmap_len : nullptr;

  // Step 1: the checks of the encoding (thread 0) and of the validity bitmap (block).
  if (threadIdx.x == 0) {
    error_code c = error_code::ok;
    uint64_t d   = 0u;
    switch (e.enc_kind) {
      case vs::ENC_FIXED_PLAIN:
        if (e.bit_width != type_bits) {
          c = error_code::fixed_plain_width;
        } else if (has_dictionary && !ds.desc.dictionary_pages_proven) {
          c = error_code::fixed_plain_dictionary_unproven;
        }
        break;
      case vs::ENC_DICT_BP:
        if (!has_dictionary) { c = error_code::dictionary_missing; }
        break;
      case vs::ENC_DELTA_FOR:
        if (!has_miniblocks) {
          if (e.bit_width > type_bits) { c = error_code::delta_for_width; }
        } else {
          // Miniblocks lie back to back in the vector slot; each one's width and offset is checked.
          uint32_t const count = (non_null + vs::MINIBLOCK_ROWS - 1u) / vs::MINIBLOCK_ROWS;
          uint64_t cursor      = 0u;
          for (uint32_t mb = 0; mb < count && c == error_code::ok; ++mb) {
            uint8_t const* meta   = pc.aux + 16u * mb;
            uint32_t const offset = load_u32(meta + 8);
            uint32_t const width  = meta[12];
            uint32_t const start  = mb * vs::MINIBLOCK_ROWS;
            uint32_t const in_mb  = min(vs::MINIBLOCK_ROWS, non_null - start);
            uint64_t const bytes  = packed_vector_bytes(in_mb, width, mode, false);
            if (width > type_bits || offset != cursor || cursor + bytes > e.vec_bytes) {
              c = error_code::delta_for_miniblock;
              d = mb;
            }
            cursor += bytes;
          }
          if (c == error_code::ok && cursor != e.vec_bytes) { c = error_code::delta_for_miniblock; }
        }
        break;
      default: c = error_code::unsupported_page_encoding; d = e.enc_kind;
    }
    code   = static_cast<int32_t>(c);
    detail = d;
  }
  if (has_validity) {
    uint32_t const valid = block_count_bits(validity, bitmap_len, 0u, rows, scan_scratch);
    if (threadIdx.x == 0 && code == 0 && valid != non_null) { code = static_cast<int32_t>(error_code::validity_popcount); }
  }
  __syncthreads();
  if (code != 0) {
    if (threadIdx.x == 0) { report_error(ctx, static_cast<error_code>(code), pc.column, pc.segment, pc.local_page, detail); }
    return;
  }

  // Step 2: rows in tiles. A valid row takes the next dense value (its rank among the valid rows); a NULL row
  // writes 0 and clears its null-mask bit.
  uint32_t dense_base = 0u;
  for (uint32_t r0 = 0; r0 < rows; r0 += k_block_threads) {
    uint32_t const r  = r0 + threadIdx.x;
    bool const in     = r < rows;
    bool const valid  = in && (!has_validity || bitmap_bit(validity, bitmap_len, r));
    uint32_t tile_valid = 0u;
    uint32_t const rank = block_exclusive_scan<uint32_t>(valid ? 1u : 0u, &tile_valid, scan_scratch);
    uint64_t value      = 0u;
    if (valid) {
      uint32_t const d = dense_base + rank;
      switch (e.enc_kind) {
        case vs::ENC_FIXED_PLAIN: {
          value = lane_value(pc.vec, d, type_bits, mode, !is_32bit);
          if (has_dictionary) {
            if (value >= st.dict_entries) {
              out_of_range = 1u;
              value        = 0u;
            } else {
              value = fixed_entry(st, value, is_32bit);
            }
          }
          break;
        }
        case vs::ENC_DICT_BP: {
          uint64_t const c = lane_value(pc.vec, d, e.bit_width, mode, false);
          if (c >= st.dict_entries) {
            out_of_range = 1u;
          } else {
            value = fixed_entry(st, c, is_32bit);
          }
          break;
        }
        default: {  // ENC_DELTA_FOR: base + lane value, wrapping at the column width
          uint64_t base         = static_cast<uint64_t>(e.min_base);
          uint8_t const* source = pc.vec;
          uint32_t index = d, width = e.bit_width;
          if (has_miniblocks) {
            uint8_t const* meta = pc.aux + 16u * (d / vs::MINIBLOCK_ROWS);
            base                = load_u64(meta);
            source              = pc.vec + load_u32(meta + 8);
            width               = meta[12];
            index               = d % vs::MINIBLOCK_ROWS;
          }
          value = base + lane_value(source, index, width, mode, false);
          if (is_32bit) { value &= 0xFFFFFFFFull; }
          break;
        }
      }
    }
    if (in) { store_value(col.out, pc.out_row0 + r, value); }
    if (col.out.null_mask != nullptr) {
      store_validity_warp(col.out.null_mask, in, pc.out_row0 + r, valid);
    } else if (in && !valid) {
      missing_mask = 1u;
    }
    if (in && !valid) { atomicAdd(&null_rows, 1u); }
    dense_base += tile_valid;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    if (out_of_range) {
      report_error(ctx, error_code::dictionary_code_out_of_range, pc.column, pc.segment, pc.local_page, 0u);
    } else if (missing_mask) {
      report_error(ctx, error_code::null_without_mask, pc.column, pc.segment, pc.local_page, 0u);
    }
    if (null_rows > 0u) { atomicAdd(&ctx.column_results[pc.column].null_count, null_rows); }
  }
}

// ── Kernel: card pages of string columns (`fast_unpack_string_chunk_impl`, flat path) ───────────────────────────

/// pass 0: lengths into the offsets slots, null masks, page characters; pass 1: copy the characters.
__global__ void __launch_bounds__(k_block_threads) string_pages_kernel(kernel_context ctx, uint32_t pass)
{
  __shared__ page_context pc;
  __shared__ int32_t code;
  __shared__ unsigned long long detail;
  __shared__ uint32_t declared;
  __shared__ uint32_t scan_scratch[k_warps_per_block];
  __shared__ unsigned long long sum_scratch[k_warps_per_block];
  __shared__ uint32_t null_rows;
  __shared__ uint32_t flags;  // bit 0 code out of range, bit 1 length too large, bit 2 NULL without mask
  __shared__ length_group groups[k_max_length_groups];
  if (threadIdx.x == 0) {
    load_page(ctx, blockIdx.x, &pc);
    code      = 0;
    detail    = 0u;
    declared  = 0u;
    null_rows = 0u;
    flags     = 0u;
  }
  __syncthreads();
  if (pc.skip) { return; }
  device_column const& col    = ctx.columns[pc.column];
  segment_state const& st     = ctx.segment_states[pc.segment];
  PageDirectoryEntry const& e = pc.entry;
  if (!col.is_string || e.enc_kind == vs::ENC_EMPTY || e.surviving_rows == 0u || e.enc_kind == vs::ENC_RAW_BYPASS) {
    return;
  }
  bool const has_validity     = (e.flags & vs::FLAG_HAS_VALIDITY_BITMAP) != 0u;
  bool const packed_lengths   = (e.flags & vs::FLAG_PACKED_STR_LENGTHS) != 0u;
  uint32_t const non_null     = e.non_null_survivors;
  uint32_t const rows         = e.surviving_rows;
  uint8_t const mode          = e.vector_width_mode;
  uint32_t const bitmap_len   = bitmap_bytes_of(rows);
  uint8_t const* validity     = has_validity ? pc.aux + e.aux_bytes - bitmap_len : nullptr;
  uint32_t const prefix_bytes = e.aux_bytes - (has_validity ? bitmap_len : 0u);
  bool const string_dictionary =
    st.dict_kind == dictionary_string_offsets || st.dict_kind == dictionary_string_table;
  bool const grouped = e.enc_kind == vs::ENC_SNAPPY_STR || (e.enc_kind == vs::ENC_STR_STREAM && packed_lengths);

  // Step 1: the checks before any length is read (thread 0), and the validity popcount (block).
  if (threadIdx.x == 0) {
    error_code c = error_code::ok;
    switch (e.enc_kind) {
      case vs::ENC_STR_STREAM:
        if (packed_lengths) { c = parse_length_groups(pc.aux, prefix_bytes / 4u, non_null, groups); }
        break;
      case vs::ENC_SNAPPY_STR: {
        uint32_t length = 0u;
        if (snappy_preamble(pc.vec, e.vec_bytes, &length) == 0u) {
          c = error_code::snappy_string;
        } else {
          declared = length;
          c        = parse_length_groups(pc.aux, e.aux_bytes / 4u, non_null, groups);
        }
        break;
      }
      case vs::ENC_DICT_BP:
        if (!string_dictionary) { c = error_code::dictionary_missing; }
        break;
      case vs::ENC_FIXED_PLAIN:
        if (!string_dictionary) {
          c = error_code::dictionary_missing;
        } else if (e.bit_width != 64u) {
          c = error_code::fixed_plain_width;
        }
        break;
      default: c = error_code::unsupported_page_encoding; detail = e.enc_kind;
    }
    code = static_cast<int32_t>(c);
  }
  if (has_validity) {
    uint32_t const valid = block_count_bits(validity, bitmap_len, 0u, rows, scan_scratch);
    if (threadIdx.x == 0 && code == 0 && valid != non_null) { code = static_cast<int32_t>(error_code::validity_popcount); }
  }
  __syncthreads();
  if (code != 0) {
    if (threadIdx.x == 0) { report_error(ctx, static_cast<error_code>(code), pc.column, pc.segment, pc.local_page, detail); }
    return;
  }

  // Step 2 (characters): the page's characters start at offsets[out_row0]. The vector slot of a stream page holds
  // exactly the page's characters in row order (NULL rows have none), so it is one copy; a Snappy page decompresses
  // straight there. Dictionary pages copy entry by entry in the tile loop below.
  int32_t* offsets = col.out.offsets;
  if (pass == 1u) {
    uint64_t const start = static_cast<uint64_t>(offsets[pc.out_row0]);
    if (e.enc_kind == vs::ENC_STR_STREAM) {
      if (start + e.vec_bytes > col.out.chars_capacity) {
        if (threadIdx.x == 0) { report_error(ctx, error_code::chars_capacity, pc.column, pc.segment, pc.local_page, start); }
        return;
      }
      copy_bytes_block(col.out.chars + start, pc.vec, e.vec_bytes);
      return;
    }
    if (e.enc_kind == vs::ENC_SNAPPY_STR) {
      if (start + declared > col.out.chars_capacity) {
        if (threadIdx.x == 0) { report_error(ctx, error_code::chars_capacity, pc.column, pc.segment, pc.local_page, start); }
        return;
      }
      if (threadIdx.x < 32u) {
        uint32_t length = 0u;
        int32_t const status = warp_snappy_decompress(pc.vec, e.vec_bytes, col.out.chars + start, declared, &length);
        if (threadIdx.x == 0 && status != snappy_ok) {
          report_error(ctx, error_code::snappy_string, pc.column, pc.segment, pc.local_page, status);
        }
      }
      return;
    }
  }

  // Step 3: rows in tiles: each valid row's length (pass 0) or characters (pass 1, dictionary pages).
  unsigned long long page_chars = 0u;
  uint32_t dense_base           = 0u;
  for (uint32_t r0 = 0; r0 < rows; r0 += k_block_threads) {
    uint32_t const r    = r0 + threadIdx.x;
    bool const in       = r < rows;
    bool const valid    = in && (!has_validity || bitmap_bit(validity, bitmap_len, r));
    uint32_t tile_valid = 0u;
    uint32_t const rank = block_exclusive_scan<uint32_t>(valid ? 1u : 0u, &tile_valid, scan_scratch);
    uint32_t length     = 0u;
    uint8_t const* from = nullptr;
    if (valid) {
      uint32_t const d = dense_base + rank;
      if (e.enc_kind == vs::ENC_STR_STREAM && !packed_lengths) {
        length = load_u32(pc.aux + 4u * static_cast<uint64_t>(d));
      } else if (grouped) {
        if (!length_at(pc.aux, groups, d, &length)) { atomicOr(&flags, 2u); }
      } else {
        uint64_t const c = e.enc_kind == vs::ENC_FIXED_PLAIN ? lane_value(pc.vec, d, 64u, mode, true)
                                                             : lane_value(pc.vec, d, e.bit_width, mode, false);
        if (c >= st.dict_entries) {
          atomicOr(&flags, 1u);
        } else {
          string_entry(st, static_cast<uint32_t>(c), &from, &length);
        }
      }
    }
    if (pass == 0u) {
      if (in) {
        if (length > 0x7FFFFFFFu) { atomicOr(&flags, 2u); }
        // Lengths go where the end offsets will be; the offsets kernel turns them into offsets.
        offsets[pc.out_row0 + r + 1u] = static_cast<int32_t>(length);
      }
      if (col.out.null_mask != nullptr) {
        store_validity_warp(col.out.null_mask, in, pc.out_row0 + r, valid);
      } else if (in && !valid) {
        atomicOr(&flags, 4u);
      }
      if (in && !valid) { atomicAdd(&null_rows, 1u); }
      page_chars += block_sum<unsigned long long>(length, sum_scratch);
    } else if (from != nullptr && length > 0u) {
      uint64_t const start = static_cast<uint64_t>(offsets[pc.out_row0 + r]);
      if (start + length > col.out.chars_capacity) {
        atomicOr(&flags, 8u);
      } else {
        copy_bytes_unaligned(col.out.chars + start, from, length);
      }
    }
    dense_base += tile_valid;
  }
  __syncthreads();
  if (threadIdx.x != 0) { return; }
  if (flags & 1u) {
    report_error(ctx, error_code::dictionary_code_out_of_range, pc.column, pc.segment, pc.local_page, 0u);
  } else if (flags & 2u) {
    report_error(ctx, error_code::string_lengths, pc.column, pc.segment, pc.local_page, 1u);
  } else if (flags & 4u) {
    report_error(ctx, error_code::null_without_mask, pc.column, pc.segment, pc.local_page, 0u);
  } else if (flags & 8u) {
    report_error(ctx, error_code::chars_capacity, pc.column, pc.segment, pc.local_page, 0u);
  }
  if (pass != 0u) { return; }
  // Both length encodings describe exactly the page's string bytes (the vector slot, or the Snappy stream's length).
  if (e.enc_kind == vs::ENC_STR_STREAM && page_chars != e.vec_bytes) {
    report_error(ctx, error_code::string_lengths, pc.column, pc.segment, pc.local_page, 2u);
  } else if (e.enc_kind == vs::ENC_SNAPPY_STR && page_chars != declared) {
    report_error(ctx, error_code::string_lengths, pc.column, pc.segment, pc.local_page, 3u);
  }
  ctx.page_chars[blockIdx.x] = page_chars;
  if (null_rows > 0u) { atomicAdd(&ctx.column_results[pc.column].null_count, null_rows); }
}

// ── Kernel: raw-bypass pages (`decode_lazy_raw_fixed_page_direct`, `decode_lazy_raw_string_page_direct`) ─────────

/// How the dense (non-NULL) values of a raw page are produced.
enum raw_producer : uint32_t {
  produce_nothing       = 0,  // every row is NULL
  produce_plain_fixed   = 1,  // PLAIN INT32 / INT64
  produce_plain_boolean = 2,  // PLAIN BOOLEAN: one bit per value
  produce_hybrid        = 3,  // RLE/bit-packed hybrid: BOOLEAN RLE or dictionary codes
  produce_delta         = 4,  // DELTA_BINARY_PACKED INT32 / INT64
  produce_plain_strings = 5,  // PLAIN BYTE_ARRAY: 4-byte length + bytes, walked in order
  produce_dlba          = 6,  // DELTA_LENGTH_BYTE_ARRAY: lengths, then all bytes
};

/// The shared state of one raw page.
struct raw_page_state {
  uint8_t const* body;      // decompressed page (shared staging) or the stored bytes
  uint64_t body_size;
  uint8_t const* values;    // the values section
  uint64_t values_size;
  uint64_t code_rows;       // kept-dictionary path: rows up to the last survivor
  uint64_t strings_pos;     // PLAIN strings: next length field
  uint64_t lengths_bytes;   // DLBA: where the string bytes start
  uint64_t length_carry;    // DLBA: characters of the strings before the tile
  uint32_t non_null;
  uint32_t has_nulls;
  uint32_t all_survive;
  uint32_t producer;
  uint32_t dictionary;      // values are dictionary codes
  uint32_t kept_dictionary; // decode codes only up to the last survivor and check only kept ones
  int32_t code;
  uint32_t reserved;
  unsigned long long detail;
};

/// pass 0: fixed-width columns; pass 1: string lengths; pass 2: string characters.
__global__ void __launch_bounds__(k_block_threads) raw_pages_kernel(kernel_context ctx, uint32_t pass)
{
  extern __shared__ __align__(16) uint8_t dynamic_shared[];
  __shared__ page_context pc;
  __shared__ raw_page_state rs;
  __shared__ rle_cursor hybrid;
  __shared__ delta_cursor delta;
  __shared__ uint32_t scan_scratch[k_warps_per_block];
  __shared__ unsigned long long wide_scratch[k_warps_per_block];
  __shared__ uint32_t null_rows;
  __shared__ uint32_t flags;  // bit 0 code out of range, bit 1 NULL without mask, bit 2 string past the page, bit 3 chars capacity, bit 4 length too large
  __shared__ uint32_t last_kept;
  __shared__ raw_page_cache cached;
  __shared__ uint64_t cache_offset;
  __shared__ uint32_t cache_compacted;
  __shared__ uint32_t cache_overflow;
  __shared__ uint32_t cache_body_ok;

  uint8_t* staging            = dynamic_shared;
  uint32_t* validity_words    = reinterpret_cast<uint32_t*>(dynamic_shared + ctx.staging_bytes);
  uint8_t* table              = reinterpret_cast<uint8_t*>(validity_words + k_max_raw_page_rows / 32u);
  rle_run* runs               = reinterpret_cast<rle_run*>(table);
  delta_miniblock* miniblocks = reinterpret_cast<delta_miniblock*>(table);
  uint64_t* tile_values       = reinterpret_cast<uint64_t*>(table + k_table_capacity * sizeof(delta_miniblock));
  uint64_t* tile_starts       = tile_values + k_block_threads;

  if (threadIdx.x == 0) {
    load_page(ctx, blockIdx.x, &pc);
    rs.code         = 0;
    rs.detail       = 0u;
    null_rows       = 0u;
    flags           = 0u;
    last_kept       = 0u;
    cached          = raw_page_cache{0u, 0u, raw_cache_none};
    cache_offset    = 0u;
    cache_compacted = 0u;
    cache_overflow  = 0u;
    cache_body_ok   = 0u;
    if (!pc.skip && pass == 2u) { cached = ctx.raw_caches[blockIdx.x]; }
  }
  __syncthreads();
  if (pc.skip) { return; }
  device_column const& col    = ctx.columns[pc.column];
  device_segment const& ds    = ctx.segments[pc.segment];
  segment_state const& st     = ctx.segment_states[pc.segment];
  PageDirectoryEntry const& e = pc.entry;
  bool const string_pass      = pass != 0u;
  if (e.enc_kind != vs::ENC_RAW_BYPASS || e.surviving_rows == 0u || (col.is_string != 0) != string_pass) { return; }

  // Fast path (pass 2): non-dictionary raw-bypass string pages compacted their surviving characters in pass 1,
  // avoiding a second Snappy decompression, RLE level decode, and serial length scan.
  if (pass == 2u && cached.mode == raw_cache_compacted_chars) {
    if (cached.size > 0u) {
      uint64_t const start = static_cast<uint64_t>(col.out.offsets[pc.out_row0]);
      if (start + cached.size > col.out.chars_capacity) {
        if (threadIdx.x == 0) {
          report_error(ctx, error_code::chars_capacity, pc.column, pc.segment, pc.local_page, 0u);
        }
        return;
      }
      copy_bytes_block(col.out.chars + start, ctx.raw_cache + cached.offset, cached.size);
    }
    return;
  }
  uint32_t const page_rows = e.page_rows;
  uint8_t const type       = col.hw_type;
  auto set_error           = [&](error_code c, uint64_t d) {
    if (rs.code == 0) {
      rs.code   = static_cast<int32_t>(c);
      rs.detail = d;
    }
  };

  // Step 1: the synthesized page header, the survivor bitmap covering the page, the row limit.
  if (threadIdx.x == 0) {
    if (ds.desc.single_v1_encoding < 0) {
      set_error(error_code::raw_page_header_unavailable, 0u);
    } else if (static_cast<uint64_t>(e.first_row) + page_rows > ds.desc.bitmap_rows) {
      set_error(error_code::raw_page_survivors, 1u);
    } else if (page_rows > k_max_raw_page_rows) {
      set_error(error_code::raw_page_too_many_rows, page_rows);
    }
    rs.all_survive = ((e.flags & vs::FLAG_ALL_SURVIVE) != 0u && e.surviving_rows == page_rows) ? 1u : 0u;
  }
  __syncthreads();
  if (rs.code == 0 && !rs.all_survive && (pass != 2u || cached.mode == raw_cache_none)) {
    // Unless every row survives, the bitmap picks the rows written, so it must keep exactly surviving_rows of them.
    uint32_t const kept = block_count_bits(pc.bitmap, pc.bitmap_bytes, e.first_row, page_rows, scan_scratch);
    if (threadIdx.x == 0 && kept != e.surviving_rows) { set_error(error_code::raw_page_survivors, 2u); }
  }
  __syncthreads();

  // Step 2: the page body, reused from the pass-1 workspace cache when available, or Snappy-decompressed into
  // shared staging when the chunk codec is SNAPPY (a DATA_PAGE V1 compresses its levels and values together).
  if (rs.code == 0) {
    if (pass == 2u && cached.mode == raw_cache_decompressed_body) {
      if (threadIdx.x == 0) {
        rs.body      = ctx.raw_cache + cached.offset;
        rs.body_size = cached.size;
      }
    } else if (ds.desc.codec == k_codec_snappy) {
      if (threadIdx.x < 32u) {
        uint32_t length = 0u;
        int32_t const status = warp_snappy_decompress(pc.vec, e.vec_bytes, staging, ctx.staging_bytes, &length);
        if (threadIdx.x == 0) {
          if (status == snappy_too_large) {
            set_error(error_code::raw_page_too_large, length);
          } else if (status != snappy_ok) {
            set_error(error_code::raw_page_snappy, 0u);
          }
          rs.body      = staging;
          rs.body_size = length;
        }
      }
    } else if (threadIdx.x == 0) {
      rs.body      = pc.vec;
      rs.body_size = e.vec_bytes;
    }
  }
  __syncthreads();

  // Step 3: definition levels (nullable chunks): a 4-byte length, then RLE/bit-packed levels of width 1; a row is
  // valid when its level is not 0 (`split_raw_page_levels_and_values_uninit`).
  uint64_t values_offset = 0u;
  if (threadIdx.x == 0) {
    rs.has_nulls = 0u;
    rs.non_null  = page_rows;
  }
  bool levels = false;
  if (rs.code == 0 && ds.desc.is_nullable) {
    if (rs.body_size < 4u) {
      if (threadIdx.x == 0) { set_error(error_code::raw_page_levels, 1u); }
    } else {
      uint32_t const level_bytes = load_u32(rs.body);
      if (level_bytes > rs.body_size - 4u) {
        if (threadIdx.x == 0) { set_error(error_code::raw_page_levels, 2u); }
      } else {
        values_offset = 4u + level_bytes;
        levels        = level_bytes > 0u && page_rows > 0u;
        if (levels && threadIdx.x == 0) { rle_start(&hybrid, rs.body + 4u, level_bytes, 1u); }
      }
    }
  }
  __syncthreads();
  if (levels && rs.code == 0) {
    uint32_t valid_rows = 0u;
    for (uint32_t r0 = 0; r0 < page_rows; r0 += k_block_threads) {
      uint32_t const end = min(r0 + k_block_threads, page_rows);
      if (threadIdx.x == 0) { rle_fill(&hybrid, runs, r0, end); }
      __syncthreads();
      if (hybrid.failed) { break; }
      uint32_t const r   = r0 + threadIdx.x;
      bool const valid   = r < end && rle_value(hybrid, runs, r) != 0u;
      uint32_t const bits = __ballot_sync(k_full_warp, valid);
      if ((threadIdx.x & 31u) == 0u) { validity_words[r >> 5] = bits; }
      valid_rows += valid ? 1u : 0u;
      __syncthreads();
    }
    uint32_t const total_valid = block_sum<uint32_t>(valid_rows, scan_scratch);
    if (threadIdx.x == 0) {
      if (hybrid.failed) {
        set_error(error_code::raw_page_levels, 3u);
      } else {
        rs.non_null  = total_valid;
        rs.has_nulls = total_valid != page_rows ? 1u : 0u;
      }
    }
  }
  __syncthreads();

  // Step 4: the values section and how its dense values are produced (`decode_fixed_page_values`,
  // `decode_kept_dictionary_values`, `locate_page_strings` and their checks).
  if (threadIdx.x == 0 && rs.code == 0) {
    rs.values          = rs.body + values_offset;
    rs.values_size     = rs.body_size - values_offset;
    rs.producer        = produce_nothing;
    rs.dictionary      = 0u;
    rs.kept_dictionary = 0u;
    rs.strings_pos     = 0u;
    rs.length_carry    = 0u;
    int32_t const encoding = ds.desc.single_v1_encoding;
    bool const dictionary  = encoding == k_encoding_rle_dictionary || encoding == k_encoding_plain_dictionary;
    uint32_t const nn      = rs.non_null;
    uint8_t const* v       = rs.values;
    uint64_t const vsz     = rs.values_size;
    // A dictionary-coded section opens with the code width byte, then hybrid runs.
    auto start_codes = [&]() {
      if (vsz == 0u || v[0] > 32u) {
        set_error(error_code::raw_page_values, 1u);
        return;
      }
      rle_start(&hybrid, v + 1u, vsz - 1u, v[0]);
      rs.producer   = produce_hybrid;
      rs.dictionary = 1u;
    };
    if (!string_pass && type != k_type_boolean && dictionary && !rs.has_nulls && !rs.all_survive) {
      // A NULL-free dictionary page that loses rows: codes up to the last survivor, only kept codes checked.
      rs.kept_dictionary = 1u;
      start_codes();
    } else if (nn == 0u) {
      rs.producer = produce_nothing;  // every row NULL: the host reads no value either
    } else if (!string_pass && type == k_type_boolean) {
      if (encoding == k_encoding_plain) {
        if (vsz < (static_cast<uint64_t>(nn) + 7u) / 8u) { set_error(error_code::raw_page_values, 2u); }
        rs.producer = produce_plain_boolean;
      } else if (encoding == k_encoding_rle) {
        uint32_t const run_bytes = vsz >= 4u ? load_u32(v) : 0u;
        if (vsz < 4u || run_bytes > vsz - 4u) {
          set_error(error_code::raw_page_values, 3u);
        } else {
          rle_start(&hybrid, v + 4u, run_bytes, 1u);
          rs.producer = produce_hybrid;
        }
      } else {
        set_error(error_code::raw_page_unsupported_encoding, static_cast<uint64_t>(encoding));
      }
    } else if (!string_pass) {
      uint64_t const width = type == k_type_int64 ? 8u : 4u;
      if (encoding == k_encoding_plain) {
        if (vsz < static_cast<uint64_t>(nn) * width) { set_error(error_code::raw_page_values, 4u); }
        rs.producer = produce_plain_fixed;
      } else if (encoding == k_encoding_delta_binary_packed) {
        delta_start(&delta, v, vsz, type != k_type_int64, nn, true);
        if (delta.failed) { set_error(error_code::raw_page_values, 5u); }
        rs.producer = produce_delta;
      } else if (dictionary) {
        start_codes();
      } else {
        set_error(error_code::raw_page_unsupported_encoding, static_cast<uint64_t>(encoding));
      }
    } else {
      if (dictionary) {
        if (st.dict_kind != dictionary_string_offsets && st.dict_kind != dictionary_string_table) {
          set_error(error_code::raw_page_values, 6u);  // the host has no string dictionary to look codes up in
        } else if (st.dict_entries == 0u) {
          set_error(error_code::raw_page_values, 6u);
        } else {
          start_codes();
        }
      } else if (encoding == k_encoding_delta_length_byte_array) {
        // A walk of the whole length stream finds where the string bytes start (the host's `consumed`).
        delta_start(&delta, v, vsz, true, nn, true);
        delta_cursor walk = delta;
        delta_fill(&walk, nullptr, 0u, nn, false);
        if (delta.failed || walk.failed) {
          set_error(error_code::raw_page_values, 7u);
        } else {
          rs.lengths_bytes = walk.pos;
          rs.producer      = produce_dlba;
        }
      } else if (encoding == k_encoding_plain) {
        rs.producer = produce_plain_strings;
      } else {
        set_error(error_code::raw_page_unsupported_encoding, static_cast<uint64_t>(encoding));
      }
    }
  }
  __syncthreads();
  if (rs.code != 0) {
    if (threadIdx.x == 0) { report_error(ctx, static_cast<error_code>(rs.code), pc.column, pc.segment, pc.local_page, rs.detail); }
    return;
  }

  // Step 5 (kept-dictionary path): codes are needed only up to the last surviving row.
  if (rs.kept_dictionary) {
    uint32_t last = 0u;
    for (uint32_t r = threadIdx.x; r < page_rows; r += k_block_threads) {
      if (bitmap_bit(pc.bitmap, pc.bitmap_bytes, static_cast<uint64_t>(e.first_row) + r)) { last = r + 1u; }
    }
    atomicMax(&last_kept, last);
    __syncthreads();
    if (threadIdx.x == 0) { rs.code_rows = last_kept; }
    __syncthreads();
  }

  // Step 5b (pass 1): reserve a workspace cache slice for non-dictionary raw-bypass string pages (PLAIN/DLBA) so
  // pass 2 copies contiguous surviving characters in one block burst instead of repeating decompression and parsing.
  if (pass == 1u && !rs.dictionary && rs.producer != produce_nothing && rs.values_size > 0u &&
      ctx.raw_cache_capacity > 0u) {
    if (threadIdx.x == 0) {
      uint64_t const reserve = (rs.values_size + 15ull) & ~15ull;
      if (reserve <= ctx.raw_cache_capacity) {
        unsigned long long const at = atomicAdd(ctx.raw_cache_used, reserve);
        if (at + reserve <= ctx.raw_cache_capacity) {
          cache_offset    = static_cast<uint64_t>(at);
          cache_compacted = 1u;
        }
      }
    }
    __syncthreads();
  }

  // Step 6: rows in tiles. Each tile asks the producer for the dense values of its valid rows (all of them, so every
  // value the host decodes is decoded and checked here too), then writes its surviving rows.
  uint64_t const out_row0 = pc.out_row0;
  uint32_t dense_base     = 0u;
  uint32_t out_base       = 0u;
  unsigned long long page_chars = 0u;
  bool const is_32bit     = type != k_type_int64;
  for (uint32_t r0 = 0; r0 < page_rows; r0 += k_block_threads) {
    if (rs.kept_dictionary && r0 >= rs.code_rows) { break; }
    uint32_t const r = r0 + threadIdx.x;
    bool const in    = r < page_rows;
    bool const valid = in && (!rs.has_nulls || ((validity_words[r >> 5] >> (r & 31u)) & 1u));
    bool const keep  = in && (rs.all_survive || bitmap_bit(pc.bitmap, pc.bitmap_bytes, static_cast<uint64_t>(e.first_row) + r));
    // One scan counts both: valid rows in the low half, kept rows in the high half.
    unsigned long long tile_counts = 0u;
    unsigned long long const ranks = block_exclusive_scan<unsigned long long>(
      (valid ? 1ull : 0ull) | (keep ? (1ull << 32) : 0ull), &tile_counts, wide_scratch);
    uint32_t const dense_rank = static_cast<uint32_t>(ranks & 0xFFFFFFFFull);
    uint32_t const out_rank   = static_cast<uint32_t>(ranks >> 32);
    uint32_t const tile_valid = static_cast<uint32_t>(tile_counts & 0xFFFFFFFFull);
    uint32_t const tile_kept  = static_cast<uint32_t>(tile_counts >> 32);
    uint32_t const need       = rs.kept_dictionary ? min(k_block_threads, static_cast<uint32_t>(rs.code_rows) - r0) : tile_valid;
    uint64_t const d0         = dense_base;

    // Step 6a: produce dense values [d0, d0 + need) into tile_values (and string starts into tile_starts).
    switch (rs.producer) {
      case produce_plain_fixed:
        if (threadIdx.x < need) {
          uint64_t const d = d0 + threadIdx.x;
          tile_values[threadIdx.x] = is_32bit ? load_u32(rs.values + 4u * d) : load_u64(rs.values + 8u * d);
        }
        break;
      case produce_plain_boolean:
        if (threadIdx.x < need) { tile_values[threadIdx.x] = bitmap_bit(rs.values, rs.values_size, d0 + threadIdx.x); }
        break;
      case produce_hybrid:
        if (threadIdx.x == 0 && need > 0u) {
          rle_fill(&hybrid, runs, d0, d0 + need);
          if (hybrid.failed) { set_error(error_code::raw_page_values, 8u); }
        }
        __syncthreads();
        if (rs.code == 0 && threadIdx.x < need) { tile_values[threadIdx.x] = rle_value(hybrid, runs, d0 + threadIdx.x); }
        break;
      case produce_delta:
      case produce_dlba: {
        if (threadIdx.x == 0 && need > 0u) {
          delta_fill(&delta, miniblocks, d0, d0 + need, true);
          if (delta.failed) { set_error(error_code::raw_page_values, 9u); }
        }
        __syncthreads();
        uint64_t const term = (rs.code == 0 && threadIdx.x < need) ? delta_term(delta, miniblocks, d0 + threadIdx.x) : 0u;
        unsigned long long tile_sum = 0u;
        unsigned long long const before = block_exclusive_scan<unsigned long long>(term, &tile_sum, wide_scratch);
        uint64_t value = delta.carry + before + term;
        if (delta.narrow) { value &= 0xFFFFFFFFull; }
        if (threadIdx.x < need) { tile_values[threadIdx.x] = value; }
        __syncthreads();
        if (threadIdx.x == 0) { delta.carry += tile_sum; }
        if (rs.producer == produce_dlba) {
          // String d starts after the lengths section and the strings before it.
          uint64_t const length = threadIdx.x < need ? value : 0u;
          unsigned long long length_sum = 0u;
          unsigned long long const prior = block_exclusive_scan<unsigned long long>(length, &length_sum, wide_scratch);
          if (threadIdx.x < need) { tile_starts[threadIdx.x] = rs.lengths_bytes + rs.length_carry + prior; }
          __syncthreads();
          if (threadIdx.x == 0) { rs.length_carry += length_sum; }
        }
        break;
      }
      case produce_plain_strings:
        if (threadIdx.x == 0) {
          for (uint32_t t = 0; t < need; ++t) {
            if (rs.values_size - rs.strings_pos < 4u) {
              set_error(error_code::raw_page_values, 10u);
              break;
            }
            uint32_t const length = load_u32(rs.values + rs.strings_pos);
            rs.strings_pos += 4u;
            if (length > rs.values_size - rs.strings_pos) {
              set_error(error_code::raw_page_values, 11u);
              break;
            }
            tile_starts[t] = rs.strings_pos;
            tile_values[t] = length;
            rs.strings_pos += length;
          }
        }
        break;
      default: break;
    }
    __syncthreads();
    if (rs.code != 0) { break; }

    // Step 6b: dictionary codes. Fixed-width pages check every code they decoded (the host gathers them all), except
    // on the kept-dictionary path, which checks only the kept rows' codes, like the host.
    if (rs.dictionary && !string_pass && !rs.kept_dictionary && threadIdx.x < need) {
      if (tile_values[threadIdx.x] >= st.dict_entries) { atomicOr(&flags, 1u); }
    }

    // Step 6c: the surviving rows.
    uint64_t const out_row = out_row0 + out_base + out_rank;
    uint32_t const slot    = rs.kept_dictionary ? r - r0 : dense_rank;
    if (!string_pass) {
      if (in && keep) {
        uint64_t value = 0u;
        if (valid && rs.producer != produce_nothing) {
          value = tile_values[slot];
          if (rs.dictionary) {
            if (value >= st.dict_entries) {
              atomicOr(&flags, 1u);
              value = 0u;
            } else {
              value = fixed_entry(st, value, is_32bit);
            }
          }
        }
        store_value(col.out, out_row, value);
      }
    } else {
      uint8_t const* from = nullptr;
      uint64_t length     = 0u;
      if (in && keep && valid && rs.producer != produce_nothing) {
        if (rs.dictionary) {
          uint64_t const c = tile_values[slot];
          if (c >= st.dict_entries) {
            atomicOr(&flags, 1u);
          } else {
            uint32_t entry_length = 0u;
            string_entry(st, static_cast<uint32_t>(c), &from, &entry_length);
            length = entry_length;
          }
        } else {
          uint64_t const start = tile_starts[slot];
          length               = tile_values[slot];
          if (start + length > rs.values_size) {
            atomicOr(&flags, 4u);
          } else {
            from = rs.values + start;
          }
        }
      }
      if (pass == 1u) {
        if (in && keep) {
          if (length > 0x7FFFFFFFull) { atomicOr(&flags, 16u); }
          col.out.offsets[out_row + 1u] = static_cast<int32_t>(length);
        }
        unsigned long long tile_chars = 0u;
        unsigned long long const before_chars =
          block_exclusive_scan<unsigned long long>(in && keep ? length : 0u, &tile_chars, wide_scratch);
        if (cache_compacted && from != nullptr && length > 0u) {
          uint64_t const local_dst = page_chars + before_chars;
          if (local_dst + length <= rs.values_size) {
            copy_bytes_unaligned(ctx.raw_cache + cache_offset + local_dst, from, length);
          } else {
            atomicOr(&cache_overflow, 1u);
          }
        }
        page_chars += tile_chars;
      } else if (from != nullptr && length > 0u) {
        uint64_t const start = static_cast<uint64_t>(col.out.offsets[out_row]);
        if (start + length > col.out.chars_capacity) {
          atomicOr(&flags, 8u);
        } else {
          copy_bytes_unaligned(col.out.chars + start, from, length);
        }
      }
    }
    if (pass != 2u) {
      if (col.out.null_mask != nullptr) {
        store_validity_warp(col.out.null_mask, in && keep, out_row, valid);
      } else if (in && keep && !valid) {
        atomicOr(&flags, 2u);
      }
      if (in && keep && !valid) { atomicAdd(&null_rows, 1u); }
    }
    dense_base += rs.kept_dictionary ? need : tile_valid;
    out_base += tile_kept;
    __syncthreads();
  }
  __syncthreads();
  // Publish the pass-1 cache entry so pass 2 avoids repeating Snappy decompression or serial string parsing.
  if (pass == 1u) {
    bool const dlba_bad = (rs.producer == produce_dlba && rs.length_carry > rs.values_size - rs.lengths_bytes);
    bool const page_ok  = (rs.code == 0 && flags == 0u && !dlba_bad);
    if (page_ok) {
      if (page_chars == 0u) {
        if (threadIdx.x == 0) { ctx.raw_caches[blockIdx.x] = raw_page_cache{0u, 0u, raw_cache_compacted_chars}; }
      } else if (cache_compacted && cache_overflow == 0u && page_chars <= rs.values_size) {
        if (threadIdx.x == 0) {
          ctx.raw_caches[blockIdx.x] =
            raw_page_cache{cache_offset, static_cast<uint32_t>(page_chars), raw_cache_compacted_chars};
        }
      } else if (rs.dictionary && ds.desc.codec == k_codec_snappy && rs.body_size > 0u && ctx.raw_cache_capacity > 0u) {
        if (threadIdx.x == 0) {
          uint64_t const reserve = (rs.body_size + 15ull) & ~15ull;
          if (reserve <= ctx.raw_cache_capacity) {
            unsigned long long const at = atomicAdd(ctx.raw_cache_used, reserve);
            if (at + reserve <= ctx.raw_cache_capacity) {
              cache_offset  = static_cast<uint64_t>(at);
              cache_body_ok = 1u;
            }
          }
        }
        __syncthreads();
        if (cache_body_ok) {
          copy_bytes_block(ctx.raw_cache + cache_offset, staging, rs.body_size);
          __syncthreads();
          if (threadIdx.x == 0) {
            ctx.raw_caches[blockIdx.x] =
              raw_page_cache{cache_offset, static_cast<uint32_t>(rs.body_size), raw_cache_decompressed_body};
          }
        }
      }
    }
  }
  if (threadIdx.x != 0) { return; }
  if (rs.code != 0) {
    report_error(ctx, static_cast<error_code>(rs.code), pc.column, pc.segment, pc.local_page, rs.detail);
    return;
  }
  if (flags & 1u) {
    report_error(ctx, error_code::dictionary_code_out_of_range, pc.column, pc.segment, pc.local_page, 0u);
  } else if (flags & 4u) {
    report_error(ctx, error_code::raw_page_values, pc.column, pc.segment, pc.local_page, 12u);
  } else if (flags & 2u) {
    report_error(ctx, error_code::null_without_mask, pc.column, pc.segment, pc.local_page, 0u);
  } else if (flags & 8u) {
    report_error(ctx, error_code::chars_capacity, pc.column, pc.segment, pc.local_page, 0u);
  } else if (flags & 16u) {
    report_error(ctx, error_code::string_lengths, pc.column, pc.segment, pc.local_page, 4u);
  }
  if (pass == 1u) {
    // DLBA: all of the page's strings must lie inside the values section (`locate_page_strings`).
    if (rs.producer == produce_dlba && rs.length_carry > rs.values_size - rs.lengths_bytes) {
      report_error(ctx, error_code::raw_page_values, pc.column, pc.segment, pc.local_page, 13u);
    }
    ctx.page_chars[blockIdx.x] = page_chars;
  }
  if (pass != 2u && null_rows > 0u) { atomicAdd(&ctx.column_results[pc.column].null_count, null_rows); }
}

// ── Kernels: string offsets ─────────────────────────────────────────────────────────────────────────────────────

/// One block per string column: characters before each of its pages and the column's character end.
__global__ void __launch_bounds__(k_block_threads) string_bases_kernel(kernel_context ctx)
{
  __shared__ unsigned long long scan_scratch[k_warps_per_block];
  __shared__ unsigned long long base;
  uint32_t const c          = blockIdx.x;
  device_column const& col  = ctx.columns[c];
  if (!col.is_string || !ctx.column_states[c].valid || already_failed(ctx)) { return; }
  if (threadIdx.x == 0) {
    if (col.out.continue_offsets) {
      int32_t const before = col.out.offsets[col.out.row_base];
      base                 = before < 0 ? 0u : static_cast<unsigned long long>(before);
      if (before < 0) { report_error(ctx, error_code::string_offsets_overflow, c, 0u, 0u, 0u); }
    } else {
      col.out.offsets[col.out.row_base] = 0;
      base                              = 0u;
    }
  }
  __syncthreads();
  unsigned long long carry = base;
  for (uint32_t p0 = 0; p0 < col.page_count; p0 += k_block_threads) {
    uint32_t const p              = p0 + threadIdx.x;
    unsigned long long const size = p < col.page_count ? ctx.page_chars[col.first_page + p] : 0u;
    unsigned long long total      = 0u;
    unsigned long long const before = block_exclusive_scan<unsigned long long>(size, &total, scan_scratch);
    if (p < col.page_count) { ctx.page_char_bases[col.first_page + p] = carry + before; }
    carry += total;
  }
  if (threadIdx.x == 0) {
    ctx.column_results[c].char_end = carry;
    ctx.column_states[c].char_base = base;
    if (carry > 0x7FFFFFFFull) { report_error(ctx, error_code::string_offsets_overflow, c, 0u, 0u, carry); }
  }
}

/// One block per string page: the lengths in its offsets slots become end offsets.
__global__ void __launch_bounds__(k_block_threads) string_offsets_kernel(kernel_context ctx)
{
  __shared__ page_context pc;
  __shared__ unsigned long long scan_scratch[k_warps_per_block];
  if (threadIdx.x == 0) { load_page(ctx, blockIdx.x, &pc); }
  __syncthreads();
  if (pc.skip) { return; }
  device_column const& col = ctx.columns[pc.column];
  if (!col.is_string || pc.entry.surviving_rows == 0u || pc.entry.enc_kind == vs::ENC_EMPTY) { return; }
  uint32_t const rows      = pc.entry.surviving_rows;
  unsigned long long carry = ctx.page_char_bases[blockIdx.x];
  for (uint32_t r0 = 0; r0 < rows; r0 += k_block_threads) {
    uint32_t const r = r0 + threadIdx.x;
    int32_t* slot    = col.out.offsets + pc.out_row0 + r + 1u;
    unsigned long long const length = r < rows ? static_cast<unsigned long long>(static_cast<uint32_t>(*slot)) : 0u;
    unsigned long long total        = 0u;
    unsigned long long const before = block_exclusive_scan<unsigned long long>(length, &total, scan_scratch);
    if (r < rows) { *slot = static_cast<int32_t>(carry + before + length); }
    carry += total;
  }
}

// ── Launch helpers ──────────────────────────────────────────────────────────────────────────────────────────────

/// Throw when the last launch failed to start.
inline void check_launch(char const* what)
{
  cudaError_t const status = cudaGetLastError();
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string("Espresso GPU unpack: launching ") + what + " failed: " + cudaGetErrorString(status));
  }
}

/// Copy `count` records of `T` from the host table to the device table through kernel parameters.
template <typename T>
void upload_records(std::byte const* host, uint32_t count, T* device, cudaStream_t stream)
{
  for (uint32_t first = 0; first < count; first += k_upload_records<T>) {
    upload_batch<T> batch{};
    batch.first = first;
    batch.count = std::min(k_upload_records<T>, count - first);
    std::memcpy(batch.records, host + sizeof(T) * first, sizeof(T) * batch.count);
    upload_kernel<T><<<1, 128, 0, stream>>>(batch, device);
    check_launch("table upload");
  }
}

/// Dynamic shared memory of the raw-page kernel.
inline std::size_t raw_kernel_shared_bytes(uint32_t staging)
{
  return static_cast<std::size_t>(staging) + (k_max_raw_page_rows / 32u) * sizeof(uint32_t) +
         k_table_capacity * sizeof(delta_miniblock) + 2u * k_block_threads * sizeof(uint64_t);
}

static_assert(sizeof(delta_miniblock) >= sizeof(rle_run), "the tile table holds either kind of entry");

}  // namespace detail

// ── Host side ───────────────────────────────────────────────────────────────────────────────────────────────────

const char* describe(error_code code) noexcept
{
  switch (code) {
    case error_code::ok: return "ok";
    case error_code::footer_magic: return "chunk footer missing or magic wrong";
    case error_code::footer_page_count: return "chunk footer page count differs from the directory";
    case error_code::footer_sections: return "chunk sections out of order or outside the chunk";
    case error_code::page_layout: return "page directory entry fails the slice contract";
    case error_code::validity_popcount: return "validity bitmap popcount differs from non_null_survivors";
    case error_code::dictionary_missing: return "dictionary-coded page in a chunk without dictionary";
    case error_code::dictionary_code_out_of_range: return "dictionary code outside the dictionary";
    case error_code::dictionary_malformed: return "malformed dictionary section";
    case error_code::dictionary_snappy: return "bypassed dictionary page fails Snappy decompression";
    case error_code::dictionary_scratch_too_small: return "dictionary larger than the GPU scratch bound";
    case error_code::fixed_plain_width: return "ENC_FIXED_PLAIN width differs from the column type";
    case error_code::fixed_plain_dictionary_unproven:
      return "ENC_FIXED_PLAIN in a dictionary chunk without page encoding proof";
    case error_code::delta_for_width: return "ENC_DELTA_FOR width exceeds the column type";
    case error_code::delta_for_miniblock: return "ENC_DELTA_FOR miniblock width or offset mismatch";
    case error_code::unsupported_page_encoding: return "page encoding not valid for the column type";
    case error_code::string_lengths: return "string lengths malformed or not adding up to the string bytes";
    case error_code::string_length_groups_over_limit: return "more string length groups than the GPU table holds";
    case error_code::snappy_string: return "ENC_SNAPPY_STR stream malformed";
    case error_code::raw_page_header_unavailable:
      return "raw-bypass page in a chunk without a single DATA_PAGE V1 encoding (GPU path reads no page header)";
    case error_code::raw_page_survivors: return "raw-bypass page survivor bitmap missing or disagreeing";
    case error_code::raw_page_snappy: return "raw-bypass page fails Snappy decompression";
    case error_code::raw_page_too_large: return "raw-bypass page larger than the GPU staging buffer";
    case error_code::raw_page_too_many_rows: return "raw-bypass page with more rows than the GPU validity buffer";
    case error_code::raw_page_levels: return "raw-bypass page definition levels malformed";
    case error_code::raw_page_values: return "raw-bypass page values malformed";
    case error_code::raw_page_unsupported_encoding: return "raw-bypass page encoding not supported for the type";
    case error_code::row_count_mismatch: return "column rows differ from the row group's surviving rows";
    case error_code::null_without_mask: return "NULL row in a column output without null mask";
    case error_code::string_offsets_overflow: return "string column exceeds 2^31 - 1 characters";
    case error_code::chars_capacity: return "character buffer smaller than the column's characters";
    case error_code::row_capacity: return "chunk holds more rows than 32-bit row numbers allow";
  }
  return "unknown error";
}

std::string unpack_results::message() const
{
  return std::string("Espresso GPU unpack: ") + describe(code) + " (code " + std::to_string(static_cast<int>(code)) +
         ", column " + std::to_string(column) + ", segment " + std::to_string(segment) + ", page " +
         std::to_string(page) + ", detail " + std::to_string(detail) + ")";
}

namespace {

constexpr std::size_t k_region_alignment = 256;

std::size_t align_region(std::size_t bytes) { return (bytes + k_region_alignment - 1) / k_region_alignment * k_region_alignment; }

/// Cap on the per-row-group device cache bridging raw_pages_kernel(1) and raw_pages_kernel(2).
constexpr std::size_t k_max_raw_cache_bytes = std::size_t{32} << 20;

/// Where each region of the workspace lies (shared by `workspace_bytes` and the constructor).
struct workspace_layout {
  std::size_t results, segments, columns, segment_states, column_states, pages, page_chars, page_char_bases;
  std::size_t raw_caches, raw_cache_used, raw_cache, raw_cache_capacity;
  std::size_t scratch, total;
  std::vector<std::size_t> scratch_offsets;  // per segment
  std::vector<std::size_t> scratch_bytes;
  uint32_t page_count = 0;
};

workspace_layout plan_workspace(directory::GpuLogicalRowGroup const& rg, unpack_options const& options)
{
  workspace_layout w{};
  uint64_t pages = 0;
  for (uint32_t s = 0; s < rg.segment_count; ++s) { pages += rg.segments[s].page_count; }
  if (pages > 0x7FFFFFFFull) { throw std::invalid_argument("Espresso GPU unpack: more than 2^31 pages in a row group"); }
  w.page_count = static_cast<uint32_t>(pages);
  std::size_t at = 0;
  auto take      = [&](std::size_t bytes) {
    std::size_t const here = at;
    at += align_region(bytes);
    return here;
  };
  w.results         = take(sizeof(detail::results_header) + rg.column_count * sizeof(detail::device_column_result));
  w.segments        = take(rg.segment_count * sizeof(detail::device_segment));
  w.columns         = take(rg.column_count * sizeof(detail::device_column));
  w.segment_states  = take(rg.segment_count * sizeof(detail::segment_state));
  w.column_states   = take(rg.column_count * sizeof(detail::column_state));
  w.pages           = take(pages * sizeof(detail::page_entry));
  w.page_chars      = take(pages * sizeof(unsigned long long));
  w.page_char_bases = take(pages * sizeof(unsigned long long));
  w.raw_caches      = take(pages * sizeof(detail::raw_page_cache));
  w.raw_cache_used  = take(sizeof(unsigned long long));

  // Size the bounded raw-bypass string cache tightly from the string segments that may emit raw-bypass pages.
  std::size_t raw_cache_need = 0;
  std::size_t const staging  = align_region(options.raw_page_staging_bytes);
  for (uint32_t s = 0; s < rg.segment_count; ++s) {
    directory::GpuChunkSegment const& seg = rg.segments[s];
    if (seg.hw_type != detail::k_type_byte_array || seg.single_v1_encoding < 0 || seg.page_count == 0u) { continue; }
    std::size_t const vec_cap =
      seg.dir_offset > seg.vec_offset ? static_cast<std::size_t>(seg.dir_offset - seg.vec_offset) : seg.chunk_bytes;
    std::size_t const page_cap = static_cast<std::size_t>(seg.page_count) * staging;
    std::size_t const seg_need =
      seg.codec == detail::k_codec_snappy
        ? std::min<std::size_t>(page_cap, align_region(detail::snappy_output_bound(vec_cap) +
                                                       static_cast<std::size_t>(seg.page_count) * 64u))
        : std::min<std::size_t>(page_cap, align_region(vec_cap + static_cast<std::size_t>(seg.page_count) * 16u));
    raw_cache_need = std::min<std::size_t>(k_max_raw_cache_bytes, raw_cache_need + seg_need);
  }
  w.raw_cache_capacity = raw_cache_need;
  w.raw_cache          = take(w.raw_cache_capacity);

  w.scratch = at;
  w.scratch_offsets.resize(rg.segment_count, 0);
  w.scratch_bytes.resize(rg.segment_count, 0);
  for (uint32_t s = 0; s < rg.segment_count; ++s) {
    uint32_t const section = rg.segments[s].dict_section_bytes;
    if (section == 0) { continue; }
    // Three regions (body, entry starts, entry lengths), each as large as the Snappy bound of the section.
    std::size_t const region = align_region(detail::snappy_output_bound(section));
    w.scratch_offsets[s]     = take(3 * region);
    w.scratch_bytes[s]       = 3 * region;
  }
  w.total = at;
  return w;
}

}  // namespace

std::size_t unpacker::workspace_bytes(directory::GpuLogicalRowGroup const& row_group, unpack_options const& options)
{
  return plan_workspace(row_group, options).total;
}

unpacker::unpacker(directory::GpuLogicalRowGroup const& rg,
                   std::span<column_output const> outputs,
                   void* workspace,
                   std::size_t workspace_size,
                   unpack_options const& options)
  : _workspace(static_cast<std::byte*>(workspace)), _workspace_size(workspace_size), _options(options)
{
  auto invalid = [](std::string const& what) { throw std::invalid_argument("Espresso GPU unpack: " + what); };

  // Step 1: the directory: version, host-side flags the GPU path cannot serve, columns tiling the segments in order.
  if (rg.version != directory::GPU_UNPACK_DIRECTORY_VERSION) { invalid("directory version mismatch"); }
  if (rg.flags != 0) { invalid("row group needs host work after the unpack (flags " + std::to_string(rg.flags) + ")"); }
  if (outputs.size() != rg.column_count) { invalid("one output per column required"); }
  if (rg.surviving_rows > 0xFFFFFFFFull) { invalid("more than 2^32 surviving rows"); }
  if (options.raw_page_staging_bytes % 16 != 0) { invalid("raw page staging must be a multiple of 16 bytes"); }
  workspace_layout const w = plan_workspace(rg, options);
  if (workspace == nullptr || workspace_size < w.total) { invalid("workspace smaller than workspace_bytes()"); }

  _segment_count          = rg.segment_count;
  _column_count           = rg.column_count;
  _page_count             = w.page_count;
  _surviving_rows         = rg.surviving_rows;
  _results_offset         = w.results;
  _results_size           = sizeof(detail::results_header) + rg.column_count * sizeof(detail::device_column_result);
  _segments_offset        = w.segments;
  _columns_offset         = w.columns;
  _segment_states_offset  = w.segment_states;
  _column_states_offset   = w.column_states;
  _pages_offset           = w.pages;
  _page_chars_offset      = w.page_chars;
  _page_char_bases_offset = w.page_char_bases;
  _raw_caches_offset      = w.raw_caches;
  _raw_cache_used_offset  = w.raw_cache_used;
  _raw_cache_offset       = w.raw_cache;
  _raw_cache_capacity     = w.raw_cache_capacity;

  // Step 2: the segment table (alignment of the structures the kernels read word-wise).
  std::vector<detail::device_segment> segments(rg.segment_count);
  std::vector<uint32_t> segment_column(rg.segment_count, UINT32_MAX);
  uint32_t next_segment = 0, first_page = 0;
  std::vector<uint32_t> column_first_page(rg.column_count), column_pages(rg.column_count);
  for (uint32_t c = 0; c < rg.column_count; ++c) {
    directory::GpuColumn const& col = rg.columns[c];
    if (col.first_segment != next_segment) { invalid("column segments must follow each other in column order"); }
    column_first_page[c] = first_page;
    for (uint32_t s = col.first_segment; s < col.first_segment + col.segment_count; ++s) {
      if (s >= rg.segment_count) { invalid("column segment outside the segment table"); }
      directory::GpuChunkSegment const& d = rg.segments[s];
      if (d.hw_type != col.hw_type) { invalid("segment type differs from its column's"); }
      uint64_t const chunk = d.extent_address + d.chunk_offset;
      if (chunk % 8 != 0 || d.dir_offset % 8 != 0 || (chunk + d.chunk_bytes) % 8 != 0) {
        invalid("chunk, directory or footer not 8-byte aligned in GPU memory");
      }
      if (d.bitmap_rows > static_cast<uint64_t>(d.bitmap_bytes) * 8) { invalid("survivor bitmap shorter than its rows"); }
      segments[s].desc                = d;
      segments[s].column              = c;
      segments[s].first_page          = first_page;
      segments[s].dict_scratch_offset = w.scratch_offsets[s];
      segments[s].dict_scratch_bytes  = w.scratch_bytes[s];
      first_page += d.page_count;
    }
    column_pages[c] = first_page - column_first_page[c];
    next_segment    = col.first_segment + col.segment_count;
  }
  if (next_segment != rg.segment_count) { invalid("segments not covered by the columns"); }

  // Step 3: the column table and the outputs.
  std::vector<detail::device_column> columns(rg.column_count);
  for (uint32_t c = 0; c < rg.column_count; ++c) {
    directory::GpuColumn const& col = rg.columns[c];
    column_output const& out        = outputs[c];
    bool const is_string            = col.hw_type == detail::k_type_byte_array;
    bool fits                       = false;
    switch (out.kind) {
      case output_kind::int32:
        fits = col.hw_type == detail::k_type_int32 || col.hw_type == detail::k_type_boolean;
        break;
      case output_kind::int32_to_int16:
      case output_kind::int32_to_int8: fits = col.hw_type == detail::k_type_int32; break;
      case output_kind::int64:
      case output_kind::int64_to_int32: fits = col.hw_type == detail::k_type_int64; break;
      case output_kind::boolean_to_bool8: fits = col.hw_type == detail::k_type_boolean; break;
      case output_kind::string: fits = is_string; break;
    }
    if (!fits) { invalid("output kind does not fit column " + std::to_string(c)); }
    if (is_string ? out.offsets == nullptr : (out.values == nullptr && rg.surviving_rows > 0)) {
      invalid("missing output buffer for column " + std::to_string(c));
    }
    columns[c].out           = out;
    columns[c].expected_rows = rg.surviving_rows;
    columns[c].first_segment = col.first_segment;
    columns[c].segment_count = col.segment_count;
    columns[c].first_page    = column_first_page[c];
    columns[c].page_count    = column_pages[c];
    columns[c].hw_type       = col.hw_type;
    columns[c].is_string     = is_string ? 1 : 0;
    if (is_string) { ++_string_columns; }
  }
  _segment_table.resize(segments.size() * sizeof(detail::device_segment));
  std::memcpy(_segment_table.data(), segments.data(), _segment_table.size());
  _column_table.resize(columns.size() * sizeof(detail::device_column));
  std::memcpy(_column_table.data(), columns.data(), _column_table.size());
}

void unpacker::upload_tables(cudaStream_t stream)
{
  detail::upload_records<detail::device_segment>(
    _segment_table.data(), _segment_count, reinterpret_cast<detail::device_segment*>(_workspace + _segments_offset), stream);
  detail::upload_records<detail::device_column>(
    _column_table.data(), _column_count, reinterpret_cast<detail::device_column*>(_workspace + _columns_offset), stream);
}

namespace {

detail::kernel_context make_context(std::byte* ws,
                                    std::size_t results,
                                    std::size_t segments,
                                    std::size_t columns,
                                    std::size_t segment_states,
                                    std::size_t column_states,
                                    std::size_t pages,
                                    std::size_t page_chars,
                                    std::size_t page_char_bases,
                                    std::size_t raw_caches,
                                    std::size_t raw_cache_used,
                                    std::size_t raw_cache,
                                    std::size_t raw_cache_capacity,
                                    uint32_t segment_count,
                                    uint32_t column_count,
                                    uint32_t page_count,
                                    uint32_t staging)
{
  detail::kernel_context ctx{};
  ctx.results            = reinterpret_cast<detail::results_header*>(ws + results);
  ctx.column_results     = reinterpret_cast<detail::device_column_result*>(ws + results + sizeof(detail::results_header));
  ctx.segments           = reinterpret_cast<detail::device_segment const*>(ws + segments);
  ctx.columns            = reinterpret_cast<detail::device_column const*>(ws + columns);
  ctx.segment_states     = reinterpret_cast<detail::segment_state*>(ws + segment_states);
  ctx.column_states      = reinterpret_cast<detail::column_state*>(ws + column_states);
  ctx.pages              = reinterpret_cast<detail::page_entry*>(ws + pages);
  ctx.page_chars         = reinterpret_cast<unsigned long long*>(ws + page_chars);
  ctx.page_char_bases    = reinterpret_cast<unsigned long long*>(ws + page_char_bases);
  ctx.raw_caches         = reinterpret_cast<detail::raw_page_cache*>(ws + raw_caches);
  ctx.raw_cache_used     = reinterpret_cast<unsigned long long*>(ws + raw_cache_used);
  ctx.raw_cache          = reinterpret_cast<uint8_t*>(ws + raw_cache);
  ctx.raw_cache_capacity = raw_cache_capacity;
  ctx.workspace          = reinterpret_cast<uint8_t*>(ws);
  ctx.segment_count      = segment_count;
  ctx.column_count       = column_count;
  ctx.page_count         = page_count;
  ctx.staging_bytes      = staging;
  return ctx;
}

}  // namespace

void unpacker::enqueue_decode(cudaStream_t stream)
{
  using namespace detail;
  // Step 1: clear the result block, the states, the page character counts and the raw-page cache; mark pages unplanned.
  auto clear = [&](std::size_t offset, std::size_t bytes, int value) {
    if (bytes == 0) { return; }
    cudaError_t const status = cudaMemsetAsync(_workspace + offset, value, bytes, stream);
    if (status != cudaSuccess) { throw std::runtime_error(std::string("Espresso GPU unpack: memset failed: ") + cudaGetErrorString(status)); }
  };
  clear(_results_offset, _results_size, 0);
  clear(_segment_states_offset, _segment_count * sizeof(segment_state), 0);
  clear(_column_states_offset, _column_count * sizeof(column_state), 0);
  clear(_pages_offset, static_cast<std::size_t>(_page_count) * sizeof(page_entry), 0xFF);
  clear(_page_chars_offset, static_cast<std::size_t>(_page_count) * sizeof(unsigned long long), 0);
  clear(_raw_caches_offset, static_cast<std::size_t>(_page_count) * sizeof(raw_page_cache), 0);
  clear(_raw_cache_used_offset, sizeof(unsigned long long), 0);
  upload_tables(stream);

  kernel_context const ctx = make_context(_workspace, _results_offset, _segments_offset, _columns_offset,
                                          _segment_states_offset, _column_states_offset, _pages_offset,
                                          _page_chars_offset, _page_char_bases_offset, _raw_caches_offset,
                                          _raw_cache_used_offset, _raw_cache_offset, _raw_cache_capacity,
                                          _segment_count, _column_count, _page_count, _options.raw_page_staging_bytes);
  std::size_t const raw_shared = raw_kernel_shared_bytes(_options.raw_page_staging_bytes);
  cudaError_t const attribute =
    cudaFuncSetAttribute(raw_pages_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(raw_shared));
  if (attribute != cudaSuccess) {
    throw std::runtime_error(std::string("Espresso GPU unpack: raw page staging of ") + std::to_string(raw_shared) +
                             " shared bytes not available: " + cudaGetErrorString(attribute));
  }

  // Step 2: chunks, dictionaries, row bases.
  if (_segment_count > 0) {
    plan_kernel<<<_segment_count, k_block_threads, 0, stream>>>(ctx);
    check_launch("plan");
    dictionary_kernel<<<_segment_count, 32, 0, stream>>>(ctx);
    check_launch("dictionary");
  }
  finalize_kernel<<<1, k_block_threads, 0, stream>>>(ctx);
  check_launch("finalize");

  // Step 3: fixed-width columns (card pages, then raw pages).
  if (_page_count > 0) {
    fixed_pages_kernel<<<_page_count, k_block_threads, 0, stream>>>(ctx);
    check_launch("fixed pages");
    raw_pages_kernel<<<_page_count, k_block_threads, raw_shared, stream>>>(ctx, 0u);
    check_launch("raw fixed pages");
  }
  if (_string_columns == 0) { return; }

  // Step 4: string lengths and null masks, then the offsets (the bases also start a row group without pages).
  if (_page_count > 0) {
    string_pages_kernel<<<_page_count, k_block_threads, 0, stream>>>(ctx, 0u);
    check_launch("string lengths");
    raw_pages_kernel<<<_page_count, k_block_threads, raw_shared, stream>>>(ctx, 1u);
    check_launch("raw string lengths");
  }
  string_bases_kernel<<<_column_count, k_block_threads, 0, stream>>>(ctx);
  check_launch("string bases");
  if (_page_count > 0) {
    string_offsets_kernel<<<_page_count, k_block_threads, 0, stream>>>(ctx);
    check_launch("string offsets");
  }
}

void unpacker::enqueue_string_characters(std::span<column_output const> outputs, cudaStream_t stream)
{
  using namespace detail;
  if (_string_columns == 0 || _page_count == 0) { return; }
  if (outputs.size() != _column_count) {
    throw std::invalid_argument("Espresso GPU unpack: one output per column required");
  }
  // The character buffers arrive now; refresh the column table's string outputs.
  auto* columns = reinterpret_cast<device_column*>(_column_table.data());
  for (uint32_t c = 0; c < _column_count; ++c) {
    if (!columns[c].is_string) { continue; }
    if (outputs[c].chars == nullptr && outputs[c].chars_capacity > 0) {
      throw std::invalid_argument("Espresso GPU unpack: missing character buffer");
    }
    columns[c].out.chars          = outputs[c].chars;
    columns[c].out.chars_capacity = outputs[c].chars_capacity;
  }
  upload_records<device_column>(_column_table.data(), _column_count,
                                reinterpret_cast<device_column*>(_workspace + _columns_offset), stream);
  kernel_context const ctx = make_context(_workspace, _results_offset, _segments_offset, _columns_offset,
                                          _segment_states_offset, _column_states_offset, _pages_offset,
                                          _page_chars_offset, _page_char_bases_offset, _raw_caches_offset,
                                          _raw_cache_used_offset, _raw_cache_offset, _raw_cache_capacity,
                                          _segment_count, _column_count, _page_count, _options.raw_page_staging_bytes);
  std::size_t const raw_shared = raw_kernel_shared_bytes(_options.raw_page_staging_bytes);
  string_pages_kernel<<<_page_count, k_block_threads, 0, stream>>>(ctx, 1u);
  check_launch("string characters");
  raw_pages_kernel<<<_page_count, k_block_threads, raw_shared, stream>>>(ctx, 2u);
  check_launch("raw string characters");
}

void const* unpacker::device_results() const noexcept { return _workspace + _results_offset; }

std::size_t unpacker::results_bytes() const noexcept { return _results_size; }

unpack_results unpacker::parse_results(void const* host_copy) const
{
  auto const* bytes = static_cast<std::byte const*>(host_copy);
  detail::results_header header{};
  std::memcpy(&header, bytes, sizeof(header));
  unpack_results out;
  out.code    = static_cast<error_code>(header.code);
  out.column  = header.column;
  out.segment = header.segment;
  out.page    = header.page;
  out.detail  = header.detail;
  out.columns.resize(_column_count);
  std::memcpy(out.columns.data(), bytes + sizeof(header), _column_count * sizeof(column_result));
  return out;
}

unpack_results unpacker::read_results_synchronously(cudaStream_t stream) const
{
  std::vector<std::byte> host(_results_size);
  cudaError_t status = cudaMemcpyAsync(host.data(), device_results(), _results_size, cudaMemcpyDeviceToHost, stream);
  if (status == cudaSuccess) { status = cudaStreamSynchronize(stream); }
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string("Espresso GPU unpack: reading the result block failed: ") + cudaGetErrorString(status));
  }
  return parse_results(host.data());
}

}  // namespace sirius::op::scan::espresso_scan::gpu_unpack
