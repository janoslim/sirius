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

// GPU unpacking of SmartSSD card output (Espresso Stage 4 on the GPU).
//
// Purpose:
//   The SmartSSD FPGAs filter and decode Parquet pages and write their output in the Espresso slice format (per
//   column chunk: dictionary, vectors, tables and page directory sections plus a 64-byte footer). With GPU direct
//   DMA that output lands in GPU memory. This unpacker turns one ready logical row group of it into the column
//   buffers Sirius allocated for cuDF, with the same rows, values, NULLs and string bytes as the host runtime's CPU
//   unpacker (`host-runtime/scan-runtime/decode/` of cpu-smartssd-olap, entry `unpack_output_chunk_pages`, run with
//   preserve_string_dict = preserve_numeric_dict = false as Sirius opens its sessions). See README.md next to this
//   file for the format, the semantics kept, the limits and the tests.
//
// Inputs:
//   - The row group's directory (`espresso::slice_rt::gpu_unpack::GpuLogicalRowGroup`, host memory): where each
//     projected column chunk and its MiniRG survivor bitmap lie in GPU memory.
//   - One `column_output` per projected column: the cuDF buffers (device memory) and how to convert the values.
//   - A device workspace of `unpacker::workspace_bytes(row_group)` bytes, kept until the last enqueued call finished.
// Outputs:
//   - Values, null masks, string offsets and characters in the caller's buffers.
//   - A small result block in device memory (`device_results`): first error, per-column null count and the end of
//     each string column's characters.
//
// Stream order and host synchronization:
//   Every call only enqueues work on the given stream; nothing here waits for the GPU. Fixed-width columns are
//   complete after `enqueue_decode`. A string column needs its character buffer size, which only the GPU knows after
//   `enqueue_decode`; the caller reads `device_results` (one small device-to-host copy and one wait per row group or
//   per batch of row groups), allocates the characters and calls `enqueue_string_characters`. The caller must read
//   the result block before it uses any output: an error there means the outputs are not valid.

#include <gpu_unpack_directory.hpp>

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace sirius::op::scan::espresso_scan::gpu_unpack {

namespace directory = ::espresso::slice_rt::gpu_unpack;

/// How the unpacked values of one column are stored in its cuDF buffer. The fixed-width conversions are the
/// static_casts of the host staging path (`espresso_columns.cpp` `value_copy`).
enum class output_kind : uint8_t {
  int32            = 0,  // INT32 or BOOLEAN storage as 4 bytes (INT32, DATE, DECIMAL32 with p <= 9); BOOLEAN as 0/1
  int64            = 1,  // INT64 storage as 8 bytes (INT64, TIMESTAMP, DECIMAL64)
  int32_to_int16   = 2,  // INT32 storage narrowed to 2 bytes (SMALLINT)
  int32_to_int8    = 3,  // INT32 storage narrowed to 1 byte (TINYINT)
  int64_to_int32   = 4,  // INT64 storage narrowed to 4 bytes (DECIMAL32 stored as Parquet INT64)
  boolean_to_bool8 = 5,  // BOOLEAN storage as one byte per row (cuDF BOOL8)
  string           = 6,  // BYTE_ARRAY as cuDF strings: INT32 offsets and characters
};

/// The buffers of one projected column. All pointers are device memory. Rows of this row group go to
/// `[row_base, row_base + surviving_rows)` of the column, so several row groups can fill one column.
struct column_output {
  output_kind kind = output_kind::int32;
  /// Strings only. 0: this row group starts the column's characters; the unpacker writes offsets[row_base] = 0.
  /// 1: offsets[row_base] already holds the characters of the row groups before it (the previous row group's
  /// `enqueue_decode` wrote it on the same stream).
  uint8_t continue_offsets = 0;
  /// Fixed width: element 0 of the column's data buffer.
  void* values = nullptr;
  /// cuDF null mask (LSB-first 32-bit words over the whole column), or nullptr. Without a mask a NULL row is an error.
  uint32_t* null_mask = nullptr;
  /// Strings: the INT32 offsets of the whole column (rows + 1 entries).
  int32_t* offsets = nullptr;
  /// Strings: the character buffer, only needed by `enqueue_string_characters`.
  uint8_t* chars = nullptr;
  /// Strings: bytes of `chars`.
  uint64_t chars_capacity = 0;
  /// First output row of this row group in the column.
  uint64_t row_base = 0;
};

/// Why an unpack failed. Each code is a check of the host CPU unpacker (the README maps them), plus the GPU path's
/// own limits (`raw_page_header_unavailable`, `raw_page_too_large`, `raw_page_too_many_rows`,
/// `string_length_groups_over_limit`, `dictionary_scratch_too_small`, `string_offsets_overflow`, `chars_capacity`).
enum class error_code : int32_t {
  ok                              = 0,
  footer_magic                    = 1,   // chunk smaller than a footer or footer magic wrong
  footer_page_count               = 2,   // footer page count differs from the directory's
  footer_sections                 = 3,   // sections out of order or outside the chunk
  page_layout                     = 4,   // `check_page_layout` (detail: which rule)
  validity_popcount               = 5,   // page validity bitmap marks a count other than non_null_survivors
  dictionary_missing              = 6,   // dictionary-coded page in a chunk without dictionary
  dictionary_code_out_of_range    = 7,
  dictionary_malformed            = 8,   // dictionary section (detail: which rule)
  dictionary_snappy               = 9,   // bypassed dictionary page fails to decompress
  dictionary_scratch_too_small    = 10,  // GPU limit: dictionary larger than its scratch bound
  fixed_plain_width               = 11,
  fixed_plain_dictionary_unproven = 12,  // full-width codes in a dictionary chunk without encoding statistics proof
  delta_for_width                 = 13,
  delta_for_miniblock             = 14,
  unsupported_page_encoding       = 15,  // page encoding the column type cannot hold
  string_lengths                  = 16,  // length groups malformed, or lengths not adding up to the string bytes
  string_length_groups_over_limit = 17,  // GPU limit: more length groups than the per-page table holds
  snappy_string                   = 18,  // ENC_SNAPPY_STR stream malformed
  raw_page_header_unavailable     = 19,  // GPU limit: raw page in a chunk without a single DATA_PAGE V1 encoding
  raw_page_survivors              = 20,  // survivor bitmap missing, short, or not matching surviving_rows
  raw_page_snappy                 = 21,
  raw_page_too_large              = 22,  // GPU limit: decompressed raw page larger than the staging buffer
  raw_page_too_many_rows          = 23,  // GPU limit: raw page with more rows than the staging validity bitmap
  raw_page_levels                 = 24,  // definition levels malformed
  raw_page_values                 = 25,  // values malformed (detail: which decoder)
  raw_page_unsupported_encoding   = 26,
  row_count_mismatch              = 27,  // a column's rows differ from the row group's surviving rows
  null_without_mask               = 28,  // NULL row in a column whose output has no null mask
  string_offsets_overflow         = 29,  // GPU limit: more than 2^31 - 1 characters in a column (INT32 offsets)
  chars_capacity                  = 30,  // character buffer smaller than the column's characters
  row_capacity                    = 31,  // more rows in a chunk than 32-bit row numbers allow
};

/// Text for an error code.
[[nodiscard]] const char* describe(error_code code) noexcept;

/// Per-column results.
struct column_result {
  uint64_t null_count = 0;  // NULL rows this row group wrote
  uint64_t char_end   = 0;  // strings: offsets[row_base + surviving_rows], the characters the column needs
};

/// The result block, parsed.
struct unpack_results {
  error_code code   = error_code::ok;
  uint32_t column   = 0;  // where the first error was found (directory column, segment and page index)
  uint32_t segment  = 0;
  uint32_t page     = 0;
  uint64_t detail   = 0;  // code-specific detail (e.g. the page layout rule)
  std::vector<column_result> columns;

  [[nodiscard]] bool ok() const noexcept { return code == error_code::ok; }
  /// One line naming the error and where it happened.
  [[nodiscard]] std::string message() const;
};

/// Tunables of the GPU path.
struct unpack_options {
  /// Shared memory per block that holds one Snappy-decompressed raw-bypass page. The TPC-H datasets cap pages at
  /// 64 KiB uncompressed (datasets/README.md); a larger page fails with `raw_page_too_large`.
  uint32_t raw_page_staging_bytes = 72u * 1024u;
};

/**
 * @brief Unpacks one ready logical row group of card output that landed in GPU memory.
 *
 * Construction checks the directory and the outputs on the host (throws std::invalid_argument) and lays out the
 * workspace; the enqueue calls launch the kernels. One object serves one row group; it may be destroyed once its
 * last enqueued call was issued (the kernels take their arguments by value), but the workspace and the outputs must
 * stay valid until the stream passed them.
 */
class unpacker {
 public:
  /// Device workspace bytes `row_group` needs (host computation only).
  [[nodiscard]] static std::size_t workspace_bytes(directory::GpuLogicalRowGroup const& row_group,
                                                   unpack_options const& options = {});

  unpacker(directory::GpuLogicalRowGroup const& row_group,
           std::span<column_output const> outputs,
           void* workspace,
           std::size_t workspace_size,
           unpack_options const& options = {});

  /// Enqueue the checks, the fixed-width columns, the null masks and the string offsets. After this the result block
  /// holds each string column's `char_end`.
  void enqueue_decode(cudaStream_t stream);

  /// Enqueue the string characters into `outputs[c].chars` (only the string columns' `chars` and `chars_capacity`
  /// are read; the other fields must be the ones given to the constructor). No-op without string columns.
  void enqueue_string_characters(std::span<column_output const> outputs, cudaStream_t stream);

  /// The result block in device memory and its size, for the caller's own device-to-host copy.
  [[nodiscard]] void const* device_results() const noexcept;
  [[nodiscard]] std::size_t results_bytes() const noexcept;
  /// Parse a host copy of the result block.
  [[nodiscard]] unpack_results parse_results(void const* host_copy) const;
  /// Copy the result block to the host and wait for the stream (a host synchronization, for tests and callers that
  /// have to wait anyway).
  [[nodiscard]] unpack_results read_results_synchronously(cudaStream_t stream) const;

  /// Whether the row group has a string column (then `enqueue_string_characters` is needed).
  [[nodiscard]] bool has_string_columns() const noexcept { return _string_columns > 0; }

 private:
  void upload_tables(cudaStream_t stream);

  std::vector<std::byte> _segment_table;  // device_segment records, host copy
  std::vector<std::byte> _column_table;   // device_column records, host copy
  std::byte* _workspace = nullptr;
  std::size_t _workspace_size = 0;
  std::size_t _results_offset = 0;
  std::size_t _results_size = 0;
  std::size_t _segments_offset = 0;
  std::size_t _columns_offset = 0;
  std::size_t _segment_states_offset = 0;
  std::size_t _column_states_offset = 0;
  std::size_t _pages_offset = 0;
  std::size_t _page_chars_offset = 0;
  std::size_t _page_char_bases_offset = 0;
  std::size_t _raw_caches_offset = 0;
  std::size_t _raw_cache_used_offset = 0;
  std::size_t _raw_cache_offset = 0;
  std::size_t _raw_cache_capacity = 0;
  uint32_t _segment_count = 0;
  uint32_t _column_count = 0;
  uint32_t _page_count = 0;
  uint32_t _string_columns = 0;
  uint64_t _surviving_rows = 0;
  unpack_options _options;
};

}  // namespace sirius::op::scan::espresso_scan::gpu_unpack
