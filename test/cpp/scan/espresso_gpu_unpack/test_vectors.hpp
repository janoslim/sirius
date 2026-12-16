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

// Card output test vectors for the GPU unpacker and the CPU unpacker's answers to them.
//
// Purpose:
//   test_vectors.cpp builds logical row groups of SmartSSD card output without a card: card-encoded pages come from
//   the slice format model's page packers (`cpu_scatter_unpack.hpp`, the same packers the runtime's own unpack tests
//   use) and raw-bypass pages are real Parquet DATA_PAGE V1 bodies (PLAIN, RLE, RLE_DICTIONARY,
//   DELTA_BINARY_PACKED, DELTA_LENGTH_BYTE_ARRAY, definition levels, Snappy). Each row group is then unpacked by the
//   host runtime's production Stage-4 code (`FpgaChunkUnpackerForTest`, libslice_host_runtime.so) to get the
//   expected rows, or the CPU's rejection for the malformed cases.
//   This header carries only standard types, so the CUDA test driver does not include the runtime headers.
//
// Inputs / Outputs: none / the cases of `build_cases()`.

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace gpu_unpack_test {

/// One chunk of card output, as the CPU reads it (one contiguous buffer, footer offsets relative to it).
struct segment_vector {
  std::vector<uint8_t> chunk;
  std::vector<uint8_t> bitmap;  // MiniRG survivor bitmap, padded to whole 64-byte words
  uint32_t bitmap_rows = 0;
  int32_t single_v1_encoding = -1;
  int32_t codec = 0;
  bool nullable = false;
  bool dictionary_pages_proven = false;
  uint8_t hw_type = 0;
  uint32_t leaf_idx = 0;
};

/// The rows the CPU unpacker produced for one column (all segments joined in order).
struct expected_column {
  uint32_t rows = 0;
  bool has_nulls = false;
  std::vector<uint8_t> values;     // int32 (INT32, BOOLEAN) or int64 per row
  std::vector<uint8_t> validity;   // LSB-first, when has_nulls
  std::vector<uint32_t> offsets;   // strings: rows + 1 end offsets, first 0
  std::vector<uint8_t> chars;      // strings
};

struct column_vector {
  uint8_t hw_type = 0;
  std::vector<segment_vector> segments;
};

/// One logical row group.
struct case_vector {
  std::string name;
  std::string covers;  // encodings, lane layouts and features the case holds
  std::vector<column_vector> columns;
  uint64_t surviving_rows = 0;
  bool cpu_ok = false;
  std::string cpu_error;
  std::vector<expected_column> expected;
  /// Card pages of each output encoding in the case (index = EncKind 0..6).
  std::vector<uint64_t> page_kinds;
  /// Pages per variant (column type, output encoding, lane layout or Parquet encoding, codec, NULLs, survival).
  std::map<std::string, uint64_t> page_variants;
  /// A limit of the GPU path: the GPU must report this error code (0: compare with the CPU instead).
  int32_t expected_gpu_error = 0;
  /// A malformed case: the CPU must reject it (else the corruption did not take) and so must the GPU.
  bool expect_cpu_reject = false;
};

/// Build every case and run the CPU unpacker on it.
std::vector<case_vector> build_cases();

/// Load the row groups a card run saved with the runtime's ESPRESSO_STAGE4_DUMP_DIR (every `rg-*` folder below each
/// of `roots`, in name order) and run the CPU unpacker on each. A chunk whose raw pages need the file's page header
/// (no single DATA_PAGE V1 encoding) is a GPU-limit case (code 19); the CPU is not let read the file.
std::vector<case_vector> load_captured_cases(std::vector<std::string> const& roots);

/// Encoding names for reports (EncKind order).
inline char const* encoding_name(size_t kind)
{
  static char const* names[] = {"ENC_EMPTY", "ENC_DICT_BP", "ENC_DELTA_FOR", "ENC_STR_STREAM",
                                "ENC_RAW_BYPASS", "ENC_FIXED_PLAIN", "ENC_SNAPPY_STR"};
  return kind < 7 ? names[kind] : "unknown";
}

}  // namespace gpu_unpack_test
