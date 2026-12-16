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

// Card-free equivalence test of the GPU unpacker against the host CPU unpacker.
//
// Purpose:
//   For every case of test_vectors.cpp (card output built with the format model's packers and real Parquet raw
//   pages, plus malformed variants) the CPU unpacker of libslice_host_runtime.so gives the expected rows. This driver
//   lands the same chunks in GPU memory the way Stage 3 lays a wave out (sections apart, with gaps, footer section
//   offsets left as the card wrote them, so the unpacker must take the directory's offsets), runs the GPU unpacker
//   and compares byte for byte: values, null-mask bits, null counts, string offsets and characters.
//   Two runs per well-formed case: (1) native widths at row 0; (2) the narrowing conversions at row 37 after a
//   prefilled string prefix of 1000 characters, with guard bytes before and around the rows checked untouched.
//   A malformed case passes when both the CPU and the GPU reject it; a GPU-limit case when the GPU reports the
//   limit's error code.
//
// Input : none (no card, no file). Needs one GPU.
// Output: one PASS/FAIL line per case and run, a per-encoding page count of the passing cases, exit status 1 on a
//         failure.
// Run   : test_gpu_unpack_equivalence                 (synthetic cases)
//         test_gpu_unpack_equivalence --capture DIR...   (row groups a card run saved with ESPRESSO_STAGE4_DUMP_DIR)

#include "op/scan/espresso/gpu_unpack/gpu_unpack.hpp"
#include "test_vectors.hpp"

#include <slice_contract.hpp>

#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace gu  = sirius::op::scan::espresso_scan::gpu_unpack;
namespace dir = espresso::slice_rt::gpu_unpack;
using gpu_unpack_test::case_vector;

namespace {

void cuda_check(cudaError_t status, char const* what)
{
  if (status != cudaSuccess) { throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status)); }
}

/// A device allocation freed on scope exit.
struct device_memory {
  void* pointer = nullptr;
  explicit device_memory(size_t bytes) { cuda_check(cudaMalloc(&pointer, bytes == 0 ? 1 : bytes), "cudaMalloc"); }
  ~device_memory() { cudaFree(pointer); }
  device_memory(device_memory const&)            = delete;
  device_memory& operator=(device_memory const&) = delete;
};

/// The case's chunks and bitmaps as Stage 3 would land them in one receive buffer.
struct landed {
  std::vector<uint8_t> image;
  std::vector<dir::GpuChunkSegment> segments;
  std::vector<dir::GpuColumn> columns;
};

size_t align_to(size_t v, size_t a) { return (v + a - 1) / a * a; }

landed land(case_vector const& c)
{
  landed out;
  size_t pos     = 0;
  uint32_t index = 0;
  auto put       = [&](uint8_t const* bytes, size_t n) {
    if (out.image.size() < pos + n) { out.image.resize(pos + n, 0xEE); }
    std::memcpy(out.image.data() + pos, bytes, n);
    pos += n;
  };
  for (size_t col = 0; col < c.columns.size(); ++col) {
    dir::GpuColumn gc{};
    gc.leaf_idx      = static_cast<uint32_t>(col);
    gc.hw_type       = c.columns[col].hw_type;
    gc.first_segment = index;
    gc.segment_count = static_cast<uint32_t>(c.columns[col].segments.size());
    out.columns.push_back(gc);
    for (auto const& seg : c.columns[col].segments) {
      verilator_slice::ChunkFooter f{};
      std::memcpy(&f, seg.chunk.data() + seg.chunk.size() - sizeof(f), sizeof(f));
      // Sections apart, with gaps of 128 + 64k bytes between them (filled with 0xEE).
      pos = align_to(pos, 4096);
      size_t const chunk = pos;
      put(seg.chunk.data(), f.vec_offset);  // dictionary section (64-byte padded)
      pos += 128 + 64 * (index % 3);
      size_t const vec = pos;
      put(seg.chunk.data() + f.vec_offset, f.vec_section_bytes);
      pos += 192;
      size_t const aux = pos;
      put(seg.chunk.data() + f.aux_offset, f.aux_section_bytes);
      pos += 64;
      size_t const directory = pos;
      put(seg.chunk.data() + f.dir_offset, seg.chunk.size() - f.dir_offset);
      size_t const chunk_end = pos;
      pos = align_to(pos + 64, 64);
      size_t const bitmap = pos;
      put(seg.bitmap.data(), seg.bitmap.size());

      dir::GpuChunkSegment d{};
      d.chunk_offset            = chunk;
      d.chunk_bytes             = chunk_end - chunk;
      d.bitmap_offset           = bitmap;
      d.bitmap_bytes            = static_cast<uint32_t>(seg.bitmap.size());
      d.bitmap_rows             = seg.bitmap_rows;
      d.vec_offset              = static_cast<uint32_t>(vec - chunk);
      d.aux_offset              = static_cast<uint32_t>(aux - chunk);
      d.dir_offset              = static_cast<uint32_t>(directory - chunk);
      d.dict_section_bytes      = f.vec_offset;
      d.page_count              = f.page_count;
      d.leaf_idx                = static_cast<uint32_t>(col);
      d.single_v1_encoding      = seg.single_v1_encoding;
      d.codec                   = seg.codec;
      d.hw_type                 = seg.hw_type;
      d.is_nullable             = seg.nullable ? 1 : 0;
      d.dictionary_pages_proven = seg.dictionary_pages_proven ? 1 : 0;
      out.segments.push_back(d);
      ++index;
    }
  }
  out.image.resize(align_to(pos, 64), 0xEE);
  return out;
}

/// Outcome of one GPU run.
struct run_outcome {
  bool unpacked = false;   // the GPU reported no error
  std::string gpu_error;   // its error when it did
  std::string mismatch;    // first difference from the CPU rows, empty when equal
};

/// Output kind of a run: native widths (narrow = false) or the narrowing conversions.
gu::output_kind kind_of(uint8_t hw_type, bool narrow)
{
  switch (hw_type) {
    case 0: return narrow ? gu::output_kind::int32_to_int16 : gu::output_kind::int32;
    case 1: return narrow ? gu::output_kind::int64_to_int32 : gu::output_kind::int64;
    case 3: return narrow ? gu::output_kind::boolean_to_bool8 : gu::output_kind::int32;
    default: return gu::output_kind::string;
  }
}

size_t width_of(gu::output_kind kind)
{
  switch (kind) {
    case gu::output_kind::int64: return 8;
    case gu::output_kind::int32:
    case gu::output_kind::int64_to_int32: return 4;
    case gu::output_kind::int32_to_int16: return 2;
    default: return 1;
  }
}

/// The CPU value of row `r` converted like the output kind (the host staging path's static_casts).
int64_t converted(gpu_unpack_test::expected_column const& e, uint8_t hw_type, gu::output_kind kind, uint32_t r)
{
  int64_t v = 0;
  if (hw_type == 1) {
    std::memcpy(&v, e.values.data() + 8 * r, 8);
  } else {
    int32_t v32 = 0;
    std::memcpy(&v32, e.values.data() + 4 * r, 4);
    v = v32;
  }
  switch (kind) {
    case gu::output_kind::int32_to_int16: return static_cast<int16_t>(static_cast<int32_t>(v));
    case gu::output_kind::int64_to_int32: return static_cast<int32_t>(v);
    case gu::output_kind::boolean_to_bool8: return static_cast<uint8_t>(static_cast<int32_t>(v));
    default: return v;
  }
}

int64_t read_output(std::vector<uint8_t> const& bytes, gu::output_kind kind, uint64_t row)
{
  switch (kind) {
    case gu::output_kind::int64: { int64_t v; std::memcpy(&v, bytes.data() + 8 * row, 8); return v; }
    case gu::output_kind::int32:
    case gu::output_kind::int64_to_int32: { int32_t v; std::memcpy(&v, bytes.data() + 4 * row, 4); return v; }
    case gu::output_kind::int32_to_int16: { int16_t v; std::memcpy(&v, bytes.data() + 2 * row, 2); return v; }
    case gu::output_kind::boolean_to_bool8: return bytes[row];
    default: return 0;
  }
}

run_outcome run_gpu(case_vector const& c, bool narrow)
{
  run_outcome outcome;
  uint64_t const row_base      = narrow ? 37 : 0;
  uint64_t const prefix_chars  = narrow ? 1000 : 0;
  uint64_t const rows          = c.surviving_rows;
  constexpr uint32_t k_guard   = 0x5A5A5A5Au;
  landed const l               = land(c);
  device_memory extent(l.image.size());
  cuda_check(cudaMemcpy(extent.pointer, l.image.data(), l.image.size(), cudaMemcpyHostToDevice), "copy extent");
  std::vector<dir::GpuChunkSegment> segments = l.segments;
  for (auto& s : segments) { s.extent_address = reinterpret_cast<uint64_t>(extent.pointer); }

  dir::GpuLogicalRowGroup rg{};
  rg.version        = dir::GPU_UNPACK_DIRECTORY_VERSION;
  rg.surviving_rows = rows;
  rg.column_count   = static_cast<uint32_t>(l.columns.size());
  rg.segment_count  = static_cast<uint32_t>(segments.size());
  rg.columns        = l.columns.data();
  rg.segments       = segments.data();

  // Outputs, prefilled with guard bytes so writes outside this row group's rows show up.
  size_t const columns = l.columns.size();
  std::vector<gu::column_output> outputs(columns);
  std::vector<std::unique_ptr<device_memory>> values(columns), masks(columns), offsets(columns), chars(columns);
  std::vector<bool> nullable(columns, false);
  for (size_t col = 0; col < columns; ++col) {
    for (auto const& seg : c.columns[col].segments) { nullable[col] = nullable[col] || seg.nullable; }
    gu::column_output& o = outputs[col];
    o.kind               = kind_of(c.columns[col].hw_type, narrow);
    o.row_base           = row_base;
    if (o.kind == gu::output_kind::string) {
      offsets[col] = std::make_unique<device_memory>((row_base + rows + 1) * 4);
      std::vector<int32_t> fill(row_base + rows + 1, -7);
      fill[row_base] = static_cast<int32_t>(prefix_chars);
      cuda_check(cudaMemcpy(offsets[col]->pointer, fill.data(), fill.size() * 4, cudaMemcpyHostToDevice), "offsets");
      o.offsets          = static_cast<int32_t*>(offsets[col]->pointer);
      o.continue_offsets = narrow ? 1 : 0;
    } else {
      size_t const bytes = (row_base + rows) * width_of(o.kind);
      values[col]        = std::make_unique<device_memory>(bytes);
      cuda_check(cudaMemset(values[col]->pointer, 0xCD, bytes == 0 ? 1 : bytes), "values");
      o.values = values[col]->pointer;
    }
    if (nullable[col]) {
      size_t const words = (row_base + rows + 31) / 32 + 1;
      masks[col]         = std::make_unique<device_memory>(words * 4);
      std::vector<uint32_t> fill(words, k_guard);
      cuda_check(cudaMemcpy(masks[col]->pointer, fill.data(), words * 4, cudaMemcpyHostToDevice), "mask");
      o.null_mask = static_cast<uint32_t*>(masks[col]->pointer);
    }
  }

  // Decode, read the character ends, allocate the characters, copy them.
  cudaStream_t stream = nullptr;
  cuda_check(cudaStreamCreate(&stream), "stream");
  device_memory workspace(gu::unpacker::workspace_bytes(rg));
  gu::unpacker unpacker(rg, outputs, workspace.pointer, gu::unpacker::workspace_bytes(rg));
  unpacker.enqueue_decode(stream);
  gu::unpack_results results = unpacker.read_results_synchronously(stream);
  if (results.ok() && unpacker.has_string_columns()) {
    for (size_t col = 0; col < columns; ++col) {
      if (outputs[col].kind != gu::output_kind::string) { continue; }
      uint64_t const capacity = results.columns[col].char_end;
      chars[col]              = std::make_unique<device_memory>(capacity);
      cuda_check(cudaMemset(chars[col]->pointer, 0xEE, capacity == 0 ? 1 : capacity), "chars");
      outputs[col].chars          = static_cast<uint8_t*>(chars[col]->pointer);
      outputs[col].chars_capacity = capacity;
    }
    unpacker.enqueue_string_characters(outputs, stream);
    results = unpacker.read_results_synchronously(stream);
  }
  cuda_check(cudaStreamDestroy(stream), "stream destroy");
  if (!results.ok()) {
    outcome.gpu_error = results.message();
    return outcome;
  }
  outcome.unpacked = true;
  if (!c.cpu_ok) { return outcome; }

  // Compare every column with the CPU rows.
  auto mismatch = [&](size_t col, std::string const& what) {
    if (outcome.mismatch.empty()) { outcome.mismatch = "column " + std::to_string(col) + ": " + what; }
  };
  for (size_t col = 0; col < columns && outcome.mismatch.empty(); ++col) {
    gpu_unpack_test::expected_column const& e = c.expected[col];
    gu::column_output const& o                = outputs[col];
    if (e.rows != rows) { mismatch(col, "CPU rows " + std::to_string(e.rows) + " != surviving rows"); continue; }
    uint64_t cpu_nulls = 0;
    for (uint32_t r = 0; r < rows; ++r) { cpu_nulls += e.has_nulls && !((e.validity[r / 8] >> (r % 8)) & 1u); }
    if (results.columns[col].null_count != cpu_nulls) {
      mismatch(col, "null count " + std::to_string(results.columns[col].null_count) + " != CPU " + std::to_string(cpu_nulls));
    }
    if (nullable[col]) {
      size_t const words = (row_base + rows + 31) / 32 + 1;
      std::vector<uint32_t> mask(words);
      cuda_check(cudaMemcpy(mask.data(), masks[col]->pointer, words * 4, cudaMemcpyDeviceToHost), "mask back");
      for (uint64_t b = 0; b < words * 32; ++b) {
        bool const gpu = (mask[b / 32] >> (b % 32)) & 1u;
        bool expect    = (k_guard >> (b % 32)) & 1u;  // untouched outside the rows
        if (b >= row_base && b < row_base + rows) {
          uint64_t const r = b - row_base;
          expect           = !e.has_nulls || ((e.validity[r / 8] >> (r % 8)) & 1u);
        }
        if (gpu != expect) { mismatch(col, "null mask bit " + std::to_string(b)); break; }
      }
    } else if (e.has_nulls) {
      mismatch(col, "CPU has NULLs in a column without nullable segments");
    }
    if (o.kind == gu::output_kind::string) {
      std::vector<int32_t> offs(row_base + rows + 1);
      cuda_check(cudaMemcpy(offs.data(), o.offsets, offs.size() * 4, cudaMemcpyDeviceToHost), "offsets back");
      for (uint64_t r = 0; r < row_base; ++r) {
        if (offs[r] != -7) { mismatch(col, "offset before the row base overwritten"); break; }
      }
      for (uint64_t r = 0; r <= rows; ++r) {
        if (static_cast<int64_t>(offs[row_base + r]) - static_cast<int64_t>(prefix_chars) != static_cast<int64_t>(e.offsets[r])) {
          mismatch(col, "offset " + std::to_string(r) + " = " + std::to_string(offs[row_base + r]) + ", CPU " +
                          std::to_string(e.offsets[r]) + " + " + std::to_string(prefix_chars));
          break;
        }
      }
      uint64_t const end = results.columns[col].char_end;
      if (end != prefix_chars + e.chars.size()) { mismatch(col, "char_end " + std::to_string(end)); }
      std::vector<uint8_t> got(end);
      if (end > 0) { cuda_check(cudaMemcpy(got.data(), o.chars, end, cudaMemcpyDeviceToHost), "chars back"); }
      for (uint64_t i = 0; i < prefix_chars && i < end; ++i) {
        if (got[i] != 0xEE) { mismatch(col, "character before the row group's prefix end overwritten"); break; }
      }
      if (end == prefix_chars + e.chars.size() && std::memcmp(got.data() + prefix_chars, e.chars.data(), e.chars.size()) != 0) {
        mismatch(col, "characters differ");
      }
    } else {
      size_t const width = width_of(o.kind);
      std::vector<uint8_t> got((row_base + rows) * width);
      if (!got.empty()) { cuda_check(cudaMemcpy(got.data(), o.values, got.size(), cudaMemcpyDeviceToHost), "values back"); }
      for (size_t i = 0; i < row_base * width; ++i) {
        if (got[i] != 0xCD) { mismatch(col, "value before the row base overwritten"); break; }
      }
      if (!narrow && std::memcmp(got.data(), e.values.data(), rows * width) != 0) {
        mismatch(col, "value bytes differ");
      }
      for (uint32_t r = 0; r < rows; ++r) {
        if (read_output(got, o.kind, row_base + r) != converted(e, c.columns[col].hw_type, o.kind, r)) {
          mismatch(col, "row " + std::to_string(r) + " value differs");
          break;
        }
      }
    }
  }
  return outcome;
}

}  // namespace

int main(int argc, char** argv)
{
  // With `--capture DIR...` the cases are the row groups a card run saved (ESPRESSO_STAGE4_DUMP_DIR), not the
  // synthetic ones.
  std::vector<std::string> capture_roots;
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--capture") { continue; }
    capture_roots.push_back(argv[i]);
  }
  bool const captured = argc > 1 && std::string(argv[1]) == "--capture";
  if (argc > 1 && !captured) {
    std::fprintf(stderr, "usage: test_gpu_unpack_equivalence [--capture DIR...]\n");
    return 2;
  }
  int failures = 0;
  std::vector<uint64_t> passed_pages(7, 0);
  std::map<std::string, uint64_t> passed_variants;
  std::vector<case_vector> const cases =
    captured ? gpu_unpack_test::load_captured_cases(capture_roots) : gpu_unpack_test::build_cases();
  if (cases.empty()) {
    std::printf("no cases\nSOME_FAILED\n");
    return 1;
  }
  for (case_vector const& c : cases) {
    std::string pages;
    for (size_t k = 0; k < c.page_kinds.size(); ++k) {
      if (c.page_kinds[k] > 0) { pages += std::string(pages.empty() ? "" : ", ") + gpu_unpack_test::encoding_name(k) + "=" + std::to_string(c.page_kinds[k]); }
    }
    std::string const cpu = c.cpu_ok ? std::string("ok") : "rejects (" + c.cpu_error + ")";
    std::printf("CASE %s: %s\n  rows=%llu pages: %s\n  cpu: %s\n", c.name.c_str(), c.covers.c_str(),
                static_cast<unsigned long long>(c.surviving_rows), pages.c_str(), cpu.c_str());
    // Three kinds of case: a GPU limit (the GPU must report its code), a malformed chunk (both must reject), and a
    // well-formed one (the CPU must accept it and the GPU must give the same bytes).
    bool const compare = c.expected_gpu_error == 0 && !c.expect_cpu_reject;
    bool case_ok       = true;
    for (bool narrow : {false, true}) {
      if (!compare && narrow) { continue; }
      run_outcome o;
      try {
        o = run_gpu(c, narrow);
      } catch (std::exception const& e) {
        o.gpu_error = std::string("exception: ") + e.what();
      }
      bool pass = false;
      std::string detail;
      if (c.expected_gpu_error != 0) {
        std::string const code = "(code " + std::to_string(c.expected_gpu_error) + ",";
        pass   = !o.unpacked && o.gpu_error.find(code) != std::string::npos;
        detail = o.unpacked ? "GPU accepted it" : ("GPU reports: " + o.gpu_error);
      } else if (c.expect_cpu_reject) {
        pass   = !c.cpu_ok && !o.unpacked;
        detail = c.cpu_ok      ? "the corruption did not take: the CPU accepts the chunk"
                 : o.unpacked ? "GPU accepted a chunk the CPU rejects"
                              : ("GPU rejects: " + o.gpu_error);
      } else {
        pass   = c.cpu_ok && o.unpacked && o.mismatch.empty();
        detail = !c.cpu_ok    ? "the CPU rejects a well-formed case (test vector defect)"
                 : !o.unpacked ? ("GPU error: " + o.gpu_error)
                               : (o.mismatch.empty() ? "byte-identical to CPU" : o.mismatch);
      }
      std::printf("  %s %s: %s\n", pass ? "PASS" : "FAIL", narrow ? "narrowed outputs at row 37" : "native outputs at row 0",
                  detail.c_str());
      case_ok = case_ok && pass;
    }
    if (!case_ok) { ++failures; }
    if (case_ok && compare) {
      for (size_t k = 0; k < c.page_kinds.size(); ++k) { passed_pages[k] += c.page_kinds[k]; }
      for (auto const& [variant, count] : c.page_variants) { passed_variants[variant] += count; }
    }
  }
  std::printf("SUMMARY: %zu cases, %d failed\n", cases.size(), failures);
  std::printf("pages of well-formed passing cases, by output encoding:");
  for (size_t k = 0; k < passed_pages.size(); ++k) {
    std::printf(" %s=%llu", gpu_unpack_test::encoding_name(k), static_cast<unsigned long long>(passed_pages[k]));
  }
  std::printf("\npage variants of well-formed passing cases (byte-identical to the CPU):\n");
  for (auto const& [variant, count] : passed_variants) {
    std::printf("  %6llu  %s\n", static_cast<unsigned long long>(count), variant.c_str());
  }
  std::printf("%s\n", failures == 0 ? "ALL_PASS" : "SOME_FAILED");
  return failures == 0 ? 0 : 1;
}
