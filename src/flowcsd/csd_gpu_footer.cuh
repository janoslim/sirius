/*
 * Key Idea 3 GPU Parquet footer reader, Thrift compact-protocol parser, and row-group statistics pruner
 * (`main.tex` §4.1 step 1: 1 GPU thread per file, zero host `pread`, zero host Thrift parsing).
 *
 * Purpose:
 *   1. `read_file_tails_kernel`: one GPU warp per file reads the last `min(file_bytes, 64 KiB)` of every file in the
 *      table scan simultaneously across all 8 SmartSSDs over `QP_0` into `GpuNvmeView::tail_arena`.
 *   2. `parse_and_prune_footers_kernel`: one GPU thread per file verifies the `"PAR1"` trailer, parses the Thrift
 *      compact `FileMetaData` (`schema` + `row_groups` + `ColumnMetaData` + `Statistics` + `EncodingStats` +
 *      `SizeStatistics`), copies the raw serialized `schema` slice (`<= 2048 B`), and prunes row groups on the GPU
 *      against conjunctive numeric/date/decimal `Interval` predicates and `IS [NOT] NULL` (`null_count`) predicates.
 *
 * Assumptions & Error Handling:
 *   Flat scalar Parquet schemas (no nested `LIST`/`MAP`/`STRUCT` leaf columns), `<= 32` leaf columns, `<= 32` row
 *   groups per file, and footer length `<= 64 KiB - 8 B`. Any violation sets a non-zero `GpuFooterStatus` and stops
 *   the query immediately (no silent fallback to host parsing).
 */
#pragma once

#include "flowcsd/csd_fpga_runtime.hpp"

#ifdef __CUDACC__
#include "flowcsd/csd_gpu_nvme.hpp"
#endif

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace sirius::flowcsd::csd {

inline constexpr std::uint32_t GPU_FOOTER_MAX_LEAF_COLS   = 128;
inline constexpr std::uint32_t GPU_FOOTER_MAX_ROW_GROUPS  = 8;
inline constexpr std::uint32_t GPU_FOOTER_MAX_NAME_BYTES  = 48;
inline constexpr std::uint32_t GPU_FOOTER_MAX_SCHEMA_RAW  = 16384;
inline constexpr std::uint32_t GPU_FOOTER_MAX_STAT_PREDS  = 16;
inline constexpr std::uint32_t GPU_FOOTER_MAX_INTERVALS   = 32;

enum GpuFooterStatus : std::int32_t {
  GPU_FOOTER_OK                  = 0,
  GPU_FOOTER_NVME_ERROR          = 1,
  GPU_FOOTER_BAD_MAGIC           = 2,
  GPU_FOOTER_TOO_LARGE_FOR_TAIL  = 3,
  GPU_FOOTER_TRUNCATED           = 4,
  GPU_FOOTER_MALFORMED           = 5,
  GPU_FOOTER_TOO_MANY_COLUMNS    = 6,
  GPU_FOOTER_TOO_MANY_ROW_GROUPS = 7,
  GPU_FOOTER_NESTED_SCHEMA       = 8,
  GPU_FOOTER_SCHEMA_RAW_TOO_BIG  = 9,
  GPU_FOOTER_PRED_COL_MISSING    = 10,
  GPU_FOOTER_ENCRYPTED           = 11,
};

enum GpuLogicalKind : std::uint8_t {
  GPU_LOGICAL_NONE      = 0,
  GPU_LOGICAL_DECIMAL   = 1,
  GPU_LOGICAL_DATE      = 2,
  GPU_LOGICAL_UTF8      = 3,
  GPU_LOGICAL_INTEGER   = 4,
  GPU_LOGICAL_TIMESTAMP = 5,
};

/// One conjunctive predicate evaluated on row-group statistics on the GPU.
struct GpuStatPredicate {
  char column_name[GPU_FOOTER_MAX_NAME_BYTES] = {};
  std::uint8_t kind = 0;  ///< 0: numeric/date/decimal intervals, 1: IS NULL, 2: IS NOT NULL
  std::uint8_t interval_count = 0;
  Interval intervals[GPU_FOOTER_MAX_INTERVALS] = {};
};

struct GpuStatPruneSpec {
  std::uint32_t count = 0;
  GpuStatPredicate predicates[GPU_FOOTER_MAX_STAT_PREDS] = {};
};

struct GpuLeafSchema {
  char name[GPU_FOOTER_MAX_NAME_BYTES] = {};
  std::int32_t physical_type           = -1;  ///< Parquet Type (1=INT32, 2=INT64, 6=BYTE_ARRAY)
  std::int32_t type_length             = 0;
  std::uint8_t max_definition_level    = 0;   ///< 0=REQUIRED, 1=OPTIONAL
  std::uint8_t logical_kind            = GPU_LOGICAL_NONE;
  std::uint8_t has_logical_annotation  = 0;   ///< 1 when SchemaElement field 10 (logicalType) was present
  std::uint8_t has_field_id            = 0;
  std::int8_t converted_type           = -1;  ///< raw ConvertedType field 6 (-1 when absent)
  std::int8_t int_bit_width            = 0;
  std::uint8_t int_is_signed           = 0;
  std::uint8_t ts_unit                 = 0;   ///< 1=MILLIS, 2=MICROS, 3=NANOS
  std::uint8_t ts_is_utc               = 1;
  std::int32_t decimal_scale           = 0;
  std::int32_t decimal_precision       = 0;
  std::int32_t field_id                = 0;
};

struct GpuChunkMeta {
  std::uint64_t file_offset              = 0;
  std::int64_t data_page_offset          = 0;
  std::int64_t dictionary_page_offset    = 0;
  std::uint64_t compressed_bytes         = 0;
  std::uint64_t uncompressed_bytes       = 0;
  std::uint64_t unencoded_byte_array_len = 0;
  std::uint64_t num_values               = 0;
  std::uint32_t pages_total              = 0;
  std::int32_t physical_type             = -1;
  std::int32_t codec                     = -1;
  std::uint32_t encodings_mask           = 0;
  std::uint32_t data_page_encodings_mask = 0;
  std::uint8_t has_min_max               = 0;
  std::uint8_t has_null_count            = 0;
  std::int64_t min_i64                   = 0;
  std::int64_t max_i64                   = 0;
  std::int64_t null_count                = 0;
};

/// Fixed-size header copied out of each parsed footer during compact GPU->Host D2H transfer.
struct GpuParsedFooterHeader {
  std::int32_t status            = GPU_FOOTER_OK;
  std::int32_t nvme_status       = 0;
  std::uint32_t footer_byte_len  = 0;
  std::uint32_t version          = 1;
  std::uint64_t num_rows         = 0;
  std::uint32_t num_leaf_cols    = 0;
  std::uint32_t num_row_groups   = 0;
  std::uint32_t kept_rg_mask     = 0;  ///< bit `rg` == 1 iff row group `rg` survived GPU statistics pruning
  std::uint32_t raw_schema_len   = 0;
  std::uint8_t root_has_logical  = 0;
  std::uint8_t pad_[7]           = {};
  std::uint64_t rg_rows[GPU_FOOTER_MAX_ROW_GROUPS] = {};
  std::uint64_t rg_total_byte_size[GPU_FOOTER_MAX_ROW_GROUPS] = {};
};

/// Compact host-side parsed footer containing only active columns and row groups (avoids ~450 KB/file D2H bloat).
struct GpuHostParsedFooter {
  std::int32_t status            = GPU_FOOTER_OK;
  std::int32_t nvme_status       = 0;
  std::uint32_t footer_byte_len  = 0;
  std::uint32_t version          = 1;
  std::uint64_t num_rows         = 0;
  std::uint32_t num_leaf_cols    = 0;
  std::uint32_t num_row_groups   = 0;
  std::uint32_t kept_rg_mask     = 0;
  std::uint32_t raw_schema_len   = 0;
  std::uint8_t root_has_logical  = 0;
  std::uint64_t rg_rows[GPU_FOOTER_MAX_ROW_GROUPS] = {};
  std::uint64_t rg_total_byte_size[GPU_FOOTER_MAX_ROW_GROUPS] = {};
  std::vector<std::uint8_t> raw_schema;
  std::vector<GpuLeafSchema> leaves;
  std::vector<GpuChunkMeta> chunks;  ///< flattened `[rg * num_leaf_cols + col]`
};

/// Device-side scratch parsed footer + GPU-pruned row-group bitmask for one Parquet file (in GDDR6).
struct GpuParsedFooter {
  std::int32_t status            = GPU_FOOTER_OK;
  std::int32_t nvme_status       = 0;
  std::uint32_t footer_byte_len  = 0;
  std::uint32_t version          = 1;
  std::uint64_t num_rows         = 0;
  std::uint32_t num_leaf_cols    = 0;
  std::uint32_t num_row_groups   = 0;
  std::uint32_t kept_rg_mask     = 0;  ///< bit `rg` == 1 iff row group `rg` survived GPU statistics pruning
  std::uint32_t raw_schema_len   = 0;
  std::uint8_t root_has_logical  = 0;
  std::uint8_t raw_schema[GPU_FOOTER_MAX_SCHEMA_RAW] = {};
  GpuLeafSchema leaves[GPU_FOOTER_MAX_LEAF_COLS] = {};
  std::uint64_t rg_rows[GPU_FOOTER_MAX_ROW_GROUPS] = {};
  std::uint64_t rg_total_byte_size[GPU_FOOTER_MAX_ROW_GROUPS] = {};
  GpuChunkMeta chunks[GPU_FOOTER_MAX_ROW_GROUPS][GPU_FOOTER_MAX_LEAF_COLS] = {};
};

#ifdef __CUDACC__

namespace gpu_thrift_detail {

constexpr std::uint8_t T_STOP = 0, T_BOOL_TRUE = 1, T_BOOL_FALSE = 2, T_BYTE = 3, T_I16 = 4, T_I32 = 5, T_I64 = 6,
                       T_DOUBLE = 7, T_BINARY = 8, T_LIST = 9, T_SET = 10, T_MAP = 11, T_STRUCT = 12, T_UUID = 13;

__device__ inline std::uint8_t load_uncached(std::uint8_t const* ptr)
{
  return __isGlobal(ptr) ? __ldcg(ptr) : *ptr;
}

struct Cursor {
  std::uint8_t const* cur;
  std::uint8_t const* end;
  bool failed = false;

  __device__ Cursor(std::uint8_t const* b, std::uint8_t const* e) : cur(b), end(e) {}

  __device__ std::uint8_t byte()
  {
    if (cur >= end) {
      failed = true;
      return 0;
    }
    return load_uncached(cur++);
  }

  __device__ std::uint64_t varint()
  {
    std::uint64_t val = 0;
    for (int shift = 0; shift <= 63; shift += 7) {
      std::uint8_t const b = byte();
      val |= std::uint64_t(b & 0x7Fu) << shift;
      if ((b & 0x80u) == 0) { return val; }
    }
    failed = true;
    return val;
  }

  __device__ std::int64_t zigzag()
  {
    std::uint64_t const v = varint();
    return std::int64_t(v >> 1) ^ -std::int64_t(v & 1u);
  }

  __device__ void skip_bytes(std::uint64_t n)
  {
    if (std::uint64_t(end - cur) < n) {
      failed = true;
      cur    = end;
      return;
    }
    cur += n;
  }

  __device__ bool next_field(std::int16_t& last_id, std::int16_t& out_id, std::uint8_t& out_type)
  {
    std::uint8_t const hdr = byte();
    out_type               = hdr & 0x0Fu;
    if (out_type == T_STOP) { return false; }
    std::uint8_t const delta = hdr >> 4;
    out_id                   = delta != 0 ? std::int16_t(last_id + delta) : std::int16_t(zigzag());
    last_id                  = out_id;
    return !failed;
  }

  __device__ std::uint32_t list_header(std::uint8_t& elem_type)
  {
    std::uint8_t const hdr = byte();
    elem_type              = hdr & 0x0Fu;
    std::uint32_t count    = hdr >> 4;
    if (count == 15u) { count = std::uint32_t(varint()); }
    return count;
  }

  /// Iterative Thrift compact value skipper (fixed register stack, zero recursion).
  __device__ void skip_value(std::uint8_t root_type, bool in_container)
  {
    struct Frame {
      std::uint8_t kind;  // 0=struct, 1=list/set, 2=map_key, 3=map_val
      std::uint8_t t1;
      std::uint8_t t2;
      std::uint32_t rem;
    };
    Frame stk[20];
    int sp = 0;
    auto step_type = [&](std::uint8_t tc, bool container_elem) {
      switch (tc) {
        case T_BOOL_TRUE:
        case T_BOOL_FALSE:
          if (container_elem) { skip_bytes(1); }
          return;
        case T_BYTE: skip_bytes(1); return;
        case T_I16:
        case T_I32:
        case T_I64: varint(); return;
        case T_DOUBLE: skip_bytes(8); return;
        case T_UUID: skip_bytes(16); return;
        case T_BINARY: skip_bytes(varint()); return;
        case T_LIST:
        case T_SET: {
          std::uint8_t et = 0;
          std::uint32_t const c = list_header(et);
          if (c > 0) {
            if (sp >= 20) { failed = true; return; }
            stk[sp++] = {1u, et, 0u, c};
          }
          return;
        }
        case T_MAP: {
          std::uint32_t const c = std::uint32_t(varint());
          if (c == 0) { return; }
          std::uint8_t const kv = byte();
          if (sp >= 20) { failed = true; return; }
          stk[sp++] = {2u, std::uint8_t(kv >> 4), std::uint8_t(kv & 0x0Fu), c};
          return;
        }
        case T_STRUCT: {
          if (sp >= 20) { failed = true; return; }
          stk[sp++] = {0u, 0u, 0u, 0u};
          return;
        }
        default: failed = true; return;
      }
    };
    step_type(root_type, in_container);
    while (sp > 0 && !failed) {
      Frame& f = stk[sp - 1];
      if (f.kind == 0u) {
        std::uint8_t const hdr = byte();
        if (hdr == T_STOP) {
          --sp;
          continue;
        }
        if ((hdr >> 4) == 0u) { (void)zigzag(); }
        step_type(hdr & 0x0Fu, false);
      } else if (f.kind == 1u) {
        std::uint8_t const et = f.t1;
        if (--f.rem == 0u) { --sp; }
        step_type(et, true);
      } else if (f.kind == 2u) {
        f.kind = 3u;
        step_type(f.t1, true);
      } else {
        std::uint8_t const vt = f.t2;
        if (--f.rem == 0u) {
          --sp;
        } else {
          f.kind = 2u;
        }
        step_type(vt, true);
      }
    }
  }
};

__device__ inline bool cstr_equals(char const* a, char const* b)
{
  for (std::uint32_t i = 0; i < GPU_FOOTER_MAX_NAME_BYTES; ++i) {
    if (a[i] != b[i]) { return false; }
    if (a[i] == '\0') { return true; }
  }
  return true;
}

__device__ inline std::int64_t read_le_signed(std::uint8_t const* p, std::uint32_t len)
{
  if (len == 4u) {
    std::uint32_t v = 0;
    for (int i = 0; i < 4; ++i) { v |= std::uint32_t(load_uncached(p + i)) << (8 * i); }
    return std::int64_t(std::int32_t(v));
  }
  std::uint64_t v = 0;
  for (int i = 0; i < 8; ++i) { v |= std::uint64_t(load_uncached(p + i)) << (8 * i); }
  return std::int64_t(v);
}

/// Parse `LogicalType` union struct (`SchemaElement` field 10).
__device__ inline void parse_logical_type(Cursor& c, GpuLeafSchema& leaf)
{
  std::int16_t last = 0, fid = 0;
  std::uint8_t ftype = 0;
  while (c.next_field(last, fid, ftype)) {
    if (fid == 1 && ftype == T_STRUCT) {
      leaf.logical_kind = GPU_LOGICAL_UTF8;
      c.skip_value(ftype, false);
    } else if (fid == 5 && ftype == T_STRUCT) {
      leaf.logical_kind = GPU_LOGICAL_DECIMAL;
      std::int16_t dlast = 0, dfid = 0;
      std::uint8_t dftype = 0;
      while (c.next_field(dlast, dfid, dftype)) {
        if (dfid == 1 && dftype == T_I32) {
          leaf.decimal_scale = std::int32_t(c.zigzag());
        } else if (dfid == 2 && dftype == T_I32) {
          leaf.decimal_precision = std::int32_t(c.zigzag());
        } else {
          c.skip_value(dftype, false);
        }
      }
    } else if (fid == 6 && ftype == T_STRUCT) {
      leaf.logical_kind = GPU_LOGICAL_DATE;
      c.skip_value(ftype, false);
    } else if (fid == 8 && ftype == T_STRUCT) {
      leaf.logical_kind = GPU_LOGICAL_TIMESTAMP;
      leaf.ts_is_utc    = 1u;
      leaf.ts_unit      = 2u;  // default MICROS if unit omitted
      std::int16_t tlast = 0, tfid = 0;
      std::uint8_t tftype = 0;
      while (c.next_field(tlast, tfid, tftype)) {
        if (tfid == 1 && (tftype == T_BOOL_TRUE || tftype == T_BOOL_FALSE)) {
          leaf.ts_is_utc = (tftype == T_BOOL_TRUE) ? 1u : 0u;
        } else if (tfid == 2 && tftype == T_STRUCT) {
          std::int16_t ulast = 0, ufid = 0;
          std::uint8_t uftype = 0;
          while (c.next_field(ulast, ufid, uftype)) {
            if (ufid == 1 && uftype == T_STRUCT) { leaf.ts_unit = 1u; }       // MILLIS
            else if (ufid == 2 && uftype == T_STRUCT) { leaf.ts_unit = 2u; }  // MICROS
            else if (ufid == 3 && uftype == T_STRUCT) { leaf.ts_unit = 3u; }  // NANOS
            c.skip_value(uftype, false);
          }
        } else {
          c.skip_value(tftype, false);
        }
      }
    } else if (fid == 10 && ftype == T_STRUCT) {
      leaf.logical_kind = GPU_LOGICAL_INTEGER;
      std::int16_t ilast = 0, ifid = 0;
      std::uint8_t iftype = 0;
      while (c.next_field(ilast, ifid, iftype)) {
        if (ifid == 1 && iftype == T_BYTE) {
          leaf.int_bit_width = std::int8_t(c.byte());
        } else if (ifid == 2 && (iftype == T_BOOL_TRUE || iftype == T_BOOL_FALSE)) {
          leaf.int_is_signed = (iftype == T_BOOL_TRUE) ? 1u : 0u;
        } else {
          c.skip_value(iftype, false);
        }
      }
    } else {
      c.skip_value(ftype, false);
    }
  }
}

/// Parse `SchemaElement` list (`FileMetaData` field 2) and capture exact raw serialized schema slice.
__device__ inline void parse_schema_list(Cursor& c, GpuParsedFooter& out)
{
  std::uint8_t const* const raw_begin = c.cur;
  std::uint8_t elem_type              = 0;
  std::uint32_t const count           = c.list_header(elem_type);
  if (elem_type != T_STRUCT || count < 2u) {
    out.status = GPU_FOOTER_MALFORMED;
    return;
  }
  std::uint32_t root_children = 0;
  std::uint32_t leaf_idx      = 0;
  for (std::uint32_t e = 0; e < count && !c.failed; ++e) {
    GpuLeafSchema leaf{};
    std::int32_t repetition = 0;
    std::int32_t children   = 0;
    std::int16_t last = 0, fid = 0;
    std::uint8_t ftype = 0;
    while (c.next_field(last, fid, ftype)) {
      if (fid == 1 && ftype == T_I32) {
        leaf.physical_type = std::int32_t(c.zigzag());
      } else if (fid == 2 && ftype == T_I32) {
        leaf.type_length = std::int32_t(c.zigzag());
      } else if (fid == 3 && ftype == T_I32) {
        repetition = std::int32_t(c.zigzag());
      } else if (fid == 4 && ftype == T_BINARY) {
        std::uint64_t const nlen = c.varint();
        if (std::uint64_t(c.end - c.cur) < nlen) {
          c.failed = true;
          break;
        }
        std::uint32_t const copy_len =
          nlen < (GPU_FOOTER_MAX_NAME_BYTES - 1u) ? std::uint32_t(nlen) : (GPU_FOOTER_MAX_NAME_BYTES - 1u);
        for (std::uint32_t i = 0; i < copy_len; ++i) { leaf.name[i] = char(load_uncached(c.cur + i)); }
        leaf.name[copy_len] = '\0';
        c.skip_bytes(nlen);
      } else if (fid == 5 && ftype == T_I32) {
        children = std::int32_t(c.zigzag());
      } else if (fid == 6 && ftype == T_I32) {
        leaf.converted_type = std::int8_t(c.zigzag());
        if (leaf.logical_kind == GPU_LOGICAL_NONE) {
          if (leaf.converted_type == 5) {
            leaf.logical_kind = GPU_LOGICAL_DECIMAL;
          } else if (leaf.converted_type == 6) {
            leaf.logical_kind = GPU_LOGICAL_DATE;
          } else if (leaf.converted_type == 0) {
            leaf.logical_kind = GPU_LOGICAL_UTF8;
          } else if (leaf.converted_type == 9) {
            leaf.logical_kind = GPU_LOGICAL_TIMESTAMP;
            leaf.ts_unit      = 1u;
          } else if (leaf.converted_type == 10) {
            leaf.logical_kind = GPU_LOGICAL_TIMESTAMP;
            leaf.ts_unit      = 2u;
          } else if (leaf.converted_type >= 11 && leaf.converted_type <= 18) {
            leaf.logical_kind  = GPU_LOGICAL_INTEGER;
            leaf.int_is_signed = (leaf.converted_type >= 15) ? 1u : 0u;
            int const idx      = (leaf.converted_type >= 15) ? (leaf.converted_type - 15) : (leaf.converted_type - 11);
            leaf.int_bit_width = std::int8_t(8 << idx);
          }
        }
      } else if (fid == 7 && ftype == T_I32) {
        leaf.decimal_scale = std::int32_t(c.zigzag());
      } else if (fid == 8 && ftype == T_I32) {
        leaf.decimal_precision = std::int32_t(c.zigzag());
      } else if (fid == 9 && ftype == T_I32) {
        leaf.has_field_id = 1u;
        leaf.field_id     = std::int32_t(c.zigzag());
      } else if (fid == 10 && ftype == T_STRUCT) {
        leaf.has_logical_annotation = 1u;
        parse_logical_type(c, leaf);
      } else {
        c.skip_value(ftype, false);
      }
    }
    if (c.failed) {
      out.status = GPU_FOOTER_TRUNCATED;
      return;
    }
    if (e == 0u) {
      root_children        = std::uint32_t(children);
      out.root_has_logical = leaf.has_logical_annotation;
      continue;
    }
    if (children != 0 || repetition == 2) {
      out.status = GPU_FOOTER_NESTED_SCHEMA;
      return;
    }
    if (leaf_idx >= GPU_FOOTER_MAX_LEAF_COLS) {
      out.status = GPU_FOOTER_TOO_MANY_COLUMNS;
      return;
    }
    leaf.max_definition_level = (repetition == 1) ? 1u : 0u;
    out.leaves[leaf_idx++]    = leaf;
  }
  if (leaf_idx != root_children || leaf_idx + 1u != count) {
    out.status = GPU_FOOTER_NESTED_SCHEMA;
    return;
  }
  out.num_leaf_cols = leaf_idx;
  std::uint64_t const raw_len = std::uint64_t(c.cur - raw_begin);
  if (raw_len > GPU_FOOTER_MAX_SCHEMA_RAW) {
    out.status = GPU_FOOTER_SCHEMA_RAW_TOO_BIG;
    return;
  }
  out.raw_schema_len = std::uint32_t(raw_len);
  for (std::uint32_t i = 0; i < out.raw_schema_len; ++i) {
    out.raw_schema[i] = load_uncached(raw_begin + i);
  }
}

/// Parse `Statistics` (`ColumnMetaData` field 12): `min_value`/`max_value` (or fallback `min`/`max`) and `null_count`.
__device__ inline void parse_statistics(Cursor& c, std::int32_t physical_type, GpuChunkMeta& meta)
{
  std::uint32_t const want_bytes = (physical_type == 1) ? 4u : ((physical_type == 2) ? 8u : 0u);
  bool have_exact_min = false, have_exact_max = false;
  bool have_legacy_min = false, have_legacy_max = false;
  std::int64_t legacy_min = 0, legacy_max = 0;

  std::int16_t last = 0, fid = 0;
  std::uint8_t ftype = 0;
  while (c.next_field(last, fid, ftype)) {
    if ((fid == 1 || fid == 2 || fid == 5 || fid == 6) && ftype == T_BINARY) {
      std::uint64_t const blen = c.varint();
      if (std::uint64_t(c.end - c.cur) < blen) {
        c.failed = true;
        return;
      }
      if (want_bytes != 0u && blen == want_bytes) {
        std::int64_t const v = read_le_signed(c.cur, want_bytes);
        if (fid == 1) { legacy_max = v; have_legacy_max = true; }
        if (fid == 2) { legacy_min = v; have_legacy_min = true; }
        if (fid == 5) { meta.max_i64 = v; have_exact_max = true; }
        if (fid == 6) { meta.min_i64 = v; have_exact_min = true; }
      }
      c.skip_bytes(blen);
    } else if (fid == 3 && ftype == T_I64) {
      meta.null_count     = c.zigzag();
      meta.has_null_count = 1u;
    } else {
      c.skip_value(ftype, false);
    }
  }
  if (have_exact_min && have_exact_max) {
    meta.has_min_max = 1u;
  } else if (have_legacy_min && have_legacy_max) {
    meta.min_i64     = legacy_min;
    meta.max_i64     = legacy_max;
    meta.has_min_max = 1u;
  }
}

__device__ inline void parse_column_meta(Cursor& c, std::int32_t schema_type, GpuChunkMeta& meta)
{
  meta.physical_type = schema_type;
  std::int64_t data_off = 0, dict_off = 0;
  std::int16_t last = 0, fid = 0;
  std::uint8_t ftype = 0;
  while (c.next_field(last, fid, ftype)) {
    if (fid == 1 && ftype == T_I32) {
      meta.physical_type = std::int32_t(c.zigzag());
    } else if (fid == 2 && ftype == T_LIST) {
      std::uint8_t et = 0;
      std::uint32_t const n = c.list_header(et);
      for (std::uint32_t i = 0; i < n && !c.failed; ++i) {
        if (et == T_I32) {
          std::int32_t const enc = std::int32_t(c.zigzag());
          if (enc >= 0 && enc < 32) { meta.encodings_mask |= (1u << enc); }
        } else {
          c.skip_value(et, true);
        }
      }
    } else if (fid == 4 && ftype == T_I32) {
      meta.codec = std::int32_t(c.zigzag());
    } else if (fid == 5 && ftype == T_I64) {
      meta.num_values = std::uint64_t(c.zigzag());
    } else if (fid == 6 && ftype == T_I64) {
      meta.uncompressed_bytes = std::uint64_t(c.zigzag());
    } else if (fid == 7 && ftype == T_I64) {
      meta.compressed_bytes = std::uint64_t(c.zigzag());
    } else if (fid == 9 && ftype == T_I64) {
      data_off = c.zigzag();
    } else if (fid == 11 && ftype == T_I64) {
      dict_off = c.zigzag();
    } else if (fid == 12 && ftype == T_STRUCT) {
      parse_statistics(c, meta.physical_type, meta);
    } else if (fid == 13 && ftype == T_LIST) {
      std::uint8_t et = 0;
      std::uint32_t const n = c.list_header(et);
      for (std::uint32_t i = 0; i < n && !c.failed; ++i) {
        if (et != T_STRUCT) {
          c.skip_value(et, true);
          continue;
        }
        std::int32_t ptype = -1, penc = -1, cnt = 0;
        std::int16_t slast = 0, sfid = 0;
        std::uint8_t sftype = 0;
        while (c.next_field(slast, sfid, sftype)) {
          if (sfid == 1 && sftype == T_I32) {
            ptype = std::int32_t(c.zigzag());
          } else if (sfid == 2 && sftype == T_I32) {
            penc = std::int32_t(c.zigzag());
          } else if (sfid == 3 && sftype == T_I32) {
            cnt = std::int32_t(c.zigzag());
          } else {
            c.skip_value(sftype, false);
          }
        }
        if ((ptype == 0 || ptype == 3) && cnt > 0) {
          meta.pages_total += std::uint32_t(cnt);
          if (penc >= 0 && penc < 32) { meta.data_page_encodings_mask |= (1u << penc); }
        }
      }
    } else if (fid == 16 && ftype == T_STRUCT) {
      std::int16_t slast = 0, sfid = 0;
      std::uint8_t sftype = 0;
      while (c.next_field(slast, sfid, sftype)) {
        if (sfid == 1 && sftype == T_I64) {
          std::int64_t const ulen = c.zigzag();
          if (ulen > 0) { meta.unencoded_byte_array_len = std::uint64_t(ulen); }
        } else {
          c.skip_value(sftype, false);
        }
      }
    } else {
      c.skip_value(ftype, false);
    }
  }
  bool const dict_first       = dict_off > 0 && dict_off < data_off;
  meta.data_page_offset       = data_off;
  meta.dictionary_page_offset = dict_off;
  meta.file_offset            = std::uint64_t(dict_first ? dict_off : data_off);
}

__device__ inline void parse_row_groups_list(Cursor& c, GpuParsedFooter& out)
{
  std::uint8_t elem_type    = 0;
  std::uint32_t const count = c.list_header(elem_type);
  if (elem_type != T_STRUCT) {
    out.status = GPU_FOOTER_MALFORMED;
    return;
  }
  if (count > GPU_FOOTER_MAX_ROW_GROUPS) {
    out.status = GPU_FOOTER_TOO_MANY_ROW_GROUPS;
    return;
  }
  out.num_row_groups = count;
  for (std::uint32_t rg = 0; rg < count && !c.failed && out.status == GPU_FOOTER_OK; ++rg) {
    std::int16_t last = 0, fid = 0;
    std::uint8_t ftype = 0;
    while (c.next_field(last, fid, ftype)) {
      if (fid == 1 && ftype == T_LIST) {
        std::uint8_t ct = 0;
        std::uint32_t const ncols = c.list_header(ct);
        if (ct != T_STRUCT || ncols != out.num_leaf_cols) {
          out.status = GPU_FOOTER_MALFORMED;
          return;
        }
        for (std::uint32_t col = 0; col < ncols && !c.failed; ++col) {
          std::int16_t clast = 0, cfid = 0;
          std::uint8_t cftype = 0;
          while (c.next_field(clast, cfid, cftype)) {
            if (cfid == 3 && cftype == T_STRUCT) {
              parse_column_meta(c, out.leaves[col].physical_type, out.chunks[rg][col]);
            } else if (cfid == 8 || cfid == 9) {
              out.status = GPU_FOOTER_ENCRYPTED;
              return;
            } else {
              c.skip_value(cftype, false);
            }
          }
        }
      } else if (fid == 2 && ftype == T_I64) {
        out.rg_total_byte_size[rg] = std::uint64_t(c.zigzag());
      } else if (fid == 3 && ftype == T_I64) {
        out.rg_rows[rg] = std::uint64_t(c.zigzag());
      } else {
        c.skip_value(ftype, false);
      }
    }
  }
  if (c.failed && out.status == GPU_FOOTER_OK) { out.status = GPU_FOOTER_TRUNCATED; }
}

/// Evaluate row-group min/max and null_count pruning on the GPU for one parsed file.
__device__ inline void prune_row_groups(GpuStatPruneSpec const& spec, GpuParsedFooter& out)
{
  std::uint32_t mask = (out.num_row_groups == 32u) ? 0xFFFFFFFFu : ((1u << out.num_row_groups) - 1u);
  for (std::uint32_t p = 0; p < spec.count; ++p) {
    auto const& pred = spec.predicates[p];
    std::int32_t leaf_idx = -1;
    for (std::uint32_t c = 0; c < out.num_leaf_cols; ++c) {
      if (cstr_equals(out.leaves[c].name, pred.column_name)) {
        leaf_idx = std::int32_t(c);
        break;
      }
    }
    if (leaf_idx < 0) {
      out.status = GPU_FOOTER_PRED_COL_MISSING;
      return;
    }
    for (std::uint32_t rg = 0; rg < out.num_row_groups; ++rg) {
      if ((mask & (1u << rg)) == 0u) { continue; }
      auto const& cm       = out.chunks[rg][leaf_idx];
      std::int64_t const n = std::int64_t(out.rg_rows[rg]);
      if (pred.kind == 1u) {
        // IS NULL: prune when null_count == 0.
        if (cm.has_null_count && cm.null_count == 0) { mask &= ~(1u << rg); }
      } else if (pred.kind == 2u) {
        // IS NOT NULL: prune when null_count == rg_rows.
        if (cm.has_null_count && cm.null_count == n) { mask &= ~(1u << rg); }
      } else if (pred.interval_count > 0u) {
        // Range intervals: an all-null row group or a numeric [min, max] disjoint from all intervals cannot match.
        if (cm.has_null_count && cm.null_count == n) {
          mask &= ~(1u << rg);
          continue;
        }
        std::int32_t const ptype = out.leaves[leaf_idx].physical_type;
        if ((ptype == 1 || ptype == 2) && cm.has_min_max && cm.min_i64 <= cm.max_i64) {
          bool any_overlap = false;
          for (std::uint8_t iv = 0; iv < pred.interval_count; ++iv) {
            if (!(cm.max_i64 < pred.intervals[iv].low || cm.min_i64 > pred.intervals[iv].high)) {
              any_overlap = true;
              break;
            }
          }
          if (!any_overlap) { mask &= ~(1u << rg); }
        }
      }
    }
  }
  out.kept_rg_mask = mask;
}

}  // namespace gpu_thrift_detail

/// Step 1a: bounded persistent warps (`<= 192`, 24/card) stride across `0..file_count-1` and read
/// `min(file_bytes, NVME_TAIL_SLOT_BYTES)` directly from SmartSSD NVMe over `QP_0` into `nvme.tail_arena`.
__global__ void read_file_tails_kernel(GpuNvmeView nvme,
                                       std::uint32_t const* file_ids,
                                       std::uint32_t file_count,
                                       std::int32_t* nvme_statuses)
{
  if (threadIdx.x != 0u) { return; }
  for (std::uint32_t idx = blockIdx.x; idx < file_count; idx += gridDim.x) {
    std::uint32_t const file_id   = file_ids[idx];
    std::uint64_t const fbytes    = nvme.file_bytes[file_id];
    std::uint64_t const tail_len  = fbytes < NVME_TAIL_SLOT_BYTES ? fbytes : NVME_TAIL_SLOT_BYTES;
    std::uint64_t const tail_base = fbytes - tail_len;
    auto const& handle            = nvme.handles[file_id];

    std::uint64_t cur   = 0;
    std::int32_t status = NVME_READ_OK;
    while (cur < tail_len) {
      std::uint64_t const ext_end = min(tail_len, nvme_extent_end(handle, tail_base + cur) - tail_base);
      if (ext_end <= cur) {
        status = NVME_READ_LBA_NOT_RESOLVED;
        break;
      }
      std::uint64_t const ask = min(ext_end - cur, NVME_CMD_MAX_BYTES);
      status = nvme_read_file_tail(nvme, blockIdx.x, file_id, tail_base + cur, cur, ask);
      if (status != NVME_READ_OK) { break; }
      cur += ask;
    }
    __threadfence();
    nvme_statuses[idx] = status;
  }
}

/// Step 1b: one GPU thread per file (`1 thread/file`) parses Thrift `FileMetaData` and prunes row groups on the GPU.
__global__ void parse_and_prune_footers_kernel(GpuNvmeView nvme,
                                               std::uint32_t const* file_ids,
                                               std::int32_t const* nvme_statuses,
                                               std::uint32_t file_count,
                                               GpuStatPruneSpec prune_spec,
                                               GpuParsedFooter* out_footers)
{
  std::uint32_t const idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= file_count) { return; }

  GpuParsedFooter& out = out_footers[idx];
  // Caller zeroes `out_footers` via full-bandwidth `cudaMemsetAsync` before launch instead of 1-byte scalar stores.

  if (nvme_statuses[idx] != NVME_READ_OK) {
    out.status      = GPU_FOOTER_NVME_ERROR;
    out.nvme_status = nvme_statuses[idx];
    return;
  }

  std::uint32_t const file_id  = file_ids[idx];
  std::uint64_t const fbytes   = nvme.file_bytes[file_id];
  std::uint64_t const tail_len = fbytes < NVME_TAIL_SLOT_BYTES ? fbytes : NVME_TAIL_SLOT_BYTES;
  if (tail_len < 12u) {
    out.status = GPU_FOOTER_BAD_MAGIC;
    return;
  }

  std::uint8_t const* const slot = nvme.tail_arena + std::uint64_t(file_id) * NVME_TAIL_SLOT_BYTES;
  std::uint8_t const* const trailer = slot + tail_len - 8u;
  if (gpu_thrift_detail::load_uncached(trailer + 4) != 'P' ||
      gpu_thrift_detail::load_uncached(trailer + 5) != 'A' ||
      gpu_thrift_detail::load_uncached(trailer + 6) != 'R' ||
      gpu_thrift_detail::load_uncached(trailer + 7) != '1') {
    out.status = GPU_FOOTER_BAD_MAGIC;
    return;
  }
  std::uint32_t footer_len = 0;
  for (int i = 0; i < 4; ++i) {
    footer_len |= std::uint32_t(gpu_thrift_detail::load_uncached(trailer + i)) << (8 * i);
  }
  if (footer_len == 0u || std::uint64_t(footer_len) + 8u > tail_len) {
    out.status = GPU_FOOTER_TOO_LARGE_FOR_TAIL;
    return;
  }
  out.footer_byte_len = footer_len;

  std::uint8_t const* const fbegin = slot + tail_len - 8u - footer_len;
  std::uint8_t const* const fend   = slot + tail_len - 8u;
  gpu_thrift_detail::Cursor c(fbegin, fend);

  bool schema_parsed = false;
  std::int16_t last = 0, fid = 0;
  std::uint8_t ftype = 0;
  while (out.status == GPU_FOOTER_OK && c.next_field(last, fid, ftype)) {
    if (fid == 1 && ftype == gpu_thrift_detail::T_I32) {
      out.version = std::uint32_t(c.zigzag());
    } else if (fid == 2 && ftype == gpu_thrift_detail::T_LIST) {
      gpu_thrift_detail::parse_schema_list(c, out);
      schema_parsed = true;
    } else if (fid == 3 && ftype == gpu_thrift_detail::T_I64) {
      out.num_rows = std::uint64_t(c.zigzag());
    } else if (fid == 4 && ftype == gpu_thrift_detail::T_LIST) {
      if (!schema_parsed) {
        out.status = GPU_FOOTER_MALFORMED;
        break;
      }
      gpu_thrift_detail::parse_row_groups_list(c, out);
    } else if (fid == 8) {
      out.status = GPU_FOOTER_ENCRYPTED;
      break;
    } else {
      c.skip_value(ftype, false);
    }
  }
  if (c.failed && out.status == GPU_FOOTER_OK) { out.status = GPU_FOOTER_TRUNCATED; }
  if (out.status == GPU_FOOTER_OK && c.cur != fend) { out.status = GPU_FOOTER_MALFORMED; }
  if (out.status == GPU_FOOTER_OK) {
    gpu_thrift_detail::prune_row_groups(prune_spec, out);
  }
}

/// Step 1c: pack only active footer fields (`header + raw_schema + leaves[num_leaf_cols] + chunks[num_rgs][num_leaf_cols]`)
/// into a compact byte buffer so PCIe D2H transfers ~1-2 MB instead of ~130-190 MB of zero padding.
__global__ void pack_parsed_footers_kernel(GpuParsedFooter const* footers,
                                           std::uint32_t file_count,
                                           std::uint8_t* packed_out,
                                           std::uint64_t packed_cap,
                                           std::uint64_t* file_offsets,
                                           std::uint64_t* out_total_bytes)
{
  auto const align8 = [](std::uint64_t v) -> std::uint64_t { return (v + 7ULL) & ~7ULL; };

  // Phase 1 (thread 0): prefix-sum exact packed byte offsets for every file.
  if (threadIdx.x == 0u) {
    std::uint64_t cursor = 0;
    for (std::uint32_t i = 0; i < file_count; ++i) {
      file_offsets[i] = cursor;
      auto const& f   = footers[i];
      std::uint64_t sz = align8(sizeof(GpuParsedFooterHeader));
      if (f.status == GPU_FOOTER_OK) {
        sz += align8(f.raw_schema_len);
        sz += align8(std::uint64_t(f.num_leaf_cols) * sizeof(GpuLeafSchema));
        sz += align8(std::uint64_t(f.num_row_groups) * f.num_leaf_cols * sizeof(GpuChunkMeta));
      }
      cursor += sz;
    }
    *out_total_bytes = cursor;
    __threadfence_system();
  }
  __syncthreads();

  if (*out_total_bytes > packed_cap) { return; }

  // Phase 2 (all 256 threads): copy each file's active fields into `packed_out` in parallel.
  for (std::uint32_t i = threadIdx.x; i < file_count; i += blockDim.x) {
    auto const& f       = footers[i];
    std::uint8_t* dst   = packed_out + file_offsets[i];
    GpuParsedFooterHeader hdr{};
    hdr.status           = f.status;
    hdr.nvme_status      = f.nvme_status;
    hdr.footer_byte_len  = f.footer_byte_len;
    hdr.version          = f.version;
    hdr.num_rows         = f.num_rows;
    hdr.num_leaf_cols    = f.num_leaf_cols;
    hdr.num_row_groups   = f.num_row_groups;
    hdr.kept_rg_mask     = f.kept_rg_mask;
    hdr.raw_schema_len   = f.raw_schema_len;
    hdr.root_has_logical = f.root_has_logical;
    for (std::uint32_t r = 0; r < GPU_FOOTER_MAX_ROW_GROUPS; ++r) {
      hdr.rg_rows[r]            = f.rg_rows[r];
      hdr.rg_total_byte_size[r] = f.rg_total_byte_size[r];
    }
    std::memcpy(dst, &hdr, sizeof(hdr));
    dst += align8(sizeof(hdr));

    if (f.status != GPU_FOOTER_OK) { continue; }
    if (f.raw_schema_len > 0u) { std::memcpy(dst, f.raw_schema, f.raw_schema_len); }
    dst += align8(f.raw_schema_len);
    if (f.num_leaf_cols > 0u) {
      std::size_t const lb = std::size_t(f.num_leaf_cols) * sizeof(GpuLeafSchema);
      std::memcpy(dst, f.leaves, lb);
      dst += align8(lb);
    }
    for (std::uint32_t r = 0; r < f.num_row_groups; ++r) {
      if (f.num_leaf_cols > 0u) {
        std::size_t const cb = std::size_t(f.num_leaf_cols) * sizeof(GpuChunkMeta);
        std::memcpy(dst, f.chunks[r], cb);
        dst += cb;
      }
    }
  }
}

#endif  // __CUDACC__

}  // namespace sirius::flowcsd::csd
