/*
 * Host runtime of the eight mango SmartSSD FPGAs running the five-stage page core scan engine
 * (`fsc_engine_build.xclbin`: engine_feeder -> fsc_engine_kernel -> two engine_drain units), Key Idea 1, and with
 * `Options::compact_tiles` Key Idea 2 (projected chunks leave the engine as compact tiles).
 *
 * Purpose:
 *   Scan one Parquet file on the SmartSSD that stores it. The host reads the needed column chunks from the card's own
 *   NVMe SSD straight into the card's DRAM (NVMe-to-FPGA peer-to-peer O_DIRECT reads into an XRT p2p buffer), runs
 *   the scan engine there (decode, filter, project), copies the engine's output (main stream with the output regions
 *   and the region index, chars stream with string bytes) into pinned host memory, and returns it with the parsed
 *   index. Every transfer is host-initiated.
 *
 * Output format: `gpu-smartssd-olap/fpga-offloading/five-stage-page-core/rtl/synth/fsc_engine_kernel.sv` (file head).
 * Card map: mount /mnt/dpu-olap/lake8/d<i> is served by the FPGA user function in `kCardBdfs[i]` (mango, after the
 *   2026-11-04 PCIe re-enumeration); `mango_gate_8cards.sh` checks this map before every campaign.
 * Threads: `scan()` is thread-safe. Each card has `slots_per_card` buffer sets; input reads and output copies of
 *   different slots overlap, kernel runs on one card are serialized (one compute-unit set per card).
 * Errors: every failure (unknown drive, buffer too small, kernel error code, timeout) throws std::runtime_error.
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace sirius::flowcsd::csd {

/// Physical types as the scan engine's job header encodes them.
enum class PhysicalType : std::uint32_t { INT32 = 0, INT64 = 1, BYTE_ARRAY = 2 };

/// Inclusive 64-bit interval; a predicate keeps a row if its value falls in any interval of the chunk.
struct Interval {
  std::int64_t low  = 0;
  std::int64_t high = 0;
};

/// One column chunk of one row group, as a scan job.
struct ChunkJob {
  std::uint32_t chunk_id = 0;  ///< unique within the file request; index records name it
  std::uint32_t row_group = 0;
  std::uint64_t rows = 0;
  PhysicalType type = PhysicalType::INT32;
  bool snappy = false;
  std::uint32_t max_definition_level = 0;
  std::uint64_t file_offset = 0;         ///< first byte of the chunk (its dictionary page if it has one)
  std::uint64_t bytes = 0;               ///< total compressed size of the chunk
  std::uint64_t uncompressed_bytes = 0;  ///< total uncompressed size of the chunk (for BAR1 wave/slice sizing)
  bool predicate = false;                ///< true: evaluate `intervals` (or external bitmap) into the row-group bit-vector
  std::uint8_t bitmap_mode = 0;   ///< 0: column chunk, 1: external bitmap LOAD, 2: external bitmap AND
  /// When true on a projected chunk, override `compact_tiles_mode` to `0` (raw stream) for ONLY this chunk so strings
  /// `> 128 B` stream out via `chars_gearbox` without hitting the transcoder's 128 B per-string limit.
  bool force_raw_chunk = false;
  bool has_device_bitmap = false;              ///< GPU-resident external bitmap (`GpuSplitScanOptions::d_ext_bitmaps`)
  std::uint32_t device_bitmap_offset = 0;      ///< byte offset into `d_ext_bitmaps` (`64 B`-aligned)
  std::vector<std::uint8_t> external_bitmap;  ///< host-side bitmap (placed 64 B-aligned in card DRAM after extents)
  std::vector<Interval> intervals;
};

/// One row group: predicate chunks first, then projected chunks (the engine applies the bit-vector to projections).
struct RowGroupJob {
  std::uint32_t row_group = 0;
  std::uint64_t rows = 0;
  std::vector<ChunkJob> chunks;
  std::uint32_t expected_surviving_rows = 0;  ///< known survivor count in Pass-2 `BITMAP_LOAD` (`0` = unknown)
};

struct FileScanRequest {
  std::string path;  ///< Parquet file under /mnt/dpu-olap/lake8/d<i>/
  std::vector<RowGroupJob> row_groups;
};

enum RegionKind : std::uint32_t {
  REGION_FIXED     = 1,  ///< surviving values, `width` bytes each
  REGION_DICT      = 2,  ///< `dict_entries` entries (`width` bytes; 0 = string entries) then 4 B codes
  REGION_STRING    = 3,  ///< 4 B cumulative end offsets in main, bytes in chars
  REGION_BITVECTOR = 4,  ///< row-group bit-vector, ceil(elements / 8) bytes
};

enum RegionFlag : std::uint32_t {
  FLAG_PLAIN_VALUES  = 1,
  FLAG_DICT_CODES    = 2,
  FLAG_DICTIONARY    = 4,
  /// Key Idea 2: after the dictionary entries (if any) the region holds compact tiles, not values or offsets;
  /// `elements` is the tiles' row count and string bytes are inside the tiles (no chars bytes).
  FLAG_COMPACT_TILES = 8,
};

/// One region of the output, as the engine's 64-byte index record describes it.
struct IndexRecord {
  std::uint32_t kind = 0, width = 0, chunk_id = 0, row_group = 0, elements = 0, dict_entries = 0;
  std::uint32_t selected = 0, flags = 0;
  std::uint64_t main_offset = 0, main_bytes = 0, chars_offset = 0, chars_bytes = 0;
};

/// Counters of the engine's statistics beat.
struct ScanStats {
  std::uint64_t engine_cycles = 0, selected_rows = 0, data_output_bytes = 0, dram_output_bytes = 0;
  std::uint64_t records = 0, string_beats = 0, main_data_beats = 0, chars_data_beats = 0;
  std::uint32_t index_records = 0, error_code = 0;
};

/// Host wall times of the three steps of one file scan (CLOCK_MONOTONIC, nanoseconds) and the bytes moved.
struct ScanTiming {
  std::uint64_t ssd_to_fpga_ns = 0, fpga_kernel_ns = 0, fpga_to_host_ns = 0;
  std::uint64_t input_bytes = 0;   ///< bytes read from the SSD into card DRAM (4 KiB-aligned extents)
  std::uint64_t output_bytes = 0;  ///< bytes copied from card DRAM to host memory
};

class Runtime;

/// Output of one file scan in pinned host memory. Keeps its card buffer set until destroyed.
class FileScanResult {
 public:
  ~FileScanResult();
  FileScanResult(FileScanResult const&)            = delete;
  FileScanResult& operator=(FileScanResult const&) = delete;

  [[nodiscard]] std::uint8_t const* main() const noexcept { return main_; }    ///< main data beats
  [[nodiscard]] std::uint8_t const* chars() const noexcept { return chars_; }  ///< chars data beats
  [[nodiscard]] std::vector<IndexRecord> const& index() const noexcept { return index_; }
  [[nodiscard]] ScanStats const& stats() const noexcept { return stats_; }
  [[nodiscard]] ScanTiming const& timing() const noexcept { return timing_; }
  [[nodiscard]] int card() const noexcept { return card_; }

 private:
  friend class Runtime;
  FileScanResult() = default;
  Runtime* runtime_ = nullptr;
  int card_ = -1;
  int slot_ = -1;
  std::uint8_t const* main_  = nullptr;
  std::uint8_t const* chars_ = nullptr;
  std::vector<IndexRecord> index_;
  ScanStats stats_{};
  ScanTiming timing_{};
};

class Runtime {
 public:
  struct Options {
    std::string xclbin_path;                         ///< the engine bitstream (already programmed or loaded here)
    unsigned slots_per_card       = 3;
    /// Key Idea 2: ask for compact tiles (job header mode 2) and write the static FSST symbol table
    /// (csd_fsst_static_table.hpp) into the transcoder before every scan. Needs a bitstream built with the
    /// transcoder; a Key Idea 1 bitstream answers with an engine error code. Set it with `use_compact_tiles()`.
    bool compact_tiles             = false;
    std::uint32_t compact_tiles_mode = 0;  ///< 0: raw rows, 2: v3 static FSST, 3: v3 Len-BP+raw, 4: v5 Delta-FOR+ROM-FSST, 5: v5 Value-FOR+ROM-FSST
    // Sizes cover every TPC-H SF100 file scan (<= 143 MiB) AND every ClickBench 1x file scan (<= 290 MiB in Q23 SELECT *).
    // Per card: 3 x (384 + 128 + 256) MiB = 2.25 GiB (KI1) or 3 x (384 + 256 + 128) MiB = 2.25 GiB (KI2) of 4 GiB DRAM.
    std::uint64_t input_slot_bytes = 384ULL << 20;   ///< card DRAM for one file's chunk extents
    std::uint64_t main_slot_bytes  = 128ULL << 20;   ///< card DRAM and pinned host memory, power of two
    std::uint64_t chars_slot_bytes = 256ULL << 20;   ///< card DRAM and pinned host memory, power of two

    /// Turn Key Idea 2 on with output slots for the tile mode; compact tiles carry the string bytes in the main
    /// stream and the chars stream is left with dictionary strings only.
    ///   mode 2 (static FSST tiles): 256 MiB main + 128 MiB chars, the sizes the board checks ran with (largest
    ///     SF100 Q1-Q22 file output 196,127,788 B, q10 customer, from the model run of that mode).
    ///   mode 3 (Len-BP + raw tiles): 512 MiB main + 16 MiB chars. PROVISIONAL, NOT MEASURED: no SF100 model run
    ///     of mode 3 exists yet. An output that does not fit stops the scan with an error (see `scan`).
    ///   mode 4 / 5 (`lightweight_integrated_kernel` v5 `0xC7` tiles: Delta-FOR `4` or Value-FOR `5`, Dict-BP, ROM-FSST):
    ///     256 MiB main + 128 MiB chars; ROM-FSST tables are baked into the bitstream, so no symbol-table job beats
    ///     are sent.
    void use_compact_tiles(std::uint32_t mode = 2)
    {
      compact_tiles      = (mode != 0);
      compact_tiles_mode = mode;
      main_slot_bytes    = (mode == 3 ? 512ULL : 256ULL) << 20;
      chars_slot_bytes   = (mode == 3 ? 16ULL : 128ULL) << 20;
    }
    /// Called once per pinned host buffer (for example cudaHostRegister) before XRT wraps it.
    std::function<void(void*, std::size_t)> register_host_memory;
  };

  /// Open all eight cards, load the bitstream (a no-op when it is already programmed), and allocate the buffers.
  static Runtime& open(Options const& options);
  /// The runtime opened by `open`; throws if `open` has not run.
  static Runtime& get();

  /// Card index (0..7) of a file under /mnt/dpu-olap/lake8/d<i>/; throws for any other path.
  [[nodiscard]] static int card_of(std::string const& path);

  /// Scan one file on its card and return the output in pinned host memory.
  [[nodiscard]] std::unique_ptr<FileScanResult> scan(FileScanRequest const& request);

  ~Runtime();

 private:
  friend class FileScanResult;
  struct Impl;
  explicit Runtime(Options const& options);
  void release(int card, int slot);
  std::unique_ptr<Impl> impl_;
};

/// Prepared job descriptor stream and card-DRAM input layout of one FileScanRequest (shared by `Runtime::scan` and
/// offline descriptor byte-verification in `csd_board_check`).
struct PreparedScanJobs {
  struct Extent {
    std::uint64_t file_start = 0, file_end = 0, buffer_offset = 0;
  };
  struct StagedBitmap {
    std::uint64_t buffer_offset = 0;
    std::uint64_t aligned_bytes = 0;
    std::vector<std::uint8_t> raw_bytes;
  };
  std::vector<Extent> extents;
  std::vector<StagedBitmap> bitmaps;
  std::uint64_t extents_bytes = 0;
  std::uint64_t total_input_bytes = 0;
  unsigned job_count = 0;
  std::vector<std::array<std::uint32_t, 16>> job_words;
};

/// Build the 64-byte job descriptor beats and 64 B-aligned input buffer addresses for @p request.
[[nodiscard]] PreparedScanJobs prepare_scan_jobs(FileScanRequest const& request, std::uint32_t compact_tiles_mode);

/// FPGA user functions of /mnt/dpu-olap/lake8/d0..d7 (serials S6FWNG0R600092, -286, -208, -094, -203, -202, -287,
/// -292), after the 2026-11-04 PCIe re-enumeration. Shared by the host runtime and the Key Idea 3 GPU runtime.
inline constexpr std::array<char const*, 8> kSmartSsdFpgaBdfs = {
  "0000:0d:00.1", "0000:1c:00.1", "0000:21:00.1", "0000:11:00.1",
  "0000:18:00.1", "0000:6d:00.1", "0000:76:00.1", "0000:71:00.1"};

/// Engine statistics from the two drains' summary pairs (each 2 x 64 B, as the drains wrote them). Throws, naming
/// @p what, on a missing summary magic, an engine error code, or a chars beat count that disagrees.
[[nodiscard]] ScanStats parse_scan_summary(std::uint32_t const* main_summary, std::uint32_t const* chars_summary,
                                           std::string const& what);

/// One 64-byte index record of the main stream; throws without the index magic.
[[nodiscard]] IndexRecord parse_index_record(std::uint32_t const* words);

}  // namespace sirius::flowcsd::csd
