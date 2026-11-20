/*
 * Key Idea 3 end-to-end GPU runtime (`csd_gpu_runtime.hpp`, `main.tex` §4.1 & §4.4.2):
 *   - Start-up: 8 SmartSSD FPGAs (`BAR0` CUs, `BAR4` double-buffered `128 MiB` slots, `BAR2` size-selected `64 KiB`
 *     XDMA C2H chains into `GPU BAR1`) + `GpuNvmeSubsystem` (`QP_0`/`QP_1` user NVMe queues + `FIEMAP` extent cache).
 *   - Per-query:
 *       ① `plan_files_on_gpu`: GPU NVMe tail read (`QP_0`) + 1-thread/file Thrift `FileMetaData` parse & stats prune;
 *       ② `ki3_pipelined_scan_kernel` (768 producer warps + 8 job-stager warps): `>= 4 MiB` coalesced slot batches
 *         streamed over `QP_0`/`QP_1` (`<= 64 KiB` commands) into `BAR4` `Slot 0`/`Slot 1` + GPU `64 B` job beats;
 *       ③ `ki3_pipelined_scan_kernel` (8 consumer warps): overlapped `BAR0` MMIO CU launch & `ap_done` poll;
 *       ④ `ki3_pipelined_scan_kernel` (8 consumer warps): `64 B` drain summary check + `BAR2` XDMA C2H -> `GPU BAR1`;
 *       ⑤ `ki3_parse_and_sum_index_kernel` + `csd_tile_decoder`: GPU `64 B` `IndexRecord` prefix-sum across all 8 CSDs,
 *         single `cudf::table` allocation, and single-pass unpacking directly from `GPU BAR1` (`0` `cudf::concatenate`).
 */
#include "flowcsd/csd_gpu_runtime.hpp"

#include "flowcsd/csd_gpu_footer.cuh"
#include "flowcsd/csd_gpu_nvme.hpp"
#include "flowcsd/flowcsd_stats.hpp"
#include "gpu_driven_xrt.h"
#include "gpu_driven_xrt_device.cuh"
#include "op/scan/csd_fpga_assemble.hpp"
#include "uapi/tutti_snvme.h"
#include "xdma_c2h.h"

#include <cudf/column/column_factories.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/utilities/traits.hpp>

#include <rmm/device_uvector.hpp>

#include <cuda.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <glob.h>
#include <nvtx3/nvToolsExt.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

namespace sirius::flowcsd::csd {
namespace gpu_runtime_detail {

namespace gdx = gpu_driven_xrt;

constexpr std::size_t NUM_CARDS              = kSmartSsdFpgaBdfs.size();
constexpr std::uint64_t BEAT_BYTES           = 64;
constexpr std::uint64_t FILE_ALIGN_BYTES     = 4096;
constexpr std::uint64_t JOB_SLOT_BYTES       = 1ULL << 20;    // 16,384 job beats per slot
constexpr std::uint64_t INPUT_SLOT_BYTES     = 256ULL << 20;  // 256 MiB per double-buffer slot (> max 143 MiB file)
constexpr std::uint64_t BATCH_TARGET_BYTES   = 16ULL << 20;   // >= 4 MiB coalescing threshold (main.tex §4.4.2)
constexpr std::uint64_t SUMMARY_PAIR_BYTES   = 2 * BEAT_BYTES;
constexpr std::uint64_t SUMMARY_SLOT_STRIDE  = 256;           // main pair (128 B) + chars pair (128 B) per slot
constexpr std::uint64_t SUMMARY_REGION_BYTES = 4096;
constexpr std::uint64_t GPU_PAGE_BYTES       = 65536;         // snvme pins GPU memory in 64 KiB pages
constexpr std::uint32_t SIZE_CLASSES         = gdx::MAX_DESCRIPTORS_PER_CHAIN;  // 128 x 64 KiB = 8 MiB
constexpr std::uint64_t CHAIN_PIECE_BYTES    = SIZE_CLASSES * GPU_PAGE_BYTES;
constexpr std::uint32_t XDMA_CHANNEL         = 1;
constexpr unsigned MIN_DEVICE_CONNECTIONS    = 16;
constexpr std::uint64_t CU_TIMEOUT_NS        = 60'000'000'000ULL;
constexpr std::uint64_t CHAIN_TIMEOUT_NS     = 10'000'000'000ULL;
constexpr double KERNEL_WATCHDOG_S           = 120.0;
constexpr double ACCESS_CHECK_TIMEOUT_S      = 1.0;

constexpr std::uint32_t MAX_BATCHES_PER_CARD = 64;
constexpr std::uint32_t MAX_SPLIT_COLS       = 32;
constexpr unsigned CONSUMER_BLOCKS           = 8;    // blocks 0..7: 1 per SmartSSD card
constexpr unsigned PRODUCER_BLOCKS           = 256;  // blocks 8..263: 256 x 3 = 768 NVMe I/O warps (96 warps/card)
constexpr unsigned STREAM_BLOCK_THREADS      = 96;   // 3 warps per block

// Job kinds & magic constants (must match csd_fpga_runtime.cpp and lightweight_integrated_kernel.sv).
constexpr std::uint32_t JOB_ROW_GROUP_START = 0, JOB_CHUNK = 1, JOB_ROW_GROUP_END = 2, JOB_SCAN_END = 3;
constexpr std::uint64_t SUMMARY_MAGIC       = 0xC0DEC0DE57E900ULL;
constexpr std::uint32_t INDEX_MAGIC         = 0x1DE7u;

enum PipelineError : std::int32_t {
  PIPE_OK                  = 0,
  PIPE_NVME_FAILED         = 100,
  PIPE_CU_TIMEOUT          = 101,
  PIPE_BAD_SUMMARY         = 102,
  PIPE_OUTPUT_OVERFLOW     = 103,
  PIPE_XDMA_FAILED         = 104,
  PIPE_INDEX_BAD_MAGIC     = 105,
  PIPE_INDEX_BAD_CHUNK     = 106,
  PIPE_INDEX_BAD_KIND      = 107,
  PIPE_INDEX_BAD_WIDTH     = 108,
  PIPE_INDEX_BAD_FLAGS     = 109,
  PIPE_INDEX_MISSING_COL   = 110,
  PIPE_INDEX_ROW_MISMATCH  = 111,
  PIPE_MALFORMED_COMPACT   = 112,
};

[[noreturn]] void fail(std::string const& message) { throw std::runtime_error("[csd_gpu] " + message); }

void check_cuda(cudaError_t status, std::string const& what)
{
  if (status != cudaSuccess) { fail(what + ": " + cudaGetErrorString(status)); }
}

std::uint64_t round_down(std::uint64_t value, std::uint64_t alignment) { return value / alignment * alignment; }
std::uint64_t round_up(std::uint64_t value, std::uint64_t alignment)
{
  return (value + alignment - 1) / alignment * alignment;
}

/// Byte offsets of one card's BAR4 DRAM window (double-buffered job + input slots, 2x output wrap windows, summaries).
struct WindowLayout {
  std::uint64_t job_slot[2]     = {0, 0};
  std::uint64_t input_slot[2]   = {0, 0};
  std::uint64_t main            = 0;
  std::uint64_t chars           = 0;
  std::uint64_t summary_slot[2] = {0, 0};
  std::uint64_t main_gpu_bytes  = 0;
  std::uint64_t chars_gpu_bytes = 0;
  std::uint64_t main_bar4_bytes = 0;
  std::uint64_t chars_bar4_bytes = 0;
  std::uint64_t bytes           = 0;
};

WindowLayout make_window_layout(std::uint64_t main_gpu_bytes, std::uint64_t chars_gpu_bytes)
{
  WindowLayout w;
  w.job_slot[0]      = 0;
  w.job_slot[1]      = JOB_SLOT_BYTES;
  w.input_slot[0]    = 2 * JOB_SLOT_BYTES;
  w.input_slot[1]    = w.input_slot[0] + INPUT_SLOT_BYTES;
  w.main             = w.input_slot[1] + INPUT_SLOT_BYTES;
  w.main_gpu_bytes   = main_gpu_bytes;
  w.chars_gpu_bytes  = chars_gpu_bytes;
  // 2x main/chars in BAR4 so engine_drain starting at `main + piece * 8 MiB` (`piece * 8 MiB < main_gpu_bytes`)
  // always has a full power-of-two `main_gpu_bytes` mask range inside BAR4 without wrapping outside the window.
  w.main_bar4_bytes  = 2 * main_gpu_bytes;
  w.chars_bar4_bytes = 2 * chars_gpu_bytes;
  w.chars            = w.main + w.main_bar4_bytes;
  w.summary_slot[0]  = w.chars + w.chars_bar4_bytes;
  w.summary_slot[1]  = w.summary_slot[0] + SUMMARY_SLOT_STRIDE;
  w.bytes            = w.summary_slot[0] + SUMMARY_REGION_BYTES;
  return w;
}

/// Register offsets of the three CUs + BAR4 window + XDMA view for one card on the GPU.
struct GpuCardControlView {
  gdx::GpuRegisters feeder;
  gdx::GpuRegisters main_drain;
  gdx::GpuRegisters chars_drain;
  std::uint32_t feeder_jobs_off       = 0;
  std::uint32_t feeder_chunks_off     = 0;
  std::uint32_t feeder_count_off      = 0;
  std::uint32_t main_out_off          = 0;
  std::uint32_t main_sum_off          = 0;
  std::uint32_t main_mask_off         = 0;
  std::uint32_t chars_out_off         = 0;
  std::uint32_t chars_sum_off         = 0;
  std::uint32_t chars_mask_off        = 0;
  gdx::GpuWindow window{};
  gdx::GpuC2hChannel channel{};
  std::uint8_t const* gpu_staging     = nullptr;  ///< GPU BAR1: `[0, main_gpu_bytes)` then `[main_gpu_bytes, +chars)`
  std::uint32_t chars_first_chain     = 0;
};

/// Device descriptors for one split's slot batches, row groups, chunks, and fine-grained NVMe read commands.
struct GpuChunkJobDesc {
  std::uint32_t chunk_id         = 0;
  std::uint32_t bytes            = 0;
  std::uint64_t slot_offset      = 0;  ///< byte offset inside `BAR4` `input_slot[slot]`
  std::uint32_t first_interval   = 0;
  std::uint32_t bitmap_src_off   = 0;  ///< byte offset in `d_external_bitmaps` when `has_inline_bitmap != 0`
  std::uint8_t physical_type     = 0;
  std::uint8_t snappy            = 0;
  std::uint8_t max_def_level     = 0;
  std::uint8_t predicate         = 0;
  std::uint8_t bitmap_mode       = 0;
  std::uint8_t has_inline_bitmap = 0;
  std::uint8_t interval_count    = 0;
  std::uint8_t pad               = 0;
};

struct GpuRgJobDesc {
  std::uint32_t row_group   = 0;
  std::uint32_t rows        = 0;
  std::uint32_t first_chunk = 0;
  std::uint32_t num_chunks  = 0;
};

struct GpuSlotBatchDesc {
  std::uint32_t first_rg        = 0;
  std::uint32_t num_rgs         = 0;
  std::uint32_t first_global_rg = 0;  ///< global row-group slot `0 .. total_rgs - 1` across the split
  std::uint32_t cmds_in_batch   = 0;
};

struct GpuNvmeCmdDesc {
  std::uint16_t batch_idx     = 0;
  std::uint16_t pad           = 0;
  std::uint32_t cmds_in_batch = 0;
  std::uint32_t file_id       = 0;
  std::uint32_t bytes         = 0;
  std::uint64_t file_offset   = 0;
  std::uint64_t slot_offset   = 0;
};

/// Inter-warp progress state in device memory for one split's multi-card double-buffered execution.
struct GpuPipelineIpc {
  volatile std::uint32_t fpga_batches_done[NUM_CARDS];
  volatile std::uint32_t nvme_ready[NUM_CARDS][MAX_BATCHES_PER_CARD];
  volatile std::uint32_t jobs_ready[NUM_CARDS][MAX_BATCHES_PER_CARD];
  volatile std::uint32_t job_counts[NUM_CARDS][MAX_BATCHES_PER_CARD];
  volatile std::uint64_t job_bytes[NUM_CARDS][MAX_BATCHES_PER_CARD];
  std::uint32_t card_cmd_cursors[NUM_CARDS];
  std::uint32_t batch_cmd_done[NUM_CARDS * MAX_BATCHES_PER_CARD];
};

/// Per-batch output placement in `GPU BAR1` staging recorded by consumer warp `c`.
struct GpuBatchOutputRecord {
  std::uint64_t main_arena_offset  = 0;
  std::uint64_t main_data_bytes    = 0;
  std::uint64_t chars_arena_offset = 0;
  std::uint64_t chars_bytes        = 0;
  std::uint64_t selected_rows      = 0;
  std::uint32_t index_records      = 0;
  std::uint32_t error_detail       = 0;
  // XDMA failure evidence (PIPE_XDMA_FAILED only): channel status register (0x40, not read-clear), completed
  // descriptor count register (0x48), the chain number that did not complete, and 0 = main / 1 = chars stream.
  std::uint32_t xdma_status        = 0;
  std::uint32_t xdma_completed     = 0;
  std::uint32_t xdma_failed_chain  = 0;
  std::uint32_t xdma_failed_stream = 0;
  std::uint64_t main_xfer_bytes    = 0;
  std::uint32_t main_summary[SUMMARY_PAIR_BYTES / 4]  = {};
  std::uint32_t chars_summary[SUMMARY_PAIR_BYTES / 4] = {};
};

/// Compact split-wide summary written to mapped pinned memory by `ki3_parse_and_sum_index_kernel`.
struct GpuSplitSummary {
  std::int32_t status                                = PIPE_OK;
  std::int32_t error_card                            = -1;
  std::int32_t error_batch                           = -1;
  std::int32_t error_detail                          = 0;
  std::uint64_t total_rows                           = 0;
  std::uint64_t value_tiles                          = 0;
  std::uint64_t string_tiles                         = 0;
  std::uint64_t string_col_first_tiles[MAX_SPLIT_COLS + 1] = {};
  std::uint64_t raw_chars_totals[MAX_SPLIT_COLS]           = {};
};

// ── GPU kernels ────────────────────────────────────────────────────────────────────────────────────────────────────

__device__ inline std::uint64_t round_up_dev(std::uint64_t value, std::uint64_t alignment)
{
  return (value + alignment - 1) / alignment * alignment;
}

__device__ inline void set_beat_bits(std::uint32_t* beat, int lsb, int width, std::uint64_t value)
{
  for (int done = 0; done < width;) {
    int const pos   = lsb + done;
    int const shift = pos % 32;
    int const take  = (32 - shift) < (width - done) ? (32 - shift) : (width - done);
    auto const mask = std::uint32_t(((std::uint64_t(1) << take) - 1u) << shift);
    auto const part = std::uint32_t((value >> done) << shift) & mask;
    beat[pos / 32]  = (beat[pos / 32] & ~mask) | part;
    done += take;
  }
}

__device__ inline void write_beat_to_bar4(volatile std::uint32_t* bar4_words,
                                          std::uint32_t beat_idx,
                                          std::uint32_t const* beat)
{
  volatile std::uint32_t* dst = bar4_words + std::size_t(beat_idx) * 16u;
  for (int w = 0; w < 16; ++w) { dst[w] = beat[w]; }
}

/// Build all `64 B` job descriptor beats (and stage any inline external bitmaps) for `(card, batch)` directly on the
/// GPU into `BAR4` `job_slot[slot]` and `input_slot[slot]`, and arm `summary_slot[slot]`.
__device__ inline void build_batch_jobs_on_gpu(
  gdx::GpuWindow const& window,
  WindowLayout const& layout,
  std::uint32_t slot,
  std::uint32_t header_compact_mode,
  GpuSlotBatchDesc const& batch,
  GpuRgJobDesc const* rgs,
  GpuChunkJobDesc const* chunks,
  Interval const* intervals,
  std::uint8_t const* external_bitmaps,
  std::uint32_t& out_job_count,
  std::uint64_t& out_job_bytes)
{
  auto* job_bar4 = reinterpret_cast<volatile std::uint32_t*>(window.data + layout.job_slot[slot]);
  auto* in_bar4  = reinterpret_cast<volatile std::uint32_t*>(window.data + layout.input_slot[slot]);
  auto* sum_bar4 = reinterpret_cast<volatile std::uint32_t*>(window.data + layout.summary_slot[slot]);

  // Arm both summary pairs (2 x 128 B = 64 words) so an unfinished run cannot report valid magic.
  for (int w = 0; w < 64; ++w) { sum_bar4[w] = 0xFFFFFFFFu; }

  std::uint32_t beat_cursor = 0;
  std::uint32_t job_count   = 0;
  bool first                = true;

  auto make_header = [&](std::uint32_t kind, std::uint32_t rg_id, std::uint32_t rows, std::uint32_t* beat) {
    for (int i = 0; i < 16; ++i) { beat[i] = 0; }
    set_beat_bits(beat, 0, 2, kind);
    set_beat_bits(beat, 2, 32, rg_id);
    set_beat_bits(beat, 34, 32, rows);
    set_beat_bits(beat, 142, 1, 1u);
    set_beat_bits(beat, 143, 1, first ? 1u : 0u);
    set_beat_bits(beat, 144, 2, header_compact_mode);
    first = false;
    ++job_count;
  };

  std::uint32_t beat[16];
  for (std::uint32_t r = 0; r < batch.num_rgs; ++r) {
    GpuRgJobDesc const& rg = rgs[batch.first_rg + r];
    make_header(JOB_ROW_GROUP_START, rg.row_group, rg.rows, beat);
    write_beat_to_bar4(job_bar4, beat_cursor++, beat);

    for (std::uint32_t k = 0; k < rg.num_chunks; ++k) {
      GpuChunkJobDesc const& ch = chunks[rg.first_chunk + k];
      make_header(JOB_CHUNK, rg.row_group, rg.rows, beat);
      set_beat_bits(beat, 66, 32, ch.chunk_id);
      set_beat_bits(beat, 98, 32, ch.bytes);
      set_beat_bits(beat, 130, 2, ch.physical_type);
      set_beat_bits(beat, 132, 1, ch.snappy);
      set_beat_bits(beat, 133, 2, ch.max_def_level);
      set_beat_bits(beat, 135, 1, ch.predicate);
      set_beat_bits(beat, 136, 6, ch.interval_count);
      set_beat_bits(beat, 146, 2, ch.bitmap_mode);
      set_beat_bits(beat, 192, 64, ch.bytes ? ch.slot_offset : 0ULL);
      write_beat_to_bar4(job_bar4, beat_cursor++, beat);

      if (ch.has_inline_bitmap != 0u && ch.bytes > 0u) {
        auto const* src_words = reinterpret_cast<std::uint32_t const*>(external_bitmaps + ch.bitmap_src_off);
        volatile std::uint32_t* dst_words = in_bar4 + (ch.slot_offset / 4u);
        std::uint32_t const nwords        = ch.bytes / 4u;
        for (std::uint32_t w = 0; w < nwords; ++w) { dst_words[w] = src_words[w]; }
      }

      if (ch.bitmap_mode == 0u && ch.interval_count > 0u) {
        for (std::uint32_t first_iv = 0; first_iv < ch.interval_count; first_iv += 4u) {
          for (int i = 0; i < 16; ++i) { beat[i] = 0; }
          for (std::uint32_t j = 0; j < 4u && first_iv + j < ch.interval_count; ++j) {
            Interval const iv = intervals[ch.first_interval + first_iv + j];
            set_beat_bits(beat, int(128u * j), 64, std::uint64_t(iv.low));
            set_beat_bits(beat, int(128u * j + 64u), 64, std::uint64_t(iv.high));
          }
          write_beat_to_bar4(job_bar4, beat_cursor++, beat);
        }
      }
    }

    make_header(JOB_ROW_GROUP_END, rg.row_group, rg.rows, beat);
    write_beat_to_bar4(job_bar4, beat_cursor++, beat);
  }

  make_header(JOB_SCAN_END, 0u, 0u, beat);
  write_beat_to_bar4(job_bar4, beat_cursor++, beat);
  __threadfence_system();

  out_job_count = job_count;
  out_job_bytes = std::uint64_t(beat_cursor) * BEAT_BYTES;
}

__device__ inline bool copy_region_chains(gdx::GpuC2hChannel channel,
                                          std::uint32_t first_chain,
                                          std::uint64_t bytes,
                                          std::uint32_t* last_writeback,
                                          std::uint32_t* failed_chain)
{
  std::uint32_t piece = 0;
  for (std::uint64_t done = 0; done < bytes; done += CHAIN_PIECE_BYTES, ++piece) {
    std::uint64_t const piece_bytes = (bytes - done) < CHAIN_PIECE_BYTES ? (bytes - done) : CHAIN_PIECE_BYTES;
    std::uint32_t const pages       = std::uint32_t((piece_bytes + GPU_PAGE_BYTES - 1) / GPU_PAGE_BYTES);
    std::uint32_t const chain       = first_chain + piece * SIZE_CLASSES + pages - 1;
    gdx::start_c2h_chain(channel, chain);
    if (!gdx::wait_c2h_chain(channel, chain, CHAIN_TIMEOUT_NS, last_writeback)) {
      *failed_chain = chain;
      return false;
    }
  }
  return true;
}

/// XDMA channel register word at byte offset @p offset of the channel block (GpuC2hChannel::control is offset 0x04).
__device__ inline std::uint32_t read_xdma_channel_register(gdx::GpuC2hChannel channel, std::uint32_t offset)
{
  return channel.control[(offset - gdx::XDMA_CONTROL_OFFSET) / 4];
}

__device__ inline void record_pipeline_error(GpuSplitSummary* summary,
                                             std::int32_t code,
                                             std::int32_t card,
                                             std::int32_t batch,
                                             std::int32_t detail)
{
  if (atomicCAS(&summary->status, PIPE_OK, code) == PIPE_OK) {
    summary->error_card   = card;
    summary->error_batch  = batch;
    summary->error_detail = detail;
    __threadfence_system();
  }
}

/// Steps ② + ③ + ④ across all 8 SmartSSDs in one fused multi-card double-buffered GPU kernel:
///   - Blocks 0..7, warp 1 (`threadIdx.x == 32`): build `64 B` job descriptor beats into `BAR4` `Job Slot (b % 2)`.
///   - Blocks 8..263 (`threadIdx.x in {0, 32, 64}`): 768 NVMe producer warps (96/card) pull `<= 64 KiB` extent-bounded
///     reads over `QP_{b%2}` into `BAR4` `Input Slot (b % 2)`.
///   - Blocks 0..7, warp 0 (`threadIdx.x == 0`): start & poll `BAR0` CUs while opposite slot fills, then read `64 B`
///     summaries and trigger `64 KiB` size-selected `BAR2` XDMA C2H chains into `GPU BAR1` staging.
__global__ __launch_bounds__(STREAM_BLOCK_THREADS, 8) void ki3_pipelined_scan_kernel(
  GpuNvmeView nvme,
  GpuCardControlView const* cards,
  WindowLayout layout,
  std::uint32_t header_compact_mode,
  std::uint32_t const* card_batch_first,
  std::uint32_t const* card_batch_count,
  GpuSlotBatchDesc const* batches,
  GpuRgJobDesc const* rgs,
  GpuChunkJobDesc const* chunks,
  Interval const* intervals,
  std::uint8_t const* external_bitmaps,
  std::uint32_t const* card_cmd_first,
  std::uint32_t const* card_cmd_count,
  GpuNvmeCmdDesc const* cmds,
  GpuPipelineIpc* ipc,
  GpuBatchOutputRecord* batch_outputs,
  GpuSplitSummary* summary)
{
  if (blockIdx.x < CONSUMER_BLOCKS) {
    std::uint32_t const ci       = blockIdx.x;
    std::uint32_t const nbatches = card_batch_count[ci];
    if (nbatches == 0u) { return; }
    GpuCardControlView const& card = cards[ci];
    std::uint32_t const b_first    = card_batch_first[ci];

    // Warp 1 (lane 0 -> threadIdx.x == 32): stage `64 B` job descriptor beats into `BAR4` `Job Slot (b % 2)`.
    if (threadIdx.x == 32u) {
      for (std::uint32_t b = 0; b < nbatches; ++b) {
        if (b >= 2u) {
          std::uint32_t const min_done = b - 1u;
          while (ipc->fpga_batches_done[ci] < min_done) {
            if (summary->status != PIPE_OK) { return; }
            __nanosleep(50);
          }
        }
        std::uint32_t jcount = 0;
        std::uint64_t jbytes = 0;
        build_batch_jobs_on_gpu(card.window, layout, b & 1u, header_compact_mode, batches[b_first + b], rgs, chunks,
                                intervals, external_bitmaps, jcount, jbytes);
        ipc->job_counts[ci][b] = jcount;
        ipc->job_bytes[ci][b]  = jbytes;
        __threadfence();
        ipc->jobs_ready[ci][b] = 1u;
      }
      return;
    }

    // Warp 0 (lane 0 -> threadIdx.x == 0): drive `BAR0` CUs and `BAR2` size-selected XDMA C2H chains.
    if (threadIdx.x != 0u) { return; }
    std::uint32_t const main_total_pieces  = std::uint32_t(layout.main_gpu_bytes / CHAIN_PIECE_BYTES);
    std::uint32_t const chars_total_pieces = std::uint32_t(layout.chars_gpu_bytes / CHAIN_PIECE_BYTES);
    std::uint32_t const main_mask          = std::uint32_t(layout.main_gpu_bytes / BEAT_BYTES - 1u);
    std::uint32_t const chars_mask         = std::uint32_t(layout.chars_gpu_bytes / BEAT_BYTES - 1u);
    std::uint32_t main_piece_cursor        = 0;
    std::uint32_t chars_piece_cursor       = 0;

    for (std::uint32_t b = 0; b < nbatches; ++b) {
      std::uint32_t const slot = b & 1u;
      while (ipc->nvme_ready[ci][b] == 0u || ipc->jobs_ready[ci][b] == 0u) {
        if (summary->status != PIPE_OK) { return; }
        __nanosleep(50);
      }
      if (main_piece_cursor >= main_total_pieces) {
        record_pipeline_error(summary, PIPE_OUTPUT_OVERFLOW, int(ci), int(b), int(main_piece_cursor));
        return;
      }
      // Clamp BAR4 chars_bar4_off when chars_piece_cursor reached chars_total_pieces on a subsequent non-dict batch:
      // if the batch actually emits `chars_bytes > 0`, the post-run check below rejects it with PIPE_OUTPUT_OVERFLOW.
      std::uint32_t const safe_chars_piece =
        chars_piece_cursor < chars_total_pieces ? chars_piece_cursor : (chars_total_pieces - 1u);

      std::uint64_t const main_bar4_off  = layout.main + std::uint64_t(main_piece_cursor) * CHAIN_PIECE_BYTES;
      std::uint64_t const chars_bar4_off = layout.chars + std::uint64_t(safe_chars_piece) * CHAIN_PIECE_BYTES;
      std::uint64_t const sum_bar4_off   = layout.summary_slot[slot];
      std::uint32_t const job_count      = ipc->job_counts[ci][b];
      std::uint64_t const job_bytes      = ipc->job_bytes[ci][b];

      // Step ③: write BAR0 CU arguments, start drains then feeder, and poll ap_done.
      gdx::write_buffer_argument(card.main_drain, card.main_out_off, card.window, main_bar4_off, layout.main_gpu_bytes);
      gdx::write_buffer_argument(card.main_drain, card.main_sum_off, card.window, sum_bar4_off, SUMMARY_PAIR_BYTES);
      gdx::write_register(card.main_drain, card.main_mask_off, main_mask);

      gdx::write_buffer_argument(card.chars_drain, card.chars_out_off, card.window, chars_bar4_off,
                                 layout.chars_gpu_bytes);
      gdx::write_buffer_argument(card.chars_drain, card.chars_sum_off, card.window, sum_bar4_off + SUMMARY_PAIR_BYTES,
                                 SUMMARY_PAIR_BYTES);
      gdx::write_register(card.chars_drain, card.chars_mask_off, chars_mask);

      gdx::write_buffer_argument(card.feeder, card.feeder_jobs_off, card.window, layout.job_slot[slot], job_bytes);
      gdx::write_buffer_argument(card.feeder, card.feeder_chunks_off, card.window, layout.input_slot[slot],
                                 INPUT_SLOT_BYTES);
      gdx::write_register(card.feeder, card.feeder_count_off, job_count);

      gdx::start(card.main_drain);
      gdx::start(card.chars_drain);
      gdx::start(card.feeder);

      std::uint32_t last_ctrl = 0;
      if (!gdx::wait_done(card.feeder, CU_TIMEOUT_NS, nullptr, &last_ctrl) ||
          !gdx::wait_done(card.main_drain, CU_TIMEOUT_NS, nullptr, &last_ctrl) ||
          !gdx::wait_done(card.chars_drain, CU_TIMEOUT_NS, nullptr, &last_ctrl)) {
        record_pipeline_error(summary, PIPE_CU_TIMEOUT, int(ci), int(b), int(last_ctrl));
        return;
      }

      //Step ④: read summaries BEFORE releasing `slot` so `summary_slot[slot]` cannot be re-armed by `b + 2` yet.
      GpuBatchOutputRecord& rec = batch_outputs[ci * MAX_BATCHES_PER_CARD + b];
      auto const* main_words    = reinterpret_cast<volatile std::uint32_t const*>(card.window.data + sum_bar4_off);
      auto const* chars_words =
        reinterpret_cast<volatile std::uint32_t const*>(card.window.data + sum_bar4_off + SUMMARY_PAIR_BYTES);
      for (int w = 0; w < int(SUMMARY_PAIR_BYTES / 4); ++w) {
        rec.main_summary[w]  = main_words[w];
        rec.chars_summary[w] = chars_words[w];
      }

      // Now `job_slot[slot]`, `input_slot[slot]`, and `summary_slot[slot]` are completely free for batch `b + 2`,
      // overlapping batch `b + 2`'s NVMe reads and job staging with batch `b`'s XDMA C2H transfer below!
      __threadfence();
      ipc->fpga_batches_done[ci] = b + 1u;

      std::uint32_t const* stats = rec.main_summary + 16;
      std::uint64_t const top    = std::uint64_t(stats[14]) | (std::uint64_t(stats[15]) << 32);
      std::uint64_t const chars_top =
        std::uint64_t(rec.chars_summary[16 + 14]) | (std::uint64_t(rec.chars_summary[16 + 15]) << 32);
      if ((top >> 8) != SUMMARY_MAGIC || (chars_top >> 8) != SUMMARY_MAGIC || (top & 0xFFu) != 0u ||
          rec.chars_summary[0] != stats[13]) {
        record_pipeline_error(summary, PIPE_BAD_SUMMARY, int(ci), int(b), int(top & 0xFFu));
        return;
      }

      rec.selected_rows       = std::uint64_t(stats[2]) | (std::uint64_t(stats[3]) << 32);
      rec.index_records       = (stats[9] >> 16) & 0x1FFu;
      rec.main_data_bytes     = std::uint64_t(stats[12]) * BEAT_BYTES;
      std::uint64_t const main_xfer_bytes = rec.main_data_bytes + std::uint64_t(rec.index_records) * BEAT_BYTES;
      rec.chars_bytes         = std::uint64_t(stats[13]) * BEAT_BYTES;
      rec.main_arena_offset   = std::uint64_t(main_piece_cursor) * CHAIN_PIECE_BYTES;
      rec.chars_arena_offset  = layout.main_gpu_bytes + std::uint64_t(chars_piece_cursor) * CHAIN_PIECE_BYTES;

      if (main_xfer_bytes >= layout.main_gpu_bytes || rec.chars_bytes >= layout.chars_gpu_bytes ||
          rec.main_arena_offset + round_up_dev(main_xfer_bytes, GPU_PAGE_BYTES) > layout.main_gpu_bytes ||
          (rec.chars_bytes > 0u &&
           std::uint64_t(chars_piece_cursor) * CHAIN_PIECE_BYTES + round_up_dev(rec.chars_bytes, GPU_PAGE_BYTES) >
             layout.chars_gpu_bytes)) {
        record_pipeline_error(summary, PIPE_OUTPUT_OVERFLOW, int(ci), int(b), int(main_xfer_bytes >> 20));
        return;
      }

      std::uint32_t wb = 0;
      std::uint32_t failed_chain = 0;
      rec.main_xfer_bytes = main_xfer_bytes;
      bool const main_ok =
        copy_region_chains(card.channel, main_piece_cursor * SIZE_CLASSES, main_xfer_bytes, &wb, &failed_chain);
      bool const chars_ok =
        main_ok && copy_region_chains(card.channel, card.chars_first_chain + chars_piece_cursor * SIZE_CLASSES,
                                      rec.chars_bytes, &wb, &failed_chain);
      if (!main_ok || !chars_ok) {
        rec.error_detail       = wb;
        rec.xdma_status        = read_xdma_channel_register(card.channel, gdx::XDMA_STATUS_OFFSET);
        rec.xdma_completed     = read_xdma_channel_register(card.channel, gdx::XDMA_COMPLETED_COUNT_OFFSET);
        rec.xdma_failed_chain  = failed_chain;
        rec.xdma_failed_stream = main_ok ? 1u : 0u;
        __threadfence();
        record_pipeline_error(summary, PIPE_XDMA_FAILED, int(ci), int(b), int(wb));
        return;
      }

      main_piece_cursor += std::uint32_t((main_xfer_bytes + CHAIN_PIECE_BYTES - 1) / CHAIN_PIECE_BYTES);
      chars_piece_cursor += std::uint32_t((rec.chars_bytes + CHAIN_PIECE_BYTES - 1) / CHAIN_PIECE_BYTES);
    }
    return;
  }

  // Producer blocks (`blockIdx.x >= CONSUMER_BLOCKS`): 1 active thread per warp (`threadIdx.x in {0, 32, 64}`).
  if ((threadIdx.x & 31u) != 0u) { return; }
  std::uint32_t const warp_in_block = threadIdx.x >> 5;
  std::uint32_t const worker_id     = (blockIdx.x - CONSUMER_BLOCKS) * 3u + warp_in_block;
  std::uint32_t const ci            = worker_id / 96u;  // 96 producer warps per SmartSSD card
  std::uint32_t const local_worker  = worker_id % 96u;
  if (ci >= NUM_CARDS) { return; }

  std::uint32_t const cmd_first = card_cmd_first[ci];
  std::uint32_t const cmd_total = card_cmd_count[ci];
  if (cmd_total == 0u) { return; }

  for (;;) {
    if (summary->status != PIPE_OK) { return; }
    std::uint32_t const local_idx = atomicAdd(&ipc->card_cmd_cursors[ci], 1u);
    if (local_idx >= cmd_total) { return; }

    GpuNvmeCmdDesc const cmd = cmds[cmd_first + local_idx];
    std::uint32_t const b    = cmd.batch_idx;
    std::uint32_t const slot = b & 1u;

    // Double-buffer backpressure: wait until batch `b - 2` finished reading `Slot slot` on the FPGA.
    if (b >= 2u) {
      std::uint32_t const min_done = b - 1u;
      while (ipc->fpga_batches_done[ci] < min_done) {
        if (summary->status != PIPE_OK) { return; }
        __nanosleep(50);
      }
    }

    auto const& handle = nvme.handles[cmd.file_id];
    std::uint64_t cur  = 0;
    while (cur < cmd.bytes) {
      std::uint64_t const ext_end =
        min(std::uint64_t(cmd.bytes), nvme_extent_end(handle, cmd.file_offset + cur) - cmd.file_offset);
      std::int32_t const st =
        ext_end > cur
          ? nvme_read_into_bar4_slot(nvme, ci, slot, local_worker, cmd.file_id, cmd.file_offset + cur,
                                     cmd.slot_offset + cur, ext_end - cur)
          : NVME_READ_LBA_NOT_RESOLVED;
      if (st != NVME_READ_OK) {
        record_pipeline_error(summary, PIPE_NVME_FAILED, int(ci), int(b), st);
        return;
      }
      cur = ext_end;
    }

    std::uint32_t const done = atomicAdd(&ipc->batch_cmd_done[ci * MAX_BATCHES_PER_CARD + b], 1u) + 1u;
    if (done == cmd.cmds_in_batch) {
      __threadfence();
      ipc->nvme_ready[ci][b] = 1u;
    }
  }
}

/// Parsed projected region intermediate stored in GPU memory between pass 1 (parallel parse) and pass 2 (prefix-sum).
struct GpuParsedRegionSlot {
  std::uint8_t const* main_base  = nullptr;
  std::uint8_t const* chars_base = nullptr;
  std::uint32_t seen             = 0;
  std::uint32_t kind             = 0;
  std::uint32_t width            = 0;
  std::uint32_t elements         = 0;
  std::uint32_t dict_entries     = 0;
  std::uint32_t flags            = 0;
  std::uint64_t main_offset      = 0;
  std::uint64_t main_bytes       = 0;
  std::uint64_t chars_offset     = 0;
  std::uint64_t chars_bytes      = 0;
};

__device__ inline std::uint32_t load_u32_uncached(std::uint32_t const* p) { return __ldcg(p); }
__device__ inline std::uint64_t load_u64_uncached(std::uint32_t const* w, int idx)
{
  return std::uint64_t(__ldcg(w + idx)) | (std::uint64_t(__ldcg(w + idx + 1)) << 32);
}

/// Step ⑤a: parse every batch's `64 B` `IndexRecord` directory directly inside `GPU BAR1` (1 thread per batch, then
/// prefix-sum `S_tot = sum_r S_r` and tile offsets across all `total_rgs x num_cols` regions on the GPU).
__global__ void ki3_parse_and_sum_index_kernel(
  GpuCardControlView const* cards,
  std::uint32_t const* card_batch_first,
  std::uint32_t const* card_batch_count,
  GpuSlotBatchDesc const* batches,
  GpuBatchOutputRecord const* batch_outputs,
  std::uint32_t total_rgs,
  std::uint32_t num_cols,
  std::uint8_t const* col_is_string,
  std::uint32_t const* col_expected_width,
  bool expect_compact,
  bool v5_tiles,
  GpuParsedRegionSlot* grid_slots,  ///< `[total_rgs * num_cols]`
  op::scan::csd_tile_region* out_compact_regions,
  op::scan::csd_region_copy* out_plain_copies,
  GpuSplitSummary* summary)
{
  if (summary->status != PIPE_OK) { return; }

  // Phase 1: threads in parallel parse each `(card, batch)`'s `64 B` `IndexRecord` array in `GPU BAR1`.
  for (std::uint32_t idx = threadIdx.x; idx < NUM_CARDS * MAX_BATCHES_PER_CARD; idx += blockDim.x) {
    std::uint32_t const ci = idx / MAX_BATCHES_PER_CARD;
    std::uint32_t const b  = idx % MAX_BATCHES_PER_CARD;
    if (b >= card_batch_count[ci]) { continue; }

    GpuSlotBatchDesc const batch     = batches[card_batch_first[ci] + b];
    GpuBatchOutputRecord const& out  = batch_outputs[ci * MAX_BATCHES_PER_CARD + b];
    std::uint8_t const* const arena  = cards[ci].gpu_staging;
    std::uint8_t const* const m_base = arena + out.main_arena_offset;
    std::uint8_t const* const c_base = arena + out.chars_arena_offset;
    auto const* idx_words = reinterpret_cast<std::uint32_t const*>(m_base + out.main_data_bytes);

    for (std::uint32_t i = 0; i < out.index_records; ++i) {
      std::uint32_t const* w  = idx_words + std::size_t(i) * 16u;
      std::uint32_t const w0  = load_u32_uncached(w + 0);
      if ((w0 & 0xFFFFu) != INDEX_MAGIC) {
        record_pipeline_error(summary, PIPE_INDEX_BAD_MAGIC, int(ci), int(b), int(i));
        break;
      }
      std::uint32_t const kind = (w0 >> 16) & 0xFFu;
      if (kind == REGION_BITVECTOR) { continue; }

      std::uint32_t const width        = w0 >> 24;
      std::uint32_t const chunk_id     = load_u32_uncached(w + 1);
      std::uint32_t const elements     = load_u32_uncached(w + 3);
      std::uint32_t const dict_entries = load_u32_uncached(w + 4);
      std::uint64_t const main_offset  = load_u64_uncached(w, 6);
      std::uint64_t const main_bytes   = load_u64_uncached(w, 8);
      std::uint64_t const chars_offset = load_u64_uncached(w, 10);
      std::uint64_t const chars_bytes  = load_u64_uncached(w, 12);
      std::uint32_t const flags        = load_u32_uncached(w + 14);

      // Predicate chunks carry bit 31 in `chunk_id`; projected chunks carry `rg_in_batch * num_cols + col`.
      if ((chunk_id & 0x80000000u) != 0u || num_cols == 0u) {
        record_pipeline_error(summary, PIPE_INDEX_BAD_CHUNK, int(ci), int(b), int(chunk_id));
        break;
      }
      std::uint32_t const rg_in_batch = chunk_id / num_cols;
      std::uint32_t const col         = chunk_id % num_cols;
      if (rg_in_batch >= batch.num_rgs) {
        record_pipeline_error(summary, PIPE_INDEX_BAD_CHUNK, int(ci), int(b), int(chunk_id));
        break;
      }

      bool const text = col_is_string[col] != 0u;
      if (kind == REGION_DICT && (flags & FLAG_PLAIN_VALUES) != 0u) {
        record_pipeline_error(summary, PIPE_INDEX_BAD_KIND, int(ci), int(b), int(col));
        break;
      }
      bool const kind_ok = text ? (kind == REGION_STRING || (expect_compact && kind == REGION_DICT && width == 0u))
                                : (kind == REGION_FIXED || kind == REGION_DICT);
      if (!kind_ok) {
        record_pipeline_error(summary, PIPE_INDEX_BAD_KIND, int(ci), int(b), int(kind));
        break;
      }
      if (!text && width != col_expected_width[col]) {
        record_pipeline_error(summary, PIPE_INDEX_BAD_WIDTH, int(ci), int(b), int(width));
        break;
      }
      if (((flags & FLAG_COMPACT_TILES) != 0u) != expect_compact) {
        record_pipeline_error(summary, PIPE_INDEX_BAD_FLAGS, int(ci), int(b), int(flags));
        break;
      }

      std::uint32_t const global_rg = batch.first_global_rg + rg_in_batch;
      GpuParsedRegionSlot& slot     = grid_slots[global_rg * num_cols + col];
      slot.main_base                = m_base;
      slot.chars_base               = c_base;
      slot.seen                     = 1u;
      slot.kind                     = kind;
      slot.width                    = width;
      slot.elements                 = elements;
      slot.dict_entries             = dict_entries;
      slot.flags                    = flags;
      slot.main_offset              = main_offset;
      slot.main_bytes               = main_bytes;
      slot.chars_offset             = chars_offset;
      slot.chars_bytes              = chars_bytes;
    }
  }
  __syncthreads();
  if (summary->status != PIPE_OK) { return; }

  // Phase 2 (thread 0): prefix-sum `S_tot = sum_r S_r` and emit the ordered GPU region descriptor array.
  if (threadIdx.x != 0u) { return; }

  std::uint64_t running_rows = 0;
  for (std::uint32_t g = 0; g < total_rgs; ++g) {
    std::uint32_t rg_elems = 0;
    for (std::uint32_t u = 0; u < num_cols; ++u) {
      GpuParsedRegionSlot const& s = grid_slots[g * num_cols + u];
      if (s.seen == 0u) {
        record_pipeline_error(summary, PIPE_INDEX_MISSING_COL, int(g), int(u), 0);
        return;
      }
      if (u == 0u) {
        rg_elems = s.elements;
      } else if (s.elements != rg_elems) {
        record_pipeline_error(summary, PIPE_INDEX_ROW_MISMATCH, int(g), int(u), int(s.elements));
        return;
      }
    }
    running_rows += rg_elems;
  }
  summary->total_rows = running_rows;

  if (expect_compact) {
    std::uint64_t tiles      = 0;
    std::uint32_t reg_cursor = 0;

    auto emit_compact = [&](std::uint32_t g, std::uint32_t u, std::uint64_t dst_row, std::uint32_t str_col_idx) -> bool {
      GpuParsedRegionSlot const& s = grid_slots[g * num_cols + u];
      bool const text              = col_is_string[u] != 0u;
      std::uint64_t const entry_b  = (text && v5_tiles) ? 4ULL : std::uint64_t(s.width);
      std::uint64_t const dict_b   = (s.kind == REGION_DICT) ? std::uint64_t(s.dict_entries) * entry_b : 0ULL;
      if (s.main_bytes < dict_b || (!v5_tiles && s.chars_bytes != 0ULL) ||
          (v5_tiles && (!text || s.kind != REGION_DICT) && s.chars_bytes != 0ULL)) {
        record_pipeline_error(summary, PIPE_MALFORMED_COMPACT, int(g), int(u), int(s.chars_bytes));
        return false;
      }
      op::scan::csd_tile_region reg{};
      reg.tiles         = s.main_base + s.main_offset + dict_b;
      reg.tile_bytes    = s.main_bytes - dict_b;
      reg.dict          = s.main_base + s.main_offset;
      reg.chars_dict    = (text && s.kind == REGION_DICT && s.chars_bytes != 0ULL) ? (s.chars_base + s.chars_offset) : nullptr;
      reg.dict_entries  = s.dict_entries;
      reg.kind          = s.kind;
      reg.width         = s.width;
      reg.elements      = s.elements;
      reg.first_tile    = tiles;
      // Encode target column index `u` in `dst_row`'s companion `string_column` or temporary tag? Keep `dst` null here
      // and store `u` in `reg.dst` as `uintptr_t(u)` until `ki3_bind_column_buffers_kernel` replaces it with the
      // allocated `cudf::column` buffer pointer!
      reg.dst           = reinterpret_cast<void*>(std::uintptr_t(u));
      reg.dst_row       = dst_row;
      reg.string_column = str_col_idx;
      out_compact_regions[reg_cursor++] = reg;
      tiles += (s.elements + op::scan::CSD_TILE_ROWS - 1ULL) / op::scan::CSD_TILE_ROWS;
      return true;
    };

    // Value regions first (all non-string columns across `g = 0 .. total_rgs - 1`).
    std::uint64_t dst_row = 0;
    for (std::uint32_t g = 0; g < total_rgs; ++g) {
      for (std::uint32_t u = 0; u < num_cols; ++u) {
        if (col_is_string[u] == 0u) {
          if (!emit_compact(g, u, dst_row, 0u)) { return; }
        }
      }
      dst_row += grid_slots[g * num_cols].elements;
    }
    summary->value_tiles = tiles;

    // String regions grouped column-by-column so per-tile string byte prefix sums stay contiguous per string column.
    std::uint32_t str_ord = 0;
    for (std::uint32_t u = 0; u < num_cols; ++u) {
      if (col_is_string[u] == 0u) { continue; }
      summary->string_col_first_tiles[str_ord] = tiles - summary->value_tiles;
      std::uint64_t s_dst_row = 0;
      for (std::uint32_t g = 0; g < total_rgs; ++g) {
        if (!emit_compact(g, u, s_dst_row, str_ord)) { return; }
        s_dst_row += grid_slots[g * num_cols + u].elements;
      }
      ++str_ord;
    }
    summary->string_col_first_tiles[str_ord] = tiles - summary->value_tiles;
    summary->string_tiles                    = tiles - summary->value_tiles;
  } else {
    // Raw mode 0 plain regions (`launch_csd_region_copies`).
    std::uint32_t copy_cursor = 0;
    for (std::uint32_t u = 0; u < num_cols; ++u) { summary->raw_chars_totals[u] = 0; }
    std::uint64_t dst_row = 0;
    for (std::uint32_t g = 0; g < total_rgs; ++g) {
      for (std::uint32_t u = 0; u < num_cols; ++u) {
        GpuParsedRegionSlot const& s = grid_slots[g * num_cols + u];
        op::scan::csd_region_copy cp{};
        cp.src_main         = s.main_base + s.main_offset;
        cp.kind             = s.kind;
        cp.width            = s.width;
        cp.elements         = s.elements;
        cp.dict_entries     = s.dict_entries;
        cp.dst              = reinterpret_cast<void*>(std::uintptr_t(u));
        cp.dst_row          = dst_row;
        cp.dst_chars_offset = std::int64_t(summary->raw_chars_totals[u]);
        summary->raw_chars_totals[u] += s.chars_bytes;
        out_plain_copies[copy_cursor++] = cp;
      }
      dst_row += grid_slots[g * num_cols].elements;
    }
  }
  __threadfence_system();
}

/// Step ⑤b: bind the newly allocated single-`cudf::table` column buffers into the GPU-resident region descriptors
/// (and for raw mode 0 copy string chars directly inside GPU memory).
__global__ void ki3_bind_compact_buffers_kernel(op::scan::csd_tile_region* regions,
                                                std::uint32_t count,
                                                void* const* col_dst_ptrs)
{
  std::uint32_t const idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= count) { return; }
  auto const col   = std::uint32_t(reinterpret_cast<std::uintptr_t>(regions[idx].dst));
  regions[idx].dst = col_dst_ptrs[col];
}

__global__ void ki3_bind_plain_buffers_kernel(op::scan::csd_region_copy* copies,
                                              GpuParsedRegionSlot const* grid_slots,
                                              std::uint32_t total_rgs,
                                              std::uint32_t num_cols,
                                              void* const* col_dst_ptrs,
                                              std::uint8_t* const* col_raw_chars_ptrs);

/// Start-up only: write zeros over `[0, count)` 16-byte words of a card's BAR4 output regions (grid-stride stores).
///
/// Why: size-selected XDMA chains round the last descriptor up to a whole 64 KiB GPU page, so every C2H transfer
/// reads up to 64 KiB past the end of what `engine_drain` wrote. The SmartSSD DDR4 is ECC-protected, and reading a
/// line that was never written since power-on returns AXI SLVERR to XDMA (C2H status bit 10,
/// `XDMA_STAT_C2H_R_SLAVE_ERR`), which stops the chain one descriptor short (Slurm 2127: chain 173, 45 of 46
/// descriptors, status 0x400). Writing every output line once at open makes those trailing reads return defined data.
__global__ void ki3_zero_output_window_kernel(uint4* dst, std::uint64_t count)
{
  std::uint64_t const stride = std::uint64_t(gridDim.x) * blockDim.x;
  for (std::uint64_t i = std::uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += stride) {
    dst[i] = make_uint4(0u, 0u, 0u, 0u);
  }
  __threadfence_system();
}

__global__ void ki3_bind_plain_buffers_kernel(op::scan::csd_region_copy* copies,
                                              GpuParsedRegionSlot const* grid_slots,
                                              std::uint32_t total_rgs,
                                              std::uint32_t num_cols,
                                              void* const* col_dst_ptrs,
                                              std::uint8_t* const* col_raw_chars_ptrs)
{
  std::uint32_t const idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total_rgs * num_cols) { return; }
  auto const col  = std::uint32_t(reinterpret_cast<std::uintptr_t>(copies[idx].dst));
  copies[idx].dst = col_dst_ptrs[col];
  GpuParsedRegionSlot const& s = grid_slots[idx];
  if (col_raw_chars_ptrs[col] != nullptr && s.chars_bytes != 0ULL) {
    std::uint8_t* dst       = col_raw_chars_ptrs[col] + copies[idx].dst_chars_offset;
    std::uint8_t const* src = s.chars_base + s.chars_offset;
    for (std::uint64_t b = 0; b < s.chars_bytes; ++b) { dst[b] = __ldcg(src + b); }
  }
}

// ── Host support structures ────────────────────────────────────────────────────────────────────────────────────────

struct NvtxRange {
  explicit NvtxRange(char const* name) { nvtxRangePushA(name); }
  ~NvtxRange() { nvtxRangePop(); }
  NvtxRange(NvtxRange const&)            = delete;
  NvtxRange& operator=(NvtxRange const&) = delete;
};

struct Snvme {
  int descriptor = -1;
  std::pair<std::uint64_t, std::uint64_t> gpu_bar1{};
  Snvme()
  {
    int device = 0;
    check_cuda(cudaGetDevice(&device), "cudaGetDevice");
    std::array<char, 32> bus_id{};
    check_cuda(cudaDeviceGetPCIBusId(bus_id.data(), int(bus_id.size()), device), "cudaDeviceGetPCIBusId");
    std::string gpu_bdf(bus_id.data());
    std::transform(gpu_bdf.begin(), gpu_bdf.end(), gpu_bdf.begin(), [](unsigned char c) { return std::tolower(c); });
    gpu_bar1 = gdx::bar_range(gpu_bdf, 1);
    glob_t matches{};
    std::vector<std::string> paths;
    if (glob("/dev/ssnvme*", 0, nullptr, &matches) == 0) {
      paths.assign(matches.gl_pathv, matches.gl_pathv + matches.gl_pathc);
    }
    globfree(&matches);
    for (auto const& path : paths) {
      int const fd = ::open(path.c_str(), O_RDWR | O_CLOEXEC);
      if (fd < 0) { continue; }
      nvm_ioctl_dev info{};
      if (ioctl(fd, NVM_GET_DEV_INFO, &info) == 0 && info.abi_version == TUTTI_SNVME_ABI_VERSION) {
        descriptor = fd;
        return;
      }
      ::close(fd);
    }
    fail("no /dev/ssnvme* with snvme ABI " + std::to_string(TUTTI_SNVME_ABI_VERSION) +
         ": Key Idea 3 runs only inside the snvme window (run_tutti_window.sh)");
  }
  ~Snvme()
  {
    if (descriptor >= 0) { ::close(descriptor); }
  }
  Snvme(Snvme const&)            = delete;
  Snvme& operator=(Snvme const&) = delete;
};

struct PinnedGpuMemory {
  std::uint8_t* allocation = nullptr;
  std::uint8_t* data       = nullptr;
  gdx::PagedDestination pages{};
  PinnedGpuMemory(Snvme const& snvme, std::uint64_t bytes, std::string const& what)
  {
    if (bytes % GPU_PAGE_BYTES != 0) { fail(what + ": pinned GPU memory must be whole 64 KiB pages"); }
    check_cuda(cudaMalloc(&allocation, bytes + GPU_PAGE_BYTES), "cudaMalloc " + what);
    data = reinterpret_cast<std::uint8_t*>(round_up(reinterpret_cast<std::uintptr_t>(allocation), GPU_PAGE_BYTES));
    check_cuda(cudaMemset(data, 0, bytes), "cudaMemset " + what);
    check_cuda(cudaDeviceSynchronize(), "cudaMemset " + what);
    pages.page_bytes = GPU_PAGE_BYTES;
    pages.page_bus_addresses.assign(bytes / GPU_PAGE_BYTES, 0);
    nvm_ioctl_map request{};
    request.vaddr_start = reinterpret_cast<std::uintptr_t>(data);
    request.n_pages     = bytes / GPU_PAGE_BYTES;
    request.ioaddrs     = reinterpret_cast<std::uintptr_t>(pages.page_bus_addresses.data());
    request.ioq_idx     = -1;
    request.is_cq       = -1;
    request.group_id    = 0;
    request.map_kind    = NVM_MAP_KIND_DATA;
    if (ioctl(snvme.descriptor, NVM_MAP_DEVICE_MEMORY, &request) != 0) {
      fail("NVM_MAP_DEVICE_MEMORY of " + what + ": " + std::strerror(errno));
    }
    for (auto const address : pages.page_bus_addresses) {
      if (address < snvme.gpu_bar1.first || address + GPU_PAGE_BYTES > snvme.gpu_bar1.first + snvme.gpu_bar1.second) {
        fail(what + ": a pinned page lies outside GPU BAR1");
      }
    }
  }
  ~PinnedGpuMemory() { cudaFree(allocation); }
  PinnedGpuMemory(PinnedGpuMemory const&)            = delete;
  PinnedGpuMemory& operator=(PinnedGpuMemory const&) = delete;
};

void add_region_chains(std::vector<gdx::C2hTransfer>& transfers,
                       std::uint64_t source_begin,
                       std::uint64_t staging_begin,
                       std::uint64_t region_bytes)
{
  for (std::uint64_t piece = 0; piece * CHAIN_PIECE_BYTES < region_bytes; ++piece) {
    for (std::uint32_t size_class = 0; size_class < SIZE_CLASSES; ++size_class) {
      std::uint64_t const offset = piece * CHAIN_PIECE_BYTES;
      std::uint64_t const bytes  = std::min<std::uint64_t>((size_class + 1) * GPU_PAGE_BYTES, region_bytes - offset);
      transfers.push_back({source_begin + offset, staging_begin + offset, bytes});
    }
  }
}

struct GpuCard {
  int index = 0;
  gdx::Card card;
  std::unique_ptr<gdx::GpuControlledCu> feeder, main_drain, chars_drain;
  std::unique_ptr<gdx::FpgaDramWindow> window;
  std::unique_ptr<PinnedGpuMemory> staging;
  std::unique_ptr<gdx::PinnedHostPages> descriptor_pages;
  std::unique_ptr<gdx::C2hChainTable> chains;
  gdx::ChainStart* device_chains = nullptr;
  std::unique_ptr<gdx::XdmaC2hChannel> channel;
  GpuCardControlView control_view{};
  cudaStream_t init_stream = nullptr;

  ~GpuCard()
  {
    channel.reset();
    if (init_stream != nullptr) { cudaStreamDestroy(init_stream); }
    if (device_chains != nullptr) { cudaFree(device_chains); }
  }
};

bool event_finished_within(cudaEvent_t event, double timeout_s)
{
  auto const deadline = std::chrono::steady_clock::now() + std::chrono::duration<double>(timeout_s);
  while (true) {
    cudaError_t const state = cudaEventQuery(event);
    if (state == cudaSuccess) { return true; }
    if (state != cudaErrorNotReady) { check_cuda(state, "cudaEventQuery"); }
    if (std::chrono::steady_clock::now() > deadline) { return false; }
    std::this_thread::sleep_for(std::chrono::microseconds(20));
  }
}

}  // namespace gpu_runtime_detail

using namespace gpu_runtime_detail;

struct GpuRuntime::Impl {
  Runtime::Options options;
  WindowLayout layout;
  std::uint32_t compact_mode        = 0;
  std::uint32_t header_compact_mode = 0;
  std::unique_ptr<Snvme> snvme;
  std::array<std::unique_ptr<GpuCard>, NUM_CARDS> cards;
  GpuCardControlView* d_card_views = nullptr;
  std::unique_ptr<GpuNvmeSubsystem> nvme;

  // Reusable split-execution device scratch (protected by `split_mutex`).
  std::mutex split_mutex;
  cudaStream_t exec_stream        = nullptr;
  cudaEvent_t exec_done           = nullptr;
  GpuPipelineIpc* d_ipc           = nullptr;
  GpuBatchOutputRecord* d_outputs = nullptr;
  GpuSplitSummary* h_summary      = nullptr;
  GpuSplitSummary* d_summary      = nullptr;

  // Reusable footer-planning mapped pinned scratch (protected by `split_mutex`).
  GpuParsedFooter* h_footers     = nullptr;
  GpuParsedFooter* d_footers     = nullptr;
  std::uint32_t* d_footer_fids   = nullptr;
  std::int32_t* d_footer_nvme_st = nullptr;
  std::size_t footer_cap         = 0;

  ~Impl()
  {
    if (d_footer_nvme_st != nullptr) { cudaFree(d_footer_nvme_st); }
    if (d_footer_fids != nullptr) { cudaFree(d_footer_fids); }
    if (h_footers != nullptr) { cudaFreeHost(h_footers); }
    if (h_summary != nullptr) { cudaFreeHost(h_summary); }
    if (d_outputs != nullptr) { cudaFree(d_outputs); }
    if (d_ipc != nullptr) { cudaFree(d_ipc); }
    if (exec_done != nullptr) { cudaEventDestroy(exec_done); }
    if (exec_stream != nullptr) { cudaStreamDestroy(exec_stream); }
    nvme.reset();
    if (d_card_views != nullptr) { cudaFree(d_card_views); }
  }
};

namespace {
std::mutex g_open_mutex;
std::unique_ptr<GpuRuntime> g_gpu_runtime;

void take_over_card(GpuCard& gpu_card,
                    int index,
                    std::string const& xclbin_path,
                    WindowLayout const& layout,
                    Snvme const& snvme)
{
  gpu_card.index = index;
  gpu_card.card  = gdx::open_card(kSmartSsdFpgaBdfs[std::size_t(index)], xclbin_path);

  // Verify that the programmed xclbin contains the integrated scan kernel IP (no silent fallback to another image).
  bool has_scan_ip = false;
  for (auto const& ip : gpu_card.card.image.get_ips()) {
    auto const name = ip.get_name();
    if (name.rfind("lightweight_integrated_kernel:", 0) == 0 || name.rfind("fsc_engine_kernel:", 0) == 0) {
      has_scan_ip = true;
      break;
    }
  }
  if (!has_scan_ip) {
    fail(xclbin_path + " has neither lightweight_integrated_kernel nor fsc_engine_kernel in IP_LAYOUT");
  }

  gpu_card.feeder      = std::make_unique<gdx::GpuControlledCu>(gpu_card.card, "engine_feeder:{engine_feeder_1}");
  gpu_card.main_drain  = std::make_unique<gdx::GpuControlledCu>(gpu_card.card, "engine_drain:{engine_drain_1}");
  gpu_card.chars_drain = std::make_unique<gdx::GpuControlledCu>(gpu_card.card, "engine_drain:{engine_drain_2}");

  int const bank = gpu_card.feeder->register_map().argument("chunk_words").memory_index;
  for (auto const* cu : {gpu_card.feeder.get(), gpu_card.main_drain.get(), gpu_card.chars_drain.get()}) {
    for (auto const& argument : cu->register_map().arguments) {
      if (argument.memory_index >= 0 && argument.size_bytes == 8 && argument.memory_index != bank &&
          argument.offset != 0) {
        fail(cu->register_map().name + " argument " + argument.name + " is not in memory bank " + std::to_string(bank));
      }
    }
  }
  gpu_card.window = std::make_unique<gdx::FpgaDramWindow>(gpu_card.card, layout.bytes, bank);

  std::uint64_t const staging_bytes = layout.main_gpu_bytes + layout.chars_gpu_bytes + GPU_PAGE_BYTES;
  gpu_card.staging =
    std::make_unique<PinnedGpuMemory>(snvme, staging_bytes, "card " + std::to_string(index) + " staging");

  std::uint64_t const window_begin = gpu_card.window->fpga_address(0, layout.bytes);
  std::vector<gdx::C2hTransfer> transfers;
  add_region_chains(transfers, window_begin + layout.main, 0, layout.main_gpu_bytes);
  auto const chars_first_chain = std::uint32_t(transfers.size());
  add_region_chains(transfers, window_begin + layout.chars, layout.main_gpu_bytes, layout.chars_gpu_bytes);
  gpu_card.descriptor_pages = std::make_unique<gdx::PinnedHostPages>(transfers.size());
  gpu_card.chains           = std::make_unique<gdx::C2hChainTable>(
    gpu_card.descriptor_pages->data(), gpu_card.descriptor_pages->page_bus_addresses(),
    gdx::SourceRange{window_begin, window_begin + layout.bytes}, gpu_card.staging->pages);
  for (auto const& transfer : transfers) { gpu_card.chains->add(transfer); }
  auto const& starts = gpu_card.chains->starts();
  check_cuda(cudaMalloc(&gpu_card.device_chains, starts.size() * sizeof(gdx::ChainStart)), "cudaMalloc chain table");
  check_cuda(cudaMemcpy(gpu_card.device_chains, starts.data(), starts.size() * sizeof(gdx::ChainStart),
                        cudaMemcpyHostToDevice),
             "chain table copy");

  check_cuda(cudaStreamCreateWithFlags(&gpu_card.init_stream, cudaStreamNonBlocking), "cudaStreamCreate init");
  for (auto* cu : {gpu_card.feeder.get(), gpu_card.main_drain.get(), gpu_card.chars_drain.get()}) {
    cu->verify_gpu_access(gpu_card.init_stream, true, ACCESS_CHECK_TIMEOUT_S);
  }

  // Write every line of the main + chars output regions once (see ki3_zero_output_window_kernel for why), so the
  // up-to-64 KiB tail that a size-selected chain reads past the drain output is never an uninitialized ECC line.
  {
    auto* const window_bytes = const_cast<std::uint8_t*>(gpu_card.window->gpu().data);
    std::uint64_t const zero_begin = layout.main;
    std::uint64_t const zero_bytes = layout.main_bar4_bytes + layout.chars_bar4_bytes;
    if (zero_begin % sizeof(uint4) != 0 || zero_bytes % sizeof(uint4) != 0) {
      fail("BAR4 output regions are not 16-byte aligned");
    }
    ki3_zero_output_window_kernel<<<1024, 256, 0, gpu_card.init_stream>>>(
      reinterpret_cast<uint4*>(window_bytes + zero_begin), zero_bytes / sizeof(uint4));
    check_cuda(cudaGetLastError(), "ki3_zero_output_window_kernel launch");
    check_cuda(cudaStreamSynchronize(gpu_card.init_stream), "zero BAR4 output regions of card " + std::to_string(index));
  }

  std::uint64_t const writeback_offset = layout.main_gpu_bytes + layout.chars_gpu_bytes;
  gpu_card.channel                     = std::make_unique<gdx::XdmaC2hChannel>(gpu_card.card, XDMA_CHANNEL);
  gpu_card.channel->take_over(gpu_card.staging->pages.page_bus_addresses[writeback_offset / GPU_PAGE_BYTES]);

  GpuCardControlView& view = gpu_card.control_view;
  view.feeder              = gpu_card.feeder->gpu();
  view.main_drain          = gpu_card.main_drain->gpu();
  view.chars_drain         = gpu_card.chars_drain->gpu();
  view.feeder_jobs_off     = gpu_card.feeder->argument_offset("job_words");
  view.feeder_chunks_off   = gpu_card.feeder->argument_offset("chunk_words");
  view.feeder_count_off    = gpu_card.feeder->argument_offset("job_count");
  view.main_out_off        = gpu_card.main_drain->argument_offset("output_words");
  view.main_sum_off        = gpu_card.main_drain->argument_offset("summary_words");
  view.main_mask_off       = gpu_card.main_drain->argument_offset("output_word_mask");
  view.chars_out_off       = gpu_card.chars_drain->argument_offset("output_words");
  view.chars_sum_off       = gpu_card.chars_drain->argument_offset("summary_words");
  view.chars_mask_off      = gpu_card.chars_drain->argument_offset("output_word_mask");
  view.window              = gpu_card.window->gpu();
  view.channel             = gpu_card.channel->gpu(
    reinterpret_cast<volatile std::uint32_t*>(gpu_card.staging->data + writeback_offset), gpu_card.device_chains,
    std::uint32_t(starts.size()));
  view.gpu_staging         = gpu_card.staging->data;
  view.chars_first_chain   = chars_first_chain;
}

struct MergedFileExtent {
  std::uint32_t file_id       = 0;
  std::uint64_t file_start    = 0;
  std::uint64_t file_end      = 0;
  std::uint64_t buffer_offset = 0;
};

}  // namespace

GpuRuntime& GpuRuntime::open(Runtime::Options const& options)
{
  std::lock_guard const lock(g_open_mutex);
  if (g_gpu_runtime) { fail("GPU runtime already open"); }
  g_gpu_runtime.reset(new GpuRuntime(options));
  return *g_gpu_runtime;
}

GpuRuntime& GpuRuntime::get()
{
  std::lock_guard const lock(g_open_mutex);
  if (!g_gpu_runtime) { fail("GPU runtime not open"); }
  return *g_gpu_runtime;
}

GpuRuntime::GpuRuntime(Runtime::Options const& options) : impl_(std::make_unique<Impl>())
{
  impl_->options      = options;
  impl_->compact_mode = options.compact_tiles_mode != 0 ? options.compact_tiles_mode : (options.compact_tiles ? 2u : 0u);
  if (impl_->compact_mode == 2) {
    fail("compact-tile mode 2 is not supported by the Key Idea 3 runtime");
  }
  impl_->header_compact_mode =
    impl_->compact_mode == 4 ? 2u : (impl_->compact_mode == 5 ? 1u : impl_->compact_mode);
  // Multi-batch split staging per card: at least 512 MiB main (64 x 8 MiB pieces) and 256 MiB chars (32 x 8 MiB
  // pieces) = 768 MiB per card (6.0 GiB total across 8 cards in 96 GiB GPU BAR1; 2.0 GiB BAR4 window per 4 GiB card).
  impl_->options.main_slot_bytes  = std::max<std::uint64_t>(impl_->options.main_slot_bytes, 512ULL << 20);
  impl_->options.chars_slot_bytes = std::max<std::uint64_t>(impl_->options.chars_slot_bytes, 256ULL << 20);
  auto const is_power_of_two = [](std::uint64_t v) { return v != 0 && (v & (v - 1)) == 0; };
  if (!is_power_of_two(impl_->options.main_slot_bytes) || !is_power_of_two(impl_->options.chars_slot_bytes)) {
    fail("output slot sizes must be powers of two");
  }
  for (auto const bytes : {impl_->options.main_slot_bytes, impl_->options.chars_slot_bytes, INPUT_SLOT_BYTES}) {
    if (bytes == 0 || bytes % CHAIN_PIECE_BYTES != 0) { fail("slot sizes must be whole 8 MiB chain pieces"); }
  }
  char const* connections = std::getenv("CUDA_DEVICE_MAX_CONNECTIONS");
  if (connections == nullptr || std::strtoul(connections, nullptr, 10) < MIN_DEVICE_CONNECTIONS) {
    fail("CUDA_DEVICE_MAX_CONNECTIONS must be >= " + std::to_string(MIN_DEVICE_CONNECTIONS) + " before CUDA starts");
  }

  int cuda_device = 0;
  check_cuda(cudaGetDevice(&cuda_device), "cudaGetDevice");
  gdx::require_stream_memory_operations(cuda_device);
  impl_->layout = make_window_layout(impl_->options.main_slot_bytes, impl_->options.chars_slot_bytes);
  impl_->snvme  = std::make_unique<Snvme>();

  std::array<GpuCardControlView, NUM_CARDS> host_views{};
  std::array<std::array<std::uint64_t, 2>, NUM_CARDS> slot_bar4_bus_bases{};
  for (std::size_t c = 0; c < NUM_CARDS; ++c) {
    impl_->cards[c] = std::make_unique<GpuCard>();
    take_over_card(*impl_->cards[c], int(c), impl_->options.xclbin_path, impl_->layout, *impl_->snvme);
    host_views[c]             = impl_->cards[c]->control_view;
    std::uint64_t const w_bus = impl_->cards[c]->window->bus_address();
    slot_bar4_bus_bases[c][0] = w_bus + impl_->layout.input_slot[0];
    slot_bar4_bus_bases[c][1] = w_bus + impl_->layout.input_slot[1];
  }
  check_cuda(cudaMalloc(&impl_->d_card_views, sizeof(host_views)), "cudaMalloc card control views");
  check_cuda(cudaMemcpy(impl_->d_card_views, host_views.data(), sizeof(host_views), cudaMemcpyHostToDevice),
             "copy card control views");

  // Attach to all 8 snvme controllers, allocate QP_0 (0..7) and QP_1 (8..15), build BAR4 + tail PRPs, and pre-cache
  // FIEMAP extents for all dataset Parquet files.
  impl_->nvme = std::make_unique<GpuNvmeSubsystem>(slot_bar4_bus_bases, INPUT_SLOT_BYTES);

  check_cuda(cudaStreamCreateWithFlags(&impl_->exec_stream, cudaStreamNonBlocking), "cudaStreamCreate exec");
  check_cuda(cudaEventCreateWithFlags(&impl_->exec_done, cudaEventDisableTiming), "cudaEventCreate exec");
  check_cuda(cudaMalloc(&impl_->d_ipc, sizeof(GpuPipelineIpc)), "cudaMalloc pipeline ipc");
  check_cuda(cudaMalloc(&impl_->d_outputs, NUM_CARDS * MAX_BATCHES_PER_CARD * sizeof(GpuBatchOutputRecord)),
             "cudaMalloc batch outputs");
  check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&impl_->h_summary), sizeof(GpuSplitSummary), cudaHostAllocMapped),
             "cudaHostAlloc split summary");
  check_cuda(cudaHostGetDevicePointer(reinterpret_cast<void**>(&impl_->d_summary), impl_->h_summary, 0),
             "cudaHostGetDevicePointer split summary");

  impl_->footer_cap = impl_->nvme->num_files();
  check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&impl_->h_footers),
                           impl_->footer_cap * sizeof(GpuParsedFooter),
                           cudaHostAllocMapped),
             "cudaHostAlloc parsed footers");
  check_cuda(cudaHostGetDevicePointer(reinterpret_cast<void**>(&impl_->d_footers), impl_->h_footers, 0),
             "cudaHostGetDevicePointer parsed footers");
  check_cuda(cudaMalloc(&impl_->d_footer_fids, impl_->footer_cap * sizeof(std::uint32_t)), "cudaMalloc footer fids");
  check_cuda(cudaMalloc(&impl_->d_footer_nvme_st, impl_->footer_cap * sizeof(std::int32_t)),
             "cudaMalloc footer nvme statuses");
}

GpuRuntime::~GpuRuntime() = default;

std::uint64_t GpuRuntime::cached_file_bytes(std::string const& path) const
{
  auto const fid = impl_->nvme->file_id_of(path);
  return impl_->nvme->bytes_of_file(fid);
}

std::vector<GpuParsedFooter> GpuRuntime::plan_files_on_gpu(
  std::vector<std::string> const& file_paths,
  GpuStatPruneSpec const& prune_spec)
{
  if (file_paths.empty()) { return {}; }
  if (file_paths.size() > impl_->footer_cap) {
    fail("plan_files_on_gpu received " + std::to_string(file_paths.size()) + " files, exceeding cap " +
         std::to_string(impl_->footer_cap));
  }

  std::vector<std::uint32_t> fids(file_paths.size());
  std::uint64_t tail_bytes_total = 0;
  for (std::size_t i = 0; i < file_paths.size(); ++i) {
    fids[i] = impl_->nvme->file_id_of(file_paths[i]);
    tail_bytes_total += std::min<std::uint64_t>(impl_->nvme->bytes_of_file(fids[i]), NVME_TAIL_SLOT_BYTES);
  }

  std::lock_guard const lock(impl_->split_mutex);
  NvtxRange const range("flowcsd::ki3_gpu_footer_prune");
  auto const n = std::uint32_t(fids.size());
  check_cuda(cudaMemcpyAsync(impl_->d_footer_fids, fids.data(), n * sizeof(std::uint32_t), cudaMemcpyHostToDevice,
                             impl_->exec_stream),
             "copy footer file_ids");

  // 1a. Parallel NVMe tail reads (1 warp/file across all 8 SmartSSDs over QP_0).
  read_file_tails_kernel<<<n, 32, 0, impl_->exec_stream>>>(impl_->nvme->view(), impl_->d_footer_fids, n,
                                                           impl_->d_footer_nvme_st);
  check_cuda(cudaGetLastError(), "read_file_tails_kernel launch");

  // 1b. Parallel GPU Thrift FileMetaData parsing + row-group statistics pruning (1 thread/file).
  unsigned const parse_blocks = (n + 63u) / 64u;
  parse_and_prune_footers_kernel<<<parse_blocks, 64, 0, impl_->exec_stream>>>(
    impl_->nvme->view(), impl_->d_footer_fids, impl_->d_footer_nvme_st, n, prune_spec, impl_->d_footers);
  check_cuda(cudaGetLastError(), "parse_and_prune_footers_kernel launch");
  check_cuda(cudaEventRecord(impl_->exec_done, impl_->exec_stream), "record footer event");
  if (!event_finished_within(impl_->exec_done, KERNEL_WATCHDOG_S)) {
    fail("GPU footer read/parse kernel timed out");
  }
  add_bytes(byte_counter::nvme_read_issued, tail_bytes_total);
  add_count(event_counter::io_requests, n);

  std::vector<GpuParsedFooter> out(n);
  for (std::uint32_t i = 0; i < n; ++i) {
    out[i] = impl_->h_footers[i];
    if (out[i].status != GPU_FOOTER_OK) {
      fail("GPU footer parse failed on " + file_paths[i] + " (status=" + std::to_string(out[i].status) +
           ", nvme=" + std::to_string(out[i].nvme_status) + ")");
    }
  }
  return out;
}

GpuSplitScanResult GpuRuntime::scan_split(
  std::vector<GpuSplitFileSlice> const& files,
  std::vector<cudf::data_type> const& unique_types,
  std::vector<std::string> const& unique_names,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  auto const num_cols = std::uint32_t(unique_types.size());
  if (num_cols > MAX_SPLIT_COLS) { fail("split projects more than " + std::to_string(MAX_SPLIT_COLS) + " columns"); }

  // 1. Group surviving `(file_id, RowGroupJob)` items by SmartSSD card `0..7`.
  struct PendingRg {
    std::uint32_t file_id      = 0;
    std::uint64_t file_bytes   = 0;
    RowGroupJob const* rg_job  = nullptr;
    std::uint64_t rough_in_len = 0;
  };
  std::array<std::vector<PendingRg>, NUM_CARDS> per_card_rgs;
  std::uint32_t total_rgs = 0;
  for (auto const& fslice : files) {
    if (fslice.row_groups.empty()) { continue; }
    std::uint32_t const fid    = impl_->nvme->file_id_of(fslice.path);
    std::uint32_t const card   = impl_->nvme->card_of_file(fid);
    std::uint64_t const fbytes = impl_->nvme->bytes_of_file(fid);
    for (auto const& rg : fslice.row_groups) {
      std::uint64_t rough = 0;
      for (auto const& ch : rg.chunks) {
        std::uint64_t const span = ch.bitmap_mode != 0 ? round_up((ch.rows + 7) / 8, BEAT_BYTES) : ch.bytes;
        rough += span + 2 * FILE_ALIGN_BYTES;
      }
      if (rough > INPUT_SLOT_BYTES) {
        fail(fslice.path + " row group " + std::to_string(rg.row_group) + " input (" + std::to_string(rough) +
             " B) exceeds the 128 MiB slot");
      }
      per_card_rgs[card].push_back({fid, fbytes, &rg, rough});
      ++total_rgs;
    }
  }

  GpuSplitScanResult empty_res;
  if (total_rgs == 0) {
    empty_res.unique_columns.reserve(num_cols);
    for (std::uint32_t u = 0; u < num_cols; ++u) {
      empty_res.unique_columns.push_back(cudf::make_empty_column(unique_types[u]));
    }
    return empty_res;
  }

  // 2. Coalesce row groups on each card into `>= 4 MiB` (`16 MiB` target, `<= 128 MiB` cap) double-buffered slot
  //    batches, merge intra-file 4 KiB extents, and emit `<= 64 KiB` PRP-window-bounded NVMe commands.
  std::array<std::uint32_t, NUM_CARDS> card_batch_first{};
  std::array<std::uint32_t, NUM_CARDS> card_batch_count{};
  std::array<std::uint32_t, NUM_CARDS> card_cmd_first{};
  std::array<std::uint32_t, NUM_CARDS> card_cmd_count{};
  std::vector<GpuSlotBatchDesc> host_batches;
  std::vector<GpuRgJobDesc> host_rgs;
  std::vector<GpuChunkJobDesc> host_chunks;
  std::vector<Interval> host_intervals;
  std::vector<std::uint8_t> host_bitmaps;
  std::vector<GpuNvmeCmdDesc> host_cmds;

  std::uint32_t global_rg_cursor = 0;
  for (std::size_t c = 0; c < NUM_CARDS; ++c) {
    card_batch_first[c] = std::uint32_t(host_batches.size());
    card_cmd_first[c]   = std::uint32_t(host_cmds.size());
    auto const& list    = per_card_rgs[c];
    std::size_t cursor  = 0;
    while (cursor < list.size()) {
      std::size_t end          = cursor;
      std::uint64_t rough_sum  = 0;
      std::uint32_t beat_est   = 1;  // JOB_SCAN_END
      while (end < list.size()) {
        std::uint32_t rg_beats = 2;  // START + END
        for (auto const& ch : list[end].rg_job->chunks) {
          rg_beats += 1u + std::uint32_t((ch.intervals.size() + 3u) / 4u);
        }
        bool const fits = (rough_sum + list[end].rough_in_len <= INPUT_SLOT_BYTES) &&
                          (std::uint64_t(beat_est + rg_beats) * BEAT_BYTES <= JOB_SLOT_BYTES);
        if (end > cursor && (!fits || rough_sum >= BATCH_TARGET_BYTES)) { break; }
        if (!fits) { fail("single row group exceeds job or input slot capacity on card " + std::to_string(c)); }
        rough_sum += list[end].rough_in_len;
        beat_est += rg_beats;
        ++end;
      }

      std::uint32_t const batch_local_idx = std::uint32_t(host_batches.size()) - card_batch_first[c];
      if (batch_local_idx >= MAX_BATCHES_PER_CARD) {
        fail("card " + std::to_string(c) + " exceeds MAX_BATCHES_PER_CARD (" + std::to_string(MAX_BATCHES_PER_CARD) +
             ") in one split");
      }

      // Build merged 4 KiB-aligned extents per file inside this batch `[cursor, end)`.
      std::vector<MergedFileExtent> raw_exts;
      for (std::size_t i = cursor; i < end; ++i) {
        auto const& item = list[i];
        for (auto const& ch : item.rg_job->chunks) {
          if (ch.bitmap_mode != 0 && !ch.external_bitmap.empty()) { continue; }
          std::uint64_t const span = ch.bitmap_mode != 0 ? round_up((ch.rows + 7) / 8, BEAT_BYTES) : ch.bytes;
          if (span == 0) { continue; }
          std::uint64_t const f_start = round_down(ch.file_offset, FILE_ALIGN_BYTES);
          std::uint64_t const f_end   = std::min(item.file_bytes, round_up(ch.file_offset + span, FILE_ALIGN_BYTES));
          raw_exts.push_back({item.file_id, f_start, f_end, 0});
        }
      }
      std::sort(raw_exts.begin(), raw_exts.end(), [](MergedFileExtent const& a, MergedFileExtent const& b) {
        return a.file_id != b.file_id ? (a.file_id < b.file_id) : (a.file_start < b.file_start);
      });
      std::vector<MergedFileExtent> merged_exts;
      for (auto const& e : raw_exts) {
        if (!merged_exts.empty() && merged_exts.back().file_id == e.file_id &&
            e.file_start <= merged_exts.back().file_end) {
          merged_exts.back().file_end = std::max(merged_exts.back().file_end, e.file_end);
        } else {
          merged_exts.push_back(e);
        }
      }
      std::uint64_t slot_off = 0;
      for (auto& e : merged_exts) {
        e.buffer_offset = slot_off;
        slot_off += (e.file_end - e.file_start);
      }
      std::uint64_t bm_slot_cursor = round_up(slot_off, BEAT_BYTES);

      auto locate_in_slot = [&](std::uint32_t fid, std::uint64_t f_off) -> std::uint64_t {
        for (auto const& e : merged_exts) {
          if (e.file_id == fid && f_off >= e.file_start && f_off < e.file_end) {
            return e.buffer_offset + (f_off - e.file_start);
          }
        }
        fail("chunk file offset outside batch extents");
      };

      // Emit `<= 64 KiB` NVMe commands that never cross a 128 KiB PRP-list window boundary.
      std::size_t const cmd_begin = host_cmds.size();
      for (auto const& e : merged_exts) {
        std::uint64_t const len = e.file_end - e.file_start;
        for (std::uint64_t done = 0; done < len;) {
          std::uint64_t const cur_slot   = e.buffer_offset + done;
          std::uint64_t const win_remain = NVME_PRP_WINDOW_BYTES - (cur_slot % NVME_PRP_WINDOW_BYTES);
          std::uint64_t const ask        = std::min({len - done, NVME_CMD_MAX_BYTES, win_remain});
          host_cmds.push_back({std::uint16_t(batch_local_idx), 0, 0, e.file_id, std::uint32_t(ask),
                               e.file_start + done, cur_slot});
          done += ask;
        }
      }
      auto const cmds_in_batch = std::uint32_t(host_cmds.size() - cmd_begin);
      for (std::size_t k = cmd_begin; k < host_cmds.size(); ++k) { host_cmds[k].cmds_in_batch = cmds_in_batch; }

      // Emit `GpuRgJobDesc` and `GpuChunkJobDesc` entries for this batch.
      std::uint32_t const first_rg = std::uint32_t(host_rgs.size());
      std::uint32_t const num_rgs  = std::uint32_t(end - cursor);
      for (std::uint32_t r = 0; r < num_rgs; ++r) {
        auto const& item      = list[cursor + r];
        auto const& rg        = *item.rg_job;
        std::uint32_t const first_ch = std::uint32_t(host_chunks.size());
        std::uint32_t pred_seq       = 0;
        std::uint32_t proj_seq       = 0;
        for (auto const& ch : rg.chunks) {
          GpuChunkJobDesc desc{};
          if (ch.predicate) {
            desc.chunk_id = 0x80000000u | (r * 64u + pred_seq++);
          } else {
            desc.chunk_id = r * num_cols + proj_seq++;
          }
          desc.physical_type  = std::uint8_t(ch.type);
          desc.snappy         = ch.snappy ? 1u : 0u;
          desc.max_def_level  = std::uint8_t(ch.max_definition_level);
          desc.predicate      = ch.predicate ? 1u : 0u;
          desc.bitmap_mode    = ch.bitmap_mode;
          desc.interval_count = std::uint8_t(ch.intervals.size());
          desc.first_interval = std::uint32_t(host_intervals.size());
          if (ch.bitmap_mode != 0) {
            std::uint64_t const needed  = (ch.rows + 7) / 8;
            std::uint64_t const aligned = round_up(needed, BEAT_BYTES);
            desc.bytes                  = std::uint32_t(aligned);
            desc.physical_type          = std::uint8_t(PhysicalType::BYTE_ARRAY);
            desc.snappy                 = 0;
            desc.max_def_level          = 0;
            desc.predicate              = 1;
            desc.interval_count         = 0;
            if (!ch.external_bitmap.empty()) {
              if (ch.external_bitmap.size() < needed) { fail("external_bitmap shorter than ceil(rows / 8)"); }
              desc.has_inline_bitmap = 1;
              desc.slot_offset       = bm_slot_cursor;
              bm_slot_cursor += aligned;
              desc.bitmap_src_off = std::uint32_t(host_bitmaps.size());
              host_bitmaps.resize(host_bitmaps.size() + aligned, 0);
              std::memcpy(host_bitmaps.data() + desc.bitmap_src_off, ch.external_bitmap.data(), needed);
            } else if (aligned != 0) {
              if (ch.file_offset % BEAT_BYTES != 0) { fail("file-backed bitmap offset is not 64 B-aligned"); }
              desc.slot_offset = locate_in_slot(item.file_id, ch.file_offset);
            }
          } else {
            if (ch.predicate == ch.intervals.empty() || ch.intervals.size() > 32) {
              fail("invalid interval count on chunk");
            }
            desc.bytes       = std::uint32_t(ch.bytes);
            desc.slot_offset = ch.bytes ? locate_in_slot(item.file_id, ch.file_offset) : 0ULL;
            host_intervals.insert(host_intervals.end(), ch.intervals.begin(), ch.intervals.end());
          }
          host_chunks.push_back(desc);
        }
        if (proj_seq != num_cols) {
          fail("row group projected chunk count (" + std::to_string(proj_seq) + ") != unique_cols (" +
               std::to_string(num_cols) + ")");
        }
        if (bm_slot_cursor > INPUT_SLOT_BYTES) { fail("slot batch input exceeds INPUT_SLOT_BYTES"); }
        host_rgs.push_back({rg.row_group, std::uint32_t(rg.rows), first_ch, std::uint32_t(rg.chunks.size())});
      }
      host_batches.push_back({first_rg, num_rgs, global_rg_cursor, cmds_in_batch});
      global_rg_cursor += num_rgs;
      cursor = end;
    }
    card_batch_count[c] = std::uint32_t(host_batches.size()) - card_batch_first[c];
    card_cmd_count[c]   = std::uint32_t(host_cmds.size()) - card_cmd_first[c];
  }

  // 3. Execute the multi-card double-buffered GPU scan + GPU `IndexRecord` prefix-sum + single-table unpacking under
  //    `split_mutex` so concurrent pipeline splits never contend on `QP_0/1`, `BAR0`, `BAR2`, or `GPU BAR1` staging.
  std::lock_guard const lock(impl_->split_mutex);

  auto upload_uvec = [&]<typename T>(std::vector<T> const& vec) {
    rmm::device_uvector<T> dev(std::max<std::size_t>(1, vec.size()), stream, mr);
    if (!vec.empty()) {
      check_cuda(cudaMemcpyAsync(dev.data(), vec.data(), vec.size() * sizeof(T), cudaMemcpyHostToDevice, stream.get()),
                 "upload split descriptors");
    }
    return dev;
  };
  std::vector<std::uint32_t> batch_meta_vec(2 * NUM_CARDS + 2 * NUM_CARDS);
  std::memcpy(batch_meta_vec.data(), card_batch_first.data(), NUM_CARDS * 4);
  std::memcpy(batch_meta_vec.data() + NUM_CARDS, card_batch_count.data(), NUM_CARDS * 4);
  std::memcpy(batch_meta_vec.data() + 2 * NUM_CARDS, card_cmd_first.data(), NUM_CARDS * 4);
  std::memcpy(batch_meta_vec.data() + 3 * NUM_CARDS, card_cmd_count.data(), NUM_CARDS * 4);

  auto d_meta      = upload_uvec(batch_meta_vec);
  auto d_batches   = upload_uvec(host_batches);
  auto d_rgs       = upload_uvec(host_rgs);
  auto d_chunks    = upload_uvec(host_chunks);
  auto d_intervals = upload_uvec(host_intervals);
  auto d_bitmaps   = upload_uvec(host_bitmaps);
  auto d_cmds      = upload_uvec(host_cmds);

  GpuPipelineIpc host_ipc{};
  for (std::size_t c = 0; c < NUM_CARDS; ++c) {
    for (std::uint32_t b = 0; b < card_batch_count[c]; ++b) {
      if (host_batches[card_batch_first[c] + b].cmds_in_batch == 0u) {
        host_ipc.nvme_ready[c][b] = 1u;
      }
    }
  }
  check_cuda(cudaMemcpyAsync(impl_->d_ipc, &host_ipc, sizeof(GpuPipelineIpc), cudaMemcpyHostToDevice, stream.get()),
             "init pipeline ipc");
  *impl_->h_summary = GpuSplitSummary{};

  {
    NvtxRange const range("flowcsd::ki3_pipelined_scan");
    unsigned const total_blocks = CONSUMER_BLOCKS + PRODUCER_BLOCKS;
    ki3_pipelined_scan_kernel<<<total_blocks, STREAM_BLOCK_THREADS, 0, stream.get()>>>(
      impl_->nvme->view(), impl_->d_card_views, impl_->layout, impl_->header_compact_mode,
      d_meta.data(), d_meta.data() + NUM_CARDS, d_batches.data(), d_rgs.data(), d_chunks.data(),
      d_intervals.data(), d_bitmaps.data(), d_meta.data() + 2 * NUM_CARDS, d_meta.data() + 3 * NUM_CARDS,
      d_cmds.data(), impl_->d_ipc, impl_->d_outputs, impl_->d_summary);
    check_cuda(cudaGetLastError(), "ki3_pipelined_scan_kernel launch");
  }

  // 4. Step ⑤a: GPU region-directory validation & prefix-sum across all 8 CSDs (`S_tot = sum_r S_r`).
  bool const compact     = impl_->compact_mode != 0;
  bool const v5_tiles    = impl_->compact_mode >= 4;
  std::size_t const nreg = std::size_t(total_rgs) * std::max<std::uint32_t>(1u, num_cols);

  std::vector<std::uint8_t> host_is_str(std::max<std::uint32_t>(1u, num_cols), 0);
  std::vector<std::uint32_t> host_width(std::max<std::uint32_t>(1u, num_cols), 0);
  std::size_t num_string_cols = 0;
  for (std::uint32_t u = 0; u < num_cols; ++u) {
    if (unique_types[u].id() == cudf::type_id::STRING) {
      host_is_str[u] = 1u;
      ++num_string_cols;
    } else {
      host_width[u] = std::uint32_t(cudf::size_of(unique_types[u]));
    }
  }
  auto d_is_str = upload_uvec(host_is_str);
  auto d_width  = upload_uvec(host_width);

  rmm::device_uvector<GpuParsedRegionSlot> d_grid_slots(nreg, stream, mr);
  check_cuda(cudaMemsetAsync(d_grid_slots.data(), 0, nreg * sizeof(GpuParsedRegionSlot), stream.get()),
             "zero grid_slots");
  rmm::device_uvector<op::scan::csd_tile_region> d_compact_regions(compact ? nreg : 1, stream, mr);
  rmm::device_uvector<op::scan::csd_region_copy> d_plain_copies(compact ? 1 : nreg, stream, mr);

  ki3_parse_and_sum_index_kernel<<<1, 256, 0, stream.get()>>>(
    impl_->d_card_views, d_meta.data(), d_meta.data() + NUM_CARDS, d_batches.data(), impl_->d_outputs,
    total_rgs, num_cols, d_is_str.data(), d_width.data(), compact, v5_tiles, d_grid_slots.data(),
    d_compact_regions.data(), d_plain_copies.data(), impl_->d_summary);
  check_cuda(cudaGetLastError(), "ki3_parse_and_sum_index_kernel launch");
  check_cuda(cudaEventRecord(impl_->exec_done, stream.get()), "record split scan + index event");
  if (!event_finished_within(impl_->exec_done, KERNEL_WATCHDOG_S)) {
    fail("Key Idea 3 pipelined scan kernel timed out");
  }

  GpuSplitSummary const sum = *impl_->h_summary;
  if (sum.status != PIPE_OK) {
    if (sum.status == PIPE_XDMA_FAILED && sum.error_card >= 0 && sum.error_batch >= 0) {
      GpuBatchOutputRecord bad{};
      check_cuda(cudaMemcpy(&bad, impl_->d_outputs + sum.error_card * MAX_BATCHES_PER_CARD + sum.error_batch,
                            sizeof(bad), cudaMemcpyDeviceToHost),
                 "copy failed batch record");
      char hex[16];
      std::snprintf(hex, sizeof(hex), "0x%08x", bad.xdma_status);
      fail("Key Idea 3 XDMA C2H chain did not complete (card=" + std::to_string(sum.error_card) +
           ", batch=" + std::to_string(sum.error_batch) + ", stream=" + (bad.xdma_failed_stream ? "chars" : "main") +
           ", chain=" + std::to_string(bad.xdma_failed_chain) + ", writeback=" + std::to_string(bad.error_detail) +
           ", status=" + hex + ", completed_count=" + std::to_string(bad.xdma_completed) +
           ", main_xfer_bytes=" + std::to_string(bad.main_xfer_bytes) + ", chars_bytes=" +
           std::to_string(bad.chars_bytes) + ", main_arena_offset=" + std::to_string(bad.main_arena_offset) +
           ", chars_arena_offset=" + std::to_string(bad.chars_arena_offset) + ", index_records=" +
           std::to_string(bad.index_records) + ")");
    }
    if (sum.status == PIPE_BAD_SUMMARY && sum.error_card >= 0 && sum.error_batch >= 0) {
      GpuBatchOutputRecord bad{};
      check_cuda(cudaMemcpy(&bad, impl_->d_outputs + sum.error_card * MAX_BATCHES_PER_CARD + sum.error_batch,
                            sizeof(bad), cudaMemcpyDeviceToHost),
                 "copy failed batch summary");
      std::ignore = parse_scan_summary(
        bad.main_summary, bad.chars_summary,
        "on card " + std::to_string(sum.error_card) + " batch " + std::to_string(sum.error_batch));
    }
    fail("Key Idea 3 pipeline error " + std::to_string(sum.status) + " (card=" + std::to_string(sum.error_card) +
         ", batch=" + std::to_string(sum.error_batch) + ", detail=" + std::to_string(sum.error_detail) + ")");
  }

  // 5. Step ⑤b: single `cudf::table` allocation + single-pass unpacking directly out of `GPU BAR1` (`0` concatenate).
  std::uint64_t total_nvme_bytes = 0;
  for (auto const& cmd : host_cmds) { total_nvme_bytes += cmd.bytes; }
  add_bytes(byte_counter::nvme_read_issued, total_nvme_bytes);
  add_count(event_counter::io_requests, host_cmds.size());

  GpuSplitScanResult out;
  out.total_rows      = sum.total_rows;
  out.nvme_read_bytes = total_nvme_bytes;
  out.nvme_cmd_count  = host_cmds.size();
  out.unique_columns.resize(num_cols);
  if (sum.total_rows == 0 || num_cols == 0) {
    for (std::uint32_t u = 0; u < num_cols; ++u) {
      out.unique_columns[u] = cudf::make_empty_column(unique_types[u]);
    }
    return out;
  }
  if (sum.total_rows >= std::uint64_t(std::numeric_limits<cudf::size_type>::max())) {
    fail("split row count exceeds 32-bit cuDF size_type");
  }

  std::vector<rmm::device_buffer> data(num_cols), offsets(num_cols);
  std::vector<void*> host_col_dst(num_cols, nullptr);
  std::vector<std::uint8_t*> host_raw_chars_dst(num_cols, nullptr);
  for (std::uint32_t u = 0; u < num_cols; ++u) {
    if (unique_types[u].id() == cudf::type_id::STRING) {
      offsets[u] = rmm::device_buffer((sum.total_rows + 1) * sizeof(std::int32_t), stream, mr);
      check_cuda(cudaMemsetAsync(offsets[u].data(), 0, sizeof(std::int32_t), stream.get()), "offsets[0]");
      host_col_dst[u] = offsets[u].data();
      if (!compact) {
        if (sum.raw_chars_totals[u] >= std::uint64_t(std::numeric_limits<std::int32_t>::max())) {
          fail(unique_names[u] + " exceeds 32-bit cuDF string offsets");
        }
        data[u]               = rmm::device_buffer(sum.raw_chars_totals[u], stream, mr);
        host_raw_chars_dst[u] = static_cast<std::uint8_t*>(data[u].data());
      }
    } else {
      data[u]         = rmm::device_buffer(sum.total_rows * cudf::size_of(unique_types[u]), stream, mr);
      host_col_dst[u] = data[u].data();
    }
  }
  auto d_col_dst = upload_uvec(host_col_dst);

  if (compact) {
    NvtxRange const range("flowcsd::ki3_unpack_tiles");
    unsigned const reg_count = unsigned(total_rgs * num_cols);
    ki3_bind_compact_buffers_kernel<<<(reg_count + 255u) / 256u, 256, 0, stream.get()>>>(
      d_compact_regions.data(), reg_count, d_col_dst.data());
    check_cuda(cudaGetLastError(), "ki3_bind_compact_buffers_kernel launch");

    if (sum.value_tiles + sum.string_tiles >= std::uint64_t(std::numeric_limits<std::int32_t>::max())) {
      fail("too many compact tiles in split");
    }
    op::scan::csd_tile_decoder decoder(std::move(d_compact_regions), reg_count, sum.value_tiles, sum.string_tiles,
                                       stream, mr, v5_tiles);
    decoder.locate_tiles();
    decoder.decode_value_tiles();
    if (num_string_cols > 0) {
      std::vector<std::size_t> boundaries(num_string_cols + 1);
      for (std::size_t s = 0; s <= num_string_cols; ++s) { boundaries[s] = sum.string_col_first_tiles[s]; }
      auto const bytes_before = decoder.string_bytes_before(boundaries);
      std::vector<op::scan::csd_string_column> str_cols(num_string_cols);
      std::size_t s_ord = 0;
      for (std::uint32_t u = 0; u < num_cols; ++u) {
        if (unique_types[u].id() != cudf::type_id::STRING) { continue; }
        std::uint64_t const cbytes = bytes_before[s_ord + 1] - bytes_before[s_ord];
        if (cbytes >= std::uint64_t(std::numeric_limits<std::int32_t>::max())) {
          fail(unique_names[u] + " exceeds 32-bit cuDF string offsets");
        }
        data[u]         = rmm::device_buffer(cbytes, stream, mr);
        str_cols[s_ord] = {static_cast<std::uint8_t*>(data[u].data()), bytes_before[s_ord]};
        ++s_ord;
      }
      decoder.decode_string_tiles(str_cols.data(), str_cols.size());
    }
    decoder.finish();  // synchronizes stream before `split_mutex` releases `GPU BAR1` staging!
  } else {
    auto d_raw_chars = upload_uvec(host_raw_chars_dst);
    unsigned const reg_count = unsigned(total_rgs * num_cols);
    ki3_bind_plain_buffers_kernel<<<(reg_count + 255u) / 256u, 256, 0, stream.get()>>>(
      d_plain_copies.data(), d_grid_slots.data(), total_rgs, num_cols, d_col_dst.data(), d_raw_chars.data());
    check_cuda(cudaGetLastError(), "ki3_bind_plain_buffers_kernel launch");
    op::scan::launch_csd_region_copies(d_plain_copies.data(), reg_count, stream.get());
    stream.sync();
  }

  auto const nrows = static_cast<cudf::size_type>(sum.total_rows);
  for (std::uint32_t u = 0; u < num_cols; ++u) {
    if (unique_types[u].id() == cudf::type_id::STRING) {
      auto off_col = std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::INT32}, nrows + 1,
                                                    std::move(offsets[u]), rmm::device_buffer{}, 0);
      out.unique_columns[u] =
        cudf::make_strings_column(nrows, std::move(off_col), std::move(data[u]), 0, rmm::device_buffer{});
    } else {
      out.unique_columns[u] =
        std::make_unique<cudf::column>(unique_types[u], nrows, std::move(data[u]), rmm::device_buffer{}, 0);
    }
  }
  return out;
}

GpuScanOutput GpuRuntime::scan(FileScanRequest const& request,
                               ::cuda::stream_ref stream,
                               rmm::device_async_resource_ref mr)
{
  // Single-file compatibility entry point using the same GPU NVMe + BAR0 + BAR2 pipeline (`1` batch on the file's card).
  std::uint32_t const fid    = impl_->nvme->file_id_of(request.path);
  std::uint32_t const card   = impl_->nvme->card_of_file(fid);
  std::uint64_t const fbytes = impl_->nvme->bytes_of_file(fid);

  std::vector<MergedFileExtent> raw_exts;
  for (auto const& rg : request.row_groups) {
    for (auto const& ch : rg.chunks) {
      if (ch.bitmap_mode != 0 && !ch.external_bitmap.empty()) { continue; }
      std::uint64_t const span = ch.bitmap_mode != 0 ? round_up((ch.rows + 7) / 8, BEAT_BYTES) : ch.bytes;
      if (span == 0) { continue; }
      raw_exts.push_back({fid, round_down(ch.file_offset, FILE_ALIGN_BYTES),
                          std::min(fbytes, round_up(ch.file_offset + span, FILE_ALIGN_BYTES)), 0});
    }
  }
  std::sort(raw_exts.begin(), raw_exts.end(),
            [](MergedFileExtent const& a, MergedFileExtent const& b) { return a.file_start < b.file_start; });
  std::vector<MergedFileExtent> merged_exts;
  for (auto const& e : raw_exts) {
    if (!merged_exts.empty() && e.file_start <= merged_exts.back().file_end) {
      merged_exts.back().file_end = std::max(merged_exts.back().file_end, e.file_end);
    } else {
      merged_exts.push_back(e);
    }
  }
  std::uint64_t slot_off = 0;
  for (auto& e : merged_exts) {
    e.buffer_offset = slot_off;
    slot_off += (e.file_end - e.file_start);
  }
  std::uint64_t bm_cursor = round_up(slot_off, BEAT_BYTES);
  if (bm_cursor > INPUT_SLOT_BYTES) { fail(request.path + " exceeds 128 MiB single-batch slot"); }

  std::vector<GpuNvmeCmdDesc> cmds;
  for (auto const& e : merged_exts) {
    std::uint64_t const len = e.file_end - e.file_start;
    for (std::uint64_t done = 0; done < len;) {
      std::uint64_t const cur_slot = e.buffer_offset + done;
      std::uint64_t const win_rem  = NVME_PRP_WINDOW_BYTES - (cur_slot % NVME_PRP_WINDOW_BYTES);
      std::uint64_t const ask      = std::min({len - done, NVME_CMD_MAX_BYTES, win_rem});
      cmds.push_back({0, 0, 0, fid, std::uint32_t(ask), e.file_start + done, cur_slot});
      done += ask;
    }
  }
  for (auto& cmd : cmds) { cmd.cmds_in_batch = std::uint32_t(cmds.size()); }

  std::vector<GpuRgJobDesc> rgs;
  std::vector<GpuChunkJobDesc> chunks;
  std::vector<Interval> intervals;
  std::vector<std::uint8_t> bitmaps;
  for (auto const& rg : request.row_groups) {
    std::uint32_t const first_ch = std::uint32_t(chunks.size());
    for (auto const& ch : rg.chunks) {
      GpuChunkJobDesc d{};
      d.chunk_id       = ch.chunk_id;
      d.physical_type  = std::uint8_t(ch.type);
      d.snappy         = ch.snappy ? 1u : 0u;
      d.max_def_level  = std::uint8_t(ch.max_definition_level);
      d.predicate      = ch.predicate ? 1u : 0u;
      d.bitmap_mode    = ch.bitmap_mode;
      d.interval_count = std::uint8_t(ch.intervals.size());
      d.first_interval = std::uint32_t(intervals.size());
      if (ch.bitmap_mode != 0) {
        std::uint64_t const needed  = (ch.rows + 7) / 8;
        std::uint64_t const aligned = round_up(needed, BEAT_BYTES);
        d.bytes                     = std::uint32_t(aligned);
        d.physical_type             = std::uint8_t(PhysicalType::BYTE_ARRAY);
        d.predicate                 = 1;
        d.has_inline_bitmap         = 1;
        d.slot_offset               = bm_cursor;
        bm_cursor += aligned;
        d.bitmap_src_off = std::uint32_t(bitmaps.size());
        bitmaps.resize(bitmaps.size() + aligned, 0);
        std::memcpy(bitmaps.data() + d.bitmap_src_off, ch.external_bitmap.data(), needed);
      } else {
        d.bytes = std::uint32_t(ch.bytes);
        if (ch.bytes != 0) {
          for (auto const& e : merged_exts) {
            if (ch.file_offset >= e.file_start && ch.file_offset < e.file_end) {
              d.slot_offset = e.buffer_offset + (ch.file_offset - e.file_start);
              break;
            }
          }
        }
        intervals.insert(intervals.end(), ch.intervals.begin(), ch.intervals.end());
      }
      chunks.push_back(d);
    }
    rgs.push_back({rg.row_group, std::uint32_t(rg.rows), first_ch, std::uint32_t(rg.chunks.size())});
  }
  std::vector<GpuSlotBatchDesc> batches = {{0, std::uint32_t(rgs.size()), 0, std::uint32_t(cmds.size())}};

  std::lock_guard const lock(impl_->split_mutex);
  auto upload_uvec = [&]<typename T>(std::vector<T> const& vec) {
    rmm::device_uvector<T> dev(std::max<std::size_t>(1, vec.size()), stream, mr);
    if (!vec.empty()) {
      check_cuda(cudaMemcpyAsync(dev.data(), vec.data(), vec.size() * sizeof(T), cudaMemcpyHostToDevice, stream.get()),
                 "upload scan descriptors");
    }
    return dev;
  };
  std::vector<std::uint32_t> meta(4 * NUM_CARDS, 0);
  meta[NUM_CARDS + card]     = 1u;
  meta[3 * NUM_CARDS + card] = std::uint32_t(cmds.size());
  auto d_meta      = upload_uvec(meta);
  auto d_batches   = upload_uvec(batches);
  auto d_rgs       = upload_uvec(rgs);
  auto d_chunks    = upload_uvec(chunks);
  auto d_intervals = upload_uvec(intervals);
  auto d_bitmaps   = upload_uvec(bitmaps);
  auto d_cmds      = upload_uvec(cmds);

  GpuPipelineIpc host_ipc{};
  if (cmds.empty()) { host_ipc.nvme_ready[card][0] = 1u; }
  check_cuda(cudaMemcpyAsync(impl_->d_ipc, &host_ipc, sizeof(GpuPipelineIpc), cudaMemcpyHostToDevice, stream.get()),
             "init ipc");
  *impl_->h_summary = GpuSplitSummary{};

  ki3_pipelined_scan_kernel<<<CONSUMER_BLOCKS + PRODUCER_BLOCKS, STREAM_BLOCK_THREADS, 0, stream.get()>>>(
    impl_->nvme->view(), impl_->d_card_views, impl_->layout, impl_->header_compact_mode,
    d_meta.data(), d_meta.data() + NUM_CARDS, d_batches.data(), d_rgs.data(), d_chunks.data(),
    d_intervals.data(), d_bitmaps.data(), d_meta.data() + 2 * NUM_CARDS, d_meta.data() + 3 * NUM_CARDS,
    d_cmds.data(), impl_->d_ipc, impl_->d_outputs, impl_->d_summary);
  check_cuda(cudaGetLastError(), "ki3_pipelined_scan_kernel single-file launch");
  check_cuda(cudaEventRecord(impl_->exec_done, stream.get()), "record single-file scan");
  if (!event_finished_within(impl_->exec_done, KERNEL_WATCHDOG_S)) { fail("single-file GPU scan timed out"); }
  if (impl_->h_summary->status != PIPE_OK) {
    fail("single-file GPU scan failed with status " + std::to_string(impl_->h_summary->status));
  }

  GpuBatchOutputRecord rec{};
  check_cuda(cudaMemcpy(&rec, impl_->d_outputs + card * MAX_BATCHES_PER_CARD, sizeof(rec), cudaMemcpyDeviceToHost),
             "copy batch output record");
  GpuScanOutput out;
  out.stats = parse_scan_summary(rec.main_summary, rec.chars_summary, "for " + request.path);
  out.main  = rmm::device_buffer(rec.main_data_bytes, stream, mr);
  out.chars = rmm::device_buffer(rec.chars_bytes, stream, mr);
  auto const* staging = impl_->cards[card]->staging->data;
  if (rec.main_data_bytes != 0) {
    check_cuda(cudaMemcpyAsync(out.main.data(), staging + rec.main_arena_offset, rec.main_data_bytes,
                               cudaMemcpyDeviceToDevice, stream.get()),
               "copy main");
  }
  if (rec.chars_bytes != 0) {
    check_cuda(cudaMemcpyAsync(out.chars.data(), staging + rec.chars_arena_offset, rec.chars_bytes,
                               cudaMemcpyDeviceToDevice, stream.get()),
               "copy chars");
  }
  std::vector<std::uint32_t> idx_words(out.stats.index_records * 16);
  if (!idx_words.empty()) {
    check_cuda(cudaMemcpyAsync(idx_words.data(), staging + rec.main_arena_offset + rec.main_data_bytes,
                               idx_words.size() * 4, cudaMemcpyDeviceToHost, stream.get()),
               "copy index");
  }
  stream.sync();
  for (std::uint32_t i = 0; i < out.stats.index_records; ++i) {
    out.index.push_back(parse_index_record(idx_words.data() + i * 16));
  }
  return out;
}

}  // namespace sirius::flowcsd::csd
