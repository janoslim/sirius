/*
 * Host runtime of the eight mango SmartSSD FPGAs running the five-stage page core scan engine (Key Idea 1; with
 * `Options::compact_tiles` Key Idea 2). Interface and contracts: csd_fpga_runtime.hpp.
 *
 * One file scan:
 *   1. build the job words (64 B headers + interval beats; layout in fsc_engine_kernel.sv) and the 4 KiB-aligned
 *      file extents holding the chunks; each chunk's byte address in the input buffer goes in header bits [255:192].
 *      Key Idea 2: the static FSST symbol table goes first, one symbol-table beat per symbol
 *   2. take a free buffer set (slot) of the file's card
 *   3. "flowcsd::csd_ssd_to_fpga": O_DIRECT pread of every extent from the card's SSD into the slot's p2p buffer
 *      (NVMe -> card DRAM peer-to-peer), and copy the job words into card DRAM
 *   4. "flowcsd::csd_fpga_kernel": run both drains, then the feeder, and wait (one run per card at a time)
 *   5. "flowcsd::csd_fpga_to_host": copy the two summary pairs, check them, then copy the main stream (data beats and
 *      index records) and the chars data beats into the slot's pinned host memory and parse the index
 */
#include "flowcsd/csd_fpga_runtime.hpp"

#include "flowcsd/csd_fsst_static_table.hpp"
#include "flowcsd/flowcsd_stats.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <nvtx3/nvToolsExt.h>
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_kernel.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <stdexcept>

#include <utility>

namespace sirius::flowcsd::csd {
namespace {

constexpr std::uint64_t SUMMARY_MAGIC   = 0xC0DEC0DE57E900ULL;
constexpr std::uint32_t INDEX_MAGIC     = 0x1DE7;
constexpr std::uint64_t BEAT_BYTES      = 64;
constexpr std::uint64_t FILE_ALIGNMENT  = 4096;
constexpr std::uint64_t MAX_PREAD_BYTES = 8ULL << 20;  // one O_DIRECT read request at most
constexpr std::size_t JOB_SLOT_BYTES    = 1ULL << 20;  // 16,384 job beats per file
constexpr std::size_t SUMMARY_BYTES     = 2 * BEAT_BYTES;
constexpr unsigned KERNEL_TIMEOUT_MS    = 60000;
constexpr std::size_t MAX_INTERVALS     = 32;
constexpr std::uint32_t COMPACT_TILES_STATIC_TABLE = 2;  // job header bits [145:144]: tiles with the static table
constexpr std::uint32_t COMPACT_TILES_LEN_BP_RAW   = 3;  // job header bits [145:144]: loop-free Len-BP + raw tiles
constexpr std::uint32_t COMPACT_TILES_V5_DELTA_FOR = 4;  // v5 `0xC7` tiles: Delta-FOR (job [145:144]=2) + ROM-FSST
constexpr std::uint32_t COMPACT_TILES_V5_VALUE_FOR = 5;  // v5 `0xC7` tiles: Value-FOR (job [145:144]=1) + ROM-FSST
constexpr std::size_t NUM_CARDS         = kSmartSsdFpgaBdfs.size();
constexpr auto const& kCardBdfs         = kSmartSsdFpgaBdfs;
constexpr char const* kLakePrefix = "/mnt/dpu-olap/lake8/d";

// Job kinds and argument positions of the engine bitstream.
constexpr std::uint32_t JOB_ROW_GROUP_START = 0, JOB_CHUNK = 1, JOB_ROW_GROUP_END = 2, JOB_SCAN_END = 3;
constexpr int FEEDER_JOBS = 0, FEEDER_CHUNKS = 1, FEEDER_JOB_COUNT = 2;
constexpr int DRAIN_OUTPUT = 1, DRAIN_SUMMARY = 2, DRAIN_MASK = 3;

using Beat = std::array<std::uint32_t, 16>;

[[noreturn]] void fail(std::string const& message) { throw std::runtime_error("[csd_fpga] " + message); }

std::uint64_t now_ns()
{
  timespec ts{};
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return std::uint64_t(ts.tv_sec) * 1000000000ULL + std::uint64_t(ts.tv_nsec);
}

/// @p request in the verification plan format (gpu-smartssd-olap `fpga-offloading/five-stage-page-core/rtl/sim`
/// harness `--plan`), so a failed board run can be replayed in Verilator. Columns are named by chunk id.
std::string request_as_plan(FileScanRequest const& request)
{
  std::string text = "# failed board run\nfile " + request.path + "\n";
  for (auto const& rg : request.row_groups) {
    text += "rowgroup_start " + std::to_string(rg.row_group) + " " + std::to_string(rg.rows) + "\n";
    for (auto const& c : rg.chunks) {
      char const* type = c.type == PhysicalType::INT32 ? "INT32" : (c.type == PhysicalType::INT64 ? "INT64" : "BYTE_ARRAY");
      char const* role = c.bitmap_mode == 1 ? " bitmap_load "
                       : c.bitmap_mode == 2 ? " bitmap_and "
                                            : (c.predicate ? " predicate " : " project ");
      std::uint64_t const bytes_out = c.bitmap_mode != 0 ? (((c.rows + 7) / 8 + 63) / 64 * 64) : c.bytes;
      text += "chunk " + std::to_string(c.chunk_id) + " " + std::to_string(c.row_group) + " " + std::to_string(c.rows) +
              " chunk" + std::to_string(c.chunk_id) + " " + type + (c.snappy ? " SNAPPY " : " UNCOMPRESSED ") +
              std::to_string(c.max_definition_level) + " " + std::to_string(c.file_offset) + " " +
              std::to_string(bytes_out) + role + std::to_string(c.intervals.size());
      for (auto const& iv : c.intervals) { text += " " + std::to_string(iv.low) + " " + std::to_string(iv.high); }
      text += "\n";
    }
    text += "rowgroup_end " + std::to_string(rg.row_group) + " " + std::to_string(rg.rows) + "\n";
  }
  return text;
}

/// NVTX push/pop on the calling thread (global domain, the names the time attribution matches).
struct NvtxRange {
  explicit NvtxRange(char const* name) { nvtxRangePushA(name); }
  ~NvtxRange() { nvtxRangePop(); }
  NvtxRange(NvtxRange const&)            = delete;
  NvtxRange& operator=(NvtxRange const&) = delete;
};

void set_bits(Beat& beat, int lsb, int width, std::uint64_t value)
{
  for (int done = 0; done < width;) {
    int const position = lsb + done;
    int const shift    = position % 32;
    int const take     = std::min(32 - shift, width - done);
    auto const mask    = std::uint32_t(((std::uint64_t(1) << take) - 1) << shift);
    auto const part    = std::uint32_t((value >> done) << shift) & mask;
    beat[position / 32] = (beat[position / 32] & ~mask) | part;
    done += take;
  }
}

std::uint64_t get_u64(std::uint32_t const* words, int word)
{
  return std::uint64_t(words[word]) | (std::uint64_t(words[word + 1]) << 32);
}

std::uint64_t round_down(std::uint64_t v, std::uint64_t a) { return v / a * a; }
std::uint64_t round_up(std::uint64_t v, std::uint64_t a) { return (v + a - 1) / a * a; }

using Extent = PreparedScanJobs::Extent;

/// Merge the 4 KiB-aligned file ranges of all column chunks (host-staged external bitmaps live after the extents).
std::vector<Extent> plan_extents(FileScanRequest const& request)
{
  std::vector<Extent> ranges;
  for (auto const& rg : request.row_groups) {
    for (auto const& chunk : rg.chunks) {
      if (chunk.bitmap_mode != 0 && !chunk.external_bitmap.empty()) { continue; }
      std::uint64_t const span = chunk.bitmap_mode != 0 ? round_up((chunk.rows + 7) / 8, BEAT_BYTES) : chunk.bytes;
      if (span == 0) { continue; }
      ranges.push_back({round_down(chunk.file_offset, FILE_ALIGNMENT),
                        round_up(chunk.file_offset + span, FILE_ALIGNMENT), 0});
    }
  }
  std::sort(ranges.begin(), ranges.end(),
            [](Extent const& a, Extent const& b) { return a.file_start < b.file_start; });
  std::vector<Extent> merged;
  for (auto const& range : ranges) {
    if (!merged.empty() && range.file_start <= merged.back().file_end) {
      merged.back().file_end = std::max(merged.back().file_end, range.file_end);
    } else {
      merged.push_back(range);
    }
  }
  std::uint64_t offset = 0;
  for (auto& extent : merged) {
    extent.buffer_offset = offset;
    offset += extent.file_end - extent.file_start;
  }
  return merged;
}

std::uint64_t buffer_address(std::vector<Extent> const& extents, std::uint64_t file_offset)
{
  for (auto const& extent : extents) {
    if (file_offset >= extent.file_start && file_offset < extent.file_end) {
      return extent.buffer_offset + (file_offset - extent.file_start);
    }
  }
  fail("chunk offset outside every extent");
}

/// Symbol-table beats (bit 191 set; layout in fsc_engine_kernel.sv) that clear the transcoder's FSST table and write
/// the static table into it.
void append_fsst_table_beats(std::vector<Beat>& words)
{
  Beat clear{};
  set_bits(clear, 38, 1, 1);
  set_bits(clear, 191, 1, 1);
  words.push_back(clear);
  for (std::size_t code = 0; code < kFsstStaticSymbols.size(); ++code) {
    auto const& symbol = kFsstStaticSymbols[code];
    Beat beat{};
    set_bits(beat, 39, 1, symbol.length == 1 ? 1 : 0);
    set_bits(beat, 40, 9, symbol.bucket);
    set_bits(beat, 49, 1, symbol.way);
    set_bits(beat, 50, 8, code);
    set_bits(beat, 58, 4, symbol.length);
    set_bits(beat, 62, 64, symbol.bytes);
    set_bits(beat, 126, 64, symbol.length == 8 ? ~std::uint64_t(0) : (std::uint64_t(1) << (8 * symbol.length)) - 1);
    set_bits(beat, 191, 1, 1);
    words.push_back(beat);
  }
}

/// Page-aligned host memory that is freed with `free`; move-only so a vector of slots never frees it twice.
struct HostBuffer {
  std::uint8_t* data = nullptr;
  HostBuffer() = default;
  HostBuffer(HostBuffer&& other) noexcept : data(std::exchange(other.data, nullptr)) {}
  HostBuffer& operator=(HostBuffer&&) = delete;
  HostBuffer(HostBuffer const&)       = delete;
  ~HostBuffer() { std::free(data); }
};

}  // namespace

IndexRecord parse_index_record(std::uint32_t const* w)
{
  IndexRecord r;
  if ((w[0] & 0xFFFF) != INDEX_MAGIC) { fail("index record without magic"); }
  r.kind         = (w[0] >> 16) & 0xFF;
  r.width        = w[0] >> 24;
  r.chunk_id     = w[1];
  r.row_group    = w[2];
  r.elements     = w[3];
  r.dict_entries = w[4];
  r.selected     = w[5];
  r.main_offset  = get_u64(w, 6);
  r.main_bytes   = get_u64(w, 8);
  r.chars_offset = get_u64(w, 10);
  r.chars_bytes  = get_u64(w, 12);
  r.flags        = w[14];
  return r;
}

ScanStats parse_scan_summary(std::uint32_t const* main_summary, std::uint32_t const* chars_summary,
                             std::string const& what)
{
  // The statistics beat is the second summary beat of the main drain; the chars drain's second beat only carries
  // the magic, and its first word repeats the chars data beat count.
  std::uint32_t const* stats_beat = main_summary + 16;
  std::uint32_t const* chars_end  = chars_summary + 16;
  ScanStats s;
  s.engine_cycles     = get_u64(stats_beat, 0);
  s.selected_rows     = get_u64(stats_beat, 2);
  s.data_output_bytes = get_u64(stats_beat, 4);
  s.dram_output_bytes = get_u64(stats_beat, 6);
  std::uint64_t const records_word = get_u64(stats_beat, 8);
  s.records           = records_word & 0xFFFFFFFFFFFFULL;
  s.index_records     = std::uint32_t((records_word >> 48) & 0x1FF);
  s.string_beats      = get_u64(stats_beat, 10);
  s.main_data_beats   = stats_beat[12];
  s.chars_data_beats  = stats_beat[13];
  std::uint64_t const top = get_u64(stats_beat, 14);
  s.error_code        = std::uint32_t(top & 0xFF);
  if ((top >> 8) != SUMMARY_MAGIC || (get_u64(chars_end, 14) >> 8) != SUMMARY_MAGIC) {
    fail("missing summary magic " + what);
  }
  if (s.error_code != 0) { fail("engine error code " + std::to_string(s.error_code) + " " + what); }
  if (chars_summary[0] != s.chars_data_beats) { fail("chars stream beat count mismatch " + what); }
  return s;
}

PreparedScanJobs prepare_scan_jobs(FileScanRequest const& request, std::uint32_t compact_tiles_mode)
{
  PreparedScanJobs plan;
  plan.extents       = plan_extents(request);
  plan.extents_bytes = plan.extents.empty()
                         ? 0
                         : plan.extents.back().buffer_offset + (plan.extents.back().file_end - plan.extents.back().file_start);
  std::uint64_t bm_cursor = round_up(plan.extents_bytes, BEAT_BYTES);

  if (compact_tiles_mode == COMPACT_TILES_STATIC_TABLE) { append_fsst_table_beats(plan.job_words); }
  // v5 modes 4/5 use fixed ROM-FSST tables in hardware and map to job header bits [145:144] = 2 (Delta) or 1 (Value).
  std::uint32_t const header_compact_mode =
    compact_tiles_mode == COMPACT_TILES_V5_DELTA_FOR
      ? 2u
      : (compact_tiles_mode == COMPACT_TILES_V5_VALUE_FOR ? 1u : compact_tiles_mode);
  plan.job_count = unsigned(plan.job_words.size());
  bool first     = true;
  auto header    = [&](std::uint32_t kind, std::uint32_t row_group, std::uint64_t rows) {
    Beat beat{};
    set_bits(beat, 0, 2, kind);
    set_bits(beat, 2, 32, row_group);
    set_bits(beat, 34, 32, rows);
    set_bits(beat, 142, 1, 1);              // emit output beats (Mode 1)
    set_bits(beat, 143, 1, first ? 1 : 0);  // reset the statistics at the first job
    set_bits(beat, 144, 2, header_compact_mode);
    first = false;
    ++plan.job_count;
    return beat;
  };

  for (auto const& rg : request.row_groups) {
    plan.job_words.push_back(header(JOB_ROW_GROUP_START, rg.row_group, rg.rows));
    for (auto const& chunk : rg.chunks) {
      if (chunk.bitmap_mode > 2) { fail("invalid bitmap_mode in " + request.path); }
      if (chunk.intervals.size() > MAX_INTERVALS) { fail("more than 32 intervals in " + request.path); }

      Beat beat = header(JOB_CHUNK, rg.row_group, chunk.rows);
      set_bits(beat, 66, 32, chunk.chunk_id);

      if (chunk.bitmap_mode != 0) {
        if (!chunk.intervals.empty()) { fail("external bitmap chunk cannot carry intervals: " + request.path); }
        std::uint64_t const needed_bytes  = (chunk.rows + 7) / 8;
        std::uint64_t const aligned_bytes = round_up(needed_bytes, BEAT_BYTES);
        std::uint64_t chunk_addr          = 0;
        if (!chunk.external_bitmap.empty()) {
          if (chunk.external_bitmap.size() < needed_bytes) {
            fail("external_bitmap shorter than ceil(rows / 8) in " + request.path);
          }
          chunk_addr = bm_cursor;
          bm_cursor += aligned_bytes;
          plan.bitmaps.push_back({chunk_addr, aligned_bytes,
                                  std::vector<std::uint8_t>(chunk.external_bitmap.begin(),
                                                            chunk.external_bitmap.begin() + needed_bytes)});
        } else if (aligned_bytes != 0) {
          if (chunk.file_offset % BEAT_BYTES != 0) {
            fail("file-backed external bitmap offset must be 64 B-aligned: " + request.path);
          }
          chunk_addr = buffer_address(plan.extents, chunk.file_offset);
        }
        set_bits(beat, 98, 32, aligned_bytes);
        set_bits(beat, 130, 2, std::uint32_t(PhysicalType::BYTE_ARRAY));
        set_bits(beat, 132, 1, 0);
        set_bits(beat, 133, 2, 0);
        set_bits(beat, 135, 1, 1);
        set_bits(beat, 136, 6, 0);
        set_bits(beat, 146, 2, chunk.bitmap_mode);
        set_bits(beat, 192, 64, chunk_addr);
        plan.job_words.push_back(beat);
      } else {
        if (chunk.predicate == chunk.intervals.empty()) {
          fail("predicate chunks need intervals, projected chunks none: " + request.path);
        }
        if (chunk.force_raw_chunk && !chunk.predicate) {
          set_bits(beat, 144, 2, 0u);  // per-chunk Raw Mode override for > 128 B string columns
        }
        set_bits(beat, 98, 32, chunk.bytes);
        set_bits(beat, 130, 2, std::uint32_t(chunk.type));
        set_bits(beat, 132, 1, chunk.snappy ? 1 : 0);
        set_bits(beat, 133, 2, chunk.max_definition_level);
        set_bits(beat, 135, 1, chunk.predicate ? 1 : 0);
        set_bits(beat, 136, 6, chunk.intervals.size());
        set_bits(beat, 146, 2, 0);
        set_bits(beat, 192, 64, chunk.bytes ? buffer_address(plan.extents, chunk.file_offset) : 0);
        plan.job_words.push_back(beat);
        for (std::size_t first_iv = 0; first_iv < chunk.intervals.size(); first_iv += 4) {
          Beat iv{};
          for (std::size_t k = 0; k < 4 && first_iv + k < chunk.intervals.size(); ++k) {
            set_bits(iv, int(128 * k), 64, std::uint64_t(chunk.intervals[first_iv + k].low));
            set_bits(iv, int(128 * k + 64), 64, std::uint64_t(chunk.intervals[first_iv + k].high));
          }
          plan.job_words.push_back(iv);
        }
      }
    }
    plan.job_words.push_back(header(JOB_ROW_GROUP_END, rg.row_group, rg.rows));
  }
  plan.job_words.push_back(header(JOB_SCAN_END, 0, 0));
  plan.total_input_bytes = bm_cursor;
  return plan;
}

struct Runtime::Impl {
  struct Slot {
    xrt::bo jobs, input, main_out, chars_out, main_summary, chars_summary;
    Beat* jobs_map              = nullptr;
    char* input_map             = nullptr;
    std::uint32_t* main_summary_map  = nullptr;
    std::uint32_t* chars_summary_map = nullptr;
    HostBuffer main_host, chars_host;
    xrt::run feeder_run, main_drain_run, chars_drain_run;
  };
  struct Card {
    xrt::device device;
    xrt::kernel feeder, main_drain, chars_drain;
    std::vector<Slot> slots;
    std::vector<bool> slot_busy;
    std::mutex slot_mutex;
    std::condition_variable slot_free;
    std::mutex kernel_mutex;  // one engine run at a time per card
  };
  Options options;
  std::array<Card, NUM_CARDS> cards;
};

namespace {
std::mutex g_open_mutex;
std::unique_ptr<Runtime> g_runtime;
}  // namespace

Runtime& Runtime::open(Options const& options)
{
  std::lock_guard const lock(g_open_mutex);
  if (g_runtime) { fail("runtime already open"); }
  g_runtime.reset(new Runtime(options));
  return *g_runtime;
}

Runtime& Runtime::get()
{
  std::lock_guard const lock(g_open_mutex);
  if (!g_runtime) { fail("runtime not open"); }
  return *g_runtime;
}

int Runtime::card_of(std::string const& path)
{
  auto const real = std::filesystem::canonical(path).string();
  std::string const prefix(kLakePrefix);
  if (real.compare(0, prefix.size(), prefix) != 0 || real.size() < prefix.size() + 2 ||
      real[prefix.size() + 1] != '/') {
    fail(real + " is not on a SmartSSD drive " + prefix + "<0..7>/");
  }
  int const card = real[prefix.size()] - '0';
  if (card < 0 || card >= int(NUM_CARDS)) { fail(real + " names no SmartSSD drive"); }
  return card;
}

// XRT 2.23 marks device.load_xclbin and kernel(device, uuid, name) deprecated in favour of hw_context; the SmartSSD
// runs in this project use this path.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
Runtime::Runtime(Options const& options) : impl_(std::make_unique<Impl>())
{
  impl_->options = options;
  auto const is_power_of_two = [](std::uint64_t v) { return v != 0 && (v & (v - 1)) == 0; };
  if (!is_power_of_two(options.main_slot_bytes) || !is_power_of_two(options.chars_slot_bytes)) {
    fail("output buffer sizes must be powers of two (the drain wraps word indices with a mask)");
  }
  if (options.slots_per_card == 0) { fail("slots_per_card must be positive"); }
  xrt::xclbin const image(options.xclbin_path);
  for (std::size_t c = 0; c < NUM_CARDS; ++c) {
    auto& card  = impl_->cards[c];
    card.device = xrt::device(std::string(kCardBdfs[c]));
    auto const uuid = card.device.load_xclbin(image);
    if (card.device.get_xclbin_uuid() != image.get_uuid()) {
      fail(std::string(kCardBdfs[c]) + " does not report the engine bitstream after loading it");
    }
    card.feeder      = xrt::kernel(card.device, uuid, "engine_feeder:{engine_feeder_1}");
    card.main_drain  = xrt::kernel(card.device, uuid, "engine_drain:{engine_drain_1}");
    card.chars_drain = xrt::kernel(card.device, uuid, "engine_drain:{engine_drain_2}");
    card.slots.resize(options.slots_per_card);
    card.slot_busy.assign(options.slots_per_card, false);
    for (auto& slot : card.slots) {
      slot.jobs  = xrt::bo(card.device, JOB_SLOT_BYTES, xrt::bo::flags::normal, card.feeder.group_id(FEEDER_JOBS));
      slot.input = xrt::bo(card.device, options.input_slot_bytes, xrt::bo::flags::p2p,
                           card.feeder.group_id(FEEDER_CHUNKS));
      slot.jobs_map  = slot.jobs.map<Beat*>();
      slot.input_map = slot.input.map<char*>();
      // Output memory: page-aligned host buffers, registered by the caller (pinned), wrapped as userptr BOs so the
      // card-to-host copy writes straight into them.
      auto make_output = [&](HostBuffer& host, std::uint64_t bytes, xrt::kernel const& drain) {
        host.data = static_cast<std::uint8_t*>(std::aligned_alloc(FILE_ALIGNMENT, bytes));
        if (host.data == nullptr) { fail("aligned_alloc of output memory"); }
        if (options.register_host_memory) { options.register_host_memory(host.data, bytes); }
        return xrt::bo(card.device, host.data, bytes, xrt::bo::flags::normal, drain.group_id(DRAIN_OUTPUT));
      };
      slot.main_out  = make_output(slot.main_host, options.main_slot_bytes, card.main_drain);
      slot.chars_out = make_output(slot.chars_host, options.chars_slot_bytes, card.chars_drain);
      slot.main_summary  = xrt::bo(card.device, SUMMARY_BYTES, xrt::bo::flags::normal,
                                   card.main_drain.group_id(DRAIN_SUMMARY));
      slot.chars_summary = xrt::bo(card.device, SUMMARY_BYTES, xrt::bo::flags::normal,
                                   card.chars_drain.group_id(DRAIN_SUMMARY));
      slot.main_summary_map  = slot.main_summary.map<std::uint32_t*>();
      slot.chars_summary_map = slot.chars_summary.map<std::uint32_t*>();
      slot.feeder_run      = xrt::run(card.feeder);
      slot.main_drain_run  = xrt::run(card.main_drain);
      slot.chars_drain_run = xrt::run(card.chars_drain);
      slot.feeder_run.set_arg(FEEDER_JOBS, slot.jobs);
      slot.feeder_run.set_arg(FEEDER_CHUNKS, slot.input);
      slot.main_drain_run.set_arg(DRAIN_OUTPUT, slot.main_out);
      slot.main_drain_run.set_arg(DRAIN_SUMMARY, slot.main_summary);
      slot.main_drain_run.set_arg(DRAIN_MASK, unsigned(options.main_slot_bytes / BEAT_BYTES - 1));
      slot.chars_drain_run.set_arg(DRAIN_OUTPUT, slot.chars_out);
      slot.chars_drain_run.set_arg(DRAIN_SUMMARY, slot.chars_summary);
      slot.chars_drain_run.set_arg(DRAIN_MASK, unsigned(options.chars_slot_bytes / BEAT_BYTES - 1));
    }
  }
}
#pragma GCC diagnostic pop

Runtime::~Runtime() = default;

void Runtime::release(int card, int slot)
{
  auto& c = impl_->cards[std::size_t(card)];
  {
    std::lock_guard const lock(c.slot_mutex);
    c.slot_busy[std::size_t(slot)] = false;
  }
  c.slot_free.notify_one();
}

FileScanResult::~FileScanResult()
{
  if (runtime_ != nullptr) { runtime_->release(card_, slot_); }
}

std::unique_ptr<FileScanResult> Runtime::scan(FileScanRequest const& request)
{
  auto const& options = impl_->options;
  int const card_index = card_of(request.path);
  auto& card           = impl_->cards[std::size_t(card_index)];

  // 1. Job words, file extents, and 64 B-aligned staged external bitmaps.
  std::uint32_t const mode = options.compact_tiles_mode != 0
                               ? options.compact_tiles_mode
                               : (options.compact_tiles ? COMPACT_TILES_STATIC_TABLE : 0);
  auto const prepared      = prepare_scan_jobs(request, mode);
  auto const& extents      = prepared.extents;
  auto const input_bytes   = prepared.total_input_bytes;
  auto const job_count     = prepared.job_count;
  auto const& job_words    = prepared.job_words;
  if (input_bytes > options.input_slot_bytes) {
    fail(request.path + " needs " + std::to_string(input_bytes) + " input bytes, the slot holds " +
         std::to_string(options.input_slot_bytes));
  }
  if (job_words.size() * sizeof(Beat) > JOB_SLOT_BYTES) { fail("job words exceed the job buffer: " + request.path); }

  // 2. A free buffer set of the card.
  int slot_index = -1;
  {
    std::unique_lock lock(card.slot_mutex);
    card.slot_free.wait(lock, [&] {
      return std::find(card.slot_busy.begin(), card.slot_busy.end(), false) != card.slot_busy.end();
    });
    auto const it = std::find(card.slot_busy.begin(), card.slot_busy.end(), false);
    *it           = true;
    slot_index    = int(it - card.slot_busy.begin());
  }
  std::unique_ptr<FileScanResult> result(new FileScanResult());
  result->runtime_ = this;
  result->card_    = card_index;
  result->slot_    = slot_index;
  auto& slot       = card.slots[std::size_t(slot_index)];
  result->timing_.input_bytes = input_bytes;

  // 3. SSD -> card DRAM (peer-to-peer O_DIRECT reads), job words -> card DRAM.
  std::uint64_t const t0 = now_ns();
  {
    NvtxRange const range("flowcsd::csd_ssd_to_fpga");
    int const fd = ::open(request.path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
    if (fd < 0) { fail("open O_DIRECT " + request.path + ": " + std::strerror(errno)); }
    struct stat info {};
    if (fstat(fd, &info) != 0) {
      ::close(fd);
      fail("fstat " + request.path);
    }
    auto const file_bytes = std::uint64_t(info.st_size);
    for (auto const& extent : extents) {
      // The last extent may run past the end of the file; only the bytes up to the end must arrive.
      std::uint64_t const needed = std::min(extent.file_end, file_bytes) - extent.file_start;
      std::uint64_t done         = 0;
      while (done < needed) {
        std::uint64_t const ask = std::min(extent.file_end - extent.file_start - done, MAX_PREAD_BYTES);
        ssize_t const got = ::pread(fd, slot.input_map + extent.buffer_offset + done, ask,
                                    off_t(extent.file_start + done));
        if (got <= 0) {
          ::close(fd);
          fail("O_DIRECT pread of " + request.path + " into card " + std::to_string(card_index) +
               " returned " + std::to_string(got) + ": " + std::strerror(errno));
        }
        done += std::uint64_t(got);
      }
    }
    ::close(fd);
    if (!prepared.bitmaps.empty()) {
      for (auto const& bm : prepared.bitmaps) {
        std::memset(slot.input_map + bm.buffer_offset, 0, bm.aligned_bytes);
        std::memcpy(slot.input_map + bm.buffer_offset, bm.raw_bytes.data(), bm.raw_bytes.size());
      }
      std::uint64_t const bm_region = prepared.total_input_bytes - prepared.extents_bytes;
      slot.input.sync(XCL_BO_SYNC_BO_TO_DEVICE, bm_region, prepared.extents_bytes);
    }
    std::memcpy(slot.jobs_map, job_words.data(), job_words.size() * sizeof(Beat));
    slot.jobs.sync(XCL_BO_SYNC_BO_TO_DEVICE, job_words.size() * sizeof(Beat), 0);
    // Arm the summaries so a kernel that never finishes cannot pass for one that did.
    std::memset(slot.main_summary_map, 0xFF, SUMMARY_BYTES);
    std::memset(slot.chars_summary_map, 0xFF, SUMMARY_BYTES);
    slot.main_summary.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    slot.chars_summary.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  }
  std::uint64_t const t1 = now_ns();

  // 4. Engine run.
  {
    std::lock_guard const kernel_lock(card.kernel_mutex);
    NvtxRange const range("flowcsd::csd_fpga_kernel");
    slot.feeder_run.set_arg(FEEDER_JOB_COUNT, job_count);
    slot.main_drain_run.start();
    slot.chars_drain_run.start();
    slot.feeder_run.start();
    auto const timeout = std::chrono::milliseconds(KERNEL_TIMEOUT_MS);
    bool const feeder_done = slot.feeder_run.wait(timeout) == ERT_CMD_STATE_COMPLETED;
    bool const main_done   = feeder_done && slot.main_drain_run.wait(timeout) == ERT_CMD_STATE_COMPLETED;
    bool const chars_done  = main_done && slot.chars_drain_run.wait(timeout) == ERT_CMD_STATE_COMPLETED;
    if (!chars_done) {
      // Which side stalled tells input backpressure (feeder) from a missing end of output (drains).
      std::string const stalled = !feeder_done ? "feeder" : (!main_done ? "main drain" : "chars drain");
      std::fprintf(stderr, "[csd_fpga] %s did not complete on card %d (%u jobs, %llu input bytes); request:\n%s",
                   stalled.c_str(), card_index, job_count, static_cast<unsigned long long>(input_bytes),
                   request_as_plan(request).c_str());
      fail("engine run did not complete on card " + std::to_string(card_index) + " (" + stalled + ") for " +
           request.path);
    }
  }
  std::uint64_t const t2 = now_ns();

  // 5. Card DRAM -> pinned host memory, statistics and index.
  {
    NvtxRange const range("flowcsd::csd_fpga_to_host");
    slot.main_summary.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    slot.chars_summary.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    result->stats_ = parse_scan_summary(slot.main_summary_map, slot.chars_summary_map,
                                        "on card " + std::to_string(card_index) + " for " + request.path);
    auto const& s  = result->stats_;
    std::uint64_t const main_bytes  = (s.main_data_beats + s.index_records) * BEAT_BYTES;
    std::uint64_t const chars_bytes = s.chars_data_beats * BEAT_BYTES;
    // `>=`, not `>`: the burst drain (engine_io_kernels.cpp, 2026-11-12) writes whole 4 KiB bursts and pads the last
    // one with zeros, so the padding must not reach past the buffer and wrap onto the first words. Buffer sizes
    // are multiples of 4 KiB, so one free word after the data is enough.
    if (main_bytes >= options.main_slot_bytes || chars_bytes >= options.chars_slot_bytes) {
      fail("engine output of " + request.path + " does not fit the output buffers (main " + std::to_string(main_bytes) +
           " B, chars " + std::to_string(chars_bytes) + " B); the drain wrapped and overwrote it");
    }
    if (main_bytes) { slot.main_out.sync(XCL_BO_SYNC_BO_FROM_DEVICE, main_bytes, 0); }
    if (chars_bytes) { slot.chars_out.sync(XCL_BO_SYNC_BO_FROM_DEVICE, chars_bytes, 0); }
    result->timing_.output_bytes = main_bytes + chars_bytes;
    result->main_  = slot.main_host.data;
    result->chars_ = slot.chars_host.data;
    result->index_.reserve(s.index_records);
    for (std::uint32_t i = 0; i < s.index_records; ++i) {
      auto const* words = reinterpret_cast<std::uint32_t const*>(slot.main_host.data +
                                                                  (s.main_data_beats + i) * BEAT_BYTES);
      result->index_.push_back(parse_index_record(words));
    }
  }
  std::uint64_t const t3 = now_ns();
  result->timing_.ssd_to_fpga_ns  = t1 - t0;
  result->timing_.fpga_kernel_ns  = t2 - t1;
  result->timing_.fpga_to_host_ns = t3 - t2;

  // Record 6-stage durations and exact 4-flow CSD DRAM & PCIe bytes for host XRT modes (`ki1` / `ki2`).
  std::uint64_t chunk_read_bytes = 0;
  for (auto const& rg : request.row_groups) {
    for (auto const& ch : rg.chunks) {
      chunk_read_bytes += ch.bitmap_mode != 0 ? round_up((ch.rows + 7) / 8, BEAT_BYTES) : ch.bytes;
    }
  }
  std::uint64_t const job_bytes = job_words.size() * sizeof(Beat);
  std::uint64_t const bm_bytes  = prepared.total_input_bytes - prepared.extents_bytes;
  auto const& st                = result->stats_;
  std::uint64_t const drain_dram_bytes =
    (st.main_data_beats + st.index_records + 2ULL + st.chars_data_beats + 2ULL) * BEAT_BYTES;

  add_espresso_stage_ns(espresso_stage::nvme_read, result->timing_.ssd_to_fpga_ns);
  add_espresso_stage_ns(espresso_stage::csd_decode_filter, result->timing_.fpga_kernel_ns);
  add_espresso_stage_ns(espresso_stage::pcie_transfer, result->timing_.fpga_to_host_ns);
  add_espresso_flow_bytes(espresso_flow::nvme_to_csd_dram, prepared.extents_bytes);
  add_espresso_flow_bytes(espresso_flow::host_or_gpu_to_csd_dram, job_bytes + bm_bytes);
  add_espresso_flow_bytes(espresso_flow::csd_dram_read_by_fpga, chunk_read_bytes + job_bytes);
  add_espresso_flow_bytes(espresso_flow::fpga_to_csd_dram, drain_dram_bytes);
  add_espresso_flow_bytes(espresso_flow::pcie_to_gpu, result->timing_.output_bytes + 2ULL * SUMMARY_BYTES);
  add_espresso_count(espresso_count::fpga_engine_cycles, st.engine_cycles);
  add_espresso_count(espresso_count::fpga_batches, 1);
  return result;
}

}  // namespace sirius::flowcsd::csd
