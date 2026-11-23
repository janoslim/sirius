/*
 * Key Idea 3 GPU-initiated NVMe subsystem for the eight mango SmartSSDs ($FLOWCSD_CSD_KI3=1).
 *
 * Purpose:
 *   Prepare once at process start-up (`GpuNvmeSubsystem` constructor) everything the GPU needs to read Parquet file
 *   tails and column chunks straight from the eight SmartSSD NVMe namespaces with zero host I/O calls per query:
 *     1. Attach to the eight `/dev/ssnvme*` controllers (`0000:0c/1b/20/10/17/6c/75/70:00.0`) after verifying that
 *        `/mnt/dpu-olap/lake8/d0..d7` are mounted on their namespaces.
 *     2. Allocate 16 user NVMe queue pairs in GPU memory on every controller (`NvmeQueueGroup`): queues `0..7` form
 *        `QP_0` (dedicated to `Slot 0` and file-tail reads) and queues `8..15` form `QP_1` (dedicated to `Slot 1`),
 *        matching `main.tex` §4.4.2 (`Slot s <-> QP_s`).
 *     3. Build DMA PRP-list tables on every controller for (a) that card's two `BAR4` input slots (`Slot 0`, `Slot 1`)
 *        so NVMe reads travel peer-to-peer over the card's internal PCIe switch into FPGA DRAM, and (b) a GPU memory
 *        tail arena (`64 KiB` per cached file) so GPU threads read and parse Parquet footers in parallel (`main.tex`
 *        §4.1 step 1).
 *     4. Pre-cache fail-closed `FIEMAP` block-extent maps (`LocalFileResolver` -> `DeviceTargetHandle`) for all
 *        dataset Parquet files at start-up so scan queries issue zero `open`/`fstat`/`FIEMAP`/`pread` syscalls.
 *
 * Inputs / Outputs:
 *   - Input: verified `BAR4` bus base addresses of `[card 0..7][slot 0..1]`, `slot_bytes` (multiple of `128 KiB`),
 *            and optional `$FLOWCSD_CSD_EXTENT_ROOT` colon-separated directory list.
 *   - Output: `GpuNvmeView` POD struct passed by value to CUDA kernels (`nvme_read_into_bar4_slot`,
 *             `nvme_read_file_tail`, `nvme_extent_end`) and `file_id_of(path)` `O(1)` start-up table lookup.
 *
 * Build / Run:
 *   Compiled into `libsirius.so` (`src/flowcsd/CMakeLists.txt`) against `libnvm.so` and Tutti's header-only
 *   `LocalFileResolver` / `nvme_submit_primitives.cuh`. Requires root inside `run_tutti_window.sh`.
 */
#pragma once

#include "csrc/data_paths/local_nvme/io/device_target.h"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

struct QueuePair;

namespace sirius::flowcsd::csd {

inline constexpr std::uint64_t NVME_PAGE_BYTES       = 4096;
inline constexpr std::uint64_t NVME_PRP_WINDOW_BYTES = 128 * 1024;  // 32 x 4 KiB pages per PRP-list window
inline constexpr std::uint32_t NVME_PAGES_PER_WINDOW = std::uint32_t(NVME_PRP_WINDOW_BYTES / NVME_PAGE_BYTES);
// Match the 128 KiB PRP-list window (32 x 4 KiB pages, verified against `fill_contiguous_bar4_prp_page`)
// to halve NVMe SQ/CQ submissions and double DMA burst size per command.
inline constexpr std::uint64_t NVME_CMD_MAX_BYTES    = 128 * 1024;  // <= 128 KiB NVMe read size (1 full PRP window)
// 32 KiB tail buffer per cached file (1 NVMe command; verified >2x ClickBench 15.3 KiB and >6x TPC-H 4.8 KiB footers).
inline constexpr std::uint64_t NVME_TAIL_SLOT_BYTES  = 32 * 1024;
inline constexpr std::uint32_t NVME_QUEUES_PER_SLOT  = 8;           // QP_0 = 0..7, QP_1 = 8..15 (16 queues/controller)
inline constexpr std::uint32_t NVME_TOTAL_QUEUES     = 2 * NVME_QUEUES_PER_SLOT;
inline constexpr std::uint32_t NVME_CQ_POLL_BUDGET   = 20'000'000;

enum NvmeReadStatus : std::int32_t {
  NVME_READ_OK               = 0,
  NVME_READ_LBA_NOT_RESOLVED = 1,
  NVME_READ_CQ_TIMEOUT       = 2,
  NVME_READ_CQ_ERROR         = 3,
  NVME_READ_OUT_OF_RANGE     = 4,
  NVME_READ_CARD_MISMATCH    = 5,
};

/// Device-side view of all 8 SmartSSD NVMe controllers, BAR4 slot PRPs, tail-buffer PRPs, and pre-cached file extents.
struct GpuNvmeView {
  tutti::data_paths::local_nvme::DeviceTargetHandle const* handles = nullptr;  ///< [num_files]
  std::uint32_t const* file_cards = nullptr;   ///< [num_files] -> card index 0..7
  std::uint64_t const* file_bytes = nullptr;   ///< [num_files] -> exact byte size (4 KiB-multiple on XFS)
  QueuePair* const* ctrl_qps      = nullptr;   ///< [8] -> device array of 16 QueuePairs (0..7 = QP_0, 8..15 = QP_1)

  // BAR4 double-buffered input slots: [card * 2 + slot].
  std::uint64_t const* slot_bar4_bus = nullptr;       ///< [16] PCI bus address of byte 0 of (card, slot)
  std::uint64_t const* bar4_prp_list_iovas = nullptr; ///< [(card * 2 + slot) * windows_per_slot + window]
  std::uint64_t slot_bytes = 0;
  std::uint32_t windows_per_slot = 0;

  // GPU-memory footer tail arena: [num_files * 64 KiB].
  std::uint8_t* tail_arena = nullptr;
  std::uint64_t const* tail_page_iovas = nullptr;     ///< [card * tail_area_pages + page]
  std::uint64_t const* tail_prp_list_iovas = nullptr; ///< [card * num_files + file_id] (one 64 KiB window per file)
  std::uint64_t tail_area_pages = 0;

  std::uint32_t num_files = 0;
  std::uint32_t cq_poll_budget = NVME_CQ_POLL_BUDGET;
};

/// Host owner of the 8 `snvme` controllers, `QP_0`/`QP_1` queue groups, DMA mappings, and start-up extent cache.
class GpuNvmeSubsystem {
 public:
  GpuNvmeSubsystem(std::array<std::array<std::uint64_t, 2>, 8> const& slot_bar4_bus_bases,
                   std::uint64_t slot_bytes);
  ~GpuNvmeSubsystem();
  GpuNvmeSubsystem(GpuNvmeSubsystem const&)            = delete;
  GpuNvmeSubsystem& operator=(GpuNvmeSubsystem const&) = delete;

  [[nodiscard]] GpuNvmeView view() const noexcept { return view_; }
  [[nodiscard]] std::uint32_t num_files() const noexcept { return view_.num_files; }

  /// O(1) lookup of a pre-cached dataset file (accepts both symlink view paths and `/mnt/dpu-olap/lake8/d*` paths).
  /// Throws immediately if @p path was not pre-cached at start-up (no silent host fallback).
  [[nodiscard]] std::uint32_t file_id_of(std::string const& path) const;
  [[nodiscard]] std::uint32_t card_of_file(std::uint32_t file_id) const { return host_file_cards_.at(file_id); }
  [[nodiscard]] std::uint64_t bytes_of_file(std::uint32_t file_id) const { return host_file_bytes_.at(file_id); }
  [[nodiscard]] std::string const& canonical_path_of_file(std::uint32_t file_id) const
  {
    return canonical_paths_.at(file_id);
  }

 private:
  struct ControllerState;
  void attach_all_controllers(std::array<std::array<std::uint64_t, 2>, 8> const& slot_bar4_bus_bases);
  void discover_and_resolve_files(std::array<std::array<std::uint64_t, 2>, 8> const& slot_bar4_bus_bases);
  void map_tail_arena();
  void upload_gpu_tables(std::array<std::array<std::uint64_t, 2>, 8> const& slot_bar4_bus_bases,
                         std::vector<tutti::data_paths::local_nvme::DeviceTargetHandle> const& handles);
  template <typename T>
  T* upload_vector(std::vector<T> const& values, char const* what);
  void release() noexcept;

  std::uint64_t slot_bytes_ = 0;
  std::array<std::unique_ptr<ControllerState>, 8> controllers_;
  std::vector<std::string> canonical_paths_;
  std::unordered_map<std::string, std::uint32_t> file_id_by_path_;
  std::vector<std::uint32_t> host_file_cards_;
  std::vector<std::uint64_t> host_file_bytes_;
  std::uint8_t* tail_arena_alloc_ = nullptr;
  std::uint8_t* tail_arena_       = nullptr;
  std::vector<void*> device_tables_;
  GpuNvmeView view_{};
};

}  // namespace sirius::flowcsd::csd

#ifdef __CUDACC__

#include "csrc/data_paths/local_nvme/io/nvme_submit_primitives.cuh"

namespace sirius::flowcsd::csd {

/// File byte offset where the contiguous FIEMAP extent containing `offset` ends (`0` when outside all extents).
__device__ inline std::uint64_t nvme_extent_end(
  tutti::data_paths::local_nvme::DeviceTargetHandle const& handle,
  std::uint64_t offset)
{
  using tutti::data_paths::local_nvme::kDeviceTargetInlineExtents;
  std::uint64_t const block = offset >> handle.nvme_block_size_log;
  std::uint64_t end_block   = 0;
  for (std::uint32_t i = 0; i < handle.num_extents; ++i) {
    end_block += i < kDeviceTargetInlineExtents
                   ? handle.extents[i].length_blocks
                   : handle.extents_overflow[i - kDeviceTargetInlineExtents].length_blocks;
    if (block < end_block) { return end_block << handle.nvme_block_size_log; }
  }
  return 0;
}

/// Submit and poll one 4 KiB-aligned NVMe read on an explicit queue pair `qp` (either inside `QP_0` or `QP_1`).
__device__ inline std::int32_t nvme_submit_on_qp(
  tutti::data_paths::local_nvme::DeviceTargetHandle const& handle,
  QueuePair* qp,
  std::uint64_t prp1,
  std::uint64_t prp2,
  std::uint64_t file_offset,
  std::uint64_t bytes,
  std::uint32_t cq_poll_budget)
{
  using tutti::data_paths::local_nvme::QueueAcquireHelper;
  using tutti::data_paths::local_nvme::resolve_lba;
  std::uint64_t starting_lba = 0;
  std::uint64_t n_blocks     = 0;
  if (!resolve_lba(&handle, file_offset, bytes, &starting_lba, &n_blocks, 0)) {
    return NVME_READ_LBA_NOT_RESOLVED;
  }
  std::uint16_t cid = 0;
  QueueAcquireHelper::issue_nvme_cmd(qp, prp1, prp2, n_blocks, starting_lba, std::uint8_t(NVM_IO_READ), &cid);
  std::uint32_t status_dword3 = 0;
  std::uint32_t const loc = QueueAcquireHelper::poll_bounded(qp, cid, cq_poll_budget, &status_dword3);
  if (loc == NVM_CQ_TIMEOUT) { return NVME_READ_CQ_TIMEOUT; }
  if ((status_dword3 >> 17) != 0) { return NVME_READ_CQ_ERROR; }
  return NVME_READ_OK;
}

/// Issue one 4 KiB-aligned NVMe read (`<= 128 KiB`, within one PRP window and one FIEMAP extent) from `file_id` on
/// `card` into `BAR4` `Slot slot` (`0` or `1`) at `slot_offset`, using dedicated queue set `QP_slot`.
__device__ inline std::int32_t nvme_read_into_bar4_slot(
  GpuNvmeView const& view,
  std::uint32_t card,
  std::uint32_t slot,
  std::uint32_t worker_id,
  std::uint32_t file_id,
  std::uint64_t file_offset,
  std::uint64_t slot_offset,
  std::uint64_t bytes)
{
  if (file_id >= view.num_files || slot >= 2u || bytes == 0 || slot_offset + bytes > view.slot_bytes) {
    return NVME_READ_OUT_OF_RANGE;
  }
  if (view.file_cards[file_id] != card) { return NVME_READ_CARD_MISMATCH; }
  std::uint64_t const window         = slot_offset / NVME_PRP_WINDOW_BYTES;
  std::uint64_t const page_in_window = (slot_offset % NVME_PRP_WINDOW_BYTES) / NVME_PAGE_BYTES;
  std::uint64_t const pages          = bytes / NVME_PAGE_BYTES;
  if (page_in_window + pages > NVME_PAGES_PER_WINDOW) { return NVME_READ_OUT_OF_RANGE; }

  std::uint64_t const prp1 = view.slot_bar4_bus[card * 2u + slot] + slot_offset;
  std::uint64_t prp2       = 0;
  if (pages == 2u) {
    prp2 = prp1 + NVME_PAGE_BYTES;
  } else if (pages > 2u) {
    std::uint64_t const list_idx = (std::uint64_t(card) * 2u + slot) * view.windows_per_slot + window;
    prp2 = view.bar4_prp_list_iovas[list_idx] + page_in_window * sizeof(std::uint64_t);
  }
  // Dedicated per-slot NVMe queue pool: QP_0 = queues 0..7, QP_1 = queues 8..15.
  QueuePair* qp = view.ctrl_qps[card] + slot * NVME_QUEUES_PER_SLOT + (worker_id % NVME_QUEUES_PER_SLOT);
  return nvme_submit_on_qp(view.handles[file_id], qp, prp1, prp2, file_offset, bytes, view.cq_poll_budget);
}

/// Issue one 4 KiB-aligned NVMe read (`<= 64 KiB`, within one FIEMAP extent) of `file_id`'s tail into GPU memory
/// (`view.tail_arena + file_id * 64 KiB + tail_offset`) over `QP_0`.
__device__ inline std::int32_t nvme_read_file_tail(
  GpuNvmeView const& view,
  std::uint32_t worker_id,
  std::uint32_t file_id,
  std::uint64_t file_offset,
  std::uint64_t tail_offset,
  std::uint64_t bytes)
{
  if (file_id >= view.num_files || bytes == 0 || tail_offset + bytes > NVME_TAIL_SLOT_BYTES) {
    return NVME_READ_OUT_OF_RANGE;
  }
  std::uint32_t const card       = view.file_cards[file_id];
  std::uint64_t const first_page = (std::uint64_t(file_id) * NVME_TAIL_SLOT_BYTES + tail_offset) / NVME_PAGE_BYTES;
  std::uint64_t const page_in_slot = tail_offset / NVME_PAGE_BYTES;
  std::uint64_t const pages      = bytes / NVME_PAGE_BYTES;
  std::uint64_t const* iovas     = view.tail_page_iovas + std::uint64_t(card) * view.tail_area_pages;
  std::uint64_t const prp1       = iovas[first_page];
  std::uint64_t prp2             = 0;
  if (pages == 2u) {
    prp2 = iovas[first_page + 1u];
  } else if (pages > 2u) {
    std::uint64_t const list_idx = std::uint64_t(card) * view.num_files + file_id;
    prp2 = view.tail_prp_list_iovas[list_idx] + page_in_slot * sizeof(std::uint64_t);
  }
  QueuePair* qp = view.ctrl_qps[card] + (worker_id % NVME_QUEUES_PER_SLOT);
  return nvme_submit_on_qp(view.handles[file_id], qp, prp1, prp2, file_offset, bytes, view.cq_poll_budget);
}

}  // namespace sirius::flowcsd::csd

#endif  // __CUDACC__
