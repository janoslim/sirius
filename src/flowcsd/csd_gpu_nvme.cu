/*
 * Key Idea 3 GPU-initiated NVMe subsystem (`csd_gpu_nvme.hpp`): start-up attachment to all eight mango SmartSSD
 * `snvme` controllers, `QP_0`/`QP_1` user queue allocation, `BAR4` + tail-buffer PRP table construction, and
 * fail-closed `FIEMAP` dataset extent pre-caching.
 */
#include "flowcsd/csd_gpu_nvme.hpp"

#include "csrc/common/snvme_identity.h"
#include "csrc/data_paths/local_nvme/io/nvme_queue_group.h"
#include "csrc/data_paths/local_nvme/io/prp_builder.h"
#include "csrc/payloads/ext4_local_nvme/payload.h"
#include "csrc/resolvers/local_file/resolver.h"

#include <cuda_runtime.h>
#include <nvm_ctrl.h>
#include <nvm_dma.h>
#include <nvm_types.h>

#include <algorithm>
#include <array>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace sirius::flowcsd::csd {
namespace {

namespace local_nvme  = tutti::data_paths::local_nvme;
namespace resolver_ns = tutti::resolvers::local_file;
namespace fs          = std::filesystem;

struct SmartSsdNvmeCard {
  char const* mount;
  char const* nvme_bdf;
};

// Fixed 8-SmartSSD table on mango (verified before and after every snvme window by mango_gate_8cards.sh and
// run_tutti_window.sh). Never mentions the OS disk (/dev/sda) or the four PM983a drives (0000:3a..3d:00.0).
constexpr std::array<SmartSsdNvmeCard, 8> kSmartSsdNvmeCards = {{
  {"/mnt/dpu-olap/lake8/d0", "0000:0c:00.0"},
  {"/mnt/dpu-olap/lake8/d1", "0000:1b:00.0"},
  {"/mnt/dpu-olap/lake8/d2", "0000:20:00.0"},
  {"/mnt/dpu-olap/lake8/d3", "0000:10:00.0"},
  {"/mnt/dpu-olap/lake8/d4", "0000:17:00.0"},
  {"/mnt/dpu-olap/lake8/d5", "0000:6c:00.0"},
  {"/mnt/dpu-olap/lake8/d6", "0000:75:00.0"},
  {"/mnt/dpu-olap/lake8/d7", "0000:70:00.0"},
}};

constexpr std::uint32_t NAMESPACE_ID       = 1;
constexpr std::uint64_t GPU_PIN_PAGE_BYTES = 64 * 1024;  // snvme maps device memory in 64 KiB pages
constexpr std::size_t MAX_CACHED_FILES     = 8192;
constexpr char const* SNVME_BLOCK_PREFIX   = "/dev/snvme";

[[noreturn]] void nvme_fail(std::string const& message)
{
  throw std::runtime_error("[csd_gpu_nvme] " + message);
}

void check_cuda(cudaError_t status, std::string const& what)
{
  if (status != cudaSuccess) { nvme_fail(what + ": " + cudaGetErrorString(status)); }
}

std::uint32_t exact_log2(std::uint32_t value)
{
  std::uint32_t log = 0;
  while ((1u << log) < value) { ++log; }
  if ((1u << log) != value) { nvme_fail("NVMe block size is not a power of two"); }
  return log;
}

/// Source block device mounted at `mount_point` (e.g. `/dev/snvme0n1`) from `/proc/self/mounts`.
std::string mounted_block_device(std::string const& mount_point)
{
  std::ifstream mounts("/proc/self/mounts");
  for (std::string line; std::getline(mounts, line);) {
    std::istringstream fields(line);
    std::string source, target;
    fields >> source >> target;
    if (target == mount_point) { return source; }
  }
  nvme_fail(mount_point + " is not mounted");
}

/// True when `block_device`'s sysfs node sits under PCI function `pci_bdf`.
bool block_device_belongs_to_pci(std::string const& block_device, std::string const& pci_bdf)
{
  std::string const name = block_device.substr(block_device.rfind('/') + 1);
  char resolved[PATH_MAX];
  if (::realpath(("/sys/class/block/" + name).c_str(), resolved) == nullptr) { return false; }
  return std::string(resolved).find("/" + pci_bdf + "/") != std::string::npos;
}

std::uint32_t card_index_of_canonical_path(std::string const& canonical)
{
  for (std::uint32_t c = 0; c < kSmartSsdNvmeCards.size(); ++c) {
    std::string const prefix = std::string(kSmartSsdNvmeCards[c].mount) + "/";
    if (canonical.compare(0, prefix.size(), prefix) == 0) { return c; }
  }
  nvme_fail(canonical + " is not under /mnt/dpu-olap/lake8/d<0..7>/");
}

/// Fill one 4 KiB PRP-list page for a physically contiguous BAR4 window `[window_bus_base, + 128 KiB)`.
void fill_contiguous_bar4_prp_page(std::uint64_t* page_words, std::uint64_t window_bus_base)
{
  std::size_t const entries_per_page = NVME_PAGE_BYTES / sizeof(std::uint64_t);
  for (std::size_t i = 0; i < entries_per_page; ++i) { page_words[i] = 0; }
  for (std::uint32_t p = 1; p < NVME_PAGES_PER_WINDOW; ++p) {
    page_words[p - 1] = window_bus_base + std::uint64_t(p) * NVME_PAGE_BYTES;
  }
}

void split_colon_paths(char const* env_val, std::vector<std::string>& out)
{
  if (env_val == nullptr || *env_val == '\0') { return; }
  std::stringstream ss(env_val);
  for (std::string item; std::getline(ss, item, ':');) {
    if (!item.empty()) { out.push_back(item); }
  }
}

}  // namespace

struct GpuNvmeSubsystem::ControllerState {
  std::string nvme_bdf;
  std::string block_device;
  nvm_ctrl_t* ctrl = nullptr;
  struct disk namespace_info {};
  std::unique_ptr<local_nvme::NvmeQueueGroup> queues;
  void* bar4_prp_pages    = nullptr;
  nvm_dma_t* bar4_prp_dma = nullptr;
  nvm_dma_t* tail_dma     = nullptr;
  void* tail_prp_pages    = nullptr;
  nvm_dma_t* tail_prp_dma = nullptr;
};

GpuNvmeSubsystem::GpuNvmeSubsystem(
  std::array<std::array<std::uint64_t, 2>, 8> const& slot_bar4_bus_bases,
  std::uint64_t slot_bytes)
  : slot_bytes_(slot_bytes)
{
  if (slot_bytes == 0 || slot_bytes % NVME_PRP_WINDOW_BYTES != 0) {
    nvme_fail("BAR4 input slot size must be a positive multiple of 128 KiB");
  }
  try {
    attach_all_controllers(slot_bar4_bus_bases);
    discover_and_resolve_files(slot_bar4_bus_bases);
  } catch (...) {
    release();
    throw;
  }
}

GpuNvmeSubsystem::~GpuNvmeSubsystem() { release(); }

void GpuNvmeSubsystem::attach_all_controllers(
  std::array<std::array<std::uint64_t, 2>, 8> const& slot_bar4_bus_bases)
{
  int cuda_device = 0;
  check_cuda(cudaGetDevice(&cuda_device), "cudaGetDevice");
  std::uint64_t const windows_per_slot = slot_bytes_ / NVME_PRP_WINDOW_BYTES;
  std::uint64_t const total_windows    = 2 * windows_per_slot;
  std::uint64_t const prp_bytes        = total_windows * NVME_PAGE_BYTES;

  for (std::size_t c = 0; c < kSmartSsdNvmeCards.size(); ++c) {
    auto const& spec = kSmartSsdNvmeCards[c];
    std::string const block_dev = mounted_block_device(spec.mount);
    if (block_dev.rfind(SNVME_BLOCK_PREFIX, 0) != 0) {
      nvme_fail(std::string(spec.mount) + " is mounted on " + block_dev +
                ", expected /dev/snvme*n1 (run inside run_tutti_window.sh)");
    }
    if (!block_device_belongs_to_pci(block_dev, spec.nvme_bdf)) {
      nvme_fail(block_dev + " does not belong to SmartSSD NVMe controller " + spec.nvme_bdf);
    }
    std::string const chrdev = tutti::detail::snvme_identity::chrdev_for_pci(spec.nvme_bdf);
    if (chrdev.empty()) { nvme_fail(std::string("no unique /dev/ssnvme* for PCI ") + spec.nvme_bdf); }

    controllers_[c] = std::make_unique<ControllerState>();
    auto& state     = *controllers_[c];
    state.nvme_bdf     = spec.nvme_bdf;
    state.block_device = block_dev;
    if (nvm_ctrl_attach_client(&state.ctrl, chrdev.c_str()) != 0 || state.ctrl == nullptr) {
      state.ctrl = nullptr;
      nvme_fail("nvm_ctrl_attach_client(" + chrdev + ") failed");
    }
    if (ioctl_get_dev_info(state.ctrl, &state.namespace_info) != 0) {
      nvme_fail("ioctl_get_dev_info failed on " + chrdev);
    }
    state.namespace_info.ns_id = NAMESPACE_ID;
    if (state.ctrl->page_size != NVME_PAGE_BYTES) {
      nvme_fail(chrdev + " reports page size " + std::to_string(state.ctrl->page_size) + ", expected 4096");
    }

    // Allocate all 16 user queues: 0..7 = QP_0 (Slot 0), 8..15 = QP_1 (Slot 1).
    state.queues = std::make_unique<local_nvme::NvmeQueueGroup>(
      state.ctrl, state.namespace_info, NAMESPACE_ID, std::uint32_t(cuda_device), NVME_TOTAL_QUEUES,
      state.ctrl->q_depth);
    if (state.queues->n_qps() < NVME_TOTAL_QUEUES) {
      nvme_fail(chrdev + " provided only " + std::to_string(state.queues->n_qps()) +
                " NVMe queues; Key Idea 3 requires 16 (8 for QP_0 + 8 for QP_1)");
    }

    // Pre-build PRP-list pages for this card's BAR4 Slot 0 and Slot 1.
    if (posix_memalign(&state.bar4_prp_pages, NVME_PAGE_BYTES, prp_bytes) != 0) {
      state.bar4_prp_pages = nullptr;
      nvme_fail("posix_memalign for BAR4 PRP lists failed");
    }
    if (nvm_dma_map_data_host(&state.bar4_prp_dma, state.ctrl, state.bar4_prp_pages, prp_bytes) != 0 ||
        state.bar4_prp_dma == nullptr || state.bar4_prp_dma->n_ioaddrs != total_windows) {
      nvme_fail("nvm_dma_map_data_host for BAR4 PRP lists failed on " + state.nvme_bdf);
    }
    auto* prp_words = static_cast<std::uint64_t*>(state.bar4_prp_pages);
    for (std::uint32_t slot = 0; slot < 2u; ++slot) {
      std::uint64_t const slot_bus = slot_bar4_bus_bases[c][slot];
      if (slot_bus == 0 || slot_bus % NVME_PAGE_BYTES != 0) {
        nvme_fail("unaligned or zero BAR4 slot bus address on card " + std::to_string(c));
      }
      for (std::uint64_t w = 0; w < windows_per_slot; ++w) {
        std::uint64_t const page_idx = std::uint64_t(slot) * windows_per_slot + w;
        fill_contiguous_bar4_prp_page(prp_words + page_idx * (NVME_PAGE_BYTES / sizeof(std::uint64_t)),
                                      slot_bus + w * NVME_PRP_WINDOW_BYTES);
      }
    }
  }
}

void GpuNvmeSubsystem::discover_and_resolve_files(
  std::array<std::array<std::uint64_t, 2>, 8> const& slot_bar4_bus_bases)
{
  // Step 1: collect dataset roots to pre-cache at start-up (configured view/extent roots, or default 8ssd view).
  std::vector<std::string> roots;
  split_colon_paths(std::getenv("FLOWCSD_CSD_VIEW_ROOT"), roots);
  split_colon_paths(std::getenv("FLOWCSD_CSD_EXTENT_ROOT"), roots);
  if (roots.empty()) {
    roots.push_back("/home/chaemin/tpch-scratch/gsb/views/sirius/luo-tuned-int/8ssd/sf100");
    roots.push_back("/home/chaemin/tpch-scratch/gsb/views/sirius/clickbench-luo-tuned/8ssd/1x");
  }

  // Step 2: walk roots once, recording both symlink view paths and canonical `/mnt/dpu-olap/lake8/d*` paths.
  struct PendingAlias {
    std::string alias;
    std::string canonical;
  };
  std::vector<PendingAlias> aliases;
  for (auto const& root : roots) {
    std::error_code ec;
    if (!fs::exists(root, ec)) { continue; }
    for (auto const& entry : fs::recursive_directory_iterator(root, fs::directory_options::follow_directory_symlink, ec)) {
      if (ec) { break; }
      auto const p = entry.path();
      if (p.extension() != ".parquet") { continue; }
      char resolved[PATH_MAX];
      if (::realpath(p.c_str(), resolved) == nullptr) {
        nvme_fail("realpath failed on dataset file " + p.string());
      }
      aliases.push_back({p.lexically_normal().string(), std::string(resolved)});
    }
  }
  std::sort(aliases.begin(), aliases.end(), [](PendingAlias const& a, PendingAlias const& b) {
    return a.canonical < b.canonical;
  });

  // Step 3: resolve FIEMAP extents once per unique canonical Parquet file using Tutti's fail-closed LocalFileResolver.
  std::vector<local_nvme::DeviceTargetHandle> handles;
  for (auto const& item : aliases) {
    auto it = file_id_by_path_.find(item.canonical);
    std::uint32_t file_id = 0;
    if (it == file_id_by_path_.end()) {
      if (canonical_paths_.size() >= MAX_CACHED_FILES) {
        nvme_fail("dataset exceeds MAX_CACHED_FILES (" + std::to_string(MAX_CACHED_FILES) + ")");
      }
      file_id = std::uint32_t(canonical_paths_.size());
      std::uint32_t const card = card_index_of_canonical_path(item.canonical);
      auto const& ctrl_state   = *controllers_[card];
      std::uint32_t const block_size = std::uint32_t(ctrl_state.namespace_info.block_size);

      resolver_ns::LocalFileResolver resolver(
        ctrl_state.nvme_bdf, NAMESPACE_ID, block_size,
        resolver_ns::BackingDeviceConfig{ctrl_state.block_device, 0});
      auto resolved = resolver.resolve("file://" + item.canonical,
                                       tutti::ResolveOptions{std::string(resolver_ns::kScheme)});
      if (!resolved.ok()) {
        nvme_fail("FIEMAP resolve failed on " + item.canonical + ": " + resolved.status().message());
      }
      auto payload = tutti::payloads::ext4_local_nvme::view_payload(resolved.value());
      if (!payload.ok() || payload.value()->raid0() != nullptr) {
        nvme_fail("unexpected non-plain extent payload for " + item.canonical);
      }
      auto const& extents = payload.value()->extents();

      local_nvme::DeviceTargetHandle handle{};
      handle.file_id             = file_id;
      handle.logical_size_bytes  = resolved.value().logical_size();
      handle.nvme_block_size     = block_size;
      handle.nvme_block_size_log = exact_log2(block_size);
      handle.namespace_id        = NAMESPACE_ID;
      handle.num_extents         = std::uint32_t(extents.size());
      handle.d_qps               = ctrl_state.queues->d_qps();
      handle.num_d_qps           = NVME_QUEUES_PER_SLOT;
      std::vector<local_nvme::DeviceLbaExtent> overflow;
      for (std::size_t e = 0; e < extents.size(); ++e) {
        local_nvme::DeviceLbaExtent const lba_ext{
          extents[e].device_offset / block_size, extents[e].length / block_size};
        if (e < local_nvme::kDeviceTargetInlineExtents) {
          handle.extents[e] = lba_ext;
        } else {
          overflow.push_back(lba_ext);
        }
      }
      if (!overflow.empty()) {
        handle.extents_overflow = upload_vector(overflow, "overflow extents");
      }
      canonical_paths_.push_back(item.canonical);
      host_file_cards_.push_back(card);
      host_file_bytes_.push_back(handle.logical_size_bytes);
      handles.push_back(handle);
      file_id_by_path_.emplace(item.canonical, file_id);
    } else {
      file_id = it->second;
    }
    file_id_by_path_.emplace(item.alias, file_id);
  }
  if (handles.empty()) {
    nvme_fail("no dataset .parquet files found to pre-cache extents for");
  }

  // Step 4: allocate and DMA-map the GPU footer-tail arena (`num_files * 64 KiB`), then upload all device tables.
  map_tail_arena();
  upload_gpu_tables(slot_bar4_bus_bases, handles);
}

void GpuNvmeSubsystem::map_tail_arena()
{
  std::uint64_t const num_files  = canonical_paths_.size();
  // Round mapped GPU tail arena up to 64 KiB (`GPU_PIN_PAGE_BYTES`) so `snvme` DMA mapping succeeds for odd file counts.
  std::uint64_t const raw_tail_bytes = num_files * NVME_TAIL_SLOT_BYTES;
  std::uint64_t const tail_bytes =
    (raw_tail_bytes + GPU_PIN_PAGE_BYTES - 1) / GPU_PIN_PAGE_BYTES * GPU_PIN_PAGE_BYTES;
  check_cuda(cudaMalloc(&tail_arena_alloc_, tail_bytes + GPU_PIN_PAGE_BYTES), "cudaMalloc footer tail arena");
  tail_arena_ = reinterpret_cast<std::uint8_t*>(
    (reinterpret_cast<std::uintptr_t>(tail_arena_alloc_) + GPU_PIN_PAGE_BYTES - 1) / GPU_PIN_PAGE_BYTES *
    GPU_PIN_PAGE_BYTES);
  check_cuda(cudaMemset(tail_arena_, 0, tail_bytes), "cudaMemset footer tail arena");
  check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize footer tail arena");

  std::uint32_t const pages_per_tail = std::uint32_t(NVME_TAIL_SLOT_BYTES / NVME_PAGE_BYTES);
  std::uint64_t const prp_bytes      = num_files * NVME_PAGE_BYTES;
  for (std::size_t c = 0; c < controllers_.size(); ++c) {
    auto& state = *controllers_[c];
    if (nvm_dma_map_data_device(&state.tail_dma, state.ctrl, tail_arena_, tail_bytes) != 0 ||
        state.tail_dma == nullptr || state.tail_dma->n_ioaddrs != tail_bytes / NVME_PAGE_BYTES) {
      nvme_fail("nvm_dma_map_data_device of footer tail arena failed on " + state.nvme_bdf);
    }
    if (posix_memalign(&state.tail_prp_pages, NVME_PAGE_BYTES, prp_bytes) != 0) {
      state.tail_prp_pages = nullptr;
      nvme_fail("posix_memalign for tail PRP lists failed");
    }
    if (nvm_dma_map_data_host(&state.tail_prp_dma, state.ctrl, state.tail_prp_pages, prp_bytes) != 0 ||
        state.tail_prp_dma == nullptr || state.tail_prp_dma->n_ioaddrs != num_files) {
      nvme_fail("nvm_dma_map_data_host for tail PRP lists failed on " + state.nvme_bdf);
    }
    auto* prp_words = static_cast<std::uint64_t*>(state.tail_prp_pages);
    for (std::uint64_t f = 0; f < num_files; ++f) {
      local_nvme::fill_prp_list_page(
        prp_words + f * (NVME_PAGE_BYTES / sizeof(std::uint64_t)),
        state.tail_dma,
        std::uint32_t(f * pages_per_tail),
        pages_per_tail,
        NVME_PAGE_BYTES);
    }
  }
}

void GpuNvmeSubsystem::upload_gpu_tables(
  std::array<std::array<std::uint64_t, 2>, 8> const& slot_bar4_bus_bases,
  std::vector<local_nvme::DeviceTargetHandle> const& handles)
{
  std::vector<QueuePair*> ctrl_qps(8, nullptr);
  std::vector<std::uint64_t> slot_bar4_bus(16, 0);
  std::vector<std::uint64_t> bar4_prp_iovas;
  std::vector<std::uint64_t> tail_page_iovas;
  std::vector<std::uint64_t> tail_prp_iovas;

  for (std::size_t c = 0; c < 8; ++c) {
    auto const& state = *controllers_[c];
    ctrl_qps[c]             = state.queues->d_qps();
    slot_bar4_bus[c * 2]    = slot_bar4_bus_bases[c][0];
    slot_bar4_bus[c * 2 + 1] = slot_bar4_bus_bases[c][1];
    bar4_prp_iovas.insert(bar4_prp_iovas.end(), state.bar4_prp_dma->ioaddrs,
                          state.bar4_prp_dma->ioaddrs + state.bar4_prp_dma->n_ioaddrs);
    tail_page_iovas.insert(tail_page_iovas.end(), state.tail_dma->ioaddrs,
                           state.tail_dma->ioaddrs + state.tail_dma->n_ioaddrs);
    tail_prp_iovas.insert(tail_prp_iovas.end(), state.tail_prp_dma->ioaddrs,
                          state.tail_prp_dma->ioaddrs + state.tail_prp_dma->n_ioaddrs);
  }

  view_.handles             = upload_vector(handles, "DeviceTargetHandles");
  view_.file_cards          = upload_vector(host_file_cards_, "file_cards");
  view_.file_bytes          = upload_vector(host_file_bytes_, "file_bytes");
  view_.ctrl_qps            = upload_vector(ctrl_qps, "ctrl_qps");
  view_.slot_bar4_bus       = upload_vector(slot_bar4_bus, "slot_bar4_bus");
  view_.bar4_prp_list_iovas = upload_vector(bar4_prp_iovas, "bar4_prp_list_iovas");
  view_.slot_bytes          = slot_bytes_;
  view_.windows_per_slot    = std::uint32_t(slot_bytes_ / NVME_PRP_WINDOW_BYTES);
  view_.tail_arena          = tail_arena_;
  view_.tail_page_iovas     = upload_vector(tail_page_iovas, "tail_page_iovas");
  view_.tail_prp_list_iovas = upload_vector(tail_prp_iovas, "tail_prp_list_iovas");
  view_.tail_area_pages     = controllers_[0]->tail_dma->n_ioaddrs;
  view_.num_files           = std::uint32_t(canonical_paths_.size());
  view_.cq_poll_budget      = NVME_CQ_POLL_BUDGET;
}

template <typename T>
T* GpuNvmeSubsystem::upload_vector(std::vector<T> const& values, char const* what)
{
  T* dev = nullptr;
  check_cuda(cudaMalloc(&dev, values.size() * sizeof(T)), std::string("cudaMalloc ") + what);
  device_tables_.push_back(dev);
  check_cuda(cudaMemcpy(dev, values.data(), values.size() * sizeof(T), cudaMemcpyHostToDevice),
             std::string("cudaMemcpy ") + what);
  return dev;
}

std::uint32_t GpuNvmeSubsystem::file_id_of(std::string const& path) const
{
  auto const it = file_id_by_path_.find(path);
  if (it != file_id_by_path_.end()) { return it->second; }
  // Normalize `./` or redundant slashes purely in memory (zero filesystem syscalls).
  auto const norm = fs::path(path).lexically_normal().string();
  auto const it2  = file_id_by_path_.find(norm);
  if (it2 != file_id_by_path_.end()) { return it2->second; }
  nvme_fail("dataset file '" + path + "' was not in the start-up FIEMAP extent cache (set FLOWCSD_CSD_EXTENT_ROOT)");
}

void GpuNvmeSubsystem::release() noexcept
{
  for (void* ptr : device_tables_) { cudaFree(ptr); }
  device_tables_.clear();
  for (auto it = controllers_.rbegin(); it != controllers_.rend(); ++it) {
    if (!*it) { continue; }
    auto& state = **it;
    if (state.tail_prp_dma != nullptr) { nvm_dma_unmap(state.tail_prp_dma); }
    if (state.tail_dma != nullptr) { nvm_dma_unmap(state.tail_dma); }
    if (state.bar4_prp_dma != nullptr) { nvm_dma_unmap(state.bar4_prp_dma); }
    state.queues.reset();
    if (state.ctrl != nullptr) { nvm_ctrl_free_client(state.ctrl); }
    std::free(state.tail_prp_pages);
    std::free(state.bar4_prp_pages);
    it->reset();
  }
  if (tail_arena_alloc_ != nullptr) {
    cudaFree(tail_arena_alloc_);
    tail_arena_alloc_ = nullptr;
    tail_arena_       = nullptr;
  }
}

}  // namespace sirius::flowcsd::csd
