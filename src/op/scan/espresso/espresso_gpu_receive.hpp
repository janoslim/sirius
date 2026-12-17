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

// Physical BAR1-pinnable GPU receive buffer manager for SmartSSD GPUDirect DMA (SRP / DIP).
//
// Purpose:
//   Allocate 64 KiB-aligned physical `cudaMalloc` receive buffers once per SmartSSD card and
//   register them through `IGpuReceiveRegistrar` before the host runtime opens each card.
//   Why physical `cudaMalloc` instead of Sirius's RMM pool: Sirius defaults to
//   `cuda_async_memory_resource` (`cudaMallocAsync`), which Linux `nvidia_p2p_get_pages` rejects
//   with `-EINVAL` during `snvme` `NVM_MAP_DEVICE_MEMORY` (diagnosed in job 5069).
// Inputs : `RowGroupScanRequest` spans (identifying card indices) and optional arena size in bytes.
// Output : Per-card receive arena capacity in bytes (512 MiB default x 8 cards = 4 GiB out of 16 GiB).

#include "op/scan/espresso/espresso_interfaces.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string>

namespace sirius::op::scan::espresso_scan {

/**
 * @brief Sole owner of physical BAR1-pinnable GPU receive arenas across SmartSSD cards.
 */
class GpuReceiveBufferManager {
 public:
  /// NVIDIA GPUDirect peer-to-peer page granularity required by `snvme` `NVM_MAP_DEVICE_MEMORY`.
  static constexpr std::uint64_t k_gpu_page_bytes = 64ull * 1024ull;
  /// Default per-card GPU receive arena size: 512 MiB x 8 cards = 4 GiB, leaving ~12 GiB on RTX A4000.
  static constexpr std::uint64_t k_default_receive_mib = 512ull;
  static constexpr std::uint64_t k_min_receive_mib     = 64ull;
  static constexpr std::uint64_t k_max_receive_mib     = 4096ull;
  static constexpr char k_receive_mib_env[]            = "SIRIUS_ESPRESSO_GPU_RECEIVE_MIB";

  /// Parse `SIRIUS_ESPRESSO_GPU_RECEIVE_MIB` or return the 512 MiB default; throws on invalid text.
  [[nodiscard]] static std::uint64_t configured_receive_bytes();

  /// Process-wide production manager wired to `SliceHostRuntime` (intentionally immortal across teardown).
  [[nodiscard]] static std::shared_ptr<GpuReceiveBufferManager> shared();

  /**
   * @brief Construct a buffer manager backed by @p registrar.
   *
   * @param registrar               Target sink receiving per-card physical GPU addresses.
   * @param bytes_per_card          Arena capacity per card (0 = read `configured_receive_bytes()`).
   * @param own_device_allocations  When true (unit tests), destructor frees `cudaMalloc` buffers;
   *                                when false (process singleton), buffers outlive static teardown.
   */
  explicit GpuReceiveBufferManager(std::shared_ptr<IGpuReceiveRegistrar> registrar,
                                   std::uint64_t bytes_per_card = 0,
                                   bool own_device_allocations  = false);

  GpuReceiveBufferManager(GpuReceiveBufferManager const&)            = delete;
  GpuReceiveBufferManager& operator=(GpuReceiveBufferManager const&) = delete;
  ~GpuReceiveBufferManager();

  /// Ensure every card referenced by @p requests has a registered BAR1 receive buffer; returns bytes/card.
  [[nodiscard]] std::uint64_t ensure_registered_for(std::span<slice_rt::RowGroupScanRequest const> requests);

  /// Ensure SmartSSD @p card_index has a registered BAR1 receive buffer; returns bytes/card.
  [[nodiscard]] std::uint64_t ensure_registered_card(std::uint32_t card_index);

  /// Configured per-card arena size in bytes (resolves default on first call if constructed with 0).
  [[nodiscard]] std::uint64_t bytes_per_card();

 private:
  [[nodiscard]] static std::string format_device_pci_address(int device);
  void register_card_locked(std::uint32_t card_index, std::string& cached_pci);

  std::shared_ptr<IGpuReceiveRegistrar> _registrar;
  bool _own_device_allocations = false;
  mutable std::mutex _mutex;
  std::uint64_t _bytes_per_card = 0;
  std::array<bool, slice_rt::NUM_SMARTSSD_CARDS> _installed{};
  std::array<void*, slice_rt::NUM_SMARTSSD_CARDS> _raw_allocs{};
};

}  // namespace sirius::op::scan::espresso_scan
