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

// Physical BAR1-pinnable GPU receive buffer manager implementation (see espresso_gpu_receive.hpp).

#include "op/scan/espresso/espresso_gpu_receive.hpp"

#include <cudf/utilities/error.hpp>

#include <cuda_runtime_api.h>

#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace sirius::op::scan::espresso_scan {

namespace {

/// Production `IGpuReceiveRegistrar` delegating to `SliceHostRuntime::shared_instance()`.
class RuntimeGpuReceiveRegistrar final : public IGpuReceiveRegistrar {
 public:
  void register_gpu_receive_buffer(std::uint32_t card_index,
                                   slice_rt::GpuReceiveBufferSpec const& buffer) override
  {
    slice_rt::SliceHostRuntime::shared_instance().set_gpu_receive_buffer(card_index, buffer);
  }
};

}  // namespace

std::shared_ptr<IGpuReceiveRegistrar> make_runtime_receive_registrar()
{
  return std::make_shared<RuntimeGpuReceiveRegistrar>();
}

std::uint64_t GpuReceiveBufferManager::configured_receive_bytes()
{
  char const* text = std::getenv(k_receive_mib_env);
  if (text == nullptr || text[0] == '\0') { return k_default_receive_mib << 20; }
  std::string_view const value(text);
  std::uint64_t mib       = 0;
  auto const [end, error] = std::from_chars(value.data(), value.data() + value.size(), mib);
  if (error != std::errc{} || end != value.data() + value.size() || mib < k_min_receive_mib ||
      mib > k_max_receive_mib) {
    throw std::runtime_error(std::string(k_receive_mib_env) + " must be " + std::to_string(k_min_receive_mib) + ".." +
                             std::to_string(k_max_receive_mib) + " MiB, got '" + text + "'");
  }
  return mib << 20;
}

std::shared_ptr<GpuReceiveBufferManager> GpuReceiveBufferManager::shared()
{
  // Intentionally leaked shared_ptr: `SliceHostRuntime` closes card leases during static destruction,
  // so BAR1-mapped GPU allocations must remain valid until the process exits.
  static auto* instance = new std::shared_ptr<GpuReceiveBufferManager>(
    std::make_shared<GpuReceiveBufferManager>(make_runtime_receive_registrar(), /*bytes_per_card=*/0,
                                              /*own_device_allocations=*/false));
  return *instance;
}

GpuReceiveBufferManager::GpuReceiveBufferManager(std::shared_ptr<IGpuReceiveRegistrar> registrar,
                                                 std::uint64_t bytes_per_card,
                                                 bool own_device_allocations)
  : _registrar(std::move(registrar)),
    _own_device_allocations(own_device_allocations),
    _bytes_per_card(bytes_per_card)
{
  if (!_registrar) {
    throw std::invalid_argument("Espresso GPU receive: registrar must not be null");
  }
}

GpuReceiveBufferManager::~GpuReceiveBufferManager()
{
  if (!_own_device_allocations) { return; }
  for (void* raw : _raw_allocs) {
    if (raw != nullptr) { cudaFree(raw); }
  }
}

std::string GpuReceiveBufferManager::format_device_pci_address(int device)
{
  char raw[32] = {};
  CUDF_CUDA_TRY(cudaDeviceGetPCIBusId(raw, sizeof(raw), device));
  unsigned domain = 0, bus = 0, slot = 0, function = 0;
  if (std::sscanf(raw, "%x:%x:%x.%x", &domain, &bus, &slot, &function) != 4) {
    throw std::runtime_error(std::string("Espresso GPU receive: unexpected PCI bus id ") + raw);
  }
  char out[16];
  std::snprintf(out, sizeof(out), "%04x:%02x:%02x.%x", domain & 0xffffu, bus, slot, function);
  return out;
}

std::uint64_t GpuReceiveBufferManager::bytes_per_card()
{
  std::lock_guard lock(_mutex);
  if (_bytes_per_card == 0) { _bytes_per_card = configured_receive_bytes(); }
  return _bytes_per_card;
}

std::uint64_t GpuReceiveBufferManager::ensure_registered_card(std::uint32_t card_index)
{
  std::lock_guard lock(_mutex);
  if (_bytes_per_card == 0) { _bytes_per_card = configured_receive_bytes(); }
  std::string pci;
  register_card_locked(card_index, pci);
  return _bytes_per_card;
}

std::uint64_t GpuReceiveBufferManager::ensure_registered_for(
  std::span<slice_rt::RowGroupScanRequest const> requests)
{
  std::lock_guard lock(_mutex);
  if (_bytes_per_card == 0) { _bytes_per_card = configured_receive_bytes(); }
  std::string pci;
  for (auto const& req : requests) {
    register_card_locked(req.file_meta->card_index, pci);
  }
  return _bytes_per_card;
}

void GpuReceiveBufferManager::register_card_locked(std::uint32_t card_index, std::string& cached_pci)
{
  if (card_index >= slice_rt::NUM_SMARTSSD_CARDS) {
    throw std::out_of_range("Espresso GPU receive: card index out of range");
  }
  if (_installed[card_index]) { return; }

  // Step 1: resolve the active GPU's lowercase PCI BDF expected by `native_guard`'s BAR1 verifier.
  if (cached_pci.empty()) {
    int device = 0;
    CUDF_CUDA_TRY(cudaGetDevice(&device));
    cached_pci = format_device_pci_address(device);
  }

  // Step 2: allocate physical BAR1-pinnable device memory aligned to 64 KiB GPUDirect pages and zero-touch it.
  void* raw = nullptr;
  CUDF_CUDA_TRY(cudaMalloc(&raw, _bytes_per_card + k_gpu_page_bytes));
  try {
    auto const aligned =
      (reinterpret_cast<std::uintptr_t>(raw) + k_gpu_page_bytes - 1) / k_gpu_page_bytes * k_gpu_page_bytes;
    // Touch every 64 KiB page before `NVM_MAP_DEVICE_MEMORY`, matching proven `xdma_c2h_bench.cu` setup.
    CUDF_CUDA_TRY(cudaMemset(reinterpret_cast<void*>(aligned), 0, _bytes_per_card));
    CUDF_CUDA_TRY(cudaDeviceSynchronize());

    // Step 3: register the physical GPU receive arena with the runtime (or test registrar).
    _registrar->register_gpu_receive_buffer(card_index,
                                            {static_cast<std::uint64_t>(aligned), _bytes_per_card, cached_pci});
    _raw_allocs[card_index] = raw;
    _installed[card_index]  = true;
    std::fprintf(stderr,
                 "sirius_espresso: registered card %u GPU receive buffer (%llu MiB physical cudaMalloc at 0x%llx on %s)\n",
                 card_index,
                 static_cast<unsigned long long>(_bytes_per_card >> 20),
                 static_cast<unsigned long long>(aligned),
                 cached_pci.c_str());
  } catch (...) {
    cudaFree(raw);
    throw;
  }
}

}  // namespace sirius::op::scan::espresso_scan
