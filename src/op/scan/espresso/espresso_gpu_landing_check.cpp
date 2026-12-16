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

// Card check mode of the Espresso scan; see espresso_gpu_landing_check.hpp.

#include "op/scan/espresso/espresso_gpu_landing_check.hpp"

#include "slice_host_runtime.hpp"

#include <cuda_runtime_api.h>
#include <sys/stat.h>

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace sirius::op::scan::espresso_scan {

namespace slice_rt = espresso::slice_rt;

namespace {

constexpr std::uint64_t gpu_page_bytes = 64 * 1024;  // NVIDIA peer-to-peer page, snvme GPU_PAGE_SIZE

/// Throw on a failed CUDA call, naming the step.
void cuda_check(cudaError_t status, char const* what)
{
  if (status != cudaSuccess)
    throw std::runtime_error(std::string("GPU landing check: ") + what + ": " + cudaGetErrorString(status));
}

/// A required environment value; throws when missing or empty.
std::string required_env(char const* name)
{
  char const* value = std::getenv(name);
  if (!value || !*value) throw std::runtime_error(std::string("GPU landing check needs ") + name);
  return value;
}

/// A whole unsigned decimal number, or throw.
std::uint64_t decimal(std::string_view text, char const* what)
{
  if (text.empty() || text.size() > 19 || text.find_first_not_of("0123456789") != std::string_view::npos)
    throw std::runtime_error(std::string("GPU landing check: invalid ") + what + ": " + std::string(text));
  return std::stoull(std::string(text));
}

/// The current device's PCI address as sysfs writes it (dddd:bb:ss.f, lower case).
std::string device_pci_address(int device)
{
  char raw[32] = {};
  cuda_check(cudaDeviceGetPCIBusId(raw, sizeof(raw), device), "cudaDeviceGetPCIBusId");
  unsigned domain = 0, bus = 0, slot = 0, function = 0;
  if (std::sscanf(raw, "%x:%x:%x.%x", &domain, &bus, &slot, &function) != 4)
    throw std::runtime_error(std::string("GPU landing check: unexpected PCI bus id ") + raw);
  char out[16];
  std::snprintf(out, sizeof(out), "%04x:%02x:%02x.%x", domain & 0xffffu, bus, slot, function);
  return out;
}

/// What the check needs after setup: the output file and the device of the buffers.
struct check_state {
  std::mutex mutex;
  std::FILE* csv = nullptr;
  int device     = 0;
};

check_state& state()
{
  static check_state* instance = new check_state();  // never destroyed: the check may run until process exit
  return *instance;
}

/// The runtime's check: copy the GPU copy back, compare it with the host copy, record one line.
void check_wave(slice_rt::GpuLandingCheck const& check)
{
  auto& s = state();
  thread_local std::vector<std::uint8_t> staging;
  staging.resize(check.bytes);
  cuda_check(cudaSetDevice(s.device), "cudaSetDevice");
  cuda_check(cudaMemcpy(staging.data(),
                        reinterpret_cast<void const*>(static_cast<std::uintptr_t>(check.gpu_address)),
                        check.bytes,
                        cudaMemcpyDeviceToHost),
             "cudaMemcpy device to host");
  std::uint64_t mismatched = 0;
  std::int64_t first       = -1;
  for (std::uint64_t i = 0; i < check.bytes; ++i) {
    if (staging[i] != check.host[i]) {
      if (first < 0) first = static_cast<std::int64_t>(i);
      ++mismatched;
    }
  }
  std::lock_guard lock(s.mutex);
  if (std::fprintf(s.csv,
                   "%u,%llu,%llu,%u,%llu,%lld\n",
                   check.card,
                   static_cast<unsigned long long>(check.wave_seq),
                   static_cast<unsigned long long>(check.bytes),
                   check.placements,
                   static_cast<unsigned long long>(mismatched),
                   static_cast<long long>(first)) < 0 ||
      std::fflush(s.csv) != 0)
    throw std::runtime_error("GPU landing check: cannot write landing-check.csv");
}

/// The one-time setup behind prepare_gpu_landing_check.
void set_up(::cuda::stream_ref stream, rmm::device_async_resource_ref mr)
{
  // Step 1: inputs. The output directory must be new, so a rerun never mixes with older records.
  auto const directory = required_env("SIRIUS_ESPRESSO_GPU_LANDING_CHECK");
  auto const cards     = required_env("SIRIUS_ESPRESSO_GPU_LANDING_CARDS");
  auto const bytes     = decimal(required_env("SIRIUS_ESPRESSO_GPU_LANDING_BYTES"), "buffer bytes");
  if (directory.front() != '/') throw std::runtime_error("GPU landing check: the directory must be absolute");
  if (bytes == 0 || bytes % gpu_page_bytes != 0)
    throw std::runtime_error("GPU landing check: buffer bytes must be whole 64 KiB pages");
  std::vector<std::uint32_t> card_list;
  for (std::size_t start = 0; start <= cards.size();) {
    auto const end   = cards.find(',', start);
    auto const piece = std::string_view(cards).substr(start, end == std::string::npos ? std::string::npos : end - start);
    auto const card  = decimal(piece, "card index");
    if (card >= slice_rt::NUM_SMARTSSD_CARDS) throw std::runtime_error("GPU landing check: card index out of range");
    card_list.push_back(static_cast<std::uint32_t>(card));
    if (end == std::string::npos) break;
    start = end + 1;
  }
  if (::mkdir(directory.c_str(), 0755) != 0)
    throw std::runtime_error("GPU landing check: cannot create " + directory + ": " + std::strerror(errno));

  // Step 2: the GPU and its PCI address, for the guard's BAR1 check.
  auto& s = state();
  cuda_check(cudaGetDevice(&s.device), "cudaGetDevice");
  auto const pci = device_pci_address(s.device);
  std::FILE* buffers = std::fopen((directory + "/buffers.txt").c_str(), "wx");
  s.csv              = std::fopen((directory + "/landing-check.csv").c_str(), "wx");
  if (!buffers || !s.csv) throw std::runtime_error("GPU landing check: cannot create its output files");
  std::fprintf(s.csv, "card,wave_seq,bytes,placements,mismatched_bytes,first_mismatch_offset\n");
  std::fflush(s.csv);

  // Step 3: one buffer per card from Sirius's memory resource, aligned to a GPU page (never given back, see the
  // header), lent to the runtime before any card opens.
  auto& runtime = slice_rt::SliceHostRuntime::shared_instance();
  for (auto const card : card_list) {
    void* raw = mr.allocate(stream, bytes + gpu_page_bytes, 256);
    stream.sync();
    auto const address = (reinterpret_cast<std::uintptr_t>(raw) + gpu_page_bytes - 1) / gpu_page_bytes * gpu_page_bytes;
    runtime.set_gpu_receive_buffer(card, {address, bytes, pci});
    std::fprintf(buffers, "card=%u address=0x%llx bytes=%llu gpu=%s\n", card,
                 static_cast<unsigned long long>(address), static_cast<unsigned long long>(bytes), pci.c_str());
  }
  std::fclose(buffers);
  runtime.set_gpu_landing_check(check_wave);
  std::fprintf(stderr, "sirius_espresso: GPU landing check on (cards %s, %llu bytes each, GPU %s, records in %s)\n",
               cards.c_str(), static_cast<unsigned long long>(bytes), pci.c_str(), directory.c_str());
}

}  // namespace

void prepare_gpu_landing_check(::cuda::stream_ref stream, rmm::device_async_resource_ref mr)
{
  if (!std::getenv("SIRIUS_ESPRESSO_GPU_LANDING_CHECK")) return;
  static std::once_flag once;
  static std::exception_ptr failure;
  std::call_once(once, [&] {
    try {
      set_up(stream, mr);
    } catch (...) {
      failure = std::current_exception();
    }
  });
  if (failure) std::rethrow_exception(failure);
}

}  // namespace sirius::op::scan::espresso_scan
