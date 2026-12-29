/** Implementation of retained_pinned_blocks. */
#include "memory/retained_pinned_blocks.hpp"

#include "log/logging.hpp"

#include <bit>
#include <new>

namespace sirius::memory {

namespace {

/// An event behind everything that is now on @p stream, or null after waiting for that.
cudaEvent_t end_of_use(::cuda::stream_ref stream) noexcept
{
  cudaEvent_t event = nullptr;
  if (cudaEventCreateWithFlags(&event, cudaEventDisableTiming) == cudaSuccess) {
    if (cudaEventRecord(event, stream.get()) == cudaSuccess) { return event; }
    cudaEventDestroy(event);
  }
  cudaStreamSynchronize(stream.get());
  return nullptr;
}

}  // namespace

void retained_pinned_blocks::release_unused() noexcept
{
  std::lock_guard lock(_mutex);
  if (_free.empty()) { return; }
  std::size_t bytes = 0;
  for (auto const& [size, block] : _free) {
    if (block.last_use != nullptr) { cudaEventDestroy(block.last_use); }
    cudaFreeHost(block.memory);
    bytes += size;
  }
  log::log_noexcept([&] {
    SIRIUS_LOG_INFO(
      "[retained_pinned_blocks] gave back {} blocks with {} bytes", _free.size(), bytes);
  });
  _free.clear();
}

void* retained_pinned_blocks::allocate(std::size_t bytes)
{
  // Only a few different sizes, so that blocks fit again.
  auto const size = std::bit_ceil(bytes);
  {
    std::lock_guard lock(_mutex);
    auto const [begin, end] = _free.equal_range(size);
    for (auto entry = begin; entry != end; ++entry) {
      auto const block = entry->second;
      // The CPU writes to the block at once, so it must not be in use any more.
      if (block.last_use != nullptr && cudaEventQuery(block.last_use) != cudaSuccess) { continue; }
      if (block.last_use != nullptr) { cudaEventDestroy(block.last_use); }
      _free.erase(entry);
      return block.memory;
    }
  }
  void* memory = nullptr;
  if (cudaHostAlloc(&memory, size, cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess) {
    throw std::bad_alloc{};
  }
  return memory;
}

void retained_pinned_blocks::deallocate(::cuda::stream_ref stream,
                                        void* block,
                                        std::size_t bytes) noexcept
{
  auto const last_use = end_of_use(stream);
  try {
    std::lock_guard lock(_mutex);
    _free.emplace(std::bit_ceil(bytes), free_block{block, last_use});
  } catch (...) {
    // No host memory for the entry. The block stays allocated until the process ends.
  }
}

}  // namespace sirius::memory
