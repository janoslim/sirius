/**
 * Large page-locked host blocks that are kept for their next user instead of being given back.
 *
 * Giving one back (cudaFreeHost) waits until the whole GPU is idle, and meanwhile no other thread
 * can start a kernel. While a SmartSSD card scan is open, a GPU kernel runs for the cards, and the
 * scan ends only if its thread can start kernels. Each would wait for the other forever.
 * release_unused() gives the blocks back at a moment without an open scan.
 */
#pragma once

#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <map>
#include <mutex>

namespace sirius::memory {

/// Several threads may use it at the same time.
class retained_pinned_blocks {
 public:
  retained_pinned_blocks() = default;
  /// No card scan may be open any more.
  ~retained_pinned_blocks() { release_unused(); }
  retained_pinned_blocks(retained_pinned_blocks const&)            = delete;
  retained_pinned_blocks& operator=(retained_pinned_blocks const&) = delete;

  /// At least @p bytes that no GPU work uses any more. Throws std::bad_alloc.
  [[nodiscard]] void* allocate(std::size_t bytes);

  /// Work on @p stream may still use the block. @p bytes are those of allocate().
  void deallocate(::cuda::stream_ref stream, void* block, std::size_t bytes) noexcept;

  /// Give all blocks back that nobody has now. No card scan may be open meanwhile.
  void release_unused() noexcept;

 private:
  struct free_block {
    void* memory;
    cudaEvent_t last_use;  ///< Null: over.
  };

  std::mutex _mutex;
  std::multimap<std::size_t, free_block> _free;  ///< By size.
};

}  // namespace sirius::memory
