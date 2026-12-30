
/*
 * Copyright 2025, Sirius Contributors.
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

#include "memory/defragmenter_oom_policy.hpp"

#include "cuda_runtime_api.h"
#include "flowcsd/espresso_settings.hpp"
#include "log/logging.hpp"

#include <cuda_runtime.h>

#include <cucascade/memory/error.hpp>

#include <algorithm>
#include <mutex>
#include <vector>

namespace sirius {
namespace memory {

namespace {

/**
 * @brief Returns true if pool appears fragmented for an allocation of bytes.
 *
 * Fragmentation is detected by comparing `cudaMemPoolAttrReservedMemCurrent`
 * (total bytes held by the pool from the driver) against
 * `cudaMemPoolAttrUsedMemCurrent` (bytes actively in use by live allocations).
 * If the gap between the two is at least bytes the pool holds enough free,
 * fragmented blocks that a trim may consolidate into a single contiguous region.
 */
bool is_pool_fragmented(cudaMemPool_t pool, std::size_t bytes)
{
  if (!pool) return false;

  std::uint64_t reserved{};
  std::uint64_t used{};

  if (cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &reserved) != cudaSuccess) {
    return false;
  }
  if (cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &used) != cudaSuccess) {
    return false;
  }

  // There is at least `10 X bytes` worth of reserved-but-unused (fragmented) memory.
  return reserved > used && (reserved - used) >= 10 * bytes;
}

std::mutex running_task_streams_mutex;
std::vector<cudaStream_t> running_task_streams;

/// Wait until the memory that running tasks have freed is back in the pool.
void wait_for_frees(::cuda::stream_ref stream)
{
  if (!flowcsd::espresso_v1222_enabled()) {
    cudaDeviceSynchronize();
    return;
  }
  // While a SmartSSD card scan is open, a GPU kernel runs for the cards. Waiting for the whole
  // device would wait for the end of the scan, which may itself need the memory asked for here.
  auto const streams = [] {
    std::lock_guard lock(running_task_streams_mutex);
    return running_task_streams;
  }();
  for (auto const task_stream : streams) {
    cudaStreamSynchronize(task_stream);
  }
  cudaStreamSynchronize(stream.get());
}

}  // namespace

std::string defragmenter_oom_policy::get_policy_name() const noexcept { return "defragmenter"; }

void* defragmenter_oom_policy::do_handle_oom(std::size_t bytes,
                                             ::cuda::stream_ref stream,
                                             std::exception_ptr eptr,
                                             RetryFunc retry_function)
{
  // Only cucascade_out_of_memory carries a pool handle we can inspect and trim.
  // Any other exception type is rethrown immediately.
  cucascade::memory::cucascade_out_of_memory* oom_ex{};
  try {
    std::rethrow_exception(eptr);
  } catch (cucascade::memory::cucascade_out_of_memory& ex) {
    oom_ex = &ex;
  } catch (...) {
    std::rethrow_exception(eptr);
  }

  if (oom_ex->error_kind != cucascade::memory::MemoryError::ALLOCATION_FAILED) {
    // The requested allocation size exceeds the pool's maximum allocation size, so no amount
    // of trimming will help. Surface the error to the caller immediately.
    std::rethrow_exception(eptr);
  }

  if (!oom_ex->pool_handle) { std::rethrow_exception(eptr); }

  // Wait for running task and scan streams first so pending cudaFreeAsync blocks return to the
  // pool before checking fragmentation or trimming (never waits on card resident-kernel streams).
  wait_for_frees(stream);

  // If the pool doesn't look fragmented even after pending async frees completed, bail out.
  if (!is_pool_fragmented(oom_ex->pool_handle, bytes)) { std::rethrow_exception(eptr); }

  // Release all free, fragmented blocks back to the driver so it can reassemble
  // them into larger contiguous regions for the retry.
  cudaMemPoolTrimTo(oom_ex->pool_handle, /*minBytesToKeep=*/0);

  try {
    auto* const memory = retry_function(bytes, stream);
    SIRIUS_LOG_INFO("[defragmenter] {} bytes allocated after trimming the pool", bytes);
    return memory;
  } catch (...) {
    SIRIUS_LOG_INFO("[defragmenter] {} bytes not allocated after trimming the pool", bytes);
    // Retry failed — surface the original allocation failure to the caller.
    std::rethrow_exception(eptr);
  }
}

running_task_stream::running_task_stream(::cuda::stream_ref stream) : _stream(stream)
{
  std::lock_guard lock(running_task_streams_mutex);
  running_task_streams.push_back(stream.get());
}

running_task_stream::~running_task_stream()
{
  std::lock_guard lock(running_task_streams_mutex);
  running_task_streams.erase(std::ranges::find(running_task_streams, _stream.get()));
}

}  // namespace memory
}  // namespace sirius
