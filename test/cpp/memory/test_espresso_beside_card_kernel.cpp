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

// What the engine does with memory while a SmartSSD card scan is open. The scan keeps a GPU kernel
// running, so nothing may wait until the whole GPU is idle.

#include <rmm/mr/pinned_host_memory_resource.hpp>

#include <cuda_runtime.h>

#include <catch.hpp>
#include <cucascade/memory/error.hpp>
#include <memory/defragmenter_oom_policy.hpp>
#include <memory/numa_small_pinned_mr.hpp>
#include <util/env_guard.hpp>

#include <atomic>
#include <chrono>
#include <exception>
#include <functional>
#include <future>
#include <memory>
#include <thread>
#include <unordered_map>

namespace {

using cucascade::memory::small_pinned_host_memory_resource;
using sirius::memory::running_task_stream;

constexpr std::size_t REQUEST_BYTES     = std::size_t{1} << 20;
constexpr std::size_t UNUSED_POOL_BYTES = 64 * REQUEST_BYTES;  // enough to count as fragmented

struct cuda_stream {
  cudaStream_t handle{};
  cuda_stream() { REQUIRE(cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking) == 0); }
  ~cuda_stream() { cudaStreamDestroy(handle); }
};

/// A pool that holds memory from the driver which no allocation uses.
struct pool_with_unused_memory {
  cudaMemPool_t handle{};

  explicit pool_with_unused_memory(cudaStream_t stream)
  {
    cudaMemPoolProps properties{};
    properties.allocType = cudaMemAllocationTypePinned;
    properties.location  = {cudaMemLocationTypeDevice, 0};
    REQUIRE(cudaMemPoolCreate(&handle, &properties) == cudaSuccess);
    std::uint64_t keep = UNUSED_POOL_BYTES;
    REQUIRE(cudaMemPoolSetAttribute(handle, cudaMemPoolAttrReleaseThreshold, &keep) == cudaSuccess);
    void* memory = nullptr;
    REQUIRE(cudaMallocFromPoolAsync(&memory, UNUSED_POOL_BYTES, handle, stream) == cudaSuccess);
    REQUIRE(cudaFreeAsync(memory, stream) == cudaSuccess);
    REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
  }
  ~pool_with_unused_memory() { cudaMemPoolDestroy(handle); }
};

/// Work on its own stream that ends only when it is told to, like the kernel that serves the cards.
class endless_work {
 public:
  endless_work()
  {
    REQUIRE(cudaLaunchHostFunc(
              _stream.handle,
              [](void* ended) { static_cast<std::atomic<bool>*>(ended)->wait(false); },
              &_ended) == cudaSuccess);
  }
  ~endless_work() { end(); }
  [[nodiscard]] ::cuda::stream_ref stream() const { return ::cuda::stream_ref{_stream.handle}; }
  void end()
  {
    _ended = true;
    _ended.notify_all();
    cudaStreamSynchronize(_stream.handle);
  }

 private:
  std::atomic<bool> _ended{false};
  cuda_stream _stream;
};

/// The pinned memory of cuDF as SiriusContext sets it up, with little memory.
struct cudf_pinned_memory {
  rmm::mr::pinned_host_memory_resource driver;
  cucascade::memory::fixed_size_host_memory_resource blocks{
    0, driver, 16 * REQUEST_BYTES, 16 * REQUEST_BYTES, REQUEST_BYTES / 16, 16, 1};
  sirius::memory::numa_small_pinned_mr memory{pools(), nullptr, 0};

  std::unordered_map<int, std::unique_ptr<small_pinned_host_memory_resource>> pools()
  {
    std::unordered_map<int, std::unique_ptr<small_pinned_host_memory_resource>> pools;
    pools.emplace(0, std::make_unique<small_pinned_host_memory_resource>(blocks));
    return pools;
  }
};

/// Run the recovery for an allocation that failed on @p stream; @p retry allocates again.
void* recover(cudaStream_t stream, cudaMemPool_t pool, std::function<void*()> const& retry)
{
  auto const pool_is_full = std::make_exception_ptr(cucascade::memory::cucascade_out_of_memory{
    "the pool is full", cucascade::memory::MemoryError::ALLOCATION_FAILED, REQUEST_BYTES, 0, pool});
  sirius::memory::defragmenter_oom_policy policy;
  return policy.handle_oom(
    REQUEST_BYTES, ::cuda::stream_ref{stream}, pool_is_full, [&](std::size_t, ::cuda::stream_ref) {
      return retry();
    });
}

}  // namespace

TEST_CASE("A full GPU pool is recovered while the kernel of the cards runs",
          "[memory][espresso_v1222]")
{
  sirius::util::env_guard const cards_on{"ESPRESSO_V1222_RUNTIME", "1"};
  cuda_stream const stream;
  pool_with_unused_memory const pool{stream.handle};
  int memory = 0;
  endless_work card_kernel;

  auto recovery = std::async(std::launch::async, [&] {
    return recover(stream.handle, pool.handle, [&] { return &memory; });
  });
  auto const recovered_beside_the_kernel =
    recovery.wait_for(std::chrono::seconds{10}) == std::future_status::ready;
  card_kernel.end();

  CHECK(recovered_beside_the_kernel);
  CHECK(recovery.get() == &memory);
}

TEST_CASE("A large pinned block is given back while the kernel of the cards runs",
          "[memory][espresso_v1222]")
{
  sirius::util::env_guard const cards_on{"ESPRESSO_V1222_RUNTIME", "1"};
  cudf_pinned_memory pinned;
  cuda_stream const stream;
  auto* const block = pinned.memory.allocate(::cuda::stream_ref{stream.handle}, REQUEST_BYTES);
  endless_work card_kernel;

  auto giving_back = std::async(std::launch::async, [&] {
    pinned.memory.deallocate(::cuda::stream_ref{stream.handle}, block, REQUEST_BYTES);
  });
  auto const given_back_beside_the_kernel =
    giving_back.wait_for(std::chrono::seconds{10}) == std::future_status::ready;
  card_kernel.end();

  CHECK(given_back_beside_the_kernel);
}

TEST_CASE("A large pinned block has a new user only after the GPU work of the last one",
          "[memory][espresso_v1222]")
{
  sirius::util::env_guard const cards_on{"ESPRESSO_V1222_RUNTIME", "1"};
  cudf_pinned_memory pinned;
  cuda_stream const other_stream;
  ::cuda::stream_ref const other{other_stream.handle};
  auto* const block = pinned.memory.allocate(other, REQUEST_BYTES);
  void* second      = nullptr;
  {
    endless_work last_use;
    pinned.memory.deallocate(last_use.stream(), block, REQUEST_BYTES);
    second = pinned.memory.allocate(other, REQUEST_BYTES);
    CHECK(second != block);
  }
  auto* const third = pinned.memory.allocate(other, REQUEST_BYTES);
  CHECK(third == block);
  pinned.memory.deallocate(other, second, REQUEST_BYTES);
  pinned.memory.deallocate(other, third, REQUEST_BYTES);
}

TEST_CASE("The recovery of a full GPU pool waits for the other running tasks",
          "[memory][espresso_v1222]")
{
  sirius::util::env_guard const cards_on{"ESPRESSO_V1222_RUNTIME", "1"};
  cuda_stream const stream;
  cuda_stream const other_task;
  pool_with_unused_memory const pool{stream.handle};
  running_task_stream const running{::cuda::stream_ref{other_task.handle}};
  std::atomic<bool> other_task_done{false};
  REQUIRE(cudaLaunchHostFunc(
            other_task.handle,
            [](void* done) {
              std::this_thread::sleep_for(std::chrono::milliseconds{200});
              *static_cast<std::atomic<bool>*>(done) = true;
            },
            &other_task_done) == cudaSuccess);

  bool done_before_the_retry = false;
  recover(stream.handle, pool.handle, [&]() -> void* {
    done_before_the_retry = other_task_done;
    return nullptr;
  });
  CHECK(done_before_the_retry);
}

TEST_CASE("Pending async frees on a scan stream are trimmed before OOM retry",
          "[memory][espresso_v1222]")
{
  sirius::util::env_guard const cards_on{"ESPRESSO_V1222_RUNTIME", "1"};
  cuda_stream const requester;
  cuda_stream const scan_stream;
  running_task_stream const registered_scan_stream{::cuda::stream_ref{scan_stream.handle}};

  // Create a pool whose memory is still in flight on scan_stream (cudaFreeAsync queued behind a
  // delayed host callback) when OOM recovery starts.
  cudaMemPool_t pool{};
  cudaMemPoolProps properties{};
  properties.allocType = cudaMemAllocationTypePinned;
  properties.location  = {cudaMemLocationTypeDevice, 0};
  REQUIRE(cudaMemPoolCreate(&pool, &properties) == cudaSuccess);
  std::uint64_t keep = UNUSED_POOL_BYTES;
  REQUIRE(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &keep) == cudaSuccess);

  void* pending_block = nullptr;
  REQUIRE(cudaMallocFromPoolAsync(&pending_block, UNUSED_POOL_BYTES, pool, scan_stream.handle) ==
          cudaSuccess);
  REQUIRE(cudaStreamSynchronize(scan_stream.handle) == cudaSuccess);
  REQUIRE(cudaLaunchHostFunc(
            scan_stream.handle,
            [](void*) { std::this_thread::sleep_for(std::chrono::milliseconds{150}); },
            nullptr) == cudaSuccess);
  REQUIRE(cudaFreeAsync(pending_block, scan_stream.handle) == cudaSuccess);

  std::uint64_t reserved_at_retry = UNUSED_POOL_BYTES;
  int dummy_allocation            = 0;
  auto* const result              = recover(requester.handle, pool, [&]() -> void* {
    cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &reserved_at_retry);
    return &dummy_allocation;
  });

  cudaMemPoolDestroy(pool);
  CHECK(result == &dummy_allocation);
  // Because wait_for_frees() ran before cudaMemPoolTrimTo(pool, 0), the delayed free was reclaimed
  // and trimmed to 0 bytes before retry_function executed.
  CHECK(reserved_at_retry == 0);
}
