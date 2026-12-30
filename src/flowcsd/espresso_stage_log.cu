/** Implementation of EspressoStageLog: reading both clocks, conversion and the CSV file. */
#include "espresso_v1222/cuda_raii.hpp"
#include "flowcsd/espresso_stage_log.hpp"
#include "gpu_driven_xrt_device.cuh"

#include <time.h>

#include <cstdio>
#include <exception>
#include <stdexcept>

namespace sirius::flowcsd {

namespace {

namespace card = espresso::v1222;

/// The shortest of several looks is the one that nothing interrupted.
constexpr int CLOCK_READS        = 50;
constexpr std::uint64_t NS_PER_S = 1'000'000'000ULL;

__global__ void read_gpu_clock_kernel(std::uint64_t* now)
{
  *now = gpu_driven_xrt::globaltimer_ns();
}

std::uint64_t host_clock_ns()
{
  timespec now{};
  clock_gettime(CLOCK_MONOTONIC, &now);
  return static_cast<std::uint64_t>(now.tv_sec) * NS_PER_S +
         static_cast<std::uint64_t>(now.tv_nsec);
}

/// @p gpu_ns on the host clock. The two clocks drift apart evenly between @p start and @p end.
std::uint64_t to_host_clock(std::uint64_t gpu_ns, ClockPair const& start, ClockPair const& end)
{
  if (gpu_ns == 0) { return 0; }  // the request did not reach this stage
  double const host_ns_per_gpu_ns =
    static_cast<double>(end.host - start.host) / static_cast<double>(end.gpu - start.gpu);
  // Signed: only the small distance to the start is scaled, or a double would round the time.
  auto const since_start = static_cast<std::int64_t>(gpu_ns - start.gpu);
  return start.host +
         static_cast<std::int64_t>(static_cast<double>(since_start) * host_ns_per_gpu_ns);
}

}  // namespace

ClockPair read_both_clocks()
{
  card::CudaStreamHandle stream;
  card::MappedHostArray<std::uint64_t> gpu_clock;
  stream.create("clock stream");
  gpu_clock.alloc(1, "GPU clock");

  ClockPair best{};
  std::uint64_t shortest = UINT64_MAX;
  for (int read = 0; read < CLOCK_READS; ++read) {
    std::uint64_t const before = host_clock_ns();
    read_gpu_clock_kernel<<<1, 1, 0, stream.stream>>>(gpu_clock.dev);
    card::check_cuda(cudaGetLastError(), "read_gpu_clock_kernel");
    card::check_cuda(cudaStreamSynchronize(stream.stream), "read the GPU clock");
    std::uint64_t const took = host_clock_ns() - before;
    if (took < shortest) {
      shortest = took;
      best     = {*gpu_clock.host, before + took / 2};
    }
  }
  return best;
}

EspressoStageLog::EspressoStageLog(std::string const& path)
  : _file(path), _start(read_both_clocks())
{
  if (!_file) { throw std::runtime_error("[EspressoStageLog] cannot write " + path); }
}

void EspressoStageLog::append(std::vector<card::CardRequestRecord> const& requests)
{
  std::lock_guard<std::mutex> const lock(_mutex);
  _requests.insert(_requests.end(), requests.begin(), requests.end());
}

EspressoStageLog::~EspressoStageLog()
{
  try {
    ClockPair const end = read_both_clocks();
    _file
      << "card,ssd_read_begin_ns,ssd_read_end_ns,engine_begin_ns,engine_end_ns,transfer_begin_ns,"
         "transfer_end_ns,ssd_read_bytes,transferred_bytes,request_seen_ns,input_slots_taken_ns,"
         "reads_completed_ns,output_slot_taken_ns,result_read_ns,landing_blocked_ns\n";
    for (auto const& request : _requests) {
      card::StageTimes const& times = request.times;
      _file << request.card_id;
      for (std::uint64_t const gpu_ns : {times.read_begin,
                                         times.read_end,
                                         times.engine_begin,
                                         times.engine_end,
                                         times.transfer_begin,
                                         times.transfer_end}) {
        _file << ',' << to_host_clock(gpu_ns, _start, end);
      }
      _file << ',' << request.ssd_read_bytes << ',' << request.transferred_bytes;
      // Keep individual handoffs on the same clock as the stages, including a zero for no slot wait.
      for (auto const gpu_ns : {times.request_seen,
                                times.input_slots_taken,
                                times.reads_completed,
                                times.output_slot_taken,
                                times.result_read,
                                times.landing_blocked}) {
        _file << ',' << to_host_clock(gpu_ns, _start, end);
      }
      _file << '\n';
    }
  } catch (std::exception const& error) {
    // A destructor must not throw. The reader of the file stops when the header is missing.
    std::fprintf(stderr, "[EspressoStageLog] not written: %s\n", error.what());
  }
}

}  // namespace sirius::flowcsd
