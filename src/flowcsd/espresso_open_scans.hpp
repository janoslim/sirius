/**
 * Counts the scans that the SmartSSD cards work on.
 *
 * While one is open, a GPU kernel runs for the cards. A thread that then waits until the whole GPU
 * is idle waits for the end of the scan. In cudaFreeHost it also keeps all other threads from
 * starting kernels, which the scan needs to end. So such calls have to go through run_if_none().
 */
#pragma once

#include <cstddef>
#include <functional>
#include <mutex>

namespace sirius::flowcsd {

class EspressoOpenScans {
 public:
  /// A scan that is open as long as the object lives.
  class Scan {
   public:
    explicit Scan(EspressoOpenScans& scans) : _scans(scans)
    {
      std::lock_guard const lock(_scans._mutex);
      ++_scans._count;
    }
    ~Scan()
    {
      std::lock_guard const lock(_scans._mutex);
      --_scans._count;
    }
    Scan(Scan const&)            = delete;
    Scan& operator=(Scan const&) = delete;

   private:
    EspressoOpenScans& _scans;
  };

  /// Run @p work if no scan is open. New scans wait until it is done.
  void run_if_none(std::function<void()> const& work)
  {
    std::lock_guard const lock(_mutex);
    if (_count == 0) { work(); }
  }

 private:
  std::mutex _mutex;
  std::size_t _count = 0;
};

}  // namespace sirius::flowcsd
