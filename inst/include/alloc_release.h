#ifndef SPARSENAL_ALLOC_RELEASE_H
#define SPARSENAL_ALLOC_RELEASE_H

// Return the system allocator's cache of freed large blocks to the operating
// system. macOS only; elsewhere every call below does nothing.
//
// On macOS, free() of a large block (above about 128 KiB) does not unmap it:
// libmalloc keeps it in a cache of freed blocks for reuse, and its pages stay
// resident. They are not counted in the process footprint (the kernel may
// reclaim them under pressure), but they are counted in the resident set size
// that ps, top and memory watchdogs read. A lambda path that allocates working
// matrices of many different sizes (the active columns A_J, the Newton factor,
// the Gram block of a working set) fills that cache: a Gaussian lasso path on a
// 5000 x 2000 design (80 MB) peaked at 2.4 to 3.4 GB resident against a 0.6 to
// 0.7 GB footprint.
//
// release_allocator_cache() is called when a lambda point of a path ends
// (DiagnosticPoint, solver_diagnostics.h), when a native path call ends
// (DiagnosticSession), and when a point of a certificate pass or a polish ends
// (AllocatorReleaseOnExit below). It reads the gap between the resident size
// and the footprint (about 0.5 microseconds), which is close to the size of
// the cache plus a part that does not change during a fit (clean file-backed
// pages of R and its libraries). It returns the cache only when the gap
// exceeds its baseline, the smallest gap seen since the last release, by
// kAllocatorReleaseExcessBytes. A release frees no live allocation, so it
// cannot change any result; it only lets the next large allocations take fresh
// pages, which costs about 40 microseconds per MB released. Small fits never
// accumulate that much and never release. SSNAL_MALLOC_RELEASE=0 switches the
// release off; it is read only when the threshold is crossed.
//
// The two system calls live in src/alloc_release.cpp, which includes the
// macOS headers without R's (their TRUE and FALSE macros break R's Rboolean).

#include <atomic>
#include <cstdlib>

namespace sparsenal {

namespace alloc_os {
// Resident size minus footprint in bytes, or -1 where it is not available.
long long cached_excess_bytes();
// Return the allocator's cache of freed blocks to the system (macOS only).
void release_cache();
}  // namespace alloc_os

constexpr long long kAllocatorReleaseExcessBytes = 128LL * 1024 * 1024;   // 128 MB

inline bool allocator_release_enabled() {
  const char* e = std::getenv("SSNAL_MALLOC_RELEASE");
  return !(e && e[0] == '0');
}

// Smallest gap seen since the last release (-1 before the first reading),
// and the number of releases; process-wide, since the threads of
// cross-validation share the allocator.
inline std::atomic<long long>& allocator_excess_baseline() {
  static std::atomic<long long> baseline{-1};
  return baseline;
}
inline std::atomic<long>& allocator_release_count() {
  static std::atomic<long> count{0};
  return count;
}

inline void release_allocator_cache() {
  const long long gap = alloc_os::cached_excess_bytes();
  if (gap < 0) return;
  std::atomic<long long>& baseline = allocator_excess_baseline();
  const long long base = baseline.load(std::memory_order_relaxed);
  if (base < 0 || gap < base) { baseline.store(gap, std::memory_order_relaxed); return; }
  if (gap - base < kAllocatorReleaseExcessBytes) return;
  if (!allocator_release_enabled()) return;
  alloc_os::release_cache();
  allocator_release_count().fetch_add(1, std::memory_order_relaxed);
  // What remains is the new baseline, so a gap that does not come from the
  // cache is not released again and again.
  baseline.store(alloc_os::cached_excess_bytes(), std::memory_order_relaxed);
}

// Checks the cache when it goes out of scope: for steps that allocate large
// temporaries outside a path point, such as a certificate's points and polish.
struct AllocatorReleaseOnExit {
  AllocatorReleaseOnExit() = default;
  AllocatorReleaseOnExit(const AllocatorReleaseOnExit&) = delete;
  AllocatorReleaseOnExit& operator=(const AllocatorReleaseOnExit&) = delete;
  ~AllocatorReleaseOnExit() { release_allocator_cache(); }
};

}  // namespace sparsenal

#endif  // SPARSENAL_ALLOC_RELEASE_H
