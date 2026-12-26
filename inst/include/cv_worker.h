#ifndef SPARSENAL_CV_WORKER_H
#define SPARSENAL_CV_WORKER_H

// Thread context for cross-validation folds solved on worker threads
// (src/utilities.cpp). R's API must not be called from those threads, so the
// two R calls an engine on that route can reach go through these wrappers. On
// a worker thread the interrupt check reads a cancel flag that the main
// thread sets when it sees a user interrupt (it polls every 100 ms while the
// workers run), and both a cancel and a failure throw a plain C++ exception,
// which the worker records. A failed fold is then solved again serially on
// the main thread, where the same failure raises the usual R error.

#include <Rcpp.h>
#include <atomic>
#include <stdexcept>

namespace sparsenal {

inline thread_local bool cv_worker_thread = false;
// Threads of the running CV batch (1 outside a batch); engines that size a
// cache by a memory budget divide it among them.
inline std::atomic<int> cv_worker_count{1};
// The cancel flag of the batch this worker serves (one flag per batch call,
// so a nested or concurrent batch cannot clear another's cancel).
inline thread_local const std::atomic<bool>* cv_cancel_flag = nullptr;

struct CvCancelled : std::runtime_error {
  CvCancelled() : std::runtime_error("interrupted") {}
};

inline void check_interrupt() {
  if (!cv_worker_thread) Rcpp::checkUserInterrupt();
  else if (cv_cancel_flag && cv_cancel_flag->load(std::memory_order_relaxed)) throw CvCancelled();
}

[[noreturn]] inline void engine_stop(const char* message) {
  if (cv_worker_thread) throw std::runtime_error(message);
  Rcpp::stop(message);
}

}  // namespace sparsenal

#endif  // SPARSENAL_CV_WORKER_H
