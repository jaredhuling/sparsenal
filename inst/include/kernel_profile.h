#ifndef SPARSENAL_KERNEL_PROFILE_H
#define SPARSENAL_KERNEL_PROFILE_H
#include <Rcpp.h>
#include <array>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstdint>
namespace sparsenal {
enum class Kernel { product, transpose, column, column_dot, norm, gram,
  reweight, coordinate, sgl_system, sgl_empty_system, ssl_prox, ssl_theta, domain_prox,
  certificate, generalized_inner, factorization, factor_repair, linear_solve,
  ssnal_gram, likelihood, active_product, active_transpose, active_diagonal,
  centered_energy, centered_transpose, symbolic_analysis, count };
constexpr std::size_t kernel_count=static_cast<std::size_t>(Kernel::count);
#ifdef SPARSENAL_ENABLE_KERNEL_PROFILING
inline bool kernel_profile_on() {
  static const bool on=std::getenv("SSNAL_KERNEL_PROF")!=nullptr;
  return on;
}
inline double kernel_now() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
struct KernelFrame;
struct KernelProfileSession;
inline thread_local KernelProfileSession* kernel_session=nullptr;
inline thread_local KernelFrame* kernel_frame=nullptr;
struct KernelProfileSession {
  std::array<double,kernel_count> seconds{};
  std::array<std::uint64_t,kernel_count> calls{};
  std::uint64_t active_columns=0, largest_active_set=0, largest_matrix_bytes=0;
  bool owner=false;double start=0;
  KernelProfileSession() {
    owner=kernel_profile_on() && kernel_session==nullptr;
    if(owner){kernel_session=this;start=kernel_now();}
  }
  ~KernelProfileSession() {
    if(!owner)return;
    const double total=kernel_now()-start;
    static const char* names[]={"product","transpose","column","column_dot","norm","gram",
      "reweight","coordinate","sgl_system","sgl_empty_system","ssl_prox","ssl_theta","domain_prox",
      "certificate","generalized_inner","factorization","factor_repair","linear_solve",
      "ssnal_gram","likelihood","active_product","active_transpose","active_diagonal",
      "centered_energy","centered_transpose","symbolic_analysis"};
    static_assert(sizeof(names)/sizeof(*names)==kernel_count, "profile names");
    double accounted=0;
    REprintf("[KERNEL_PROFILE] total seconds=%.9f\n",total);
    for(std::size_t j=0;j<kernel_count;++j)if(calls[j]){
      accounted+=seconds[j];
      REprintf("[KERNEL_PROFILE] %s seconds=%.9f calls=%.0f\n",names[j],seconds[j],(double)calls[j]);
    }
    REprintf("[KERNEL_PROFILE] uninstrumented seconds=%.9f\n",std::max(0.0,total-accounted));
    REprintf("[KERNEL_WORK] product_columns=%.0f max_product_columns=%.0f largest_dense_buffer_bytes=%.0f\n",
             (double)active_columns,(double)largest_active_set,(double)largest_matrix_bytes);
    kernel_session=nullptr;
  }
};
// Count the requested columns, including diagonal requests and repetitions.
// The buffer metric records the largest instrumented dense work array.
inline void kernel_columns(std::uint64_t n) {
  if (kernel_session) {
    kernel_session->active_columns+=n;
    kernel_session->largest_active_set=std::max(kernel_session->largest_active_set,n);
  }
}
inline void kernel_buffer(std::uint64_t entries) {
  if (kernel_session)
    kernel_session->largest_matrix_bytes=std::max<std::uint64_t>(
        kernel_session->largest_matrix_bytes,entries*sizeof(double));
}
// Report exclusive wall time: nested scopes charge their parent only the
// elapsed child duration, so category totals are never added twice.
struct KernelFrame {
  KernelFrame* previous=nullptr;KernelProfileSession* session=nullptr;
  Kernel category;double start=0,children=0;
  explicit KernelFrame(Kernel category_):category(category_) {
    session=kernel_session;
    if(session){previous=kernel_frame;kernel_frame=this;start=kernel_now();}
  }
  ~KernelFrame() {
    if(!session)return;
    const double elapsed=kernel_now()-start;
    const auto j=static_cast<std::size_t>(category);
    session->seconds[j]+=std::max(0.0,elapsed-children);++session->calls[j];
    kernel_frame=previous;if(previous)previous->children+=elapsed;
  }
};
#else
// Default builds erase the optional timing scopes completely. Work/certificate
// diagnostics remain enabled through solver_diagnostics.h.
inline bool kernel_profile_on(){return false;}
struct KernelProfileSession {};
inline void kernel_columns(std::uint64_t) {}
inline void kernel_buffer(std::uint64_t) {}
struct KernelFrame { explicit KernelFrame(Kernel) {} };
#endif

// Dense LLT and LDLT workspaces. Count retries as separate numerical
// factorizations. Reusing an existing factor does not enter this scope.
template<class Factor, class Matrix>
inline void kernel_factorize(Factor& factor, const Matrix& matrix) {
  KernelFrame frame(Kernel::factorization);
  kernel_buffer(matrix.size());
  factor.compute(matrix);
}
} // namespace sparsenal
#endif
