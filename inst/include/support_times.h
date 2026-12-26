#ifndef SPARSENAL_SUPPORT_TIMES_H
#define SPARSENAL_SUPPORT_TIMES_H
// A x for a coefficient vector x that is mostly zero. On a dense
// design (an Eigen matrix or a map of one) the product is accumulated over the
// nonzero columns of x only, O(n nnz(x)) instead of O(n p), when fewer than
// half the coefficients are nonzero; otherwise, and for every other design
// type, it is A * x. The stationarity residuals and the coefficient
// certificate form A x - b at every returned point of a path, where on a wide
// design x has a few dozen nonzeros among tens of thousands of columns.
// SSNAL_SUPPORT_TIMES=0 restores the full product (A/B).
#include "sparsenal_types.h"
#include <cstdlib>
#include <type_traits>

namespace sparsenal {

inline bool support_times_enabled() {
  const char* e = std::getenv("SSNAL_SUPPORT_TIMES");   // read per call (tests switch it)
  return !(e && e[0] == '0');
}

template <typename Design>
inline VectorXd support_times(const Design& A, const VectorXd& x) {
  if constexpr (std::is_base_of<Eigen::DenseBase<Design>, Design>::value) {
    if (support_times_enabled()) {
      int nz = 0;
      for (int j = 0; j < x.size(); ++j) nz += x(j) != 0.0;
      if (2 * nz < x.size()) {
        VectorXd out = VectorXd::Zero(A.rows());
        for (int j = 0; j < x.size(); ++j)
          if (x(j) != 0.0) out.noalias() += A.col(j) * x(j);
        return out;
      }
    }
    return A * x;
  } else {
    return A * x;
  }
}

}  // namespace sparsenal
#endif
