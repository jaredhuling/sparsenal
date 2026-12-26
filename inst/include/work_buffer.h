#ifndef SPARSENAL_WORK_BUFFER_H
#define SPARSENAL_WORK_BUFFER_H

// Reusable storage for working matrices whose shape changes along a lambda
// path.
//
// Several solvers copy a set of design columns, A[, J], or a block of the Gram
// matrix, G[J, J], whenever the active set J changes. Held in a MatrixXd that is
// resized to each new |J|, every change frees one block and allocates another
// of a different size: on a Gaussian lasso path over a 5000 x 2000 design the
// engine's copy of A[, J] alone was allocated 166 times (6.6 GB in total, at
// most 76 MB live at once). WorkMatrix keeps one flat buffer per path instead
// and hands out contiguous column-major views of it (outer stride = rows,
// exactly the layout of a MatrixXd of that shape, so every product on a view
// runs the same Eigen kernels on the same values as on a MatrixXd). The buffer
// is reallocated only when a view does not fit, then with an eighth of slack
// in the growing dimension (bounded by the caller's largest possible shape),
// and it is never shrunk; a reallocation frees the old block before taking
// the new one and does not keep the contents, which every caller rewrites.
// A buffer belongs to one path, so the threads of cross-validation each hold
// their own.
//
// SSNAL_WORK_BUFFER=0 switches the path-level buffers off: each solve or
// certificate call then keeps its own buffer for its duration (an A/B and
// test switch). It is read once when a path or a certificate pass starts
// (work_buffer_enabled()), as chol_carry_enabled() is.

#include "sparsenal_types.h"
#include <algorithm>
#include <cstdlib>

namespace sparsenal {

inline bool work_buffer_enabled() {
  const char* e = std::getenv("SSNAL_WORK_BUFFER");
  return !(e && e[0] == '0');
}

class WorkMatrix {
 public:
  // A rows x cols view; cols_max (>= cols, or <= 0 for no bound) bounds the
  // column slack of a reallocation. The values are unspecified.
  Eigen::Map<MatrixXd> view(Eigen::Index rows, Eigen::Index cols,
                            Eigen::Index cols_max = 0) {
    const Eigen::Index need = rows * cols;
    if (need > buf_.size()) {
      Eigen::Index cap = std::max<Eigen::Index>(cols + cols / 8, 16);
      if (cols_max >= cols) cap = std::min(cap, cols_max);
      grow(rows * cap);
    }
    kernel_buffer(buf_.size());
    return Eigen::Map<MatrixXd>(buf_.data(), rows, cols);
  }
  // A k x k view; k_max bounds the slack as above.
  Eigen::Map<MatrixXd> square(Eigen::Index k, Eigen::Index k_max = 0) {
    if (k * k > buf_.size()) {
      Eigen::Index cap = std::max<Eigen::Index>(k + k / 8, 16);
      if (k_max >= k) cap = std::min(cap, k_max);
      grow(cap * cap);
    }
    kernel_buffer(buf_.size());
    return Eigen::Map<MatrixXd>(buf_.data(), k, k);
  }
  // Number of reallocations and the capacity in doubles (tests, diagnostics).
  long grows() const { return grows_; }
  Eigen::Index capacity() const { return buf_.size(); }

 private:
  void grow(Eigen::Index n) {
    buf_.resize(0);   // free the old block first: one block live at a time
    buf_.resize(n);
    ++grows_;
    diag_work(Work::work_buffer_grows);
  }
  VectorXd buf_;
  long grows_ = 0;
};

}  // namespace sparsenal

#endif  // SPARSENAL_WORK_BUFFER_H
