#ifndef SPARSENAL_TYPES_H
#define SPARSENAL_TYPES_H

#include "apple_products.h"
#include "solver_diagnostics.h"
#include <cstdlib>
#include <cstring>

namespace sparsenal {
using Eigen::MatrixXd;
using Eigen::VectorXd;
using Eigen::ArrayXd;

// Whether dense designs held in R memory are read in place rather than copied;
// SSNAL_CV_NATIVE_OVERHEAD=0 restores the copies. Read on the main
// thread, where the native jobs are built.
inline bool dense_design_map_enabled() {
  const char* e = std::getenv("SSNAL_CV_NATIVE_OVERHEAD");
  return !(e && std::strcmp(e, "0") == 0);
}

inline VectorXd soft_threshold(const VectorXd& v, double t) {
  return v.array().sign() * (v.array().abs() - t).max(0.0);
}

inline VectorXd soft_threshold(const VectorXd& v, const VectorXd& t) {
  return v.array().sign() * (v.array().abs() - t.array()).max(0.0);
}
// The lower triangle of M += alpha U U'. Eigen divides by the number of columns
// of U, an integer division by zero without columns, which ends R on x86.
template <class MatrixT, class Derived>
inline void add_gram(MatrixT& M, const Eigen::MatrixBase<Derived>& U, typename MatrixT::Scalar alpha = 1) {
  if (U.cols() > 0 && M.cols() > 0) M.template selfadjointView<Eigen::Lower>().rankUpdate(U, alpha);
}

// The sparse product A B without its zero entries. Eigen's pruned product reads
// an unset index when the product has no rows, which can end R.
template <class A, class B>
inline Eigen::SparseMatrix<double> pruned_product(const Eigen::SparseMatrixBase<A>& a, const Eigen::SparseMatrixBase<B>& b) {
  if (a.rows() == 0 || a.cols() == 0 || b.cols() == 0) return Eigen::SparseMatrix<double>(a.rows(), b.cols());
  return (a.derived() * b.derived()).pruned();
}

}  // namespace sparsenal

#endif  // SPARSENAL_TYPES_H
