#ifndef SPARSENAL_GENLASSO_REDUCE_H
#define SPARSENAL_GENLASSO_REDUCE_H

#include "sparsenal_types.h"   // brings in Eigen typedefs + RcppEigen
#include "null_basis.h"
#include "sparse_design.h"
#include <Eigen/SparseCore>
#include <vector>

namespace sparsenal {

// ---------------------------------------------------------------------------
// genlasso_reduce(A, D, I, force_mode)
//
// Reduced operator for the Adaptive Sieving solver of the generalized lasso
//   min_beta  1/2 ||A beta - b||^2 + lambda ||D beta||_1.
//
// Given a working set I of ACTIVE D-rows (rows allowed to be nonzero in
// D beta), we hard-constrain the inactive rows (D beta)_{Ic} = 0 by writing
// beta = N gamma, where N spans null(D_{Ic}). The reduced problem
//   min_gamma 1/2 ||(A N) gamma - b||^2 + lambda ||(D_I N) gamma||_1
// is itself a smaller generalized lasso.
//
// Returns N (p x k), AN = A N (n x k dense), and DIN = D_I N (|I| x k sparse).
// ---------------------------------------------------------------------------

struct GenlassoReduced {
  Eigen::SparseMatrix<double> N;     // p x k, null basis of D[Ic,]
  Eigen::MatrixXd            AN;     // n x k = A * N (dense; A is dense)
  Eigen::SparseMatrix<double> DIN;   // |I| x k = D[I,] * N
};

namespace detail {

// Build the submatrix of M consisting of the rows in `rows` (in the given
// order), via triplets. Iterates M column-major and keeps entries whose row is
// in `rows`, remapping to the new (compacted) row index using an old->new map
// of size M.rows() (value -1 for dropped rows).
inline Eigen::SparseMatrix<double> rowSubset(
    const Eigen::SparseMatrix<double>& M, const std::vector<int>& rows) {
  const int m = static_cast<int>(M.rows());
  const int p = static_cast<int>(M.cols());
  std::vector<int> old2new(m, -1);
  for (int r = 0; r < static_cast<int>(rows.size()); ++r) old2new[rows[r]] = r;

  std::vector<Eigen::Triplet<double>> trips;
  trips.reserve(static_cast<size_t>(M.nonZeros()));
  for (int c = 0; c < M.outerSize(); ++c) {
    for (Eigen::SparseMatrix<double>::InnerIterator it(M, c); it; ++it) {
      int nr = old2new[static_cast<int>(it.row())];
      if (nr >= 0) trips.emplace_back(nr, c, it.value());
    }
  }
  Eigen::SparseMatrix<double> S(static_cast<int>(rows.size()), p);
  S.setFromTriplets(trips.begin(), trips.end());
  S.makeCompressed();
  return S;
}

}  // namespace detail

template <typename Design>
inline GenlassoReduced genlasso_reduce(const Design& A,
                                       const Eigen::SparseMatrix<double>& D,
                                       const std::vector<int>& I,
                                       int force_mode = 0) {
  const int m = static_cast<int>(D.rows());
  const int p = static_cast<int>(D.cols());

  // Build Ic = sorted complement of I in 0..m-1. I is assumed sorted ascending.
  std::vector<char> inI(m, 0);
  for (int r : I) inI[r] = 1;
  std::vector<int> Ic;
  Ic.reserve(m - static_cast<int>(I.size()));
  for (int r = 0; r < m; ++r) if (!inI[r]) Ic.push_back(r);

  GenlassoReduced out;

  // N = null_basis(D[Ic,]). When Ic is empty there are no constraints, so the
  // null space is all of R^p (k = p). SparseQR of a p x 0 matrix is unreliable,
  // so special-case it to the p x p identity.
  if (Ic.empty()) {
    Eigen::SparseMatrix<double> Id(p, p);
    Id.setIdentity();
    out.N = Id;
  } else {
    Eigen::SparseMatrix<double> Dic = detail::rowSubset(D, Ic);
    out.N = null_basis(Dic, force_mode);
  }

  // AN = A * N (dense).
  if constexpr (std::is_same<Design,SparseAffineDesign>::value) {
    out.AN.resize(A.rows(),out.N.cols());
    for (int j=0;j<out.N.cols();++j) {
      VectorXd b=VectorXd(out.N.col(j));
      out.AN.col(j)=A*b;
    }
  } else if (out.N.nonZeros() <= p) {
    // Component indicators sum design columns, including singleton
    // components. Avoid expanding the basis into a dense p by k matrix.
    out.AN = A * out.N;
  } else out.AN=A*Eigen::MatrixXd(out.N);

  // DIN = D[I,] * N (sparse). When I is empty, DI is 0 x p and DIN is 0 x k.
  Eigen::SparseMatrix<double> DI = detail::rowSubset(D, I);
  out.DIN = pruned_product(DI, out.N);
  out.DIN.makeCompressed();

  return out;
}

}  // namespace sparsenal

#endif  // SPARSENAL_GENLASSO_REDUCE_H
