#ifndef SPARSENAL_CONSISTENT_SOLVE_H
#define SPARSENAL_CONSISTENT_SOLVE_H
// Newton systems H d = g with H = M'WM and g in its range. Dependent columns of
// M make H singular, with a pivot at rounding level. Dividing by that pivot
// turns the rounding error of g into a large component of d that M maps to zero
// only up to rounding. The system is then solved with 1e-10 of the diagonal
// added and refined against H itself: the error in the range of H shrinks at
// each refinement by the ratio of the added term to the nonzero eigenvalues, and
// the component in the null space stays at the rounding error of g over 1e-10.
#include "sparsenal_types.h"
#include <Eigen/Cholesky>

namespace sparsenal {

// d from a factorization F of H, or false when a pivot is at rounding level.
inline bool regular_solve(const Eigen::LDLT<MatrixXd>& F, const VectorXd& g, VectorXd& d) {
  if (F.info() != Eigen::Success || !(F.vectorD().minCoeff() > 1e-12 * F.vectorD().maxCoeff())) return false;
  d = F.solve(g);
  return d.allFinite();
}

inline bool singular_solve(const MatrixXd& H, const VectorXd& g, VectorXd& d) {
  if (!H.allFinite() || !g.allFinite()) return false;
  // unit diagonal, so that columns of different scales are treated alike
  VectorXd s = H.diagonal();
  for (int i = 0; i < s.size(); ++i) s(i) = s(i) > 0.0 ? 1.0 / std::sqrt(s(i)) : 1.0;
  const MatrixXd K = s.asDiagonal() * H * s.asDiagonal();
  const VectorXd h = s.cwiseProduct(g);
  if (!regular_solve(Eigen::LDLT<MatrixXd>(K), h, d)) {
    MatrixXd R = K;
    R.diagonal().array() += 1e-10;
    const Eigen::LLT<MatrixXd> F(R);
    if (F.info() != Eigen::Success) return false;
    d = F.solve(h);
    for (int it = 0; it < 3; ++it) d += F.solve(VectorXd(h - K * d));
  }
  d = s.cwiseProduct(d).eval();
  return d.allFinite();
}

inline bool consistent_solve(const MatrixXd& H, const VectorXd& g, VectorXd& d) {
  return regular_solve(Eigen::LDLT<MatrixXd>(H), g, d) || singular_solve(H, g, d);
}

}  // namespace sparsenal
#endif
