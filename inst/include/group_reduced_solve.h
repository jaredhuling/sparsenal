#ifndef SPARSENAL_GROUP_REDUCED_SOLVE_H
#define SPARSENAL_GROUP_REDUCED_SOLVE_H
// Newton system of a group penalty on an active set larger than the sample.
//
//   (B'B + C) d = -g,   C = blockdiag(c_b (I - u_b u_b') + a_b u_b u_b'),
//
// with B n x k, u_b = x_b / ||x_b||, c_b the curvature of the penalty across
// the block and a_b the curvature along it. The coordinates with c_b > 0 that
// are orthogonal to u_b are eliminated (Woodbury identity), so the matrices
// factored have the size of the rows and of the number of blocks instead of k.
#include "sparsenal_types.h"
#include <algorithm>
#include <cmath>
#include <vector>

namespace sparsenal {

// Block: fields at (first column), k (size), r = ||x_b||, a, c. convex leaves
// out the negative curvatures. Returns false when the matrix is not positive
// definite.
template <typename Block>
inline bool reduced_group_solve(const MatrixXd& B, const std::vector<Block>& blocks, const VectorXd& x,
                                const VectorXd& g, bool convex, VectorXd& d) {
  const int k = (int)x.size(), n = (int)B.rows();
  auto pos = [&](double v) { return convex ? std::max(v, 0.0) : v; };
  const double top = B.colwise().squaredNorm().maxCoeff();
  // Coordinates in each block: the first along u, the others orthogonal to
  // it (a Householder reflection v with u -> -+e_1).
  MatrixXd Q = B;
  VectorXd h = -g, v = VectorXd::Zero(k), C(k);
  for (const Block& b : blocks) {
    C.segment(b.at, b.k).setConstant(pos(b.c));
    C(b.at) = pos(b.a);
    if (b.k == 1) continue;
    auto vb = v.segment(b.at, b.k);
    vb = x.segment(b.at, b.k) / b.r;
    vb(0) += vb(0) >= 0.0 ? 1.0 : -1.0;
    vb /= vb.norm();
    const VectorXd Qv = Q.middleCols(b.at, b.k) * vb;
    Q.middleCols(b.at, b.k).noalias() -= 2.0 * Qv * vb.transpose();
    h.segment(b.at, b.k) -= 2.0 * vb.dot(h.segment(b.at, b.k)) * vb;
  }
  std::vector<int> R, T;
  for (const Block& b : blocks)
    for (int c = b.at; c < b.at + b.k; ++c)
      (c > b.at && C(c) > 1e-8 * top ? T : R).push_back(c);
  const int nr = (int)R.size(), nt = (int)T.size();
  MatrixXd QT(n, nt), QR(n, nr);
  VectorXd ht(nt), hr(nr), si(nt);
  for (int c = 0; c < nt; ++c) { si(c) = 1.0 / std::sqrt(C(T[c])); QT.col(c) = Q.col(T[c]) * si(c); ht(c) = h(T[c]) * si(c); }
  for (int c = 0; c < nr; ++c) { QR.col(c) = Q.col(R[c]); hr(c) = h(R[c]); }
  MatrixXd M = MatrixXd::Identity(n, n);
  add_gram(M, QT);
  Eigen::LLT<MatrixXd> lm(M);
  if (lm.info() != Eigen::Success) return false;
  const VectorXd q = QT * ht;
  lm.matrixL().solveInPlace(QR);                 // L^{-1} R
  VectorXd lq = lm.matrixL().solve(q);
  MatrixXd Sc = MatrixXd::Zero(nr, nr);
  add_gram(Sc, QR.transpose());
  for (int c = 0; c < nr; ++c) Sc(c, c) += C(R[c]) + 1e-13 * std::max(1.0, top);
  Eigen::LLT<MatrixXd> ls(Sc);
  if (ls.info() != Eigen::Success) return false;
  const VectorXd yr = ls.solve(hr - QR.transpose() * lq);
  lq.noalias() += QR * yr;
  const VectorXd z = lm.matrixU().solve(lq);
  const VectorXd yt = si.cwiseProduct(ht - QT.transpose() * z);
  d.resize(k);
  for (int c = 0; c < nr; ++c) d(R[c]) = yr(c);
  for (int c = 0; c < nt; ++c) d(T[c]) = yt(c);
  for (const Block& b : blocks) if (b.k > 1) {
    const auto vb = v.segment(b.at, b.k);
    d.segment(b.at, b.k) -= 2.0 * vb.dot(d.segment(b.at, b.k)) * vb;
  }
  return true;
}

}  // namespace sparsenal
#endif
