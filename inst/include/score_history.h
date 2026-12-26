#ifndef SPARSENAL_SCORE_HISTORY_H
#define SPARSENAL_SCORE_HISTORY_H

// Bounds on the scores a_j'r of all predictors from those of a few earlier
// residuals. If r = sum_k c_k r_k + e and the a_j'r_k are known, then
//   |a_j'r - sum_k c_k a_j'r_k| <= ||a_j|| ||e||.
// c is the least squares solution, so that ||e|| is small. The bound holds for
// every c, so the normal equations are accurate enough.

#include "sparsenal_types.h"
#include <cmath>
#include <vector>

namespace sparsenal {

struct ScoreHistory {
  struct Known { VectorXd r, g; double error; };   // |g_j - a_j'r| <= ||a_j|| error
  std::vector<Known> known;                        // the latest is last
  static constexpr int cap = 4;

  Known& add(const VectorXd& r) {
    if ((int)known.size() == cap) known.erase(known.begin());
    known.push_back(Known{r, VectorXd(), 0.0});
    return known.back();
  }
  // at: the combination of the known scores. Returns the factor of ||a_j|| in
  // the bound, with the errors of the known scores and rounding.
  double combine(const VectorXd& r, VectorXd& at) const;
};
#ifdef SPARSENAL_DEFINE_CHOL
double ScoreHistory::combine(const VectorXd& r, VectorXd& at) const {
  const int m = (int)known.size() - 1; const Known& last = known.back();
  VectorXd e = r - last.r, c = VectorXd::Zero(m);
  if (m) {
    MatrixXd D(r.size(), m);
    for (int k = 0; k < m; ++k) D.col(k) = known[k].r - last.r;
    MatrixXd Q = D.transpose() * D;
    Q.diagonal() *= 1 + 1e-12;
    c = Q.ldlt().solve(D.transpose() * e);
    const VectorXd fitted = D * c;
    if (c.allFinite() && (e - fitted).squaredNorm() <= e.squaredNorm()) e -= fitted; else c.setZero();
  }
  at.noalias() = (1.0 - c.sum()) * last.g;
  for (int k = 0; k < m; ++k) at.noalias() += c(k) * known[k].g;
  double left = e.norm() + 1e-12 * r.norm() + std::abs(1.0 - c.sum()) * last.error;
  for (int k = 0; k < m; ++k) left += std::abs(c(k)) * known[k].error;
  return left;
}
#endif

}  // namespace sparsenal
#endif
