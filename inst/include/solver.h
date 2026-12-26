#ifndef SPARSENAL_SOLVER_H
#define SPARSENAL_SOLVER_H

#include "sparsenal_types.h"

namespace sparsenal {

// AJ is taken as a Ref so that a view of a path-level buffer (work_buffer.h)
// is read in place; a MatrixXd binds to it without a copy.
using ConstMatRef = Eigen::Ref<const MatrixXd>;

// Solve (I + sigma * AJ AJ^T) d = rhs  via Woodbury (reduced Cholesky):
// d = rhs - AJ * ((1/sigma) I + AJ^T AJ)^{-1} (AJ^T rhs)
inline VectorXd newton_solve_direct(const ConstMatRef& AJ, double sigma,
                                    const VectorXd& rhs) {
  const int k = AJ.cols();
  if (k == 0) return rhs;
  VectorXd AJtg = AJ.transpose() * rhs;            // k
  MatrixXd M = AJ.transpose() * AJ;                // k x k
  M.diagonal().array() += 1.0 / sigma;
  VectorXd w = M.llt().solve(AJtg);
  return rhs - AJ * w;
}

// Matrix-free CG on V = I + sigma AJ AJ^T.
VectorXd newton_solve_cg(const ConstMatRef& AJ, double sigma,
                                const VectorXd& rhs, double tol = 1e-10,
                                int maxit = 1000);
#ifdef SPARSENAL_DEFINE_NEWTON
VectorXd newton_solve_cg(const ConstMatRef& AJ, double sigma,
                                const VectorXd& rhs, double tol,
                                int maxit) {
  auto applyV = [&](const VectorXd& v) {
    return (v + sigma * (AJ * (AJ.transpose() * v))).eval();
  };
  VectorXd x = VectorXd::Zero(rhs.size());
  VectorXd r = rhs - applyV(x), p = r;
  double rs = r.squaredNorm();
  if (std::sqrt(rs) < tol) return x;
  for (int i = 0; i < maxit; ++i) {
    diag_work(Work::cg_iterations);
    VectorXd Ap = applyV(p);
    double alpha = rs / p.dot(Ap);
    x += alpha * p;
    r -= alpha * Ap;
    double rs_new = r.squaredNorm();
    if (std::sqrt(rs_new) < tol) break;
    p = r + (rs_new / rs) * p;
    rs = rs_new;
  }
  return x;
}
#endif

// solver_code: 0 = auto, 1 = direct, 2 = cg.
inline VectorXd newton_solve(int solver_code, const ConstMatRef& AJ, double sigma,
                             const VectorXd& rhs, int switch_dim = 1000) {
  if (solver_code == 2) return newton_solve_cg(AJ, sigma, rhs);
  if (solver_code == 1) return newton_solve_direct(AJ, sigma, rhs);
  return (AJ.cols() <= switch_dim) ? newton_solve_direct(AJ, sigma, rhs)
                                   : newton_solve_cg(AJ, sigma, rhs);
}

}  // namespace sparsenal

#endif  // SPARSENAL_SOLVER_H
