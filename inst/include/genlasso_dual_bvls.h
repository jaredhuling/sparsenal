#ifndef SPARSENAL_GENLASSO_DUAL_BVLS_H
#define SPARSENAL_GENLASSO_DUAL_BVLS_H
// Exact refinement of a Gaussian generalized-lasso point through its dual, a
// bounded-variable least-squares problem.
//
// Primal: F(beta) = 1/2 ||b - A beta||^2 + sum_k w_k |(K beta)_k|, K = [I; D]
// with weights w = (gamma lam 1_p, lam 1_m) (gamma = 0: K = D, w = lam 1_m).
// For A of full column rank with A = Q R (R p x p upper triangular), the
// Lagrangian dual over |u_k| <= w_k is
//   g(u) = min_beta 1/2 ||b - A beta||^2 + u'K beta
//        = 1/2 ||b||^2 - 1/2 ||c - M u||^2,   c = R^{-T} A'b,  M = R^{-T} K',
// attained at R beta(u) = c - M u. Maximizing g over the box is the bounded
// least-squares problem min 1/2 ||M u - c||^2, |u| <= w, and at its solution
// beta(u*) is the primal optimum (strong duality; the primal is finite and
// the constraint set is a box). It is solved by the active-set method of Stark
// and Parker (1995, Computational Statistics 10, 129-141), which terminates
// finitely in exact arithmetic: variables are split into a free set, solved
// by unconstrained least squares, and a bound set; a free solution that
// leaves the box is pulled back along the segment to the first bound hit,
// and a bound variable whose gradient points into the box is freed. Free
// columns can be linearly dependent (the free duals of a graph with cycles),
// so each free solve is the minimum-norm step from the current point
// (complete orthogonal decomposition), which keeps the iterate feasible and
// leaves the dependent directions where they are.
//
// The result is used first as a dual certificate: any u in the box gives the
// lower bound g(u) <= F*, so F(beta) - g(u) bounds the excess objective of the
// returned beta itself, which is not changed. On badly conditioned designs the
// dual is accurate while the primal beta(u) = R^{-1}(c - M u) is not (it is
// amplified by cond(R)); beta(u) replaces the returned point only when the
// caller's certificate passes there or it lowers both the objective and the
// bound (R/genlasso-gap.R). Either way the estimator is the minimizer of the
// same convex objective.
#include "sparsenal_types.h"
#include <Eigen/QR>
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace sparsenal {

struct BvlsResult {
  VectorXd u;
  int iterations = 0;
  bool converged = false;
};

// min 1/2 ||M u - c||^2 subject to lo <= u <= hi, warm start u0 (clipped).
// `flops_left`, when given, is a work budget shared by the caller's calls:
// each free-set factorization is charged 4 rows |F| min(rows, |F|) flops
// (a complete orthogonal decomposition and two solves), and the solve
// stops (unconverged, with its current feasible point) once the budget is
// spent. Any feasible point is a valid dual, so stopping early only loosens
// the bound.
inline BvlsResult bvls_solve(const MatrixXd& M, const VectorXd& c, const VectorXd& lo,
                             const VectorXd& hi, const VectorXd& u0, int max_iter,
                             double* flops_left = nullptr) {
  const int q = (int)M.cols();
  BvlsResult out;
  // All MCP slopes may vanish. The dual is then the unique empty
  // vector and there is no gradient on which to take a maximum.
  if (q == 0) { out.converged = true; return out; }
  VectorXd u = u0.size() == q ? u0 : VectorXd::Zero(q);
  for (int i = 0; i < q; ++i) u(i) = std::min(std::max(u(i), lo(i)), hi(i));
  // state: 0 free, -1 at lo, +1 at hi
  std::vector<int> state(q, 0);
  for (int i = 0; i < q; ++i) {
    if (!(hi(i) > lo(i))) { state[i] = -1; u(i) = lo(i); }
    else if (u(i) <= lo(i)) state[i] = -1;
    else if (u(i) >= hi(i)) state[i] = 1;
  }
  const double cscale = std::max(1.0, (M.transpose() * c).cwiseAbs().maxCoeff());
  const double wtol = 64.0 * std::numeric_limits<double>::epsilon() * cscale;
  std::vector<char> blocked(q, 0);
  bool exhausted = false;
  VectorXd res = c - M * u;
  // Least squares on the free set from the current (feasible) point, with
  // the pull-back to the box; repeated until the free solution is inside.
  auto settle = [&]() -> bool {
    for (int inner = 0; inner <= q; ++inner) {
      std::vector<int> F;
      for (int i = 0; i < q; ++i) if (state[i] == 0) F.push_back(i);
      if (F.empty()) return true;
      if (flops_left) {
        const double rows = (double)M.rows(), cols = (double)F.size();
        const double cost = 4.0 * rows * cols * std::min(rows, cols);   // COD plus two solves
        if (*flops_left < cost) { exhausted = true; return false; }
        *flops_left -= cost;
      }
      MatrixXd MF(M.rows(), (int)F.size());
      for (int k = 0; k < (int)F.size(); ++k) MF.col(k) = M.col(F[k]);
      Eigen::CompleteOrthogonalDecomposition<MatrixXd> cod(MF);
      VectorXd d = cod.solve(res);                 // minimum-norm step
      if (!d.allFinite()) return false;
      // One step of iterative refinement: M_F is as badly conditioned as
      // R^{-T}, and the free gradient M_F'(res - M_F d) should vanish.
      { const VectorXd dd = cod.solve(VectorXd(res - MF * d)); if (dd.allFinite()) d += dd; }
      double alpha = 1.0; int hit = -1;
      for (int k = 0; k < (int)F.size(); ++k) {
        const int i = F[k]; const double t = u(i) + d(k);
        if (t > hi(i) && d(k) > 0.0) { const double a = (hi(i) - u(i)) / d(k); if (a < alpha) { alpha = a; hit = i; } }
        else if (t < lo(i) && d(k) < 0.0) { const double a = (lo(i) - u(i)) / d(k); if (a < alpha) { alpha = a; hit = i; } }
      }
      alpha = std::max(0.0, alpha);
      for (int k = 0; k < (int)F.size(); ++k) u(F[k]) += alpha * d(k);
      if (hit < 0) { res = c - M * u; return true; }
      // The blocking variable is set exactly to its bound; every free
      // variable at or beyond a bound after the step goes to it.
      for (int k = 0; k < (int)F.size(); ++k) if (F[k] == hit) u(hit) = d(k) > 0 ? hi(hit) : lo(hit);
      for (int k = 0; k < (int)F.size(); ++k) {
        const int i = F[k];
        if (u(i) >= hi(i)) { u(i) = hi(i); state[i] = 1; }
        else if (u(i) <= lo(i)) { u(i) = lo(i); state[i] = -1; }
      }
      res = c - M * u;
    }
    return false;
  };
  if (!settle()) { out.u = u; return out; }
  int it = 0;
  for (; it < max_iter; ++it) {
    if (flops_left) {                            // the gradient below: 2 rows q flops
      const double gcost = 2.0 * (double)M.rows() * (double)q;
      if (*flops_left < gcost) break;
      *flops_left -= gcost;
    }
    const VectorXd w = M.transpose() * res;      // minus the gradient of 1/2||Mu - c||^2
    int best = -1; double bw = wtol;
    for (int i = 0; i < q; ++i) {
      if (state[i] == 0 || blocked[i]) continue;
      const double gi = state[i] < 0 ? w(i) : -w(i);   // > 0: moving into the box lowers the objective
      if (gi > bw) { bw = gi; best = i; }
    }
    if (best < 0) {
      // Converged only if no blocked variable still violates its sign condition.
      bool any_blocked = false;
      for (int i = 0; i < q; ++i)
        if (state[i] != 0 && blocked[i] && (state[i] < 0 ? w(i) : -w(i)) > wtol) any_blocked = true;
      out.converged = !any_blocked;
      break;
    }
    const VectorXd u_prev = u; const std::vector<int> s_prev = state;
    state[best] = 0;
    if (!settle()) {
      u = u_prev; state = s_prev; res = c - M * u;
      if (exhausted) break;
      blocked[best] = 1; continue;
    }
    // A freed variable sent straight back to its bound by rounding would cycle.
    if (state[best] != 0 && std::abs(u(best) - u_prev(best)) == 0.0 &&
        (c - M * u).squaredNorm() >= (c - M * u_prev).squaredNorm()) {
      u = u_prev; state = s_prev; res = c - M * u; blocked[best] = 1; continue;
    }
    std::fill(blocked.begin(), blocked.end(), 0);
  }
  out.u = u; out.iterations = it;
  return out;
}

}  // namespace sparsenal
#endif
