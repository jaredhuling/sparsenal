#ifndef SPARSENAL_MCP_DIRECT_H
#define SPARSENAL_MCP_DIRECT_H

#include "sparsenal_types.h"
#include "penalty_mcp.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace sparsenal {

// Experimental direct semismooth-Newton corrector for one MCP-penalized
// least-squares problem
//
//   min_x 0.5 ||A x - b||^2 + sum_j MCP(x_j; lambda, gamma).
//
// It solves the primal KKT equation directly, rather than placing another
// proximal-point / augmented-Lagrangian iteration around it.  With
// d = A^T b - Gx and z = x+d, the MCP regions are
//
//   B  = {|z| <= lambda},
//   A1 = {lambda < |z| < gamma*lambda},
//   A2 = {|z| >= gamma*lambda}.
//
// Holding the regions and signs fixed gives the reduced Newton equation
//
//   (G_AA - diag(1/gamma on A1)) x_A
//       = (A^T b)_A - lambda*sign(z_A1),   x_B = 0.
//
// This is the MCP specialization of Shi et al. (2020).  The method is LOCAL:
// the reduced matrix need not be positive definite on an arbitrary active set.
// This helper therefore rejects a correction sequence unless every reduced
// system has a scale-aware positive Cholesky pivot, the final full KKT residual
// reaches tolerance, and the ORIGINAL MCP objective does not exceed the warm
// start objective.  The path driver falls back to the retained SSNAL solver on
// any rejection.  No production route uses this helper unless the diagnostic
// environment switch in src/gaussian_paths.cpp is explicitly enabled.
struct McpDirectResult {
  VectorXd x;
  int iter = 0;
  double kkt = std::numeric_limits<double>::infinity();
  double objective = std::numeric_limits<double>::infinity();
  double initial_objective = std::numeric_limits<double>::infinity();
  double min_pivot = std::numeric_limits<double>::infinity();
  int max_active = 0;
  bool converged = false;
  bool curvature_failed = false;
  bool objective_failed = false;
  bool nonfinite_failed = false;
};

inline double mcp_objective_gram(const VectorXd& x, const MatrixXd& G,
                                 const VectorXd& Atb, double bb,
                                 double lambda, const MCPPenalty& pen) {
  double rss = x.dot(G * x) - 2.0 * x.dot(Atb) + bb;
  // A slightly negative value can arise only from cancellation in the Gram
  // identity.  Do not let that rounding artifact manufacture an objective
  // increase/rejection.
  if (rss < 0.0 && rss > -1e-10 * (1.0 + bb)) rss = 0.0;
  return 0.5 * rss + pen.value(x, lambda);
}

McpDirectResult mcp_direct_solve_one(
    const MatrixXd& G, const VectorXd& Atb, double bb, double lambda,
    VectorXd x, double tol, int max_iter, const MCPPenalty& pen);
#ifdef SPARSENAL_DEFINE_NEWTON
McpDirectResult mcp_direct_solve_one(
    const MatrixXd& G, const VectorXd& Atb, double bb, double lambda,
    VectorXd x, double tol, int max_iter, const MCPPenalty& pen) {
  McpDirectResult out;
  out.x = x;
  out.initial_objective = mcp_objective_gram(x, G, Atb, bb, lambda, pen);
  out.objective = out.initial_objective;
  out.kkt = pen.kkt_residual_gram(x, G, Atb, bb, lambda);
  if (!std::isfinite(out.initial_objective) || !std::isfinite(out.kkt)) {
    out.nonfinite_failed = true;
    return out;
  }
  if (out.kkt <= tol) {
    out.converged = true;
    return out;
  }

  const int p = x.size();
  const double knot = pen.gamma * lambda;
  for (int it = 0; it < max_iter; ++it) {
    diag_work(Work::direct_mcp_iterations); diag_algorithm(Algorithm::direct_mcp);
    VectorXd d = Atb - G * x;
    VectorXd z = x + d;
    std::vector<int> active;
    std::vector<char> curved;
    active.reserve(p);
    curved.reserve(p);
    for (int j = 0; j < p; ++j) {
      const double az = std::abs(z(j));
      if (az > lambda) {
        active.push_back(j);
        curved.push_back(az < knot ? 1 : 0);
      }
    }

    const int a = static_cast<int>(active.size());
    out.max_active = std::max(out.max_active, a);
    VectorXd candidate = VectorXd::Zero(p);
    if (a > 0) {
      MatrixXd H(a, a);
      VectorXd rhs(a);
      for (int col = 0; col < a; ++col) {
        const int jc = active[col];
        rhs(col) = Atb(jc);
        if (curved[col])
          rhs(col) -= lambda * (z(jc) >= 0.0 ? 1.0 : -1.0);
        for (int row = 0; row < a; ++row)
          H(row, col) = G(active[row], jc);
      }
      for (int j = 0; j < a; ++j)
        if (curved[j]) H(j, j) -= 1.0 / pen.gamma;

      Eigen::LLT<MatrixXd> llt;
      llt.compute(H);
      if (llt.info() != Eigen::Success) {
        out.curvature_failed = true;
        break;
      }
      MatrixXd L = llt.matrixL();
      const double min_l = L.diagonal().cwiseAbs().minCoeff();
      const double pivot = min_l * min_l;
      out.min_pivot = std::min(out.min_pivot, pivot);
      const double hscale = std::max(1.0, H.diagonal().cwiseAbs().maxCoeff());
      if (!std::isfinite(pivot) || pivot <= 1e-12 * hscale) {
        out.curvature_failed = true;
        break;
      }
      VectorXd xa = llt.solve(rhs);
      if (llt.info() != Eigen::Success || !xa.allFinite()) {
        out.nonfinite_failed = true;
        break;
      }
      for (int j = 0; j < a; ++j) candidate(active[j]) = xa(j);
    }

    if (!candidate.allFinite()) {
      out.nonfinite_failed = true;
      break;
    }
    x.swap(candidate);
    out.iter = it + 1;
    out.kkt = pen.kkt_residual_gram(x, G, Atb, bb, lambda);
    if (!std::isfinite(out.kkt)) {
      out.nonfinite_failed = true;
      break;
    }
    if (out.kkt <= tol) break;
  }

  out.x = x;
  out.objective = mcp_objective_gram(x, G, Atb, bb, lambda, pen);
  const double obj_allow = 1e-10 * (1.0 + std::abs(out.initial_objective));
  out.objective_failed = !std::isfinite(out.objective) ||
      out.objective > out.initial_objective + obj_allow;
  out.converged = !out.curvature_failed && !out.nonfinite_failed &&
      !out.objective_failed && out.kkt <= tol;
  return out;
}
#endif

}  // namespace sparsenal

#endif  // SPARSENAL_MCP_DIRECT_H
