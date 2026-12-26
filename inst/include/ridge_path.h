#ifndef SPARSENAL_RIDGE_PATH_H
#define SPARSENAL_RIDGE_PATH_H

// Paths of the lasso and the MCP with a ridge part (elastic net),
//   loss + sum_j {P(x_j; l_j) + tilt l_j x_j^2 / 2},   l_j = lambda pf_j,
// for the standardized design. Here lambda is the level of the first part, and
// tilt the ratio of the two: in terms of the arguments of sparsenal(),
// lambda = lambda_user (1 - ridge) and tilt = ridge / ((1 - ridge) u), u the
// standard deviation of a Gaussian response and 1 otherwise. The active-set
// solvers of the penalties without the ridge part are used
// (coordinate_block_path.h for the Gaussian likelihood, glm_active_newton.h
// for the logistic, and the Poisson and Gamma with log link). Every point has
// a stationarity residual and the relative gap of ridge_gap.h.

#include "coordinate_block_path.h"
#include "glm_active_newton.h"
#include "glm_lasso_certificate.h"
#include "path_stop.h"

namespace sparsenal {

struct RidgeGlmPath {
  MatrixXd beta; VectorXd a0, dev, kkt, gap; std::vector<int> steps;
  int nfit = 0;
};

// gamma: the parameter of the MCP, infinite for the lasso. x0, a: the start.
template <class Design>
RidgeGlmPath ridge_glm_path(const Design& A, const VectorXd& y, const VectorXd& pw, const VectorXd& off, int code,
                            const fglm::FamilyParams& par, const VectorXd& lambda, double tilt, double gamma,
                            const VectorXd& pf, double tol, PathStop& stop, const VectorXd& x0, double a) {
  const int n = A.rows(), p = A.cols(), nl = lambda.size();
  RidgeGlmPath out;
  out.beta = MatrixXd::Zero(p, nl); out.a0.resize(nl); out.dev.resize(nl); out.kkt.resize(nl); out.gap.resize(nl);
  out.steps.assign(nl, 0);
  GlmActiveNewton<Design> solver(A, y, pw, off, code, par, pf, gamma);
  solver.tilt = tilt;
  const auto start = [&](const VectorXd& b, double c) {
    const VectorXd eta = ((A * b + off).array() + c).matrix();
    Eigen::ArrayXd mu(n);
    fglm::linkinv(code, par, eta.array(), mu);
    Eigen::ArrayXd r = pw.array() * (mu - y.array()) / (double)n;
    if (code == fglm::FAM_GAMMA_LOG) r /= mu;
    solver.start(b, c, VectorXd(A.transpose() * VectorXd(r.matrix())));
  };
  const auto fenchel_young = [&](const VectorXd& eta, const VectorXd& mu, const VectorXd& u, double theta) {
    if (theta >= 1.0) return 0.0;
    GlmLassoEval e; e.eta = eta; e.mu = mu; e.u = u;
    const double v = code == fglm::FAM_GAMMA_LOG ? glm_lasso_fenchel_young(y, pw, code, par, e, theta, n)
                                                 : glm_canonical_fenchel_young(code, par, y, pw, e, theta, n);
    return v >= 0.0 ? v : std::numeric_limits<double>::infinity();
  };
  std::vector<char> seen(p, 0); int ever = 0;
  VectorXd b = x0;
  start(b, a);
  for (int k = 0; k < nl; ++k) {
    DiagnosticPoint diagnostic_point(k);
    const double lam = lambda(k);
    diag_algorithm(Algorithm::active_newton);
    if (!solver.solve(lam, k ? lambda(k - 1) : lam, tol, 100)) { out.steps[k] += solver.steps; solver.slow_descent(lam); }
    else out.steps[k] += solver.steps;
    auto c = solver.certify(lam, tol, fenchel_young);
    double fine = tol;
    for (int t = 0; t < 4 && !(c.kkt <= tol && c.gap <= tol); ++t) {
      if (!std::isfinite(c.kkt) || !std::isfinite(c.objective)) start(b, a);
      fine *= 0.01;
      if (!solver.solve(lam, lam, fine, 100)) solver.slow_descent(lam);
      out.steps[k] += solver.steps;
      c = solver.certify(lam, tol, fenchel_young);
    }
    if (std::isfinite(c.objective)) { solver.coefficients(b); a = solver.a0; }
    out.beta.col(k) = b; out.a0(k) = a; out.dev(k) = solver.dev; out.kkt(k) = c.kkt; out.gap(k) = c.gap;
    out.nfit = k + 1;
    for (int j = 0; j < p; ++j) if (b(j) != 0.0 && !seen[j]) { seen[j] = 1; ++ever; }
    if (stop.should_stop(c.df, ever, solver.dev, std::isfinite(c.gap))) break;
  }
  return out;
}

}  // namespace sparsenal
#endif
