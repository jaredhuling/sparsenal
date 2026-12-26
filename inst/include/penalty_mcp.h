#ifndef SPARSENAL_PENALTY_MCP_H
#define SPARSENAL_PENALTY_MCP_H

#include "sparsenal_types.h"
#include "support_times.h"

namespace sparsenal {

// MCP (minimax concave penalty) policy: prox, active set, value, KKT residual.
// p_{lambda,gamma}(z) = lambda|z| - z^2/(2 gamma) for |z| <= gamma*lambda,
//                       gamma*lambda^2/2          for |z| >  gamma*lambda.
// Concavity -1/gamma, gamma > 0 (gamma <= 1 only on the coordinate-descent
// routes). The prox (firm-threshold) is well defined for sigma < gamma.
struct MCPPenalty {
  static constexpr bool is_one_homogeneous() { return false; }
  double gamma;  // concavity parameter (gamma > 0)
  // Per-coordinate penalty factors (penalty.factor): coordinate i carries
  // MCP(|x_i|; lambda pf(i), gamma) (the ncvreg convention). Empty means 1
  // everywhere (the historical code). Vector methods index the full vector.
  VectorXd pf;
  double fac(int i) const { return pf.size() ? pf(i) : 1.0; }

  // Unlike the lasso, the MCP prox has slope 1/(1 - sigma/gamma) != 1 on the
  // firm-threshold region, so its generalized Jacobian is a non-trivial
  // diagonal: the engine must apply the column scaling AJ*sqrt(vj).
  static constexpr bool jac_is_identity() { return false; }

  // MCP, like the lasso, is driven by a per-rung lambda (continuation) and a
  // gamma-tied sigma cap, so the inner ALM sigma is NOT rescaled by the IRLS
  // weight magnitude (only SSL needs that).
  static constexpr bool needs_weighted_sigma() { return false; }
  // MCP's long inner solves amortize the Gram-column A^T d identity on clearly
  // tall reduced working sets. Square problems keep the denser, more accurate
  // direct matvec route (the measured crossover is n > 2|W|).
  static constexpr bool prefer_tall_gram_atd() { return true; }
  static constexpr bool prefer_gram_ajtrhs() { return true; }
  // After 12 failed halvings, skip the 18 numerically futile merit evaluations
  // but still apply exactly the historical 2^-30 fallback step.
  static constexpr int line_search_max_trials() { return 12; }

  // proximal map of sigma * p_{lambda,gamma} at v, with t = sigma*lambda.
  // Recover lambda = t/sigma so the upper knot is gamma*lambda = gamma*t/sigma.
  // Three-region firm-threshold applied elementwise:
  //   |v| <= t           -> 0
  //   t < |v| <= gamma*l -> sign(v)*(|v|-t)/(1 - sigma/gamma)
  //   |v| > gamma*l      -> v
  VectorXd prox(const VectorXd& v, double t, double sigma) const {
    const int p = v.size();
    const double slope = 1.0 / (1.0 - sigma / gamma);
    VectorXd out(p);
    for (int i = 0; i < p; ++i) {
      const double ti = t * fac(i), knot = gamma * ti / sigma;   // gamma*lambda_i
      const double a = v(i), aa = std::abs(a);
      if (aa <= ti) out(i) = 0.0;
      else if (aa <= knot) out(i) = (a > 0.0 ? 1.0 : -1.0) * (aa - ti) * slope;
      else out(i) = a;
    }
    return out;
  }

  // active set = support of the generalized Jacobian of the prox. The prox is
  // exactly 0 on |v| <= t, so the support predicate matches the lasso.
  Eigen::Array<bool, Eigen::Dynamic, 1> active(const VectorXd& v, double t, double = 0.0) const {
    if (pf.size()) return v.array().abs() > t * pf.array();
    return v.array().abs() > t;
  }

  double value(const VectorXd& x, double lambda) const {
    double s = 0.0;
    for (int i = 0; i < x.size(); ++i) {
      const double li = lambda * fac(i);
      const double z = std::abs(x(i));
      s += (z <= gamma * li) ? (li * z - z * z / (2.0 * gamma)) : gamma * li * li / 2.0;
    }
    return s;
  }

  // Diagonal of the prox's generalized Jacobian on the ACTIVE set, in active
  // order. t = sigma*lambda; the upper knot is gamma*lambda = gamma*t/sigma.
  //   t < |arg| <= knot -> 1/(1 - sigma/gamma)
  //   |arg| > knot      -> 1
  VectorXd jac_active(const VectorXd& arg,
                      const Eigen::Array<bool,Eigen::Dynamic,1>& act,
                      double t, double sigma) const {
    const double slope = 1.0 / (1.0 - sigma / gamma);
    int k = 0; for (int i = 0; i < act.size(); ++i) k += act(i) ? 1 : 0;
    VectorXd out(k);
    for (int i = 0, c = 0; i < act.size(); ++i) if (act(i)) {
      const double knot = gamma * t * fac(i) / sigma;
      out(c++) = (std::abs(arg(i)) <= knot) ? slope : 1.0;
    }
    return out;
  }

  // Active prox VALUE in active order (firm-threshold middle/upper branch).
  VectorXd prox_active(const VectorXd& arg,
                       const Eigen::Array<bool,Eigen::Dynamic,1>& act,
                       double t, double sigma) const {
    const double slope = 1.0 / (1.0 - sigma / gamma);
    int k = 0; for (int i = 0; i < act.size(); ++i) k += act(i) ? 1 : 0;
    VectorXd out(k);
    for (int i = 0, c = 0; i < act.size(); ++i) if (act(i)) {
      const double ti = t * fac(i), knot = gamma * ti / sigma;
      const double a = arg(i), aa = std::abs(a);
      out(c++) = (aa <= knot) ? ((a > 0.0 ? 1.0 : -1.0) * (aa - ti) * slope) : a;
    }
    return out;
  }

  // Stationarity map. Fixed points of x -> prox_s(x - s grad) are exactly the
  // MCP stationary points for every step s < gamma. For gamma > 1 the unit
  // step is used (the historical certificate, unchanged); for gamma <= 1 the
  // unit-step prox is undefined (slope 1/(1 - 1/gamma) <= 0), so s = gamma/2
  // and the map is divided by s to stay in gradient units.
  VectorXd stationarity_map(const VectorXd& x, const VectorXd& grad, double lambda) const {
    if (gamma > 1.0) return x - prox(VectorXd(x - grad), lambda, 1.0);
    const double s = 0.5 * gamma;
    return (x - prox(VectorXd(x - s * grad), s * lambda, s)) / s;
  }

  // Non-convex stationarity residual through stationarity_map (unit step when
  // gamma > 1): R = ||map|| / (1 + ||x|| + ||Ax-b||).
  template <typename Design>
  double kkt_residual(const VectorXd& x, const Design& A,
                      const Eigen::Ref<const VectorXd>& b, double lambda) const {
    VectorXd resid = support_times(A, x) - b;
    VectorXd grad = A.transpose() * resid;
    VectorXd map = stationarity_map(x, grad, lambda);
    return map.norm() / (1.0 + x.norm() + resid.norm());
  }

  // Same residual through a precomputed Gram G = A^T A, Atb = A^T b,
  // bb = ||b||^2: A^T(Ax-b) = Gx - Atb, ||Ax-b||^2 = x^T G x - 2 x^T Atb + bb
  // (clamped >= 0), mirroring LassoPenalty::kkt_residual_gram.
  double kkt_residual_gram(const VectorXd& x, const MatrixXd& G,
                           const VectorXd& Atb, double bb, double lambda) const {
    const int p = G.cols();
    VectorXd Gx = VectorXd::Zero(p);
    for (int i = 0; i < p; ++i)
      if (x(i) != 0.0) Gx.noalias() += G.col(i) * x(i);
    VectorXd grad = Gx - Atb;
    VectorXd map = stationarity_map(x, grad, lambda);
    double axmb2 = x.dot(Gx) - 2.0 * x.dot(Atb) + bb;
    if (axmb2 < 0.0) axmb2 = 0.0;
    return map.norm() / (1.0 + x.norm() + std::sqrt(axmb2));
  }
};

}  // namespace sparsenal

#endif  // SPARSENAL_PENALTY_MCP_H
