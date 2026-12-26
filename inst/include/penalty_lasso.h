#ifndef SPARSENAL_PENALTY_LASSO_H
#define SPARSENAL_PENALTY_LASSO_H

#include "sparsenal_types.h"
#include "support_times.h"
#include <limits>

namespace sparsenal {

// Lasso (L1) penalty policy: prox, active set, value, KKT residual.
struct LassoPenalty {
  static constexpr bool is_one_homogeneous() { return true; }
  // Optional per-coordinate penalty.factor (glmnet-style). Empty (default) =
  // scalar threshold everywhere (byte-identical to the pre-pf code); when
  // non-empty, length p, the threshold on coordinate j is t * pf(j).
  VectorXd pf;

  // The lasso prox is piecewise-linear with unit slope on the active set, so its
  // generalized Jacobian V_J is the identity -> the engine can skip the column
  // scaling AJ*sqrt(vj) entirely (zero allocation, bit-identical). Non-convex
  // penalties (MCP/SSL) with a non-trivial diagonal override this to false.
  static constexpr bool jac_is_identity() { return true; }

  // GLM inner-solve sigma scaling. The lasso prox step is calibrated against the
  // per-rung lambda (continuation), so the inner ALM sigma does NOT need to be
  // rescaled by the IRLS weight magnitude. SSL (fixed-scale prox) overrides true.
  static constexpr bool needs_weighted_sigma() { return false; }
  static constexpr bool prefer_tall_gram_atd() { return false; }
  static constexpr bool prefer_gram_ajtrhs() { return false; }
  static constexpr int line_search_max_trials() { return 30; }

  // proximal map of t * ||.||_1 = soft-threshold at t. sigma is accepted for
  // signature parity with penalties whose prox factor depends on it (lasso
  // ignores it).
  VectorXd prox(const VectorXd& v, double t, double sigma) const {
    (void)sigma;
    return pf.size() ? soft_threshold(v, t * pf) : soft_threshold(v, t);
  }

  // active set = support of the generalized Jacobian of the prox
  Eigen::Array<bool, Eigen::Dynamic, 1> active(const VectorXd& v, double t, double = 0.0) const {
    if (pf.size()) return (v.array().abs() > (t * pf).array()).eval();
    return (v.array().abs() > t).eval();
  }

  double value(const VectorXd& x, double lambda) const {
    if (pf.size() && !pf.allFinite()) {
      // Infinite factors impose an excluded coordinate. Its contribution is
      // zero at x_j=0, rather than the IEEE NaN from infinity times zero.
      double value = 0.0;
      for (int j = 0; j < x.size(); ++j) {
        if (std::isinf(pf(j))) {
          if (x(j) != 0.0) return std::numeric_limits<double>::infinity();
        } else value += pf(j) * std::abs(x(j));
      }
      return lambda * value;
    }
    return pf.size() ? lambda * (pf.array() * x.array().abs()).sum()
                     : lambda * x.array().abs().sum();
  }

  // Diagonal of the prox's generalized Jacobian on the ACTIVE set, in active
  // order. Lasso active prox is x = v -/+ t (slope 1) -> Jacobian 1 everywhere.
  // t = sigma*lambda; sigma passed for penalties whose factor depends on it.
  VectorXd jac_active(const VectorXd& arg,
                      const Eigen::Array<bool,Eigen::Dynamic,1>& act,
                      double t, double sigma) const {
    (void)arg; (void)t; (void)sigma;
    int k = 0; for (int i = 0; i < act.size(); ++i) k += act(i) ? 1 : 0;
    return VectorXd::Ones(k);
  }
  // Active prox VALUE in active order. Lasso: v -/+ t.
  VectorXd prox_active(const VectorXd& arg,
                       const Eigen::Array<bool,Eigen::Dynamic,1>& act,
                       double t, double sigma) const {
    (void)sigma;
    int k = 0; for (int i = 0; i < act.size(); ++i) k += act(i) ? 1 : 0;
    VectorXd out(k);
    for (int i = 0, c = 0; i < act.size(); ++i) if (act(i)) {
      double ti = pf.size() ? t * pf(i) : t;
      double v = arg(i); out(c++) = v > 0.0 ? v - ti : v + ti;
    }
    return out;
  }

  // Same residual as kkt_residual, but from a PRECOMPUTED resid = A x - b and
  // grad = A^T resid. Callers that already hold both (e.g. a path driver that
  // formed the residual to compute the deviance) use this to avoid recomputing
  // the matvecs -- and, because it never names a MatrixXd, to avoid forcing a
  // materialized copy of a mapped design matrix.
  double kkt_residual_pre(const VectorXd& x, const VectorXd& grad,
                          const VectorXd& resid, double lambda) const {
    return kkt_residual_rnorm(x, grad, resid.norm(), lambda);
  }

  // The same residual from ||A x - b|| alone (the Gram certificate of
  // lasso_certificate.h forms ||A x - b||^2 without the residual vector).
  double kkt_residual_rnorm(const VectorXd& x, const VectorXd& grad,
                            double resid_norm, double lambda) const {
    VectorXd map = x - (pf.size() ? soft_threshold(x - grad, lambda * pf)
                                  : soft_threshold(x - grad, lambda));
    return map.norm() / (1.0 + x.norm() + resid_norm);
  }

  // R = ||x - soft(x - A^T(Ax-b), lambda)|| / (1 + ||x|| + ||Ax-b||)
  template <typename Design>
  double kkt_residual(const VectorXd& x, const Design& A,
                      const VectorXd& b, double lambda) const {
    VectorXd resid = support_times(A, x) - b;
    VectorXd grad = A.transpose() * resid;
    return kkt_residual_pre(x, grad, resid, lambda);
  }

  // Same residual computed through a precomputed Gram G = A^T A, Atb = A^T b,
  // bb = ||b||^2: A^T(Ax-b) = Gx - Atb with Gx summed over only the nonzero
  // columns of x, so the cost is O(p * nnz(x)) instead of O(n p). On the
  // sparse-to-mid path (nnz << n) this is the dominant saving for wide problems.
  double kkt_residual_gram(const VectorXd& x, const MatrixXd& G,
                           const VectorXd& Atb, double bb, double lambda) const {
    const int p = G.cols();
    VectorXd Gx = VectorXd::Zero(p);
    for (int i = 0; i < p; ++i)
      if (x(i) != 0.0) Gx.noalias() += G.col(i) * x(i);
    VectorXd grad = Gx - Atb;
    VectorXd map = x - (pf.size() ? soft_threshold(x - grad, lambda * pf)
                                  : soft_threshold(x - grad, lambda));
    double axmb2 = x.dot(Gx) - 2.0 * x.dot(Atb) + bb;
    if (axmb2 < 0.0) axmb2 = 0.0;
    return map.norm() / (1.0 + x.norm() + std::sqrt(axmb2));
  }
};

}  // namespace sparsenal

#endif  // SPARSENAL_PENALTY_LASSO_H
