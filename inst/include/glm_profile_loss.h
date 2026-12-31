#ifndef SPARSENAL_GLM_PROFILE_LOSS_H
#define SPARSENAL_GLM_PROFILE_LOSS_H
// Logistic and Poisson losses with the intercept minimized out, as losses in
// the linear predictor for cox_structured.h:
//   l(eta) = min_a sum_i w_i f(y_i, eta_i + a) - c_sat,
// with c_sat the loss of a saturated fit, so that l is convex with infimum 0
// (half the deviance). At the minimizing a, with mu the fitted means,
//   grad l = w (mu - y), which sums to zero, and
//   Hessian = V - V 1 1'V / 1'V1 = B'B,  B u = V^{1/2} (u - mean_V(u)),
// V = diag(w mu') . The interface is that of CoxLoss (values and gradients are
// divided by n), without its sorting.
#include "cox_loss.h"

namespace sparsenal {

class GlmProfileLoss {
 public:
  GlmProfileLoss(const VectorXd& y, const VectorXd& w, bool binomial)
      : n_((int)y.size()), y_(y), w_(w), bin_(binomial) {}
  int n() const { return n_; }
  int rows() const { return n_; }

  // The minimizing intercept. The logistic equation is solved by Newton steps
  // kept between bounds on the root.
  double intercept(const VectorXd& eta) const {
    const double wy = w_.dot(y_);
    if (!bin_) {
      const double top = eta.maxCoeff();
      return std::log(wy) - top - std::log(w_.dot(VectorXd((eta.array() - top).exp())));
    }
    const double total = w_.sum(), base = std::log(wy / (total - wy));
    double lo = base - eta.maxCoeff(), hi = base - eta.minCoeff();
    double a = std::min(hi, std::max(lo, a_));
    for (int it = 0; it < 100; ++it) {
      double g = 0.0, h = 0.0;
      for (int i = 0; i < n_; ++i) {
        const double mu = 1.0 / (1.0 + std::exp(-(eta(i) + a)));
        g += w_(i) * (mu - y_(i)); h += w_(i) * mu * (1.0 - mu);
      }
      if (g > 0) hi = a; else lo = a;
      double next = h > 0 ? a - g / h : 0.5 * (lo + hi);
      if (!(next >= lo && next <= hi)) next = 0.5 * (lo + hi);
      const double move = std::abs(next - a);
      a = next;
      if (move <= 1e-15 * (1.0 + std::abs(a)) || std::abs(g) <= 1e-15 * total) break;
    }
    return a_ = a;
  }

  bool eval(const VectorXd& eta, CoxEval& out) {
    out.valid = false;
    out.value = value(eta);
    if (!std::isfinite(out.value)) return false;
    const VectorXd mu = mean(eta, a_);
    out.grad = w_.cwiseProduct(mu - y_);
    out.grad.array() -= out.grad.sum() / n_;     // rounding only
    out.grad /= (double)n_;
    out.valid = out.grad.allFinite();
    return out.valid;
  }
  double value(const VectorXd& eta) const {
    const double bad = std::numeric_limits<double>::infinity();
    if (!eta.allFinite()) return bad;
    a_ = intercept(eta);
    if (!std::isfinite(a_)) return bad;
    double f = 0.0;
    for (int i = 0; i < n_; ++i) {
      const double e = eta(i) + a_, y = y_(i);
      if (bin_) {                                 // y in [0, 1]
        double t = 0.0;
        if (y > 0) t += y * (log1pexp(-e) + std::log(y));
        if (y < 1) t += (1 - y) * (log1pexp(e) + std::log1p(-y));
        f += w_(i) * t;
      } else if (y > 0) {
        const double d = e - std::log(y);
        f += w_(i) * y * (std::expm1(d) - d);
      } else f += w_(i) * std::exp(e);
    }
    f /= n_;
    return std::isfinite(f) ? std::max(0.0, f) : bad;
  }

  bool refresh_curvature(const VectorXd& eta) {
    if (!eta.allFinite()) return false;
    const double a = intercept(eta);
    const VectorXd mu = mean(eta, a);
    v_ = w_.cwiseProduct(bin_ ? VectorXd(mu.array() * (1.0 - mu.array())) : mu);
    const double top = v_.maxCoeff();
    if (!v_.allFinite() || !(top > 0)) return false;
    v_ = v_.cwiseMax(1e-10 * top);
    s_ = v_.cwiseSqrt();
    total_ = v_.sum();
    return true;
  }
  const VectorXd& curvature_weights() const { return v_; }
  template <class AT, class OutT>
  void weighted_design(const AT& A, OutT& out, bool) {
    const double rn = 1.0 / std::sqrt((double)n_);
    for (int j = 0; j < (int)A.cols(); ++j) {
      const double m = v_.dot(A.col(j)) / total_;
      out.col(j) = rn * s_.cwiseProduct(VectorXd(A.col(j).array() - m));
    }
  }
  VectorXd apply(const VectorXd& u) const {
    return s_.cwiseProduct(VectorXd(u.array() - v_.dot(u) / total_));
  }
  VectorXd apply_t(const VectorXd& r) const {
    return s_.cwiseProduct(r) - (s_.dot(r) / total_) * v_;
  }
  // B'r = g for a vector g that sums to zero.
  void solve_t(const VectorXd& g, VectorXd& r) const { r = g.cwiseQuotient(s_); }

 private:
  static double log1pexp(double t) { return t > 0 ? t + std::log1p(std::exp(-t)) : std::log1p(std::exp(t)); }
  VectorXd mean(const VectorXd& eta, double a) const {
    if (bin_) return (1.0 + (-(eta.array() + a)).exp()).inverse();
    return (eta.array() + a).exp();
  }
  int n_;
  VectorXd y_, w_, v_, s_;
  bool bin_;
  double total_ = 1.0;
  mutable double a_ = 0.0;                        // the last intercept
};

}  // namespace sparsenal
#endif
