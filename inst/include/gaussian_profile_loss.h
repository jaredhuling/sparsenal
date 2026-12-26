#ifndef SPARSENAL_GAUSSIAN_PROFILE_LOSS_H
#define SPARSENAL_GAUSSIAN_PROFILE_LOSS_H
// The loss l(eta) = sum_i w_i (y_i - eta_i)^2 / 2, without an intercept, with
// the interface of CoxLoss (values and gradients are divided by n) for
// cox_structured.h. Its Hessian B'B, B = diag(w)^{1/2}, is constant.
#include "cox_loss.h"

namespace sparsenal {

class GaussianLoss {
 public:
  static constexpr bool kFixedHessian = true;
  GaussianLoss(const VectorXd& y, const VectorXd& w) : n_((int)y.size()), y_(y), w_(w), s_(w.cwiseSqrt()) {}
  int n() const { return n_; }
  int rows() const { return n_; }
  bool eval(const VectorXd& eta, CoxEval& out) {
    out.value = value(eta);
    out.valid = std::isfinite(out.value);
    if (out.valid) out.grad = w_.cwiseProduct(eta - y_) / (double)n_;
    return out.valid;
  }
  double value(const VectorXd& eta) const { return 0.5 * s_.cwiseProduct(eta - y_).squaredNorm() / n_; }
  bool refresh_curvature(const VectorXd& eta) { return eta.allFinite(); }
  template <class AT, class OutT>
  void weighted_design(const AT& A, OutT& out, bool) { out.noalias() = (s_ / std::sqrt((double)n_)).asDiagonal() * A; }
  VectorXd apply(const VectorXd& u) const { return s_.cwiseProduct(u); }
  VectorXd apply_t(const VectorXd& r) const { return s_.cwiseProduct(r); }
  void solve_t(const VectorXd& g, VectorXd& r) const { r = g.cwiseQuotient(s_); }

 private:
  int n_;
  VectorXd y_, w_, s_;
};

}  // namespace sparsenal
#endif
