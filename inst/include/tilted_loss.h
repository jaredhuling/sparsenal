#ifndef SPARSENAL_TILTED_LOSS_H
#define SPARSENAL_TILTED_LOSS_H
// The loss l(X beta) + c'beta for cox_structured.h, written as a loss of the
// linear predictor of the design with the additional last row c'. The Hessian
// of the linear term is zero. Its factor B has the entry `e` in the last row
// instead, so that B'r = grad has a solution when c is not in the row space of
// X. The Newton steps then use the exact gradient and the Hessian plus
// e^2 c c', and e is chosen small relative to the Hessian (tilt_size).
#include "cox_loss.h"

namespace sparsenal {

template <class Base> constexpr auto constant_curvature(int) -> decltype(Base::kFixedHessian) { return Base::kFixedHessian; }
template <class Base> constexpr bool constant_curvature(long) { return false; }

template <class Base>
class TiltedLoss {
 public:
  using base_loss = Base;
  static constexpr bool kTilted = true, kFixedHessian = constant_curvature<Base>(0);
  TiltedLoss(const Base& base, double e) : base_(base), m_(base.n()), e_(e) {}
  int n() const { return m_ + 1; }
  int rows() const { return m_ + 1; }
  const Base& base() const { return base_; }
  // Both parts of the loss, not divided by the number of rows.
  double base_total(const VectorXd& eta) const { return m_ * base_.value(eta.head(m_)); }
  double value(const VectorXd& eta) const { return (base_total(eta) + eta(m_)) / (m_ + 1); }
  bool eval(const VectorXd& eta, CoxEval& out) {
    CoxEval part;
    const VectorXd head = eta.head(m_);
    out.valid = false;
    if (!base_.eval(head, part)) { out.value = part.value; return false; }
    out.value = (m_ * part.value + eta(m_)) / (m_ + 1);
    out.grad.resize(m_ + 1);
    out.grad.head(m_) = part.grad * ((double)m_ / (m_ + 1));
    out.grad(m_) = 1.0 / (m_ + 1);
    out.valid = out.grad.allFinite() && std::isfinite(out.value);
    return out.valid;
  }
  bool refresh_curvature(const VectorXd& eta) { return base_.refresh_curvature(VectorXd(eta.head(m_))); }
  template <class AT, class OutT>
  void weighted_design(const AT& A, OutT& out, bool exact) {
    const MatrixXd top = A.topRows(m_);
    MatrixXd part(m_, A.cols());
    base_.weighted_design(top, part, exact);
    out.topRows(m_) = part * std::sqrt((double)m_ / (m_ + 1));
    out.row(m_) = A.row(m_) * (e_ / std::sqrt((double)(m_ + 1)));
  }
  VectorXd apply(const VectorXd& u) const {
    VectorXd out(m_ + 1);
    out.head(m_) = base_.apply(VectorXd(u.head(m_)));
    out(m_) = e_ * u(m_);
    return out;
  }
  VectorXd apply_t(const VectorXd& r) const {
    VectorXd out(m_ + 1);
    out.head(m_) = base_.apply_t(VectorXd(r.head(m_)));
    out(m_) = e_ * r(m_);
    return out;
  }
  void solve_t(const VectorXd& g, VectorXd& r) const {
    VectorXd part;
    base_.solve_t(VectorXd(g.head(m_)), part);
    r.resize(m_ + 1);
    r.head(m_) = part;
    r(m_) = g(m_) / e_;
  }

 private:
  Base base_;
  int m_;
  double e_;
};

template <class Loss> constexpr auto tilted(int) -> decltype(Loss::kTilted) { return Loss::kTilted; }
template <class Loss> constexpr bool tilted(long) { return false; }

template <class Loss> struct BaseLoss { using type = Loss; };
template <class Base> struct BaseLoss<TiltedLoss<Base>> { using type = Base; };
template <class Loss> using base_loss_t = typename BaseLoss<Loss>::type;
template <class Loss>
const base_loss_t<Loss>& base_of(const Loss& loss) {
  if constexpr (tilted<Loss>(0)) return loss.base(); else return loss;
}

// The part of the loss that is bounded below by zero, not divided by n.
template <class Loss>
double loss_part(const Loss& loss, const VectorXd& eta) {
  if constexpr (tilted<Loss>(0)) return loss.base_total(eta); else return loss.n() * loss.value(eta);
}

// e with e^2 ||c||^2 equal to `share` times the mean curvature per coefficient.
template <class Base>
double tilt_size(Base base, const MatrixXd& X, const VectorXd& off, const VectorXd& c, double share) {
  const int n = X.rows(), p = X.cols();
  double h = 0.0;
  if (base.refresh_curvature(off)) {
    MatrixXd W(n, p);
    base.weighted_design(X, W, true);
    h = W.squaredNorm() * n / p;
  }
  const double cc = c.squaredNorm();
  return h > 0 && cc > 0 ? std::sqrt(share * h / cc) : 1.0;
}

}  // namespace sparsenal
#endif
