#ifndef SPARSENAL_HUBER_SUPPORT_NEWTON_H
#define SPARSENAL_HUBER_SUPPORT_NEWTON_H

// Newton steps for Huber regression with MCP or TWIN penalties while the zero
// groups of the penalty stay at zero. With b the free parameters,
//   F(b) = sum_i H_{delta_i}(y_i - x_i'b) + sum_g P_g(||(B b)_g||),
// B b the nonzero groups, is differentiable where no group is zero, and it is
// minimized here by Newton steps with a line search on F itself. b holds the
// nonzero coefficients when the penalty is on the coefficients, and one value
// per set of fused coefficients when it is on differences. The convex stages of
// R/robust-nonconvex.R and R/robust-twin.R then only have to change the set of
// nonzero groups and to certify the point.
//   - The loss Hessian is X_S'X_S, S = rows with |r_i| < delta_i; rows that
//     change sides are added to or removed from the kept matrix.
//   - When the Hessian of F is not positive definite the step uses the
//     majorizer with row weights min(1, delta_i / |r_i|) and without the
//     negative penalty curvatures, which gives a descent direction, and it is
//     lengthened while F falls.
//   - Penalty on the coefficients: a block whose radial coordinate crosses zero
//     is set to zero when F falls. Penalty on differences: after a few such
//     crossings the steps end, and the next stage decides about fusion.

#include "sparsenal_types.h"
#include <RcppEigen.h>
#include "penalty_twin.h"
#include <vector>
#include <cmath>
#include <algorithm>
#include <iterator>
#include <limits>

namespace huber_support {
using Eigen::MatrixXd; using Eigen::VectorXd;
typedef Eigen::Map<const MatrixXd> ConstMap;
typedef Eigen::SparseMatrix<double, Eigen::RowMajor> RowMat;

// P(t) = mu t - c t^2 / 2 up to its knot mu / c for MCP (par = c), and
// mu tau rho(t / tau) / 2 for TWIN (par = tau). mu = 0: no penalty.
struct BlockPenalty {
  int kind; sparsenal::TwinPenalty shape;     // kind 0: MCP; 1, 2: twin.a, twin.b
  double value(double t, double mu, double par) const {
    if (!(mu > 0)) return 0; if (kind == 0) return t < mu / par ? mu * t - 0.5 * par * t * t : 0.5 * mu * mu / par;
    return 0.5 * mu * par * shape.rho(t / par);
  }
  double d1(double t, double mu, double par) const {
    if (!(mu > 0)) return 0; return kind == 0 ? std::max(0.0, mu - par * t) : 0.5 * mu * shape.rho_prime(t / par);
  }
  double d2(double t, double mu, double par) const {
    if (!(mu > 0)) return 0; return kind == 0 ? (t < mu / par ? -par : 0.0) : 0.5 * mu / par * shape.rho_second(t / par);
  }
};

struct Result { int steps = 0; bool converged = false; double value = 0; };

class Newton {
 public:
  // Group g of the penalty is rows at[g], ..., at[g + 1] - 1 of B. coord: every
  // row of B selects its own parameter.
  Newton(const ConstMap& X, const VectorXd& y, const VectorXd& delta, const RowMat& B, const std::vector<int>& at,
         const VectorXd& mu, const VectorXd& par, const BlockPenalty& pen, bool coord)
    : X_(X), y_(y), delta_(delta), B_(B), at_(at), mu_(mu), par_(par), pen_(pen), coord_(coord), n_(X.rows()), k_(X.cols()) {
    H_ = MatrixXd::Zero(k_, k_); col_.assign(k_, 1); on_.assign(blocks(), 1);
  }

  Result run(VectorXd& b, double tol, int max_steps) {
    Result R; VectorXd r = y_ - X_ * b, w = B_ * b, d(k_), g(k_), bt, rt, wt; double F = value(r, w), low = R_PosInf; int flat = 0, crossed = 0;
    const double scale = std::max(mu_.size() ? mu_.maxCoeff() : 0.0, 1e-300);
    for (int it = 0; it < max_steps; ++it) {
      columns(w); if (c_.empty()) { R.converged = true; break; }
      g = -(X_.transpose() * r.cwiseMax(-delta_).cwiseMin(delta_).matrix());
      gradient(w, g);
      const double gn = g.cwiseAbs().maxCoeff() / scale;
      if (gn <= tol) { R.converged = true; break; }
      if (gn < 0.5 * low) { low = gn; flat = 0; } else if (++flat > 60) break;
      bool bent = false;
      if (!direction(w, r, g, false, d)) { bent = true; if (!direction(w, r, g, true, d)) break; }
      const double slope = g.dot(d); if (!d.allFinite() || !(slope < 0)) break;
      const double noise = 4e-15 * (1 + std::fabs(F)); double t = 1, Ft = F; bool ok = false;
      const VectorXd Xd = X_ * d, Bd = B_ * d;
      auto trial = [&](double s) { bt = b + s * d; wt = w + s * Bd; if (coord_ && cut(w, bt, wt)) rt = y_ - X_ * bt; else rt = r - s * Xd; Ft = value(rt, wt); };
      for (int h = 0; h < 30; ++h, t *= 0.5) { trial(t); if (Ft <= F + 1e-4 * t * slope + noise) { ok = true; break; } }
      if (!ok) break;
      if (bent) for (int h = 0; h < 8 && t >= 1; ++h) {
        const VectorXd bk = bt, rk = rt, wk = wt; const double Fk = Ft; trial(2 * t);
        if (!(Ft < Fk - noise)) { bt = bk; rt = rk; wt = wk; Ft = Fk; break; } t *= 2;
      }
      if (!coord_ && crosses(w, wt)) ++crossed;
      b = bt; r = rt; w = wt; F = Ft; ++R.steps; if (crossed > 5) break; Rcpp::checkUserInterrupt();
    }
    R.value = F; return R;
  }

 private:
  int blocks() const { return (int)at_.size() - 1; }
  double value(const VectorXd& r, const VectorXd& w) const {
    double f = 0; for (int i = 0; i < n_; ++i) { const double a = std::fabs(r(i)); f += a <= delta_(i) ? 0.5 * a * a : delta_(i) * (a - 0.5 * delta_(i)); }
    for (int g = 0; g < blocks(); ++g) f += pen_.value(w.segment(at_[g], at_[g + 1] - at_[g]).norm(), mu_(g), par_(g));
    return f;
  }
  // Parameters in use: all of them except those of blocks set to zero.
  void columns(const VectorXd& w) {
    for (int g = 0; g < blocks(); ++g) { on_[g] = w.segment(at_[g], at_[g + 1] - at_[g]).norm() > 0;
      if (coord_) for (int j = at_[g]; j < at_[g + 1]; ++j) for (RowMat::InnerIterator it(B_, j); it; ++it) col_[it.col()] = on_[g]; }
    c_.clear(); for (int j = 0; j < k_; ++j) if (col_[j]) c_.push_back(j);
  }
  // Adds the penalty gradient; entries of the blocks at zero are set to zero.
  void gradient(const VectorXd& w, VectorXd& g) const {
    for (int k = 0; k < blocks(); ++k) { if (!on_[k]) continue;
      const double t = w.segment(at_[k], at_[k + 1] - at_[k]).norm(), f = pen_.d1(t, mu_(k), par_(k)) / t;
      for (int j = at_[k]; j < at_[k + 1]; ++j) for (RowMat::InnerIterator it(B_, j); it; ++it) g(it.col()) += f * w(j) * it.value(); }
    for (int j = 0; j < k_; ++j) if (!col_[j]) g(j) = 0;
  }
  bool crosses(const VectorXd& w, const VectorXd& v) const {
    for (int g = 0; g < blocks(); ++g) { const int q = at_[g + 1] - at_[g]; if (on_[g] && w.segment(at_[g], q).dot(v.segment(at_[g], q)) <= 0) return true; }
    return false;
  }
  bool cut(const VectorXd& w, VectorXd& b, VectorXd& v) const {
    bool any = false;
    for (int g = 0; g < blocks(); ++g) { const int q = at_[g + 1] - at_[g]; if (!on_[g] || w.segment(at_[g], q).dot(v.segment(at_[g], q)) > 0) continue;
      v.segment(at_[g], q).setZero(); any = true; for (int j = at_[g]; j < at_[g + 1]; ++j) for (RowMat::InnerIterator it(B_, j); it; ++it) b(it.col()) = 0; }
    return any;
  }
  bool direction(const VectorXd& w, const VectorXd& r, const VectorXd& g, bool convex, VectorXd& d) {
    if (convex) { MatrixXd Z(k_, n_); for (int j = 0; j < k_; ++j) for (int i = 0; i < n_; ++i) Z(j, i) = X_(i, j) * std::sqrt(std::min(1.0, delta_(i) / std::max(std::fabs(r(i)), 1e-300)));
      W_.setZero(k_, k_); sparsenal::add_gram(W_, Z); }
    else { inlier_gram(r); W_ = H_; }
    for (int s = 0; s < blocks(); ++s) { if (!on_[s] || !(mu_(s) > 0)) continue; const int q = at_[s + 1] - at_[s];
      const double t = w.segment(at_[s], q).norm(); double c = pen_.d1(t, mu_(s), par_(s)) / t, a = pen_.d2(t, mu_(s), par_(s));
      if (convex) { a = std::max(a, 0.0); c = std::max(c, 0.0); }
      if (q == 1) { outer(at_[s], a); continue; }
      for (int j = at_[s]; j < at_[s + 1]; ++j) outer(j, c);
      std::vector<std::pair<int, double>> v; for (int j = at_[s]; j < at_[s + 1]; ++j) for (RowMat::InnerIterator it(B_, j); it; ++it) v.emplace_back(it.col(), it.value() * w(j) / t);
      for (const auto& x : v) for (const auto& z : v) if (z.first >= x.first) W_(z.first, x.first) += (a - c) * x.second * z.second; }
    const int k = c_.size(); MatrixXd K(k, k); for (int a = 0; a < k; ++a) for (int e = a; e < k; ++e) K(e, a) = W_(c_[e], c_[a]);
    K.diagonal().array() += (convex ? 1e-10 : 1e-13) * std::max(K.diagonal().maxCoeff(), 1e-300);
    Eigen::LLT<Eigen::Ref<MatrixXd>, Eigen::Lower> F(K); if (F.info() != Eigen::Success) return false;
    VectorXd v(k); for (int a = 0; a < k; ++a) v(a) = -g(c_[a]); v = F.solve(v);
    d.setZero(); for (int a = 0; a < k; ++a) d(c_[a]) = v(a);
    return true;
  }
  void outer(int row, double c) {
    for (RowMat::InnerIterator a(B_, row); a; ++a) for (RowMat::InnerIterator e(B_, row); e; ++e) if (e.col() >= a.col()) W_(e.col(), a.col()) += c * a.value() * e.value();
  }
  void inlier_gram(const VectorXd& r) {
    std::vector<int> S, in, out; for (int i = 0; i < n_; ++i) if (std::fabs(r(i)) < delta_(i)) S.push_back(i);
    std::set_difference(S.begin(), S.end(), rows_.begin(), rows_.end(), std::back_inserter(in));
    std::set_difference(rows_.begin(), rows_.end(), S.begin(), S.end(), std::back_inserter(out));
    if (rows_.empty() || 2 * (in.size() + out.size()) > S.size() || ++updates_ > 200) { H_.setZero(); in = S; out.clear(); updates_ = 0; }
    add(in, 1.0); add(out, -1.0); rows_ = S;
  }
  void add(const std::vector<int>& rows, double sign) {
    if (rows.empty()) return; MatrixXd B(k_, rows.size());
    for (int j = 0; j < k_; ++j) { const double* c = X_.col(j).data(); for (size_t i = 0; i < rows.size(); ++i) B(j, i) = c[rows[i]]; }
    sparsenal::add_gram(H_, B, sign);
  }

  const ConstMap& X_; const VectorXd &y_, &delta_; const RowMat& B_; const std::vector<int>& at_; const VectorXd &mu_, &par_; const BlockPenalty& pen_;
  bool coord_; int n_, k_; std::vector<char> on_, col_; std::vector<int> c_, rows_; MatrixXd H_, W_; int updates_ = 0;
};
}  // namespace huber_support
#endif
