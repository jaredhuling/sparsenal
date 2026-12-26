#ifndef SPARSENAL_HUBER_REDUCED_H
#define SPARSENAL_HUBER_REDUCED_H

// Penalized Huber regression with a (weighted) lasso or group lasso penalty,
//   min_b  sum_i H_{delta_i}(y_i - x_i'b) + sum_g mu_g ||b_g||_2,
// by the semismooth Newton augmented Lagrangian method. With r = e + o,
// H_delta(r) = min_o (r - o)^2 / 2 + delta |o|, so the problem is a lasso in
// (b, o) with design [X, I]. For the dual variable u the inner problem is
//   min_u |u|^2/2 - y'u + |prox_{sb P}(b0 + sb X'u)|^2 / (2 sb)
//                 + |soft(o0 + so u, so delta)|^2 / (2 so),
// whose gradient is u - y + X b + o and whose generalized Hessian is
//   T + sb X_A J X_A',   T = diag(1 + so [o_i != 0]).
// T is diagonal, so the Newton system is reduced to the selected predictors,
//   (J^{-1} / sb + X_A' T^{-1} X_A) w = X_A' T^{-1} rhs,
// of order |A|, however small delta is. The [X, I] lasso form instead has every
// row beyond delta as an active column and factors matrices of order n.
// X_A' T^{-1} X_A = (X_A'X_A + so X_S'X_S) / (1 + so), S = rows with o_i = 0.

#include "sparsenal_types.h"
#include <RcppEigen.h>
#include <vector>
#include <cmath>
#include <algorithm>
#include <iterator>

namespace huber_reduced {
using Eigen::MatrixXd; using Eigen::VectorXd;
typedef Eigen::Map<const MatrixXd> ConstMap;

struct Result { VectorXd b; double kkt = R_PosInf; int outer = 0, inner = 0; double sb = 1, so = 1; bool ok = false; int maxA = 0; };

class Solver {
 public:
  Solver(const ConstMap& X, const VectorXd& y, const VectorXd& delta, const std::vector<int>& gid, const VectorXd& mu)
    : X_(X), y_(y), delta_(delta), mu_(mu), n_(X.rows()), p_(X.cols()), slot_(X.cols(), -1) {
    members_.resize(mu.size());
    for (int j = 0; j < p_; ++j) members_[gid[j]].push_back(j);
  }

  Result solve(const VectorXd& start, double sb0, double so0, double tol, int max_outer, int max_inner) {
    Result R; VectorXd b = start;
    double res = kkt(b); int stall = 0;
    R.b = b; R.kkt = res;
    if (res <= tol) { R.ok = true; R.sb = sb0; R.so = so0; return R; }
    VectorXd r = y_ - X_ * b;
    VectorXd u = r.cwiseMax(-delta_).cwiseMin(delta_), o = r - u, c = X_.transpose() * u;
    double sb = sb0, so = so0;
    VectorXd bn(p_), on(n_), v(p_), d(n_), Xd(p_), grad(n_);
    const double yscale = 1.0 + y_.norm();
    for (int k = 0; k < max_outer && res > tol; ++k) {
      R.outer = k + 1;
      double target = 0, low = R_PosInf; int flat = 0;
      for (int it = 0; it < max_inner; ++it) {
        v = b + sb * c; prox(v, sb, bn);
        on = soft(o + so * u, so);
        active(bn);
        grad = u - y_ + on; for (int j : A_) if (bn(j) != 0) grad.noalias() += bn(j) * X_.col(j);
        const double gn = grad.norm();
        // Inexact inner solve: relative to the multiplier step of this iteration.
        target = std::max(1e-13 * yscale, 1e-2 * std::min(1.0, std::max((bn - b).norm() / sb, (on - o).norm() / so)));
        if (gn <= target) break;
        // Rounding level: the gradient is small and no longer decreases.
        if (gn < 0.5 * low) { low = gn; flat = 0; } else if (++flat >= 8 && low < 1e-9 * yscale) break;
        ++R.inner; R.maxA = std::max<int>(R.maxA, A_.size());
        newton(grad, on, v, sb, so, d);
        Xd.noalias() = X_.transpose() * d;
        const double g0 = grad.dot(d);
        if (!(g0 < 0)) { Rcpp::checkUserInterrupt(); break; }
        double a = search(u, d, b, c, Xd, o, sb, so, g0);
        u += a * d; c += a * Xd;
      }
      v = b + sb * c; prox(v, sb, bn); on = soft(o + so * u, so);
      b = bn; o = on;
      res = kkt(b);
      if (res > tol && res < 1e-3) {
        VectorXd e = b; const double re = finish(e);
        if (re < res) { b = e; res = re; const VectorXd rr = y_ - X_ * b; u = rr.cwiseMax(-delta_).cwiseMin(delta_); o = rr - u; c = X_.transpose() * u; }
      }
      stall = res < 0.5 * R.kkt ? 0 : stall + 1;
      if (res < R.kkt) { R.kkt = res; R.b = b; R.sb = sb; R.so = so; }
      if (stall >= 4 && R.kkt < 1e-7) break;
      sb = std::min(sb * 5, 1e6 * sb0); so = std::min(so * 5, 1e6 * so0);
      Rcpp::checkUserInterrupt();
    }
    R.ok = R.kkt <= tol;
    return R;
  }

  // Largest violation of stationarity at b, relative to the largest penalty level.
  double kkt(const VectorXd& b) const {
    VectorXd r = y_; for (int j = 0; j < p_; ++j) if (b(j) != 0) r.noalias() -= b(j) * X_.col(j);
    VectorXd g = X_.transpose() * r.cwiseMax(-delta_).cwiseMin(delta_).matrix();
    double worst = 0, scale = mu_.maxCoeff();
    for (size_t k = 0; k < members_.size(); ++k) {
      double bb = 0, gg = 0; for (int j : members_[k]) { bb += b(j) * b(j); gg += g(j) * g(j); }
      if (bb == 0) { worst = std::max(worst, std::sqrt(gg) - mu_(k)); continue; }
      const double f = mu_(k) / std::sqrt(bb); double e = 0;
      for (int j : members_[k]) e += std::pow(g(j) - f * b(j), 2);
      worst = std::max(worst, std::sqrt(e));
    }
    return worst / scale;
  }


 private:
  // Newton steps on the stationarity equations with the selected predictors,
  // the quadratic rows S and the signs held at their values for b. Every step
  // is checked by the full stationarity measure; b keeps the best point.
  double finish(VectorXd& b) {
    double best = kkt(b);
    for (int it = 0; it < 4; ++it) {
      active(b); const int k = A_.size(); if (k == 0) return best;
      gram();
      VectorXd r = y_; for (int j : A_) r.noalias() -= b(j) * X_.col(j);
      std::vector<int> S; for (int i = 0; i < n_; ++i) if (std::fabs(r(i)) < delta_(i)) S.push_back(i);
      // The equations have full rank only if the quadratic rows and the group
      // curvature (size of the group minus one) cover the selected predictors.
      long rank = S.size(); for (int g : Ag_) if (mu_(g) > 0) rank += members_[g].size() - 1;
      if (rank < k) return best;
      const VectorXd u = r.cwiseMax(-delta_).cwiseMin(delta_);
      MatrixXd XS(S.size(), k), K = MatrixXd::Zero(k, k); VectorXd g(k);
      for (int a = 0; a < k; ++a) { const double* z = X_.col(A_[a]).data(); for (size_t i = 0; i < S.size(); ++i) XS(i, a) = z[S[i]]; g(a) = X_.col(A_[a]).dot(u); }
      sparsenal::add_gram(K, XS.transpose());
      int c = 0;
      for (int gr : Ag_) { const auto& m = members_[gr]; const int q = m.size(); double s = 0; for (int j : m) s += b(j) * b(j); s = std::sqrt(s);
        if (mu_(gr) > 0) for (int a = 0; a < q; ++a) { g(c + a) -= mu_(gr) * b(m[a]) / s;
          if (q > 1) { K(c + a, c + a) += mu_(gr) / s; for (int e = a; e < q; ++e) K(c + e, c + a) -= mu_(gr) * b(m[a]) * b(m[e]) / (s * s * s); } }
        c += q; }
      Eigen::LLT<MatrixXd> F(K); if (F.info() != Eigen::Success) return best;
      const VectorXd w = F.solve(g); if (!w.allFinite()) return best;
      VectorXd t = b; for (int a = 0; a < k; ++a) t(A_[a]) += w(a);
      const double now = kkt(t); if (!(now < best)) return best;
      const bool small = now > 0.1 * best; best = now; b = t; if (small) return best;
    }
    return best;
  }
  VectorXd soft(const VectorXd& z, double so) const {
    return (z.array() - so * delta_.array()).max(0.0) - (-z.array() - so * delta_.array()).max(0.0);
  }
  void prox(const VectorXd& v, double sb, VectorXd& out) const {
    for (size_t k = 0; k < members_.size(); ++k) {
      const auto& m = members_[k]; const double t = sb * mu_(k);
      if (m.size() == 1) { const double z = v(m[0]); out(m[0]) = z > t ? z - t : (z < -t ? z + t : 0.0); continue; }
      double s = 0; for (int j : m) s += v(j) * v(j); s = std::sqrt(s);
      const double f = s > t ? 1 - t / s : 0.0; for (int j : m) out(j) = f * v(j);
    }
  }
  void active(const VectorXd& bn) {
    A_.clear(); Ag_.clear();
    for (size_t k = 0; k < members_.size(); ++k) {
      bool on = mu_(k) == 0; if (!on) for (int j : members_[k]) if (bn(j) != 0) { on = true; break; }
      if (on) { Ag_.push_back(k); for (int j : members_[k]) A_.push_back(j); }
    }
  }
  // Inner products of the predictors selected so far, extended when one enters.
  void gram() {
    std::vector<int> fresh; for (int j : A_) if (slot_[j] < 0) fresh.push_back(j);
    if (fresh.empty()) return;
    const int old = cols_.size(), m = old + fresh.size();
    if (m > Z_.cols()) { const int cap = std::min(p_, std::max(m, 2 * old + 16)); Z_.conservativeResize(n_, cap); G_.conservativeResize(cap, cap); H_.conservativeResize(cap, cap); }
    for (size_t a = 0; a < fresh.size(); ++a) { slot_[fresh[a]] = old + a; cols_.push_back(fresh[a]); Z_.col(old + a) = X_.col(fresh[a]); }
    G_.block(0, old, m, m - old).noalias() = Z_.leftCols(m).transpose() * Z_.middleCols(old, m - old);
    G_.block(old, 0, m - old, old) = G_.block(0, old, old, m - old).transpose();
    if (rows_.empty()) return;
    MatrixXd B(rows_.size(), m); take(rows_, m, B);
    H_.block(old, 0, m - old, m).noalias() = B.rightCols(m - old).transpose() * B;
  }
  void take(const std::vector<int>& rows, int m, MatrixXd& B) const {
    for (int a = 0; a < m; ++a) { const double* z = Z_.col(a).data(); for (size_t i = 0; i < rows.size(); ++i) B(i, a) = z[rows[i]]; }
  }
  // Lower triangle of X_S'X_S over the predictors selected so far. Rows that
  // change sides are added or removed; it is formed again when half of S changed.
  void inlier_gram(const std::vector<int>& S) {
    const int m = cols_.size(); std::vector<int> in, out;
    std::set_difference(S.begin(), S.end(), rows_.begin(), rows_.end(), std::back_inserter(in));
    std::set_difference(rows_.begin(), rows_.end(), S.begin(), S.end(), std::back_inserter(out));
    auto H = H_.topLeftCorner(m, m); const bool fresh = rows_.empty() || 2 * (in.size() + out.size()) > S.size() || ++updates_ > 200;
    if (fresh) { H.setZero(); in = S; out.clear(); updates_ = 0; }
    if (!in.empty()) { MatrixXd B(in.size(), m); take(in, m, B); sparsenal::add_gram(H, B.transpose(), 1.0); }
    if (!out.empty()) { MatrixXd B(out.size(), m); take(out, m, B); sparsenal::add_gram(H, B.transpose(), -1.0); }
    rows_ = S;
  }
  void newton(const VectorXd& grad, const VectorXd& on, const VectorXd& v, double sb, double so, VectorXd& d) {
    const int k = A_.size(); VectorXd ti(n_); std::vector<int> S;
    for (int i = 0; i < n_; ++i) { if (on(i) != 0) ti(i) = 1 / (1 + so); else { ti(i) = 1; S.push_back(i); } }
    VectorXd rhs = -(ti.array() * grad.array()).matrix();
    if (k == 0) { d = rhs; return; }
    if (k > n_) {
      MatrixXd V = MatrixXd::Zero(n_, n_), B(n_, k); int c = 0;
      for (int g : Ag_) { double s = 0; const auto& m = members_[g]; for (int j : m) s += v(j) * v(j); s = std::sqrt(s);
        const double cg = m.size() == 1 || mu_(g) == 0 ? 1.0 : std::max(1e-12, 1 - sb * mu_(g) / s), h = std::sqrt(cg);
        if (cg == 1.0) { for (int j : m) B.col(c++) = X_.col(j); continue; }
        VectorXd q = VectorXd::Zero(n_); for (int j : m) q.noalias() += (v(j) / s) * X_.col(j);
        for (int j : m) B.col(c++) = h * X_.col(j) + (1 - h) * (v(j) / s) * q; }
      sparsenal::add_gram(V, B, sb); V.diagonal().array() += ti.array().inverse();
      d = V.selfadjointView<Eigen::Lower>().llt().solve(-grad); return;
    }
    gram();
    inlier_gram(S);
    MatrixXd K(k, k); const double w0 = 1 / (1 + so), w1 = so / (1 + so);
    for (int a = 0; a < k; ++a) { const int sa = slot_[A_[a]];
      for (int e = a; e < k; ++e) { const int se = slot_[A_[e]]; K(e, a) = w0 * G_(se, sa) + w1 * (se >= sa ? H_(se, sa) : H_(sa, se)); } }
    int c = 0;
    for (int g : Ag_) { const auto& m = members_[g]; const int q = m.size();
      if (q == 1 || mu_(g) == 0) { for (int e = 0; e < q; ++e) K(c + e, c + e) += 1 / sb; c += q; continue; }
      double s = 0; for (int j : m) s += v(j) * v(j); s = std::sqrt(s);
      const double cg = std::max(1e-12, 1 - sb * mu_(g) / s), f = 1 / (cg * sb), h = (1 - 1 / cg) / (sb * s * s);
      for (int a = 0; a < q; ++a) { K(c + a, c + a) += f; for (int e = a; e < q; ++e) K(c + e, c + a) += h * v(m[a]) * v(m[e]); }
      c += q; }
    VectorXd t(k); for (int a = 0; a < k; ++a) t(a) = Z_.col(slot_[A_[a]]).dot(rhs);
    Eigen::LLT<Eigen::Ref<MatrixXd>, Eigen::Lower> F(K);
    if (F.info() != Eigen::Success) { d = -grad; return; }
    t = F.solve(t);
    VectorXd q = VectorXd::Zero(n_); for (int a = 0; a < k; ++a) q.noalias() += t(a) * Z_.col(slot_[A_[a]]);
    d = rhs - (ti.array() * q.array()).matrix();
  }
  // The inner objective is convex along d with a continuous, increasing slope;
  // the step is 1 unless the slope there is still large.
  double search(const VectorXd& u, const VectorXd& d, const VectorXd& b, const VectorXd& c, const VectorXd& Xd,
                const VectorXd& o, double sb, double so, double g0) {
    VectorXd bt(p_), vt(p_), ot(n_); const double ud = u.dot(d) - y_.dot(d), dd = d.squaredNorm();
    auto slope = [&](double a) { vt = b + sb * (c + a * Xd); prox(vt, sb, bt); ot = soft(o + so * (u + a * d), so);
      return ud + a * dd + bt.dot(Xd) + ot.dot(d); };
    double s1 = slope(1.0); if (std::fabs(s1) <= 0.5 * -g0) return 1.0;
    if (s1 < 0) return 1.0;
    double lo = 0, hi = 1, sl = g0, sh = s1, a = 1;
    for (int i = 0; i < 30; ++i) {
      a = lo - sl * (hi - lo) / (sh - sl); a = std::min(hi - 0.05 * (hi - lo), std::max(lo + 0.05 * (hi - lo), a));
      const double s = slope(a); if (std::fabs(s) <= 0.1 * -g0) break;
      if (s < 0) { lo = a; sl = s; } else { hi = a; sh = s; }
    }
    return a;
  }

  const ConstMap& X_; const VectorXd& y_; const VectorXd& delta_; const VectorXd& mu_;
  int n_, p_; std::vector<std::vector<int>> members_; std::vector<int> slot_, cols_, A_, Ag_, rows_; MatrixXd Z_, G_, H_; int updates_ = 0;
};
}  // namespace huber_reduced
#endif
