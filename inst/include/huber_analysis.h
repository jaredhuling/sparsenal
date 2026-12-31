#ifndef SPARSENAL_HUBER_ANALYSIS_H
#define SPARSENAL_HUBER_ANALYSIS_H

// Penalized Huber regression with a (group) penalty on D b for any sparse D,
//   min_b  sum_i H_{delta_i}(y_i - x_i'b) + sum_g mu_g ||(D b)_g||_2,
// by a proximal method of multipliers. It is meant for D with dependent rows
// (differences over a graph with cycles), where D b is not a free variable and
// the change of variables of huber_reduced.h does not exist.
//
// With H_delta(r) = min_o (r - o)^2 / 2 + delta |o|, one outer iteration at
// (b0, o0, z0) minimizes over b
//   sum_i m_i(y_i - x_i'b) + sum_g e_g((D b)_g) + |b - b0|^2 / (2 sb),
//   m_i(r) = min_o (r - o)^2 / 2 + delta |o| + (o - o0)^2 / (2 so),
//   e_g(w) = the Moreau envelope of mu_g ||.|| at w + z0 / sz, parameter 1 / sz.
// Both terms are continuously differentiable and piecewise smooth. The slope of
// m_i is the loss score u_i = r - o, that of e_g is the penalty dual z_g, which
// has norm at most mu_g by construction, and the Hessian is
//   X' diag(1 if o_i = 0, else 1 / (1 + so)) X + sz D_J' D_J + ... + I / sb,
// J the rows of D b at zero: a system of order p whose curvature does not
// vanish when delta is small and most rows are outliers.

#include "sparsenal_types.h"
#include <RcppEigen.h>
#include <vector>
#include <cmath>
#include <algorithm>
#include <iterator>

namespace huber_analysis {
using Eigen::MatrixXd; using Eigen::VectorXd;
typedef Eigen::Map<const MatrixXd> ConstMap;
typedef Eigen::SparseMatrix<double, Eigen::RowMajor> RowMat;

struct Result { VectorXd b, z; double kkt = R_PosInf; int outer = 0, inner = 0; double sb = 1, so = 1, sz = 1; bool ok = false; };

class Solver {
 public:
  Solver(const ConstMap& X, const ConstMap& G, const VectorXd& y, const VectorXd& delta, const RowMat& D,
         const std::vector<int>& gid, const VectorXd& mu)
    : X_(X), G_(G), y_(y), delta_(delta), D_(D), mu_(mu), n_(X.rows()), p_(X.cols()), m_(D.rows()) {
    members_.resize(mu.size()); for (int j = 0; j < m_; ++j) members_[gid[j]].push_back(j);
    scalar_ = std::all_of(members_.begin(), members_.end(), [](const std::vector<int>& g) { return g.size() == 1; });
    H_ = MatrixXd::Zero(p_, p_);
  }

  Result solve(const VectorXd& start, const VectorXd& zstart, double sb0, double so0, double sz0, double tol, int max_outer, int max_inner) {
    Result R; VectorXd b = start, z = zstart, r = y_ - X_ * b, u = r.cwiseMax(-delta_).cwiseMin(delta_), o = r - u;
    double sb = sb0, so = so0, sz = sz0;
    VectorXd bn = b, on(n_), zn(m_), w(m_), rn(n_), un(n_), grad(p_), d(p_), Xd(n_), Dd(m_);
    int stall = 0;
    R.b = b; R.z = z; R.kkt = kkt(b, z);
    const double mumax = mu_.maxCoeff();
    for (int k = 0; k < max_outer && R.kkt > tol; ++k) {
      // A change of any proximal parameter invalidates the reference.
      factor_.resize(0, 0);
      R.outer = k + 1; bn = b; rn = y_ - X_ * bn; w = D_ * bn; double low = R_PosInf; int flat = 0;
      for (int it = 0; it < max_inner; ++it) {
        if (it == 0) state(rn, w, o, z, so, sz, on, un, zn);
        grad = -(X_.transpose() * un) + D_.transpose() * zn + (bn - b) / sb;
        const double gn = grad.cwiseAbs().maxCoeff() / mumax;
        // Inexact inner solve, relative to the change of the multipliers.
        const double move = std::max((bn - b).cwiseAbs().maxCoeff() / (sb * mumax),
          std::max((zn - z).cwiseAbs().maxCoeff() / mumax, (on - o).cwiseAbs().maxCoeff() / (so * delta_.maxCoeff())));
        if (gn <= std::max(0.1 * tol, 1e-2 * std::min(R.kkt, move))) break;
        if (gn < 0.5 * low) { low = gn; flat = 0; } else if (++flat >= 8 && low < 1e-8) break;
        ++R.inner;
        if (!newton(grad, on, w, z, sb, so, sz, d)) return R;
        Xd.noalias() = X_ * d; Dd = D_ * d;
        const double g0 = grad.dot(d); if (!(g0 < 0)) break;
        const double a = search(bn, b, rn, w, o, z, d, Xd, Dd, sb, so, sz, g0, on, un, zn);
        bn += a * d; rn -= a * Xd; w += a * Dd;
        Rcpp::checkUserInterrupt();
      }
      b = bn; o = on; z = zn;
      const double res = kkt(b, z);
      stall = res < 0.5 * R.kkt ? 0 : stall + 1;
      if (res < R.kkt) { R.kkt = res; R.b = b; R.z = z; R.so = so; R.sz = sz; R.sb = sb; }
      if (stall >= 5 && R.kkt < 1e-7) break;
      sb = std::min(sb * 3, 1e6 * sb0); so = std::min(so * 3, 1e7 * so0); sz = std::min(sz * 3, 1e7 * sz0);
    }
    // Groups of D b close to zero can leave the complementarity between tol and
    // 1e-8 at the last parameters; the audit of the caller decides at 1e-6.
    R.ok = R.kkt <= std::max(tol, 1e-8); return R;
  }

  // Stationarity with the Huber score at b and the multiplier z, relative to the
  // largest penalty level, and complementarity mu ||Db|| - z'Db relative to the objective.
  double kkt(const VectorXd& b, const VectorXd& z) {
    const VectorXd r = y_ - X_ * b, w = D_ * b; double f = 0;
    for (int i = 0; i < n_; ++i) { const double a = std::fabs(r(i)); f += a <= delta_(i) ? 0.5 * a * a : delta_(i) * (a - 0.5 * delta_(i)); }
    const VectorXd g = X_.transpose() * r.cwiseMax(-delta_).cwiseMin(delta_).matrix() - D_.transpose() * z;
    double c = 0, pen = 0;
    for (size_t k = 0; k < members_.size(); ++k) { double s = 0, zw = 0; for (int j : members_[k]) { s += w(j) * w(j); zw += z(j) * w(j); } pen += mu_(k) * std::sqrt(s); c += mu_(k) * std::sqrt(s) - zw; }
    return std::max(g.cwiseAbs().maxCoeff() / mu_.maxCoeff(), std::fabs(c) / std::max(f + pen, 1e-300));
  }

 private:
  // o, u = r - o and the penalty dual at residual r and w = D b.
  void state(const VectorXd& r, const VectorXd& w, const VectorXd& o0, const VectorXd& z0, double so, double sz, VectorXd& on, VectorXd& un, VectorXd& zn) const {
    const double c = 1 / (1 + 1 / so);
    for (int i = 0; i < n_; ++i) { const double t = r(i) + o0(i) / so, a = std::fabs(t) - delta_(i); on(i) = a > 0 ? (t > 0 ? c * a : -c * a) : 0.0; un(i) = r(i) - on(i); }
    zn = z0 + sz * w;
    for (size_t k = 0; k < members_.size(); ++k) { const auto& m = members_[k];
      if (m.size() == 1) { double& v = zn(m[0]); v = std::max(-mu_(k), std::min(mu_(k), v)); continue; }
      double s = 0; for (int j : m) s += zn(j) * zn(j); s = std::sqrt(s); if (s > mu_(k)) for (int j : m) zn(j) *= mu_(k) / s; }
  }
  // X_S'X_S, S = rows with o_i = 0: rows that change sides are added or removed.
  void inlier_gram(const std::vector<int>& S) {
    std::vector<int> in, out;
    std::set_difference(S.begin(), S.end(), rows_.begin(), rows_.end(), std::back_inserter(in));
    std::set_difference(rows_.begin(), rows_.end(), S.begin(), S.end(), std::back_inserter(out));
    if (rows_.empty() || 2 * (in.size() + out.size()) > S.size() || ++updates_ > 200) { H_.setZero(); in = S; out.clear(); updates_ = 0; }
    add(in, 1.0); add(out, -1.0); rows_ = S;
  }
  void add(const std::vector<int>& rows, double sign) {
    if (rows.empty()) return; MatrixXd B(p_, rows.size());
    for (int j = 0; j < p_; ++j) { const double* c = X_.col(j).data(); for (size_t i = 0; i < rows.size(); ++i) B(j, i) = c[rows[i]]; }
    sparsenal::add_gram(H_, B, sign);
  }
  // K = L L' + A' diag(signs) A on changing a few inliers or
  // scalar contrasts. Keep the reference factor fixed until a fresh
  // factorization. Recompute the changes relative to that reference.
  bool corrected(const MatrixXd& K, const VectorXd& grad, const std::vector<int>& S,
                 const std::vector<int>& J, double w1, double sz, VectorXd& d) const {
    if (factor_.rows() != p_) return false;
    std::vector<int> plus, minus, join, leave;
    auto changes = [](const std::vector<int>& a, const std::vector<int>& b, std::vector<int>& out) {
      std::set_difference(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(out));
    };
    changes(S, inliers_, plus);
    changes(inliers_, S, minus);
    changes(J, edges_, join);
    changes(edges_, J, leave);
    const int rank = plus.size() + minus.size() + join.size() + leave.size();
    if (rank > 8) return false;
    const auto L = factor_.triangularView<Eigen::Lower>();
    d = -grad;
    L.solveInPlace(d);
    if (rank) {
      MatrixXd V = MatrixXd::Zero(p_, rank);
      VectorXd signs(rank);
      int k = 0;
      auto observations = [&](const std::vector<int>& indices, double sign) {
        for (int i : indices) {
          V.col(k) = std::sqrt(w1) * X_.row(i).transpose();
          signs(k++) = sign;
        }
      };
      auto contrasts = [&](const std::vector<int>& indices, double sign) {
        for (int j : indices) {
          for (RowMat::InnerIterator it(D_, j); it; ++it)
            V(it.col(), k) = std::sqrt(sz) * it.value();
          signs(k++) = sign;
        }
      };
      observations(plus, 1);
      observations(minus, -1);
      contrasts(join, 1);
      contrasts(leave, -1);
      L.solveInPlace(V);
      MatrixXd small = V.transpose() * V;
      small.diagonal() += signs;
      Eigen::LDLT<MatrixXd> F(small);
      if (F.info() != Eigen::Success) return false;
      const VectorXd y = F.solve(V.transpose() * d);
      d.noalias() -= V * y;
    }
    L.transpose().solveInPlace(d);
    if (!d.allFinite() || !(grad.dot(d) < 0)) return false;
    const VectorXd residual = K.selfadjointView<Eigen::Lower>() * d + grad;
    return residual.allFinite() && residual.cwiseAbs().maxCoeff() <= 1e-10 * (1 + grad.cwiseAbs().maxCoeff());
  }

  bool newton(const VectorXd& grad, const VectorXd& on, const VectorXd& w, const VectorXd& z0, double sb, double so, double sz, VectorXd& d) {
    std::vector<int> S; for (int i = 0; i < n_; ++i) if (on(i) == 0) S.push_back(i);
    inlier_gram(S);
    MatrixXd K(p_, p_); const double w0 = 1 / (1 + so), w1 = so / (1 + so);
    for (int j = 0; j < p_; ++j) K.col(j).tail(p_ - j) = w0 * G_.col(j).tail(p_ - j) + w1 * H_.col(j).tail(p_ - j);
    K.diagonal().array() += 1 / sb;
    std::vector<int> J;
    for (size_t k = 0; k < members_.size(); ++k) { const auto& m = members_[k]; if (mu_(k) == 0) continue;
      double s = 0; for (int j : m) { const double v = z0(j) + sz * w(j); s += v * v; } s = std::sqrt(s);
      const bool zero = s <= mu_(k); if (!zero && m.size() == 1) continue;
      if (scalar_) J.push_back(m.front());
      const double c = zero ? sz : sz * mu_(k) / s;
      for (int j : m) outer(K, j, c);
      if (!zero) { VectorXd q = VectorXd::Zero(p_); std::vector<int> nz;
        for (int j : m) for (RowMat::InnerIterator it(D_, j); it; ++it) { q(it.col()) += it.value() * (z0(j) + sz * w(j)) / s; nz.push_back(it.col()); }
        std::sort(nz.begin(), nz.end()); nz.erase(std::unique(nz.begin(), nz.end()), nz.end());
        for (int a : nz) for (int e : nz) if (e >= a) K(e, a) -= c * q(a) * q(e); } }
    if (scalar_) {
      std::sort(J.begin(), J.end());
      if (corrected(K, grad, S, J, w1, sz, d)) return true;
    }
    Eigen::LLT<Eigen::Ref<MatrixXd>, Eigen::Lower> F(K); if (F.info() != Eigen::Success) return false;
    d = -F.solve(grad);
    if (scalar_) {
      factor_.swap(K);
      inliers_.swap(S);
      edges_.swap(J);
    }
    return d.allFinite();
  }
  void outer(MatrixXd& K, int row, double c) const {
    for (RowMat::InnerIterator a(D_, row); a; ++a) for (RowMat::InnerIterator e(D_, row); e; ++e) if (e.col() >= a.col()) K(e.col(), a.col()) += c * a.value() * e.value();
  }
  // Convex along d with a continuous increasing slope. Leaves the state at the step returned.
  double search(const VectorXd& bn, const VectorXd& b, const VectorXd& r, const VectorXd& w, const VectorXd& o, const VectorXd& z, const VectorXd& d,
                const VectorXd& Xd, const VectorXd& Dd, double sb, double so, double sz, double g0, VectorXd& on, VectorXd& un, VectorXd& zn) const {
    const double bd = (bn - b).dot(d) / sb, dd = d.squaredNorm() / sb;
    auto slope = [&](double a) { state(r - a * Xd, w + a * Dd, o, z, so, sz, on, un, zn); return -un.dot(Xd) + zn.dot(Dd) + bd + a * dd; };
    double s1 = slope(1.0); if (s1 <= 0.5 * -g0) return 1.0;
    double lo = 0, hi = 1, sl = g0, sh = s1, a = 1;
    for (int i = 0; i < 30; ++i) {
      a = lo - sl * (hi - lo) / (sh - sl); a = std::min(hi - 0.05 * (hi - lo), std::max(lo + 0.05 * (hi - lo), a));
      const double s = slope(a); if (std::fabs(s) <= 0.1 * -g0) break;
      if (s < 0) { lo = a; sl = s; } else { hi = a; sh = s; }
    }
    return a;
  }

  MatrixXd factor_;
  std::vector<int> inliers_, edges_;
  bool scalar_ = false;
  const ConstMap& X_; const ConstMap& G_; const VectorXd& y_; const VectorXd& delta_; const RowMat& D_; const VectorXd& mu_;
  int n_, p_, m_; std::vector<std::vector<int>> members_; std::vector<int> rows_; MatrixXd H_; int updates_ = 0;
};
}  // namespace huber_analysis
#endif
