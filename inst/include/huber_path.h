#ifndef SPARSENAL_HUBER_PATH_H
#define SPARSENAL_HUBER_PATH_H

// Path of penalized Huber regressions with separable penalties,
//   min_b  sum_i H_{delta_i}(y_i - x_i'b) + lambda sum_j q_j |b_j|,   q_j >= 0,
// for decreasing lambda, by Newton steps on a working set of columns.
// H is quadratic for the rows with |r_i| <= delta_i and linear for the others,
// so for fixed rows and signs the optimality conditions are linear, and the
// Newton step solves them exactly.
//   - The Gram matrix of the working columns over the quadratic rows follows
//     the path: rows that change sides and columns that enter are updates.
//   - Each step minimizes the quadratic model with its |b_j| terms: coordinate
//     descent for the signs, then linear systems on the nonzero coefficients.
//     The step length minimizes the original objective along the step.
//   - The gradient of all columns is computed at the solution of the working
//     set, and columns that violate their condition enter. The sequential
//     strong rule limits these products to part of the columns until the end.
// The points are starting values: huber_reduced.h checks and certifies them.

#include "sparsenal_types.h"
#include "chol_update.h"
#include <RcppEigen.h>
#include <algorithm>
#include <cmath>
#include <iterator>
#include <vector>

namespace huber_path {
using Eigen::MatrixXd; using Eigen::VectorXd;
typedef Eigen::Map<const MatrixXd> ConstMap;

class Path {
 public:
  Path(const ConstMap& X, const VectorXd& y, const VectorXd& delta, const VectorXd& q)
    : X_(X), y_(y), delta_(delta), q_(q), n_(X.rows()), p_(X.cols()), at_(X.cols(), -1) {}

  int steps = 0;
  // false when the target was not reached; b is then the last point.
  bool solve(double lam, double lam_prev, double tol, int max_steps, VectorXd& b) {
    if (!started_) { b_ = b; r_ = y_; for (int j = 0; j < p_; ++j) if (b(j) != 0) r_.noalias() -= b(j) * X_.col(j);
      std::vector<int> C; for (int j = 0; j < p_; ++j) if (q_(j) == 0 || b(j) != 0) C.push_back(j);
      enter(C); g_ = X_.transpose() * score(); started_ = true; }
    const double eps = tol * lam * q_.maxCoeff();
    std::vector<int> strong;
    for (int j = 0; j < p_; ++j) if (at_[j] < 0 && std::fabs(g_(j)) >= q_(j) * (2 * lam - lam_prev)) strong.push_back(j);
    bool ok = false; int used = 0;
    for (int round = 0; round < 60; ++round) {
      const bool inner = newton(lam, eps, max_steps, used);
      const VectorXd u = score();
      std::vector<int> V;
      for (int j : strong) if (at_[j] < 0) { g_(j) = X_.col(j).dot(u); if (std::fabs(g_(j)) > q_(j) * lam + eps) V.push_back(j); }
      if (V.empty()) {
        g_.noalias() = X_.transpose() * u;
        for (int j = 0; j < p_; ++j) if (at_[j] < 0 && std::fabs(g_(j)) > q_(j) * lam + eps) { V.push_back(j); strong.push_back(j); }
        if (V.empty()) { ok = inner; break; }
      }
      if (used >= max_steps) break;
      // The largest violations first, at most as many as the working set has.
      const size_t cap = std::max<size_t>(20, cols_.size());
      if (V.size() > cap) {
        std::nth_element(V.begin(), V.begin() + cap, V.end(), [&](int a, int c) { return std::fabs(g_(a)) - q_(a) * lam > std::fabs(g_(c)) - q_(c) * lam; });
        V.resize(cap);
      }
      enter(V);
      Rcpp::checkUserInterrupt();
    }
    steps += used;
    b = b_;
    shrink();
    return ok;
  }

 private:
  VectorXd score() const { return r_.cwiseMax(-delta_).cwiseMin(delta_); }

  void enter(const std::vector<int>& C) {
    const int old = cols_.size(), m = old + C.size();
    if (m > Z_.cols()) { const int cap = std::max(m, std::min(p_, 2 * old + 16)); Z_.conservativeResize(n_, cap); H_.conservativeResize(cap, cap); }
    for (size_t a = 0; a < C.size(); ++a) { at_[C[a]] = old + a; cols_.push_back(C[a]); Z_.col(old + a) = X_.col(C[a]); }
    if (!rows_.empty() && m > old) {
      MatrixXd B(rows_.size(), m); take(rows_, m, B);
      H_.block(old, 0, m - old, m).noalias() = B.rightCols(m - old).transpose() * B;
    }
  }
  // Drops columns with zero coefficients once they are the majority.
  void shrink() {
    const int m = cols_.size(); int k = 0;
    for (int j : cols_) if (b_(j) != 0 || q_(j) == 0) ++k;
    if (m <= 2 * k + 50) return;
    std::vector<int> keep; for (int a = 0; a < m; ++a) if (b_(cols_[a]) != 0 || q_(cols_[a]) == 0) keep.push_back(a); else at_[cols_[a]] = -1;
    for (int a = 0; a < k; ++a) {
      const int s = keep[a];
      if (s != a) Z_.col(a) = Z_.col(s);
      for (int e = a; e < k; ++e) H_(e, a) = H_(keep[e], s);
      cols_[a] = cols_[s]; at_[cols_[a]] = a;
    }
    cols_.resize(k);
  }
  void take(const std::vector<int>& rows, int m, MatrixXd& B) const {
    for (int a = 0; a < m; ++a) { const double* z = Z_.col(a).data(); for (size_t i = 0; i < rows.size(); ++i) B(i, a) = z[rows[i]]; }
  }
  void gram() {
    const int m = cols_.size(); std::vector<int> S, in, out;
    for (int i = 0; i < n_; ++i) if (std::fabs(r_(i)) <= delta_(i)) S.push_back(i);
    std::set_difference(S.begin(), S.end(), rows_.begin(), rows_.end(), std::back_inserter(in));
    std::set_difference(rows_.begin(), rows_.end(), S.begin(), S.end(), std::back_inserter(out));
    auto H = H_.topLeftCorner(m, m);
    if (rows_.empty() || 2 * (in.size() + out.size()) > S.size() || ++updates_ > 200) { H.setZero(); in = S; out.clear(); updates_ = 0; }
    if (!in.empty()) { MatrixXd B(in.size(), m); take(in, m, B); sparsenal::add_gram(H, B.transpose(), 1.0); }
    if (!out.empty()) { MatrixXd B(out.size(), m); take(out, m, B); sparsenal::add_gram(H, B.transpose(), -1.0); }
    rows_.swap(S);
  }

  // Minimizes over the working set.
  bool newton(double lam, double eps, int max_steps, int& used) {
    const int m = cols_.size();
    if (!m) return true;
    VectorXd b(m), t(m), g(m), Zd(n_);
    double ridge = 0;
    for (;;) {
      const VectorXd u = score();
      g.noalias() = -(Z_.leftCols(m).transpose() * u);
      for (int a = 0; a < m; ++a) b(a) = b_(cols_[a]);
      double worst = 0;
      for (int a = 0; a < m; ++a) worst = std::max(worst, violation(g(a), b(a), lam * q_(cols_[a])));
      if (worst <= 0.1 * eps) return true;
      if (used >= max_steps) return worst <= eps;
      ++used;
      gram();
      MatrixXd H = H_.topLeftCorner(m, m).selfadjointView<Eigen::Lower>();
      if (ridge == 0) ridge = 1e-10 * std::max(H.diagonal().maxCoeff(), 1e-300);
      H.diagonal().array() += ridge;
      model(H, g, b, lam, 0.05 * eps, t);
      const VectorXd d = t - b;
      Zd.noalias() = Z_.leftCols(m) * d;
      const double s = length(b, d, Zd, lam);
      if (!(s > 0)) return worst <= eps;
      for (int a = 0; a < m; ++a) b_(cols_[a]) = s == 1.0 ? t(a) : (zero_ == a ? 0.0 : b(a) + s * d(a));
      r_.noalias() -= s * Zd;
      if (++since_ >= 25) { since_ = 0; r_ = y_; for (int a = 0; a < m; ++a) if (b_(cols_[a]) != 0) r_.noalias() -= b_(cols_[a]) * Z_.col(a); }
    }
  }
  static double violation(double g, double b, double w) {
    if (w == 0) return std::fabs(g);
    return b != 0 ? std::fabs(g + (b > 0 ? w : -w)) : std::max(0.0, std::fabs(g) - w);
  }

  // Minimizer t of g'(t - b) + (t - b)'H(t - b)/2 + lam sum q |t|.
  void model(const MatrixXd& H, const VectorXd& g, const VectorXd& b, double lam, double eps, VectorXd& t) const {
    const int m = b.size(); t = b; VectorXd c = g, w(m);                 // c: gradient of the quadratic at t
    for (int a = 0; a < m; ++a) w(a) = lam * q_(cols_[a]);
    sparsenal::CholFactor F;
    for (int it = 0; it < 200; ++it) {
      // Coordinate descent until the signs repeat. After the first systems, only
      // zero coefficients that violate their condition move.
      for (int cycle = 0, same = 0; cycle < (it ? 1 : 50) && same < 2; ++cycle) {
        bool changed = false;
        for (int a = 0; a < m; ++a) {
          if (it && t(a) != 0) continue;
          const double h = H(a, a), z = t(a) - c(a) / h;
          const double v = z > w(a) / h ? z - w(a) / h : (z < -w(a) / h ? z + w(a) / h : 0.0);
          if (v == t(a)) continue;
          if (w(a) > 0 && (v > 0) - (v < 0) != (t(a) > 0) - (t(a) < 0)) changed = true;
          c.noalias() += (v - t(a)) * H.col(a); t(a) = v;
        }
        same = changed ? 0 : same + 1;
      }
      std::vector<int> A; for (int a = 0; a < m; ++a) if (t(a) != 0 || w(a) == 0) A.push_back(a);
      if (A.empty()) return;
      follow(F, H, A);
      // Linear systems on the nonzero coefficients; a coefficient that would
      // change its sign stops the step and leaves.
      // On A the gradient plus w sign(t) shrinks by the factor 1 - step, so c is
      // needed only at the end.
      VectorXd f(A.size());
      for (size_t e = 0; e < A.size(); ++e) f(e) = -c(A[e]) - (t(A[e]) > 0 ? w(A[e]) : -w(A[e]));
      while (F.valid() && !A.empty()) {
        const int s = A.size(); const VectorXd d = F.solve_sorted(f.head(s));
        double step = 1; int out = -1;
        for (int e = 0; e < s; ++e) if (w(A[e]) > 0 && t(A[e]) * (t(A[e]) + d(e)) <= 0) { const double z = -t(A[e]) / d(e); if (z < step) { step = z; out = e; } }
        for (int e = 0; e < s; ++e) t(A[e]) = e == out ? 0.0 : t(A[e]) + step * d(e);
        if (out < 0) break;
        f.head(s) *= 1 - step;
        F.drop(A[out]); A.erase(A.begin() + out);
        for (int e = out; e < s - 1; ++e) f(e) = f(e + 1);
      }
      c = g;
      for (int a = 0; a < m; ++a) if (t(a) != b(a)) c.noalias() += (t(a) - b(a)) * H.col(a);
      double worst = 0;
      for (int a = 0; a < m; ++a) worst = std::max(worst, violation(c(a), t(a), w(a)));
      if (worst <= eps) return;
    }
  }
  // The factor of H[A, A], from the current one when few columns differ.
  void follow(sparsenal::CholFactor& F, const MatrixXd& H, const std::vector<int>& A) const {
    if (F.valid()) {
      std::vector<int> in, out; const std::vector<int> old = F.sorted_set();
      std::set_difference(A.begin(), A.end(), old.begin(), old.end(), std::back_inserter(in));
      std::set_difference(old.begin(), old.end(), A.begin(), A.end(), std::back_inserter(out));
      if (4 * (in.size() + out.size()) < A.size()) {
        for (int j : out) if (F.valid()) F.drop(j);
        for (int j : in) if (F.valid()) F.append(H, j, 0.0);
        if (F.valid()) return;
      }
    }
    F.factorize(H, A, 0.0, VectorXd::Zero(A.size()));
  }

  // Step length in (0, 1] that minimizes the objective along d. Its slope is
  // increasing and piecewise linear, with jumps where a coefficient is zero.
  double length(const VectorXd& b, const VectorXd& d, const VectorXd& Zd, double lam) {
    zero_ = -1;
    auto slope = [&](double a, bool right) {
      double s = 0;
      for (int i = 0; i < n_; ++i) { const double e = r_(i) - a * Zd(i); s -= Zd(i) * std::max(-delta_(i), std::min(delta_(i), e)); }
      for (int j = 0; j < b.size(); ++j) if (d(j) != 0) {
        const double w = lam * q_(cols_[j]), v = b(j) + a * d(j), z = -b(j) / d(j);
        s += w * (a == z ? (right ? std::fabs(d(j)) : -std::fabs(d(j))) : (v > 0 ? d(j) : -d(j)));
      }
      return s;
    };
    const double s0 = slope(0, true);
    if (!(s0 < 0)) return 0;
    const double s1 = slope(1, false);
    if (s1 <= 1e-9 * -s0) return 1;
    std::vector<std::pair<double, int>> Z;
    for (int j = 0; j < b.size(); ++j) if (d(j) != 0 && q_(cols_[j]) > 0) { const double z = -b(j) / d(j); if (z > 0 && z < 1) Z.push_back({z, j}); }
    std::sort(Z.begin(), Z.end());
    double lo = 0, hi = 1, sl = s0, sh = s1;
    int a = 0, e = Z.size();
    while (a < e) {
      const int k = (a + e) / 2; const double left = slope(Z[k].first, false), right = slope(Z[k].first, true);
      if (left <= 0 && right >= 0) { zero_ = Z[k].second; return Z[k].first; }
      if (left > 0) { hi = Z[k].first; sh = left; e = k; } else { lo = Z[k].first; sl = right; a = k + 1; }
    }
    double x = hi;
    for (int i = 0; i < 40; ++i) {
      x = lo - sl * (hi - lo) / (sh - sl);
      if (i % 3 == 2) x = 0.5 * (lo + hi);
      const double s = slope(x, true);
      if (std::fabs(s) <= 1e-9 * -s0 || hi - lo <= 1e-14) break;
      if (s < 0) { lo = x; sl = s; } else { hi = x; sh = s; }
    }
    return x;
  }

  const ConstMap& X_; const VectorXd& y_; const VectorXd& delta_; const VectorXd& q_;
  int n_, p_; std::vector<int> at_, cols_, rows_; MatrixXd Z_, H_; VectorXd b_, r_, g_;
  int updates_ = 0, since_ = 0, zero_ = -1; bool started_ = false;
};
}  // namespace huber_path
#endif
