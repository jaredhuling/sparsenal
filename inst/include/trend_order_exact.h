#ifndef SPARSENAL_TREND_ORDER_EXACT_H
#define SPARSENAL_TREND_ORDER_EXACT_H
// Exact solver for Gaussian trend filtering with third or fourth differences
// (x = NULL), by the working set of knots of trend_exact.h, in O(p) operations
// per step. The description below is for a unit grid; the end of it states what
// differs at unequal spacing.
//
// Problem. For y in R^p, weights w_i > 0 and differences of order K,
//   minimize  F(b) = 1/2 sum_i w_i (b_i - y_i)^2 + sum_r theta_r |k_r(b)|,
//   k_r(b) = sum_l (-1)^(K-l) C(K,l) b_{r+l},   r = 0, ..., p - K - 1.
// A row of D that equals kappa times these coefficients gives theta_r =
// lambda |kappa|. A position r without a row has theta_r = 0 and is always a
// knot, so several series stacked in one D have K such positions at each border.
//
// Fixed knots. When k_r(b) may be nonzero only at the knots t_1 < ... < t_q, b
// is a discrete spline of degree K - 1 with q + K free coefficients. Discrete
// B-splines are a basis with local support (Tibshirani 2022, Foundations and
// Trends in Machine Learning 15(6), Sections 7 and 8, who also shows that least
// squares problems in this basis are banded and well conditioned, and proposes
// the basis for trend filtering with a given set of knots in Section 11.1). On a unit
// grid, with K knots added on each side, the spline a of order k is nonzero for
// t_a + k <= i <= t_{a+k} and follows from two splines of order k - 1,
//   N_{a,k}(i) = (i-k+1-t_a) / (t_{a+k-1}-t_a) N_{a,k-1}(i)
//              + (t_{a+k}-i+k-1) / (t_{a+k}-t_{a+1}) N_{a+1,k-1}(i),
// where N_{a,1}(i) = 1 for t_a < i <= t_{a+1}. This is the Leibniz rule for the
// divided differences of r -> C(i-r-1, k-1), which equals C(i-r-1, k-2) times
// (i-r-k+1)/(k-1). Both weights are nonnegative where the splines are nonzero,
// so nothing cancels. The splines sum to one at each i.
//
// Optimality. w (y - b) = sum_r q_r d k_r / d b with |q_r| <= theta_r, and
// q_r = theta_r sign(k_r) at a nonzero k_r. Hence q is (-1)^K times the K-fold
// cumulative sum of w (y - b), and the K sums after the last row are zero.
//
// The iteration over knots and signs, and the reason it is finite, are those of
// trend_exact.h.
//
// Unequal spacing. A row is proportional to the divided difference
//   (K-1)! (x_{r+K} - x_r) [x_r, ..., x_{r+K}] b
// of trendfilter_matrix_irregular(). The positions x are computed from the rows
// (trend_order_positions), up to a linear function of x, which only changes the
// scale of the rows. The splines are computed from their form on each side of a
// knot (uneven_splines). Close positions give rows with very large entries, so
// b, q and the certificate are computed in twice the precision of double.
#include "fused1d_exact.h"      // Fused1dAudit, GenlassoResult, the certificate and stop rules
#include <Eigen/SparseCore>
#include <vector>
#include <cmath>
#include <limits>
#include <algorithm>

namespace sparsenal {

// Sum of two doubles, with twice the precision of one.
struct TwoDouble {
  double a = 0.0, e = 0.0;
  TwoDouble(double x = 0.0, double y = 0.0) : a(x), e(y) {}
  static TwoDouble sum(double x, double y) { const double s = x + y, v = s - x; return TwoDouble(s, (x - (s - v)) + (y - v)); }
  friend TwoDouble operator+(const TwoDouble& x, const TwoDouble& y) {
    TwoDouble s = sum(x.a, y.a); s.e += x.e + y.e; const double t = s.a + s.e; return TwoDouble(t, s.e - (t - s.a));
  }
  friend TwoDouble operator-(const TwoDouble& x) { return TwoDouble(-x.a, -x.e); }
  friend TwoDouble operator-(const TwoDouble& x, const TwoDouble& y) { return x + (-y); }
  friend TwoDouble operator*(const TwoDouble& x, const TwoDouble& y) {
    const double h = x.a * y.a, l = std::fma(x.a, y.a, -h) + (x.a * y.e + x.e * y.a), t = h + l; return TwoDouble(t, l - (t - h));
  }
  friend TwoDouble operator/(const TwoDouble& x, const TwoDouble& y) {
    const double u = x.a / y.a; const TwoDouble r = x - y * TwoDouble(u); const double v = (r.a + r.e) / y.a, t = u + v; return TwoDouble(t, v - (t - u));
  }
  double value() const { return a + e; }
};

struct TrendOrderRows {
  bool ok = false;
  int K = 0, rows = 0;
  std::vector<int> row;         // row of D that starts at column r, -1 when there is none
  std::vector<double> kappa;    // its scale, 0 without a row
  // Unequal spacing only: positions x_i, stored at i + K with K more at each
  // end, and the entries of the rows.
  std::vector<TwoDouble> x;
  bool uneven() const { return !x.empty(); }
  double mismatch = 0.0;        // largest relative difference between D and the entries below
  std::vector<TwoDouble> entry; // entries for kappa = 1, computed from the positions
  TwoDouble wide_span(int i, int j) const { return x[j + K] - x[i + K]; }          // x_j - x_i
  double span(int i, int j) const { return wide_span(i, j).value(); }
};

// The K gaps g, up to a common factor, for which the divided difference on
// K + 1 points has entries proportional to v: Gauss-Newton on the logarithms of
// the gaps, from g. The errors are the relative errors of the ratios v_l / v_0,
// computed by products, since logarithms would lose digits.
inline bool trend_order_gaps(const double* v, int K, double* g) {
  for (int l = 1; l <= K; ++l) if (!(v[l] * v[l - 1] < 0.0)) return false;
  double old = std::numeric_limits<double>::infinity(), keep[4]; Eigen::VectorXd step(K);
  for (int it = 0; it < 200; ++it) {
    double e[5], d[5][5];
    for (int l = 0; l <= K; ++l) for (int j = l + 1; j <= K; ++j) { double z = 0.0; for (int i = l; i < j; ++i) z += g[i]; d[l][j] = d[j][l] = z; }
    for (int l = 0; l <= K; ++l) { e[l] = std::abs(v[l]) * d[0][K]; for (int j = 0; j <= K; ++j) if (j != l) e[l] *= d[l][j] / d[0][K]; }
    Eigen::VectorXd f(K); double size = 0.0;
    for (int l = 1; l <= K; ++l) { f(l - 1) = e[0] / e[l] - 1.0; size = std::max(size, std::abs(std::log(e[0] / e[l]))); }
    if (!std::isfinite(size)) return false;
    if (!(size < old)) {                                 // no progress: at rounding, or a shorter step
      if (old < 1e-13) { std::copy(keep, keep + K, g); return true; }
      step *= 0.5; if (step.cwiseAbs().maxCoeff() < 1e-16) return false;
      for (int i = 0; i < K; ++i) g[i] = keep[i] * std::exp(step(i));
      continue;
    }
    old = size; std::copy(g, g + K, keep);
    if (size == 0.0) return true;
    if (size > 0.1) for (int l = 1; l <= K; ++l) f(l - 1) = std::log(e[0] / e[l]);
    // The entries do not change when all gaps are multiplied by a constant: fix the sum of the logs.
    Eigen::MatrixXd M = Eigen::MatrixXd::Zero(K + 1, K); M.row(K).setOnes();
    for (int l = 1; l <= K; ++l) for (int j = 0; j <= K; ++j) {
      if (j != l) for (int i = std::min(j, l); i < std::max(j, l); ++i) M(l - 1, i) += g[i] / d[l][j];
      if (j != 0) for (int i = 0; i < j; ++i) M(l - 1, i) -= g[i] / d[0][j];
    }
    Eigen::VectorXd rhs(K + 1); rhs.head(K) = f; rhs(K) = 0.0;
    step = M.colPivHouseholderQr().solve(rhs);
    const double big = step.cwiseAbs().maxCoeff(); if (big > 2.0) step *= 2.0 / big;
    for (int k = 0; k < K; ++k) g[k] = keep[k] * std::exp(step(k));
  }
  return old < 1e-13;
}

// Positions from the rows. Each row determines the ratios of its K gaps, and
// the ratios of neighboring gaps give the positions up to a linear function,
// which does not change the penalty. Gaps that share no row have a ratio of one.
inline bool trend_order_positions(TrendOrderRows& t, const std::vector<double>& value, int p) {
  const int K = t.K, m = p - K;
  std::vector<double> ratio(p - 2, 0.0); std::vector<int> count(p - 2, 0);
  double h[4] = {1.0, 1.0, 1.0, 1.0};
  for (int r = 0; r < m; ++r) if (t.row[r] >= 0) {
    const double* v = &value[(std::size_t)r * (K + 1)]; double g[4]; std::copy(h, h + 4, g);
    if (!trend_order_gaps(v, K, g)) { std::fill(g, g + 4, 1.0); if (!trend_order_gaps(v, K, g)) return false; }
    for (int i = 0; i + 1 < K; ++i) { ratio[r + i] += g[i + 1] / g[i]; ++count[r + i]; }
    for (int i = 0; i + 1 < K; ++i) h[i] = g[i + 1] / g[1];   // start for the next row
    h[K - 1] = h[K - 2];
  }
  std::vector<double> gap(p - 1); gap[0] = 1.0;
  for (int i = 0; i + 2 < p; ++i) gap[i + 1] = count[i] ? gap[i] * (ratio[i] / count[i]) : 1.0;
  t.x.assign(p + 2 * K, TwoDouble());
  for (int i = -K + 1; i < p + K; ++i) t.x[i + K] = t.x[i + K - 1] + TwoDouble(gap[std::min(std::max(i - 1, 0), p - 2)]);
  t.entry.assign((std::size_t)m * (K + 1), TwoDouble());
  for (int r = 0; r < m; ++r) if (t.row[r] >= 0) {
    const double* v = &value[(std::size_t)r * (K + 1)]; double k = 0.0;
    // row (K-1)! (x_{r+K} - x_r) [x_r, ..., x_{r+K}] of divided differences
    TwoDouble* e = &t.entry[(std::size_t)r * (K + 1)];
    for (int l = 0; l <= K; ++l) {
      e[l] = TwoDouble(K == 3 ? 2.0 : 6.0) * t.wide_span(r, r + K);
      for (int j = 0; j <= K; ++j) if (j != l) e[l] = e[l] / t.wide_span(r + j, r + l);
      k += v[l] / e[l].value() / (K + 1);
    }
    if (!std::isfinite(k) || k == 0.0) return false;
    // D has rounding errors of its own; the penalty solved is the one at the positions
    for (int l = 0; l <= K; ++l) {
      const double off = std::abs(v[l] / (k * e[l].value()) - 1.0);
      if (!(off <= 1e-10)) return false;
      t.mismatch = std::max(t.mismatch, off);
    }
    t.kappa[r] = k;
  }
  return true;
}

// Rows of K + 1 consecutive entries, K = 3 or 4, at most one row per position,
// proportional to (-1)^(K-l) C(K,l) or, for unequal spacing, to the divided
// differences of trendfilter_matrix_irregular(). Rows without entries are allowed.
inline TrendOrderRows trend_order_detect(const Eigen::SparseMatrix<double>& D) {
  TrendOrderRows out;
  const int p = (int)D.cols(), m = (int)D.rows();
  if (p < 4 || m < 1 || D.nonZeros() == 0) return out;
  const Eigen::SparseMatrix<double, Eigen::RowMajor> Dr(D);
  int K = 0;
  std::vector<double> c, value; bool equal = true;
  for (int r = 0; r < m; ++r) {
    int nz = 0, at = -1; double v[5];
    for (Eigen::SparseMatrix<double, Eigen::RowMajor>::InnerIterator it(Dr, r); it; ++it, ++nz) {
      if (nz == 0) at = (int)it.col();
      if (nz > 4 || it.col() != at + nz) return out;
      v[nz] = it.value();
    }
    if (nz == 0) continue;
    if (K == 0) {
      K = nz - 1;
      if (K < 3 || p <= K) return out;
      c.assign(K + 1, 1.0);
      for (int l = 1; l <= K; ++l) c[l] = -c[l - 1] * (K - l + 1) / l;     // 1, -K, ...; last entry (-1)^K
      out.row.assign(p - K, -1); out.kappa.assign(p - K, 0.0); value.assign((std::size_t)(p - K) * (K + 1), 0.0);
    }
    if (nz != K + 1 || out.row[at] >= 0) return out;
    for (int l = 0; l <= K; ++l) if (!(std::abs(v[l] - c[l] * v[0]) <= 1e-12 * std::abs(c[l] * v[0]))) equal = false;
    std::copy(v, v + K + 1, &value[(std::size_t)at * (K + 1)]);
    out.row[at] = r; out.kappa[at] = v[K];
  }
  out.K = K; out.rows = m; out.ok = K >= 3 && (equal || trend_order_positions(out, value, p));
  return out;
}

class TrendOrderSolver {
 public:
  TrendOrderSolver(const TrendOrderRows& t, const VectorXd& y, const VectorXd* w)
      : b(VectorXd::Zero(y.size())), t_(t), y_(y), w_(w), K_(t.K), p_((int)y.size()), m_(p_ - K_), theta_(m_, 0.0), q_(m_, 0.0) {
    for (int r = 0; r < m_; ++r) if (t_.kappa[r] == 0.0) { node_.push_back(r); s_.push_back(0.0); }
    // blocks of rows separated by K or more positions without a row
    for (int r = 0; r < m_;) {
      int e = r, gap = 0;
      while (e < m_ && gap < K_) { gap = t_.kappa[e] == 0.0 ? gap + 1 : 0; ++e; }
      block_.push_back(r); end_.push_back(gap == K_ ? e - K_ : m_);
      r = gap == K_ ? e : m_;
    }
  }
  // Starts from the knots of a dual z2 of the rows of D: the rows at +-lam.
  void start(const VectorXd& z2, double lam) {
    node_.clear(); s_.clear(); have_ = false;
    for (int r = 0; r < m_; ++r) {
      if (t_.kappa[r] == 0.0) { node_.push_back(r); s_.push_back(0.0); continue; }
      const double v = z2(t_.row[r]);
      if (std::abs(v) >= lam * (1.0 - 1e-10)) { node_.push_back(r); s_.push_back((v > 0.0) == (t_.kappa[r] > 0.0) ? 1.0 : -1.0); }
    }
  }
  // The dual z of the rows of D with D'z = y, for y orthogonal to the null space
  // of D: the largest |z| is the smallest lambda without knots.
  VectorXd row_dual() {
    b.setZero(); bw_.assign(p_, TwoDouble()); dual();
    VectorXd z = VectorXd::Zero(t_.rows);
    for (int r = 0; r < m_; ++r) if (t_.row[r] >= 0) z(t_.row[r]) = q_[r] / t_.kappa[r];
    return z;
  }
  VectorXd b;                       // solution
  long rounds = 0;
  const std::vector<double>& q() const { return q_; }
  // b and q in twice the precision (unequal spacing)
  const std::vector<TwoDouble>& wide_b() const { return bw_; }
  const std::vector<TwoDouble>& wide_q() const { return qw_; }
  const std::vector<int>& node() const { return node_; }
  const std::vector<double>& sign() const { return s_; }

  // Solves at one lambda from the current knots and signs; false when no point
  // satisfying the conditions was reached (the caller's certificate decides).
  bool solve(double lam, int max_rounds = 5000) {
    lam_ = lam;
    for (int r = 0; r < m_; ++r) theta_[r] = lam * std::abs(t_.kappa[r]);
    double F = std::numeric_limits<double>::infinity(), V = F;
    bool single = false;
    std::vector<int> node0; std::vector<double> s0, k0; VectorXd b0; std::vector<TwoDouble> bw0;
    for (int it = 0; it < max_rounds; ++it) {
      ++rounds;
      reduced();
      const double Fn = objective(b, k_);
      dual(); violations(0);
      if (!(Fn < F || (Fn <= F * (1.0 + 1e-12) && worst_ <= 0.9 * V))) {
        if (node0.empty() && !b0.size()) return false;              // not finite
        node_ = node0; s_ = s0; k_ = k0; b = b0; bw_ = bw0; dual();
        if (single) { refine(); return violations(0) == 0; }
        single = true; violations(1);
        continue;
      }
      F = std::min(F, Fn); V = worst_; node0 = node_; s0 = s_; k0 = k_; b0 = b; bw0 = bw_; single = false;
      if (violations(2) == 0) { refine(); return true; }
    }
    return false;
  }

 private:
  const TrendOrderRows& t_; const VectorXd& y_; const VectorXd* w_; const int K_, p_, m_;
  std::vector<double> theta_, q_;
  std::vector<int> node_, block_, end_;
  std::vector<double> s_, k_;       // sign and K-th difference of b at each knot
  bool have_ = false;               // b and k_ belong to the current knots
  std::vector<int> tt_, first_;     // knots with those added at the ends; first spline at each i
  std::vector<double> N_, L_;       // the K splines at each i; banded Cholesky factor
  std::vector<double> kink_;        // K-th difference of each spline at its K + 1 knots
  // Unequal spacing: positions z = (x - x_lo) / width within the segments between
  // knots, the polynomials in z of the K splines on each segment, the K-th
  // differences of the splines, and b, its last trial value and q.
  std::vector<TwoDouble> z_, poly_, kinkw_, bw_, bbw_, qw_, qf_, qb_, Bw_;
  double lam_ = 0.0;
  double worst_ = 0.0;              // largest relative violation at the last check

  double wt(int i) const { return w_ ? (*w_)(i) : 1.0; }
  int splines() const { return (int)node_.size() + K_; }

  // Splines for the current knots, and the factor of N'WN.
  void basis() {
    if (t_.uneven()) uneven_splines(); else even_splines();
    factor();
  }
  void even_splines() {
    const int K = K_, nb = splines();
    tt_.clear();
    for (int l = -K; l < 0; ++l) tt_.push_back(l);
    tt_.insert(tt_.end(), node_.begin(), node_.end());
    for (int l = 0; l < 2 * K; ++l) tt_.push_back(m_ + l);          // K for the basis, K for the recursion
    N_.resize((std::size_t)p_ * K); first_.resize(p_);
    double v[4], u[4];
    for (int i = 0, j = K - 1; i < p_; ++i) {
      while (tt_[j + 1] < i) ++j;                                   // tt_[j] < i <= tt_[j+1]
      v[0] = 1.0;
      for (int k = 2; k <= K; ++k) {
        for (int l = 0; l < k; ++l) {
          const int a = j - k + 1 + l; double z = 0.0;
          if (l > 0) z += (double)(i - k + 1 - tt_[a]) / (tt_[a + k - 1] - tt_[a]) * v[l - 1];
          if (l < k - 1) z += (double)(tt_[a + k] - i + k - 1) / (tt_[a + k] - tt_[a + 1]) * v[l];
          u[l] = z;
        }
        std::copy(u, u + k, v);
      }
      // at the last positions the splines past the basis are zero
      const int f = std::min(j - K + 1, nb - K), sh = j - K + 1 - f;
      double* n = &N_[(std::size_t)i * K]; first_[i] = f;
      for (int l = 0; l < K; ++l) n[l] = l >= sh ? v[l - sh] : 0.0;
    }
    // K-th difference of spline a at its knot l: (-1)^K (K-1)! (t_{a+K} - t_a) / prod_{e != l} (t_{a+l} - t_{a+e})
    kink_.resize((std::size_t)nb * (K + 1));
    const double c = K == 3 ? -2.0 : 6.0;
    for (int a = 0; a < nb; ++a) for (int l = 0; l <= K; ++l) {
      double z = c * (tt_[a + K] - tt_[a]);
      for (int e = 0; e <= K; ++e) if (e != l) z /= tt_[a + l] - tt_[a + e];
      kink_[(std::size_t)a * (K + 1) + l] = z;
    }
  }
  // Unequal spacing. To the left and to the right of the knot t, b is equal to
  // two polynomials of degree K - 1 that agree at x_{t+1}, ..., x_{t+K-1}, so
  // that their difference is a multiple of u_t(x) = prod_l (x - x_{t+l}).
  // Spline a is sum_l c_l u_{t_{a+l}}(x) over the knots to the left of x, with
  // the c for which the sum over all K + 1 knots is zero. Its K-th difference at
  // knot l is (K-1)! c_l. The sums cancel when knots are close to each other
  // relative to the width of the spline, and are computed in twice the precision.
  void uneven_splines() {
    typedef TwoDouble T;
    const int K = K_, nb = splines();
    tt_.clear();
    for (int l = -K; l < 0; ++l) tt_.push_back(l);
    tt_.insert(tt_.end(), node_.begin(), node_.end());
    for (int l = 0; l < K; ++l) tt_.push_back(m_ + l);
    N_.assign((std::size_t)p_ * K, 0.0); first_.resize(p_); kink_.resize((std::size_t)nb * (K + 1));
    kinkw_.resize((std::size_t)nb * (K + 1)); poly_.assign((std::size_t)(nb - K + 1) * K * K, T()); z_.resize(p_);
    const auto X = [&](int i) { return t_.x[i + K]; };
    for (int i = 0, j = K - 1; i < p_; ++i) { while (j + 1 < nb && tt_[j + 1] < i) ++j; first_[i] = j - K + 1; }
    for (int j = K - 1; j < nb; ++j) {
      const int lo = low(j), hi = high(j); if (lo > hi) continue;
      const T w = hi > lo ? X(hi) - X(lo) : T(1.0);
      for (int i = lo; i <= hi; ++i) z_[i] = (X(i) - X(lo)) / w;
    }
    for (int a = 0; a < nb; ++a) {
      // coefficients of u in z = (x - origin) / width
      const T origin = X(tt_[a] + 1), width = X(tt_[a + K] + K - 1) - origin;
      T u[5][4], M[4][5], c[5];
      for (int l = 0; l <= K; ++l) {
        for (int k = 0; k < 4; ++k) u[l][k] = T(0.0);
        u[l][0] = T(1.0);
        for (int e = 1; e < K; ++e) {
          const T z = (X(tt_[a + l] + e) - origin) / width;
          for (int k = e; k >= 0; --k) u[l][k] = (k > 0 ? u[l][k - 1] : T(0.0)) - z * u[l][k];
        }
        for (int k = 0; k < K; ++k) M[k][l] = u[l][k];
      }
      // null vector by elimination with complete pivoting
      int col[5]; for (int l = 0; l <= K; ++l) col[l] = l;
      for (int s = 0; s < K; ++s) {
        int pr = s, pc = s; double best = -1.0;
        for (int i = s; i < K; ++i) for (int l = s; l <= K; ++l) if (std::abs(M[i][col[l]].a) > best) { best = std::abs(M[i][col[l]].a); pr = i; pc = l; }
        if (pr != s) for (int l = 0; l <= K; ++l) std::swap(M[pr][l], M[s][l]);
        std::swap(col[pc], col[s]);
        for (int i = s + 1; i < K; ++i) {
          const T f = M[i][col[s]] / M[s][col[s]];
          for (int l = s; l <= K; ++l) M[i][col[l]] = M[i][col[l]] - f * M[s][col[l]];
        }
      }
      c[col[K]] = T(1.0);
      for (int s = K - 1; s >= 0; --s) {
        T z(0.0); for (int l = s + 1; l <= K; ++l) z = z - M[s][col[l]] * c[col[l]];
        c[col[s]] = z / M[s][col[s]];
      }
      // values between the knots l and l + 1, from the polynomial at K points
      double big = 0.0;
      for (int l = 0; l < K; ++l) {
        const int j = a + l; if (j < K - 1 || j >= nb) continue;
        const int lo = low(j), hi = high(j); if (lo > hi) continue;
        T q[4];
        for (int k = 0; k < K; ++k) {
          q[k] = T(0.0);
          if (2 * l < K) for (int e = 0; e <= l; ++e) q[k] = q[k] + c[e] * u[e][k];
          else for (int e = l + 1; e <= K; ++e) q[k] = q[k] - c[e] * u[e][k];
        }
        const T z0 = (X(lo) - origin) / width, len = (hi > lo ? X(hi) - X(lo) : T(1.0)) / width;
        for (int k = 0; k < K; ++k) for (int e = K - 2; e >= k; --e) q[e] = q[e] + z0 * q[e + 1];      // shift to z0
        double d[4]; T f(1.0), *pl = &poly_[((std::size_t)(j - K + 1) * K + (a - (j - K + 1))) * K];
        for (int k = 0; k < K; ++k) { pl[k] = q[k] * f; d[k] = pl[k].value(); f = f * len; }
        for (int i = lo; i <= hi; ++i) {
          const double z = z_[i].value(); double v = d[K - 1];
          for (int k = K - 2; k >= 0; --k) v = v * z + d[k];
          N_[(std::size_t)i * K + (a - first_[i])] = v; if (std::abs(v) > std::abs(big)) big = v;
        }
      }
      if (big == 0.0) big = 1.0;
      big = std::ldexp(big < 0.0 ? -1.0 : 1.0, std::ilogb(big));          // a power of two: no rounding
      for (int i = std::max(tt_[a] + 1, 0); i <= std::min(tt_[a + K], p_ - 1); ++i) N_[(std::size_t)i * K + (a - first_[i])] /= big;
      for (int l = 0; l < K; ++l) if (a + l >= K - 1 && a + l < nb) for (int k = 0; k < K; ++k) {
        T& v = poly_[((std::size_t)(a + l - K + 1) * K + (K - 1 - l)) * K + k]; v = T(v.a / big, v.e / big);
      }
      T f(K == 3 ? 2.0 / big : 6.0 / big); for (int k = 1; k < K; ++k) f = f / width;
      for (int l = 0; l <= K; ++l) { kinkw_[(std::size_t)a * (K + 1) + l] = f * c[l]; kink_[(std::size_t)a * (K + 1) + l] = (f * c[l]).value(); }
    }
  }
  // positions i of segment j, between the knots j and j + 1
  int low(int j) const { return j == K_ - 1 ? 0 : std::max(tt_[j] + 1, 0); }
  int high(int j) const { return j == splines() - 1 ? p_ - 1 : std::min(tt_[j + 1], p_ - 1); }
  // The minimizer for the current knots in twice the precision: the normal
  // equations are solved in double precision and corrected with accurate
  // gradients. On each segment b is one polynomial and the gradient needs K sums.
  void uneven_face(VectorXd& bb, std::vector<double>& kk, int refinements) {
    typedef TwoDouble T;
    const int K = K_, nb = splines(), n = (int)node_.size();
    Bw_.assign(nb, T()); bbw_.assign(p_, T());
    std::vector<double> x(nb); std::vector<T> g(nb);
    bool more = true;
    for (int it = 0; ; ++it) {
      std::fill(g.begin(), g.end(), T());
      for (int j = K - 1; j < nb; ++j) {
        const int lo = low(j), hi = high(j); if (lo > hi) continue;
        const T* pl = &poly_[(std::size_t)(j - K + 1) * K * K]; T Q[4], M[4];
        for (int a = 0; a < K; ++a) for (int k = 0; k < K; ++k) Q[k] = Q[k] + Bw_[j - K + 1 + a] * pl[a * K + k];
        for (int i = lo; i <= hi; ++i) {
          T v = Q[K - 1]; for (int k = K - 2; k >= 0; --k) v = v * z_[i] + Q[k];
          bbw_[i] = v;
          if (more) {
            T h = T(wt(i)) * (T(y_(i)) - v);
            for (int k = 0; k < K; ++k) { M[k] = M[k] + h; if (k + 1 < K) h = h * z_[i]; }
          }
        }
        if (more) for (int a = 0; a < K; ++a) for (int k = 0; k < K; ++k) g[j - K + 1 + a] = g[j - K + 1 + a] + pl[a * K + k] * M[k];
      }
      if (!more) break;
      for (int a = 0; a < nb; ++a) {
        for (int l = 0; l <= K; ++l) {
          const int j = a + l - K; if (j < 0 || j >= n || s_[j] == 0.0) continue;
          g[a] = g[a] - T(s_[j]) * wide_theta(node_[j]) * kinkw_[(std::size_t)a * (K + 1) + l];
        }
        x[a] = g[a].value();
      }
      back(x);
      double step = 0.0, size = 0.0;
      for (int a = 0; a < nb; ++a) { Bw_[a] = Bw_[a] + T(x[a]); step = std::max(step, std::abs(x[a])); size = std::max(size, std::abs(Bw_[a].a)); }
      // At least the corrections asked for, more when the equations are ill-conditioned.
      more = it < refinements || (it < 30 && step > 1e-22 * size);

    }
    bb.resize(p_); kk.resize(n);
    for (int i = 0; i < p_; ++i) bb(i) = bbw_[i].value();
    for (int j = 0; j < n; ++j) {
      T v; for (int l = 0; l <= K; ++l) v = v + Bw_[j + K - l] * kinkw_[(std::size_t)(j + K - l) * (K + 1) + l];
      kk[j] = v.value();
    }
  }
  // |q_r| - theta_r
  double excess(int r) const {
    if (!t_.uneven()) return std::abs(q_[r]) - theta_[r];
    return ((qw_[r].a < 0.0 ? -qw_[r] : qw_[r]) - wide_theta(r)).value();
  }
  TwoDouble wide_theta(int r) const { return TwoDouble(lam_) * TwoDouble(std::abs(t_.kappa[r])); }
  void factor() {
    const int K = K_, nb = splines();
    L_.assign((std::size_t)nb * K, 0.0);
    for (int i = 0; i < p_; ++i) {
      const double wi = wt(i); const double* n = &N_[(std::size_t)i * K];
      for (int a = 0; a < K; ++a) for (int e = a; e < K; ++e) if (n[a] != 0.0 && n[e] != 0.0) L_[(std::size_t)(first_[i] + a) * K + (e - a)] += wi * n[a] * n[e];
    }
    std::vector<double> diag(nb); for (int a = 0; a < nb; ++a) diag[a] = L_[(std::size_t)a * K];
    for (int a = 0; a < nb; ++a) {
      // A pivot lost to rounding is replaced; the corrections in uneven_face() account for it.
      double* ra = &L_[(std::size_t)a * K]; if (t_.uneven()) ra[0] = std::max(ra[0], 1e-14 * diag[a]);
      const double d = std::sqrt(ra[0]);
      for (int l = 0; l < K; ++l) ra[l] /= d;
      for (int e = 1; e < K && a + e < nb; ++e) for (int l = e; l < K; ++l) L_[(std::size_t)(a + e) * K + (l - e)] -= ra[e] * ra[l];
    }
  }
  void back(std::vector<double>& x) const {
    const int K = K_, nb = (int)x.size();
    for (int a = 0; a < nb; ++a) {
      const double* ra = &L_[(std::size_t)a * K]; x[a] /= ra[0];
      for (int l = 1; l < K && a + l < nb; ++l) x[a + l] -= ra[l] * x[a];
    }
    for (int a = nb - 1; a >= 0; --a) {
      const double* ra = &L_[(std::size_t)a * K];
      for (int l = 1; l < K && a + l < nb; ++l) x[a] -= ra[l] * x[a + l];
      x[a] /= ra[0];
    }
  }
  // N'W(y - v) minus the gradient of the penalty at the current signs.
  void gradient(const VectorXd* v, std::vector<double>& x) const {
    const int K = K_, nb = splines();
    x.assign(nb, 0.0);
    for (int i = 0; i < p_; ++i) {
      const double r = wt(i) * (v ? y_(i) - (*v)(i) : y_(i)); const double* n = &N_[(std::size_t)i * K];
      for (int l = 0; l < K; ++l) x[first_[i] + l] += r * n[l];
    }
    for (int a = 0; a < nb; ++a) for (int l = 0; l <= K; ++l) {
      const int j = a + l - K;
      if (j < 0 || j >= (int)node_.size() || s_[j] == 0.0) continue;
      x[a] -= theta_[node_[j]] * s_[j] * kink_[(std::size_t)a * (K + 1) + l];
    }
  }
  // b and its K-th differences at the knots from the spline coefficients. The
  // differences come from differences of the coefficients divided by distances
  // of knots, with less cancellation than differences of b.
  void expand(const std::vector<double>& B, VectorXd& bb, std::vector<double>& kk) const {
    const int K = K_, nb = (int)B.size(), n = (int)node_.size();
    bb.resize(p_); kk.resize(n);
    for (int i = 0; i < p_; ++i) {
      double v = 0.0; const double* ni = &N_[(std::size_t)i * K];
      for (int l = 0; l < K; ++l) v += ni[l] * B[first_[i] + l];
      bb(i) = v;
    }
    std::vector<double> c = B;
    for (int k = K; k >= 2; --k)
      for (int a = nb - 1; a >= K - k + 1; --a) c[a] = (k - 1) * (c[a] - c[a - 1]) / (tt_[a + k - 1] - tt_[a]);
    for (int j = 0; j < n; ++j) kk[j] = c[j + K] - c[j + K - 1];
  }
  // Minimizer for the current knots and signs.
  void face(VectorXd& bb, std::vector<double>& kk, int refinements = 0) {
    std::vector<double> B, x;
    if (t_.uneven()) { basis(); uneven_face(bb, kk, refinements); return; }
    basis(); gradient(nullptr, B); back(B); expand(B, bb, kk);
    for (int it = 0; it < refinements; ++it) {
      gradient(&bb, x); back(x);
      for (std::size_t a = 0; a < B.size(); ++a) B[a] += x[a];
      expand(B, bb, kk);
    }
  }
  void refine() {
    VectorXd bb; std::vector<double> kk; std::vector<char> out;
    face(bb, kk, 2);
    if (wrong(kk, out) == 0) { take(bb, kk); dual(); }
  }
  // The trial point becomes the current point.
  void take(VectorXd& bb, std::vector<double>& kk) { b.swap(bb); k_.swap(kk); bw_.swap(bbw_); }
  double objective(const VectorXd& bb, const std::vector<double>& kk) const {
    double f = 0.0;
    for (int i = 0; i < p_; ++i) { const double d = y_(i) - bb(i); f += 0.5 * wt(i) * d * d; }
    for (std::size_t j = 0; j < node_.size(); ++j) f += theta_[node_[j]] * std::abs(kk[j]);
    return f;
  }
  int wrong(const std::vector<double>& kk, std::vector<char>& out) const {
    int c = 0; out.assign(node_.size(), 0);
    for (std::size_t j = 0; j < node_.size(); ++j) if (s_[j] != 0.0 && !(s_[j] * kk[j] > 0.0)) { out[j] = 1; ++c; }
    return c;
  }
  void drop(const std::vector<char>& out, std::vector<double>* kk) {
    std::size_t k = 0;
    for (std::size_t j = 0; j < node_.size(); ++j)
      if (!out[j]) { node_[k] = node_[j]; s_[k] = s_[j]; if (kk) (*kk)[k] = (*kk)[j]; ++k; }
    node_.resize(k); s_.resize(k); if (kk) kk->resize(k);
  }

  // Minimizes F over the current knots, starting from b.
  void reduced() {
    std::vector<char> out; std::vector<double> kk; VectorXd bb;
    const std::vector<int> node0 = node_; const std::vector<double> s0 = s_;
    const double F0 = have_ ? objective(b, k_) : std::numeric_limits<double>::infinity();
    bool consistent = false;
    for (int it = 0; it < 50; ++it) {
      face(bb, kk);
      if (wrong(kk, out) == 0) { consistent = true; break; }
      drop(out, nullptr);
    }
    if (consistent && objective(bb, kk) <= F0) { take(bb, kk); have_ = true; return; }
    node_ = node0; s_ = s0;
    if (!have_) { face(bb, kk); take(bb, kk); have_ = true; }
    for (;;) {
      face(bb, kk);
      if (wrong(kk, out) == 0) { take(bb, kk); return; }
      const int n = (int)node_.size(); double t = 1.0;
      std::vector<double> at(n, 2.0);
      for (int j = 0; j < n; ++j) if (out[j]) {
        const double c = std::max(0.0, s_[j] * k_[j]), e = s_[j] * kk[j];
        at[j] = c - e > 0.0 ? c / (c - e) : 0.0; t = std::min(t, at[j]);
      }
      b += t * (bb - b);
      if (t_.uneven()) for (int i = 0; i < p_; ++i) bw_[i] = TwoDouble(b(i));
      for (int j = 0; j < n; ++j) { k_[j] += t * (kk[j] - k_[j]); out[j] = at[j] <= t; }
      drop(out, &k_);
    }
  }
  // q from b. The cumulative sums collect rounding errors, which show at the K
  // positions after the last row of a block, where q is zero, and at the knots,
  // where q = theta_r s_r. The first are removed by the polynomial of degree
  // 2K - 1 that equals the errors there and vanishes at the K positions before
  // the block: its K-th differences are of order (errors) / length^K, so
  // the stationarity condition is changed by less than its own rounding. The
  // second are removed by linear interpolation between the knots.
  //
  // For unequal spacing, q is computed by cumulative sums from the left and from
  // the right end of a block. The two differ by rounding errors, and
  // q = (1 - s) q_left + s q_right, where s increases smoothly from 0 to 1 and
  // has K - 1 derivatives equal to zero at both ends. The function of position
  // is the mean of x_{r+1}, ..., x_{r+K-1}, since functions linear in it satisfy
  // the stationarity condition between knots with b = y.
  double middle(int r) const { return K_ == 3 ? 0.5 * (t_.span(0, r + 1) + t_.span(0, r + 2)) : (t_.span(0, r + 1) + t_.span(0, r + 2) + t_.span(0, r + 3)) / 3.0; }
  void uneven_sums(int lo, int hi) {
    typedef TwoDouble T;
    const int K = K_, len = hi - lo;
    qf_.resize(len + K); qb_.resize(len + K);
    for (int r = 0; r < len + K; ++r) qf_[r] = qb_[r] = T(wt(lo + r)) * (T(y_(lo + r)) - bw_[lo + r]);
    for (int k = 1; k <= K; ++k) {
      const int n = len + K - k; T z;                   // n values after this sum
      for (int r = 0; r < n; ++r) { z = z - qf_[r]; qf_[r] = k < K ? z * t_.wide_span(lo + r, lo + r + k) / T(k) : z; }
      z = T();
      for (int r = n - 1; r >= 0; --r) { z = z + qb_[r + 1]; qb_[r + 1] = k < K ? z * t_.wide_span(lo + r, lo + r + k) / T(k) : z; }
      for (int r = 0; r < n; ++r) qb_[r] = qb_[r + 1];
    }
    const double x0 = t_.span(0, lo), width = t_.span(0, hi + K - 1) - x0;
    for (int r = 0; r < len; ++r) {
      const double z = std::min(std::max((middle(lo + r) - x0) / width, 0.0), 1.0);
      const double v = K == 3 ? z * z * z * (10.0 - 15.0 * z + 6.0 * z * z) : z * z * z * z * (35.0 - 84.0 * z + 70.0 * z * z - 20.0 * z * z * z);
      qw_[lo + r] = qf_[r] + T(v) * (qb_[r] - qf_[r]);
    }
  }
  void dual() {
    const int K = K_; const double sg = K % 2 ? -1.0 : 1.0;
    std::fill(q_.begin(), q_.end(), 0.0);
    if (t_.uneven()) {
      qw_.assign(m_, TwoDouble());
      for (std::size_t u = 0; u < block_.size(); ++u) if (end_[u] > block_[u]) uneven_sums(block_[u], end_[u]);
      TwoDouble e0; int a = -1;                          // as in at_knots()
      for (std::size_t j = 0; j <= node_.size(); ++j) {
        const bool last = j == node_.size(); const int e = last ? m_ : node_[j];
        const TwoDouble to = last ? TwoDouble() : TwoDouble(s_[j]) * wide_theta(e), e1 = last ? TwoDouble() : qw_[e] - to;
        const double wide = last && a < 0 ? 1.0 : middle(e) - middle(a);
        for (int r = a + 1; r < e; ++r) {
          const double v = wide > 0.0 ? (middle(r) - middle(a)) / wide : 0.5;
          qw_[r] = qw_[r] - (e0 + TwoDouble(v) * (e1 - e0));
        }
        if (!last) qw_[e] = to;
        e0 = e1; a = e;
      }
      for (int r = 0; r < m_; ++r) q_[r] = qw_[r].value();
      return;
    }
    for (std::size_t u = 0; u < block_.size(); ++u) {
      const int lo = block_[u], hi = end_[u], len = hi - lo;
      double S[4] = {0.0, 0.0, 0.0, 0.0}, P[4];
      if (len <= 0) continue;
      auto W = [&](double r) { double z = 1.0; for (int l = 1; l <= K; ++l) z *= (r + l) / (len + l); return z; };
      for (int r = 0; r < len + K; ++r) {
        double g = wt(lo + r) * (y_(lo + r) - b(lo + r));
        for (int k = 0; k < K; ++k) { S[k] += g; g = S[k]; }
        if (r < len) q_[lo + r] = sg * g; else P[r - len] = sg * g / W(r);
      }
      for (int k = 1; k < K; ++k) for (int l = K - 1; l >= k; --l) P[l] = (P[l] - P[l - 1]) / k;   // Newton form
      for (int r = 0; r < len; ++r) {
        double z = P[K - 1];
        for (int k = K - 2; k >= 0; --k) z = z * (r - len - k) + P[k];
        q_[lo + r] -= z * W(r);
      }
    }
    at_knots();
  }
  // Sets q = theta_r s_r at the knots and removes the errors there in between.
  void at_knots() {
    double e0 = 0.0; int a = -1;
    for (std::size_t j = 0; j <= node_.size(); ++j) {
      const bool last = j == node_.size(); const int e = last ? m_ : node_[j];
      const double to = last ? 0.0 : theta_[e] * s_[j], e1 = last ? 0.0 : q_[e] - to;
      if (e0 != 0.0 || e1 != 0.0)
        for (int r = a + 1; r < e; ++r) {
          const double v = (double)(r - a) / (e - a);
          q_[r] -= (1.0 - v) * e0 + v * e1;
        }
      if (!last) q_[e] = to;
      e0 = e1; a = e;
    }
  }
  // Number of runs of positions with |q_r| > theta_r. add = 2 makes the position
  // of largest violation in each run a knot with the sign of q_r, add = 1 only
  // the one with the largest relative violation, add = 0 none.
  int violations(int add) {
    const int n = (int)node_.size();
    std::vector<int> at; std::vector<double> size;
    // Entries of D of very different sizes make small relative violations matter.
    const double least = t_.uneven() ? 1e-18 : 1e-12;
    for (int j = 0; j <= n; ++j) {
      int best = -1; double bv = 0.0; bool pos = false;
      auto close = [&]() { if (best >= 0) { at.push_back(best); size.push_back(bv / theta_[best]); best = -1; bv = 0.0; } };
      for (int r = j > 0 ? node_[j - 1] + 1 : 0; r < (j < n ? node_[j] : m_); ++r) {
        const double v = excess(r);
        if (v > least * theta_[r]) {
          const bool up = q_[r] > 0.0;
          if (best >= 0 && up != pos) close();
          if (v > bv) { best = r; bv = v; pos = up; }
        } else close();
      }
      close();
    }
    const int c = (int)at.size();
    worst_ = 0.0;
    for (const double v : size) worst_ = std::max(worst_, v);
    if (add == 0 || c == 0) return c;
    if (add == 1) { const int k = (int)(std::max_element(size.begin(), size.end()) - size.begin()); at = std::vector<int>(1, at[k]); }
    std::vector<int> nd; std::vector<double> ns, nk; std::size_t k = 0;
    for (int j = 0; j <= n; ++j) {
      for (; k < at.size() && (j == n || at[k] < node_[j]); ++k) { nd.push_back(at[k]); ns.push_back(q_[at[k]] > 0.0 ? 1.0 : -1.0); nk.push_back(0.0); }
      if (j < n) { nd.push_back(node_[j]); ns.push_back(s_[j]); nk.push_back(k_[j]); }
    }
    node_.swap(nd); s_.swap(ns); k_.swap(nk);
    return c;
  }
};

// The certificate for unequal spacing, for b, q and the entries at the
// positions in twice the precision of double. Two close positions give entries
// of D and terms of D'z2 so large that their rounding errors in double precision
// exceed the tolerance. The coefficients and the dual returned are b and z2
// rounded to double precision.
inline Fused1dAudit trend_order_uneven_audit(const TrendOrderRows& t, const TrendOrderSolver& s, const VectorXd& y,
    const VectorXd* w, double lam, double Atb_scale, VectorXd& z2) {
  typedef TwoDouble T;
  const double inf = std::numeric_limits<double>::infinity();
  const int p = (int)y.size(), K = t.K, m = p - K;
  const std::vector<T>& b = s.wide_b(); const std::vector<T>& q = s.wide_q();
  z2.setZero(t.rows);
  Fused1dAudit out{inf, inf, inf};
  if ((int)b.size() != p || (int)q.size() != m) return out;
  double bmax = 0.0, dmax = 0.0, station = 0.0, pd = 0.0, comp = 0.0; T rss, pen, bound;
  std::vector<T> g(p);
  for (int i = 0; i < p; ++i) {
    const T d = T(y(i)) - b[i]; g[i] = T(w ? (*w)(i) : 1.0) * d; rss = rss + g[i] * d; bmax = std::max(bmax, std::abs(b[i].a));
  }
  for (int r = 0; r < m; ++r) if (t.kappa[r] != 0.0) {
    const T k(t.kappa[r]); T z = q[r] / k, Db;
    if ((z - T(lam)).value() > 0.0) z = T(lam);
    if ((z + T(lam)).value() < 0.0) z = T(-lam);
    const T* e = &t.entry[(std::size_t)r * (K + 1)];
    for (int l = 0; l <= K; ++l) { const T v = k * e[l]; g[r + l] = g[r + l] - v * z; Db = Db + v * b[r + l]; }
    const double a = std::abs(Db.value());
    const T full = T(lam) * (Db.value() < 0.0 ? -Db : Db); const double c = std::max(0.0, (full - z * Db).value());
    dmax = std::max(dmax, a); pen = pen + full; comp += c;
    pd = std::max(pd, std::min(a, Db.value() > 0.0 ? (T(lam) - z).value() : (T(lam) + z).value()));
    z2(t.row[r]) = z.value();
  }
  for (int i = 0; i < p; ++i) {
    const double r = g[i].value(); station = std::max(station, std::abs(r)); bound = bound + T(0.5 * r * r / (w ? (*w)(i) : 1.0));
  }
  out.rss = rss.value();
  if (!s.b.allFinite() || !z2.allFinite() || !std::isfinite(out.rss)) return out;
  const double F = 0.5 * out.rss + pen.value(), gap = bound.value() + comp;
  const double kkt = std::max(std::max(station / (1.0 + bmax + Atb_scale), pd / (1.0 + dmax)), comp / (1.0 + F));
  if (std::isfinite(kkt)) out.kkt = kkt;
  if (std::isfinite(F) && std::isfinite(gap)) out.gap = F > 0.0 ? gap / F : (gap == 0.0 ? 0.0 : inf);
  return out;
}

// The dual z2 of the rows of D, the KKT residual and the duality gap in one
// pass. As in trend_audit (trend_exact.h), a K-th difference no larger than the
// rounding error of its own terms is counted as zero, and the stationarity
// residual is reduced by the rounding error of the terms of D'z2. The duality
// gap includes that residual in full.
inline Fused1dAudit trend_order_audit(const TrendOrderRows& t, const TrendOrderSolver& s, const VectorXd& y,
    const VectorXd* w, double lam, double Atb_scale, VectorXd& z2) {
  const double inf = std::numeric_limits<double>::infinity();
  const int p = (int)y.size(), K = t.K, m = p - K;
  if (t.uneven()) return trend_order_uneven_audit(t, s, y, w, lam, Atb_scale, z2);
  const VectorXd& b = s.b;
  std::vector<double> z(m, 0.0), c(K + 1, K % 2 ? -1.0 : 1.0);
  for (int l = 1; l <= K; ++l) c[l] = -c[l - 1] * (K - l + 1) / l;
  for (int r = 0; r < m; ++r) if (t.kappa[r] != 0.0) z[r] = std::min(std::max(s.q()[r] / t.kappa[r], -lam), lam);
  for (std::size_t j = 0; j < s.node().size(); ++j) {
    const int r = s.node()[j];
    if (s.sign()[j] != 0.0) z[r] = t.kappa[r] > 0.0 ? lam * s.sign()[j] : -lam * s.sign()[j];
  }
  const double unit = 4.0 * std::numeric_limits<double>::epsilon();
  double bmax = 0.0, dmax = 0.0, station = 0.0, pd = 0.0, rss = 0.0, pen = 0.0, comp = 0.0, bound = 0.0;
  for (int i = 0; i < p; ++i) {
    const double wi = w ? (*w)(i) : 1.0, d = y(i) - b(i);
    double r = wi * d, size = 0.0;
    for (int l = 0; l <= K; ++l) if (i - l >= 0 && i - l < m) {
      const double v = c[l] * t.kappa[i - l] * z[i - l]; r -= v; size += std::abs(v);
    }
    bmax = std::max(bmax, std::abs(b(i)));
    station = std::max(station, std::abs(r) - unit * size);
    rss += wi * d * d; bound += 0.5 * r * r / wi;
    if (i < m && t.kappa[i] != 0.0) {
      double Db = 0.0, terms = 0.0;
      for (int l = 0; l <= K; ++l) { Db += c[l] * b(i + l); terms += std::abs(c[l] * b(i + l)); }
      Db = std::abs(Db) <= unit * terms ? 0.0 : t.kappa[i] * Db;
      const double g = std::max(0.0, lam * std::abs(Db) - z[i] * Db);
      dmax = std::max(dmax, std::abs(Db));
      pd = std::max(pd, std::min(std::abs(Db), Db > 0.0 ? lam - z[i] : lam + z[i]));
      pen += lam * std::abs(Db); comp += g; bound += g;
    }
  }
  z2.setZero(t.rows);
  for (int r = 0; r < m; ++r) if (t.row[r] >= 0) z2(t.row[r]) = z[r];
  Fused1dAudit out{inf, inf, rss};
  if (!b.allFinite() || !z2.allFinite() || !std::isfinite(rss)) return out;
  const double F = 0.5 * rss + pen;
  const double kkt = std::max(std::max(station / (1.0 + bmax + Atb_scale), pd / (1.0 + dmax)), comp / (1.0 + F));
  if (std::isfinite(kkt)) out.kkt = kkt;
  if (std::isfinite(F) && std::isfinite(bound)) out.gap = F > 0.0 ? bound / F : (bound == 0.0 ? 0.0 : inf);
  return out;
}

// Path over lambda with the per-point certificate and stop rules of fused1d_path.
inline std::vector<GenlassoResult> trend_order_path(const TrendOrderRows& t, const VectorXd& y,
    const VectorXd& lambda, double tol, PathStop& stop, const VectorXd* w, std::vector<Fused1dAudit>& audits) {
  const int p = (int)y.size();
  const double Atb_scale = (w ? VectorXd(w->cwiseProduct(y)) : y).cwiseAbs().maxCoeff();
  TrendOrderSolver solver(t, y, w);
  std::vector<char> seen(p, 0);
  std::vector<GenlassoResult> out;
  for (int j = 0; j < lambda.size(); ++j) {
    DiagnosticPoint diagnostic_point(j);
    diag_algorithm(Algorithm::trend_exact);
    const long before = solver.rounds;
    solver.solve(lambda(j));
    VectorXd z2;
    const Fused1dAudit au = trend_order_audit(t, solver, y, w, lambda(j), Atb_scale, z2);
    audits.push_back(au);
    int df = 0, ever_active = 0;
    for (int i = 0; i < p; ++i) if (solver.b(i) != 0.0) { ++df; seen[i] = 1; }
    for (int i = 0; i < p; ++i) ever_active += seen[i];
    VectorXd z(p + t.rows); z.head(p).setZero(); z.tail(t.rows) = z2;
    const auto face = genlasso_face_signature(z, p, 0.0, lambda(j));
    out.push_back(GenlassoResult{solver.b, std::move(z), au.kkt, (int)(solver.rounds - before)});
    if (stop.should_stop(df, ever_active, au.rss, au.kkt <= tol, stop.first_face(face, au.kkt <= tol))) break;
  }
  return out;
}

}  // namespace sparsenal
#endif
