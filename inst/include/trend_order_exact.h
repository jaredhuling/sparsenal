#ifndef SPARSENAL_TREND_ORDER_EXACT_H
#define SPARSENAL_TREND_ORDER_EXACT_H
// Exact solver for Gaussian trend filtering with third or fourth differences on
// a unit grid (x = NULL), by the working set of knots of trend_exact.h, in O(p)
// operations per step.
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
#include "fused1d_exact.h"      // Fused1dAudit, GenlassoResult, the certificate and stop rules
#include <Eigen/SparseCore>
#include <vector>
#include <cmath>
#include <limits>
#include <algorithm>

namespace sparsenal {

struct TrendOrderRows {
  bool ok = false;
  int K = 0, rows = 0;
  std::vector<int> row;         // row of D that starts at column r, -1 when there is none
  std::vector<double> kappa;    // its scale, 0 without a row
};

// Rows of K + 1 consecutive entries proportional to (-1)^(K-l) C(K,l), K = 3 or
// 4, at most one row per position. Rows without entries are allowed.
inline TrendOrderRows trend_order_detect(const Eigen::SparseMatrix<double>& D) {
  TrendOrderRows out;
  const int p = (int)D.cols(), m = (int)D.rows();
  if (p < 4 || m < 1 || D.nonZeros() == 0) return out;
  const Eigen::SparseMatrix<double, Eigen::RowMajor> Dr(D);
  int K = 0;
  std::vector<double> c;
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
      out.row.assign(p - K, -1); out.kappa.assign(p - K, 0.0);
    }
    if (nz != K + 1 || out.row[at] >= 0) return out;
    for (int l = 0; l <= K; ++l) if (!(std::abs(v[l] - c[l] * v[0]) <= 1e-12 * std::abs(c[l] * v[0]))) return out;
    out.row[at] = r; out.kappa[at] = v[K];
  }
  out.K = K; out.rows = m; out.ok = K >= 3;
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
  VectorXd b;                       // solution
  long rounds = 0;
  const std::vector<double>& q() const { return q_; }
  const std::vector<int>& node() const { return node_; }
  const std::vector<double>& sign() const { return s_; }

  // Solves at one lambda from the current knots and signs; false when no point
  // satisfying the conditions was reached (the caller's certificate decides).
  bool solve(double lam, int max_rounds = 5000) {
    for (int r = 0; r < m_; ++r) theta_[r] = lam * std::abs(t_.kappa[r]);
    double F = std::numeric_limits<double>::infinity(), V = F;
    bool single = false;
    std::vector<int> node0; std::vector<double> s0, k0; VectorXd b0;
    for (int it = 0; it < max_rounds; ++it) {
      ++rounds;
      reduced();
      const double Fn = objective(b, k_);
      dual(); violations(0);
      if (!(Fn < F || (Fn <= F * (1.0 + 1e-12) && worst_ <= 0.9 * V))) {
        if (node0.empty() && !b0.size()) return false;              // not finite
        node_ = node0; s_ = s0; k_ = k0; b = b0; dual();
        if (single) { refine(); return violations(0) == 0; }
        single = true; violations(1);
        continue;
      }
      F = std::min(F, Fn); V = worst_; node0 = node_; s0 = s_; k0 = k_; b0 = b; single = false;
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
  double worst_ = 0.0;              // largest relative violation at the last check

  double wt(int i) const { return w_ ? (*w_)(i) : 1.0; }
  int splines() const { return (int)node_.size() + K_; }

  // Splines for the current knots, and the factor of N'WN.
  void basis() {
    const int K = K_, nb = splines();
    tt_.clear();
    for (int l = -K; l < 0; ++l) tt_.push_back(l);
    tt_.insert(tt_.end(), node_.begin(), node_.end());
    for (int l = 0; l < 2 * K; ++l) tt_.push_back(m_ + l);          // K for the basis, K for the recursion
    N_.resize((std::size_t)p_ * K); first_.resize(p_);
    L_.assign((std::size_t)nb * K, 0.0);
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
      const double wi = wt(i);
      for (int a = 0; a < K; ++a) for (int e = a; e < K; ++e) L_[(std::size_t)(f + a) * K + (e - a)] += wi * n[a] * n[e];
    }
    for (int a = 0; a < nb; ++a) {
      double* ra = &L_[(std::size_t)a * K]; const double d = std::sqrt(ra[0]);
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
    // K-th difference of spline a at its knot l: (-1)^K (K-1)! (t_{a+K} - t_a) / prod_{e != l} (t_{a+l} - t_{a+e})
    const double c = K == 3 ? -2.0 : 6.0;
    for (int a = 0; a < nb; ++a) for (int l = 0; l <= K; ++l) {
      const int j = a + l - K;
      if (j < 0 || j >= (int)node_.size() || s_[j] == 0.0) continue;
      double z = c * (tt_[a + K] - tt_[a]);
      for (int e = 0; e <= K; ++e) if (e != l) z /= tt_[a + l] - tt_[a + e];
      x[a] -= theta_[node_[j]] * s_[j] * z;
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
    if (wrong(kk, out) == 0) { b.swap(bb); k_.swap(kk); dual(); }
  }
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
    if (consistent && objective(bb, kk) <= F0) { b.swap(bb); k_.swap(kk); have_ = true; return; }
    node_ = node0; s_ = s0;
    if (!have_) { face(b, k_); have_ = true; }
    for (;;) {
      face(bb, kk);
      if (wrong(kk, out) == 0) { b.swap(bb); k_.swap(kk); return; }
      const int n = (int)node_.size(); double t = 1.0;
      std::vector<double> at(n, 2.0);
      for (int j = 0; j < n; ++j) if (out[j]) {
        const double c = std::max(0.0, s_[j] * k_[j]), e = s_[j] * kk[j];
        at[j] = c - e > 0.0 ? c / (c - e) : 0.0; t = std::min(t, at[j]);
      }
      b += t * (bb - b);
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
  void dual() {
    const int K = K_; const double sg = K % 2 ? -1.0 : 1.0;
    std::fill(q_.begin(), q_.end(), 0.0);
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
    double e0 = 0.0; int a = -1;
    for (std::size_t j = 0; j <= node_.size(); ++j) {
      const bool last = j == node_.size(); const int e = last ? m_ : node_[j];
      const double to = last ? 0.0 : theta_[e] * s_[j], e1 = last ? 0.0 : q_[e] - to;
      if (e0 != 0.0 || e1 != 0.0)
        for (int r = a + 1; r < e; ++r) { const double v = (double)(r - a) / (e - a); q_[r] -= (1.0 - v) * e0 + v * e1; }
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
    for (int j = 0; j <= n; ++j) {
      int best = -1; double bv = 0.0; bool pos = false;
      auto close = [&]() { if (best >= 0) { at.push_back(best); size.push_back(bv / theta_[best]); best = -1; bv = 0.0; } };
      for (int r = j > 0 ? node_[j - 1] + 1 : 0; r < (j < n ? node_[j] : m_); ++r) {
        const double v = std::abs(q_[r]) - theta_[r];
        if (v > 1e-12 * theta_[r]) {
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

// The dual z2 of the rows of D, the KKT residual and the duality gap in one
// pass. As in trend_audit (trend_exact.h), a K-th difference no larger than the
// rounding error of its own terms is counted as zero, and the stationarity
// residual is reduced by the rounding error of the terms of D'z2. The duality
// gap includes that residual in full.
inline Fused1dAudit trend_order_audit(const TrendOrderRows& t, const TrendOrderSolver& s, const VectorXd& y,
    const VectorXd* w, double lam, double Atb_scale, VectorXd& z2) {
  const double inf = std::numeric_limits<double>::infinity();
  const int p = (int)y.size(), K = t.K, m = p - K;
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
