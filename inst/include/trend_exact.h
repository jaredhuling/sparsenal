#ifndef SPARSENAL_TREND_EXACT_H
#define SPARSENAL_TREND_EXACT_H
// Exact solver for Gaussian linear trend filtering (x = NULL, second
// differences) by a working set of knots, in O(p) operations per step.
//
// Problem. For y in R^p, weights w_i > 0 and positions x_1 < ... < x_p with
// gaps h_i = x_{i+1} - x_i,
//   minimize  F(b) = 1/2 sum_i w_i (b_i - y_i)^2 + sum_i theta_i |kink_i(b)|,
//   kink_i(b) = (b_{i+1} - b_i) / h_i - (b_i - b_{i-1}) / h_{i-1},  1 < i < p.
// A row (a, -(a + d), d) of D on (i-1, i, i+1) with a d > 0 is kappa kink_i with
// a = kappa / h_{i-1} and d = kappa / h_i, so theta_i = lambda |kappa_i|, and
// the gaps follow from the rows up to one scale. An interior point without a
// row has theta_i = 0 and is always a knot; several series stacked in one D
// have two such points at each border.
//
// Fixed knots and signs. When only the points t_0 = 1 < t_1 < ... < t_q = p may
// have a nonzero kink, b is linear between them and is determined by its values
// there. In this basis of hat functions the problem with |kink_i| replaced by
// s_i kink_i is a tridiagonal positive definite system. Its condition number
// does not grow with the length of the segments, unlike that of D D'.
//
// Optimality. The conditions are w (y - b) = sum_i q_i d kink_i / d b with
// |q_i| <= theta_i, and q_i = theta_i sign(kink_i) at a kink. With
// S_i = sum_{l <= i} w_l (y_l - b_l) they give q_{i+1} = q_i + h_i S_i, q_1 = 0.
//
// Iteration. Minimize over the current knots, then add the point of largest
// violation in each run of points with |q_i| > theta_i, and repeat. For given
// knots, all knots with a wrong sign are first dropped together, the primal-dual
// active-set step of Han and Curtis (2015, arXiv:1508.02452) for trend
// filtering, who note that it can cycle; it is kept only when it does not raise
// F. Otherwise the classical active-set method for the same reduced problem is
// used: move toward the solution for the current signs, stop at the first kink
// that reaches zero, drop it, and repeat. When a round with several new knots
// does not lower F, the round is repeated with the single largest violation.
// F therefore decreases at each accepted round, so no set of knots and signs
// recurs and the iteration is finite. In floating point the decrease of F can
// fall below its rounding error while |q_i| still exceeds theta_i visibly, so a
// round that leaves F unchanged to a relative 1e-12 is also accepted when it
// lowers the largest relative violation by a tenth.
#include "fused1d_exact.h"      // Fused1dAudit, GenlassoResult, the certificate and stop rules
#include <Eigen/SparseCore>
#include <vector>
#include <cmath>
#include <limits>
#include <algorithm>

namespace sparsenal {

struct TrendRows {
  bool ok = false;
  int rows = 0;
  std::vector<int> row;         // row of D centered at i, -1 when there is none
  std::vector<int> order;       // column of D at position i; empty when the columns are in order
  std::vector<double> x, h, kappa;
};

// Positions of the columns of D along its series. The middle column of a row is
// the one whose entry has the opposite sign of the other two, and it is next to
// both of them. The positions follow from these pairs when every column has at
// most two neighbors and there is no cycle. false when D has another pattern.
inline bool trend_order(const Eigen::SparseMatrix<double, Eigen::RowMajor>& Dr, std::vector<int>& order) {
  const int p = (int)Dr.cols(), m = (int)Dr.rows();
  std::vector<int> nb(2 * (size_t)p, -1);
  auto link = [&](int i, int j) {
    for (int k = 0; k < 2; ++k) { int& e = nb[2 * (size_t)i + k]; if (e == j) return true; if (e < 0) { e = j; return true; } }
    return false;
  };
  for (int r = 0; r < m; ++r) {
    int c[3]; double v[3]; int nz = 0;
    for (Eigen::SparseMatrix<double, Eigen::RowMajor>::InnerIterator it(Dr, r); it; ++it) {
      if (nz < 3) { c[nz] = (int)it.col(); v[nz] = it.value(); }
      ++nz;
    }
    if (nz != 3) return false;
    const int k = v[0] * v[1] > 0.0 ? 2 : v[0] * v[2] > 0.0 ? 1 : 0;
    for (int l = 0; l < 3; ++l) if (l != k && !(link(c[k], c[l]) && link(c[l], c[k]))) return false;
  }
  order.clear(); order.reserve(p);
  std::vector<char> seen(p, 0);
  for (int i = 0; i < p; ++i) {
    if (seen[i] || nb[2 * (size_t)i + 1] >= 0) continue;       // start at an end of a series
    for (int at = i, from = -1; at >= 0;) {
      order.push_back(at); seen[at] = 1;
      const int a = nb[2 * (size_t)at], b = nb[2 * (size_t)at + 1], to = a == from ? b : a;
      from = at; at = to;
    }
  }
  return (int)order.size() == p;                               // false when there is a cycle
}

inline TrendRows trend_detect(const Eigen::SparseMatrix<double>& D) {
  TrendRows out;
  const int p = D.cols(), m = D.rows();
  if (p < 3 || m < 1 || m > p - 2 || D.nonZeros() != 3 * (Eigen::Index)m) return out;
  const Eigen::SparseMatrix<double, Eigen::RowMajor> Dr(D);
  std::vector<int> order, place(p);
  if (!trend_order(Dr, order)) return out;
  bool moved = false;
  for (int i = 0; i < p; ++i) { place[order[i]] = i; moved = moved || order[i] != i; }
  std::vector<double> a(p, 0.0), d(p, 0.0);
  out.row.assign(p, -1); out.rows = m;
  for (int r = 0; r < m; ++r) {
    int c[3]; double v[3]; int nz = 0;
    for (Eigen::SparseMatrix<double, Eigen::RowMajor>::InnerIterator it(Dr, r); it; ++it, ++nz) {
      c[nz] = place[it.col()]; v[nz] = it.value();
      for (int l = nz; l > 0 && c[l] < c[l - 1]; --l) { std::swap(c[l], c[l - 1]); std::swap(v[l], v[l - 1]); }
    }
    if (c[1] != c[0] + 1 || c[2] != c[0] + 2 || !(v[0] * v[2] > 0.0) || out.row[c[1]] >= 0) return out;
    if (!(std::abs(v[0] + v[1] + v[2]) <= 1e-12 * std::abs(v[1]))) return out;
    out.row[c[1]] = r; a[c[1]] = v[0]; d[c[1]] = v[2];
  }
  if (moved) out.order = order;
  out.h.assign(p, 1.0); out.x.assign(p, 0.0); out.kappa.assign(p, 0.0);
  double lo = 1.0, hi = 1.0;
  for (int i = 1; i < p - 1; ++i) {
    out.h[i] = out.row[i] >= 0 ? out.h[i - 1] * (a[i] / d[i]) : out.h[i - 1];
    lo = std::min(lo, out.h[i]); hi = std::max(hi, out.h[i]);
    if (out.row[i] >= 0) out.kappa[i] = a[i] * out.h[i - 1];
  }
  if (!(lo > 0.0) || !std::isfinite(hi) || hi > 1e10 * lo) return out;
  for (int i = 1; i < p; ++i) out.x[i] = out.x[i - 1] + out.h[i - 1];
  out.ok = true;
  return out;
}

// Between the columns of D and the positions along its series.
inline VectorXd trend_place(const TrendRows& t, const VectorXd& v) {
  VectorXd out(v.size());
  for (int i = 0; i < v.size(); ++i) out(i) = v(t.order[i]);
  return out;
}
inline VectorXd trend_columns(const TrendRows& t, const VectorXd& v) {
  if (t.order.empty()) return v;
  VectorXd out(v.size());
  for (int i = 0; i < v.size(); ++i) out(t.order[i]) = v(i);
  return out;
}

class TrendSolver {
 public:
  TrendSolver(const TrendRows& t, const VectorXd& y, const VectorXd* w)
      : b(y.size()), t_(t), y_(y), w_(w), p_((int)y.size()), theta_(p_, 0.0), q_(p_, 0.0) {
    for (int i = 0; i < p_; ++i) if (i == 0 || i == p_ - 1 || t_.row[i] < 0) { node_.push_back(i); s_.push_back(0.0); }
  }
  // Starts from the knots of a dual z2 of the rows of D: the rows at +-lam.
  void start(const VectorXd& z2, double lam) {
    node_.clear(); s_.clear(); B_.clear(); seg_.clear();
    for (int i = 0; i < p_; ++i) {
      if (i == 0 || i == p_ - 1 || t_.row[i] < 0) { node_.push_back(i); s_.push_back(0.0); continue; }
      const double v = z2(t_.row[i]);
      if (std::abs(v) >= lam * (1.0 - 1e-10)) { node_.push_back(i); s_.push_back((v > 0.0) == (t_.kappa[i] > 0.0) ? 1.0 : -1.0); }
    }
  }
  VectorXd b;                       // solution
  long rounds = 0, faces = 0, stepwise = 0;
  const std::vector<double>& q() const { return q_; }
  const std::vector<int>& node() const { return node_; }
  const std::vector<double>& sign() const { return s_; }

  // Solves at one lambda from the current knots and signs; false when no point
  // satisfying the conditions was reached (the caller's certificate decides).
  bool solve(double lam, int max_rounds = 5000) {
    for (int i = 0; i < p_; ++i) theta_[i] = lam * std::abs(t_.kappa[i]);
    if (B_.empty()) face(B_);
    double F = std::numeric_limits<double>::infinity(), V = F;
    bool single = false;
    std::vector<int> node0; std::vector<double> s0, B0;
    for (int it = 0; it < max_rounds; ++it) {
      ++rounds;
      reduced();
      const double Fn = expand();
      violations(0);
      if (!(Fn < F || (Fn <= F * (1.0 + 1e-12) && worst_ <= 0.9 * V))) {
        node_ = node0; s_ = s0; B_ = B0; seg_.clear();
        expand();
        if (single) { refine(); return violations(0) == 0; }
        single = true; violations(1);
        continue;
      }
      F = std::min(F, Fn); V = worst_; node0 = node_; s0 = s_; B0 = B_; single = false;
      if (violations(2) == 0) { refine(); return true; }
    }
    return false;
  }

 private:
  struct Seg { int a = -1, b = -1; double aa = 0, ab = 0, bb = 0, ay = 0, by = 0; };   // interior points only
  const TrendRows& t_; const VectorXd& y_; const VectorXd* w_; int p_;
  std::vector<double> theta_, q_;
  std::vector<int> node_; std::vector<double> s_, B_;
  std::vector<Seg> seg_, old_;
  std::vector<double> dg_, od_, rh_;
  double worst_ = 0.0;              // largest relative violation at the last check

  double wt(int i) const { return w_ ? (*w_)(i) : 1.0; }

  // Sums over the interior of each segment, reused for segments that did not change.
  void segments() {
    const int q = (int)node_.size() - 1;
    old_.swap(seg_); seg_.resize(q);
    std::size_t k = 0;
    for (int j = 0; j < q; ++j) {
      const int a = node_[j], e = node_[j + 1];
      while (k < old_.size() && old_[k].a < a) ++k;
      if (k < old_.size() && old_[k].a == a && old_[k].b == e) { seg_[j] = old_[k]; continue; }
      Seg g; g.a = a; g.b = e;
      const double xa = t_.x[a], L = t_.x[e] - xa;
      for (int i = a + 1; i < e; ++i) {
        const double v = (t_.x[i] - xa) / L, u = 1.0 - v, w = wt(i);
        g.aa += w * u * u; g.ab += w * u * v; g.bb += w * v * v; g.ay += w * u * y_(i); g.by += w * v * y_(i);
      }
      seg_[j] = g;
    }
  }
  double len(int j) const { return t_.x[node_[j + 1]] - t_.x[node_[j]]; }
  double kink(const std::vector<double>& B, int j) const { return (B[j + 1] - B[j]) / len(j) - (B[j] - B[j - 1]) / len(j - 1); }

  // Minimizer for the current knots and signs, as values at the knots.
  void face(std::vector<double>& B) {
    ++faces; segments();
    const int n = (int)node_.size();
    dg_.resize(n); od_.assign(n, 0.0); rh_.resize(n);
    for (int j = 0; j < n; ++j) { const double w = wt(node_[j]); dg_[j] = w; rh_[j] = w * y_(node_[j]); }
    for (int j = 0; j + 1 < n; ++j) {
      dg_[j] += seg_[j].aa; dg_[j + 1] += seg_[j].bb; od_[j] = seg_[j].ab; rh_[j] += seg_[j].ay; rh_[j + 1] += seg_[j].by;
    }
    for (int j = 1; j + 1 < n; ++j) {
      const double g = theta_[node_[j]] * s_[j];
      if (g == 0.0) continue;
      const double l = g / len(j - 1), r = g / len(j);
      rh_[j - 1] -= l; rh_[j] += l + r; rh_[j + 1] -= r;
    }
    for (int j = 1; j < n; ++j) dg_[j] -= od_[j - 1] / dg_[j - 1] * od_[j - 1];
    back(B);
  }
  // Solves the factored tridiagonal system for the right-hand side rh_.
  void back(std::vector<double>& B) {
    const int n = (int)dg_.size();
    for (int j = 1; j < n; ++j) rh_[j] -= od_[j - 1] / dg_[j - 1] * rh_[j - 1];
    B.resize(n);
    B[n - 1] = rh_[n - 1] / dg_[n - 1];
    for (int j = n - 2; j >= 0; --j) B[j] = (rh_[j] - od_[j] * B[j + 1]) / dg_[j];
  }
  // Iterative refinement for the current knots and signs: the gradient is formed
  // from the residuals y - b themselves instead of the sums of w y over the
  // segments. With lambda of order p^2 on long series the unrefined solution
  // meets q_i = theta_i s_i only to a relative 1e-11, which is large next to y.
  void refine() {
    const int n = (int)node_.size();
    std::vector<double> B, d; face(B);
    for (int it = 0; it < 2; ++it) {
      std::fill(rh_.begin(), rh_.end(), 0.0);
      for (int j = 0; j < n; ++j) { const int i = node_[j]; rh_[j] += wt(i) * (y_(i) - B[j]); }
      for (int j = 0; j + 1 < n; ++j) {
        const int a = node_[j], e = node_[j + 1]; const double xa = t_.x[a], L = t_.x[e] - xa, sl = (B[j + 1] - B[j]) / L;
        double u0 = 0.0, u1 = 0.0;
        for (int i = a + 1; i < e; ++i) {
          const double dx = t_.x[i] - xa, r = wt(i) * (y_(i) - (B[j] + sl * dx));
          u1 += r * dx; u0 += r;
        }
        u1 /= L; rh_[j] += u0 - u1; rh_[j + 1] += u1;
      }
      for (int j = 1; j + 1 < n; ++j) {
        const double g = theta_[node_[j]] * s_[j], l = g / len(j - 1), r = g / len(j);
        rh_[j - 1] -= l; rh_[j] += l + r; rh_[j + 1] -= r;
      }
      back(d);
      for (int j = 0; j < n; ++j) B[j] += d[j];
    }
    std::vector<char> out;
    if (wrong(B, out) == 0) { B_ = B; expand(); }
  }
  // F at values B for the current knots, up to the constant sum w y^2 / 2.
  double objective(const std::vector<double>& B) const {
    const int n = (int)node_.size(); double f = 0.0;
    for (int j = 0; j < n; ++j) f += wt(node_[j]) * B[j] * (0.5 * B[j] - y_(node_[j]));
    for (int j = 0; j + 1 < n; ++j) {
      const Seg& g = seg_[j];
      f += 0.5 * (g.aa * B[j] * B[j] + g.bb * B[j + 1] * B[j + 1]) + g.ab * B[j] * B[j + 1] - g.ay * B[j] - g.by * B[j + 1];
    }
    for (int j = 1; j + 1 < n; ++j) f += theta_[node_[j]] * std::abs(kink(B, j));
    return f;
  }
  void drop(const std::vector<char>& out, std::vector<double>* B) {
    std::size_t k = 0;
    for (std::size_t j = 0; j < node_.size(); ++j)
      if (!out[j]) { node_[k] = node_[j]; s_[k] = s_[j]; if (B) (*B)[k] = (*B)[j]; ++k; }
    node_.resize(k); s_.resize(k); if (B) B->resize(k);
  }
  int wrong(const std::vector<double>& B, std::vector<char>& out) const {
    const int n = (int)node_.size(); int c = 0; out.assign(n, 0);
    for (int j = 1; j + 1 < n; ++j) if (s_[j] != 0.0 && !(s_[j] * kink(B, j) > 0.0)) { out[j] = 1; ++c; }
    return c;
  }

  // Minimizes F over the current knots, starting from B_ (values at the knots).
  void reduced() {
    std::vector<char> out; std::vector<double> B;
    const std::vector<int> node0 = node_; const std::vector<double> s0 = s_, B0 = B_;
    segments();
    const double F0 = objective(B0);
    bool consistent = false;
    for (int it = 0; it < 50; ++it) {
      face(B);
      if (wrong(B, out) == 0) { consistent = true; break; }
      drop(out, nullptr);
    }
    if (consistent && objective(B) <= F0) { B_ = B; return; }
    ++stepwise;
    node_ = node0; s_ = s0; B_ = B0;
    for (;;) {
      face(B);
      if (wrong(B, out) == 0) { B_ = B; return; }
      const int n = (int)node_.size(); double t = 1.0;
      std::vector<double> at(n, 2.0);
      for (int j = 1; j + 1 < n; ++j) if (out[j]) {
        const double c = std::max(0.0, s_[j] * kink(B_, j)), e = s_[j] * kink(B, j);
        at[j] = c - e > 0.0 ? c / (c - e) : 0.0; t = std::min(t, at[j]);
      }
      for (int j = 0; j < n; ++j) { B_[j] += t * (B[j] - B_[j]); out[j] = at[j] <= t; }
      drop(out, &B_);
    }
  }
  // b and q from the values at the knots; returns F.
  double expand() {
    const int n = (int)node_.size(); double f = 0.0;
    for (int j = 0; j + 1 < n; ++j) {
      const int a = node_[j], e = node_[j + 1]; const double xa = t_.x[a], sl = (B_[j + 1] - B_[j]) / len(j);
      for (int i = a; i < e; ++i) b(i) = B_[j] + sl * (t_.x[i] - xa);
    }
    b(p_ - 1) = B_[n - 1];
    double S = 0.0, q = 0.0;
    for (int i = 0; i < p_; ++i) {
      q_[i] = q; const double r = y_(i) - b(i), wr = wt(i) * r;
      f += 0.5 * wr * r; S += wr; q += t_.h[i] * S;
    }
    for (int j = 1; j + 1 < n; ++j) f += theta_[node_[j]] * std::abs(kink(B_, j));
    // At a knot q equals theta_i s_i up to a rounding error e_j of the cumulative
    // sums. The line through (t_j, e_j) and (t_{j+1}, e_{j+1}) is subtracted from
    // q between the two knots, so that q has its exact value at the knots without
    // a jump next to them.
    double e0 = q_[0];
    for (int j = 0; j + 1 < n; ++j) {
      const int a = node_[j], e = node_[j + 1]; const double to = theta_[e] * s_[j + 1], e1 = q_[e] - to;
      if (e0 != 0.0 || e1 != 0.0) {
        const double xa = t_.x[a], L = len(j);
        for (int i = a + 1; i < e; ++i) { const double v = (t_.x[i] - xa) / L; q_[i] -= (1.0 - v) * e0 + v * e1; }
      }
      q_[e] = to; e0 = e1;
    }
    return f;
  }
  // Number of runs of points with |q_i| > theta_i. add = 2 makes the point of
  // largest violation in each run a knot with the sign of q_i, add = 1 only the
  // one with the largest relative violation, add = 0 none.
  int violations(int add) {
    const int n = (int)node_.size();
    std::vector<int> at; std::vector<double> size;
    for (int j = 0; j + 1 < n; ++j) {
      int best = -1; double bv = 0.0; bool pos = false;
      auto close = [&]() { if (best >= 0) { at.push_back(best); size.push_back(bv / theta_[best]); best = -1; bv = 0.0; } };
      for (int i = node_[j] + 1; i < node_[j + 1]; ++i) {
        const double v = std::abs(q_[i]) - theta_[i];
        if (v > 1e-13 * theta_[i]) {
          const bool up = q_[i] > 0.0;
          if (best >= 0 && up != pos) close();
          if (v > bv) { best = i; bv = v; pos = up; }
        } else close();
      }
      close();
    }
    const int c = (int)at.size();
    worst_ = 0.0;
    for (const double v : size) worst_ = std::max(worst_, v);
    if (add == 0 || c == 0) return c;
    if (add == 1) { const int k = (int)(std::max_element(size.begin(), size.end()) - size.begin()); at = std::vector<int>(1, at[k]); }
    std::vector<int> nd; std::vector<double> ns, nB; std::size_t k = 0;
    for (int j = 0; j < n; ++j) {
      nd.push_back(node_[j]); ns.push_back(s_[j]); nB.push_back(B_[j]);
      while (j + 1 < n && k < at.size() && at[k] < node_[j + 1]) {
        nd.push_back(at[k]); ns.push_back(q_[at[k]] > 0.0 ? 1.0 : -1.0); nB.push_back(b(at[k])); ++k;
      }
    }
    node_.swap(nd); s_.swap(ns); B_.swap(nB);
    return c;
  }
};

// The dual z2 = q / kappa of the rows of D (lambda times the sign at a knot,
// clipped to [-lambda, lambda] elsewhere), and from it genlasso_kkt
// (inst/include/genlasso_certificate.h) and the duality gap of fused1d_audit,
// in one pass over the series instead of products with D. A second difference
// no larger than the rounding error of its own four terms is counted as zero:
// between knots b is linear up to rounding, and lambda (of order p^2) times the
// sum of p such errors would otherwise exceed the tolerance on long series. For
// the same reason the stationarity residual is reduced by the rounding error of
// the terms of D'z2, which alone is 1e-5 at p = 1e6. The duality gap includes
// that residual in full.
inline Fused1dAudit trend_audit(const TrendRows& t, const TrendSolver& s, const VectorXd& y,
    const VectorXd* w, double lam, double Atb_scale, VectorXd& z2) {
  const double inf = std::numeric_limits<double>::infinity();
  const int p = (int)y.size();
  const VectorXd& b = s.b;
  std::vector<double> z(p, 0.0);
  for (int i = 1; i + 1 < p; ++i) if (t.row[i] >= 0) z[i] = std::min(std::max(s.q()[i] / t.kappa[i], -lam), lam);
  for (std::size_t j = 0; j < s.node().size(); ++j) {
    const int i = s.node()[j];
    if (s.sign()[j] != 0.0) z[i] = t.kappa[i] > 0.0 ? lam * s.sign()[j] : -lam * s.sign()[j];
  }
  const double unit = 4.0 * std::numeric_limits<double>::epsilon();
  double bmax = 0.0, dmax = 0.0, station = 0.0, pd = 0.0, rss = 0.0, pen = 0.0, comp = 0.0, bound = 0.0;
  for (int i = 0; i < p; ++i) {
    const double wi = w ? (*w)(i) : 1.0, d = y(i) - b(i);
    const double v0 = i > 1 ? t.kappa[i - 1] * z[i - 1] / t.h[i - 1] : 0.0;
    const double v1 = i > 0 && i + 1 < p ? t.kappa[i] * z[i] * (1.0 / t.h[i - 1] + 1.0 / t.h[i]) : 0.0;
    const double v2 = i + 2 < p ? t.kappa[i + 1] * z[i + 1] / t.h[i] : 0.0;
    const double r = wi * d - (v0 - v1 + v2);
    bmax = std::max(bmax, std::abs(b(i)));
    station = std::max(station, std::abs(r) - unit * (std::abs(v0) + std::abs(v1) + std::abs(v2)));
    rss += wi * d * d; bound += 0.5 * r * r / wi;
    if (i > 0 && i + 1 < p && t.row[i] >= 0) {
      double Db = t.kappa[i] * ((b(i + 1) - b(i)) / t.h[i] - (b(i) - b(i - 1)) / t.h[i - 1]);
      const double size = std::abs(t.kappa[i]) * ((std::abs(b(i + 1)) + std::abs(b(i))) / t.h[i] + (std::abs(b(i)) + std::abs(b(i - 1))) / t.h[i - 1]);
      if (std::abs(Db) <= unit * size) Db = 0.0;
      const double c = std::max(0.0, lam * std::abs(Db) - z[i] * Db);
      dmax = std::max(dmax, std::abs(Db));
      // |Db - S(Db + z, lam)| for |z| <= lam, without adding Db to a z of order p^2
      pd = std::max(pd, std::min(std::abs(Db), Db > 0.0 ? lam - z[i] : lam + z[i]));
      pen += lam * std::abs(Db); comp += c; bound += c;
    }
  }
  z2.setZero(t.rows);
  for (int i = 0; i < p; ++i) if (t.row[i] >= 0) z2(t.row[i]) = z[i];
  Fused1dAudit out{inf, inf, rss};
  if (!b.allFinite() || !z2.allFinite() || !std::isfinite(rss)) return out;
  const double F = 0.5 * rss + pen;
  const double kkt = std::max(std::max(station / (1.0 + bmax + Atb_scale), pd / (1.0 + dmax)), comp / (1.0 + F));
  if (std::isfinite(kkt)) out.kkt = kkt;
  if (std::isfinite(F) && std::isfinite(bound)) out.gap = F > 0.0 ? bound / F : (bound == 0.0 ? 0.0 : inf);
  return out;
}

// Path over lambda with the per-point certificate and stop rules of fused1d_path.
inline std::vector<GenlassoResult> trend_path(const TrendRows& t, const VectorXd& y_columns,
    const VectorXd& lambda, double tol, PathStop& stop, const VectorXd* w_columns,
    std::vector<Fused1dAudit>& audits) {
  VectorXd y_place, w_place;
  if (!t.order.empty()) { y_place = trend_place(t, y_columns); if (w_columns) w_place = trend_place(t, *w_columns); }
  const VectorXd& y = t.order.empty() ? y_columns : y_place;
  const VectorXd* w = w_columns && !t.order.empty() ? &w_place : w_columns;
  const int p = (int)y.size();
  const double Atb_scale = (w ? VectorXd(w->cwiseProduct(y)) : y).cwiseAbs().maxCoeff();
  TrendSolver solver(t, y, w);
  std::vector<char> seen(p, 0);
  std::vector<GenlassoResult> out;
  for (int j = 0; j < lambda.size(); ++j) {
    DiagnosticPoint diagnostic_point(j);
    diag_algorithm(Algorithm::trend_exact);
    const long before = solver.rounds;
    solver.solve(lambda(j));
    VectorXd z2;
    const Fused1dAudit au = trend_audit(t, solver, y, w, lambda(j), Atb_scale, z2);
    audits.push_back(au);
    int df = 0, ever_active = 0;
    for (int i = 0; i < p; ++i) if (solver.b(i) != 0.0) { ++df; seen[i] = 1; }
    for (int i = 0; i < p; ++i) ever_active += seen[i];
    VectorXd z(p + t.rows); z.head(p).setZero(); z.tail(t.rows) = z2;
    const auto face = genlasso_face_signature(z, p, 0.0, lambda(j));
    out.push_back(GenlassoResult{trend_columns(t, solver.b), std::move(z), au.kkt, (int)(solver.rounds - before)});
    if (stop.should_stop(df, ever_active, au.rss, au.kkt <= tol, stop.first_face(face, au.kkt <= tol))) break;
  }
  return out;
}

}  // namespace sparsenal
#endif
