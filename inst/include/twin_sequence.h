#ifndef SPARSENAL_TWIN_SEQUENCE_H
#define SPARSENAL_TWIN_SEQUENCE_H
// Newton's method for the TWIN penalty on the first or second differences of a
// sequence, without a design:
//   F(b) = 1/2 ||y - b||^2 + lambda sum_r w_r rho(|(D b)_r|; tau).
//
// Reduced problem. A knot is a position whose difference is not held at zero.
// Between knots b is constant (first differences) or linear (second
// differences), so b is determined by one value B_j for each segment or knot.
// Each difference involves two or three neighboring values, and the Hessian in
// B has two or three nonzero diagonals on each side at most. rho is smooth away
// from zero, so F is smooth in B while no difference at a knot changes sign.
//
// Newton steps. The Hessian includes the curvature rho'' of the penalty when
// the sum is positive definite; otherwise only its positive part, and the step
// grows while F falls, because F is concave along such directions. A step ends
// at the first difference that reaches zero, and this position is then no longer
// a knot. A line search accepts each step, so F decreases.
//
// New knots. With q the dual of trend_exact.h, a position without a knot is
// stationary when |q_i| <= lambda w |kappa_i| rho'(0+), rho'(0+) = 2 / tau. The
// largest violation of each run becomes a knot with the sign of q_i, and the
// steps continue. A new knot whose difference would move to the other sign is
// dropped again.
//
// Positions of the knots. A knot at i and the zero differences next to it can all
// be stationary although a knot at i + 1 or i - 1 has a smaller F, because a
// convex combination of the two has two smaller knots, which cost more. After the
// conditions hold, each knot is therefore moved along the sequence, in steps that
// double while F falls, in the direction given by the slope of q.
//
// The result is a stationary point of F reached by descent from the previous
// lambda. groupfused_twin.h computes its certificate and continues with the
// majorize-minimize stages when it does not pass.
#include "trend_exact.h"
#include "penalty_twin.h"

namespace sparsenal {

// The rows of D along the sequence: order 1 with the row of positions i - 1 and
// i at i, or order 2 with the row centered at i. row[i] = -1 where there is none.
struct SequenceRows {
  bool ok = false;
  int order = 0;
  std::vector<int> row, col;                    // col[i]: column of D at position i
  std::vector<double> x, h, kappa;
};

inline SequenceRows sequence_detect(const Eigen::SparseMatrix<double>& D) {
  SequenceRows out;
  const int p = (int)D.cols(), m = (int)D.rows();
  const TrendRows t = trend_detect(D);
  out.col.resize(p);
  for (int i = 0; i < p; ++i) out.col[i] = i;
  if (t.ok) {
    out.ok = true; out.order = 2; out.row = t.row; out.x = t.x; out.h = t.h; out.kappa = t.kappa;
    if (!t.order.empty()) out.col = t.order;
    return out;
  }
  if (p < 2 || m < 1 || m > p - 1 || D.nonZeros() != 2 * (Eigen::Index)m) return out;
  const Eigen::SparseMatrix<double, Eigen::RowMajor> Dr(D);
  struct End { int to = -1, row = -1; double v = 0.0; };
  std::vector<End> nb(2 * (std::size_t)p);
  auto link = [&](int i, int j, int r, double v) {
    for (int k = 0; k < 2; ++k) { End& e = nb[2 * (std::size_t)i + k]; if (e.to < 0) { e.to = j; e.row = r; e.v = v; return true; } }
    return false;
  };
  for (int r = 0; r < m; ++r) {
    int c[2] = {-1, -1}; double v[2] = {0.0, 0.0}; int nz = 0;
    for (Eigen::SparseMatrix<double, Eigen::RowMajor>::InnerIterator it(Dr, r); it; ++it, ++nz) if (nz < 2) { c[nz] = (int)it.col(); v[nz] = it.value(); }
    if (nz != 2 || !(v[0] * v[1] < 0.0) || std::abs(v[0] + v[1]) > 1e-12 * std::abs(v[0])) return out;
    if (!link(c[0], c[1], r, v[1]) || !link(c[1], c[0], r, v[0])) return out;
  }
  out.row.assign(p, -1); out.kappa.assign(p, 0.0); out.h.assign(p, 1.0); out.x.resize(p);
  std::vector<int> order; order.reserve(p);
  std::vector<char> seen(p, 0);
  for (int i = 0; i < p; ++i) {
    if (seen[i] || nb[2 * (std::size_t)i + 1].to >= 0) continue;
    for (int at = i, from = -1; at >= 0;) {     // `from` is the row used last
      order.push_back(at); seen[at] = 1;
      const End *a = &nb[2 * (std::size_t)at], *b = a + 1, *e = a->to >= 0 && a->row != from ? a : b;
      if (e->to < 0 || seen[e->to]) break;
      out.row[order.size()] = e->row; out.kappa[order.size()] = e->v;
      from = e->row; at = e->to;
    }
  }
  if ((int)order.size() != p) return out;
  out.col = order; for (int i = 0; i < p; ++i) out.x[i] = i;
  out.ok = true; out.order = 1;
  return out;
}

class TwinSequence {
 public:
  TwinSequence(const SequenceRows& t, const VectorXd& y, const VectorXd& w, const TwinPenalty& pen)
      : t_(t), pen_(pen), p_((int)y.size()), first_(t.order == 1), y_(p_), b_(p_, 0.0), q_(p_, 0.0), w_(p_, 0.0) {
    for (int i = 0; i < p_; ++i) { y_[i] = y(t.col[i]); if (t.row[i] >= 0) w_[i] = w(t.row[i]); }
    reset();
  }
  // Knots and values of a given b, in the columns of D.
  void set(const VectorXd& b) {
    double top = 0.0; for (int i = 0; i < p_; ++i) { b_[i] = b(t_.col[i]); top = std::max(top, std::abs(b_[i])); }
    node_.clear(); s_.clear(); B_.clear();
    for (int i = 0; i < p_; ++i) {
      if (end(i) || t_.row[i] < 0) { add(i, 0.0, b_[i]); continue; }
      const double u = first_ ? b_[i] - b_[i - 1] : (b_[i + 1] - b_[i]) / t_.h[i] - (b_[i] - b_[i - 1]) / t_.h[i - 1];
      const double near = 1e-10 * (1.0 + top) * (first_ ? 1.0 : 1.0 / t_.h[i] + 1.0 / t_.h[i - 1]);
      if (std::abs(u) > near) add(i, u * t_.kappa[i] > 0.0 ? 1.0 : -1.0, b_[i]);
    }
  }
  long steps = 0;
  int rounds = 0;

  bool solve(double lam, int max_rounds = 400) {
    lam_ = lam;
    double F = std::numeric_limits<double>::infinity();
    bool single = false;
    for (int it = 0; it < max_rounds; ++it) {
      ++rounds;
      const double Fn = descend();
      if (!std::isfinite(Fn)) return false;
      expand();
      const bool lower = Fn < F - 1e-13 * (1.0 + std::abs(Fn));
      if (!lower && single) return false;
      single = !lower; F = std::min(F, Fn);
      if (enter(single) > 0) continue;
      if (!shift(F)) return true;
      F = std::numeric_limits<double>::infinity(); single = false;
    }
    return false;
  }
  VectorXd beta() const { VectorXd out(p_); for (int i = 0; i < p_; ++i) out(t_.col[i]) = b_[i]; return out; }
  // lambda w rho'(|u|) sign(u) at a knot, q / kappa within its bounds elsewhere.
  VectorXd dual(int m) const {
    VectorXd z = VectorXd::Zero(m);
    for (int i = 0; i < p_; ++i) if (t_.row[i] >= 0) { const double l = bound(i); z(t_.row[i]) = std::min(std::max(q_[i] / t_.kappa[i], -l), l); }
    return z;
  }

  // D b, with the value zero where there is no knot. The product D * beta() has
  // rounding errors there, which the certificate divides by its proximal step,
  // of order tau^2 / lambda.
  VectorXd differences(int m) const {
    VectorXd u = VectorXd::Zero(m);
    for (int j = 0; j < (int)node_.size(); ++j) if (s_[j] != 0.0) u(t_.row[node_[j]]) = diff(B_, j);
    return u;
  }

 private:
  const SequenceRows& t_; const TwinPenalty& pen_;
  int p_; bool first_;
  std::vector<double> y_, b_, q_, w_;
  double lam_ = 0.0;
  std::vector<int> node_; std::vector<double> s_, B_;      // knots, signs of their rows of D b (0: no penalty), values
  std::vector<double> m0_, m1_, m2_, r_;                   // Hessian by diagonals, right-hand side
  std::vector<double> d0_, d1_, c_;                        // loss: diagonals and linear term

  bool end(int i) const { return i == 0 || (!first_ && i == p_ - 1); }
  double bound(int i) const { return lam_ * w_[i] * 2.0 / pen_.tau; }
  void add(int i, double s, double v) { node_.push_back(i); s_.push_back(s); B_.push_back(v); }
  void reset() { for (int i = 0; i < p_; ++i) if (end(i) || t_.row[i] < 0) add(i, 0.0, 0.0); }
  double len(int j) const { return t_.x[node_[j + 1]] - t_.x[node_[j]]; }
  // Coefficients of the row of knot j on the values j - 1, j, j + 1.
  void coef(int j, double& a, double& b, double& c) const {
    const double k = t_.kappa[node_[j]];
    if (first_) { a = -k; b = k; c = 0.0; return; }
    a = k / len(j - 1); c = k / len(j); b = -a - c;
  }
  double diff(const std::vector<double>& B, int j) const {
    const double k = t_.kappa[node_[j]];
    return first_ ? k * (B[j] - B[j - 1]) : k * ((B[j + 1] - B[j]) / len(j) - (B[j] - B[j - 1]) / len(j - 1));
  }
  // 1/2 ||y - b||^2 in the values: diagonal d0, off-diagonal d1, linear term c.
  void loss() {
    const int n = (int)node_.size();
    d0_.assign(n, 0.0); d1_.assign(n, 0.0); c_.assign(n, 0.0);
    for (int j = 0; j < n; ++j) {
      const int a = node_[j], e = j + 1 < n ? node_[j + 1] : p_;
      if (first_) { d0_[j] = e - a; for (int i = a; i < e; ++i) c_[j] += y_[i]; continue; }
      d0_[j] += 1.0; c_[j] += y_[a];
      if (j + 1 == n) break;
      const double L = len(j);
      for (int i = a + 1; i < e; ++i) {
        const double v = (t_.x[i] - t_.x[a]) / L, u = 1.0 - v;
        d0_[j] += u * u; d1_[j] += u * v; d0_[j + 1] += v * v; c_[j] += u * y_[i]; c_[j + 1] += v * y_[i];
      }
    }
  }
  double penalty(const std::vector<double>& B) const {
    double f = 0.0;
    for (int j = 0; j < (int)node_.size(); ++j) if (s_[j] != 0.0) f += lam_ * w_[node_[j]] * pen_.rho(std::abs(diff(B, j)));
    return f;
  }
  bool factor() {                     // Cholesky factor of the banded matrix in m0, m1, m2 (subdiagonals)
    const int n = (int)m0_.size();
    for (int j = 0; j < n; ++j) {
      const double top = m0_[j];
      if (j > 0) m0_[j] -= m1_[j - 1] * m1_[j - 1];
      if (j > 1) m0_[j] -= m2_[j - 2] * m2_[j - 2];
      if (!(m0_[j] > 1e-12 * std::abs(top)) || !std::isfinite(m0_[j])) return false;
      m0_[j] = std::sqrt(m0_[j]);
      if (j + 1 < n) { if (j > 0) m1_[j] -= m2_[j - 1] * m1_[j - 1]; m1_[j] /= m0_[j]; }
      if (j + 2 < n) m2_[j] /= m0_[j];
    }
    return true;
  }
  void back(std::vector<double>& d) const {
    const int n = (int)m0_.size();
    for (int j = 0; j < n; ++j) { if (j > 0) d[j] -= m1_[j - 1] * d[j - 1]; if (j > 1) d[j] -= m2_[j - 2] * d[j - 2]; d[j] /= m0_[j]; }
    for (int j = n - 1; j >= 0; --j) { if (j + 1 < n) d[j] -= m1_[j] * d[j + 1]; if (j + 2 < n) d[j] -= m2_[j] * d[j + 2]; d[j] /= m0_[j]; }
  }
  void hessian(bool positive) {
    const int n = (int)node_.size();
    m0_ = d0_; m1_ = d1_; m2_.assign(n, 0.0);
    for (int j = 0; j < n; ++j) {
      if (s_[j] == 0.0) continue;
      double k = lam_ * w_[node_[j]] * pen_.rho_second(std::abs(diff(B_, j)));
      if (positive) k = std::max(k, 0.0);
      if (k == 0.0) continue;
      double a, b, c; coef(j, a, b, c);
      m0_[j - 1] += k * a * a; m0_[j] += k * b * b; m1_[j - 1] += k * a * b;
      if (!first_) { m0_[j + 1] += k * c * c; m1_[j] += k * b * c; m2_[j - 1] += k * a * c; }
    }
  }
  void drop(const std::vector<char>& out) {
    std::size_t k = 0; const int n = (int)node_.size();
    std::vector<double> B = B_;
    if (first_) {                      // joined segments take their mean
      double size = 0.0, sum = 0.0;
      for (int j = 0; j < n; ++j) {
        if (!out[j]) { size = 0.0; sum = 0.0; ++k; }
        size += d0_[j]; sum += d0_[j] * B_[j]; B[k - 1] = sum / size;
      }
      k = 0;
    }
    for (int j = 0; j < n; ++j) if (!out[j]) { node_[k] = node_[j]; s_[k] = s_[j]; B[k] = first_ ? B[k] : B_[j]; ++k; }
    node_.resize(k); s_.resize(k); B.resize(k); B_.swap(B);
    loss();
  }
  // Newton steps on the current knots; returns F.
  double descend() {
    loss();
    double yy = 0.0; for (double v : y_) yy += 0.5 * v * v;
    double last = std::numeric_limits<double>::infinity();
    int settled = 0;
    std::vector<double> d, g, at, u; std::vector<char> out;
    for (int it = 0; it < 500; ++it) {
      const int n = (int)node_.size();
      g.assign(n, 0.0); u.assign(n, 0.0); out.assign(n, 0);
      double F = yy;
      for (int j = 0; j < n; ++j) {
        double v = d0_[j] * B_[j];
        F += (0.5 * d0_[j] * B_[j] - c_[j]) * B_[j];
        if (j + 1 < n) { v += d1_[j] * B_[j + 1]; F += d1_[j] * B_[j] * B_[j + 1]; }
        if (j > 0) v += d1_[j - 1] * B_[j - 1];
        g[j] += v - c_[j];
        if (s_[j] == 0.0) continue;
        u[j] = diff(B_, j);
        if (s_[j] * u[j] < 0.0) u[j] = 0.0;
        const double t = std::abs(u[j]), l = lam_ * w_[node_[j]];
        const double e = l * (t > 0.0 ? pen_.rho_prime(t) : 2.0 / pen_.tau) * s_[j];
        F += l * pen_.rho(t);
        double a, b, c; coef(j, a, b, c);
        g[j - 1] += e * a; g[j] += e * b; if (!first_) g[j + 1] += e * c;
      }
      last = F;
      ++steps;
      hessian(false);
      bool plain = !factor();
      if (plain) { hessian(true); if (!factor()) return std::numeric_limits<double>::quiet_NaN(); }
      d.resize(n); for (int j = 0; j < n; ++j) d[j] = -g[j];
      back(d);
      double slope = 0.0; for (int j = 0; j < n; ++j) slope += g[j] * d[j];
      if (!std::isfinite(slope)) return std::numeric_limits<double>::quiet_NaN();
      // Knots at zero that would move to the other sign.
      bool wrong = false;
      for (int j = 0; j < n; ++j) if (s_[j] != 0.0 && u[j] == 0.0 && !(s_[j] * diff(d, j) > 0.0)) { out[j] = 1; wrong = true; }
      if (wrong) { drop(out); continue; }
      const double rounding = 1e-14 * (1.0 + yy);
      if (!(slope < 0.0)) break;
      if (-slope <= rounding && ++settled > 2) break;
      double limit = std::numeric_limits<double>::infinity();
      for (int j = 0; j < n; ++j) if (s_[j] != 0.0) { const double e = s_[j] * diff(d, j); if (e < 0.0) limit = std::min(limit, -std::abs(u[j]) / e); }
      // F along the step, as a change, which is exact to its own rounding error.
      double gl = 0.0, dd = 0.0;
      for (int j = 0; j < n; ++j) {
        double v = d0_[j] * d[j], r = d0_[j] * B_[j] - c_[j];
        if (j + 1 < n) { v += d1_[j] * d[j + 1]; r += d1_[j] * B_[j + 1]; }
        if (j > 0) { v += d1_[j - 1] * d[j - 1]; r += d1_[j - 1] * B_[j - 1]; }
        gl += r * d[j]; dd += v * d[j];
      }
      const double P0 = penalty(B_);
      auto change = [&](double s) {
        at.resize(n); for (int j = 0; j < n; ++j) at[j] = B_[j] + s * d[j];
        return s * gl + 0.5 * s * s * dd + penalty(at) - P0;
      };
      double s = std::min(1.0, limit), f = 0.0; bool moved = false;
      for (int h = 0; h < 40; ++h, s *= 0.5) { f = change(s); if (f <= 1e-4 * s * slope + rounding) { moved = true; break; } }
      if (!moved) break;
      if (plain) while (s < limit) { const double s2 = std::min(2.0 * s, limit), f2 = change(s2); if (!(f2 < f)) break; f = f2; s = s2; }
      change(s); B_ = at; last = F + f;
      if (s >= limit) {
        for (int j = 0; j < n; ++j) if (s_[j] != 0.0) {
          const double e = s_[j] * diff(d, j);
          out[j] = e < 0.0 && -std::abs(u[j]) / e <= limit * (1.0 + 1e-12);
        }
        drop(out);
      }
    }
    return last;
  }
  // b and q from the values.
  void expand() {
    const int n = (int)node_.size();
    for (int j = 0; j < n; ++j) {
      const int a = node_[j], e = j + 1 < n ? node_[j + 1] : p_;
      const double sl = first_ || j + 1 == n ? 0.0 : (B_[j + 1] - B_[j]) / len(j);
      for (int i = a; i < e; ++i) b_[i] = B_[j] + sl * (t_.x[i] - t_.x[a]);
    }
    // First differences: q_i = -sum_{l < i} (y_l - b_l), from y - b = D'z.
    double S = 0.0, q = 0.0;
    for (int i = 0; i < p_; ++i) {
      if (first_) { q_[i] = -S; S += y_[i] - b_[i]; } else { q_[i] = q; S += y_[i] - b_[i]; q += t_.h[i] * S; }
    }
    // At a knot q equals kappa lambda w rho'(|u|) sign(u) up to a rounding error of
    // the cumulative sums. As in trend_exact.h, the line through the errors at two
    // neighboring knots is subtracted from q between them.
    auto exact = [&](int j) {
      const int i = node_[j];
      return s_[j] == 0.0 ? 0.0 : t_.kappa[i] * lam_ * w_[i] * pen_.rho_prime(std::abs(diff(B_, j))) * s_[j];
    };
    double to = exact(0), e0 = q_[0] - to;
    for (int j = 0; j < n; ++j) {
      const int a = node_[j], e = j + 1 < n ? node_[j + 1] : p_;
      const double next = j + 1 < n ? exact(j + 1) : 0.0, e1 = j + 1 < n ? q_[e] - next : first_ ? -S : 0.0;
      const double L = j + 1 < n ? len(j) : (double)(p_ - a);
      for (int i = a + 1; i < e; ++i) { const double v = (t_.x[i] - t_.x[a]) / L; q_[i] -= (1.0 - v) * e0 + v * e1; }
      q_[a] = to; to = next; e0 = e1;
    }
  }
  // Moves knot j to position `to` when F, minimized again from there, is smaller.
  bool move(std::size_t j, int to, double& F) {
    const int lo = node_[j - 1], hi = j + 1 < node_.size() ? node_[j + 1] : p_;
    if (to <= lo || to >= hi || t_.row[to] < 0) return false;
    const std::vector<int> nd = node_; const std::vector<double> ns = s_, nB = B_;
    node_[j] = to;
    if (!first_) B_[j] = b_[to];
    const double Fn = descend();
    if (std::isfinite(Fn) && Fn < F - 1e-9 * (1.0 + std::abs(F))) { F = Fn; expand(); return true; }
    node_ = nd; s_ = ns; B_ = nB;
    return false;
  }
  // Moves every knot while F falls; true when one was moved.
  bool shift(double& F) {
    bool any = false;
    for (std::size_t j = 1; j < node_.size(); ++j) {
      if (s_[j] == 0.0) continue;
      const int at = node_[j];
      const double up = (diff(B_, (int)j) * t_.kappa[at]) * (q_[std::min(at + 1, p_ - 1)] - q_[at - 1]);
      bool moved = false;
      for (int side = 0, dir = up > 0.0 ? 1 : -1; side < 2 && !moved; ++side, dir = -dir)
        for (int step = 1; j < node_.size() && s_[j] != 0.0;) {
          if (move(j, node_[j] + dir * step, F)) { moved = true; step *= 2; }
          else if (step > 1) step = 1;
          else break;
        }
      any = any || moved;
    }
    return any;
  }
  int enter(bool single) {
    const int n = (int)node_.size();
    std::vector<int> at; std::vector<double> size;
    for (int j = 0; j < n; ++j) {
      int best = -1; double bv = 0.0; bool pos = false;
      auto close = [&]() { if (best >= 0) { at.push_back(best); size.push_back(bv); best = -1; bv = 0.0; } };
      for (int i = node_[j] + 1; i < (j + 1 < n ? node_[j + 1] : p_); ++i) {
        const double z = t_.row[i] >= 0 ? q_[i] / t_.kappa[i] : 0.0, l = bound(i), v = std::abs(z) - l;
        if (t_.row[i] >= 0 && v > 1e-13 * l) {
          if (best >= 0 && (z > 0.0) != pos) close();
          if (v / l > bv) { best = i; bv = v / l; pos = z > 0.0; }
        } else close();
      }
      close();
    }
    const int c = (int)at.size();
    if (c == 0) return 0;
    if (single) at = std::vector<int>(1, at[std::max_element(size.begin(), size.end()) - size.begin()]);
    std::vector<int> nd = std::move(node_); std::vector<double> ns = std::move(s_), nB = std::move(B_);
    node_.clear(); s_.clear(); B_.clear();
    std::size_t k = 0;
    for (int j = 0; j < n; ++j) {
      add(nd[j], ns[j], nB[j]);
      while (k < at.size() && (j + 1 == n || at[k] < nd[j + 1])) { add(at[k], q_[at[k]] / t_.kappa[at[k]] > 0.0 ? 1.0 : -1.0, b_[at[k]]); ++k; }
    }
    return c;
  }
};

}  // namespace sparsenal
#endif
