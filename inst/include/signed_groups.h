#ifndef SPARSENAL_SIGNED_GROUPS_H
#define SPARSENAL_SIGNED_GROUPS_H
// Groups with a common sign, and other penalties on groups of coefficients
// with constraints on signs, solved in the coefficients themselves.
//
// The structured fit (cox_structured.h) writes a coefficient b_j of such a
// group as the sum of a nonnegative and a nonpositive part, two columns of its
// design. Here b_j is one variable with two units: that of its positive values
// and that of its negative values (the same unit for an ordinary group, none
// where a sign is excluded). With t_g the norm of the coefficients of unit g,
// the objective is
//   F(b) = l(X b + offset) + sum_g P_g(t_g),  P_g the lasso or the MCP.
//
// Each step minimizes the quadratic model of l plus the penalty over a working
// set of coefficients, by proximal steps over blocks of connected units and
// Newton steps on the nonzero coefficients, followed by a line search on F. The
// result is returned in the doubled form with its duals, and is accepted only
// after the checks of the structured fit.

#include "cox_loss.h"
#include "tilted_loss.h"
#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <numeric>
#include <vector>

namespace sparsenal {

template <class Loss>
class SignedGroups {
 public:
  bool valid = false;
  bool unbounded = false;             // the last solve moved to infinity

  // X (n rows used), D, id, w and extra are those of the structured fit;
  // pair[k] is the column of the other part of column k, or -1. Every row of D
  // selects one column, and a column has at most one penalized unit.
  SignedGroups(const Eigen::Ref<const MatrixXd>& X, const Loss& base, const VectorXd& off_, const Eigen::SparseMatrix<double>& D,
               const VectorXi& id, const VectorXd& w_, const VectorXd& extra, const std::vector<int>& pair, double k_)
      : loss(base), off(off_), w(w_), k(k_), n(X.rows()), P(X.cols()), m(D.rows()) {
    if ((int)pair.size() != P || id.size() != m || extra.size() != w.size()) return;
    row.assign(P, -1); held.assign(P, -1); entry.assign(P, 0.0); bar.assign(P, 0.0);
    std::vector<int> count(m, 0), sign(P, 0);
    for (int c = 0; c < P; ++c) for (Eigen::SparseMatrix<double>::InnerIterator it(D, c); it; ++it) {
      const int i = it.row(), g = id(i);
      if (it.value() == 0.0) continue;
      if (++count[i] > 1) return;
      if (w(g) > 0) { if (row[c] >= 0) return; row[c] = i; entry[c] = it.value(); }
      if (extra(g) > 0) { if (held[c] >= 0) return; held[c] = i; bar[c] = it.value(); sign[c] = it.value() > 0 ? 1 : -1; }
    }
    more = extra; unit = id;
    // One variable for each column or pair of columns.
    std::vector<int> root(w.size());
    std::iota(root.begin(), root.end(), 0);
    auto find = [&](int u) { while (root[u] != u) { root[u] = root[root[u]]; u = root[u]; } return u; };
    std::vector<char> seen(P, 0);
    for (int c = 0; c < P; ++c) if (!seen[c]) {
      const int o = pair[c];
      seen[c] = 1;
      int a = c, b = c;                              // columns of the positive and the negative part
      if (o >= 0) {
        if (o >= P || seen[o] || pair[o] != c || sign[c] * sign[o] != -1) return;
        seen[o] = 1;
        if (sign[c] < 0) a = o; else b = o;
        if (std::abs(std::abs(entry[a]) - std::abs(entry[b])) > 1e-12 * std::abs(entry[a])) return;
      } else if (sign[c] > 0) b = -1; else if (sign[c] < 0) a = -1;
      const double s = std::abs(entry[c]);
      if (o >= 0 && !(s > 0)) return;
      plus.push_back(a); minus.push_back(b);
      up.push_back(a < 0 ? kNever : row[a] < 0 ? kFree : id(row[a]));
      down.push_back(b < 0 ? kNever : row[b] < 0 ? kFree : id(row[b]));
      size.push_back(s > 0 ? s : 1.0);
      if (up.back() >= 0 && down.back() >= 0) root[find(up.back())] = find(down.back());
    }
    q = plus.size();
    A.resize(n, q);
    for (int j = 0; j < q; ++j) A.col(j) = X.col(plus[j] >= 0 ? plus[j] : minus[j]) / size[j];
    // Blocks: variables connected by units. A free variable is its own block.
    std::vector<int> label(w.size(), -1);
    block.assign(q, -1);
    for (int j = 0; j < q; ++j) {
      const int u = up[j] >= 0 ? up[j] : down[j] >= 0 ? down[j] : -1;
      int b = u < 0 ? -1 : label[find(u)];
      if (b < 0) { b = blocks.size(); blocks.emplace_back(); if (u >= 0) label[find(u)] = b; }
      block[j] = b; blocks[b].push_back(j);
    }
    norm.assign(w.size(), 0.0); keep.assign(w.size(), 0.0);
    CoxEval ev;
    if (!loss.eval(off, ev)) return;
    scale = 1.0 + (A.transpose() * ev.grad).cwiseAbs().maxCoeff() * n;
    valid = A.allFinite() && q > 0;
  }

  int variables() const { return q; }
  // The variables of a vector in the doubled form.
  VectorXd from(const VectorXd& beta) const {
    VectorXd v = VectorXd::Zero(q);
    for (int j = 0; j < q; ++j) {
      if (plus[j] >= 0) v(j) += beta(plus[j]);
      if (minus[j] >= 0 && minus[j] != plus[j]) v(j) += beta(minus[j]);
      v(j) *= size[j];
      if ((v(j) > 0 && up[j] == kNever) || (v(j) < 0 && down[j] == kNever)) v(j) = 0.0;
    }
    return v;
  }

  // Minimizes F from v; false when the steps stop before the residual passes.
  // `concave` switches the MCP on.
  bool solve(double lam, bool concave, VectorXd& v, double& F, int& steps, double tol = 1e-11) {
    lambda = lam; kap = concave ? k : 0.0;
    VectorXd eta = A * v + off, grad;
    CoxEval ev;
    if (!loss.eval(eta, ev)) return false;
    grad = A.transpose() * ev.grad * (double)n;
    F = n * ev.value + penalty(v);
    double last = std::numeric_limits<double>::infinity();
    std::vector<int> set;
    bool renew = true;
    int poor = 0, away = 0;
    unbounded = false;
    for (int it = 0; it < 60; ++it) {
      Rcpp::checkUserInterrupt();
      // Working set: blocks with a nonzero variable, and those whose score
      // exceeds the bound at zero.
      const std::vector<int> old = set;
      set.clear();
      for (size_t b = 0; b < blocks.size(); ++b) {
        bool in = false;
        for (int j : blocks[b]) in = in || v(j) != 0.0 || up[j] == kFree || down[j] == kFree;
        if (!in && leaves(b, grad, 1.0 + 1e-10)) in = true;
        if (in) for (int j : blocks[b]) set.push_back(j);
      }
      if (set.empty()) { steps += it; return true; }
      std::sort(set.begin(), set.end());
      if ((int)set.size() > 4000) return false;
      if (kFixed) fixed_model(set); else if (renew || set != old) { if (!model(set, eta)) return false; renew = false; }
      const int s = set.size();
      VectorXd x(s), g(s);
      for (int i = 0; i < s; ++i) { x(i) = v(set[i]); g(i) = grad(set[i]); }
      const VectorXd x0 = x;
      const double res = quadratic(set, x, g, 0.1 * tol * scale);
      if (first_residual <= tol * scale) { steps += it; return true; }   // v satisfies the conditions
      if (!x.allFinite() || !std::isfinite(res)) return false;
      const VectorXd d = x - x0;
      VectorXd dv = VectorXd::Zero(q);
      for (int i = 0; i < s; ++i) dv(set[i]) = d(i);
      const VectorXd de = A * dv;
      double t = 1.0;
      bool moved = false;
      for (int h = 0; h < 30; ++h, t *= 0.5) {
        const VectorXd to = t == 1.0 ? VectorXd(v + dv) : VectorXd(v + t * dv);
        const double f = n * loss.value(eta + t * de) + penalty(to);
        if (std::isfinite(f) && f <= F + 1e-13 * (1.0 + std::abs(F))) {
          v = to; moved = true;
          // Newton steps of constant length that hardly lower F: the loss
          // falls along a direction that the MCP no longer penalizes.
          const double far = de.cwiseAbs().maxCoeff();
          away = !kFixed && t == 1.0 && far > 0.3 && F - f < 1e-3 * (1.0 + std::abs(F)) ? away + 1 : 0;
          poor = f < F - 1e-14 * (1.0 + std::abs(F)) ? 0 : poor + 1;
          F = f;
          break;
        }
      }
      if (moved && t == 1.0) for (int i = 0; i < s; ++i) v(set[i]) = x(i);      // exact zeros
      if (!moved) { if (kFixed || !renew) { if (kFixed || poor++ > 2) return false; renew = true; } continue; }
      eta = A * v + off;
      if (!loss.eval(eta, ev)) return false;
      grad = A.transpose() * ev.grad * (double)n;
      if (away >= 8) { unbounded = true; steps += it; return false; }
      const double now = first_residual;
      if (!kFixed && now > 0.1 * last) renew = true;
      last = now;
      if (poor >= 6) { steps += it; return false; }
    }
    steps += 60;
    return false;
  }

  // The doubled form of v and the duals of the rows of D; `grad` is the
  // gradient of the loss, without the linear term of the directions, for the
  // columns of the structured fit.
  void expand(const VectorXd& v, double lam, bool concave, VectorXd& beta, VectorXd& z) {
    lambda = lam; kap = concave ? k : 0.0;
    CoxEval ev;
    const VectorXd eta = A * v + off;
    loss.eval(eta, ev);
    const VectorXd grad = A.transpose() * ev.grad * (double)n;     // for the scaled columns
    beta = VectorXd::Zero(P); z = VectorXd::Zero(m);
    norms(v);
    for (int j = 0; j < q; ++j) {
      for (int side : {1, -1}) {
        const int c = side > 0 ? plus[j] : minus[j];
        if (c < 0 || (side < 0 && c == plus[j])) continue;
        const bool both = plus[j] == minus[j];
        const double x = both || side * v(j) > 0 ? v(j) : 0.0;
        const double score = -grad(j) * size[j];                    // minus the gradient of column c
        beta(c) = x / size[j];
        double rest = score;
        if (row[c] >= 0) {
          const int g = unit(row[c]);
          const double a = entry[c];
          double value = 0.0;
          if (norm[g] > 0) value = slope(g, norm[g]) * a * beta(c) / norm[g];
          else if (both || side * score > 0) value = score / a;
          z(row[c]) = value;
          rest -= value * a;
        }
        if (held[c] >= 0) z(held[c]) += more(unit(held[c])) + (x != 0.0 ? 0.0 : rest / bar[c]);
      }
    }
  }

 private:
  static constexpr int kFree = -1, kNever = -2;
  static constexpr bool kFixed = constant_curvature<Loss>(0);
  Loss loss;
  VectorXd off, w, more;
  VectorXi unit;
  double k, kap = 0.0, lambda = 0.0, scale = 1.0, first_residual = 0.0;
  int n, P, m, q = 0, indefinite = 0;
  MatrixXd A;
  std::vector<int> row, held;                        // the penalized and the constrained row of each column
  std::vector<double> entry, bar, size;
  std::vector<int> plus, minus, up, down, block;
  std::vector<std::vector<int>> blocks;
  std::vector<double> norm, keep;                    // work space, one entry for each unit
  MatrixXd H;                                        // of the working set
  std::vector<int> have, place;                      // columns of the stored Gram matrix
  MatrixXd gram;
  std::vector<double> top;                           // largest eigenvalue of each block of H, or -1

  double slope(int g, double t) const { return std::max(0.0, lambda * w(g) - kap * t); }
  double price(int g, double t) const {
    const double mu = lambda * w(g);
    if (!(kap > 0)) return mu * t;
    return t <= mu / kap ? mu * t - 0.5 * kap * t * t : 0.5 * mu * mu / kap;
  }
  int unit_at(int j, double x) const { return x > 0 ? up[j] : x < 0 ? down[j] : kFree; }
  void norms(const VectorXd& v) {
    std::fill(norm.begin(), norm.end(), 0.0);
    for (int j = 0; j < q; ++j) { const int g = unit_at(j, v(j)); if (g >= 0) norm[g] += v(j) * v(j); }
    for (double& t : norm) t = std::sqrt(t);
  }
  double penalty(const VectorXd& v) {
    norms(v);
    double s = 0.0;
    for (size_t g = 0; g < norm.size(); ++g) if (norm[g] > 0) s += price(g, norm[g]);
    return s;
  }
  // The penalty of the variables x of `set`, whose blocks are complete.
  double penalty(const std::vector<int>& set, const VectorXd& x) {
    for (int j : set) { if (up[j] >= 0) norm[up[j]] = 0.0; if (down[j] >= 0) norm[down[j]] = 0.0; }
    for (size_t i = 0; i < set.size(); ++i) { const int g = unit_at(set[i], x(i)); if (g >= 0) norm[g] += x(i) * x(i); }
    double s = 0.0;
    auto add = [&](int g) { if (g >= 0 && norm[g] > 0) { norm[g] = std::sqrt(norm[g]); s += price(g, norm[g]); norm[g] = -norm[g]; } };
    for (int j : set) { add(up[j]); add(down[j]); }
    for (int j : set) { if (up[j] >= 0) norm[up[j]] = std::abs(norm[up[j]]); if (down[j] >= 0) norm[down[j]] = std::abs(norm[down[j]]); }
    return s;
  }
  // Whether a block at zero leaves zero.
  bool leaves(int b, const VectorXd& grad, double slack) {
    for (int j : blocks[b]) { if (up[j] >= 0) norm[up[j]] = 0.0; if (down[j] >= 0) norm[down[j]] = 0.0; }
    for (int j : blocks[b]) { const int g = unit_at(j, -grad(j)); if (g >= 0) norm[g] += grad(j) * grad(j); }
    for (int j : blocks[b]) for (int g : {up[j], down[j]}) if (g >= 0 && std::sqrt(norm[g]) > slack * lambda * w(g) + 1e-12 * scale) return true;
    return false;
  }

  bool model(const std::vector<int>& set, const VectorXd& eta) {
    const int s = set.size();
    if (!loss.refresh_curvature(eta)) return false;
    MatrixXd Z(n, s), B(n, s);
    for (int i = 0; i < s; ++i) Z.col(i) = A.col(set[i]);
    loss.weighted_design(Z, B, true);
    H = MatrixXd::Zero(s, s);
    add_gram(H, B.transpose(), (double)n);
    H.triangularView<Eigen::StrictlyUpper>() = H.transpose();
    top.assign(blocks.size(), -1.0);
    return H.allFinite();
  }
  // The same for a Hessian that does not change: cross products are kept.
  void fixed_model(const std::vector<int>& set) {
    if (place.empty()) { place.assign(q, -1); top.assign(blocks.size(), -1.0); loss.refresh_curvature(off); }
    std::vector<int> fresh;
    for (int j : set) if (place[j] < 0) fresh.push_back(j);
    if (!fresh.empty()) {
      const int h = have.size(), f = fresh.size();
      if (h + f > gram.rows()) { const int cap = std::min(q, std::max(2 * (h + f), 64)); MatrixXd big(cap, cap); big.topLeftCorner(h, h) = gram.topLeftCorner(h, h); gram.swap(big); }
      for (int j : fresh) { place[j] = have.size(); have.push_back(j); }
      if (stored.cols() < q) stored.resize(n, q);
      MatrixXd Z(n, f), B(n, f);
      for (int i = 0; i < f; ++i) Z.col(i) = A.col(fresh[i]);
      loss.weighted_design(Z, B, true);
      stored.middleCols(h, f) = B * std::sqrt((double)n);
      gram.block(0, h, h + f, f).noalias() = stored.leftCols(h + f).transpose() * stored.middleCols(h, f);
      gram.block(h, 0, f, h) = gram.block(0, h, h, f).transpose();
    }
    const int s = set.size();
    H.resize(s, s);
    for (int c = 0; c < s; ++c) for (int r = 0; r < s; ++r) H(r, c) = gram(place[set[r]], place[set[c]]);
  }
  MatrixXd stored;

  // Minimizes g'(x - x0) + (x - x0)'H(x - x0)/2 + penalty over the working
  // set; g becomes the gradient of the model at x. Returns the residual.
  double quadratic(const std::vector<int>& set, VectorXd& x, VectorXd& g, double tol) {
    const int s = set.size();
    std::vector<std::vector<int>> parts;
    std::vector<int> number;
    {
      std::vector<int> at(blocks.size(), -1);
      for (int i = 0; i < s; ++i) {
        int& b = at[block[set[i]]];
        if (b < 0) { b = parts.size(); parts.emplace_back(); number.push_back(block[set[i]]); }
        parts[b].push_back(i);
      }
    }
    std::vector<double> curve(parts.size());
    for (size_t b = 0; b < parts.size(); ++b) {
      double& t = top[number[b]];
      if (t < 0) {
        const int c = parts[b].size();
        MatrixXd K(c, c);
        for (int i = 0; i < c; ++i) for (int j = 0; j < c; ++j) K(i, j) = H(parts[b][i], parts[b][j]);
        t = c == 1 ? K(0, 0) : c <= 60 ? Eigen::SelfAdjointEigenSolver<MatrixXd>(K, Eigen::EigenvaluesOnly).eigenvalues()(c - 1)
                                       : K.cwiseAbs().rowwise().sum().maxCoeff();
      }
      curve[b] = std::max(1.000001 * t, 2.0 * kap);
    }
    VectorXd y(s);
    auto sweep = [&]() {
      double worst = 0.0;
      for (size_t b = 0; b < parts.size(); ++b) {
        const double L = curve[b];
        if (!(L > 0)) continue;                      // columns of zeros
        const auto& part = parts[b];
        for (int i : part) { const int j = set[i]; if (up[j] >= 0) norm[up[j]] = 0.0; if (down[j] >= 0) norm[down[j]] = 0.0; }
        for (int i : part) { y(i) = x(i) - g(i) / L; const int u = unit_at(set[i], y(i)); if (u >= 0) norm[u] += y(i) * y(i); }
        auto shrink = [&](int u) {
          const double t = std::sqrt(norm[u]), mu = lambda * w(u) / L, kk = kap / L;
          double to = t <= mu ? 0.0 : t - mu;
          if (kk > 0 && to > 0) to = t <= mu / kk ? to / (1.0 - kk) : t;
          keep[u] = t > 0 ? to / t : 0.0;
        };
        for (int i : part) { const int u = unit_at(set[i], y(i)); if (u >= 0) shrink(u); }
        for (int i : part) {
          const int u = unit_at(set[i], y(i));
          const double next = u == kNever ? 0.0 : u == kFree ? y(i) : keep[u] * y(i), d = next - x(i);
          if (d == 0.0) continue;
          worst = std::max(worst, L * std::abs(d));
          x(i) = next;
          g.noalias() += d * H.col(i);
        }
      }
      return worst;
    };
    double res = sweep();
    first_residual = res;
    // The model needs little accuracy far from a solution of the problem itself.
    if (!kFixed) tol = std::max(tol, 1e-3 * res);
    int idle = 0;
    indefinite = 0;
    for (int it = 0; it < (kFixed ? 300 : 60) && res > tol; ++it) {
      if (!kFixed && indefinite >= 3) break;   // the model has no nearby minimizer: renew it
      // Variables that reach zero stay there while the others move, so that a
      // variable next to zero does not block one step after the other.
      bool cut = false, any = false;
      for (int h = 0; h < 50; ++h) { if (!newton(set, x, g, cut)) break; any = true; if (!cut) break; }
      if (!any) ++idle; else idle = 0;
      const double before = res;
      res = sweep();
      if (idle > 0) for (int r = 0; r < std::min(20, 2 * idle) && res > tol; ++r) res = sweep();
      if (idle > (kFixed ? 20 : 5) && res > (kFixed ? 0.99 : 0.9) * before) break;
    }
    return res;
  }

  // One Newton step on the nonzero variables, with variables that change their
  // sign set to zero. The step is taken only if it lowers the model.
  bool newton(const std::vector<int>& set, VectorXd& x, VectorXd& g, bool& cut) {
    std::vector<int> F;
    for (int i = 0; i < (int)set.size(); ++i) if (x(i) != 0.0 || (up[set[i]] == kFree && down[set[i]] == kFree)) F.push_back(i);
    const int f = F.size();
    if (f == 0) return false;
    const double base = penalty(set, x);
    MatrixXd Q(f, f);
    VectorXd r(f);
    auto assemble = [&](bool concave) {
      for (int a = 0; a < f; ++a) for (int b = a; b < f; ++b) Q(b, a) = H(F[b], F[a]);
      for (int a = 0; a < f; ++a) {
        const int u = unit_at(set[F[a]], x(F[a]));
        r(a) = g(F[a]);
        if (u < 0) continue;
        const double t = norm[u], d1 = slope(u, t), d2 = concave && d1 > 0 ? -kap : 0.0;
        r(a) += d1 * x(F[a]) / t;
        if (!(d1 > 0)) continue;
        Q(a, a) += d1 / t;
        const double e = (d2 - d1 / t) / (t * t);
        for (int b = a; b < f; ++b) if (unit_at(set[F[b]], x(F[b])) == u) Q(b, a) += e * x(F[a]) * x(F[b]);
      }
    };
    assemble(true);
    Eigen::LLT<MatrixXd> llt(Q);
    VectorXd d;
    if (llt.info() == Eigen::Success && llt.rcond() > 1e-13) d = -llt.solve(r);
    else if (kFixed) {                  // concave or flat directions: the tangent majorizer
      assemble(false);
      const double most = Q.diagonal().maxCoeff();
      double ridge = 1e-10 * most;
      do { Q.diagonal().array() += ridge; llt.compute(Q); ridge *= 100; } while (llt.info() != Eigen::Success && ridge < most);
      if (llt.info() != Eigen::Success) return false;
      d = -llt.solve(r);
    } else {                            // or the absolute curvature, for a model that changes
      ++indefinite;
      const Eigen::SelfAdjointEigenSolver<MatrixXd> eig(Q);
      if (eig.info() != Eigen::Success) return false;
      const VectorXd size = eig.eigenvalues().cwiseAbs().cwiseMax(1e-4 * eig.eigenvalues().cwiseAbs().maxCoeff());
      d = -(eig.eigenvectors() * (eig.eigenvectors().transpose() * r).cwiseQuotient(size));
    }
    if (!d.allFinite()) return false;
    // Where the first variable reaches zero: F is smooth up to this point.
    double first = 1.0;
    for (int a = 0; a < f; ++a) {
      const double v = x(F[a]);
      if (v != 0.0 && v * d(a) < 0.0 && unit_at(set[F[a]], v) >= 0) first = std::min(first, -v / d(a));
    }
    std::vector<double> steps = {1.0, 0.5, 0.25, 0.125};
    for (double t = std::min(first * (1.0 + 1e-12), 0.0625), h = 0; h < 12; ++h, t *= 0.25) steps.push_back(t);
    VectorXd to = x, move(f), Hd(set.size());
    for (double t : steps) {
      for (int a = 0; a < f; ++a) {
        const double v = x(F[a]) + t * d(a);
        const int now = unit_at(set[F[a]], x(F[a])), then = unit_at(set[F[a]], v);
        to(F[a]) = then == kNever || (now >= 0 && v * x(F[a]) < 0.0) ? 0.0 : v;
        move(a) = to(F[a]) - x(F[a]);
      }
      Hd.setZero();
      double linear = 0.0, square = 0.0;
      for (int a = 0; a < f; ++a) { Hd.noalias() += move(a) * H.col(F[a]); linear += g(F[a]) * move(a); }
      for (int a = 0; a < f; ++a) square += move(a) * Hd(F[a]);
      const double change = linear + 0.5 * square + penalty(set, to) - base;
      if (change <= (t == 1.0 ? 1e-13 * (1.0 + std::abs(base)) : 0.0)) {
        cut = false;
        for (int a = 0; a < f; ++a) cut = cut || (to(F[a]) == 0.0 && x(F[a]) != 0.0);
        x = to; g += Hd;
        return true;
      }
    }
    return false;
  }
};

}  // namespace sparsenal
#endif
