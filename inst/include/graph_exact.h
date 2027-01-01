#ifndef SPARSENAL_GRAPH_EXACT_H
#define SPARSENAL_GRAPH_EXACT_H
// Exact fused lasso denoising on any graph (x = NULL) by minimum cuts.
//
// Problem. For weights w_i > 0 and rows c_e (e_a - e_b) of D,
//   minimize  1/2 sum_i w_i (b_i - y_i)^2 + lam sum_e |c_e| |b_a - b_b|.
//
// Level sets. For a number t, the set {i : b_i > t} of the solution b is the
// smallest set S that minimizes
//   lam cut(S) - sum_{i in S} w_i (y_i - t),   cut(S) = sum |c_e| over the edges
// with one end in S. (Write the objective as an integral over t of this
// function at S = {b > t}, up to a constant; the minimizers are nested in t.)
// A minimum cut finds S: it is the set of vertices that unmet supply reaches in
// a maximum flow with supply w_i (y_i - t) and capacities lam |c_e|.
//
// Iteration. The vertices are divided into blocks, first the connected
// components of the graph. For a block B let h_i = w_i y_i - (D'z)_i with the
// duals z_e = +-lam sign(c_e) of the edges that leave B, and take the value
// t = sum_B h_i / sum_B w_i that is optimal when b is constant on B. If a flow
// meets the supply h_i - w_i t within the capacities, its edge flows are the
// remaining duals and b = t on B. Otherwise the cut divides B into the vertices
// with b > t and the others. Every edge between the two parts then has a known
// sign of b_a - b_b, hence a known dual, and the parts are separate problems of
// the same form. Each division is final, so there are fewer than p of them.
// All blocks are treated in one flow problem per round.
//
// The duals satisfy the optimality conditions up to rounding, and graph_audit()
// computes the KKT residual and duality gap from them.
//
// Sources. The relation between minimum cuts and the level sets is the threshold
// theorem of Hochbaum (2001, Journal of the ACM 48, 686-701), who used it to
// solve this problem for a graph and convex losses. The iteration, with the mean
// of each block as the next value, removal of the blocks that are not divided
// and separate connected components, is a variant of the parametric maximum
// flow method for total variation in Chambolle and Darbon (2009, International
// Journal of Computer Vision 84, 288-307). Hoefling (2010, Journal of
// Computational and Graphical Statistics 19, 984-1006) determines the divisions
// along the path in lambda with maximum flows, and Xin et al. (2016, ACM
// Transactions on Intelligent Systems and Technology 7(4), article 60) use
// parametric flows within proximal gradient steps for the generalized fused lasso.
#include "fused1d_exact.h"          // Fused1dAudit, GenlassoResult, the certificate and stop rules
#include "genlasso_graph_newton.h"  // GraphRows
#include "graph_flow.h"
#include <Eigen/SparseCore>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <vector>

namespace sparsenal {

// Rows of D as edges; ok when every nonzero row is c (e_a - e_b).
inline GraphRows graph_exact_detect(const Eigen::SparseMatrix<double>& D) {
  GraphRows g;
  g.init(D);
  if (g.valid && std::none_of(g.a.begin(), g.a.end(), [](int a) { return a >= 0; })) g.valid = false;
  return g;
}

class GraphCutSolver {
 public:
  VectorXd b, z;                    // solution and duals of the last solve
  long rounds = 0;
  GraphCutSolver(const GraphRows& g_, const VectorXd& y_, const VectorXd* w_)
      : g(g_), p((int)y_.size()), m((int)g_.a.size()), w(w_ ? *w_ : VectorXd::Ones(y_.size())) {
    // Data around zero with largest value one: the flow has absolute limits.
    center = w.dot(y_) / w.sum();
    y = y_.array() - center;
    size = y.cwiseAbs().cwiseProduct(w).maxCoeff();
    if (!(size > 0.0)) size = 1.0;
    y /= size;
    z = VectorXd::Zero(m);
  }
  // Duals from which the first flow starts.
  void start(const VectorXd& z0) { if (z0.size() == m && z0.allFinite()) z = z0 / size; }

  void solve(double lambda) {
    const double lam = lambda / size, eps = std::numeric_limits<double>::epsilon();
    z = z.cwiseMax(-lam).cwiseMin(lam);
    VectorXd h = w.cwiseProduct(y), x(p);
    VectorXd terms = h.cwiseAbs();                      // size of the terms in h, for its rounding error
    std::vector<char> on(m), done(p, 0), side;
    for (int e = 0; e < m; ++e) { on[e] = g.a[e] >= 0; if (!on[e]) z(e) = 0.0; }
    std::vector<int> up(p), id(p), who, ea, eb, row;
    std::vector<double> cap, sum(p), mass(p), supply(p), excess(p), error(p);
    std::vector<char> split(p);
    auto top = [&](int u) { while (up[u] != u) { up[u] = up[up[u]]; u = up[u]; } return u; };
    for (;; ++rounds) {
      std::iota(up.begin(), up.end(), 0);
      for (int e = 0; e < m; ++e) if (on[e]) {
        const int u = top(g.a[e]), v = top(g.b[e]);
        if (u != v) up[std::max(u, v)] = std::min(u, v);
      }
      std::vector<int> count(p, 0);
      std::fill(sum.begin(), sum.end(), 0.0); std::fill(mass.begin(), mass.end(), 0.0);
      for (int i = 0; i < p; ++i) if (!done[i]) { const int k = top(i); sum[k] += h(i); mass[k] += w(i); ++count[k]; }
      who.clear();
      for (int i = 0; i < p; ++i) if (!done[i]) {
        const int k = top(i);
        x(i) = sum[k] / mass[k];
        if (count[k] > 1) { id[i] = (int)who.size(); who.push_back(i); } else done[i] = 1;
      }
      if (who.empty()) break;
      const int q = (int)who.size();
      VectorXd need(q), out;
      std::fill(supply.begin(), supply.end(), 0.0); std::fill(error.begin(), error.end(), 0.0);
      double total = 0.0;
      for (int k = 0; k < q; ++k) {
        const int i = who[k], c = top(i);
        need(k) = h(i) - w(i) * x(i);
        supply[c] += std::abs(need(k)); total += std::abs(need(k));
        error[c] += 8.0 * eps * (terms(i) + w(i) * std::abs(x(i)));
      }
      // A capacity above the supply of its block never limits a flow. Reducing
      // it to that size keeps the rounding error of the flow relative to the data.
      ea.clear(); eb.clear(); cap.clear(); row.clear();
      for (int e = 0; e < m; ++e) if (on[e] && !done[g.a[e]]) {
        const double c = std::min(lam * std::abs(g.c[e]), 2.0 * supply[top(g.a[e])]);
        if (!(c > 0.0)) { z(e) = 0.0; continue; }        // no supply: b is constant on the block without a flow
        ea.push_back(id[g.a[e]]); eb.push_back(id[g.b[e]]); row.push_back(e); cap.push_back(c);
      }
      const int me = (int)row.size();
      VectorXd from(me);
      for (int k = 0; k < me; ++k) from(k) = std::min(std::max(z(row[k]) * g.c[row[k]] / cap[k], -1.0), 1.0);
      graph_flow_duals(q, ea, eb, cap, need, 1.0, out, &side, 1e-13, &from);
      for (int k = 0; k < me; ++k) {
        const double f = cap[k] * out(k);
        z(row[k]) = std::min(std::max(f / g.c[row[k]], -lam), lam);
      }
      // The set S of a block that the cut returns has larger values than the rest
      // exactly when its supply exceeds lam cut(S), beyond rounding error.
      std::fill(excess.begin(), excess.end(), 0.0);
      for (int k = 0; k < q; ++k) if (side[k]) excess[top(who[k])] += h(who[k]) - w(who[k]) * x(who[k]);
      for (int k = 0; k < me; ++k) if (side[ea[k]] != side[eb[k]]) excess[top(who[ea[k]])] -= lam * std::abs(g.c[row[k]]);
      std::fill(split.begin(), split.end(), 0);
      for (int i : who) { const int c = top(i); split[c] = excess[c] > 1e-13 * supply[c] + error[c] + 4e-15 * total; }
      bool any = false;
      for (int k = 0; k < me; ++k) if (side[ea[k]] != side[eb[k]] && split[top(who[ea[k]])]) {
        const int e = row[k];
        const double f = (side[ea[k]] ? lam : -lam) * std::abs(g.c[e]);
        z(e) = ((g.c[e] > 0.0) == (f > 0.0)) ? lam : -lam;
        on[e] = 0; any = true;
        h(g.a[e]) -= f; h(g.b[e]) += f;
        terms(g.a[e]) += std::abs(f); terms(g.b[e]) += std::abs(f);
      }
      for (int i : who) if (!split[top(i)]) done[i] = 1;
      if (!any) break;
    }
    ++rounds;
    b = (x * size).array() + center;
    z = z * size;
  }

 private:
  const GraphRows& g;
  const int p, m;
  VectorXd w, y;
  double center = 0.0, size = 1.0;
};

// The certificate of fused1d_audit() for the rows of a graph. Stationarity is
// reduced by the rounding error of the terms of D'z2, which exceed the data by
// far when lam |c_e| does; the duality gap includes the residual in full.
inline Fused1dAudit graph_audit(const GraphRows& g, const VectorXd& beta, const VectorXd& y,
    const VectorXd* w, const VectorXd* z1, const VectorXd& z2, double lam1, double lam, double Atb_scale) {
  const double inf = std::numeric_limits<double>::infinity(), unit = 4.0 * std::numeric_limits<double>::epsilon();
  const int p = (int)beta.size(), m = (int)g.a.size();
  double bmax = 0.0, dmax = 0.0, station = 0.0, pb = 0.0, pd = 0.0, f1 = 0.0, rss = 0.0, pen = 0.0, comp = 0.0, bound = 0.0;
  VectorXd dtz = VectorXd::Zero(p), terms = VectorXd::Zero(p);
  for (int e = 0; e < m; ++e) if (g.a[e] >= 0) {
    const double v = g.c[e] * z2(e), Db = g.c[e] * (beta(g.a[e]) - beta(g.b[e]));
    dtz(g.a[e]) += v; dtz(g.b[e]) -= v;
    terms(g.a[e]) += std::abs(v); terms(g.b[e]) += std::abs(v);
    const double t = std::max(0.0, lam * std::abs(Db) - z2(e) * Db);          // |z2| <= lam
    dmax = std::max(dmax, std::abs(Db));
    pd = std::max(pd, std::min(std::abs(Db), Db > 0.0 ? lam - z2(e) : lam + z2(e)));
    pen += lam * std::abs(Db); comp += t; bound += t;
  }
  for (int i = 0; i < p; ++i) {
    const double wi = w ? (*w)(i) : 1.0, d = y(i) - beta(i), z1i = z1 ? (*z1)(i) : 0.0, r = wi * d - z1i - dtz(i);
    const double z1c = std::min(std::max(z1i, -lam1), lam1), t = std::max(0.0, lam1 * std::abs(beta(i)) - z1c * beta(i));
    const double q = wi * d - z1c - dtz(i), s = beta(i) + z1i;
    bmax = std::max(bmax, std::abs(beta(i)));
    station = std::max(station, std::abs(r) - unit * terms(i));
    pb = std::max(pb, std::abs(beta(i) - std::copysign(std::max(0.0, std::abs(s) - lam1), s)));
    f1 = std::max(f1, std::abs(z1i) - lam1);
    rss += wi * d * d; pen += lam1 * std::abs(beta(i)); comp += t; bound += t + 0.5 * q * q / wi;
  }
  if (!z1) pb = 0.0;
  Fused1dAudit out{inf, inf, rss};
  if (!beta.allFinite() || !z2.allFinite() || (z1 && !z1->allFinite()) || !std::isfinite(rss)) return out;
  const double F = 0.5 * rss + pen;
  double kkt = std::max(station / (1.0 + bmax + Atb_scale), std::max(pb / (1.0 + bmax), pd / (1.0 + dmax)));
  kkt = std::max(kkt, std::max(f1 / (1.0 + lam1), comp / (1.0 + F)));
  if (std::isfinite(kkt)) out.kkt = kkt;
  if (std::isfinite(F) && std::isfinite(bound)) out.gap = F > 0.0 ? bound / F : (bound == 0.0 ? 0.0 : inf);
  return out;
}

// Path over lambda with the per-point certificate and stop rules of
// fused1d_path. gamma > 0 (equal weights) soft-thresholds each solution as
// there; the argument holds for the differences of any graph.
inline std::vector<GenlassoResult> graph_path(const GraphRows& g, const VectorXd& y, const VectorXd& lambda,
    double tol, PathStop& stop, const VectorXd* w, double gamma, std::vector<Fused1dAudit>& audits) {
  const int p = (int)y.size(), m = (int)g.a.size();
  const double Atb_scale = (w ? VectorXd(w->cwiseProduct(y)) : y).cwiseAbs().maxCoeff(), cw = w ? (*w)(0) : 1.0;
  GraphCutSolver solver(g, y, w);
  std::vector<char> seen(p, 0);
  std::vector<GenlassoResult> out;
  for (int j = 0; j < lambda.size(); ++j) {
    DiagnosticPoint diagnostic_point(j);
    diag_algorithm(Algorithm::graph_exact);
    Rcpp::checkUserInterrupt();
    const long before = solver.rounds;
    const double lam1 = gamma * lambda(j);
    solver.solve(lambda(j));
    VectorXd beta = solver.b, z1;
    if (gamma > 0.0) {
      beta = soft_threshold(solver.b, lam1 / cw);
      z1 = cw * (solver.b - beta);
    }
    const Fused1dAudit au = graph_audit(g, beta, y, w, gamma > 0.0 ? &z1 : nullptr, solver.z, lam1, lambda(j), Atb_scale);
    audits.push_back(au);
    int df = 0, ever_active = 0;
    for (int i = 0; i < p; ++i) if (beta(i) != 0.0) { ++df; seen[i] = 1; }
    for (int i = 0; i < p; ++i) ever_active += seen[i];
    VectorXd z = VectorXd::Zero(p + m);
    if (gamma > 0.0) z.head(p) = z1;
    z.tail(m) = solver.z;
    const auto face = genlasso_face_signature(z, p, lam1, lambda(j));
    out.push_back(GenlassoResult{std::move(beta), std::move(z), au.kkt, (int)(solver.rounds - before)});
    if (stop.should_stop(df, ever_active, au.rss, au.kkt <= tol, stop.first_face(face, au.kkt <= tol))) break;
  }
  return out;
}

}  // namespace sparsenal
#endif
