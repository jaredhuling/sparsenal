#ifndef SPARSENAL_GROUPFUSED_FACE_H
#define SPARSENAL_GROUPFUSED_FACE_H
// Active-set solver for the group fused lasso on a graph,
//   1/2 ||X b - y||^2 + lam sum_g w_g ||(D b)_g||,
// where each row of D is a scaled difference of two coefficients or a multiple
// of one. The latter is a difference from a further vertex, `ground`, whose
// value is zero. Its column in the design is minus the sum of the others, so
// that the objective depends on differences only.
//
// The groups held at zero define the components of a graph, and b is constant
// on each. While the other groups stay away from zero the objective is smooth
// in the component values, and Newton steps with a line search minimize it. A
// group that shrinks toward zero is fused when that does not raise the
// objective. At the minimum, a dual vector on the fused rows either certifies
// the point or gives groups to release: leaf elimination on forests, and with
// cycles an alternating projection, whose failure supplies a descent direction.
// The objective decreases at each release and never increases elsewhere.
// When a step makes groups with one row change sign, the best of the points at
// which one of them is zero replaces the line search.
#include "graph_flow.h"
#include "sparse_sym_factor.h"
#include "ssnal_engine_groupfused.h"
#include "genlasso_forest.h"
#include <functional>
#include <memory>

namespace sparsenal {

// SSNAL_NO_GF_FACE=1 keeps the previous engines.
inline bool gf_face_enabled() {
  const char* e = std::getenv("SSNAL_NO_GF_FACE");
  return !(e && e[0] == '1') && gf_beta_switch() == -1;
}

struct GfFaceState { std::vector<char> active; VectorXd beta, z; bool warm = false; };

// Rows of the groups held at zero, in the indexing of GraphComponents.
inline std::vector<int> gf_fused_rows(const GfGroups& G, const std::vector<char>& active, int p) {
  std::vector<int> rows;
  for (int g = 0; g < G.ng; ++g) if (!active[g]) for (int i : G.groups[g]) rows.push_back(p + i);
  return rows;
}

// Dual vector on the fused rows with D_F' z = h and ||z_g|| <= lam w_g, by
// alternating projection with reflection. Returns 1 when found. A potential v
// with h'v > lam sum_g w_g ||(D v)_g|| shows that there is none, and is a
// descent direction of the objective; -1 is returned once `usable` accepts it.
// Returns 0 when undecided after `cap` iterations. Thousands are needed when the
// norms exceed their limits by a relative amount near 1e-6.
inline int gf_face_dual(const GraphComponents& graph, const GraphRows& rows,
                        const std::vector<int>& fused, const GfGroups& G, const VectorXd& h,
                        double lam, const std::vector<char>& active, VectorXd& z,
                        const VectorXd* previous, int cap, VectorXd& v, VectorXd& score,
                        const std::function<bool()>& usable) {
  const int p = h.size(), m = z.size();
  VectorXd u = VectorXd::Zero(m), proj(m), res;
  if (previous) for (int j : fused) u(j - p) = (*previous)(j - p);
  score.resize(G.ng);
  int next = 0;
  for (int it = 0; it < cap; ++it) {
    if (it % 64 == 63) Rcpp::checkUserInterrupt();
    proj = u;
    gf_project_balls(proj, G, lam);
    res = h;
    for (int j : fused) {
      const int i = j - p;
      const double t = rows.c[i] * (2 * proj(i) - u(i));
      res(rows.a[i]) -= t;
      res(rows.b[i]) += t;
    }
    if (!graph_laplacian_solve(p, graph.ea, graph.eb, graph.c2, graph.dvec, graph.all_label,
                               graph.free_comp, graph.free_comp.size(), res, v) ||
        !v.allFinite()) return 0;
    score.setZero();
    for (int j : fused) {
      const int i = j - p;
      const double change = rows.c[i] * (v(rows.a[i]) - v(rows.b[i]));
      score(G.gid(i)) += change * change;
      z(i) = 2 * proj(i) - u(i) + change;
      u(i) = proj(i) + change;
    }
    if (!score.allFinite()) return 0;
    // h is known to rounding only, which can stop the iterations above the first
    // limit. The caller checks the optimality conditions of the result.
    const double limit = 1 + (it < 200 ? 1e-11 : 1e-9);
    bool inside = true;
    double support = 0;
    for (int g = 0; g < G.ng; ++g) if (!active[g]) {
      const double radius = lam * G.w(g);
      double norm2 = 0;
      for (int i : G.groups[g]) norm2 += z(i) * z(i);
      if (std::sqrt(norm2) > radius * limit) inside = false;
      score(g) = std::sqrt(score(g));
      support += radius * score(g);
    }
    if (inside) return 1;
    if (it >= next && h.dot(v) > support + 1e-9 * (1 + support)) {
      if (usable()) return -1;
      next = it + 1 + it / 2;
    }
  }
  return 0;
}

// The same question for groups of one row each, by a maximum flow, which always
// decides. When there is no dual vector, v is the indicator of a set whose
// boundary cannot take the sum of h over the set.
inline int gf_flow_dual(const GraphRows& rows, const std::vector<int>& fused, const GfGroups& G, const VectorXd& h,
                        double lam, VectorXd& z, VectorXd& v, VectorXd& score, const std::function<bool()>& usable,
                        double deficit = 1e-10) {
  const int p = h.size(), k = fused.size();
  std::vector<int> from(k), to(k);
  std::vector<double> scaled(k);                 // z_i = w_i u_i with |u_i| <= lam
  for (int e = 0; e < k; ++e) {
    const int i = fused[e] - p;
    from[e] = rows.a[i]; to[e] = rows.b[i]; scaled[e] = rows.c[i] * G.w(G.gid(i));
  }
  VectorXd unit;
  std::vector<char> side;
  if (graph_flow_duals(p, from, to, scaled, h, lam, unit, &side, deficit)) {
    for (int e = 0; e < k; ++e) { const int i = fused[e] - p; z(i) = unit(e) * G.w(G.gid(i)); }
    return 1;
  }
  v.resize(p);
  for (int j = 0; j < p; ++j) v(j) = side[j];
  score = VectorXd::Zero(G.ng);
  for (int e = 0; e < k; ++e) { const int i = fused[e] - p; score(G.gid(i)) = std::abs(rows.c[i] * (v(from[e]) - v(to[e]))); }
  return score.maxCoeff() > 0 && usable() ? -1 : 0;
}

// One fixed Gram matrix per solver. For a component membership matrix B,
// Q = B' gram B is unchanged when only the response or penalty changes.
// Keep at most one dense reduction (up to 32 MiB) across solves.
struct GfReduction {
  MatrixXd Q;
  std::vector<int> label;

  void reduce(const MatrixXd& gram, const std::vector<int>& lab, int q) {
    if (label == lab) return;
    label.clear();
    Q.setZero(q, q);
    // Stream one column of gram B at a time. Prepending in reverse order
    // preserves the order of addition in both products.
    const int p = gram.rows();
    std::vector<int> first(q, -1), next(p);
    for (int j = p - 1; j >= 0; --j) {
      next[j] = first[lab[j]];
      first[lab[j]] = j;
    }
    VectorXd sum(p);
    for (int j = 0; j < q; ++j) {
      const int h = first[j];
      const double* col = gram.col(h).data();
      if (next[h] >= 0) {
        sum = gram.col(h);
        for (int k = next[h]; k >= 0; k = next[k]) sum += gram.col(k);
        col = sum.data();
      }
      for (int i = 0; i < p; ++i) Q(lab[i], j) += col[i];
    }
    label = lab;
  }
};

bool gf_face_fit(const MatrixXd& gram, const VectorXd& c, const Eigen::SparseMatrix<double>& D,
                        const GraphRows& rows, const GfGroups& G, double lam, double tol, double scale,
                        GfFaceState& st, GroupfusedResult& fit, GfReduction& cache, int ground = -1,
                        const SparseGram* sparse = nullptr);
#ifdef SPARSENAL_DEFINE_GROUPFUSED
bool gf_face_fit(const MatrixXd& gram, const VectorXd& c, const Eigen::SparseMatrix<double>& D,
                        const GraphRows& rows, const GfGroups& G, double lam, double tol, double scale,
                        GfFaceState& st, GroupfusedResult& fit, GfReduction& cache, int ground,
                        const SparseGram* sparse) {
  const int p = gram.rows(), m = D.rows();
  if (sparse && !sparse->usable) sparse = nullptr;
  auto gram_times = [&](const VectorXd& v) { return sparse ? sparse->times(v) : VectorXd(gram * v); };
  std::vector<char>& active = st.active;
  for (int g = 0; g < G.ng; ++g) if (!(G.w(g) > 0)) active[g] = 1;   // unpenalized
  VectorXd beta = st.beta, z(m), d, e;
  std::vector<int> opened;                       // released groups that are still at zero
  // When the objective stops changing, a dual vector within 1e-7 of its limits
  // ends the search, and the certificate decides.
  bool settled = false;
  double lowest = std::numeric_limits<double>::infinity();
  int idle = 0;
  // Rounding in the gradient prevents much smaller residuals.
  const double target = std::max(1e-12, std::min(1e-10, 0.01 * tol));
  int steps = 0, blind = 0;
  const int limit = std::max(400, 2 * p);          // a pass may join only two components
  for (int pass = 0; pass < limit; ++pass) {
    Rcpp::checkUserInterrupt();
    const std::vector<int> fused = gf_fused_rows(G, active, p);
    const GraphComponents graph(p, rows, fused);
    const auto& lab = graph.label;
    const int q = graph.size.size();
    std::vector<int> groups;                     // groups between different components
    bool rejoined = false;
    for (int g = 0; g < G.ng; ++g) if (active[g]) {
      bool apart = false;
      for (int i : G.groups[g]) if (lab[rows.a[i]] != lab[rows.b[i]]) apart = true;
      if (apart) groups.push_back(g);
      else if (G.w(g) > 0) { active[g] = 0; rejoined = true; }
    }
    // The graph must contain the rows of every group that is at zero.
    if (rejoined) continue;

    GfReduction local;
    GfReduction& reduction = sparse || q > 2048 ? local : cache;
    VectorXd r = VectorXd::Zero(q), alpha(q);
    VectorXd us;                                 // Q + us us' is sparse
    if (sparse) {
      reduction.Q.setZero(q, q);
      sparse->reduce(lab, q, reduction.Q, us);
    } else reduction.reduce(gram, lab, q);
    const MatrixXd& Q = reduction.Q;
    // beta is constant on components, so its values are copied without rounding.
    for (int j = 0; j < p; ++j) { r(lab[j]) += c(j); alpha(lab[j]) = beta(j); }
    auto contrast = [&](const VectorXd& a, int g, VectorXd& out) {
      const auto& ix = G.groups[g];
      out.resize(ix.size());
      for (size_t k = 0; k < ix.size(); ++k)
        out(k) = rows.c[ix[k]] * (a(lab[rows.a[ix[k]]]) - a(lab[rows.b[ix[k]]]));
    };
    auto value = [&](const VectorXd& a) {
      double f = 0.5 * a.dot(Q * a) - r.dot(a);
      VectorXd t;
      for (int g : groups) if (G.w(g) > 0) { contrast(a, g, t); f += lam * G.w(g) * t.norm(); }
      return f;
    };
    // Gradient and Hessian at a; a group at zero gets the curvature `lift`.
    auto system = [&](const VectorXd& a, double lift, MatrixXd& H, VectorXd& grad) {
      H = Q;
      grad = Q * a - r;
      for (int g : groups) if (G.w(g) > 0) {
        const auto& ix = G.groups[g];
        contrast(a, g, d);
        const double t = d.norm();
        const bool zero = !(t > 0);
        const double k1 = zero ? lift : lam * G.w(g) / t;
        for (size_t k = 0; k < ix.size(); ++k) {
          const int a1 = lab[rows.a[ix[k]]], b1 = lab[rows.b[ix[k]]];
          if (a1 == b1) continue;
          const double ck = rows.c[ix[k]], h1 = k1 * ck * ck;
          H(a1, a1) += h1; H(b1, b1) += h1; H(a1, b1) -= h1; H(b1, a1) -= h1;
          if (zero) continue;
          const double gk = k1 * ck * d(k);
          grad(a1) += gk; grad(b1) -= gk;
          for (size_t l = 0; l < ix.size(); ++l) {
            const int a2 = lab[rows.a[ix[l]]], b2 = lab[rows.b[ix[l]]];
            if (a2 == b2) continue;
            const double h2 = k1 * ck * (d(k) / t) * rows.c[ix[l]] * (d(l) / t);
            H(a1, a2) -= h2; H(a1, b2) += h2; H(b1, a2) += h2; H(b1, b2) -= h2;
          }
        }
      }
      if (ground >= 0) {                         // the value at the ground stays
        const int k = lab[ground];
        // The mean is zero up to rounding when all coefficients equal the ground.
        const double mean = H.diagonal().mean(), size = mean > 0 ? mean : 1.0;
        H.row(k).setZero(); H.col(k).setZero();
        H(k, k) = size; grad(k) = 0;
      }
    };
    // The factor of an earlier step on this pattern preconditions conjugate
    // gradients for the current one; a new factor is made when that is slow.
    SymFactor L;
    if (sparse && ground >= 0) us(lab[ground]) = 0;   // its row and column leave the system
    bool kept = false;
    auto reuse = [&](const MatrixXd& H, const VectorXd& grad, VectorXd& s) {
      VectorXd res = -grad, y = L.solve(res), dir = y, Hd;
      const double stop = 1e-4 * res.norm();
      double ry = res.dot(y);
      s.setZero(q);
      for (int k = 0; k < 25; ++k) {
        if (!(res.norm() > stop)) return true;
        Hd.noalias() = H.selfadjointView<Eigen::Lower>() * dir;
        const double curve = dir.dot(Hd);
        if (!(curve > 0) || !(ry > 0) || !std::isfinite(curve)) return false;
        s += ry / curve * dir;
        res -= ry / curve * Hd;
        if (k == 7 && res.norm() > 100 * stop) return false;
        y = L.solve(res);
        const double next = res.dot(y);
        dir = y + next / ry * dir;
        ry = next;
      }
      return false;
    };
    double f = value(alpha);
    auto newton = [&](MatrixXd& H, const VectorXd& grad, VectorXd& s) {
      ++steps;
      if (kept && q >= 200 && !L.is_sparse() && reuse(H, grad, s) && grad.dot(s) < 0) return true;
      double ridge = 0;
      const double top = H.diagonal().maxCoeff();
      for (int k = 0; k < 6; ++k) {
        if (ridge > 0) H.diagonal().array() += ridge;
        kept = L.compute(H, us, true);
        // With a nearly flat loss the computed step can point uphill, or predict
        // a decrease far beyond the size of the objective.
        if (kept) {
          s = -L.solve(grad);
          const double slope = grad.dot(s);
          if (s.allFinite() && slope <= 1e-12 * grad.norm() * s.norm() && (-slope <= 1e6 * (1 + std::abs(f)) || k == 5)) return true;
        }
        ridge = ridge > 0 ? 100 * ridge : 1e-12 * top;
      }
      return false;
    };
    MatrixXd H;
    VectorXd grad, s;
    if (!opened.empty()) {
      // In a forest the multipliers of the fused rows are unique. As the lift
      // grows the step moves each released group along its multiplier, a
      // descent direction because the multiplier exceeds the radius.
      bool moved = false;
      double lift = Q.diagonal().mean();
      for (int k = 0; k < 5 && !moved; ++k, lift *= 100) {
        system(alpha, lift, H, grad);
        if (!newton(H, grad, s)) return false;
        for (double t = 1; t > 1e-7; t *= 0.5) {
          const double fn = value(alpha + t * s);
          if (fn < f - 1e-15 * std::abs(f)) { alpha += t * s; f = fn; moved = true; break; }
        }
      }
      if (!moved) {
        if (settled) return false;
        settled = true;
        for (int g : opened) active[g] = 0;
        opened.clear();
        continue;
      }
      opened.clear();
    }
    bool merged = false, solved = false;
    // F is convex, so F(a) >= F(alpha) + grad'(a - alpha). A smaller computed
    // value is the rounding error of a very long step.
    auto plausible = [&](const VectorXd& a, double fn) {
      return std::isfinite(fn) && fn >= f + grad.dot(a - alpha) - 1e-8 * (1 + std::abs(f));
    };
    for (int it = 0; it < 60; ++it) {
      const double small = 1e-13 * (1 + alpha.cwiseAbs().maxCoeff());
      for (int g : groups) if (G.w(g) > 0) {
        contrast(alpha, g, d);
        if (!(d.norm() > small)) { active[g] = 0; merged = true; }
      }
      if (merged) {                              // equal values on the joined components
        const GraphComponents joined(p, rows, gf_fused_rows(G, active, p));
        VectorXd first = VectorXd::Constant(joined.size.size(), std::numeric_limits<double>::quiet_NaN());
        for (int j = 0; j < p; ++j) if (std::isnan(first(joined.label[j]))) first(joined.label[j]) = alpha(lab[j]);
        if (ground >= 0) first(joined.label[ground]) = alpha(lab[ground]);
        for (int j = 0; j < p; ++j) alpha(lab[j]) = first(joined.label[j]);
        break;
      }
      system(alpha, 0, H, grad);
      if (!newton(H, grad, s)) return false;
      std::vector<int> cand;                     // groups that the step takes to about zero
      for (int g : groups) if (G.w(g) > 0) {
        contrast(alpha, g, d);
        contrast(s, g, e);
        if (d.dot(d + e) <= 0.1 * d.squaredNorm()) cand.push_back(g);
      }
      // Sets groups to zero, at the full step or at the current point, unless
      // the objective increases.
      auto join = [&](size_t count) {
        std::vector<char> trial = active;
        for (size_t k = 0; k < count; ++k) trial[cand[k]] = 0;
        const GraphComponents joined(p, rows, gf_fused_rows(G, trial, p));
        for (int from = 0; from < 2 && !merged; ++from) {
          const VectorXd a = from ? alpha : VectorXd(alpha + s);
          VectorXd mean = VectorXd::Zero(joined.size.size()), an(q);
          for (int j = 0; j < p; ++j) mean(joined.label[j]) += a(lab[j]) / joined.size[joined.label[j]];
          if (ground >= 0) mean(joined.label[ground]) = a(lab[ground]);
          for (int j = 0; j < p; ++j) an(lab[j]) = mean(joined.label[j]);
          const double fn = value(an);
          if (fn <= f + 1e-15 * std::abs(f) && plausible(an, fn)) { alpha = an; f = fn; active = trial; merged = true; }
        }
        return merged;
      };
      // Along s a group with one row reaches zero at a breakpoint of the
      // objective, which is convex. When the best breakpoint is no worse than
      // the full step, alpha moves there and the group is set to zero. Where
      // the loss is flat, as for a level without observations, the minimizer
      // is a breakpoint, and halving the step would not reach it.
      auto breakpoint = [&](const std::vector<int>& set) {
        const VectorXd Qs = Q * s;
        const double q2 = s.dot(Qs), q1 = alpha.dot(Qs) - r.dot(s);
        std::vector<std::pair<double, int>> at;
        for (int g : set) if (G.groups[g].size() == 1) {
          contrast(alpha, g, d); contrast(s, g, e);
          const double t = -d(0) / e(0);
          if (t > 0 && t <= 1) at.emplace_back(t, g);
        }
        if (at.empty()) return false;
        std::sort(at.begin(), at.end());
        std::vector<Eigen::Vector3d> norms;      // |d|^2, d'e and |e|^2, times the squared weights
        for (int g : groups) if (G.w(g) > 0) {
          contrast(alpha, g, d); contrast(s, g, e);
          const double w2 = lam * G.w(g) * lam * G.w(g);
          if (e.squaredNorm() > 0) norms.emplace_back(w2 * d.squaredNorm(), w2 * d.dot(e), w2 * e.squaredNorm());
        }
        auto change = [&](double t) {            // of the objective
          double v = t * q1 + 0.5 * t * t * q2;
          for (const auto& u : norms) {
            const double size = std::sqrt(std::max(0.0, u(0) + t * (2 * u(1) + t * u(2)))), was = std::sqrt(u(0));
            v += t * (2 * u(1) + t * u(2)) / (size + was);
          }
          return v;
        };
        size_t lo = 0, hi = at.size() - 1;
        while (lo < hi) {
          const size_t mid = (lo + hi) / 2;
          if (change(at[mid].first) <= change(at[mid + 1].first)) hi = mid; else lo = mid + 1;
        }
        const double t = at[lo].first, gain = change(t);
        if (!(gain < 0) || gain > change(1.0)) return false;
        std::vector<char> trial = active;
        trial[at[lo].second] = 0;
        const GraphComponents joined(p, rows, gf_fused_rows(G, trial, p));
        const VectorXd a = alpha + t * s;
        VectorXd mean = VectorXd::Zero(joined.size.size()), an(q);
        for (int j = 0; j < p; ++j) mean(joined.label[j]) += a(lab[j]) / joined.size[joined.label[j]];
        if (ground >= 0) mean(joined.label[ground]) = a(lab[ground]);
        for (int j = 0; j < p; ++j) an(lab[j]) = mean(joined.label[j]);
        const double fn = value(an);
        if (!plausible(an, fn)) return false;
        // A step along a flat direction is long, and its rounding is accepted a few times.
        if (!(fn <= f + 1e-15 * std::abs(f)) && !(fn <= f + 1e-12 * std::abs(f) && ++blind <= 20)) return false;
        alpha = an; f = fn; active = trial; merged = true;
        return true;
      };
      if (!cand.empty() && join(cand.size())) break;
      if (!cand.empty() && breakpoint(cand)) break;
      const double slope = grad.dot(s), gmax = grad.cwiseAbs().maxCoeff() / (1 + scale);
      if (gmax <= target && (it > 10 || -slope <= 1e-18 * (1 + std::abs(f)))) { solved = true; break; }
      // A contrast near zero is known only to rounding, and so is its unit
      // vector: the residual can then stay above the target at the minimum.
      if (it >= 12 && gmax <= 5e-10 && -slope <= 1e-20 * (1 + std::abs(f))) { solved = true; break; }
      // Below the resolution of the objective the full step is taken.
      if (-slope <= 1e-13 * (1 + std::abs(f)) && cand.empty() && it < 40) { alpha += s; continue; }
      if (it >= 40 && gmax <= 1e-11) { solved = true; break; }
      bool ok = false;
      double t = 1;
      for (int k = 0; k < 40; ++k, t *= 0.5) {
        const double fn = value(alpha + t * s);
        if (fn <= f + 1e-4 * t * slope + 1e-15 * std::abs(f) && plausible(alpha + t * s, fn)) {
          alpha += t * s; f = std::min(f, fn); ok = true; break;
        }
      }
      // Short steps: some of the groups belong at zero, but not all. Those with
      // the smallest contrasts are tried, fewer each time.
      if ((!ok || t < 0.01) && cand.size() > 1) {
        std::vector<std::pair<double, int>> order;
        for (int g : cand) { contrast(alpha, g, d); order.emplace_back(d.norm(), g); }
        std::sort(order.begin(), order.end());
        for (size_t k = 0; k < cand.size(); ++k) cand[k] = order[k].second;
        for (size_t count = cand.size() / 2; count > 0 && !join(count); count /= 2) {}
        if (merged) break;
      }
      if (!ok) { solved = gmax <= 1e-8; break; }
    }
    for (int j = 0; j < p; ++j) beta(j) = alpha(lab[j]);
    if (merged) continue;
    if (!solved) return false;
    idle = f < lowest - 1e-14 * (1 + std::abs(f)) ? 0 : idle + 1;
    lowest = std::min(lowest, f);
    if (idle >= 10) settled = true;

    z.setZero();
    for (int g : groups) if (G.w(g) > 0) {
      contrast(alpha, g, d);
      const double t = d.norm();
      for (size_t k = 0; k < G.groups[g].size(); ++k) z(G.groups[g][k]) = lam * G.w(g) * d(k) / t;
    }
    const VectorXd full = gram_times(beta) - c, h = -full - D.transpose() * z;
    if (!graph.forest) {
      VectorXd v, score, dir;
      double best = 0, step = 0;
      std::vector<int> pick;
      // Release the groups across which v changes most. Averaging v over the
      // resulting components gives a direction u, along which the quadratic
      // part and the released groups decrease by gain^2 / (2 u'Gu). Keep the
      // cut with the largest decrease.
      auto usable = [&]() {
        const double top = score.maxCoeff();
        int last = q;
        for (double cut : {0.6, 0.4, 0.2, 0.1, 0.05, 0.02, 0.005, 0.001}) {
          std::vector<char> trial = active;
          std::vector<int> set;
          for (int g = 0; g < G.ng; ++g) if (!active[g] && score(g) > cut * top) { trial[g] = 1; set.push_back(g); }
          const GraphComponents parts(p, rows, gf_fused_rows(G, trial, p));
          const int count = parts.size.size();
          if (count == last) continue;
          last = count;
          VectorXd mean = VectorXd::Zero(count), u(p);
          for (int j = 0; j < p; ++j) mean(parts.label[j]) += v(j) / parts.size[parts.label[j]];
          if (ground >= 0) mean.array() -= mean(parts.label[ground]);
          for (int j = 0; j < p; ++j) u(j) = mean(parts.label[j]);
          double support = 0;
          for (int g : set) {
            double norm2 = 0;
            for (int i : G.groups[g]) { const double x = rows.c[i] * (u(rows.a[i]) - u(rows.b[i])); norm2 += x * x; }
            support += lam * G.w(g) * std::sqrt(norm2);
          }
          const double gain = h.dot(u) - support, curve = gain > 0 ? u.dot(gram_times(u)) : 0;
          if (gain > 0 && curve > 0 && gain * gain / curve > best) {
            best = gain * gain / curve; step = gain / curve; dir = u; pick = set;
          }
        }
        return !pick.empty();
      };
      bool single = true;
      for (int g = 0; g < G.ng && single; ++g) single = active[g] || G.groups[g].size() == 1;
      int found = gf_face_dual(graph, rows, fused, G, h, lam, active, z,
                               st.warm ? &st.z : nullptr, single ? 300 : 20000, v, score, usable);
      if (settled && single && found != 1) {
        if (gf_flow_dual(rows, fused, G, h, lam, z, v, score, [] { return false; }, 1e-7) == 1) found = 1;
        else { settled = false; idle = 0; }      // the groups can still change at the same objective
      }
      if (!found && single) found = gf_flow_dual(rows, fused, G, h, lam, z, v, score, usable);
      // The set of the flow can lie where the loss is flat, and is then no direction for a step.
      if (!found && single) found = gf_face_dual(graph, rows, fused, G, h, lam, active, z,
                                                 st.warm ? &st.z : nullptr, 20000, v, score, usable);
      if (!found) return false;
      if (found < 0) {
        const std::vector<char> before = active;
        for (int g : pick) active[g] = 1;
        // The groups already away from zero also change along dir.
        bool moved = false;
        double reach = 0;
        const VectorXd was = D * beta, De = D * dir;
        const double curve = dir.dot(gram_times(dir));
        {
          const double most = De.cwiseAbs().maxCoeff();   // smaller changes are rounding
          for (int g : groups) if (G.w(g) > 0) {
            double de = 0, ee = 0;
            for (int i : G.groups[g]) { de += was(i) * De(i); ee += De(i) * De(i); }
            if (std::sqrt(ee) > 1e-9 * most) reach = std::max(reach, -de / ee);
          }
        }
        for (int k = 0; k < 30 && !moved; ++k, step *= 0.5) {
          // The change of the objective from differences: the decrease can be
          // far below the rounding error of the objective itself.
          double change = step * full.dot(dir) + 0.5 * step * step * curve;
          for (int g = 0; g < G.ng; ++g) if (G.w(g) > 0 && active[g]) {
            double cross = 0, old2 = 0, new2 = 0;
            for (int i : G.groups[g]) {
              const double now = was(i) + step * De(i);
              cross += step * De(i) * (now + was(i)); old2 += was(i) * was(i); new2 += now * now;
            }
            const double sum = std::sqrt(old2) + std::sqrt(new2);
            if (sum > 0) change += lam * G.w(g) * cross / sum;     // |new| - |old|
          }
          if (change < 0) { beta += step * dir; moved = true; }
          // Where the loss is flat along dir the step has no bound from it. The
          // groups away from zero then give one: beyond `reach` all of them grow.
          else if (k == 0 && reach > 0 && step > reach) step = 2 * reach;
        }
        if (moved) continue;
        // No decrease is left. The dual vector of the flow is then accepted
        // when the certificate below holds.
        for (int g : pick) active[g] = before[g];
        if (!single || gf_flow_dual(rows, fused, G, h, lam, z, v, score, [] { return false; }, 1e-7) != 1) return false;
      }
    } else if (!fused.empty()) {
      VectorXd flow, ratio = VectorXd::Zero(G.ng);
      if (!forest_flow(rows, fused, h, flow)) return false;
      for (int i = 0; i < flow.size(); ++i) z(fused[i] - p) = flow(i);
      for (int g = 0; g < G.ng; ++g) if (!active[g]) {
        double norm2 = 0;
        for (int i : G.groups[g]) norm2 += z(i) * z(i);
        ratio(g) = std::sqrt(norm2) / (lam * G.w(g));
      }
      const double worst = ratio.maxCoeff();
      if (worst > 1 + (settled ? 1e-7 : 1e-9))
        for (int g = 0; g < G.ng; ++g) if (ratio(g) >= 1 + 0.4 * (worst - 1)) { opened.push_back(g); active[g] = 1; }
      if (!opened.empty()) continue;
    }
    const auto check = gf_certificate(beta, full, D, G, lam, z, scale);
    if (!(check.kkt() <= std::max(1e-9, std::min(1e-8, tol)))) return false;
    st.beta = beta; st.z = z; st.warm = true;
    fit = {beta, z, check.kkt(), steps, check.stationarity, check.complementarity, check.feasibility};
    return true;
  }
  return false;
}
#endif

// The solver for one design and one graph. The group weights and lambda may
// change between calls; each solve starts from the fused set of the last one.
class GfFaceSolver {
 public:
  bool usable = false;
  GfFaceState state;

  template <class Mat, class Vec>
  GfFaceSolver(const Mat& X, const Vec& y, const Eigen::SparseMatrix<double>& D_, double ridge_ = 0.0)
      : D(D_), ridge(ridge_) {
    if (X.rows() != y.size() || !prepare(X.cols())) return;
    form_gram(X);
    usable = gram.allFinite();
    set_response(X.transpose() * y);
  }

  // A profiled GLM can supply its model Hessian and linear term directly.
  struct FromGram {};
  GfFaceSolver(FromGram, const MatrixXd& H, const VectorXd& rhs, const Eigen::SparseMatrix<double>& op)
      : D(op) {
    if (H.rows() != H.cols() || rhs.size() != H.rows() || !prepare(H.cols())) return;
    gram = H;
    ground_gram();
    usable = gram.allFinite();
    set_response(rhs);
  }

  // Start from beta with the groups whose contrasts are at most eps fused.
  void start(const VectorXd& beta, const VectorXd& z, const GfGroups& G, double eps) {
    const int p = D.cols();
    state.active.assign(G.ng, 0);
    state.beta = VectorXd::Zero(p); state.beta.head(beta.size()) = beta;
    state.z = z; state.warm = true;
    const VectorXd start = state.beta, Db = D * start;
    for (int g = 0; g < G.ng; ++g) for (int i : G.groups[g]) if (std::abs(Db(i)) > eps) state.active[g] = 1;
    const GraphComponents parts(p, rows, gf_fused_rows(G, state.active, p));
    VectorXd mean = VectorXd::Zero(parts.size.size());
    for (int j = 0; j < p; ++j) mean(parts.label[j]) += start(j) / parts.size[parts.label[j]];
    if (ground >= 0) mean(parts.label[ground]) = 0;
    for (int j = 0; j < p; ++j) state.beta(j) = mean(parts.label[j]);
  }

  // A new response y with the same design, given X'y.
  void set_response(const VectorXd& Xty) {
    c = Xty;
    scale = c.cwiseAbs().maxCoeff();
    if (ground >= 0) { c.conservativeResize(ground + 1); c(ground) = -Xty.sum(); }
    usable = usable && c.allFinite();
  }

  bool solve(double lam, const GfGroups& G, double tol, GroupfusedResult& fit) {
    if (!usable || !(lam > 0) || !std::isfinite(lam)) return false;
    if (state.active.empty()) {
      state.active.assign(G.ng, 0);
      state.beta = VectorXd::Zero(D.cols());
      state.z = VectorXd::Zero(D.rows());
    }
    if (gf_face_fit(gram, c, D, rows, G, lam, tol, scale, state, fit, cache, ground, &sparse)) {
      if (ground >= 0) fit.beta = VectorXd(fit.beta.head(ground).array() - fit.beta(ground));
      return true;
    }
    state = GfFaceState();                       // nothing is kept from a failed attempt
    return false;
  }

 private:
  bool prepare(int p) {
    const int m = D.rows();
    if (!gf_face_enabled() || p > 3000 || !m || m > std::max(8 * p, 200000) || p != D.cols()) return false;
    rows.init(D);
    if (!rows.valid && add_ground()) rows.init(D);
    if (!rows.valid || std::find(rows.a.begin(), rows.a.end(), -1) != rows.a.end()) return false;
    scope.reset(new GraphSolveScope(D));
    return true;
  }
  template <class Mat>
  void form_gram(const Mat& X) {
    gram = MatrixXd::Zero(X.cols(), X.cols());
    add_gram(gram, X.transpose());
    gram.template triangularView<Eigen::StrictlyUpper>() = gram.transpose();
    sparse.init(gram, sparse_gram_shift(X, gram));
    sparse.add_ridge(ridge);
    gram.diagonal().array() += ridge;
    ground_gram();
  }
  void form_gram(const Eigen::SparseMatrix<double>& X) {
    gram = MatrixXd(Eigen::SparseMatrix<double>(X.transpose() * X));
    if (sparse_factor_enabled() && X.nonZeros() < 0.05 * X.rows() * X.cols()) {
      sparse.init(gram, VectorXd::Zero(gram.cols()));
      sparse.add_ridge(ridge);
    }
    gram.diagonal().array() += ridge;
    ground_gram();
  }
  void ground_gram() {
    if (ground < 0) return;
    const VectorXd sums = gram.rowwise().sum();
    gram.conservativeResize(ground + 1, ground + 1);
    gram.col(ground).head(ground) = -sums;
    gram.row(ground).head(ground) = -sums.transpose();
    gram(ground, ground) = sums.sum();
    sparse.add_ground();
  }
  // A column of D for the ground when each row has one entry or is a scaled
  // difference. Without differences, D selects coefficients (overlap_face.h).
  bool add_ground() {
    const int p = D.cols(), m = D.rows();
    VectorXd sum = VectorXd::Zero(m);
    std::vector<int> count(m, 0);
    std::vector<Eigen::Triplet<double>> t;
    for (int j = 0; j < p; ++j) for (Eigen::SparseMatrix<double>::InnerIterator it(D, j); it; ++it) {
      if (it.value() == 0.0) continue;
      sum(it.row()) += it.value(); ++count[it.row()];
      t.emplace_back(it.row(), j, it.value());
    }
    if (!sum.allFinite() || std::find(count.begin(), count.end(), 2) == count.end()) return false;
    for (int i = 0; i < m; ++i) {
      if (count[i] < 1 || count[i] > 2 || (count[i] == 2 && sum(i) != 0.0)) return false;
      if (count[i] == 1) t.emplace_back(i, p, -sum(i));
    }
    D.resize(m, p + 1);
    D.setFromTriplets(t.begin(), t.end());
    ground = p;
    return true;
  }
  Eigen::SparseMatrix<double> D;
  int ground = -1;
  double ridge = 0.0;                          // added to the diagonal of X'X
  GraphRows rows;
  std::unique_ptr<GraphSolveScope> scope;
  GfReduction cache;
  MatrixXd gram;
  VectorXd c;
  SparseGram sparse;                             // X'X again, when it is sparse
  double scale = 0;
};

}  // namespace sparsenal
#endif
