#ifndef SPARSENAL_GLM_FACE_NEWTON_H
#define SPARSENAL_GLM_FACE_NEWTON_H

// Generalized lasso on a graph for a generalized linear model at one lambda,
//   F(x, a0) = L(a0 + X x + off) + lam1 ||x||_1 + lam2 ||D x||_1,
// L half the deviance, by two steps in turn.
//
// 1. Active-set solution (face_solver.h) of the model with the gradient of L at
//    the current point and the curvature X'W X of kept weights W. Any W > 0
//    gives a descent direction, so W stays the same over many lambdas, and the
//    cross-products of the component columns and their factor with it.
// 2. On the face of that solution (components of equal value, signs of the
//    other rows) F is smooth. Newton steps with the current weights minimize it
//    there. Conjugate gradients solve each system, preconditioned with the
//    factor from 1.
// When the minimizer from 2 is optimal, the next model in 1 returns it
// unchanged with a feasible dual, and the certificate of the caller decides.
//
// Weights: the curvature of L for the canonical links and the Gamma log link,
// for which F is convex. SSNAL_GLM_FACE_NEWTON=0 switches this method off.

#include "sparsenal_types.h"
#include "families.h"
#include "genlasso_face_fit.h"
#include "glm_solve.h"      // glm_link_is_canonical
#include "solver_diagnostics.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>

namespace sparsenal {

inline bool glm_face_newton_enabled() {
  const char* e = std::getenv("SSNAL_GLM_FACE_NEWTON");
  return !(e && e[0] == '0');
}
inline bool glm_face_newton_family(int code) {
  return glm_link_is_canonical(code) || code == fglm::FAM_GAMMA_LOG;
}

// Loss, scores dL/d eta and weights d2L/d eta2 at the predictor eta (with offset).
struct GlmFaceLoss {
  const VectorXd &y, &pw;
  int code;
  const fglm::FamilyParams& params;
  double value(const VectorXd& eta) const {
    const Eigen::ArrayXd ea = eta.array();
    if (!eta.allFinite() || !fglm::valideta(code, params, ea)) return std::numeric_limits<double>::infinity();
    Eigen::ArrayXd mu(ea.size());
    fglm::linkinv(code, params, ea, mu);
    if (!fglm::validmu(code, params, mu)) return std::numeric_limits<double>::infinity();
    return 0.5 * fglm::dev_from_eta_sum(code, params, y.array(), ea, pw.array());
  }
  bool derivatives(const VectorXd& eta, VectorXd& score, VectorXd& w) const {
    const Eigen::ArrayXd ea = eta.array(), pwa = pw.array();
    Eigen::ArrayXd mu(ea.size()), me(ea.size()), va(ea.size()), root(ea.size());
    fglm::linkinv(code, params, ea, mu);
    fglm::mu_eta(code, params, ea, me);
    fglm::variance(code, params, mu, va);
    score = (pwa * (mu - y.array()) * me / va).matrix();
    if (code == fglm::FAM_GAMMA_LOG) w = (pwa * y.array() / mu).matrix();
    else if (fglm::stable_weights(code, params, mu, me, pwa, root)) w = root.square().matrix();
    else w = (pwa * me.square() / va).matrix();
    return score.allFinite() && w.allFinite();
  }
};

// Step 2. x, a0 and eta (with offset) move to the minimizer of F on the face of
// the last solution. When rows change sign on the way they are held at zero,
// all of them if that lowers F and otherwise the first one, and the steps go on
// with the larger components. Returns the number of conjugate-gradient
// iterations.
template <class Design, class Model>
int glm_face_minimize(const Design& A, GenlassoFaces& faces, const Model& model, const GlmFaceLoss& loss,
                      const VectorXd& off, VectorXd& x, double& a0, VectorXd& eta) {
  FaceCache& cache = faces.cache;
  const FaceRows& R = faces.rows;
  const GraphRows& E = *R.edges;
  FaceComponents& C = faces.last.components;
  std::vector<signed char>& sign = faces.last.signs;
  const int p = x.size(), nr = p + R.n_edges();
  auto free = [&](int i) { return sign[i] == 1 || sign[i] == -1; };
  auto weight = [&](int i) { return i < p ? R.coord(i) : R.edge; };
  auto contrast = [&](int i, const VectorXd& v) { return i < p ? v(i) : E.c[i - p] * (v(E.a[i - p]) - v(E.b[i - p])); };
  VectorXd m, f, level, u, w;
  Eigen::MatrixXf single;       // component sums, for the conjugate gradients
  int q = 0;
  double value = 0.0;
  auto start_face = [&]() {
    VectorXd slope = VectorXd::Zero(p);
    for (int i = 0; i < nr; ++i) if (free(i)) {
      const double t = sign[i] * weight(i);
      if (i < p) slope(i) += t;
      else { slope(E.a[i - p]) += E.c[i - p] * t; slope(E.b[i - p]) -= E.c[i - p] * t; }
    }
    q = C.count();
    m = VectorXd::Zero(q); f = VectorXd::Zero(q); level.resize(q);
    for (int c = 0; c < q; ++c) {
      for (int j : C.member(c)) { m(c) += faces.kept_means(j); f(c) += slope(j); }
      level(c) = x(C.member(c)[0]);
    }
    value = loss.value(eta) + f.dot(level);
    single = cache.sums_single();
  };
  auto expand = [&](const VectorXd& a) {
    VectorXd v(p);
    for (int j = 0; j < p; ++j) v(j) = C.label[j] < 0 ? 0.0 : a(C.label[j]);
    return v;
  };
  auto gradient = [&](const VectorXd& r, double& g0) {
    g0 = r.sum();
    return VectorXd(cache.sums_dot(model, C, r) - g0 * m);
  };
  auto solve = [&](const VectorXd& r) { return q ? cache.solve(r) : r; };
  start_face();
  int iterations = 0;
  double last = std::numeric_limits<double>::infinity();
  for (int step = 0; step < 100 && std::isfinite(value); ++step) {
    if (!loss.derivatives(eta, u, w)) break;
    double g0;
    const VectorXd g = gradient(u, g0) + f;
    const double size = std::max(std::abs(g0), q ? g.cwiseAbs().maxCoeff() : 0.0);
    if (!(size > 1e-12 * R.edge)) break;
    // Coordinates of the system: the levels and the mean of the predictor with
    // the kept weights, in which the model has no cross term between the two.
    VectorXd r = -g, z = solve(r), d = z, s = VectorXd::Zero(q), Xs = VectorXd::Zero(eta.size());
    double r0 = -g0, z0 = r0 / faces.kept_sum, d0 = z0, s0 = 0.0;
    double rz = r.dot(z) + r0 * z0;
    const double start = rz;
    // The error of a Newton step is quadratic in its length, so the first
    // systems need few digits. The products run in single precision, which
    // gives four digits, and each step starts from a gradient in double precision.
    const bool rough = single.cols() == q && q > 0;
    const double rel = std::min(1e-2, std::max(rough ? 1e-4 : 1e-12, size / (R.edge + size)));
    Eigen::VectorXf fw, fx, fg;
    if (rough) fw = w.cast<float>();
    for (int it = 0; it < 100 && rz > rel * rel * start && rz > 0.0; ++it) {
      VectorXd Xd, Hd;
      double h0;
      if (rough) {
        fx.noalias() = single * d.cast<float>();
        fx = fw.cwiseProduct((fx.array() + (float)(d0 - m.dot(d))).matrix());
        fg.noalias() = single.transpose() * fx;
        h0 = fx.cast<double>().sum();
        Hd = fg.cast<double>() - h0 * m;
      } else {
        Xd = (cache.sums_times(model, C, d).array() + (d0 - m.dot(d))).matrix();
        Hd = gradient(VectorXd(w.cwiseProduct(Xd)), h0);
      }
      const double curve = d.dot(Hd) + d0 * h0;
      if (!(curve > 0.0) || !std::isfinite(curve)) break;
      const double t = rz / curve;
      s += t * d; s0 += t * d0;
      if (!rough) Xs += t * Xd;
      r -= t * Hd; r0 -= t * h0;
      z = solve(r); z0 = r0 / faces.kept_sum;
      const double next = r.dot(z) + r0 * z0;
      d = z + (next / rz) * d; d0 = z0 + (next / rz) * d0;
      rz = next;
      ++iterations;
    }
    if (rough) Xs = (cache.sums_times(model, C, s).array() + (s0 - m.dot(s))).matrix();
    if (!s.allFinite() || !Xs.allFinite()) break;
    const VectorXd now = expand(level), change = expand(s);
    double most = 1.0;
    bool crossed = false;
    std::vector<signed char> held = sign;
    for (int i = 0; i < nr; ++i) if (free(i)) {
      const double v = contrast(i, now), dv = contrast(i, change);
      if ((v + dv) * sign[i] >= 0.0) continue;
      crossed = true;
      held[i] = 0;
      most = std::min(most, std::max(0.0, -v / dv));
    }
    if (crossed) {
      auto hold = [&](const VectorXd& from, double level0) {
        FaceComponents next;
        next.build(R, held);
        VectorXd xt = VectorXd::Zero(p);
        for (int c = 0; c < next.count(); ++c) {
          double sum = 0.0;
          for (int j : next.member(c)) sum += from(j);
          for (int j : next.member(c)) xt(j) = sum / (double)next.member(c).size();
        }
        const VectorXd et = (A * xt + off).array() + level0;
        double v = loss.value(et);
        for (int i = 0; i < nr; ++i) if (free(i)) v += weight(i) * std::abs(contrast(i, xt));
        if (!(v < value + 1e-14 * std::abs(value))) return false;
        for (int i = 0; i < nr; ++i) if (held[i] == 1 || held[i] == -1) {
          const double t = contrast(i, xt);
          if (t * held[i] < 0.0) held[i] = -held[i];
        }
        x = xt; a0 = level0; eta = et; C = std::move(next); sign = held;
        return true;
      };
      const double full = a0 + s0 - m.dot(s);
      bool done = hold(now + change, full);
      if (!done) {
        held = sign;
        for (int i = 0; i < nr; ++i) if (free(i)) {
          const double v = contrast(i, now), dv = contrast(i, change);
          if (v * dv < 0.0 && std::max(0.0, -v / dv) <= most * (1.0 + 1e-14)) held[i] = 0;
        }
        done = hold(now + most * change, a0 + most * (s0 - m.dot(s)));
      }
      if (!done || !cache.prepare(model, R, C)) { if (!done) x = now; return iterations; }
      start_face();
      last = std::numeric_limits<double>::infinity();
      continue;
    }
    bool moved = false;
    double t = 1.0;
    for (int h = 0; h < 30; ++h, t *= 0.5) {
      const VectorXd trial = eta + t * Xs;
      const double v = loss.value(trial) + f.dot(level + t * s);
      // Near the minimizer the change of F is below its rounding error, and
      // the gradient decides at the next step.
      if (std::isfinite(v) && v <= value + 1e-14 * (std::abs(value) + std::abs(f.dot(level)))) {
        eta = trial; level += t * s; a0 += t * (s0 - m.dot(s)); value = v; moved = true;
        break;
      }
    }
    if (!moved || !(size < 0.5 * last)) break;
    last = size;
  }
  x = expand(level);
  return iterations;
}

// The point at lambda from the start (x, a0). certificate(x, a0, z, eta) is the
// residual of the original problem. On success (a residual of at most tol) z is
// the dual [z1; z2] and kkt its residual. On failure x and a0 have moved to a
// point of lower objective, or not at all.
template <class Design, class Certificate>
bool glm_face_newton(const Design& A, const GlmFaceLoss& loss, const VectorXd& off,
                     const Eigen::SparseMatrix<double>& D, const FusedRows& rows, GenlassoFaces& faces,
                     double lam1, double lam2, double tol, int max_passes, double dev_floor,
                     const Certificate& certificate, VectorXd& x, double& a0, VectorXd& z, double& kkt, int& passes) {
  const int n = A.rows();
  auto penalty = [&](const VectorXd& v) { return lam1 * v.template lpNorm<1>() + lam2 * VectorXd(D * v).template lpNorm<1>(); };
  // Residual to reach when rounding allows it, so that no refinement follows
  // (.genlasso_glm_gap in R/genlasso-gap.R).
  const double fine = std::min(tol, 1e-12);
  VectorXd eta, u, w;
  if (faces.at.size() == x.size() && faces.at_eta.size() == n && faces.at_a0 == a0 && faces.at == x) eta = faces.at_eta;
  else eta = (A * x + off).array() + a0;
  double value = loss.value(eta);
  if (!std::isfinite(value)) return false;
  bool renew = faces.kept_weights.size() != n || faces.kept_means.size() != A.cols();
  bool found = false;
  VectorXd best_x, best_z, best_eta; double best_a0 = 0.0, best = std::numeric_limits<double>::infinity();
  auto finish = [&]() {
    if (found) {
      x = best_x; a0 = best_a0; z = best_z; kkt = best;
      faces.at = x; faces.at_a0 = a0; faces.at_eta = best_eta;
    }
    return found;
  };
  for (passes = 1; passes <= max_passes; ++passes) {
    if (dev_floor > 0.0 && 2.0 * value <= dev_floor) { --passes; kkt = certificate(x, a0, z, eta); return true; }
    diag_work(Work::glm_outer); diag_algorithm(Algorithm::irls);
    if (!loss.derivatives(eta, u, w)) return finish();
    const bool fresh = renew;
    if (renew) {
      const double sum = w.sum();
      if (!(sum > 0.0)) return finish();
      faces.kept_weights = w; faces.kept_sum = sum;
      faces.kept_means = design_weighted_mean(A, w, sum);
      faces.cache.reweighted();
      faces.extra_work = 0.0; faces.base_iterations = -1;
      renew = false;
    }
    const VectorXd& kept = faces.kept_weights;
    const VectorXd root = kept.cwiseSqrt();
    // Working response zeta = eta - off - u / w, centered with the kept weights.
    VectorXd shift(n);
    for (int i = 0; i < n; ++i) {
      if (u(i) != 0.0 && !(kept(i) > 0.0)) return finish();
      shift(i) = u(i) != 0.0 ? u(i) / kept(i) : 0.0;
    }
    const VectorXd zeta = eta - off - shift;
    const double mean = kept.dot(zeta) / faces.kept_sum;
    const VectorXd b = root.cwiseProduct((zeta.array() - mean).matrix());
    const FaceDesignOf<Design> model(design_view(A), b, &root, &faces.kept_means);
    GenlassoResult r;
    if (!genlasso_face_fit(faces, model, D, rows.edges, x, lam1, lam2, model.atb.cwiseAbs().maxCoeff(),
                           std::numeric_limits<double>::infinity(), r, rows.any_single ? &rows.single : nullptr)) {
      if (fresh) return finish();
      renew = true;
      continue;
    }
    double a0r = mean - faces.kept_means.dot(r.beta);
    const FaceComponents& C = faces.last.components;
    auto levels = [&](const VectorXd& v) {
      VectorXd a(C.count());
      for (int c = 0; c < a.size(); ++c) a(c) = v(C.member(c)[0]);
      return a;
    };
    VectorXd er = (faces.cache.sums_times(model, C, levels(r.beta)) + off).array() + a0r;
    const double residual = certificate(r.beta, a0r, r.z, er);
    const double before = best;
    if (residual < best) { best = residual; best_x = r.beta; best_a0 = a0r; best_z = r.z; best_eta = er; found = best <= tol; }
    if (best <= fine || (found && !(residual < 0.5 * before))) return finish();
    // With dependent component columns (all levels of a factor and the
    // intercept, for example) step 2 would move along their null space, on
    // which the objective is constant. The ordinary loop takes these faces.
    if (faces.cache.dependent()) return finish();
    const double now = value + penalty(x);
    double vr = loss.value(er);
    if (!(vr + penalty(r.beta) <= now + 1e-13 * (1.0 + std::abs(now)))) {
      if (!fresh) { renew = true; continue; }
      // The current curvature: a shorter step along the segment lowers F.
      double t = 0.5; bool moved = false;
      for (int h = 0; h < 30; ++h, t *= 0.5) {
        const VectorXd xt = x + t * (r.beta - x), et = eta + t * (er - eta);
        const double v = loss.value(et);
        if (v + penalty(xt) < now) { x = xt; a0 += t * (a0r - a0); eta = et; value = v; moved = true; break; }
      }
      if (!moved) return finish();
      renew = true;
      continue;
    }
    const int its = glm_face_minimize(A, faces, model, loss, off, r.beta, a0r, er);
    x = r.beta; a0 = a0r;
    // Without the rounding errors of the steps.
    eta = (faces.cache.sums_times(model, C, levels(x)) + off).array() + a0;
    value = loss.value(eta);
    if (!std::isfinite(value)) return finish();
    // New weights cost n q^2 + q^3 / 3 operations in matrix products, which run
    // faster than the products with vectors of an iteration, 4 n q + 2 q^2, and
    // count for a quarter here. They are formed when the iterations beyond
    // those with new weights have cost as much.
    const double q = C.count();
    if (faces.base_iterations < 0) faces.base_iterations = its;
    faces.extra_work += std::max(0, its - faces.base_iterations) * (4.0 * n * q + 2.0 * q * q);
    if (faces.extra_work > 0.25 * (n * q * q + q * q * q / 3.0)) renew = true;
  }
  return finish();
}

}  // namespace sparsenal
#endif
