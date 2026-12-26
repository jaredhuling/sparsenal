#ifndef SPARSENAL_GENLASSO_DOMAIN_NEWTON_H
#define SPARSENAL_GENLASSO_DOMAIN_NEWTON_H

// Newton steps for the likelihoods with a closed domain (glm_domain.h) when
// some linear predictors are zero at the solution. A row can be zero only if
// its loss is finite there: a count y = 0, a proportion y = 1 with the log
// link, or a prior weight of 0. The loss of these rows is a linear or
// quadratic function, which continues past the boundary, so the problem is
//   min loss(eta) + penalty   subject to  s eta_i >= 0 on these rows,
// with s = -1 for the binomial and 1 for the Poisson family. The constraint
// enters through the augmented Lagrangian
//   sum_i {max(0, nu_i - rho s eta_i)^2 - nu_i^2} / (2 rho).
// A row is held at zero while nu_i - rho s eta_i > 0, where its curvature is
// rho plus that of the loss, and is free otherwise. After a full Newton step
// that changes no held row the multipliers become max(0, nu - rho s eta); with
// rho large compared with the curvature of the loss a few steps give
// eta_i = 0 to rounding.

#include "genlasso_domain.h"
#include "genlasso_face_fit.h"
#include <cstdlib>

namespace sparsenal {

inline bool glm_domain_newton_enabled() {
  const char* e = std::getenv("SSNAL_DOMAIN_NEWTON");
  return !(e && e[0] == '0');
}

struct DomainLoss {
  const VectorXd& y;
  const VectorXd& pw;
  const int code;
  const double s;
  std::vector<char> can;       // rows that can be zero
  int n_can = 0;
  double rho = 0.0, base = 0.0;   // base: the loss of the saturated model
  VectorXd nu;

  DomainLoss(const VectorXd& y_, const VectorXd& pw_, int code_)
      : y(y_), pw(pw_), code(code_), s(code_ == 6 ? -1.0 : 1.0), can(y_.size()),
        nu(VectorXd::Zero(y_.size())) {
    for (int i = 0; i < y.size(); ++i) {
      can[i] = pw(i) == 0.0 || (code == 6 ? y(i) == 1.0 : y(i) == 0.0);
      n_can += can[i];
      double g, h;
      const double v = y(i);
      if (code == 6) base -= pw(i) * ((v > 0.0 ? v * std::log(v) : 0.0) + (v < 1.0 ? (1.0 - v) * std::log1p(-v) : 0.0));
      else base += row(i, code == 8 ? v : std::sqrt(v), g, h);
    }
  }
  // Loss of one row up to a constant, its derivative and its curvature.
  double row(int i, double e, double& g, double& h) const {
    const double w = pw(i), v = y(i);
    if (w == 0.0) { g = h = 0.0; return 0.0; }
    if (!can[i] && !(s * e > 0.0)) { g = h = 0.0; return std::numeric_limits<double>::infinity(); }
    if (code == 6) {
      if (can[i]) { g = -w; h = 0.0; return -w * e; }
      const double q = -std::expm1(e), r = std::exp(e) / q;     // q = 1 - exp(eta)
      g = w * (-v + (1.0 - v) * r); h = w * (1.0 - v) * r / q;
      return w * (-v * e - (1.0 - v) * std::log(q));
    }
    const double u = can[i] ? 0.0 : v / e, l = can[i] ? 0.0 : v * std::log(e);
    if (code == 8) { g = w * (1.0 - u); h = can[i] ? 0.0 : w * u / e; return w * (e - l); }
    g = 2.0 * w * (e - u); h = 2.0 * w * (can[i] ? 1.0 : 1.0 + u / e);
    return w * (e * e - 2.0 * l);
  }
  // rho from the mean curvature of the loss at eta.
  void scale(const VectorXd& eta) {
    double sum = 0.0, g, h;
    for (int i = 0; i < eta.size(); ++i) { row(i, eta(i), g, h); sum += h; }
    double mean = sum / eta.size();
    if (!(mean > 0.0) || !std::isfinite(mean)) mean = pw.mean() > 0.0 ? pw.mean() : 1.0;
    rho = 1e3 * mean;
  }
  double value(const VectorXd& eta) const {
    double sum = 0.0, g, h;
    for (int i = 0; i < eta.size(); ++i) {
      sum += row(i, eta(i), g, h);
      if (!can[i]) continue;
      const double t = std::max(0.0, nu(i) - rho * s * eta(i));
      sum += 0.5 * (t * t - nu(i) * nu(i)) / rho;
    }
    return std::isfinite(sum) ? sum : std::numeric_limits<double>::infinity();
  }
  // The floor on the curvature keeps every row in the working problem: a
  // linear loss has none.
  void derivatives(const VectorXd& eta, VectorXd& grad, VectorXd& curv) const {
    grad.resize(eta.size()); curv.resize(eta.size());
    for (int i = 0; i < eta.size(); ++i) row(i, eta(i), grad(i), curv(i));
    const double floor = std::max(1e-3 * curv.mean(), 1e-12 * rho);
    for (int i = 0; i < eta.size(); ++i) {
      if (can[i]) {
        const double t = nu(i) - rho * s * eta(i);
        if (t > 0.0) { grad(i) -= s * t; curv(i) += rho; }
      }
      curv(i) = std::max(curv(i), floor);
    }
  }
  // Whether the same rows are held at both predictors.
  bool same_rows(const VectorXd& e, const VectorXd& f) const {
    for (int i = 0; i < e.size(); ++i)
      if (can[i] && (nu(i) - rho * s * e(i) > 0.0) != (nu(i) - rho * s * f(i) > 0.0)) return false;
    return true;
  }
  void update(const VectorXd& eta) {
    for (int i = 0; i < eta.size(); ++i)
      if (can[i]) nu(i) = std::max(0.0, nu(i) - rho * s * eta(i));
  }
  // The largest violation of s eta >= margin over all rows: moving the
  // intercept by it gives a predictor that the family functions accept.
  double shift(const VectorXd& eta, double a0) const {
    const double margin = 32 * std::numeric_limits<double>::epsilon() *
        (1.0 + std::abs(a0) + eta.cwiseAbs().maxCoeff());
    return std::max(0.0, margin - (s * eta).minCoeff());
  }
};

// The weighted problem by the semismooth Newton engine: for a D that is not a
// graph, or with as many free components as observations.
template <class Design>
GenlassoResult genlasso_weighted_engine(const Design& A, const VectorXd& sw, const VectorXd& xbar,
    const VectorXd& b, const VectorXd& atb, const Eigen::SparseMatrix<double>& D,
    const Eigen::SparseMatrix<double>& Dt, GenlassoOperator& op, double lam1, double lam2,
    const VectorXd& x, const VectorXd& z, double sigma0, double tol, int max_outer, int max_inner) {
  const int n = A.rows(), p = A.cols();
  typename WeightedDesign<Design>::type W(n, p);
  design_reweight(W, A, sw, xbar);
  MatrixXd dense;
  if (n >= p) {
    const MatrixXd gram = design_gram(W);
    return ssnal_genlasso_one(dense, b, D, lam1, lam2, x, z, sigma0, tol, max_outer, max_inner,
                              nullptr, &Dt, false, nullptr, &atb, &gram, nullptr, nullptr, &op);
  }
  if constexpr (std::is_same<Design, SparseAffineDesign>::value) {
    if (genlasso_operator_route(n, p, D.rows()))
      return ssnal_genlasso_one_yform(W, b, D, lam1, lam2, x, z, sigma0, tol, max_outer, max_inner,
                                      nullptr, &Dt, &op);
    dense.resize(n, p);
    for (int j = 0; j < p; ++j) dense.col(j) = W.col(j);
    return ssnal_genlasso_one(dense, b, D, lam1, lam2, x, z, sigma0, tol, max_outer, max_inner,
                              nullptr, &Dt, false, nullptr, &atb, nullptr, nullptr, nullptr, &op);
  } else {
    return ssnal_genlasso_one(W, b, D, lam1, lam2, x, z, sigma0, tol, max_outer, max_inner,
                              nullptr, &Dt, false, nullptr, &atb, nullptr, nullptr, nullptr, &op);
  }
}

// The convex problem from (x, a0), with multipliers from an earlier solution
// when `nu` has n entries. Each step is a weighted Gaussian
// problem, solved by genlasso_face_fit on a graph. Returns true when check() accepts the point in
// (x, a0, z, state), or when its deviance is at most dev_floor > 0 (a
// saturated fit, as in the interior solve). `steps` counts the Newton steps.
template <class Design, class Check>
bool genlasso_domain_newton(const Design& A, const VectorXd& y, const VectorXd& pw, const VectorXd& off,
                            int code, const Eigen::SparseMatrix<double>& D,
                            const Eigen::SparseMatrix<double>& Dt, GenlassoOperator& op, double sigma0,
                            int max_irls, int max_outer, int max_inner, const FusedRows& fused,
                            GenlassoFaces& faces, double gamma, double lam, double tol, double dev_floor, VectorXd& nu,
                            VectorXd& x, double& a0, VectorXd& z, AnalysisDomain& state, int& steps,
                            Check check) {
  const int n = A.rows(), p = A.cols();
  DomainLoss loss(y, pw, code);
  if (p == 0 || loss.n_can == 0) return false;
  if (nu.size() == n) loss.nu = nu;
  VectorXd xc = x, eta = (A * x + off).array() + a0;
  double ac = a0;
  loss.scale(eta);
  const double rho0 = loss.rho;
  double violation = std::numeric_limits<double>::infinity(), best = violation;
  int flat = 0;
  auto penalty = [&](const VectorXd& b) {
    return lam * (gamma * b.template lpNorm<1>() + VectorXd(D * b).template lpNorm<1>());
  };
  double F = loss.value(eta) + penalty(xc);
  if (!std::isfinite(F)) return false;
  const bool trace = std::getenv("SSNAL_DOMAIN_TRACE") != nullptr;
  VectorXd g, h, sw, t, b, xbar;
  for (int it = 0; it < std::min(100, max_irls); ++it) {
    if (it % 10 == 0) check_interrupt();
    ++steps;
    diag_work(Work::glm_outer);
    loss.derivatives(eta, g, h);
    sw = h.cwiseSqrt();
    t = (eta - off) - g.cwiseQuotient(h);
    const double sum = h.sum(), tbar = h.dot(t) / sum;
    xbar = design_weighted_mean(A, h, sum);
    b = sw.cwiseProduct((t.array() - tbar).matrix());
    if (!b.allFinite()) return false;
    const FaceDesignOf<Design> model(design_view(A), b, &sw, &xbar);
    faces.cache.reweighted();
    const double top = model.atb.cwiseAbs().maxCoeff();
    GenlassoResult r;
    auto by_faces = [&](const VectorXd& from) {
      if (genlasso_face_fit(faces, model, D, fused.edges, from, gamma * lam, lam, top, 1e-9, r,
                            fused.any_single ? &fused.single : nullptr, 2000)) return true;
      faces.cache.reset();
      return false;
    };
    const bool direct = fused.valid && (by_faces(xc) || by_faces(VectorXd::Zero(p)));
    if (!direct) {
      const double inner = std::max(1e-12, std::min(1e-9, 0.1 * tol * (1.0 + lam) / (1.0 + top)));
      r = genlasso_weighted_engine(A, sw, xbar, b, model.atb, D, Dt, op, gamma * lam, lam, xc, z,
                                   sigma0, inner, max_outer, max_inner);
      if (trace) REprintf("  domain newton %d: engine kkt %.1e tol %.1e outer %d\n", it, r.kkt, inner, r.outer);
      if (r.beta.size() != p || !r.beta.allFinite() || !r.z.allFinite()) return false;
    }
    const double an = tbar - xbar.dot(r.beta);
    const VectorXd full = (A * r.beta + off).array() + an, step = full - eta;
    double u = 1.0; bool moved = false;
    VectorXd xt, et;
    double Ft = F;
    for (int k = 0; k < 40; ++k, u *= 0.5) {
      xt = u == 1.0 ? r.beta : VectorXd(xc + u * (r.beta - xc));
      et = u == 1.0 ? full : VectorXd(eta + u * step);
      Ft = loss.value(et) + penalty(xt);
      if (Ft <= F + 1e-12 * (1.0 + std::abs(F))) { moved = true; break; }
    }
    if (trace) REprintf("  domain newton %d: F %.12g -> %.12g step %.2g held %d\n", it, F, Ft, u,
                        (int)(loss.nu.array() > 0.0).count());
    if (!moved) return false;
    const double drop = F - Ft;
    ac += u * (an - ac); xc.swap(xt);
    // New multipliers once the step solves the problem with the old ones: the
    // held rows did not change and, after many steps, F has settled too.
    if (u == 1.0 && loss.same_rows(eta, et) && (it < 20 || drop <= 1e-6 * (1.0 + std::abs(F)))) {
      loss.update(et);
      // A larger rho when the violation falls slowly.
      const double bad = std::max(0.0, -(loss.s * et).minCoeff());
      if (bad > 0.1 * violation && bad > 1e-10 * (1.0 + et.cwiseAbs().maxCoeff()) && loss.rho < 1e3 * rho0)
        loss.rho *= 10.0;
      violation = bad;
    }
    eta.swap(et);
    // The point for the certificate: held rows have phi = 0 and the dual
    // loss'(0) - s nu, and the intercept moves by the remaining violation.
    x = xc; z = r.z; a0 = ac + loss.s * loss.shift(eta, ac);
    state.phi = eta; state.dual.resize(n);
    for (int i = 0; i < n; ++i) {
      double c;
      if (loss.can[i] && (loss.nu(i) > 0.0 || loss.s * eta(i) < 0.0)) state.phi(i) = 0.0;
      loss.row(i, state.phi(i), state.dual(i), c);
      if (loss.can[i]) state.dual(i) -= loss.s * loss.nu(i);
    }
    const double kkt = check();
    if (trace) REprintf("    kkt %.2e shift %.1e\n", kkt, loss.shift(eta, ac));
    double own = -loss.base, g1, h1;
    if (dev_floor > 0.0) for (int i = 0; i < n; ++i) own += loss.row(i, state.phi(i), g1, h1);
    // Steps that lower neither F nor the residual: accept at tol, else stop.
    flat = drop <= 1e-9 * (1.0 + std::abs(F)) && !(kkt <= 0.5 * best) ? flat + 1 : 0;
    best = std::min(best, kkt);
    if (kkt <= 0.5 * tol || (flat >= 3 && kkt <= tol) || (dev_floor > 0.0 && 2.0 * own <= dev_floor)) {
      nu = loss.nu;
      diag_algorithm(Algorithm::genlasso_predictor);
      return true;
    }
    if (flat >= 15) return false;
    F = loss.value(eta) + penalty(xc);
  }
  return false;
}

}  // namespace sparsenal
#endif
