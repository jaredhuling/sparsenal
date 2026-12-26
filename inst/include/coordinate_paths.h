#ifndef SPARSENAL_COORDINATE_PATHS_H
#define SPARSENAL_COORDINATE_PATHS_H
#include "glm_active_newton.h"
#include <array>
#include <numeric>
#include "sparse_design.h"
#include "penalty_lasso.h"
#include "penalty_mcp.h"
#include "penalty_ssl.h"
#include "penalty_twin.h"
#include "ssl_theta.h"
#include "mcp_direct.h"
#include "ssnal_engine.h"
#include "glm_solve.h"
#include "glm_mcp_lla.h"
#include "engine_gap.h"
#include <memory>
#include <Rcpp.h>
#include <cstdlib>
#include <chrono>

namespace sparsenal {
// penalty.factor from R (NULL: none), for the MCP and TWIN coordinate paths.
inline VectorXd penalty_factor_vector(const Rcpp::Nullable<Rcpp::NumericVector>& pf) {
  if (pf.isNull()) return VectorXd();
  const Rcpp::NumericVector v(pf.get());
  VectorXd out(v.size());
  for (int i = 0; i < v.size(); ++i) {
    if (!std::isfinite(v[i]) || v[i] < 0.0) Rcpp::stop("pf must be finite and nonnegative.");
    out(i) = v[i];
  }
  return out;
}
// Optional numeric vector from R (NULL: empty).
inline VectorXd optional_vector(const Rcpp::Nullable<Rcpp::NumericVector>& v) {
  if (v.isNull()) return VectorXd();
  return Rcpp::as<VectorXd>(v.get());
}
inline void check_penalty_factor(const VectorXd& pf, int p) {
  if (pf.size() && pf.size() != p) Rcpp::stop("pf must have one entry per column.");
}

template <typename Design>
inline Rcpp::List ssnal_mcp_path_impl(const Design& A,
                              const Eigen::Map<Eigen::VectorXd> b,
                              const Eigen::Map<Eigen::VectorXd> lambda,
                              double gamma,
                              double sigma_init, int solver_code, double tol,
                              int max_outer = 200, int max_inner = 50,
                              double sigma_scale = 1.0, double sigma_max = 1e6,
                              const VectorXd& pf = VectorXd(),
                              const VectorXd& x_init = VectorXd()) {
  sparsenal::DiagnosticSession diagnostics(lambda.size());
  // x_init (length p, optional): the starting point of the first lambda on
  // the coordinate-descent route (zero otherwise). The certificate's native
  // re-solve (R/coef-certificate.R) uses it to restart one lambda from a
  // returned point at a tighter tolerance. The SSNAL routes ignore it.
  // SSNAL for the non-convex MCP prox. Two coupled controls fix the wide/dense
  // stall, both rooted in the same non-convexity.
  //
  // (1) sigma cap. The prox subproblem
  //       min_z 1/2 (z-arg)^2 + sigma*MCP(z)
  // is strongly convex only while the curvature margin 1/sigma - 1/gamma > 0, i.e.
  // sigma < gamma. Its firm-threshold middle slope is 1/(1 - sigma/gamma), which
  // GROWS with sigma; as sigma -> gamma the prox becomes near-singular and steep,
  // so borderline coordinates churn in/out of the active set and the ALM stops
  // contracting (residual oscillates, e.g. nnz flapping 88<->91 at R ~1e-4). The
  // previous 0.99*gamma cap left margin ~0.01/gamma -- exactly this near-singular
  // regime. Empirically a cap at 0.35*gamma is the sweet spot: margin
  // 1/sigma - 1/gamma >= (1/gamma)(1/0.35 - 1) ~= 1.86/gamma (robustly away from 0)
  // and slope 1/(1-0.35) ~= 1.54 (gentle enough to avoid churn), while still high
  // enough to accelerate the dual past the fixed-sigma=1 stall. Caps at or above
  // 0.5*gamma reintroduce the churn; smaller caps converge but need more steps.
  //
  // (2) ramp + budget. With the gentle cap a sigma ramp (the lasso strategy) is now
  // safe and accelerates the dual; the slow case is the small-lambda / large-active-
  // set tail of WIDE (p >> n) and CORRELATED SQUARE designs, whose active set
  // approaches n. At max_outer = 200 those tail lambdas stalled (iter == 200,
  // converged == FALSE, KKT ~1e-4) while the residual was still decreasing. Raising
  // the floor to 5000 lets them reach tol. Cheap in practice: well-conditioned
  // lambdas converge in ~20-30 steps and exit early, so the high floor only binds on
  // the genuinely slow non-convex subproblems.
  sigma_scale = 1.5;                                // ramp sigma (matches lasso)
  sigma_max = std::min(sigma_max, 0.35 * gamma);    // gentle: margin >> 0, slope ~1.54
  sigma_init = std::min(sigma_init, sigma_max);     // start within the cap
  max_outer = std::max(max_outer, 5000);
  MCPPenalty pen{gamma};
  check_penalty_factor(pf, (int)A.cols());
  pen.pf = pf;   // penalty.factor (empty: 1 everywhere)

  // Default route: exact MCP coordinate descent (Breheny and Huang 2011, with
  // the global one-dimensional minimizer of mcp_coordinate_min). Each lambda is
  // warm-started CD, on the fixed Gram when n >= p and p <= 3000 and on the
  // residual otherwise. A point is admitted only when the original unit-step
  // stationarity residual is at most tol, after a loose (0.1 tol) and one
  // tighter (1e-3 tol) CD stop; otherwise that lambda falls back to the
  // retained SSNAL solve from the CD point, so no uncertified CD point is
  // returned. SSNAL_MCP_CD=0 restores the SSNAL path for diagnosis; the opt-in
  // SSNAL_MCP_DIRECT experiment below takes precedence when set.
  bool cd_route = true;
  { const char* e = std::getenv("SSNAL_MCP_CD"); if (e && std::atoi(e) == 0) cd_route = false; }
  { const char* e = std::getenv("SSNAL_MCP_DIRECT"); if (e && std::atoi(e) != 0 && !pf.size()) cd_route = false; }
  if (cd_route) {
    const int n = A.rows(), p = A.cols(), nl = lambda.size();
    MatrixXd beta = MatrixXd::Zero(p, nl);
    VectorXd kkt(nl), norms(p);
    std::vector<int> iter(nl), fallback(nl, 0);
    for (int k = 0; k < p; ++k) norms(k) = design_column_norm2(A, k);
    const VectorXd bvec = b;
    VectorXd x = x_init.size() == p ? x_init : VectorXd::Zero(p), y = VectorXd::Zero(n);
    double sigma = sigma_init;
    // Gram CD when the design is tall enough that one O(n p^2) Gram build is
    // repaid along the path; residual CD otherwise.
    const bool gram = (n >= p) && (p <= 3000);
    MatrixXd G; VectorXd Atb; double bb = 0.0;
    McpFace face;   // Newton steps with a factor kept along the path (mcp_face.h)
    if (gram) { G = design_gram(A); Atb = A.transpose() * bvec; bb = bvec.squaredNorm(); }
    const double bscale = 1.0 + bvec.norm();
    // Sweep budget per CD stage. With the restricted Newton acceleration in
    // the CD solvers a certifiable point is reached in far fewer sweeps, so the
    // budget before the SSNAL fallback is bounded more tightly; it stays at the
    // former 100000 when the acceleration is switched off (SSNAL_MCP_NEWTON=0).
    const int cd_cap = mcp_newton_enabled() ? kMcpCdSweepCap : 100000;
    // The certificate's local gap and n ||A x - b||^2 of each point accepted
    // from a residual-CD solve, from the gradient it returned (engine_gap.h);
    // NaN where the point came from the Gram route or the SSNAL fallback.
    const bool egap_on = !gram && engine_gap_enabled();
    VectorXd egap = VectorXd::Constant(nl, std::numeric_limits<double>::quiet_NaN()), erss = egap;
    CoefPenaltySpec egap_spec;
    if (egap_on) {
      egap_spec = coef_spec_make(COEF_MCP, p, VectorXi(), VectorXd(), pen.pf);
      egap_spec.gamma = gamma;
    }
    for (int j = 0; j < nl; ++j) {
      sparsenal::DiagnosticPoint diagnostic_point(j);
      // Loose stop first, one tighter retry; the original-objective certificate
      // decides admission either way.
      bool ok = false; double r = std::numeric_limits<double>::infinity();
      VectorXd xc = x; int work = 0;
      CdGradient cdg;
      for (double ctol : {0.1 * tol, 1e-3 * tol}) {
        bool conv = false;
        if (gram) {
          McpGramCdResult cd = mcp_gram_cd_solve(G, Atb, lambda(j), gamma, xc,
              ctol * bscale, cd_cap, nullptr, &pen.pf, &face);
          xc = cd.x; conv = cd.converged; work += cd.sweeps;
        } else {
          SsnalResult cd = glm_cd_solve_one_grad(A, bvec, lambda(j), xc, 1.0, ctol,
              cd_cap, j ? lambda(j - 1) : -1.0, pen.pf, &norms,
              nullptr, gamma, nullptr, cdg);
          xc = cd.x; conv = cd.converged; work += cd.iter;
        }
        if (!xc.allFinite()) break;
        // The residual from the gradient the solve returned at xc,
        // the same formula as kkt_residual without its two O(n p) products.
        if (!gram && cdg.valid)
          r = pen.stationarity_map(xc, VectorXd(-cdg.c), lambda(j)).norm() /
              (1.0 + xc.norm() + cdg.rnorm);
        else
          r = gram ? pen.kkt_residual_gram(xc, G, Atb, bb, lambda(j))
                   : pen.kkt_residual(xc, A, bvec, lambda(j));
        if (conv && r <= tol) { ok = true; break; }
      }
      iter[j] = work;
      if (ok) {
        x = xc; y.setZero();
        if (egap_on && cdg.valid) {
          // a fresh residual (support product), not the solve's running one
          const VectorXd rr = support_times(A, x) - bvec;
          egap(j) = engine_point_gap(A, egap_spec, x, rr, VectorXd(-cdg.c), lambda(j));
          erss(j) = (double)n * rr.squaredNorm();
        }
      } else {
        SsnalResult cd; cd.x = xc;
        fallback[j] = 1;
        diag_work(Work::cd_path_rejected);
        const VectorXd x_start = cd.x.allFinite() ? cd.x : x;
        SsnalResult sr = ssnal_solve_one<MCPPenalty>(A, bvec, lambda(j), x_start,
            VectorXd::Zero(n), sigma, solver_code, tol, max_outer, max_inner,
            sigma_scale, sigma_max, nullptr, nullptr, 0.0, nullptr, pen);
        x = sr.x; sigma = std::max(sr.sigma, 1.0);
        iter[j] += sr.iter;
        r = pen.kkt_residual(x, A, bvec, lambda(j));
      }
      beta.col(j) = x; kkt(j) = r;
    }
    // Residual sum of squares on the original scale, n ||b - A x||^2 (the
    // standardized problem carries the 1/sqrt(n) scaling), so the R layer can
    // reuse it instead of recomputing x %*% beta for every lambda. A dense
    // design on the Gram route uses the expansion bb - 2 x'Atb + x'Gx, one
    // p x p product instead of an n x p one; when the fit is nearly exact the
    // expansion loses relative accuracy to cancellation, so that case, sparse
    // designs (whose products are cheaper than G x) and the residual route
    // use the residual itself.
    VectorXd dev(nl);
    for (int j = 0; j < nl; ++j) {
      const VectorXd xj = beta.col(j);
      double rss = -1.0;
      if constexpr (!std::is_same<Design, SparseAffineDesign>::value) {
        if (gram) {
          rss = bb - 2.0 * xj.dot(Atb) + xj.dot(G * xj);
          if (!(rss > 1e-8 * bb)) rss = -1.0;
        }
      }
      if (rss < 0.0) rss = (bvec - design_support_product(A, xj)).squaredNorm();
      dev(j) = (double)n * rss;
    }
    Rcpp::List out = Rcpp::List::create(Rcpp::Named("diagnostics") = diagnostics.to_R(nl),
        Rcpp::Named("beta") = beta, Rcpp::Named("npasses") = Rcpp::wrap(iter),
        Rcpp::Named("kkt") = kkt, Rcpp::Named("cd_fallback") = Rcpp::wrap(fallback),
        Rcpp::Named("deviance") = dev,
        Rcpp::Named("metric_contract") = "gaussian-rss");
    if (egap_on) engine_gap_output(out, egap, erss, nl);
    // The Gram matrix is handed to the objective-scale certificate
    // (coef_certificate.h), which then needs O(p^2) per point instead of
    // O(n p); kept to p <= 2000 to bound the copy.
    if (gram && p <= 2000) { out["gram"] = G; out["Atb"] = Atb; out["bb"] = bb; }
    return out;
  }

  // Experimental direct primal KKT SSN route.  It is deliberately opt-in
  // while its objective-basin and shape behavior are being measured.  The
  // retained SSNAL path below remains byte-for-byte the default.  Restrict the
  // spike to the same p <= 3000 regime where the engine already accepts a full
  // Gram matrix; larger problems keep their established working-set route.
  bool direct = false;
  { const char* e = std::getenv("SSNAL_MCP_DIRECT");
    direct = e && std::atoi(e) != 0 && A.cols() <= 3000 && !pf.size(); }
  if (direct) {
    const int n = A.rows(), p = A.cols(), nl = lambda.size();
    MatrixXd G = design_gram(A);
    VectorXd Atb = A.transpose() * b;
    const double bb = b.squaredNorm();
    MatrixXd beta = MatrixXd::Zero(p, nl);
    VectorXd kkt(nl), objective(nl), min_pivot(nl);
    std::vector<int> iter(nl), accepted(nl), fallback(nl), polished(nl, 0),
        curvature_failed(nl), max_active(nl);
    VectorXd x = VectorXd::Zero(p), y = VectorXd::Zero(n);
    double sigma = sigma_init;
    int direct_steps = 0, direct_accepts = 0, direct_fallbacks = 0,
        direct_polishes = 0;
    for (int j = 0; j < nl; ++j) {
      sparsenal::DiagnosticPoint diagnostic_point(j);
      const VectorXd x_start = x;
      McpDirectResult dr = mcp_direct_solve_one(
          G, Atb, bb, lambda(j), x_start, tol, 5, pen);
      direct_steps += dr.iter;
      iter[j] = dr.iter;
      accepted[j] = dr.converged ? 1 : 0;
      fallback[j] = dr.converged ? 0 : 1;
      curvature_failed[j] = dr.curvature_failed ? 1 : 0;
      max_active[j] = dr.max_active;
      min_pivot(j) = dr.min_pivot;
      if (dr.converged) {
        ++direct_accepts;
        x = dr.x;
        // The direct primal correction has no matching ALM dual state.  A
        // later fallback therefore starts its dual at zero rather than reusing
        // a stale y from a different weighted stationarity system.
        y.setZero();
      } else {
        ++direct_fallbacks;
        if (n >= 3 * p) {
          GramResult gr = ssnal_solve_one_gram<MCPPenalty>(
              G, Atb, bb, lambda(j), x_start, sigma, tol, max_outer,
              max_inner, sigma_scale, sigma_max, pen);
          x = gr.x;
          sigma = std::max(gr.sigma, 1.0);
          iter[j] += gr.iter;
          y.setZero();
        } else {
          SsnalResult sr = ssnal_solve_one<MCPPenalty>(
              A, b, lambda(j), x_start, y, sigma, solver_code, tol,
              max_outer, max_inner, sigma_scale, sigma_max, &G, &Atb, bb,
              nullptr, pen);
          x = sr.x;
          y = sr.y;
          sigma = std::max(sr.sigma, 1.0);
          iter[j] += sr.iter;
        }
        // A retained solve that exhausts its own budget can still leave the
        // point inside the local convergence neighborhood of direct KKT SSN.
        // Give that point one guarded direct polish.  This does not weaken the
        // fallback: the corrector again requires positive sparse curvature,
        // original-objective nonincrease, and the requested full KKT tolerance.
        const double fallback_kkt =
            pen.kkt_residual_gram(x, G, Atb, bb, lambda(j));
        if (fallback_kkt > tol) {
          diag_work(Work::original_problem_polish);
          McpDirectResult polish = mcp_direct_solve_one(
              G, Atb, bb, lambda(j), x, tol, 5, pen);
          direct_steps += polish.iter;
          iter[j] += polish.iter;
          max_active[j] = std::max(max_active[j], polish.max_active);
          min_pivot(j) = std::min(min_pivot(j), polish.min_pivot);
          curvature_failed[j] =
              (curvature_failed[j] || polish.curvature_failed) ? 1 : 0;
          if (polish.converged) {
            x = polish.x;
            y.setZero();
            polished[j] = 1;
            ++direct_polishes;
          }
        }
      }
      beta.col(j) = x;
      kkt(j) = pen.kkt_residual_gram(x, G, Atb, bb, lambda(j));
      objective(j) = mcp_objective_gram(x, G, Atb, bb, lambda(j), pen);
    }
    return Rcpp::List::create(Rcpp::Named("diagnostics") = diagnostics.to_R(nl),
        Rcpp::Named("beta") = beta,
        Rcpp::Named("npasses") = Rcpp::wrap(iter),
        Rcpp::Named("kkt") = kkt,
        Rcpp::Named("objective") = objective,
        Rcpp::Named("direct_accepted") = Rcpp::wrap(accepted),
        Rcpp::Named("direct_fallback") = Rcpp::wrap(fallback),
        Rcpp::Named("direct_polished") = Rcpp::wrap(polished),
        Rcpp::Named("direct_curvature_failed") = Rcpp::wrap(curvature_failed),
        Rcpp::Named("direct_min_pivot") = min_pivot,
        Rcpp::Named("direct_max_active") = Rcpp::wrap(max_active),
        Rcpp::Named("direct_steps") = direct_steps,
        Rcpp::Named("direct_accepts") = direct_accepts,
        Rcpp::Named("direct_fallbacks") = direct_fallbacks,
        Rcpp::Named("direct_polishes") = direct_polishes);
  }
  // The wide working-set route applies the penalty to column subsets, which a
  // per-coordinate penalty.factor cannot index; it is skipped when pf is set.
  SsnalPathResult<MCPPenalty> r = ssnal_solve_path<MCPPenalty>(
      A, b, lambda, sigma_init, solver_code, tol, max_outer, max_inner,
      sigma_scale, sigma_max, pen, !pf.size());
  // Per-lambda relative-KKT residual (non-convex stationarity at the unit step).
  const int nl = lambda.size();
  Eigen::VectorXd kkt(nl);
  for (int j = 0; j < nl; ++j)
    kkt(j) = pen.kkt_residual(VectorXd(r.beta.col(j)), A, b,
                              lambda(j));
  return Rcpp::List::create(Rcpp::Named("diagnostics") = diagnostics.to_R(nl),
      Rcpp::Named("beta") = r.beta,
      Rcpp::Named("npasses") = Rcpp::wrap(r.iter),
      Rcpp::Named("kkt") = kkt);
}

// Relative duality gap of the SSL rung lambda0 == lambda1, where the penalty
// equals pen_scale lambda1 pf_j |x_j| (no constant: the SSL value is taken
// relative to zero), with the definition of the coefficient certificate
// (coef_certificate.h, coef_model_gap): with r = b - A x, h = A'r and
// c_j = pen_scale lambda1 pf_j, the dual point is t r with
// t = min(1, min_j c_j / |h_j|), and
//   gap = 1/2 (1 - t)^2 ||r||^2 + sum_j (c_j |x_j| - t x_j h_j),
// divided by F = 1/2 ||r||^2 + sum_j c_j |x_j|. Unpenalized coordinates
// (pf_j = 0) need a projected dual point; for them the gap is left to the
// certificate.
template <typename Design>
inline bool ssl_lasso_rung_gap_passes(const Design& A, const Eigen::Ref<const VectorXd>& b,
                                      const VectorXd& x, double lambda1, double pen_scale,
                                      const VectorXd& pf, double tol) {
  const int p = x.size();
  if (pf.size() && !(pf.minCoeff() > 0.0)) return true;
  const VectorXd r = b - A * x;
  const VectorXd h = A.transpose() * r;
  double t = 1.0;
  for (int j = 0; j < p; ++j) {
    const double c = pen_scale * lambda1 * (pf.size() ? pf(j) : 1.0);
    if (std::abs(h(j)) > c) t = std::min(t, c / std::abs(h(j)));
  }
  double pen = 0.0, lin = 0.0;
  for (int j = 0; j < p; ++j) {
    if (x(j) == 0.0) continue;
    const double c = pen_scale * lambda1 * (pf.size() ? pf(j) : 1.0);
    pen += c * std::abs(x(j));
    lin += std::max(0.0, c * std::abs(x(j)) - t * x(j) * h(j));
  }
  const double rr = r.squaredNorm();
  const double F = 0.5 * rr + pen;
  const double gap = 0.5 * (1.0 - t) * (1.0 - t) * rr + lin;
  return F > 0.0 ? gap <= tol * F : gap == 0.0;
}

template <typename Design>
inline Rcpp::List ssnal_ssl_path_impl(const Design& A,
                              const Eigen::Map<Eigen::VectorXd> b,
                              const Eigen::Map<Eigen::VectorXd> lambda0,
                              double lambda1, double theta_init,
                              double theta_fixed, double pen_scale,
                              double sigma_init, int solver_code, double tol,
                              int max_outer = 5000, int max_inner = 50,
                              double sigma_scale = 1.0, double sigma_max = 1e6,
                              int max_theta_iter = 50,
                              double sigma_frac = 0.5, double jac_floor = 1e-3,
                              const VectorXd& pf = VectorXd()) {
  sparsenal::DiagnosticSession diagnostics(lambda0.size());
  const int n = A.rows(), p = A.cols(), nl = lambda0.size();
  check_penalty_factor(pf, p);
  const VectorXd* pfp = pf.size() ? &pf : nullptr;
  const bool fixed_theta = (theta_fixed > 0.0);
  MatrixXd beta = MatrixXd::Zero(p, nl);
  Eigen::VectorXd kkt(nl), thetas(nl);
  std::vector<int> npasses(nl);

  // The ramp is bounded by the penalty's weak-convexity limit
  // (prox_sigma_limit), which keeps each proximal subproblem strongly convex;
  // a positive surrogate Jacobian does not justify crossing it. A further
  // fixed cap of 1 slowed SSNAL to linear convergence on rungs where the
  // limit exceeds 1, including lambda0 == lambda1, where the penalty is the
  // convex lasso and no limit applies.
  sigma_scale = std::max(sigma_scale, 1.5);

  // Tall dense designs (n >= p, p <= 3000): the Newton systems of the dual
  // solve are formed from the fixed Gram G = A'A, O(|J|^2) per system
  // instead of O(n |J|^2). The first rungs (lambda0 near lambda1) carry
  // active sets of several hundred to p coordinates, where the dual-space
  // products dominated the path (about 0.3 s per outer step at |J| = 800 on
  // a 4500 x 2000 design). SSNAL_SSL_GRAM=0 restores the dual-space route.
  MatrixXd G; VectorXd Atb; double bb = 0.0;
  bool use_gram = false;
  if constexpr (std::is_same<Design, MatrixXd>::value) {
    const char* e = std::getenv("SSNAL_SSL_GRAM");
    use_gram = !(e && std::atoi(e) == 0) && n >= p && p <= 3000;
  }
  if (use_gram) { G = design_gram(A); Atb = A.transpose() * b; bb = b.squaredNorm(); }
  const MatrixXd* Gp = use_gram ? &G : nullptr;
  const VectorXd* Atbp = use_gram ? &Atb : nullptr;
  // Warm-started primal/dual carried down the lambda0 ladder.
  VectorXd x = VectorXd::Zero(p), y = VectorXd::Zero(n);
  double theta = fixed_theta ? theta_fixed : theta_init;
  // Path-level storage for the engine's copy of A[,J].
  WorkMatrix aj_path;
  WorkMatrix* ajp = work_buffer_enabled() ? &aj_path : nullptr;

  for (int j = 0; j < nl; ++j) {

    sparsenal::DiagnosticPoint diagnostic_point(j);
    const double l0 = lambda0(j);
    SSLPenalty cap_pen{l0,lambda1,theta,pen_scale,jac_floor}; cap_pen.pf = pf;
    double cap = cap_pen.prox_sigma_limit(sigma_max);
    // Retain a caller's stricter exact-Jacobian safety fraction.
    if (jac_floor<=0.0 && l0>lambda1 && sigma_frac<0.5)
      cap = std::min(cap,2.0*sigma_frac*cap_pen.prox_sigma_limit(
          std::numeric_limits<double>::max()));
    double sigma = std::min(std::max(sigma_init, 1e-12), cap);

    int rung_iter = 0;
    const int n_theta = fixed_theta ? 1 : std::max(max_theta_iter,1);
    for (int ti = 0; ti < n_theta; ++ti) {
      SSLPenalty pen{l0, lambda1, theta, pen_scale, jac_floor}; pen.pf = pf;
      SsnalResult r = ssnal_solve_one<SSLPenalty>(
          A, b, /*lambda (ignored by SSL)*/ 0.0, x, y, sigma, solver_code, tol,
          max_outer, max_inner, sigma_scale, cap,
          Gp, Atbp, bb, nullptr, pen, ajp);
      x = r.x; y = r.y; rung_iter += r.iter;
      sigma = std::min(std::max(r.sigma, 1.0), cap);
      if (fixed_theta) break;
      diag_work(Work::theta_updates);
      theta=ssl_conditional_theta(x,l0,lambda1,theta,pfp);
      // Certify coefficients at the UPDATED theta. A small theta change alone
      // is not a joint stopping certificate; theta's conditional solve is
      // independently checked again by the R joint diagnostics.
      SSLPenalty updated_pen{l0,lambda1,theta,pen_scale,jac_floor}; updated_pen.pf = pf;
      const double joint_kkt=updated_pen.kkt_residual(x,A,b,0.0);
      if (std::isfinite(joint_kkt) && joint_kkt<=tol) break;
    }
    // At lambda0 == lambda1 the rung is a convex lasso, whose certificate also
    // requires the relative duality gap to be at most tol; the gap can exceed
    // the stationarity residual severalfold. When it does, SSNAL continues
    // once at a tenfold tighter residual. A point stopped on the residual
    // alone far from the gap (tol = 1e-4 on a 500 x 2000 design) was
    // otherwise refined by the certificate's first-order polish for about
    // 50 s; from the closer start of this one round the polish needs a few
    // steps. Further rounds were slower than the polish at tol = 1e-8.
    if (l0 == lambda1 && !ssl_lasso_rung_gap_passes(A, b, x, lambda1, pen_scale, pf, tol)) {
      SSLPenalty pen{l0, lambda1, theta, pen_scale, jac_floor}; pen.pf = pf;
      SsnalResult r = ssnal_solve_one<SSLPenalty>(
          A, b, /*lambda (ignored by SSL)*/ 0.0, x, y, sigma, solver_code, 0.1 * tol,
          max_outer, max_inner, sigma_scale, cap,
          Gp, Atbp, bb, nullptr, pen, ajp);
      x = r.x; y = r.y; rung_iter += r.iter;
      sigma = std::min(std::max(r.sigma, 1.0), cap);
    }
    beta.col(j) = x;
    npasses[j] = rung_iter;
    thetas(j) = theta;
    // Per-rung non-convex stationarity residual at the converged (beta, theta).
    SSLPenalty pen_f{l0, lambda1, theta, pen_scale}; pen_f.pf = pf;
    kkt(j) = pen_f.kkt_residual(x, A, b, 0.0);
  }
  return Rcpp::List::create(Rcpp::Named("diagnostics") = diagnostics.to_R(nl),
      Rcpp::Named("beta") = beta,
      Rcpp::Named("npasses") = Rcpp::wrap(npasses),
      Rcpp::Named("kkt") = kkt,
      Rcpp::Named("theta") = thetas);
}

template <typename Design>
inline Rcpp::List ssnal_twin_path_impl(const Design& A,
                               const Eigen::Map<Eigen::VectorXd> b,
                               const Eigen::Map<Eigen::VectorXd> lambda,
                               int variant, double tau, double jac_floor,
                               double sigma_init, int solver_code, double tol,
                               int max_outer = 200, int max_inner = 50,
                               double sigma_scale = 1.5, double sigma_max = 1e6,
                               const VectorXd& pf = VectorXd()) {
  sparsenal::DiagnosticSession diagnostics(lambda.size());
  sigma_scale = 1.5;                                     // ramp sigma (matches lasso)
  sigma_max = std::min(sigma_max, 1.0);                  // moderate cap; NO tau-tied hard cap
  sigma_init = std::min(std::max(sigma_init, 1e-12), sigma_max);
  // Modest SSNAL outer budget (NOT the MCP/SSL 5000 floor). TWIN's non-convex
  // stalls (twin.a's discontinuity; twin.exp's redescending region where the
  // jac_floor surrogate gives a weak Newton direction) do NOT converge by
  // grinding more ALM steps -- they are caught by the FISTA polish below -- so a
  // high floor would only burn iterations on the stalling rungs. Typical rungs
  // converge second-order in tens of steps; 200 lets the well-behaved rungs
  // finish in SSNAL while bounding the wasted work on a stalled one (which FISTA
  // then polishes to stationarity, cheaply -- a warm-started polish is 1-5 steps).
  max_outer = std::min(std::max(max_outer, 200), 200);
  TwinPenalty pen{variant, tau, jac_floor};
  check_penalty_factor(pf, (int)A.cols());
  pen.pf = pf;   // penalty.factor (empty: 1 everywhere)

  const int n = A.rows(), p = A.cols(), nl = lambda.size();
  const Design& Amat = A;
  VectorXd bvec(b);

  // ----- PROX-GRADIENT (ISTA) FALLBACK: the load-bearing fix for twin.a -------
  // ROOT CAUSE of the twin.a path stall. TWIN's prox is the GLOBAL argmin of a
  // non-convex scalar objective, so it is DISCONTINUOUS at each coordinate's
  // entry threshold. For twin.a specifically the "1/b" tail root EXPANDS: at the
  // threshold the coordinate jumps 0 -> ~(t*d_a)^{1/3}, which at a path-head step
  // t = sigma*lambda ~ O(30) is a LARGE jump (~1.8), not a small one. The SSNAL
  // inner semismooth-Newton uses an Armijo line search on the ALM dual merit,
  // which evaluates the FULL-vector prox; perturbing the many near-threshold
  // INACTIVE coordinates flips their prox by that large amount, so the merit is
  // discontinuous at alpha = 0+ (verified: gd < 0 yet psi(0+) jumps above psi(0)),
  // NO Armijo step is ever accepted, and the outer iterate drifts to a
  // NON-stationary point (e.g. beta_1 = 3.67 where the true global min is 3.107,
  // reached transiently at outer iter 2 then abandoned). twin.b does NOT stall
  // because its bounded tail makes the threshold jump tiny (~0.15). Neither a
  // gentler nor a larger sigma resolves it (small sigma cannot even activate the
  // strong coordinates; the jump magnitude is set by t and lambda is fixed by the
  // path), and a cold restart lands in the same line-search trap.
  //
  // FIX. Prox-gradient (ISTA) with backtracking is IMMUNE to this: it needs only
  // the prox VALUE (the exact global argmin, already validated), never a merit
  // line search through the discontinuity, and its majorization-minimization step
  // decreases the true non-convex objective F(x) = 1/2||Ax-b||^2 + lambda*rho(x)
  // monotonically to a stationary point (Attouch-Bolte; the global-argmin prox is
  // exactly the MM subproblem minimizer). For the stalled rungs it converges in a
  // handful of steps (the true point IS the one-step prox-gradient fixed point).
  // We run the fast SSNAL first and only POLISH a rung with ISTA when SSNAL comes
  // back non-stationary (kkt > tol), keeping whichever iterate is more stationary
  // -- honest, not a tolerance relaxation, and it binds only on the few active-set
  // growth transitions. Warm start the next rung from the kept (polished) x.
  const bool have_gram = (solver_code != 2 && p <= 3000);
  MatrixXd G; VectorXd Atb; double bb = 0.0;
  if (have_gram) { if constexpr (std::is_same<Design,SparseAffineDesign>::value) G = design_gram(Amat);
    else G.noalias() = Amat.transpose() * Amat;
    Atb = Amat.transpose() * bvec; bb = bvec.squaredNorm(); }
  const MatrixXd* Gptr = have_gram ? &G : nullptr;
  const VectorXd* Atbptr = have_gram ? &Atb : nullptr;

  // Smooth-part value/gradient of F at x (Gram form when available).
  auto fval = [&](const VectorXd& xx) -> double {
    if (have_gram) { double q = xx.dot(G * xx) - 2.0 * xx.dot(Atb) + bb;
      return 0.5 * (q < 0.0 ? 0.0 : q); }
    VectorXd r = Amat * xx - bvec; return 0.5 * r.squaredNorm();
  };
  auto fgrad = [&](const VectorXd& xx) -> VectorXd {
    if (have_gram) return G * xx - Atb;
    return Amat.transpose() * (Amat * xx - bvec);
  };
  auto kkt_at = [&](const VectorXd& xx, double lam) -> double {
    return have_gram ? pen.kkt_residual_gram(xx, G, Atb, bb, lam)
                     : pen.kkt_residual(xx, Amat, bvec, lam);
  };
  // One backtracking prox-gradient (MM) step at the point `xp`: returns the new
  // iterate and leaves `step` at the accepted step size. Sufficient decrease
  // fxn <= f(xp) + g.diff + (1/2s)||diff||^2 holds regardless of rho's convexity
  // (the global-argmin prox is the exact MM subproblem minimizer).
  auto pg_step = [&](const VectorXd& xp, double lam, double& step) -> VectorXd {
    VectorXd g = fgrad(xp);
    double fxp = fval(xp);
    double s = std::min(step * 2.0, 1.0);
    VectorXd xn;
    for (int bt = 0; bt < 50; ++bt) {
      VectorXd arg = xp - s * g;
      xn = pen.prox(arg, s * lam, 1.0);
      VectorXd diff = xn - xp;
      if (fval(xn) <= fxp + g.dot(diff) + (0.5 / s) * diff.squaredNorm() + 1e-12) break;
      s *= 0.5;
    }
    step = s;
    return xn;
  };
  // MONOTONE FISTA with adaptive restart on the non-convex objective. Nesterov
  // extrapolation gives O(1/k^2)-class progress (hundreds of steps, vs ISTA's
  // tens of thousands on the redescending twin.exp rungs); the monotone
  // safeguard + restart (fall back to a plain prox-gradient step from x whenever
  // the extrapolated step fails to decrease F, and reset momentum) keeps it a
  // descent method on the non-convex F, so it still converges to a stationary
  // point. Returns a stationary x.
  auto fista_polish = [&](VectorXd x0, double lam, double& step) -> VectorXd {
    VectorXd x = x0, v = x0;                    // v = extrapolation point
    double tmom = 1.0, Fx = fval(x) + pen.value(x, lam);
    for (int it = 0; it < 5000; ++it) {
      diag_work(Work::fista_iterations); diag_algorithm(Algorithm::fista);
      VectorXd xn = pg_step(v, lam, step);
      double Fxn = fval(xn) + pen.value(xn, lam);
      if (Fxn > Fx) {                           // non-monotone: restart from x
        xn = pg_step(x, lam, step);
        Fxn = fval(xn) + pen.value(xn, lam);
        tmom = 1.0;
      }
      double tnew = 0.5 * (1.0 + std::sqrt(1.0 + 4.0 * tmom * tmom));
      v = xn + ((tmom - 1.0) / tnew) * (xn - x);
      double dn = (xn - x).norm();
      x = xn; tmom = tnew; Fx = Fxn;
      if (dn <= 1e-13 * (1.0 + x.norm())) break;
      if ((it % 5) == 0 && kkt_at(x, lam) < tol) break;
    }
    return x;
  };

  MatrixXd beta = MatrixXd::Zero(p, nl);
  std::vector<int> iters(nl);
  Eigen::VectorXd kkt(nl);
  VectorXd x = VectorXd::Zero(p), y = VectorXd::Zero(n);
  double sigma = sigma_init;
  double ista_step = 1.0;                                // adaptive prox-gradient step
  // Exact coordinate descent (default; SSNAL_TWIN_CD=0 restores the previous
  // route). On the standardized design every coordinate has curvature d_j =
  // ||A_j||^2 = 1 up to rounding, and the exact coordinate minimizer of
  // d/2 b^2 - g b + lambda rho(|b|) is the global scalar prox at v = g/d,
  // t = lambda/d, so a CD fixed point is a fixed point of the unit-step
  // certificate below. Fixed Gram when n >= p and p <= 3000, residual
  // otherwise. A CD point is kept only when it passes the certificate at tol;
  // otherwise the existing route runs and the CD point remains a candidate.
  bool cd_route = true;
  { const char* e = std::getenv("SSNAL_TWIN_CD"); if (e && std::atoi(e) == 0) cd_route = false; }
  const bool cd_gram = have_gram && n >= p;
  VectorXd cd_norms;
  if (cd_route && !cd_gram) { cd_norms.resize(p); for (int k = 0; k < p; ++k) cd_norms(k) = design_column_norm2(Amat, k); }
  const double cd_bscale = 1.0 + bvec.norm();
  CdGradient cd_grad;   // gradient at the last residual-CD point
  auto cd_solve = [&](VectorXd x0, double lam, double lam_prev, double ctol, bool& conv, int& work) -> VectorXd {
    if (cd_gram) {
      McpGramCdResult cd = mcp_gram_cd_solve(G, Atb, lam, 0.0, x0, ctol * cd_bscale, 100000, &pen, &pen.pf);
      conv = cd.converged; work += cd.sweeps; return cd.x;
    }
    SsnalResult cd = glm_cd_solve_one_grad(Amat, bvec, lam, x0, 1.0, ctol, 100000, lam_prev,
        pen.pf, &cd_norms, nullptr, 0.0, &pen, cd_grad);
    conv = cd.converged; work += cd.iter; return cd.x;
  };
  // The unit-step residual at a CD point from the gradient the solve returned
  // there, the formula of TwinPenalty::kkt_residual without its two
  // O(n p) products; kkt_at otherwise.
  auto cd_kkt = [&](const VectorXd& xx, double lam) -> double {
    if (cd_gram || !cd_grad.valid) return kkt_at(xx, lam);
    return (xx - pen.prox(VectorXd(xx + cd_grad.c), lam, 1.0)).norm() /
           (1.0 + xx.norm() + cd_grad.rnorm);
  };
  // Discontinuous-prox variants (twin.a = 0, twin.exp = 2): FISTA prox-gradient
  // is the PRIMARY inner solver and the SSNAL solve is a fallback, mirroring the
  // GLM twin driver. Rationale (measured there, and the cause of the CV-scale
  // stall here): the merit line search inside ssnal_solve_one evaluates the
  // FULL-vector prox at every trial step, and each twin.exp prox is a safeguarded
  // Newton with tens of exp evaluations per coordinate -- a stalled rung grinds
  // its whole outer budget at enormous cost while a warm FISTA polish reaches
  // stationarity in a handful of steps. accept_tol relaxes toward a few x tol but
  // is capped at the absolute stationarity gate (1e-6) so a loose user tol can
  // never accept a rung above the gate. twin.b (continuous prox, no stall) keeps
  // the SSNAL-primary ordering unchanged.
  const bool discont = (variant == 0 || variant == 2);
  const double accept_tol = std::min(5.0 * tol, 1e-6);
  for (int j = 0; j < nl; ++j) {
    sparsenal::DiagnosticPoint diagnostic_point(j);
    VectorXd xj; double kj; int itj = 0;
    VectorXd x_cd; double k_cd = std::numeric_limits<double>::infinity();
    if (cd_route) {
      VectorXd xc = x; int work = 0;
      for (double ctol : {0.1 * tol, 1e-3 * tol}) {
        bool conv = false;
        xc = cd_solve(xc, lambda(j), j ? lambda(j - 1) : -1.0, ctol, conv, work);
        if (!xc.allFinite()) break;
        k_cd = cd_kkt(xc, lambda(j));
        if (conv && k_cd <= tol) break;
      }
      if (xc.allFinite()) x_cd = xc; else k_cd = std::numeric_limits<double>::infinity();
      itj = work;
    }
    if (cd_route && k_cd <= tol) {
      xj = x_cd; kj = k_cd;
    } else if (discont) {
      double st1 = ista_step;
      VectorXd xw = fista_polish(x, lambda(j), st1);
      kj = kkt_at(xw, lambda(j)); xj = xw;
      if (kj <= accept_tol) { ista_step = st1; }
      else {
        // FISTA grossly non-stationary: fall back to the SSNAL solve (warm),
        // then a FISTA polish from its iterate, then a cold FISTA; keep the
        // lowest-KKT certificate among all candidates.
        SsnalResult r = ssnal_solve_one<TwinPenalty>(Amat, bvec, lambda(j), x, y,
            sigma, solver_code, tol, max_outer, max_inner, sigma_scale, sigma_max,
            Gptr, Atbptr, bb, nullptr, pen);
        itj = r.iter; sigma = std::max(r.sigma, 1.0);
        if (r.kkt < kj) { xj = r.x; kj = r.kkt; }
        if (kj > accept_tol) {
          double st2 = ista_step;
          VectorXd xs = fista_polish(r.x, lambda(j), st2);
          double ks = kkt_at(xs, lambda(j));
          if (ks < kj) { xj = xs; kj = ks; ista_step = st2; }
        }
        if (kj > accept_tol) {
          double st3 = 1.0;
          diag_work(Work::cold_restart_attempted);
          VectorXd xc = fista_polish(VectorXd::Zero(p), lambda(j), st3);
          double kc = kkt_at(xc, lambda(j));
          if (kc < kj) { diag_work(Work::cold_restart_accepted); xj = xc; kj = kc; ista_step = st3; }
        }
      }
    } else {
      // twin.b: SSNAL-primary waterfall, unchanged.
      SsnalResult r = ssnal_solve_one<TwinPenalty>(Amat, bvec, lambda(j), x, y,
          sigma, solver_code, tol, max_outer, max_inner, sigma_scale, sigma_max,
          Gptr, Atbptr, bb, nullptr, pen);
      xj = r.x; kj = r.kkt; itj = r.iter; sigma = std::max(r.sigma, 1.0);
      if (kj > tol) {
        double st1 = ista_step;
        VectorXd xw = fista_polish(r.x, lambda(j), st1);
        double kw = kkt_at(xw, lambda(j));
        if (kw < kj) { xj = xw; kj = kw; ista_step = st1; }
        if (kj > tol) {
          double st2 = 1.0;
          diag_work(Work::cold_restart_attempted);
          VectorXd xc = fista_polish(VectorXd::Zero(p), lambda(j), st2);
          double kc = kkt_at(xc, lambda(j));
          if (kc < kj) { diag_work(Work::cold_restart_accepted); xj = xc; kj = kc; ista_step = st2; }
        }
      }
    }
    if (cd_route && k_cd > tol) {
      diag_work(Work::cd_path_rejected);
      if (k_cd < kj) { xj = x_cd; kj = k_cd; }
    }
    beta.col(j) = xj;
    iters[j] = itj;
    kkt(j) = kj;
    // Warm start the next rung from the kept solution (re-derive the dual for the
    // SSNAL warm start as the current residual y = A x - b of the kept x).
    x = xj; y = Amat * xj - bvec;
  }
  // Backward refinement pass (discontinuous prox only), as in the GLM driver: a
  // forward first-order sweep can settle on a worse local minimum at a rapid-
  // densification rung, where the better branch differs in SUPPORT; the denser
  // neighbour (rung j+1) already carries that support, so a FISTA polish warm-
  // started from it descends within the better basin. Keep the re-solved point
  // only when it is stationary (capped at the absolute gate) and strictly lowers
  // the penalized objective, so the pass can only improve the path.
  if (discont) {
    const double back_tol = std::min(3.0 * tol, 1e-6);
    auto obj_at = [&](const VectorXd& xx, double lam) -> double {
      return fval(xx) + pen.value(xx, lam);
    };
    double back_step = 1.0;
    // Saturation guard, as in the GLM driver: with p > n the twin.a and twin.exp
    // penalties vanish along null-space directions of an interpolating fit, so
    // the backward pass must not carry a saturated point (R^2 above 0.999, the
    // devmax ceiling) up to a rung whose own point is not saturated.
    const double sat_val = 0.5 * (1.0 - 0.999) * bvec.squaredNorm();
    auto saturated = [&](const VectorXd& xx) -> bool { return fval(xx) < sat_val; };
    for (int j = nl - 2; j >= 0; --j) {
      sparsenal::DiagnosticPoint diagnostic_point(j);
      diag_work(Work::backward_refinement);
      VectorXd xb; double kb;
      if (cd_route) {
        bool conv = false; int work = 0;
        xb = cd_solve(beta.col(j + 1), lambda(j), -1.0, 1e-3 * tol, conv, work);
        kb = xb.allFinite() ? kkt_at(xb, lambda(j)) : std::numeric_limits<double>::infinity();
      } else {
        double stp = back_step;
        xb = fista_polish(beta.col(j + 1), lambda(j), stp);
        kb = kkt_at(xb, lambda(j));
        back_step = stp;
      }
      if (kb <= back_tol &&
          obj_at(xb, lambda(j)) < obj_at(beta.col(j), lambda(j)) &&
          (saturated(beta.col(j)) || !saturated(xb))) {
        beta.col(j) = xb; kkt(j) = kb;
      }
    }
  }
  Rcpp::List out = Rcpp::List::create(Rcpp::Named("diagnostics") = diagnostics.to_R(nl),
      Rcpp::Named("beta") = beta,
      Rcpp::Named("npasses") = Rcpp::wrap(iters),
      Rcpp::Named("kkt") = kkt);
  // The Gram matrix for the objective-scale certificate (coef_certificate.h).
  if (have_gram && p <= 2000) { out["gram"] = G; out["Atb"] = Atb; out["bb"] = bb; }
  return out;
}

template <typename Design>
inline Rcpp::List glm_mcp_path_impl(const Design& A,
                            Eigen::VectorXd y,
                            Eigen::VectorXd weights,
                            Eigen::VectorXd offset,
                            int code, double theta, double var_power,
                            Eigen::VectorXd lambda, double gamma,
                            double sigma_init, int solver_code, double tol,
                            int max_irls, int max_outer, int max_inner,
                            double sigma_scale, double sigma_max,
                            int glm_method, double a0_init = 0.0,
                            const VectorXd& pf = VectorXd(),
                            const VectorXd& x_init = VectorXd()) {
  sparsenal::DiagnosticSession diagnostics(lambda.size());
  const bool prof = glm_prof_on();
  double _tp = 0.0;
  if (prof) { glm_prof_reset(); _tp = glm_prof_now(); }
  fglm::FamilyParams params; params.theta = theta; params.var_power = var_power;
  const int p = A.cols(), nl = lambda.size();
  const Design& Amat = A;

  // Non-convex sigma discipline (mirrors ssnal_mcp_path_cpp exactly).
  sigma_scale = 1.5;
  sigma_max = std::min(sigma_max, 0.35 * gamma);
  sigma_init = std::min(sigma_init, sigma_max);
  max_outer = std::max(max_outer, 5000);
  MCPPenalty pen{gamma};
  check_penalty_factor(pf, (int)A.cols());
  pen.pf = pf;   // penalty.factor (empty: 1 everywhere)

  Eigen::MatrixXd beta(p, nl);
  Eigen::VectorXd a0(nl), dev(nl), kkt(nl);
  Rcpp::IntegerVector iter(nl);

  // Experimental globalized MCP route. Every lambda is anchored by the
  // finite convex lasso solution, followed by a few LLA weighted-lasso
  // majorizations and then the local direct KKT corrector.  A rung is retained
  // only with full MCP-GLM KKT certification; otherwise the byte-identical
  // solver below is run from its original warm start.  The default is inert.
  bool lla_route = false;
  { const char* e = std::getenv("SSNAL_MCP_LLA");
    lla_route = e && std::atoi(e) != 0 && !pf.size(); }
  if (lla_route) {
    int max_lla = 1;
    { const char* e = std::getenv("SSNAL_MCP_LLA_MAX");
      if (e) max_lla = std::max(1, std::atoi(e)); }
    Rcpp::IntegerVector lla_stages(nl), lla_rejected(nl), direct_corrections(nl),
        direct_accepted(nl), retained_fallback(nl), separation_rejected(nl);
    Eigen::VectorXd objective(nl);
    Eigen::VectorXd x = Eigen::VectorXd::Zero(p);
    Eigen::VectorXd x_anchor = Eigen::VectorXd::Zero(p);
    double a0c = a0_init, sigma = sigma_init;
    double a0_anchor = a0_init;
    for (int j = 0; j < nl; ++j) {
      sparsenal::DiagnosticPoint diagnostic_point(j);
      const VectorXd x_start = x;
      const double a0_start = a0c, sigma_start = sigma;
      int work = 0;

      // Convex finite-branch anchor.  penalty.factor=1 selects the existing
      // full-coordinate weighted-CD implementation (no nonconvex ALM work).
      LassoPenalty lasso_anchor;
      lasso_anchor.pf = VectorXd::Ones(p);
      GlmSolveResult la = glm_solve_one<LassoPenalty>(
          Amat, y, weights, offset, code, params, lambda(j), x_anchor,
          a0_anchor, 1.0, solver_code, tol, max_irls, max_outer, max_inner,
          sigma_scale, sigma_max, 2, lasso_anchor);
      work += la.irls_iter;
      if (!la.converged && la.kkt > tol) {
        GlmSolveResult lac = glm_solve_one<LassoPenalty>(
            Amat, y, weights, offset, code, params, lambda(j),
            Eigen::VectorXd::Zero(p), a0_init, 1.0, solver_code, tol, max_irls,
            max_outer, max_inner, sigma_scale, sigma_max, 2, lasso_anchor);
        work += lac.irls_iter;
        if (lac.kkt < la.kkt) la = lac;
      }
      x_anchor = la.beta;
      a0_anchor = la.a0;
      const VectorXd beta_anchor = la.beta;
      const McpGlmEval anchor = mcp_glm_eval(
          Amat, y, weights, offset, code, params, beta_anchor, la.a0,
          lambda(j), pen);
      VectorXd xl = beta_anchor;
      double a0l = la.a0;
      McpGlmEval current = anchor;
      double sigma_l = std::max(la.sigma, 1.0);

      // LLA: p'(|beta_j|)/lambda = max(1-|beta_j|/(gamma*lambda),0).
      // Exact convex-majorizer descent plus the finite-branch guard is the
      // globalization; full MCP KKT, not LLA iterate change, certifies exit.
      for (int q = 0; q < max_lla && current.valid && current.kkt > tol; ++q) {
        diag_work(Work::lla_stages); diag_algorithm(Algorithm::lla);
        LassoPenalty lla_pen;
        lla_pen.pf.resize(p);
        for (int c = 0; c < p; ++c)
          lla_pen.pf(c) = std::max(
              0.0, 1.0 - std::abs(xl(c)) / (gamma * lambda(j)));
        GlmSolveResult lr = glm_solve_one<LassoPenalty>(
            Amat, y, weights, offset, code, params, lambda(j), xl, a0l,
            sigma_l, solver_code, tol, max_irls, max_outer, max_inner,
            sigma_scale, sigma_max, 2, lla_pen);
        work += lr.irls_iter;
        McpGlmEval candidate = mcp_glm_eval(
            Amat, y, weights, offset, code, params, lr.beta, lr.a0,
            lambda(j), pen);
        const bool branch_ok = mcp_glm_branch_safe(
            code, candidate, lr.beta, anchor, beta_anchor);
        if (!branch_ok && candidate.valid && mcp_is_binomial(code))
          separation_rejected[j] = 1;
        const double allow = 1e-10 *
            (1.0 + std::abs(current.objective));
        if (!branch_ok || candidate.objective > current.objective + allow) {
          diag_work(Work::majorizer_rejected);
          lla_rejected[j] = 1;
          break;
        }
        const double move = (lr.beta - xl).norm() + std::abs(lr.a0 - a0l);
        xl = lr.beta;
        a0l = lr.a0;
        current = candidate;
        sigma_l = std::max(lr.sigma, 1.0);
        ++lla_stages[j];
        if (move <= 1e-8 * (1.0 + xl.norm() + std::abs(a0l))) break;
      }

      McpGlmDirectResult correct;
      if (p <= 3000 && current.valid && current.kkt > tol) {
        correct = mcp_glm_direct_correct(
            Amat, y, weights, offset, code, params, lambda(j), pen, xl, a0l,
            beta_anchor, anchor, tol, 5);
        direct_corrections[j] = correct.corrections;
        work += correct.corrections;
        if (correct.separation_rejected) separation_rejected[j] = 1;
        if (correct.converged) {
          xl = correct.beta;
          a0l = correct.a0;
          current = correct.eval;
          direct_accepted[j] = 1;
        }
      }

      // Certification failure means the experiment has no authority to alter
      // this rung: run the retained solver from the exact incoming warm state,
      // including its established cold-restart safeguard.
      if (!current.valid || current.kkt > tol ||
          !mcp_glm_branch_safe(code, current, xl, anchor, beta_anchor)) {
        retained_fallback[j] = 1;
        GlmSolveResult r = glm_solve_one<MCPPenalty>(
            Amat, y, weights, offset, code, params, lambda(j), x_start,
            a0_start, sigma_start, solver_code, tol, max_irls, max_outer,
            max_inner, sigma_scale, sigma_max, glm_method, pen);
        work += r.irls_iter;
        if (!r.converged && r.kkt > tol) {
          diag_work(Work::cold_restart_attempted);
      GlmSolveResult rc = glm_solve_one<MCPPenalty>(
              Amat, y, weights, offset, code, params, lambda(j),
              Eigen::VectorXd::Zero(p), a0_init, sigma_init, solver_code, tol,
              max_irls, max_outer, max_inner, sigma_scale, sigma_max,
              glm_method, pen);
          work += rc.irls_iter;
          if (rc.kkt < r.kkt) { diag_work(Work::cold_restart_accepted); r = rc; }
        }
        xl = r.beta;
        a0l = r.a0;
        sigma_l = r.sigma;
        current = mcp_glm_eval(
            Amat, y, weights, offset, code, params, xl, a0l, lambda(j), pen);
        if (!current.valid) {
          current.dev = r.dev;
          current.kkt = r.kkt;
        }
      }

      beta.col(j) = xl;
      a0(j) = a0l;
      dev(j) = current.dev;
      kkt(j) = current.kkt;
      objective(j) = current.objective;
      iter(j) = work;
      x = xl;
      a0c = a0l;
      sigma = std::min(std::max(sigma_l, 1.0), sigma_max);
    }
    if (prof) {
      glm_prof().t_total = glm_prof_now() - _tp;
      glm_prof_report("mcp-lla", (int)Amat.rows(), (int)Amat.cols(), nl);
    }
    return Rcpp::List::create(Rcpp::Named("diagnostics") = diagnostics.to_R(nl),
        Rcpp::Named("beta") = beta, Rcpp::Named("a0") = a0,
        Rcpp::Named("dev") = dev, Rcpp::Named("npasses") = iter,
        Rcpp::Named("metric_contract") = "glm-deviance",
        Rcpp::Named("metric_family_code") = code,
        Rcpp::Named("kkt") = kkt, Rcpp::Named("objective") = objective,
        Rcpp::Named("lla_stages") = lla_stages,
        Rcpp::Named("lla_rejected") = lla_rejected,
        Rcpp::Named("direct_corrections") = direct_corrections,
        Rcpp::Named("direct_accepted") = direct_accepted,
        Rcpp::Named("retained_fallback") = retained_fallback,
        Rcpp::Named("separation_rejected") = separation_rejected);
  }

  // x_init: the head solution when some coordinates are unpenalized (their
  // GLM fit, penalized coordinates at zero); zero otherwise.
  const Eigen::VectorXd x_cold = x_init.size() == p ? x_init : Eigen::VectorXd(Eigen::VectorXd::Zero(p));
  Eigen::VectorXd x = x_cold;
  double a0c = a0_init, sigma = sigma_init;
  // Active-set Newton path solver (glm_active_newton.h) for the logit and
  // log-link Poisson families.
  GlmNewtonRoute<Design> newton(glm_method == 2 && tol > 0.0, Amat, y, weights, offset, code, params,
                                pf, gamma, x, a0c);
  for (int j = 0; j < nl; ++j) {
    sparsenal::DiagnosticPoint diagnostic_point(j);
    GlmSolveResult r;
    bool newton_solved = false;
    if (newton.solve(lambda(j), j > 0 ? lambda(j - 1) : lambda(0), tol, max_irls, r.beta)) {
      r.a0 = newton.a0(); r.irls_iter = newton.steps(); r.sigma = sigma;
      r.dev = newton.dev(); r.kkt = newton.stationarity(lambda(j));
      if (!(r.kkt >= 0.0 && r.kkt <= tol)) {
        const McpGlmEval e = mcp_glm_eval(Amat, y, weights, offset, code, params, r.beta, r.a0, lambda(j), pen);
        r.dev = e.dev; r.kkt = e.valid ? e.kkt : std::numeric_limits<double>::infinity();
      }
      newton_solved = r.converged = r.kkt <= tol;
      if (newton_solved) diag_algorithm(Algorithm::active_newton);
    }
    if (!newton_solved)
      r = glm_solve_one<MCPPenalty>(Amat, y, weights, offset, code,
        params, lambda(j), x, a0c, sigma, solver_code, tol, max_irls, max_outer,
        max_inner, sigma_scale, sigma_max, glm_method, pen);
    // Non-convex warm-start safeguard. Warm-starting from the previous lambda
    // can drop the prox-Newton loop into a slow basin where the deviance line
    // search stalls at a non-stationary point (converged == false, KKT >> tol)
    // even though the SAME lambda solved cold (x = 0, null intercept) is clean
    // -- different MCP basins. When that happens, re-solve this lambda from cold
    // and keep whichever certificate is better (lower GLM-KKT). This is honest
    // (the kept point is the more-stationary one), not a tolerance relaxation,
    // and binds only on the few path transitions where the active set grows.
    if (!r.converged && r.kkt > tol) {
      diag_work(Work::cold_restart_attempted);
      GlmSolveResult rc = glm_solve_one<MCPPenalty>(Amat, y, weights, offset,
          code, params, lambda(j), x_cold, a0_init, sigma_init,
          solver_code, tol, max_irls, max_outer, max_inner, sigma_scale,
          sigma_max, glm_method, pen);
      if (rc.kkt < r.kkt) { diag_work(Work::cold_restart_accepted); r = rc; }
    }
    if (!newton_solved) newton.restart(r.beta, r.a0);
    beta.col(j) = r.beta; a0(j) = r.a0; dev(j) = r.dev; iter(j) = r.irls_iter;
    kkt(j) = r.kkt;
    x = r.beta; a0c = r.a0;
    // Keep sigma within the non-convex cap when warm-starting the next lambda.
    sigma = std::min(std::max(r.sigma, 1.0), sigma_max);
  }
  if (prof) {
    glm_prof().t_total = glm_prof_now() - _tp;
    glm_prof_report("mcp", (int)Amat.rows(), (int)Amat.cols(), nl);
  }
  return Rcpp::List::create(Rcpp::Named("diagnostics") = diagnostics.to_R(nl),
      Rcpp::Named("beta") = beta, Rcpp::Named("a0") = a0,
      Rcpp::Named("dev") = dev, Rcpp::Named("npasses") = iter,
      Rcpp::Named("metric_contract") = "glm-deviance",
      Rcpp::Named("metric_family_code") = code,
      Rcpp::Named("kkt") = kkt);
}

inline bool ssl_glm_sigma_ramp() {
  const char* e = std::getenv("SSNAL_SSL_GLM_SIGMA_RAMP");
  return !(e && std::atoi(e) == 0);
}
template <typename Design>
inline Rcpp::List glm_ssl_path_impl(const Design& A,
                            Eigen::VectorXd y,
                            Eigen::VectorXd weights,
                            Eigen::VectorXd offset,
                            int code, double theta, double var_power,
                            Eigen::VectorXd lambda0, double lambda1,
                            double theta_init, double theta_fixed,
                            double pen_scale,
                            double sigma_init, int solver_code, double tol,
                            int max_irls, int max_outer, int max_inner,
                            double sigma_scale, double sigma_max,
                            int glm_method, double a0_init = 0.0,
                            int max_theta_iter = 50, double jac_floor = 1e-3,
                            Rcpp::Nullable<Rcpp::NumericVector> x_warm = R_NilValue,
                            const VectorXd& pf = VectorXd()) {
  sparsenal::DiagnosticSession diagnostics(lambda0.size());
  fglm::FamilyParams params; params.theta = theta; params.var_power = var_power;
  const int p = A.cols(), nl = lambda0.size();
  check_penalty_factor(pf, p);
  const VectorXd* pfp = pf.size() ? &pf : nullptr;
  const Design& Amat = A;
  const bool fixed_theta = (theta_fixed > 0.0);

  // Weighted-design scaling. Every weighted inner solve enforces the
  // proximal-curvature limit sigma*pen_scale*(l0-l1)^2/4 <= 1/2
  // (proximal_sigma_limit in glm_solve_one and ssnal_solve_one); a PD
  // surrogate does not remove that requirement, and it is the only cap the
  // well-posedness of the prox needs. A further fixed cap of 1 on the inner
  // sigma held the ALM at a linear rate on the rungs where the limit exceeds
  // 1 (lambda0 near lambda1, including lambda0 == lambda1, where the rung is
  // the convex lasso): about 5000 outer steps per IRLS step on a 180 x 5000
  // binomial design. As on the Gaussian SSL path, the ramp now runs to the
  // curvature limit. SSNAL_SSL_GLM_SIGMA_RAMP=0 restores the cap of 1 (A/B).
  sigma_scale = std::max(sigma_scale, 3.0);
  if (jac_floor > 0.0 && !ssl_glm_sigma_ramp()) sigma_max = std::min(sigma_max, 1.0);
  sigma_init = std::min(std::max(sigma_init, 1e-12), sigma_max);
  max_outer = std::max(max_outer, 5000);

  Eigen::MatrixXd beta(p, nl);
  Eigen::VectorXd a0(nl), dev(nl), kkt(nl), thetas(nl);
  Rcpp::IntegerVector iter(nl);

  // Warm-started primal/intercept carried down the lambda0 ladder. The first
  // rung may be seeded with a warm standardized primal x_warm (and the warm
  // intercept a0_init): for the strong-signal large-mu GLM regimes (e.g. an
  // extreme large-mu Poisson) the SSL ladder's first/weakest rung is a near-
  // unpenalized solve whose IRLS line search stalls from a cold x = 0; seeding
  // it from a GLM-lasso fit (which reaches the same basin via lambda_max
  // continuation) gives the inner solve a feasible starting point. NULL keeps
  // the cold x = 0 start (the convex / well-conditioned families converge from
  // cold anyway). The cold-restart safeguard below still uses x = 0.
  Eigen::VectorXd x = Eigen::VectorXd::Zero(p);
  if (x_warm.isNotNull()) {
    Eigen::Map<Eigen::VectorXd> xw(Rcpp::as<Eigen::Map<Eigen::VectorXd>>(x_warm.get()));
    if (xw.size() == p) x = xw;
  }
  double a0c = a0_init;
  double thc = fixed_theta ? theta_fixed : theta_init;

  for (int j = 0; j < nl; ++j) {

    sparsenal::DiagnosticPoint diagnostic_point(j);
    const double l0 = lambda0(j);
    int rung_iter = 0;
    // Give the result a fully defined state before the theta loop. The public
    // path uses max_theta_iter = 50, but this native entry point is callable
    // directly and previously allowed max_theta_iter <= 0 to skip the loop,
    // after which r.converged/r.kkt were read uninitialized.
    GlmSolveResult r{x, a0c, std::numeric_limits<double>::infinity(), 0,
                     sigma_init, std::numeric_limits<double>::infinity(), false};
    // Alternate a GLM beta-solve with conditional Beta(2,2) theta maximization
    // (or a single coefficient solve when theta is fixed).
    const int n_theta = fixed_theta ? 1 : std::max(max_theta_iter, 1);
    for (int ti = 0; ti < n_theta; ++ti) {
      SSLPenalty pen{l0, lambda1, thc, pen_scale, jac_floor}; pen.pf = pf;
      r = glm_solve_one<SSLPenalty>(Amat, y, weights, offset, code, params,
          /*lambda (ignored by SSL)*/ 0.0, x, a0c, sigma_init, solver_code, tol,
          max_irls, max_outer, max_inner, sigma_scale, sigma_max, glm_method,
          pen);
      x = r.beta; a0c = r.a0; rung_iter += r.irls_iter;
      // Retry coefficients BEFORE conditional theta optimization. A cold
      // replacement after theta was solved would invalidate theta's state.
      if (!r.converged && r.kkt>tol) {
        diag_work(Work::cold_restart_attempted);
        GlmSolveResult rc=glm_solve_one<SSLPenalty>(Amat,y,weights,offset,
            code,params,0.0,Eigen::VectorXd::Zero(p),a0_init,sigma_init,
            solver_code,tol,max_irls,max_outer,max_inner,sigma_scale,
            sigma_max,glm_method,pen);
        rung_iter+=rc.irls_iter;
        if (rc.kkt<r.kkt) {
          diag_work(Work::cold_restart_accepted);
          r=rc; x=rc.beta; a0c=rc.a0;
        }
      }
      if (fixed_theta) break;
      diag_work(Work::theta_updates);
      thc=ssl_conditional_theta(x,l0,lambda1,thc,pfp);
      SSLPenalty updated_pen{l0,lambda1,thc,pen_scale,jac_floor}; updated_pen.pf = pf;
      const double joint_kkt=glm_original_kkt(Amat,y,weights,offset,code,
          params,0.0,x,a0c,updated_pen);
      if (std::isfinite(joint_kkt) && joint_kkt<=tol) break;
    }
    // Theta may have changed after the final coefficient solve, especially
    // when its budget is exhausted. Certify the parameter actually returned.
    SSLPenalty final_pen{l0,lambda1,thc,pen_scale,jac_floor}; final_pen.pf = pf;
    r.kkt = glm_original_kkt(Amat,y,weights,offset,code,params,0.0,x,a0c,final_pen);
    r.converged = std::isfinite(r.kkt) && r.kkt<=tol;
    beta.col(j) = x; a0(j) = a0c; dev(j) = r.dev; iter(j) = rung_iter;
    kkt(j) = r.kkt; thetas(j) = thc;
  }
  return Rcpp::List::create(Rcpp::Named("diagnostics") = diagnostics.to_R(nl),
      Rcpp::Named("beta") = beta, Rcpp::Named("a0") = a0,
      Rcpp::Named("dev") = dev, Rcpp::Named("npasses") = iter,
      Rcpp::Named("kkt") = kkt, Rcpp::Named("theta") = thetas);
}

template <typename Design>
inline Rcpp::List glm_twin_path_impl(const Design& A,
                             Eigen::VectorXd y,
                             Eigen::VectorXd weights,
                             Eigen::VectorXd offset,
                             int code, double theta, double var_power,
                             Eigen::VectorXd lambda, int variant, double tau,
                             double jac_floor,
                             double sigma_init, int solver_code, double tol,
                             int max_irls, int max_outer, int max_inner,
                             double sigma_scale, double sigma_max,
                             int glm_method, double a0_init = 0.0,
                             const VectorXd& pf = VectorXd(),
                             const VectorXd& x_init = VectorXd(),
                             bool stop_away = false) {
  sparsenal::DiagnosticSession diagnostics(lambda.size());
  fglm::FamilyParams params; params.theta = theta; params.var_power = var_power;
  const int n = A.rows(), p = A.cols(), nl = lambda.size();
  const Design& Amat = A;

  // Non-convex TWIN sigma discipline (mirrors ssnal_twin_path_cpp).
  sigma_scale = 1.5;
  sigma_max = std::min(sigma_max, 1.0);
  sigma_init = std::min(std::max(sigma_init, 1e-12), sigma_max);
  max_outer = std::max(max_outer, 200);   // inner-ALM budget for glm_solve_one
  TwinPenalty pen{variant, tau, jac_floor};
  check_penalty_factor(pf, (int)A.cols());
  pen.pf = pf;   // penalty.factor (empty: 1 everywhere)
  // Env-gated per-rung profiler (SSNAL_TWIN_PROF): inert unless set, in which
  // case one "TWINPROF ..." line is printed per lambda via Rcpp::Rcout. The
  // timers below are cheap (std::chrono calls) and always run; only the print
  // itself is gated, so behavior with the env var unset is unchanged.
  const bool tprof = (std::getenv("SSNAL_TWIN_PROF") != nullptr);

  // ---- GLM smooth-loss helpers for the FISTA polish ----
  const bool canon = glm_link_is_canonical(code);
  const Eigen::VectorXd ones = Eigen::VectorXd::Ones(n);
  const double inf = std::numeric_limits<double>::infinity();
  // Evaluate at (x, a0): deviance dev_out, weighted residual wr = pw.*(mu-y).*me/var
  // (the smooth-loss gradient direction), and validity ok.
  auto eval_pt = [&](const VectorXd& xx, double a0x, double& dev_out,
                     VectorXd& wr_out, bool& ok) {
    VectorXd e = a0x * ones + Amat * xx + offset;
    Eigen::ArrayXd ea = e.array();
    if (!fglm::valideta(code, params, ea)) { ok = false; return; }
    Eigen::ArrayXd mua(n); fglm::linkinv(code, params, ea, mua);
    if (!fglm::validmu(code, params, mua)) { ok = false; return; }
    Eigen::ArrayXd ya = y.array(), pwa = weights.array();
    dev_out = fglm::dev_sum(code, params, ya, mua, ea, pwa);
    if (canon) {
      wr_out = (pwa * (mua - ya)).matrix();
    } else {
      Eigen::ArrayXd mek(n), vak(n);
      fglm::mu_eta(code, params, ea, mek);
      fglm::variance(code, params, mua, vak);
      wr_out = (pwa * (mua - ya) * mek / vak).matrix();
    }
    ok = true;
  };
  // Smooth part f = (1/2n) deviance; +inf if the point is invalid.
  auto fval = [&](const VectorXd& xx, double a0x) -> double {
    double dv; VectorXd wr; bool ok; eval_pt(xx, a0x, dv, wr, ok);
    return ok ? dv / (2.0 * n) : inf;
  };
  // Saturation guard. With separable binomial data (any p > n design) the
  // twin.a and twin.exp penalties vanish as |b| -> inf, so scaling a separating
  // direction drives loss and penalty toward 0 together: the objective has no
  // minimizer and every better optimizer diverges. A point whose deviance ratio
  // exceeds 0.999 (glmnet's devmax) is treated as saturated, a point at
  // infinity rather than a minimizer. The non-local moves (jump repair, true-loss
  // polish, the CD-versus-waterfall choice, the backward pass) never replace an
  // unsaturated point with a saturated one; ordinary forward warm-started solves
  // are unrestricted, and the R-level devmax rule ends a default path there.
  const double kSatRatio = 0.999;
  double null_dev = inf;
  {
    double at = a0_init;
    for (int it = 0; it < 30; ++it) {
      Eigen::ArrayXd et = (offset.array() + at), mt(n), met(n), vt(n);
      if (!fglm::valideta(code, params, et)) break;
      fglm::linkinv(code, params, et, mt); fglm::mu_eta(code, params, et, met);
      fglm::variance(code, params, mt, vt);
      const double s1 = (weights.array() * (mt - y.array()) * met / vt).sum();
      const double s2 = (weights.array() * met.square() / vt).sum();
      if (!(s2 > 0.0)) break;
      const double da = -s1 / s2; at += da;
      if (std::abs(da) <= 1e-12 * (1.0 + std::abs(at))) break;
    }
    double dv; VectorXd wr; bool ok; eval_pt(VectorXd::Zero(p), at, dv, wr, ok);
    if (ok && dv > 0.0) null_dev = dv;
  }
  auto saturated = [&](const VectorXd& xx, double a0x) -> bool {
    if (!std::isfinite(null_dev)) return false;
    double dv; VectorXd wr; bool ok; eval_pt(xx, a0x, dv, wr, ok);
    return ok && dv < (1.0 - kSatRatio) * null_dev;
  };
  // GLM-KKT residual at (x, a0) for a given lambda -- IDENTICAL definition to the
  // one glm_solve_one certifies (standardized space, unit step).
  auto glm_kkt = [&](const VectorXd& xx, double a0x, double lam) -> double {
    double dv; VectorXd wr; bool ok; eval_pt(xx, a0x, dv, wr, ok);
    if (!ok) return inf;
    VectorXd g = (Amat.transpose() * wr) / (double)n;
    // Curvature-consistent certificate, identical to glm_solve_one's for TWIN.
    VectorXd e = a0x * ones + Amat * xx + offset;
    Eigen::ArrayXd ea = e.array(), mua(n), mek(n), vak(n);
    fglm::linkinv(code, params, ea, mua); fglm::mu_eta(code, params, ea, mek);
    fglm::variance(code, params, mua, vak);
    const VectorXd wk = (weights.array() * mek.square() / vak).matrix();
    VectorXd kmap = pen.stationarity_map_curvature(xx, g, lam, glm_weighted_curvature(Amat, wk));
    return std::max(kmap.norm(),std::abs(wr.mean())) /
             (1.0 + xx.norm() + g.norm());
  };
  // One backtracking prox-gradient (MM) step on F at (xp, a0p): the intercept is
  // unpenalized (plain gradient move), the coefficients take the twin prox. Step
  // halved until the GLM-loss majorization holds. Returns the new (xn, a0n).
  auto pg_step = [&](const VectorXd& xp, double a0p, double lam, double& step,
                     VectorXd& xn, double& a0n) {
    double dv; VectorXd wr; bool ok; eval_pt(xp, a0p, dv, wr, ok);
    double fxp = ok ? dv / (2.0 * n) : inf;
    VectorXd g = (Amat.transpose() * wr) / (double)n;
    double g0 = wr.sum() / (double)n;
    double sstep = std::min(step * 2.0, 1.0);
    for (int bt = 0; bt < 60; ++bt) {
      xn = pen.prox(xp - sstep * g, sstep * lam, 1.0);
      a0n = a0p - sstep * g0;
      double fn = fval(xn, a0n);
      VectorXd diff = xn - xp; double d0 = a0n - a0p;
      double major = fxp + g.dot(diff) + g0 * d0
                     + (0.5 / sstep) * (diff.squaredNorm() + d0 * d0) + 1e-12;
      if (fn <= major) break;
      sstep *= 0.5;
    }
    step = sstep;
  };
  // Monotone FISTA with adaptive restart on the non-convex GLM F(x, a0). Nesterov
  // extrapolation on the joint (x, a0); the monotone safeguard restarts from the
  // last accepted iterate (resetting momentum) whenever the extrapolated step
  // fails to decrease F, keeping it a descent method. Returns the BEST-KKT iterate
  // seen (a0 via a0_out), not the last: on the ill-conditioned exp-link rungs
  // (Gamma/poisson log with a near-zero fitted mu spiking the smooth-loss
  // gradient) the majorization step size collapses and momentum makes the iterate
  // oscillate without settling, so returning the running best -- with a stagnation
  // early-exit (no best-KKT improvement within a window) -- both bounds the wasted
  // work and guarantees the polish never degrades the incoming point.
  auto fista_polish = [&](VectorXd x0, double a00, double lam, double& step,
                          double& a0_out, int& iters_out) -> VectorXd {
    VectorXd x = x0, vx = x0; double a0 = a00, va0 = a00;
    double tmom = 1.0, Fx = fval(x, a0) + pen.value(x, lam);
    VectorXd x_best = x0; double a0_best = a00, k_best = glm_kkt(x0, a00, lam);
    int since_improve = 0;
    const int MAX_IT = 3000, STALL = 300;
    int it = 0;
    for (; it < MAX_IT; ++it) {
      diag_work(Work::fista_iterations); diag_algorithm(Algorithm::fista);
      VectorXd xn; double a0n;
      pg_step(vx, va0, lam, step, xn, a0n);
      double Fxn = fval(xn, a0n) + pen.value(xn, lam);
      if (Fxn > Fx) {                          // non-monotone: restart from x
        pg_step(x, a0, lam, step, xn, a0n);
        Fxn = fval(xn, a0n) + pen.value(xn, lam);
        tmom = 1.0;
      }
      double tnew = 0.5 * (1.0 + std::sqrt(1.0 + 4.0 * tmom * tmom));
      double mom = (tmom - 1.0) / tnew;
      vx = xn + mom * (xn - x);
      va0 = a0n + mom * (a0n - a0);
      double dn = (xn - x).norm() + std::abs(a0n - a0);
      x = xn; a0 = a0n; tmom = tnew; Fx = Fxn;
      if ((it % 5) == 0) {
        double kc = glm_kkt(x, a0, lam);
        if (kc < k_best) { k_best = kc; x_best = x; a0_best = a0; since_improve = 0; }
        else since_improve += 5;
        if (k_best < tol) break;               // stationary: done
        if (since_improve >= STALL) break;      // stagnated: keep the best so far
      }
      if (dn <= 1e-13 * (1.0 + x.norm())) {     // no further movement
        double kc = glm_kkt(x, a0, lam);
        if (kc < k_best) { k_best = kc; x_best = x; a0_best = a0; }
        break;
      }
    }
    iters_out = it;  // loop counter at exit (early break or MAX_IT if none fired)
    a0_out = a0_best; return x_best;
  };

  Eigen::MatrixXd beta(p, nl);
  Eigen::VectorXd a0(nl), dev(nl), kkt(nl);
  Rcpp::IntegerVector iter(nl), runaway(nl);   // runaway: the objective decreased towards infinity

  // x_init: the head solution when some coordinates are unpenalized (their
  // GLM fit, penalized coordinates at zero); zero otherwise. Cold restarts
  // start there too.
  const Eigen::VectorXd x_cold = x_init.size() == p ? x_init : Eigen::VectorXd(Eigen::VectorXd::Zero(p));
  Eigen::VectorXd x = x_cold;
  double a0c = a0_init, sigma = sigma_init;
  double fista_step = 1.0;
  // Exact coordinate descent on the TRUE GLM objective (used only when a CD
  // point stays uncertified after jump repair). For coordinate k with the rest
  // fixed it minimizes phi(b) = (1/2n) dev(eta + A_k (b - x_k)) + lam rho(|b|)
  // over three candidates evaluated exactly: b = 0, a safeguarded Newton local
  // minimum from the current value (within its sign region), and the
  // curvature model's jump target refined by the same Newton step. The
  // intercept takes Newton steps after every move. Each accepted move lowers
  // the true objective (descent method).
  auto loss_eta = [&](const VectorXd& e, double& lv, VectorXd& wr, VectorXd& w) -> bool {
    KernelFrame profile(Kernel::likelihood);
    Eigen::ArrayXd ea = (e + offset).array();
    if (!fglm::valideta(code, params, ea)) return false;
    Eigen::ArrayXd mua(n), mek(n), vak(n);
    fglm::linkinv(code, params, ea, mua);
    if (!fglm::validmu(code, params, mua)) return false;
    fglm::mu_eta(code, params, ea, mek); fglm::variance(code, params, mua, vak);
    Eigen::ArrayXd ya = y.array(), pwa = weights.array();
    lv = fglm::dev_sum(code, params, ya, mua, ea, pwa) / (2.0 * n);
    wr = (pwa * (mua - ya) * mek / vak).matrix();
    w = (pwa * mek.square() / vak).matrix();
    return std::isfinite(lv);
  };
  auto true_cd_polish = [&](VectorXd xx, double a0x, double lam, int max_sweeps,
                            double& a0_out) -> VectorXd {
    VectorXd eta = a0x * ones + Amat * xx;           // offset added inside loss_eta
    double lv; VectorXd wr, w;
    if (!loss_eta(eta, lv, wr, w)) { a0_out = a0x; return xx; }
    // lv, wr and w belong to eta. A rejected trial must leave all three
    // unchanged. Only a coefficient or intercept move invalidates them.
    bool current = true;
    double cw = w.sum();
    auto refresh = [&]() {
      if (!current) {
        current = loss_eta(eta, lv, wr, w);
        if (current) cw = w.sum();
      }
      return current;
    };
    double lk = lam;
    VectorXd trial_wr, trial_w;
    auto phi_at = [&](const VectorXd& col, double bk, double b, bool& ok) -> double {
      double l;
      if (b == bk) { ok = refresh(); l = lv; }
      else ok = loss_eta(eta + col * (b - bk), l, trial_wr, trial_w);
      return ok ? l + lk * pen.rho(std::abs(b)) : std::numeric_limits<double>::infinity();
    };
    // safeguarded Newton on phi within the sign region of b0 (b0 != 0)
    auto local_min = [&](const VectorXd& col, double bk, double b0, double& fb) -> double {
      double b = b0; bool ok;
      for (int it = 0; it < 30; ++it) {
        // phi_at has already evaluated the initial point or the last
        // accepted trial. Read its derivatives before trying another point.
        const VectorXd& r1 = b == bk ? wr : trial_wr;
        const VectorXd& w1 = b == bk ? w : trial_w;
        const double sg = b > 0 ? 1.0 : -1.0, ab = std::abs(b);
        const double g1 = col.dot(r1) / n + lk * pen.rho_prime(ab) * sg;
        const double hs = col.cwiseProduct(col).dot(w1) / n;
        double h = hs + lk * pen.rho_second(ab);
        if (!(h > 0.1 * hs)) h = hs;
        if (!(h > 0.0)) break;
        double step = -g1 / h, t = 1.0, bn = b, fn = fb; bool moved = false;
        for (int bt = 0; bt < 40; ++bt) {
          bn = b + t * step;
          // Once the step rounds back to b, further halvings cannot
          // satisfy strict descent in the same arithmetic.
          if (bn == b) break;
          if (bn * b <= 0.0) { t *= 0.5; continue; }   // stay in the sign region
          fn = phi_at(col, bk, bn, ok);
          if (ok && fn < fb) { moved = true; break; }
          t *= 0.5;
        }
        if (!moved) break;
        const double db = std::abs(bn - b); b = bn; fb = fn;
        if (db <= 1e-13 * (1.0 + std::abs(b))) break;
      }
      return b;
    };
    auto intercept_newton = [&]() {
      for (int it = 0; it < 8; ++it) {
        if (!refresh()) break;
        const double s1 = wr.sum(), s2 = cw;
        if (!(s2 > 0.0)) break;
        const double da = -s1 / s2;
        eta.array() += da; a0x += da;
        current = false;
        if (std::abs(da) <= 1e-14 * (1.0 + std::abs(a0x))) break;
      }
    };
    for (int sw = 0; sw < max_sweeps; ++sw) {
      if (sw % 25 == 0) check_interrupt();
      double maxmove = 0.0;
      for (int k = 0; k < p; ++k) {
        lk = lam * pen.fac(k);
        VectorXd ek = VectorXd::Zero(p); ek(k) = 1.0;
        const VectorXd col = design_support_product(Amat, ek);
        const double bk = xx(k); bool ok;
        const double fcur = phi_at(col, bk, bk, ok); if (!ok) continue;
        double best_b = bk, best_f = fcur;
        auto consider = [&](double b, double fv) {
          if (fv < best_f - 1e-15 * (1.0 + std::abs(best_f))) { best_f = fv; best_b = b; }
        };
        auto refine = [&](double b, double fv) {
          const double bn = local_min(col, bk, b, fv);
          consider(bn, fv);
        };
        if (bk != 0.0) {
          const double fzero = phi_at(col, bk, 0.0, ok);
          if (ok) consider(0.0, fzero);
          refine(bk, fcur);
        }
        { // curvature-model jump target, refined
          const double g1 = col.dot(wr) / n;
          const double m1 = col.dot(w);
          double dk = (col.cwiseProduct(col).dot(w) - m1 * m1 / cw) / n;
          if (!(dk > 0.0)) dk = col.cwiseProduct(col).dot(w) / n;
          if (dk > 0.0) {
            const double jt = pen.prox_scalar(bk - g1 / dk, lk / dk);
            if (jt != 0.0 && jt != bk) {
              const double fj = phi_at(col, bk, jt, ok);
              if (ok) { consider(jt, fj); refine(jt, fj); }
            }
          }
        }
        if (best_b != bk) {
          eta += col * (best_b - bk); xx(k) = best_b;
          current = false;
          maxmove = std::max(maxmove, std::abs(best_b - bk));
          intercept_newton();
        }
      }
      intercept_newton();
      if (maxmove <= 1e-11 * (1.0 + xx.cwiseAbs().maxCoeff())) break;
    }
    a0_out = a0x; return xx;
  };

  // TWIN GLM certificate. The curvature-consistent model check (glm_kkt)
  // certifies when it passes. When it fails, the point still certifies if it
  // is first-order stationary at tol AND no coordinate the model flags has a
  // move that lowers the TRUE objective (intercept re-optimized), searched on
  // a dense grid over [-B, B] plus 0, the current value and the model's jump
  // target. The quadratic model can predict a profitable jump that the true
  // loss (e.g. Poisson, far from quadratic over the jump) does not deliver;
  // then the first-order residual is reported.
  auto first_order_resid = [&](const VectorXd& xx, double a0x, double lam) -> double {
    VectorXd e = a0x * ones + Amat * xx; double lv; VectorXd wr, w;
    if (!loss_eta(e, lv, wr, w)) return inf;
    const VectorXd g = (Amat.transpose() * wr) / (double)n;
    VectorXd r(p);
    for (int k = 0; k < p; ++k) {
      const double lk = lam * pen.fac(k);
      if (xx(k) != 0.0) r(k) = g(k) + lk * pen.rho_prime(std::abs(xx(k))) * (xx(k) > 0 ? 1.0 : -1.0);
      else r(k) = std::max(std::abs(g(k)) - lk * pen.rho_prime(0.0), 0.0);
    }
    return std::max(r.norm(), std::abs(wr.mean())) / (1.0 + xx.norm() + g.norm());
  };
  // On a failed coordinate check the trial itself supplies a descent
  // direction, even when the current coefficient is nonzero: the first
  // coordinate with one, or with `all` the best over all coordinates.
  struct TwinMove { int j = -1; double b = 0.0, shift = 0.0; };
  // With `from`, the coordinates that can violate a condition, their scores and
  // curvatures come from the active-set solver, whose residual at the point is
  // `km0`.
  using Examined = typename GlmActiveNewton<Design>::Examined;
  auto twin_certificate = [&](const VectorXd& xx, double a0x, double lam,
                              TwinMove* move = nullptr, bool all = false,
                              const Examined* from = nullptr, double km0 = 0.0) -> double {
    if (move) move->j = -1;
    const double km = from ? km0 : glm_kkt(xx, a0x, lam);
    if (km <= tol) return km;
    const VectorXd eta = from ? VectorXd(a0x * ones + support_times(Amat, xx)) : VectorXd(a0x * ones + Amat * xx);
    double lv; VectorXd wr, w;
    if (!loss_eta(eta, lv, wr, w)) return km;
    double fo;
    if (from) {
      double s = 0.0;
      for (size_t i = 0; i < from->col.size(); ++i) {
        const double b = from->b(i), l = lam * pen.fac(from->col[i]);
        const double v = b != 0.0 ? from->g(i) + l * pen.rho_prime(std::abs(b)) * (b > 0 ? 1.0 : -1.0)
                                  : std::max(std::abs(from->g(i)) - l * pen.rho_prime(0.0), 0.0);
        s += v * v;
      }
      fo = std::max(std::sqrt(s), std::abs(wr.mean())) / (1.0 + xx.norm() + from->gnorm);
    } else fo = first_order_resid(xx, a0x, lam);
    if (!(fo <= tol)) return km;
    const VectorXd g = from ? from->g : VectorXd((Amat.transpose() * wr) / (double)n);
    const VectorXd dcur = from ? from->d : glm_weighted_curvature(Amat, w);
    // loss after moving coordinate k by delta, intercept re-optimized
    double shift = 0.0;
    double slope = 0.0;   // derivative of that loss in delta
    auto loss_move = [&](const VectorXd& col, double delta) -> double {
      shift = 0.0; slope = 0.0;
      VectorXd e = eta + col * delta; double l = inf; VectorXd r1, w1;
      for (int it = 0; it < 6; ++it) {
        if (!loss_eta(e, l, r1, w1)) return inf;
        const double s2 = w1.sum(); if (!(s2 > 0.0)) break;
        const double da = -r1.sum() / s2; e.array() += da; shift += da;
        if (std::abs(da) <= 1e-14) break;
      }
      if (!loss_eta(e, l, r1, w1)) return inf;
      slope = col.dot(r1) / (double)n;
      return l;
    };
    const double pen0 = pen.value(xx, lam);
    const VectorXd zero_col = VectorXd::Zero(n);
    const double F0 = loss_move(zero_col, 0.0) + pen0;
    if (!std::isfinite(F0)) return km;
    std::vector<int> order(from ? from->col.size() : p);
    std::iota(order.begin(), order.end(), 0);
    if (from) std::sort(order.begin(), order.end(), [&](int u, int v) { return from->col[u] < from->col[v]; });
    for (int i0 : order) {
      const int k = from ? from->col[i0] : i0;
      const double dk = dcur(i0) > 0.0 ? dcur(i0) : 1.0;
      const double jt = pen.prox_scalar(xx(k) - g(i0) / dk, lam * pen.fac(k) / dk);
      if (std::abs(jt - xx(k)) <= 1e-12 * (1.0 + std::abs(xx(k)))) continue;   // not flagged
      VectorXd ek = VectorXd::Zero(p); ek(k) = 1.0;
      const VectorXd col = design_support_product(Amat, ek);
      const double B = std::max({3.0 * std::abs(xx(k)), 6.0 * pen.tau, 2.0 * std::abs(jt), 1.0});
      double best = F0 - 1e-12 * (1.0 + std::abs(F0));
      // The loss with the intercept re-optimized is convex in the coefficient,
      // so its tangents at the values tried bound it from below. Values whose
      // bound is not below the best one are not evaluated.
      std::array<double, 201> value, under;
      for (int i = 0; i <= 200; ++i) { value[i] = -B + 2.0 * B * i / 200.0; under[i] = -inf; }
      const auto pen_at = [&](double b) { return pen0 + lam * pen.fac(k) * (pen.rho(std::abs(b)) - pen.rho(std::abs(xx(k)))); };
      auto improves = [&](double b) {
        const double lb = loss_move(col, b - xx(k)), Fb = lb + pen_at(b);
        if (glm_link_is_canonical(code) && std::isfinite(lb))
          for (int i = 0; i <= 200; ++i) under[i] = std::max(under[i], lb + slope * (value[i] - b));
        if (!(Fb < best)) return false;
        if (!move) return true;
        best = Fb;
        *move = {k, b, shift};
        return false;  // finish this coordinate's grid before proposing a move
      };
      if (improves(0.0) || improves(jt)) return km;
      for (std::array<bool, 201> tried{};;) {
        int at = -1; double least = best + 1e-9 * (1.0 + std::abs(F0));
        for (int i = 0; i <= 200; ++i) if (!tried[i]) {
          const double v = under[i] + pen_at(value[i]);
          if (v < least) { least = v; at = i; }
        }
        if (at < 0) break;
        tried[at] = true;
        if (improves(value[at])) return km;
      }
      if (move && move->j >= 0 && !all) return km;
    }
    return move && move->j >= 0 ? km : fo;
  };
  // Certificate-driven activation move. The best move of a single ZERO
  // coordinate that lowers the TRUE objective (intercept re-optimized),
  // searched over the candidates twin_certificate examines (coordinates the
  // curvature model flags; the model's jump target and a 201-point grid on
  // [-B, B]). Zero is a strict local minimum of each coordinate (the slope of
  // lambda rho at 0 is 2 lambda / tau), so a coordinate whose activation
  // lowers the true objective, but whose model jump target does not, is never
  // reached by the local solvers or the model-proposed jumps; the certificate
  // then rejects the point with no solver able to leave it. Returns false
  // when no flagged zero coordinate has an improving move. The saturation
  // guard applies: an unsaturated point is never replaced by a saturated one.
  auto best_flagged_move = [&](const VectorXd& xx, double a0x, double lam,
                               VectorXd& x_out, double& a0_out, double& F_out) -> bool {
    const VectorXd eta = a0x * ones + Amat * xx; double lv; VectorXd wr, w;
    if (!loss_eta(eta, lv, wr, w)) return false;
    const VectorXd g = (Amat.transpose() * wr) / (double)n;
    const VectorXd dcur = glm_weighted_curvature(Amat, w);
    auto loss_move = [&](const VectorXd& col, double delta, double& shift) -> double {
      VectorXd e = eta + col * delta; double l = inf; VectorXd r1, w1; shift = 0.0;
      for (int it = 0; it < 6; ++it) {
        if (!loss_eta(e, l, r1, w1)) return inf;
        const double s2 = w1.sum(); if (!(s2 > 0.0)) break;
        const double da = -r1.sum() / s2; e.array() += da; shift += da;
        if (std::abs(da) <= 1e-14) break;
      }
      return loss_eta(e, l, r1, w1) ? l : inf;
    };
    const double pen0 = pen.value(xx, lam);
    double sh0; const double F0 = loss_move(VectorXd::Zero(n), 0.0, sh0) + pen0;
    if (!std::isfinite(F0)) return false;
    const bool sat0 = saturated(xx, a0x);
    double best_F = F0 - 1e-12 * (1.0 + std::abs(F0)); int best_k = -1;
    double best_b = 0.0, best_shift = 0.0;
    for (int k = 0; k < p; ++k) {
      if (xx(k) != 0.0) continue;   // activation moves only
      const double dk = dcur(k) > 0.0 ? dcur(k) : 1.0;
      const double jt = pen.prox_scalar(xx(k) - g(k) / dk, lam * pen.fac(k) / dk);
      if (std::abs(jt - xx(k)) <= 1e-12 * (1.0 + std::abs(xx(k)))) continue;   // not flagged
      VectorXd ek = VectorXd::Zero(p); ek(k) = 1.0;
      const VectorXd col = design_support_product(Amat, ek);
      const double B = std::max({3.0 * std::abs(xx(k)), 6.0 * pen.tau, 2.0 * std::abs(jt), 1.0});
      const double rk = pen.rho(std::abs(xx(k)));
      auto consider = [&](double b) {
        if (b == xx(k)) return;
        double shift; const double Fb = loss_move(col, b - xx(k), shift) + pen0 +
            lam * pen.fac(k) * (pen.rho(std::abs(b)) - rk);
        if (Fb < best_F) { best_F = Fb; best_k = k; best_b = b; best_shift = shift; }
      };
      consider(0.0); consider(jt);
      for (int i = 0; i <= 200; ++i) consider(-B + 2.0 * B * i / 200.0);
    }
    if (best_k < 0) return false;
    x_out = xx; x_out(best_k) = best_b; a0_out = a0x + best_shift;
    if (!sat0 && saturated(x_out, a0_out)) return false;
    F_out = fval(x_out, a0_out) + pen.value(x_out, lam);
    return std::isfinite(F_out) && F_out < F0;
  };

  // glm_method == 2: exact coordinate descent inside the IRLS loop (TWIN's
  // coordinate update is its global scalar prox at v = g/d, t = lambda/d). A CD
  // point is kept when it passes the GLM-KKT certificate at tol; otherwise the
  // existing FISTA/SSNAL waterfall (direct method) runs and the CD point remains
  // a candidate. SSNAL_TWIN_CD=0 disables the CD route for diagnosis.
  bool cd_route = (glm_method == 2);
  { const char* e = std::getenv("SSNAL_TWIN_CD"); if (e && std::atoi(e) == 0) cd_route = false; }
  const int waterfall_method = 1;
  // Closed likelihood domain (poisson/identity: eta >= 0, finite deviance at
  // eta = 0 when y = 0; binomial/log: eta <= 0, finite deviance at eta = 0
  // when y = 1). Optima can sit on the boundary, where the interior
  // KKT residual cannot vanish and interior solvers stall (every step that
  // slides along the boundary is cut by the validity line search). These
  // rungs are re-solved by the observation-space domain ADMM and certified by
  // the domain KKT (likelihood dual plus boundary normal), see below.
  bool domain_route = (code == 8 || code == 6);
  { const char* e = std::getenv("SSNAL_TWIN_DOMAIN"); if (e) domain_route = (std::atoi(e) != 0) && glm_has_convex_domain(code); }
  // Active-set Newton path solver (glm_active_newton.h) for the logit link and
  // the log links of Poisson and Gamma models. A point it returns is kept when
  // the certificate below passes; a single move of a coordinate that the
  // certificate finds to lower the objective is taken and the solve repeated.
  // The other points are solved by the routes that follow.
  GlmNewtonRoute<Design> newton(cd_route && tol > 0.0, Amat, y, weights, offset, code, params, pf,
                                std::numeric_limits<double>::infinity(), x, a0c, &pen);
  for (int j = 0; j < nl; ++j) {
    sparsenal::DiagnosticPoint diagnostic_point(j);
    auto t0_rung = std::chrono::steady_clock::now();
    const bool discontinuous = (variant == 0 || variant == 2);
    VectorXd xj; double a0j, kj, devj;
    // Profiler state (inert unless SSNAL_TWIN_PROF set): FISTA-primary certificate
    // and iters, plus whether/how the SSNAL fallback ran.
    double kp = -1.0; int fp_it = 0;
    bool ssnal_ran = false; double k_ssnal = -1.0;
    GlmSolveResult rcd; bool have_cd = false;
    bool newton_solved = false;
    if (newton.solve(lambda(j), j > 0 ? lambda(j - 1) : lambda(0), tol, max_irls, rcd.beta)) {
      int used = newton.steps();
      bool away = newton.ran_away();
      for (int round = 0; round < 20 && !away; ++round) {
        TwinMove move;
        rcd.a0 = newton.a0(); rcd.dev = newton.dev(); rcd.irls_iter = used; rcd.sigma = sigma;
        rcd.kkt = newton.stationarity(lambda(j));
        if (!(rcd.kkt >= 0.0 && rcd.kkt <= tol))
          rcd.kkt = twin_certificate(rcd.beta, rcd.a0, lambda(j), &move, true,
                                     rcd.kkt >= 0.0 ? &newton.examined() : nullptr, rcd.kkt);
        newton_solved = rcd.kkt <= tol;
        if (newton_solved || move.j < 0 || newton.saturated()) break;
        diag_work(Work::twin_jump_attempted);
        VectorXd xm = rcd.beta; xm(move.j) = move.b;
        if (saturated(xm, rcd.a0 + move.shift)) { away = true; break; }
        newton.move(xm, rcd.a0 + move.shift, lambda(j));
        if (!newton.solve(lambda(j), lambda(j), tol, max_irls, rcd.beta)) break;
        away = newton.ran_away();
        diag_work(Work::twin_jump_accepted);
        used += newton.steps();
      }
      // A saturated fit without a certificate is on its way to infinity; the
      // routes below only follow it.
      if (!newton_solved && !away && newton.saturated()) { newton.retreat(rcd.beta); away = true; }
      if (away) {
        rcd.a0 = newton.a0(); rcd.dev = newton.dev(); rcd.irls_iter = used; rcd.sigma = sigma;
        rcd.kkt = glm_kkt(rcd.beta, rcd.a0, lambda(j));
        newton_solved = true; runaway(j) = 1;
        // The caller drops the points from here on.
        if (stop_away && j > 0) {
          beta.rightCols(nl - j).setZero();
          a0.tail(nl - j).setZero(); dev.tail(nl - j).setConstant(null_dev); kkt.tail(nl - j).setConstant(rcd.kkt);
          for (int k = j; k < nl; ++k) runaway(k) = 1;
          break;
        }
      }
      rcd.converged = have_cd = newton_solved;
      if (newton_solved) diag_algorithm(Algorithm::active_newton);
    }
    if (cd_route && !newton_solved) {
      rcd = glm_solve_one<TwinPenalty>(Amat, y, weights, offset, code,
          params, lambda(j), x, a0c, sigma, solver_code, tol, max_irls, max_outer,
          max_inner, sigma_scale, sigma_max, 2, pen);
      have_cd = rcd.beta.allFinite() && std::isfinite(rcd.kkt);
      // Jump repair. An uncertified CD point usually has a coordinate whose
      // local-model global minimizer lies across a penalty mountain; the IRLS
      // line search along the segment rejects that move because intermediate
      // points are worse. Evaluate each model-proposed jump on the TRUE
      // objective (intercept re-optimized by 1-D Newton steps), take the best
      // strict decrease, and re-run CD from there. Every accepted move lowers
      // the true objective, so the repair is a descent method; it stops when
      // the point certifies or no proposed jump improves the objective.
      for (int round = 0; have_cd && rcd.kkt > tol && round < 20; ++round) {
        const VectorXd& xr = rcd.beta; const double a0r = rcd.a0;
        VectorXd e = a0r * ones + Amat * xr + offset;
        Eigen::ArrayXd ea = e.array(), mua(n), mek(n), vak(n);
        fglm::linkinv(code, params, ea, mua); fglm::mu_eta(code, params, ea, mek);
        fglm::variance(code, params, mua, vak);
        const VectorXd wk = (weights.array() * mek.square() / vak).matrix();
        const VectorXd wr = (weights.array() * (mua - y.array()) * mek / vak).matrix();
        const VectorXd g = (Amat.transpose() * wr) / (double)n;
        const VectorXd dcur = glm_weighted_curvature(Amat, wk);
        const double F0 = fval(xr, a0r) + pen.value(xr, lambda(j));
        double best_F = F0; VectorXd best_x; double best_a0 = a0r;
        const bool sat_r = saturated(xr, a0r);
        for (int k = 0; k < p; ++k) {
          const double dk = dcur(k) > 0.0 ? dcur(k) : 1.0;
          const double bk = pen.prox_scalar(xr(k) - g(k) / dk, lambda(j) * pen.fac(k) / dk);
          if (std::abs(bk - xr(k)) <= 1e-12 * (1.0 + std::abs(xr(k)))) continue;
          VectorXd xt = xr; xt(k) = bk;
          VectorXd dv = VectorXd::Zero(p); dv(k) = bk - xr(k);
          const VectorXd eta_k = e + design_support_product(Amat, dv);
          double at = a0r;                       // intercept: Newton on (1/2n) deviance
          for (int it = 0; it < 6; ++it) {
            Eigen::ArrayXd et = (eta_k.array() + (at - a0r)), mt(n), met(n), vt(n);
            if (!fglm::valideta(code, params, et)) break;
            fglm::linkinv(code, params, et, mt); fglm::mu_eta(code, params, et, met);
            fglm::variance(code, params, mt, vt);
            const double s1 = (weights.array() * (mt - y.array()) * met / vt).sum();
            const double s2 = (weights.array() * met.square() / vt).sum();
            if (!(s2 > 0.0)) break;
            at -= s1 / s2;
          }
          const double Ft = fval(xt, at) + pen.value(xt, lambda(j));
          if (Ft < best_F - 1e-12 * (1.0 + std::abs(best_F)) && (sat_r || !saturated(xt, at))) {
            best_F = Ft; best_x = xt; best_a0 = at;
          }
        }
        if (best_F >= F0) break;
        diag_work(Work::twin_jump_attempted);
        GlmSolveResult rr = glm_solve_one<TwinPenalty>(Amat, y, weights, offset, code,
            params, lambda(j), best_x, best_a0, sigma, solver_code, tol, max_irls, max_outer,
            max_inner, sigma_scale, sigma_max, 2, pen);
        if (!(rr.beta.allFinite() && std::isfinite(rr.kkt))) break;
        const double Fr = fval(rr.beta, rr.a0) + pen.value(rr.beta, lambda(j));
        if (Fr > best_F + 1e-12 * (1.0 + std::abs(best_F)) || (!sat_r && saturated(rr.beta, rr.a0))) {
          // CD did not keep the improvement, or it ran off to saturation: take
          // the jumped point itself.
          rr.beta = best_x; rr.a0 = best_a0;
          rr.kkt = glm_kkt(best_x, best_a0, lambda(j));
          double dvj; VectorXd wrj; bool okj; eval_pt(best_x, best_a0, dvj, wrj, okj);
          if (okj) rr.dev = dvj;
        }
        diag_work(Work::twin_jump_accepted);
        rcd = rr;
      }
      if (have_cd && rcd.kkt > tol) {
        diag_work(Work::twin_true_cd_polish);
        double a0q; VectorXd xq = true_cd_polish(rcd.beta, rcd.a0, lambda(j), 200, a0q);
        const double Fq = fval(xq, a0q) + pen.value(xq, lambda(j));
        const double Fc = fval(rcd.beta, rcd.a0) + pen.value(rcd.beta, lambda(j));
        if (xq.allFinite() && Fq <= Fc && (saturated(rcd.beta, rcd.a0) || !saturated(xq, a0q))) {
          rcd.beta = xq; rcd.a0 = a0q; rcd.kkt = glm_kkt(xq, a0q, lambda(j));
          double dvq; VectorXd wrq; bool okq; eval_pt(xq, a0q, dvq, wrq, okq);
          if (okq) rcd.dev = dvq;
        }
      }
      // Use a failed logit certificate only when there are more positive
      // weight observations than columns. Avoid following separated fits
      // towards infinity. A jump and its polish must improve the objective
      // and the result must pass the same full check as any other fit.
      TwinMove move;
      const double lam = lambda(j);
      const bool retry = have_cd && rcd.kkt > tol && code == 3 &&
                         (weights.array() > 0.0).count() > p &&
                         !saturated(rcd.beta, rcd.a0);
      if (have_cd) rcd.kkt = twin_certificate(rcd.beta, rcd.a0, lam, retry ? &move : nullptr);
      for (int round = 0; move.j >= 0 && round < 4; ++round) {
        diag_work(Work::twin_jump_attempted);
        VectorXd xm = rcd.beta; xm(move.j) = move.b;
        const double am = rcd.a0 + move.shift;
        const double fm = fval(xm, am) + pen.value(xm, lam);
        const double f0 = fval(rcd.beta, rcd.a0) + pen.value(rcd.beta, lam);
        if (!(fm < f0) || saturated(xm, am)) break;
        diag_work(Work::twin_true_cd_polish);
        double aq;
        VectorXd xq = true_cd_polish(xm, am, lam, 200, aq);
        double dv; VectorXd wrq; bool ok;
        eval_pt(xq, aq, dv, wrq, ok);
        if (!ok || !(dv / (2.0*n) + pen.value(xq, lam) <= fm) || saturated(xq, aq)) break;
        diag_work(Work::twin_jump_accepted);
        rcd.beta = xq; rcd.a0 = aq; rcd.dev = dv;
        rcd.kkt = twin_certificate(xq, aq, lam, &move);
      }
      // Certificate-driven repair (log links: poisson/log 7, Gamma/log 10):
      // while the certificate rejects the point because activating a zero
      // coordinate lowers the true objective, take the best such activation
      // and re-run exact CD from it. Each accepted step lowers the true
      // objective (descent method). Binomial is excluded: on p > n separable
      // data the uncertified rungs sit on a fit diverging to infinity, and
      // the repair only chased it (a 200 x 800 twin.b path went 12 s -> 40 s
      // with no rung certified that was not before).
      const bool repair_on = (code == 7 || code == 10);
      for (int round = 0; repair_on && have_cd && rcd.kkt > tol && round < 20; ++round) {
        VectorXd xm; double a0m, Fm;
        if (!best_flagged_move(rcd.beta, rcd.a0, lambda(j), xm, a0m, Fm)) break;
        diag_work(Work::twin_jump_attempted);
        GlmSolveResult rr = glm_solve_one<TwinPenalty>(Amat, y, weights, offset, code,
            params, lambda(j), xm, a0m, sigma, solver_code, tol, max_irls, max_outer,
            max_inner, sigma_scale, sigma_max, 2, pen);
        const bool sat_m = saturated(xm, a0m);
        if (!(rr.beta.allFinite() && std::isfinite(rr.kkt)) ||
            fval(rr.beta, rr.a0) + pen.value(rr.beta, lambda(j)) > Fm + 1e-12 * (1.0 + std::abs(Fm)) ||
            (!sat_m && saturated(rr.beta, rr.a0))) {
          rr.beta = xm; rr.a0 = a0m;
        }
        double dvr; VectorXd wrr; bool okr; eval_pt(rr.beta, rr.a0, dvr, wrr, okr);
        if (!okr) break;
        diag_work(Work::twin_jump_accepted);
        rcd = rr; rcd.dev = dvr;
        rcd.kkt = twin_certificate(rcd.beta, rcd.a0, lambda(j));
      }
    }
    // On the closed-domain route an uncertified CD point goes straight to the
    // domain ADMM below: the interior FISTA/SSNAL waterfall stalls on the
    // same boundary.
    if (have_cd && (newton_solved || rcd.kkt <= tol || domain_route)) {
      xj = rcd.beta; a0j = rcd.a0; kj = rcd.kkt; devj = rcd.dev; iter(j) = rcd.irls_iter;
    } else if (discontinuous) {
      // FISTA prox-gradient PRIMARY, warm from the previous rung's kept iterate.
      // The Task-1 profile shows this converges every rung in <=0.13s, versus the
      // 74-101s the SSNAL solve grinds when it stalls on the merit discontinuity.
      double stp = fista_step; double a0p;
      VectorXd xp = fista_polish(x, a0c, lambda(j), stp, a0p, fp_it);
      kp = glm_kkt(xp, a0p, lambda(j));
      xj = xp; a0j = a0p; kj = kp; fista_step = stp;
      { double dvf; VectorXd wrf; bool okf; eval_pt(xj, a0j, dvf, wrf, okf);
        devj = okf ? dvf : inf; }
      iter(j) = fp_it;
      // Fallback trigger: fire the (uncapped, warm then cold) SSNAL solve ONLY when
      // FISTA is GROSSLY non-stationary (kj > accept_tol), not merely above tol.
      // On the discontinuous prox FISTA either reaches near-stationarity cheaply
      // (kj a few x tol, already well under the 1e-6 correctness gate, and the
      // backward refinement pass below tightens it to ~tol from a converged
      // neighbor) OR it fails badly (kj ~ 1e-1 on the ill-conditioned exp-link
      // poisson/Gamma rungs, where the full SSNAL solve is genuinely needed).
      // The old `kj > tol` trigger paid a tens-of-seconds SSNAL solve on the first
      // case purely to shave a hair below tol -- pure waste (this was the entire
      // cost of the hard binomial paths). accept_tol < gate (1e-6) keeps every
      // accepted rung correct even without a backward polish (e.g. the last rung).
      // Skip the expensive SSNAL fallback when FISTA is already acceptably
      // stationary. accept_tol = min(5*tol, kkt_gate): it relaxes toward a few x
      // tol so a rung FISTA stalls just above tol is accepted (the backward pass
      // tightens it), but is capped at the absolute stationarity gate (1e-6) so a
      // LARGE user tol -- notably sparsenal's DEFAULT tol = 1e-6 -- cannot push
      // acceptance past the gate. At the strict tol = 1e-7 in the tests this is
      // 5*tol = 5e-7 (accepted rungs well under the gate); at the default tol = 1e-6
      // it is the gate itself, so FISTA-converged rungs (kj < tol = 1e-6, i.e. the
      // user's own target) are accepted without a needless fallback, while a rung
      // above the gate still triggers the full solve.
      const double kkt_gate = 1e-6;
      const double accept_tol = std::min(5.0 * tol, kkt_gate);
      if (kj > accept_tol) {
        ssnal_ran = true;
        GlmSolveResult r = glm_solve_one<TwinPenalty>(Amat, y, weights, offset, code,
            params, lambda(j), x, a0c, sigma, solver_code, tol, max_irls, max_outer,
            max_inner, sigma_scale, sigma_max, waterfall_method, pen);
        k_ssnal = r.kkt;
        if (r.kkt < kj) { xj = r.beta; a0j = r.a0; kj = r.kkt; devj = r.dev; iter(j) = r.irls_iter; }
        if (kj > accept_tol) {
          diag_work(Work::cold_restart_attempted);
      GlmSolveResult rc = glm_solve_one<TwinPenalty>(Amat, y, weights, offset,
              code, params, lambda(j), x_cold, a0_init, sigma_init,
              solver_code, tol, max_irls, max_outer, max_inner, sigma_scale,
              sigma_max, waterfall_method, pen);
          k_ssnal = std::min(k_ssnal, rc.kkt);
          if (rc.kkt < kj) { diag_work(Work::cold_restart_accepted); xj = rc.beta; a0j = rc.a0; kj = rc.kkt; devj = rc.dev; iter(j) = rc.irls_iter; }
        }
        // Last resort: a FISTA polish from the SSNAL iterate (the original path),
        // in case SSNAL improved the warm start the FISTA-primary could not escape.
        if (kj > tol) {
          double st2 = fista_step; int f2 = 0; double a0z;
          VectorXd xc = fista_polish(xj, a0j, lambda(j), st2, a0z, f2);
          double kc = glm_kkt(xc, a0z, lambda(j));
          if (kc < kj) { xj = xc; a0j = a0z; kj = kc; fista_step = st2;
            double dvf; VectorXd wrf; bool okf; eval_pt(xj, a0j, dvf, wrf, okf);
            if (okf) devj = dvf; }
        }
      }
      // Discontinuous branch has no SSNAL sigma to carry; keep sigma clamped.
      sigma = std::min(std::max(sigma, 1.0), sigma_max);
    } else {
      // twin.b (continuous prox): keep the existing SSNAL-primary waterfall verbatim.
      GlmSolveResult r = glm_solve_one<TwinPenalty>(Amat, y, weights, offset, code,
          params, lambda(j), x, a0c, sigma, solver_code, tol, max_irls, max_outer,
          max_inner, sigma_scale, sigma_max, waterfall_method, pen);
      ssnal_ran = true; k_ssnal = r.kkt;
      if (!r.converged && r.kkt > tol) {
        diag_work(Work::cold_restart_attempted);
      GlmSolveResult rc = glm_solve_one<TwinPenalty>(Amat, y, weights, offset,
            code, params, lambda(j), x_cold, a0_init, sigma_init,
            solver_code, tol, max_irls, max_outer, max_inner, sigma_scale,
            sigma_max, waterfall_method, pen);
        k_ssnal = std::min(k_ssnal, rc.kkt);
        if (rc.kkt < r.kkt) { diag_work(Work::cold_restart_accepted); r = rc; }
      }
      xj = r.beta; a0j = r.a0; kj = r.kkt; devj = r.dev; iter(j) = r.irls_iter;
      if (kj > tol) {
        double st1 = fista_step, a0w; int f1 = 0;
        VectorXd xw = fista_polish(r.beta, r.a0, lambda(j), st1, a0w, f1);
        double kw = glm_kkt(xw, a0w, lambda(j));
        if (kw < kj) { xj = xw; a0j = a0w; kj = kw; fista_step = st1; }
        if (kj > tol) {
          double st2 = 1.0, a0z; int f2 = 0;
          VectorXd xc = fista_polish(x_cold, a0_init, lambda(j), st2, a0z, f2);
          double kc = glm_kkt(xc, a0z, lambda(j));
          if (kc < kj) { xj = xc; a0j = a0z; kj = kc; fista_step = st2; }
        }
      }
      { double dvf; VectorXd wrf; bool okf; eval_pt(xj, a0j, dvf, wrf, okf);
        if (okf) devj = dvf; }
      sigma = std::min(std::max(r.sigma, 1.0), sigma_max);
    }
    if (have_cd && !newton_solved && rcd.kkt > tol) {
      diag_work(Work::cd_path_rejected);
      // Choose between the CD point and the waterfall's: a certified point
      // first; between uncertified points the lower true objective (the CD
      // point has been polished by exact coordinate descent on that objective).
      const double Fcd = fval(rcd.beta, rcd.a0) + pen.value(rcd.beta, lambda(j));
      const double Fw = fval(xj, a0j) + pen.value(xj, lambda(j));
      if (kj > tol && Fcd < Fw && (saturated(xj, a0j) || !saturated(rcd.beta, rcd.a0))) { xj = rcd.beta; a0j = rcd.a0; kj = rcd.kkt; devj = rcd.dev; iter(j) = rcd.irls_iter; }
    }
    if (kj > tol && !newton_solved) kj = twin_certificate(xj, a0j, lambda(j));
    if (domain_route && kj > tol) {
      // The interior point is not certified. Run the domain ADMM from it (so
      // the solve stays in the basin the CD route's non-local moves found)
      // and from the previous rung's point; keep the lower-objective point
      // the domain KKT certifies. If neither certifies, the interior point
      // and its interior residual are kept (reported as uncertified).
      // ADMM penalty ladder. With TWIN in the coefficient block the ADMM is
      // non-convex, and a small rho can cycle without converging (a 200 x 800
      // twin.b rung kept domain KKT 0.03 after 1e5 iterations at rho = 1 but
      // certified in under 4100 at rho = 3 or 10), so each start escalates
      // rho by 4x on a finite budget.
      const long long budget = std::min<long long>((long long)max_irls * max_outer, 10000);
      double best_F = std::numeric_limits<double>::infinity(); bool found = false;
      GlmSolveResult best;
      std::vector<double> rhos = {1.0, 4.0, 16.0};
      { const char* e = std::getenv("SSNAL_TWIN_DOMAIN_RHO"); if (e) rhos = {std::max(1e-3, std::atof(e))}; }
      for (int start = 0; start < 2; ++start) {
        for (double drho : rhos) {
          diag_work(Work::cold_restart_attempted);
          GlmSolveResult rd = glm_domain_twin_one(Amat, y, weights, offset, code, params,
              lambda(j), start == 0 ? xj : x, start == 0 ? a0j : a0c, tol, budget,
              max_inner, pen, drho);
          if (tprof) Rcpp::Rcout << "TWINDOMAIN j=" << j << " start=" << start << " rho=" << drho
            << " kkt=" << rd.kkt << " it=" << rd.irls_iter << "\n";
          if (!rd.converged) continue;
          const double Fd = fval(rd.beta, rd.a0) + pen.value(rd.beta, lambda(j));
          if (std::isfinite(Fd) && Fd < best_F) { best_F = Fd; best = rd; found = true; }
          break;
        }
      }
      if (found) {
        diag_work(Work::cold_restart_accepted);
        xj = best.beta; a0j = best.a0; kj = best.kkt; devj = best.dev; iter(j) = best.irls_iter;
      }
    }
    if (!newton_solved) newton.restart(xj, a0j);
    beta.col(j) = xj; a0(j) = a0j; dev(j) = devj;
    kkt(j) = kj;
    x = xj; a0c = a0j;
    double t_rung = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t0_rung).count();
    if (tprof) Rcpp::Rcout << "TWINPROF j=" << j << " lam=" << lambda(j)
      << " variant=" << variant
      << " kp=" << kp << " fp_it=" << fp_it
      << " ssnal_ran=" << ssnal_ran << " k_ssnal=" << k_ssnal
      << " t_rung=" << t_rung << " kj=" << kj << "\n";
  }
  // Backward refinement pass (discontinuous prox only). The forward FISTA-primary
  // sweep, warm-started from the sparser neighbor, can settle on a worse local
  // minimum at a rapid-densification rung -- the better branch differs in SUPPORT
  // (coordinates the forward warm start never activates). The denser neighbor
  // (rung j+1, smaller lambda) already carries that richer support, so a FISTA
  // polish warm-started from it descends within the better-support basin. Re-solve
  // each rung from its denser neighbor and keep the lower-OBJECTIVE stationary
  // point. One extra prox-gradient solve per rung, warm from a near optimum, so
  // cheap; it only ever lowers the path objective (keep-lower-objective guard).
  // OFF on the coordinate-descent route, which certifies every rung itself.
  // With p > n a GLM TWIN objective has no minimizer (see the saturation
  // guard), and the pass carried diverging separating or interpolating fits
  // from the bottom of the path to its top, below the 0.999 guard (deviance
  // ratios 0.83-0.91). With n > p it found lower objectives (median 0.4-1.7%
  // where it changed a point) but tuned estimates were equal or better without
  // it in every cell tested, so that route does forward warm-started
  // path-following, as ncvreg does. The FISTA/SSNAL waterfall route (non-
  // canonical links) accepts rungs above tol and relies on this pass to tighten
  // them (a Gamma(log) path kept KKT 0.24 without it), so it stays on there.
  // SSNAL_TWIN_BACKWARD=0/1 forces it off/on for diagnosis.
  bool backward_on = !cd_route && !domain_route;
  { const char* e = std::getenv("SSNAL_TWIN_BACKWARD"); if (e) backward_on = (std::atoi(e) != 0); }
  if (backward_on && (variant == 0 || variant == 2)) {
    auto obj_at = [&](const VectorXd& xx, double a0x, double lam) -> double {
      return fval(xx, a0x) + pen.value(xx, lam);
    };
    double back_step = 1.0;
    // Only replace with a stationary backward iterate, capped at the same absolute
    // gate as the forward accept (so a large default tol cannot let the backward
    // pass keep a point above the 1e-6 stationarity gate).
    const double back_tol = std::min(3.0 * tol, 1e-6);
    for (int j = nl - 2; j >= 0; --j) {
      sparsenal::DiagnosticPoint diagnostic_point(j);
      diag_work(Work::backward_refinement);
      double stp = back_step; int fb = 0; double a0b;
      VectorXd xb = fista_polish(beta.col(j + 1), a0(j + 1), lambda(j), stp, a0b, fb);
      double kb = glm_kkt(xb, a0b, lambda(j));
      back_step = stp;
      if (kb <= back_tol &&
          obj_at(xb, a0b, lambda(j)) < obj_at(beta.col(j), a0(j), lambda(j)) &&
          (saturated(beta.col(j), a0(j)) || !saturated(xb, a0b))) {
        double dvf; VectorXd wrf; bool okf; eval_pt(xb, a0b, dvf, wrf, okf);
        beta.col(j) = xb; a0(j) = a0b; kkt(j) = kb; if (okf) dev(j) = dvf;
      }
    }
  }
  return Rcpp::List::create(Rcpp::Named("diagnostics") = diagnostics.to_R(nl),
      Rcpp::Named("beta") = beta, Rcpp::Named("a0") = a0,
      Rcpp::Named("dev") = dev, Rcpp::Named("npasses") = iter,
      Rcpp::Named("kkt") = kkt, Rcpp::Named("runaway") = runaway);
}
} // namespace sparsenal
#endif
