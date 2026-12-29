// [[Rcpp::depends(RcppEigen)]]
// Paths for the penalties on single coefficients with a generalized linear model.
#include "apple_products.h"
#include <RcppEigen.h>
#include "sparsenal_types.h"
#include "coordinate_paths.h"
#include "families.h"
#include "glm_solve.h"
#include "glm_mcp_lla.h"
#include "adaptive_sieving_glm.h"
#include "glm_prof.h"
#include "penalty_lasso.h"
#include "penalty_mcp.h"
#include "penalty_ssl.h"
#include "ssl_theta.h"
#include "penalty_twin.h"
#include "cv_jobs.h"
#include "ridge_path.h"
#include "sparse_design.h"
#include "glm_lasso_certificate.h"
#include "cv_jobs_sieve.h"
#include "cv_worker.h"
#include <chrono>
#include <cstdlib>

// ---- glm -----------------------------------------------------------------
using namespace sparsenal;

// Test/inspection hook: evaluate the native family functions for a code.
// Vector args are taken by value (Eigen::VectorXd) so Rcpp safely coerces
// integer R vectors (e.g. rbinom output) to double; mapping INTSXP as double
// storage would otherwise crash.
// [[Rcpp::export]]
Rcpp::List glm_family_probe_cpp(int code, double theta, double var_power,
                                Eigen::VectorXd eta,
                                Eigen::VectorXd y,
                                Eigen::VectorXd wt) {
  fglm::FamilyParams params; params.theta = theta; params.var_power = var_power;
  const Eigen::Index n = eta.size();
  Eigen::ArrayXd e = eta.array(), yy = y.array(), w = wt.array();
  Eigen::ArrayXd mu(n), me(n), v(n);
  fglm::linkinv(code, params, e, mu);
  fglm::mu_eta(code, params, e, me);
  fglm::variance(code, params, mu, v);
  double dev = fglm::dev_resids_sum(code, params, yy, mu, w);
  return Rcpp::List::create(
      Rcpp::Named("mu") = Rcpp::wrap(VectorXd(mu.matrix())),
      Rcpp::Named("mu_eta") = Rcpp::wrap(VectorXd(me.matrix())),
      Rcpp::Named("variance") = Rcpp::wrap(VectorXd(v.matrix())),
      Rcpp::Named("dev") = dev);
}

// Full lambda path by the unified GLM prox-Newton driver, warm-started across
// lambdas. glm_method: 0 = irls (tight inner, deviance stop), 1 = direct (inexact
// inner, KKT stop, deviance line search). Vector args taken by value so Rcpp
// safely coerces integer R vectors; A is a Map (zero-copy), materialized once.
// [[Rcpp::export]]
Rcpp::List glm_solve_path_cpp(const Eigen::Map<Eigen::MatrixXd> A,
                              Eigen::VectorXd y,
                              Eigen::VectorXd weights,
                              Eigen::VectorXd offset,
                              int code, double theta, double var_power,
                              Eigen::VectorXd lambda,
                              double sigma_init, int solver_code, double tol,
                              int max_irls, int max_outer, int max_inner,
                              double sigma_scale, double sigma_max,
                              int glm_method, double a0_init = 0.0,
                              Rcpp::Nullable<Rcpp::NumericVector> pf = R_NilValue,
                              int dfmax = -1, int pmax = -1,
                              double fdev = 1e-5, double devmax = 0.999,
                              double nulldev = 0.0,
                              bool return_loss_dual = false) {
  sparsenal::DiagnosticSession diagnostics(lambda.size());
  fglm::FamilyParams params; params.theta = theta; params.var_power = var_power;
  const int p = A.cols(), nl = lambda.size();
  Eigen::MatrixXd Amat = A;

  Eigen::MatrixXd beta(p, nl);
  Eigen::VectorXd a0(nl), dev(nl), kkt(nl);
  Rcpp::IntegerVector iter(nl);
  Rcpp::LogicalVector converged(nl);
  Rcpp::CharacterVector route(nl);
  Eigen::MatrixXd loss_dual;
  if (return_loss_dual && glm_has_convex_domain(code)) loss_dual.resize(A.rows(),nl);

  // penalty.factor: mirrors ssnal_solve_path_cpp. A non-null pf
  // routes the inner working-set solve (glm_solve.h) to the dense (full-p)
  // path automatically via glm_pf_active(pen) -- no allow_wide flag needed
  // here since that routing decision is made per-outer-step inside
  // glm_solve_one, not once per path like the Gaussian engine.
  LassoPenalty pen{};
  if (pf.isNotNull()) {
    Rcpp::NumericVector pfv(pf);
    pen.pf = Eigen::Map<Eigen::VectorXd>(pfv.begin(), pfv.size());
  }

  // Path-stop bookkeeping (mirrors ssnal_solve_path_cpp). Unlike the Gaussian
  // engine, no "gate the deviance computation" step is needed here: r.dev
  // below is the GLM deviance (sum of the family's weighted dev.resids) that
  // glm_solve_one ALREADY computes on every call as part of its own stopping
  // criterion (IRLS deviance-change test, or the direct-mode line-search
  // objective) -- reusing it costs nothing extra, so it is always passed to
  // should_stop() rather than being conditionally computed.
  PathStop stop;
  stop.dfmax = dfmax; stop.pmax = pmax; stop.fdev = fdev; stop.devmax = devmax;
  stop.nulldev = nulldev;
  std::vector<char> seen(p, 0);
  int nfit = -1;

  Eigen::VectorXd x = Eigen::VectorXd::Zero(p);
  // Warm intercept for the first lambda. a0_init is the LINK-VALID null
  // intercept (computed in R, family$linkfun(interior mean)); seeding it here
  // keeps mu off the degenerate variance = 0 boundary that a0 = 0 hits for the
  // bounded links (binomial/log, poisson/identity & /sqrt, Gamma/identity).
  // Default 0.0 preserves the canonical-link path exactly (those converge to a0
  // anyway). At lambda_max the head solution is beta = 0, a0 = null intercept.
  double a0c = a0_init, sigma = sigma_init;
  // PROF: env-gated; reset accumulators, time the whole path, report at end.
  const bool prof = glm_prof_on(); double _tp = 0.0;
  if (prof) { glm_prof_reset(); _tp = glm_prof_now(); }
  // Active-set Newton path solver (glm_active_newton.h), as in the sieving driver.
  GlmNewtonRoute<Eigen::MatrixXd> newton(glm_method == 2 && tol > 0.0 && pen.pf.allFinite(), Amat, y, weights,
      offset, code, params, pen.pf, std::numeric_limits<double>::infinity(), x, a0c);
  for (int j = 0; j < nl; ++j) {
    sparsenal::DiagnosticPoint diagnostic_point(j);
    const double lambda_prev = (j > 0) ? lambda(j - 1) : -1.0;
    GlmSolveResult r;
    bool newton_solved = false;
    if (newton.solve(lambda(j), j > 0 ? lambda(j - 1) : lambda(0), tol, max_irls, r.beta)) {
      r.a0 = newton.a0(); r.dev = newton.dev(); r.irls_iter = newton.steps(); r.sigma = sigma;
      r.kkt = glm_original_kkt(Amat, y, weights, offset, code, params, lambda(j), r.beta, r.a0, pen);
      r.converged = r.kkt <= tol;
      newton_solved = r.converged;
      if (newton_solved) diag_algorithm(Algorithm::active_newton);
    }
    if (!newton_solved)
      r = glm_solve_one<LassoPenalty>(Amat, y, weights, offset, code,
        params, lambda(j), x, a0c, sigma, solver_code, tol, max_irls, max_outer,
        max_inner, sigma_scale, sigma_max, glm_method, pen, lambda_prev,
        glm_accept_match_for(code, params, j > 0));
    if (!newton_solved) newton.restart(r.beta, r.a0);
    beta.col(j) = r.beta; a0(j) = r.a0; dev(j) = r.dev; iter(j) = r.irls_iter;
    kkt(j) = r.kkt; converged(j) = r.converged;
    route(j) = r.domain_constrained ? "domain-admm" :
        (glm_method==0 ? "irls" : (glm_method==2 ? "cd" : "direct"));
    if (loss_dual.size()) loss_dual.col(j)=r.loss_dual;
    x = r.beta; a0c = r.a0; sigma = std::max(r.sigma, 1.0);

    int df = 0;
    for (int i = 0; i < p; ++i)
      if (r.beta(i) != 0.0) { ++df; seen[i] = 1; }
    int ever_active = 0;
    for (int i = 0; i < p; ++i) ever_active += seen[i];
    if (stop.should_stop(df, ever_active, r.dev)) { nfit = j + 1; break; }
  }
  if (prof) {
    glm_prof().t_total = glm_prof_now() - _tp;
    glm_prof_report("full", (int)Amat.rows(), (int)Amat.cols(), nl);
  }
  // Bound the return by what the loop actually solved; path truncation
  // removes work rather than altering arithmetic, so retained columns are
  // bit-identical to an untruncated fit.
  const int keep = (nfit > 0) ? nfit : nl;
  return Rcpp::List::create(Rcpp::Named("diagnostics") = diagnostics.to_R(keep),
      Rcpp::Named("beta") = beta.leftCols(keep),
      Rcpp::Named("a0") = a0.head(keep),
      Rcpp::Named("dev") = dev.head(keep),
      Rcpp::Named("metric_contract") = "glm-deviance",
      Rcpp::Named("metric_family_code") = code,
      Rcpp::Named("npasses") = iter[Rcpp::Range(0, keep - 1)],
      Rcpp::Named("kkt") = kkt.head(keep),
      Rcpp::Named("converged") = converged[Rcpp::Range(0, keep - 1)],
      Rcpp::Named("solver_route") = route[Rcpp::Range(0, keep - 1)],
      Rcpp::Named("loss_dual") = loss_dual.size() ? Rcpp::wrap(Eigen::MatrixXd(loss_dual.leftCols(keep))) : R_NilValue,
      Rcpp::Named("nfit") = keep);
}

// Full lambda path for the NON-CONVEX MCP penalty across all GLM families, by
// the same unified GLM prox-Newton driver as glm_solve_path_cpp, warm-started
// across lambdas. Clones glm_solve_path_cpp but instantiates MCPPenalty{gamma}
// (instead of LassoPenalty{}) into glm_solve_one, and applies the SAME gentle
// bounded sigma policy as the Gaussian ssnal_mcp_path_cpp to the inner SSNAL
// solve: sigma_scale = 1.5, sigma_max = min(sigma_max, 0.35*gamma) (so the prox
// curvature margin 1/sigma - 1/gamma stays well away from 0 and the firm-
// threshold slope 1/(1-sigma/gamma) ~ 1.54 stays gentle, avoiding active-set
// churn), sigma_init clamped within the cap, and max_outer floored at 5000 for
// the slow non-convex small-lambda tail. Returns beta/a0/dev/npasses PLUS the
// per-lambda GLM-KKT residual (standardized space) so the R caller can certify
// non-convex stationarity. Family code/theta/var_power passthrough identical.
// [[Rcpp::export]]
Rcpp::List glm_mcp_path_cpp(const Eigen::Map<Eigen::MatrixXd> A,
                            Eigen::VectorXd y,
                            Eigen::VectorXd weights,
                            Eigen::VectorXd offset,
                            int code, double theta, double var_power,
                            Eigen::VectorXd lambda, double gamma,
                            double sigma_init, int solver_code, double tol,
                            int max_irls, int max_outer, int max_inner,
                            double sigma_scale, double sigma_max,
                            int glm_method, double a0_init = 0.0,
    Rcpp::Nullable<Rcpp::NumericVector> pf = R_NilValue,
    Rcpp::Nullable<Rcpp::NumericVector> x_init = R_NilValue) {
  Eigen::MatrixXd design = A;
  return sparsenal::glm_mcp_path_impl(design, y, weights, offset, code, theta, var_power, lambda, gamma, sigma_init, solver_code, tol, max_irls, max_outer, max_inner, sigma_scale, sigma_max, glm_method, a0_init, sparsenal::penalty_factor_vector(pf), sparsenal::optional_vector(x_init));
}

// Spike-and-slab lasso (SSL) path across ALL GLM families (Rockova & George
// 2018), the GLM analogue of ssnal_ssl_path_cpp. Combines two validated
// templates:
//   (1) glm_mcp_path_cpp's GLM/IRLS wrapper -- each rung's SSL beta-solve is the
//       unified prox-Newton driver glm_solve_one<SSLPenalty> (glm_method forced
//       to the SSNAL inner solve, since the CD / strong-rule lasso drivers can't
//       take a general penalty), plus the non-convex COLD-RESTART safeguard (if
//       a warm-started rung finishes non-converged with KKT > tol, re-solve from
//       cold -- x = 0, null intercept -- and keep the lower-KKT certificate);
//   (2) ssnal_ssl_path_cpp's SSL structure -- the lambda0 LADDER (increasing
//       spike rate, warm-started rung to rung), conditional theta maximization
//       theta <- (1 + sum pstar) / (2 + p) (or fixed theta), and the SSL
//       non-convex handling: jac_floor (PD-surrogate prox Jacobian; touches only
//       the inner Newton direction, NOT the prox value or the KKT certificate),
//       pen_scale (objective weight), a moderate sigma_max = 1 with ramp, and a
//       generous max_outer floor.
//
// pen_scale / GLM-DEVIANCE CONVENTION. The unified GLM driver minimizes the
// penalized (1/n)-scaled deviance  (1/2n) dev(y, eta) + Penalty::value(beta)
// with the standardized design A = Xs (NO 1/sqrt(n); see glm_solve.h) and
// certifies the (1/n)-scaled gradient g = (1/n) A^T[...] via the unit-step prox
// x - prox(x - g). For that prox subgradient (pen_scale * lambda_star) to be
// commensurate with the (1/n)-scaled deviance gradient, the SSL penalty must
// carry pen_scale = 1/n -- exactly the Gaussian SSL convention, now applied to
// the GLM deviance loss instead of (1/2)||.||^2. The R caller passes
// pen_scale = 1/n; the per-rung GLM-KKT then reaches < tol (verified).
//
// Returns beta (p x n_rung), per-rung a0, dev, npasses, the GLM-KKT residual
// (standardized space, never NA), and the final per-rung theta.
// [[Rcpp::export]]
Rcpp::List glm_ssl_path_cpp(const Eigen::Map<Eigen::MatrixXd> A,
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
    Rcpp::Nullable<Rcpp::NumericVector> pf = R_NilValue) {
  Eigen::MatrixXd design = A;
  return sparsenal::glm_ssl_path_impl(design, y, weights, offset, code, theta, var_power, lambda0, lambda1, theta_init, theta_fixed, pen_scale, sigma_init, solver_code, tol, max_irls, max_outer, max_inner, sigma_scale, sigma_max, glm_method, a0_init, max_theta_iter, jac_floor, x_warm, sparsenal::penalty_factor_vector(pf));
}

// Full lambda path for the NON-CONVEX TWIN "two-mountains" penalty across ALL GLM
// families, the GLM analogue of the Gaussian ssnal_twin_path_cpp. Combines two
// validated templates:
//   (1) glm_mcp_path_cpp's GLM/IRLS wrapper -- each rung's beta-solve is the
//       unified prox-Newton driver glm_solve_one<TwinPenalty> (glm_method forced
//       to the SSNAL inner solve, since the CD / strong-rule lasso drivers can't
//       thread a general penalty), plus the non-convex COLD-RESTART safeguard.
//   (2) ssnal_twin_path_cpp's FISTA POLISH -- the load-bearing fix for the twin.a
//       merit-discontinuity stall. TWIN's prox is the GLOBAL argmin of a
//       non-convex scalar objective and is JUMP-discontinuous at each coordinate's
//       entry threshold (twin.a's 1/b tail root expands from 0 to ~(t*d_a)^{1/3}).
//       The SSNAL inner semismooth-Newton uses an Armijo line search on the ALM
//       dual MERIT, which evaluates the full-vector prox; perturbing near-threshold
//       inactive coordinates flips their prox by that jump, so the merit is
//       discontinuous at alpha = 0+, NO Armijo step is accepted, and the IRLS
//       iterate drifts to a NON-stationary point -- the same stall as in the
//       Gaussian solve, now inside the GLM inner solve with NO FISTA safety net
//       in the base driver. The remedy is the GLM analogue of the Gaussian one: when a
//       rung comes back with GLM-KKT > tol, run a MONOTONE-FISTA prox-gradient
//       polish on the ACTUAL penalized GLM objective
//         F(x, a0) = (1/2n) deviance(y, eta(x, a0)) + lambda * sum rho(|x_j|)
//       (NOT a fixed-weight IRLS surrogate). Prox-gradient needs only the prox
//       VALUE (the validated global argmin), never a merit line search through the
//       discontinuity, and its majorization-minimization step decreases the true
//       non-convex F monotonically to a stationary point. The smooth-loss gradient
//       is g = (1/n) A^T[pw .* (mu - y) .* mu_eta/var] (w.r.t. x) and
//       g0 = (1/n) sum[...] (w.r.t. the unpenalized intercept a0) -- for ALL links
//       this is EXACTLY grad (1/2n)deviance, since deviance stationarity is the GLM
//       score (deviance = 2(loglik_sat - loglik), and loglik_sat is constant). The
//       step size is backtracked against the majorization of the GLM loss. We keep
//       whichever iterate (SSNAL, FISTA-from-warm, FISTA-from-cold) has the LOWER
//       GLM-KKT and report that TRUE residual (never NA) -- honest, not a tolerance
//       relaxation; it binds only on the few active-set-growth rungs where twin.a
//       (and occasionally twin.exp) stall.
//
// Sigma discipline mirrors ssnal_twin_path_cpp: gentle ramp (sigma_scale = 1.5),
// a MODERATE cap (sigma_max = min(sigma_max, 1)) -- no tau-tied hard cap is needed
// because an inadmissible prox region simply drops its candidate (see
// penalty_twin.h) -- and a modest inner-ALM budget (the stalls are cured by the
// FISTA polish, not by grinding more ALM steps). Returns beta (p x nl), per-rung
// a0, dev, npasses, and the GLM-KKT residual (standardized space, never NA).
// [[Rcpp::export]]
Rcpp::List glm_twin_path_cpp(const Eigen::Map<Eigen::MatrixXd> A,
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
    Rcpp::Nullable<Rcpp::NumericVector> pf = R_NilValue,
    Rcpp::Nullable<Rcpp::NumericVector> x_init = R_NilValue, bool stop_away = false) {
  Eigen::MatrixXd design = A;
  return sparsenal::glm_twin_path_impl(design, y, weights, offset, code, theta, var_power, lambda, variant, tau, jac_floor, sigma_init, solver_code, tol, max_irls, max_outer, max_inner, sigma_scale, sigma_max, glm_method, a0_init, sparsenal::penalty_factor_vector(pf), sparsenal::optional_vector(x_init), stop_away);
}

// GLM-lasso Adaptive Sieving path. SAME signature as glm_solve_path_cpp; builds
// a GlmLassoSievePolicy and runs the dedicated GLM AS driver. Per lambda it
// solves the reduced problem A[:,I] via the existing glm_solve_one engine and
// certifies optimality on the full problem (GLM weighted gradient), growing I
// until KKT-clean -> reproduces the full-solve path exactly. Returns the same
// List shape (beta p x nl, a0, dev, npasses, kkt, converged).
// [[Rcpp::export]]
Rcpp::List glm_sieve_path_cpp(const Eigen::Map<Eigen::MatrixXd> A,
                              Eigen::VectorXd y,
                              Eigen::VectorXd weights,
                              Eigen::VectorXd offset,
                              int code, double theta, double var_power,
                              Eigen::VectorXd lambda,
                              double sigma_init, int solver_code, double tol,
                              int max_irls, int max_outer, int max_inner,
                              double sigma_scale, double sigma_max,
                              int glm_method, double a0_init = 0.0,
                              Rcpp::Nullable<Rcpp::NumericMatrix> warm_beta = R_NilValue,
                              int dfmax = -1, int pmax = -1,
                              double fdev = 1e-5, double devmax = 0.999,
                              double nulldev = 0.0,
                              Rcpp::Nullable<Rcpp::NumericVector> x_init = R_NilValue,
                              double lambda_prev = -1.0, int nsolved = 0,
                              Rcpp::Nullable<Rcpp::LogicalVector> seen = R_NilValue) {
  GlmSievePathJob job;
  job.A = A.data(); job.n = A.rows(); job.p = A.cols();
  job.y = y; job.weights = weights; job.offset = offset; job.lambda = lambda;
  job.code = code; job.theta = theta; job.var_power = var_power;
  job.sigma_init = sigma_init; job.solver_code = solver_code; job.tol = tol;
  job.max_irls = max_irls; job.max_outer = max_outer; job.max_inner = max_inner;
  job.sigma_scale = sigma_scale; job.sigma_max = sigma_max; job.glm_method = glm_method;
  job.a0_init = a0_init; job.dfmax = dfmax; job.pmax = pmax; job.fdev = fdev;
  job.devmax = devmax; job.nulldev = nulldev;
  if (warm_beta.isNotNull())
    job.warm_beta = Eigen::MatrixXd(Rcpp::as<Eigen::Map<Eigen::MatrixXd>>(warm_beta.get()));
  if (x_init.isNotNull()) {
    job.resume.on = true;
    job.resume.x = Rcpp::as<Eigen::VectorXd>(x_init.get());
    job.resume.lambda_prev = lambda_prev;
    job.resume.nsolved = nsolved;
    if (seen.isNotNull()) {
      Rcpp::LogicalVector sv(seen.get());
      job.resume.seen.assign(sv.size(), 0);
      for (int i = 0; i < sv.size(); ++i) job.resume.seen[i] = sv[i] == TRUE;
    }
  }
  job.compute();
  return job.finish();
}

void sparsenal::GlmSievePathJob::compute() {
  DiagnosticSession diagnostics(lambda.size());
  fglm::FamilyParams params; params.theta = theta; params.var_power = var_power;
  // The design is read in place: the caller keeps it alive (the R
  // matrix of the exported entry, or the arguments the CV batch holds).
  // With map_design off the design is copied.
  const DenseDesignMap Amat(A, n, p);
  MatrixXd Acopy;
  if (!map_design) Acopy = Amat;
  // Path-stop control, threaded directly into glm_as_solve_path's own
  // per-lambda loop (NOT the post-hoc R-side .path_stop_nfit replica the
  // Gaussian AS branch uses) -- see that function for why AS's per-lambda
  // dev is free to reuse here too.
  PathStop stop;
  stop.dfmax = dfmax; stop.pmax = pmax; stop.fdev = fdev; stop.devmax = devmax;
  stop.nulldev = nulldev;
  // PROF: env-gated; reset accumulators, time the whole path, report at end.
  // (The threaded fold route is off whenever SSNAL_GLM_PROF is set.)
  const bool prof = glm_prof_on(); double _tp = 0.0;
  if (prof) { glm_prof_reset(); _tp = glm_prof_now(); }
  auto solve = [&](const auto& Ad) {
    using D = std::decay_t<decltype(Ad)>;
    GlmLassoSievePolicyT<D> pol(Ad, y, weights, offset, code, params);
    return glm_as_solve_path(pol, Ad, y, weights, offset, code,
        params, VectorXd(lambda), sigma_init, solver_code, tol, max_irls,
        max_outer, max_inner, sigma_scale, sigma_max, glm_method, warm_beta, a0_init,
        stop, resume);
  };
  GlmPathResult r = map_design ? solve(Amat) : solve(Acopy);
  if (prof) {
    glm_prof().t_total = glm_prof_now() - _tp;
    glm_prof_report("sieve", (int)Amat.rows(), (int)Amat.cols(),
                    (int)lambda.size());
  }
  const int nl = lambda.size();
  // Bound the return by what AS actually solved; see glm_solve_path_cpp for
  // the identical trimming rationale.
  sigma_next = r.sigma_next;
  keep = (r.nfit > 0) ? r.nfit : nl;
  beta = r.beta.leftCols(keep); a0 = r.a0.head(keep); dev = r.dev.head(keep);
  kkt = r.kkt.head(keep);
  iter.assign(r.iter.begin(), r.iter.begin() + keep);
  converged.assign(r.converged.begin(), r.converged.begin() + keep);
  points = std::move(diagnostics.points);
}

SEXP sparsenal::GlmSievePathJob::finish() {
  Rcpp::IntegerVector it(keep);
  Rcpp::LogicalVector conv(keep);
  Rcpp::CharacterVector route(keep);
  for (int j = 0; j < keep; ++j) {
    it(j) = iter[j];
    conv(j) = converged[j] != 0;
    route(j) = glm_has_convex_domain(code) ? "domain-admm" :
        (glm_method==0 ? "irls" : (glm_method==2 ? "cd" : "direct"));
  }
  return Rcpp::List::create(Rcpp::Named("diagnostics") = diagnostics_to_R(points, keep),
      Rcpp::Named("beta") = beta,
      Rcpp::Named("a0") = a0,
      Rcpp::Named("dev") = dev,
      Rcpp::Named("metric_contract") = "glm-deviance",
      Rcpp::Named("metric_family_code") = code,
      Rcpp::Named("npasses") = it,
      Rcpp::Named("kkt") = kkt,
      Rcpp::Named("converged") = conv,
      Rcpp::Named("solver_route") = route,
      Rcpp::Named("sigma_next") = sigma_next,
      Rcpp::Named("nfit") = keep);
}

// ---- sparse_coordinate_glm -----------------------------------------------
// [[Rcpp::export]]
Rcpp::List sparse_glm_mcp_path_cpp(Eigen::Map<Eigen::SparseMatrix<double>> X, Eigen::VectorXd center, Eigen::VectorXd scale,
                            Eigen::VectorXd y,
                            Eigen::VectorXd weights,
                            Eigen::VectorXd offset,
                            int code, double theta, double var_power,
                            Eigen::VectorXd lambda, double gamma,
                            double sigma_init, int solver_code, double tol,
                            int max_irls, int max_outer, int max_inner,
                            double sigma_scale, double sigma_max,
                            int glm_method, double a0_init = 0.0,
    Rcpp::Nullable<Rcpp::NumericVector> pf = R_NilValue,
    Rcpp::Nullable<Rcpp::NumericVector> x_init = R_NilValue) {
  if (center.size()!=X.cols() || scale.size()!=X.cols() || !center.allFinite() || !scale.allFinite() || (scale.array()<=0).any()) Rcpp::stop("Invalid sparse design center or scale.");
  sparsenal::SparseAffineDesign design(X,center,scale,1.0);
  return sparsenal::glm_mcp_path_impl(design, y, weights, offset, code, theta, var_power, lambda, gamma, sigma_init, solver_code, tol, max_irls, max_outer, max_inner, sigma_scale, sigma_max, glm_method, a0_init, sparsenal::penalty_factor_vector(pf), sparsenal::optional_vector(x_init));
}

// [[Rcpp::export]]
Rcpp::List sparse_glm_ssl_path_cpp(Eigen::Map<Eigen::SparseMatrix<double>> X, Eigen::VectorXd center, Eigen::VectorXd scale,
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
    Rcpp::Nullable<Rcpp::NumericVector> pf = R_NilValue) {
  if (center.size()!=X.cols() || scale.size()!=X.cols() || !center.allFinite() || !scale.allFinite() || (scale.array()<=0).any()) Rcpp::stop("Invalid sparse design center or scale.");
  sparsenal::SparseAffineDesign design(X,center,scale,1.0);
  return sparsenal::glm_ssl_path_impl(design, y, weights, offset, code, theta, var_power, lambda0, lambda1, theta_init, theta_fixed, pen_scale, sigma_init, solver_code, tol, max_irls, max_outer, max_inner, sigma_scale, sigma_max, glm_method, a0_init, max_theta_iter, jac_floor, x_warm, sparsenal::penalty_factor_vector(pf));
}

// [[Rcpp::export]]
Rcpp::List sparse_glm_twin_path_cpp(Eigen::Map<Eigen::SparseMatrix<double>> X, Eigen::VectorXd center, Eigen::VectorXd scale,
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
    Rcpp::Nullable<Rcpp::NumericVector> pf = R_NilValue,
    Rcpp::Nullable<Rcpp::NumericVector> x_init = R_NilValue, bool stop_away = false) {
  if (center.size()!=X.cols() || scale.size()!=X.cols() || !center.allFinite() || !scale.allFinite() || (scale.array()<=0).any()) Rcpp::stop("Invalid sparse design center or scale.");
  sparsenal::SparseAffineDesign design(X,center,scale,1.0);
  return sparsenal::glm_twin_path_impl(design, y, weights, offset, code, theta, var_power, lambda, variant, tau, jac_floor, sigma_init, solver_code, tol, max_irls, max_outer, max_inner, sigma_scale, sigma_max, glm_method, a0_init, sparsenal::penalty_factor_vector(pf), sparsenal::optional_vector(x_init), stop_away);
}

// ---- ridge_path ----------------------------------------------------------
// Lasso and MCP paths with a ridge part (inst/include/ridge_path.h).

using namespace sparsenal;

static PathStop ridge_stop(const Eigen::VectorXd& rule) {
  PathStop s;
  s.dfmax = (int)rule(0); s.pmax = (int)rule(1); s.fdev = rule(2); s.devmax = rule(3); s.nulldev = rule(4);
  return s;
}

// Gaussian likelihood. x: a dense matrix or a dgCMatrix whose columns are
// centered and scaled here (coordinate_block_path.h). lambda: the level of the
// first part of the penalty. gamma: the parameter of the MCP, or 0 for the
// lasso. stop: dfmax, pmax, fdev, devmax and the null deviance.
// [[Rcpp::export]]
Rcpp::List ridge_gaussian_path_cpp(SEXP x, const Eigen::Map<Eigen::VectorXd> b, const Eigen::Map<Eigen::VectorXd> atb,
                                   const Eigen::Map<Eigen::VectorXd> center, const Eigen::Map<Eigen::VectorXd> scale,
                                   SEXP row, int used, const Eigen::Map<Eigen::VectorXd> lambda, double tilt, double gamma,
                                   double tol, const Eigen::Map<Eigen::VectorXd> stop, bool standardized,
                                   SEXP pf = R_NilValue, SEXP x_init = R_NilValue) {
  const int p = center.size(), n = b.size();
  const Eigen::VectorXd rw = nullable_vector(row), cost = nullable_vector(pf), x0 = nullable_vector(x_init), bv = b, sv = atb;
  if (sv.size() != p || scale.size() != p || (rw.size() && rw.size() != n) || (cost.size() && cost.size() != p) ||
      (x0.size() && x0.size() != p) || !(tilt > 0) || stop.size() != 5) Rcpp::stop("ridge_gaussian_path: dimensions do not match.");
  PathStop rule = ridge_stop(stop);
  const bool lasso = !(gamma > 0);
  DiagnosticSession diagnostics(lambda.size());
  CoordinateBlockPath r;
  // Within the solver of the MCP the L1 norm is a penalty whose knot is out of reach.
  const double g = lasso ? 1e100 : gamma;
  const double root = std::sqrt((double)used); const double* rp = rw.size() ? rw.data() : nullptr;
  auto run = [&](const auto& A) {
    const Eigen::VectorXd norm = A.norms(standardized);
    CoordinateBlockSolver solver(A, bv, sv, norm, standardized, g, nullptr, cost, tol, tilt, lasso);
    if (x0.size()) solver.start(x0);
    r = solver.path(lambda, rule, used);
  };
  if (Rf_isMatrix(x)) {
    const Eigen::Map<Eigen::MatrixXd> X = Rcpp::as<Eigen::Map<Eigen::MatrixXd>>(x);
    if (X.rows() != n || X.cols() != p) Rcpp::stop("ridge_gaussian_path: dimensions do not match.");
    run(ScaledColumns{X.data(), n, p, center.data(), scale.data(), root, rp});
  } else {
    const Eigen::Map<Eigen::SparseMatrix<double>> X = Rcpp::as<Eigen::Map<Eigen::SparseMatrix<double>>>(x);
    if (X.rows() != n || X.cols() != p) Rcpp::stop("ridge_gaussian_path: dimensions do not match.");
    run(SparseScaledColumns{X, n, p, center.data(), scale.data(), root, rp});
  }
  const int m = r.nfit;
  r.beta.conservativeResize(p, m); r.sweeps.resize(m);
  return Rcpp::List::create(Rcpp::Named("diagnostics") = diagnostics.to_R(m), Rcpp::Named("beta") = r.beta,
      Rcpp::Named("npasses") = Rcpp::wrap(r.sweeps), Rcpp::Named("kkt") = Eigen::VectorXd(r.kkt.head(m)),
      Rcpp::Named("gap") = Eigen::VectorXd(r.gap.head(m)),
      Rcpp::Named("deviance") = Eigen::VectorXd((double)used * r.rss.head(m)), Rcpp::Named("metric_contract") = "gaussian-rss",
      Rcpp::Named("nfit") = m);
}

// Logistic likelihood, and Poisson and Gamma with log link. A dense x is the
// standardized design; a dgCMatrix is centered and scaled here.
// [[Rcpp::export]]
Rcpp::List ridge_glm_path_cpp(SEXP x, SEXP center, SEXP scale, const Eigen::VectorXd& y, const Eigen::VectorXd& weights,
                              const Eigen::VectorXd& offset, int code, const Eigen::VectorXd& lambda, double tilt,
                              double gamma, double tol, const Eigen::Map<Eigen::VectorXd> stop, double a0_init,
                              SEXP pf = R_NilValue, SEXP x_init = R_NilValue) {
  if (!glm_active_newton_family(code)) Rcpp::stop("ridge_glm_path: this family is not available.");
  const Eigen::VectorXd cost = nullable_vector(pf);
  Eigen::VectorXd x0 = nullable_vector(x_init);
  if (!(tilt > 0) || stop.size() != 5) Rcpp::stop("ridge_glm_path: invalid arguments.");
  PathStop rule = ridge_stop(stop);
  DiagnosticSession diagnostics(lambda.size());
  RidgeGlmPath r;
  const double g = gamma > 0 ? gamma : std::numeric_limits<double>::infinity();
  auto run = [&](const auto& A) {
    const int p = A.cols();
    if (!x0.size()) x0 = Eigen::VectorXd::Zero(p);
    if (x0.size() != p || (cost.size() && cost.size() != p) || y.size() != A.rows() || weights.size() != A.rows() ||
        offset.size() != A.rows()) Rcpp::stop("ridge_glm_path: dimensions do not match.");
    r = ridge_glm_path(A, y, weights, offset, code, fglm::FamilyParams(), lambda, tilt, g, cost, tol, rule, x0, a0_init);
  };
  if (Rf_isMatrix(x)) {
    const Eigen::Map<Eigen::MatrixXd> X = Rcpp::as<Eigen::Map<Eigen::MatrixXd>>(x);
    run(DenseDesignMap(X.data(), X.rows(), X.cols()));
  } else {
    const Eigen::VectorXd c = nullable_vector(center), s = nullable_vector(scale);
    run(SparseAffineDesign(Rcpp::as<Eigen::Map<Eigen::SparseMatrix<double>>>(x), c, s, 1.0));
  }
  const int m = r.nfit; r.steps.resize(m);
  Rcpp::LogicalVector ok(m);
  for (int k = 0; k < m; ++k) ok[k] = r.kkt(k) <= tol;
  return Rcpp::List::create(Rcpp::Named("diagnostics") = diagnostics.to_R(m),
      Rcpp::Named("beta") = Eigen::MatrixXd(r.beta.leftCols(m)), Rcpp::Named("a0") = Eigen::VectorXd(r.a0.head(m)),
      Rcpp::Named("dev") = Eigen::VectorXd(r.dev.head(m)), Rcpp::Named("metric_contract") = "glm-deviance",
      Rcpp::Named("metric_family_code") = code, Rcpp::Named("npasses") = Rcpp::wrap(r.steps),
      Rcpp::Named("kkt") = Eigen::VectorXd(r.kkt.head(m)), Rcpp::Named("gap") = Eigen::VectorXd(r.gap.head(m)),
      Rcpp::Named("converged") = ok, Rcpp::Named("nfit") = m);
}

// ---- lasso_certificate ---------------------------------------------------
// Duality-gap certificate (and proximal Newton polish) for GLM lasso paths;
// see inst/include/glm_lasso_certificate.h for the bound and its derivation.

using namespace sparsenal;

// The certificate loop, shared by the dense entry (through GlmLassoCertifyJob,
// which may run on a worker thread of src/utilities.cpp) and the sparse
// entry. It touches no R object; the interrupt check goes through
// check_interrupt() (inst/include/cv_worker.h). Points outside [first, last]
// are passed through unchanged (gap NA, not polished); the defaults certify
// every point. The R caller certifies a second path pass in blocks (R/fit.R,
// glm_run).
// Scores A'R for the certificates of a block of points. The gap reads the
// scores of the selected predictors and those above lambda. For many
// predictors, every fourth column of R and the last are multiplied in full.
// With r = sum c_k r_k + e for these columns, |a_j'r - sum c_k a_j'r_k| <=
// ||a_j|| ||e||, and at the points in between only the selected predictors and
// those whose bound reaches lambda are computed; the others are entered as 0.
template <typename Design>
static void glm_block_scores(const Design& A, const MatrixXd& R, const MatrixXd& beta,
    const VectorXd& lambda, const VectorXd& pf, int from, std::vector<GlmLassoRefitPoint>& pre) {
  const int k = R.cols(), p = A.cols(), n = A.rows();
  std::vector<int> rest;
  std::vector<std::vector<int>> need(k);
  if constexpr (is_dense_matrix_design<Design>::value) {
    if (p >= 2000 && k >= 6 && R.allFinite()) {
      std::vector<int> at;
      for (int c = 0; c < k; ++c) if (c % 4 == 0 || c == k - 1) at.push_back(c);
      const int m = at.size();
      MatrixXd K(n, m);
      for (int i = 0; i < m; ++i) K.col(i) = R.col(at[i]);
      const MatrixXd GK = A.transpose() * K;
      const VectorXd norms = A.colwise().norm().transpose();
      const Eigen::ColPivHouseholderQR<MatrixXd> qr(K);
      for (int c = 0, i = 0; c < k; ++c) {
        if (i < m && at[i] == c) { pre[c].g = GK.col(i++); continue; }
        const VectorXd co = qr.solve(VectorXd(R.col(c)));
        const double left = (R.col(c) - K * co).norm() + 1e-12 * R.col(c).norm();
        const VectorXd mid = GK * co;
        const double lam = lambda(from + c);
        for (int j = 0; j < p; ++j)
          if (beta(j, from + c) != 0.0 || !(std::abs(mid(j)) + norms(j) * left < lam * lasso_weight(pf, j)))
            need[c].push_back(j);
        if ((int)need[c].size() > p / 8) { rest.push_back(c); continue; }
        pre[c].g = VectorXd::Zero(p);
        for (int j : need[c]) pre[c].g(j) = A.col(j).dot(R.col(c));
      }
      if (rest.empty()) return;
      MatrixXd Q(n, rest.size());
      for (size_t i = 0; i < rest.size(); ++i) Q.col(i) = R.col(rest[i]);
      const MatrixXd GQ = A.transpose() * Q;
      for (size_t i = 0; i < rest.size(); ++i) pre[rest[i]].g = GQ.col(i);
      return;
    }
  }
  const MatrixXd G = A.transpose() * R;
  for (int c = 0; c < k; ++c) pre[c].g = G.col(c);
}

template <typename Design>
static void glm_lasso_certify_core(const Design& A, const VectorXd& y,
    const VectorXd& weights, const VectorXd& offset, int code, double theta,
    double var_power, const VectorXd& lambda, Eigen::MatrixXd& beta, VectorXd& a0,
    VectorXd& kkt, VectorXd& dev, double tol, const VectorXd& pf,
    bool polish, int solver_code, int max_irls, int max_outer, int max_inner,
    double sigma_scale, double sigma_max, int glm_method, int first, int last,
    VectorXd& gap, std::vector<int>& polished, bool reuse = true,
    const GlmCertSwitches& sw = GlmCertSwitches(), std::vector<double>* work = nullptr) {
  // The switches of this call, installed for this thread (read on the main
  // thread by the caller), and the refinement counts returned as `work`.
  GlmCertScope scope(sw);
  struct WorkOut { GlmCertScope& s; std::vector<double>* w; ~WorkOut() { if (w) *w = s.work(); } } wout{scope, work};
  fglm::FamilyParams params; params.theta = theta; params.var_power = var_power;
  // Evaluations reused between the certificate's steps (glm_lasso_certificate.h,
  // GlmLassoPointEval); `reuse` comes from SSNAL_GLM_CERT_FAST, read by the
  // caller on the main thread.
  GlmLassoWorkspace ws;   // buffers kept across the points of this call
  LassoPenalty pen{};
  if (pf.size()) pen.pf = pf;
  const int nl = lambda.size();
  gap.resize(nl);
  polished.assign(nl, 0);
  if (last < 0 || last >= nl) last = nl - 1;
  // Dense designs without unpenalized columns: the gradients of a block of
  // points come from one matrix product, about five times faster than one
  // matrix-vector product per point.
  const bool blocked = is_dense_matrix_design<Design>::value && reuse && !glm_has_convex_domain(code) &&
      !(pf.size() && (pf.array() == 0.0).any());
  const int block = 16;
  std::vector<GlmLassoRefitPoint> pre;
  auto fill_block = [&](int from) {
    const int k = std::min(block, last - from + 1), n = A.rows();
    pre.assign(k, GlmLassoRefitPoint());
    MatrixXd R = MatrixXd::Zero(n, k);
    for (int c = 0; c < k; ++c) {
      GlmLassoRefitPoint& q = pre[c];
      const VectorXd xc = beta.col(from + c);
      if (!xc.allFinite() || !std::isfinite(a0(from + c))) continue;
      q.at.Ax = glm_cert_product(A, xc);
      q.at.e = glm_lasso_eval_ax(q.at.Ax, y, weights, offset, code, params, xc, a0(from + c));
      if (!q.at.e.valid) continue;
      q.er = q.at.e; q.ar = a0(from + c);
      VectorXd xr = xc;
      glm_lasso_refit_unpenalized(A, y, weights, offset, code, params, std::vector<int>(),
                                  xr, q.ar, &q.at.Ax, &q.er);
      if (!q.er.valid || !(q.er.loss <= q.at.e.loss + glm_loss_rounding(n) * std::abs(q.at.e.loss))) {
        q.ar = a0(from + c); q.er = q.at.e;
      }
      R.col(c) = q.er.u;
    }
    glm_block_scores(A, R, beta, lambda, pf, from, pre);
  };
  for (int j = 0; j < nl; ++j) {
    if (j < first || j > last) { gap(j) = NA_REAL; polished[j] = 0; continue; }
    // Each point's refinement allocates working matrices; the point's end
    // checks the allocator cache (alloc_release.h).
    AllocatorReleaseOnExit release_point;
    if (j % 10 == 0) check_interrupt();
    VectorXd xj = beta.col(j); double aj = a0(j);
    // Closed likelihood domains (binomial log, Poisson identity and square
    // root): the solution can lie on the boundary, where the dual point needs
    // the boundary normal that the domain ADMM carries; the gap built from the
    // likelihood gradient does not apply, and these fits keep the domain KKT
    // certificate alone (gap reported as NA).
    if (glm_has_convex_domain(code)) { gap(j) = NA_REAL; polished[j] = 0; continue; }
    // Re-solve by the path's own outer solver from the point, at a tighter
    // tolerance (glm_lasso_certify_point decides when and how tight).
    const double lam = lambda(j), lam_prev = j > 0 ? lambda(j - 1) : -1.0;
    GlmResolve resolve = [&](VectorXd& xr, double& ar, double& kr, double tol2) {
      GlmSolveResult r = glm_solve_one<LassoPenalty>(A, y, weights, offset, code, params,
          lam, xr, ar, 1.0, solver_code, tol2, max_irls, max_outer, max_inner,
          sigma_scale, sigma_max, glm_method, pen, lam_prev);
      if (!r.beta.allFinite() || !std::isfinite(r.a0)) return false;
      xr = r.beta; ar = r.a0;
      kr = r.kkt;   // the solver's own certificate (the domain one on closed domains)
      return std::isfinite(kr);
    };
    const GlmLassoRefitPoint* known = nullptr;
    if (blocked) {
      if ((j - first) % block == 0) fill_block(j);
      if (pre[(j - first) % block].at.valid()) known = &pre[(j - first) % block];
    }
    const GlmLassoPointCertificate c = glm_lasso_certify_point(A, y, weights, offset, code,
        params, lam, pen, tol, kkt(j), xj, aj, polish, resolve, reuse, &ws, known);
    gap(j) = c.relative_gap; polished[j] = c.polished;
    if (c.polished) { beta.col(j) = xj; a0(j) = aj; kkt(j) = c.kkt; dev(j) = c.deviance; }
  }
}

static GlmCertSwitches job_switches(bool c, bool p) {
  GlmCertSwitches w; w.curvature = c; w.pivot = p; return w;
}
static Rcpp::NumericVector work_to_R(const std::vector<double>& w) {
  Rcpp::NumericVector out(w.begin(), w.end());
  const std::vector<std::string> nm = glm_cert_work_names();
  if (out.size() == (R_xlen_t)nm.size()) out.attr("names") = Rcpp::wrap(nm);
  return out;
}
static Rcpp::LogicalVector polished_to_R(const std::vector<int>& polished) {
  Rcpp::LogicalVector pol(polished.size());
  for (std::size_t j = 0; j < polished.size(); ++j) pol[j] = polished[j] != 0;
  return pol;
}

// [[Rcpp::export]]
Rcpp::List glm_lasso_certify_cpp(const Eigen::Map<Eigen::MatrixXd> A, Eigen::VectorXd y,
    Eigen::VectorXd weights, Eigen::VectorXd offset, int code, double theta,
    double var_power, Eigen::VectorXd lambda, Eigen::MatrixXd beta, Eigen::VectorXd a0,
    Eigen::VectorXd kkt, Eigen::VectorXd dev, double tol,
    Rcpp::Nullable<Rcpp::NumericVector> pf = R_NilValue, bool polish = true,
    int solver_code = 0, int max_irls = 100, int max_outer = 200, int max_inner = 50,
    double sigma_scale = 1.5, double sigma_max = 1e6, int glm_method = 2,
    int first = 0, int last = -1) {
  const int nl = lambda.size();
  if (beta.cols() != nl || a0.size() != nl || kkt.size() != nl || dev.size() != nl ||
      beta.rows() != A.cols())
    Rcpp::stop("glm_lasso_certify: path dimensions do not match.");
  GlmLassoCertifyJob job;
  job.A = A.data(); job.n = A.rows(); job.p = A.cols();
  job.y = y; job.weights = weights; job.offset = offset; job.code = code;
  job.theta = theta; job.var_power = var_power; job.lambda = lambda; job.beta = beta;
  job.a0 = a0; job.kkt = kkt; job.dev = dev; job.tol = tol; job.pf = nullable_vector(pf);
  job.polish = polish; job.solver_code = solver_code; job.max_irls = max_irls;
  job.max_outer = max_outer; job.max_inner = max_inner; job.sigma_scale = sigma_scale;
  job.sigma_max = sigma_max; job.glm_method = glm_method; job.first = first; job.last = last;
  job.cert_reuse = glm_lasso_cert_reuse_enabled();
  { const GlmCertSwitches w = glm_cert_switches_from_env();
    job.sw_curvature = w.curvature; job.sw_pivot = w.pivot; }
  job.compute();
  return job.finish();
}

void sparsenal::GlmLassoCertifyJob::compute() {
  const DenseDesignMap Amat(A, n, p);   // read in place
  glm_lasso_certify_core(Amat, y, weights, offset, code, theta, var_power, lambda, beta, a0,
                         kkt, dev, tol, pf, polish, solver_code, max_irls, max_outer, max_inner,
                         sigma_scale, sigma_max, glm_method, first, last, gap, polished,
                         cert_reuse, job_switches(sw_curvature, sw_pivot), &work);
}

SEXP sparsenal::GlmLassoCertifyJob::finish() {
  return Rcpp::List::create(Rcpp::Named("beta") = beta, Rcpp::Named("a0") = a0,
      Rcpp::Named("kkt") = kkt, Rcpp::Named("dev") = dev, Rcpp::Named("gap") = gap,
      Rcpp::Named("polished") = polished_to_R(polished), Rcpp::Named("work") = work_to_R(work));
}

// [[Rcpp::export]]
Rcpp::List sparse_glm_lasso_certify_cpp(Eigen::Map<Eigen::SparseMatrix<double>> X,
    Eigen::VectorXd center, Eigen::VectorXd scale, Eigen::VectorXd y,
    Eigen::VectorXd weights, Eigen::VectorXd offset, int code, double theta,
    double var_power, Eigen::VectorXd lambda, Eigen::MatrixXd beta, Eigen::VectorXd a0,
    Eigen::VectorXd kkt, Eigen::VectorXd dev, double tol,
    Rcpp::Nullable<Rcpp::NumericVector> pf = R_NilValue, bool polish = true,
    int solver_code = 0, int max_irls = 100, int max_outer = 200, int max_inner = 50,
    double sigma_scale = 1.5, double sigma_max = 1e6, int glm_method = 2,
    int first = 0, int last = -1) {
  if (center.size()!=X.cols() || scale.size()!=X.cols() ||
      !center.allFinite() || !scale.allFinite() || (scale.array()<=0).any())
    Rcpp::stop("Invalid sparse design center or scale.");
  const SparseAffineDesign A(X, center, scale, 1.0);
  const int nl = lambda.size();
  if (beta.cols() != nl || a0.size() != nl || kkt.size() != nl || dev.size() != nl ||
      beta.rows() != A.cols())
    Rcpp::stop("glm_lasso_certify: path dimensions do not match.");
  VectorXd gap; std::vector<int> polished; std::vector<double> work;
  glm_lasso_certify_core(A, y, weights, offset, code, theta, var_power, lambda, beta, a0,
                         kkt, dev, tol, nullable_vector(pf), polish, solver_code, max_irls,
                         max_outer, max_inner, sigma_scale, sigma_max, glm_method,
                         first, last, gap, polished, glm_lasso_cert_reuse_enabled(),
                         glm_cert_switches_from_env(), &work);
  return Rcpp::List::create(Rcpp::Named("beta") = beta, Rcpp::Named("a0") = a0,
      Rcpp::Named("kkt") = kkt, Rcpp::Named("dev") = dev, Rcpp::Named("gap") = gap,
      Rcpp::Named("polished") = polished_to_R(polished), Rcpp::Named("work") = work_to_R(work));
}

// Sparse-design certificate as a CV job (inst/include/cv_jobs_sieve.h): the same
// core and arguments as sparse_glm_lasso_certify_cpp above, so a
// fold certified on a worker thread returns the serial result.
void sparsenal::SparseGlmLassoCertifyJob::compute() {
  glm_lasso_certify_core(A, y, weights, offset, code, theta, var_power, lambda, beta, a0,
                         kkt, dev, tol, pf, polish, solver_code, max_irls, max_outer, max_inner,
                         sigma_scale, sigma_max, glm_method, first, last, gap, polished,
                         cert_reuse, job_switches(sw_curvature, sw_pivot), &work);
}

SEXP sparsenal::SparseGlmLassoCertifyJob::finish() {
  return Rcpp::List::create(Rcpp::Named("beta") = beta, Rcpp::Named("a0") = a0,
      Rcpp::Named("kkt") = kkt, Rcpp::Named("dev") = dev, Rcpp::Named("gap") = gap,
      Rcpp::Named("polished") = polished_to_R(polished), Rcpp::Named("work") = work_to_R(work));
}
