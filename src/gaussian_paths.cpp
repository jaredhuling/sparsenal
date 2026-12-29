// [[Rcpp::depends(RcppEigen)]]
// Paths for the lasso, MCP, TWIN and spike-and-slab lasso with Gaussian loss.
#include "apple_products.h"
#include <RcppEigen.h>
#include "sparsenal_types.h"
#include "coordinate_paths.h"
#include "penalty_lasso.h"
#include "penalty_mcp.h"
#include "mcp_direct.h"
#include "penalty_ssl.h"
#include "ssl_theta.h"
#include "penalty_twin.h"
#include "ssnal_engine.h"
#include "adaptive_sieving.h"
#include "lasso_certificate.h"
#include "cv_jobs.h"
#include "sparse_design.h"
#include "glm_solve.h"
#include "gaussian_cd_path.h"
#include "adaptive_sieving_glm.h"
#include "lasso_block_path.h"
#include "cv_jobs_sieve.h"
#include "coordinate_block_path.h"
#include <cmath>
#include <cstdlib>

// ---- ssnal ---------------------------------------------------------------
using namespace sparsenal;

// [[Rcpp::export]]
Rcpp::List ssnal_solve_one_cpp(const Eigen::Map<Eigen::MatrixXd> A,
                               const Eigen::Map<Eigen::VectorXd> b,
                               double lambda,
                               Eigen::Map<Eigen::VectorXd> x_init,
                               Eigen::Map<Eigen::VectorXd> y_init,
                               double sigma, int solver_code, double tol,
                               int max_outer = 200, int max_inner = 50,
                               double sigma_scale = 1.5, double sigma_max = 1e6) {
  SsnalResult r = dense_design_map_enabled()
      ? ssnal_solve_one<LassoPenalty>(
            A, b, lambda, VectorXd(x_init), VectorXd(y_init), sigma, solver_code, tol,
            max_outer, max_inner, sigma_scale, sigma_max,
            nullptr, nullptr, 0.0, nullptr, LassoPenalty{})
      : ssnal_solve_one<LassoPenalty>(
            MatrixXd(A), b, lambda, VectorXd(x_init), VectorXd(y_init), sigma, solver_code, tol,
            max_outer, max_inner, sigma_scale, sigma_max,
            nullptr, nullptr, 0.0, nullptr, LassoPenalty{});
  return Rcpp::List::create(
      Rcpp::Named("x") = r.x, Rcpp::Named("y") = r.y,
      Rcpp::Named("iter") = r.iter, Rcpp::Named("kkt") = r.kkt,
      Rcpp::Named("converged") = r.converged, Rcpp::Named("sigma") = r.sigma);
}

// [[Rcpp::export]]
Rcpp::List ssnal_solve_path_cpp(const Eigen::Map<Eigen::MatrixXd> A,
                                const Eigen::Map<Eigen::VectorXd> b,
                                const Eigen::Map<Eigen::VectorXd> lambda,
                                double sigma_init, int solver_code, double tol,
                                int max_outer = 200, int max_inner = 50,
                                double sigma_scale = 1.5, double sigma_max = 1e6,
                                Rcpp::Nullable<Rcpp::NumericVector> pf = R_NilValue,
                                int dfmax = -1, int pmax = -1,
                                double fdev = 1e-5, double devmax = 0.999,
                                double nulldev = 0.0,
                                Rcpp::Nullable<Rcpp::NumericVector> x_init = R_NilValue) {
  LassoPathJob job;
  job.A = A.data(); job.n = A.rows(); job.p = A.cols();
  job.b = b; job.lambda = lambda;
  job.sigma_init = sigma_init; job.solver_code = solver_code; job.tol = tol;
  job.max_outer = max_outer; job.max_inner = max_inner; job.sigma_scale = sigma_scale;
  job.sigma_max = sigma_max; job.dfmax = dfmax; job.pmax = pmax; job.fdev = fdev;
  job.devmax = devmax; job.nulldev = nulldev;
  job.pf = nullable_vector(pf);
  // Optional primal start of the first lambda (see ssnal_solve_path).
  job.x0 = nullable_vector(x_init);
  job.gram_certificate = lasso_gram_certificate_enabled();
  if (x_init.isNotNull() && job.x0.size() != A.cols())
    Rcpp::stop("x_init must have one entry per column of A");
  job.compute();
  return job.finish();
}

void sparsenal::LassoPathJob::compute() {
  DiagnosticSession diagnostics(lambda.size());
  // The same Map type the exported entry receives, so the engine templates
  // instantiate exactly as before.
  const Eigen::Map<Eigen::MatrixXd> A(const_cast<double*>(this->A), n, p);
  LassoPenalty pen{};
  bool allow_wide = true;
  if (pf.size()) {
    pen.pf = pf;
    allow_wide = false;   // full-p pf requires the dense (non working-set) path
  }
  PathStop stop;
  stop.dfmax = dfmax; stop.pmax = pmax; stop.fdev = fdev; stop.devmax = devmax;
  stop.nulldev = nulldev;
  if (resume) stop = *resume;
  Eigen::MatrixXd gram;   // the engine's A'A when it formed one (polish reuse)
  Eigen::VectorXd atb;    // and A'b with it (Gram evaluation of the certificate)
  // The engine reads the mapped design in place; with map_design off it
  // receives a MatrixXd copy.
  SsnalPathResult<LassoPenalty> r = map_design
      ? ssnal_solve_path<LassoPenalty>(
            A, b, lambda, sigma_init, solver_code, tol, max_outer, max_inner,
            sigma_scale, sigma_max, pen, allow_wide, stop, &gram, x0.size() ? &x0 : nullptr, &atb)
      : ssnal_solve_path<LassoPenalty>(
            MatrixXd(A), b, lambda, sigma_init, solver_code, tol, max_outer, max_inner,
            sigma_scale, sigma_max, pen, allow_wide, stop, &gram, x0.size() ? &x0 : nullptr, &atb);
  const int nl = lambda.size();
  // Bound the post-hoc deviance/KKT pass by what the engine actually solved;
  // path truncation removes work here too.
  nfit = (r.nfit > 0) ? r.nfit : nl;
  dev.resize(nfit); kkt.resize(nfit); gap.resize(nfit);
  polished.assign(nfit, 0);
  via_gram.assign(nfit, 0);
  bool try_cg = true;
  FaceCache face_cache;    // factor of the refinement, repaired from point to point
  // With the engine's Gram matrix the certificate reads A'r = G x - A'b and
  // ||r||^2 = x'G x - 2 x'A'b + ||b||^2 instead of forming r (O(p nnz(x))
  // per point instead of two O(n p) passes), where that is accurate enough
  // (LassoGramData, lasso_certificate.h).
  LassoGramData gd;
  const bool have_gd = gram_certificate && gram.size() && atb.size() == p;
  if (have_gd) { gd.G = &gram; gd.Atb = &atb; gd.bb = b.squaredNorm(); }
  // Polish blocks kept across the points (work_buffer.h).
  LassoPolishWork polish_work;
  LassoPolishWork* pw = work_buffer_enabled() ? &polish_work : nullptr;
  for (int j = 0; j < nfit; ++j) {
    Eigen::VectorXd xj = r.beta.col(j), resid;
    // One evaluation serves the deviance (n ||A x - b||^2 on the
    // 1/sqrt(n)-scaled problem), the KKT map and the duality gap
    // (lasso_certificate.h); a point failing either test is polished by the
    // exact active-set method there.
    const LassoPointCertificate c = lasso_certify_point(A, b, lambda(j), pen, tol, xj, resid,
        true, gram.size() ? &gram : nullptr, &try_cg, &face_cache, have_gd ? &gd : nullptr, pw);
    if (c.polished) r.beta.col(j) = xj;
    dev(j) = n * c.rss;
    kkt(j) = c.kkt; gap(j) = c.relative_gap; polished[j] = c.polished;
    via_gram[j] = c.via_gram;
  }
  beta = r.beta.leftCols(nfit);
  iter.assign(r.iter.begin(), r.iter.begin() + nfit);
  sigma_next = r.sigma_next;
  points = std::move(diagnostics.points);
}

SEXP sparsenal::LassoPathJob::finish() {
  Rcpp::LogicalVector pol(nfit), vg(nfit);
  for (int j = 0; j < nfit; ++j) { pol[j] = polished[j] != 0; vg[j] = via_gram[j] != 0; }
  return Rcpp::List::create(Rcpp::Named("diagnostics") = diagnostics_to_R(points, nfit),
      Rcpp::Named("beta") = beta,
      Rcpp::Named("npasses") = Rcpp::wrap(iter),
      Rcpp::Named("deviance") = dev,
      Rcpp::Named("kkt") = kkt,
      Rcpp::Named("gap") = gap,
      Rcpp::Named("polished") = pol,
      Rcpp::Named("gram_certificate") = vg,
      Rcpp::Named("metric_contract") = "gaussian-rss",
      Rcpp::Named("nfit") = nfit,
      Rcpp::Named("sigma_next") = sigma_next);
}

// MCP (minimax concave penalty) Gaussian path. A clone of ssnal_solve_path_cpp
// taking an extra concavity parameter `gamma`: it instantiates MCPPenalty{gamma}
// and passes it as the `pen` instance to the SAME ssnal_solve_path engine
// (warm-start continuation down the lambda path is already inside the engine).
// MCP is non-convex; correctness is certified by objective + the relative-KKT
// residual returned here (never NA), not by coefficient agreement.
//
// The shared driver ramps sigma by 1.5 within a 0.35*gamma cap and imposes a
// 5000-update outer budget floor. This keeps the firm-threshold curvature away
// from its sigma=gamma singularity. These controls are shared by dense and
// sparse paths and recorded in fit_spec; they do not assert global optimality.
//
// The result List carries the same `beta`/`npasses` fields as the lasso path,
// plus a per-lambda relative `kkt` vector (the non-convex stationarity residual
// at the unit step) so the R layer can certify each solution.
// [[Rcpp::export]]
Rcpp::List ssnal_mcp_path_cpp(const Eigen::Map<Eigen::MatrixXd> A,
                              const Eigen::Map<Eigen::VectorXd> b,
                              const Eigen::Map<Eigen::VectorXd> lambda,
                              double gamma,
                              double sigma_init, int solver_code, double tol,
                              int max_outer = 200, int max_inner = 50,
                              double sigma_scale = 1.0, double sigma_max = 1e6,
    Rcpp::Nullable<Rcpp::NumericVector> pf = R_NilValue,
    Rcpp::Nullable<Rcpp::NumericVector> x_init = R_NilValue) {
  Eigen::MatrixXd design = A;
  return sparsenal::ssnal_mcp_path_impl(design, b, lambda, gamma, sigma_init, solver_code, tol, max_outer, max_inner, sigma_scale, sigma_max, sparsenal::penalty_factor_vector(pf), sparsenal::optional_vector(x_init));
}

// TWIN "two-mountains" non-convex Gaussian path (Dai & Huling). A clone of
// ssnal_mcp_path_cpp: instantiates TwinPenalty{variant, tau, jac_floor} and
// drives the SAME ssnal_solve_path engine (warm-start continuation down the
// lambda path lives inside the engine). variant selects twin.a (0), twin.b (1),
// twin.exp (2). Like MCP/SSL, TWIN is non-convex; correctness is certified by
// objective + the relative-KKT residual returned here (never NA), not by
// coefficient agreement.
//
// SIGMA POLICY (the load-bearing difference from the convex lasso path). We ramp
// sigma (sigma_scale = 1.5) toward a MODERATE cap of 1.0 and give the outer loop
// a generous budget. Crucially there is NO hard sigma cap tied to tau (unlike
// MCP's sigma < gamma or SSL's curvature cap): the TWIN prox is a GLOBAL argmin
// found by comparing the loss L at a small set of region-wise stationary
// candidates, and an inadmissible region (e.g. the parabola candidate when
// tau^2 <= 2t, i.e. large sigma*lambda) simply DROPS OUT of the argmin -- it
// contributes no candidate rather than breaking positive-definiteness. So the
// prox stays well-defined at any sigma and a hard cap is unnecessary; the
// jac_floor > 0 PD-surrogate (twin.exp) likewise keeps the inner Newton block PD
// at any sigma. We clamp sigma_max to 1.0 purely as a convergence-speed /
// stability choice (mirroring SSL): a cold, redescending non-convex prox does
// not tolerate too large a first sigma, and the moderate cap is fast on wide
// designs while stable on cold starts.
//
// The result List carries the same beta/npasses/kkt fields as the MCP path.
// [[Rcpp::export]]
Rcpp::List ssnal_twin_path_cpp(const Eigen::Map<Eigen::MatrixXd> A,
                               const Eigen::Map<Eigen::VectorXd> b,
                               const Eigen::Map<Eigen::VectorXd> lambda,
                               int variant, double tau, double jac_floor,
                               double sigma_init, int solver_code, double tol,
                               int max_outer = 200, int max_inner = 50,
                               double sigma_scale = 1.5, double sigma_max = 1e6,
    Rcpp::Nullable<Rcpp::NumericVector> pf = R_NilValue) {
  Eigen::MatrixXd design = A;
  return sparsenal::ssnal_twin_path_impl(design, b, lambda, variant, tau, jac_floor, sigma_init, solver_code, tol, max_outer, max_inner, sigma_scale, sigma_max, sparsenal::penalty_factor_vector(pf));
}

// Spike-and-slab lasso (SSL) Gaussian path (Rockova & George 2018, "dynamic
// posterior exploration"). UNLIKE the lasso/MCP, SSL is NOT a single-lambda
// path: it fixes the slab rate lambda1 and CONTINUES along a lambda0 LADDER
// (the spike rate), warm-started rung to rung. At each rung an outer loop
// alternates a SSNAL beta-solve with conditional theta maximization until both
// converge. theta may be held FIXED (theta_fixed != 0 => the SSLASSO
// "separable" prior) or estimated under a Beta(2, 2) hyperprior (the
// "adaptive" prior).
//
// DESIGN/OBJECTIVE CONVENTION (load-bearing for the SSLASSO gate). SSLASSO
// minimizes  1/2 ||yc - Xc beta||^2 + sum_j pen_SSL(beta_j)  on the CENTERED
// (NOT unit-variance-scaled) design, where pen_SSL = -log[(1-theta)psi0 +
// theta psi1]. We instead feed this driver the STANDARDIZED design A = Xs
// (column norm^2 = n) and b = yc, so the engine minimizes
//   1/2 ||yc - Xs beta_std||^2 + pen_SSL(beta_std),     beta_std = beta * sd_j,
// which equals  n * ssl_obj  with ssl_obj = (1/n)[1/2 RSS + pen_SSL] -- the
// objective SSLASSO actually minimizes (verified numerically: SSLASSO's fitted
// beta is a local min of ssl_obj, and objA = n*ssl_obj to machine precision on
// a general correlated non-unit-variance design). The overall 1/n factor does
// not move the minimizer, so the unstandardized R layer scores BOTH solvers'
// betas under one identical ssl_obj and the additive log-mixture constant
// cancels. NOTE A is NOT divided by sqrt(n) here (the lasso/MCP convention),
// precisely so the penalty weight relative to the RSS matches SSLASSO.
//
// SIGMA-CURVATURE CAP (the SSL analogue of MCP's sigma < gamma). The SSL prox
// Jacobian is 1/(1 + sigma*lambdastar'(z)) with lambdastar'(z) =
// -(l0-l1)^2 pstar(1-pstar) in [-(l0-l1)^2/4, 0]. It goes NEGATIVE (breaking
// the inner Newton block M = diag(1/(sigma vj)) + G[J,J], which assumes vj > 0)
// unless sigma < 4/(l0-l1)^2. We cap sigma_max at frac * 4/(l0-l1)^2 (frac =
// 0.5) PER RUNG; the cap SHRINKS as lambda0 grows along the ladder. Like MCP we
// also force a gentle sigma_scale and a generous max_outer floor -- large
// lambda0 has a tiny sigma cap, so the proximal-point iteration converges
// slowly and needs the budget (the SSL analogue of the MCP wide-problem stall).
//
// Returns: beta (p x n_rung), per-rung relative-KKT (non-convex stationarity,
// never NA), per-rung npasses, and the final theta vector (one per rung).
// [[Rcpp::export]]
Rcpp::List ssnal_ssl_path_cpp(const Eigen::Map<Eigen::MatrixXd> A,
                              const Eigen::Map<Eigen::VectorXd> b,
                              const Eigen::Map<Eigen::VectorXd> lambda0,
                              double lambda1, double theta_init,
                              double theta_fixed, double pen_scale,
                              double sigma_init, int solver_code, double tol,
                              int max_outer = 5000, int max_inner = 50,
                              double sigma_scale = 1.0, double sigma_max = 1e6,
                              int max_theta_iter = 50,
                              double sigma_frac = 0.5, double jac_floor = 1e-3,
    Rcpp::Nullable<Rcpp::NumericVector> pf = R_NilValue) {
  Eigen::MatrixXd design = A;
  return sparsenal::ssnal_ssl_path_impl(design, b, lambda0, lambda1, theta_init, theta_fixed, pen_scale, sigma_init, solver_code, tol, max_outer, max_inner, sigma_scale, sigma_max, max_theta_iter, sigma_frac, jac_floor, sparsenal::penalty_factor_vector(pf));
}

// ssnal_sieve_path_cpp (adaptive sieving, dense Gaussian lasso) lives in
// below with its CV thread job.

// Test hook: the exact one-dimensional MCP coordinate minimizer used by MCP
// coordinate descent (argmin_b d b^2/2 - g b + MCP(|b|; l, gamma)).
// [[Rcpp::export]]
double mcp_coordinate_min_cpp(double g, double d, double l, double gamma) {
  return sparsenal::mcp_coordinate_min(g, d, l, gamma);
}

// ---- sparse_coordinate_ssnal ---------------------------------------------
// [[Rcpp::export]]
Rcpp::List sparse_ssnal_mcp_path_cpp(Eigen::Map<Eigen::SparseMatrix<double>> X, Eigen::VectorXd center, Eigen::VectorXd scale,
                              const Eigen::Map<Eigen::VectorXd> b,
                              const Eigen::Map<Eigen::VectorXd> lambda,
                              double gamma,
                              double sigma_init, int solver_code, double tol,
                              int max_outer = 200, int max_inner = 50,
                              double sigma_scale = 1.0, double sigma_max = 1e6,
    Rcpp::Nullable<Rcpp::NumericVector> row_scale = R_NilValue,
    Rcpp::Nullable<Rcpp::NumericVector> pf = R_NilValue,
    Rcpp::Nullable<Rcpp::NumericVector> x_init = R_NilValue) {
  if (center.size()!=X.cols() || scale.size()!=X.cols() || !center.allFinite() || !scale.allFinite() || (scale.array()<=0).any()) Rcpp::stop("Invalid sparse design center or scale.");
  sparsenal::SparseAffineDesign design(X,center,scale,sparsenal::gaussian_row_scale(X.rows(), row_scale));
  return sparsenal::ssnal_mcp_path_impl(design, b, lambda, gamma, sigma_init, solver_code, tol, max_outer, max_inner, sigma_scale, sigma_max, sparsenal::penalty_factor_vector(pf), sparsenal::optional_vector(x_init));
}

// [[Rcpp::export]]
Rcpp::List sparse_ssnal_ssl_path_cpp(Eigen::Map<Eigen::SparseMatrix<double>> X, Eigen::VectorXd center, Eigen::VectorXd scale,
                              const Eigen::Map<Eigen::VectorXd> b,
                              const Eigen::Map<Eigen::VectorXd> lambda0,
                              double lambda1, double theta_init,
                              double theta_fixed, double pen_scale,
                              double sigma_init, int solver_code, double tol,
                              int max_outer = 5000, int max_inner = 50,
                              double sigma_scale = 1.0, double sigma_max = 1e6,
                              int max_theta_iter = 50,
                              double sigma_frac = 0.5, double jac_floor = 1e-3,
    Rcpp::Nullable<Rcpp::NumericVector> row_scale = R_NilValue,
    Rcpp::Nullable<Rcpp::NumericVector> pf = R_NilValue) {
  if (center.size()!=X.cols() || scale.size()!=X.cols() || !center.allFinite() || !scale.allFinite() || (scale.array()<=0).any()) Rcpp::stop("Invalid sparse design center or scale.");
  sparsenal::SparseAffineDesign design(X,center,scale,sparsenal::gaussian_row_scale(X.rows(), row_scale));
  return sparsenal::ssnal_ssl_path_impl(design, b, lambda0, lambda1, theta_init, theta_fixed, pen_scale, sigma_init, solver_code, tol, max_outer, max_inner, sigma_scale, sigma_max, max_theta_iter, sigma_frac, jac_floor, sparsenal::penalty_factor_vector(pf));
}

// [[Rcpp::export]]
Rcpp::List sparse_ssnal_twin_path_cpp(Eigen::Map<Eigen::SparseMatrix<double>> X, Eigen::VectorXd center, Eigen::VectorXd scale,
                               const Eigen::Map<Eigen::VectorXd> b,
                               const Eigen::Map<Eigen::VectorXd> lambda,
                               int variant, double tau, double jac_floor,
                               double sigma_init, int solver_code, double tol,
                               int max_outer = 200, int max_inner = 50,
                               double sigma_scale = 1.5, double sigma_max = 1e6,
    Rcpp::Nullable<Rcpp::NumericVector> row_scale = R_NilValue,
    Rcpp::Nullable<Rcpp::NumericVector> pf = R_NilValue) {
  if (center.size()!=X.cols() || scale.size()!=X.cols() || !center.allFinite() || !scale.allFinite() || (scale.array()<=0).any()) Rcpp::stop("Invalid sparse design center or scale.");
  sparsenal::SparseAffineDesign design(X,center,scale,sparsenal::gaussian_row_scale(X.rows(), row_scale));
  return sparsenal::ssnal_twin_path_impl(design, b, lambda, variant, tau, jac_floor, sigma_init, solver_code, tol, max_outer, max_inner, sigma_scale, sigma_max, sparsenal::penalty_factor_vector(pf));
}

// ---- sparse_lasso --------------------------------------------------------
using namespace sparsenal;

// [[Rcpp::export]]
Rcpp::List sparse_standardize_cpp(Eigen::Map<Eigen::SparseMatrix<double>> X, Eigen::VectorXd w,
                              bool standardize) {
  const int n = X.rows(), p = X.cols();
  if (w.size()!=n || !w.allFinite() || (w.array()<0).any() || !(w.sum()>0))
    Rcpp::stop("Invalid sparse standardization weights.");
  VectorXd center(p), scale = VectorXd::Ones(p);
  const double W = w.sum();
  const int positive = (w.array() > 0.0).count();
  for (int j = 0; j < p; ++j) {
    // Include implicit zeros when deciding whether a predictor is
    // constant on the observations that carry positive weight. Rounding
    // the weighted mean of a constant can manufacture a tiny positive sd.
    double sum = 0.0, first = 0.0;
    int observed = 0;
    bool constant = true;
    for (Eigen::Map<Eigen::SparseMatrix<double>>::InnerIterator it(X, j); it; ++it) {
      const double wi = w(it.row());
      sum += wi * it.value();
      if (wi > 0.0) {
        if (observed++ == 0) first = it.value();
        else if (it.value() != first) constant = false;
      }
    }
    if (constant && (first == 0.0 || observed == positive)) {
      center(j) = first;
      continue;
    }
    center(j) = sum / W;
    if (standardize) {
      double ss = 0.0, stored_weight = 0.0;
      for (Eigen::Map<Eigen::SparseMatrix<double>>::InnerIterator it(X, j); it; ++it) {
        double v = it.value() - center(j);
        ss += w(it.row()) * v * v; stored_weight += w(it.row());
      }
      double missing = observed == positive ? 0.0 : std::max(0.0, W - stored_weight);
      double sd = std::sqrt((ss + missing * center(j) * center(j)) / W);
      if (sd > 0.0) scale(j) = sd;
    }
  }
  return Rcpp::List::create(Rcpp::Named("center")=center, Rcpp::Named("scale")=scale);
}

// Gaussian lasso on a sparse design. Both entries run through
// SparseLassoPathJob (inst/include/cv_jobs_sieve.h) so that CV folds can solve
// them on worker threads with the serial result (src/utilities.cpp).
// [[Rcpp::export]]
Rcpp::List sparse_ssnal_solve_path_cpp(SEXP X,
                                const Eigen::Map<Eigen::VectorXd> b,
                                const Eigen::Map<Eigen::VectorXd> lambda,
                                double sigma_init, int solver_code, double tol,
                                Eigen::VectorXd center, Eigen::VectorXd scale,
                                int max_outer = 200, int max_inner = 50,
                                double sigma_scale = 1.5, double sigma_max = 1e6,
                                Rcpp::Nullable<Rcpp::NumericVector> pf = R_NilValue,
                                int dfmax = -1, int pmax = -1,
                                double fdev = 1e-5, double devmax = 0.999,
                                double nulldev = 0.0, bool allow_cd = false,
                                int cd_max_sweeps = 10000,
    Rcpp::Nullable<Rcpp::NumericVector> row_scale = R_NilValue,
                                bool cd_budget_growth = true, bool active_path = false) {
  SparseLassoPathJob job;
  job.A = sparse_job_design(X, center, scale, true, row_scale.isNull() ? R_NilValue : row_scale.get());
  job.b = b; job.lambda = lambda; job.sieve = false;
  job.sigma_init = sigma_init; job.solver_code = solver_code; job.tol = tol;
  job.max_outer = max_outer; job.max_inner = max_inner; job.sigma_scale = sigma_scale;
  job.sigma_max = sigma_max; job.pf = nullable_vector(pf);
  job.dfmax = dfmax; job.pmax = pmax; job.fdev = fdev; job.devmax = devmax; job.nulldev = nulldev;
  job.allow_cd = allow_cd; job.cd_max_sweeps = cd_max_sweeps; job.cd_budget_growth = cd_budget_growth; job.active_path = active_path;
  job.covariance_cd = covariance_cd_requested();
  job.compute();
  return job.finish();
}

// Adaptive sieving on the sparse design. With allow_cd (the R default route) the
// certified residual coordinate-descent path is tried
// first, exactly as in sparse_ssnal_solve_path_cpp; a rejected attempt falls
// back to adaptive sieving.
// [[Rcpp::export]]
Rcpp::List sparse_ssnal_sieve_path_cpp(SEXP X,
                                const Eigen::Map<Eigen::VectorXd> b,
                                const Eigen::Map<Eigen::VectorXd> lambda,
                                double sigma_init, int solver_code, double tol,
                                Eigen::VectorXd center, Eigen::VectorXd scale,
                                int max_outer = 200, int max_inner = 50,
                                double sigma_scale = 1.5, double sigma_max = 1e6,
                                Rcpp::Nullable<Rcpp::NumericMatrix> warm_beta = R_NilValue,
                                int dfmax = -1, int pmax = -1,
                                double fdev = 1e-5, double devmax = 0.999,
                                double nulldev = 0.0,
    Rcpp::Nullable<Rcpp::NumericVector> row_scale = R_NilValue,
                                bool allow_cd = false, int cd_max_sweeps = 10000,
                                bool cd_budget_growth = true, bool active_path = false) {
  SparseLassoPathJob job;
  job.A = sparse_job_design(X, center, scale, true, row_scale.isNull() ? R_NilValue : row_scale.get());
  job.b = b; job.lambda = lambda; job.sieve = true;
  job.sigma_init = sigma_init; job.solver_code = solver_code; job.tol = tol;
  job.max_outer = max_outer; job.max_inner = max_inner; job.sigma_scale = sigma_scale;
  job.sigma_max = sigma_max;
  if (warm_beta.isNotNull())
    job.warm_beta = Eigen::MatrixXd(Rcpp::as<Eigen::Map<Eigen::MatrixXd>>(warm_beta.get()));
  job.dfmax = dfmax; job.pmax = pmax; job.fdev = fdev; job.devmax = devmax; job.nulldev = nulldev;
  job.allow_cd = allow_cd; job.cd_max_sweeps = cd_max_sweeps; job.cd_budget_growth = cd_budget_growth; job.active_path = active_path;
  job.covariance_cd = covariance_cd_requested();
  job.compute();
  return job.finish();
}

// The path by the active-set solver of lasso_block_path.h, and by coordinate
// descent where that is estimated to be cheaper. Returns true when `out`
// holds the complete path, and otherwise the points that were solved.
//
// Estimated cost of one point in nanoseconds, from timings on independent
// sparse columns (n and p from 500 to 20,000, 0.2 to 20 percent stored):
//   active-set solver, working set of size w:    2 w^2 + 0.004 w^3 (1 + w / 4000)
//   one sweep, df nonzero, nnz stored entries:   110 df + 0.75 nnz
// Coordinate descent needs few sweeps when the selected columns are nearly
// orthogonal, and there it is the faster of the two for large supports. The
// number of sweeps is not known in advance. It is taken to be 15 until a
// stretch of the path has been solved by coordinate descent. A stretch ends when
// a point needs more sweeps than the active-set solver would cost, and
// coordinate descent is then tried again only if the break-even number of
// sweeps has become twice as large.
bool sparsenal::SparseLassoPathJob::active_set_path(GaussianCdPath& out, const PathStop& rule) {
  const int p = A.cols();
  const SparseAffineColumns columns(A);
  const VectorXd atb = A.transpose_product(b), norm = columns.norms();
  auto entries = [&](int j) { const int c = A.columns[j]; return double(A.raw->outerIndexPtr()[c + 1] - A.raw->outerIndexPtr()[c]); };
  auto even = [](double w, double nnz) { return (2 * w * w + 0.004 * w * w * w * (1 + w / 4000)) / (110 * w + 0.75 * nnz + 1); };
  bool cd = allow_cd && !covariance_cd;
  if (pf.size()) cd = cd && !(pf.array() == 0.0).any();
  double expected = 15;
  // Beyond this size the cross-products and their factor take more than 2 GB,
  // and only coordinate descent is used, with this limit on the sweeps.
  const double largest = 9000, sweeps_beyond = 20000;
  auto limit = [&](double df, double nnz) { return df > largest ? sweeps_beyond : even(df, nnz); };
  auto leave = [&](const std::vector<int>& work) {
    const double w = (double)work.size();
    if (w > largest) return true;
    if (!cd || w < 200) return false;
    double nnz = 0; for (int j : work) nnz += entries(j);
    return 1.3 * expected < even(w, nnz);
  };
  out.beta.resize(p, nl); out.deviance.resize(nl); out.checks.init(nl); out.sweeps.assign(nl, 0);
  out.stop_after = rule; out.seen.assign(p, 0);
  LassoPenalty pen{}; if (pf.size()) pen.pf = pf;
  int k = 0;
  VectorXd x = VectorXd::Zero(p);
  while (k < nl) {
    const VectorXd rest = lambda.tail(nl - k);
    int m = 0; bool stopped = false;
    {
      LassoPathStart start; start.x = x; start.lambda = k ? lambda(k - 1) : lambda(0); start.seen = out.seen;
      LassoBlockPath r = lasso_block_path(columns, b, atb, norm, rest, tol, out.stop_after, A.rows(), 8, 0.95, 0.3,
                                          nullptr, pf, k ? &start : nullptr, leave);
      m = r.nfit; stopped = r.stopped;
      for (int j = 0; j < m; ++j) {
        DiagnosticPoint point(k + j);
        diag_algorithm(Algorithm::signed_newton); diag_work(Work::signed_newton_steps, r.systems[j]); diag_work(Work::signed_newton_accepted);
        out.sweeps[k + j] = r.systems[j];
      }
      if (m) {
        out.beta.middleCols(k, m) = r.beta.leftCols(m); out.deviance.segment(k, m) = A.rows() * r.rss.head(m);
        out.checks.kkt.segment(k, m) = r.kkt.head(m); out.checks.gap.segment(k, m) = r.gap.head(m);
        out.seen = r.seen; k += m; x = out.beta.col(k - 1); out.nfit = k;
      }
      if (stopped || k == nl) return true;
      double df = 0, nnz = 0;
      for (int j = 0; j < p; ++j) if (x(j) != 0.0) { ++df; nnz += entries(j); }
      if (!m || !cd || df == 0) return false;
      if (r.working <= largest && 1.3 * expected >= even(std::max(df, (double)r.working), nnz)) return false;
    }
    GaussianCdStart start; start.x = x; start.lambda = lambda(k - 1); start.seen = out.seen; start.limit = limit;
    std::vector<DiagnosticRecord> records;
    GaussianCdPath c;
    {
      DiagnosticSession session(nl - k);
      c = gaussian_cd_path(A, b, lambda.tail(nl - k), pen, tol, out.stop_after, cd_max_sweeps, true, 0, &start);
      records = std::move(session.points);
    }
    m = c.nfit;
    if (diagnostic_session) for (int j = 0; j < (int)records.size() && k + j < nl; ++j) {
      DiagnosticRecord& to = diagnostic_session->points[k + j];
      for (std::size_t w = 0; w < to.work.size(); ++w) to.work[w] += records[j].work[w];
      if (j < m) to.algorithms |= records[j].algorithms;
    }
    if (m) {
      out.beta.middleCols(k, m) = c.beta.leftCols(m); out.deviance.segment(k, m) = c.deviance.head(m);
      out.checks.kkt.segment(k, m) = c.checks.kkt.head(m); out.checks.gap.segment(k, m) = c.checks.gap.head(m);
      for (int j = 0; j < m; ++j) out.sweeps[k + j] = c.sweeps[j];
      out.seen = c.seen; out.stop_after = c.stop_after; k += m; x = out.beta.col(k - 1); out.nfit = k;
    }
    if (c.certified) return true;
    double df = 0, nnz = 0;
    for (int j = 0; j < p; ++j) if (x(j) != 0.0) { ++df; nnz += entries(j); }
    if (df > largest) return false;
    expected = 2 * even(df, nnz);
  }
  return true;
}

void sparsenal::SparseLassoPathJob::compute() {
  nl = lambda.size();
  DiagnosticSession diagnostics(nl);
  LassoPenalty pen{};
  bool allow_wide = true;
  if (pf.size()) {
    pen.pf = pf;
    allow_wide = false;   // full-p pf requires the dense (non working-set) path
  }
  PathStop stop;
  stop.dfmax = dfmax; stop.pmax = pmax; stop.fdev = fdev; stop.devmax = devmax;
  stop.nulldev = nulldev;
  // The trial budget is for residual CD. A forced covariance experiment
  // rebuilds its lazy Gram at every lambda and cannot use this cost policy.
  GaussianCdPath cd_prefix;  // local to this worker, released before finish()
  int solved = 0;            // points returned by the active-set path below
  if (active_path && solver_code == 0 && !warm_beta.size() && active_set_path(cd_prefix, stop)) {
    keep = solved = cd_prefix.nfit; beta = cd_prefix.beta.leftCols(keep);
    iter.assign(cd_prefix.sweeps.begin(), cd_prefix.sweeps.begin() + keep);
    dev = cd_prefix.deviance.head(keep); kkt = cd_prefix.checks.kkt.head(keep); gap = cd_prefix.checks.gap.head(keep);
    polished.assign(keep, 0); solver_converged.assign(keep, 1); reason.assign(keep, "converged");
    points = std::move(diagnostics.points);
    return;
  }
  solved = cd_prefix.nfit;
  cd_attempted = !solved && allow_cd && solver_code==0 && gaussian_cd_storage_eligible(A) &&
    !covariance_cd;
  if (cd_attempted) {
    // Fixed allowance: p where CD was tried before (p <= 2n), n / 4 on the
    // wide sieve branch (gaussian_cd_path.h).
    const int fixed = sieve ? std::max(3, static_cast<int>(A.rows()) / 4) : static_cast<int>(A.cols());
    cd_prefix = gaussian_cd_path(A, b, lambda, pen, tol, stop, cd_max_sweeps, cd_budget_growth, fixed);
    GaussianCdPath& cd = cd_prefix;
    cd_path_sweep_budget = cd.sweep_budget; cd_path_sweeps = cd.total_sweeps;
    cd_path_points_attempted = cd.points_attempted;
    cd_path_work = cd.work; cd_path_fallback_work = cd.fallback_work;
    if (cd.certified) {
      keep = cd.nfit;
      // Coordinate descent certifies by the stationarity residual; the gap
      // test (and the polish of a point failing it) is applied here, by the
      // same certificate as the SSNAL routes (lasso_certificate.h).
      dev = cd.deviance.head(keep); kkt.resize(keep); gap.resize(keep);
      polished.assign(keep, 0);
      // Polish blocks kept across the points (work_buffer.h).
      LassoPolishWork polish_work;
      LassoPolishWork* pw = work_buffer_enabled() ? &polish_work : nullptr;
      for (int j = 0; j < keep; ++j) {
        if (cd.checks.passed(j, tol)) {
          kkt(j) = cd.checks.kkt(j); gap(j) = cd.checks.gap(j);
          continue;
        }
        Eigen::VectorXd xj = cd.beta.col(j), resid;
        const LassoPointCertificate c = lasso_certify_point(A, b, lambda(j), pen, tol, xj, resid,
            true, nullptr, nullptr, nullptr, nullptr, pw);
        if (c.polished) { cd.beta.col(j) = xj; dev(j) = A.rows() * resid.squaredNorm(); }
        kkt(j) = c.kkt; gap(j) = c.relative_gap; polished[j] = c.polished;
      }
      beta = cd.beta.leftCols(keep);
      iter.assign(cd.sweeps.begin(), cd.sweeps.begin() + keep);
      cd_accepted = true;
      points = std::move(diagnostics.points);
      return;
    }
  }
  // A rejected CD path keeps its certified points (not under the off
  // switch): the fallback solves the remaining lambdas, starting from the last
  // certified CD point, with the path-stop state carried over. The fallback
  // counts ever-active coefficients over its own points only, so its pmax
  // rule can fire later than over the whole path, never earlier; the R
  // caller re-reads the stop rules on the returned path and trims it there
  // (.refined_path_stop), as it does on every route.
  int K = 0;
  Eigen::MatrixXd pre_beta; Eigen::VectorXd pre_dev, x_start; std::vector<int> pre_iter;
  double lam_prev0 = -1.0;
  if (solved || (cd_attempted && cd_budget_growth && cd_prefix.nfit > 0)) {
    K = cd_prefix.nfit;
    pre_beta = cd_prefix.beta.leftCols(K); pre_dev = cd_prefix.deviance.head(K);
    pre_iter.assign(cd_prefix.sweeps.begin(), cd_prefix.sweeps.begin() + K);
    stop = cd_prefix.stop_after; x_start = cd_prefix.beta.col(K - 1); lam_prev0 = lambda(K - 1);
    if (!solved) cd_points_kept = K;
  }
  GaussianChecks prefix = std::move(cd_prefix.checks), tail;
  cd_prefix = GaussianCdPath();
  const int nt = nl - K;
  const Eigen::VectorXd lam_t = lambda.tail(nt);
  // The remaining points are recorded in their own diagnostics session and
  // copied to their path positions afterwards.
  std::unique_ptr<DiagnosticSession> tail_session;
  if (K > 0) tail_session = std::make_unique<DiagnosticSession>(nt);
  Eigen::MatrixXd tbeta, gram;   // gram: the engine's A'A when it formed one (polish reuse)
  Eigen::VectorXd tdev; std::vector<int> titer, tconv; std::vector<std::string> treason;
  int tkeep = 0;
  if (!sieve) {
    SsnalPathResult<LassoPenalty> r = ssnal_solve_path<LassoPenalty>(
        A, b, lam_t, sigma_init, solver_code, tol, max_outer, max_inner,
        sigma_scale, sigma_max, pen, allow_wide, stop, &gram, K > 0 ? &x_start : nullptr);
    // Bound the post-hoc deviance/KKT pass by what the engine actually solved;
    // path truncation removes work here too.
    tkeep = (r.nfit > 0) ? r.nfit : nt;
    tbeta = r.beta.leftCols(tkeep);
    titer.assign(r.iter.begin(), r.iter.begin() + tkeep);
  } else {
    LassoSievePolicyT<SparseAffineDesign> pol{A, b};
    PathResult r = as_solve_path(pol, lam_t, sigma_init, solver_code,
        tol, max_outer, max_inner, sigma_scale, sigma_max,
        K > 0 ? Eigen::MatrixXd() : warm_beta, stop, K > 0 ? &x_start : nullptr, lam_prev0, &tail);
    tkeep = (r.nfit > 0) ? r.nfit : nt;
    tbeta = r.beta.leftCols(tkeep); tdev = r.dev.head(tkeep);
    titer.assign(r.iter.begin(), r.iter.begin() + tkeep);
    tconv.assign(r.solver_converged.begin(), r.solver_converged.begin() + tkeep);
    treason.assign(r.solver_termination_reason.begin(), r.solver_termination_reason.begin() + tkeep);
  }
  if (tail_session) {
    for (int i = 0; i < nt; ++i) {
      DiagnosticRecord& to = diagnostics.points[K + i];
      const DiagnosticRecord& from = tail_session->points[i];
      for (std::size_t w = 0; w < to.work.size(); ++w) to.work[w] += from.work[w];
      to.algorithms |= from.algorithms;
    }
    tail_session.reset();
  }
  keep = K + tkeep;
  const int n = A.rows();
  beta.resize(A.cols(), keep);
  if (K > 0) beta.leftCols(K) = pre_beta;
  beta.rightCols(tkeep) = tbeta;
  iter = pre_iter; iter.insert(iter.end(), titer.begin(), titer.end());
  dev.resize(keep); kkt.resize(keep); gap.resize(keep);
  polished.assign(keep, 0);
  bool try_cg = true;
  FaceCache face_cache;    // factor of the refinement, repaired from point to point
  // Polish blocks kept across the points (work_buffer.h).
  LassoPolishWork polish_work;
  LassoPolishWork* pw = work_buffer_enabled() ? &polish_work : nullptr;
  for (int j = 0; j < keep; ++j) {
    const GaussianChecks& checked = j < K ? prefix : tail;
    const int index = j < K ? j : j - K;
    if (checked.passed(index, tol)) {
      kkt(j) = checked.kkt(index); gap(j) = checked.gap(index);
      dev(j) = j < K ? pre_dev(index) : tdev(index);
      continue;
    }
    Eigen::VectorXd xj = beta.col(j), resid;
    // Deviance, KKT map and duality gap from one residual; failing points are
    // polished (lasso_certificate.h), and a replaced point gets its own
    // deviance. The CD points and the sieve points are certified exactly as
    // on their own routes; the SSNAL points reuse its Gram for the polish.
    if (j < K || sieve) {
      const LassoPointCertificate c = lasso_certify_point(A, b, lambda(j), pen, tol, xj, resid,
          true, nullptr, nullptr, nullptr, nullptr, pw);
      if (c.polished) beta.col(j) = xj;
      dev(j) = (j < K) ? pre_dev(j) : tdev(j - K);
      if (c.polished) dev(j) = n * resid.squaredNorm();
      kkt(j) = c.kkt; gap(j) = c.relative_gap; polished[j] = c.polished;
      // A small stationarity residual may leave an appreciable gap
      // when columns are nearly identical. Retry only failed sieve
      // points at tighter tolerance, then check the original problem.
      if (sieve && j>=K && (cd_attempted || solved) && cd_budget_growth &&
          max_outer==200 && max_inner==50 && tol>=1e-10 &&
          !(kkt(j)<=tol && gap(j)<=tol)) {
        DiagnosticSession retry(1);
        LassoSievePolicyT<SparseAffineDesign> pol{A,b};
        auto r=as_solve_path(pol,lambda.segment(j,1),sigma_init,solver_code,
            tol*.01,max_outer,max_inner,sigma_scale,sigma_max,
            Eigen::MatrixXd(),PathStop(),&xj,lambda(j));
        auto& rec=diagnostics.points[j];
        for (size_t i=0;i<rec.work.size();++i) rec.work[i]+=retry.points[0].work[i];
        rec.algorithms|=retry.points[0].algorithms;
        rec.work[static_cast<size_t>(Work::original_problem_polish)]++;
        iter[j]+=r.iter[0];
        Eigen::VectorXd candidate=r.beta.col(0), rr;
        const auto check=lasso_certify_point(A,b,lambda(j),pen,tol,candidate,rr,true);
        if (check.kkt<=tol && check.relative_gap<=tol) {
          kkt(j)=check.kkt; gap(j)=check.relative_gap;
          beta.col(j)=candidate; dev(j)=n*rr.squaredNorm(); polished[j]=1;
          tconv[j-K]=r.solver_converged[0];
          treason[j-K]=r.solver_termination_reason[0];
        }
      }
    } else {
      const LassoPointCertificate c = lasso_certify_point(A, b, lambda(j), pen, tol, xj, resid,
          true, gram.size() ? &gram : nullptr, &try_cg, &face_cache, nullptr, pw);
      if (c.polished) beta.col(j) = xj;
      dev(j) = n * resid.squaredNorm();
      kkt(j) = c.kkt; gap(j) = c.relative_gap; polished[j] = c.polished;
    }
  }
  if (sieve) {
    solver_converged.assign(K, 1); reason.assign(K, "converged");
    solver_converged.insert(solver_converged.end(), tconv.begin(), tconv.end());
    reason.insert(reason.end(), treason.begin(), treason.end());
  }
  points = std::move(diagnostics.points);
}

SEXP sparsenal::SparseLassoPathJob::finish() {
  Rcpp::LogicalVector pol(keep);
  for (int j = 0; j < keep; ++j) pol[j] = polished[j] != 0;
  Rcpp::List out = Rcpp::List::create(Rcpp::Named("diagnostics") = diagnostics_to_R(points, keep),
      Rcpp::Named("beta") = beta,
      Rcpp::Named("npasses") = Rcpp::wrap(iter),
      Rcpp::Named("deviance") = dev,
      Rcpp::Named("kkt") = kkt,
      Rcpp::Named("gap") = gap,
      Rcpp::Named("polished") = pol,
      Rcpp::Named("metric_contract") = "gaussian-rss");
  if (sieve && !cd_accepted) {
    Rcpp::LogicalVector sc(keep);
    for (int j = 0; j < keep; ++j)
      sc[j] = solver_converged[j] < 0 ? NA_LOGICAL : solver_converged[j];
    out["solver_converged"] = sc;
    out["solver_termination_reason"] = Rcpp::wrap(reason);
  }
  if (cd_attempted || !sieve) {
    out["cd_attempted"] = cd_attempted;
    out["cd_accepted"] = cd_accepted;
    out["cd_path_sweep_budget"] = cd_path_sweep_budget;
    out["cd_path_sweeps"] = cd_path_sweeps;
    out["cd_path_points_attempted"] = cd_path_points_attempted;
    out["cd_path_work"] = cd_path_work;
    out["cd_path_fallback_work"] = cd_path_fallback_work;
    out["cd_points_kept"] = cd_points_kept;
  }
  if (!cd_accepted && (cd_attempted || !sieve))
    out["attempted_diagnostics"] = cd_attempted ? Rcpp::wrap(diagnostics_to_R(points, nl)) : R_NilValue;
  out["nfit"] = keep;
  return out;
}

// [[Rcpp::export]]
Rcpp::List sparse_glm_solve_path_cpp(Eigen::Map<Eigen::SparseMatrix<double>> X,
                              Eigen::VectorXd y,
                              Eigen::VectorXd weights,
                              Eigen::VectorXd offset,
                              int code, double theta, double var_power,
                              Eigen::VectorXd lambda,
                              double sigma_init, int solver_code, double tol,
                                Eigen::VectorXd center, Eigen::VectorXd scale,
                              int max_irls, int max_outer, int max_inner,
                              double sigma_scale, double sigma_max,
                              int glm_method, double a0_init = 0.0,
                              Rcpp::Nullable<Rcpp::NumericVector> pf = R_NilValue,
                              int dfmax = -1, int pmax = -1,
                              double fdev = 1e-5, double devmax = 0.999,
                              double nulldev = 0.0,
                              bool return_loss_dual = false) {
  if (center.size()!=X.cols() || scale.size()!=X.cols() ||
      !center.allFinite() || !scale.allFinite() || (scale.array()<=0).any())
    Rcpp::stop("Invalid sparse design center or scale.");
  SparseAffineDesign A(X,center,scale,1.0);

  sparsenal::DiagnosticSession diagnostics(lambda.size());
  fglm::FamilyParams params; params.theta = theta; params.var_power = var_power;
  const int p = A.cols(), nl = lambda.size();
  const SparseAffineDesign& Amat = A;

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
  GlmNewtonRoute<SparseAffineDesign> newton(glm_method == 2 && tol > 0.0 && pen.pf.allFinite(), Amat, y, weights,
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

// Sparse-design GLM lasso adaptive sieving; runs through SparseGlmSievePathJob
// (inst/include/cv_jobs_sieve.h) so CV folds can solve it on worker threads.
// [[Rcpp::export]]
Rcpp::List sparse_glm_sieve_path_cpp(SEXP X,
                              Eigen::VectorXd y,
                              Eigen::VectorXd weights,
                              Eigen::VectorXd offset,
                              int code, double theta, double var_power,
                              Eigen::VectorXd lambda,
                              double sigma_init, int solver_code, double tol,
                                Eigen::VectorXd center, Eigen::VectorXd scale,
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
  SparseGlmSievePathJob job;
  job.A = sparse_job_design(X, center, scale, false);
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

void sparsenal::SparseGlmSievePathJob::compute() {
  DiagnosticSession diagnostics(lambda.size());
  fglm::FamilyParams params; params.theta = theta; params.var_power = var_power;
  const SparseAffineDesign& Amat = A;
  GlmLassoSievePolicyT<SparseAffineDesign> pol(Amat, y, weights, offset, code, params);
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
  GlmPathResult r = glm_as_solve_path(pol, Amat, y, weights, offset, code,
      params, VectorXd(lambda), sigma_init, solver_code, tol, max_irls,
      max_outer, max_inner, sigma_scale, sigma_max, glm_method, warm_beta, a0_init,
      stop, resume);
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

SEXP sparsenal::SparseGlmSievePathJob::finish() {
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

// ---- sieve_jobs ----------------------------------------------------------
// Gaussian lasso adaptive sieving on a dense design, split into the parse /
// compute / finish steps of a CV thread job (inst/include/cv_jobs_sieve.h,
// src/utilities.cpp). Unchanged in its
// arithmetic.

using namespace sparsenal;

// Adaptive Sieving (AS) lasso path. Same arg list / defaults / return shape as
// ssnal_solve_path_cpp so the R caller is symmetric; solves each lambda on a
// growing working set, certified exact against the full problem via a KKT
// recheck. Reproduces ssnal_solve_path_cpp to ~1e-6.
// [[Rcpp::export]]
Rcpp::List ssnal_sieve_path_cpp(const Eigen::Map<Eigen::MatrixXd> A,
                                const Eigen::Map<Eigen::VectorXd> b,
                                const Eigen::Map<Eigen::VectorXd> lambda,
                                double sigma_init, int solver_code, double tol,
                                int max_outer = 200, int max_inner = 50,
                                double sigma_scale = 1.5, double sigma_max = 1e6,
                                Rcpp::Nullable<Rcpp::NumericMatrix> warm_beta = R_NilValue,
                                int dfmax = -1, int pmax = -1,
                                double fdev = 1e-5, double devmax = 0.999,
                                double nulldev = 0.0) {
  LassoSievePathJob job;
  job.A = A.data(); job.n = A.rows(); job.p = A.cols();
  job.b = b; job.lambda = lambda;
  job.sigma_init = sigma_init; job.solver_code = solver_code; job.tol = tol;
  job.max_outer = max_outer; job.max_inner = max_inner; job.sigma_scale = sigma_scale;
  job.sigma_max = sigma_max; job.dfmax = dfmax; job.pmax = pmax; job.fdev = fdev;
  job.devmax = devmax; job.nulldev = nulldev;
  if (warm_beta.isNotNull())
    job.warm_beta = Eigen::MatrixXd(Rcpp::as<Eigen::Map<Eigen::MatrixXd>>(warm_beta.get()));
  job.compute();
  return job.finish();
}

void sparsenal::LassoSievePathJob::compute() {
  DiagnosticSession diagnostics(lambda.size());
  // The design is read in place: the caller keeps it alive (the R
  // matrix of the exported entry, or the arguments the CV batch holds).
  // With map_design off the policy owns a copy.
  const DenseDesignMap Am(A, n, p);
  PathStop stop;
  stop.dfmax = dfmax; stop.pmax = pmax; stop.fdev = fdev; stop.devmax = devmax;
  stop.nulldev = nulldev;
  if (resume) stop = *resume;
  GaussianChecks checks;
  auto solve = [&](auto& pol) {
    return as_solve_path(pol, lambda, sigma_init, solver_code,
        tol, max_outer, max_inner, sigma_scale, sigma_max, warm_beta, stop,
        x0.size() ? &x0 : nullptr, lambda_prev, &checks);
  };
  PathResult r;
  if (map_design) { LassoSievePolicyMap pol{Am, b}; r = solve(pol); }
  else { LassoSievePolicy pol{MatrixXd(Am), b}; r = solve(pol); }
  const int nl = lambda.size();
  keep = (r.nfit > 0) ? r.nfit : nl;
  solver_converged.assign(r.solver_converged.begin(), r.solver_converged.begin() + keep);
  reason.assign(r.solver_termination_reason.begin(), r.solver_termination_reason.begin() + keep);
  LassoPenalty pen{};
  gap.resize(keep); kkt.resize(keep); dev = r.dev.head(keep);
  polished.assign(keep, 0);
  // Polish blocks kept across the points (work_buffer.h).
  LassoPolishWork polish_work;
  LassoPolishWork* pw = work_buffer_enabled() ? &polish_work : nullptr;
  for (int j = 0; j < keep; ++j) {
    if (checks.passed(j, tol)) {
      kkt(j) = checks.kkt(j); gap(j) = checks.gap(j);
      continue;
    }
    Eigen::VectorXd xj = r.beta.col(j), resid;
    // KKT map and duality gap from one residual; failing points are polished
    // (lasso_certificate.h), and a replaced point gets its own deviance.
    const LassoPointCertificate c = lasso_certify_point(Am, b, lambda(j), pen, tol, xj, resid,
        true, nullptr, nullptr, nullptr, nullptr, pw);
    if (c.polished) { r.beta.col(j) = xj; dev(j) = n * resid.squaredNorm(); }
    kkt(j) = c.kkt; gap(j) = c.relative_gap; polished[j] = c.polished;
  }
  beta = r.beta.leftCols(keep);
  iter.assign(r.iter.begin(), r.iter.begin() + keep);
  points = std::move(diagnostics.points);
}

SEXP sparsenal::LassoSievePathJob::finish() {
  Rcpp::LogicalVector pol(keep), sc(keep);
  for (int j = 0; j < keep; ++j) {
    pol[j] = polished[j] != 0;
    sc[j] = solver_converged[j] < 0 ? NA_LOGICAL : solver_converged[j];
  }
  return Rcpp::List::create(Rcpp::Named("diagnostics") = diagnostics_to_R(points, keep),
      Rcpp::Named("beta") = beta,
      Rcpp::Named("npasses") = Rcpp::wrap(iter),
      Rcpp::Named("deviance") = dev,
      Rcpp::Named("kkt") = kkt,
      Rcpp::Named("gap") = gap,
      Rcpp::Named("polished") = pol,
      Rcpp::Named("solver_converged") = sc,
      Rcpp::Named("solver_termination_reason") = Rcpp::wrap(reason),
      Rcpp::Named("nfit") = keep);
}

// ---- lasso_block_path ----------------------------------------------------
// Gaussian lasso path on a dense design read in place (lasso_block_path.h).

using namespace sparsenal;

// Centers, scales and cross-products with the response of the standardized
// design, in one pass over x. y: one entry per row of x used. weights: NULL
// or one weight per row used (sum equal to their number). rows: NULL or the
// 1-based rows used. The result has ok = FALSE when a mean is large relative
// to the spread of its column, so that products with x would lose accuracy
// when the mean is subtracted; the caller then standardizes a copy.
// [[Rcpp::export(.lasso_design_cpp)]]
Rcpp::List lasso_design_cpp(const Eigen::Map<Eigen::MatrixXd> x, const Eigen::Map<Eigen::VectorXd> y,
                            Rcpp::Nullable<Rcpp::NumericVector> weights, bool standardize, SEXP rows) {
  const Eigen::Index n = x.rows(), p = x.cols(), used = y.size();
  const double root = std::sqrt((double)used);
  Eigen::VectorXd w, row, full = Eigen::VectorXd::Zero(n);
  Eigen::VectorXd wu = Eigen::VectorXd::Ones(used);
  const bool weighted = weights.isNotNull(), sub = !Rf_isNull(rows);
  if (weighted) { wu = nullable_vector(weights); if (wu.size() != used) Rcpp::stop("lasso_design: one weight per row is required."); }
  const double total = wu.sum(), ybar = weighted ? wu.dot(y) / total : y.sum() / (double)used;
  if (sub) {
    const Rcpp::IntegerVector r(rows);
    if (r.size() != used) Rcpp::stop("lasso_design: one response per row is required.");
    w = Eigen::VectorXd::Zero(n);
    for (Eigen::Index i = 0; i < used; ++i) {
      if (r[i] == NA_INTEGER || r[i] < 1 || r[i] > n) Rcpp::stop("lasso_design: row index out of range.");
      if (w(r[i] - 1) != 0.0) return Rcpp::List::create(Rcpp::Named("ok") = false);     // repeated row
      w(r[i] - 1) = wu(i); full(r[i] - 1) = y(i) - ybar;
    }
  } else {
    if (used != n) Rcpp::stop("lasso_design: one response per row is required.");
    if (weighted) w = wu;
    full = y.array() - ybar;
  }
  const bool plain = !w.size();
  if (!plain) row = w.cwiseSqrt();
  Eigen::VectorXd b = full / root;
  if (!plain) b = b.cwiseProduct(row);
  const Eigen::VectorXd rb = plain ? b : Eigen::VectorXd(b.cwiseProduct(row));
  const double rs = rb.sum();
  Eigen::Index first = 0;
  if (!plain) while (first < n && w(first) == 0.0) ++first;
  Rcpp::NumericVector center(p), scale(p), atb(p);
  bool ok = first < n;
  for (Eigen::Index j = 0; j < p && ok; ++j) {
    const auto xj = x.col(j);
    double c = plain ? xj.sum() / total : xj.dot(w) / total;
    double s = std::sqrt((plain ? (xj.array() - c).square().sum() : ((xj.array() - c).square() * w.array()).sum()) / total);
    if (!std::isfinite(c) || !std::isfinite(s)) { ok = false; break; }
    if (s <= 1e-4 * std::abs(c)) {
      Eigen::Index i = first + 1;
      while (i < n && ((!plain && w(i) == 0.0) || xj(i) == xj(first))) ++i;
      if (i < n || std::abs(c) > 1e4) { ok = false; break; }
      c = xj(first); s = 0;
    }
    center[j] = c; scale[j] = standardize && s > 0 ? s : 1.0;
    atb[j] = s > 0 ? (xj.dot(rb) - c * rs) / (scale[j] * root) : 0.0;
  }
  if (!ok) return Rcpp::List::create(Rcpp::Named("ok") = false);
  return Rcpp::List::create(Rcpp::Named("ok") = true, Rcpp::Named("center") = center, Rcpp::Named("scale") = scale,
    Rcpp::Named("atb") = atb, Rcpp::Named("b") = b, Rcpp::Named("ybar") = ybar,
    Rcpp::Named("row") = plain ? R_NilValue : Rcpp::wrap(row), Rcpp::Named("used") = (int)used);
}

// [[Rcpp::export]]
Rcpp::List lasso_design_path_cpp(const Eigen::Map<Eigen::MatrixXd> x, const Eigen::Map<Eigen::VectorXd> b,
                                 const Eigen::Map<Eigen::VectorXd> atb, const Eigen::Map<Eigen::VectorXd> center,
                                 const Eigen::Map<Eigen::VectorXd> scale, SEXP row, int used,
                                 const Eigen::Map<Eigen::VectorXd> lambda, double tol, double sigma_max,
                                 int dfmax, int pmax, double fdev, double devmax, double nulldev,
                                 SEXP cross = R_NilValue, SEXP pf = R_NilValue) {
  LassoDesignPathJob job;
  job.set_cross(cross);
  job.x = x.data(); job.n = x.rows(); job.p = x.cols();
  job.b = b; job.atb = atb; job.center = center; job.scale = scale; job.row = nullable_vector(row); job.pf = nullable_vector(pf); job.used = used;
  job.lambda = lambda; job.tol = tol; job.sigma_max = sigma_max;
  job.dfmax = dfmax; job.pmax = pmax; job.fdev = fdev; job.devmax = devmax; job.nulldev = nulldev;
  job.check();
  job.compute();
  return job.finish();
}

// MCP (variant < 0) and TWIN paths on the same design (coordinate_block_path.h).
// [[Rcpp::export]]
Rcpp::List coordinate_design_path_cpp(const Eigen::Map<Eigen::MatrixXd> x, const Eigen::Map<Eigen::VectorXd> b,
                                      const Eigen::Map<Eigen::VectorXd> atb, const Eigen::Map<Eigen::VectorXd> center,
                                      const Eigen::Map<Eigen::VectorXd> scale, SEXP row, int used,
                                      const Eigen::Map<Eigen::VectorXd> lambda, double gamma, int variant, double tau,
                                      double tol, double fdev, double devmax, double nulldev, bool standardized,
                                      SEXP pf = R_NilValue, int dfmax = -1, int pmax = -1) {
  const int n = x.rows(), p = x.cols();
  const Eigen::VectorXd rw = nullable_vector(row), cost = nullable_vector(pf), bv = b, sv = atb;
  if (bv.size() != n || sv.size() != p || center.size() != p || scale.size() != p || (rw.size() && rw.size() != n) ||
      (cost.size() && cost.size() != p)) Rcpp::stop("coordinate_design_path: dimensions do not match.");
  const ScaledColumns A{x.data(), n, p, center.data(), scale.data(), std::sqrt((double)used), rw.size() ? rw.data() : nullptr};
  const Eigen::VectorXd norm = A.norms(standardized);
  const TwinPenalty twin{variant, tau, 1e-3};
  PathStop stop; stop.dfmax = dfmax; stop.pmax = pmax; stop.fdev = fdev; stop.devmax = devmax; stop.nulldev = nulldev;
  DiagnosticSession diagnostics(lambda.size());
  CoordinateBlockSolver solver(A, bv, sv, norm, standardized, gamma, variant < 0 ? nullptr : &twin, cost, tol);
  CoordinateBlockPath r = solver.path(lambda, stop, used);
  const int m = r.nfit;
  r.beta.conservativeResize(p, m); r.sweeps.resize(m);
  return Rcpp::List::create(Rcpp::Named("diagnostics") = diagnostics.to_R(m), Rcpp::Named("beta") = r.beta,
      Rcpp::Named("npasses") = Rcpp::wrap(r.sweeps), Rcpp::Named("kkt") = Eigen::VectorXd(r.kkt.head(m)),
      Rcpp::Named("local_gap") = Eigen::VectorXd(r.gap.head(m)), Rcpp::Named("polished") = Rcpp::LogicalVector(m),
      Rcpp::Named("deviance") = Eigen::VectorXd((double)used * r.rss.head(m)), Rcpp::Named("metric_contract") = "gaussian-rss",
      Rcpp::Named("nfit") = m, Rcpp::Named("working") = r.working, Rcpp::Named("full_passes") = r.passes);
}

// Weighted means and cross-products about them, sum_i w_i (x_i - m)(x_i - m)',
// for all rows. The folds of a cross-validation subtract their held-out rows.
// [[Rcpp::export(.lasso_cross_cpp)]]
Rcpp::List lasso_cross_cpp(const Eigen::Map<Eigen::MatrixXd> x, Rcpp::Nullable<Rcpp::NumericVector> weights) {
  const Eigen::Index n = x.rows(), p = x.cols();
  Eigen::VectorXd w = Eigen::VectorXd::Ones(n);
  if (weights.isNotNull()) { w = nullable_vector(weights); if (w.size() != n) Rcpp::stop("lasso_cross: one weight per row is required."); }
  Eigen::VectorXd mean(p);
  for (Eigen::Index j = 0; j < p; ++j) mean(j) = x.col(j).dot(w) / w.sum();
  Rcpp::NumericMatrix out(p, p); Eigen::Map<Eigen::MatrixXd> C(out.begin(), p, p);
  const Eigen::VectorXd root = w.cwiseSqrt();
  Eigen::MatrixXd B;
  for (Eigen::Index i = 0; i < n; i += 512) {
    Rcpp::checkUserInterrupt();
    const Eigen::Index m = std::min<Eigen::Index>(512, n - i);
    B = root.segment(i, m).asDiagonal() * (x.middleRows(i, m).rowwise() - mean.transpose());
    sparsenal::add_gram(C, B.transpose());
  }
  return Rcpp::List::create(Rcpp::Named("mean") = mean,
                            Rcpp::Named("cross") = out, Rcpp::Named("weights") = w);
}

void sparsenal::LassoDesignPathJob::set_cross(SEXP a) {
  if (Rf_isNull(a)) return;
  const Rcpp::List l(a);
  cross_mean = Rcpp::as<Eigen::VectorXd>(l["mean"]); cross_weights = Rcpp::as<Eigen::VectorXd>(l["weights"]);
  SEXP C = l["cross"];
  if (!Rf_isReal(C) || !Rf_isMatrix(C)) Rcpp::stop("lasso_design_path: the cross-products must be a double matrix.");
  if (Rf_nrows(C) != cross_mean.size() || Rf_ncols(C) != cross_mean.size()) Rcpp::stop("lasso_design_path: dimensions do not match.");
  cross = REAL(C);
}

// A'A for the rows used, from the cross-products of all rows. False when the
// rows used are a small part of the sum for some predictor, so that the
// subtraction would lose accuracy, or when their weights differ.
bool sparsenal::LassoDesignPathJob::fold_gram(MatrixXd& G) const {
  if (!cross || cross_mean.size() != p || cross_weights.size() != n) return false;
  std::vector<int> out; double total = 0, ratio = 0;
  for (int i = 0; i < n; ++i) {
    const double q = row.size() ? row(i) * row(i) : 1.0, w = cross_weights(i);
    if (q == 0.0) { if (w != 0.0) out.push_back(i); continue; }
    if (!(w > 0)) return false;
    if (total == 0) ratio = q / w; else if (std::abs(q / w - ratio) > 1e-10 * ratio) return false;
    total += w;
  }
  if (!(total > 0)) return false;
  Eigen::Map<const Eigen::MatrixXd> C(cross, p, p); Eigen::Map<const Eigen::MatrixXd> X(x, n, p);
  G = C;
  Eigen::MatrixXd B;
  for (std::size_t i = 0; i < out.size(); i += 512) {
    const int m = (int)std::min<std::size_t>(512, out.size() - i);
    B.resize(m, p);
    for (int j = 0; j < p; ++j) for (int k = 0; k < m; ++k) B(k, j) = X(out[i + k], j) - cross_mean(j);
    for (int k = 0; k < m; ++k) B.row(k) *= std::sqrt(cross_weights(out[i + k]));
    sparsenal::add_gram(G, B.transpose(), -1.0);
  }
  const Eigen::VectorXd d = std::sqrt(total) * (center - cross_mean);
  for (int j = 0; j < p; ++j) if (C(j, j) > 0 && !(G(j, j) - d(j) * d(j) > 1e-6 * C(j, j))) return false;
  sparsenal::add_gram(G, d, -1.0);
  const Eigen::VectorXd s = 1.0 / (scale.array() * std::sqrt(total));
  for (int j = 0; j < p; ++j) for (int i = j; i < p; ++i) G(j, i) = G(i, j) *= s(i) * s(j);
  return G.allFinite();
}

void sparsenal::LassoDesignPathJob::check() const {
  if (b.size() != n || atb.size() != p || center.size() != p || scale.size() != p || (row.size() && row.size() != n) || (pf.size() && pf.size() != p))
    Rcpp::stop("lasso_design_path: dimensions do not match.");
}

void sparsenal::LassoDesignPathJob::compute() {
  const int nl = lambda.size(); const double root = std::sqrt((double)used);
  ScaledColumns A{x, n, p, center.data(), scale.data(), root, row.size() ? row.data() : nullptr};
  const Eigen::VectorXd norm = A.norms(standardized());
  PathStop stop;
  stop.dfmax = dfmax; stop.pmax = pmax; stop.fdev = fdev; stop.devmax = devmax; stop.nulldev = nulldev;
  {
    DiagnosticSession diagnostics(nl);
    Eigen::MatrixXd G;
    const bool known = fold_gram(G);
    LassoBlockPath r = lasso_block_path(A, b, atb, norm, lambda, tol, stop, used, 8, 0.95, 0.3, known ? &G : nullptr, pf);
    nfit = r.nfit;
    for (int j = 0; j < nfit; ++j) {
      DiagnosticPoint point(j);
      diag_algorithm(Algorithm::signed_newton); diag_work(Work::signed_newton_steps, r.systems[j]); diag_work(Work::signed_newton_accepted);
    }
    points = std::move(diagnostics.points);
    beta.swap(r.beta); iter = r.systems; dev = used * r.rss; kkt = r.kkt; gap = r.gap;
    polished.assign(nl, 0); converged.assign(nl, 1); reason.assign(nl, "converged");
    if (r.stopped || nfit == nl) { trim(); return; }
  }
  // The remaining points on a standardized copy of the rows used, from the
  // last accepted solution.
  Eigen::MatrixXd D(used, p); Eigen::VectorXd bu(used);
  {
    std::vector<int> keep; keep.reserve(used);
    // Rows of weight zero that were passed by the caller contribute nothing.
    for (int i = 0; i < n; ++i) if (!row.size() || row(i) != 0.0) keep.push_back(i);
    D.setZero(); bu.setZero();
    Eigen::VectorXd a(n);
    for (int j = 0; j < p; ++j) { A.column(j, a.data()); for (int i = 0; i < (int)keep.size(); ++i) D(i, j) = a(keep[i]); }
    for (int i = 0; i < (int)keep.size(); ++i) bu(i) = b(keep[i]);
  }
  auto run = [&](auto& tail) {
    tail.A = D.data(); tail.n = used; tail.p = p; tail.b = bu; tail.lambda = lambda.tail(nl - nfit);
    tail.sigma_init = 1; tail.tol = tol; tail.sigma_max = sigma_max;
    tail.dfmax = dfmax; tail.pmax = pmax; tail.fdev = fdev; tail.devmax = devmax; tail.nulldev = nulldev;
    if (nfit) { tail.x0 = beta.col(nfit - 1); tail.resume = &stop; tail.lambda_prev = lambda(nfit - 1); }
    tail.compute();
  };
  auto join = [&](auto& tail, int m) {
    for (int k = 0; k < m; ++k) {
      const int j = nfit + k;
      beta.col(j) = tail.beta.col(k); iter[j] = tail.iter[k]; dev(j) = tail.dev(k); kkt(j) = tail.kkt(k); gap(j) = tail.gap(k);
      polished[j] = tail.polished[k];
      if (k < (int)tail.points.size()) points[j] = tail.points[k];
    }
  };
  if (p > 2 * used && !pf.size()) {
    LassoSievePathJob tail; run(tail); join(tail, tail.keep);
    for (int k = 0; k < tail.keep; ++k) { converged[nfit + k] = tail.solver_converged[k]; reason[nfit + k] = tail.reason[k]; }
    nfit += tail.keep;
  } else {
    LassoPathJob tail; tail.gram_certificate = gram_certificate; tail.pf = pf; run(tail); join(tail, tail.nfit);
    for (int k = 0; k < tail.nfit; ++k) {
      const bool good = tail.kkt(k) <= tol && tail.gap(k) <= tol;
      converged[nfit + k] = good; reason[nfit + k] = good ? "converged" : "certificate_not_reached";
    }
    nfit += tail.nfit;
  }
  trim();
}

void sparsenal::LassoDesignPathJob::trim() {
  beta.conservativeResize(p, nfit); iter.resize(nfit);
  dev.conservativeResize(nfit); kkt.conservativeResize(nfit); gap.conservativeResize(nfit);
}

SEXP sparsenal::LassoDesignPathJob::finish() {
  Rcpp::LogicalVector pol(nfit), sc(nfit);
  for (int j = 0; j < nfit; ++j) { pol[j] = polished[j] != 0; sc[j] = converged[j] < 0 ? NA_LOGICAL : converged[j]; }
  reason.resize(nfit);
  return Rcpp::List::create(Rcpp::Named("diagnostics") = diagnostics_to_R(points, nfit),
      Rcpp::Named("beta") = beta, Rcpp::Named("npasses") = Rcpp::wrap(iter), Rcpp::Named("deviance") = dev,
      Rcpp::Named("kkt") = kkt, Rcpp::Named("gap") = gap, Rcpp::Named("polished") = pol,
      Rcpp::Named("solver_converged") = sc, Rcpp::Named("solver_termination_reason") = Rcpp::wrap(reason),
      Rcpp::Named("metric_contract") = "gaussian-rss", Rcpp::Named("nfit") = nfit);
}
