// [[Rcpp::depends(RcppEigen)]]
// Paths for the group penalties.
#define SPARSENAL_DEFINE_GROUP
#include "apple_products.h"
#include <RcppEigen.h>
#include "ssnal_engine_sgl.h"
#include "adaptive_sieving_sgl.h"
#include "gaussian_group_bcd.h"
#include "lasso_certificate.h"
#include "sparse_design.h"
#include "glm_sgl_solve.h"
#include "glm_group_mcp.h"
#include "glm_group_newton.h"

// ---- ssnal_sgl -----------------------------------------------------------
using namespace Rcpp;

// Gaussian sparse-group-lasso SSNAL path. Returns beta (p x nlambda), lambda,
// per-lambda relative-KKT residual, and outer-ALM iteration counts.
// group_id: length-p 0-based contiguous group ids. weights: length-#groups.
// [[Rcpp::export]]
List ssnal_sgl_path_cpp(const Eigen::Map<Eigen::MatrixXd> A,
                        const Eigen::Map<Eigen::VectorXd> b,
                        Eigen::VectorXd lambda,
                        const Eigen::Map<Eigen::VectorXi> group_id,
                        const Eigen::Map<Eigen::VectorXd> weights,
                        double alpha, double sigma0, double tol,
                        int max_outer, int max_inner,
                        double sigma_max = 1e6,
                        Rcpp::Nullable<Rcpp::IntegerVector> colmap_r = R_NilValue,
                        Rcpp::Nullable<Rcpp::NumericVector> x_init = R_NilValue) {
  sparsenal::DiagnosticSession diagnostics(lambda.size());
  Eigen::VectorXi gid = group_id;
  Eigen::VectorXd w = weights;
  // Optional primal start of the first lambda (ssnal_sgl_solve_path).
  Eigen::VectorXd x0;
  if (x_init.isNotNull()) {
    Rcpp::NumericVector xv(x_init);
    x0 = Eigen::Map<Eigen::VectorXd>(xv.begin(), xv.size());
  }
  // Optional expanded->physical column map (overlapping group lasso reduction).
  // When supplied, the engine operates over the logical [0,P) latent space while
  // the physical design A stays n x p_orig; default-null => non-overlap path.
  Eigen::VectorXi cm;
  const Eigen::VectorXi* cmptr = nullptr;
  if (colmap_r.isNotNull()) {
    cm = Rcpp::as<Eigen::VectorXi>(colmap_r.get());
    cmptr = &cm;
  }
  auto res = sparsenal::ssnal_sgl_solve_path(A, b, lambda, gid, w, alpha,
                                             sigma0, tol, max_outer, max_inner,
                                             sigma_max, cmptr, x0.size() ? &x0 : nullptr);
  const int p = cmptr ? (int)cm.size() : (int)A.cols();
  const int nl = (int)res.size();
  Eigen::MatrixXd Beta(p, nl);
  Eigen::VectorXd kkt(nl); Eigen::VectorXi iters(nl);
  for (int j = 0; j < nl; ++j) {
    sparsenal::DiagnosticPoint diagnostic_point(j);
    Beta.col(j) = res[j].beta; kkt(j) = res[j].kkt; iters(j) = res[j].outer;
  }
  return List::create(Rcpp::Named("diagnostics") = diagnostics.to_R(nl), _["beta"] = Beta, _["lambda"] = lambda,
                      _["kkt"] = kkt, _["iter"] = iters);
}

// Adaptive-Sieving Gaussian SGL path. Same args/return shape as
// ssnal_sgl_path_cpp + an optional warm_beta (p x nlambda; inert default).
// The AS atom is a GROUP: each lambda is solved on a small working set of active
// groups and certified exact against the full problem via the group-norm KKT,
// growing the set until clean -> reproduces ssnal_sgl_path_cpp.
// [[Rcpp::export]]
List ssnal_sgl_sieve_path_cpp(const Eigen::Map<Eigen::MatrixXd> A,
                              const Eigen::Map<Eigen::VectorXd> b,
                              Eigen::VectorXd lambda,
                              const Eigen::Map<Eigen::VectorXi> group_id,
                              const Eigen::Map<Eigen::VectorXd> weights,
                              double alpha, double sigma0, double tol,
                              int max_outer, int max_inner,
                              double sigma_max = 1e6,
                              Rcpp::Nullable<Rcpp::NumericMatrix> warm_beta = R_NilValue,
                              Rcpp::Nullable<Rcpp::IntegerVector> colmap_r = R_NilValue) {
  sparsenal::DiagnosticSession diagnostics(lambda.size());
  Eigen::VectorXi gid = group_id;
  Eigen::VectorXd w = weights;
  // Optional expanded->physical column map (overlapping group lasso reduction).
  // Null => non-overlap AS (byte-for-byte unchanged); A stays PHYSICAL.
  Eigen::VectorXi cm;
  const Eigen::VectorXi* cmptr = nullptr;
  if (colmap_r.isNotNull()) {
    cm = Rcpp::as<Eigen::VectorXi>(colmap_r.get());
    cmptr = &cm;
  }
  sparsenal::GroupSglSievePolicy pol(Eigen::MatrixXd(A), Eigen::VectorXd(b),
                                     gid, w, alpha, cmptr);
  Eigen::MatrixXd wb = warm_beta.isNotNull()
      ? Eigen::MatrixXd(Rcpp::as<Eigen::Map<Eigen::MatrixXd>>(warm_beta.get()))
      : Eigen::MatrixXd();
  Eigen::VectorXd kkt;
  sparsenal::PathResult r = sparsenal::sgl_as_solve_path(
      pol, lambda, sigma0, tol, max_outer, max_inner, sigma_max, wb, kkt);
  const int nl = (int)lambda.size();
  Eigen::VectorXi iters(nl);
  for (int j = 0; j < nl; ++j) iters(j) = r.iter[j];
  return List::create(Rcpp::Named("diagnostics") = diagnostics.to_R(nl), _["beta"] = r.beta, _["lambda"] = lambda,
                      _["kkt"] = kkt, _["iter"] = iters);
}

// Gaussian group lasso (alpha = 0, contiguous groups, dense design) by exact
// block coordinate descent (gaussian_group_bcd.h); points the block-CD does
// not certify are finished by SSNAL. Same return shape as ssnal_sgl_path_cpp.
// [[Rcpp::export]]
List sgl_bcd_path_cpp(const Eigen::Map<Eigen::MatrixXd> A,
                      const Eigen::Map<Eigen::VectorXd> b,
                      Eigen::VectorXd lambda,
                      const Eigen::Map<Eigen::VectorXi> group_id,
                      const Eigen::Map<Eigen::VectorXd> weights,
                      double tol, int max_outer, int max_inner,
                      double sigma_max = 1e6,
                      Rcpp::Nullable<Rcpp::IntegerVector> colmap_r = R_NilValue,
                      Rcpp::Nullable<Rcpp::NumericVector> x_init = R_NilValue) {
  // Optional start of the first lambda, to continue an earlier path.
  Eigen::VectorXd x0;
  if (x_init.isNotNull()) x0 = Rcpp::as<Eigen::VectorXd>(x_init.get());
  sparsenal::DiagnosticSession diagnostics(lambda.size());
  Eigen::MatrixXd Am = A;
  Eigen::VectorXi gid = group_id;
  Eigen::VectorXd w = weights;
  // Latent groups: 0-based expanded -> physical column map.
  Eigen::VectorXi cm;
  if (colmap_r.isNotNull()) {
    Rcpp::IntegerVector cv(colmap_r.get());
    cm = Rcpp::as<Eigen::VectorXi>(cv);
    if (cm.size() != gid.size()) Rcpp::stop("colmap and group_id lengths differ");
    if (cm.size() && (cm.minCoeff() < 0 || cm.maxCoeff() >= Am.cols())) Rcpp::stop("colmap out of range");
  }
  // The engine's Gram matrix (formed when n >= p, physical groups only) is
  // handed to the objective-scale certificate (coef_certificate.h), which
  // then evaluates the returned points from it instead of two O(n p) passes
  // per point; kept to p <= 2000 like the other block routes.
  // SSNAL_GRAM_CERTIFICATE=0 does not return it (comparison only).
  const bool want_gram = !cm.size() && sparsenal::lasso_gram_certificate_enabled();
  // A path handed over by Newton has a starting vector. Reuse the
  // Gram matrix to detect nearly proportional columns across groups,
  // including when the certificate itself uses the original design.
  const bool check_groups = x0.size() && !cm.size() && A.cols() <= 1600 && A.rows() >= 4 * A.cols();
  const bool keep_gram = want_gram || check_groups;
  Eigen::MatrixXd Gram; Eigen::VectorXd Atb;
  // Engine gaps of the certificate (engine_gap.h; physical groups only).
  sparsenal::CoefPenaltySpec es = sparsenal::coef_spec_make(sparsenal::COEF_SGL, (int)gid.size(), gid, w,
                                                            Eigen::VectorXd());
  Eigen::VectorXd egap, erss;
  auto res = sparsenal::gaussian_group_bcd_path(Am, b, lambda, gid, w, tol,
                                                max_outer, max_inner, sigma_max, 100000,
                                                sparsenal::GroupLassoRule(), nullptr, x0.size() ? &x0 : nullptr,
                                                keep_gram ? &Gram : nullptr, keep_gram ? &Atb : nullptr,
                                                cm.size() ? &cm : nullptr,
                                                cm.size() ? nullptr : &es, &egap, &erss);
  const int p = (int)gid.size(), nl = (int)res.size();
  Eigen::MatrixXd Beta(p, nl);
  Eigen::VectorXd kkt(nl); Eigen::VectorXi iters(nl);
  for (int j = 0; j < nl; ++j) { Beta.col(j) = res[j].beta; kkt(j) = res[j].kkt; iters(j) = res[j].outer; }
  List out = List::create(Rcpp::Named("diagnostics") = diagnostics.to_R(nl), _["beta"] = Beta, _["lambda"] = lambda,
                          _["kkt"] = kkt, _["iter"] = iters);
  if (check_groups && Gram.size()) {
    const Eigen::VectorXd norms = Gram.diagonal().cwiseMax(0.0).cwiseSqrt();
    const double limit = 1.0 - std::sqrt(std::numeric_limits<double>::epsilon());
    bool alias = false;
    for (int j = 1; j < p && !alias; ++j) if (norms(j) > 0.0) {
      for (int i = 0; i < j; ++i) {
        if (gid(i) != gid(j) && norms(i) > 0.0 && std::abs(Gram(i,j)) >= limit * norms(i) * norms(j)) {
          alias = true;
          break;
        }
      }
    }
    if (alias) out["cross_group_alias"] = true;
  }
  if (want_gram && Gram.size() && p <= 2000) { out["gram"] = Gram; out["Atb"] = Atb; out["bb"] = b.squaredNorm(); }
  sparsenal::engine_gap_output(out, egap, erss, nl);
  if (cm.size()) {
    // Latent fits: the certificate's relative gap of every point, from
    // physical products (the R certificate would form the n x P design).
    const std::vector<std::vector<int>> groups = sparsenal::sgl_group_index(gid, (int)w.size());
    Eigen::VectorXd gap(nl);
    for (int j = 0; j < nl; ++j)
      gap(j) = sparsenal::latent_group_lasso_gap(Am, b, res[j].beta, cm, groups, w, lambda(j));
    out["gap"] = gap;
  }
  return out;
}

// Gaussian group MCP (contiguous groups, dense design) by exact block
// coordinate descent: sum_g MCP(||beta_g||; lambda w_g, gamma) on the engine's
// scale. Same return shape as sgl_bcd_path_cpp; kkt is the group-MCP
// stationarity residual (GroupMcpRule::certificate).
// [[Rcpp::export]]
List group_mcp_bcd_path_cpp(const Eigen::Map<Eigen::MatrixXd> A,
                            const Eigen::Map<Eigen::VectorXd> b,
                            Eigen::VectorXd lambda,
                            const Eigen::Map<Eigen::VectorXi> group_id,
                            const Eigen::Map<Eigen::VectorXd> weights,
                            double gamma, double tol, int max_sweeps = 100000,
                            Rcpp::Nullable<Rcpp::NumericVector> path_stop = R_NilValue) {
  sparsenal::DiagnosticSession diagnostics(lambda.size());
  Eigen::MatrixXd Am = A;
  Eigen::VectorXi gid = group_id;
  Eigen::VectorXd w = weights;
  sparsenal::GroupMcpRule rule; rule.gamma = gamma;
  rule.nonconvex_steps = true;
  // path_stop = c(dfmax, pmax, fdev, devmax): glmnet-style truncation, the
  // deviance ratio computed on the engine's scale (null deviance ||b||^2).
  PathStop st;
  PathStop* stp = nullptr;
  if (path_stop.isNotNull()) {
    Rcpp::NumericVector v(path_stop.get());
    if (v.size() != 4) Rcpp::stop("path_stop must have 4 entries");
    st.dfmax = (int)v[0]; st.pmax = (int)v[1]; st.fdev = v[2]; st.devmax = v[3];
    st.nulldev = b.squaredNorm();
    stp = &st;
  }
  // The engine's Gram matrix (formed when n >= p) is handed to the
  // objective-scale certificate (coef_certificate.h), which then evaluates
  // the returned points in O(p^2) instead of O(n p); kept to p <= 2000.
  Eigen::MatrixXd Gram; Eigen::VectorXd Atb;
  sparsenal::CoefPenaltySpec es = sparsenal::coef_spec_make(sparsenal::COEF_GROUPMCP, (int)gid.size(), gid, w,
                                                            Eigen::VectorXd());
  es.gamma = gamma;
  Eigen::VectorXd egap, erss;
  auto res = sparsenal::gaussian_group_bcd_path(Am, b, lambda, gid, w, tol, 0, 0, 0.0,
                                                max_sweeps, rule, stp, nullptr, &Gram, &Atb,
                                                nullptr, &es, &egap, &erss);
  const int p = (int)Am.cols(), nl = (int)res.size();
  Eigen::MatrixXd Beta(p, nl);
  Eigen::VectorXd kkt(nl); Eigen::VectorXi iters(nl);
  for (int j = 0; j < nl; ++j) { Beta.col(j) = res[j].beta; kkt(j) = res[j].kkt; iters(j) = res[j].outer; }
  List out = List::create(Rcpp::Named("diagnostics") = diagnostics.to_R(nl), _["beta"] = Beta,
                      _["lambda"] = Eigen::VectorXd(lambda.head(nl)),
                      _["kkt"] = kkt, _["iter"] = iters, _["nfit"] = nl);
  if (Gram.size() && p <= 2000) { out["gram"] = Gram; out["Atb"] = Atb; out["bb"] = b.squaredNorm(); }
  sparsenal::engine_gap_output(out, egap, erss, nl);
  return out;
}

// Test hook: the exact group-MCP block minimizer for H = A_g'A_g.
// [[Rcpp::export]]
Eigen::VectorXd group_mcp_block_cpp(const Eigen::Map<Eigen::MatrixXd> H,
                                    const Eigen::Map<Eigen::VectorXd> c,
                                    double mu, double gamma,
                                    const Eigen::Map<Eigen::VectorXd> ucur) {
  sparsenal::GroupBlock g;
  g.size = (int)H.rows();
  Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(H);
  g.Q = es.eigenvectors(); g.e = es.eigenvalues().cwiseMax(0.0);
  return sparsenal::group_mcp_block_solve(g, c, mu, gamma, ucur);
}

// Gaussian group TWIN (contiguous groups, dense design): sum_g lambda w_g
// rho(||beta_g||; tau) on the engine's scale, by exact block coordinate
// descent (GroupTwinRule). variant 0 = twin.a, 1 = twin.b.
// [[Rcpp::export]]
List group_twin_bcd_path_cpp(const Eigen::Map<Eigen::MatrixXd> A,
                             const Eigen::Map<Eigen::VectorXd> b,
                             Eigen::VectorXd lambda,
                             const Eigen::Map<Eigen::VectorXi> group_id,
                             const Eigen::Map<Eigen::VectorXd> weights,
                             int variant, double tau, double tol, int max_sweeps = 100000,
                             Rcpp::Nullable<Rcpp::NumericVector> path_stop = R_NilValue) {
  sparsenal::DiagnosticSession diagnostics(lambda.size());
  Eigen::MatrixXd Am = A;
  Eigen::VectorXi gid = group_id;
  Eigen::VectorXd w = weights;
  sparsenal::GroupTwinRule rule; rule.pen.variant = variant; rule.pen.tau = tau;
  PathStop st;
  PathStop* stp = nullptr;
  if (path_stop.isNotNull()) {
    Rcpp::NumericVector v(path_stop.get());
    if (v.size() != 4) Rcpp::stop("path_stop must have 4 entries");
    st.dfmax = (int)v[0]; st.pmax = (int)v[1]; st.fdev = v[2]; st.devmax = v[3];
    st.nulldev = b.squaredNorm();
    stp = &st;
  }
  // The engine's Gram matrix (formed when n >= p) is handed to the
  // objective-scale certificate (coef_certificate.h), which then evaluates
  // the returned points in O(p^2) instead of O(n p); kept to p <= 2000.
  Eigen::MatrixXd Gram; Eigen::VectorXd Atb;
  sparsenal::CoefPenaltySpec es = sparsenal::coef_spec_make(sparsenal::COEF_GROUPTWIN, (int)gid.size(), gid, w,
                                                            Eigen::VectorXd());
  es.tau = tau; es.variant = variant;
  Eigen::VectorXd egap, erss;
  auto res = sparsenal::gaussian_group_bcd_path(Am, b, lambda, gid, w, tol, 0, 0, 0.0,
                                                max_sweeps, rule, stp, nullptr, &Gram, &Atb,
                                                nullptr, &es, &egap, &erss);
  const int p = (int)Am.cols(), nl = (int)res.size();
  Eigen::MatrixXd Beta(p, nl);
  Eigen::VectorXd kkt(nl); Eigen::VectorXi iters(nl);
  for (int j = 0; j < nl; ++j) { Beta.col(j) = res[j].beta; kkt(j) = res[j].kkt; iters(j) = res[j].outer; }
  List out = List::create(Rcpp::Named("diagnostics") = diagnostics.to_R(nl), _["beta"] = Beta,
                      _["lambda"] = Eigen::VectorXd(lambda.head(nl)),
                      _["kkt"] = kkt, _["iter"] = iters, _["nfit"] = nl);
  if (Gram.size() && p <= 2000) { out["gram"] = Gram; out["Atb"] = Atb; out["bb"] = b.squaredNorm(); }
  sparsenal::engine_gap_output(out, egap, erss, nl);
  return out;
}

// Group TWIN path head: the smallest lambda at which u = 0 is the global block
// minimizer of every group at beta = 0 (the group form of the TWIN lasso's
// coordinatewise rule). f(u) - f(0) increases with lambda, so each group's
// threshold is found by bisection.
// [[Rcpp::export]]
double group_twin_lambda_max_cpp(const Eigen::Map<Eigen::MatrixXd> A,
                                 const Eigen::Map<Eigen::VectorXd> b,
                                 const Eigen::Map<Eigen::VectorXi> group_id,
                                 const Eigen::Map<Eigen::VectorXd> weights,
                                 int variant, double tau) {
  Eigen::MatrixXd Am = A;
  Eigen::VectorXi gid = group_id;
  const int ng = (int)weights.size();
  const auto G = sparsenal::make_group_blocks(Am, gid, ng);
  sparsenal::TwinPenalty pen{variant, tau};
  const Eigen::VectorXd c = Am.transpose() * b;
  double out = 0.0;
  for (int g = 0; g < ng; ++g) {
    if (G[g].size == 0 || !(weights(g) > 0.0)) continue;
    const Eigen::VectorXd cg = c.segment(G[g].start, G[g].size);
    if (!(cg.norm() > 0.0)) continue;
    const Eigen::VectorXd zero = Eigen::VectorXd::Zero(G[g].size);
    auto zero_optimal = [&](double lam) {
      return sparsenal::group_twin_block_solve(G[g], cg, lam * weights(g), pen, zero).squaredNorm() == 0.0;
    };
    double hi = std::max(cg.norm(), 1e-12);
    for (int i = 0; i < 200 && !zero_optimal(hi); ++i) hi *= 2.0;
    double lo = hi;
    for (int i = 0; i < 200 && zero_optimal(lo); ++i) lo *= 0.5;
    if (zero_optimal(lo)) continue;
    for (int i = 0; i < 200 && hi / lo > 1.0 + 1e-9; ++i) {
      const double mid = std::sqrt(lo * hi);
      if (zero_optimal(mid)) hi = mid; else lo = mid;
    }
    out = std::max(out, hi);
  }
  return out;
}

// Test hook: the global group TWIN block minimizer for H = A_g'A_g.
// [[Rcpp::export]]
Eigen::VectorXd group_twin_block_cpp(const Eigen::Map<Eigen::MatrixXd> H,
                                     const Eigen::Map<Eigen::VectorXd> c, double mu,
                                     int variant, double tau,
                                     const Eigen::Map<Eigen::VectorXd> ucur) {
  sparsenal::GroupBlock g;
  g.size = (int)H.rows();
  Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(H);
  g.Q = es.eigenvectors(); g.e = es.eigenvalues().cwiseMax(0.0);
  sparsenal::TwinPenalty pen{variant, tau};
  return sparsenal::group_twin_block_solve(g, c, mu, pen, ucur);
}

// ---- sparse_ssnal_sgl ----------------------------------------------------
using namespace Rcpp;

// Gaussian sparse-group-lasso SSNAL path. Returns beta (p x nlambda), lambda,
// per-lambda relative-KKT residual, and outer-ALM iteration counts.
// group_id: length-p 0-based contiguous group ids. weights: length-#groups.
// [[Rcpp::export]]
List sparse_ssnal_sgl_path_cpp(Eigen::Map<Eigen::SparseMatrix<double>> X, Eigen::VectorXd center, Eigen::VectorXd scale,
                        const Eigen::Map<Eigen::VectorXd> b,
                        Eigen::VectorXd lambda,
                        const Eigen::Map<Eigen::VectorXi> group_id,
                        const Eigen::Map<Eigen::VectorXd> weights,
                        double alpha, double sigma0, double tol,
                        int max_outer, int max_inner,
                        double sigma_max = 1e6,
                        Rcpp::Nullable<Rcpp::IntegerVector> colmap_r = R_NilValue,
    Rcpp::Nullable<Rcpp::NumericVector> row_scale = R_NilValue) {
  if (center.size()!=X.cols() || scale.size()!=X.cols() || !center.allFinite() || !scale.allFinite() || (scale.array()<=0).any()) Rcpp::stop("Invalid sparse design center or scale.");
  sparsenal::SparseAffineDesign A(X, center, scale, sparsenal::gaussian_row_scale(X.rows(), row_scale));
  sparsenal::DiagnosticSession diagnostics(lambda.size());
  Eigen::VectorXi gid = group_id;
  Eigen::VectorXd w = weights;
  // Optional expanded->physical column map (overlapping group lasso reduction).
  // When supplied, the engine operates over the logical [0,P) latent space while
  // the physical design A stays n x p_orig; default-null => non-overlap path.
  Eigen::VectorXi cm;
  const Eigen::VectorXi* cmptr = nullptr;
  if (colmap_r.isNotNull()) {
    cm = Rcpp::as<Eigen::VectorXi>(colmap_r.get());
    cmptr = &cm;
  }
  auto res = sparsenal::ssnal_sgl_solve_path(A, b, lambda, gid, w, alpha,
                                             sigma0, tol, max_outer, max_inner,
                                             sigma_max, cmptr);
  const int p = cmptr ? (int)cm.size() : (int)A.cols();
  const int nl = (int)res.size();
  Eigen::MatrixXd Beta(p, nl);
  Eigen::VectorXd kkt(nl); Eigen::VectorXi iters(nl);
  for (int j = 0; j < nl; ++j) {
    sparsenal::DiagnosticPoint diagnostic_point(j);
    Beta.col(j) = res[j].beta; kkt(j) = res[j].kkt; iters(j) = res[j].outer;
  }
  return List::create(Rcpp::Named("diagnostics") = diagnostics.to_R(nl), _["beta"] = Beta, _["lambda"] = lambda,
                      _["kkt"] = kkt, _["iter"] = iters);
}

// Adaptive-Sieving Gaussian SGL path. Same args/return shape as
// ssnal_sgl_path_cpp + an optional warm_beta (p x nlambda; inert default).
// The AS atom is a GROUP: each lambda is solved on a small working set of active
// groups and certified exact against the full problem via the group-norm KKT,
// growing the set until clean -> reproduces ssnal_sgl_path_cpp.
// [[Rcpp::export]]
List sparse_ssnal_sgl_sieve_path_cpp(Eigen::Map<Eigen::SparseMatrix<double>> X, Eigen::VectorXd center, Eigen::VectorXd scale,
                              const Eigen::Map<Eigen::VectorXd> b,
                              Eigen::VectorXd lambda,
                              const Eigen::Map<Eigen::VectorXi> group_id,
                              const Eigen::Map<Eigen::VectorXd> weights,
                              double alpha, double sigma0, double tol,
                              int max_outer, int max_inner,
                              double sigma_max = 1e6,
                              Rcpp::Nullable<Rcpp::NumericMatrix> warm_beta = R_NilValue,
                              Rcpp::Nullable<Rcpp::IntegerVector> colmap_r = R_NilValue,
    Rcpp::Nullable<Rcpp::NumericVector> row_scale = R_NilValue) {
  if (center.size()!=X.cols() || scale.size()!=X.cols() || !center.allFinite() || !scale.allFinite() || (scale.array()<=0).any()) Rcpp::stop("Invalid sparse design center or scale.");
  sparsenal::SparseAffineDesign A(X, center, scale, sparsenal::gaussian_row_scale(X.rows(), row_scale));
  sparsenal::DiagnosticSession diagnostics(lambda.size());
  Eigen::VectorXi gid = group_id;
  Eigen::VectorXd w = weights;
  // Optional expanded->physical column map (overlapping group lasso reduction).
  // Null => non-overlap AS (byte-for-byte unchanged); A stays PHYSICAL.
  Eigen::VectorXi cm;
  const Eigen::VectorXi* cmptr = nullptr;
  if (colmap_r.isNotNull()) {
    cm = Rcpp::as<Eigen::VectorXi>(colmap_r.get());
    cmptr = &cm;
  }
  sparsenal::GroupSglSievePolicyT<sparsenal::SparseAffineDesign> pol(A, Eigen::VectorXd(b),
                                     gid, w, alpha, cmptr);
  Eigen::MatrixXd wb = warm_beta.isNotNull()
      ? Eigen::MatrixXd(Rcpp::as<Eigen::Map<Eigen::MatrixXd>>(warm_beta.get()))
      : Eigen::MatrixXd();
  Eigen::VectorXd kkt;
  sparsenal::PathResult r = sparsenal::sgl_as_solve_path(
      pol, lambda, sigma0, tol, max_outer, max_inner, sigma_max, wb, kkt);
  const int nl = (int)lambda.size();
  Eigen::VectorXi iters(nl);
  for (int j = 0; j < nl; ++j) iters(j) = r.iter[j];
  return List::create(Rcpp::Named("diagnostics") = diagnostics.to_R(nl), _["beta"] = r.beta, _["lambda"] = lambda,
                      _["kkt"] = kkt, _["iter"] = iters);
}

// ---- glm_sgl -------------------------------------------------------------
using namespace sparsenal;

// Penalized-GLM sparse-group-lasso path (STANDARDIZED convention, matching the
// GLM-lasso path: row-scaled by sw/sqrt(n), intercept profiled by weighted
// centering, objective (1/2n) dev + lam1||beta||_1 + lam2 sum_g w_g||beta_g||_2
// with lam1 = alpha*lambda, lam2 = (1-alpha)*lambda). Vector args taken by value
// so Rcpp safely coerces integer R vectors (e.g. rbinom output); A is a Map
// (zero-copy), materialized once.
// group_id: length-p 0-based contiguous group ids. weights_grp: length-#groups.
// [[Rcpp::export]]
Rcpp::List glm_sgl_path_cpp(const Eigen::Map<Eigen::MatrixXd> A,
                            Eigen::VectorXd y,
                            Eigen::VectorXd weights,
                            Eigen::VectorXd offset,
                            int code, double theta, double var_power,
                            Eigen::VectorXd lambda,
                            const Eigen::Map<Eigen::VectorXi> group_id,
                            const Eigen::Map<Eigen::VectorXd> weights_grp,
                            double alpha, double sigma0, double tol,
                            int max_irls, int max_outer, int max_inner,
                            Rcpp::Nullable<Rcpp::IntegerVector> colmap_r = R_NilValue,
                            int sgl_inner = 1, double a0_init = 0.0,
                            Rcpp::Nullable<Rcpp::NumericVector> x_init = R_NilValue) {
  sparsenal::DiagnosticSession diagnostics(lambda.size());
  fglm::FamilyParams params; params.theta = theta; params.var_power = var_power;
  Eigen::MatrixXd Amat = A;
  Eigen::VectorXi gid = group_id;
  Eigen::VectorXd wgrp = weights_grp;
  // Optional expanded->physical column map (overlapping group lasso, length P).
  // Null => non-overlap path (byte-for-byte unchanged). gid/weights_grp are over
  // the latent (disjoint) groups when colmap is supplied; A stays physical n x p.
  Eigen::VectorXi cm;
  const Eigen::VectorXi* cmptr = nullptr;
  if (colmap_r.isNotNull()) {
    cm = Rcpp::as<Eigen::VectorXi>(colmap_r.get());
    cmptr = &cm;
  }
  GlmSglPath r = glm_sgl_path(
      Amat, y, weights, offset, code, params, lambda, gid, wgrp, alpha,
      sigma0, tol, max_irls, max_outer, max_inner,
      x_init.isNotNull() ? Rcpp::as<Eigen::VectorXd>(x_init.get()) : Eigen::VectorXd(), a0_init, cmptr, sgl_inner);
  return Rcpp::List::create(Rcpp::Named("diagnostics") = diagnostics.to_R(lambda.size()),
      Rcpp::Named("beta") = r.beta, Rcpp::Named("a0") = r.a0,
      Rcpp::Named("kkt") = r.kkt, Rcpp::Named("iter") = r.iter);
}

// Adaptive-Sieving GLM SGL path. Same args/return shape as glm_sgl_path_cpp + an
// optional warm_beta (p x nlambda; inert default). AS atom = GROUP: each lambda
// is solved on a small working set of active groups (reduced IRLS-over-SSNAL SGL
// solve) and certified exact via the full-problem group-norm KKT on the GLM
// weighted gradient, growing until clean -> reproduces glm_sgl_path_cpp.
// [[Rcpp::export]]
Rcpp::List glm_sgl_sieve_path_cpp(const Eigen::Map<Eigen::MatrixXd> A,
                                  Eigen::VectorXd y,
                                  Eigen::VectorXd weights,
                                  Eigen::VectorXd offset,
                                  int code, double theta, double var_power,
                                  Eigen::VectorXd lambda,
                                  const Eigen::Map<Eigen::VectorXi> group_id,
                                  const Eigen::Map<Eigen::VectorXd> weights_grp,
                                  double alpha, double sigma0, double tol,
                                  int max_irls, int max_outer, int max_inner,
                                  Rcpp::Nullable<Rcpp::NumericMatrix> warm_beta = R_NilValue,
                                  Rcpp::Nullable<Rcpp::IntegerVector> colmap_r = R_NilValue,
                                  int sgl_inner = 1, double a0_init = 0.0) {
  sparsenal::DiagnosticSession diagnostics(lambda.size());
  fglm::FamilyParams params; params.theta = theta; params.var_power = var_power;
  Eigen::MatrixXd Amat = A;
  Eigen::VectorXi gid = group_id;
  Eigen::VectorXd wgrp = weights_grp;
  // Optional expanded->physical column map (overlap reduction); null => unchanged.
  Eigen::VectorXi cm;
  const Eigen::VectorXi* cmptr = nullptr;
  if (colmap_r.isNotNull()) {
    cm = Rcpp::as<Eigen::VectorXi>(colmap_r.get());
    cmptr = &cm;
  }
  GlmGroupSglSievePolicy pol(Amat, y, weights, offset, code, params, gid, wgrp,
                             alpha, cmptr, sgl_inner);
  Eigen::MatrixXd wb = warm_beta.isNotNull()
      ? Eigen::MatrixXd(Rcpp::as<Eigen::Map<Eigen::MatrixXd>>(warm_beta.get()))
      : Eigen::MatrixXd();
  GlmPathResult r = glm_sgl_as_solve_path(pol, sigma0, tol, max_irls, max_outer,
                                          max_inner, lambda, wb, a0_init);
  const int nl = (int)lambda.size();
  Rcpp::IntegerVector iter(nl);
  Eigen::VectorXd kkt(nl);
  for (int j = 0; j < nl; ++j) {
    sparsenal::DiagnosticPoint diagnostic_point(j);
    iter(j) = r.iter[j];
    // TRUE full-problem relative-KKT of the final AS (beta, a0) at this lambda
    // (same convention the non-sieve glm_sgl_path_cpp reports), so AS GLM
    // convergence is visible instead of NA.
    kkt(j) = pol.full_kkt(r.beta.col(j), r.a0(j), lambda(j));
  }
  return Rcpp::List::create(Rcpp::Named("diagnostics") = diagnostics.to_R(nl),
      Rcpp::Named("beta") = r.beta, Rcpp::Named("a0") = r.a0,
      Rcpp::Named("dev") = r.dev, Rcpp::Named("kkt") = kkt,
      Rcpp::Named("iter") = iter);
}

// GLM group MCP path (glm_group_mcp.h): standardized design A (n x p, dense,
// contiguous groups), objective (1/2n) dev + sum_g MCP(||beta_g||; lambda w_g,
// gamma). path_stop = c(dfmax, pmax, fdev, devmax, nulldev) or NULL.
// [[Rcpp::export]]
Rcpp::List glm_group_mcp_path_cpp(const Eigen::Map<Eigen::MatrixXd> A,
                                  Eigen::VectorXd y, Eigen::VectorXd weights,
                                  Eigen::VectorXd offset, int code, double theta,
                                  double var_power, Eigen::VectorXd lambda,
                                  const Eigen::Map<Eigen::VectorXi> group_id,
                                  const Eigen::Map<Eigen::VectorXd> weights_grp,
                                  double gamma, double tol, int max_irls = 200,
                                  double a0_init = 0.0,
                                  Rcpp::Nullable<Rcpp::NumericVector> path_stop = R_NilValue) {
  sparsenal::DiagnosticSession diagnostics(lambda.size());
  fglm::FamilyParams params; params.theta = theta; params.var_power = var_power;
  Eigen::MatrixXd Amat = A;
  Eigen::VectorXi gid = group_id;
  Eigen::VectorXd wgrp = weights_grp;
  PathStop st;
  PathStop* stp = nullptr;
  if (path_stop.isNotNull()) {
    Rcpp::NumericVector v(path_stop.get());
    if (v.size() != 5) Rcpp::stop("path_stop must have 5 entries");
    st.dfmax = (int)v[0]; st.pmax = (int)v[1]; st.fdev = v[2]; st.devmax = v[3]; st.nulldev = v[4];
    stp = &st;
  }
  const auto r = glm_group_mcp_path(Amat, y, weights, offset, code, params, lambda, gid, wgrp,
                                    gamma, tol, max_irls, a0_init, stp);
  const int nf = r.nfit;
  Eigen::VectorXi iters(nf);
  for (int j = 0; j < nf; ++j) iters(j) = r.iter[j];
  return Rcpp::List::create(Rcpp::Named("diagnostics") = diagnostics.to_R(nf),
      Rcpp::Named("beta") = Eigen::MatrixXd(r.beta.leftCols(nf)),
      Rcpp::Named("a0") = Eigen::VectorXd(r.a0.head(nf)),
      Rcpp::Named("lambda") = Eigen::VectorXd(lambda.head(nf)),
      Rcpp::Named("kkt") = Eigen::VectorXd(r.kkt.head(nf)),
      Rcpp::Named("dev") = Eigen::VectorXd(r.dev.head(nf)),
      Rcpp::Named("iter") = iters, Rcpp::Named("nfit") = nf);
}

// ---- sparse_glm_sgl ------------------------------------------------------
using namespace sparsenal;

// Penalized-GLM sparse-group-lasso path (STANDARDIZED convention, matching the
// GLM-lasso path: row-scaled by sw/sqrt(n), intercept profiled by weighted
// centering, objective (1/2n) dev + lam1||beta||_1 + lam2 sum_g w_g||beta_g||_2
// with lam1 = alpha*lambda, lam2 = (1-alpha)*lambda). Vector args taken by value
// so Rcpp safely coerces integer R vectors (e.g. rbinom output); A is a Map
// (zero-copy), materialized once.
// group_id: length-p 0-based contiguous group ids. weights_grp: length-#groups.
// [[Rcpp::export]]
Rcpp::List sparse_glm_sgl_path_cpp(Eigen::Map<Eigen::SparseMatrix<double>> X, Eigen::VectorXd center, Eigen::VectorXd scale,
                            Eigen::VectorXd y,
                            Eigen::VectorXd weights,
                            Eigen::VectorXd offset,
                            int code, double theta, double var_power,
                            Eigen::VectorXd lambda,
                            const Eigen::Map<Eigen::VectorXi> group_id,
                            const Eigen::Map<Eigen::VectorXd> weights_grp,
                            double alpha, double sigma0, double tol,
                            int max_irls, int max_outer, int max_inner,
                            Rcpp::Nullable<Rcpp::IntegerVector> colmap_r = R_NilValue,
                            int sgl_inner = 1, double a0_init = 0.0,
                            Rcpp::Nullable<Rcpp::NumericVector> x_init = R_NilValue) {
  if (center.size()!=X.cols() || scale.size()!=X.cols() || !center.allFinite() || !scale.allFinite() || (scale.array()<=0).any()) Rcpp::stop("Invalid sparse design center or scale.");
  sparsenal::SparseAffineDesign A(X, center, scale, 1.0);
  sparsenal::DiagnosticSession diagnostics(lambda.size());
  fglm::FamilyParams params; params.theta = theta; params.var_power = var_power;
  const SparseAffineDesign& Amat = A;
  Eigen::VectorXi gid = group_id;
  Eigen::VectorXd wgrp = weights_grp;
  // Optional expanded->physical column map (overlapping group lasso, length P).
  // Null => non-overlap path (byte-for-byte unchanged). gid/weights_grp are over
  // the latent (disjoint) groups when colmap is supplied; A stays physical n x p.
  Eigen::VectorXi cm;
  const Eigen::VectorXi* cmptr = nullptr;
  if (colmap_r.isNotNull()) {
    cm = Rcpp::as<Eigen::VectorXi>(colmap_r.get());
    cmptr = &cm;
  }
  GlmSglPath r = glm_sgl_path(
      Amat, y, weights, offset, code, params, lambda, gid, wgrp, alpha,
      sigma0, tol, max_irls, max_outer, max_inner,
      x_init.isNotNull() ? Rcpp::as<Eigen::VectorXd>(x_init.get()) : Eigen::VectorXd(), a0_init, cmptr, sgl_inner);
  return Rcpp::List::create(Rcpp::Named("diagnostics") = diagnostics.to_R(lambda.size()),
      Rcpp::Named("beta") = r.beta, Rcpp::Named("a0") = r.a0,
      Rcpp::Named("kkt") = r.kkt, Rcpp::Named("iter") = r.iter);
}

// Adaptive-Sieving GLM SGL path. Same args/return shape as glm_sgl_path_cpp + an
// optional warm_beta (p x nlambda; inert default). AS atom = GROUP: each lambda
// is solved on a small working set of active groups (reduced IRLS-over-SSNAL SGL
// solve) and certified exact via the full-problem group-norm KKT on the GLM
// weighted gradient, growing until clean -> reproduces glm_sgl_path_cpp.
// [[Rcpp::export]]
Rcpp::List sparse_glm_sgl_sieve_path_cpp(Eigen::Map<Eigen::SparseMatrix<double>> X, Eigen::VectorXd center, Eigen::VectorXd scale,
                                  Eigen::VectorXd y,
                                  Eigen::VectorXd weights,
                                  Eigen::VectorXd offset,
                                  int code, double theta, double var_power,
                                  Eigen::VectorXd lambda,
                                  const Eigen::Map<Eigen::VectorXi> group_id,
                                  const Eigen::Map<Eigen::VectorXd> weights_grp,
                                  double alpha, double sigma0, double tol,
                                  int max_irls, int max_outer, int max_inner,
                                  Rcpp::Nullable<Rcpp::NumericMatrix> warm_beta = R_NilValue,
                                  Rcpp::Nullable<Rcpp::IntegerVector> colmap_r = R_NilValue,
                                  int sgl_inner = 1, double a0_init = 0.0) {
  if (center.size()!=X.cols() || scale.size()!=X.cols() || !center.allFinite() || !scale.allFinite() || (scale.array()<=0).any()) Rcpp::stop("Invalid sparse design center or scale.");
  sparsenal::SparseAffineDesign A(X, center, scale, 1.0);
  sparsenal::DiagnosticSession diagnostics(lambda.size());
  fglm::FamilyParams params; params.theta = theta; params.var_power = var_power;
  const SparseAffineDesign& Amat = A;
  Eigen::VectorXi gid = group_id;
  Eigen::VectorXd wgrp = weights_grp;
  // Optional expanded->physical column map (overlap reduction); null => unchanged.
  Eigen::VectorXi cm;
  const Eigen::VectorXi* cmptr = nullptr;
  if (colmap_r.isNotNull()) {
    cm = Rcpp::as<Eigen::VectorXi>(colmap_r.get());
    cmptr = &cm;
  }
  GlmGroupSglSievePolicyT<SparseAffineDesign> pol(Amat, y, weights, offset, code, params, gid, wgrp,
                             alpha, cmptr, sgl_inner);
  Eigen::MatrixXd wb = warm_beta.isNotNull()
      ? Eigen::MatrixXd(Rcpp::as<Eigen::Map<Eigen::MatrixXd>>(warm_beta.get()))
      : Eigen::MatrixXd();
  GlmPathResult r = glm_sgl_as_solve_path(pol, sigma0, tol, max_irls, max_outer,
                                          max_inner, lambda, wb, a0_init);
  const int nl = (int)lambda.size();
  Rcpp::IntegerVector iter(nl);
  Eigen::VectorXd kkt(nl);
  for (int j = 0; j < nl; ++j) {
    sparsenal::DiagnosticPoint diagnostic_point(j);
    iter(j) = r.iter[j];
    // TRUE full-problem relative-KKT of the final AS (beta, a0) at this lambda
    // (same convention the non-sieve glm_sgl_path_cpp reports), so AS GLM
    // convergence is visible instead of NA.
    kkt(j) = pol.full_kkt(r.beta.col(j), r.a0(j), lambda(j));
  }
  return Rcpp::List::create(Rcpp::Named("diagnostics") = diagnostics.to_R(nl),
      Rcpp::Named("beta") = r.beta, Rcpp::Named("a0") = r.a0,
      Rcpp::Named("dev") = r.dev, Rcpp::Named("kkt") = kkt,
      Rcpp::Named("iter") = iter);
}

// ---- glm_group_newton ----------------------------------------------------
// Path of the (sparse) group lasso on a dense design by the active-set Newton
// solver of glm_group_newton.h. The loss is the mean of w_i loss_i. `solved`
// counts the leading points that were solved; the others are zero. With a
// finite gamma the penalty is the group MCP (alpha = 0). path_stop =
// c(dfmax, pmax, fdev, devmax, nulldev) ends the path early (`stopped`).
// gram_tail > 0 allows a dense Gaussian group lasso path to hand at
// least that many remaining points to Gram descent (`continue_gram`).
// [[Rcpp::export]]
Rcpp::List group_newton_path_cpp(const Eigen::Map<Eigen::MatrixXd> A, Eigen::VectorXd y, Eigen::VectorXd weights,
                                 Eigen::VectorXd offset, int code, Eigen::VectorXd lambda, Eigen::VectorXi group_id,
                                 Eigen::VectorXd weights_grp, double alpha, double a0_init, double tol,
                                 bool intercept = true, Rcpp::Nullable<Rcpp::IntegerVector> colmap_r = R_NilValue,
                                 Rcpp::Nullable<Rcpp::NumericVector> x_init = R_NilValue,
                                 double gamma = 1e300,
                                 Rcpp::Nullable<Rcpp::NumericVector> path_stop = R_NilValue,
                                 int gram_tail = 0) {
  using namespace sparsenal;
  const bool mcp = gamma < 1e300;
  const int n = A.rows(), P = group_id.size(), G = weights_grp.size(), nl = lambda.size();
  const bool known = code == fglm::FAM_GAUSSIAN_IDENTITY || code == fglm::FAM_BINOMIAL_LOGIT ||
                     code == fglm::FAM_POISSON_LOG || code == fglm::FAM_GAMMA_LOG;
  if (!glm_group_newton_enabled() || !known || !P || !nl || !(alpha >= 0.0 && alpha < 1.0) ||
      (mcp && (!(gamma > 0.0) || alpha > 0.0)) ||
      !(weights_grp.minCoeff() > 0.0) || !(weights.minCoeff() > 0.0)) return Rcpp::List();
  Eigen::VectorXi cm;
  if (colmap_r.isNotNull()) cm = Rcpp::as<Eigen::VectorXi>(colmap_r.get());
  if (y.size() != n || weights.size() != n || offset.size() != n || (cm.size() ? cm.size() != P : A.cols() != P) ||
      (cm.size() && (cm.minCoeff() < 0 || cm.maxCoeff() >= A.cols())) || group_id.minCoeff() < 0 || group_id.maxCoeff() >= G)
    Rcpp::stop("Invalid dimensions.");
  DiagnosticSession diagnostics(nl);
  std::vector<std::vector<int>> groups(G);
  for (int j = 0; j < P; ++j) groups[group_id(j)].push_back(j);
  GlmGroupNewton solver(A, y, weights, offset, code, groups, weights_grp, alpha, cm.size() ? &cm : nullptr, intercept,
                        mcp ? gamma : std::numeric_limits<double>::infinity());
  PathStop rule;
  if (path_stop.isNotNull()) {
    const Rcpp::NumericVector v(path_stop.get());
    if (v.size() != 5) Rcpp::stop("path_stop must have 5 entries");
    rule.dfmax = (int)v[0]; rule.pmax = (int)v[1]; rule.fdev = v[2]; rule.devmax = v[3]; rule.nulldev = v[4];
  }
  if (x_init.isNotNull()) {
    const Eigen::VectorXd b = Rcpp::as<Eigen::VectorXd>(x_init.get());
    if (b.size() != P) Rcpp::stop("Invalid dimensions.");
    solver.start(b);
  }
  Eigen::MatrixXd beta;
  Eigen::VectorXd a0, kkt;
  std::vector<int> iter;
  // The R caller supplies the Gaussian design and response divided by
  // sqrt(n) and constant weights n, so -r / n = A beta - y.
  const bool reuse = !cm.size() && !mcp && !intercept && code == fglm::FAM_GAUSSIAN_IDENTITY &&
                     (weights.array() == (double)n).all() && offset.isZero(0.0) && engine_gap_enabled();
  CoefPenaltySpec spec;
  if (reuse) {
    spec = coef_spec_make(COEF_SGL, P, group_id, weights_grp, VectorXd());
    spec.alpha = alpha;
  }
  const int solved = solver.path(lambda, a0_init, tol, beta, a0, kkt, iter,
                                 path_stop.isNotNull() ? &rule : nullptr, reuse ? &spec : nullptr,
                                 gram_tail);
  Rcpp::List out = Rcpp::List::create(Rcpp::_["diagnostics"] = diagnostics.to_R(nl), Rcpp::_["beta"] = beta,
      Rcpp::_["a0"] = a0, Rcpp::_["kkt"] = kkt, Rcpp::_["iter"] = iter, Rcpp::_["solved"] = solved,
      Rcpp::_["dev"] = solver.dev, Rcpp::_["stopped"] = solver.stopped);
  if (solver.continue_gram) out["continue_gram"] = true;
  if (reuse && (solved == nl || solver.continue_gram))
    engine_gap_output(out, solver.engine_gap, solver.engine_rss, solved);
  if (cm.size() && !mcp && !intercept && code == fglm::FAM_GAUSSIAN_IDENTITY && alpha == 0.0 && solved == nl) {
    // Relative duality gap from products with the physical design. The caller
    // passes unit loss: weights n and a design scaled by 1 / sqrt(n).
    const Eigen::MatrixXd Am = A;
    Eigen::VectorXd gap(nl);
    for (int j = 0; j < nl; ++j) gap(j) = latent_group_lasso_gap(Am, y, beta.col(j), cm, groups, weights_grp, lambda(j));
    out["gap"] = gap;
  }
  return out;
}
