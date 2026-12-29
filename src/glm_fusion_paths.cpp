// [[Rcpp::depends(RcppEigen)]]
// Paths for the fusion penalties with a generalized linear model.
#define SPARSENAL_DEFINE_GLM_GENLASSO
#include "apple_products.h"
#include <RcppEigen.h>
#include "glm_prof.h"
#include "glm_genlasso_solve.h"
#include "adaptive_sieving_glm_genlasso.h"
#include "genmcp_lla.h"

// ---- glm_genlasso --------------------------------------------------------
using namespace sparsenal;

// Speed options of the public GLM generalized-lasso paths (GlmGenlassoSpeed in
// glm_genlasso_solve.h): the y-form exact-pass warm start is on unless
// switched off by SPARSENAL_NO_GLM_EXACT_WARM=1; the head seed is used when the R wrapper
// passes one (head_beta: the null(D) fit of the lambda_max computation, length
// p; head_a0 its intercept; head_z: its dual [z1; z2] in the engine's sign
// convention grad + z1 + D'z2 = 0, or NULL). The R wrapper passes no seed
// under SPARSENAL_NO_GLM_HEAD_SEED=1.
static GlmGenlassoSpeed glm_genlasso_speed_opts(
    const Rcpp::Nullable<Rcpp::NumericVector>& head_beta, double head_a0,
    const Rcpp::Nullable<Rcpp::NumericVector>& head_z) {
  GlmGenlassoSpeed sp;
  sp.exact_warm_best = !glm_genlasso_env_off("SPARSENAL_NO_GLM_EXACT_WARM");
  if (head_beta.isNotNull()) {
    sp.head_seed = true;
    sp.head_beta = Rcpp::as<Eigen::VectorXd>(head_beta.get());
    sp.head_a0 = head_a0;
    if (head_z.isNotNull()) sp.head_z = Rcpp::as<Eigen::VectorXd>(head_z.get());
    if (!sp.head_beta.allFinite() || !std::isfinite(head_a0) ||
        (sp.head_z.size() > 0 && !sp.head_z.allFinite())) sp.head_seed = false;
  }
  return sp;
}

// Penalized-GLM generalized-lasso path (RAW convention, intercept profiled by
// raw weighted centering). Vector args taken by value so Rcpp safely coerces
// integer R vectors (e.g. rbinom output); A is a Map (zero-copy),
// materialized once. D is mapped sparse and copied once (the engine takes a
// const SparseMatrix&).
// [[Rcpp::export]]
Rcpp::List glm_genlasso_path_cpp(const Eigen::Map<Eigen::MatrixXd> A,
                                 Eigen::VectorXd y,
                                 Eigen::VectorXd weights,
                                 Eigen::VectorXd offset,
                                 int code, double theta, double var_power,
                                 const Eigen::Map<Eigen::SparseMatrix<double>> D,
                                 Eigen::VectorXd lambda, double gamma,
                                 double sigma0, double tol, int max_irls,
                                 int max_outer, int max_inner,
                                 bool return_dual = false,
                                 Rcpp::Nullable<Rcpp::NumericVector> head_beta = R_NilValue,
                                 double head_a0 = 0.0,
                                 Rcpp::Nullable<Rcpp::NumericVector> head_z = R_NilValue) {
  sparsenal::DiagnosticSession diagnostics(lambda.size());
  fglm::FamilyParams params; params.theta = theta; params.var_power = var_power;
  Eigen::MatrixXd Amat = A;
  Eigen::SparseMatrix<double> Dc = D;
  const bool prof = glm_prof_on();
  if (prof) glmgen_prof_reset();
  const GlmGenlassoSpeed speed = glm_genlasso_speed_opts(head_beta, head_a0, head_z);
  GlmGenlassoPath r = glm_genlasso_path(
      Amat, y, weights, offset, code, params, Dc, lambda, gamma, sigma0, tol,
      max_irls, max_outer, max_inner, nullptr, nullptr, nullptr, -1.0, nullptr, &speed);
  if (prof) glmgen_prof_report("oracle", (int)Amat.rows(), (int)Amat.cols(),
                               (int)Dc.rows(), (int)lambda.size());
  return Rcpp::List::create(Rcpp::Named("diagnostics") = diagnostics.to_R(lambda.size()),
      Rcpp::Named("beta") = r.beta, Rcpp::Named("a0") = r.a0,
      Rcpp::Named("kkt") = r.kkt, Rcpp::Named("iter") = r.iter,
      Rcpp::Named("dual") = return_dual ? Rcpp::wrap(r.z_last) : R_NilValue,
      Rcpp::Named("dual_z2") = r.z2);
}

// Non-Gaussian generalized-lasso denoising (x = NULL, A = I_n), gamma = 0 and
// D 1 = 0 (the R wrapper checks both). Solved in the intercept-free gauge
// u = a0 1 + beta with the diagonal IRLS Gram W, so nothing n x n is formed;
// returns the canonical gauge a0 = mean(eta - offset), beta = eta - offset - a0.
// [[Rcpp::export]]
Rcpp::List glm_genlasso_denoise_path_cpp(Eigen::VectorXd y,
                                         Eigen::VectorXd weights,
                                         Eigen::VectorXd offset,
                                         int code, double theta, double var_power,
                                         const Eigen::Map<Eigen::SparseMatrix<double>> D,
                                         Eigen::VectorXd lambda,
                                         double sigma0, double tol, int max_irls,
                                         int max_outer, int max_inner,
                                         bool return_dual = false) {
  sparsenal::DiagnosticSession diagnostics(lambda.size());
  fglm::FamilyParams params; params.theta = theta; params.var_power = var_power;
  Eigen::SparseMatrix<double> Dc = D;
  const IdentityDesign A((int)y.size());
  GlmGenlassoPath r = glm_genlasso_path(
      A, y, weights, offset, code, params, Dc, lambda, /*gamma=*/0.0, sigma0, tol,
      max_irls, max_outer, max_inner);
  return Rcpp::List::create(Rcpp::Named("diagnostics") = diagnostics.to_R(lambda.size()),
      Rcpp::Named("beta") = r.beta, Rcpp::Named("a0") = r.a0,
      Rcpp::Named("kkt") = r.kkt, Rcpp::Named("iter") = r.iter,
      Rcpp::Named("dual") = return_dual ? Rcpp::wrap(r.z_last) : R_NilValue,
      Rcpp::Named("dual_z2") = r.z2);
}

// Adaptive-Sieving GLM generalized-lasso path (gamma = 0). SAME signature as
// glm_genlasso_path_cpp; builds a GlmGenlassoSievePolicy and runs the dedicated
// GLM-genlasso AS driver. Reproduces glm_genlasso_path_cpp's beta/a0 exactly
// (terminates on full GLM dual-feasibility). gamma is accepted for signature
// parity but must be 0 (the R wrapper routes gamma > 0 to the oracle).
// [[Rcpp::export]]
Rcpp::List glm_genlasso_sieve_path_cpp(const Eigen::Map<Eigen::MatrixXd> A,
                                       Eigen::VectorXd y,
                                       Eigen::VectorXd weights,
                                       Eigen::VectorXd offset,
                                       int code, double theta, double var_power,
                                       const Eigen::Map<Eigen::SparseMatrix<double>> D,
                                       Eigen::VectorXd lambda, double gamma,
                                       double sigma0, double tol, int max_irls,
                                       int max_outer, int max_inner,
                                       Rcpp::Nullable<Rcpp::NumericMatrix> warm_beta = R_NilValue) {
  sparsenal::DiagnosticSession diagnostics(lambda.size());
  (void)gamma;  // AS instantiation is gamma == 0; the R wrapper enforces this.
  fglm::FamilyParams params; params.theta = theta; params.var_power = var_power;
  Eigen::MatrixXd Amat = A;
  Eigen::SparseMatrix<double> Dc = D;
  GlmGenlassoSievePolicy pol(Amat, y, weights, offset, code, params, Dc);
  Eigen::MatrixXd wb = warm_beta.isNotNull()
      ? Eigen::MatrixXd(Rcpp::as<Eigen::Map<Eigen::MatrixXd>>(warm_beta.get()))
      : Eigen::MatrixXd();
  const bool prof = glm_prof_on();
  if (prof) glmgen_prof_reset();
  GlmGenlassoPathResult r = glm_as_genlasso_solve_path(
      pol, lambda, sigma0, tol, max_irls, max_outer, max_inner, wb);
  if (prof) glmgen_prof_report("sieve", (int)Amat.rows(), (int)Amat.cols(),
                               (int)Dc.rows(), (int)lambda.size());
  return Rcpp::List::create(Rcpp::Named("diagnostics") = diagnostics.to_R(lambda.size()),
      Rcpp::Named("beta") = r.beta, Rcpp::Named("a0") = r.a0,
      Rcpp::Named("kkt") = r.kkt, Rcpp::Named("iter") = r.iter,
      Rcpp::Named("dual_z2") = r.z2);
}

// Raw CSC design with implicit weighted centering inside the shared IRLS
// path. Tall problems use a dense coefficient Gram formed from the CSC product;
// wide problems use the operator route or the recorded dense-working fallback.
// [[Rcpp::export]]
Rcpp::List sparse_glm_genlasso_path_cpp(
    const Eigen::Map<Eigen::SparseMatrix<double>> A,
    Eigen::VectorXd y, Eigen::VectorXd weights, Eigen::VectorXd offset,
    int code, double theta, double var_power,
    const Eigen::Map<Eigen::SparseMatrix<double>> D,
    Eigen::VectorXd lambda, double gamma, double sigma0, double tol,
    int max_irls, int max_outer, int max_inner, bool return_dual = false,
    Rcpp::Nullable<Rcpp::NumericVector> head_beta = R_NilValue,
    double head_a0 = 0.0,
    Rcpp::Nullable<Rcpp::NumericVector> head_z = R_NilValue) {
  DiagnosticSession diagnostics(lambda.size());
  SparseAffineDesign design(A, VectorXd::Zero(A.cols()), VectorXd::Ones(A.cols()), 1.0);
  fglm::FamilyParams params; params.theta = theta; params.var_power = var_power;
  Eigen::SparseMatrix<double> Dc = D;
  const bool prof = glm_prof_on();
  if (prof) glmgen_prof_reset();
  const GlmGenlassoSpeed speed = glm_genlasso_speed_opts(head_beta, head_a0, head_z);
  const auto r = glm_genlasso_path(design, y, weights, offset, code, params, Dc,
      lambda, gamma, sigma0, tol, max_irls, max_outer, max_inner,
      nullptr, nullptr, nullptr, -1.0, nullptr, &speed);
  if (prof) glmgen_prof_report("sparse-oracle", design.rows(), design.cols(),
                              Dc.rows(), lambda.size());
  return Rcpp::List::create(Rcpp::Named("diagnostics") = diagnostics.to_R(lambda.size()),
      Rcpp::Named("beta") = r.beta, Rcpp::Named("a0") = r.a0,
      Rcpp::Named("kkt") = r.kkt, Rcpp::Named("iter") = r.iter,
      Rcpp::Named("dual") = return_dual ? Rcpp::wrap(r.z_last) : R_NilValue,
      Rcpp::Named("dual_z2") = r.z2);
}

// Sparse full-design products and certificates; sieving materializes only
// the null-space-reduced design, as in the dense driver. The full-path
// fallback retains the implicit CSC working transform where eligible.
// [[Rcpp::export]]
Rcpp::List sparse_glm_genlasso_sieve_path_cpp(
    const Eigen::Map<Eigen::SparseMatrix<double>> A,
    Eigen::VectorXd y, Eigen::VectorXd weights, Eigen::VectorXd offset,
    int code, double theta, double var_power,
    const Eigen::Map<Eigen::SparseMatrix<double>> D,
    Eigen::VectorXd lambda, double gamma, double sigma0, double tol,
    int max_irls, int max_outer, int max_inner,
    Rcpp::Nullable<Rcpp::NumericMatrix> warm_beta = R_NilValue) {
  DiagnosticSession diagnostics(lambda.size());
  (void)gamma;  // The public wrapper selects sieving only for gamma == 0.
  SparseAffineDesign design(A, VectorXd::Zero(A.cols()), VectorXd::Ones(A.cols()), 1.0);
  fglm::FamilyParams params; params.theta = theta; params.var_power = var_power;
  Eigen::SparseMatrix<double> Dc = D;
  GlmGenlassoSievePolicyT<SparseAffineDesign> pol(design, y, weights, offset, code, params, Dc);
  const MatrixXd wb = warm_beta.isNotNull()
      ? MatrixXd(Rcpp::as<Eigen::Map<MatrixXd>>(warm_beta.get())) : MatrixXd();
  const bool prof = glm_prof_on();
  if (prof) glmgen_prof_reset();
  const auto r = glm_as_genlasso_solve_path(pol, lambda, sigma0, tol,
      max_irls, max_outer, max_inner, wb);
  if (prof) glmgen_prof_report("sparse-sieve", design.rows(), design.cols(),
                              Dc.rows(), lambda.size());
  return Rcpp::List::create(Rcpp::Named("diagnostics") = diagnostics.to_R(lambda.size()),
      Rcpp::Named("beta") = r.beta, Rcpp::Named("a0") = r.a0,
      Rcpp::Named("kkt") = r.kkt, Rcpp::Named("iter") = r.iter,
      Rcpp::Named("dual_z2") = r.z2);
}

// Duality-gap refinement (R/genlasso-gap.R): re-solve single points of a GLM
// generalized-lasso path at a tighter tolerance, warm-started from the
// returned (beta, a0) and dual [z1; z2] (columns of X0, a00, Z0); the same
// engine and objective as the path. Denoising (A = NULL) works in the
// intercept-free gauge u = a0 1 + beta, as glm_genlasso_denoise_path_cpp.
namespace {
template <typename Design>
Rcpp::List glm_refine_points(const Design& A, const Eigen::VectorXd& y, const Eigen::VectorXd& w,
    const Eigen::VectorXd& off, int code, const fglm::FamilyParams& params,
    const Eigen::SparseMatrix<double>& D, const Eigen::VectorXd& lambda, double gamma,
    const Eigen::MatrixXd& X0, const Eigen::VectorXd& a00, const Eigen::MatrixXd& Z0,
    double tol, bool gauge) {
  const int p = X0.rows(), m = D.rows(), nl = lambda.size();
  Eigen::MatrixXd Beta(p, nl), Z2(m, nl), Z1(p, nl); Eigen::VectorXd a0(nl), kkt(nl);
  for (int j = 0; j < nl; ++j) {
    Rcpp::checkUserInterrupt();
    Eigen::VectorXd x0 = X0.col(j); double a = a00(j);
    if (gauge) { x0.array() += a; a = 0.0; }
    const Eigen::VectorXd z0 = Z0.col(j);
    GlmGenlassoPath r = glm_genlasso_path(A, y, w, off, code, params, D, lambda.segment(j, 1),
        gamma, 1.0, tol, 200, 200, 100, &x0, &a, &z0);
    Beta.col(j) = r.beta.col(0); a0(j) = r.a0(0); kkt(j) = r.kkt(0);
    if (r.z_last.size() == p + m) { Z1.col(j) = r.z_last.head(p); Z2.col(j) = r.z_last.tail(m); }
    else { Z1.col(j).setConstant(NA_REAL); Z2.col(j).setConstant(NA_REAL); }
  }
  return Rcpp::List::create(Rcpp::Named("beta") = Beta, Rcpp::Named("a0") = a0,
      Rcpp::Named("kkt") = kkt, Rcpp::Named("dual_z1") = Z1, Rcpp::Named("dual_z2") = Z2);
}
}  // namespace

// [[Rcpp::export]]
Rcpp::List glm_genlasso_refine_cpp(Rcpp::Nullable<Rcpp::NumericMatrix> A,
    Rcpp::Nullable<Rcpp::S4> Asparse, Eigen::VectorXd y, Eigen::VectorXd weights,
    Eigen::VectorXd offset, int code, double theta, double var_power,
    const Eigen::Map<Eigen::SparseMatrix<double>> D, Eigen::VectorXd lambda, double gamma,
    Eigen::MatrixXd X0, Eigen::VectorXd a00, Eigen::MatrixXd Z0, double tol) {
  fglm::FamilyParams params; params.theta = theta; params.var_power = var_power;
  const Eigen::SparseMatrix<double> Dc = D;
  if (X0.cols() != lambda.size() || a00.size() != lambda.size() || Z0.cols() != lambda.size() ||
      X0.rows() != Dc.cols() || Z0.rows() != Dc.cols() + Dc.rows())
    Rcpp::stop("glm_genlasso_refine_cpp: dimension mismatch");
  if (A.isNotNull()) {
    const Eigen::MatrixXd Amat = Rcpp::as<Eigen::MatrixXd>(A.get());
    return glm_refine_points(Amat, y, weights, offset, code, params, Dc, lambda, gamma, X0, a00, Z0, tol, false);
  }
  if (Asparse.isNotNull()) {
    const Eigen::Map<Eigen::SparseMatrix<double>> As = Rcpp::as<Eigen::Map<Eigen::SparseMatrix<double>>>(Asparse.get());
    SparseAffineDesign design(As, Eigen::VectorXd::Zero(As.cols()), Eigen::VectorXd::Ones(As.cols()), 1.0);
    return glm_refine_points(design, y, weights, offset, code, params, Dc, lambda, gamma, X0, a00, Z0, tol, false);
  }
  const IdentityDesign Aid((int)y.size());
  return glm_refine_points(Aid, y, weights, offset, code, params, Dc, lambda, 0.0, X0, a00, Z0, tol, true);
}

// ---- genmcp --------------------------------------------------------------
using namespace Rcpp;
using namespace sparsenal;

namespace {

Rcpp::List wrap_genmcp_path(const GenmcpPathResult& r,
                            const Eigen::VectorXd& lambda) {
  const int nl = lambda.size();
  Rcpp::IntegerVector stages(nl), passes(nl), rejected(nl), cold_restarts(nl),
      converged(nl), convex_selected(nl);
  for (int j = 0; j < nl; ++j) {
    stages[j] = r.lla_stages[j];
    passes[j] = r.inner_passes[j];
    rejected[j] = r.rejected[j];
    cold_restarts[j] = r.cold_restarts[j];
    converged[j] = r.converged[j];
    convex_selected[j] = r.convex_selected[j];
  }
  return Rcpp::List::create(
      Rcpp::Named("beta") = r.beta,
      Rcpp::Named("a0") = r.a0,
      Rcpp::Named("lambda") = lambda,
      Rcpp::Named("kkt") = r.kkt,
      Rcpp::Named("objective") = r.objective,
      Rcpp::Named("deviance") = r.deviance,
      Rcpp::Named("lla_stages") = stages,
      Rcpp::Named("npasses") = passes,
      Rcpp::Named("lla_rejected") = rejected,
      Rcpp::Named("cold_restarts") = cold_restarts,
      Rcpp::Named("converged") = converged,
      Rcpp::Named("convex_selected") = convex_selected,
      Rcpp::Named("dual") = r.dual,
      Rcpp::Named("nfit") = r.nfit < 0 ? nl : r.nfit);
}

// path_stop = c(dfmax, pmax, fdev, devmax, nulldev) or NULL (no truncation).
bool make_path_stop(const Rcpp::Nullable<Rcpp::NumericVector>& path_stop, PathStop& st) {
  if (path_stop.isNull()) return false;
  Rcpp::NumericVector v(path_stop.get());
  if (v.size() != 5) Rcpp::stop("path_stop must have 5 entries");
  st.dfmax = (int)v[0]; st.pmax = (int)v[1]; st.fdev = v[2]; st.devmax = v[3]; st.nulldev = v[4];
  return true;
}

}  // namespace

// Optional per-row weights of D (d.weights, positive; R drops zero rows).
static Eigen::VectorXd genmcp_row_weights(const Rcpp::Nullable<Rcpp::NumericVector>& dw, int m) {
  if (dw.isNull()) return Eigen::VectorXd();
  Eigen::VectorXd v = Rcpp::as<Eigen::VectorXd>(dw.get());
  if (v.size() != m || !v.allFinite() || (v.array() <= 0.0).any())
    Rcpp::stop("d_weights must have one positive finite entry per row of D.");
  return v;
}

// Independent-test access to the original analysis-MCP graph certificate.
// [[Rcpp::export]]
double genmcp_certificate_cpp(const Eigen::Map<Eigen::VectorXd> beta,
    const Eigen::Map<Eigen::VectorXd> smooth_grad,
    const Eigen::Map<Eigen::SparseMatrix<double>> D,
    const Eigen::Map<Eigen::VectorXd> analysis_dual, double lambda,
    double gamma, double loss_scale, double intercept_grad = 0.0,
    Rcpp::Nullable<Rcpp::NumericVector> d_weights = R_NilValue) {
  Eigen::SparseMatrix<double> Dc=D;
  const Eigen::VectorXd rw = genmcp_row_weights(d_weights, Dc.rows());
  return genmcp_original_certificate(Dc,Dc*beta,beta,smooth_grad,
      intercept_grad,lambda,gamma,loss_scale,analysis_dual,true,rw.size()?&rw:nullptr);
}

// Generalized MCP Gaussian path on the raw generalized-lasso scale:
//   1/2 ||b - A beta||^2
//     + c * sum_i MCP(|(D beta)_i|; lambda/c, gamma),
// c = ||A||_F^2 / p, the mean curvature per coefficient (genmcp_lla.h).
// Each LLA majorizer is a weighted generalized lasso solved by the existing
// SSNAL engine. The returned KKT is stationarity for the ORIGINAL MCP problem.
// [[Rcpp::export]]
Rcpp::List ssnal_genmcp_lla_path_cpp(
    const Eigen::Map<Eigen::MatrixXd> A,
    const Eigen::Map<Eigen::VectorXd> b,
    const Eigen::Map<Eigen::SparseMatrix<double>> D,
    Eigen::VectorXd lambda, double gamma, double sigma0, double tol,
    int max_lla, int max_outer, int max_inner, Eigen::MatrixXd convex_beta,
    Rcpp::Nullable<Rcpp::NumericVector> path_stop = R_NilValue,
    Rcpp::Nullable<Rcpp::NumericVector> d_weights = R_NilValue) {
  PathStop st; const bool has_stop = make_path_stop(path_stop, st);
  DiagnosticSession diagnostics(lambda.size());
  const Eigen::VectorXd rw = genmcp_row_weights(d_weights, D.rows());
  Eigen::MatrixXd Amat = A;
  Eigen::VectorXd bvec = b;
  Eigen::SparseMatrix<double> Dc = D;
  GenmcpPathResult r = genmcp_gaussian_lla_path(
      Amat, bvec, Dc, lambda, gamma, sigma0, tol, max_lla,
      max_outer, max_inner, convex_beta.cols() ? &convex_beta : nullptr,
      has_stop ? &st : nullptr, rw.size() ? &rw : nullptr);
  Rcpp::List result = wrap_genmcp_path(r, lambda);
  result["diagnostics"] = diagnostics.to_R(lambda.size());
  return result;
}

// Gaussian generalized MCP signal approximator (A = I, x = NULL in R):
//   1/2 ||y - beta||^2 + sum_i MCP(|(D beta)_i|; lambda, gamma)  (c = 1).
// [[Rcpp::export]]
Rcpp::List ssnal_genmcp_denoise_lla_path_cpp(
    const Eigen::Map<Eigen::VectorXd> b,
    const Eigen::Map<Eigen::SparseMatrix<double>> D,
    Eigen::VectorXd lambda, double gamma, double sigma0, double tol,
    int max_lla, int max_outer, int max_inner, Eigen::MatrixXd convex_beta,
    Rcpp::Nullable<Rcpp::NumericVector> path_stop = R_NilValue,
    Rcpp::Nullable<Rcpp::NumericVector> d_weights = R_NilValue) {
  PathStop st; const bool has_stop = make_path_stop(path_stop, st);
  DiagnosticSession diagnostics(lambda.size());
  const Eigen::VectorXd rw = genmcp_row_weights(d_weights, D.rows());
  GenmcpIdentityDesign A; A.p = (int)D.cols();
  Eigen::VectorXd bvec = b;
  Eigen::SparseMatrix<double> Dc = D;
  GenmcpPathResult r = genmcp_gaussian_lla_path(
      A, bvec, Dc, lambda, gamma, sigma0, tol, max_lla,
      max_outer, max_inner, convex_beta.cols() ? &convex_beta : nullptr,
      has_stop ? &st : nullptr, rw.size() ? &rw : nullptr);
  Rcpp::List result = wrap_genmcp_path(r, lambda);
  result["diagnostics"] = diagnostics.to_R(lambda.size());
  return result;
}

// Generalized MCP GLM path on the raw generalized-lasso scale:
//   1/2 dev(y, a0 + A beta + offset)
//     + c * sum_i MCP(|(D beta)_i|; lambda/c, gamma),
// c = (1/p) sum_j sum_i w_i (a_ij - abar_j)^2 with weighted column means
// abar_j (genmcp_glm_design_scale).
// [[Rcpp::export]]
Rcpp::List glm_genmcp_lla_path_cpp(
    const Eigen::Map<Eigen::MatrixXd> A,
    Eigen::VectorXd y, Eigen::VectorXd weights, Eigen::VectorXd offset,
    int code, double theta, double var_power,
    const Eigen::Map<Eigen::SparseMatrix<double>> D,
    Eigen::VectorXd lambda, double gamma, double sigma0, double tol,
    int max_lla, int max_irls, int max_outer, int max_inner,
    double a0_init, Eigen::MatrixXd convex_beta, Eigen::VectorXd convex_a0,
    Rcpp::Nullable<Rcpp::NumericVector> path_stop = R_NilValue,
    Rcpp::Nullable<Rcpp::NumericVector> d_weights = R_NilValue) {
  PathStop st; const bool has_stop = make_path_stop(path_stop, st);
  DiagnosticSession diagnostics(lambda.size());
  const Eigen::VectorXd rw = genmcp_row_weights(d_weights, D.rows());
  Eigen::MatrixXd Amat = A;
  Eigen::SparseMatrix<double> Dc = D;
  fglm::FamilyParams params;
  params.theta = theta;
  params.var_power = var_power;
  GenmcpPathResult r = genmcp_glm_lla_path(
      Amat, y, weights, offset, code, params, Dc, lambda, gamma,
      sigma0, tol, max_lla, max_irls, max_outer, max_inner, a0_init,
      convex_beta.cols() ? &convex_beta : nullptr, &convex_a0,
      has_stop ? &st : nullptr, rw.size() ? &rw : nullptr);
  Rcpp::List result = wrap_genmcp_path(r, lambda);
  result["diagnostics"] = diagnostics.to_R(lambda.size());
  return result;
}

// Sparse Gaussian uses the same LLA path and original MCP certificate. The
// raw sparse Gram is fill-gated; wide/high-fill inputs use the dense oracle.
// [[Rcpp::export]]
Rcpp::List sparse_ssnal_genmcp_lla_path_cpp(
    const Eigen::Map<Eigen::SparseMatrix<double>> A,
    const Eigen::Map<Eigen::VectorXd> b,
    const Eigen::Map<Eigen::SparseMatrix<double>> D,
    Eigen::VectorXd lambda, double gamma, double sigma0, double tol,
    int max_lla, int max_outer, int max_inner, Eigen::MatrixXd convex_beta,
    Rcpp::Nullable<Rcpp::NumericVector> path_stop = R_NilValue,
    Rcpp::Nullable<Rcpp::NumericVector> d_weights = R_NilValue) {
  PathStop st; const bool has_stop = make_path_stop(path_stop, st);
  DiagnosticSession diagnostics(lambda.size());
  const Eigen::VectorXd rw = genmcp_row_weights(d_weights, D.rows());
  const auto r=genmcp_gaussian_lla_path(Eigen::SparseMatrix<double>(A),
      Eigen::VectorXd(b),Eigen::SparseMatrix<double>(D),lambda,gamma,sigma0,
      tol,max_lla,max_outer,max_inner,
      convex_beta.cols() ? &convex_beta : nullptr,
      has_stop ? &st : nullptr, rw.size() ? &rw : nullptr);
  auto result=wrap_genmcp_path(r,lambda);
  result["diagnostics"]=diagnostics.to_R(lambda.size());
  return result;
}

// Sparse GLM retains the raw design and implicit working transforms. Tall
// p<=3000 solves use a dense Gram; wide/larger working designs fall back.
// [[Rcpp::export]]
Rcpp::List sparse_glm_genmcp_lla_path_cpp(
    const Eigen::Map<Eigen::SparseMatrix<double>> A,
    Eigen::VectorXd y, Eigen::VectorXd weights, Eigen::VectorXd offset,
    int code, double theta, double var_power,
    const Eigen::Map<Eigen::SparseMatrix<double>> D,
    Eigen::VectorXd lambda, double gamma, double sigma0, double tol,
    int max_lla, int max_irls, int max_outer, int max_inner,
    double a0_init, Eigen::MatrixXd convex_beta, Eigen::VectorXd convex_a0,
    Rcpp::Nullable<Rcpp::NumericVector> path_stop = R_NilValue,
    Rcpp::Nullable<Rcpp::NumericVector> d_weights = R_NilValue) {
  PathStop st; const bool has_stop = make_path_stop(path_stop, st);
  DiagnosticSession diagnostics(lambda.size());
  const Eigen::VectorXd rw = genmcp_row_weights(d_weights, D.rows());
  SparseAffineDesign design(A,VectorXd::Zero(A.cols()),VectorXd::Ones(A.cols()),1);
  fglm::FamilyParams params;params.theta=theta;params.var_power=var_power;
  const auto r=genmcp_glm_lla_path(design,y,weights,offset,code,params,
      Eigen::SparseMatrix<double>(D),lambda,gamma,sigma0,tol,max_lla,max_irls,
      max_outer,max_inner,a0_init,
      convex_beta.cols() ? &convex_beta : nullptr,&convex_a0,
      has_stop ? &st : nullptr, rw.size() ? &rw : nullptr);
  auto result=wrap_genmcp_path(r,lambda);
  result["diagnostics"]=diagnostics.to_R(lambda.size());
  return result;
}
