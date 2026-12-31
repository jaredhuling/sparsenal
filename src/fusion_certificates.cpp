// [[Rcpp::depends(RcppEigen)]]
// Certificates and refinement for the fusion penalties.
#define SPARSENAL_DEFINE_POLISH
#include "apple_products.h"
#include <RcppEigen.h>
#include "genlasso_polish.h"
#include "genlasso_dual_bvls.h"
#include "glm_gap_refit.h"
#include "ncg_local_gap.h"
#include <Eigen/OrderingMethods>
#include <cstring>

// ---- genlasso_polish -----------------------------------------------------
// Active-set polish of a fitted generalized-lasso path (see inst/include/genlasso_polish.h).
// Large solvers that several files use are compiled here only.

using namespace sparsenal;

namespace {
Rcpp::List polish_path(const PolishDesign& A, const Eigen::VectorXd& y,
    const Eigen::VectorXd& weights, const Eigen::VectorXd& offset, int code,
    double theta, double var_power, const Eigen::SparseMatrix<double>& D,
    const Eigen::VectorXd& lambda, double gamma, Eigen::MatrixXd beta,
    Eigen::VectorXd a0, double tol, const Eigen::VectorXd& kkt0, const Rcpp::List& hints,
    bool accept_any = false) {
  fglm::FamilyParams params; params.theta = theta; params.var_power = var_power;
  const int nl = lambda.size();
  Eigen::VectorXd kkt = Eigen::VectorXd::Constant(nl, NA_REAL);
  Rcpp::IntegerVector accepted(nl), reduced(nl);
  // z2 of accepted points (dual hint of the duality gap), NA elsewhere.
  Eigen::MatrixXd Z2 = Eigen::MatrixXd::Constant(D.rows(), nl, NA_REAL);
  Eigen::MatrixXd Z1 = Eigen::MatrixXd::Constant(beta.rows(), nl, NA_REAL);
  for (int j = 0; j < nl; ++j) {
    Rcpp::checkUserInterrupt();
    // The active-set repair runs only for points the solver left uncertified
    // (kkt0 NA counts as uncertified); the previous lambda's final point seeds it.
    const bool repair = !(kkt0.size() == nl && kkt0(j) <= tol);
    const Eigen::VectorXd prev = j > 0 ? Eigen::VectorXd(beta.col(j - 1)) : Eigen::VectorXd();
    // Dual hints for point j (repair only): a numeric matrix with columns
    // [z1; z2], or NULL (see genlasso_polish_one).
    Eigen::MatrixXd hj;
    if (repair && hints.size() == nl && !Rf_isNull(VECTOR_ELT(hints, j)))
      hj = Rcpp::as<Eigen::MatrixXd>(hints[j]);
    GenlassoPolishResult r = genlasso_polish_one(A, y, weights, offset, code, params, D,
        gamma, lambda(j), beta.col(j), a0(j), tol, 25000000, j > 0 ? &prev : nullptr, repair,
        accept_any, hj.size() ? &hj : nullptr);
    accepted[j] = r.accepted; reduced[j] = r.reduced_dim;
    if (r.accepted) {
      beta.col(j) = r.beta; a0(j) = r.a0; kkt(j) = r.kkt;
      if (r.z.size() == beta.rows() + D.rows()) {
        Z2.col(j) = r.z.tail(D.rows()); Z1.col(j) = r.z.head(beta.rows());
      }
    }
  }
  return Rcpp::List::create(Rcpp::_["beta"] = beta, Rcpp::_["a0"] = a0,
      Rcpp::_["kkt"] = kkt, Rcpp::_["accepted"] = accepted, Rcpp::_["reduced_dim"] = reduced,
      Rcpp::_["dual_z2"] = Z2, Rcpp::_["dual_z1"] = Z1);
}
// Gaussian reduced solves of a tall design use the coefficient Gram,
// (N'X'XN) c = N'X'y - N'clin, instead of a dense n x q image X N and its QR
// (about 16 n q bytes and O(n q^2) work at every lambda). The certificate in
// genlasso_polish_one decides acceptance on both routes, so an inaccurate
// normal-equation solve is rejected rather than returned. The Gram costs
// 8 p^2 bytes once per path; it is used only when that stays within the same
// 512 MB budget as the H0 factor cache, for unit observation weights (the
// reduced solves are unweighted on both routes), and SSNAL_POLISH_GRAM=0
// restores the QR route for A/B measurement.
inline bool polish_use_gram(int code, int n, int p, const Eigen::VectorXd& weights) {
  if (const char* e = std::getenv("SSNAL_POLISH_GRAM")) if (e[0] == '0') return false;
  if (code >= 0 || n < p || p == 0) return false;
  if (8.0 * (double)p * (double)p > 512.0 * 1024.0 * 1024.0) return false;
  return !(weights.size() == n && (weights.array() != 1.0).any());
}
}  // namespace

// code < 0: Gaussian raw objective without intercept; identity = TRUE: A = I.
// [[Rcpp::export]]
Rcpp::List genlasso_polish_dense_cpp(const Eigen::Map<Eigen::MatrixXd> A, Eigen::VectorXd y,
    Eigen::VectorXd weights, Eigen::VectorXd offset, int code, double theta, double var_power,
    const Eigen::Map<Eigen::SparseMatrix<double>> D, Eigen::VectorXd lambda, double gamma,
    Eigen::MatrixXd beta, Eigen::VectorXd a0, double tol, Eigen::VectorXd kkt0, bool identity = false,
    Rcpp::Nullable<Rcpp::List> hints = R_NilValue, bool accept_any = false) {
  PolishDesign design; design.p = D.cols(); design.n = identity ? D.cols() : (int)A.rows();
  if (!identity) design.dense = A.data();
  Eigen::MatrixXd gram; Eigen::VectorXd aty;
  if (!identity && polish_use_gram(code, design.n, design.p, weights)) {
    gram = Eigen::MatrixXd::Zero(design.p, design.p);
    sparsenal::add_gram(gram, A.transpose());
    gram.triangularView<Eigen::StrictlyUpper>() = gram.transpose();
    aty = A.transpose() * y;
    design.gram = &gram; design.aty = &aty;
  }
  const Eigen::SparseMatrix<double> Ds = D;
  return polish_path(design, y, weights, offset, code, theta, var_power, Ds, lambda, gamma, beta, a0, tol, kkt0,
      hints.isNotNull() ? Rcpp::List(hints.get()) : Rcpp::List(), accept_any);
}

// [[Rcpp::export]]
Rcpp::List genlasso_polish_sparse_cpp(const Eigen::Map<Eigen::SparseMatrix<double>> A, Eigen::VectorXd y,
    Eigen::VectorXd weights, Eigen::VectorXd offset, int code, double theta, double var_power,
    const Eigen::Map<Eigen::SparseMatrix<double>> D, Eigen::VectorXd lambda, double gamma,
    Eigen::MatrixXd beta, Eigen::VectorXd a0, double tol, Eigen::VectorXd kkt0,
    Rcpp::Nullable<Rcpp::List> hints = R_NilValue, bool accept_any = false) {
  const Eigen::SparseMatrix<double> As = A, Ds = D;
  PolishDesign design; design.p = D.cols(); design.n = As.rows(); design.sparse = &As;
  Eigen::MatrixXd gram; Eigen::VectorXd aty;
  if (polish_use_gram(code, design.n, design.p, weights)) {
    gram = Eigen::MatrixXd(Eigen::SparseMatrix<double>(As.transpose() * As));
    gram.triangularView<Eigen::StrictlyUpper>() = gram.transpose();
    aty = As.transpose() * y;
    design.gram = &gram; design.aty = &aty;
  }
  return polish_path(design, y, weights, offset, code, theta, var_power, Ds, lambda, gamma, beta, a0, tol, kkt0,
      hints.isNotNull() ? Rcpp::List(hints.get()) : Rcpp::List(), accept_any);
}

// ---- genlasso_gap --------------------------------------------------------
// Duality-gap refinement of Gaussian generalized-lasso points:
// the dual bounded least-squares solve of inst/include/genlasso_dual_bvls.h.

using namespace sparsenal;

// Refine the points `idx` (1-based columns of beta) of a Gaussian
// generalized-lasso path, 1/2 ||b - A beta||^2 + lam (gamma ||beta||_1 + ||D beta||_1).
// `R` is the p x p upper-triangular factor of A (A = Q R, full column rank) and
// `c` = R^{-T} A'b; for denoising pass R = diag(sqrt(w)) (identity without
// weights) and c = sqrt(w) * y. `U0` holds the warm duals [z1; z2] (gamma > 0)
// or z2 (gamma = 0), one column per refined point, in the sign convention
// A'(b - A beta) = z1 + D'z2. `max_flops` bounds the total work over all
// points. Returns, per point, beta(u) and u (feasible; optimal unless the
// budget ran out).
// [[Rcpp::export]]
Rcpp::List genlasso_dual_refine_cpp(const Eigen::Map<Eigen::MatrixXd> R,
    const Eigen::Map<Eigen::VectorXd> c, const Eigen::Map<Eigen::SparseMatrix<double>> D,
    const Eigen::Map<Eigen::VectorXd> lambda, double gamma,
    const Eigen::Map<Eigen::MatrixXd> U0, int max_iter = 0, double max_flops = 5e10) {
  const int p = D.cols(), m = D.rows(), nl = lambda.size();
  const bool lasso_part = gamma > 0.0;
  const int q = lasso_part ? p + m : m;
  if (R.rows() != p || R.cols() != p || c.size() != p || U0.rows() != q || U0.cols() != nl)
    Rcpp::stop("genlasso_dual_refine_cpp: dimension mismatch");
  // M = R^{-T} K', K = [I; D] or D: solve R' M = K'.
  MatrixXd Kt = MatrixXd::Zero(p, q);
  if (lasso_part) Kt.leftCols(p).setIdentity();
  if (m) Kt.rightCols(m) = MatrixXd(Eigen::SparseMatrix<double>(D.transpose()));
  MatrixXd M = Kt;
  if (q) R.transpose().triangularView<Eigen::Lower>().solveInPlace(M);
  if (max_iter <= 0) max_iter = 10 * q + 100;
  Eigen::MatrixXd beta(p, nl), U(q, nl);
  double flops_left = max_flops;    // total work budget over all points
  for (int j = 0; j < nl; ++j) {
    Rcpp::checkUserInterrupt();
    const double lam = lambda(j);
    VectorXd lo(q), hi(q);
    for (int k = 0; k < q; ++k) {
      const double w = (lasso_part && k < p) ? gamma * lam : lam;
      lo(k) = -w; hi(k) = w;
    }
    if (!q) {
      // With no dual variables the primal is ordinary least squares.
      VectorXd rb = c;
      R.triangularView<Eigen::Upper>().solveInPlace(rb);
      beta.col(j) = rb;
      continue;
    }
    BvlsResult r = bvls_solve(M, c, lo, hi, U0.col(j), max_iter, &flops_left);
    VectorXd rb = c - M * r.u;                 // R beta = c - M u
    R.triangularView<Eigen::Upper>().solveInPlace(rb);
    beta.col(j) = rb; U.col(j) = r.u;
  }
  return Rcpp::List::create(Rcpp::_["beta"] = beta, Rcpp::_["dual"] = U,
                            Rcpp::_["flops_used"] = max_flops - flops_left);
}

// ---- GLM generalized lasso (R/genlasso-gap.R, .genlasso_glm_gap) ----

// glm_score_scale and the refit itself: inst/include/glm_gap_refit.h.
// [[Rcpp::export]]
Rcpp::List glm_gap_refit_cpp(const Eigen::Map<Eigen::MatrixXd> M,
    const Eigen::Map<Eigen::VectorXd> eta0, const Eigen::Map<Eigen::VectorXd> y,
    const Eigen::Map<Eigen::VectorXd> pw, const Eigen::Map<Eigen::VectorXd> off,
    int code, double theta, double var_power,
    Rcpp::Nullable<Rcpp::NumericVector> lin = R_NilValue, int max_iter = 50) {
  fglm::FamilyParams params; params.theta = theta; params.var_power = var_power;
  const int k = M.cols();
  VectorXd lv = VectorXd::Zero(k);
  if (lin.isNotNull()) {
    lv = Rcpp::as<VectorXd>(lin.get());
    if (lv.size() != k) Rcpp::stop("glm_gap_refit_cpp: lin must have ncol(M) entries");
  }
  const GlmGapRefit r = glm_gap_refit(M, VectorXd(eta0), VectorXd(y), VectorXd(pw), VectorXd(off),
                                      code, params, lv, max_iter);
  if (!r.valid) return Rcpp::List::create(Rcpp::_["valid"] = false);
  return Rcpp::List::create(Rcpp::_["valid"] = true, Rcpp::_["eta"] = r.eta,
      Rcpp::_["score_ok"] = r.score_ok, Rcpp::_["uscale"] = r.uscale,
      Rcpp::_["delta"] = r.delta, Rcpp::_["u"] = r.u, Rcpp::_["loss0"] = r.loss0,
      Rcpp::_["loss"] = r.loss, Rcpp::_["score"] = r.score);
}

// Fenchel-Young term (inst/include/glm_gap_refit.h, glm_gap_fenchel_young).
// [[Rcpp::export]]
double glm_gap_fenchel_young_cpp(const Eigen::Map<Eigen::VectorXd> eta,
    const Eigen::Map<Eigen::VectorXd> y, const Eigen::Map<Eigen::VectorXd> pw,
    const Eigen::Map<Eigen::VectorXd> off, int code, double theta, double var_power, double s) {
  fglm::FamilyParams params; params.theta = theta; params.var_power = var_power;
  const double fy = glm_gap_fenchel_young(VectorXd(eta), VectorXd(y), VectorXd(pw), VectorXd(off),
                                          code, params, s);
  return std::isfinite(fy) ? fy : R_PosInf;
}

// Separable Lagrangian minimizer for GLM denoising (A = I): minimize
// sum_i [phi_i(eta_i + off_i) + lin_i (eta_i - eta0_i)] coordinate by
// coordinate, phi_i = 1/2 pw_i dev_i, by Newton steps with the observed
// curvature (central difference of phi_i') and per-coordinate step halving on
// phi_i + lin_i eta_i. This replaces the dense n x n identity design that
// glm_gap_refit_cpp would need. Returns eta, u =
// phi'(eta + off) (raw scale), the loss at eta0 and at eta, and the largest
// |u_i + lin_i| relative to sum |u_i|.
// [[Rcpp::export]]
Rcpp::List glm_gap_diag_refit_cpp(const Eigen::Map<Eigen::VectorXd> eta0,
    const Eigen::Map<Eigen::VectorXd> y, const Eigen::Map<Eigen::VectorXd> pw,
    const Eigen::Map<Eigen::VectorXd> off, int code, double theta, double var_power,
    const Eigen::Map<Eigen::VectorXd> lin, int max_iter = 100) {
  fglm::FamilyParams params; params.theta = theta; params.var_power = var_power;
  const int n = eta0.size();
  if (y.size() != n || pw.size() != n || off.size() != n || lin.size() != n)
    Rcpp::stop("glm_gap_diag_refit_cpp: dimension mismatch");
  // phi_i and phi_i' at one coordinate (raw scale).
  Eigen::ArrayXd ea(1), mu(1), me(1), var(1), yy(1), ww(1);
  auto phi1 = [&](int i, double t, double& d) -> double {
    ea(0) = t + off(i); yy(0) = y(i); ww(0) = pw(i);
    if (!fglm::valideta(code, params, ea)) return std::numeric_limits<double>::quiet_NaN();
    fglm::linkinv(code, params, ea, mu);
    if (!fglm::validmu(code, params, mu)) return std::numeric_limits<double>::quiet_NaN();
    fglm::mu_eta(code, params, ea, me); fglm::variance(code, params, mu, var);
    d = pw(i) * (mu(0) - y(i)) * me(0) / var(0);
    return 0.5 * fglm::dev_resids_sum(code, params, yy, mu, ww);
  };
  VectorXd eta = eta0, u(n);
  double loss0 = 0.0, loss = 0.0;
  bool valid = true;
  for (int i = 0; i < n && valid; ++i) {
    double d; const double f0 = phi1(i, eta0(i), d);
    if (!std::isfinite(f0) || !std::isfinite(d)) { valid = false; break; }
    loss0 += f0;
    if (!(pw(i) > 0.0)) { u(i) = 0.0; continue; }
    double t = eta0(i), f = f0 + lin(i) * t, g = d + lin(i);
    for (int it = 0; it < max_iter; ++it) {
      if (!(std::abs(g) > 1e-15 * (std::abs(d) + std::abs(lin(i))))) break;
      const double h = 1e-5 * (1.0 + std::abs(t));
      double dp, dm;
      const double fp = phi1(i, t + h, dp), fm = phi1(i, t - h, dm);
      double curv = (std::isfinite(fp) && std::isfinite(fm)) ? (dp - dm) / (2.0 * h) : NAN;
      if (!(curv > 0.0) || !std::isfinite(curv)) curv = std::abs(g) + 1.0;
      double step = -g / curv, a = 1.0; bool ok = false;
      for (int ls = 0; ls < 40; ++ls, a *= 0.5) {
        double dn; const double fn0 = phi1(i, t + a * step, dn);
        if (!std::isfinite(fn0) || !std::isfinite(dn)) continue;
        const double fn = fn0 + lin(i) * (t + a * step), gn = dn + lin(i);
        if (fn < f || std::abs(gn) < 0.5 * std::abs(g)) {   // as glm_gap_refit_cpp
          t += a * step; f = fn; g = gn; d = dn; ok = true; break;
        }
      }
      if (!ok) break;
    }
    eta(i) = t; u(i) = d;
  }
  if (!valid) return Rcpp::List::create(Rcpp::_["valid"] = false);
  double su = 0.0, mx = 0.0;
  for (int i = 0; i < n; ++i) {
    double d; loss += phi1(i, eta(i), d);
    su += std::abs(u(i)); mx = std::max(mx, (pw(i) > 0.0) ? std::abs(u(i) + lin(i)) : 0.0);
  }
  const VectorXd yv = y, pwv = pw;
  GlmLassoEval ef = glm_eval_at_eta(yv, pwv, code, params, VectorXd(eta + off));
  const VectorXd usc = ef.valid ? glm_score_scale(ef, yv) : VectorXd::Zero(n);
  return Rcpp::List::create(Rcpp::_["valid"] = std::isfinite(loss), Rcpp::_["eta"] = eta,
      Rcpp::_["uscale"] = usc,
      Rcpp::_["u"] = u, Rcpp::_["loss0"] = loss0, Rcpp::_["loss"] = loss,
      Rcpp::_["score"] = mx / (su > 0 ? su : 1.0));
}

// Column sums of |x| and |x|'|y| for a dense design without forming abs(x)
// (an n x p copy): the rounding scales of the duality gap (R/genlasso-gap.R).
// [[Rcpp::export]]
Rcpp::List abs_col_stats_cpp(const Eigen::Map<Eigen::MatrixXd> x, const Eigen::Map<Eigen::VectorXd> y) {
  const int n = x.rows(), p = x.cols();
  if (y.size() != n) Rcpp::stop("abs_col_stats_cpp: dimension mismatch");
  Eigen::VectorXd cs(p), aty(p);
  for (int j = 0; j < p; ++j) {
    double a = 0.0, b = 0.0;
    for (int i = 0; i < n; ++i) { const double v = std::abs(x(i, j)); a += v; b += v * std::abs(y(i)); }
    cs(j) = a; aty(j) = b;
  }
  return Rcpp::List::create(Rcpp::_["colsum"] = cs, Rcpp::_["aty"] = aty);
}

// x B for a dense or a sparse B, and x'B. R's own product uses the BLAS that R
// was built with, which is slow for large x in a standard installation.
// [[Rcpp::export]]
Eigen::MatrixXd dense_product_cpp(const Eigen::Map<Eigen::MatrixXd> x, const Eigen::Map<Eigen::MatrixXd> B, bool transpose) {
  if (B.rows() != (transpose ? x.rows() : x.cols())) Rcpp::stop("dense_product_cpp: dimension mismatch");
  if (transpose) return x.transpose() * B;
  return x * B;
}

// [[Rcpp::export]]
Eigen::MatrixXd dense_sparse_product_cpp(const Eigen::Map<Eigen::MatrixXd> x, const Eigen::Map<Eigen::SparseMatrix<double>> B) {
  if (B.rows() != x.cols()) Rcpp::stop("dense_sparse_product_cpp: dimension mismatch");
  Eigen::MatrixXd out = Eigen::MatrixXd::Zero(x.rows(), B.cols());
  for (int j = 0; j < B.cols(); ++j)
    for (Eigen::Map<Eigen::SparseMatrix<double>>::InnerIterator it(B, j); it; ++it) out.col(j) += it.value() * x.col(it.row());
  return out;
}

// Residuals R = y - x B and scores V = x'R of a whole path of coefficient
// vectors (columns of B), in two matrix products.
// [[Rcpp::export]]
Rcpp::List path_residual_score_cpp(const Eigen::Map<Eigen::MatrixXd> x,
    const Eigen::Map<Eigen::VectorXd> y, const Eigen::Map<Eigen::MatrixXd> B) {
  if (y.size() != x.rows() || B.rows() != x.cols()) Rcpp::stop("path_residual_score_cpp: dimension mismatch");
  Eigen::MatrixXd R = -(x * B);
  R.colwise() += y;
  Eigen::MatrixXd V = x.transpose() * R;
  return Rcpp::List::create(Rcpp::_["r"] = R, Rcpp::_["v"] = V);
}

// Symbolic fill of a sparse Cholesky factor (inst/include/glm_gap_refit.h,
// chol_fill_estimate). A: a symmetric matrix (both triangles stored).
// [[Rcpp::export]]
double chol_fill_estimate_cpp(const Eigen::Map<Eigen::SparseMatrix<double>> A, double cap) {
  const int n = A.cols();
  if (A.rows() != n) Rcpp::stop("chol_fill_estimate_cpp: A must be square");
  return chol_fill_estimate(Eigen::SparseMatrix<double>(A), cap);
}

// Bounded least squares min 1/2 ||M u - c||^2, lo <= u <= hi (bounds may be
// infinite), by the active-set solve of inst/include/genlasso_dual_bvls.h,
// one column of U0 (warm starts) per problem sharing M, c and the bounds
// lo, hi (one column each). Used for the exact dual of the convex majorant of
// generalized TWIN denoising (R/nonconvex-gen-gap.R), whose smooth
// rows enter as unbounded variables with extra rows of M.
// [[Rcpp::export]]
Rcpp::List ncg_bvls_cpp(const Eigen::Map<Eigen::MatrixXd> M, const Eigen::Map<Eigen::VectorXd> c,
                        const Eigen::Map<Eigen::VectorXd> lo, const Eigen::Map<Eigen::VectorXd> hi,
                        const Eigen::Map<Eigen::VectorXd> u0, double max_flops = 5e10) {
  const int q = M.cols();
  if (c.size() != M.rows() || lo.size() != q || hi.size() != q || u0.size() != q)
    Rcpp::stop("ncg_bvls_cpp: dimension mismatch");
  double flops_left = max_flops;
  BvlsResult r = bvls_solve(MatrixXd(M), VectorXd(c), VectorXd(lo), VectorXd(hi), VectorXd(u0),
                            10 * q + 100, &flops_left);
  return Rcpp::List::create(Rcpp::_["u"] = r.u, Rcpp::_["converged"] = r.converged,
                            Rcpp::_["flops_used"] = max_flops - flops_left);
}

// ---- ncg_local_gap -------------------------------------------------------
// R access to the C++ local-gap certificate of the MCP penalties
// (inst/include/ncg_local_gap.h), used by .ncg_certify (R/nonconvex-gen-gap.R).

using namespace sparsenal;

// Path-level data of one .ncg_certify call. route: 0 denoising, 1 Gaussian
// regression, 2 GLM (single rows). x: the dense design on the engine's scale
// (NULL for denoising); gid: 1-based group of each row of D; wo: denoising
// weights; pw, off, code, theta, var_power: the GLM data; B_ok: whether the R
// evaluation would try the Lagrangian dual point (B) after the refit bound.
// [[Rcpp::export]]
SEXP ncg_gap_ctx_cpp(int route, Rcpp::Nullable<Rcpp::NumericMatrix> x, const Eigen::Map<Eigen::VectorXd> y,
                     const Eigen::Map<Eigen::SparseMatrix<double>> D, const Eigen::Map<Eigen::VectorXi> gid,
                     const Eigen::Map<Eigen::VectorXd> gw, bool single, double gamma, double c,
                     Rcpp::Nullable<Rcpp::NumericVector> wo = R_NilValue, int code = 0, double theta = 0.0,
                     double var_power = 0.0, Rcpp::Nullable<Rcpp::NumericVector> pw = R_NilValue,
                     Rcpp::Nullable<Rcpp::NumericVector> off = R_NilValue, bool B_ok = false) {
  Rcpp::XPtr<NcgGapContext> ctx(new NcgGapContext, true, Rcpp::wrap("ncg_gap_ctx"));
  NcgGapContext& C = *ctx;
  C.route = route; C.D = D; C.D.makeCompressed(); C.m = D.rows(); C.p = D.cols();
  C.gid = gid.array() - 1; C.gw = gw; C.G = gw.size(); C.single = single;
  C.gamma = gamma; C.c = c; C.y = y;
  if (C.gid.size() != C.m || (C.m > 0 && (C.gid.minCoeff() < 0 || C.gid.maxCoeff() >= C.G)))
    Rcpp::stop("ncg_gap_ctx_cpp: bad groups");
  if (route == 0) {
    C.n = C.p;
    C.wo = wo.isNotNull() ? Rcpp::as<Eigen::VectorXd>(wo.get()) : Eigen::VectorXd::Ones(C.p);
    if (C.wo.size() != C.p || y.size() != C.p) Rcpp::stop("ncg_gap_ctx_cpp: dimension mismatch");
    return ctx;
  }
  if (x.isNull()) Rcpp::stop("ncg_gap_ctx_cpp: x required");
  // x is mapped, not copied; C.xr keeps the R matrix alive with the context.
  C.xr = Rcpp::NumericMatrix(x.get());
  C.n = C.xr.nrow();
  new (&C.x) Eigen::Map<const Eigen::MatrixXd>(C.xr.begin(), C.xr.nrow(), C.xr.ncol());
  if (C.x.cols() != C.p || y.size() != C.n) Rcpp::stop("ncg_gap_ctx_cpp: dimension mismatch");
  // x'x (8 p^2 bytes) only for tall designs with p up to about 4000, where the
  // Gaussian engine forms A'A itself; otherwise the Gram matrices come from
  // A N (n x k), as in R.
  C.use_gram = C.n >= C.p && 8.0 * C.p * C.p <= NcgGapContext::ncg_gram_bytes;
  if (C.use_gram) {
    C.XtX = Eigen::MatrixXd::Zero(C.p, C.p);
    sparsenal::add_gram(C.XtX, C.x.transpose());
    C.XtX = C.XtX.selfadjointView<Eigen::Lower>();
  }
  C.Acol1 = C.x.cwiseAbs().colwise().sum().maxCoeff();
  if (route == 2) {
    if (C.use_gram) C.xt1 = C.x.transpose() * Eigen::VectorXd::Ones(C.n);
    C.code = code; C.params.theta = theta; C.params.var_power = var_power;
    C.pw = pw.isNotNull() ? Rcpp::as<Eigen::VectorXd>(pw.get()) : Eigen::VectorXd::Ones(C.n);
    C.off = off.isNotNull() ? Rcpp::as<Eigen::VectorXd>(off.get()) : Eigen::VectorXd::Zero(C.n);
    C.B_ok = B_ok;
    if (C.pw.size() != C.n || C.off.size() != C.n) Rcpp::stop("ncg_gap_ctx_cpp: weights and offset need length n");
  }
  return ctx;
}

// Local gap at the columns of B (intercepts a0) with analysis hints Z (one
// column per point). status 0: the value is final; 1: the R evaluation
// decides (rel is then Inf). xi: the hint the bound used (projected for
// denoising).
// [[Rcpp::export]]
Rcpp::List ncg_gap_points_cpp(SEXP ctx_, const Eigen::Map<Eigen::MatrixXd> B, const Eigen::Map<Eigen::VectorXd> a0,
                              const Eigen::Map<Eigen::VectorXd> lambda, const Eigen::Map<Eigen::MatrixXd> Z,
                              double tl) {
  Rcpp::XPtr<NcgGapContext> ctx(ctx_);
  SEXP tag = R_ExternalPtrTag(ctx_);
  if (ctx.get() == nullptr || TYPEOF(tag) != STRSXP || Rf_length(tag) != 1 ||
      std::strcmp(CHAR(STRING_ELT(tag, 0)), "ncg_gap_ctx") != 0)
    Rcpp::stop("ncg_gap_points_cpp: not a local-gap context (or one restored from a saved session)");
  NcgGapContext& C = *ctx;
  const int nl = B.cols();
  if (B.rows() != C.p || Z.rows() != C.m || Z.cols() != nl || a0.size() != nl || lambda.size() != nl)
    Rcpp::stop("ncg_gap_points_cpp: dimension mismatch");
  Rcpp::IntegerVector status(nl);
  Rcpp::NumericVector rel(nl), bound(nl), F(nl), loss(nl);
  Eigen::MatrixXd xi(C.m, nl);
  for (int j = 0; j < nl; ++j) {
    const NcgGapResult r = C.point(B.col(j), a0(j), lambda(j), Z.col(j), tl);
    status[j] = r.status; rel[j] = r.rel; bound[j] = r.bound; F[j] = r.F; loss[j] = r.loss;
    xi.col(j) = r.xi.size() == C.m ? r.xi : Eigen::VectorXd(Z.col(j));
  }
  return Rcpp::List::create(Rcpp::_["status"] = status, Rcpp::_["rel"] = rel, Rcpp::_["bound"] = bound,
                            Rcpp::_["F"] = F, Rcpp::_["loss"] = loss, Rcpp::_["xi"] = xi);
}
