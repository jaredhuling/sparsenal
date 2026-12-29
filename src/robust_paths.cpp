// [[Rcpp::depends(RcppEigen)]]
// Paths with the Huber loss.
#include "apple_products.h"
#include <RcppEigen.h>
#include "huber_reduced.h"
#include "huber_path.h"
#include "huber_analysis.h"
#include "huber_support_newton.h"
#include "groupfused_twin.h"
#include "ssnal_engine_groupfused.h"

// ---- huber_reduced -------------------------------------------------------
// One penalized Huber fit on an n x p design (the intercept, if any, is a
// column whose group has weight 0). gid is 0-based.
// [[Rcpp::export(.robust_reduced_solve_cpp)]]
Rcpp::List robust_reduced_solve_cpp(const Eigen::Map<Eigen::MatrixXd> X, const Eigen::VectorXd& y,
                                    const Eigen::VectorXd& delta, const std::vector<int>& gid,
                                    const Eigen::VectorXd& mu, const Eigen::VectorXd& start,
                                    double sigma_b, double sigma_o, double tol, int max_outer, int max_inner) {
  huber_reduced::ConstMap XC(X.data(), X.rows(), X.cols());
  huber_reduced::Solver s(XC, y, delta, gid, mu);
  huber_reduced::Result r = s.solve(start, sigma_b, sigma_o, tol, max_outer, max_inner);
  return Rcpp::List::create(Rcpp::Named("beta") = r.b, Rcpp::Named("kkt") = r.kkt, Rcpp::Named("ok") = r.ok,
    Rcpp::Named("outer") = r.outer, Rcpp::Named("inner") = r.inner, Rcpp::Named("max_active") = r.maxA,
    Rcpp::Named("sigma_b") = r.sb, Rcpp::Named("sigma_o") = r.so);
}

// One penalized Huber fit with the penalty on D b, D any sparse matrix (graphs
// with cycles). G = X'X; gid is 0-based over the rows of D.
// [[Rcpp::export(.robust_analysis_solve_cpp)]]
Rcpp::List robust_analysis_solve_cpp(const Eigen::Map<Eigen::MatrixXd> X, const Eigen::Map<Eigen::MatrixXd> G,
                                     const Eigen::VectorXd& y, const Eigen::VectorXd& delta,
                                     const Eigen::SparseMatrix<double>& D, const std::vector<int>& gid,
                                     const Eigen::VectorXd& mu, const Eigen::VectorXd& start, const Eigen::VectorXd& dual,
                                     double sigma_b, double sigma_o, double sigma_z, double tol, int max_outer, int max_inner) {
  huber_analysis::ConstMap XC(X.data(), X.rows(), X.cols()), GC(G.data(), G.rows(), G.cols());
  const huber_analysis::RowMat DR = D;
  huber_analysis::Solver s(XC, GC, y, delta, DR, gid, mu);
  huber_analysis::Result r = s.solve(start, dual, sigma_b, sigma_o, sigma_z, tol, max_outer, max_inner);
  return Rcpp::List::create(Rcpp::Named("beta") = r.b, Rcpp::Named("dual") = r.z, Rcpp::Named("kkt") = r.kkt,
    Rcpp::Named("ok") = r.ok, Rcpp::Named("outer") = r.outer, Rcpp::Named("inner") = r.inner);
}

// Newton steps with the zero groups held at zero for the MCP (kind 0) and TWIN
// (kind 1: twin.a, 2: twin.b) penalties on B b. at: 0-based first row of each
// group, followed by the number of rows.
// [[Rcpp::export(.robust_support_newton_cpp)]]
Rcpp::List robust_support_newton_cpp(const Eigen::Map<Eigen::MatrixXd> X, const Eigen::VectorXd& y,
                                     const Eigen::VectorXd& delta, const Eigen::SparseMatrix<double>& B,
                                     const std::vector<int>& at, const Eigen::VectorXd& mu,
                                     const Eigen::VectorXd& par, int kind, bool coord,
                                     Eigen::VectorXd start, double tol, int max_steps) {
  huber_support::ConstMap XC(X.data(), X.rows(), X.cols());
  const huber_support::RowMat BR = B;
  const huber_support::BlockPenalty pen{kind, sparsenal::TwinPenalty{kind == 1 ? 0 : 1, 1.0}};
  huber_support::Newton s(XC, y, delta, BR, at, mu, par, pen, coord);
  const huber_support::Result r = s.run(start, tol, max_steps);
  return Rcpp::List::create(Rcpp::Named("beta") = start, Rcpp::Named("steps") = r.steps,
    Rcpp::Named("converged") = r.converged, Rcpp::Named("value") = r.value);
}

// Points of a path of penalized Huber fits with separable penalties
// lambda q_j |b_j|, for decreasing lambda. Column l of beta is a starting value
// for lambda[l]; the path ends at the first point that is not reached.
// [[Rcpp::export(.robust_separable_path_cpp)]]
Rcpp::List robust_separable_path_cpp(const Eigen::Map<Eigen::MatrixXd> X, const Eigen::VectorXd& y,
                                     const Eigen::VectorXd& delta, const Eigen::VectorXd& q,
                                     const Eigen::VectorXd& lambda, const Eigen::VectorXd& start,
                                     double lambda_start, double tol, int max_steps) {
  huber_path::ConstMap XC(X.data(), X.rows(), X.cols());
  huber_path::Path s(XC, y, delta, q);
  Eigen::MatrixXd B(X.cols(), lambda.size()); Eigen::VectorXd b = start;
  Rcpp::IntegerVector steps(lambda.size()); int done = 0; double previous = lambda_start;
  for (int l = 0; l < lambda.size(); ++l) {
    const int before = s.steps;
    const bool ok = s.solve(lambda(l), previous, tol, max_steps, b);
    steps[l] = s.steps - before;
    if (!ok) break;
    B.col(l) = b; previous = lambda(l); done = l + 1;
  }
  return Rcpp::List::create(Rcpp::Named("beta") = B.leftCols(done), Rcpp::Named("points") = done, Rcpp::Named("steps") = steps);
}

// X b (over the nonzero entries of b) and X's for a dense design.
// [[Rcpp::export(.robust_dense_xb_cpp)]]
Eigen::VectorXd robust_dense_xb_cpp(const Eigen::Map<Eigen::MatrixXd> X, const Eigen::VectorXd& b) {
  Eigen::VectorXd out = Eigen::VectorXd::Zero(X.rows());
  for (int j = 0; j < X.cols(); ++j) if (b(j) != 0) out.noalias() += b(j) * X.col(j);
  return out;
}
// [[Rcpp::export(.robust_dense_xs_cpp)]]
Eigen::VectorXd robust_dense_xs_cpp(const Eigen::Map<Eigen::MatrixXd> X, const Eigen::VectorXd& s) {
  return X.transpose() * s;
}

// ---- robust_twin ---------------------------------------------------------
// TWIN shape quantities for the Huber TWIN stages (R/robust-twin.R), from the
// same definitions the Gaussian solvers use: rho, rho', the sharp quadratic
// curvature at each t (used where t > tau), and the scalar prox
// argmin_r (r - v)^2 / 2 + step * rho(|r|) at each v.
// [[Rcpp::export(.robust_twin_shape_cpp)]]
Rcpp::List robust_twin_shape(const Eigen::Map<Eigen::VectorXd> t, int variant, double tau) {
  const sparsenal::TwinPenalty pen{variant, tau};
  const double kappa = variant == 0 ? 1.0 / (tau * tau) : 2.0 / (tau * tau);
  const int n = t.size();
  Eigen::VectorXd rho(n), d1(n), ks(n);
  for (int i = 0; i < n; ++i) {
    rho(i) = pen.rho(t(i));
    d1(i) = t(i) > 0.0 ? pen.rho_prime(t(i)) : 2.0 / tau;
    ks(i) = t(i) > tau ? sparsenal::twin_kappa_sharp(pen, tau, kappa, t(i)) : NA_REAL;
  }
  return Rcpp::List::create(Rcpp::Named("rho") = rho, Rcpp::Named("d1") = d1,
                            Rcpp::Named("kappa_sharp") = ks);
}

// [[Rcpp::export(.robust_twin_prox_cpp)]]
Eigen::VectorXd robust_twin_prox(const Eigen::Map<Eigen::VectorXd> v, const Eigen::Map<Eigen::VectorXd> step,
                                 int variant, double tau) {
  const sparsenal::TwinPenalty pen{variant, tau};
  Eigen::VectorXd out(v.size());
  for (int i = 0; i < v.size(); ++i) out(i) = pen.prox_scalar(v(i), step(i));
  return out;
}

// ---- robust_workspace ----------------------------------------------------
// One analysis fold owns this workspace. The quadratic is fixed. Penalty operators,
// proximal sets, sigma-dependent factors and iterates are never cached here.
//
// The Huber augmentation A = [W^{1/2} X, I] has p = p0 + n columns, so it is
// always wider than tall and the generic shape dispatch would take the y-form.
// When the original design is not wide (n >= p0, i.e. 2n >= p) the y-form
// stalls at large lambda: its Newton decrease of the augmented Lagrangian
// falls below that value's rounding error, the line search accepts steps of
// 1e-8, and every outer iteration exhausts max_inner (n = 300, p0 = 101:
// 9429 Newton steps, 20 s). The z-form on the same problem took 28 Newton
// steps (0.08 s), and was not slower on any such design in a 4-penalty,
// 3-alpha grid; on wide designs (p0 > n) the y-form was faster. The p cap
// bounds the dense Gram and its Cholesky factor at about 128 MB each.
static const int ROBUST_DENSE_Z_PMAX = 4000;

struct RobustWorkspace {
  Eigen::SparseMatrix<double> gram;
  // Membership can recur across lambda and nonconvex stages. A zero
  // lambda drops the coefficient groups, so validate the full row map.
  sparsenal::GfGroups groups{};
  const sparsenal::GfGroups& penalty_groups(const Eigen::VectorXi& id,
                                            const Eigen::VectorXd& weights) {
    if (groups.gid.size() != id.size() || groups.w.size() != weights.size() ||
        !(groups.gid.array() == id.array()).all())
      groups = sparsenal::gf_make_groups(id, weights);
    else groups.w = weights;
    return groups;
  }
  Eigen::VectorXd b, atb;
  Eigen::MatrixXd dense, aat, dgram;
  int n, p;
  bool sparse, dense_z;
  RobustWorkspace(const Eigen::SparseMatrix<double>& a, const Eigen::VectorXd& y)
    : b(y), n(a.rows()), p(a.cols()), dense_z(false) {
    // A row with k stored entries places k^2 entries in A'A, so the densest
    // row bounds the Gram's count from below. When that bound already exceeds
    // the sparse threshold the sparse product is skipped: on a dense 500 x 2000
    // design it took 2.5 s and was then discarded for the dense route.
    Eigen::VectorXd row_nnz = Eigen::VectorXd::Zero(n);
    for (int i = 0; i < a.nonZeros(); ++i)
      if (a.valuePtr()[i] != 0.0) row_nnz(a.innerIndexPtr()[i]) += 1.0;
    const double bound = n ? row_nnz.maxCoeff() * row_nnz.maxCoeff() : 0.0;
    sparse = bound <= .25 * double(p) * double(p);
    if (sparse) {
      gram = sparsenal::pruned_product(a.transpose(), a);
      gram.makeCompressed();
      sparse = gram.nonZeros() <= .25 * double(p) * double(p);
    }
    if (sparse) atb = a.transpose() * b;
    else {
      dense = Eigen::MatrixXd(a);
      gram.resize(0, 0);
      dense_z = 2.0 * double(n) >= double(p) && p <= ROBUST_DENSE_Z_PMAX;
      if (dense_z) {
        atb = dense.transpose() * b;
        dgram.noalias() = dense.transpose() * dense;
      } else if (n <= sparsenal::GROUPFUSED_AAT_HOIST_NMAX)
        aat.noalias() = dense * dense.transpose();
    }
  }
};

// [[Rcpp::export(.robust_workspace_create_cpp)]]
SEXP robust_workspace_create(const Eigen::Map<Eigen::SparseMatrix<double>> a,
                            const Eigen::Map<Eigen::VectorXd> b) {
  if (a.rows() != b.size() || a.cols() == 0 || a.rows() == 0 || !b.allFinite())
    return Rcpp::List::create(Rcpp::Named("error") = "Invalid robust workspace dimensions or response.");
  Eigen::SparseMatrix<double> ac = a;
  for (int i = 0; i < ac.nonZeros(); ++i)
    if (!std::isfinite(ac.valuePtr()[i])) return Rcpp::List::create(Rcpp::Named("error") = "Nonfinite workspace design.");
  Rcpp::XPtr<RobustWorkspace> ptr(new RobustWorkspace(ac, b), true);
  R_SetExternalPtrTag(ptr, Rf_install("sparsenal_robust_workspace"));
  return ptr;
}

// [[Rcpp::export(.robust_workspace_solve_cpp)]]
Rcpp::List robust_workspace_solve(SEXP workspace,
    const Eigen::Map<Eigen::SparseMatrix<double>> D,
    Eigen::VectorXi id, Eigen::VectorXd weights, double tol,
    int max_outer, int max_inner, bool diagonal_bound, bool strict_inner,
    Rcpp::Nullable<Rcpp::NumericVector> primal = R_NilValue,
    Rcpp::Nullable<Rcpp::NumericVector> dual = R_NilValue) {
  if (TYPEOF(workspace) != EXTPTRSXP ||
      R_ExternalPtrTag(workspace) != Rf_install("sparsenal_robust_workspace") ||
      R_ExternalPtrAddr(workspace) == nullptr)
    return Rcpp::List::create(Rcpp::Named("error") = "The robust workspace is unavailable; create it in this R session.");
  Rcpp::XPtr<RobustWorkspace> ptr(workspace);
  RobustWorkspace& c = *ptr;
  if (D.cols() != c.p || D.rows() == 0 || id.size() != D.rows() ||
      weights.size() == 0 || !weights.allFinite() || weights.minCoeff() < 0 ||
      id.minCoeff() < 0 || id.maxCoeff() >= weights.size() ||
      !std::isfinite(tol) || tol <= 0 || max_outer < 1 || max_inner < 1)
    return Rcpp::List::create(Rcpp::Named("error") = "Invalid robust workspace penalty or solver controls.");
  Eigen::SparseMatrix<double> dc = D, dt = dc.transpose();
  for (int i = 0; i < dc.nonZeros(); ++i)
    if (!std::isfinite(dc.valuePtr()[i])) return Rcpp::List::create(Rcpp::Named("error") = "Nonfinite workspace penalty.");
  Eigen::VectorXd x = Eigen::VectorXd::Zero(c.p);
  Eigen::VectorXd z = Eigen::VectorXd::Zero(D.rows());
  if (primal.isNotNull()) x = Rcpp::as<Eigen::VectorXd>(primal.get());
  if (dual.isNotNull()) z = Rcpp::as<Eigen::VectorXd>(dual.get());
  if (x.size() != c.p || z.size() != D.rows() || !x.allFinite() || !z.allFinite())
    return Rcpp::List::create(Rcpp::Named("error") = "Invalid robust warm-start dimensions or values.");
  const auto& g = c.penalty_groups(id, weights);
  sparsenal::DiagnosticSession diagnostics(1);
  sparsenal::DiagnosticPoint point(0);
  sparsenal::GroupfusedResult r;
  std::string route;
  if (c.sparse) {
    Eigen::MatrixXd dummy(1, 1); dummy.setZero();
    r = sparsenal::ssnal_groupfused_one_zform(dummy, c.b, dc, g, 1, x, z,
      1, tol, max_outer, max_inner, nullptr, &dt, false, &c.gram, &c.atb,
      nullptr, diagonal_bound, strict_inner);
    route = "sparse-z";
  } else if (c.dense_z) {
    r = sparsenal::ssnal_groupfused_one_zform(c.dense, c.b, dc, g, 1, x, z,
      1, tol, max_outer, max_inner, &c.dgram, &dt, false, nullptr, &c.atb,
      nullptr, false, strict_inner);
    route = "dense-z";
  } else {
    // Preserve the established wide-path policy: only the primal is carried.
    z.setZero();
    r = sparsenal::ssnal_groupfused_one(c.dense, c.b, dc, g, 1, x, z,
      1, tol, max_outer, max_inner, c.aat.size() ? &c.aat : nullptr, &dt);
    route = "dense-y";
  }
  return Rcpp::List::create(Rcpp::Named("beta") = Eigen::MatrixXd(r.beta),
    Rcpp::Named("dual") = Eigen::MatrixXd(r.z2),
    Rcpp::Named("kkt") = Rcpp::NumericVector::create(r.kkt),
    Rcpp::Named("iter") = Rcpp::IntegerVector::create(r.outer),
    Rcpp::Named("diagnostics") = diagnostics.to_R(1),
    Rcpp::Named("workspace_route") = route);
}

// Gram-only penalized least squares for the direct Huber Newton step
// (R/robust-direct.R): minimizes |b - R x|^2/2 + penalty(D x) given the square
// factor R (R'R = M), b = R theta_N, M and M theta_N, so neither R'R nor R'b is
// recomputed. The dense z-form uses R only for its O(p^2) gradient check.
// [[Rcpp::export(.robust_gram_solve_cpp)]]
Rcpp::List robust_gram_solve(const Eigen::Map<Eigen::MatrixXd> R,
    const Eigen::Map<Eigen::VectorXd> b, const Eigen::Map<Eigen::MatrixXd> M,
    const Eigen::Map<Eigen::VectorXd> Mb, const Eigen::Map<Eigen::SparseMatrix<double>> D,
    Eigen::VectorXi id, Eigen::VectorXd weights, double tol, int max_outer, int max_inner,
    Eigen::VectorXd primal, Eigen::VectorXd dual) {
  const int p = R.cols();
  if (R.rows() != p || M.rows() != p || M.cols() != p || b.size() != p || Mb.size() != p ||
      D.cols() != p || id.size() != D.rows() || primal.size() != p || dual.size() != D.rows() ||
      !std::isfinite(tol) || tol <= 0 || max_outer < 1 || max_inner < 1)
    return Rcpp::List::create(Rcpp::Named("error") = "Invalid Gram solve dimensions or controls.");
  Eigen::SparseMatrix<double> dc = D, dt = dc.transpose();
  const Eigen::MatrixXd Rd = R, Md = M;
  const Eigen::VectorXd bd = b, Mbd = Mb;
  const auto g = sparsenal::gf_make_groups(id, weights);
  sparsenal::DiagnosticSession diagnostics(1);
  sparsenal::DiagnosticPoint point(0);
  sparsenal::GroupfusedResult r = sparsenal::ssnal_groupfused_one_zform(Rd, bd, dc, g, 1,
    primal, dual, 1, tol, max_outer, max_inner, &Md, &dt, false, nullptr, &Mbd,
    nullptr, false, false);
  return Rcpp::List::create(Rcpp::Named("beta") = Eigen::MatrixXd(r.beta),
    Rcpp::Named("dual") = Eigen::MatrixXd(r.z2),
    Rcpp::Named("kkt") = Rcpp::NumericVector::create(r.kkt),
    Rcpp::Named("iter") = Rcpp::IntegerVector::create(r.outer));
}

// Weighted Gram X_S' diag(w_S) X_S of the rows S (1-based) of a dense X, by a
// symmetric rank-k update in Eigen. R's reference BLAS ran this product at
// about 1 GFlop/s and it was half the time of the direct Huber Newton solve.
// [[Rcpp::export(.robust_weighted_gram_cpp)]]
Eigen::MatrixXd robust_weighted_gram(const Eigen::Map<Eigen::MatrixXd> X,
                                     const Eigen::Map<Eigen::VectorXi> rows,
                                     const Eigen::Map<Eigen::VectorXd> w) {
  const int p = X.cols(), k = rows.size();
  if (w.size() != k) Rcpp::stop("weighted Gram: rows and weights differ in length");
  Eigen::MatrixXd A(k, p);
  for (int i = 0; i < k; ++i) {
    const int r = rows(i) - 1;
    if (r < 0 || r >= X.rows() || !(w(i) >= 0)) Rcpp::stop("weighted Gram: invalid row or weight");
    A.row(i) = std::sqrt(w(i)) * X.row(r);
  }
  Eigen::MatrixXd G = Eigen::MatrixXd::Zero(p, p);
  sparsenal::add_gram(G, A.transpose());
  G.triangularView<Eigen::StrictlyUpper>() = G.transpose();
  return G;
}

// Upper Cholesky factor U (U'U = M) of a dense symmetric matrix, or NULL when
// M is not numerically positive definite, as base::chol() would signal by an
// error. Base chol() calls LAPACK through R's BLAS, which on CRAN's macOS and
// Windows builds is the reference BLAS: about 1 GFlop/s, so the factor of the
// direct Huber Newton step at p = 1000 took 0.3 s and was most of a tall Huber
// lasso path (R/robust-direct.R). Eigen's blocked LLT reads the lower triangle.
// [[Rcpp::export(.robust_chol_upper_cpp)]]
SEXP robust_chol_upper(const Eigen::Map<Eigen::MatrixXd> M) {
  if (M.rows() != M.cols()) Rcpp::stop("Cholesky: matrix is not square");
  Eigen::LLT<Eigen::MatrixXd> llt(M);
  if (llt.info() != Eigen::Success) return R_NilValue;
  const Eigen::MatrixXd U = llt.matrixU();
  if (!U.allFinite()) return R_NilValue;
  return Rcpp::wrap(U);
}
