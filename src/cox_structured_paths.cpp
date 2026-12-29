// [[Rcpp::depends(RcppEigen)]]
// Paths for structured penalties with the Cox model, and for directional penalties.
#include "apple_products.h"
#include <RcppEigen.h>
#include "cox_structured.h"
#include "gaussian_profile_loss.h"
#include "glm_profile_loss.h"

// ---- cox_structured ------------------------------------------------------
// Cox models with a generalized lasso, group fused lasso or direct overlapping
// group penalty, or the MCP forms of these (inst/include/cox_structured.h).

using namespace sparsenal;

namespace {

// Columns of x (rows `rows`, 0-based, or all) centered, in the loss's order.
MatrixXd sorted_design(const Eigen::Map<Eigen::MatrixXd>& x, const Eigen::VectorXi& rows, const std::vector<int>& ord) {
  const int n = ord.size(), p = x.cols();
  const bool sub = rows.size() > 0;
  if ((sub ? rows.size() : x.rows()) != n) Rcpp::stop("Row count mismatch.");
  MatrixXd A(n, p);
  for (int j = 0; j < p; ++j) {
    for (int k = 0; k < n; ++k) A(k, j) = x(sub ? rows(ord[k]) : ord[k], j);
    A.col(j).array() -= A.col(j).mean();
  }
  return A;
}
VectorXd sorted(const VectorXd& v, const std::vector<int>& ord) {
  VectorXd out(v.size());
  for (int k = 0; k < (int)ord.size(); ++k) out(k) = v(ord[k]);
  return out;
}

}  // namespace

// The fit over null(D), spanned by the columns of N, and the score there.
// [[Rcpp::export]]
Rcpp::List cox_structured_head_cpp(const Eigen::Map<Eigen::MatrixXd> x, Eigen::VectorXi rows, Eigen::VectorXd time,
                                   Eigen::VectorXd status, Eigen::VectorXd w, Eigen::VectorXi strata,
                                   Eigen::VectorXd offset, const Eigen::Map<Eigen::SparseMatrix<double>> N, bool efron = false) {
  CoxLoss loss(time, status, w, strata, efron);
  const MatrixXd X = sorted_design(x, rows, loss.order());
  const VectorXd off = sorted(offset, loss.order());
  const int n = X.rows();
  VectorXd move = VectorXd::Zero(N.cols());
  CoxEval ev;
  if (!loss.eval(off, ev)) Rcpp::stop("The partial likelihood cannot be evaluated at the offset.");
  const double before = ev.value * n;
  bool ok = true;
  VectorXd eta = off;
  if (N.cols() > 0) {
    const MatrixXd XN = X * N;
    std::vector<int> all(N.cols());
    std::iota(all.begin(), all.end(), 0);
    eta_refit_columns(XN, loss, off, move, all, 100, 1e-13);
    eta = off + XN * move;
    if (!loss.eval(eta, ev)) Rcpp::stop("The unpenalized fit failed.");
    const VectorXd g = XN.transpose() * ev.grad;
    ok = g.cwiseAbs().maxCoeff() <= 1e-8 * (1e-300 + eta_abs_scale(XN, ev.grad)) && eta.cwiseAbs().maxCoeff() < 200.0;
  }
  return Rcpp::List::create(Rcpp::Named("beta") = VectorXd(N * move), Rcpp::Named("ok") = ok,
                            Rcpp::Named("score") = VectorXd(X.transpose() * ev.grad * (double)n),
                            Rcpp::Named("loss") = ev.value * n, Rcpp::Named("null") = before,
                            Rcpp::Named("curvature") = genmcp_glm_design_scale(X, sorted(w, loss.order())));
}

// The path (structured_path in cox_structured.h).
// [[Rcpp::export]]
Rcpp::List cox_structured_path_cpp(const Eigen::Map<Eigen::MatrixXd> x, Eigen::VectorXi rows, Eigen::VectorXd time,
                                   Eigen::VectorXd status, Eigen::VectorXd w, Eigen::VectorXi strata,
                                   Eigen::VectorXd offset, const Eigen::Map<Eigen::SparseMatrix<double>> D,
                                   const Eigen::Map<Eigen::SparseMatrix<double>> N, Eigen::VectorXi id, Eigen::VectorXd uw,
                                   double l1, double mcp, double curvature, Eigen::VectorXd lambda,
                                   Eigen::VectorXd start, double tol, int max_steps, Rcpp::NumericVector stop_rule, bool efron = false) {
  CoxLoss loss(time, status, w, strata, efron);
  const MatrixXd X = sorted_design(x, rows, loss.order());
  const VectorXd off = sorted(offset, loss.order());
  const Eigen::SparseMatrix<double> Dm = D, Nm = N;
  return structured_path(X, loss, off, Dm, Nm, id, uw, l1, mcp, curvature, lambda, start, tol, max_steps, stop_rule);
}

// ---- directed_path -------------------------------------------------------
using namespace sparsenal;

// The same models, and the Cox model, with the constraints (D beta)_g >= 0 for
// the units with extra_g > 0; see the notes on directions in cox_structured.h.
// `family`: 0 Gaussian without an intercept, 1 binomial, 2 Poisson, 3 Cox with
// y = (times, status), whose rows are sorted here.
// [[Rcpp::export]]
Rcpp::List directed_path_cpp(const Eigen::Map<Eigen::MatrixXd> x, Eigen::VectorXd y, Eigen::VectorXd w,
                             Eigen::VectorXd offset, int family, Eigen::VectorXi strata,
                             const Eigen::Map<Eigen::SparseMatrix<double>> D, const Eigen::Map<Eigen::SparseMatrix<double>> N,
                             Eigen::VectorXi id, Eigen::VectorXd uw, Eigen::VectorXd extra, double mcp, double curvature,
                             Eigen::VectorXd lambda, Eigen::VectorXd start, double tol, int max_steps,
                             Rcpp::NumericVector stop_rule, double share, Rcpp::IntegerVector pair, bool efron = false) {
  const int n = x.rows(), p = x.cols();
  if (y.size() != (family == 3 ? 2 : 1) * n || w.size() != n || offset.size() != n || D.cols() != p || D.rows() != id.size() ||
      extra.size() != uw.size()) Rcpp::stop("Size mismatch.");
  const Eigen::SparseMatrix<double> Dm = D, Nm = N;
  VectorXd row = VectorXd::Zero(p);                 // the linear term
  for (int j = 0; j < p; ++j) for (Eigen::SparseMatrix<double>::InnerIterator it(Dm, j); it; ++it) row(j) -= extra(id(it.row())) * it.value();
  auto run = [&](const auto& loss, const MatrixXd& X, const VectorXd& off) {
    using Base = std::decay_t<decltype(loss)>;
    MatrixXd Xt(n + 1, p);
    Xt.topRows(n) = X;
    Xt.row(n) = row.transpose();
    VectorXd offt(n + 1);
    offt << off, 0.0;
    return structured_path(Xt, TiltedLoss<Base>(loss, tilt_size(loss, X, off, row, share)), offt, Dm, Nm, id, uw, 0.0, mcp, curvature,
                           lambda, start, tol, max_steps, stop_rule, extra, std::vector<int>(pair.begin(), pair.end()));
  };
  MatrixXd X = x;
  if (family == 0) return run(GaussianLoss(y, w), X, offset);
  if (family == 3) {
    CoxLoss loss(y.head(n), y.tail(n), w, strata, efron);
    VectorXd off(n);
    for (int i = 0; i < n; ++i) { X.row(i) = x.row(loss.order()[i]); off(i) = offset(loss.order()[i]); }
    return run(loss, X, off);
  }
  for (int j = 0; j < p; ++j) X.col(j).array() -= X.col(j).mean();
  GlmProfileLoss loss(y, w, family == 1);
  curvature = genmcp_glm_design_scale(X, w);
  Rcpp::List fit = run(loss, X, offset);
  const MatrixXd B = Rcpp::as<MatrixXd>(fit["beta"]);
  VectorXd a0(B.cols());
  for (int j = 0; j < B.cols(); ++j) a0(j) = loss.intercept(VectorXd(x * B.col(j) + offset));
  fit["a0"] = a0;
  return fit;
}
