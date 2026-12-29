// [[Rcpp::depends(RcppEigen)]]
// Paths for combined and overlapping penalties.
#include "apple_products.h"
#include <RcppEigen.h>
#include "cox_structured.h"
#include "gaussian_profile_loss.h"
#include "glm_profile_loss.h"

// ---- gaussian_structured -------------------------------------------------
using namespace sparsenal;

// Gaussian model without an intercept: 1/2 sum_i w_i (y_i - x_i'beta)^2 and the
// same penalties, with the MCP scale `curvature`.
// [[Rcpp::export]]
Rcpp::List gaussian_structured_path_cpp(const Eigen::Map<Eigen::MatrixXd> x, Eigen::VectorXd y, Eigen::VectorXd w,
                                        const Eigen::Map<Eigen::SparseMatrix<double>> D, const Eigen::Map<Eigen::SparseMatrix<double>> N,
                                        Eigen::VectorXi id, Eigen::VectorXd uw, double l1, double mcp, double curvature,
                                        Eigen::VectorXd lambda, Eigen::VectorXd start, double tol, int max_steps,
                                        Rcpp::NumericVector stop_rule) {
  const int n = x.rows();
  if (y.size() != n || w.size() != n || D.cols() != x.cols()) Rcpp::stop("Size mismatch.");
  const MatrixXd X = x;
  GaussianLoss loss(y, w);
  const Eigen::SparseMatrix<double> Dm = D, Nm = N;
  return structured_path(X, loss, VectorXd(VectorXd::Zero(n)), Dm, Nm, id, uw, l1, mcp, curvature, lambda, start, tol,
                         max_steps, stop_rule);
}

// ---- glm_structured ------------------------------------------------------
// Logistic and Poisson models with an intercept and a penalty on D beta, by the
// Newton steps of inst/include/cox_structured.h.

using namespace sparsenal;

// The arguments after `offset` are those of structured_path().
// [[Rcpp::export]]
Rcpp::List glm_structured_path_cpp(const Eigen::Map<Eigen::MatrixXd> x, Eigen::VectorXd y, Eigen::VectorXd w,
                                   Eigen::VectorXd offset, bool binomial, const Eigen::Map<Eigen::SparseMatrix<double>> D,
                                   const Eigen::Map<Eigen::SparseMatrix<double>> N, Eigen::VectorXi id, Eigen::VectorXd uw,
                                   double l1, double mcp, Eigen::VectorXd lambda, Eigen::VectorXd start, double tol,
                                   int max_steps, Rcpp::NumericVector stop_rule) {
  const int n = x.rows();
  if (y.size() != n || w.size() != n || offset.size() != n || D.cols() != x.cols()) Rcpp::stop("Size mismatch.");
  MatrixXd X = x;                                 // the intercept is free, so centering changes nothing else
  for (int j = 0; j < X.cols(); ++j) X.col(j).array() -= X.col(j).mean();
  GlmProfileLoss loss(y, w, binomial);
  const Eigen::SparseMatrix<double> Dm = D, Nm = N;
  Rcpp::List fit = structured_path(X, loss, offset, Dm, Nm, id, uw, l1, mcp, genmcp_glm_design_scale(X, w), lambda,
                                   start, tol, max_steps, stop_rule);
  const MatrixXd B = Rcpp::as<MatrixXd>(fit["beta"]);
  VectorXd a0(B.cols());
  for (int j = 0; j < B.cols(); ++j) a0(j) = loss.intercept(VectorXd(x * B.col(j) + offset));
  fit["a0"] = a0;
  return fit;
}
