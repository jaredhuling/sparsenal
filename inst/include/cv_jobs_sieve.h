#ifndef SPARSENAL_CV_JOBS_SIEVE_H
#define SPARSENAL_CV_JOBS_SIEVE_H

// Jobs for the sieving and sparse-design lasso entries, in the parse /
// compute / finish split of cv_jobs.h. The exported functions build
// a job, call compute() and finish() in sequence, so a fold solved on a
// worker thread (src/utilities.cpp) returns exactly the serial result.
// compute() touches no R object: a sparse design is copied into the job's
// SparseAffineDesign on the main thread, and a dense design is read through a
// raw pointer into memory that the R caller keeps alive.

#include "cv_jobs.h"
#include "sparse_design.h"
#include <cstdlib>

namespace sparsenal {

// ssnal_sieve_path_cpp (Gaussian lasso adaptive sieving, dense design).
struct LassoSievePathJob : CvJob {
  const double* A = nullptr; int n = 0, p = 0;
  bool map_design = dense_design_map_enabled();   // read the design in place
  VectorXd b, lambda;
  MatrixXd warm_beta;
  double sigma_init = 1, tol = 1e-6, sigma_scale = 1.5, sigma_max = 1e6;
  double fdev = 1e-5, devmax = 0.999, nulldev = 0;
  int solver_code = 0, max_outer = 200, max_inner = 50, dfmax = -1, pmax = -1;
  // results
  std::vector<DiagnosticRecord> points;
  MatrixXd beta; std::vector<int> iter, polished, solver_converged;
  std::vector<std::string> reason;
  VectorXd dev, kkt, gap; int keep = 0;
  // continuation of a path after the point x0 at lambda_prev
  VectorXd x0; double lambda_prev = -1; const PathStop* resume = nullptr;
  void compute() override;
  SEXP finish() override;
};

// lasso_design_path_cpp (Gaussian lasso, dense design read in place,
// src/gaussian_paths.cpp). row: empty, or the multiplier of each row (square
// root of its weight, 0 for a row left out); `used` counts the rows used.
struct LassoDesignPathJob : CvJob {
  const double* x = nullptr; int n = 0, p = 0, used = 0;
  VectorXd b, atb, center, scale, row, lambda, pf;
  double tol = 1e-6, sigma_max = 1e6, fdev = 1e-5, devmax = 0.999, nulldev = 0;
  int dfmax = -1, pmax = -1;
  bool gram_certificate = lasso_gram_certificate_enabled();   // read on the main thread
  // Cross-products of all rows about their mean (.lasso_cross_cpp), or null.
  const double* cross = nullptr; VectorXd cross_mean, cross_weights;
  void set_cross(SEXP a);
  bool fold_gram(MatrixXd& G) const;
  // results
  std::vector<DiagnosticRecord> points;
  MatrixXd beta; std::vector<int> iter, polished, converged; std::vector<std::string> reason;
  VectorXd dev, kkt, gap; int nfit = 0;
  void check() const;
  bool standardized() const { return (scale.array() != 1.0).any(); }
  void trim();
  void compute() override;
  SEXP finish() override;
};

// sparse_ssnal_solve_path_cpp and sparse_ssnal_sieve_path_cpp (Gaussian lasso,
// sparse design). With active_path both start with the active-set path of
// lasso_block_path.h, and the engines below solve the points that it does not
// return. Otherwise both first try the certified residual coordinate-descent
// path when allow_cd is set (inst/include/gaussian_cd_path.h); on rejection
// the full SSNAL path (sieve = false) or adaptive sieving (sieve = true) runs.
struct GaussianCdPath;
struct SparseLassoPathJob : CvJob {
  bool active_set_path(GaussianCdPath& out, const PathStop& rule);
  SparseAffineDesign A;
  VectorXd b, lambda, pf;
  MatrixXd warm_beta;                   // sieve only
  bool sieve = false, allow_cd = false, cd_budget_growth = true;
  bool active_path = false;             // try the active-set path first (lasso_block_path.h)
  bool covariance_cd = false;           // SSNAL_GLM_CD_COV set (read on the main thread)
  int cd_max_sweeps = 10000;
  double sigma_init = 1, tol = 1e-6, sigma_scale = 1.5, sigma_max = 1e6;
  double fdev = 1e-5, devmax = 0.999, nulldev = 0;
  int solver_code = 0, max_outer = 200, max_inner = 50, dfmax = -1, pmax = -1;
  // results
  std::vector<DiagnosticRecord> points;
  MatrixXd beta; std::vector<int> iter, polished, solver_converged;
  std::vector<std::string> reason;
  VectorXd dev, kkt, gap; int keep = 0, nl = 0;
  bool cd_attempted = false, cd_accepted = false;
  int cd_path_sweep_budget = 0, cd_path_sweeps = 0, cd_path_points_attempted = 0;
  double cd_path_work = 0, cd_path_fallback_work = 0;
  int cd_points_kept = 0;               // certified CD points kept by a rejected path
  void compute() override;
  SEXP finish() override;
};

// sparse_glm_sieve_path_cpp (GLM lasso adaptive sieving, sparse design).
struct SparseGlmSievePathJob : CvJob {
  SparseAffineDesign A;
  VectorXd y, weights, offset, lambda;
  MatrixXd warm_beta;
  int code = 0, solver_code = 0, max_irls = 100, max_outer = 200, max_inner = 50,
      glm_method = 2, dfmax = -1, pmax = -1;
  double theta = 0, var_power = 0, sigma_init = 1, tol = 1e-6, sigma_scale = 1.5,
      sigma_max = 1e6, a0_init = 0, fdev = 1e-5, devmax = 0.999, nulldev = 0;
  // results
  std::vector<DiagnosticRecord> points;
  MatrixXd beta; VectorXd a0, dev, kkt; std::vector<int> iter;
  GlmPathResume resume;      // second-pass continuation
  double sigma_next = 1.0;
  std::vector<char> converged; int keep = 0;
  void compute() override;
  SEXP finish() override;
};

// sparse_glm_lasso_certify_cpp (GLM lasso duality-gap certificate, sparse design).
struct SparseGlmLassoCertifyJob : CvJob {
  SparseAffineDesign A;
  VectorXd y, weights, offset, lambda, a0, kkt, dev, pf;
  MatrixXd beta;
  int code = 0, solver_code = 0, max_irls = 100, max_outer = 200, max_inner = 50,
      glm_method = 2, first = 0, last = -1;
  double theta = 0, var_power = 0, tol = 1e-6, sigma_scale = 1.5, sigma_max = 1e6;
  bool polish = true;
  // SSNAL_GLM_CERT_FAST, read on the main thread when the job is built
  bool cert_reuse = true;
  // SSNAL_POLISH_CURVATURE_REUSE and
  // SSNAL_CERT_NEWTON_PIVOT, read on the main thread (GlmCertSwitches)
  bool sw_curvature = true, sw_pivot = true;
  // results
  VectorXd gap; std::vector<int> polished; std::vector<double> work;
  void compute() override;
  SEXP finish() override;
};

// The SSNAL_GLM_CD_COV experiment switch, read on the main thread.
inline bool covariance_cd_requested() {
  const char* e = std::getenv("SSNAL_GLM_CD_COV");
  return e && std::atoi(e) != 0;
}

// Validated sparse affine design (main thread: may raise an R error). The
// Gaussian entries scale rows by gaussian_row_scale (1/sqrt(n), or the
// supplied sqrt(w_i / n)); the GLM entries use unit rows.
inline SparseAffineDesign sparse_job_design(SEXP X, const VectorXd& center, const VectorXd& scale,
                                            bool gaussian, SEXP row_scale = R_NilValue) {
  Eigen::Map<Eigen::SparseMatrix<double>> Xm = Rcpp::as<Eigen::Map<Eigen::SparseMatrix<double>>>(X);
  if (center.size()!=Xm.cols() || scale.size()!=Xm.cols() ||
      !center.allFinite() || !scale.allFinite() || (scale.array()<=0).any())
    Rcpp::stop("Invalid sparse design center or scale.");
  if (!gaussian) return SparseAffineDesign(Xm, center, scale, 1.0);
  return SparseAffineDesign(Xm, center, scale,
      gaussian_row_scale(Xm.rows(), Rcpp::Nullable<Rcpp::NumericVector>(row_scale)));
}

}  // namespace sparsenal

#endif  // SPARSENAL_CV_JOBS_SIEVE_H
