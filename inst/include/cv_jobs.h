#ifndef SPARSENAL_CV_JOBS_H
#define SPARSENAL_CV_JOBS_H

// Native entry points split into parse (main thread, R objects), compute (pure
// C++, safe on a worker thread) and finish (main thread, builds the R list).
// The exported functions run the three steps in sequence, so their results
// are the same whether a fold is solved serially or on a worker thread
// (src/utilities.cpp). compute() touches no R object: the design is
// read through a raw pointer into memory that the R caller keeps alive.

#include "path_stop.h"
#include "sparsenal_types.h"
#include "solver_diagnostics.h"
#include "glm_path_resume.h"
#include <Rcpp.h>
#include <string>
#include <vector>

namespace sparsenal {

struct CvJob {
  virtual ~CvJob() = default;
  bool failed = false;
  std::string error;
  virtual void compute() = 0;
  virtual SEXP finish() = 0;
  void run();                           // compute(), recording failures
};

// ssnal_solve_path_cpp (Gaussian lasso, dense design).
struct LassoPathJob : CvJob {
  const double* A = nullptr; int n = 0, p = 0;
  bool map_design = dense_design_map_enabled();   // read the design in place
  VectorXd b, lambda, pf, x0;
  double lambda_prev = -1; const PathStop* resume = nullptr;   // continuation of a path after x0
  double sigma_init = 1, tol = 1e-6, sigma_scale = 1.5, sigma_max = 1e6;
  double fdev = 1e-5, devmax = 0.999, nulldev = 0;
  int solver_code = 0, max_outer = 200, max_inner = 50, dfmax = -1, pmax = -1;
  // results
  std::vector<DiagnosticRecord> points;
  MatrixXd beta; std::vector<int> iter; VectorXd dev, kkt, gap;
  std::vector<int> polished, via_gram; int nfit = 0; double sigma_next = -1;
  // SSNAL_GRAM_CERTIFICATE, read on the main thread when the job is built
  bool gram_certificate = true;
  void compute() override;
  SEXP finish() override;
};

// glm_sieve_path_cpp (GLM lasso adaptive sieving, dense design).
struct GlmSievePathJob : CvJob {
  const double* A = nullptr; int n = 0, p = 0;
  bool map_design = dense_design_map_enabled();   // read the design in place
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

// glm_lasso_certify_cpp (GLM lasso duality-gap certificate, dense design).
struct GlmLassoCertifyJob : CvJob {
  const double* A = nullptr; int n = 0, p = 0;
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

// Diagnostics snapshot to the R data frame of DiagnosticSession::to_R.
inline Rcpp::DataFrame diagnostics_to_R(std::vector<DiagnosticRecord>& points, int n) {
  DiagnosticSession tmp(0);
  tmp.points = std::move(points);
  Rcpp::DataFrame out = tmp.to_R(n);
  points = std::move(tmp.points);
  return out;
}

inline Eigen::VectorXd nullable_vector(SEXP v) {
  if (Rf_isNull(v)) return Eigen::VectorXd();
  Rcpp::NumericVector x(v);
  return Eigen::Map<Eigen::VectorXd>(x.begin(), x.size());
}

}  // namespace sparsenal

#endif  // SPARSENAL_CV_JOBS_H
