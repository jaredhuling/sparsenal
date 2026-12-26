#ifndef SPARSENAL_GENLASSO_PREDICTOR_H
#define SPARSENAL_GENLASSO_PREDICTOR_H
// Active-set path predictor for the Gaussian generalized lasso (gamma = 0).
//
// Down a lambda path the knot set changes by a few rows between neighboring
// lambdas. Starting from the previous lambda's certified solution, the polish
// (genlasso_polish.h) solves the problem restricted to that fused pattern and,
// when the certificate fails, repairs the pattern by primal-dual active-set
// steps. Each attempt is one banded QR of the fused rows plus a least-squares
// solve, so a certified prediction costs milliseconds where the SSNAL engine,
// on badly conditioned D (second-difference trend filters at large lambda),
// can run to its iteration cap without reaching the optimum (October 2026:
// 200 x 1024 trend filter, 0.2 s for the whole path against 340 s).
//
// The predictor runs only for banded D (rows with nondecreasing column
// support, the condition under which the polish uses its banded QR and its
// active-set repair), and only while it keeps certifying: at the first lambda
// it cannot certify, the caller hands the rest of the path to the engine,
// warm-started from the last predicted point. Every accepted point passes the
// full certificate (genlasso_kkt) at the caller's tol.
#include "genlasso_polish.h"
#include "ssnal_engine_genlasso.h"   // GenlassoResult
#include "path_stop.h"
#include <vector>

namespace sparsenal {

// Rows in index order have nondecreasing first and last column and span at
// most 64 columns (the polish's banded-QR condition, applied to all rows).
inline bool genlasso_predictor_banded(const Eigen::SparseMatrix<double>& D) {
  const Eigen::SparseMatrix<double, Eigen::RowMajor> Dr(D);
  int prev_lo = -1, prev_hi = -1;
  for (int i = 0; i < Dr.rows(); ++i) {
    int lo = Dr.cols(), hi = -1;
    for (Eigen::SparseMatrix<double, Eigen::RowMajor>::InnerIterator it(Dr, i); it; ++it) {
      if (it.value() == 0.0) continue;
      lo = std::min(lo, (int)it.col()); hi = std::max(hi, (int)it.col());
    }
    if (hi < 0) continue;
    if (lo < prev_lo || hi < prev_hi || hi - lo > 64) return false;
    prev_lo = lo; prev_hi = hi;
  }
  return true;
}

// Predicts lambda(0), lambda(1), ... until a lambda fails to certify or the
// path-stop rules end the path. Accepted points go to `out` (outer = 0);
// x and z are left at the last accepted point. Returns the index of the first
// lambda not predicted; `stopped` is set when a path-stop rule fired.
inline int genlasso_predict_path(const PolishDesign& design, const VectorXd& b,
    const Eigen::SparseMatrix<double>& D, const VectorXd& lambda, double tol,
    PathStop& stop, std::vector<GenlassoResult>& out, VectorXd& x, VectorXd& z,
    std::vector<char>& seen, bool& stopped, const VectorXd* pw = nullptr) {
  stopped = false;
  const int n = design.n, p = design.p;
  // pw: Gaussian observation weights (weighted denoising); none means 1.
  const VectorXd ones = pw ? *pw : VectorXd(VectorXd::Ones(n)), zeros = VectorXd::Zero(n);
  const fglm::FamilyParams params;
  // An attempt with a design forms B = A N (n x q) and its QR, about n p q
  // operations for q = knots + dim null(D), or p^2 q with a tall design's
  // Gram; hand over to the engine once that exceeds the budget (the identity
  // design is O(p) per attempt).
  constexpr double kAttemptBudget = 2e9;
  const double design_cost = design.gram ? (double)p * p
      : design.dense ? (double)n * p
      : design.sparse ? (double)design.sparse->nonZeros() : 0.0;
  const int nullity = std::max(0, p - (int)D.rows());
  for (int j = 0; j < lambda.size(); ++j) {
    if (design_cost > 0.0) {
      const VectorXd Dx = D * x;
      const double sc = 1e-9 * (1.0 + (Dx.size() ? Dx.cwiseAbs().maxCoeff() : 0.0));
      int knots = 0;
      for (int i = 0; i < Dx.size(); ++i) knots += std::abs(Dx(i)) > sc;
      if (design_cost * (double)(knots + nullity + 1) > kAttemptBudget) return j;
    }
    DiagnosticPoint diagnostic_point(j);
    GenlassoPolishResult r = genlasso_polish_one(design, b, ones, zeros, -1, params, D,
        0.0, lambda(j), x, 0.0, tol, 25000000, j > 0 ? &x : nullptr,
        /*repair=*/true, /*predict=*/true);
    if (!r.accepted || r.z.size() != p + D.rows()) return j;
    diag_algorithm(Algorithm::genlasso_predictor);
    x = r.beta; z = r.z;
    out.push_back(GenlassoResult{x, z, r.kkt, 0});
    int df = 0;
    for (int i = 0; i < p; ++i) if (x(i) != 0.0) { ++df; seen[i] = 1; }
    int ever_active = 0;
    for (int i = 0; i < p; ++i) ever_active += seen[i];
    const double dev = !stop.needs_deviance() ? 0.0 : pw
        ? (pw->array() * (design.times(x) - b).array().square()).sum() : (design.times(x) - b).squaredNorm();
    if (stop.should_stop(df, ever_active, dev, true,
                         stop.first_face(genlasso_face_signature(z, p, 0.0, lambda(j))))) { stopped = true; return j + 1; }
  }
  return lambda.size();
}

}  // namespace sparsenal
#endif
