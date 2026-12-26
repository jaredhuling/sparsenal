#ifndef SPARSENAL_GENLASSO_SOFT_THRESHOLD_H
#define SPARSENAL_GENLASSO_SOFT_THRESHOLD_H
// Sparse fused denoising by soft-thresholding.
//
// For  min 1/2 ||beta - y||^2 + lam1 ||beta||_1 + lam ||D beta||_1  let beta0
// solve the problem with lam1 = 0, so beta0 - y + D'z2 = 0 with z2 a
// subgradient of lam ||D beta0||_1. Put beta = S(beta0, lam1) (coordinatewise
// soft-thresholding) and z1 = beta0 - beta. Then
//   beta - y + z1 + D'z2 = beta0 - y + D'z2 = 0,
// z1 is a subgradient of lam1 ||beta||_1 (z1_j = lam1 sign(beta_j) when
// beta_j != 0, z1_j = beta0_j in [-lam1, lam1] otherwise), and z2 stays a
// subgradient of lam ||D beta||_1 whenever no row of D beta changes sign.
// S is monotone, so a row c (e_i - e_j) keeps sign(c (beta_i - beta_j)) or
// becomes 0, and a row c e_i keeps sign(c beta_i) or becomes 0. Hence beta is
// optimal when every row of D has one nonzero, or two nonzeros of equal
// magnitude and opposite sign (graph incidence with any edge weights). This is
// Hoefling (2010, JCGS, Theorem 1). It fails for rows with unequal magnitudes
// (trend filters) and for unequal observation weights.
#include "genlasso_certificate.h"
#include "ssnal_engine_genlasso.h"   // GenlassoResult
#include "path_stop.h"
#include <vector>

namespace sparsenal {

inline bool genlasso_soft_threshold_exact(const Eigen::SparseMatrix<double>& D) {
  const Eigen::SparseMatrix<double, Eigen::RowMajor> Dr(D);
  for (int i = 0; i < Dr.rows(); ++i) {
    int nz = 0; double v[2] = {0.0, 0.0};
    for (Eigen::SparseMatrix<double, Eigen::RowMajor>::InnerIterator it(Dr, i); it; ++it) {
      if (it.value() == 0.0) continue;
      if (nz < 2) v[nz] = it.value();
      ++nz;
    }
    if (nz > 2) return false;
    if (nz == 2 && std::abs(v[0] + v[1]) > 1e-12 * std::max(std::abs(v[0]), std::abs(v[1])))
      return false;
  }
  return true;
}

// Thresholds a gamma = 0 denoising path (A = I) at lam1 = gamma * lambda,
// certifies each point with the duals above, and applies the path-stop rules
// to the thresholded fits.
inline std::vector<GenlassoResult> genlasso_soft_threshold_path(
    const std::vector<GenlassoResult>& base, const VectorXd& y,
    const Eigen::SparseMatrix<double>& D, const VectorXd& lambda, double gamma,
    double tol, PathStop& stop) {
  const int p = y.size(), m = D.rows();
  const double y_scale = p ? y.cwiseAbs().maxCoeff() : 0.0;
  std::vector<GenlassoResult> out;
  std::vector<char> seen(p, 0);
  for (std::size_t j = 0; j < base.size(); ++j) {
    const double lam = lambda(j), lam1 = gamma * lam;
    const VectorXd& b0 = base[j].beta;
    VectorXd beta = b0.unaryExpr([lam1](double v) {
      const double a = std::abs(v) - lam1;
      return a > 0.0 ? std::copysign(a, v) : 0.0;
    });
    VectorXd z(p + m);
    z.head(p) = b0 - beta;
    z.tail(m) = base[j].z.size() == p + m ? VectorXd(base[j].z.tail(m)) : VectorXd(VectorXd::Zero(m));
    const VectorXd resid = beta - y;
    const double kkt = genlasso_kkt(beta, resid, D, z.head(p), z.tail(m), lam1, lam, y_scale,
                                    0.5 * resid.squaredNorm());
    out.push_back(GenlassoResult{beta, z, kkt, base[j].outer});
    int df = 0;
    for (int i = 0; i < p; ++i) if (beta(i) != 0.0) { ++df; seen[i] = 1; }
    int ever_active = 0;
    for (int i = 0; i < p; ++i) ever_active += seen[i];
    const double dev = stop.needs_deviance() ? resid.squaredNorm() : 0.0;
    if (stop.should_stop(df, ever_active, dev, kkt <= tol,
                         stop.first_face(genlasso_face_signature(z, p, lam1, lam), kkt <= tol))) break;
  }
  return out;
}

}  // namespace sparsenal
#endif
