#ifndef SPARSENAL_GENLASSO_CERTIFICATE_H
#define SPARSENAL_GENLASSO_CERTIFICATE_H
// Optimality certificates for the raw Gaussian generalized lasso, shared by
// the engines, the adaptive-sieving driver and the active-set polish.
#include "sparsenal_types.h"
#include <Eigen/SparseCore>
#include <algorithm>
#include <cmath>
#include <limits>

namespace sparsenal {

// Complementarity measured in objective units. For duals clipped to their
// boxes and s = grad + z1 + D'z2, convexity of the loss gives
//   F(beta) - F(beta*) <= C + s'(beta - beta*),
//   C = sum_r (lam2 |Db_r| - z2_r Db_r) + sum_j (lam1 |beta_j| - z1_j beta_j) >= 0.
// The rowwise residuals of the certificates below are in primal units, and
// with a badly conditioned D (second differences, cond(DD') ~ p^4) lambda is
// large enough that rows passing them at 1e-7 still leave C at several
// percent of F. Returned relative to 1 + loss + penalty; a negative `loss`
// means the caller cannot form it and passes a fallback scale instead.
inline double genlasso_gap_term(const VectorXd& beta, const VectorXd& Db,
    const VectorXd& z1, const VectorXd& z2, double lam1, double lam2, double loss) {
  double C = 0.0, pen = 0.0;
  for (int j = 0; j < beta.size(); ++j) {
    const double zc = std::min(std::max(z1(j), -lam1), lam1);
    C += lam1 * std::abs(beta(j)) - zc * beta(j); pen += lam1 * std::abs(beta(j));
  }
  for (int r = 0; r < Db.size(); ++r) {
    const double zc = std::min(std::max(z2(r), -lam2), lam2);
    C += lam2 * std::abs(Db(r)) - zc * Db(r); pen += lam2 * std::abs(Db(r));
  }
  return std::max(0.0, C) / (1.0 + pen + std::max(0.0, loss));
}


// Full KKT certificate for the original raw Gaussian objective. In addition
// to coefficient stationarity, each dual must be feasible and represent a
// subgradient at the returned coefficient/difference, and the complementarity
// gap must be small relative to the objective. No rank assumption on D.
// `loss` = 1/2 ||A beta - b||^2 when the caller has it; otherwise (loss < 0)
// max|beta| max|A'b| stands in for its scale. `stationarity`, when given,
// receives the measure without the gap term. The engines steer their inner
// tolerances and outer stops by it: the gap term reaches tol only when the
// primal ALM iterate is exact to near rounding, so steering by it left the
// inner solves at 1e-3 and the ALM unconverged (October 2026, trend p = 1024).
// The returned value, with the gap, is what the fit reports and certifies;
// points the engine cannot make exact are left to the active-set polish.
double genlasso_kkt(const VectorXd& beta, const VectorXd& grad,
    const Eigen::SparseMatrix<double>& D, const VectorXd& z1,
    const VectorXd& z2, double lam1, double lam2, double Atb_scale,
    double loss = -1.0, double* stationarity = nullptr);
#ifdef SPARSENAL_DEFINE_GRAPH
double genlasso_kkt(const VectorXd& beta, const VectorXd& grad,
    const Eigen::SparseMatrix<double>& D, const VectorXd& z1,
    const VectorXd& z2, double lam1, double lam2, double Atb_scale,
    double loss, double* stationarity) {
  if (!beta.allFinite() || !grad.allFinite() || !z1.allFinite() || !z2.allFinite())
    return std::numeric_limits<double>::infinity();
  const VectorXd Db=D*beta;
  const double bscale=beta.size() ? beta.cwiseAbs().maxCoeff() : 0.0;
  const VectorXd station=grad+z1+D.transpose()*z2;
  double residual=station.size() ? station.cwiseAbs().maxCoeff()/(1.0+bscale+Atb_scale) : 0.0;
  for (int j=0; j<beta.size(); ++j) {
    const double v=beta(j)+z1(j);
    const double prox=std::copysign(std::max(0.0,std::abs(v)-lam1),v);
    residual=std::max(residual,std::abs(beta(j)-prox)/(1.0+bscale));
    residual=std::max(residual,std::max(0.0,std::abs(z1(j))-lam1)/(1.0+lam1));
  }
  const double dscale=Db.size() ? Db.cwiseAbs().maxCoeff() : 0.0;
  for (int j=0; j<Db.size(); ++j) {
    const double v=Db(j)+z2(j);
    const double prox=std::copysign(std::max(0.0,std::abs(v)-lam2),v);
    residual=std::max(residual,std::abs(Db(j)-prox)/(1.0+dscale));
    residual=std::max(residual,std::max(0.0,std::abs(z2(j))-lam2)/(1.0+lam2));
  }
  if (stationarity) *stationarity = std::isfinite(residual) ? residual : std::numeric_limits<double>::infinity();
  residual=std::max(residual,genlasso_gap_term(beta,Db,z1,z2,lam1,lam2,
                                               loss>=0.0 ? loss : bscale*Atb_scale));
  return std::isfinite(residual) ? residual : std::numeric_limits<double>::infinity();
}
#endif

}  // namespace sparsenal
#endif
