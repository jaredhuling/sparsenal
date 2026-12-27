#ifndef SPARSENAL_GENMCP_LLA_H
#define SPARSENAL_GENMCP_LLA_H

#include "genlasso_face_fit.h"
#include "genmcp_glm_face.h"
#include <memory>
#include "sparsenal_types.h"
#include "families.h"
#include "ssnal_engine_genlasso.h"
#include "glm_genlasso_solve.h"
#include "path_stop.h"
#include "genlasso_graph_preconditioner.h"   // GraphSchurGeometry
#include "genlasso_forest.h"                // ForestUnion
#include <cstdlib>
#include <Eigen/SparseCore>
#include <Eigen/SparseCholesky>
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace sparsenal {

// Generalized MCP means MCP applied to the analysis coefficients:
//
//   sum_i MCP(|(D beta)_i|; lambda, gamma).
//
// It is intentionally distinct from the convex generalized lasso and from the
// unrelated multivariate "GMC" penalty in the signal-processing literature.
// On the raw generalized-lasso loss scale, the penalty is
//
//   loss_scale * MCP(|D beta|; lambda / loss_scale, gamma)
//     = lambda |t| - loss_scale t^2 / (2 gamma)  for |t| <= gamma lambda / loss_scale,
//
// with loss_scale = c the mean curvature of the loss per coefficient,
// c = (1/p) sum_j a_j' W a_j (genmcp_design_scale: W the prior weights, the
// columns a_j centered by their weighted means when the model has an
// intercept). The slope at zero is lambda (hence the SAME lambda_max as
// genlasso), the concavity is c / gamma, so gamma keeps its MCP meaning of
// the ratio of loss curvature to penalty concavity, and the knot
// gamma lambda / c is in the units of beta. c is n for columns with mean square
// one, 1 for the signal approximator (A = I), and the mean prior weight for
// weighted denoising. LLA majorizes it by
// lambda * sum_i w_i |(D beta)_i|, where
// w_i = max(1 - loss_scale*|(D beta)_i|/(gamma*lambda), 0).
// Scaling row i of D by w_i lets the existing generalized-lasso SSNAL engine
// solve that convex majorizer without a second weighted-dual implementation.

inline double genmcp_scalar_value(double a, double lambda, double gamma,
                                  double loss_scale) {
  a = std::abs(a);
  const double knot = gamma * lambda / loss_scale;
  return a <= knot ? lambda * a - loss_scale * a * a / (2.0 * gamma)
                   : 0.5 * gamma * lambda * lambda / loss_scale;
}

// Row weights rw (d.weights, positive): row i carries lambda rw_i, that is
// loss_scale MCP(|(D beta)_i|; lambda rw_i / loss_scale, gamma). nullptr: 1.
inline double genmcp_value(const VectorXd& Db, double lambda, double gamma,
                           double loss_scale, const VectorXd* rw = nullptr) {
  double out = 0.0;
  for (int i = 0; i < Db.size(); ++i)
    out += genmcp_scalar_value(Db(i), rw ? lambda * (*rw)(i) : lambda, gamma, loss_scale);
  return out;
}

// LLA stage weights: the stage penalty is lambda sum_i w_i |(D beta)_i| with
// w_i = rw_i max(0, 1 - |t_i| / knot_i), knot_i = gamma lambda rw_i / loss_scale.
inline VectorXd genmcp_lla_weights(const VectorXd& Db, double lambda,
                                   double gamma, double loss_scale,
                                   const VectorXd* rw = nullptr) {
  VectorXd w(Db.size());
  const double knot = gamma * lambda / loss_scale;
  for (int i = 0; i < Db.size(); ++i) {
    const double c = rw ? (*rw)(i) : 1.0;
    w(i) = c * std::max(0.0, 1.0 - std::abs(Db(i)) / (knot * c));
  }
  return w;
}

struct GenmcpWeightedD {
  Eigen::SparseMatrix<double> D;
  std::vector<int> original_row;
};

inline GenmcpWeightedD genmcp_scale_rows(
    const Eigen::SparseMatrix<double>& D, const VectorXd& w,
    double weight_floor = 1e-14) {
  const int m = D.rows(), p = D.cols();
  std::vector<int> slot(m, -1), rows;
  rows.reserve(m);
  for (int i = 0; i < m; ++i) {
    if (w(i) > weight_floor) {
      slot[i] = (int)rows.size();
      rows.push_back(i);
    }
  }

  std::vector<Eigen::Triplet<double>> trip;
  trip.reserve(D.nonZeros());
  for (int c = 0; c < D.outerSize(); ++c) {
    for (Eigen::SparseMatrix<double>::InnerIterator it(D, c); it; ++it) {
      const int r = (int)it.row();
      if (slot[r] >= 0)
        trip.emplace_back(slot[r], (int)it.col(), w(r) * it.value());
    }
  }
  Eigen::SparseMatrix<double> Dw((int)rows.size(), p);
  Dw.setFromTriplets(trip.begin(), trip.end());
  Dw.makeCompressed();
  return GenmcpWeightedD{Dw, rows};
}

inline VectorXd genmcp_reduce_dual(const GenmcpWeightedD& WD,
                                   const VectorXd& full_dual, int p,
                                   double lambda) {
  const int mr = (int)WD.original_row.size();
  VectorXd reduced = VectorXd::Zero(p + mr);
  if (full_dual.size() == 0) return reduced;
  for (int r = 0; r < mr; ++r) {
    const int original = WD.original_row[r];
    if (original < full_dual.size())
      reduced(p + r) =
          std::min(std::max(full_dual(original), -lambda), lambda);
  }
  return reduced;
}

inline void genmcp_expand_dual(const GenmcpWeightedD& WD,
                               const VectorXd& reduced, int p,
                               VectorXd& full_dual) {
  const int mr = (int)WD.original_row.size();
  if (reduced.size() < p + mr) return;
  full_dual.setZero();
  for (int r = 0; r < mr; ++r)
    full_dual(WD.original_row[r]) = reduced(p + r);
}

// Continuous original MCP certificate. The scalar penalty's concavity is
// loss_scale/gamma. At tau <= gamma/(2*loss_scale) its proximal subproblem is
// strongly convex, and u=prox(u+tau*xi) is equivalent to xi in dP(u). This
// avoids a discontinuous numerical "zero" cutoff on fused differences and
// checks whether the last majorizer's dual also fits the current MCP penalty.
inline double genmcp_original_certificate(
    const Eigen::SparseMatrix<double>& D, const VectorXd& Db,
    const VectorXd& beta, const VectorXd& smooth_grad, double intercept_grad,
    double lambda, double gamma, double loss_scale, const VectorXd& xi,
    bool has_intercept, const VectorXd* rw = nullptr) {
  if (!beta.allFinite() || !Db.allFinite() || !smooth_grad.allFinite() ||
      !xi.allFinite() || xi.size()!=Db.size() || D.rows()!=Db.size() ||
      D.cols()!=beta.size() || smooth_grad.size()!=beta.size() ||
      !std::isfinite(intercept_grad) || !std::isfinite(lambda) || lambda<0.0 ||
      !std::isfinite(gamma) || gamma<=0.0 ||
      !std::isfinite(loss_scale) || loss_scale<=0.0)
    return std::numeric_limits<double>::infinity();
  if (rw && rw->size()!=Db.size()) return std::numeric_limits<double>::infinity();
  const double tau=std::min(1.0,0.5*gamma/loss_scale);
  const double divisor=1.0-tau*loss_scale/gamma;
  VectorXd normal(Db.size());
  double feasibility=0.0;
  for (int i=0; i<Db.size(); ++i) {
    const double li=rw ? lambda*(*rw)(i) : lambda;
    const double knot=gamma*li/loss_scale, threshold=tau*li;
    const double v=Db(i)+tau*xi(i), a=std::abs(v);
    const double prox=a<=threshold ? 0.0 :
        (a<=knot ? std::copysign((a-threshold)/divisor,v) : v);
    normal(i)=(Db(i)-prox)/tau;
    feasibility=std::max(feasibility,std::max(0.0,std::abs(xi(i))-li)/(1.0+li));
  }
  const VectorXd resid=smooth_grad+D.transpose()*xi;
  double station2=resid.squaredNorm();
  if (has_intercept) station2+=intercept_grad*intercept_grad;
  const double denominator=1.0+beta.norm()+smooth_grad.norm();
  const double residual=std::max(feasibility,
      std::max(std::sqrt(station2),normal.norm())/denominator);
  return std::isfinite(residual) ? residual : std::numeric_limits<double>::infinity();
}

// The majorizer's dual in analysis coordinates, xi_i = w_i clip(z_i, lambda)
// on the rows the stage kept (0 elsewhere); empty when the dual is invalid.
inline VectorXd genmcp_xi(const GenmcpWeightedD& WD, const VectorXd& w_old,
                          const VectorXd& weighted_dual, int m, int p, double lambda) {
  const int mr = (int)WD.original_row.size();
  if (weighted_dual.size() < p + mr || !weighted_dual.allFinite()) return VectorXd();
  VectorXd xi = VectorXd::Zero(m);
  for (int r = 0; r < mr; ++r) {
    const int original = WD.original_row[r];
    xi(original) = w_old(original) * std::min(std::max(weighted_dual(p + r), -lambda), lambda);
  }
  return xi;
}

// Transport the majorizer's dual to the original analysis-coordinate scale.
// At an exact LLA fixed point it belongs to the MCP subdifferential. The
// certificate above verifies that property rather than assuming it.
inline double genmcp_stationarity(
    const Eigen::SparseMatrix<double>& D, const VectorXd& Db,
    const VectorXd& beta, const VectorXd& smooth_grad, double intercept_grad,
    double lambda, double gamma, double loss_scale, const VectorXd& w_old,
    const GenmcpWeightedD& WD, const VectorXd& weighted_dual,
    bool has_intercept, const VectorXd* rw = nullptr) {
  const int m = D.rows(), p = D.cols();
  VectorXd xi = VectorXd::Zero(m);
  const int mr = (int)WD.original_row.size();
  if (weighted_dual.size()<p+mr || !weighted_dual.allFinite())
    return std::numeric_limits<double>::infinity();
  VectorXd z2 = VectorXd::Zero(mr);
  if (weighted_dual.size() >= p + mr && mr > 0)
    z2 = weighted_dual.tail(mr);

  for (int r=0; r<mr; ++r) {
    const int original=WD.original_row[r];
    xi(original)=w_old(original)*std::min(std::max(z2(r),-lambda),lambda);
  }
  return genmcp_original_certificate(D,Db,beta,smooth_grad,intercept_grad,
      lambda,gamma,loss_scale,xi,has_intercept,rw);
}

// Stage budgets. Each LLA stage minimizes a convex majorizer of the MCP
// objective, so the stages are a monotone majorize-minimize sequence whose
// rate is linear on a fixed fused pattern: the reduced iteration is
// H0 theta_{k+1} = c + K theta_k with H0 the loss Hessian and K the MCP
// concavity on that pattern, and it contracts at rate rho(H0^{-1} K), which
// approaches 1 as the reduced problem approaches singularity. Measured paths
// need up to a few hundred stages there. The warm, cold and convex attempts
// each get the first min(max_lla, 30) stages, so the choice among starting
// points (and hence the local minimum followed along the path) is the one
// made with a 30-stage budget. The selected attempt, if still uncertified and
// not stopped by a rejected stage, then continues from where it stopped until
// it certifies or its stages reach max_lla. Continuing can only lower that
// attempt's objective, because every accepted stage passes the descent guard.
inline int genmcp_explore_stages(int max_lla) { return std::min(max_lla, 30); }

// Inner tolerance for re-solving a stage whose candidate failed the descent
// guard: three orders tighter, near the engine's attainable accuracy.
inline double genmcp_retry_tol(double inner_tol) {
  return std::max(1e-13, 1e-3 * inner_tol);
}

struct GenmcpPathResult {
  MatrixXd beta;
  VectorXd a0;
  VectorXd kkt;
  VectorXd objective;
  VectorXd deviance;
  std::vector<int> lla_stages;
  std::vector<int> inner_passes;
  std::vector<int> rejected;
  std::vector<int> cold_restarts;
  std::vector<int> converged;
  std::vector<int> convex_selected;
  // Analysis dual of the selected attempt's last stage (m x nl), xi_i = w_i
  // clip(z_i) with w the stage weights and z the stage dual (genmcp_xi): the
  // dual hint of the local-gap certificate (R/nonconvex-gen-gap.R).
  MatrixXd dual;
  int nfit = -1;   // lambdas solved before a path-stop rule fired (-1: all)
};

struct GenmcpAttempt {
  VectorXd beta;
  VectorXd analysis_dual;
  double a0 = 0.0;
  double kkt = std::numeric_limits<double>::infinity();
  double objective = std::numeric_limits<double>::infinity();
  double deviance = std::numeric_limits<double>::infinity();
  int stages = 0;
  int passes = 0;
  int rejected = 0;
  bool converged = false;
  double sigma = 0.0;   // final ALM sigma of the last accepted stage (0: none yet)
  VectorXd xi;          // analysis dual of the last accepted stage (genmcp_xi)
};

// SSNAL_GENMCP_CARRY_SIGMA=0 restarts every stage at sigma0 (A/B measurement).
inline bool genmcp_carry_sigma() {
  const char* e = std::getenv("SSNAL_GENMCP_CARRY_SIGMA");
  return !(e && e[0] == '0');
}

// Attempt selection: a certified attempt beats an uncertified one; between
// two certified attempts the lower objective wins; between two uncertified
// ones the smaller certificate residual (kkt) wins. Selecting uncertified
// attempts by objective instead was measured in November 2026 (lower
// objectives at most differing points, lambda.min changed in 31 of 240 B05
// replicates, mixed estimation error) and not adopted.
inline bool genmcp_prefer_attempt(const GenmcpAttempt& candidate,
                                  const GenmcpAttempt& incumbent) {
  if (candidate.converged != incumbent.converged)
    return candidate.converged;
  if (candidate.converged && incumbent.converged)
    return candidate.objective < incumbent.objective;
  if (std::isfinite(candidate.kkt) != std::isfinite(incumbent.kkt))
    return std::isfinite(candidate.kkt);
  if (candidate.kkt != incumbent.kkt)
    return candidate.kkt < incumbent.kkt;
  return candidate.objective < incumbent.objective;
}

// The optional convex start replaces a certified incumbent only by a material
// objective decrease (the descent guard's 1e-7 relative allowance). Smaller
// differences are inner-solve noise and would only redirect the path's warm
// starts without improving the fit.
inline bool genmcp_prefer_convex(const GenmcpAttempt& candidate,
                                 const GenmcpAttempt& incumbent) {
  if (candidate.converged && incumbent.converged)
    return candidate.objective <
        incumbent.objective - 1e-7 * (1.0 + std::abs(incumbent.objective));
  return genmcp_prefer_attempt(candidate, incumbent);
}

// The signal approximator (A = I) as a design for the Gaussian LLA path:
// products with it are free, and every stage calls the engine in its
// denoising mode, so no p x p identity is ever formed.
struct GenmcpIdentityDesign {
  int p = 0;
  int rows() const { return p; }
  int cols() const { return p; }
  const GenmcpIdentityDesign& transpose() const { return *this; }
};
template <typename Derived>
inline VectorXd operator*(const GenmcpIdentityDesign&, const Eigen::MatrixBase<Derived>& v) {
  return VectorXd(v);
}

// Mean curvature per coefficient of the Gaussian loss 1/2 ||b - A beta||^2,
// c = ||A||_F^2 / p = (1/p) sum_j ||a_j||^2, the loss_scale of the penalty (see
// the top of this file). A design with no curvature falls back to 1.
inline double genmcp_scale_or_one(double c) {
  return (std::isfinite(c) && c > 0.0) ? c : 1.0;
}
inline double genmcp_design_scale(const GenmcpIdentityDesign&) { return 1.0; }
inline double genmcp_design_scale(const MatrixXd& A) {
  return genmcp_scale_or_one(A.squaredNorm() / (double)A.cols());
}
inline double genmcp_design_scale(const Eigen::SparseMatrix<double>& A) {
  return genmcp_scale_or_one(A.squaredNorm() / (double)A.cols());
}
// GLM: the prior-weighted analogue with the columns centered by their
// weighted means, because the unpenalized intercept absorbs the mean:
// c = (1/p) sum_j sum_i pw_i (a_ij - abar_j)^2, abar_j = sum_i pw_i a_ij / sum(pw).
inline double genmcp_glm_design_scale(const MatrixXd& A, const VectorXd& pw) {
  const double W = pw.sum();
  if (!(W > 0.0)) return 1.0;
  double c = 0.0;
  for (int j = 0; j < A.cols(); ++j) {
    const double s1 = pw.dot(A.col(j)), s2 = pw.dot(A.col(j).cwiseAbs2());
    c += std::max(0.0, s2 - s1 * s1 / W);
  }
  return genmcp_scale_or_one(c / (double)A.cols());
}
inline double genmcp_glm_design_scale(const SparseAffineDesign& A, const VectorXd& pw) {
  // A_ij = r_i (x_ij - c_j) / s_j over the stored entries of column j.
  const double W = pw.sum();
  if (!(W > 0.0)) return 1.0;
  const VectorXd wr = pw.cwiseProduct(A.row_scale), wr2 = wr.cwiseProduct(A.row_scale);
  const double swr = wr.sum(), swr2 = wr2.sum();
  double c = 0.0;
  for (int j = 0; j < A.cols(); ++j) {
    double sxx = 0.0, sx2 = 0.0, sx1 = 0.0;
    for (SparseAffineDesign::Sparse::InnerIterator it(*A.raw, A.columns[j]); it; ++it) {
      const int i = (int)it.row(); const double v = it.value();
      sxx += wr2(i) * v * v; sx2 += wr2(i) * v; sx1 += wr(i) * v;
    }
    const double cj = A.center(j), is = A.invscale(j);
    const double s2 = (sxx - 2.0 * cj * sx2 + cj * cj * swr2) * is * is;
    const double s1 = (sx1 - cj * swr) * is;
    c += std::max(0.0, s2 - s1 * s1 / W);
  }
  return genmcp_scale_or_one(c / (double)A.cols());
}

// Fused-pattern jump (Gaussian, graph D). On a fixed pattern of the analysis
// coefficients t = D beta (fused rows F with t = 0, rows S1 with a fixed sign
// s and |t| below the knot, rows S2 at or above it) every LLA stage is the
// same linear iteration (see genmcp_explore_stages), and its limit solves the
// face stationarity system
//   A'A beta - lambda_knot D_S1' D_S1 beta + D_F' z = A'b - lambda D_S1' s,
//   D_F beta = 0,                       lambda_knot = loss_scale / gamma,
// because the stage weight lambda w_i = lambda - lambda_knot |t_i| on S1 and
// 0 on S2. For graph rows, null(D_F) is spanned by the indicators of the
// connected components of the fused edges (columns of N), so beta = N theta
// with  N'(A'A - lambda_knot D_S1'D_S1) N theta = N'A'b - lambda N'D_S1' s.
// The solution is a candidate only: it must keep the pattern, not raise the
// objective, and certify after one ordinary stage from it.
inline std::vector<signed char> genmcp_pattern(const VectorXd& Db, const VectorXd& beta,
                                               double knot, const VectorXd* rw = nullptr) {
  const double fuse = 1e-6 * std::max(1.0, beta.lpNorm<Eigen::Infinity>());
  std::vector<signed char> pat(Db.size());
  for (int i = 0; i < Db.size(); ++i) {
    const double a = std::abs(Db(i)), ki = rw ? knot * (*rw)(i) : knot;
    pat[i] = a <= fuse ? 0 : (a >= ki ? 2 : (Db(i) > 0 ? 1 : -1));
  }
  return pat;
}

inline bool genmcp_jump_enabled() {
  if (const char* e = std::getenv("SSNAL_GENMCP_JUMP")) return e[0] != '0';
  return true;
}

// Newton descent on the Gaussian objective between LLA stages, on unless
// SSNAL_GENMCP_NEWTON is 0; then the jump above runs instead.
inline bool genmcp_gaussian_newton_enabled() {
  const char* e = std::getenv("SSNAL_GENMCP_NEWTON");
  return !(e && e[0] == '0');
}

template <typename Design>
inline bool genmcp_face_solve(const Design& A, const VectorXd& b,
    const MatrixXd* AtA, const VectorXd* Atb,
    const Eigen::SparseMatrix<double>& D, const GraphSchurGeometry& geometry,
    const std::vector<signed char>& pat, double lambda, double gamma,
    double loss_scale, VectorXd& beta, const VectorXd* rw = nullptr,
    const Eigen::SparseMatrix<double>* sgram = nullptr, const VectorXd* satb = nullptr) {
  const int p = D.cols(), m = D.rows();
  if (!geometry.valid) return false;
  ForestUnion sets(p);
  for (int i = 0; i < m; ++i)
    if (pat[i] == 0 && geometry.from[i] >= 0) sets.join(geometry.from[i], geometry.to[i]);
  std::vector<int> root(p, -1), label(p);
  int c = 0;
  for (int j = 0; j < p; ++j) {
    const int r = sets.find(j);
    if (root[r] < 0) root[r] = c++;
    label[j] = root[r];
  }
  if (c > 3000) return false;
  const double knot_slope = loss_scale / gamma;
  // M = D_S1 N, rows S1 only; s = signs.
  std::vector<Eigen::Triplet<double>> tm;
  std::vector<double> sgn;
  int ns = 0;
  const Eigen::SparseMatrix<double, Eigen::RowMajor> Dr(D);
  for (int i = 0; i < m; ++i) {
    if (pat[i] != 1 && pat[i] != -1) continue;
    for (Eigen::SparseMatrix<double, Eigen::RowMajor>::InnerIterator it(Dr, i); it; ++it)
      tm.emplace_back(ns, label[it.col()], it.value());
    sgn.push_back(rw ? pat[i] * (*rw)(i) : (double)pat[i]);   // lambda rw_i s_i
    ++ns;
  }
  Eigen::SparseMatrix<double> M(ns, c);
  M.setFromTriplets(tm.begin(), tm.end());
  VectorXd theta_out;
  const VectorXd s = Eigen::Map<const VectorXd>(sgn.data(), ns);
  const bool trace = std::getenv("SSNAL_GENMCP_JUMP_TRACE") != nullptr;
  if constexpr (std::is_same<Design, GenmcpIdentityDesign>::value) {
    // A = I: G = N'N - knot_slope M'M is sparse (diagonal plus the
    // component adjacency of the S1 rows), so it is factored by a sparse
    // Cholesky. The dense c x c factor it replaces took a third of a chain
    // path (c up to 3,000; November 2026 profile).
    std::vector<Eigen::Triplet<double>> tg;
    tg.reserve(c + 4 * (std::size_t)ns);
    VectorXd rhs = VectorXd::Zero(c);
    for (int j = 0; j < p; ++j) { tg.emplace_back(label[j], label[j], 1.0); rhs(label[j]) += b(j); }
    Eigen::SparseMatrix<double> Gs(c, c);
    Gs.setFromTriplets(tg.begin(), tg.end());
    if (ns > 0) {
      Gs -= knot_slope * Eigen::SparseMatrix<double>(M.transpose() * M);
      rhs -= lambda * (M.transpose() * s);
    }
    Gs.makeCompressed();
    Eigen::SimplicialLLT<Eigen::SparseMatrix<double>, Eigen::Lower, Eigen::AMDOrdering<int>> sllt(Gs);
    if (sllt.info() != Eigen::Success) {
      if (trace) REprintf("jump c=%d ns=%d: face system not positive definite\n", c, ns);
      return false;
    }
    theta_out = sllt.solve(rhs);
    if (sllt.info() != Eigen::Success) return false;
  } else {
    MatrixXd G(c, c);
    VectorXd rhs(c);
    if (sgram && satb) {
      // Sparse design: N'(A'A)N from the sparse Gram, without forming A N.
      std::vector<Eigen::Triplet<double>> tn;
      tn.reserve(p);
      for (int j = 0; j < p; ++j) tn.emplace_back(j, label[j], 1.0);
      Eigen::SparseMatrix<double> N(p, c);
      N.setFromTriplets(tn.begin(), tn.end());
      G = MatrixXd(Eigen::SparseMatrix<double>(N.transpose() * (*sgram) * N));
      rhs = N.transpose() * (*satb);
    } else if (AtA && Atb) {
      MatrixXd T = MatrixXd::Zero(c, p);
      for (int i = 0; i < p; ++i) T.row(label[i]) += AtA->row(i);
      G.setZero();
      for (int j = 0; j < p; ++j) G.col(label[j]) += T.col(j);
      rhs.setZero();
      for (int i = 0; i < p; ++i) rhs(label[i]) += (*Atb)(i);
    } else {
      std::vector<Eigen::Triplet<double>> tn;
      tn.reserve(p);
      for (int j = 0; j < p; ++j) tn.emplace_back(j, label[j], 1.0);
      Eigen::SparseMatrix<double> N(p, c);
      N.setFromTriplets(tn.begin(), tn.end());
      MatrixXd XN;
      if constexpr (std::is_same<Design, Eigen::SparseMatrix<double>>::value)
        XN = MatrixXd(A * N);
      else XN = A * N;
      G.noalias() = XN.transpose() * XN;
      rhs.noalias() = XN.transpose() * b;
    }
    if (ns > 0) {
      G -= knot_slope * MatrixXd(Eigen::SparseMatrix<double>(M.transpose() * M));
      rhs -= lambda * (M.transpose() * s);
    }
    Eigen::LLT<MatrixXd> llt(G);
    if (llt.info() != Eigen::Success) {
      if (trace) REprintf("jump c=%d ns=%d: face system not positive definite\n", c, ns);
      return false;
    }
    theta_out = llt.solve(rhs);
  }
  const VectorXd& theta = theta_out;
  if (!theta.allFinite()) return false;
  VectorXd cand(p);
  for (int j = 0; j < p; ++j) cand(j) = theta(label[j]);
  // The pattern must survive: same signs on S1, S1 below and S2 at or above
  // the knot. Fused rows are exactly zero by construction.
  const VectorXd t = D * cand;
  const double knot = gamma * lambda / loss_scale;
  int bad_knot = 0, bad_sign = 0;
  for (int i = 0; i < m; ++i) {
    if (pat[i] == 0) continue;
    const double a = std::abs(t(i)), ki = rw ? knot * (*rw)(i) : knot;
    if (pat[i] == 2) { if (a < ki) ++bad_knot; continue; }
    if (a >= ki) ++bad_knot;
    else if (t(i) * pat[i] <= 0.0) ++bad_sign;
  }
  if (bad_knot || bad_sign) {
    if (trace) REprintf("jump c=%d ns=%d: pattern changed (knot %d, sign %d)\n", c, ns, bad_knot, bad_sign);
    return false;
  }
  beta = cand;
  return true;
}

template <typename Design>
inline GenmcpPathResult genmcp_gaussian_lla_path(
    const Design& A, const VectorXd& b,
    const Eigen::SparseMatrix<double>& D, const VectorXd& lambda,
    double gamma, double sigma0, double tol, int max_lla,
    int max_outer, int max_inner, const MatrixXd* convex_beta = nullptr,
    PathStop* stop = nullptr, const VectorXd* rw = nullptr) {
  const int p = A.cols(), nl = lambda.size();
  // Mean curvature per coefficient (top of this file): n for columns of mean
  // square one, 1 for A = I. Before November 2026 this was A.rows(), which for
  // the signal approximator put the knot at gamma lambda / p.
  const double loss_scale = genmcp_design_scale(A);
  GenmcpPathResult out;
  out.beta = MatrixXd::Zero(p, nl);
  out.a0 = VectorXd::Zero(nl);
  out.kkt = VectorXd::Constant(nl, std::numeric_limits<double>::infinity());
  out.objective = VectorXd::Constant(nl, std::numeric_limits<double>::infinity());
  out.deviance = VectorXd::Zero(nl);
  out.lla_stages.assign(nl, 0);
  out.inner_passes.assign(nl, 0);
  out.rejected.assign(nl, 0);
  out.cold_restarts.assign(nl, 0);
  out.converged.assign(nl, 0);
  out.convex_selected.assign(nl, 0);
  out.dual = MatrixXd::Zero(D.rows(), nl);

  Eigen::SparseMatrix<double> sparse_gram;
  VectorXd sparse_atb;
  MatrixXd dummy = MatrixXd::Zero(1,1);
  // Tall sparse design whose Gram fills: the dense coefficient Gram from the
  // sparse product, used by the mode-3 engine and the face solves as in the
  // dense path; X itself stays sparse (residuals and deviances use the CSC
  // design).
  bool sparse_dense_gram = false;
  MatrixXd AtA;
  if constexpr (std::is_same<Design,Eigen::SparseMatrix<double>>::value) {
    if (A.rows() >= A.cols()) sparse_gram = pruned_product(A.transpose(), A);
    if (A.rows() < A.cols()) {
      diag_dense_fallback();
      return genmcp_gaussian_lla_path(MatrixXd(A),b,D,lambda,gamma,sigma0,tol,
          max_lla,max_outer,max_inner,convex_beta,stop,rw);
    }
    sparse_atb=A.transpose()*b;
    if (sparse_gram.nonZeros() > 0.25*(double)p*p) {
      diag_dense_fallback();
      sparse_dense_gram = true;
      AtA = MatrixXd(sparse_gram);
      AtA.triangularView<Eigen::StrictlyUpper>() = AtA.transpose();
      { Eigen::SparseMatrix<double> release; sparse_gram.swap(release); }
    }
  }
  const bool wide = A.rows() < A.cols();
  MatrixXd AAt;
  const MatrixXd* AAtp = nullptr;
  if (wide && A.rows() <= GENLASSO_AAT_NMAX) {
    if constexpr (std::is_same<Design,MatrixXd>::value) AAt.noalias() = A*A.transpose();
    AAtp = &AAt;
  }
  // Tall dense: A^T A and A^T b are constant across lambdas and LLA stages, so
  // form them once instead of once per engine call.
  VectorXd Atb;
  if constexpr (std::is_same<Design,MatrixXd>::value) {
    if (!wide) { AtA.noalias() = A.transpose()*A; Atb = A.transpose()*b; }
  }

  GenlassoH0Cache h0cache(&AtA);   // H0 factors shared by every stage (A'A fixed)
  const MatrixXd* AtAp = nullptr;
  const VectorXd* Atbp = nullptr;
  if constexpr (std::is_same<Design,MatrixXd>::value) {
    if (!wide) { AtAp = &AtA; Atbp = &Atb; }
  }
  if (sparse_dense_gram) { AtAp = &AtA; Atbp = &sparse_atb; }
  GraphSchurGeometry geometry;
  geometry.init(Eigen::SparseMatrix<double>(D.transpose()));
  const bool jump = genmcp_jump_enabled() && geometry.valid;
  // One fixed elimination order for the vertex-Laplacian factors of every
  // graph Newton step on this path (genlasso_graph_pcg.h).
  GraphSolveScope graph_solve(D);

  // Each stage is a generalized lasso with the rows of D scaled by the stage
  // weights. On a graph with a design matrix it is solved from the current
  // coefficients by the active-set solver of face_solver.h, whose columns and
  // factor are kept over the stages. The engine takes any stage it refuses.
  GenlassoFaces faces;
  FusedRows fused;   // rows of D as differences and single coefficients
  fused.init(D);
  // Newton descent between stages (genmcp_face_descent.h)
  const bool descend = fused.valid && genmcp_gaussian_newton_enabled();
  constexpr bool kSparse = std::is_same<Design,Eigen::SparseMatrix<double>>::value;
  constexpr bool kFaces = kSparse || std::is_same<Design,MatrixXd>::value;
  using FaceA = typename std::conditional<kSparse, SparseAffineDesign, MatrixXd>::type;
  std::unique_ptr<SparseAffineDesign> affine;
  std::unique_ptr<FaceDesignOf<FaceA>> face_model;
  double face_scale = 1.0;
  if constexpr (kFaces)
    if (fused.valid && !std::getenv("SSNAL_NO_GAUSSIAN_FACE")) {
      if constexpr (kSparse) {
        affine.reset(new SparseAffineDesign(uncentered_design(A)));
        face_model.reset(new FaceDesignOf<FaceA>(*affine, b));
      } else face_model.reset(new FaceDesignOf<FaceA>(design_view(A), b));
      face_scale = std::max(face_model->atb.template lpNorm<Eigen::Infinity>(), 1e-300);
    }

  const int explore = genmcp_explore_stages(max_lla);
  VectorXd x = VectorXd::Zero(p);
  std::vector<char> ever(p, 0);   // coefficients ever nonzero (path stop)
  for (int j = 0; j < nl; ++j) {
    DiagnosticPoint diagnostic_point(j);
    const double lam = lambda(j);
    const double inner_tol = std::min(1e-8, std::max(1e-11, 0.1 * tol));
    // Runs up to `budget` further LLA stages on an attempt, continuing from its
    // current coefficients and analysis dual.
    // One LLA stage from ans (weights at Db = D ans.beta). Returns false when
    // the descent guard rejects the stage; ans is then unchanged.
    auto one_stage = [&](GenmcpAttempt& ans, VectorXd& Db) -> bool {
        diag_work(Work::lla_stages); diag_algorithm(Algorithm::lla);
        const VectorXd w = genmcp_lla_weights(Db, lam, gamma, loss_scale, rw);
        const GenmcpWeightedD WD = genmcp_scale_rows(D, w);
        const Eigen::SparseMatrix<double> WDt = WD.D.transpose();
        VectorXd z0 = genmcp_reduce_dual(WD, ans.analysis_dual, p, lam);
        // Consecutive stages solve nearby majorizers, so a stage starts from
        // the sigma at which the previous one finished rather than sigma0.
        const double s0 = (genmcp_carry_sigma() && ans.sigma > 0.0) ? ans.sigma : sigma0;
        auto inner = [&](const VectorXd& beta0, const VectorXd& dual0,
                         double itol) -> GenlassoResult {
          if constexpr (std::is_same<Design,GenmcpIdentityDesign>::value)
            return ssnal_genlasso_one(dummy,b,WD.D,0.0,lam,beta0,dual0,s0,itol,
                max_outer,max_inner,nullptr,&WDt,true);
          else if constexpr (std::is_same<Design,Eigen::SparseMatrix<double>>::value) {
            if (sparse_dense_gram)
              return ssnal_genlasso_one(dummy,b,WD.D,0.0,lam,beta0,dual0,s0,itol,
                  max_outer,max_inner,nullptr,&WDt,false,nullptr,&sparse_atb,&AtA,&h0cache);
            return ssnal_genlasso_one(dummy,b,WD.D,0.0,lam,beta0,dual0,s0,itol,
                max_outer,max_inner,nullptr,&WDt,false,&sparse_gram,&sparse_atb);
          }
          else return ssnal_genlasso_one(A,b,WD.D,0.0,lam,beta0,dual0,s0,itol,
                max_outer,max_inner,AAtp,&WDt,false,nullptr,
                wide?nullptr:&Atb,wide?nullptr:&AtA,wide?nullptr:&h0cache);
        };
        GenlassoResult r;
        bool by_faces = false;
        if constexpr (kFaces) if (face_model) {
          FusedRows stage_rows;
          stage_rows.init(WD.D);
          const int systems = faces.systems;
          by_faces = genlasso_face_fit(faces, *face_model, WD.D, stage_rows.edges, ans.beta, 0.0, lam,
                                       face_scale, inner_tol, r,
                                       stage_rows.any_single ? &stage_rows.single : nullptr);
          ans.passes += faces.systems - systems;
          if (by_faces) r.sigma = ans.sigma;
        }
        if (!by_faces) { r = inner(ans.beta, z0, inner_tol); ans.passes += r.outer; }

        VectorXd dbc = D * r.beta;
        double devc = (A * r.beta - b).squaredNorm();
        double objc = 0.5 * devc + genmcp_value(dbc, lam, gamma, loss_scale, rw);
        // The convex SSNAL subproblem is solved to a relative residual, so at
        // an LLA fixed point its candidate can differ from the current MCP
        // objective by roundoff/inner-solve noise. A 1e-7 relative allowance
        // prevents that numerical tie from blocking the next stationarity
        // check while still rejecting a material objective increase.
        const double allow = 1e-7 * (1.0 + std::abs(ans.objective));
        // An exact minimizer of the majorizer cannot raise the MCP objective,
        // so an increase means the inner solve stopped too early for the
        // progress left at this stage. Re-solve once, more tightly, from the
        // rejected candidate before giving up on the attempt.
        // The re-solve is kept only if it lowers the candidate's objective: an
        // engine that cannot reach the tighter tolerance (the wide y-form,
        // whose sigma is capped) can end at a worse point.
        if (!std::isfinite(objc) || objc > ans.objective + allow) {
          GenlassoResult rt = inner(r.beta, r.z, genmcp_retry_tol(inner_tol));
          ans.passes += rt.outer;
          const VectorXd dbt = D * rt.beta;
          const double devt = (A * rt.beta - b).squaredNorm();
          const double objt = 0.5 * devt + genmcp_value(dbt, lam, gamma, loss_scale, rw);
          if (std::isfinite(objt) && !(objt >= objc)) {
            r = rt; dbc = dbt; devc = devt; objc = objt;
          }
        }
        if (!std::isfinite(objc) || objc > ans.objective + allow) {
          diag_work(Work::majorizer_rejected);
          return false;
        }

        const VectorXd grad = A.transpose() * (A * r.beta - b);
        ans.kkt = genmcp_stationarity(D, dbc, r.beta, grad, 0.0,
                                      lam, gamma, loss_scale, w, WD, r.z, false, rw);
        ans.xi = genmcp_xi(WD, w, r.z, (int)D.rows(), p, lam);
        ans.beta = r.beta;
        genmcp_expand_dual(WD, r.z, p, ans.analysis_dual);
        Db = dbc;
        ans.objective = objc;
        ans.deviance = devc;
        ans.sigma = r.sigma;
        ++ans.stages;
        return true;
    };
    // Runs up to `budget` further LLA stages on an attempt. With allow_jump,
    // when the fused pattern is unchanged over two stages, the face solve
    // proposes the limit of the stages on that pattern (once per pattern); the
    // proposal replaces the iterate only if it keeps the pattern, does not
    // raise the objective and certifies after one ordinary stage from it.
    // Jumps are allowed only when finishing the selected attempt: during
    // exploration an early certificate would skip the cold and convex
    // attempts, and with them a lower local minimum (seen on a 40-vertex
    // graph, 0.13 percent higher objective at one lambda).
    auto run_stages = [&](GenmcpAttempt& ans, int budget, bool allow_jump) {
      VectorXd Db = D * ans.beta;
      std::vector<signed char> pat_prev;
      bool tried = false;
      const double knot = gamma * lam / loss_scale;
      for (int q = 0; q < budget; ++q) {
        if (!one_stage(ans, Db)) { ans.rejected = 1; break; }
        if (ans.kkt <= tol) break;
        if (descend) {
          if (q + 1 >= budget) continue;
          const MatrixXd* gram = AtAp;
          const Eigen::SparseMatrix<double>* sg = nullptr; const VectorXd* ga = Atbp;
          if constexpr (std::is_same<Design,Eigen::SparseMatrix<double>>::value)
            if (!sparse_dense_gram) { sg = &sparse_gram; ga = &sparse_atb; }
          auto loss = [&] {
            if constexpr (std::is_same<Design,GenmcpIdentityDesign>::value) return GenmcpIdentityLoss{b};
            else return GenmcpGaussianLoss<Design>{A, b, gram, sg, ga};
          }();
          diag_work(Work::genmcp_jump_attempted);
          if (genmcp_face_descend(loss, p, fused, lam, loss_scale / gamma, rw, 50, ans.beta,
                                  ans.objective, ans.passes)) {
            diag_work(Work::genmcp_jump_accepted);
            Db = D * ans.beta;
            ans.deviance = (A * ans.beta - b).squaredNorm();
            ans.objective = 0.5 * ans.deviance + genmcp_value(Db, lam, gamma, loss_scale, rw);
          }
          continue;
        }
        if (!jump || !allow_jump || q + 1 >= budget) continue;
        std::vector<signed char> pat = genmcp_pattern(Db, ans.beta, knot, rw);
        if (pat != pat_prev) { tried = false; pat_prev.swap(pat); continue; }
        if (tried) continue;
        tried = true;
        diag_work(Work::genmcp_jump_attempted);
        VectorXd bj;
        const Eigen::SparseMatrix<double>* sg = nullptr; const VectorXd* sa = nullptr;
        if constexpr (std::is_same<Design,Eigen::SparseMatrix<double>>::value)
          if (!sparse_dense_gram) { sg = &sparse_gram; sa = &sparse_atb; }
        if (!genmcp_face_solve(A, b, wide ? nullptr : AtAp, wide ? nullptr : Atbp,
                               D, geometry, pat_prev, lam, gamma, loss_scale, bj, rw, sg, sa))
          continue;
        GenmcpAttempt trial = ans;
        trial.beta = bj;
        trial.deviance = (A * bj - b).squaredNorm();
        VectorXd Dbj = D * bj;
        trial.objective = 0.5 * trial.deviance + genmcp_value(Dbj, lam, gamma, loss_scale, rw);
        if (!(trial.objective <= ans.objective + 1e-7 * (1.0 + std::abs(ans.objective)))) {
          if (std::getenv("SSNAL_GENMCP_JUMP_TRACE"))
            REprintf("jump lambda %d: objective %.10g above %.10g\n", j, trial.objective, ans.objective);
          continue;
        }
        ++q;
        const bool ok = one_stage(trial, Dbj);
        if (std::getenv("SSNAL_GENMCP_JUMP_TRACE"))
          REprintf("jump lambda %d stage %d: obj %.10g -> %.10g, verify %s kkt %.2e (iterate kkt %.2e)\n",
                   j, ans.stages, ans.objective, trial.objective, ok ? "ok" : "rejected", trial.kkt, ans.kkt);
        if (ok && trial.kkt <= tol) {
          diag_work(Work::genmcp_jump_accepted);
          ans = trial; Db = Dbj;
          break;
        }
      }
      ans.converged = std::isfinite(ans.kkt) && ans.kkt <= tol;
    };
    auto solve_one = [&](const VectorXd& start,
                         const VectorXd& dual_start) -> GenmcpAttempt {
      GenmcpAttempt ans;
      ans.beta = start;
      ans.analysis_dual = dual_start;
      ans.deviance = (A * ans.beta - b).squaredNorm();
      ans.objective = 0.5 * ans.deviance +
                      genmcp_value(D * ans.beta, lam, gamma, loss_scale, rw);
      run_stages(ans, explore, false);
      return ans;
    };

    // Carry the primal path warm start, but begin each new lambda with a zero
    // dual. The weighted analysis operator and dual box both change with
    // lambda; a previous-lambda dual can send a nonconvex majorizer into an
    // objective-increasing basin. Dual reuse remains active BETWEEN LLA stages
    // at the same lambda, where it is both safe and useful.
    GenmcpAttempt selected =
        solve_one(x, VectorXd::Zero(D.rows()));
    int total_passes = selected.passes;
    int total_rejections = selected.rejected;
    const bool have_convex = convex_beta && j < convex_beta->cols() &&
                             convex_beta->col(j).allFinite();
    auto run_cold = [&]() {
      GenmcpAttempt cold =
          solve_one(VectorXd::Zero(p), VectorXd::Zero(D.rows()));
      diag_work(Work::cold_restart_attempted);
      out.cold_restarts[j] = 1;
      total_passes += cold.passes;
      total_rejections += cold.rejected;
      if (genmcp_prefer_attempt(cold, selected)) { diag_work(Work::cold_restart_accepted); selected = cold; }
    };
    // The cold attempt repeats the warm one exactly when the warm start is
    // zero (the first lambda, or a single-lambda fit): both start from beta = 0
    // with a zero dual, and an attempt is a deterministic function of its
    // start. Its result could not be preferred (genmcp_prefer_attempt is
    // strict on equal attempts), so it is not run.
    if ((!selected.converged || selected.rejected) && !x.isZero(0.0)) run_cold();
    // Optional convex start: LLA from the generalized-lasso solution at the
    // same lambda. It always runs when supplied, because a converged warm
    // attempt can still be a higher-objective stationary point; selection
    // then prefers a materially lower objective among converged attempts.
    // (A cold restart gated on the warm attempt's rejection alone was 20 to
    // 45 percent faster but ended at higher objectives at 3 to 12 of 30
    // lambdas, up to 3 percent, October 2026; not adopted.)
    if (have_convex) {
      GenmcpAttempt convex =
          solve_one(convex_beta->col(j), VectorXd::Zero(D.rows()));
      total_passes += convex.passes;
      total_rejections += convex.rejected;
      if (genmcp_prefer_convex(convex, selected)) {
        selected = convex;
        out.convex_selected[j] = 1;
      }
    }
    // Finish the selected attempt (see genmcp_explore_stages).
    if (!selected.converged && !selected.rejected &&
        selected.stages < max_lla) {
      const int before = selected.passes;
      run_stages(selected, max_lla - selected.stages, true);
      total_passes += selected.passes - before;
      total_rejections += selected.rejected;
    }

    x = selected.beta;
    out.beta.col(j) = x;
    out.kkt(j) = selected.kkt;
    out.objective(j) = selected.objective;
    out.deviance(j) = selected.deviance;
    out.lla_stages[j] = selected.stages;
    out.inner_passes[j] = total_passes;
    out.rejected[j] = total_rejections;
    out.converged[j] = selected.converged;
    if (selected.xi.size() == D.rows()) out.dual.col(j) = selected.xi;
    // glmnet-parity path truncation (path_stop.h). For generalized MCP the
    // deviance rule matters beyond parity: MCP stops penalizing differences
    // beyond its knot, so a GLM path can separate (deviance ratio 1,
    // coefficients in the hundreds), where the solver otherwise spends almost
    // all its time (binomial, October 2026).
    if (stop) {
      int df = 0;
      for (int i = 0; i < p; ++i) if (out.beta(i, j) != 0.0) { ++df; ever[i] = 1; }
      int ever_active = 0;
      for (char e : ever) ever_active += e;
      if (stop->should_stop(df, ever_active, out.deviance(j), selected.converged != 0)) {
        out.nfit = j + 1;
        break;
      }
    }
  }
  return out;
}

template <typename Design>
inline GenmcpPathResult genmcp_glm_lla_path(
    const Design& A, const VectorXd& y, const VectorXd& pw,
    const VectorXd& off, int code, const fglm::FamilyParams& params,
    const Eigen::SparseMatrix<double>& D, const VectorXd& lambda,
    double gamma, double sigma0, double tol, int max_lla, int max_irls,
    int max_outer, int max_inner, double a0_init,
    const MatrixXd* convex_beta = nullptr, const VectorXd* convex_a0 = nullptr,
    PathStop* stop = nullptr, const VectorXd* rw = nullptr) {
  const int n = A.rows(), p = A.cols(), nl = lambda.size();
  // Prior-weighted, intercept-centered mean curvature per coefficient (top of
  // this file); sum(pw) for weighted-standardized columns. Before November
  // 2026 this was sum(pw) for every design.
  const double loss_scale = genmcp_glm_design_scale(A, pw);
  GenmcpPathResult out;
  out.beta = MatrixXd::Zero(p, nl);
  out.a0 = VectorXd::Zero(nl);
  out.kkt = VectorXd::Constant(nl, std::numeric_limits<double>::infinity());
  out.objective = VectorXd::Constant(nl, std::numeric_limits<double>::infinity());
  out.deviance = VectorXd::Zero(nl);
  out.lla_stages.assign(nl, 0);
  out.inner_passes.assign(nl, 0);
  out.rejected.assign(nl, 0);
  out.cold_restarts.assign(nl, 0);
  out.converged.assign(nl, 0);
  out.convex_selected.assign(nl, 0);
  out.dual = MatrixXd::Zero(D.rows(), nl);

  VectorXd x = VectorXd::Zero(p);
  double a0 = a0_init;
  auto evaluate = [&](const VectorXd& beta, double intercept, double lam,
                      VectorXd* grad, double* igrad, double* dev) -> double {
    VectorXd eta = intercept * VectorXd::Ones(n) + A * beta + off;
    Eigen::ArrayXd ea = eta.array(), mu(n), me(n), va(n);
    if (!fglm::valideta(code, params, ea))
      return std::numeric_limits<double>::infinity();
    fglm::linkinv(code, params, ea, mu);
    if (!fglm::validmu(code, params, mu))
      return std::numeric_limits<double>::infinity();
    fglm::mu_eta(code, params, ea, me);
    fglm::variance(code, params, mu, va);
    Eigen::ArrayXd score = pw.array() * (mu - y.array()) * me / va;
    if (grad) *grad = A.transpose() * score.matrix();
    if (igrad) *igrad = score.sum();
    const double dv = fglm::dev_from_eta_sum(code, params, y.array(), ea,
                                             pw.array());
    if (dev) *dev = dv;
    return 0.5 * dv + genmcp_value(D * beta, lam, gamma, loss_scale, rw);
  };

  GenlassoFaces faces;   // component columns kept over the stages
  // On a graph, Newton steps on the MCP objective follow each stage
  // (genmcp_glm_face.h): on a fixed pattern the stages alone converge linearly.
  FusedRows graph;
  if (genmcp_glm_face_enabled()) graph.init(D);
  const bool domain_rows = graph.valid && glm_has_convex_domain(code) &&
      glm_domain_newton_enabled() && DomainLoss(y, pw, code).n_can > 0;
  const int explore = genmcp_explore_stages(max_lla);
  std::vector<char> ever(p, 0);   // coefficients ever nonzero (path stop)
  const double dev_floor = (stop && stop->nulldev > 0.0 && stop->devmax < 1.0)
      ? (1.0 - stop->devmax) * stop->nulldev : -1.0;
  // A Poisson or Gamma fit past the floor usually still has a minimizer, which
  // the Newton steps reach, so its stages may continue for a while.
  const bool past_floor = graph.valid &&
      (code == fglm::FAM_POISSON_LOG || code == fglm::FAM_GAMMA_LOG);
  const double stage_floor = past_floor ? -1.0 : dev_floor;
  for (int j = 0; j < nl; ++j) {

    DiagnosticPoint diagnostic_point(j);
    const double lam = lambda(j);
    const double inner_tol = std::min(1e-8, std::max(1e-10, 0.1 * tol));
    // Runs up to `budget` further LLA stages on an attempt (Gaussian twin).
    bool separated = false;
    bool exact_stalled = false;   // see glm_genlasso_path; kept across stages
    auto run_stages = [&](GenmcpAttempt& ans, int budget) {
      VectorXd Db = D * ans.beta;
      for (int q = 0; q < budget; ++q) {

        diag_work(Work::lla_stages); diag_algorithm(Algorithm::lla);
        const VectorXd w = genmcp_lla_weights(Db, lam, gamma, loss_scale, rw);
        const GenmcpWeightedD WD = genmcp_scale_rows(D, w);
        VectorXd one_lambda(1);
        one_lambda(0) = lam;
        VectorXd z0 = genmcp_reduce_dual(WD, ans.analysis_dual, p, lam);
        GlmGenlassoPath r = glm_genlasso_path(
            A, y, pw, off, code, params, WD.D, one_lambda, 0.0,
            sigma0, inner_tol, max_irls, max_outer, max_inner,
            &ans.beta, &ans.a0, &z0, stage_floor, &exact_stalled, nullptr, &faces);
        ans.passes += r.iter.empty() ? 0 : r.iter[0];

        VectorXd xc = r.beta.col(0);
        double a0c = r.a0(0);
        VectorXd grad;
        double igrad = 0.0, devc = 0.0;
        double objc = evaluate(xc, a0c, lam, &grad, &igrad, &devc);
        const double allow = 1e-7 * (1.0 + std::abs(ans.objective));
        // Descent-guard retry, as in the Gaussian path.
        if ((!std::isfinite(objc) || objc > ans.objective + allow) &&
            xc.allFinite() && std::isfinite(a0c) &&
            r.z_last.size() == p + WD.D.rows()) {
          const VectorXd zr = r.z_last;
          GlmGenlassoPath rt = glm_genlasso_path(
              A, y, pw, off, code, params, WD.D, one_lambda, 0.0,
              sigma0, genmcp_retry_tol(inner_tol), max_irls, max_outer,
              max_inner, &xc, &a0c, &zr, stage_floor, &exact_stalled, nullptr, &faces);
          ans.passes += rt.iter.empty() ? 0 : rt.iter[0];
          VectorXd gradt;
          double igradt = 0.0, devt = 0.0;
          const VectorXd xt = rt.beta.col(0);
          const double a0t = rt.a0(0);
          const double objt = evaluate(xt, a0t, lam, &gradt, &igradt, &devt);
          if (std::isfinite(objt) && !(objt >= objc)) {   // keep only if lower
            r = rt; xc = xt; a0c = a0t; objc = objt;
            grad = gradt; igrad = igradt; devc = devt;
          }
        }
        if (!std::isfinite(objc) || objc > ans.objective + allow) {
          diag_work(Work::majorizer_rejected);
          ans.rejected = 1;
          // The descent above can reach a saturated fit between two stages.
          if (domain_rows && dev_floor > 0.0 && ans.deviance <= dev_floor) separated = true;
          break;
        }

        const VectorXd dbc = D * xc;
        // At a boundary the likelihood dual includes the domain normal.
        // Check it at the returned predictor and use it in the original
        // MCP equations, after any descent retry selected a new point.
        double domain_residual=0.0;
        if (r.domain.dual.size()) {
          const VectorXd eta=(A*xc+off).array()+a0c;
          domain_residual=r.domain.residual(eta,y,pw,code);
          grad=A.transpose()*r.domain.dual;
          igrad=r.domain.dual.sum();
        }
        ans.kkt = genmcp_stationarity(D, dbc, xc, grad, igrad, lam,
                                      gamma, loss_scale, w, WD, r.z_last, true, rw);
        ans.kkt=std::max(ans.kkt,domain_residual);
        ans.xi = genmcp_xi(WD, w, r.z_last, (int)D.rows(), p, lam);
        ans.beta = xc;
        ans.a0 = a0c;
        genmcp_expand_dual(WD, r.z_last, p, ans.analysis_dual);
        Db = dbc;
        ans.objective = objc;
        ans.deviance = devc;
        ++ans.stages;
        if (ans.kkt <= tol) break;
        if (dev_floor > 0.0 && devc <= dev_floor && (!past_floor || ans.stages >= 20)) { separated = true; break; }
        if (graph.valid && q + 1 < budget) {
          diag_work(Work::genmcp_jump_attempted);
          if (domain_rows) {
            GenmcpAttempt trial = ans;
            VectorXd nu = faces.nu;
            if (genmcp_domain_descend(A, y, pw, off, code, params, graph, lam, loss_scale / gamma, rw,
                                      50, nu, trial.beta, trial.a0, trial.passes)) {
              trial.objective = evaluate(trial.beta, trial.a0, lam, nullptr, nullptr, &trial.deviance);
              if (trial.objective <= ans.objective + 1e-12 * (1.0 + std::abs(ans.objective))) {
                diag_work(Work::genmcp_jump_accepted);
                ans = trial; faces.nu = nu;
                Db = D * ans.beta;
              }
            }
          } else if (genmcp_glm_face_descend(A, y, pw, off, code, params, graph, lam, loss_scale / gamma, rw,
                                      50, ans.beta, ans.a0, ans.objective, ans.passes)) {
            diag_work(Work::genmcp_jump_accepted);
            Db = D * ans.beta;
          }
        }
      }
      ans.converged = std::isfinite(ans.kkt) && ans.kkt <= tol;
    };
    auto solve_one = [&](const VectorXd& beta_start, double a0_start,
                         const VectorXd& dual_start) -> GenmcpAttempt {
      GenmcpAttempt ans;
      ans.beta = beta_start;
      ans.a0 = a0_start;
      ans.analysis_dual = dual_start;
      ans.objective = evaluate(ans.beta, ans.a0, lam, nullptr, nullptr,
                               &ans.deviance);
      run_stages(ans, explore);
      return ans;
    };

    GenmcpAttempt selected =
        solve_one(x, a0, VectorXd::Zero(D.rows()));
    int total_passes = selected.passes;
    int total_rejections = selected.rejected;
    if (!separated && (!selected.converged || selected.rejected)) {
      GenmcpAttempt cold = solve_one(VectorXd::Zero(p), a0_init,
                                     VectorXd::Zero(D.rows()));
      diag_work(Work::cold_restart_attempted);
      out.cold_restarts[j] = 1;
      total_passes += cold.passes;
      total_rejections += cold.rejected;
      if (genmcp_prefer_attempt(cold, selected)) { diag_work(Work::cold_restart_accepted); selected = cold; }
    }
    // Optional convex start, as in the Gaussian path.
    if (!separated && convex_beta && convex_a0 && j < convex_beta->cols() &&
        j < convex_a0->size() && convex_beta->col(j).allFinite() &&
        std::isfinite((*convex_a0)(j))) {
      GenmcpAttempt convex = solve_one(convex_beta->col(j), (*convex_a0)(j),
                                       VectorXd::Zero(D.rows()));
      total_passes += convex.passes;
      total_rejections += convex.rejected;
      if (genmcp_prefer_convex(convex, selected)) {
        selected = convex;
        out.convex_selected[j] = 1;
      }
    }
    // Finish the selected attempt (see genmcp_explore_stages).
    if (!separated && !selected.converged && !selected.rejected &&
        selected.stages < max_lla) {
      const int before = selected.passes;
      run_stages(selected, max_lla - selected.stages);
      total_passes += selected.passes - before;
      total_rejections += selected.rejected;
    }

    x = selected.beta;
    a0 = selected.a0;
    out.beta.col(j) = x;
    out.a0(j) = a0;
    out.kkt(j) = selected.kkt;
    out.objective(j) = selected.objective;
    out.deviance(j) = selected.deviance;
    out.lla_stages[j] = selected.stages;
    out.inner_passes[j] = total_passes;
    out.rejected[j] = total_rejections;
    out.converged[j] = selected.converged;
    if (selected.xi.size() == D.rows()) out.dual.col(j) = selected.xi;
    // glmnet-parity path truncation (path_stop.h). For generalized MCP the
    // deviance rule matters beyond parity: MCP stops penalizing differences
    // beyond its knot, so a GLM path can separate (deviance ratio 1,
    // coefficients in the hundreds), where the solver otherwise spends almost
    // all its time (binomial, October 2026).
    // A separated fit (deviance at or below (1 - devmax) nulldev) ends the
    // path here, uncertified; R warns.
    if (separated) { out.nfit = j + 1; break; }
    if (stop) {
      int df = 0;
      for (int i = 0; i < p; ++i) if (out.beta(i, j) != 0.0) { ++df; ever[i] = 1; }
      int ever_active = 0;
      for (char e : ever) ever_active += e;
      if (stop->should_stop(df, ever_active, out.deviance(j), selected.converged != 0)) {
        out.nfit = j + 1;
        break;
      }
    }
  }
  return out;
}

}  // namespace sparsenal

#endif  // SPARSENAL_GENMCP_LLA_H
