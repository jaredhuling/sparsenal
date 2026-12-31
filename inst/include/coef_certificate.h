#ifndef SPARSENAL_COEF_CERTIFICATE_H
#define SPARSENAL_COEF_CERTIFICATE_H
// Objective-scale certificate for the coefficient penalties other than the
// lasso (October 2026): the sparse group lasso (group lasso when
// alpha = 0, including the latent copies of overlapping groups), and the
// nonconvex MCP, group MCP, SSL, TWIN and group TWIN penalties, on the scaled
// problem of each route,
//
//   F(x) = L(x) + P(x),
//
// with L = 1/2 ||A x - b||^2 (Gaussian) or (1/2n) deviance (GLM, intercept
// free) and P the penalty in standardized coordinates.
//
// Why (Tecator spectra, n = 172, p = 100). As for the lasso
// (lasso_certificate.h), the normalized stationarity residual bounds the error
// in F only through the conditioning of A. Certified points of every one of
// these penalties were up to 1e-1 (relative) above the minimum (group lasso,
// sparse group lasso) or above the objective reached by a monotone
// majorize-minimize descent started at the point (MCP, group MCP, SSL, TWIN,
// group TWIN), in flat valleys of the loss.
//
// Local convex model. At the point xh, each penalty is replaced by a convex
// function Pbar_xh with Pbar_xh(xh) = P(xh) and Pbar_xh >= P everywhere (for
// the sparse group lasso, Pbar = P):
//   * MCP, group MCP, SSL: P is a sum of concave nondecreasing functions of
//     |x_j| (or of ||x_g||), so the tangent line at the current value lies
//     above it (the local linear approximation of Zou and Li, 2008): a
//     weighted lasso (group lasso) with weights P'(|xh_j|) (P'(||xh_g||)).
//     Weights that vanish (MCP past its knot) leave the coordinate (group)
//     unpenalized.
//   * TWIN, group TWIN: rho rises concavely to its peak at tau and decreases
//     past it. For t0 = |xh_j| (||xh_g||) <= tau the tangent line, whose slope
//     is >= 0, lies above rho everywhere (groupfused_twin.h); for t0 > tau the
//     sharp quadratic rho(t0) + rho'(t0) n0'(u - u0) + kappa/2 ||u - u0||^2,
//     kappa = twin_kappa_majorant (de Leeuw and Lange, 2009, sharp
//     majorization, computed so that it is valid for every t0), does, because
//     rho'(t0) <= 0 makes the radial direction the worst one. Such a group is
//     smooth in the model.
// Q_xh = L + Pbar_xh is convex, Q_xh(xh) = F(xh) and Q_xh >= F. Its duality gap
// G at xh bounds Q_xh(xh) - min Q_xh: xh minimizes the majorant to within G,
// and the next step z_MM = argmin Q_xh of the majorize-minimize iteration
// lowers Q_xh by at most G. It does not bound the decrease of F, since
//   F(xh) - F(z_MM) = [Q_xh(xh) - Q_xh(z_MM)] + [Q_xh(z_MM) - F(z_MM)]
// and the majorization slack in the second bracket is >= 0 and can be large
// when z_MM is far from xh (a nearly flat model: certified binomial group MCP
// points were lowered by 5e-4 by one exact step).
// G = 0 exactly when xh is a stationary point of F (the subgradient of Q_xh
// at xh is that of F). For the sparse group lasso Q = F and G bounds
// F(xh) - F* directly.
//
// Duality gap of the model (Gaussian loss). Write the model as
//   Q(x) = 1/2 ||A x - b||^2 + sum_{g in N} R_g(x_g) + sum_{g in K} q_g(x_g),
// R_g(v) = sum_j c1_j |v_j| + c2_g ||v||_2 (nonsmooth groups N), and
// q_g(v) = d_g'(v - xh_g) + kappa_g / 2 ||v - xh_g||^2 (smooth groups K).
// For xi in R^n and s_g = -(A'xi)_g on K, Fenchel-Young gives
//   1/2 ||u||^2 >= xi'u - 1/2 ||xi||^2 and q_g(v) >= s_g'v - q_g*(s_g).
// The conjugate of R_g is the indicator of D_g = {z : ||S_{c1}(z)||_2 <= c2_g}
// (the Minkowski sum of the l_inf box with radii c1 and the l2 ball of radius
// c2, S the soft threshold), so R_g(v) >= -v'h_g whenever h_g = (A'xi)_g lies
// in D_g; a group with c1 = 0 and c2 = 0 is unpenalized and needs h_g = 0.
// Summing these at u = A z - b for any z gives Q(z) >= D(xi) with the
// constants cancelling, and the gap at x, with r = A x - b, is the sum of
// nonnegative terms
//   G = 1/2 ||r - xi||^2 + sum_{g in N} [R_g(x_g) + x_g'h_g]
//       + sum_{g in K} ||q_g'(x_g) + h_g||^2 / (2 kappa_g),
// the last because q_g + q_g* - s'v is kappa/2 ||v - v_s||^2 at the
// minimizer v_s of q_g - s'v. The dual point is xi = theta xi0, xi0 the
// residual projected off the unpenalized columns (as for the lasso), and
// theta in [0, 1] the largest value with theta h0_g in D_g for every group,
// found exactly per group (coef_group_theta): ||S_{c1}(theta h)||^2 is a
// nondecreasing piecewise quadratic in theta with breakpoints c1_j / |h_j|.
// relative = G / F(xh); for the convex penalty, relative <= tol gives
// (F - F*) / F* <= tol / (1 - tol), as for the lasso.
//
// GLM loss: the bound of glm_lasso_certificate.h with this penalty: the
// intercept and the unpenalized coordinates are refitted (refit gain added),
// v = theta u with u the gradient of the loss in the linear predictor, the
// exact Fenchel-Young term of the loss, the group terms above with h = A'v,
// and the smooth-group terms ||q_g' + h_g||^2 / (2 kappa_g).
//
// Refinement (only for points whose stationarity residual passed). The model
// is minimized by an active-set Newton method (coef_model_minimize): Newton
// steps on the smooth restriction of Q to the current support, with a line
// search that stops at the first coordinate reaching zero, and proximal
// gradient steps to add coordinates and groups. For the nonconvex penalties
// the model is rebuilt at the new point and minimized again (the
// majorize-minimize iteration; each step lowers F) until its gap at the
// current point passes. For SSL with adaptive theta, theta is updated after
// each step by its closed-form maximizer. GLM: proximal Newton on the model,
// each weighted least-squares subproblem minimized by coef_model_minimize.
// The refined point replaces the solver's only if it passes the route's own
// stationarity residual and the gap, or lowers both F and the gap.
#include "sparsenal_types.h"
#include "support_times.h"
#include "column_products.h"
#include "lasso_certificate.h"
#include "chol_update.h"
#include "glm_lasso_certificate.h"
#include "penalty_sgl.h"
#include "penalty_twin.h"
#include <Eigen/Cholesky>
#include <Eigen/QR>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <cmath>
#include <functional>
#include <limits>
#include <vector>

namespace sparsenal {

enum CoefPenaltyKind { COEF_SGL = 0, COEF_MCP = 1, COEF_GROUPMCP = 2, COEF_SSL = 3,
                       COEF_TWIN = 4, COEF_GROUPTWIN = 5 };

struct CoefRefitCache;

struct CoefPenaltySpec {
  int kind = COEF_SGL;
  CoefRefitCache* rcache = nullptr;       // GLM refit factorization kept along the path
  std::vector<std::vector<int>> groups;   // partition of 0..p-1 (singletons for coordinate penalties)
  VectorXi gid;                           // group of each coordinate
  VectorXd gw;                            // group weights (grouped penalties)
  VectorXd pf;                            // coordinate factors (MCP, SSL, TWIN); empty = 1
  double alpha = 0.0, gamma = 3.0, tau = 0.15, lambda1 = 1.0, ssl_scale = 1.0;
  int variant = 1;                        // TWIN: 0 = twin.a, 1 = twin.b
  bool ssl_adaptive = false;              // SSL: theta updated with the coefficients
  double fac(int j) const { return pf.size() ? pf(j) : 1.0; }
  bool grouped() const { return kind == COEF_SGL || kind == COEF_GROUPMCP || kind == COEF_GROUPTWIN; }
  int ngroups() const { return (int)groups.size(); }
};

inline CoefPenaltySpec coef_spec_make(int kind, int p, const VectorXi& gid, const VectorXd& gw,
                                      const VectorXd& pf) {
  CoefPenaltySpec S;
  S.kind = kind; S.pf = pf;
  const bool grouped = kind == COEF_SGL || kind == COEF_GROUPMCP || kind == COEF_GROUPTWIN;
  if (grouped) {
    S.gid = gid; S.gw = gw;
    S.groups = sgl_group_index(gid, (int)gw.size());
  } else {
    S.gid.resize(p); S.groups.resize(p);
    for (int j = 0; j < p; ++j) { S.gid(j) = j; S.groups[j] = {j}; }
    S.gw = VectorXd::Ones(p);
  }
  return S;
}

inline double coef_group_norm(const VectorXd& x, const std::vector<int>& idx) {
  double s = 0.0;
  for (int j : idx) s += x(j) * x(j);
  return std::sqrt(s);
}

inline double coef_mcp_value(double u, double mu, double gamma) {
  return u <= gamma * mu ? mu * u - u * u / (2.0 * gamma) : 0.5 * gamma * mu * mu;
}

// SSL on one coordinate with rates l0 (spike) and l1 (slab): value relative to
// zero, -log[(theta psi1(u) + (1 - theta) psi0(u)) / (theta psi1(0) + (1 - theta) psi0(0))],
// slope lambda*(u) = l1 p* + l0 (1 - p*) and the slab posterior p*.
inline void coef_ssl_scalar(double u, double l0, double l1, double th, double& val,
                            double& slope, double& post) {
  const double ls = std::log(th) + std::log(l1) - l1 * u;
  const double lp = std::log1p(-th) + std::log(l0) - l0 * u;
  const double m = std::max(ls, lp);
  const double ld = m + std::log(std::exp(ls - m) + std::exp(lp - m));
  const double l0z = std::log(th * l1 + (1.0 - th) * l0);
  val = l0z - ld;
  post = 1.0 / (1.0 + std::exp(lp - ls));
  slope = l1 * post + l0 * (1.0 - post);
}

// P(x) of the penalty (the objective's own penalty term).
inline double coef_penalty_value(const CoefPenaltySpec& S, const VectorXd& x, double lam,
                                 double theta) {
  double v = 0.0;
  switch (S.kind) {
  case COEF_SGL: {
    double l1 = 0.0, gr = 0.0;
    for (int g = 0; g < S.ngroups(); ++g) {
      double s2 = 0.0;
      for (int j : S.groups[g]) { l1 += std::abs(x(j)); s2 += x(j) * x(j); }
      gr += S.gw(g) * std::sqrt(s2);
    }
    return lam * (S.alpha * l1 + (1.0 - S.alpha) * gr);
  }
  case COEF_MCP:
    for (int j = 0; j < x.size(); ++j) v += coef_mcp_value(std::abs(x(j)), lam * S.fac(j), S.gamma);
    return v;
  case COEF_GROUPMCP:
    for (int g = 0; g < S.ngroups(); ++g)
      v += coef_mcp_value(coef_group_norm(x, S.groups[g]), lam * S.gw(g), S.gamma);
    return v;
  case COEF_SSL:
    for (int j = 0; j < x.size(); ++j) {
      const double f = S.fac(j);
      if (!(f > 0.0)) continue;
      double val, sl, post;
      coef_ssl_scalar(std::abs(x(j)), lam * f, S.lambda1 * f, theta, val, sl, post);
      v += val;
    }
    return S.ssl_scale * v;
  case COEF_TWIN: {
    const TwinPenalty pen{S.variant, S.tau};
    for (int j = 0; j < x.size(); ++j) v += S.fac(j) * pen.rho(std::abs(x(j)));
    return lam * v;
  }
  case COEF_GROUPTWIN: {
    const TwinPenalty pen{S.variant, S.tau};
    for (int g = 0; g < S.ngroups(); ++g) v += S.gw(g) * pen.rho(coef_group_norm(x, S.groups[g]));
    return lam * v;
  }
  }
  return std::numeric_limits<double>::quiet_NaN();
}

struct CoefProjCache;

// Local convex model at xhat (see the header comment).
struct CoefLocalModel {
  VectorXd c1;               // per coordinate l1 weight
  VectorXd c2;               // per group l2 weight
  VectorXd kappa;            // per group curvature (smooth groups)
  VectorXd dlin;             // per coordinate: gradient of the smooth majorant at xhat
  VectorXd xhat;
  std::vector<char> quad;    // per group: smooth (quadratic) majorant
  std::vector<char> unpen;   // per coordinate: no penalty in the model
  CoefProjCache* proj = nullptr;   // projection state of the point (coef_certify_point)
};

inline CoefLocalModel coef_local_model(const CoefPenaltySpec& S, const VectorXd& x, double lam,
                                       double theta) {
  const int p = x.size(), ng = S.ngroups();
  CoefLocalModel M;
  M.c1 = VectorXd::Zero(p); M.c2 = VectorXd::Zero(ng); M.kappa = VectorXd::Zero(ng);
  M.dlin = VectorXd::Zero(p); M.xhat = x;
  M.quad.assign(ng, 0); M.unpen.assign(p, 0);
  const TwinPenalty pen{S.variant, S.tau};
  const double kmax = S.variant == 0 ? 1.0 / (S.tau * S.tau) : 2.0 / (S.tau * S.tau);
  for (int g = 0; g < ng; ++g) {
    const auto& idx = S.groups[g];
    switch (S.kind) {
    case COEF_SGL:
      for (int j : idx) M.c1(j) = S.alpha * lam;
      M.c2(g) = (1.0 - S.alpha) * lam * S.gw(g);
      break;
    case COEF_MCP: {
      const int j = idx[0];
      M.c1(j) = std::max(lam * S.fac(j) - std::abs(x(j)) / S.gamma, 0.0);
      break;
    }
    case COEF_GROUPMCP:
      M.c2(g) = std::max(lam * S.gw(g) - coef_group_norm(x, idx) / S.gamma, 0.0);
      break;
    case COEF_SSL: {
      const int j = idx[0];
      const double f = S.fac(j);
      if (f > 0.0) {
        double val, sl, post;
        coef_ssl_scalar(std::abs(x(j)), lam * f, S.lambda1 * f, theta, val, sl, post);
        M.c1(j) = S.ssl_scale * sl;
      }
      break;
    }
    case COEF_TWIN:
    case COEF_GROUPTWIN: {
      const double mu = S.kind == COEF_TWIN ? lam * S.fac(idx[0]) : lam * S.gw(g);
      const double t0 = coef_group_norm(x, idx);
      if (!(mu > 0.0)) break;
      if (t0 <= S.tau) {
        const double sl = mu * pen.rho_prime(t0);   // rho'(0+) = 2 / tau
        if (S.kind == COEF_TWIN) M.c1(idx[0]) = sl; else M.c2(g) = sl;
      } else {
        M.quad[g] = 1;
        M.kappa(g) = mu * twin_kappa_majorant(pen, S.tau, kmax, t0);
        const double d = mu * pen.rho_prime(t0);
        for (int j : idx) M.dlin(j) = d * x(j) / t0;
      }
      break;
    }
    }
  }
  for (int g = 0; g < ng; ++g) {
    if (M.quad[g] || M.c2(g) > 0.0) continue;
    for (int j : S.groups[g]) if (!(M.c1(j) > 0.0)) M.unpen[j] = 1;
  }
  return M;
}

// Value of the model's penalty part (up to the constant that makes the model
// touch F at xhat): sum c1 |x| + sum_N c2 ||x_g|| + sum_K q_g(x_g).
inline double coef_model_penalty(const CoefPenaltySpec& S, const CoefLocalModel& M, const VectorXd& x) {
  double v = 0.0;
  for (int g = 0; g < S.ngroups(); ++g) {
    const auto& idx = S.groups[g];
    if (M.quad[g]) {
      double lin = 0.0, sq = 0.0;
      for (int j : idx) { const double d = x(j) - M.xhat(j); lin += M.dlin(j) * d; sq += d * d; }
      v += lin + 0.5 * M.kappa(g) * sq;
    } else {
      double s2 = 0.0;
      for (int j : idx) { v += M.c1(j) * std::abs(x(j)); s2 += x(j) * x(j); }
      if (M.c2(g) > 0.0) v += M.c2(g) * std::sqrt(s2);
    }
  }
  return v;
}

// Largest theta in [0, 1] with ||S_{c1}(theta h_g)||_2 <= c2 (see the header).
inline double coef_group_theta(const std::vector<int>& idx, const VectorXd& h, const VectorXd& c1,
                               double c2) {
  if (!(c2 > 0.0)) {
    double th = 1.0;
    for (int j : idx) {
      const double a = std::abs(h(j));
      if (a > c1(j)) th = std::min(th, c1(j) / a);
    }
    return th;
  }
  // f(theta) = sum_j (theta a_j - c_j)_+^2, nondecreasing.
  double f1 = 0.0;
  for (int j : idx) { const double e = std::abs(h(j)) - c1(j); if (e > 0.0) f1 += e * e; }
  if (f1 <= c2 * c2) return 1.0;
  std::vector<std::pair<double,int>> bp;
  for (int j : idx) {
    const double a = std::abs(h(j));
    if (a > 0.0) bp.emplace_back(c1(j) / a, j);
  }
  std::sort(bp.begin(), bp.end());
  double Saa = 0.0, Sac = 0.0, Scc = 0.0;
  for (size_t m = 0; m < bp.size(); ++m) {
    const int j = bp[m].second;
    const double a = std::abs(h(j)), c = c1(j);
    Saa += a * a; Sac += a * c; Scc += c * c;
    const double hi = m + 1 < bp.size() ? std::min(1.0, bp[m + 1].first) : 1.0;
    const double fhi = hi * hi * Saa - 2.0 * hi * Sac + Scc;
    if (fhi > c2 * c2 || m + 1 == bp.size() || bp[m + 1].first >= 1.0) {
      // root of theta^2 Saa - 2 theta Sac + Scc - c2^2 on [bp_m, hi]
      const double disc = std::max(0.0, Sac * Sac - Saa * (Scc - c2 * c2));
      double th = (Sac + std::sqrt(disc)) / Saa;
      th = std::min(std::max(th, bp[m].first), hi);
      return std::min(th, 1.0);
    }
  }
  return 1.0;
}

// Work of one product with the design (stored entries).
template <typename D> inline double coef_design_work(const Eigen::MatrixBase<D>& A) { return (double)A.rows() * A.cols(); }
inline double coef_design_work(const SparseAffineDesign& A) {
  return (double)A.raw->nonZeros() + 2.0 * A.rows() + A.cols();
}
// Direct (dense) factorizations of the n x |U| block cost about n |U|^2; they
// are used while that is at most 2e8 or 40 design products, and conjugate
// gradients with products by A otherwise (large sparse designs, where the
// dense block would cost far more than the solver's own work).
template <typename Design>
bool coef_direct_ok(const Design& A, int k) {
  const double direct = (double)A.rows() * k * k;
  return direct <= std::max(2e8, 40.0 * coef_design_work(A));
}
// Columns of the Gram matrix A'A computed on demand (n p each) and kept for
// the rest of the path; only columns of coordinates that some point leaves
// unpenalized are ever formed.
struct CoefGramCache {
  std::function<VectorXd(int)> colfn;
  std::vector<VectorXd> cols;
  std::vector<char> have;
  template <typename Design>
  explicit CoefGramCache(const Design& A)
      : colfn([&A](int j) { return VectorXd(A.transpose() * lasso_design_col(A, j)); }),
        cols(A.cols()), have(A.cols(), 0) {}
  const VectorXd& col(int j) {
    if (!have[j]) { cols[j] = colfn(j); have[j] = 1; }
    return cols[j];
  }
};

// Projection state for one set U of unpenalized columns, kept for one point
// of the path (November 2026). U is fixed within a
// local model and usually across the majorize-minimize steps at a point,
// while the refinement (coef_model_minimize) evaluates the gap at up to
// 200 + 2 min(n, p) iterates. Without this state every evaluation repeated
// the failing routes and the basis factorization: on a 1000 x 5000 design of
// rank 800 with |U| = 2000, about 2 s per evaluation and more than 40 minutes
// per point. Once a route has failed for U it is not tried again, and the
// basis Q1, once formed, serves every later evaluation (2 n rank(A_U) per
// projection). A different U resets the state.
struct CoefProjCache {
  std::vector<int> U;
  bool gram_failed = false, cg_failed = false, basis_refused = false;
  MatrixXd Q1;            // orthonormal basis of range(A_U), when formed
  bool have_basis = false;
  void reset(const std::vector<int>& u) {
    U = u; gram_failed = cg_failed = basis_refused = have_basis = false; Q1.resize(0, 0);
  }
};
// Number of basis factorizations (fallback projections) since the last
// reset; reported by the certificate entry points for tests.
inline long& coef_basis_factorizations() { static long c = 0; return c; }
// Number of projections off unpenalized columns (calls with |U| > 0).
inline long& coef_projections() { static long c = 0; return c; }
// Memory cap of the basis fallback in the conjugate gradient route: A_U, the
// QR factor and Q1 together, 8 (2 n |U| + n min(n, |U|)) bytes, at most
// 512 MiB. Above it (as above the flop budget) the projection is left
// unestablished and the gap is reported as infinite, as before the fallback.
constexpr double kCoefBasisMaxBytes = 512.0 * 1024.0 * 1024.0;

// Residual r projected off the columns U of A, xi0 = r - A_U w with w the
// least-squares coefficients: Householder QR with two refinement steps
// (each recomputing the projection of the current xi0), or conjugate
// gradients on the normal equations for large sparse blocks. Returns
// max_j |(A'xi0)_j| over U, the remaining violation of A_U'xi0 = 0, which
// the caller compares with rounding level (`accept`).
// Rank-deficient A_U (November 2026). When the design has an exact
// null space inside U (a spline design, 797 x 703, with two null directions,
// at a group MCP point leaving 392 to 689 columns unpenalized), the refined
// solve of ColPivHouseholderQR left violations of 1e-4 to 2e-2, and conjugate
// gradients on the singular normal equations stalled at 2e-6, so the gap was
// reported as infinite. Both routes then fall back to the projection with an
// explicit orthonormal basis Q1 of range(A_U), the first rank(A_U) columns of
// the pivoted QR factor Q, xi0 = r - Q1 Q1'r (twice; project_off_qr_basis in
// lasso_certificate.h), which is exact up to rounding whatever the rank. The
// dense route reuses its factorization. The conjugate gradient route forms one
// only while its cost, n |U| min(n, |U|), is within ten times the direct
// budget; that includes |U| > n, where A_U is necessarily rank-deficient and
// range(A_U) is often all of R^n (xi0 = 0).
template <typename Design>
double coef_project_off_impl(const Design& A, const std::vector<int>& U, const VectorXd& r, VectorXd& xi0,
                        CoefGramCache* gcache, double accept,
                        const VectorXd* g, VectorXd* h_out,
                        CoefProjCache* pc) {
  const int n = A.rows(), k = U.size();
  xi0 = r;
  if (k == 0) return 0.0;
  ++coef_projections();
  if (pc && pc->U != U) pc->reset(U);
  if (pc && pc->have_basis) {
    for (int ref = 0; ref < 2; ++ref) xi0 -= pc->Q1 * VectorXd(pc->Q1.transpose() * xi0);
    return active_transpose(A, U, xi0).cwiseAbs().maxCoeff();
  }
  if (pc && pc->basis_refused) return std::numeric_limits<double>::infinity();
  auto keep_basis = [&](const Eigen::ColPivHouseholderQR<MatrixXd>& qr, const MatrixXd& AU, int rank) {
    ++coef_basis_factorizations();
    const double v = project_off_qr_basis(qr, AU, r, xi0, rank, pc ? &pc->Q1 : nullptr);
    if (pc) pc->have_basis = true;
    return v;
  };
  if (gcache && g && !(pc && pc->gram_failed)) {
    // Normal equations from Gram columns (k^3 / 3 plus cached columns instead
    // of n k^2 per point): A_U'(r - A_U w) = g_U - G_UU w with g = A'r,
    // refined twice in Gram arithmetic. The violation is then measured with
    // A itself, and the result is kept only when it reaches `accept`
    // (well-conditioned blocks); otherwise the QR route below.
    MatrixXd G(k, k);
    VectorXd gU(k);
    for (int c = 0; c < k; ++c) {
      gU(c) = (*g)(U[c]);
      const VectorXd& gc = gcache->col(U[c]);
      for (int c2 = 0; c2 < k; ++c2) G(c2, c) = gc(U[c2]);
    }
    Eigen::LLT<MatrixXd> llt(G);
    if (llt.info() == Eigen::Success) {
      VectorXd w = llt.solve(gU);
      for (int ref = 0; ref < 2; ++ref) w += llt.solve(VectorXd(gU - G * w));
      if (w.allFinite()) {
        const VectorXd xg = r - active_product(A, U, w);
        const VectorXd hu = active_transpose(A, U, xg);   // measured with A itself
        const double viol = hu.cwiseAbs().maxCoeff();
        if (viol <= accept) {
          xi0 = xg;
          if (h_out) {
            // A'xi0 = g - G[:, U] w from the Gram columns (p |U| instead of
            // n p); on U the values measured with A
            *h_out = *g;
            for (int c = 0; c < k; ++c) h_out->noalias() -= gcache->col(U[c]) * w(c);
            for (int c = 0; c < k; ++c) (*h_out)(U[c]) = hu(c);
          }
          return viol;
        }
      }
    }
    if (pc) pc->gram_failed = true;
  }
  if (coef_direct_ok(A, k)) {
    MatrixXd AU(n, k);
    for (int c = 0; c < k; ++c) AU.col(c) = lasso_design_col(A, U[c]);
    Eigen::ColPivHouseholderQR<MatrixXd> qr(AU);
    for (int ref = 0; ref < 3; ++ref) xi0 -= AU * VectorXd(qr.solve(xi0));
    const double viol = (AU.transpose() * xi0).cwiseAbs().maxCoeff();
    if (viol <= accept || accept < 0.0) return viol;
    const int rank = projection_basis_rank(qr, AU);
    return rank == k ? viol : keep_basis(qr, AU, rank);
  }
  // CG on A_U'A_U w = A_U' r, then xi0 = r - A_U w; restarted twice on the
  // remaining residual.
  double viol = std::numeric_limits<double>::infinity();
  if (!(pc && pc->cg_failed)) {
  for (int round = 0; round < 3; ++round) {
    const VectorXd rhs = active_transpose(A, U, xi0);
    VectorXd w = VectorXd::Zero(k), res = rhs, dir = res;
    double rr = res.squaredNorm();
    const double stop = 1e-28 * rr;
    for (int it = 0; it < 1000 && rr > stop; ++it) {
      const VectorXd Ad = active_transpose(A, U, active_product(A, U, dir));
      const double dAd = dir.dot(Ad);
      if (!(dAd > 0.0)) break;
      const double al = rr / dAd;
      w += al * dir; res -= al * Ad;
      const double rn = res.squaredNorm();
      dir = res + (rn / rr) * dir; rr = rn;
    }
    xi0 -= active_product(A, U, w);
  }
  viol = active_transpose(A, U, xi0).cwiseAbs().maxCoeff();
  if (viol <= accept || accept < 0.0) return viol;
  if (pc) pc->cg_failed = true;
  }
  if (accept < 0.0) return viol;
  const double bytes = 8.0 * ((double)n * k * 2.0 + (double)n * std::min(n, k));
  if ((double)n * k * std::min(n, k) > 10.0 * std::max(2e8, 40.0 * coef_design_work(A)) ||
      bytes > kCoefBasisMaxBytes) {
    if (pc) pc->basis_refused = true;
    return viol;
  }
  MatrixXd AU(n, k);
  for (int c = 0; c < k; ++c) AU.col(c) = lasso_design_col(A, U[c]);
  Eigen::ColPivHouseholderQR<MatrixXd> qr(AU);
  return keep_basis(qr, AU, projection_basis_rank(qr, AU));
}

// Compiled once, in the file that defines SPARSENAL_DEFINE_COEF.
#define SPARSENAL_COEF_PROJECT_OFF(Design) \
  double coef_project_off_impl<Design> \
    (const Design& A, const std::vector<int>& U, const VectorXd& r, VectorXd& xi0, CoefGramCache* gcache, \
    double accept, const VectorXd* g, VectorXd* h_out, CoefProjCache* pc)
#ifdef SPARSENAL_DEFINE_COEF
template SPARSENAL_COEF_PROJECT_OFF(DenseDesignMap);
template SPARSENAL_COEF_PROJECT_OFF(SparseAffineDesign);
#else
extern template SPARSENAL_COEF_PROJECT_OFF(DenseDesignMap);
extern template SPARSENAL_COEF_PROJECT_OFF(SparseAffineDesign);
#endif
#undef SPARSENAL_COEF_PROJECT_OFF
template <typename Design>
inline double coef_project_off(const Design& A, const std::vector<int>& U, const VectorXd& r, VectorXd& xi0,
                        CoefGramCache* gcache = nullptr, double accept = -1.0,
                        const VectorXd* g = nullptr, VectorXd* h_out = nullptr,
                        CoefProjCache* pc = nullptr) {
  return coef_project_off_impl(design_view(A), U, r, xi0, gcache, accept, g, h_out, pc);
}

// Factorization of the Fisher matrix of the last refit (intercept and the
// coordinates U), kept along a path: consecutive points have nearby weights,
// so it preconditions conjugate gradients on the next point's Fisher system,
// which then converges in a few products instead of a new n |U|^2 formation.
struct CoefRefitCache {
  std::vector<int> U;
  Eigen::LDLT<MatrixXd> ldlt;
  bool valid = false;
  long reused = 0, formed = 0;
  VectorXd lip_v;   // last top singular vector of a reweighted design (coef_lipschitz)
};

// Minimize the GLM loss over the intercept and the coordinates U with the
// others fixed: Newton steps, with the observed information for the
// non-canonical links (glm_observed_weights, glm_lasso_certificate.h) and the
// Fisher matrix (equal to it for the canonical links) otherwise. Fisher scoring
// converges only linearly for
// the non-canonical ones. The step system is solved by a dense LDLT
// for small blocks and by Jacobi-preconditioned conjugate gradients with
// products by A for large ones. A step is accepted when the loss does not
// rise beyond the rounding of a sum of n terms, (1e-14 + 4e-16 n) |L|, and
// either falls or the scores shrink (near the minimizer the loss is flat to
// rounding while the scores still fall quadratically). Only the intercept
// and the coordinates U move, so the linear predictor of a trial step is
// updated as eta + t (d_0 + A_U d_U) (n |U| per trial instead of a product
// by A); e0, when given, is the evaluation at the starting point, and the
// evaluation at the returned point is left in *e_out.
//
// Safeguards of the observed-information step: it is used only when its
// matrix is positive definite (LDLT pivots all positive; conjugate gradients
// meet no direction of nonpositive curvature) and when the step halving finds
// an acceptable point. Otherwise the iteration takes the Fisher step instead
// (the Fisher matrix M'WM is positive semidefinite for every family; it is
// not a better model there, only a safe one). The observed matrix can fail
// these checks for the Gamma identity and Gaussian log and inverse links,
// whose losses are not convex in the linear predictor, through rounding, and
// where a near-singular block makes a positive definite matrix give a step
// that the halving cannot accept. (Clamped binomial means take the Fisher
// weight inside glm_observed_weights, so they no longer make it indefinite.)
//
// Separation. A refit whose loss has no minimizer (a separable binomial block,
// or Poisson zeros that a block can fit exactly) makes slow progress forever.
// Stopping after three accepted steps in a row that did not halve the scores
// would be too early; under Fisher scoring for a non-canonical link that
// rule also stopped refits that were converging linearly at a rate above 0.5
// (Gamma log MCP). The rule now asks for direct evidence as
// well: each of the three steps must also move a fitted mean toward a boundary
// of the mean space where the loss has its unattained infimum
// (glm_refit_toward_boundary: an observation within 1e-8 of a boundary whose
// distance to it the step at least halved), and the steps must be Fisher
// steps (a signal during the observed-information phase switches the refit
// to Fisher steps with a fresh budget, see the loop below). The rule is not
// applied to the Gamma and Gaussian losses (the Gamma losses have no such
// boundary; for the Gaussian log and inverse links see
// glm_refit_toward_boundary), whose refits stop only when the scores vanish,
// no step is acceptable, or the budget is spent. Budget: 30 iterations, and
// at most 30 more after a switch to Fisher steps, so at most 60, each with up
// to 30 step halvings and, for blocks of k <= 2000 on the factored route, one
// n k^2 formation of the step matrix. With SSNAL_GLM_REFIT_NEWTON=0 the
// refit is the Fisher scoring with the old slow-progress rule.
template <typename Design>
void coef_glm_refit(const Design& A, const VectorXd& y, const VectorXd& pw, const VectorXd& off,
                    int code, const fglm::FamilyParams& params, const std::vector<int>& U,
                    VectorXd& x, double& a0, CoefRefitCache* rc = nullptr,
                    const GlmLassoEval* e0 = nullptr, GlmLassoEval* e_out = nullptr,
                    GlmRefitTrace* info = nullptr) {
  const int n = A.rows(), k = 1 + (int)U.size();
  // The weighted Fisher matrix changes with every step, so the dense route
  // (n k^2 per step) is kept for small blocks only; conjugate gradients with
  // products by A otherwise.
  const bool direct = (double)n * k * k <= std::max(5e6, 10.0 * coef_design_work(A));
  GlmLassoEval e = e0 ? *e0 : glm_lasso_eval(A, y, pw, off, code, params, x, a0);
  if (e_out) *e_out = e;
  if (!e.valid) return;
  const bool newton = glm_refit_newton_enabled();
  const bool observed = newton && !glm_observed_equals_fisher(code);
  GlmRefitTrace tr("coef", code, k, info);
  MatrixXd Mx;
  if (direct) {
    Mx.resize(n, k); Mx.col(0).setOnes();
    kernel_buffer(Mx.size());
    for (int c = 0; c < (int)U.size(); ++c) Mx.col(c + 1) = lasso_design_col(A, U[c]);
  }
  auto grad_of = [&](const GlmLassoEval& ev) {
    VectorXd g(k); g(0) = ev.u.sum();
    if (direct) g.tail(k - 1) = Mx.rightCols(k - 1).transpose() * ev.u;
    else g.tail(k - 1) = active_transpose(A, U, ev.u);
    return g;
  };
  const double rtol = 1e-14 + 4e-16 * n;
  VectorXd grad = grad_of(e);
  // Step direction d for the weights wv (units of GlmLassoEval::w). Returns
  // 1 for a direction, 0 when there is none (the Fisher route then ends the
  // refit), and -1 when the observed matrix (`check`) is
  // not positive definite.
  auto direction = [&](const VectorXd& wv, bool check, VectorXd& d) -> int {
    const VectorXd wn = wv / (double)n;
    auto Hmul = [&](const VectorXd& v) {
      const VectorXd Mv = direct ? VectorXd(Mx * v)
          : VectorXd(active_product(A, U, v.tail(k - 1)).array() + v(0));
      const VectorXd q = wn.cwiseProduct(Mv);
      VectorXd o(k); o(0) = q.sum();
      o.tail(k - 1) = direct ? VectorXd(Mx.rightCols(k - 1).transpose() * q) : active_transpose(A, U, q);
      return o;
    };
    // preconditioned CG on H d = -grad; 1 converged, 0 not converged within
    // maxit, -1 a direction of nonpositive curvature
    auto pcg = [&](const std::function<VectorXd(const VectorXd&)>& prec, int maxit, double rel) -> int {
      d = VectorXd::Zero(k);
      VectorXd res = -grad, zr = prec(res), dir = zr;
      double rz = res.dot(zr);
      // no further than the rounding error of the scores: a singular system is
      // consistent only up to it
      const double level = 5e-16 * e.u.cwiseAbs().sum();
      const double stop = std::max(rel * rel * res.squaredNorm(), level * level);
      for (int cg = 0; cg < maxit; ++cg) {
        if (res.squaredNorm() <= stop) return 1;
        const VectorXd Hd = Hmul(dir);
        const double dHd = dir.dot(Hd);
        if (!(dHd > 0.0)) return -1;
        const double al = rz / dHd;
        d += al * dir; res -= al * Hd;
        zr = prec(res);
        const double rzn = res.dot(zr);
        dir = zr + (rzn / rz) * dir; rz = rzn;
      }
      return res.squaredNorm() <= stop ? 1 : 0;
    };
    bool solved = false;
    // warm start: the previous point's factorization preconditions this one
    if (rc && rc->valid && rc->U == U && (int)rc->ldlt.rows() == k) {
      const int r = pcg([&](const VectorXd& v) { return VectorXd(rc->ldlt.solve(v)); }, 30, 1e-12);
      solved = r == 1;
      if (solved) ++rc->reused;
    }
    // Form and factor the matrix: always for small blocks, and for larger
    // ones (k <= 2000) when a cache will carry the factorization to the next
    // points.
    if (!solved && !direct && rc && k <= 2000 && Mx.size() == 0) {
      Mx.resize(n, k); Mx.col(0).setOnes();
      kernel_buffer(Mx.size());
      for (int c = 0; c < (int)U.size(); ++c) Mx.col(c + 1) = lasso_design_col(A, U[c]);
    }
    if (!solved && Mx.size()) {
      const MatrixXd H = Mx.transpose() * wn.asDiagonal() * Mx;
      Eigen::LDLT<MatrixXd> ldlt;
      kernel_factorize(ldlt,H);
      const bool factored = ldlt.info() == Eigen::Success;
      if (check && !(factored && ldlt.isPositive() && ldlt.vectorD().minCoeff() > 0.0)) return -1;
      // Dependent columns (copies of a predictor in several latent groups)
      // make H singular, with a pivot at rounding level, and the factorization
      // would add a large component that A_U maps to zero only up to rounding.
      // The system is still consistent: with a small multiple of the identity
      // added, the refinement steps solve it without such a component.
      if (factored && ldlt.vectorD().minCoeff() > 1e-13 * ldlt.vectorD().maxCoeff()) {
        d = -ldlt.solve(grad);
        for (int ref = 0; ref < 2; ++ref) d += ldlt.solve(VectorXd(-grad - H * d));
        solved = d.allFinite();
        if (solved && rc) { rc->ldlt = ldlt; rc->U = U; rc->valid = true; ++rc->formed; }
      } else if (H.allFinite()) {
        solved = singular_solve(H, VectorXd(-grad), d);
      }
    }
    if (!solved) {
      VectorXd dg(k);
      dg(0) = wn.sum();
      dg.tail(k-1) = active_weighted_diagonal(A,U,wn);
      for (int i = 0; i < k; ++i) if (!(dg(i) > 0.0)) dg(i) = 1.0;
      const int r = pcg([&](const VectorXd& v) { return VectorXd(v.cwiseQuotient(dg)); }, 500, 1e-10);
      // The Fisher route uses the iterate even when CG stopped early; the
      // observed route only for a positive curvature.
      if (check && r < 0) return -1;
    }
    if (!d.allFinite()) return check ? -1 : 0;
    return 1;
  };
  // Step halving along d; on acceptance the iterate, evaluation and scores
  // move, *ratio is the score ratio |g_new| / |g_old| and *not_halved
  // whether |g_new| > |g_old| / 2.
  auto search = [&](const VectorXd& d, double* ratio, bool* not_halved) {
    // direction of the linear predictor, d_0 + A_U d_U
    VectorXd deta = (direct && U.size()) ? VectorXd(Mx.rightCols(k - 1) * d.tail(k - 1))
                  : U.size() ? active_product(A, U, d.tail(k - 1)) : VectorXd::Zero(n);
    deta.array() += d(0);
    double t = 1.0;
    for (int ls = 0; ls < 30; ++ls, t *= 0.5) {
      VectorXd xt = x; const double at = a0 + t * d(0);
      for (int c = 0; c < (int)U.size(); ++c) xt(U[c]) += t * d(c + 1);
      const GlmLassoEval et = glm_eval_at_eta(y, pw, code, params, e.eta + t * deta);
      if (!et.valid || !(et.loss <= e.loss + rtol * std::abs(e.loss))) continue;
      const VectorXd gt = grad_of(et);
      if (et.loss < e.loss || gt.norm() < grad.norm()) {
        *ratio = gt.norm() / grad.norm();
        *not_halved = gt.norm() > 0.5 * grad.norm();
        x = xt; a0 = at; e = et; grad = gt;
        if (e_out) *e_out = e;
        return true;
      }
    }
    return false;
  };
  // With SSNAL_GLM_REFIT_NEWTON=0: three accepted
  // steps in a row that do not halve the scores stop the refit (the caller
  // then reports the bound as not established). Now each of those steps must
  // also at least halve the distance of a fitted mean to its boundary
  // (separation, glm_refit_toward_boundary).
  // A separation signal during the observed-information phase does not end
  // the refit: the remaining iterations take Fisher steps with a fresh budget
  // of 30 and a fresh count (60 iterations at most in all), and only a signal
  // in that phase stops it. On a
  // wide cloglog MCP path (n = 200, p = 1000) one block of 21 columns gave
  // three damped Newton steps that lowered the loss without lowering the
  // scores (ratio 1.005) while some fitted means approached 1, so the rule
  // fired at iteration 4, although Fisher scoring from the same start
  // reached the minimizer in 29 iterations; the point and the six after it
  // with the same refit problem lost their certificates.
  int slow = 0, budget = 30;
  bool use_obs = observed;
  for (int it = 0; it < budget; ++it) {
    // A starting point whose scores are already well below the level that the
    // gap accepts (1e-12, coef_glm_model_gap) needs no step.
    if (!(grad.norm() > (it == 0 ? 2e-13 : 1e-15) * e.u.cwiseAbs().sum())) { tr.stop = "converged"; return; }
    tr.iters = it + 1;
    VectorXd d;
    double ratio = 0.0;
    bool accepted = false, not_halved = false;
    const GlmLassoEval eb = newton ? e : GlmLassoEval();
    if (use_obs && direction(glm_observed_weights(e, y, pw, code, params), true, d) == 1 &&
        search(d, &ratio, &not_halved)) {
      accepted = true; ++tr.newton;
    } else {
      ++tr.fisher;
      if (direction(e.w, false, d) != 1) { tr.stop = "singular"; return; }
      accepted = search(d, &ratio, &not_halved);
    }
    if (!accepted) { tr.stop = "no_step"; return; }
    tr.last_ratio = ratio;
    if (!newton) slow = not_halved ? slow + 1 : 0;
    else slow = (not_halved && glm_refit_toward_boundary(code, y, pw, eb, e)) ? slow + 1 : 0;
    if (slow >= 3 && use_obs) {
      use_obs = false; slow = 0; budget = it + 1 + 30; ++tr.switched;
      continue;
    }
    if (slow >= 3) { tr.stop = newton ? "separation" : "slow"; return; }
  }
}

struct CoefGap {
  double gap = std::numeric_limits<double>::infinity();
  double relative = std::numeric_limits<double>::infinity();
};

// Gaussian model gap at x (any x; the model is anchored at M.xhat), from
// r = A x - b and g = A' r. Fx is the objective the gap is divided by.
template <typename Design>
CoefGap coef_model_gap_impl(const Design& A, const VectorXd& x, const VectorXd& r, const VectorXd& g,
                       const CoefPenaltySpec& S, const CoefLocalModel& M, double Fx,
                       CoefGramCache* gcache, VectorXd* xi) {
  CoefGap out;       // xi: the dual point before its scaling
  if (!x.allFinite() || !r.allFinite() || !g.allFinite()) return out;
  const int p = x.size();
  std::vector<int> U;
  for (int j = 0; j < p; ++j) if (M.unpen[j]) U.push_back(j);
  VectorXd xi0 = r, h = g;
  VectorXd hU;   // the remaining (A'xi0)_U, at rounding level
  if (!U.empty()) {
    // A_U' xi0 must vanish (unpenalized coordinates). The projection makes
    // it vanish up to rounding; a remainder above 1e-12 ||r||_2 max_j ||A_j||
    // (a projection that did not converge) leaves the bound unestablished,
    // and the point is reported with an infinite gap. The remainder that is
    // accepted enters the gap below through theta sum_U |x_j| |(A'xi0)_j|,
    // the term the exact projection would have made zero.
    double cmax = 0.0;
    for (int j : U) cmax = std::max(cmax, design_column_norm2(A, j));
    const double accept = 1e-12 * r.norm() * std::sqrt(cmax);
    VectorXd hg;
    const double viol = coef_project_off(A, U, r, xi0, gcache, accept, &g, &hg, M.proj);
    if (!(viol <= accept)) return out;
    h = hg.size() ? hg : VectorXd(A.transpose() * xi0);
    hU.resize(U.size());
    for (int c = 0; c < (int)U.size(); ++c) { hU(c) = h(U[c]); h(U[c]) = 0.0; }
  }
  if (xi) *xi = xi0;
  double theta = 1.0;
  for (int gi = 0; gi < S.ngroups(); ++gi) {
    if (M.quad[gi]) continue;
    theta = std::min(theta, coef_group_theta(S.groups[gi], h, M.c1, M.c2(gi)));
  }
  double lin = 0.0, quad = 0.0;
  for (int gi = 0; gi < S.ngroups(); ++gi) {
    const auto& idx = S.groups[gi];
    if (M.quad[gi]) {
      double s = 0.0;
      for (int j : idx) {
        const double qd = M.dlin(j) + M.kappa(gi) * (x(j) - M.xhat(j)) + theta * h(j);
        s += qd * qd;
      }
      quad += s / (2.0 * M.kappa(gi));
    } else {
      double t = 0.0, s2 = 0.0;
      for (int j : idx) { t += M.c1(j) * std::abs(x(j)) + theta * x(j) * h(j); s2 += x(j) * x(j); }
      t += M.c2(gi) * std::sqrt(s2);
      lin += std::max(0.0, t);   // >= 0 in exact arithmetic; clamping only enlarges the bound
    }
  }
  double urem = 0.0;
  for (int c = 0; c < (int)U.size(); ++c) urem += std::abs(x(U[c])) * std::abs(hU(c));
  out.gap = 0.5 * (r - theta * xi0).squaredNorm() + lin + quad + theta * urem;
  out.relative = Fx > 0.0 ? out.gap / Fx : (out.gap == 0.0 ? 0.0 : std::numeric_limits<double>::infinity());
  return out;
}

// Compiled once, in the file that defines SPARSENAL_DEFINE_COEF.
#define SPARSENAL_COEF_MODEL_GAP(Design) \
  CoefGap coef_model_gap_impl<Design> \
    (const Design& A, const VectorXd& x, const VectorXd& r, const VectorXd& g, const CoefPenaltySpec& S, \
    const CoefLocalModel& M, double Fx, CoefGramCache* gcache, VectorXd* xi)
#ifdef SPARSENAL_DEFINE_COEF
template SPARSENAL_COEF_MODEL_GAP(DenseDesignMap);
template SPARSENAL_COEF_MODEL_GAP(SparseAffineDesign);
#else
extern template SPARSENAL_COEF_MODEL_GAP(DenseDesignMap);
extern template SPARSENAL_COEF_MODEL_GAP(SparseAffineDesign);
#endif
#undef SPARSENAL_COEF_MODEL_GAP
template <typename Design>
inline CoefGap coef_model_gap(const Design& A, const VectorXd& x, const VectorXd& r, const VectorXd& g,
                       const CoefPenaltySpec& S, const CoefLocalModel& M, double Fx,
                       CoefGramCache* gcache = nullptr, VectorXd* xi = nullptr) {
  return coef_model_gap_impl(design_view(A), x, r, g, S, M, Fx, gcache, xi);
}

// Gradient of the model's smooth part (loss plus smooth groups) from g = A'r.
inline VectorXd coef_smooth_grad(const CoefPenaltySpec& S, const CoefLocalModel& M,
                                 const VectorXd& x, const VectorXd& g) {
  VectorXd sg = g;
  for (int gi = 0; gi < S.ngroups(); ++gi) if (M.quad[gi])
    for (int j : S.groups[gi]) sg(j) += M.dlin(j) + M.kappa(gi) * (x(j) - M.xhat(j));
  return sg;
}

// Proximal map of the model's nonsmooth part with step 1/L (the smooth groups
// are in the gradient): soft threshold by c1/L, then group shrinkage by c2/L.
inline VectorXd coef_model_prox(const CoefPenaltySpec& S, const CoefLocalModel& M,
                                const VectorXd& v, double L) {
  VectorXd out = v;
  for (int gi = 0; gi < S.ngroups(); ++gi) {
    if (M.quad[gi]) continue;
    const auto& idx = S.groups[gi];
    double s2 = 0.0;
    for (int j : idx) {
      const double t = M.c1(j) / L, a = std::abs(v(j));
      out(j) = a > t ? (v(j) > 0.0 ? a - t : t - a) : 0.0;
      s2 += out(j) * out(j);
    }
    if (M.c2(gi) > 0.0) {
      const double nv = std::sqrt(s2), t = M.c2(gi) / L;
      const double sc = nv > t ? 1.0 - t / nv : 0.0;
      for (int j : idx) out(j) *= sc;
    }
  }
  return out;
}

// Gaussian model value up to its constant: 1/2 ||r||^2 + model penalty.
inline double coef_model_value(const CoefPenaltySpec& S, const CoefLocalModel& M, const VectorXd& x,
                               const VectorXd& r) {
  return 0.5 * r.squaredNorm() + coef_model_penalty(S, M, x);
}

// Largest eigenvalue of A'A by power iteration (inflated by 1 percent; the
// proximal steps below backtrack anyway if it is too small).
template <typename Design>
double coef_lipschitz(const Design& A, VectorXd* v0 = nullptr) {
  // v0 (optional): a starting vector, for example the top singular vector of
  // a nearby design (the reweighted designs of successive GLM steps differ
  // little), and on return the final iterate.
  const int p = A.cols();
  if (p == 0) return 1.0;
  VectorXd v = (v0 && v0->size() == p && v0->norm() > 0.0) ? VectorXd(*v0 / v0->norm())
                                                            : VectorXd::Constant(p, 1.0 / std::sqrt((double)p));
  double ev = 0.0;
  for (int it = 0; it < 50; ++it) {
    VectorXd w = A.transpose() * VectorXd(A * v);
    const double nw = w.norm();
    if (!(nw > 0.0)) return 1.0;
    const double ev_new = v.dot(w);
    v = w / nw;
    if (std::abs(ev_new - ev) <= 1e-6 * ev_new) { ev = ev_new; break; }
    ev = ev_new;
  }
  if (v0) *v0 = v;
  return 1.01 * std::max(ev, 1e-300);
}

// Active-set Newton minimization of the (convex) Gaussian model from x, until
// its gap at the current point is at most target (absolute) or no step
// decreases it. Returns true when the target was met.
// Lip is the step constant of the proximal gradient steps (estimated from A
// on first use when it is not positive; the steps backtrack, so it need not
// bound ||A||^2); lip_v, when given, warm-starts that estimate.
template <typename Design>
bool coef_model_minimize(const Design& A, const VectorXd& b, const CoefPenaltySpec& S,
                         const CoefLocalModel& M, VectorXd& x, double target, double& Lip,
                         CoefGramCache* gcache = nullptr, int max_iter = -1,
                         VectorXd* lip_v = nullptr, bool* stalled = nullptr) {
  const int n = A.rows(), p = A.cols(), ng = S.ngroups();
  // Each Newton step solves the restricted problem exactly unless the active
  // set changes, so the budget allows about two steps per coordinate change;
  // the loop also stops when steps stall at rounding level (no relative decrease of Q
  // above 1e-15 in ten consecutive iterations).
  if (max_iter < 0) max_iter = 200 + 2 * std::min(n, p);
  // No-progress exit: when the gap has not halved over
  // the last 10 iterations the target is out of reach at this rate, and the
  // loop stops (and reports it in *stalled) instead of running to max_iter.
  // Only callers that pass `stalled` (the Gaussian refinement) use this exit,
  // and only while the gap needs the basis fallback of coef_project_off
  // (rank-deficient unpenalized columns): before that fallback such points had
  // an infinite gap and were never refined, and elsewhere slow but steady
  // refinements (sparse group lasso on Tecator spectra, more than 10
  // iterations per halving) must keep running. On a 1000 x 5000 design of
  // rank 800 with 2,000 unpenalized columns each iteration cost about 0.5 s
  // (an inexact Newton step on the singular normal equations) and lowered
  // the gap by about 0.5 percent.
  if (stalled) *stalled = false;
  std::vector<double> gap_hist;
  int stall = 0;
  double kq = 0.0;
  for (int gi = 0; gi < ng; ++gi) if (M.quad[gi]) kq = std::max(kq, M.kappa(gi));
  VectorXd r = support_times(A, x) - b;
  int newton_fail = 0;
  std::vector<int> copies;
  for (int it = 0; it < max_iter; ++it) {
    const VectorXd g = A.transpose() * r;
    const CoefGap gp = coef_model_gap(A, x, r, g, S, M, 1.0, gcache);
    if (gp.gap <= target) return true;
    if (it == max_iter - 1) return false;
    if (stalled && M.proj && M.proj->have_basis) {
      gap_hist.push_back(gp.gap);
      const size_t h = gap_hist.size();
      if (h > 10 && !(gp.gap <= 0.5 * gap_hist[h - 11])) { *stalled = true; return false; }
    }
    const VectorXd sg = coef_smooth_grad(S, M, x, g);
    const double Q0 = coef_model_value(S, M, x, r);
    // Group norms and the free coordinates J of the smooth restriction.
    VectorXd tn(ng);
    for (int gi = 0; gi < ng; ++gi) tn(gi) = coef_group_norm(x, S.groups[gi]);
    std::vector<int> J;
    std::vector<char> inJ(p, 0);
    for (int gi = 0; gi < ng; ++gi) for (int j : S.groups[gi]) {
      const bool free = M.unpen[j] || M.quad[gi] || x(j) != 0.0 ||
                        (M.c1(j) == 0.0 && tn(gi) > 0.0);
      if (free) { inJ[j] = 1; }
    }
    // Two unpenalized copies give a singular Newton matrix. Keep
    // their current coefficients and take the step along just one
    // copy. The design product spans the same directions. Both scores
    // are still checked in the full certificate. Check small free
    // blocks once, only in a group lasso refinement.
    if (it == 0 && S.kind == COEF_SGL &&
        std::count(M.unpen.begin(), M.unpen.end(), 1) >= 2) {
      std::vector<int> free;
      for (int j = 0; j < p; ++j) if (M.unpen[j]) free.push_back(j);
      const int m = free.size();
      if (m <= 32 && static_cast<double>(n) * m * m <= 1e7) {
        MatrixXd B(n, m);
        for (int c = 0; c < m; ++c) {
          B.col(c) = lasso_design_col(A, free[c]);
          for (int a = 0; a < c; ++a) {
            if ((B.col(c).array() == B.col(a).array()).all() ||
                (B.col(c).array() == -B.col(a).array()).all()) {
              copies.push_back(free[c]);
              break;
            }
          }
        }
      }
    }
    for (int j : copies) inJ[j] = 0;
    for (int j = 0; j < p; ++j) if (inJ[j]) J.push_back(j);
    const int k = J.size();
    VectorXd phi(k);
    for (int c = 0; c < k; ++c) {
      const int j = J[c], gi = S.gid(j);
      double v = sg(j);
      if (!M.quad[gi] && !M.unpen[j]) {
        if (x(j) != 0.0) v += M.c1(j) * (x(j) > 0.0 ? 1.0 : -1.0);
        if (M.c2(gi) > 0.0 && tn(gi) > 0.0) v += M.c2(gi) * x(j) / tn(gi);
      }
      phi(c) = v;
    }
    double xJn = 0.0;
    for (int j : J) xJn += x(j) * x(j);
    xJn = std::sqrt(xJn);
    const bool smooth_done = k == 0 || phi.norm() * std::max(xJn, 1e-300) <= 0.1 * target;
    bool stepped = false;
    if (!smooth_done && newton_fail < 3 && k <= n + p) {
      // Newton system H d = -phi, H = A_J'A_J + kappa I (smooth groups)
      // + c2_g / t_g (I - n_g n_g') on each active penalized group. Solved by
      // Cholesky with iterative refinement against A_J, or, for blocks whose
      // dense factorization would cost far more than design products (large
      // sparse designs), by Jacobi-preconditioned conjugate gradients.
      MatrixXd Hp = MatrixXd::Zero(k, k);   // penalty part (applied exactly in refinement)
      {
        std::vector<std::vector<int>> pos(ng);
        for (int c = 0; c < k; ++c) pos[S.gid(J[c])].push_back(c);
        for (int gi = 0; gi < ng; ++gi) {
          if (pos[gi].empty()) continue;
          if (M.quad[gi]) { for (int c : pos[gi]) Hp(c, c) += M.kappa(gi); continue; }
          if (!(M.c2(gi) > 0.0) || !(tn(gi) > 0.0)) continue;
          const double s = M.c2(gi) / tn(gi);
          for (int a : pos[gi]) for (int c : pos[gi]) {
            const double nn = x(J[a]) * x(J[c]) / (tn(gi) * tn(gi));
            Hp(a, c) += s * ((a == c ? 1.0 : 0.0) - nn);
          }
        }
      }
      const bool direct = coef_direct_ok(A, k);
      VectorXd d;
      bool ok = false;
      if (direct) {
        MatrixXd AJ(n, k);
        for (int c = 0; c < k; ++c) AJ.col(c) = lasso_design_col(A, J[c]);
        MatrixXd H = MatrixXd::Zero(k, k);
        add_gram(H, AJ.transpose());
        H.triangularView<Eigen::StrictlyUpper>() = H.transpose();
        Eigen::LLT<MatrixXd> llt(H + Hp);
        ok = llt.info() == Eigen::Success;
        if (ok) {
          const VectorXd Ld = llt.matrixL().toDenseMatrix().diagonal();
          if (!(Ld.cwiseAbs().minCoeff() > 1e-10 * Ld.cwiseAbs().maxCoeff())) ok = false;
        }
        if (ok) {
          d = llt.solve(VectorXd(-phi));
          double res_prev = std::numeric_limits<double>::infinity();
          for (int ref = 0; ref < 6; ++ref) {   // refinement with A_J itself
            const VectorXd res = -phi - AJ.transpose() * VectorXd(AJ * d) - Hp * d;
            const double rn = res.norm();
            if (!(rn < 0.5 * res_prev)) break;
            res_prev = rn;
            d += llt.solve(res);
          }
        }
      } else {
        VectorXd dg(k);
        for (int c = 0; c < k; ++c) dg(c) = design_column_norm2(A, J[c]) + Hp(c, c);
        for (int c = 0; c < k; ++c) if (!(dg(c) > 0.0)) dg(c) = 1.0;
        auto Hmul = [&](const VectorXd& v) {
          return VectorXd(active_transpose(A, J, active_product(A, J, v)) + Hp * v);
        };
        d = VectorXd::Zero(k);
        VectorXd res = -phi, zr = res.cwiseQuotient(dg), dir = zr;
        double rz = res.dot(zr);
        const double stop = 1e-20 * phi.squaredNorm();
        for (int it2 = 0; it2 < 500 && res.squaredNorm() > stop; ++it2) {
          const VectorXd Hd = Hmul(dir);
          const double dHd = dir.dot(Hd);
          if (!(dHd > 0.0)) break;
          const double al = rz / dHd;
          d += al * dir; res -= al * Hd;
          zr = res.cwiseQuotient(dg);
          const double rzn = res.dot(zr);
          dir = zr + (rzn / rz) * dir; rz = rzn;
        }
        ok = d.allFinite();
      }
      if (ok) {
        const double slope = phi.dot(d);
        if (d.allFinite() && slope < 0.0) {
          // Largest step before a kink is reached: a coordinate with an l1
          // weight crossing zero, or a penalized group whose component along
          // its current direction changes sign, x_g'(x_g + t d_g) = 0 (the
          // group term is not differentiable at zero; the step then sets the
          // group to zero, as feature-sign search does for a coordinate).
          double tcross = std::numeric_limits<double>::infinity();
          std::vector<double> tc_coord(k, std::numeric_limits<double>::infinity());
          std::vector<double> tc_group(ng, std::numeric_limits<double>::infinity());
          for (int c = 0; c < k; ++c) {
            const int j = J[c], gi = S.gid(j);
            if (M.quad[gi] || M.unpen[j] || !(M.c1(j) > 0.0) || x(j) == 0.0) continue;
            if (x(j) * d(c) < 0.0) { tc_coord[c] = -x(j) / d(c); tcross = std::min(tcross, tc_coord[c]); }
          }
          {
            VectorXd xd = VectorXd::Zero(ng);
            for (int c = 0; c < k; ++c) xd(S.gid(J[c])) += x(J[c]) * d(c);
            for (int gi = 0; gi < ng; ++gi) {
              if (M.quad[gi] || !(M.c2(gi) > 0.0) || !(tn(gi) > 0.0)) continue;
              if (xd(gi) < -tn(gi) * tn(gi)) {
                tc_group[gi] = tn(gi) * tn(gi) / (-xd(gi));
                tcross = std::min(tcross, tc_group[gi]);
              }
            }
          }
          const VectorXd q = active_product(A, J, d);
          double t = std::min(1.0, tcross);
          for (int ls = 0; ls < 40; ++ls) {
            VectorXd xt = x;
            for (int c = 0; c < k; ++c) xt(J[c]) = x(J[c]) + t * d(c);
            if (t == tcross) {
              for (int c = 0; c < k; ++c)
                if (tc_coord[c] <= tcross * (1.0 + 1e-12)) xt(J[c]) = 0.0;
              for (int gi = 0; gi < ng; ++gi)
                if (tc_group[gi] <= tcross * (1.0 + 1e-12)) for (int j : S.groups[gi]) xt(j) = 0.0;
            }
            const VectorXd rt = r + t * q;   // exact zeroing changes r only at rounding level
            const VectorXd rt_exact = (t == tcross) ? VectorXd(A * xt - b) : rt;
            const double Qt = coef_model_value(S, M, xt, rt_exact);
            if (Qt <= Q0 + 1e-4 * t * slope || (Qt < Q0 && t == tcross)) {
              x = xt; r = rt_exact; stepped = true; break;
            }
            t *= 0.5;
          }
        }
      }
      if (!stepped) ++newton_fail; else newton_fail = 0;
    }
    if (stepped) {
      const double Qn = coef_model_value(S, M, x, r);
      stall = (Q0 - Qn <= 1e-15 * std::abs(Q0)) ? stall + 1 : 0;
      if (stall >= 10) return false;
      continue;
    }
    // Proximal gradient step: adds violating coordinates and groups, and is
    // the fallback when Newton fails. Backtracks on L if Q does not decrease.
    bool moved = false;
    if (!(Lip > 0.0)) Lip = coef_lipschitz(A, lip_v);
    for (int bt = 0; bt < 30; ++bt) {
      const double L = Lip + kq;
      const VectorXd xn = coef_model_prox(S, M, VectorXd(x - sg / L), L);
      const VectorXd rn = A * xn - b;
      const double Qn = coef_model_value(S, M, xn, rn);
      if (Qn < Q0) { x = xn; r = rn; moved = true; break; }
      if ((xn - x).norm() <= 1e-15 * (1.0 + x.norm())) break;
      Lip *= 2.0;
    }
    if (!moved) return false;
    if (smooth_done) newton_fail = 0;
  }
  return false;
}

// Radial derivatives of one group's (coordinate's) penalty term mu rho(t),
// t = ||x_g|| > 0, for the Newton finish: value derivative d1 and second
// derivative d2 in t (one-sided at piece boundaries). Returns false for the
// convex sparse group lasso (not needed) and SSL handled per coordinate.
inline bool coef_penalty_radial(const CoefPenaltySpec& S, int g, double t, double lam, double theta,
                                double& d1, double& d2) {
  switch (S.kind) {
  case COEF_MCP: case COEF_GROUPMCP: {
    const double mu = S.kind == COEF_MCP ? lam * S.fac(S.groups[g][0]) : lam * S.gw(g);
    d1 = std::max(mu - t / S.gamma, 0.0); d2 = t < S.gamma * mu ? -1.0 / S.gamma : 0.0;
    return true;
  }
  case COEF_SSL: {
    const double f = S.fac(S.groups[g][0]);
    if (!(f > 0.0)) { d1 = 0.0; d2 = 0.0; return true; }
    const double l0 = lam * f, l1 = S.lambda1 * f;
    double val, sl, post;
    coef_ssl_scalar(t, l0, l1, theta, val, sl, post);
    d1 = S.ssl_scale * sl; d2 = -S.ssl_scale * (l0 - l1) * (l0 - l1) * post * (1.0 - post);
    return true;
  }
  case COEF_TWIN: case COEF_GROUPTWIN: {
    const TwinPenalty pen{S.variant, S.tau};
    const double mu = S.kind == COEF_TWIN ? lam * S.fac(S.groups[g][0]) : lam * S.gw(g);
    d1 = mu * pen.rho_prime(t); d2 = mu * pen.rho_second(t);
    return true;
  }
  }
  return false;
}

// Newton finish on the objective itself (nonconvex penalties): with the
// support and signs fixed, F is smooth (piecewise C2), and where its Hessian
// on the support, H = A_J'A_J + penalty Hessian, is positive definite a
// Newton step with a line search on F converges to the local minimizer of
// that piece. The majorize-minimize iteration only moves by the majorant's
// steps, which in flat valleys of the loss (and with the proximal-like
// curvature of the TWIN majorant) can leave a slow drift of F; this step
// removes it. It is skipped when H is not positive definite (a saddle or a
// concave piece), and every accepted step lowers F.
template <typename Design>
bool coef_newton_finish(const Design& A, const VectorXd& b, const CoefPenaltySpec& S, double lam,
                        double theta, double tol, VectorXd& x, int max_steps = 20) {
  if (S.kind == COEF_SGL) return false;
  const int n = A.rows(), ng = S.ngroups();
  bool moved = false;
  auto Fval = [&](const VectorXd& z, const VectorXd& r) { return 0.5 * r.squaredNorm() + coef_penalty_value(S, z, lam, theta); };
  VectorXd r = support_times(A, x) - b;
  for (int step = 0; step < max_steps; ++step) {
    std::vector<int> J, gidJ;
    for (int gi = 0; gi < ng; ++gi) {
      if (!(coef_group_norm(x, S.groups[gi]) > 0.0)) continue;
      for (int j : S.groups[gi]) if (S.grouped() || x(j) != 0.0) { J.push_back(j); gidJ.push_back(gi); }
    }
    const int k = J.size();
    if (k == 0 || k > n || !coef_direct_ok(A, k)) break;   // dense Newton only where it is cheap
    const VectorXd g = A.transpose() * r;
    MatrixXd AJ(n, k);
    for (int c = 0; c < k; ++c) AJ.col(c) = lasso_design_col(A, J[c]);
    MatrixXd H = MatrixXd::Zero(k, k);
    add_gram(H, AJ.transpose());
    H.triangularView<Eigen::StrictlyUpper>() = H.transpose();
    MatrixXd Hp = MatrixXd::Zero(k, k);
    VectorXd grad(k);
    for (int c = 0; c < k; ++c) grad(c) = g(J[c]);
    for (int c0 = 0; c0 < k;) {
      int c1 = c0; while (c1 < k && gidJ[c1] == gidJ[c0]) ++c1;
      const int gi = gidJ[c0];
      const double t = coef_group_norm(x, S.groups[gi]);
      double d1, d2;
      if (!coef_penalty_radial(S, gi, t, lam, theta, d1, d2)) return moved;
      for (int a = c0; a < c1; ++a) {
        const double na = x(J[a]) / t;
        grad(a) += d1 * na;
        for (int c = c0; c < c1; ++c) {
          const double nc = x(J[c]) / t;
          Hp(a, c) += d2 * na * nc + (d1 / t) * ((a == c ? 1.0 : 0.0) - na * nc);
        }
      }
      c0 = c1;
    }
    const MatrixXd Ht = H + Hp;
    Eigen::LLT<MatrixXd> llt(Ht);
    if (llt.info() != Eigen::Success) break;
    const VectorXd Ld = llt.matrixL().toDenseMatrix().diagonal();
    if (!(Ld.minCoeff() > 1e-10 * Ld.maxCoeff())) break;
    VectorXd d = llt.solve(VectorXd(-grad));
    for (int ref = 0; ref < 3; ++ref) {
      const VectorXd res = -grad - AJ.transpose() * VectorXd(AJ * d) - Hp * d;
      d += llt.solve(res);
    }
    const double slope = grad.dot(d);
    if (!d.allFinite() || !(slope < 0.0)) break;
    const double F0 = Fval(x, r);
    if (-0.5 * slope <= 1e-3 * tol * F0) break;   // Newton decrement: converged
    // stay on the support: stop before a coordinate (coordinate penalties) or
    // a group's radial component (grouped penalties) reaches zero
    double tmax = 1.0;
    if (S.grouped()) {
      for (int c0 = 0; c0 < k;) {
        int c1 = c0; while (c1 < k && gidJ[c1] == gidJ[c0]) ++c1;
        double xd = 0.0, xx = 0.0;
        for (int a = c0; a < c1; ++a) { xd += x(J[a]) * d(a); xx += x(J[a]) * x(J[a]); }
        if (xd < -0.5 * xx) tmax = std::min(tmax, 0.5 * xx / (-xd));
        c0 = c1;
      }
    } else {
      for (int c = 0; c < k; ++c)
        if (x(J[c]) * d(c) < 0.0) tmax = std::min(tmax, 0.5 * (-x(J[c]) / d(c)));
    }
    const VectorXd q = AJ * d;
    bool acc = false;
    for (double t = tmax; t > 1e-10; t *= 0.5) {
      VectorXd xt = x;
      for (int c = 0; c < k; ++c) xt(J[c]) += t * d(c);
      const VectorXd rt = r + t * q;
      if (Fval(xt, rt) <= F0 + 1e-4 * t * slope) { x = xt; r = support_times(A, x) - b; acc = true; break; }
    }
    if (!acc) break;
    moved = true;
  }
  return moved;
}

// Cholesky factor of G_UU, U the unpenalized coordinates of a point, kept
// from one point of a path to the next. Along a nonconvex path U
// changes by a few coordinates between neighboring lambdas while |U| reaches
// p, so a fresh factor per point (|U|^3 / 3 flops) dominated the Gaussian
// certificate (MCP, 5000 x 2000: about 30 ms of 32 ms per point). The factor
// is a CholFactor (chol_update.h, with no diagonal addend): coordinates that
// left U are dropped and new ones appended, and the factor is formed afresh
// when more than a quarter of |U| changed or a repair fails. It is the factor
// of the same matrix up to rounding, and the solve that uses it is followed
// by the same two steps of iterative refinement against G_UU itself. The gap
// bound is valid for any projection coefficients w, so the carried factor
// changes only the rounding-level tightness of the gap; a certified flag can
// differ only for a gap within rounding of tol. SSNAL_COEF_UU_CACHE=0
// restores a fresh factor per point (A/B switch).
struct CoefUUCache {
  CholFactor F;
  bool fresh = false;   // the factor was formed afresh at the current point
  double updates = 0, refactors = 0, retries = 0, deletions = 0, insertions = 0;
  static bool enabled() {
    const char* e = std::getenv("SSNAL_COEF_UU_CACHE");
    return !(e && std::strcmp(e, "0") == 0);
  }
  bool refactor(const MatrixXd& G, const std::vector<int>& U) {
    ++refactors; fresh = true;
    return F.factorize(G, U, 0.0, VectorXd::Zero(U.size()));
  }
  // Bring the factor to the set U (sorted ascending); false if it could not
  // be formed.
  bool update(const MatrixXd& G, const std::vector<int>& U) {
    fresh = false;
    if (!F.valid()) return refactor(G, U);
    const std::vector<int> cur = F.sorted_set();
    std::vector<int> rem, add;
    std::set_difference(cur.begin(), cur.end(), U.begin(), U.end(), std::back_inserter(rem));
    std::set_difference(U.begin(), U.end(), cur.begin(), cur.end(), std::back_inserter(add));
    // a large change costs more than a fresh factor
    if (4 * (rem.size() + add.size()) > U.size() + 4) return refactor(G, U);
    for (int j : rem) { if (!F.drop(j)) return refactor(G, U); ++deletions; }
    for (int j : add) { if (!F.append(G, j, 0.0)) return refactor(G, U); ++insertions; }
    ++updates;
    return true;
  }
  // Solve G_UU w = rhs, rhs and w indexed like the sorted U.
  VectorXd solve(const VectorXd& rhs) const { return F.solve_sorted(rhs); }
};

// The engine's Gram matrix G = A'A, A'b and ||b||^2, when the engine formed
// them (Gaussian coordinate descent and TWIN paths with n >= p or p <= 3000).
struct CoefGramData {
  const MatrixXd* G = nullptr;
  const VectorXd* Atb = nullptr;
  double bb = 0.0;
  CoefUUCache* uu = nullptr;   // G_UU factor carried along the path (may be null)
};

// The gap of the local model at x evaluated in Gram arithmetic (O(p^2) per
// point instead of O(n p)): r'r = x'Gx - 2 x'A'b + b'b, A'r = Gx - A'b, and,
// with w the projection coefficients on the unpenalized columns U,
// ||r - theta xi0||^2 = (1 - theta)^2 r'r + 2 theta (1 - theta) (A_U'r)'w
// + theta^2 w'G_UU w and A'xi0 = A'r - G[:, U] w. Rounding is accounted for
// with a typical-error estimate, not a worst-case bound: e_rss = 1e-14 (b'b +
// 2|x|'|A'b| + |x|'|G||x|) for r'r and e_j = 1e-14 ((|G| |x|)_j + |(A'b)_j|) for each
// (A'r)_j. A worst-case bound would scale with n eps |A|'|A| (the error of
// forming G itself), and the error of the product G[:, U] w is not included;
// neither is computed. The estimate is guarded by the fallbacks below: the
// Gram route is accepted only when the enlargement is at most 1e-2 tol F, so
// a true error c times the estimate understates the gap by about
// c 1e-2 tol F at most, which matters only for c near 100 or more.
// Adversarial designs (raw scales, rho 0.999, n = 40000) moved the relative gap by at most 1.9e-10 against the A route. theta
// is computed from
// |h_j| + e_j (so the dual point is feasible for the true h), and the bound
// is enlarged by theta sum_j |x_j| e_j, the matching terms of the smooth
// groups and (1 - theta)^2 e_rss. Returns false (the caller then uses A
// itself) when e_rss exceeds 1e-10 r'r, when that enlargement exceeds
// 1e-2 tol F, or when the projection does not reach rounding level.
bool coef_gap_gram(const CoefGramData& gd, const VectorXd& x, const CoefPenaltySpec& S,
                          const CoefLocalModel& M, double pen, double tol, double& F,
                          double& rss, CoefGap& out);
#ifdef SPARSENAL_DEFINE_COEF
bool coef_gap_gram(const CoefGramData& gd, const VectorXd& x, const CoefPenaltySpec& S,
                          const CoefLocalModel& M, double pen, double tol, double& F,
                          double& rss, CoefGap& out) {
  const MatrixXd& G = *gd.G; const VectorXd& Atb = *gd.Atb;
  const int p = x.size();
  // G x and |G| |x| summed over the nonzero coordinates of x only:
  // O(p nnz(x)) instead of two dense p x p products, the second of which
  // formed |G| as a p x p temporary at every point. The zero coordinates add
  // exact zeros, so only the order of summation changes (rounding level).
  // SSNAL_GRAM_CERTIFICATE=0 restores the dense products (comparison only).
  VectorXd Gx, absGx;
  if (lasso_gram_certificate_enabled()) {
    Gx = VectorXd::Zero(p); absGx = VectorXd::Zero(p);
    for (int i = 0; i < p; ++i) {
      const double xi = x(i);
      if (xi == 0.0) continue;
      Gx.noalias() += G.col(i) * xi;
      absGx.noalias() += G.col(i).cwiseAbs() * std::abs(xi);
    }
  } else {
    Gx = G * x;
    absGx = G.cwiseAbs() * x.cwiseAbs();
  }
  const double xGx = x.dot(Gx), xAtb = x.dot(Atb);
  rss = gd.bb - 2.0 * xAtb + xGx;
  // The size of the terms whose rounding enters r'r: |x|'|G||x| bounds the
  // error of x'Gx (from forming G and from the sum) where x'Gx = ||A x||^2
  // itself can be much smaller on an ill-conditioned design (the
  // estimate used |x'Gx| before, which is never larger).
  const double e_rss = lasso_gram_certificate_enabled()
      ? 1e-14 * (gd.bb + 2.0 * x.cwiseAbs().dot(Atb.cwiseAbs()) + x.cwiseAbs().dot(absGx))
      : 1e-14 * (gd.bb + 2.0 * std::abs(xAtb) + std::abs(xGx));
  if (!(rss > 0.0) || !(e_rss <= 1e-10 * rss)) return false;
  F = 0.5 * rss + pen;
  const VectorXd g = Gx - Atb;
  const VectorXd e = 1e-14 * (absGx + Atb.cwiseAbs());
  std::vector<int> U;
  for (int j = 0; j < p; ++j) if (M.unpen[j]) U.push_back(j);
  const int k = U.size();
  VectorXd h = g, w, gU(k), hU(k);
  MatrixXd GUU(k, k);
  if (k) {
    for (int c = 0; c < k; ++c) { gU(c) = g(U[c]); for (int c2 = 0; c2 < k; ++c2) GUU(c2, c) = G(U[c2], U[c]); }
    double cmax = 0.0;
    for (int c = 0; c < k; ++c) cmax = std::max(cmax, G(U[c], U[c]));
    // The projection, first through the factor carried along the path; if
    // that misses rounding level and the factor was repaired rather than
    // formed at this point, once more through a fresh factor (a fresh factor
    // would give the same answer again).
    bool use_cache = gd.uu && CoefUUCache::enabled();
    for (int attempt = 0; attempt < 2; ++attempt) {
      if (use_cache && !(attempt == 0 ? gd.uu->update(G, U) : gd.uu->refactor(G, U)))
        use_cache = false;
      if (use_cache) {
        const CoefUUCache& F = *gd.uu;
        w = F.solve(gU);
        for (int ref = 0; ref < 2; ++ref) w += F.solve(VectorXd(gU - GUU * w));
      } else {
        Eigen::LLT<MatrixXd> llt(GUU);
        if (llt.info() != Eigen::Success) return false;
        w = llt.solve(gU);
        for (int ref = 0; ref < 2; ++ref) w += llt.solve(VectorXd(gU - GUU * w));
      }
      bool ok = w.allFinite();
      if (ok) {
        double viol = 0.0;
        h = g;
        for (int c = 0; c < k; ++c) h.noalias() -= G.col(U[c]) * w(c);
        for (int c = 0; c < k; ++c) { hU(c) = h(U[c]); viol = std::max(viol, std::abs(hU(c)) + e(U[c])); }
        ok = viol <= 1e-12 * std::sqrt(rss) * std::sqrt(cmax);
      }
      if (ok) break;
      if (!use_cache || gd.uu->fresh || attempt == 1) return false;
      ++gd.uu->retries;
    }
    for (int c = 0; c < k; ++c) h(U[c]) = 0.0;
  }
  // theta from |h| + e
  VectorXd hinf = h;
  for (int j = 0; j < p; ++j) if (!M.unpen[j]) hinf(j) = (h(j) >= 0.0 ? 1.0 : -1.0) * (std::abs(h(j)) + e(j));
  double theta = 1.0;
  for (int gi = 0; gi < S.ngroups(); ++gi) {
    if (M.quad[gi]) continue;
    theta = std::min(theta, coef_group_theta(S.groups[gi], hinf, M.c1, M.c2(gi)));
  }
  double lin = 0.0, quad = 0.0, enl = 0.0;
  for (int gi = 0; gi < S.ngroups(); ++gi) {
    const auto& idx = S.groups[gi];
    if (M.quad[gi]) {
      double sq = 0.0, se = 0.0;
      for (int j : idx) {
        const double qd = M.dlin(j) + M.kappa(gi) * (x(j) - M.xhat(j)) + theta * h(j);
        sq += qd * qd; se += 2.0 * std::abs(qd) * theta * e(j) + theta * theta * e(j) * e(j);
      }
      quad += sq / (2.0 * M.kappa(gi)); enl += se / (2.0 * M.kappa(gi));
    } else {
      double t = 0.0, s2 = 0.0;
      for (int j : idx) {
        t += M.c1(j) * std::abs(x(j)) + theta * x(j) * h(j); s2 += x(j) * x(j);
        if (!M.unpen[j]) enl += theta * std::abs(x(j)) * e(j);
      }
      t += M.c2(gi) * std::sqrt(s2);
      lin += std::max(0.0, t);
    }
  }
  double resid = (1.0 - theta) * (1.0 - theta) * rss;
  if (k) resid += 2.0 * theta * (1.0 - theta) * gU.dot(w) + theta * theta * w.dot(GUU * w);
  resid = std::max(resid, 0.0);
  enl += (1.0 - theta) * (1.0 - theta) * e_rss;
  double urem = 0.0;
  for (int c = 0; c < k; ++c) urem += std::abs(x(U[c])) * (std::abs(hU(c)) + e(U[c]));
  if (!(enl <= 1e-2 * tol * F)) return false;
  out.gap = 0.5 * resid + lin + quad + theta * urem + enl;
  out.relative = F > 0.0 ? out.gap / F : (out.gap == 0.0 ? 0.0 : std::numeric_limits<double>::infinity());
  return true;
}
#endif

struct CoefPointResult {
  double kkt = std::numeric_limits<double>::infinity();
  double relative_gap = std::numeric_limits<double>::infinity();
  double objective = std::numeric_limits<double>::infinity();
  double theta = std::numeric_limits<double>::quiet_NaN();
  double rss = std::numeric_limits<double>::quiet_NaN();   // ||A x - b||^2 at the returned point (Gaussian)
  bool polished = false;
  bool refit_failed = false;   // GLM: the gap at the input point is infinite because its refit failed
  int refit_iters = -1;        // GLM: iterations and stop reason of the refit at the input point
  const char* refit_stop = "";
};

// SSL theta: maximizer of sum log mixture + log theta + log(1 - theta) given
// x (one EM step from the current theta, the update of the SSL path):
// (1 + sum_j p*_j) / (p_eff + 2).
inline double coef_ssl_theta_update(const CoefPenaltySpec& S, const VectorXd& x, double lam, double th) {
  double sp = 0.0; int pe = 0;
  for (int j = 0; j < x.size(); ++j) {
    const double f = S.fac(j);
    if (!(f > 0.0)) continue;
    double val, sl, post;
    coef_ssl_scalar(std::abs(x(j)), lam * f, S.lambda1 * f, th, val, sl, post);
    sp += post; ++pe;
  }
  return (1.0 + sp) / (pe + 2.0);
}

using CoefKkt = std::function<double(const VectorXd&, double)>;   // (x, theta) -> residual

// Certificate of one Gaussian point (x on the scaled problem), polishing
// points whose residual passed but whose gap did not. theta is SSL's theta
// (updated when S.ssl_adaptive).
template <typename Design>
CoefPointResult coef_certify_point(const Design& A, const VectorXd& b, const CoefPenaltySpec& S,
                                   double lam, double tol, double kkt_in, VectorXd& x,
                                   double& theta, const CoefKkt& kkt_fn, bool allow_polish,
                                   double& Lip, CoefGramCache* gcache = nullptr,
                                   const CoefGramData* gd = nullptr,
                                   const VectorXd* r_in = nullptr, const VectorXd* g_in = nullptr) {
  // r_in = A x - b and g_in = A'r_in at the returned point, when known.
  CoefPointResult out;
  out.kkt = kkt_in; out.theta = theta;
  double rss_last = 0.0;
  bool via_gram = false;
  CoefProjCache pcache;   // projection state shared by every model at this point
  auto eval = [&](const VectorXd& z, double th, double& F, CoefGap& gp) {
    VectorXd r, g;
    if (r_in && &z == &x && !via_gram) { r = *r_in; g = *g_in; r_in = nullptr; }
    else { r = support_times(A, z) - b; g = A.transpose() * r; }
    rss_last = r.squaredNorm();
    F = 0.5 * rss_last + coef_penalty_value(S, z, lam, th);
    CoefLocalModel M = coef_local_model(S, z, lam, th);
    M.proj = &pcache;
    gp = coef_model_gap(A, z, r, g, S, M, F, gcache);
  };
  double F0; CoefGap g0;
  // The returned point's certificate from the engine's Gram matrix when it
  // is available and accurate enough (coef_gap_gram), with A otherwise.
  if (gd && gd->G) {
    const CoefLocalModel M0 = coef_local_model(S, x, lam, theta);
    double rs = 0.0;
    via_gram = coef_gap_gram(*gd, x, S, M0, coef_penalty_value(S, x, lam, theta), tol, F0, rs, g0);
    if (via_gram) rss_last = rs;
  }
  if (!via_gram) eval(x, theta, F0, g0);
  out.relative_gap = g0.relative; out.objective = F0; out.rss = rss_last;
  // TWIN majorants carry a proximal-like curvature past the peak, so a point
  // can pass the gap while the majorize-minimize iteration still drifts
  // slowly; such points also get the Newton finish below.
  const bool twin = S.kind == COEF_TWIN || S.kind == COEF_GROUPTWIN;
  const bool finish_only = twin && kkt_in <= tol && g0.relative <= tol && g0.relative > 1e-2 * tol;
  // An infinite gap means the bound could not be established at all (the
  // projection off the unpenalized columns did not reach rounding level);
  // refinement cannot change that, so such points are left as they are.
  if (((kkt_in <= tol && g0.relative <= tol) && !finish_only) || !allow_polish || !(kkt_in <= tol) ||
      !std::isfinite(g0.relative)) return out;
  VectorXd xc = x; double thc = theta, Fc = F0; CoefGap gc = g0;
  const bool convex = S.kind == COEF_SGL;
  int finishes = 0;
  double last_drop = std::numeric_limits<double>::infinity();
  for (int mm = 0; mm < 200; ++mm) {
    const bool slow = !convex && mm >= 2 && last_drop < 10.0 * tol * Fc;
    if (gc.relative <= 0.5 * tol || finish_only || (slow && finishes < 5)) {
      if (!convex && finishes < 5) {
        // drive F to the local minimizer of its smooth piece where that is
        // convex, then re-check the model gap there
        ++finishes;
        VectorXd xn = xc;
        if (coef_newton_finish(A, b, S, lam, thc, tol, xn)) {
          double Fn; CoefGap gn; eval(xn, thc, Fn, gn);
          if (Fn < Fc) { last_drop = Fc - Fn; xc = xn; Fc = Fn; gc = gn; continue; }
        }
      }
      if (gc.relative > 0.5 * tol && !(finish_only && gc.relative <= tol)) goto mm_step;
      if (!S.ssl_adaptive) break;
      const double thn = coef_ssl_theta_update(S, xc, lam, thc);
      if (std::abs(thn - thc) <= 1e-12) break;
      thc = thn; eval(xc, thc, Fc, gc);
      continue;
    }
    mm_step:
    {
    CoefLocalModel M = coef_local_model(S, xc, lam, thc);
    M.proj = &pcache;
    VectorXd xn = xc;
    // ||A||^2 is estimated on the first proximal gradient step that needs it
    // (inside coef_model_minimize) and kept along the path
    bool stalled = false;
    coef_model_minimize(A, b, S, M, xn, (convex ? 0.25 : 0.1) * tol * Fc, Lip, gcache, -1, nullptr,
                        &stalled);
    double Fn; CoefGap gn;
    if (S.ssl_adaptive) {
      // the coefficient step at fixed theta, then the theta step
      eval(xn, thc, Fn, gn);
      if (!(Fn < Fc)) break;
      const double thn = coef_ssl_theta_update(S, xn, lam, thc);
      xc = xn; thc = thn; eval(xc, thc, Fc, gc);
      continue;
    }
    eval(xn, thc, Fn, gn);
    if (!(Fn < Fc) && !(gn.gap < gc.gap)) break;
    last_drop = Fc - Fn;
    xc = xn; Fc = Fn; gc = gn;
    // the model minimization stopped for lack of progress: keep the step, and
    // stop refining this point (the next model would continue at that rate)
    if (stalled) break;
    }
  }
  if (xc == x && thc == theta) return out;   // nothing moved
  const double kc = kkt_fn(xc, thc);
  const bool pass_c = kc <= tol && gc.relative <= tol;
  if (pass_c || (Fc < F0 && gc.gap < g0.gap && kc <= tol)) {
    x = xc; theta = thc;
    out.kkt = kc; out.relative_gap = gc.relative; out.objective = Fc; out.theta = thc;
    out.rss = VectorXd(support_times(A, xc) - b).squaredNorm();
    out.polished = true;
  }
  return out;
}

// ---------------------------------------------------------------------------
// GLM loss. F(x, a0) = (1/2n) dev + P(x) on the standardized design A.

struct CoefGlmGap {
  double bound = std::numeric_limits<double>::infinity();
  double objective = std::numeric_limits<double>::infinity();
  double relative = std::numeric_limits<double>::infinity();
  double deviance = std::numeric_limits<double>::infinity();
  double loss = std::numeric_limits<double>::infinity();
  bool refit_failed = false;   // infinite because the refit left the scores above rounding level
  VectorXd u;                  // gradient of the loss in the linear predictor at the refitted point
  int refit_iters = -1;        // iterations of the refit
  const char* refit_stop = ""; // why it stopped: converged, separation, slow, no_step, singular, budget
};

// The loss-free part of the model gap at a refitted point xr (shared
// by coef_glm_model_gap and the linear-predictor losses, eta_model_gap in
// eta_solve.h). g = A' u, u the gradient of the loss in the linear predictor
// at xr, with the scores of the unpenalized coordinates set to zero. Returns
// theta (the largest scaling in [0, 1] of the dual point that keeps every
// nonsmooth group feasible, coef_group_theta), the nonsmooth-group terms
// lin = sum_N [R_g(xr_g) + theta xr_g'g_g] and the smooth-group terms
// quad = sum_K ||q_g'(xr_g) + theta g_g||^2 / (2 kappa_g) (header comment).
inline void coef_model_dual_terms(const CoefPenaltySpec& S, const CoefLocalModel& M,
                                  const VectorXd& xr, const VectorXd& g, double& theta,
                                  double& lin, double& quad) {
  theta = 1.0;
  for (int gi = 0; gi < S.ngroups(); ++gi) {
    if (M.quad[gi]) continue;
    theta = std::min(theta, coef_group_theta(S.groups[gi], g, M.c1, M.c2(gi)));
  }
  lin = 0.0; quad = 0.0;
  for (int gi = 0; gi < S.ngroups(); ++gi) {
    const auto& idx = S.groups[gi];
    if (M.quad[gi]) {
      double s = 0.0;
      for (int j : idx) {
        const double qd = M.dlin(j) + M.kappa(gi) * (xr(j) - M.xhat(j)) + theta * g(j);
        s += qd * qd;
      }
      quad += s / (2.0 * M.kappa(gi));
    } else {
      double t = 0.0, s2 = 0.0;
      for (int j : idx) { t += M.c1(j) * std::abs(xr(j)) + theta * xr(j) * g(j); s2 += xr(j) * xr(j); }
      t += M.c2(gi) * std::sqrt(s2);
      lin += std::max(0.0, t);
    }
  }
}

// Model gap for a GLM point; Fpen is the objective's penalty at x (the model
// touches F at its anchor, so for x = M.xhat the bound is on F(x) - min Q).
// The penalty part of the model at x (its value relative to the anchor) is
// coef_model_penalty(x) - coef_model_penalty(xhat) + Fpen(xhat); at the
// anchor it is Fpen.
template <typename Design>
CoefGlmGap coef_glm_model_gap(const Design& A, const VectorXd& y, const VectorXd& pw,
    const VectorXd& off, int code, const fglm::FamilyParams& params,
    const CoefPenaltySpec& S, const CoefLocalModel& M, const VectorXd& x, double a0, double Fpen) {
  CoefGlmGap out;
  const GlmLassoEval e0 = glm_lasso_eval(A, y, pw, off, code, params, x, a0);
  if (!e0.valid || !std::isfinite(Fpen)) return out;
  out.objective = e0.loss + Fpen;
  out.loss = e0.loss;
  out.deviance = 2.0 * A.rows() * e0.loss;
  std::vector<int> U;
  for (int j = 0; j < x.size(); ++j) if (M.unpen[j]) U.push_back(j);
  VectorXd xr = x; double ar = a0;
  GlmLassoEval er;
  GlmRefitTrace info("receiver", code, 0); info.print = false;
  coef_glm_refit(A, y, pw, off, code, params, U, xr, ar, S.rcache, &e0, &er, &info);
  out.refit_iters = info.iters; out.refit_stop = info.stop;
  if (!er.valid || !(er.loss <= e0.loss + (1e-14 + 4e-16 * A.rows()) * std::abs(e0.loss))) { xr = x; ar = a0; er = e0; }
  out.u = er.u;
  VectorXd g = A.transpose() * er.u;
  // The remaining intercept and U scores must be at rounding level; the part
  // that is accepted enters the bound as theta (|a_r| |sum u| + sum_U |x_j| |g_j|),
  // the terms an exact refit would have made zero.
  double urem = 0.0;
  {
    double su = 0.0;
    for (int j : U) { su = std::max(su, std::abs(g(j))); urem += std::abs(xr(j)) * std::abs(g(j)); }
    if (!(std::abs(er.u.sum()) + su <= 1e-12 * er.u.cwiseAbs().sum())) { out.refit_failed = true; return out; }
    urem += std::abs(ar) * std::abs(er.u.sum());
  }
  for (int j : U) g(j) = 0.0;
  double theta, lin, quad;
  coef_model_dual_terms(S, M, xr, g, theta, lin, quad);
  const double refit_gain = std::max(0.0, e0.loss - er.loss);
  double fy;
  if (theta >= 1.0) fy = 0.0;
  else if (code == fglm::FAM_GAUSSIAN_IDENTITY || code == fglm::FAM_BINOMIAL_LOGIT ||
           code == fglm::FAM_POISSON_LOG || code == fglm::FAM_GAMMA_INVERSE) {
    fy = glm_canonical_fenchel_young(code, params, y, pw, er, theta, A.rows());
    if (!std::isfinite(fy) || fy < 0.0) fy = (1.0 - theta) * er.loss;
  } else {
    fy = glm_lasso_fenchel_young(y, pw, code, params, er, theta, A.rows());
    if (!std::isfinite(fy) || fy < 0.0) fy = (1.0 - theta) * er.loss;
  }
  out.bound = refit_gain + fy + lin + quad + theta * urem;
  out.relative = out.objective > 0.0 ? out.bound / out.objective
                 : (out.bound == 0.0 ? 0.0 : std::numeric_limits<double>::infinity());
  return out;
}

// Proximal Newton minimization of the GLM model Q(x, a0) = L(x, a0) + model
// penalty from (x, a0), as glm_lasso_polish: quadratic model of the loss
// (Fisher or observed weights, glm_model_weights), weighted-centered least squares subproblem minimized by
// coef_model_minimize, line search on Q with the sufficient-decrease
// condition of Lee, Sun and Saunders (2014). Stops when the model gap at the
// iterate is at most target (absolute).
template <typename Design>
bool coef_glm_model_minimize(const Design& A, const VectorXd& y, const VectorXd& pw,
    const VectorXd& off, int code, const fglm::FamilyParams& params,
    const CoefPenaltySpec& S, const CoefLocalModel& M, double pen_anchor,
    VectorXd& x, double& a0, double target, int max_outer = 30) {
  const int n = A.rows(), p = A.cols();
  const double base = coef_model_penalty(S, M, M.xhat);
  auto mpen = [&](const VectorXd& z) { return coef_model_penalty(S, M, z) - base + pen_anchor; };
  bool moved = false;
  for (int outer = 0; outer < max_outer; ++outer) {
    const CoefGlmGap gp = coef_glm_model_gap(A, y, pw, off, code, params, S, M, x, a0, mpen(x));
    if (gp.bound <= target) return true;
    const GlmLassoEval e = glm_lasso_eval(A, y, pw, off, code, params, x, a0);
    if (!e.valid) break;
    const double Q = e.loss + mpen(x);
    // Quadratic model of the loss in the linear predictor: weights wv and
    // working response z with wv_i (z_i - t_i) = -n u_i (the negative
    // score), t_i = eta_i - off_i. With the Fisher weights this is the IRLS
    // response t_i + (y_i - mu_i) / mu'_i; with the observed weights
    // (glm_model_weights) the model is the second-order Taylor
    // expansion of the loss and the step a proximal Newton step.
    VectorXd wv, z(n);
    const bool obs = glm_model_weights(e, y, pw, code, params, wv);
    for (int i = 0; i < n; ++i) {
      if (!(wv(i) > 0.0) || !std::isfinite(wv(i)) || e.me(i) == 0.0) { wv(i) = 0.0; z(i) = e.eta(i) - off(i); }
      else if (obs) z(i) = e.eta(i) - off(i) - (double)n * e.u(i) / wv(i);
      else z(i) = e.eta(i) - off(i) + (y(i) - e.mu(i)) / e.me(i);
    }
    const double sumw = wv.sum();
    if (!(sumw > 0.0)) break;
    const VectorXd abar = design_weighted_mean(A, wv, sumw);
    const double zbar = wv.dot(z) / sumw;
    const VectorXd s = wv.cwiseSqrt() / std::sqrt((double)n);
    typename WeightedDesign<Design>::type Atil(n, p);
    design_reweight(Atil, A, s, abar);
    const VectorXd btil = s.cwiseProduct((z.array() - zbar).matrix());
    VectorXd xn = x;
    // The step constant of the reweighted design is estimated only if a
    // proximal gradient step is needed, warm-started from the previous
    // estimate's vector (kept along the path in the refit cache).
    double Lw = -1.0;
    coef_model_minimize(Atil, btil, S, M, xn, 0.1 * target, Lw, nullptr, -1,
                        S.rcache ? &S.rcache->lip_v : nullptr);
    const double an = zbar - abar.dot(xn);
    const VectorXd dx = xn - x;
    const double da = an - a0;
    const VectorXd Adx = A * dx;
    const double Delta = e.u.dot(Adx) + da * e.u.sum() + mpen(xn) - mpen(x);
    const double fl = 1e-14 * std::abs(Q);
    if (!(Delta < -fl)) {
      if (!(std::abs(Delta) <= fl) || (dx.norm() == 0.0 && da == 0.0)) break;
      const GlmLassoEval et = glm_lasso_eval(A, y, pw, off, code, params, xn, an);
      if (!et.valid || !(et.loss + mpen(xn) <= Q + fl)) break;
      x = xn; a0 = an; moved = true;
      continue;
    }
    bool accepted = false;
    double t = 1.0;
    for (int ls = 0; ls < 40; ++ls, t *= 0.5) {
      const VectorXd xt = x + t * dx;
      const double at = a0 + t * da;
      const GlmLassoEval et = glm_lasso_eval(A, y, pw, off, code, params, xt, at);
      if (!et.valid) continue;
      if (et.loss + mpen(xt) <= Q + 1e-4 * t * Delta) { x = xt; a0 = at; accepted = true; break; }
    }
    if (!accepted) break;
    moved = true;
  }
  return moved;
}

// GLM counterpart of coef_newton_finish: Newton steps on (a0, x_J) with the
// Hessian of the loss (the observed information of glm_model_weights for the
// non-canonical links; the Fisher matrix when that is switched off
// or not positive at every observation) plus the
// penalty Hessian on the support, a line search on F, and the same support
// safeguards. Skipped where that matrix is not positive definite.
template <typename Design>
bool coef_glm_newton_finish(const Design& A, const VectorXd& y, const VectorXd& pw,
    const VectorXd& off, int code, const fglm::FamilyParams& params, const CoefPenaltySpec& S,
    double lam, double theta, double tol, VectorXd& x, double& a0, int max_steps = 20) {
  if (S.kind == COEF_SGL) return false;
  const int n = A.rows(), ng = S.ngroups();
  bool moved = false;
  for (int step = 0; step < max_steps; ++step) {
    const GlmLassoEval e = glm_lasso_eval(A, y, pw, off, code, params, x, a0);
    if (!e.valid) break;
    const double F0 = e.loss + coef_penalty_value(S, x, lam, theta);
    std::vector<int> J, gidJ;
    for (int gi = 0; gi < ng; ++gi) {
      if (!(coef_group_norm(x, S.groups[gi]) > 0.0)) continue;
      for (int j : S.groups[gi]) if (S.grouped() || x(j) != 0.0) { J.push_back(j); gidJ.push_back(gi); }
    }
    const int k = J.size();
    if (k == 0 || k + 1 > n || !coef_direct_ok(A, k + 1)) break;
    MatrixXd M(n, k + 1);
    M.col(0).setOnes();
    for (int c = 0; c < k; ++c) M.col(c + 1) = lasso_design_col(A, J[c]);
    // Fisher matrix, or the observed one (glm_model_weights)
    VectorXd wmod;
    glm_model_weights(e, y, pw, code, params, wmod);
    const VectorXd wn = wmod / (double)n;
    MatrixXd H = M.transpose() * wn.asDiagonal() * M;
    VectorXd grad = M.transpose() * e.u;
    for (int c0 = 0; c0 < k;) {
      int c1 = c0; while (c1 < k && gidJ[c1] == gidJ[c0]) ++c1;
      const int gi = gidJ[c0];
      const double t = coef_group_norm(x, S.groups[gi]);
      double d1, d2;
      if (!coef_penalty_radial(S, gi, t, lam, theta, d1, d2)) return moved;
      for (int a = c0; a < c1; ++a) {
        const double na = x(J[a]) / t;
        grad(a + 1) += d1 * na;
        for (int c = c0; c < c1; ++c) {
          const double nc = x(J[c]) / t;
          H(a + 1, c + 1) += d2 * na * nc + (d1 / t) * ((a == c ? 1.0 : 0.0) - na * nc);
        }
      }
      c0 = c1;
    }
    Eigen::LLT<MatrixXd> llt(H);
    if (llt.info() != Eigen::Success) break;
    const VectorXd Ld = llt.matrixL().toDenseMatrix().diagonal();
    if (!(Ld.minCoeff() > 1e-10 * Ld.maxCoeff())) break;
    const VectorXd d = llt.solve(VectorXd(-grad));
    const double slope = grad.dot(d);
    if (!d.allFinite() || !(slope < 0.0)) break;
    if (-0.5 * slope <= 1e-3 * tol * F0) break;
    double tmax = 1.0;
    if (S.grouped()) {
      for (int c0 = 0; c0 < k;) {
        int c1 = c0; while (c1 < k && gidJ[c1] == gidJ[c0]) ++c1;
        double xd = 0.0, xx = 0.0;
        for (int a = c0; a < c1; ++a) { xd += x(J[a]) * d(a + 1); xx += x(J[a]) * x(J[a]); }
        if (xd < -0.5 * xx) tmax = std::min(tmax, 0.5 * xx / (-xd));
        c0 = c1;
      }
    } else {
      for (int c = 0; c < k; ++c)
        if (x(J[c]) * d(c + 1) < 0.0) tmax = std::min(tmax, 0.5 * (-x(J[c]) / d(c + 1)));
    }
    bool acc = false;
    for (double t = tmax; t > 1e-10; t *= 0.5) {
      VectorXd xt = x;
      for (int c = 0; c < k; ++c) xt(J[c]) += t * d(c + 1);
      const double at = a0 + t * d(0);
      const GlmLassoEval et = glm_lasso_eval(A, y, pw, off, code, params, xt, at);
      if (!et.valid) continue;
      if (et.loss + coef_penalty_value(S, xt, lam, theta) <= F0 + 1e-4 * t * slope) { x = xt; a0 = at; acc = true; break; }
    }
    if (!acc) break;
    moved = true;
  }
  return moved;
}

using CoefGlmKkt = std::function<double(const VectorXd&, double, double)>;   // (x, a0, theta)

template <typename Design>
CoefPointResult coef_glm_certify_point(const Design& A, const VectorXd& y, const VectorXd& pw,
    const VectorXd& off, int code, const fglm::FamilyParams& params, const CoefPenaltySpec& S,
    double lam, double tol, double kkt_in, VectorXd& x, double& a0, double& theta,
    const CoefGlmKkt& kkt_fn, bool allow_polish, double* dev_out = nullptr,
    double sat_dev = 0.0) {
  // sat_dev: deviance below which a fit is saturated (fraction of deviance
  // explained above 0.999). As for the GLM TWIN path, no refinement replaces
  // an unsaturated point by a saturated one; refinement stops when it gets
  // there (its objective then keeps falling toward an infimum it does not
  // attain, and the point stays uncertified).
  CoefPointResult out;
  out.kkt = kkt_in; out.theta = theta;
  auto eval = [&](const VectorXd& z, double az, double th, CoefGlmGap& gp) {
    const CoefLocalModel M = coef_local_model(S, z, lam, th);
    gp = coef_glm_model_gap(A, y, pw, off, code, params, S, M, z, az, coef_penalty_value(S, z, lam, th));
  };
  CoefGlmGap g0;
  eval(x, a0, theta, g0);
  out.relative_gap = g0.relative; out.objective = g0.objective;
  out.refit_failed = g0.refit_failed;
  out.refit_iters = g0.refit_iters; out.refit_stop = g0.refit_stop;
  if (dev_out) *dev_out = g0.deviance;
  // As in the Gaussian case, TWIN points that pass with a gap above 0.01 tol
  // also get the Newton finish.
  const bool twin = S.kind == COEF_TWIN || S.kind == COEF_GROUPTWIN;
  const bool convex = S.kind == COEF_SGL;
  const bool finish_only = twin && kkt_in <= tol && g0.relative <= tol && g0.relative > 1e-2 * tol;
  // An infinite bound means the intercept and unpenalized refit could not
  // make their scores vanish (for example a separable fit whose likelihood
  // has no maximizer in those directions); refinement cannot establish it.
  if (((kkt_in <= tol && g0.relative <= tol) && !finish_only) || !allow_polish || !(kkt_in <= tol) ||
      !std::isfinite(g0.relative)) return out;
  VectorXd xc = x; double ac = a0, thc = theta; CoefGlmGap gc = g0;
  int finishes = 0;
  double last_drop = std::numeric_limits<double>::infinity();
  for (int mm = 0; mm < 100; ++mm) {
    const bool slow = !convex && mm >= 2 && last_drop < 10.0 * tol * gc.objective;
    if (gc.relative <= 0.5 * tol || finish_only || slow) {
      if (!convex && finishes < 5) {
        ++finishes;
        VectorXd xn = xc; double an = ac;
        if (coef_glm_newton_finish(A, y, pw, off, code, params, S, lam, thc, tol, xn, an)) {
          CoefGlmGap gn; eval(xn, an, thc, gn);
          if (gn.objective < gc.objective && !(gn.deviance < sat_dev && !(g0.deviance < sat_dev))) {
            last_drop = gc.objective - gn.objective; xc = xn; ac = an; gc = gn; continue;
          }
        }
      }
      if (gc.relative <= 0.5 * tol || (finish_only && gc.relative <= tol)) {
        if (!S.ssl_adaptive) break;
        const double thn = coef_ssl_theta_update(S, xc, lam, thc);
        if (std::abs(thn - thc) <= 1e-12) break;
        thc = thn; eval(xc, ac, thc, gc);
        continue;
      }
    }
    const CoefLocalModel M = coef_local_model(S, xc, lam, thc);
    VectorXd xn = xc; double an = ac;
    coef_glm_model_minimize(A, y, pw, off, code, params, S, M, coef_penalty_value(S, xc, lam, thc),
                            xn, an, 0.1 * tol * gc.objective);
    CoefGlmGap gn;
    eval(xn, an, thc, gn);
    if (!(gn.objective < gc.objective) && !(gn.bound < gc.bound)) break;
    if (gn.deviance < sat_dev && !(g0.deviance < sat_dev)) break;
    last_drop = gc.objective - gn.objective;
    xc = xn; ac = an; gc = gn;
    if (S.ssl_adaptive) { thc = coef_ssl_theta_update(S, xc, lam, thc); eval(xc, ac, thc, gc); }
  }
  if (xc == x && ac == a0 && thc == theta) return out;
  const double kc = kkt_fn(xc, ac, thc);
  const bool pass_c = kc <= tol && gc.relative <= tol;
  if (pass_c || (gc.objective < g0.objective && gc.bound < g0.bound && kc <= tol)) {
    x = xc; a0 = ac; theta = thc;
    out.kkt = kc; out.relative_gap = gc.relative; out.objective = gc.objective; out.theta = thc;
    out.polished = true;
    if (dev_out) *dev_out = gc.deviance;
  }
  return out;
}

}  // namespace sparsenal
#endif
