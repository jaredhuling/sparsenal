#ifndef SPARSENAL_GAUSSIAN_GROUP_BCD_H
#define SPARSENAL_GAUSSIAN_GROUP_BCD_H
// Gaussian group lasso (alpha = 0) path by exact block coordinate descent.
//
//   min_beta 1/2 ||b - A beta||^2 + lambda sum_g w_g ||beta_g||_2
//
// on the engine's scale (A = standardized X / sqrt(n), b = centered y /
// sqrt(n)). Block g with the others fixed is
//   min_u 1/2 u'H u - c'u + mu ||u||,  H = A_g'A_g,  c = A_g'r + H beta_g,
// mu = lambda w_g, r = b - A beta. Its solution is u = 0 when ||c|| <= mu.
// For mu = 0 solve H u = c in range(H), taking the minimum norm solution.
// For 0 < mu < ||c||, u = (H + s I)^{-1} c for the unique s > 0 with s ||u|| = mu
// (stationarity H u - c + mu u / ||u|| = 0 with s = mu / ||u||). With
// H = Q diag(e) Q' and ct = Q'c,
//   h(s) = sum_i (s ct_i / (e_i + s))^2 - mu^2
// increases strictly from h(0+) = -mu^2 (c lies in range(H) = range(A_g'),
// so ct_i = 0 where e_i = 0) to ||c||^2 - mu^2 > 0, so the root is unique and
// a safeguarded Newton iteration finds it. When H = kappa I (orthonormal
// groups) u = (1 - mu / ||c||) c / kappa in closed form. Unlike the majorized
// step of glm_sgl_cd_inner.h, every block update is the exact block minimizer.
//
// Path: warm starts; the sequential strong rule (a group is screened out when
// ||A_g'r(lambda_prev)|| < w_g (2 lambda - lambda_prev)); cycling over the
// active groups until the largest move is below a small threshold; then the
// KKT conditions of the screened-out groups, and finally of all groups, admit
// violators. A point is accepted only when the engine's own certificate
//   ||beta - prox(beta - grad)||_inf / (1 + ||beta||_inf + ||A'b||_inf)
// (ssnal_engine_sgl.h) is at or below tol; a point that is not reached within
// the sweep budget is handed to SSNAL from the block-CD iterate.
// The gradient uses residual updates (O(n |g|) per block) when n < p and
// Gram (covariance) updates (O(p |g|) per block) otherwise.
// Latent (overlapping) groups: with a column map, coordinate k is a copy of
// physical column colmap(k) and the path runs on the implicit expanded design
// Z = A S (S the copy-to-column map); every maintained product stays physical.
#include "sparsenal_types.h"
#include "penalty_sgl.h"
#include "ssnal_engine_sgl.h"
#include "solver_diagnostics.h"
#include "path_stop.h"
#include "penalty_twin.h"
#include "support_times.h"
#include "engine_gap.h"
#include "cv_worker.h"
#include "group_reduced_solve.h"
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <vector>
#include <limits>

namespace sparsenal {

struct GroupBlock {
  int start = 0, size = 0;
  bool scaled_identity = false;   // H = kappa I
  double kappa = 0.0;
  MatrixXd Q;                     // eigenvectors of H (unless scaled_identity)
  VectorXd e;                     // eigenvalues of H
  bool ready = true;              // H factored (latent blocks are factored on first use)
};

// Exact minimizer of 1/2 u'H u - c'u + mu ||u||.
inline VectorXd group_block_solve(const GroupBlock& g, const VectorXd& c, double mu) {
  const double cn = c.norm();
  if (!(cn > mu)) return VectorXd::Zero(g.size);
  if (g.scaled_identity) return ((1.0 - mu / cn) / g.kappa) * c;
  VectorXd ct = g.Q.transpose() * c;
  if (mu == 0.0) {
    // A free block is a least squares problem. The positive penalty
    // equation has no positive root here. For dependent columns, dividing
    // a rounding residual in null(H) by a tiny shift can overflow.
    const double cutoff = std::numeric_limits<double>::epsilon() * g.size * g.e.maxCoeff();
    for (int i = 0; i < g.size; ++i)
      ct(i) = g.e(i) > cutoff ? ct(i) / g.e(i) : 0.0;
    return g.Q * ct;
  }
  auto h = [&](double s, double* dh) {
    double v = 0.0, d = 0.0;
    for (int i = 0; i < g.size; ++i) {
      const double den = g.e(i) + s;
      const double q = s * ct(i) / den;
      v += q * q;
      d += 2.0 * q * ct(i) * g.e(i) / (den * den);
    }
    if (dh) *dh = d;
    return v - mu * mu;
  };
  // Bracket: h(lo) < 0 < h(hi). s = mu / ||u|| with ||u|| <= ||c|| / e_min and
  // ||u|| >= ||c|| / (e_max + s); start from the orthonormal guess.
  const double emax = g.e.maxCoeff();
  double lo = 0.0, hi = std::max(1e-300, mu * (emax + 1.0) / std::max(cn - mu, 1e-300));
  while (h(hi, nullptr) < 0.0) hi *= 2.0;
  double s = std::min(hi, std::max(mu * std::max(emax, 1e-12) / (cn - mu), 0.5 * hi));
  for (int it = 0; it < 100; ++it) {
    double dh;
    const double v = h(s, &dh);
    if (v < 0.0) lo = s; else hi = s;
    if (std::abs(v) <= 1e-15 * mu * mu || hi - lo <= 1e-15 * hi) break;
    double sn = (dh > 0.0) ? s - v / dh : 0.5 * (lo + hi);
    if (!(sn > lo && sn < hi)) sn = 0.5 * (lo + hi);
    s = sn;
  }
  VectorXd ut = ct.array() / (g.e.array() + s);
  return g.Q * ut;
}

// Blocks of contiguous groups: H = A_g'A_g as kappa I or by its eigensystem.
inline std::vector<GroupBlock> make_group_blocks(const MatrixXd& A, const VectorXi& gid, int ng) {
  std::vector<GroupBlock> G(ng);
  for (int j = 0; j < A.cols(); ++j) {
    const int g = gid(j);
    if (G[g].size == 0) G[g].start = j;
    ++G[g].size;
  }
  for (int g = 0; g < ng; ++g) {
    GroupBlock& B = G[g];
    if (B.size == 0) continue;
    const MatrixXd H = A.middleCols(B.start, B.size).transpose() * A.middleCols(B.start, B.size);
    const double kappa = H.diagonal().mean();
    const double off = (H - kappa * MatrixXd::Identity(B.size, B.size)).cwiseAbs().maxCoeff();
    if (off <= 1e-12 * std::max(kappa, 1.0) && kappa > 0.0) { B.scaled_identity = true; B.kappa = kappa; B.e = VectorXd::Constant(B.size, kappa); }
    else {
      Eigen::SelfAdjointEigenSolver<MatrixXd> es(H);
      B.Q = es.eigenvectors(); B.e = es.eigenvalues().cwiseMax(0.0);
    }
  }
  return G;
}

// Latent (overlapping) groups: logical coordinate k reads the
// physical column colmap(k), so block g of the implicit expanded design
// Z = A S has H = Z_g'Z_g = A_{P_g}'A_{P_g}, P_g the physical columns of the
// group's copies (distinct within a group). pcols receives P_g per group. The
// blocks are only laid out here; factor_latent_block forms and factors H the
// first time the block is solved, so groups that never pass a screen (most
// groups of a wide design) cost nothing.
inline std::vector<GroupBlock> make_latent_group_blocks(
    const VectorXi& gid, int ng, const VectorXi& colmap, std::vector<VectorXi>& pcols) {
  std::vector<GroupBlock> G(ng);
  for (int j = 0; j < colmap.size(); ++j) {
    const int g = gid(j);
    if (G[g].size == 0) G[g].start = j;
    ++G[g].size;
  }
  pcols.assign(ng, VectorXi());
  for (int g = 0; g < ng; ++g) {
    if (G[g].size == 0) continue;
    pcols[g] = colmap.segment(G[g].start, G[g].size);
    G[g].ready = false;
  }
  return G;
}

// H = A_{P_g}'A_{P_g} from the physical Gram when it is formed, else from
// column products; then as make_group_blocks (kappa I or its eigensystem).
inline void factor_latent_block(GroupBlock& B, const VectorXi& ix, const MatrixXd& A,
                                const MatrixXd* Gram) {
  if (B.ready) return;
  MatrixXd H(B.size, B.size);
  for (int a = 0; a < B.size; ++a)
    for (int c = 0; c <= a; ++c) {
      const double v = Gram ? (*Gram)(ix(a), ix(c)) : A.col(ix(a)).dot(A.col(ix(c)));
      H(a, c) = v; H(c, a) = v;
    }
  const double kappa = H.diagonal().mean();
  const double off = (H - kappa * MatrixXd::Identity(B.size, B.size)).cwiseAbs().maxCoeff();
  if (off <= 1e-12 * std::max(kappa, 1.0) && kappa > 0.0) { B.scaled_identity = true; B.kappa = kappa; B.e = VectorXd::Constant(B.size, kappa); }
  else {
    Eigen::SelfAdjointEigenSolver<MatrixXd> es(H);
    B.Q = es.eigenvectors(); B.e = es.eigenvalues().cwiseMax(0.0);
  }
  B.ready = true;
}

// Relative duality gap of the latent group lasso at beta (length P) on the
// implicit expanded design, the quantity coef_model_gap (coef_certificate.h)
// computes for the sparse group lasso with alpha = 0 and positive weights:
// with r = A S beta - b and h = expand(A'r), theta = min(1, min_g lam w_g /
// ||h_g||) and
//   gap = 1/2 (1 - theta)^2 ||r||^2 + sum_g max(0, lam w_g ||beta_g|| + theta beta_g'h_g),
// divided by F = 1/2 ||r||^2 + sum_g lam w_g ||beta_g||. Products stay
// physical (O(np)), so the n x P latent design is never formed. Returns NaN
// when a weight is zero (the certificate's projection is then needed).
inline double latent_group_lasso_gap(const MatrixXd& A, const VectorXd& b, const VectorXd& beta,
                                     const VectorXi& colmap, const std::vector<std::vector<int>>& groups,
                                     const VectorXd& w, double lam) {
  const int P = (int)colmap.size();
  for (int g = 0; g < w.size(); ++g) if (!(w(g) > 0.0)) return std::numeric_limits<double>::quiet_NaN();
  VectorXd x = VectorXd::Zero(A.cols());
  for (int k = 0; k < P; ++k) x(colmap(k)) += beta(k);
  const VectorXd r = support_times(A, x) - b;
  const VectorXd hp = A.transpose() * r;
  double theta = 1.0;
  for (size_t g = 0; g < groups.size(); ++g) {
    double s2 = 0.0;
    for (int k : groups[g]) { const double h = hp(colmap(k)); s2 += h * h; }
    const double hn = std::sqrt(s2), c2 = lam * w((int)g);
    if (hn > c2) theta = std::min(theta, c2 / hn);
  }
  double lin = 0.0, pen = 0.0;
  for (size_t g = 0; g < groups.size(); ++g) {
    double t = 0.0, s2 = 0.0;
    for (int k : groups[g]) { t += theta * beta(k) * hp(colmap(k)); s2 += beta(k) * beta(k); }
    const double c2 = lam * w((int)g) * std::sqrt(s2);
    pen += c2;
    lin += std::max(0.0, t + c2);
  }
  const double rr = r.squaredNorm();
  const double gap = 0.5 * (1.0 - theta) * (1.0 - theta) * rr + lin;
  const double F = 0.5 * rr + pen;
  return F > 0.0 ? gap / F : (gap == 0.0 ? 0.0 : std::numeric_limits<double>::infinity());
}

// Group MCP: rho(t) = mu t - t^2/(2 gamma) for t <= gamma mu, gamma mu^2 / 2
// beyond (MCP of the group norm, mu = lambda w_g).
inline double group_mcp_value(double t, double mu, double gamma) {
  return t <= gamma * mu ? mu * t - t * t / (2.0 * gamma) : 0.5 * gamma * mu * mu;
}

// Global minimizer of f(u) = 1/2 u'H u - c'u + rho(||u||) over one block.
// A nonzero stationary point solves (H + s I) u = c with s = rho'(t)/t >= 0,
// t = ||u||. In the region t < gamma mu, s = mu/t - 1/gamma, so with a = 1/gamma
// and ct = Q'c the stationary points are the roots s > 0 of
//   psi(s) = (s + a) ||u(s)|| - mu,  u(s) = (H + s I)^{-1} c,
// where (s + a) ||u(s)|| = sqrt(sum_i ct_i^2 ((s + a)/(e_i + s))^2) and each
// factor increases in s when e_i > a and decreases when e_i < a. In the flat
// region t >= gamma mu (s = 0) they solve H u = c. When every e_i > a the block
// problem is convex and the root is unique (closed form for H = kappa I);
// otherwise every sign change of psi on a log grid is refined and f is compared
// over all candidates, u = 0, the flat-region points, and the current block
// (so an update never increases f).
VectorXd group_mcp_block_solve(const GroupBlock& g, const VectorXd& c, double mu,
                                      double gamma, const VectorXd& ucur);
#ifdef SPARSENAL_DEFINE_GROUP
VectorXd group_mcp_block_solve(const GroupBlock& g, const VectorXd& c, double mu,
                                      double gamma, const VectorXd& ucur) {
  const int k = g.size;
  const double a = 1.0 / gamma;
  const double cn = c.norm();
  if (g.scaled_identity && g.kappa > a) {           // convex, closed form
    if (!(cn > mu)) return VectorXd::Zero(k);
    if (cn >= gamma * mu * g.kappa) return c / g.kappa;  // flat region
    const double s = (mu * g.kappa - a * cn) / (cn - mu);
    return c / (g.kappa + s);
  }
  VectorXd ct, e;
  if (g.scaled_identity) { ct = c; e = VectorXd::Constant(k, g.kappa); }
  else { ct = g.Q.transpose() * c; e = g.e; }
  const double emax = e.maxCoeff(), emin = e.minCoeff();
  const double ezero = 1e-12 * std::max(emax, 1.0);
  auto back = [&](const VectorXd& ut) -> VectorXd {
    return g.scaled_identity ? ut : VectorXd(g.Q * ut);
  };
  auto fval = [&](const VectorXd& ut) {
    return 0.5 * (e.array() * ut.array().square()).sum() - ct.dot(ut) +
           group_mcp_value(ut.norm(), mu, gamma);
  };
  auto u_of = [&](double s) {
    VectorXd ut(k);
    for (int i = 0; i < k; ++i) ut(i) = (e(i) + s > 0.0) ? ct(i) / (e(i) + s) : 0.0;
    return ut;
  };
  auto psi = [&](double s) { return (s + a) * u_of(s).norm() - mu; };
  // Least-squares (flat-region) point; ct_i = 0 where e_i = 0 (c in range(H)).
  VectorXd u0(k);
  bool singular = false;
  for (int i = 0; i < k; ++i) {
    if (e(i) > ezero) u0(i) = ct(i) / e(i); else { u0(i) = 0.0; singular = true; }
  }
  const double u0n = u0.norm();
  if (emin > a) {                                    // convex block
    if (!(cn > mu)) return VectorXd::Zero(k);
    if (u0n >= gamma * mu) return back(u0);
    double lo = 0.0, hi = std::max(1.0, emax);
    while (psi(hi) < 0.0) hi *= 2.0;
    for (int it = 0; it < 200 && hi - lo > 1e-15 * hi; ++it) {
      const double mid = 0.5 * (lo + hi);
      if (psi(mid) < 0.0) lo = mid; else hi = mid;
    }
    return back(u_of(0.5 * (lo + hi)));
  }
  // Nonconvex block: compare every candidate.
  VectorXd best = VectorXd::Zero(k);
  double fbest = 0.0;
  auto offer = [&](const VectorXd& ut) {
    const double fv = fval(ut);
    if (std::isfinite(fv) && fv < fbest) { fbest = fv; best = ut; }
  };
  offer(g.scaled_identity ? ucur : VectorXd(g.Q.transpose() * ucur));
  if (u0n >= gamma * mu) offer(u0);
  else if (singular) {
    // Any H u = c with ||u|| >= gamma mu has the same f; reach the boundary
    // along the first null-space direction.
    VectorXd uf = u0;
    for (int i = 0; i < k; ++i) if (!(e(i) > ezero)) {
      uf(i) = std::sqrt(std::max(0.0, gamma * gamma * mu * mu - u0n * u0n)); break;
    }
    offer(uf);
  }
  const int N = 160;
  const double slo = 1e-10 * (emax + a), shi = 1e8 * (emax + a);
  double sp = slo, vp = psi(sp);
  for (int i = 1; i < N; ++i) {
    const double sc = slo * std::pow(shi / slo, (double)i / (N - 1));
    const double vc = psi(sc);
    if ((vp < 0.0) != (vc < 0.0)) {
      double lo = sp, hi = sc, flo = vp;
      for (int it = 0; it < 200 && hi - lo > 1e-15 * hi; ++it) {
        const double mid = 0.5 * (lo + hi), fm = psi(mid);
        if ((fm < 0.0) == (flo < 0.0)) { lo = mid; flo = fm; } else hi = mid;
      }
      offer(u_of(0.5 * (lo + hi)));
    }
    sp = sc; vp = vc;
  }
  return back(best);
}
#endif

// Block rules for gaussian_group_bcd_path.
struct GroupLassoRule {
  static constexpr bool kSsnalFallback = true;
  static constexpr bool kGapStop = true;
  static constexpr bool kNewton = true;
  static constexpr bool kEarlyCertificate = true;
  static constexpr bool kGlobalAdmission = false;
  double value(double t, double mu) const { return mu * t; }
  // Gradient and Hessian of mu ||u|| at u != 0: mu n and (mu / t)(I - n n'),
  // with n = u / ||u||; the Hessian is positive semidefinite.
  bool smooth_block(const VectorXd& u, double mu, VectorXd& grad, MatrixXd& hess) const {
    const double t = u.norm();
    if (!(t > 0.0)) return false;
    const VectorXd nv = u / t;
    grad = mu * nv;
    hess = (mu / t) * (MatrixXd::Identity(u.size(), u.size()) - nv * nv.transpose());
    return true;
  }
  VectorXd solve(const GroupBlock& g, const VectorXd& c, double mu, const VectorXd&) const {
    return group_block_solve(g, c, mu);
  }
  // The SGL engine's certificate ||beta - prox(beta - grad)||_inf / (1 + ||beta||_inf + ||A'b||_inf).
  double certificate(const VectorXd& beta, const VectorXd& grad, const VectorXi& gid,
                     const VectorXd& w, double lam, const std::vector<std::vector<int>>&,
                     double, double Atb_scale, const std::vector<GroupBlock>&,
                     double = std::numeric_limits<double>::infinity()) const {
    const VectorXd fp = sgl_prox(beta - grad, gid, w, 0.0, lam);
    return (beta - fp).cwiseAbs().maxCoeff() / (1.0 + beta.cwiseAbs().maxCoeff() + Atb_scale);
  }
};

struct GroupMcpRule {
  static constexpr bool kSsnalFallback = false;
  static constexpr bool kGapStop = false;
  static constexpr bool kNewton = true;
  static constexpr bool kEarlyCertificate = true;
  static constexpr bool kGlobalAdmission = false;
  double gamma = 3.0;
  // Newton steps where the system is not positive definite (set by the
  // Gaussian path; the Cox and IRLS subproblems keep the earlier rule).
  bool nonconvex_steps = false;
  double value(double t, double mu) const { return group_mcp_value(t, mu, gamma); }
  // Gradient and Hessian of rho(||u||) at u != 0: rho'(t) n and
  // (rho'(t)/t)(I - n n') + rho''(t) n n', rho'(t) = max(mu - t/gamma, 0),
  // rho''(t) = -1/gamma inside the knot and 0 past it.
  bool smooth_block(const VectorXd& u, double mu, VectorXd& grad, MatrixXd& hess) const {
    const double t = u.norm();
    if (!(t > 0.0)) return false;
    const VectorXd nv = u / t;
    const double d1 = std::max(mu - t / gamma, 0.0), d2 = t < gamma * mu ? -1.0 / gamma : 0.0;
    grad = d1 * nv;
    hess = (d1 / t) * (MatrixXd::Identity(u.size(), u.size()) - nv * nv.transpose()) +
           d2 * nv * nv.transpose();
    return true;
  }
  VectorXd solve(const GroupBlock& g, const VectorXd& c, double mu, const VectorXd& ucur) const {
    return group_mcp_block_solve(g, c, mu, gamma, ucur);
  }
  // Radial MCP prox of step eta on one group: t <= eta mu -> 0, t <= gamma mu ->
  // (t - eta mu)/(1 - eta/gamma), else unchanged (eta < gamma).
  static VectorXd prox(const VectorXd& v, double mu, double gamma, double eta) {
    const double t = v.norm();
    if (t <= eta * mu) return VectorXd::Zero(v.size());
    if (t <= gamma * mu) return v * ((t - eta * mu) / (1.0 - eta / gamma) / t);
    return v;
  }
  // As MCPPenalty::kkt_residual: ||(beta - prox_eta(beta - eta grad))/eta|| /
  // (1 + ||beta|| + ||A beta - b||), eta = 1 when gamma > 1, else gamma/2.
  double certificate(const VectorXd& beta, const VectorXd& grad, const VectorXi&,
                     const VectorXd& w, double lam, const std::vector<std::vector<int>>& groups,
                     double resid_norm, double, const std::vector<GroupBlock>&,
                     double = std::numeric_limits<double>::infinity()) const {
    const double eta = gamma > 1.0 ? 1.0 : 0.5 * gamma;
    double m2 = 0.0;
    for (size_t g = 0; g < groups.size(); ++g) {
      const auto& idx = groups[g];
      if (idx.empty()) continue;
      VectorXd v((int)idx.size()), bg((int)idx.size());
      for (int t = 0; t < (int)idx.size(); ++t) { bg(t) = beta(idx[t]); v(t) = bg(t) - eta * grad(idx[t]); }
      m2 += ((bg - prox(v, lam * w((int)g), gamma, eta)) / eta).squaredNorm();
    }
    return std::sqrt(m2) / (1.0 + beta.norm() + resid_norm);
  }
};

// Group TWIN: mu rho(||u||), rho the TWIN shape (penalty_twin.h), mu = lambda w_g.
// Global minimizer of f(u) = 1/2 u'H u - c'u + mu rho(||u||). For H = kappa I
// the problem is radial and reduces to the scalar TWIN prox at ||c||/kappa with
// t = mu/kappa. Otherwise a nonzero stationary point solves (H + s I) u = c with
// s = mu rho'(t)/t, t = ||u||; rho' is negative past the peak, so s can be
// negative and H + s I indefinite. The norm t is scanned instead: on a grid
// (log-spaced, plus a fine linear grid over the shape's regions up to 2.5 tau)
// every sign change of phi(t) = ||(H + s(t) I)^{-1} c|| - t is refined by
// bisection, and f is compared over these candidates, u = 0, the
// least-squares point H^+ c and the current block (ties keep the current
// block). Null directions of H carry no curvature and c has no component in
// them, so the search stays in range(H) (the minimum-norm minimizer).
inline VectorXd group_twin_block_solve(const GroupBlock& g, const VectorXd& c, double mu,
                                       const TwinPenalty& pen, const VectorXd& ucur) {
  const int k = g.size;
  VectorXd ct, e;
  if (g.scaled_identity) { ct = c; e = VectorXd::Constant(k, g.kappa); }
  else { ct = g.Q.transpose() * c; e = g.e; }
  const double emax = e.maxCoeff();
  const double ezero = 1e-12 * std::max(emax, 1.0);
  auto fval = [&](const VectorXd& ut) {
    return 0.5 * (e.array() * ut.array().square()).sum() - ct.dot(ut) + mu * pen.rho(ut.norm());
  };
  auto back = [&](const VectorXd& ut) -> VectorXd {
    return g.scaled_identity ? ut : VectorXd(g.Q * ut);
  };
  VectorXd best = g.scaled_identity ? ucur : VectorXd(g.Q.transpose() * ucur);
  for (int i = 0; i < k; ++i) if (!(e(i) > ezero)) best(i) = 0.0;
  double fbest = fval(best);
  auto offer = [&](const VectorXd& ut) {
    const double fv = fval(ut);
    if (std::isfinite(fv) && fv < fbest - 1e-14 * (1.0 + std::abs(fbest))) { fbest = fv; best = ut; }
  };
  offer(VectorXd::Zero(k));
  // Exact certificate that zero is the global minimizer: u'H u >= e_min ||u||^2,
  // so f(u) >= h(||u||) = 1/2 e_min t^2 - ||c|| t + mu rho(t), and min h = 0
  // exactly when the scalar TWIN prox at ||c||/e_min with t = mu/e_min is 0.
  // Most inactive groups pass it, which skips the scan.
  {
    const double emin = e.minCoeff(), cn = ct.norm();
    if (cn == 0.0) return back(best);
    if (emin > ezero && pen.prox_scalar(cn / emin, mu / emin) == 0.0 && fbest >= 0.0) return back(best);
  }
  if (g.scaled_identity) {
    const double cn = ct.norm();
    if (cn > 0.0 && g.kappa > 0.0) {
      const double r = pen.prox_scalar(cn / g.kappa, mu / g.kappa);
      offer(ct * (r / cn));
    }
    return back(best);
  }
  VectorXd u0(k);
  for (int i = 0; i < k; ++i) u0(i) = e(i) > ezero ? ct(i) / e(i) : 0.0;
  offer(u0);
  // Stationary points with t = ||u|| > 0 solve (H + s I) u = c with
  // s = mu rho'(t)/t, i.e. they are the roots of
  //   psi(s) = s ||u(s)|| - mu rho'(||u(s)||),  u(s) = (H + s I)^{-1} c.
  // In s the poles of (H + s I)^{-1} sit exactly at s = -e_i, and
  // s = mu rho'(t)/t is bounded below by -mu/tau^2 (rho' >= -1/tau on both
  // shapes, attained for t >= tau), so psi is scanned on each open interval
  // between consecutive poles in [-1.1 mu/tau^2, 0) with points clustered
  // toward its ends, and on (0, s_max] on a log grid (s -> infinity as t -> 0).
  const double tau = pen.tau;
  // psi is evaluated about 650 times per call: into one reused buffer, with the
  // interval point pattern tabulated once (the same formulas, so the same
  // points), so the scan allocates nothing.
  VectorXd ub(k);
  auto fill_u = [&](double sv) {
    for (int i = 0; i < k; ++i) ub(i) = e(i) > ezero ? ct(i) / (e(i) + sv) : 0.0;
  };
  auto psi = [&](double sv) {
    fill_u(sv);
    const double t = ub.norm();
    return t > 0.0 ? sv * t - mu * pen.rho_prime(t) : -mu * 2.0 / tau;
  };
  // Root of psi in [lo, hi] (psi(lo) = flo and psi(hi) = fhi of opposite
  // signs): Illinois regula falsi, with a bisection step whenever the bracket
  // fails to halve, to the same relative width as plain bisection.
  auto refine = [&](double lo, double hi, double flo, double fhi) {
    int side = 0;
    double prev_w = hi - lo;
    for (int it = 0; it < 200 && hi - lo > 1e-15 * (std::abs(lo) + std::abs(hi)); ++it) {
      double mid = (lo * fhi - hi * flo) / (fhi - flo);
      if (!(mid > lo && mid < hi) || (hi - lo) > 0.5 * prev_w) mid = 0.5 * (lo + hi);
      prev_w = hi - lo;
      const double fm = psi(mid);
      if (fm == 0.0) { lo = hi = mid; break; }
      if ((fm < 0.0) == (flo < 0.0)) {
        lo = mid; flo = fm;
        if (side == -1) fhi *= 0.5;
        side = -1;
      } else {
        hi = mid; fhi = fm;
        if (side == 1) flo *= 0.5;
        side = 1;
      }
    }
    fill_u(0.5 * (lo + hi));
    offer(ub);
  };
  double sp = 0.0, vp = 0.0;
  bool have = false;
  auto step = [&](double sv) {
    const double vc = psi(sv);
    if (!std::isfinite(vc)) { have = false; return; }
    if (have && ((vp < 0.0) != (vc < 0.0))) refine(sp, sv, vp, vc);
    sp = sv; vp = vc; have = true;
  };
  // Negative s: interval breakpoints at the poles -e_i inside [smin, 0).
  constexpr int M = 60;
  struct Pattern {
    double y[M]; bool left[M];
    Pattern() {
      for (int i = 1; i < M; ++i) {
        // Points clustered toward both ends: x in (0, 1), dense near 0 and 1.
        const double x = 0.5 * (1.0 - std::cos(M_PI * i / M));
        y[i] = std::pow(10.0, -12.0 * (1.0 - std::min(x, 1.0 - x) * 2.0));
        left[i] = x < 0.5;
      }
    }
  };
  static const Pattern pattern;
  const double smin = -1.1 * mu / (tau * tau);
  thread_local std::vector<double> brk;
  brk.assign({smin, 0.0});
  for (int i = 0; i < k; ++i) if (e(i) > ezero && -e(i) > smin) brk.push_back(-e(i));
  std::sort(brk.begin(), brk.end());
  brk.erase(std::unique(brk.begin(), brk.end()), brk.end());
  double pts[M];
  for (size_t q = 0; q + 1 < brk.size(); ++q) {
    const double a = brk[q], b = brk[q + 1], wdt = b - a;
    if (!(wdt > 0.0)) continue;
    for (int i = 1; i < M; ++i)
      pts[i - 1] = pattern.left[i] ? a + wdt * 0.5 * pattern.y[i] : b - wdt * 0.5 * pattern.y[i];
    if (!std::is_sorted(pts, pts + (M - 1))) std::sort(pts, pts + (M - 1));
    have = false;
    for (int i = 0; i < M - 1; ++i) step(pts[i]);
  }
  // Positive s. There t < tau, where rho'(t) = 2 (tau - t)/tau^2 for both
  // shapes, so s = s(t) = 2 mu (tau - t)/(tau^2 t) is decreasing in t. With
  // c_r = ||c|| on range(H) and e_lo, e_hi its extreme eigenvalues,
  // c_r/(e_hi + s) <= t <= c_r/(e_lo + s) gives, with q = 1 - 2 mu/(tau c_r),
  //   q s >= (2 mu/tau^2)(tau e_lo/c_r - 1)   and   q s <= (2 mu/tau^2)(tau e_hi/c_r - 1),
  // and t < tau gives s > c_r/tau - e_hi: every positive root lies in the
  // resulting interval, scanned on a log grid at least as dense as the former
  // fixed grid over (s_lo, s_max) (300 points, 12.5 per decade).
  {
    const double smax = 4.0 * mu / (tau * std::max(1e-12 * tau, 1e-12));
    const double slo = 1e-12 * (emax + mu / (tau * tau));
    double cr2 = 0.0, elo = std::numeric_limits<double>::infinity(), ehi = 0.0;
    for (int i = 0; i < k; ++i) if (e(i) > ezero) {
      cr2 += ct(i) * ct(i); elo = std::min(elo, e(i)); ehi = std::max(ehi, e(i));
    }
    const double cr = std::sqrt(cr2);
    double lo = std::max(slo, cr / tau - ehi), hi = smax;
    if (cr > 0.0) {
      const double q = 1.0 - 2.0 * mu / (tau * cr);
      const double blo = 2.0 * mu / (tau * tau) * (tau * elo / cr - 1.0);
      const double bhi = 2.0 * mu / (tau * tau) * (tau * ehi / cr - 1.0);
      if (q > 0.0) { lo = std::max(lo, blo / q); hi = std::min(hi, bhi / q); }
      else if (q < 0.0) { hi = std::min(hi, blo / q); lo = std::max(lo, bhi / q); }
      else if (blo > 0.0 || bhi < 0.0) hi = lo;   // q = 0: 0 >= blo and 0 <= bhi needed
      // Widen by a relative margin so rounding in the bounds cannot exclude a root.
      lo = std::max(slo, lo * (1.0 - 1e-9)); hi = std::min(smax, hi * (1.0 + 1e-9));
    } else hi = lo;
    if (hi > lo) {
      const double decades = std::log10(hi / lo);
      const int N = std::min(300, std::max(20, (int)std::ceil(12.5 * decades) + 1));
      const double ratio = std::pow(hi / lo, 1.0 / (N - 1));
      have = false;
      double sv = lo;
      for (int i = 0; i < N; ++i, sv *= ratio) step(sv);
    }
  }
  return back(best);
}

struct GroupTwinRule {
  static constexpr bool kSsnalFallback = false;
  static constexpr bool kGapStop = false;
  static constexpr bool kNewton = false;
  static constexpr bool kEarlyCertificate = true;
  // Zero must be the global block minimizer, not only stationary (the slope
  // test ||c|| <= lambda w misses jumps a redescending penalty makes cheap),
  // so every inactive group is admitted by a block solve and none is screened.
  static constexpr bool kGlobalAdmission = true;
  TwinPenalty pen{1, 0.15};
  VectorXd solve(const GroupBlock& g, const VectorXd& c, double mu, const VectorXd& ucur) const {
    return group_twin_block_solve(g, c, mu, pen, ucur);
  }
  double value(double t, double mu) const { return mu * pen.rho(t); }
  bool smooth_block(const VectorXd&, double, VectorXd&, MatrixXd&) const { return false; }
  // The group form of the TWIN certificate (TwinPenalty::stationarity_map_curvature):
  // each block must be the global minimizer of its exact block problem given
  // the others, measured in gradient units, H_g (beta_g - u*_g), relative to
  // 1 + ||beta|| + ||A beta - b||.
  // stop_above: a check that only needs to know whether the residual exceeds
  // a level returns as soon as the partial sum does (nonzero blocks first, the
  // likeliest to fail); the value is then a lower bound above that level.
  double certificate(const VectorXd& beta, const VectorXd& grad, const VectorXi&,
                     const VectorXd& w, double lam, const std::vector<std::vector<int>>&,
                     double resid_norm, double, const std::vector<GroupBlock>& G,
                     double stop_above = std::numeric_limits<double>::infinity()) const {
    const double den = 1.0 + beta.norm() + resid_norm;
    const double stop2 = std::isfinite(stop_above) ? (stop_above * den) * (stop_above * den)
                                                   : std::numeric_limits<double>::infinity();
    double m2 = 0.0;
    for (int pass = 0; pass < 2; ++pass)
    for (size_t g = 0; g < G.size(); ++g) {
      const GroupBlock& B = G[g];
      if (B.size == 0) continue;
      const VectorXd bg = beta.segment(B.start, B.size);
      if ((bg.squaredNorm() > 0.0) != (pass == 0)) continue;
      const VectorXd Hb = B.scaled_identity ? VectorXd(B.kappa * bg)
          : VectorXd(B.Q * B.e.cwiseProduct(B.Q.transpose() * bg));
      const VectorXd c = -grad.segment(B.start, B.size) + Hb;
      const VectorXd d = bg - solve(B, c, lam * w((int)g), bg);
      const VectorXd Hd = B.scaled_identity ? VectorXd(B.kappa * d)
          : VectorXd(B.Q * B.e.cwiseProduct(B.Q.transpose() * d));
      m2 += Hd.squaredNorm();
      if (m2 > stop2) return std::sqrt(m2) / den;
    }
    return std::sqrt(m2) / den;
  }
};

// Path-level cache of the active-group cross products for the Newton step of
// gaussian_group_bcd_path in residual mode (n < p). The step's
// restricted Hessian needs A_S'A_S over the active groups S. It was assembled
// from scratch at every attempt as |S|^2/2 products A_gi'A_gj of n x |g|
// blocks (small, allocating, about n |S|^2 |g|^2 / 2 multiply-adds), which on
// wide designs (n = 1000, p = 10,000, 295 active groups of 5 at the end of
// the path) was 81% of the fit. The cache keeps the gathered columns of every
// group that has entered a Newton step and their cross products, extended by
// one matrix product when groups enter, so a step reads its Hessian from the
// cache. The step's gradient reads A_g'r for the active groups only, O(n |S|),
// instead of the full A'r.
// Memory. The cache holds m^2 + n m doubles for m cached columns, at most
// kGroupNewtonCacheCols columns and a budget of kGroupNewtonCacheBudget
// doubles (160 MB) per engine call, divided among the threads of a parallel CV
// batch (cv_worker_count, so 40 MB per worker at threads = 4). Growing the
// cache briefly holds the old and the new copy, so a worker's peak is up to
// twice its share. Groups that leave the active set keep their slots until
// more than half of the cached columns belong to such groups, or the bound
// would be exceeded; the cache is then rebuilt from the current active
// groups (one product). Only when the active groups alone exceed the bound
// does the step assemble as before. SSNAL_GROUP_NEWTON_CACHE=0 restores the
// per-step assembly (A/B); SSNAL_GROUP_NEWTON_CACHE_MAX (doubles) lowers the
// budget (tests).
constexpr int kGroupNewtonCacheCols = 4096;
constexpr double kGroupNewtonCacheBudget = 2.0e7;   // doubles per engine call, about 160 MB
inline bool group_newton_cache_enabled() {
  const char* e = std::getenv("SSNAL_GROUP_NEWTON_CACHE");   // read per call (tests switch it)
  return !(e && e[0] == '0');
}
inline double group_newton_cache_budget() {
  double b = kGroupNewtonCacheBudget;
  if (const char* e = std::getenv("SSNAL_GROUP_NEWTON_CACHE_MAX")) {
    const double v = std::atof(e);
    if (v > 0.0) b = std::min(b, v);
  }
  if (cv_worker_thread) b /= std::max(1, cv_worker_count.load());
  return b;
}

// One full gradient per point in residual mode. The full admission
// pass formed A_g'r group by group, the certificate after it formed A'r again
// although no group had moved, and the strong rule of the next point formed
// it a third time: three O(n p) passes per point where one suffices (about 20
// ms per point at n = 1000, p = 30,000). The pass now reads one product A'r
// (as it already did for latent groups), the certificate reuses it when the
// pass admitted no group, and the next strong rule reuses the certified
// point's gradient. SSNAL_GROUP_GRAD_REUSE=0 restores the separate products
// (A/B).
inline bool group_grad_reuse_enabled() {
  const char* e = std::getenv("SSNAL_GROUP_GRAD_REUSE");   // read per call (tests switch it)
  return !(e && e[0] == '0');
}

// SSNAL_SGL_BCD=0 keeps every Gaussian group-lasso fit on SSNAL (A/B).
inline bool group_bcd_enabled() {
  const char* e = std::getenv("SSNAL_SGL_BCD");
  return !(e && e[0] == '0');
}

// Requires contiguous groups (gid nondecreasing) and a dense design. The
// block rule supplies the exact block minimizer and the certificate (group
// lasso, or group MCP where an uncertified point is returned as is).
template <typename Rule = GroupLassoRule>
inline std::vector<SglResult> gaussian_group_bcd_path(
    const MatrixXd& A, const VectorXd& b, const VectorXd& lambda,
    const VectorXi& gid, const VectorXd& w, double tol,
    int max_outer, int max_inner, double sigma_max, int max_sweeps = 100000,
    const Rule& rule = Rule(), PathStop* stop = nullptr,
    const VectorXd* beta0 = nullptr,               // warm start (IRLS inner solves)
    MatrixXd* gram_out = nullptr, VectorXd* atb_out = nullptr,
    const VectorXi* colmap = nullptr,               // latent groups (overlap map)
    const CoefPenaltySpec* egap_spec = nullptr,     // engine gaps (engine_gap.h)
    VectorXd* egap_out = nullptr, VectorXd* erss_out = nullptr,
    const MatrixXd* gram_in = nullptr) {            // A'A supplied by the caller
  // gram_out / atb_out: when given and the Gram route is used (n >= p), the
  // Gram matrix A'A and A'b are moved there at the end (for the
  // objective-scale certificate, coef_certificate.h); left empty otherwise.
  // gram_in: A'A kept by the caller (the Cox group MCP subproblems, whose design
  // is unchanged across outer steps between curvature
  // refreshes); copied instead of formed when it has the right size. Every
  // other caller passes none, and the Gram is formed as before.
  const int n = A.rows(), p = A.cols(), ng = (int)w.size(), nl = lambda.size();
  // Latent groups: P logical coordinates (copies), p physical columns. All
  // maintained products (Gram, A'b, A'r, the residual) stay physical; the
  // physical coefficient x = S beta is kept beside the latent beta.
  const int P = colmap ? (int)colmap->size() : p;
  const bool use_gram = n >= p;
  // Newton steps on the active groups (December 2026): the reduced solve when
  // the active set exceeds the sample (group_reduced_solve.h); for the group
  // lasso, a step only when it costs less than the sweeps it replaces
  // (newton_pays); for group MCP, steps where the system is not positive
  // definite (the negative curvatures are left out and the step is lengthened
  // while the objective falls) and one step more at a certified point.
  // SPARSENAL_NO_GROUP_NEWTON=1 restores the earlier rules.
  const char* off_new = std::getenv("SPARSENAL_NO_GROUP_NEWTON");
  const bool steps_on = !(off_new && off_new[0] == '1');
  const bool reduced_on = steps_on && !use_gram;
  const bool cost_rule = steps_on && std::is_same<Rule, GroupLassoRule>::value;
  bool bent_on = false;
  if constexpr (std::is_same<Rule, GroupMcpRule>::value) bent_on = steps_on && rule.nonconvex_steps;
  // Visit promising groups before fully optimizing the old support.
  // Restrict the changed order to convex group lasso paths with disjoint
  // groups, where the strong and full admission passes still follow.
  const char* early = std::getenv("SSNAL_GROUP_EARLY_ADMIT");
  const bool early_admit = std::is_same<Rule, GroupLassoRule>::value &&
    !use_gram && !colmap && !(early && early[0] == '0');
  MatrixXd Gram;
  VectorXd Atb = A.transpose() * b;
  if (use_gram) {
    if (gram_in && gram_in->rows() == p && gram_in->cols() == p) Gram = *gram_in;
    else {
      Gram.setZero(p, p);
      add_gram(Gram, A.transpose());
      Gram.triangularView<Eigen::StrictlyUpper>() = Gram.transpose();
    }
  }
  std::vector<VectorXi> pcols;
  // Latent blocks are factored on first use (factor_latent_block in update);
  // only the group lasso rule is used with a column map.
  std::vector<GroupBlock> G = colmap
      ? make_latent_group_blocks(gid, ng, *colmap, pcols)
      : make_group_blocks(A, gid, ng);
  auto expand = [&](const VectorXd& phys) -> VectorXd {
    if (!colmap) return phys;
    VectorXd e(P);
    for (int k = 0; k < P; ++k) e(k) = phys((*colmap)(k));
    return e;
  };
  auto scatter = [&](const VectorXd& logical) -> VectorXd {
    if (!colmap) return logical;
    VectorXd x = VectorXd::Zero(p);
    for (int k = 0; k < P; ++k) x((*colmap)(k)) += logical(k);
    return x;
  };
  // Same normalizer as the SSNAL engine on the expanded design (expand(A'b)).
  const double Atb_scale = colmap ? expand(Atb).cwiseAbs().maxCoeff() : Atb.cwiseAbs().maxCoeff();
  std::vector<std::vector<int>> groups = sgl_group_index(gid, ng);

  VectorXd beta = VectorXd::Zero(P);
  VectorXd xphys;                 // S beta (latent groups only)
  if (colmap) xphys = VectorXd::Zero(p);
  VectorXd r = b;                 // residual (residual mode)
  VectorXd grad_neg = Atb;        // A'r (Gram mode: Atb - Gram beta)
  auto group_corr = [&](int g) -> VectorXd {   // A_g' r
    const GroupBlock& B = G[g];
    if (colmap) {
      const VectorXi& ix = pcols[g];
      VectorXd c(B.size);
      if (use_gram) for (int i = 0; i < B.size; ++i) c(i) = grad_neg(ix(i));
      else for (int i = 0; i < B.size; ++i) c(i) = A.col(ix(i)).dot(r);
      return c;
    }
    if (use_gram) return grad_neg.segment(B.start, B.size);
    return A.middleCols(B.start, B.size).transpose() * r;
  };
  auto apply_move = [&](int g, const VectorXd& delta) {
    const GroupBlock& B = G[g];
    if (colmap) {
      const VectorXi& ix = pcols[g];
      for (int i = 0; i < B.size; ++i) {
        const double d = delta(i);
        if (d == 0.0) continue;
        if (use_gram) grad_neg.noalias() -= d * Gram.col(ix(i));
        else r.noalias() -= d * A.col(ix(i));
        xphys(ix(i)) += d;
      }
      beta.segment(B.start, B.size) += delta;
      return;
    }
    if (use_gram) grad_neg.noalias() -= Gram.middleCols(B.start, B.size) * delta;
    else r.noalias() -= A.middleCols(B.start, B.size) * delta;
    beta.segment(B.start, B.size) += delta;
  };
  auto full_corr = [&]() -> VectorXd {         // A'r for every coordinate
    if (use_gram) return expand(grad_neg);
    return expand(A.transpose() * r);
  };
  // Cross block A_{g_i}'A_{g_j} of the (implicit) design.
  auto cross_block = [&](int gi, int gj) -> MatrixXd {
    const GroupBlock& Bi = G[gi];
    const GroupBlock& Bj = G[gj];
    if (!colmap)
      return use_gram ? MatrixXd(Gram.block(Bi.start, Bj.start, Bi.size, Bj.size))
          : MatrixXd(A.middleCols(Bi.start, Bi.size).transpose() * A.middleCols(Bj.start, Bj.size));
    const VectorXi& ii = pcols[gi];
    const VectorXi& jj = pcols[gj];
    MatrixXd blk(Bi.size, Bj.size);
    for (int a = 0; a < Bi.size; ++a)
      for (int c = 0; c < Bj.size; ++c)
        blk(a, c) = use_gram ? Gram(ii(a), jj(c)) : A.col(ii(a)).dot(A.col(jj(c)));
    return blk;
  };

  const double bb = b.squaredNorm();
  // 1/2 ||b - A beta||^2 from the maintained state (Gram: Atb - G beta; else r).
  auto loss_now = [&]() -> double {
    if (use_gram) return 0.5 * bb - 0.5 * (colmap ? xphys : beta).dot(Atb + grad_neg);
    return 0.5 * r.squaredNorm();
  };

  // Newton-step cache of A_S'A_S (residual mode; see group_newton_cache_enabled).
  const bool hcache_on = !use_gram && group_newton_cache_enabled();
  const double hcache_budget = hcache_on ? group_newton_cache_budget() : 0.0;
  std::vector<int> hpos(ng, -1);   // first cached column of group g (-1: not cached)
  MatrixXd Hc, Ac;                 // cached cross products and gathered columns
  int hcm = 0;                     // cached columns in use
  auto hcache_col = [&](int g, int i) -> int {   // physical column of entry i of group g
    return colmap ? pcols[g](i) : G[g].start + i;
  };
  auto hcache_fits = [&](int m) {
    return m <= kGroupNewtonCacheCols && (double)m * m + (double)n * m <= hcache_budget;
  };
  // Make every group of S cached; false when the active groups alone exceed
  // the bound.
  auto hcache_ensure = [&](const std::vector<int>& S) -> bool {
    int k = 0, live = 0;
    for (int g : S) { if (hpos[g] < 0) k += G[g].size; else live += G[g].size; }
    if (k == 0) return true;
    if (!hcache_fits(hcm + k) || 2 * (hcm - live) > hcm) {
      // Rebuild from the active groups: departed groups are dropped.
      if (!hcache_fits(live + k)) return false;
      if (hcm) diag_work(Work::group_newton_cache_rebuilt);
      std::fill(hpos.begin(), hpos.end(), -1);
      hcm = 0; k = live + k;
      if (k > Hc.cols()) { Hc.resize(0, 0); Ac.resize(0, 0); }   // release before allocating
    }
    const int m2 = hcm + k;
    if (m2 > Hc.cols()) {
      const int cap = std::min(kGroupNewtonCacheCols, std::max(m2, 2 * (int)Hc.cols()));
      const int c2 = hcache_fits(cap) ? cap : m2;
      Hc.conservativeResize(c2, c2);
      Ac.conservativeResize(n, c2);
    }
    MatrixXd An(n, k);
    int c = 0;
    for (int g : S) if (hpos[g] < 0) {
      hpos[g] = hcm + c;
      for (int i = 0; i < G[g].size; ++i) An.col(c++) = A.col(hcache_col(g, i));
    }
    Ac.middleCols(hcm, k) = An;
    if (hcm) {
      Hc.block(0, hcm, hcm, k).noalias() = Ac.leftCols(hcm).transpose() * An;
      Hc.block(hcm, 0, k, hcm) = Hc.block(0, hcm, hcm, k).transpose();
    }
    Hc.block(hcm, hcm, k, k).noalias() = An.transpose() * An;
    hcm = m2;
    return true;
  };

  // Engine gaps (residual mode, physical groups): the certificate's local gap
  // and n ||A x - b||^2 at each point, from a fresh residual A x - b
  // (support product) and the certified point's gradient; NaN where unavailable (Gram mode, SSNAL
  // fallback).
  const bool egap_on = egap_spec && egap_out && erss_out && !use_gram && !colmap &&
                       engine_gap_enabled();
  if (egap_out) *egap_out = VectorXd::Constant(nl, std::numeric_limits<double>::quiet_NaN());
  if (erss_out) *erss_out = VectorXd::Constant(nl, std::numeric_limits<double>::quiet_NaN());

  std::vector<SglResult> out;
  out.reserve(nl);
  std::vector<char> active(ng, 0);
  if (beta0 && beta0->size() == P && beta0->cwiseAbs().maxCoeff() > 0.0) {
    for (int g = 0; g < ng; ++g) if (G[g].size) {
      const VectorXd d = beta0->segment(G[g].start, G[g].size);
      if (d.squaredNorm() > 0.0) { apply_move(g, d); active[g] = 1; }
    }
  }
  VectorXd corr_prev = VectorXd::Zero(ng);    // ||A_g' r|| at the previous lambda
  {
    const VectorXd c0 = full_corr();
    for (int g = 0; g < ng; ++g) if (G[g].size) corr_prev(g) = c0.segment(G[g].start, G[g].size).norm();
  }
  double lam_prev = nl ? lambda(0) : 0.0;
  std::vector<char> ever(P, 0);   // coordinates ever nonzero (path stop)
  for (int j = 0; j < nl; ++j) {
    DiagnosticPoint point(j);
    diag_algorithm(Algorithm::block_cd);
    const double lam = lambda(j);
    // Strong set: active groups plus groups passing the sequential strong rule.
    std::vector<char> strong(ng, 0);
    for (int g = 0; g < ng; ++g)
      if (G[g].size && (Rule::kGlobalAdmission || active[g] ||
                        corr_prev(g) >= w(g) * (2.0 * lam - lam_prev))) strong[g] = 1;
    double move_tol = 1e-3 * tol * (1.0 + Atb_scale);
    double kkt = std::numeric_limits<double>::infinity();
    VectorXd c_last;   // latent groups: A'r at the returned point (reused for the next strong rule)
    int sweeps = 0;
    auto update = [&](int g) -> double {
      if (colmap) factor_latent_block(G[g], pcols[g], A, use_gram ? &Gram : nullptr);
      const GroupBlock& B = G[g];
      const VectorXd bg = beta.segment(B.start, B.size);
      VectorXd c = group_corr(g);
      if (B.scaled_identity) c += B.kappa * bg;
      else c += B.Q * B.e.cwiseProduct(B.Q.transpose() * bg);   // H beta_g
      const VectorXd u = rule.solve(B, c, lam * w(g), bg);
      const VectorXd delta = u - bg;
      const double mv = delta.cwiseAbs().maxCoeff();
      if (mv > 0.0) apply_move(g, delta);
      active[g] = u.squaredNorm() > 0.0;
      return mv;
    };
    // Newton step on the active groups (rules with kNewton, including the
    // convex group lasso, whose restricted Hessian is positive semidefinite, so
    // its Cholesky factorization fails only on rank deficiency): restricted to them
    // the objective is smooth, so when block CD contracts slowly a Newton step
    // with a descent line search finishes the active-set problem. When the
    // restricted Hessian H is positive definite this is the Newton step, and
    // otherwise no step is taken, unless the point is being rescued.
    // Rescue (November 2026). When H is indefinite (the group-MCP
    // concavity 1/gamma exceeds the loss curvature in some direction: a
    // near-saturated active set, or a rank-deficient design), block CD moves
    // along the directions of negative curvature at a rate set by the small
    // singular values of the active columns. On a spline design with an exact
    // two-dimensional null space (797 x 703, 54 to 87 active groups) it
    // stopped at its 100,000-sweep cap with a stationarity residual of 4e-3.
    // Once a point has used a fifth of the sweep budget without certifying,
    // the step uses the eigensystem H = V diag(e) V':
    // d = -V diag(1/max(|e_i|, e_floor)) V' grad, a descent direction, plus,
    // when the smallest eigenvalue is below -e_floor, its eigenvector v
    // (oriented so grad'v <= 0) scaled to ||d||, along which the objective is
    // concave and falls until a group passes its knot; the line search then
    // also tries steps up to 16. The rescue is not used earlier because these
    // steps can lead to other stationary points: enabled from the first sweep,
    // they moved certified points of standard benchmark paths (n = p = 1000)
    // by -9 to +5 percent in objective. The threshold max_sweeps / 5 is
    // empirical, not derived. On those benchmarks block CD certified within
    // 10,301 sweeps at tol = 1e-6, but the count grows as tol shrinks (16,973
    // at 1e-8, 23,639 at 1e-10, where the rescue fires and in the cases
    // checked reaches the same point), and one point (a rounding-level
    // admission cycle at lambda_max) runs to the cap on every build.
    auto penalized = [&]() {
      double v = loss_now();
      for (int g = 0; g < ng; ++g) if (active[g])
        v += rule.value(beta.segment(G[g].start, G[g].size).norm(), lam * w(g));
      return v;
    };
    bool rescue = false;
    const int rescue_after = max_sweeps / 5;
    struct Curved { int at, k; double r, a, c; };
    // Norm of block g and the penalty curvatures along it (a) and across it (c).
    auto curved = [&](int g) -> Curved {
      const VectorXd u = beta.segment(G[g].start, G[g].size);
      VectorXd pg; MatrixXd ph;
      Curved q{0, G[g].size, u.norm(), 0.0, 0.0};
      if (!rule.smooth_block(u, lam * w(g), pg, ph)) return q;
      q.a = u.dot(ph * u) / (q.r * q.r);
      if (q.k > 1) q.c = (ph.trace() - q.a) / (q.k - 1);
      return q;
    };
    auto line_search = [&](const std::vector<int>& S, const std::vector<int>& off, const VectorXd& gr,
                           const VectorXd& d, bool lengthen) -> bool {
      const double slope = gr.dot(d);
      if (!d.allFinite() || !(slope < 0.0)) return false;
      const double f0 = penalized();
      auto move_all = [&](double t) {
        for (size_t i = 0; i < S.size(); ++i) apply_move(S[i], t * d.segment(off[i], G[S[i]].size));
      };
      double t = 1.0;
      for (int h = 0; h < 30; ++h) {
        move_all(t);
        double ft = penalized();
        if (ft <= f0 + 1e-4 * t * slope) {
          // along negative curvature, longer steps while they keep descending
          // by more than rounding error (collinear columns: the objective is flat)
          while (lengthen && t < (bent_on ? 4096.0 : 16.0)) {
            move_all(t);
            const double f2 = penalized();
            if (f2 < ft - 1e-12 * std::abs(f0) && f2 <= f0 + 2e-4 * t * slope) { ft = f2; t *= 2.0; }
            else { move_all(-t); break; }
          }
          return true;
        }
        move_all(-t);
        t *= 0.5;
      }
      return false;
    };
    // The same step for an active set larger than the sample
    // (group_reduced_solve.h): no matrix of the size of the active set.
    auto reduced_newton_step = [&](const std::vector<int>& S, const std::vector<int>& off, int m) -> bool {
      MatrixXd As(n, m);
      VectorXd x(m), gr(m), d;
      std::vector<Curved> bl;
      for (size_t i = 0; i < S.size(); ++i) {
        const GroupBlock& Bi = G[S[i]];
        for (int c = 0; c < Bi.size; ++c) As.col(off[i] + c) = A.col(hcache_col(S[i], c));
        Curved q = curved(S[i]);
        if (!(q.r > 0.0)) return false;
        q.at = off[i]; bl.push_back(q);
        VectorXd pg; MatrixXd ph;
        rule.smooth_block(beta.segment(Bi.start, Bi.size), lam * w(S[i]), pg, ph);
        x.segment(off[i], Bi.size) = beta.segment(Bi.start, Bi.size);
        gr.segment(off[i], Bi.size) = pg - group_corr(S[i]);
      }
      bool bent = false;
      if (!reduced_group_solve(As, bl, x, gr, false, d)) {
        if (!bent_on) return false;
        bent = true;
        if (!reduced_group_solve(As, bl, x, gr, true, d)) return false;
      }
      return line_search(S, off, gr, d, bent);
    };
    auto newton_step = [&]() -> bool {
      std::vector<int> S;
      for (int g = 0; g < ng; ++g) if (active[g]) S.push_back(g);
      int m = 0;
      std::vector<int> off(S.size());
      for (size_t i = 0; i < S.size(); ++i) { off[i] = m; m += G[S[i]].size; }
      if (m == 0) return false;
      if (reduced_on && 2 * m > 3 * n) return reduced_newton_step(S, off, m);
      MatrixXd H(m, m);
      VectorXd gr(m);
      // Residual mode with the cache: H from the cached cross products and
      // the gradient from A_g'r of the active groups (O(n m), not O(n p)).
      const bool cached = hcache_on && hcache_ensure(S);
      if (cached) diag_work(Work::group_newton_cache_hit);
      VectorXd corr;
      if (!cached) corr = full_corr();
      for (size_t i = 0; i < S.size(); ++i) {
        const GroupBlock& Bi = G[S[i]];
        if (cached) gr.segment(off[i], Bi.size) = -group_corr(S[i]);
        else gr.segment(off[i], Bi.size) = -corr.segment(Bi.start, Bi.size);
        for (size_t j = 0; j <= i; ++j) {
          const GroupBlock& Bj = G[S[j]];
          if (cached) {
            H.block(off[i], off[j], Bi.size, Bj.size) = Hc.block(hpos[S[i]], hpos[S[j]], Bi.size, Bj.size);
            if (j < i) H.block(off[j], off[i], Bj.size, Bi.size) = Hc.block(hpos[S[j]], hpos[S[i]], Bj.size, Bi.size);
            continue;
          }
          MatrixXd blk = cross_block(S[i], S[j]);
          H.block(off[i], off[j], Bi.size, Bj.size) = blk;
          if (j < i) H.block(off[j], off[i], Bj.size, Bi.size) = blk.transpose();
        }
        VectorXd pg; MatrixXd ph;
        if (!rule.smooth_block(beta.segment(Bi.start, Bi.size), lam * w(S[i]), pg, ph)) return false;
        gr.segment(off[i], Bi.size) += pg;
        H.block(off[i], off[i], Bi.size, Bi.size) += ph;
      }
      VectorXd d;
      bool concave = false, bent = false;
      {
        // Collinear columns of unpenalized groups make H singular. A pivot at
        // rounding level would turn the rounding error of the gradient into a
        // long step along the null space, so the diagonal is raised first.
        const double top = H.diagonal().maxCoeff(), ridge = 1e-9 * std::max(top, 1e-300);
        Eigen::LLT<MatrixXd> llt(H);
        if (llt.info() == Eigen::Success) {
          const double pivot = llt.matrixLLT().diagonal().minCoeff();
          if (!(pivot * pivot > 1e-2 * ridge)) { H.diagonal().array() += ridge; llt.compute(H); }
        }
        if (llt.info() == Eigen::Success) d = -llt.solve(gr);
        else if (!rescue) {
          if (!bent_on) return false;
          for (size_t i = 0; i < S.size(); ++i) {
            const GroupBlock& Bi = G[S[i]];
            const Curved q = curved(S[i]);
            if (!(q.a < 0.0)) continue;
            const VectorXd u = beta.segment(Bi.start, Bi.size) / q.r;
            H.block(off[i], off[i], Bi.size, Bi.size).noalias() -= q.a * u * u.transpose();
          }
          H.diagonal().array() += ridge;
          llt.compute(H);
          if (llt.info() != Eigen::Success) return false;
          d = -llt.solve(gr);
          bent = true;
        }
        else {
          Eigen::SelfAdjointEigenSolver<MatrixXd> es(H);
          if (es.info() != Eigen::Success) return false;
          const VectorXd& ev = es.eigenvalues();     // ascending
          const MatrixXd& V = es.eigenvectors();
          const double efloor = 1e-8 * ev.cwiseAbs().maxCoeff();
          if (!(efloor > 0.0)) return false;
          VectorXd gt = V.transpose() * gr;
          for (int i = 0; i < m; ++i) gt(i) /= -std::max(std::abs(ev(i)), efloor);
          d = V * gt;
          if (ev(0) < -efloor) {
            VectorXd v = V.col(0);
            if (v.dot(gr) > 0.0) v = -v;
            const double dn = d.norm();
            if (dn > 0.0) { d += dn * v; concave = true; }
          }
        }
      }
      return line_search(S, off, gr, d, concave || bent);
    };
    // Rules with kEarlyCertificate (the nonconvex rules and the group lasso)
    // check the full certificate (which covers the zero groups)
    // while cycling: on a flat, ill-conditioned objective block moves stay
    // large long after the point is stationary within tol. Checks are spaced
    // so their cost (one full gradient) is at most about one more sweep.
    bool certified_early = false;
    // Relative duality gap of the group lasso, the measure the coefficient
    // certificate applies (coef_certificate.h, coef_model_gap): with
    // r = b - A beta and h = A'r, the dual point is t r with
    // t = min(1, min_g lam w_g / ||h_g||), and
    //   gap = 1/2 (1 - t)^2 ||r||^2 + sum_g (lam w_g ||beta_g|| - t beta_g'h_g),
    // divided by F = 1/2 ||r||^2 + sum_g lam w_g ||beta_g||. The gap exceeds
    // the stationarity residual by one to two orders of magnitude on
    // correlated designs, so a point stopped on the residual alone fails the
    // certificate and is refined by its much slower first-order polish.
    // Unpenalized groups (w_g = 0) need a projected dual point; for them the
    // gap is left to the certificate.
    bool gap_applies = Rule::kGapStop;
    for (int g = 0; g < ng && gap_applies; ++g) if (G[g].size && !(w(g) > 0.0)) gap_applies = false;
    auto gap_passes = [&](const VectorXd& h) -> bool {
      if (!gap_applies) return true;
      const double rr = use_gram ? std::max(0.0, 2.0 * loss_now()) : r.squaredNorm();
      double t = 1.0, pen = 0.0, lin = 0.0;
      for (int g = 0; g < ng; ++g) {
        if (!G[g].size) continue;
        const double hn = h.segment(G[g].start, G[g].size).norm();
        if (hn > lam * w(g)) t = std::min(t, lam * w(g) / hn);
      }
      for (int g = 0; g < ng; ++g) {
        if (!G[g].size) continue;
        const VectorXd bg = beta.segment(G[g].start, G[g].size);
        const double bn = bg.norm();
        if (!(bn > 0.0)) continue;
        pen += lam * w(g) * bn;
        lin += std::max(0.0, lam * w(g) * bn - t * bg.dot(h.segment(G[g].start, G[g].size)));
      }
      const double F = 0.5 * rr + pen;
      const double gap = 0.5 * (1.0 - t) * (1.0 - t) * rr + lin;
      return F > 0.0 ? gap <= tol * F : gap == 0.0;
    };
    // Latent groups: the residual is a maximum over coordinates, so its value
    // on the strong groups is a lower bound; when that bound already exceeds
    // tol the full gradient (O(np)) is not formed for this check.
    auto strong_bound_exceeds = [&]() -> bool {
      const double scale = 1.0 + beta.cwiseAbs().maxCoeff() + Atb_scale;
      double m = 0.0;
      for (int g = 0; g < ng; ++g) {
        if (!G[g].size || !(strong[g] || active[g])) continue;
        const VectorXd v = beta.segment(G[g].start, G[g].size) + group_corr(g);
        const double vn = v.norm(), mu = lam * w(g);
        const VectorXd pr = vn > mu ? VectorXd(v * (1.0 - mu / vn)) : VectorXd::Zero(G[g].size);
        m = std::max(m, (beta.segment(G[g].start, G[g].size) - pr).cwiseAbs().maxCoeff());
        if (m > tol * scale) return true;
      }
      return false;
    };
    const bool grad_reuse = colmap || group_grad_reuse_enabled();
    auto check_certificate = [&]() {
      if (colmap && strong_bound_exceeds()) return false;
      const VectorXd c = full_corr();
      const VectorXd grad = -c;
      const double resid_norm = use_gram ? std::sqrt(std::max(0.0, 2.0 * loss_now())) : r.norm();
      kkt = rule.certificate(beta, grad, gid, w, lam, groups, resid_norm, Atb_scale, G, tol);
      const bool ok = kkt <= tol && gap_passes(c);
      if (ok && grad_reuse) c_last = c;
      return ok;
    };
    // Whether a Newton step costs less than the sweeps it replaces. Their
    // number is predicted from the ratio of the last two largest moves, down to
    // the size of the moves at a certified point; when the prediction is too
    // low, a step is taken once the sweeps since the last one have cost as
    // much. Costs are multiplications; those of a factorization run about twice
    // as fast as those of a sweep.
    double spent = 0.0;
    auto newton_pays = [&](double mv, double mv_prev, int m) -> bool {
      const double dn = n, dm = m, sweep = use_gram ? dm * p : 2.0 * dn * dm;
      spent += 2.0 * sweep;
      if (!(mv > 0.5 * mv_prev)) return false;
      if (!cost_rule || rescue || !(mv < mv_prev)) { spent = 0.0; return true; }
      const double left = std::log(mv / (100.0 * move_tol)) / std::log(mv_prev / mv);
      const double step = reduced_on && 2 * m > 3 * n ? 0.5 * dn * dn * dm + dn * dn * dn / 3.0 : dm * dm * dm / 3.0;
      const bool pays = 2.0 * left * sweep > step || spent > step;
      if (pays) spent = 0.0;
      return pays;
    };
    for (;;) {
      // Cycle the active groups to convergence.
      double mv_prev = std::numeric_limits<double>::infinity();
      int newton_fail = 0;
      long since_check = 0;
      double mv_check = std::numeric_limits<double>::infinity();
      for (;;) {
        ++sweeps; diag_work(Work::cd_sweeps);
        double mv = 0.0;
        int active_cols = 0;
        for (int g = 0; g < ng; ++g) if (active[g]) { mv = std::max(mv, update(g)); active_cols += G[g].size; }
        if (early_admit && j > 0 && sweeps == 2 && sweeps < max_sweeps &&
            lam < lam_prev && 2.0 * lam > lam_prev) {
          ++sweeps; diag_work(Work::cd_sweeps);
          for (int g = 0; g < ng; ++g)
            if (!active[g] && strong[g] && G[g].size && group_corr(g).norm() > lam * w(g))
              update(g);
          mv_prev = std::numeric_limits<double>::infinity();
          if (sweeps >= max_sweeps) break;
          continue;
        }
        if (mv <= move_tol || sweeps >= max_sweeps) break;
        if (Rule::kEarlyCertificate) {
          since_check += std::max(active_cols, 1);
          if (since_check >= P && (!cost_rule || mv <= 0.3 * mv_check || since_check >= 10L * P)) {
            since_check = 0; mv_check = mv;
            if (check_certificate()) {
              // Group MCP: one Newton step more, so that the duality gap, which
              // is checked after the path, is as small as the residual.
              if (bent_on && newton_step() && !check_certificate()) continue;
              certified_early = true; break;
            }
          }
        }
        if (Rule::kNewton && !rescue && sweeps >= rescue_after) { rescue = true; newton_fail = 0; }
        if (Rule::kNewton && newton_fail < 3 && newton_pays(mv, mv_prev, active_cols)) {
          diag_work(Work::newton_inner);
          if (!newton_step()) ++newton_fail;
        }
        mv_prev = mv;
      }
      if (certified_early) break;
      // Admit violators among the strong set, then among all groups.
      bool admitted = false;
      VectorXd c_pass;
      for (int pass = 0; pass < 2 && !admitted; ++pass) {
        ++sweeps; diag_work(Work::cd_sweeps);
        // Residual mode (latent groups, and every group with
        // group_grad_reuse_enabled): the screen of the full pass reads one
        // gradient A'r (O(np)) instead of a product per group (O(nP)); a group
        // that passes is updated from its current correlation. Latent groups:
        // the screen is stale after an update in the same pass, so a violator
        // can be missed, but only in a pass that admits another group; the
        // cycle then repeats with a fresh gradient, and the final certificate
        // reads the full one. Physical groups: once the pass has admitted a
        // group, the remaining groups are screened on their fresh
        // correlations, as without the shared gradient, so the order of
        // admissions (which matters for the nonconvex rules) is unchanged.
        if (grad_reuse && !use_gram && pass == 1) c_pass = full_corr();
        for (int g = 0; g < ng; ++g) {
          if (active[g] || !G[g].size || (pass == 0 && !strong[g])) continue;
          const double cn = (c_pass.size() && (colmap || !admitted))
                                ? c_pass.segment(G[g].start, G[g].size).norm()
                                : group_corr(g).norm();
          if (Rule::kGlobalAdmission || cn > lam * w(g)) {
            update(g); if (active[g]) admitted = true;
          }
        }
      }
      if (admitted && sweeps < max_sweeps) continue;
      // Certificate (the engine's own measure). When the full pass read A'r
      // and admitted no group, no coordinate has moved since, so that product
      // is the gradient at beta.
      const VectorXd c_end = (c_pass.size() && !admitted) ? c_pass : full_corr();
      const VectorXd grad = -c_end;
      const double resid_norm = Rule::kSsnalFallback ? 0.0
          : (b - support_times(A, colmap ? xphys : beta)).norm();
      kkt = rule.certificate(beta, grad, gid, w, lam, groups, resid_norm, Atb_scale, G);
      if ((kkt <= tol && gap_passes(c_end)) || sweeps >= max_sweeps || !(move_tol > 1e-16)) {
        if (grad_reuse) c_last = c_end;
        break;
      }
      // Not yet certified: the move threshold was too loose for this point.
      move_tol *= 0.1;
    }
    SglResult res{beta, VectorXd::Zero(n), 1.0, kkt, sweeps};
    // Residual mode: re-anchor the running residual at the returned point once
    // per point (O(n nnz)), so its rounding drift is bounded by one point's
    // work, and the certificate's residual below is a fresh product.
    if (!use_gram) r = b - support_times(A, colmap ? xphys : beta);
    if (egap_on && (kkt <= tol || !Rule::kSsnalFallback)) {
      const VectorXd cc = c_last.size() ? c_last : full_corr();
      const VectorXd rr = -r;
      (*egap_out)(j) = engine_point_gap(A, *egap_spec, beta, rr, VectorXd(-cc), lam);
      (*erss_out)(j) = (double)n * rr.squaredNorm();
    }
    if (Rule::kSsnalFallback && !(kkt <= tol)) {
      // Hand the point to SSNAL from the block-CD iterate.
      diag_work(Work::cd_path_rejected);
      res = ssnal_sgl_solve_one(A, b, gid, w, groups, 0.0, lam, beta, VectorXd::Zero(n),
                                1.0, tol, max_outer, max_inner, sigma_max,
                                use_gram ? &Gram : nullptr, colmap);
      beta = res.beta;
      if (colmap) xphys = scatter(beta);
      const VectorXd& xcur = colmap ? xphys : beta;
      r = b - A * xcur;
      if (use_gram) grad_neg = Atb - Gram * xcur;
      for (int g = 0; g < ng; ++g) active[g] = G[g].size && beta.segment(G[g].start, G[g].size).squaredNorm() > 0.0;
      c_last.resize(0);
    }
    out.push_back(res);
    // glmnet-style truncation on the deviance ratio 1 - ||b - A beta||^2/||b||^2.
    if (stop) {
      int df = 0, ever_active = 0;
      for (int i = 0; i < P; ++i) if (beta(i) != 0.0) { ++df; ever[i] = 1; }
      for (char e : ever) ever_active += e;
      if (stop->should_stop(df, ever_active, 2.0 * loss_now(), kkt <= tol)) break;
    }
    {
      const VectorXd c = c_last.size() ? c_last : full_corr();
      for (int g = 0; g < ng; ++g) if (G[g].size) corr_prev(g) = c.segment(G[g].start, G[g].size).norm();
    }
    lam_prev = lam;
  }
  if (gram_out && atb_out && use_gram && !colmap) { *gram_out = std::move(Gram); *atb_out = Atb; }
  return out;
}

}  // namespace sparsenal
#endif
