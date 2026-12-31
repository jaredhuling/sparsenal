#ifndef SPARSENAL_LASSO_CERTIFICATE_H
#define SPARSENAL_LASSO_CERTIFICATE_H
// Duality-gap certificate and exact active-set polish for the Gaussian lasso
// on the scaled problem
//
//   P(x) = 1/2 ||A x - b||^2 + lambda sum_j c_j |x_j|,   c_j = pf_j (1 if no pf),
//
// shared by every Gaussian lasso entry point (dense, sieve, sparse, sparse
// sieve, coordinate descent) and by the inner solves of the GLM lasso.
//
// Why a gap term (October 2026, Tecator spectra, n = 172, p = 100, smallest
// singular value of A about 3e-6). The relative KKT residual
//   R = ||x - S(x - A'r)|| / (1 + ||x|| + ||r||),   r = A x - b,
// divides an absolute stationarity error by 1 + ||x||, and on that design
// ||x|| reaches 1e3 to 1e5, so absolute errors near 2e-4 passed tol = 1e-6.
// The error in the objective is first order in that error times the distance
// to the solution set, which on a nearly flat (ill-conditioned) problem is of
// the order of ||x|| itself: points passing R <= 1e-6 were up to 17 percent
// (raw scale, lambda ratio 1e-5) above the minimum. The stationarity residual
// alone cannot bound the objective error without the (unknown) conditioning;
// the duality gap below does, with no assumption on A.
#include "sparsenal_types.h"
#include "support_times.h"
#include "face_solver.h"
#include "alloc_release.h"
#include "work_buffer.h"
#include <Eigen/Cholesky>
#include <Eigen/QR>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iterator>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

namespace sparsenal {

inline double lasso_weight(const VectorXd& pf, int j) { return pf.size() ? pf(j) : 1.0; }

template <typename Design>
inline VectorXd lasso_design_col(const Design& A, int j) { return VectorXd(A.col(j)); }

// A pivoted QR can report full rank even for two identical columns.
// On a failed projection, discard a trailing pivot only if an earlier
// column is its exact copy up to sign. A small, nonzero difference
// alone is never a reason to delete a pivot. The full matrix AU is
// used to check orthogonality after projection.
inline int projection_basis_rank(const Eigen::ColPivHouseholderQR<MatrixXd>& qr,
                                 const MatrixXd& AU) {
  int rank = qr.rank();
  const auto& order = qr.colsPermutation().indices();
  while (rank > 1) {
    const auto u = AU.col(order(rank - 1));
    bool copy = false;
    for (int i = 0; i < rank - 1; ++i) {
      const auto v = AU.col(order(i));
      if ((u.array() == v.array()).all() || (u.array() == -v.array()).all()) {
        copy = true;
        break;
      }
    }
    if (!copy) break;
    --rank;
  }
  return rank;
}

// Apply the orthogonal projection twice. Form Q1 once even if another
// evaluation at this point will use the same basis. Report the largest
// absolute score among all unpenalized columns, including any copies.
inline double project_off_qr_basis(const Eigen::ColPivHouseholderQR<MatrixXd>& qr, const MatrixXd& AU,
                                   const VectorXd& r, VectorXd& xi0, int rank = -1,
                                   MatrixXd* cache = nullptr) {
  if (rank < 0) rank = projection_basis_rank(qr, AU);
  MatrixXd local;
  MatrixXd& Q1 = cache ? *cache : local;
  Q1 = qr.householderQ() * MatrixXd::Identity(AU.rows(), rank);
  xi0 = r;
  for (int ref = 0; ref < 2; ++ref) xi0 -= Q1 * VectorXd(Q1.transpose() * xi0);
  return (AU.transpose() * xi0).cwiseAbs().maxCoeff();
}

struct LassoGap {
  double gap = std::numeric_limits<double>::infinity();      // P(x) - D(xi) >= 0
  double primal = std::numeric_limits<double>::infinity();   // P(x)
  double relative = std::numeric_limits<double>::infinity(); // gap / P(x)
};

// Duality gap at x from r = A x - b and g = A' r.
//
// Weak duality. For any xi in R^n, 1/2 ||u||^2 >= xi'u - 1/2 ||xi||^2 for every
// u (it is 1/2 ||u - xi||^2 >= 0). Take xi with
//   (i)  |(A'xi)_j| <= lambda c_j   for 0 < c_j < infinity,
//   (ii) (A'xi)_j = 0               for c_j = 0 (unpenalized coordinates),
// and no condition for c_j = infinity (those coordinates are fixed at zero).
// For every feasible z (z_j = 0 when c_j = infinity), Hoelder's inequality
// coordinatewise gives lambda c_j |z_j| >= -z_j (A'xi)_j, so with u = A z - b,
//   P(z) >= xi'(A z - b) - 1/2 ||xi||^2 - z'A'xi = -b'xi - 1/2 ||xi||^2 =: D(xi).
// In particular P(x*) >= D(xi) at a minimizer x*, so
//   0 <= P(x) - P(x*) <= P(x) - D(xi) = gap.
// Algebra without cancellation: b = A x - r gives b'xi = x'A'xi - r'xi, hence
//   gap = 1/2 ||r||^2 + lambda sum c|x| + 1/2 ||xi||^2 + x'A'xi - r'xi
//       = 1/2 ||r - xi||^2 + sum_j (lambda c_j |x_j| + x_j (A'xi)_j),
// a sum of nonnegative terms (each bracket is >= 0 by (i)-(ii)), so it is
// computed without subtracting two nearly equal objective values.
//
// Dual point. xi = theta * xi0, where xi0 = r when no coordinate is
// unpenalized, and otherwise xi0 = r - A_U w with w the least-squares
// coefficients of r on the unpenalized columns A_U (so A_U'xi0 = 0, (ii), up
// to rounding). With h = A'xi0, theta = min(1, min_j lambda c_j / |h_j|) over
// 0 < c_j < infinity makes (i) hold. At a minimizer the residual r* is the
// dual solution (Technical details vignette, lasso dual section), A_U'r* = 0
// and ||A'r*||_inf constraint holds, so theta = 1 and the gap is zero; it is
// continuous in x, so it tends to zero as x approaches the solution set.
//
// The projection is checked (November 2026): the
// remaining violation max_j |(A_U'xi0)_j| must be at most 1e-12 ||r||
// max_j ||A_j|| over U. A single solve is kept when it passes (the arithmetic
// of earlier versions); otherwise a rank-deficient A_U is projected with an
// explicit orthonormal basis (project_off_qr_basis) and a full-rank one is
// refined twice, and a violation still above that level leaves the bound
// unestablished (infinite gap). Before, h_U was set to zero without a check:
// with six unpenalized columns of rank five, every point of a lasso path was
// reported with a gap of 0.02 to 0.98 while its suboptimality was 1e-14 to
// 1e-11.
//
// relative = gap / P(x). Because P(x*) >= P(x) - gap, relative <= tol implies
// (P(x) - P(x*)) / P(x*) <= tol / (1 - tol): a certified point is within that
// relative objective error of the minimum.
template <typename Design>
LassoGap lasso_duality_gap(const Design& A, const VectorXd& x, const VectorXd& r,
                           const VectorXd& g, double lam, const VectorXd& pf) {
  LassoGap out;
  if (!x.allFinite() || !r.allFinite() || !g.allFinite() || !std::isfinite(lam)) return out;
  const int p = x.size(), n = r.size();
  std::vector<int> U;
  if (pf.size()) for (int j = 0; j < p; ++j) if (pf(j) == 0.0) U.push_back(j);
  VectorXd xi0 = r, h = g;
  double urem = 0.0;   // sum_U |x_j| |(A'xi0)_j|, the accepted projection remainder
  if (!U.empty()) {
    MatrixXd AU(n, (int)U.size());
    for (int c = 0; c < (int)U.size(); ++c) AU.col(c) = lasso_design_col(A, U[c]);
    Eigen::ColPivHouseholderQR<MatrixXd> qr(AU);
    const VectorXd w = qr.solve(r);
    xi0 = r - AU * w;
    double cmax = 0.0;
    for (int c = 0; c < (int)U.size(); ++c) cmax = std::max(cmax, AU.col(c).squaredNorm());
    const double accept = 1e-12 * r.norm() * std::sqrt(cmax);
    VectorXd hUv = AU.transpose() * xi0;
    double viol = hUv.cwiseAbs().maxCoeff();
    if (!(viol <= accept)) {
      const int rank = projection_basis_rank(qr, AU);
      if (rank < (int)U.size()) viol = project_off_qr_basis(qr, AU, r, xi0, rank);
      else {
        for (int ref = 0; ref < 2; ++ref) xi0 -= AU * VectorXd(qr.solve(xi0));
        viol = (AU.transpose() * xi0).cwiseAbs().maxCoeff();
      }
      if (!(viol <= accept)) return out;   // bound unestablished
      hUv = AU.transpose() * xi0;
    }
    h = A.transpose() * xi0;
    // A_U' xi0 = 0 up to the checked rounding level; the accepted remainder
    // enters the gap below through theta sum_U |x_j| |(A_U'xi0)_j|, as in
    // coef_model_gap
    for (int c = 0; c < (int)U.size(); ++c) { urem += std::abs(x(U[c])) * std::abs(hUv(c)); h(U[c]) = 0.0; }
  }
  double theta = 1.0;
  for (int j = 0; j < p; ++j) {
    const double c = lasso_weight(pf, j);
    if (!(c > 0.0) || std::isinf(c)) continue;
    const double a = std::abs(h(j));
    if (a > lam * c) theta = std::min(theta, lam * c / a);
  }
  double pen = 0.0, lin = 0.0;
  for (int j = 0; j < p; ++j) if (x(j) != 0.0) {
    const double c = lasso_weight(pf, j);
    if (std::isinf(c)) return out;   // infeasible: an excluded coordinate is nonzero
    const double t = lam * c * std::abs(x(j));
    pen += t;
    // >= 0 in exact arithmetic; clamping a rounding-negative term only enlarges
    // the bound, so the certificate stays conservative.
    lin += std::max(0.0, t + theta * x(j) * h(j));
  }
  out.primal = 0.5 * r.squaredNorm() + pen;
  out.gap = 0.5 * (r - theta * xi0).squaredNorm() + lin + theta * urem;
  out.relative = out.primal > 0.0 ? out.gap / out.primal
                 : (out.gap == 0.0 ? 0.0 : std::numeric_limits<double>::infinity());
  return out;
}

// Certificate quantities from the Gram matrix (November 2026).
// Where a route already holds G = A'A, c = A'b and ||b||^2, the residual
// r = A x - b enters the certificate only through
//   A'r = G x - c,   ||r||^2 = x'G x - 2 x'c + ||b||^2,
// both summed over the nonzero coordinates of x, O(p nnz(x)) instead of the
// two O(n p) passes that form r and A'r. With no unpenalized coordinate the
// dual point of lasso_duality_gap is xi = theta r, and
//   1/2 ||r - theta r||^2 = 1/2 (1 - theta)^2 ||r||^2,
// so the gap, the primal value and the stationarity residual (whose
// denominator needs ||r|| only) follow from (A'r, ||r||^2). With unpenalized
// coordinates the projection off their columns needs the residual vector,
// and the residual pass is kept.
//
// Rounding. Let S = sum_i |x_i| ||A_i|| (||A_i||^2 = G_ii) and B = ||b||.
// The terms of the identity are bounded by |x|'|G||x| <= S^2 (Cauchy-
// Schwarz on each G_ij), |x'c| <= S B and B^2, so the absolute error of the
// computed ||r||^2 is at most about gamma (S + B)^2, where gamma collects the
// accumulated rounding of forming G and c (sums of length n) and the sums
// over the support (length k): gamma = n eps in the worst case and about
// sqrt(n + k) eps for rounding errors of random sign. The residual pass has
// error about 2 gamma (S + B) ||r|| instead, so the identity loses accuracy
// relative to it by the factor (S + B) / ||r||, which is large only when the
// fit nearly interpolates (||r|| << B) or x is large against the data (an
// ill-conditioned design, where S >> B). The identity is used when
//   e = 2 sqrt(n + k) eps (S + B)^2 <= 1e-8 ||r||^2   and   ||r||^2 >= 1e-8 B^2,
// that is, when the typical relative error of ||r||^2 is at most 1e-8;
// otherwise the point is evaluated with the residual pass. The second
// condition is the absolute floor of the task brief; since (S + B)^2 >= B^2
// and 2 sqrt(n + k) eps >= 4.4e-16, the first implies
// ||r||^2 >= 4.4e-8 B^2, so the second never decides alone and is kept as a
// plain statement of the near-interpolation fallback. At the
// boundary the effect on the certificate is: the primal value and the
// (1 - theta)^2 term move by a relative 1e-8; each (A'r)_j carries an error
// of about gamma ||A_j|| (S + B) (the residual pass: gamma ||A_j|| ||r||),
// which moves the stationarity map by the same amount and the linear part
// of the gap by at most S gamma (S + B) <= gamma (S + B)^2 <= 1e-8 ||r||^2,
// at most 2e-8 of the primal value P >= ||r||^2 / 2. So the relative gap
// moves by at most about 2e-8 (in its own units, against a test at tol,
// 1e-6 by default), and the relative stationarity residual by the
// corresponding error of the map over 1 + ||x|| + ||r||. A point can change
// its pass/fail outcome only when its residual or gap lies within that band
// of tol. The estimate is conservative: on the benchmark designs (n = 500 to
// 20000, up to 1980 nonzero coefficients)
// the measured relative error of ||r||^2 against the residual pass was at
// most 7e-14 and at most 0.14 of e / ||r||^2. A stricter target of 1e-10 sent
// the last quarter of the path of the census design n = 5000, p = 2000 (e
// up to 1.4e-10 ||r||^2) back to the residual pass. SSNAL_GRAM_CERTIFICATE=0
// restores the residual pass at every point (comparison only).
struct LassoGramData {
  const MatrixXd* G = nullptr;
  const VectorXd* Atb = nullptr;
  double bb = 0.0;
};

inline bool lasso_gram_certificate_enabled() {
  const char* e = std::getenv("SSNAL_GRAM_CERTIFICATE");
  return !(e && std::atoi(e) == 0);
}

inline bool lasso_has_unpenalized(const VectorXd& pf) {
  for (int j = 0; j < pf.size(); ++j) if (pf(j) == 0.0) return true;
  return false;
}

// g = A'r and rss = ||r||^2 at x from the Gram data (r = A x - b on a design
// with n rows). Returns false, leaving g and rss unspecified, when the
// accuracy test above fails; the caller then forms r.
inline bool lasso_gram_residual(const LassoGramData& gd, const VectorXd& x, int n,
                                VectorXd& g, double& rss) {
  const MatrixXd& G = *gd.G;
  const VectorXd& c = *gd.Atb;
  const int p = x.size();
  if (G.rows() != p || G.cols() != p || c.size() != p || !(gd.bb >= 0.0)) return false;
  VectorXd Gx = VectorXd::Zero(p);
  double S = 0.0;
  int k = 0;
  for (int i = 0; i < p; ++i) {
    const double xi = x(i);
    if (xi == 0.0) continue;
    Gx.noalias() += G.col(i) * xi;
    S += std::abs(xi) * std::sqrt(std::max(G(i, i), 0.0));
    ++k;
  }
  rss = x.dot(Gx) - 2.0 * x.dot(c) + gd.bb;
  const double scale = S + std::sqrt(gd.bb);
  const double e = 2.0 * std::sqrt(static_cast<double>(n) + k) *
                   std::numeric_limits<double>::epsilon() * scale * scale;
  if (!std::isfinite(rss) || !(rss >= 1e-8 * gd.bb) || !(e <= 1e-8 * rss)) return false;
  g = Gx - c;
  return g.allFinite();
}

// lasso_duality_gap at x for a penalty with no unpenalized coordinate, from
// g = A'r and rss = ||r||^2 (the dual point is theta r, see above). The same
// arithmetic as lasso_duality_gap with xi0 = r, except that
// ||r - theta r||^2 is formed as (1 - theta)^2 ||r||^2.
inline LassoGap lasso_duality_gap_rss(const VectorXd& x, double rss, const VectorXd& g,
                                      double lam, const VectorXd& pf) {
  LassoGap out;
  if (!x.allFinite() || !std::isfinite(rss) || !g.allFinite() || !std::isfinite(lam)) return out;
  const int p = x.size();
  double theta = 1.0;
  for (int j = 0; j < p; ++j) {
    const double c = lasso_weight(pf, j);
    if (!(c > 0.0) || std::isinf(c)) continue;
    const double a = std::abs(g(j));
    if (a > lam * c) theta = std::min(theta, lam * c / a);
  }
  double pen = 0.0, lin = 0.0;
  for (int j = 0; j < p; ++j) if (x(j) != 0.0) {
    const double c = lasso_weight(pf, j);
    if (std::isinf(c)) return out;   // infeasible: an excluded coordinate is nonzero
    const double t = lam * c * std::abs(x(j));
    pen += t;
    lin += std::max(0.0, t + theta * x(j) * g(j));
  }
  out.primal = 0.5 * rss + pen;
  out.gap = 0.5 * (1.0 - theta) * (1.0 - theta) * rss + lin;
  out.relative = out.primal > 0.0 ? out.gap / out.primal
                 : (out.gap == 0.0 ? 0.0 : std::numeric_limits<double>::infinity());
  return out;
}

inline bool gaussian_reuse_enabled(const char* name) {
  const char* e = std::getenv(name);
  return !(e && e[0] == '0');
}

// Only retain two scalars per knot. A missing or failed check goes through
// the original certification and polish routine. Never reuse a reduced
// gradient, a neighboring knot, or a point changed during refinement.
struct GaussianChecks {
  VectorXd kkt, gap;
  void init(int nl) {
    gap = VectorXd::Constant(nl, std::numeric_limits<double>::infinity());
    kkt = gap;
  }
  bool passed(int j, double tol) const {
    return j >= 0 && j < gap.size() && kkt(j) <= tol && gap(j) <= tol;
  }
};


// Refine a lasso point by the active-set solver of face_solver.h, started
// from the solver's point. The objective does not increase. Returns false (x
// unchanged) when a cross-product matrix is numerically singular or the
// support would exceed n (the restricted solution is then not unique). When
// rounding ends the descent, x is the lower point reached and the caller
// judges it by its certificate. `cache` keeps the factor between calls on one
// design. `gram` is A'A when the engine formed it.
struct LassoPolishWork {
  WorkMatrix aj;          // block of lasso_support_cg, kept over a path (work_buffer.h)
};
// Counts of the factor updates (read by the GLM certificate and the tests).
struct LassoPolishCounts { double repaired = 0, rebuilt = 0; };
inline LassoPolishCounts& lasso_polish_counts() { thread_local LassoPolishCounts c; return c; }
inline double& lasso_polish_sparse_gram_count() { thread_local double c = 0; return c; }

template <typename Design>
bool lasso_active_set_polish(const Design& A, const VectorXd& b, double lam,
                             const VectorXd& pf, VectorXd& x,
                             const MatrixXd* gram = nullptr, FaceCache* cache = nullptr) {
  const int n = A.rows(), p = A.cols();
  if (!(lam >= 0.0)) return false;
  FaceRows rows;
  rows.p = p;
  rows.coord.resize(p);
  for (int j = 0; j < p; ++j) {
    const double c = lasso_weight(pf, j);
    rows.coord(j) = std::isinf(c) ? c : lam * c;
  }
  FaceDesignOf<Design> model(design_view(A), b);
  model.gram = gram;
  FaceOptions opt;
  opt.max_systems = 100 + 2 * std::min(n, p);
  opt.max_components = n;
  FaceCache local;
  FaceCache& fc = cache ? *cache : local;
  const long built = fc.built, repaired = fc.repaired, sparse = fc.sparse_grams;
  FaceResult out;
  const bool ok = face_solve(model, rows, fc, x, opt, out) || out.stalled;
  lasso_polish_counts().repaired += fc.repaired - repaired;
  lasso_polish_counts().rebuilt += fc.built - built;
  lasso_polish_sparse_gram_count() += fc.sparse_grams - sparse;
  if (!ok || !out.x.allFinite()) return false;
  x = std::move(out.x);
  return true;
}

// Certificate of one Gaussian lasso point, polishing it when the solver's
// point passes the stationarity residual but fails the gap test. The polished
// point replaces the solver's only when it is certified, or when it is not
// but lowers both the objective and the gap. On return x, kkt, relative_gap
// and rss (= ||A x - b||^2) describe the kept point, and r is A x - b at it,
// or empty when the point was evaluated from the Gram data (via_gram).
struct LassoPointCertificate {
  double kkt = std::numeric_limits<double>::infinity();
  double relative_gap = std::numeric_limits<double>::infinity();
  double primal = std::numeric_limits<double>::infinity();
  double rss = std::numeric_limits<double>::quiet_NaN();
  bool polished = false;
  bool via_gram = false;
};

// Cheap first attempt when the engine's Gram is available: conjugate
// gradients on the signed quadratic of the solver's support,
//   G_JJ e = rho,  rho = -(g_J + lambda c_J o sign(x_J)),  z = x_J + e,
// warm-started at the solver's point. When the support and signs are already
// right (the usual case on well-conditioned designs, where only the gap test
// failed) this reaches the same point as the active-set polish at O(k^2) per
// iteration instead of a k^3 / 3 Cholesky factorization. It stops when
// ||rho_cg|| ||z|| <= 0.1 tol P(x), a Cauchy-Schwarz bound on the active part
// sum_J |z_j| |g_j + lambda c_j sign(z_j)| of the gap, or after 50 iterations.
// Returns false when a sign changes or the iteration does not reach the bound;
// the caller then runs the active-set polish, so this never decides a result.
inline bool lasso_support_cg(const MatrixXd& gram, const VectorXd& x, const VectorXd& g,
                             double lam, const VectorXd& pf, double target, VectorXd& z,
                             WorkMatrix* gjj = nullptr) {
  std::vector<int> J;
  for (int j = 0; j < x.size(); ++j) if (x(j) != 0.0) J.push_back(j);
  const int k = J.size();
  if (k == 0) return false;
  // G_JJ in the caller's path-level buffer when given.
  WorkMatrix gjj_local;
  Eigen::Map<MatrixXd> G = (gjj ? *gjj : gjj_local).square(k, x.size());
  for (int c = 0; c < k; ++c) for (int r2 = 0; r2 < k; ++r2) G(r2, c) = gram(J[r2], J[c]);
  VectorXd xJ(k), rho(k);
  for (int c = 0; c < k; ++c) {
    const int j = J[c];
    xJ(c) = x(j);
    rho(c) = -(g(j) + lam * lasso_weight(pf, j) * (x(j) > 0.0 ? 1.0 : -1.0));
  }
  VectorXd e = VectorXd::Zero(k), dir = rho;
  double rr = rho.squaredNorm();
  bool reached = false;
  for (int it = 0; it < 50; ++it) {
    if (std::sqrt(rr) * (xJ + e).norm() <= target) { reached = true; break; }
    const VectorXd Gd = G * dir;
    const double dGd = dir.dot(Gd);
    if (!(dGd > 0.0)) return false;
    const double alpha = rr / dGd;
    e += alpha * dir; rho -= alpha * Gd;
    const double rr_new = rho.squaredNorm();
    dir = rho + (rr_new / rr) * dir; rr = rr_new;
  }
  if (!reached && !(std::sqrt(rr) * (xJ + e).norm() <= target)) return false;
  z = x;
  for (int c = 0; c < k; ++c) {
    const double v = xJ(c) + e(c);
    if (lasso_weight(pf, J[c]) != 0.0 && !(v * xJ(c) > 0.0)) return false;   // sign change
    z(J[c]) = v;
  }
  return z.allFinite();
}

template <typename Design, typename Penalty>
LassoPointCertificate lasso_certify_point(const Design& A, const VectorXd& b, double lam,
                                          const Penalty& pen, double tol, VectorXd& x,
                                          VectorXd& r, bool allow_polish = true,
                                          const MatrixXd* gram = nullptr,
                                          bool* try_cg = nullptr,
                                          FaceCache* cache = nullptr,
                                          const LassoGramData* gd = nullptr,
                                          LassoPolishWork* work = nullptr) {
  LassoPointCertificate out;
  // Gram evaluation (see LassoGramData above) when the caller passed the
  // Gram data and no coordinate is unpenalized. The caller reads the switch
  // (lasso_gram_certificate_enabled) on the main thread and passes no Gram
  // data when it is off, so CV worker threads read no environment here.
  const bool gram_eval = gd && gd->G && gd->Atb && !lasso_has_unpenalized(pen.pf);
  // Stationarity residual, gap and ||r||^2 at z; rz is A z - b, or empty
  // when z was evaluated from the Gram data.
  auto evaluate = [&](const VectorXd& z, VectorXd& rz, VectorXd& gz, double& kz,
                      LassoGap& gpz, double& rssz) -> bool {
    if (gram_eval && lasso_gram_residual(*gd, z, (int)A.rows(), gz, rssz)) {
      rz.resize(0);
      kz = pen.kkt_residual_rnorm(z, gz, std::sqrt(rssz), lam);
      gpz = lasso_duality_gap_rss(z, rssz, gz, lam, pen.pf);
      return true;
    }
    rz = support_times(A, z) - b;
    gz = A.transpose() * rz;
    rssz = rz.squaredNorm();
    kz = pen.kkt_residual_pre(z, gz, rz, lam);
    gpz = lasso_duality_gap(A, z, rz, gz, lam, pen.pf);
    return false;
  };
  VectorXd g;
  LassoGap gp;
  out.via_gram = evaluate(x, r, g, out.kkt, gp, out.rss);
  out.relative_gap = gp.relative; out.primal = gp.primal;
  const bool pass = out.kkt <= tol && out.relative_gap <= tol;
  // Only points whose stationarity residual passed are refined: a point the
  // solver left above tol (for example under a user's iteration budget) is
  // reported as the solver returned it.
  if (pass || !allow_polish || !(out.kkt <= tol)) return out;
  // The polish runs after the path's points, outside them, and extracts
  // k x k blocks and n x k column copies per point (alloc_release.h).
  AllocatorReleaseOnExit release_on_exit;
  VectorXd xp = x, rp, gpv;
  double kkt_p = std::numeric_limits<double>::infinity(), rss_p = out.rss;
  LassoGap gpp;
  bool pass_p = false, via_p = false;
  // Along a path the conditioning of the support worsens as lambda falls, so
  // once the CG attempt fails at one point the caller's flag skips it later.
  if (gram && (!try_cg || *try_cg)) {
    // G_JJ of the CG attempt is stored in the polish's column buffer: the
    // active-set polish below, which needs that buffer, starts only after
    // the attempt, so one block is live instead of two.
    if (lasso_support_cg(*gram, x, g, lam, pen.pf, 0.1 * tol * gp.primal, xp,
                         work ? &work->aj : nullptr)) {
      via_p = evaluate(xp, rp, gpv, kkt_p, gpp, rss_p);
      pass_p = kkt_p <= tol && gpp.relative <= tol;
    }
    if (!pass_p && try_cg) *try_cg = false;
  }
  if (!pass_p) {
    xp = x;
    if (!lasso_active_set_polish(A, b, lam, pen.pf, xp, gram, cache)) return out;
    via_p = evaluate(xp, rp, gpv, kkt_p, gpp, rss_p);
    pass_p = kkt_p <= tol && gpp.relative <= tol;
  }
  if (pass_p || (gpp.primal < gp.primal && gpp.gap < gp.gap)) {
    x = xp; r = rp;
    out.kkt = kkt_p; out.relative_gap = gpp.relative; out.primal = gpp.primal;
    out.rss = rss_p; out.via_gram = via_p;
    out.polished = true;
  }
  return out;
}

}  // namespace sparsenal
#endif
