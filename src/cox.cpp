// [[Rcpp::depends(RcppEigen)]]
// Cox proportional hazards (family = "cox"): Breslow or Efron ties, case
// weights, offsets and strata; lasso and MCP paths on a dense design by the
// linear-predictor driver eta_solve_one (inst/include/eta_solve.h) with the
// exact Hessian factor (inst/include/cox_loss.h). Group lasso and sparse group lasso paths run
// through the same path runner and driver with the penalty EtaSglPenalty
// (block coordinate descent subproblems), group strong-rule screening and the
// model duality gap eta_model_gap. TWIN (twin.b from R, the twin.a
// variant only internally, R refuses it) runs through the same runner and
// driver with TwinPenalty: exact
// coordinate descent subproblems (TWIN's scalar coordinate minimizer), the
// curvature-consistent stationarity map with the exact Cox coordinate
// curvatures, TWIN zero thresholds for screening and violator checks, the
// path head from true-loss zero thresholds (as the GLM TWIN paths), and the
// local model gap eta_model_gap. Group MCP runs through the same
// runner and driver with EtaGroupMcpPenalty: the exact nonconvex block
// coordinate descent of the GLM group MCP as the subproblem solver, a
// proximal gradient step after a failed line search, the group screening and
// violator tests of the sparse group lasso, and the local model gap of
// COEF_GROUPMCP. Every penalty takes Newton steps on the true objective over
// the support between the subproblems (inst/include/eta_support_newton.h).
// Lasso, MCP and TWIN paths are computed first by the active-set Newton solver
// of inst/include/cox_active_newton.h, and the group penalties by the group
// Newton solver of inst/include/glm_group_newton.h (group MCP: unless n > 3 p).
// The driver takes the points that these do not finish.
#define SPARSENAL_DEFINE_ETA
#include "apple_products.h"
#include "sparsenal_types.h"
#include "eta_solve.h"
#include "cox_loss.h"
#include "cox_active_newton.h"
#include "glm_group_newton.h"
#include "path_stop.h"
#include "penalty_lasso.h"
#include "penalty_mcp.h"
#include "penalty_twin.h"
#include <Rcpp.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <vector>

using namespace sparsenal;

namespace {

VectorXd unsort(const VectorXd& v, const std::vector<int>& ord) {
  VectorXd out(v.size());
  for (int k = 0; k < (int)ord.size(); ++k) out(ord[k]) = v(k);
  return out;
}
VectorXd sortv(const VectorXd& v, const std::vector<int>& ord) {
  VectorXd out(v.size());
  for (int k = 0; k < (int)ord.size(); ++k) out(k) = v(ord[k]);
  return out;
}
MatrixXd sort_rows(const MatrixXd& X, const std::vector<int>& ord) {
  MatrixXd out(X.rows(), X.cols());
  for (int j = 0; j < X.cols(); ++j)
    for (int k = 0; k < (int)ord.size(); ++k) out(k, j) = X(ord[k], j);
  return out;
}
// The standardized design in the loss's sorted order, formed in one pass from
// the user's matrix X (n_x x p_x, R storage, not copied): rows `rows`
// (0-based; empty for all), columns `keep` (0-based), each column centered and
// scaled with the weights w (one per used row) by the arithmetic of
// dense_standardize_cpp (src/utilities.cpp, weighted branch), so the
// entries equal those of standardize_inputs(x[rows, keep], ., standardize, w)
// to the last bit, then permuted to the sorted order `ord`. Replaces the R
// copies x[, keep], its standardized copy and the C++ copy of that.
MatrixXd cox_sorted_design(SEXP X, const Eigen::VectorXi& keep, const Eigen::VectorXi& rows,
                           const VectorXd& w, bool standardize, const std::vector<int>& ord,
                           VectorXd& center, VectorXd& scale) {
  if (!Rf_isReal(X) || !Rf_isMatrix(X)) Rcpp::stop("cox: x must be a double matrix");
  const R_xlen_t nx = Rf_nrows(X);
  const bool sub = rows.size() > 0;
  const int n = sub ? (int)rows.size() : (int)nx, p = (int)keep.size();
  if ((int)w.size() != n || (int)ord.size() != n) Rcpp::stop("cox: row count mismatch");
  long double swl = 0.0;
  for (int i = 0; i < n; ++i) swl += w(i);
  const double sw = (double)swl;
  const double* x = REAL(X);
  for (int i = 0; i < (sub ? n : 0); ++i)
    if (rows(i) < 0 || rows(i) >= nx) Rcpp::stop("cox: row index out of range");
  MatrixXd As(n, p);
  center.resize(p); scale.resize(p);
  std::vector<double> buf(n);
  for (int j = 0; j < p; ++j) {
    if (keep(j) < 0 || keep(j) >= Rf_ncols(X)) Rcpp::stop("cox: column index out of range");
    const double* xj = x + (R_xlen_t)keep(j) * nx;
    if (sub) { for (int i = 0; i < n; ++i) buf[i] = xj[rows(i)]; xj = buf.data(); }
    long double s = 0.0;
    for (int i = 0; i < n; ++i) { const double t = w(i) * xj[i]; s += t; }
    const double c = (double)s / sw;
    double sc = 1.0;
    if (standardize) {
      long double q = 0.0;
      for (int i = 0; i < n; ++i) {
        const double d = xj[i] - c;
        const double d2 = d * d;
        const double t = w(i) * d2;
        q += t;
      }
      sc = std::sqrt((double)q / sw);
      if (sc == 0.0) sc = 1.0;
    }
    center(j) = c; scale(j) = sc;
    double* oj = As.col(j).data();
    for (int k = 0; k < n; ++k) oj[k] = (xj[ord[k]] - c) / sc;
  }
  return As;
}

// An evaluation of the loss failed (only for a non-finite linear predictor,
// since the risk-set sums are held relative to their suffix maxima): stop
// with an R error instead of reading an empty gradient.
[[noreturn]] void cox_eval_fail(const char* where) {
  Rcpp::stop("family = 'cox': the partial likelihood could not be evaluated at %s (non-finite linear predictor)", where);
}

// MCP penalty value with per-coordinate factors (penalty_mcp.h convention).
template <class P> VectorXd sub_pf(const P& pen, const std::vector<int>& W) {
  if (!pen.pf.size()) return VectorXd();
  VectorXd out((int)W.size());
  for (int c = 0; c < (int)W.size(); ++c) out(c) = pen.pf(W[c]);
  return out;
}

// LLA weights of the convex majorant at x (coef_certificate.h): lasso
// c_j = lambda pf_j; MCP c_j = max(0, lambda pf_j - |x_j| / gamma).
VectorXd majorant_weights(int pen_code, double lambda, double gamma, const VectorXd& pf,
                          const VectorXd& x) {
  const int p = x.size();
  VectorXd c(p);
  for (int j = 0; j < p; ++j) {
    const double lj = lambda * (pf.size() ? pf(j) : 1.0);
    c(j) = pen_code == 0 ? lj : std::max(0.0, lj - std::abs(x(j)) / gamma);
  }
  return c;
}

// Group KKT excess of the sparse group lasso at the threshold t:
// ||S(g_G, alpha t)||_2 - (1 - alpha) w_G t, with S the soft threshold. A
// group at zero is optimal at lambda = t exactly when it is <= 0 (for
// alpha = 1 and a single coordinate: |g_j| <= t, the lasso condition).
double sgl_group_excess(const VectorXd& g, const std::vector<int>& idx, double alpha, double wg,
                        double t) {
  double s2 = 0.0;
  for (int j : idx) {
    const double a = std::abs(g(j)) - alpha * t;
    if (a > 0.0) s2 += a * a;
  }
  return std::sqrt(s2) - (1.0 - alpha) * wg * t;
}

// The smallest lambda at which a zero group is optimal for the gradient g_G
// (sgl_block_lambda_max in R/penalty-overlap.R, the same arithmetic):
// max_j |g_j| for alpha = 1, ||g_G|| / w_G for alpha = 0, and otherwise the
// root of the group KKT excess by bisection.
double sgl_block_lambda_max(const VectorXd& g, const std::vector<int>& idx, double wg,
                            double alpha) {
  double amax = 0.0, s2 = 0.0;
  for (int j : idx) { amax = std::max(amax, std::abs(g(j))); s2 += g(j) * g(j); }
  if (alpha >= 1.0) return amax;
  if (alpha <= 0.0) return wg > 0.0 ? std::sqrt(s2) / wg : (s2 > 0.0 ? std::numeric_limits<double>::infinity() : 0.0);
  double lo = 0.0, hi = amax / alpha;
  if (sgl_group_excess(g, idx, alpha, wg, hi) > 0.0) hi *= 2.0;
  for (int it = 0; it < 100; ++it) {
    const double mid = 0.5 * (lo + hi);
    if (sgl_group_excess(g, idx, alpha, wg, mid) > 0.0) lo = mid; else hi = mid;
    if (hi - lo < 1e-12 * (1.0 + hi)) break;
  }
  return hi;   // the upper end: zero is optimal there
}

// TWIN zero threshold. For the scalar problem
// min_b 1/2 (b - z)^2 + t rho(|b|) (TwinPenalty::prox_scalar), b = 0 is a
// global minimizer exactly when 1/2 b^2 - z b + t rho(b) >= 0 for every b > 0,
// i.e. z <= T(t) = inf_{b > 0} [b / 2 + t rho(b) / b]. h(b) = b/2 + t rho(b)/b
// is evaluated with the penalty's own rho at the candidates that hold the
// infimum on each piece of the shape:
//   rising parabola rho = 2b/tau - b^2/tau^2 (both shapes): h is linear in b,
//     so the infimum is at b -> 0+ (value 2t/tau) or at the piece's end;
//   twin.b, 1.5 tau <= b <= 2 tau: h' = 0 at b^2 (1/2 + t/tau^2) = 9t/2,
//     clipped to the piece; twin.b plateau b > 2 tau: b = max(2 tau, sqrt(t));
//   twin.a tail b > 4 tau/3 (rho = d_a/b): b = max(4 tau/3, (4 t d_a)^(1/3)).
// T(t) is nondecreasing in t (h is, for each b). The coordinate j of a Cox
// TWIN fit at x_j = 0 is stationary in the curvature-consistent map at
// lambda when |g_j| <= d_j T(lambda pf_j / d_j); the path's strong rule uses
// this threshold, the violator checks the prox itself.
double twin_zero_T(const TwinPenalty& pen, double t) {
  if (!(t > 0.0)) return 0.0;
  const double tau = pen.tau;
  auto h = [&](double b) { return 0.5 * b + t * pen.rho(b) / b; };
  double T = 2.0 * t / tau;
  if (pen.variant == 1) {
    T = std::min(T, h(1.5 * tau));
    T = std::min(T, h(2.0 * tau));
    const double b2 = std::sqrt(4.5 * t / (0.5 + t / (tau * tau)));
    T = std::min(T, h(std::min(std::max(b2, 1.5 * tau), 2.0 * tau)));
    T = std::min(T, h(std::max(2.0 * tau, std::sqrt(t))));
  } else {
    const double ma = pen.m_a();
    T = std::min(T, h(ma));
    T = std::min(T, h(std::max(ma, std::cbrt(4.0 * t * pen.d_a()))));
  }
  return T;
}
// The threshold on |g_j| in gradient units: d_j T(lambda pf_j / d_j), with
// d_j <= 0 read as 1 (the convention of stationarity_map_curvature).
double twin_grad_threshold(const TwinPenalty& pen, double lam, double f, double d) {
  const double dj = d > 0.0 ? d : 1.0;
  return dj * twin_zero_T(pen, lam * f / dj);
}
// Whether x_j = 0 fails the curvature-consistent map at lambda (with the
// lasso's slack 1 + 1e-9 on lambda): the scalar prox is nonzero.
bool twin_zero_violates(const TwinPenalty& pen, double gj, double lam, double f, double d) {
  const double dj = d > 0.0 ? d : 1.0;
  return pen.prox_scalar(std::abs(gj) / dj, lam * f * (1.0 + 1e-9) / dj) != 0.0;
}

// Lower bound of the loss along one coordinate, phi(t) = L(eta + t s A_j) for
// t >= 0 and a sign s, from its value v, slope m and curvature d at a few
// points c. The second derivative of phi is a weighted sum of variances of the
// entries of A_j over the risk sets, and the third derivative is at most the
// range M of these entries times the second. Hence phi''(t) >= d exp(-M |t - c|)
// and
//   phi(t) >= v + m (t - c) + d psi(M |t - c|) / M^2,  psi(u) = exp(-u) + u - 1.
// raises() uses the largest of these bounds to show that
//   phi(t) - phi(0) + level rho(t) >= -eps  for 0 <= t <= hi,
// and evaluates phi where the bound is lowest while this is not shown. On an
// interval of the grid, phi is at least the larger of the two tangents of the
// bound at the ends, and rho is at least its smaller end value, because rho
// rises, falls and is then flat (on the first interval, where rho is concave,
// it is at least its chord).
class CoxLineBound {
 public:
  CoxLineBound(const MatrixXd& As_, const CoxLoss& loss, const VectorXd& eta_, const TwinPenalty& pen_, double hi)
      : As(As_), lc(loss), eta(eta_), pen(pen_), L0(loss.value(eta_)) {
    const double lo = pen.tau / 50.0;
    for (int i = 0; i < G; ++i) { t[i + 1] = lo * std::pow(hi / lo, i / (G - 1.0)); rh[i + 1] = pen.rho(t[i + 1]); }
  }
  bool raises(int j, double g, double d, double level, double eps, int evals) {
    const auto a = As.col(j);
    const double M = a.maxCoeff() - a.minCoeff(), s = g > 0.0 ? -1.0 : 1.0;
    if (!(M > 0.0) || !std::isfinite(L0)) return false;
    at = {0.0}; v = {0.0}; m = {-std::abs(g)}; dd = {std::max(0.0, d)};
    for (int k = 0; ; ++k) {
      double worst = std::numeric_limits<double>::infinity(), where = 0.0, f0 = 0.0, s0 = 0.0;
      for (int i = 0; i <= G; ++i) {
        double f = -std::numeric_limits<double>::infinity(), sl = 0.0;
        for (size_t c = 0; c < at.size(); ++c) {
          const double u = M * std::abs(t[i] - at[c]), e = std::exp(-u), side = t[i] >= at[c] ? 1.0 : -1.0;
          const double b = v[c] + m[c] * (t[i] - at[c]) + dd[c] * (e + u - 1.0) / (M * M);
          if (b > f) { f = b; sl = m[c] + side * dd[c] * (1.0 - e) / M; }
        }
        if (i > 0) {
          const double w = t[i] - t[i - 1];
          double h;
          if (i == 1) {             // phi above its tangent at 0, rho above its chord
            h = s0 * w + level * rh[1] >= 0.0 ? 0.0 : s0 * w + level * rh[1];
          } else {
            // minimum of the larger tangent over the interval
            double low = std::min(f0, f);
            if (s0 < 0.0 && sl > 0.0) low = std::min(low, f0 + s0 * std::min(w, std::max(0.0, (f0 - f + sl * w) / (sl - s0))));
            h = low + level * std::min(rh[i - 1], rh[i]);
          }
          if (h < worst) { worst = h; where = i == 1 ? t[1] : 0.5 * (t[i - 1] + t[i]); }
        }
        f0 = f; s0 = sl;
      }
      if (worst >= -eps) return true;
      if (k >= evals || !lc.eval(eta + (s * where) * a, ev)) return false;
      const double value = ev.value - L0;
      if (value + level * pen.rho(where) < -eps) return false;
      at.push_back(where); v.push_back(value); m.push_back(s * a.dot(ev.grad));
      dd.push_back(std::max(0.0, lc.coordinate_curvature(eta + (s * where) * a, a)(0)));
    }
  }
  const double& base() const { return L0; }

 private:
  static constexpr int G = 120;
  const MatrixXd& As;
  CoxLoss lc;
  VectorXd eta;
  const TwinPenalty pen;
  double L0;
  CoxEval ev;
  double t[G + 1] = {0.0}, rh[G + 1] = {0.0};
  std::vector<double> at, v, m, dd;
};

// Path head of a Cox TWIN fit from true-loss zero thresholds (the
// rule of the GLM TWIN paths, src/utilities.cpp): zero is coordinate-
// wise optimal for column j at lambda exactly when L(eta0) <= L(eta0 + b A_j)
// + lambda pf_j rho(|b|) for every b != 0, so lambda_j = sup_b [L(eta0) -
// L(eta0 + b A_j)] / rho(|b|) / pf_j and the head is max_j lambda_j (eta0 the
// head linear predictor). The supremum is searched as in the GLM code (120
// log-spaced |b| in [1e-3 tau, max(5, 30 tau)], then golden-section search
// around the best grid point). Only the sign b g_j < 0 can have a positive
// ratio, because L is convex. The columns are visited by decreasing value of
// their quadratic model, and the search is skipped for a column when the bounds
// of CoxLineBound show that its threshold is at most the largest one so far.
double cox_twin_lambda_max(const MatrixXd& As, const CoxLoss& loss, const VectorXd& eta0,
                           const VectorXd& g0, const VectorXd& d0, const TwinPenalty& pen,
                           const VectorXd& pf) {
  const int p = As.cols();
  const double inf = std::numeric_limits<double>::infinity();
  const double L0 = loss.value(eta0);
  const double bmin = 1e-3 * pen.tau, bmax = std::max(5.0, 30.0 * pen.tau);
  std::vector<std::pair<double, int>> ub;
  for (int j = 0; j < p; ++j) {
    const double f = pf.size() ? pf(j) : 1.0;
    if (!(f > 0.0) || g0(j) == 0.0) continue;
    double u = 0.0;
    for (int k = 0; k < 40; ++k) {
      const double b = bmin * std::pow(bmax / bmin, k / 39.0), r = pen.rho(b);
      if (r > 0.0) u = std::max(u, b * (std::abs(g0(j)) - 0.5 * d0(j) * b) / r);
    }
    ub.push_back({u / f, j});
  }
  std::sort(ub.begin(), ub.end(), [](const std::pair<double, int>& a, const std::pair<double, int>& b) {
    return a.first > b.first || (a.first == b.first && a.second < b.second);
  });
  CoxLineBound bound(As, loss, eta0, pen, 1.2 * bmax);
  const int G = 120;
  double best_all = 0.0;
  for (const auto& c : ub) {
    const int j = c.second;
    const double f = pf.size() ? pf(j) : 1.0;
    if (best_all > 0.0 && bound.raises(j, g0(j), d0(j), best_all * f, 0.0, 8)) continue;
    const double s = g0(j) > 0.0 ? -1.0 : 1.0;
    auto ratio = [&](double b) -> double {
      const double r = pen.rho(b);
      if (!(r > 0.0)) return -inf;
      const double v = loss.value(eta0 + (s * b) * As.col(j));
      return std::isfinite(v) ? (L0 - v) / r : -inf;
    };
    double best = 0.0, best_lb = std::log(bmin);
    for (int k = 0; k < G; ++k) {
      const double lb = std::log(bmin) + (std::log(bmax) - std::log(bmin)) * k / (G - 1.0);
      const double r = ratio(std::exp(lb));
      if (r > best) { best = r; best_lb = lb; }
    }
    const double hh = (std::log(bmax) - std::log(bmin)) / (G - 1.0);
    double lo = best_lb - hh, hi = best_lb + hh;
    const double gr = 0.5 * (std::sqrt(5.0) - 1.0);
    double c1 = hi - gr * (hi - lo), c2 = lo + gr * (hi - lo);
    double f1 = ratio(std::exp(c1)), f2 = ratio(std::exp(c2));
    for (int it = 0; it < 40; ++it) {
      if (f1 > f2) { hi = c2; c2 = c1; f2 = f1; c1 = hi - gr * (hi - lo); f1 = ratio(std::exp(c1)); }
      else { lo = c1; c1 = c2; f1 = f2; c2 = lo + gr * (hi - lo); f2 = ratio(std::exp(c2)); }
    }
    best_all = std::max(best_all, std::max({best, f1, f2, 0.0}) / f);
  }
  return best_all;
}

// True-loss certificate of a Cox TWIN point (the twin_certificate
// of the GLM TWIN path, coordinate_paths.h, without the intercept). The
// curvature-consistent map km judges a jump by the quadratic model of the
// loss with curvature d_j at x; the Cox loss along a coordinate is not
// quadratic, so the model can predict a profitable jump that the true loss
// does not deliver (measured: the head point of wide paths, at which zero is
// coordinate-wise optimal on the true loss by the construction of lambda_max,
// had km = 0.16 to 0.21). When km fails and the first-order residual fo
// (g_j + lambda pf_j rho'(|x_j|) sign(x_j) on the support, the excess of
// |g_j| over lambda pf_j rho'(0+) off it) passes, every coordinate the model
// flags is searched on the true objective (the model's jump target and a
// 201-point grid on [-B, B], B = max(3 |x_j|, 6 tau, 2 |target|, 1)); if no
// single-coordinate move lowers it, fo is returned, otherwise km (and *moves
// is set: the point is first-order stationary, but a jump lowers F). Only const
// evaluations of the loss (value), so no frozen curvature is touched.
double cox_twin_true_certificate(const MatrixXd& As, const CoxLoss& loss, const VectorXd& offs,
                                 const VectorXd& x, const VectorXd& g, const VectorXd& d,
                                 double lam, const TwinPenalty& pen, double km, double tol,
                                 bool* moves = nullptr) {
  if (moves) *moves = false;
  if (km <= tol || !std::isfinite(km) || d.size() != x.size()) return km;
  const int p = x.size();
  VectorXd r(p);
  for (int k = 0; k < p; ++k) {
    const double lk = lam * pen.fac(k);
    if (x(k) != 0.0) r(k) = g(k) + lk * pen.rho_prime(std::abs(x(k))) * (x(k) > 0.0 ? 1.0 : -1.0);
    else r(k) = std::max(std::abs(g(k)) - lk * pen.rho_prime(0.0), 0.0);
  }
  const double fo = r.norm() / (1.0 + x.norm() + g.norm());
  if (!(fo <= tol)) return km;
  const VectorXd eta = As * x + offs;
  const double pen0 = pen.value(x, lam);
  const double F0 = loss.value(eta) + pen0;
  if (!std::isfinite(F0)) return km;
  std::unique_ptr<CoxLineBound> bound;
  for (int k = 0; k < p; ++k) {
    const double dk = d(k) > 0.0 ? d(k) : 1.0;
    const double f = pen.fac(k);
    const double jt = pen.prox_scalar(x(k) - g(k) / dk, lam * f / dk);
    if (std::abs(jt - x(k)) <= 1e-12 * (1.0 + std::abs(x(k)))) continue;   // not flagged
    const double B = std::max({3.0 * std::abs(x(k)), 6.0 * pen.tau, 2.0 * std::abs(jt), 1.0});
    const double rk = pen.rho(std::abs(x(k)));
    // at zero, bounds of the loss can show that no move lowers the objective
    if (x(k) == 0.0) {
      if (!bound) bound.reset(new CoxLineBound(As, loss, eta, pen, std::max(1.0, 12.0 * pen.tau)));
      if (B <= std::max(1.0, 12.0 * pen.tau) && bound->raises(k, g(k), d(k), lam * f, 1e-12 * (1.0 + std::abs(F0)), 8)) continue;
    }
    auto improves = [&](double b) {
      const double Fb = loss.value(eta + (b - x(k)) * As.col(k)) + pen0 + lam * f * (pen.rho(std::abs(b)) - rk);
      return Fb < F0 - 1e-12 * (1.0 + std::abs(F0));
    };
    if (improves(0.0) || improves(jt)) { if (moves) *moves = true; return km; }
    for (int i = 0; i <= 200; ++i) if (improves(-B + 2.0 * B * i / 200.0)) { if (moves) *moves = true; return km; }
  }
  return fo;
}

// Curvature floor of the TWIN quadratic pieces of the local model, Cox only. Past
// tau the model replaces mu rho(|u|)
// by mu [rho(t0) + rho'(t0)(|u| - t0) + kappa / 2 (u - u0)^2] with kappa the
// sharp majorization constant (coef_local_model); just past the peak rho lies
// below its tangent everywhere, the sharp constant is at its floor (about
// 1e-12 / tau^2), and the dual term ||q' + theta g||^2 / (2 kappa) divides a
// rounding-level mismatch by it (measured: a stationary point with residual
// 3e-13 and local gap 1e-5 at |x_j| = tau + 1.2e-5, n 1000, p 100). Any larger
// kappa is still a majorant, so kappa is raised to at least 1e-3 mu / tau^2
// (mu = lambda pf_j); the GLM model (shared code) is unchanged.
// SPARSENAL_NO_COX_TWIN_KFLOOR=1 switches it off.
inline bool cox_twin_kfloor_env() {
  const char* e = std::getenv("SPARSENAL_NO_COX_TWIN_KFLOOR");
  return !(e && std::atoi(e) == 1);
}
void cox_twin_kappa_floor(CoefLocalModel& M, const CoefPenaltySpec& S, double lam) {
  if (!cox_twin_kfloor_env()) return;
  for (int gi = 0; gi < S.ngroups(); ++gi) {
    if (!M.quad[gi]) continue;
    const double mu = lam * S.fac(S.groups[gi][0]);
    M.kappa(gi) = std::max(M.kappa(gi), 1e-3 * mu / (S.tau * S.tau));
  }
}

// Quadratic model pieces just below tau, Cox only. For 0 < t0 = |x_j| <= tau the
// local model uses the tangent line
// of rho at t0, an l1 weight c_j = mu rho'(t0) that tends to 0 as t0 -> tau;
// the dual scaling theta = c_j / |g_j| then turns a rounding-level residual
// into a gap of order 1e-6 (measured: n 1000, p 300, 159 events, 13 of the
// last 15 path points stationary at residual 5.6e-13 with gaps 1.2e-6 to
// 6.2e-5 while one coefficient approached tau from below). For t0 in
// [(1 - 0.02) tau, tau] this function uses instead the quadratic piece of the
// past-tau branch, mu [rho(t0) + rho'(t0) s (u - u0) + kappa / 2 (u - u0)^2]
// with s = sign(u0), valid for every real u when
//   kappa >= sup_{t >= 0, t != t0} 2 (rho(t) - rho(t0) - rho'(t0)(t - t0)) / (t - t0)^2
// (u on the side of u0, twin_kappa_majorant: the exact supremum, inflated) and
//   kappa >= 2 (1 - rho(t0)) / t0^2 + 2 rho'(t0) / t0
// (u on the other side, u = -s t: there rho(|u|) - rho(t0) + rho'(t0)(t + t0)
// <= (1 - rho(t0)) + rho'(t0)(t + t0) since rho <= 1, and division by
// (t + t0)^2 >= t0^2 gives the bound, as both terms are nonnegative). The
// kappa floor of cox_twin_kappa_floor applies afterwards. The model touches F
// at x and has the same subdifferential there, so G = 0 still holds exactly at
// first-order stationary points. SPARSENAL_NO_COX_TWIN_BAND=1 switches it off.
inline bool cox_twin_band_env() {
  const char* e = std::getenv("SPARSENAL_NO_COX_TWIN_BAND");
  return !(e && std::atoi(e) == 1);
}
void cox_twin_band_quad(CoefLocalModel& M, const CoefPenaltySpec& S, const VectorXd& x, double lam) {
  if (!cox_twin_band_env() || S.kind != COEF_TWIN) return;
  const TwinPenalty pen{S.variant, S.tau};
  const double tau = S.tau;
  const double kmax = S.variant == 0 ? 1.0 / (tau * tau) : 2.0 / (tau * tau);
  for (int gi = 0; gi < S.ngroups(); ++gi) {
    if (M.quad[gi]) continue;
    const int j = S.groups[gi][0];
    const double t0 = std::abs(x(j)), mu = lam * S.fac(j);
    if (!(mu > 0.0) || !(t0 >= 0.98 * tau) || !(t0 <= tau)) continue;
    const double kpos = twin_kappa_majorant(pen, tau, kmax, t0);
    const double kneg = 2.0 * (1.0 - pen.rho(t0)) / (t0 * t0) + 2.0 * pen.rho_prime(t0) / t0;
    M.quad[gi] = 1; M.c1(j) = 0.0; M.unpen[j] = 0;
    M.kappa(gi) = mu * std::max(kpos, kneg);
    M.dlin(j) = mu * pen.rho_prime(t0) * (x(j) > 0.0 ? 1.0 : -1.0);
  }
}

// Activation search of a certified Cox TWIN point. The curvature-consistent map
// keeps x_j = 0 when the quadratic
// model with curvature d_j says no jump pays; along a coordinate the Cox loss
// can fall below that model (its curvature decreases with b), so a zero
// coordinate whose |g_j| is close to its model threshold c_j = d_j T(lambda
// pf_j / d_j) can still have an improving move on the true objective
// (measured: n 150, p 120, a certified point lowered by 2.2e-4 relative by
// moving a zero coordinate to 0.229, |g_j| / c_j = 0.99). The search takes the
// zero coordinates with |g_j| >= 0.9 c_j (at most 3, largest ratio first) and
// minimizes the true objective along each in the descent direction (13 log-
// spaced |b| in [tau / 8, max(6 tau, 1)], then 16 golden-section steps around
// the best grid point). Returns the coordinate and value of the best move
// that lowers F by more than 1e-10 relative, or false. Only const loss
// evaluations. The path solves again from the moved point and keeps the
// result only when it is certified with a lower objective than the point
// before the move; otherwise the earlier point is restored (measured: n 200,
// p 100, a re-solve from a moved point stalled at residual 0.12).
// SPARSENAL_NO_COX_TWIN_ACTIVATION=1 switches it off.
inline bool cox_twin_activation_env() {
  const char* e = std::getenv("SPARSENAL_NO_COX_TWIN_ACTIVATION");
  return !(e && std::atoi(e) == 1);
}
// Jump repair of an uncertified Cox TWIN point (the jump repair of
// the GLM TWIN paths, coordinate_paths.h). A point can be first-order
// stationary (every coordinate at a local minimum of its own line) while the
// curvature-consistent map fails because a zero coordinate has a profitable
// jump on the true objective. The solve cannot take it: its subproblem step
// also jumps the coordinates whose model jump the true loss rejects, every
// point of the segment then lies across a penalty mountain, the line search
// fails, and the proximal gradient fallback cannot cross the slope 2 lambda /
// tau at zero (measured: survival::pbc, n 276, p 20, 111 deaths, tau 0.15,
// point 19: albumin lowers F by 7.1e-4 relative to the returned point while
// the model's jump of ascites raises it by 2.5e-2; the default path ended
// there with residual 9.4e-2). When cox_twin_true_certificate finds such a
// move, the activation search below moves the best zero coordinate and the
// point is solved again; the new point is kept when its objective is lower
// (a descent step, so the repair cannot make the point worse), whatever the
// activation gate (p < events) decides. SPARSENAL_NO_COX_TWIN_JUMP=1 switches
// it off. It is narrower than the GLM rule: the
// certificate flags an improving move of any coordinate, but only zero
// coordinates are searched (descent sign, |b| in [tau / 8, max(6 tau, 1)]),
// so a flagged point can stay uncertified; when the re-solve ends above the
// point before the move, that earlier point is restored (the GLM rule keeps
// the jumped point); there is no guard against moves into saturation. Each
// kept move lowers F, so the certificate stays honest. Undone jumps are
// counted apart from undone activations (diagnostics$jump_restored).
inline bool cox_twin_jump_env() {
  const char* e = std::getenv("SPARSENAL_NO_COX_TWIN_JUMP");
  return !(e && std::atoi(e) == 1);
}
bool cox_twin_activation_move(const MatrixXd& As, const CoxLoss& loss, const VectorXd& offs,
                              const VectorXd& x, const VectorXd& g, const VectorXd& d,
                              double lam, const TwinPenalty& pen, int& k_out, double& b_out) {
  const int p = x.size();
  if (d.size() != p) return false;
  std::vector<std::pair<double, int>> cand;
  for (int j = 0; j < p; ++j) {
    const double f = pen.fac(j);
    if (x(j) != 0.0 || !(f > 0.0) || g(j) == 0.0) continue;
    const double c = twin_grad_threshold(pen, lam, f, d(j));
    if (c > 0.0 && std::abs(g(j)) >= 0.9 * c) cand.push_back({std::abs(g(j)) / c, j});
  }
  if (cand.empty()) return false;
  std::sort(cand.begin(), cand.end(), [](const std::pair<double, int>& a, const std::pair<double, int>& b) {
    return a.first > b.first || (a.first == b.first && a.second < b.second);
  });
  if (cand.size() > 3) cand.resize(3);
  const VectorXd eta = As * x + offs;
  const double F0 = loss.value(eta) + pen.value(x, lam);
  if (!std::isfinite(F0)) return false;
  double best = F0 - 1e-10 * (1.0 + std::abs(F0));
  bool found = false;
  const double bmin = pen.tau / 8.0, bmax = std::max(6.0 * pen.tau, 1.0);
  const int G = 13;
  CoxLineBound bound(As, loss, eta, pen, 1.5 * bmax);
  for (const auto& c : cand) {
    const int j = c.second;
    if (bound.raises(j, g(j), d(j), lam * pen.fac(j), F0 - best, 8)) continue;
    const double s = g(j) > 0.0 ? -1.0 : 1.0, f = pen.fac(j);
    const double L0 = F0 - pen.value(x, lam);
    auto phi = [&](double lb) {   // change of F for x_j: 0 -> s exp(lb)
      const double b = std::exp(lb);
      const double v = loss.value(eta + (s * b) * As.col(j));
      return std::isfinite(v) ? v - L0 + lam * f * pen.rho(b) : std::numeric_limits<double>::infinity();
    };
    const double l0 = std::log(bmin), l1 = std::log(bmax), h = (l1 - l0) / (G - 1.0);
    double fb = std::numeric_limits<double>::infinity(), lb = l0;
    for (int i = 0; i < G; ++i) { const double v = phi(l0 + h * i); if (v < fb) { fb = v; lb = l0 + h * i; } }
    double lo = lb - h, hi = lb + h;
    const double gr = 0.5 * (std::sqrt(5.0) - 1.0);
    double c1 = hi - gr * (hi - lo), c2 = lo + gr * (hi - lo), f1 = phi(c1), f2 = phi(c2);
    for (int it = 0; it < 16; ++it) {
      if (f1 < f2) { hi = c2; c2 = c1; f2 = f1; c1 = hi - gr * (hi - lo); f1 = phi(c1); }
      else { lo = c1; c1 = c2; f1 = f2; c2 = lo + gr * (hi - lo); f2 = phi(c2); }
    }
    if (f1 < fb) { fb = f1; lb = c1; }
    if (f2 < fb) { fb = f2; lb = c2; }
    if (F0 + fb < best) { best = F0 + fb; k_out = j; b_out = s * std::exp(lb); found = true; }
  }
  return found;
}

// Support polish of an uncertified Cox TWIN point. A solve can stop
// short of first-order stationarity when its subproblem keeps proposing a jump
// of a nonzero coordinate that the true loss rejects: the curvature model
// (curvature d_j at x) prices the jump below its true cost, the line search
// then accepts only tiny fractions of that step (or none), and the proximal
// gradient fallback crawls (measured: survival::pbc, n 276, p 20, 111 deaths,
// tau 1, point 2: log bilirubin at 1.62958 against its one-dimensional optimum
// 1.629591, 100 outer steps, the model jump to 0 raising F by 1.4e-2, residual
// 0.15). The true-loss certificate needs the first-order residual to pass, so
// the point stayed uncertified. This polish runs exact coordinate descent on
// the true objective over the support only: for each nonzero x_k a
// safeguarded Newton iteration on phi(b) = L(eta + (b - x_k) A_k) + lambda
// pf_k rho(|b|) within the sign region of x_k (curvature from
// CoxLoss::coordinate_curvature plus lambda pf_k rho'', replaced by the loss
// curvature when that sum is not safely positive; each accepted step lowers
// phi), cyclic sweeps until the largest relative move is below 1e-13 (at most
// 200 sweeps). Unpenalized nonzero coordinates (pf_k = 0) take the same
// Newton steps on the loss with no sign restriction. When a step of a
// penalized coordinate would cross zero, or its result is within 1e-10 of
// zero, phi(0) is tried and taken when it does not exceed phi at the current
// value and 0 is a one-sided local minimum of phi on the coordinate's sign
// side, so a coordinate whose optimum is the kink at 0 is set to exactly 0
// (it otherwise decayed to 1e-13 and was reported as
// selected). Zero coordinates are not moved away from 0 (their jumps are the
// business of the certificate and the jump repair). It works on a copy of the loss, so
// the frozen curvature is untouched. Returns true when F decreased; x is then
// the polished point. SPARSENAL_NO_COX_TWIN_POLISH=1 switches it off.
inline bool cox_twin_polish_env() {
  const char* e = std::getenv("SPARSENAL_NO_COX_TWIN_POLISH");
  return !(e && std::atoi(e) == 1);
}
bool cox_twin_support_polish(const MatrixXd& As, const CoxLoss& loss_in, const VectorXd& offs,
                             VectorXd& x, double lam, const TwinPenalty& pen) {
  const int p = x.size();
  std::vector<int> S;
  for (int k = 0; k < p; ++k) if (x(k) != 0.0) S.push_back(k);
  if (S.empty()) return false;
  CoxLoss lc = loss_in;
  VectorXd eta = As * x + offs;
  double Lcur = lc.value(eta);
  const double F0 = Lcur + pen.value(x, lam);
  if (!std::isfinite(F0)) return false;
  CoxEval ev;
  // coordinates set to 0 by the polish keep their sign and last nonzero value:
  // a later sweep moves them back when 0 is no longer a one-sided local
  // minimum on that side
  std::vector<double> zsign(p, 0.0), zprev(p, 0.0);
  for (int sw = 0; sw < 200; ++sw) {
    double maxrel = 0.0;
    for (int k : S) {
      const VectorXd col = As.col(k);
      const double lk = lam * pen.fac(k);
      const bool penalized = lk > 0.0;
      double b = x(k);
      if (b == 0.0) {
        // zeroed by an earlier step: leave 0 only along its former sign
        // side, and only when phi decreases there (a descent step)
        if (!penalized || zsign[k] == 0.0 || !lc.eval(eta, ev)) continue;
        if (zsign[k] * col.dot(ev.grad) + lk * pen.rho_prime(0.0) >= 0.0) continue;
        double c = zprev[k];
        bool back = false;
        for (int bt = 0; bt < 40 && !back; ++bt, c *= 0.5) {
          const double Lc = lc.value(eta + c * col);
          if (std::isfinite(Lc) && Lc + lk * pen.rho(std::abs(c)) < Lcur) {
            eta += c * col; Lcur = Lc; b = c; back = true;
            maxrel = std::max(maxrel, std::abs(c));
          }
        }
        if (!back) continue;
        zsign[k] = 0.0;
      }
      const double sg = b > 0.0 ? 1.0 : -1.0;
      double fb = Lcur + lk * pen.rho(std::abs(b));
      // phi(0): a coordinate whose one-dimensional optimum is the kink at 0
      // (|g_k| below lambda pf_k rho'(0+)) goes to exactly 0 rather than
      // decaying inside its sign region
      bool zeroed = false;
      // 0 is taken only when it is a one-sided local minimum of phi on the
      // sign side of x_k, s_k g_k(0) + lambda pf_k rho'(0+) >= 0 (an overshooting Newton step could otherwise set a
      // coefficient to 0 whose same-sign optimum was lower); otherwise the
      // step keeps backtracking inside the sign region
      auto try_zero = [&]() {
        const VectorXd eta0 = eta - b * col;
        const double L0 = lc.value(eta0);
        if (!(std::isfinite(L0) && L0 <= fb)) return;   // rho(0) = 0, so phi(0) = L0
        CoxEval e0;
        if (!lc.eval(eta0, e0)) return;
        if (!(sg * col.dot(e0.grad) + lk * pen.rho_prime(0.0) >= 0.0)) return;
        eta = eta0;
        maxrel = std::max(maxrel, std::abs(b));
        zsign[k] = sg; zprev[k] = b;
        b = 0.0; fb = L0; Lcur = L0; zeroed = true;
      };
      for (int it = 0; it < 30 && !zeroed; ++it) {
        if (!lc.eval(eta, ev)) break;
        const double g1 = col.dot(ev.grad) + (penalized ? lk * pen.rho_prime(std::abs(b)) * sg : 0.0);
        const VectorXd dk = lc.coordinate_curvature(eta, col);
        if (dk.size() != 1) break;
        const double hs = dk(0);
        double h = hs + (penalized ? lk * pen.rho_second(std::abs(b)) : 0.0);
        if (!(h > 0.1 * hs)) h = hs;
        if (!(h > 0.0) || !std::isfinite(g1)) break;
        const double step = -g1 / h;
        double t = 1.0, bn = b, Ln = Lcur, fn = fb;
        bool moved = false, crossed = false;
        for (int bt = 0; bt < 40; ++bt, t *= 0.5) {
          bn = b + t * step;
          if (penalized && bn * sg <= 0.0) {   // stay in the sign region of x_k
            if (!crossed) { crossed = true; try_zero(); if (zeroed) break; }
            continue;
          }
          Ln = lc.value(eta + (bn - b) * col);
          fn = Ln + lk * pen.rho(std::abs(bn));
          if (std::isfinite(fn) && fn < fb) { moved = true; break; }
        }
        if (zeroed || !moved) break;
        eta += (bn - b) * col;
        const double rel = std::abs(bn - b) / (1.0 + std::abs(bn));
        maxrel = std::max(maxrel, rel);
        b = bn; fb = fn; Lcur = Ln;
        if (rel <= 1e-13) break;
      }
      // a result within rounding of zero is also tried at exactly 0
      if (penalized && !zeroed && b != 0.0 && std::abs(b) <= 1e-10) try_zero();
      x(k) = b;
    }
    if (maxrel <= 1e-13) break;
  }
  const double F1 = lc.value(As * x + offs) + pen.value(x, lam);
  return std::isfinite(F1) && F1 < F0;
}

// SPARSENAL_NO_COX_GROUP_NEWTON=1 keeps the linear-predictor driver for group penalties.
inline bool cox_group_newton_env() {
  const char* e = std::getenv("SPARSENAL_NO_COX_GROUP_NEWTON");
  return !(e && std::atoi(e) == 1);
}

// The penalty of a reduced solve on the columns W: the lasso and MCP keep
// their factors of W; the sparse group lasso keeps the groups of W (always a
// union of whole groups), renumbered in order of appearance.
template <class P> P restrict_penalty(const P& pen, const std::vector<int>& W) {
  P penW = pen; penW.pf = sub_pf(pen, W);
  return penW;
}
EtaSglPenalty restrict_penalty(const EtaSglPenalty& pen, const std::vector<int>& W) {
  EtaSglPenalty penW;
  penW.alpha = pen.alpha;
  std::vector<int> gmap(pen.w.size(), -1);
  std::vector<double> wv;
  penW.gid.resize((int)W.size());
  for (int c = 0; c < (int)W.size(); ++c) {
    const int g = pen.gid(W[c]);
    if (gmap[g] < 0) { gmap[g] = (int)wv.size(); wv.push_back(pen.w(g)); }
    penW.gid(c) = gmap[g];
  }
  penW.w = Eigen::Map<const VectorXd>(wv.data(), (int)wv.size());
  penW.groups = sgl_group_index(penW.gid, (int)wv.size());
  return penW;
}
// Group MCP: as the sparse group lasso. W is sorted and the full
// design's groups are contiguous, so the renumbered groups stay contiguous.
EtaGroupMcpPenalty restrict_penalty(const EtaGroupMcpPenalty& pen, const std::vector<int>& W) {
  EtaGroupMcpPenalty penW;
  penW.gamma = pen.gamma;
  std::vector<int> gmap(pen.w.size(), -1);
  std::vector<double> wv;
  penW.gid.resize((int)W.size());
  for (int c = 0; c < (int)W.size(); ++c) {
    const int g = pen.gid(W[c]);
    if (gmap[g] < 0) { gmap[g] = (int)wv.size(); wv.push_back(pen.w(g)); }
    penW.gid(c) = gmap[g];
  }
  penW.w = Eigen::Map<const VectorXd>(wv.data(), (int)wv.size());
  penW.groups = sgl_group_index(penW.gid, (int)wv.size());
  return penW;
}
// The l1 share of a group penalty in the group screening and violator tests
// (sgl_group_excess): alpha for the sparse group lasso, 0 for group MCP, whose
// slope at a zero group is the group lasso's (lambda w_g).
inline double group_alpha(const EtaSglPenalty& pen) { return pen.alpha; }
inline double group_alpha(const EtaGroupMcpPenalty&) { return 0.0; }

struct CoxPathOut {
  MatrixXd beta;
  std::vector<double> lambda, kkt, gap, dev, loss, obj;
  std::vector<int> iter, refresh, rounds, diag_steps, newton;
  long curv_mismatch = 0;
  long pg_steps = 0;        // TWIN: proximal gradient steps after failed line searches
  long gmcp_pg_steps = 0;   // group MCP: the same
  long act_moves = 0;       // TWIN: activation moves
  long act_restores = 0;    // TWIN: activation moves undone (restore)
  long jump_moves = 0;      // TWIN: jump repairs kept at uncertified points
  long jump_restores = 0;   // TWIN: jump repairs undone (counted apart from activations)
  std::vector<int> jrestored;   // TWIN, per point: a jump repair was undone
  std::vector<int> polished;    // TWIN, per point: the returned point is the result of a support polish
  std::vector<int> pol_restored; // TWIN, per point: a polished re-solve was undone
  std::vector<int> restored, sat;   // TWIN, per point: a move was undone; saturation evidence
  std::vector<int> conv, cert;
  std::vector<int> tcert;   // TWIN: the point passed by the true-loss certificate
};

template <class Penalty>
void cox_path_run(const MatrixXd& As, CoxLoss& loss, const VectorXd& offs,
                  const std::vector<double>& lams, const Penalty& pen_full, int pen_code,
                  double gamma, const VectorXd& pf, const EtaSolveOptions& opt,
                  const VectorXd& x_head, double nulldev, PathStop stop, bool sieve,
                  bool certify, CoxPathOut& out, const MatrixXd* x_start = nullptr,
                  bool end_uncertified = false, int act_gate = -1) {
  const int n = As.rows(), p = As.cols();
  // Sparse group lasso: screening, violator checks and the gap act
  // on whole groups; every other statement is shared with the lasso and MCP.
  constexpr bool kGroup = std::is_same<Penalty, EtaSglPenalty>::value;
  // Group MCP: the group screening, violator tests and model gap of
  // the sparse group lasso (with alpha = 0: MCP has the group lasso's slope at
  // zero), and the local model of COEF_GROUPMCP for the gap.
  constexpr bool kGmcp = std::is_same<Penalty, EtaGroupMcpPenalty>::value;
  constexpr bool kGrp = kGroup || kGmcp;
  // TWIN: screening and violator checks by the TWIN zero
  // thresholds with the coordinate curvatures dc at the same point as the
  // gradient g, and the local model gap; the stationarity map is the
  // curvature-consistent one (eta_kkt, eta_solve_one).
  constexpr bool kTwin = std::is_same<Penalty, TwinPenalty>::value;
  CoefPenaltySpec S;
  if constexpr (kGroup) {
    S = coef_spec_make(COEF_SGL, p, pen_full.gid, pen_full.w, VectorXd());
    S.alpha = pen_full.alpha;
  }
  if constexpr (kGmcp) {
    S = coef_spec_make(COEF_GROUPMCP, p, pen_full.gid, pen_full.w, VectorXd());
    S.gamma = pen_full.gamma;
  }
  if constexpr (kTwin) {
    S = coef_spec_make(COEF_TWIN, p, Eigen::VectorXi(), VectorXd(), pf);
    S.variant = pen_full.variant; S.tau = pen_full.tau;
  }
  VectorXd dc, dc_last, cdc;   // TWIN: coordinate curvatures (full design)
  SupportGram<CoxLoss> sgram;  // Gram matrix of the Newton steps on the support
  EtaRefitCache rcache;        // refit of the local gap, reused across lambdas
  rcache.hessian_free = kGmcp && cox_gmcp_cg_env();
  rcache.gids = &sgram.ids; rcache.G = &sgram.G;
  // the activation repair runs by default only when p < the number of events: there it never made a path worse (30 of 30
  // surveyed paths), while with p >= events the repaired warm start can carry
  // the path to a worse branch at later lambdas
  const int nev = loss.events();
  // act_gate: -1 decides here (p < events), 0 or 1
  // is the decision made once on the full data and passed to the CV folds
  const bool act_on = kTwin && cox_twin_activation_env() && (act_gate < 0 ? p < nev : act_gate == 1);
  const bool jump_on = kTwin && cox_twin_jump_env();
  const bool polish_on = kTwin && cox_twin_polish_env();
  VectorXd x = x_head;
  double sigma = 1.0;
  std::vector<char> ever(p, 0);
  for (int j = 0; j < p; ++j) if (x(j) != 0.0 || (pf.size() && pf(j) == 0.0)) ever[j] = 1;
  double lam_prev = -1.0;
  CoxEval ev;
  GlmWork work;
  const bool cont = cox_continue_env();
  const bool wbuf = cox_workbuf_env();
  // The curvature carry is used for the convex penalties (lasso, and the
  // sparse group lasso), not for MCP: on the nonconvex MCP a
  // carried (older) curvature changes the iterate path and with it the
  // stationary point reached (wide design of the L3 gate: 2 of 15 points
  // 0.3 to 0.4 percent higher in objective than without it).
  // TWIN (pen_code 3, nonconvex) does not use it either.
  const bool use_carry = cox_carry_env() && (pen_code == 0 || pen_code == 2);
  EtaCarry carry;
  WorkMatrix awbuf;
  MatrixXd awown;
  // The full gradient at the point where the previous lambda ended:
  // the next lambda starts there, so its strong rule reuses it instead of
  // evaluating the loss and A' grad again.
  VectorXd g_last, x_last;
  // Lasso, MCP and TWIN: the active-set Newton solver (cox_active_newton.h). The
  // engine below takes the points it does not finish; after three of them it is
  // switched off.
  std::unique_ptr<CoxActiveNewton> face;
  int face_failures = 0;
  constexpr bool kMcp = std::is_same<Penalty, MCPPenalty>::value;
  constexpr bool kFace = std::is_same<Penalty, LassoPenalty>::value || kMcp || kTwin;
  if (kFace && opt.glm_method == 2 && opt.exact && opt.max_irls > 0 && sieve && cox_active_newton_env()) {
    const TwinPenalty* tw = nullptr;
    if constexpr (kTwin) tw = &pen_full;
    face.reset(new CoxActiveNewton(As, loss, offs, pf, kMcp ? gamma : std::numeric_limits<double>::infinity(), tw));
    if (!face->start(x)) face.reset();
  }
  // Group penalties: the group Newton solver (glm_group_newton.h), with the
  // same rule for the points it does not finish. For the group MCP with many
  // more observations than predictors the engine below is faster (measured:
  // equal times near n = 3 p, half the time at n = 5 p).
  std::unique_ptr<GlmGroupNewton> blocks;
  std::vector<int> flat;             // constant columns, which do not change the loss
  CoxLoss bloss = loss;
  VectorXd none;
  if constexpr (kGrp) {
    double al = 0.0, ga = std::numeric_limits<double>::infinity();
    if constexpr (kGroup) al = pen_full.alpha; else ga = pen_full.gamma;
    if (al < 1.0 && (!kGmcp || 3 * p >= n) && opt.glm_method == 2 && opt.exact && opt.max_irls > 0 && sieve && !x_start && cox_group_newton_env()) {
      blocks.reset(new GlmGroupNewton(As, none, none, offs, -1, pen_full.groups, pen_full.w, al, nullptr, false, ga, &bloss));
      blocks->start(x);
      if (!blocks->begin()) blocks.reset();
      for (int j = 0; j < p; ++j) if (As.col(j).maxCoeff() - As.col(j).minCoeff() <= 1e-12 * As.col(j).cwiseAbs().maxCoeff()) flat.push_back(j);
    }
  }
  for (int l = 0; l < (int)lams.size(); ++l) {
    check_interrupt();
    const double lam = lams[l];
    if (x_start) {
      // independent starts (multi-start checks): this lambda starts
      // at the given point, with no continuation from the previous one
      x = x_start->col(l);
      for (int j = 0; j < p; ++j) ever[j] = (x(j) != 0.0 || (pf.size() && pf(j) == 0.0)) ? 1 : 0;
      lam_prev = -1.0; x_last.resize(0);
    }
    bool face_done = false;
    double face_kkt = 0.0;
    int face_steps = 0;
    bool face_tl = false, face_move = false;     // TWIN: the results of the certificate on the true loss
    VectorXd face_g, face_dc;
    auto run_face = [&](double from) {
      double t = opt.tol;
      const int tries = kTwin ? 4 : 3;
      for (int k = 0; k < tries && !face_done; ++k, t *= 1e-2) {
        const bool ok = face->solve(lam, k == 0 ? from : lam, t, opt.max_irls);
        face_steps += face->steps;
        if (!ok) break;
        VectorXd xn;
        face->coefficients(xn);
        double gp = std::numeric_limits<double>::quiet_NaN();
        if constexpr (kTwin) {
          face->all_columns(face_g, face_dc);
          face_kkt = pen_full.stationarity_map_curvature(xn, face_g, lam, face_dc).norm() / (1.0 + xn.norm() + face_g.norm());
          if (certify) {
            const double km = face_kkt;
            face_kkt = cox_twin_true_certificate(As, loss, offs, xn, face_g, face_dc, lam, pen_full, km, opt.tol, &face_move);
            face_tl = face_kkt != km;
          }
        } else {
          const VectorXd& low = face->score_low();
          face_kkt = original_stationarity_map(xn, low, lam, pen_full).norm() / (1.0 + xn.norm() + low.norm());
        }
        if (certify && face_kkt <= opt.tol) {
          const double F = face->value + pen_full.value(xn, lam);
          if constexpr (kTwin) {
            CoefLocalModel M = coef_local_model(S, xn, lam, 0.0);
            cox_twin_band_quad(M, S, xn, lam); cox_twin_kappa_floor(M, S, lam);
            bool unpen = false;
            for (int j = 0; j < p && !unpen; ++j) unpen = M.unpen[j];
            gp = unpen ? eta_model_gap(As, loss, offs, S, M, xn, F, &rcache) : eta_model_gap_at(face->value, face_g, S, M, xn, F);
          } else {
            const VectorXd c = majorant_weights(pen_code, lam, gamma, pf, xn);
            gp = c.minCoeff() > 0.0 ? eta_weighted_lasso_gap_at(face->value, face->score_high(), xn, c, F)
                                    : eta_weighted_lasso_gap(As, loss, offs, xn, c, F, nullptr, &rcache);
          }
        }
        // A stationary point of MCP or TWIN whose gap stays above the tolerance
        // is returned as it is; it is not certified.
        face_done = face_kkt <= opt.tol && (!certify || gp <= opt.tol || ((kMcp || kTwin) && k == tries - 1));
        if (face_done) { x = xn; out.gap[l] = gp; x_last.resize(0); }
      }
    };
    if (face && x_start && !face->start(x)) face.reset();
    if (face) {
      run_face(lam_prev > 0.0 ? lam_prev : lam);
      if (!face_done && ++face_failures >= 3) face.reset();
    }
    double blocks_loss = 0.0;
    if constexpr (kGrp) if (blocks) {
      double t = opt.tol;
      const int before = blocks->newton;
      for (int k = 0; k < 3 && !face_done; ++k, t *= 1e-2) {
        const bool line = k == 0 && l > 1 && lams[l - 2] > lams[l - 1];
        VectorXd xn;
        double kk = 0.0;
        if (!blocks->point(lam, k == 0 && lam_prev > 0.0 ? lam_prev : lam, t, line ? VectorXd(out.beta.col(l - 2)) : VectorXd(),
                           line ? (lams[l - 1] - lam) / (lams[l - 2] - lams[l - 1]) : 0.0, xn, kk)) break;
        for (int j : flat) xn(j) = 0.0;
        const VectorXd eta_n = As * xn + offs;
        if (!loss.eval(eta_n, ev)) cox_eval_fail("the KKT check");
        const VectorXd gn = As.transpose() * ev.grad;
        face_kkt = original_stationarity_map(xn, gn, lam, pen_full).norm() / (1.0 + xn.norm() + gn.norm());
        double gp = std::numeric_limits<double>::quiet_NaN();
        if (certify && face_kkt <= opt.tol) {
          const double F = ev.value + pen_full.value(xn, lam);
          CoefLocalModel M = coef_local_model(S, xn, lam, 0.0);
          bool unpen = false;
          for (int j = 0; j < p && !unpen; ++j) unpen = M.unpen[j];
          gp = unpen ? eta_model_gap(As, loss, offs, S, M, xn, F, &rcache) : eta_model_gap_at(ev.value, gn, S, M, xn, F);
        }
        // A stationary point whose gap stays above the tolerance is returned
        // as it is; it is not certified.
        face_done = face_kkt <= opt.tol && (!certify || gp <= opt.tol || (kGmcp && k == 1));
        if (face_done) { x = xn; blocks_loss = ev.value; out.gap[l] = gp; x_last = x; g_last = gn; }
      }
      face_steps = blocks->newton - before;
      if (!face_done && ++face_failures >= 3) blocks.reset();
    }
    // gradient at the warm start (strong rule)
    VectorXd g;
    if (face_done) {
      if constexpr (kTwin) { g = face_g; dc = face_dc; }
      else if (face) g = face->score_low();
      else g = g_last;
    } else if (x_last.size() == (Eigen::Index)p && x_last == x) {
      g = g_last;
      if constexpr (kTwin) dc = dc_last;
    } else {
      const VectorXd eta_ws = As * x + offs;
      if (!loss.eval(eta_ws, ev)) cox_eval_fail("the warm start");
      g = As.transpose() * ev.grad;
      if constexpr (kTwin) dc = loss.coordinate_curvature(eta_ws, As);
    }
    std::vector<char> inW(p, 0);
    if constexpr (kGrp) {
      // group sequential strong rule (Tibshirani et al. 2012, applied to the
      // group KKT excess): a group enters unless its excess at 2 lambda -
      // lambda_prev is <= 0; a group with an ever-nonzero column stays in
      const double t = lam_prev > 0.0 ? std::max(0.0, 2.0 * lam - lam_prev) : lam;
      for (int gi = 0; gi < S.ngroups(); ++gi) {
        const auto& idx = S.groups[gi];
        bool keep = !sieve;
        for (int j : idx) if (ever[j]) keep = true;
        if (!keep) keep = sgl_group_excess(g, idx, group_alpha(pen_full), pen_full.w(gi), t) > 0.0;
        if (keep) for (int j : idx) inW[j] = 1;
      }
    } else if constexpr (kTwin) {
      // sequential strong rule on the TWIN zero threshold c_j(lambda) =
      // d_j T(lambda pf_j / d_j) (twin_zero_T): j enters when |g_j| >=
      // 2 c_j(lambda) - c_j(lambda_prev), the lasso's rule with lambda
      // replaced by the coordinate's own threshold; the violator checks
      // below make the working set exact
      for (int j = 0; j < p; ++j) {
        const double f = pf.size() ? pf(j) : 1.0;
        const double c = twin_grad_threshold(pen_full, lam, f, dc(j));
        const double thr = lam_prev > 0.0 ?
          std::max(0.0, 2.0 * c - twin_grad_threshold(pen_full, lam_prev, f, dc(j))) : c;
        if (ever[j] || !sieve || std::abs(g(j)) >= thr) inW[j] = 1;
      }
    } else {
    for (int j = 0; j < p; ++j) {
      const double f = pf.size() ? pf(j) : 1.0;
      const double thr = lam_prev > 0.0 ? f * std::max(0.0, 2.0 * lam - lam_prev) : f * lam;
      if (ever[j] || !sieve || std::abs(g(j)) >= thr) inW[j] = 1;
    }
    }
    int rounds = 0, iters = face_done ? face_steps : 0, refresh = 0, dsteps = 0, nsteps = face_done ? face_steps : 0;
    double kkt = face_done ? face_kkt : std::numeric_limits<double>::infinity();
    EtaSolveOptions o = opt;
    // Certificate state of this lambda: the number of tolerance tightenings
    // (at most two, by a factor 100 each) and the last full evaluation at a
    // point x (full gradient, residual and gap), reused below when the solve
    // returns that same point.
    int ntight = 0;
    // TWIN allows a third tightening: a coefficient just below tau
    // has a tiny tangent slope c_j = lambda rho'(|x_j|) in the local model,
    // and the scaling theta = c_j / |g_j| of the dual point then turns a
    // residual of 1e-10 into a loss term (1 - theta) L of about 1e-6 relative
    // (measured: |x_j| = 0.14996 at tau = 0.15, theta = 1 - 1.6e-6)
    const int max_tight = kTwin ? 3 : 2;
    bool tl = false;
    VectorXd cx; double ckkt = NAN, cgap = NAN; bool cviol = false;
    const std::vector<int>* Wcur = nullptr;
    const Eigen::Map<MatrixXd>* AWcur = nullptr;
    // Runs inside a solve (through `check`), so it works on a copy of the
    // loss: the solve's frozen curvature and last evaluation stay untouched
    // (eta_weighted_lasso_gap copies too).
    auto full_check = [&](const VectorXd& xfull, const VectorXd& etafull) {
      CoxLoss lc = loss;
      if (!lc.eval(etafull, ev)) cox_eval_fail("a certificate check");
      g = As.transpose() * ev.grad;
      cviol = false;
      if constexpr (kTwin) {
        cdc = lc.coordinate_curvature(etafull, As);
        dc = cdc;
      }
      if constexpr (kGrp) {
        for (int gi = 0; gi < S.ngroups() && !cviol; ++gi) {
          const auto& idx = S.groups[gi];
          if (inW[idx[0]]) continue;
          if (sgl_group_excess(g, idx, group_alpha(pen_full), pen_full.w(gi), lam * (1.0 + 1e-9)) > 0.0) cviol = true;
        }
      } else if constexpr (kTwin) {
        for (int j = 0; j < p && !cviol; ++j) {
          if (inW[j]) continue;
          if (twin_zero_violates(pen_full, g(j), lam, pf.size() ? pf(j) : 1.0, cdc(j))) cviol = true;
        }
      } else {
      for (int j = 0; j < p && !cviol; ++j) {
        if (inW[j]) continue;
        const double f = pf.size() ? pf(j) : 1.0;
        if (std::abs(g(j)) > lam * f * (1.0 + 1e-9)) cviol = true;
      }
      }
      cx = xfull;
      ckkt = NAN; cgap = NAN;
      if (cviol) return;    // the path adds the violators and solves again
      VectorXd map;
      if constexpr (kTwin) map = pen_full.stationarity_map_curvature(xfull, g, lam, cdc);
      else map = original_stationarity_map(xfull, g, lam, pen_full);
      ckkt = map.norm() / (1.0 + xfull.norm() + g.norm());
      cgap = NAN;
      if (certify && std::isfinite(ckkt)) {
        const double F = ev.value + pen_full.value(xfull, lam);
        if constexpr (kGrp || kTwin) {
          CoefLocalModel M = coef_local_model(S, xfull, lam, 0.0);
          if constexpr (kTwin) { cox_twin_band_quad(M, S, xfull, lam); cox_twin_kappa_floor(M, S, lam); }
          bool unpen = false;
          for (int j = 0; j < p; ++j) if (M.unpen[j]) { unpen = true; break; }
          cgap = unpen ? eta_model_gap(As, lc, offs, S, M, xfull, F, &rcache)
                       : eta_model_gap_at(ev.value, g, S, M, xfull, F);
        } else {
        const VectorXd c = majorant_weights(pen_code, lam, gamma, pf, xfull);
        bool allpos = true;
        for (int j = 0; j < p; ++j) if (!(c(j) > 0.0)) { allpos = false; break; }
        cgap = allpos ? eta_weighted_lasso_gap_at(ev.value, g, xfull, c, F)
                      : eta_weighted_lasso_gap(As, lc, offs, xfull, c, F, nullptr, &rcache);
        }
      }
    };
    // Consulted by the solve when its residual passes the tolerance: if the
    // gap fails, tighten and continue the same solve (no restart).
    EtaCheck check = [&](const VectorXd& xW, double& tol_io) -> int {
      if (!certify || ntight >= max_tight) return kEtaAccept;
      const std::vector<int>& Wv = *Wcur;
      VectorXd xf = VectorXd::Zero(p);
      for (int c = 0; c < (int)Wv.size(); ++c) xf(Wv[c]) = xW(c);
      const Eigen::Map<MatrixXd>& AWr = *AWcur;
      full_check(xf, AWr * xW + offs);
      if (cviol || !(ckkt <= opt.tol) || cgap <= opt.tol) return kEtaAccept;
      tol_io *= 1e-2; o.tol = tol_io; ++ntight;
      return kEtaTighten;
    };
    int nact = 0;   // TWIN activation moves at this lambda
    bool capped = false, act_capped = false;   // a solve at this lambda reached max_irls
    std::vector<char> act_inW, act_ever;
    bool restored = false;
    bool act_have_pre = false, act_stop = false, act_tl = false;
    bool tmove = false;        // TWIN: the true certificate found an improving move at x
    bool act_jump = false;     // the pending move is a jump repair (uncertified point)
    bool jrestored = false;    // a jump repair at this lambda was undone
    bool pol_now = false;      // the current x is the result of a support polish
    bool act_polished = false, pol_restored = false;
    if (face_done) { tl = face_tl; tmove = face_move; }
    VectorXd act_x, act_g, act_dc; double act_kkt = 0.0, act_gap = 0.0, act_Fpre = 0.0;
  twin_resolve:
    for (int pass = 0; pass < 3 && !face_done; ++pass) {
      while (true) {
        ++rounds;
        std::vector<int> W;
        for (int j = 0; j < p; ++j) if (inW[j]) W.push_back(j);
        if (!W.empty()) {
          // reduced design A[, W] in the path's buffer (one allocation per
          // growth instead of one n x |W| copy per solve)
          Eigen::Map<MatrixXd> AW = wbuf ? awbuf.view(n, (int)W.size(), p)
                                         : (awown.resize(n, (int)W.size()), Eigen::Map<MatrixXd>(awown.data(), n, (int)W.size()));
          for (int c = 0; c < (int)W.size(); ++c) AW.col(c) = As.col(W[c]);
          Wcur = &W; AWcur = &AW;
          Penalty penW = restrict_penalty(pen_full, W);
          VectorXd xW((int)W.size());
          for (int c = 0; c < (int)W.size(); ++c) xW(c) = x(W[c]);
          EtaSolveResult r = eta_solve_one(AW, loss, offs, lam, xW, sigma, penW, o, lam_prev,
                                           (wbuf || W.size() == (size_t)p) ? &work : nullptr,
                                           (cont && certify) ? &check : nullptr,
                                           use_carry ? &carry : nullptr, &W, &sgram);
          Wcur = nullptr; AWcur = nullptr;
          sigma = r.sigma; iters += r.iter; refresh += r.refresh; out.pg_steps += r.twin_pg_steps;
          out.gmcp_pg_steps += r.gmcp_pg_steps;
          if (r.iter >= o.max_irls) capped = true;
          dsteps += r.diag_steps; nsteps += r.newton; out.curv_mismatch += r.curv_mismatch;
          x.setZero();
          for (int c = 0; c < (int)W.size(); ++c) x(W[c]) = r.x(c);
          for (int j = 0; j < p; ++j) if (!inW[j]) x(j) = 0.0;
        } else {
          x.setZero();
        }
        // full KKT: violators outside W
        const bool cached = cx.size() == (Eigen::Index)p && cx == x;
        if (!cached) {
          const VectorXd eta_k = As * x + offs;
          if (!loss.eval(eta_k, ev)) cox_eval_fail("the KKT check");
          g = As.transpose() * ev.grad;
          if constexpr (kTwin) dc = loss.coordinate_curvature(eta_k, As);
        } else {
          if constexpr (kTwin) dc = cdc;
        }
        std::vector<int> viol;
        if constexpr (kGrp) {
          for (int gi = 0; gi < S.ngroups(); ++gi) {
            const auto& idx = S.groups[gi];
            if (inW[idx[0]]) continue;
            if (sgl_group_excess(g, idx, group_alpha(pen_full), pen_full.w(gi), lam * (1.0 + 1e-9)) > 0.0)
              for (int j : idx) viol.push_back(j);
          }
        } else if constexpr (kTwin) {
          for (int j = 0; j < p; ++j) {
            if (inW[j]) continue;
            if (twin_zero_violates(pen_full, g(j), lam, pf.size() ? pf(j) : 1.0, dc(j))) viol.push_back(j);
          }
        } else {
        for (int j = 0; j < p; ++j) {
          if (inW[j]) continue;
          const double f = pf.size() ? pf(j) : 1.0;
          if (std::abs(g(j)) > lam * f * (1.0 + 1e-9)) viol.push_back(j);
        }
        }
        if (viol.empty()) break;
        for (int j : viol) inW[j] = 1;
      }
      double gp = std::numeric_limits<double>::quiet_NaN();
      // The check's residual is reused only when the check computed it: a
      // check that found violators returns before the residual (ckkt NaN).
      // When the re-solve after adding them leaves x unchanged (its line
      // search failed at once), x equals cx and the NaN was reported as the
      // point's kkt (Cox group MCP with the repair switched off,
      // n 200, p 2000, point 14); the residual is then formed at x below.
      if (cont && cx.size() == (Eigen::Index)p && cx == x && !std::isnan(ckkt)) {
        kkt = ckkt; gp = cgap;
      } else {
        kkt = eta_kkt(As, loss, offs, lam, x, pen_full);
        if (certify && std::isfinite(kkt)) {
          const double Lx = loss.value(As * x + offs);
          const double F = Lx + pen_full.value(x, lam);
          if constexpr (kGrp || kTwin) {
            CoefLocalModel M = coef_local_model(S, x, lam, 0.0);
            if constexpr (kTwin) { cox_twin_band_quad(M, S, x, lam); cox_twin_kappa_floor(M, S, lam); }
            gp = eta_model_gap(As, loss, offs, S, M, x, F, &rcache);
          } else {
          const VectorXd c = majorant_weights(pen_code, lam, gamma, pf, x);
          gp = eta_weighted_lasso_gap(As, loss, offs, x, c, F, nullptr, &rcache);
          }
        }
      }
      if constexpr (kTwin) {
        // g and dc are the gradient and curvatures at x here (see g_last below)
        if (certify) {
          const double km = kkt;
          kkt = cox_twin_true_certificate(As, loss, offs, x, g, dc, lam, pen_full, km, opt.tol, &tmove);
          tl = kkt != km;
        }
      }
      out.gap[l] = gp;
      // refine when the residual passed and the gap did not
      if (certify && kkt <= opt.tol && !(gp <= opt.tol) && ntight < max_tight) {
        o.tol = o.tol * 1e-2; ++ntight;
        continue;
      }
      break;
    }
    if constexpr (kTwin) {
      // support polish: an uncertified point at which the true-loss
      // certificate found no improving move (its first-order residual failed)
      // is polished by exact coordinate descent on the true objective over its
      // support; when F decreases, the residual, the local gap and the
      // certificate are formed again at the polished point; not with
      // max_irls = 0, which asks for the certificate of the given point alone
      if (certify && polish_on && opt.max_irls > 0 && !(kkt <= opt.tol) && !tmove) {
        VectorXd xq = x;
        if (cox_twin_support_polish(As, loss, offs, xq, lam, pen_full)) {
          x = xq; pol_now = true;
          const VectorXd eta_q = As * x + offs;
          if (!loss.eval(eta_q, ev)) cox_eval_fail("the support polish");
          g = As.transpose() * ev.grad;
          dc = loss.coordinate_curvature(eta_q, As);
          const double km = pen_full.stationarity_map_curvature(x, g, lam, dc).norm() / (1.0 + x.norm() + g.norm());
          const double F = ev.value + pen_full.value(x, lam);
          CoefLocalModel M = coef_local_model(S, x, lam, 0.0);
          cox_twin_band_quad(M, S, x, lam); cox_twin_kappa_floor(M, S, lam);
          out.gap[l] = std::isfinite(km) ? eta_model_gap(As, loss, offs, S, M, x, F, &rcache)
                                         : std::numeric_limits<double>::quiet_NaN();
          kkt = cox_twin_true_certificate(As, loss, offs, x, g, dc, lam, pen_full, km, opt.tol, &tmove);
          tl = kkt != km;
          cx.resize(0);
        }
      }
      // activation repair: a certified point with an improving
      // single-coordinate move on the true objective is moved and solved
      // again; the new point is kept only when certified with a lower
      // objective than the point before the move
      const bool cert_now = kkt <= opt.tol && out.gap[l] <= opt.tol;
      if (act_have_pre) {
        const double Fnow = loss.value(As * x + offs) + pen_full.value(x, lam);
        // a jump repair keeps any lower point (the point before it was
        // uncertified); an activation move only a certified lower one
        if (!((cert_now || act_jump) && Fnow < act_Fpre)) {
          x = act_x; g = act_g; dc = act_dc; kkt = act_kkt; out.gap[l] = act_gap; tl = act_tl;
          // the abandoned coordinate leaves the working set and the ever-
          // active set again, so the path continues as without
          // the move
          inW = act_inW; ever = act_ever; capped = act_capped;
          // the flag follows the point
          if (pol_now) pol_restored = true;
          pol_now = act_polished;
          act_have_pre = false; act_stop = true;
          if (act_jump) { jrestored = true; ++out.jump_restores; }
          else { restored = true; ++out.act_restores; }
        } else {
          act_have_pre = false;
          if (act_jump) ++out.jump_moves; else ++out.act_moves;
        }
      }
      int km_ = -1; double kb_ = 0.0;
      const bool want_act = act_on && cert_now;
      const bool want_jump = jump_on && !cert_now && tmove;
      if (certify && (want_act || want_jump) && !act_stop && nact < 10 &&
          cox_twin_activation_move(As, loss, offs, x, g, dc, lam, pen_full, km_, kb_)) {
        ++nact; act_jump = want_jump;
        act_x = x; act_g = g; act_dc = dc; act_kkt = kkt; act_gap = out.gap[l]; act_tl = tl;
        act_Fpre = loss.value(As * x + offs) + pen_full.value(x, lam); act_have_pre = true;
        act_inW = inW; act_ever = ever; act_capped = capped; act_polished = pol_now; pol_now = false;
        x(km_) = kb_; inW[km_] = 1; ever[km_] = 1;
        o = opt; ntight = 0; cx.resize(0);
        face_done = false;
        if (face && face->start(x)) {
          run_face(lam);
          if (face_done) { g = face_g; dc = face_dc; kkt = face_kkt; tl = face_tl; tmove = face_move; }
        }
        goto twin_resolve;
      }
    }
    // g is the full gradient at x here: the last round of the loop above
    // either recomputed it at x or took it from the check at cx == x
    if (!face_done || kTwin) { g_last = g; x_last = x; }
    if (face && (!face_done || restored || jrestored) && !face->start(x)) face.reset();
    if constexpr (kGrp) if (blocks && !face_done) { blocks->start(x); if (!blocks->begin()) blocks.reset(); }
    if constexpr (kTwin) dc_last = dc;
    for (int j = 0; j < p; ++j) if (x(j) != 0.0) ever[j] = 1;
    const double Lx = face_done && !restored && !jrestored ? (face ? face->value : blocks_loss) : loss.value(As * x + offs);
    out.beta.col(l) = x;
    out.lambda.push_back(lam);
    out.kkt[l] = kkt;
    out.loss.push_back(Lx);
    out.obj.push_back(Lx + pen_full.value(x, lam));
    out.dev.push_back(2.0 * (double)n * Lx);
    out.iter.push_back(iters); out.refresh.push_back(refresh); out.rounds.push_back(rounds);
    out.diag_steps.push_back(dsteps); out.newton.push_back(nsteps);
    out.tcert.push_back(tl ? 1 : 0);
    out.restored.push_back(restored ? 1 : 0);
    out.jrestored.push_back(jrestored ? 1 : 0);
    out.polished.push_back(pol_now ? 1 : 0);
    out.pol_restored.push_back(pol_restored ? 1 : 0);
    const bool conv = std::isfinite(kkt) && kkt <= opt.tol;
    out.conv.push_back(conv);
    out.cert.push_back(conv && (!certify || (std::isfinite(out.gap[l]) && out.gap[l] <= opt.tol)));
    lam_prev = lam;
    int df = 0, ne = 0;
    for (int j = 0; j < p; ++j) {
      const bool pen_j = !(pf.size() && pf(j) == 0.0);
      if (pen_j && x(j) != 0.0) ++df;
      if (pen_j && ever[j]) ++ne;
    }
    // Saturation evidence: the support or p reaches
    // the number of events, and a solve at this lambda reached max_irls or the
    // deviance ratio is >= 0.99. A gap-only point with this evidence also ends
    // a default path (measured: n 150, p 120, 113 events, 32 points past the
    // first saturated one at the iteration cap with coefficients of 62 to 65);
    // an isolated gap-only point without it does not (the B1 design).
    const double dratio = nulldev > 0.0 ? 1.0 - 2.0 * (double)n * Lx / nulldev : 0.0;
    const bool sat = (df >= nev || p > nev) && (capped || dratio >= 0.99);
    out.sat.push_back(sat ? 1 : 0);
    if (stop.should_stop(df, ne, 2.0 * (double)n * Lx, conv)) break;
    // TWIN default paths end at their first point whose
    // stationarity residual fails. On p > n designs the partial likelihood can be
    // driven to zero along a separating direction while the bounded TWIN
    // penalty stays fixed, so below some lambda the objective has no
    // minimizer: measured on n = 200, p = 2000 (148 events), the warm-started
    // solves past that lambda ran to max_irls with coefficients of 146 to 187
    // (standardized) and local gaps of 0.1 to 5.6, and the deviance ratio
    // (0.98 to 0.99) never reached devmax, which ends the GLM TWIN paths.
    // A failed stationarity residual ends the path; a point whose local gap
    // alone fails ends it only with saturation evidence (above), otherwise it
    // is stationary and the path continues past it.
    if constexpr (kGmcp || std::is_same<Penalty, MCPPenalty>::value) {
      // Group MCP default paths end only at a point whose
      // stationarity residual fails with saturation evidence (above); any
      // other uncertified point is returned and the path continues. MCP
      // default paths follow the same rule since they no longer stop by fdev
      // (measured: n 200, p 2000, 148 events, the path continued past
      // point 21, the first solve at max_irls with residual 8e-6, through 80
      // uncertified points with deviance ratios 0.73 to 0.998).
      if (end_uncertified && !out.conv.back() && sat) break;
    } else {
    if (end_uncertified && !out.conv.back()) break;
    if (end_uncertified && !out.cert.back() && sat) break;
    }
  }
}

}  // namespace

// Probe of the Cox loss pieces at eta (all vectors in ORIGINAL order), for the
// tests: value L = (l - c_sat)/n, gradient of L, c_sat, Hessian diagonal of l,
// H u, B u and B' u (exact factor at eta), the solve r of B'r = grad l and its
// residual, h and gamma.
// [[Rcpp::export]]
Rcpp::List cox_probe_cpp(Eigen::VectorXd eta, Eigen::VectorXd time, Eigen::VectorXd status,
                         Eigen::VectorXd w, Eigen::VectorXi strata, Eigen::VectorXd u, bool efron = false) {
  CoxLoss loss(time, status, w, strata, efron);
  const auto& ord = loss.order();
  const int n = eta.size();
  CoxEval ev;
  const VectorXd es = sortv(eta, ord);
  if (!loss.eval(es, ev)) Rcpp::stop("cox_probe_cpp: the loss is not finite at eta");
  if (!loss.refresh_curvature(es)) Rcpp::stop("cox_probe_cpp: the curvature cannot be frozen at eta");
  const VectorXd us = sortv(u, ord);
  const VectorXd Gl = ev.grad * (double)n;
  VectorXd r; loss.solve_t(Gl, r);
  const VectorXd res = loss.apply_t(r) - Gl;
  return Rcpp::List::create(
    Rcpp::Named("value") = ev.value, Rcpp::Named("loglik_neg") = ev.value * n + loss.c_sat(),
    Rcpp::Named("c_sat") = loss.c_sat(),
    Rcpp::Named("grad") = unsort(ev.grad, ord),
    Rcpp::Named("hess_diag") = unsort(loss.hess_diag(), ord),
    Rcpp::Named("hvp") = unsort(loss.hvp(us), ord),
    Rcpp::Named("Bu") = loss.apply(us),             // rows of B are in sorted order
    Rcpp::Named("Btu") = unsort(loss.apply_t(us), ord),
    Rcpp::Named("solve_resid") = unsort(res, ord),
    Rcpp::Named("h") = unsort(loss.h(), ord), Rcpp::Named("gamma") = loss.gamma(),
    Rcpp::Named("order") = Rcpp::IntegerVector(ord.begin(), ord.end()));
}

// TWIN pieces for the tests. X: a design in ORIGINAL row order;
// eta1, eta2: linear predictors (original order); u: a vector (original
// order). Freezes the curvature at eta1 and records B u, then evaluates the
// coordinate curvatures at eta2, the loss and its gradient at eta2 (eval), and
// the value at eta1 + eta2, and records B u again: the two products and the
// epochs must be identical (the frozen curvature of a solve cannot be changed
// by evaluations at trial points). Also returns the coordinate curvatures at
// eta2 by the factor (a copy of the loss frozen at eta2: column norms of
// B A / sqrt(n)) and by Hessian-vector products (A_j' H A_j / n), and the
// TWIN zero thresholds T(t) of twin_zero_T for the values t.
// [[Rcpp::export]]
Rcpp::List cox_twin_probe_cpp(Eigen::MatrixXd X, Eigen::VectorXd time, Eigen::VectorXd status,
                              Eigen::VectorXd w, Eigen::VectorXi strata, Eigen::VectorXd eta1,
                              Eigen::VectorXd eta2, Eigen::VectorXd u, Eigen::VectorXd t,
                              int variant, double tau, bool efron = false) {
  CoxLoss loss(time, status, w, strata, efron);
  const auto& ord = loss.order();
  const MatrixXd As = sort_rows(X, ord);
  const VectorXd e1 = sortv(eta1, ord), e2 = sortv(eta2, ord), us = sortv(u, ord);
  CoxEval ev;
  if (!loss.eval(e1, ev) || !loss.refresh_curvature(e1)) Rcpp::stop("cox_twin_probe_cpp: eta1");
  const long ep1 = loss.curvature_epoch();
  const VectorXd Bu1 = loss.apply(us);
  const VectorXd d2 = loss.coordinate_curvature(e2, As);
  CoxEval ev2;
  const bool ok2 = loss.eval(e2, ev2);
  const VectorXd d2c = loss.coordinate_curvature(e2, As);   // cached pieces of eval(e2)
  const double v12 = loss.value(e1 + e2);
  const long ep2 = loss.curvature_epoch();
  const VectorXd Bu2 = loss.apply(us);
  // references at eta2
  CoxLoss lf = loss;
  if (!lf.refresh_curvature(e2)) Rcpp::stop("cox_twin_probe_cpp: eta2");
  MatrixXd At(lf.rows(), As.cols());
  lf.weighted_design(As, At, true);
  const VectorXd d_factor = At.colwise().squaredNorm().transpose();
  VectorXd d_hvp(As.cols());
  for (int j = 0; j < As.cols(); ++j) d_hvp(j) = As.col(j).dot(loss.hvp(As.col(j))) / (double)loss.n();
  TwinPenalty pen{variant, tau, 0.0};
  VectorXd T(t.size());
  for (int k = 0; k < t.size(); ++k) T(k) = twin_zero_T(pen, t(k));
  return Rcpp::List::create(
    Rcpp::Named("frozen_identical") = (Bu1.array() == Bu2.array()).all() && ep1 == ep2,
    Rcpp::Named("epoch") = Rcpp::NumericVector::create((double)ep1, (double)ep2),
    Rcpp::Named("d") = d2, Rcpp::Named("d_cached") = d2c, Rcpp::Named("d_factor") = d_factor,
    Rcpp::Named("d_hvp") = d_hvp, Rcpp::Named("eval_ok") = ok2, Rcpp::Named("value12") = v12,
    Rcpp::Named("T") = T);
}

// Cox lasso (pen_code 0), MCP (pen_code 1), sparse group lasso (pen_code 2,
// Groups gid (0-based, contiguous, one per kept column), group
// weights gw, mixing alpha; pf is then unused and the columns of groups with
// alpha = 0 and weight 0 are unpenalized), TWIN (pen_code 3:
// twin_variant 1 twin.b, 0 twin.a, shape tau; lambda_max from the true-loss
// zero thresholds, cox_twin_lambda_max) or group MCP (pen_code 4:
// groups gid, nondecreasing, weights gw, concavity gamma > 1; alpha is unused,
// columns of groups with weight 0 are unpenalized, lambda_max is the group
// lasso's). x_start (internal, TWIN and group MCP): a p x L matrix of
// standardized starting points, one per lambda, without continuation, for the
// multi-start checks. The path is fitted on the dense design X (the
// user's double matrix, original row order, not copied), restricted to the
// rows `rows` (0-based; empty for all) and columns `keep` (0-based), centered
// and, when standardize, scaled with the weights w (cox_sorted_design; the
// center and scale are returned). lambda empty: a geometric grid of nlambda
// values from lambda_max down to lambda_min_ratio lambda_max. exact: 1 exact
// factor, 0 diagonal model, -1 from SPARSENAL_NO_COX_EXACT_HESSIAN.
// [[Rcpp::export]]
Rcpp::List cox_path_cpp(SEXP X, Eigen::VectorXi keep, Eigen::VectorXi rows, bool standardize,
                        Eigen::VectorXd time, Eigen::VectorXd status,
                        Eigen::VectorXd w, Eigen::VectorXi strata, Eigen::VectorXd offset,
                        Eigen::VectorXd lambda, int nlambda, double lambda_min_ratio,
                        int pen_code, double gamma, Eigen::VectorXd pf, double tol,
                        int glm_method = 2, int max_irls = 100, double fdev = 1e-5,
                        double devmax = 0.999, int dfmax = -1, int pmax = -1, int exact = -1,
                        bool freeze = true, bool sieve = true, bool certify = true,
                        double cd_c = 0.001, bool cd_aa = true,
                        Eigen::VectorXi gid = Eigen::VectorXi(0), Eigen::VectorXd gw = Eigen::VectorXd(0),
                        double alpha = 0.0, int twin_variant = 1, double tau = 0.15,
                        SEXP x_start_ = R_NilValue, int act_gate = -1, bool efron = false) {
  const int n = time.size(), p = keep.size();
  if (pen_code == 4) {
    // group MCP: the block coordinate descent needs each group's
    // columns contiguous (R orders the columns by group)
    if (!(gamma > 1.0) || !std::isfinite(gamma)) Rcpp::stop("cox: group MCP needs a finite gamma > 1");
    for (int j = 1; j < gid.size(); ++j)
      if (gid(j) < gid(j - 1)) Rcpp::stop("cox: group MCP needs the columns ordered by group");
    alpha = 0.0;
  }
  if (pen_code == 2 || pen_code == 4) {
    if (gid.size() != p || !(gw.size() > 0) || gid.minCoeff() < 0 || gid.maxCoeff() + 1 != gw.size())
      Rcpp::stop("cox: group ids must be 0-based and contiguous, one per column");
    // unpenalized columns (groups with alpha = 0 and weight 0) as factor 0,
    // the rest 1: the head fit, the ever-active set and the df count read pf
    pf = VectorXd::Ones(p);
    for (int j = 0; j < p; ++j) if (alpha <= 0.0 && !(gw(gid(j)) > 0.0)) pf(j) = 0.0;
  }
  CoxLoss loss(time, status, w, strata, efron);
  const auto& ord = loss.order();
  VectorXd center, scale;
  const MatrixXd As = cox_sorted_design(X, keep, rows, w, standardize, ord, center, scale);
  const VectorXd offs = sortv(offset, ord);
  EtaSolveOptions opt;
  opt.tol = tol; opt.max_irls = max_irls; opt.glm_method = glm_method;
  opt.exact = exact < 0 ? cox_exact_hessian_env() : exact == 1;
  opt.freeze = freeze; opt.cd_c = cd_c; opt.cd_aa = cd_aa;
  // unpenalized head fit
  std::vector<int> U;
  for (int j = 0; j < p; ++j) if (pf.size() && pf(j) == 0.0) U.push_back(j);
  VectorXd x0 = VectorXd::Zero(p);
  int head_iter = 0;
  if (!U.empty()) head_iter = eta_refit_columns(As, loss, offs, x0, U, 100, 1e-12);
  CoxEval ev;
  const double Lnull = loss.value(offs);
  const double nulldev = 2.0 * (double)n * Lnull;
  const VectorXd eta0 = As * x0 + offs;
  if (!loss.eval(eta0, ev)) cox_eval_fail("lambda_max");
  const VectorXd g0 = As.transpose() * ev.grad;
  double lmax = 0.0;
  TwinPenalty twin_pen{twin_variant, tau, 0.0};
  if (pen_code == 3) {
    if (!(twin_variant == 0 || twin_variant == 1) || !(tau > 0.0) || !std::isfinite(tau))
      Rcpp::stop("cox: TWIN needs variant 0 or 1 and a finite tau > 0");
    twin_pen.pf = pf;
    const VectorXd d0 = loss.coordinate_curvature(eta0, As);
    // the GLM head's relative margin (R/fit.R: max(thr) * (1 + 1e-8))
    lmax = cox_twin_lambda_max(As, loss, eta0, g0, d0, twin_pen, pf) * (1.0 + 1e-8);
  } else if (pen_code == 2 || pen_code == 4) {
    const std::vector<std::vector<int>> grp = sgl_group_index(gid, (int)gw.size());
    for (int gi = 0; gi < (int)grp.size(); ++gi) {
      if (alpha <= 0.0 && !(gw(gi) > 0.0)) continue;   // unpenalized group
      lmax = std::max(lmax, sgl_block_lambda_max(g0, grp[gi], gw(gi), alpha));
    }
  } else {
  for (int j = 0; j < p; ++j) {
    const double f = pf.size() ? pf(j) : 1.0;
    if (f > 0.0) lmax = std::max(lmax, std::abs(g0(j)) / f);
  }
  }
  // Above the rounding error of g0, so that the first fit is exactly zero.
  if (pen_code != 3) lmax *= 1.0 + 1e-12;
  std::vector<double> lams;
  if (lambda.size()) {
    for (int l = 0; l < lambda.size(); ++l) lams.push_back(lambda(l));
  } else {
    const double top = lmax > 0.0 ? lmax : 1.0;
    for (int l = 0; l < nlambda; ++l)
      lams.push_back(nlambda == 1 ? top :
        top * std::pow(lambda_min_ratio, (double)l / (double)(nlambda - 1)));
  }
  PathStop stop;
  stop.fdev = fdev; stop.devmax = devmax; stop.dfmax = dfmax; stop.pmax = pmax;
  stop.nulldev = nulldev;
  CoxPathOut out;
  const int L = (int)lams.size();
  out.beta = MatrixXd::Zero(p, L);
  out.kkt.assign(L, NAN); out.gap.assign(L, NAN);
  if (pen_code == 0) {
    LassoPenalty pen; pen.pf = pf;
    cox_path_run(As, loss, offs, lams, pen, 0, 0.0, pf, opt, x0, nulldev, stop, sieve, certify, out);
  } else if (pen_code == 3) {
    // the GLM TWIN driver's nonconvex sigma discipline (glm_twin_path_impl;
    // only the SSNAL inner solve, glm_method = "direct", reads it)
    opt.sigma_max = 1.0; opt.sigma_scale = 1.5;
    MatrixXd x_start;
    if (!Rf_isNull(x_start_)) x_start = Rcpp::as<MatrixXd>(x_start_);
    if (x_start.size() && (x_start.rows() != p || x_start.cols() != (Eigen::Index)lams.size()))
      Rcpp::stop("cox: x_start must be p x length(lambda)");
    cox_path_run(As, loss, offs, lams, twin_pen, 3, 0.0, pf, opt, x0, nulldev, stop, sieve, certify, out,
                 x_start.size() ? &x_start : nullptr, lambda.size() == 0 && certify, act_gate);
  } else if (pen_code == 4) {
    // group MCP; x_start as for TWIN (multi-start checks)
    EtaGroupMcpPenalty pen;
    pen.gid = gid; pen.w = gw; pen.gamma = gamma;
    pen.groups = sgl_group_index(gid, (int)gw.size());
    MatrixXd x_start;
    if (!Rf_isNull(x_start_)) x_start = Rcpp::as<MatrixXd>(x_start_);
    if (x_start.size() && (x_start.rows() != p || x_start.cols() != (Eigen::Index)lams.size()))
      Rcpp::stop("cox: x_start must be p x length(lambda)");
    cox_path_run(As, loss, offs, lams, pen, 4, gamma, pf, opt, x0, nulldev, stop, sieve, certify, out,
                 x_start.size() ? &x_start : nullptr, lambda.size() == 0 && certify);
  } else if (pen_code == 2) {
    EtaSglPenalty pen;
    pen.gid = gid; pen.w = gw; pen.alpha = alpha;
    pen.groups = sgl_group_index(gid, (int)gw.size());
    cox_path_run(As, loss, offs, lams, pen, 2, 0.0, pf, opt, x0, nulldev, stop, sieve, certify, out);
  } else {
    MCPPenalty pen; pen.gamma = gamma; pen.pf = pf;
    cox_path_run(As, loss, offs, lams, pen, 1, gamma, pf, opt, x0, nulldev, stop, sieve, certify, out,
                 nullptr, lambda.size() == 0 && certify);
  }
  const int Ld = (int)out.lambda.size();
  Rcpp::List res = Rcpp::List::create(
    Rcpp::Named("beta") = MatrixXd(out.beta.leftCols(Ld)),
    Rcpp::Named("lambda") = out.lambda, Rcpp::Named("lambda_max") = lmax,
    Rcpp::Named("kkt") = std::vector<double>(out.kkt.begin(), out.kkt.begin() + Ld),
    Rcpp::Named("gap") = std::vector<double>(out.gap.begin(), out.gap.begin() + Ld),
    Rcpp::Named("dev") = out.dev, Rcpp::Named("nulldev") = nulldev,
    Rcpp::Named("loss") = out.loss, Rcpp::Named("objective") = out.obj,
    Rcpp::Named("iter") = out.iter, Rcpp::Named("refresh") = out.refresh,
    Rcpp::Named("rounds") = out.rounds,
    Rcpp::Named("converged") = out.conv, Rcpp::Named("certified") = out.cert,
    Rcpp::Named("head") = x0, Rcpp::Named("head_iter") = head_iter,
    Rcpp::Named("c_sat") = loss.c_sat(), Rcpp::Named("exact") = opt.exact);
  res["center"] = center; res["scale"] = scale;
  // diagnostics: outer steps on the diagonal fallback per point, and steps
  // whose frozen curvature was changed under a running solve (must be 0)
  res["diag_steps"] = out.diag_steps;
  res["newton_steps"] = out.newton;
  res["curv_mismatch"] = (double)out.curv_mismatch;
  res["true_loss_cert"] = out.tcert;
  res["twin_pg_steps"] = (double)out.pg_steps;
  res["twin_activation_moves"] = (double)out.act_moves;
  res["twin_activation_restores"] = (double)out.act_restores;
  res["twin_jump_moves"] = (double)out.jump_moves;
  res["twin_jump_restored"] = out.jrestored;
  res["twin_polished"] = out.polished;
  res["twin_polish_restored"] = out.pol_restored;
  res["twin_restored"] = out.restored;
  res["twin_saturated"] = out.sat;
  // group MCP: the same per-point saturation evidence and its own
  // proximal gradient count, under neutral names
  res["saturated"] = out.sat;
  res["gmcp_pg_steps"] = (double)out.gmcp_pg_steps;
  // the activation gate decided on these data (p < events with positive weight)
  res["activation_gate"] = (int)(keep.size() < loss.events());
  return res;
}

// Cox loss L = (l - c_sat)/n and its gradient in beta at the coefficient
// columns of B (standardized design X, original order), for certificates and
// CV in R.
// [[Rcpp::export]]
Rcpp::List cox_eval_cpp(Eigen::MatrixXd X, Eigen::VectorXd time, Eigen::VectorXd status,
                        Eigen::VectorXd w, Eigen::VectorXi strata, Eigen::VectorXd offset,
                        Eigen::MatrixXd B, bool efron = false) {
  CoxLoss loss(time, status, w, strata, efron);
  const auto& ord = loss.order();
  const MatrixXd As = sort_rows(X, ord);
  const VectorXd offs = sortv(offset, ord);
  const int L = B.cols();
  Rcpp::NumericVector val(L);
  MatrixXd G(X.cols(), L);
  CoxEval ev;
  for (int l = 0; l < L; ++l) {
    if (loss.eval(As * B.col(l) + offs, ev)) { val[l] = ev.value; G.col(l) = As.transpose() * ev.grad; }
    else { val[l] = NA_REAL; G.col(l).setConstant(NAN); }
  }
  return Rcpp::List::create(Rcpp::Named("value") = val, Rcpp::Named("grad") = G,
                            Rcpp::Named("c_sat") = loss.c_sat());
}

// Deviance 2 (l - c_sat) (weights as given, not rescaled) at each
// column of the linear-predictor matrix ETA (n x L, original order).
// [[Rcpp::export]]
Rcpp::NumericVector cox_deviance_cpp(Eigen::MatrixXd ETA, Eigen::VectorXd time,
                                     Eigen::VectorXd status, Eigen::VectorXd w,
                                     Eigen::VectorXi strata, bool efron = false) {
  CoxLoss loss(time, status, w, strata, efron);
  const auto& ord = loss.order();
  const int n = ETA.rows(), L = ETA.cols();
  Rcpp::NumericVector out(L);
  for (int l = 0; l < L; ++l) {
    const double v = loss.value(sortv(ETA.col(l), ord));
    out[l] = std::isfinite(v) ? 2.0 * (double)n * v : NA_REAL;
  }
  return out;
}

// Per-observation deviance terms (CoxLoss::deviance_terms) at the linear
// predictor eta (original order), for the standard error of the
// cross-validated linear-predictor deviance.
// [[Rcpp::export]]
Eigen::VectorXd cox_deviance_terms_cpp(Eigen::VectorXd eta, Eigen::VectorXd time,
                                       Eigen::VectorXd status, Eigen::VectorXd w,
                                       Eigen::VectorXi strata, bool efron = false) {
  CoxLoss loss(time, status, w, strata, efron);
  const auto& ord = loss.order();
  return unsort(loss.deviance_terms(sortv(eta, ord)), ord);
}
