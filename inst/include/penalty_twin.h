#ifndef SPARSENAL_PENALTY_TWIN_H
#define SPARSENAL_PENALTY_TWIN_H

#include "sparsenal_types.h"
#include "support_times.h"
#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <vector>
#include <Eigen/Eigenvalues>

namespace sparsenal {

// TWIN "two-mountains" non-convex penalty policy (Dai & Huling; transcribed from
// J. D. Huling's `twin` package, src/CoordMtns.h, two_mountains_threshold).
// See inst/twin-attribution.txt and Dai and Huling (2018), arXiv:1806.01936,
// Examples 2.1 and 2.2. Penalty is lambda * rho(|b|) with a shape
// parameter tau > 0 (twin's R default 0.15). Two piecewise redescending variants
// share the parabolic "first mountain" 1 - ((b - tau)/tau)^2 near the origin;
// the exponential variant has a smooth bump:
//
//   variant 0  twin.a   (quadratic.inverse):
//       rho(b) = 1 - ((b - tau)/tau)^2   for 0 < b <= m_a = (4/3) tau
//              = d_a / b                  for b > m_a,      d_a = (32/27) tau
//       rho(0) = 0.  Slowly decaying 1/b tail.
//
//   variant 1  twin.b   (double.quadratic):
//       rho(b) = 1 - ((b - tau)/tau)^2       for b < m_b = 1.5 tau
//              = ((b - d_b)/tau)^2 + 1/2     for m_b <= b <= d_b = 2 tau
//              = 1/2                          for b > d_b
//       rho(0) = 0.  Bounded penalty that flattens to a plateau of height 1/2.
//
//   variant 2  exp shape (internal; not offered by sparsenal(), see below):
//       rho(b) = u (1 - u),  u = exp(-b/tau).  Smooth redescending bump.
//
// PROX.  The prox of sigma * penalty at v with t = sigma*lambda minimizes the
// scalar objective  L(b) = 0.5 (b - |v|)^2 + t * rho(b)  over b >= 0 (sign of v
// restored).  L is NON-CONVEX, so the prox is a GLOBAL argmin found by comparing
// the loss L at a small set of region-wise stationary CANDIDATES (always
// including 0):
//   - twin.a : {0, parabola root, tail root}
//   - twin.b : {0, parabola root, region-2 root, flat root b = |v|}
//   - twin.exp: {0, rightmost stationary root of L'}
// A candidate is dropped when undefined or non-positive, or when its region's
// curvature rules out an interior minimum (the parabola when tau^2 <= 2t).
// Positive roots outside their derivation region are evaluated at the full rho
// loss alongside the genuine stationary candidates. No hard sigma cap is needed
// to define the scalar prox. Ties resolve to the smaller b (0 wins).
//
// The prox / Jacobian depend on (|v|, t, tau) only; the standalone `sigma`
// argument is accepted for signature parity with the lasso/MCP/SSL policies but
// is unused (t already folds in sigma via t = sigma*lambda).
// Variants 2 and 3 are internal: sparsenal() offers only twin.a and twin.b.
// In the 2026-10 benchmarks the exp shape was never better than twin.b (and
// degenerate for binomial p > n), and no (h, w) shape beat twin.b reliably.
// The code stays for reference and is exercised by tests through
// .twin_prox_check and .twin_set_shape.
//
// Variant 3 (generalized twin.b): peak 1 at
// tau, then a C^1 two-piece quadratic descent of width w*tau to a plateau 1/h.
// With e = tau (1 + w), m = tau (1 + w/2), k = 2 (h - 1) / h:
//       rho(b) = 1 - ((b - tau)/tau)^2              for b <= tau
//              = 1 - k ((b - tau)/(w tau))^2         for tau < b <= m
//              = 1/h + k ((e - b)/(w tau))^2         for m < b <= e
//              = 1/h                                 for b > e
// h = 2, w = 1 is twin.b exactly; h = 1 has no mountain (an MCP shape with a
// fixed knot at tau). The shape is read from a process-wide setting
// (.twin_set_shape from R) when a TwinPenalty is constructed, so no solver
// signature changes.
struct TwinShape { double h; double w; };
inline TwinShape& twin_shape_state() { static TwinShape s{2.0, 1.0}; return s; }

struct TwinPenalty {
  static constexpr bool is_one_homogeneous() { return false; }
  int    variant;         // 0 = twin.a, 1 = twin.b, 2 = twin.exp, 3 = (h, w) family
  double tau;             // shape parameter tau > 0

  // Non-identity generalized Jacobian (region-dependent slope != 1), so the
  // engine must apply the AJ*sqrt(vj) column scaling, as for MCP/SSL.
  static constexpr bool jac_is_identity() { return false; }
  // Flipped to true (2026-07-23): TWIN's GLM path benefits from the same
  // weighted-sigma mechanism SSL uses for exp-link IRLS-weight conditioning
  // (w = mu = exp(eta) for canonical Poisson-log, w = 1 constant for
  // Gamma-log but the shared inner-ALM sigma is still better scaled by it).
  // Validated: fixes the tall (2000x200) Gamma twin.a GLM fit outright
  // (maxkkt 1e-1-range -> 9.3e-7), and on every wide/tall poisson/Gamma
  // config that still fails to reach tol, the solver now lands on the
  // EXACT SAME non-stationary point 30-40x faster (bit-identical KKT
  // before/after) rather than grinding -- i.e. this fixes how efficiently
  // sigma is scaled, never worse, but does not by itself fix the deeper
  // activation-barrier limitation documented below (wide, strong-signal
  // Poisson twin GLM). Previously false ("TWIN is a one-lambda continuation
  // penalty like MCP (NOT SSL): the inner ALM sigma is not rescaled by the
  // IRLS weight magnitude").
  static constexpr bool needs_weighted_sigma() { return true; }
  static constexpr bool prefer_tall_gram_atd() { return false; }
  static constexpr bool prefer_gram_ajtrhs() { return false; }
  static constexpr int line_search_max_trials() { return 30; }

  // PD-surrogate floor on the prox Jacobian (twin.exp only; direction-only, never
  // the prox value). rho'' can be as low as -3/tau^2, so 1 + t*rho'' may be
  // small or non-positive at large t; the floor clamps the Newton slope into
  // [jac_floor, 1/jac_floor] while the exact prox VALUE and the outer KKT gate are
  // untouched. Default 0.0 => exact math (the isolation tests exercise this).
  double jac_floor = 0.0;
  // Per-coordinate penalty factors (penalty.factor): coordinate i carries
  // lambda pf(i) rho(|x_i|). Empty means 1 everywhere (the historical code).
  // Every vector method below indexes the full coefficient vector.
  VectorXd pf;
  double fac(int i) const { return pf.size() ? pf(i) : 1.0; }
  // variant 3 shape (ignored otherwise); see twin_shape_state().
  double shape_h = twin_shape_state().h;
  double shape_w = twin_shape_state().w;
  double e_3() const { return tau * (1.0 + shape_w); }
  double m_3() const { return tau * (1.0 + 0.5 * shape_w); }
  double k_3() const { return 2.0 * (shape_h - 1.0) / shape_h; }
  double c_3() const { return k_3() / (shape_w * shape_w * tau * tau); }   // |rho''| on the descent

  // ---- region constants ------------------------------------------------------
  double m_a() const { return (4.0 / 3.0) * tau; }
  double d_a() const { return (32.0 / 27.0) * tau; }
  double m_b() const { return 1.5 * tau; }
  double d_b() const { return 2.0 * tau; }

  // rho(b) for b >= 0 (the penalty shape), used only for the loss comparison.
  double rho(double b) const {
    if (variant == 0) {                       // twin.a
      if (b <= 0.0) return 0.0;
      if (b <= m_a()) { double r = (b - tau) / tau; return 1.0 - r * r; }
      return d_a() / b;
    } else if (variant == 1) {                // twin.b
      if (b <= 0.0) return 0.0;
      if (b < m_b()) { double r = (b - tau) / tau; return 1.0 - r * r; }
      if (b <= d_b()) { double r = (b - d_b()) / tau; return r * r + 0.5; }
      return 0.5;
    } else if (variant == 3) {                // (h, w) family
      if (b <= 0.0) return 0.0;
      if (b <= tau) { double r = (b - tau) / tau; return 1.0 - r * r; }
      if (b <= m_3()) { double r = b - tau; return 1.0 - c_3() * r * r; }
      if (b <= e_3()) { double r = e_3() - b; return 1.0 / shape_h + c_3() * r * r; }
      return 1.0 / shape_h;
    } else {                                  // twin.exp
      double u = std::exp(-b / tau);
      return u * (1.0 - u);
    }
  }

  // rho'(b) and rho''(b) for b > 0, all variants (rho is C^1 at the region
  // boundaries: twin.a's parabola and 1/b tail meet with value 8/9 and slope
  // -2/(3 tau); twin.b's pieces meet with matching value and slope).
  double rho_prime(double b) const {
    if (variant == 0) return b <= m_a() ? -2.0 * (b - tau) / (tau * tau) : -d_a() / (b * b);
    if (variant == 1) {
      if (b < m_b()) return -2.0 * (b - tau) / (tau * tau);
      if (b <= d_b()) return 2.0 * (b - d_b()) / (tau * tau);
      return 0.0;
    }
    if (variant == 3) {
      if (b <= tau) return -2.0 * (b - tau) / (tau * tau);
      if (b <= m_3()) return -2.0 * c_3() * (b - tau);
      if (b <= e_3()) return -2.0 * c_3() * (e_3() - b);
      return 0.0;
    }
    return rho_prime_exp(b);
  }
  double rho_second(double b) const {
    if (variant == 0) return b <= m_a() ? -2.0 / (tau * tau) : 2.0 * d_a() / (b * b * b);
    if (variant == 1) {
      if (b < m_b()) return -2.0 / (tau * tau);
      if (b <= d_b()) return 2.0 / (tau * tau);
      return 0.0;
    }
    if (variant == 3) {
      if (b <= tau) return -2.0 / (tau * tau);
      if (b <= m_3()) return -2.0 * c_3();
      if (b <= e_3()) return 2.0 * c_3();
      return 0.0;
    }
    return rho_second_exp(b);
  }

  // L(b) = 0.5 (b - z)^2 + t rho(b),  z = |v| >= 0.
  double loss(double b, double z, double t) const {
    double d = b - z;
    return 0.5 * d * d + t * rho(b);
  }

  // rho'(b) for twin.exp: u(2u - 1)/tau,  u = exp(-b/tau).
  double rho_prime_exp(double b) const {
    double u = std::exp(-b / tau);
    return u * (2.0 * u - 1.0) / tau;
  }
  // rho''(b) for twin.exp: u(1 - 4u)/tau^2.
  double rho_second_exp(double b) const {
    double u = std::exp(-b / tau);
    return u * (1.0 - 4.0 * u) / (tau * tau);
  }
  // g(b) = b - z + t rho'(b): stationarity map of L for twin.exp.
  double g_exp(double b, double z, double t) const {
    return b - z + t * rho_prime_exp(b);
  }

  // Real tail root ( > m_a ) of b^3 - z b^2 - t d_a = 0 for twin.a. Closed form
  // transcribed from CoordMtns.h::two_mountains_threshold roots(1): its
  // gamma*penalty maps to OUR tau*t (since t*d_a = (32/27)(tau*t) matches the
  // reference cubic constant penalty*d = (32/27) gamma*penalty). Verified vs
  // R polyroot() to ~1e-14 with no NaN over a broad (z,t,tau) sweep, and stable
  // for tiny z/t (the cube-root argument stays strictly positive since gp > 0).
  double twin_a_tail_root(double z, double t) const {
    const double gp = tau * t;                       // = gamma*penalty in the ref
    const double z3 = z * z * z;
    const double inner = 8.0 * gp * gp + gp * z3;     // >= 0 for z,gp >= 0
    const double tr = std::cbrt(4.0 * std::sqrt(2.0) * std::sqrt(inner)
                                + 16.0 * gp + z3);
    return (tr + z * z / tr + z) / 3.0;               // tr > 0 always
  }

  // Rightmost stationary root of L for twin.exp (the sole nonzero local min).
  // Returns true and sets `root` if found; false when the positive-root branch
  // cannot provide a local minimum that improves on the boundary.
  //
  // STRUCTURE (why this is O(1) exp evals, not a scan). g(b) = b - z + t rho'(b),
  // g'(b) = 1 + t rho''(b) with rho'' = u(1-4u)/tau^2, u = exp(-b/tau). As b runs
  // 0 -> inf, u runs 1 -> 0. rho'' increases from -3/tau^2 at b=0 through
  // -1/(2tau^2) at u=1/2 to 0 at u=1/4 (b=tau ln4), reaches its positive
  // maximum 1/(16tau^2) at u=1/8, then decays toward 0+. Hence g'(b) is increasing on
  // (0, tau ln4) and positive on (tau ln4, inf): g' has AT MOST ONE zero, so g is
  // UNIMODAL on (0, inf) -- strictly decreasing then strictly increasing, single
  // minimum at b_min. Its minimum sits at u* solving g' = 0 i.e.
  // u(1-4u) = -tau^2/t  =>  4u^2 - u - tau^2/t = 0  =>
  // u* = (1 + sqrt(1 + 16 tau^2/t)) / 8 in (1/4, 1]; b_min = -tau ln(u*). If
  // u* >= 1 exactly when t <= tau^2/3; then g' > 0 for b > 0 and b_min=0.
  //
  // Because g is unimodal, the RIGHTMOST root is the up-crossing on [b_min, hi]
  // with hi = z + t/(8 tau) (g(hi) >= 0 since rho' >= -1/(8 tau)). If g(b_min) >= 0
  // there is no positive root. Otherwise safeguarded Newton (falling back to
  // bisection) on the monotone-increasing branch [b_min, hi] finds it in <~ 60
  // iters, each one exp eval -- far under 100 exp/prox, and the EXACT same root
  // the old downward-scan produced (verified on a (z,t,tau) grid).
  bool twin_exp_root(double z, double t, double& root) const {
    const double tau2 = tau * tau;
    // Minimizer b_min of the unimodal g.
    double b_min;
    {
      const double ustar = (1.0 + std::sqrt(1.0 + 16.0 * tau2 / t)) / 8.0;
      b_min = (ustar >= 1.0) ? 0.0 : -tau * std::log(ustar);
      if (!(b_min > 0.0)) b_min = 0.0;
    }
    if (g_exp(b_min, z, t) >= 0.0) return false;   // g > 0 for all b > 0 (no root)

    double hi = z + t / (8.0 * tau);
    if (hi <= b_min) hi = b_min + (tau > 0.0 ? tau : 1.0);
    double ghi = g_exp(hi, z, t);
    int guard = 0;
    while (ghi < 0.0 && guard < 80) {               // guarantee the bracket closes
      hi += (tau > 0.0 ? tau : 1.0); ghi = g_exp(hi, z, t); ++guard;
    }
    if (ghi < 0.0) return false;

    // Safeguarded Newton + bisection on [lo, hi] with g(lo) < 0 <= g(hi); g is
    // strictly increasing above b_min. Its second derivative changes sign at
    // tau ln8, so bracket safeguards, rather than tail convexity, control Newton.
    // Newton can converge from one side only (all iterates with g < 0), leaving
    // the far end of the initial bracket untouched; with t large that end sits
    // near t / (8 tau), so the bracket midpoint is not a root. Return the iterate
    // with the smallest |g| unless the bracket itself has collapsed.
    double lo = b_min;
    double b = hi;
    double best_b = hi, best_g = std::abs(ghi);
    bool collapsed = false;
    for (int it = 0; it < 200; ++it) {
      double gb = g_exp(b, z, t);
      if (std::abs(gb) < best_g) { best_g = std::abs(gb); best_b = b; }
      if (gb > 0.0) hi = b; else lo = b;
      if (hi - lo < 1e-14 * (1.0 + hi)) { collapsed = true; break; }
      if (std::abs(gb) <= 4e-16 * (1.0 + b + z)) break;   // root to rounding
      // Newton step g/g'; g' = 1 + t rho''(b) > 0 on the increasing branch.
      double gp = 1.0 + t * rho_second_exp(b);
      double bn = (gp > 1e-300) ? b - gb / gp : 0.5 * (lo + hi);
      if (!(bn > lo && bn < hi)) bn = 0.5 * (lo + hi);   // guard into the bracket
      b = bn;
    }
    root = collapsed ? 0.5 * (lo + hi) : best_b;
    return true;
  }

  // ---- scalar prox / Jacobian ------------------------------------------------

  // Signed scalar prox: global argmin of L(b) = 0.5 (b - |v|)^2 + t rho(b) over
  // b >= 0 via region-candidate loss comparison; sign restored.
  double prox_scalar(double v, double t) const {
    const double z = std::abs(v);
    const double sgn = (v >= 0.0) ? 1.0 : -1.0;
    double best_b = 0.0;
    double best_L = 0.5 * z * z;               // L(0) = 0.5 z^2  (rho(0) = 0)

    auto consider = [&](double b) {
      if (b <= 0.0) return;
      double Lb = loss(b, z, t);
      if (Lb < best_L - 1e-15 ||
          (std::abs(Lb - best_L) <= 1e-15 && b < best_b)) {
        best_L = Lb; best_b = b;
      }
    };

    // Each region's stationary CANDIDATE is evaluated at the TRUE (full-rho) loss
    // and compared; the argmin over {0} U {positive region roots} is the global
    // minimizer (this is the reference twin package's validated logic). We keep
    // only two guards: (i) the parabola candidate is DROPPED when tau^2 <= 2t,
    // because there the parabola-region objective 0.5(b-z)^2 + t(1-((b-tau)/tau)^2)
    // has second derivative 1 - 2t/tau^2 <= 0 (concave) and thus no interior
    // minimizer -- the candidate-dropout that removes the need for a hard sigma
    // cap; and (ii) non-positive roots are dropped. NO region upper/lower
    // membership bounds are imposed: evaluating an out-of-region root at the true
    // loss can never displace the genuine global min (which is always among these
    // stationary candidates or 0), and dropping it on a floating-point boundary
    // (e.g. r2 exactly at d_b) would wrongly discard the true minimizer.
    if (variant == 0) {                        // twin.a
      if (tau * tau > 2.0 * t) {
        double rp = tau * (tau * z - 2.0 * t) / (tau * tau - 2.0 * t);
        if (rp > 0.0) consider(rp);            // parabola root
      }
      double rt = twin_a_tail_root(z, t);
      if (rt > 0.0) consider(rt);              // 1/b tail root
    } else if (variant == 1) {                 // twin.b
      if (tau * tau > 2.0 * t) {
        double rp = tau * (tau * z - 2.0 * t) / (tau * tau - 2.0 * t);
        if (rp > 0.0) consider(rp);            // parabola root
      }
      double r2 = (z + 4.0 * t / tau) / (1.0 + 2.0 * t / (tau * tau));
      if (r2 > 0.0) consider(r2);              // region-2 root
      if (z > 0.0)  consider(z);               // flat root b = z
    } else if (variant == 3) {                 // (h, w) family
      // Stationary candidate on each quadratic piece: L'(b) = b - z + t rho'(b).
      if (tau * tau > 2.0 * t) {               // rise: curvature 1 - 2t/tau^2
        double rp = tau * (tau * z - 2.0 * t) / (tau * tau - 2.0 * t);
        if (rp > 0.0) consider(rp);
      }
      const double a = 2.0 * t * c_3();
      if (a < 1.0) {                           // first descent piece: curvature 1 - a
        double r1 = (z - a * tau) / (1.0 - a);
        if (r1 > 0.0) consider(r1);
      }
      double r2 = (z + a * e_3()) / (1.0 + a); // second descent piece: curvature 1 + a
      if (r2 > 0.0) consider(r2);
      if (z > 0.0) consider(z);                // plateau
    } else {                                   // twin.exp
      double r;
      if (twin_exp_root(z, t, r)) consider(r);
    }
    return sgn * best_b;
  }

  // Scalar prox Jacobian d(prox)/d(v) on the active region (0 on inactive). The
  // magnitude of the prox determines the winning region, and the slope is that
  // region's closed-form derivative (signs cancel between +/- v).
  double jac_scalar(double v, double t) const {
    double bmag = std::abs(prox_scalar(v, t));
    if (bmag == 0.0) return 0.0;
    const double z = std::abs(v);
    if (variant == 0) {                        // twin.a
      if (bmag <= m_a()) return (tau * tau) / (tau * tau - 2.0 * t);   // parabola
      return bmag / (3.0 * bmag - 2.0 * z);                            // 1/b tail
    } else if (variant == 1) {                 // twin.b
      if (bmag < m_b())  return (tau * tau) / (tau * tau - 2.0 * t);   // parabola
      if (bmag <= d_b()) return 1.0 / (1.0 + 2.0 * t / (tau * tau));   // region 2
      return 1.0;                                                      // flat
    } else if (variant == 3) {                 // (h, w) family
      if (bmag <= tau)   return (tau * tau) / (tau * tau - 2.0 * t);
      if (bmag <= m_3()) return 1.0 / (1.0 - 2.0 * t * c_3());
      if (bmag <= e_3()) return 1.0 / (1.0 + 2.0 * t * c_3());
      return 1.0;
    } else {                                   // twin.exp
      double denom = 1.0 + t * rho_second_exp(bmag);
      if (jac_floor > 0.0) {
        double slope = (denom > 0.0) ? (1.0 / denom) : (1.0 / jac_floor);
        if (slope < jac_floor)       slope = jac_floor;
        if (slope > 1.0 / jac_floor) slope = 1.0 / jac_floor;
        return slope;
      }
      return 1.0 / denom;
    }
  }

  // ---- policy interface (matches LassoPenalty / MCPPenalty / SSLPenalty) ------

  // proximal map of sigma * penalty, applied elementwise. `sigma` unused.
  VectorXd prox(const VectorXd& v, double t, double sigma) const {
    (void)sigma;
    const int p = v.size();
    VectorXd out(p);
    for (int i = 0; i < p; ++i) out(i) = prox_scalar(v(i), t * fac(i));
    return out;
  }

  // active set = support of the prox (nonzero global minimizer). Cheap per-coord
  // check that reruns the candidate selection, as MCP/SSL do.
  Eigen::Array<bool, Eigen::Dynamic, 1> active(const VectorXd& v, double t, double = 0.0) const {
    const int p = v.size();
    Eigen::Array<bool, Eigen::Dynamic, 1> out(p);
    for (int i = 0; i < p; ++i) out(i) = (prox_scalar(v(i), t * fac(i)) != 0.0);
    return out;
  }

  // Curvature-consistent stationarity map for GLM fits. Coordinate j is
  // certified when x_j is the global minimizer of the local quadratic model
  // d_j/2 b^2 - (d_j x_j - g_j) b + lambda rho(|b|), i.e. x_j = prox(x_j -
  // g_j/d_j, lambda/d_j), with d_j the IRLS coordinate curvature at the point.
  // The residual is scaled by d_j to stay in gradient units; with d_j = 1 it is
  // the unit-step map x - prox(x - g, lambda).
  VectorXd stationarity_map_curvature(const VectorXd& x, const VectorXd& g,
                                      double lambda, const VectorXd& d) const {
    VectorXd out(x.size());
    for (int j = 0; j < x.size(); ++j) {
      const double dj = d(j) > 0.0 ? d(j) : 1.0;
      out(j) = dj * (x(j) - prox_scalar(x(j) - g(j) / dj, lambda * fac(j) / dj));
    }
    return out;
  }

  // Penalty value sum_j lambda * rho(|x_j|).
  double value(const VectorXd& x, double lambda) const {
    double s = 0.0;
    for (int i = 0; i < x.size(); ++i) s += fac(i) * rho(std::abs(x(i)));
    return lambda * s;
  }

  // Diagonal of the prox Jacobian on the ACTIVE set, in active order. `sigma`
  // unused.
  VectorXd jac_active(const VectorXd& arg,
                      const Eigen::Array<bool, Eigen::Dynamic, 1>& act,
                      double t, double sigma) const {
    (void)sigma;
    int k = 0; for (int i = 0; i < act.size(); ++i) k += act(i) ? 1 : 0;
    VectorXd out(k);
    for (int i = 0, c = 0; i < act.size(); ++i) if (act(i))
      out(c++) = jac_scalar(arg(i), t * fac(i));
    return out;
  }

  // Active prox VALUE in active order. `sigma` unused.
  VectorXd prox_active(const VectorXd& arg,
                       const Eigen::Array<bool, Eigen::Dynamic, 1>& act,
                       double t, double sigma) const {
    (void)sigma;
    int k = 0; for (int i = 0; i < act.size(); ++i) k += act(i) ? 1 : 0;
    VectorXd out(k);
    for (int i = 0, c = 0; i < act.size(); ++i) if (act(i))
      out(c++) = prox_scalar(arg(i), t * fac(i));
    return out;
  }

  // Non-convex stationarity proximal map at UNIT step (sigma = 1, t = lambda):
  // R = ||x - prox(x - A^T(Ax-b), lambda, 1)|| / (1 + ||x|| + ||Ax-b||).
  // Structurally identical to MCPPenalty::kkt_residual; only the prox differs.
  template <typename Design>
  double kkt_residual(const VectorXd& x, const Design& A,
                      const VectorXd& b, double lambda) const {
    VectorXd resid = support_times(A, x) - b;
    VectorXd grad = A.transpose() * resid;
    VectorXd map = x - prox(x - grad, lambda, 1.0);
    return map.norm() / (1.0 + x.norm() + resid.norm());
  }

  // Same residual through a precomputed Gram G = A^T A, Atb = A^T b, bb = ||b||^2.
  double kkt_residual_gram(const VectorXd& x, const MatrixXd& G,
                           const VectorXd& Atb, double bb, double lambda) const {
    const int p = G.cols();
    VectorXd Gx = VectorXd::Zero(p);
    for (int i = 0; i < p; ++i)
      if (x(i) != 0.0) Gx.noalias() += G.col(i) * x(i);
    VectorXd grad = Gx - Atb;
    VectorXd map = x - prox(x - grad, lambda, 1.0);
    double axmb2 = x.dot(Gx) - 2.0 * x.dot(Atb) + bb;
    if (axmb2 < 0.0) axmb2 = 0.0;
    return map.norm() / (1.0 + x.norm() + std::sqrt(axmb2));
  }
};

// Exact supremum over t >= 0, t != t0, of
//   r(t) = 2 (rho(t) - rho(t0) - rho'(t0)(t - t0)) / (t - t0)^2
// for the twin.a and twin.b shapes, piece by piece. On a piece where
// rho(t) = a t^2 + b t + c, with d = t - t0, r = 2 (a + B/d + C/d^2) with
// B = 2 a t0 + b - rho'(t0) and C = a t0^2 + b t0 + c - rho(t0); as a function
// of 1/d this is a quadratic, so its extremes on the piece are at the
// endpoints or at d = -2C/B. On twin.a's tail rho = K/t the stationary points
// of r are the real roots of
//   P(t) = rho'(t0) t^3 + (2 rho(t0) - rho'(t0) t0) t^2 - 3 K t + K t0
// (from r'(t) = 0 multiplied by t^2 (t - t0)^3). At t -> t0 within a piece r
// tends to rho''; on an unbounded piece r tends to 2a (0 on twin.b's plateau
// and twin.a's tail). Returns a negative value for other shapes.
double twin_r_sup_exact(const TwinPenalty& pen, double tau, double t0);
#ifdef SPARSENAL_DEFINE_NEWTON
double twin_r_sup_exact(const TwinPenalty& pen, double tau, double t0) {
  if (pen.variant != 0 && pen.variant != 1) return -1.0;
  const double r0 = pen.rho(t0), d0 = pen.rho_prime(t0);
  // Points with |t - t0| <= near are not evaluated: there the quotient loses
  // accuracy to cancellation (at |t - t0| = 1e-4 max(t0, tau) its relative
  // rounding error is about 1e-8, covered by the caller's 1e-6 inflation).
  // Within that window r(t) is a weighted average of rho'' over [t, t0]
  // (Taylor's theorem with integral remainder), so it is bounded by the
  // supremum of rho'' over [t0 - near, t0 + near], added below piece by piece
  // (on both sides of every piece boundary).
  const double near = 1e-4 * std::max(t0, tau);
  double best = 0.0;
  auto offer = [&](double t) {
    const double d = t - t0;
    if (!(t >= 0.0) || !std::isfinite(t) || std::abs(d) <= near) return;
    best = std::max(best, 2.0 * (pen.rho(t) - r0 - d0 * d) / (d * d));
  };
  struct Quad { double lo, hi, a, b, c; };
  std::vector<Quad> pieces;
  const double it2 = 1.0 / (tau * tau);
  pieces.push_back({0.0, pen.variant == 0 ? (4.0 / 3.0) * tau : 1.5 * tau, -it2, 2.0 / tau, 0.0});
  if (pen.variant == 1) {
    pieces.push_back({1.5 * tau, 2.0 * tau, it2, -4.0 / tau, 4.5});
    pieces.push_back({2.0 * tau, std::numeric_limits<double>::infinity(), 0.0, 0.0, 0.5});
  }
  // limits at t0 on both sides (rho'' of the adjacent pieces)
  best = std::max(best, pen.rho_second(t0));
  for (const Quad& q : pieces) {
    // pieces meeting the window [t0 - near, t0 + near]: their rho'' (2a)
    if (t0 + near >= q.lo && t0 - near <= q.hi) best = std::max(best, 2.0 * q.a);
    offer(q.lo);
    if (std::isfinite(q.hi)) offer(q.hi); else best = std::max(best, 2.0 * q.a);
    const double B = 2.0 * q.a * t0 + q.b - d0;
    const double C = q.a * t0 * t0 + q.b * t0 + q.c - r0;
    if (B != 0.0) {
      const double t = t0 - 2.0 * C / B;
      if (t > q.lo && t < q.hi) offer(t);
    }
  }
  if (pen.variant == 0) {
    const double lo = (4.0 / 3.0) * tau, K = pen.d_a();
    offer(lo);
    // the tail meets the window: its rho'' = 2K/t^3 is largest at the
    // window's (or the tail's) left end; written with the tail formula, since
    // rho_second(lo) returns the parabola's curvature at the knot
    if (t0 + near >= lo) {
      const double tl = std::max(t0 - near, lo);
      best = std::max(best, 2.0 * K / (tl * tl * tl));
    }
    // real roots of c3 t^3 + c2 t^2 + c1 t + c0
    const double c3 = d0, c2 = 2.0 * r0 - d0 * t0, c1 = -3.0 * K, c0 = K * t0;
    std::vector<double> roots;
    if (std::abs(c3) > 1e-300) {
      Eigen::Matrix3d comp = Eigen::Matrix3d::Zero();
      comp(0, 0) = -c2 / c3; comp(0, 1) = -c1 / c3; comp(0, 2) = -c0 / c3;
      comp(1, 0) = 1.0; comp(2, 1) = 1.0;
      Eigen::EigenSolver<Eigen::Matrix3d> es(comp, false);
      for (int i = 0; i < 3; ++i) {
        const std::complex<double> z = es.eigenvalues()(i);
        if (std::abs(z.imag()) <= 1e-8 * std::max(1.0, std::abs(z.real()))) roots.push_back(z.real());
      }
    } else if (std::abs(c2) > 1e-300) {
      const double disc = c1 * c1 - 4.0 * c2 * c0;
      if (disc >= 0.0) { roots.push_back((-c1 + std::sqrt(disc)) / (2.0 * c2)); roots.push_back((-c1 - std::sqrt(disc)) / (2.0 * c2)); }
    } else if (c1 != 0.0) roots.push_back(-c0 / c1);
    for (double t : roots) {
      // polish the root by Newton steps on P, then offer it
      for (int it = 0; it < 3; ++it) {
        const double P = ((c3 * t + c2) * t + c1) * t + c0, dP = (3.0 * c3 * t + 2.0 * c2) * t + c1;
        if (dP == 0.0) break;
        t -= P / dP;
      }
      if (t > lo) offer(t);
    }
  }
  return best;
}
#endif

// Curvature of a quadratic majorizer of rho at t0 > tau that is valid for
// every t0, used by the local-model certificate (coef_certificate.h) and,
// through twin_kappa_sharp below, by the structured and Huber TWIN stages. For
// twin.a and twin.b it is the exact supremum from twin_r_sup_exact (checked
// against a 7e5-point grid for t0 in (tau, 1e6 tau]: never below it; and by
// test-coef-certificate-gap.R for t0 within 1e-13 relative of each knot), inflated
// by 1e-6 relative; for the internal shapes it falls back to the construction
// of the former grid routine with added grids: a 400-point uniform grid on
// [0, T], T = max(t0, 2 tau) + 4 tau, a 2001-point grid on [0, 2.5 tau] (the
// mountain) and a 401-point geometric grid on [1e-3 tau, T], points within
// 1e-4 max(t0, tau) of t0 skipped, inflated by 2 percent (a uniform grid
// alone misses the mountain once t0 exceeds about 80 tau). Always capped at
// sup rho'', which is always valid. The Cox band (cox_twin_band_quad in
// src/cox.cpp) also calls it for t0 in [0.98 tau, tau], where it is still valid.
inline double twin_kappa_majorant(const TwinPenalty& pen, double tau, double kappa, double t0) {
  // twin.a and twin.b: the exact supremum (closed form per piece), inflated
  // by 1e-6 relative against rounding; the grid below is kept for the other
  // (internal) shapes.
  const double ex = twin_r_sup_exact(pen, tau, t0);
  if (ex >= 0.0) return std::min(kappa, (1.0 + 1e-6) * ex + 1e-12 / (tau * tau));
  const double r0 = pen.rho(t0), d0 = pen.rho_prime(t0);
  const double hi = std::max(t0, 2.0 * tau) + 4.0 * tau;
  const double skip = 1e-4 * std::max(t0, tau);
  double best = std::max(pen.rho_second(t0), 0.0);
  auto offer = [&](double t) {
    const double dt = t - t0;
    if (std::abs(dt) <= skip) return;
    best = std::max(best, 2.0 * (pen.rho(t) - r0 - d0 * dt) / (dt * dt));
  };
  for (int k = 0; k <= 400; ++k) offer(hi * k / 400.0);
  for (int k = 0; k <= 2000; ++k) offer(2.5 * tau * k / 2000.0);
  const double lo = 1e-3 * tau, lr = std::log(hi / lo);
  for (int k = 0; k <= 400; ++k) offer(lo * std::exp(lr * k / 400.0));
  const double A = pen.rho(hi) - r0, Bs = -d0, dh = hi - t0;
  double tail = 2.0 * (A + Bs * dh) / (dh * dh);
  if (A < 0.0 && Bs > 0.0 && -2.0 * A / Bs > dh) tail = Bs * Bs / (-2.0 * A);
  best = std::max(best, tail);
  return std::min(kappa, 1.02 * best + 1e-12 / (tau * tau));
}

// The pre-November-2026 twin_kappa_sharp, kept only for the alternative in
// twin_kappa_sharp below: the supremum of r(t) on a 400-point uniform grid
// over [0, max(t0, 2 tau) + 4 tau] plus a closed-form bound beyond, inflated
// by 2 percent. It is below the supremum for t0 beyond about 84 tau (twin.b)
// and 110 tau (twin.a), so it must not be used alone.
inline double twin_kappa_grid_legacy(const TwinPenalty& pen, double tau, double kappa, double t0) {
  const double r0 = pen.rho(t0), d0 = pen.rho_prime(t0);
  const double hi = std::max(t0, 2.0 * tau) + 4.0 * tau;
  double best = std::max(pen.rho_second(t0), 0.0);
  const int K = 400;
  for (int k = 0; k <= K; ++k) {
    const double t = hi * k / K, dt = t - t0;
    if (std::abs(dt) <= 1e-9 * tau) continue;
    best = std::max(best, 2.0 * (pen.rho(t) - r0 - d0 * dt) / (dt * dt));
  }
  const double A = pen.rho(hi) - r0, Bs = -d0, dh = hi - t0;
  double tail = 2.0 * (A + Bs * dh) / (dh * dh);
  if (A < 0.0 && Bs > 0.0 && -2.0 * A / Bs > dh) tail = Bs * Bs / (-2.0 * A);
  best = std::max(best, tail);
  return std::min(kappa, 1.02 * best + 1e-12 / (tau * tau));
}

// Curvature of the sharp quadratic majorizer used by the majorize-minimize
// stages of generalized and group fused TWIN (groupfused_twin.h) and of the
// Huber TWIN stages of fit_robust (src/robust_paths.cpp): the smallest k
// (up to the inflation of twin_kappa_majorant) with
//   rho(t) <= rho(t0) + rho'(t0)(t - t0) + k (t - t0)^2 / 2  for all t >= 0,
// t0 > tau, where rho'(t0) <= 0 (de Leeuw and Lange, 2009, sharp quadratic
// majorization). Until November 2026 this was a separate routine that took
// the supremum of r(t) on a 400-point uniform grid over
// [0, max(t0, 2 tau) + 4 tau], inflated by 2 percent; for t0 beyond about
// 110 tau (twin.a) and 84 tau (twin.b) that grid stepped over the mountain
// near tau and returned a curvature below the supremum (by up to a factor
// 1e6 for twin.b at t0 = 1e3 tau), so the quadratic was not a majorizer
// there. It is now the closed-form supremum shared with the local-model
// certificate, never below the supremum.
//
// Author's choice: below the failure range the old grid
// value was valid but up to 2 percent (twin.b) or 26 percent (twin.a) larger,
// so replacing it changes the stage iterates there too. To keep the old
// stages wherever the old value was valid, replace the return line below by
//   return std::max(twin_kappa_grid_legacy(pen, tau, kappa, t0), twin_kappa_majorant(pen, tau, kappa, t0));
inline double twin_kappa_sharp(const TwinPenalty& pen, double tau, double kappa, double t0) {
  return twin_kappa_majorant(pen, tau, kappa, t0);
}

}  // namespace sparsenal

#endif  // SPARSENAL_PENALTY_TWIN_H
