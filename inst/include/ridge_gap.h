#ifndef SPARSENAL_RIDGE_GAP_H
#define SPARSENAL_RIDGE_GAP_H

// Duality gap of a loss L plus sum_j {s_j |x_j| + q_j x_j^2 / 2}, q_j > 0.
//
// Let u be the gradient of the loss in the linear predictor t, g = A'u, with
// g_j = 0 for the unpenalized coefficients (projection or refit by the caller).
// The point theta u is feasible for the dual for every theta, since the
// conjugate of s |x| + q x^2 / 2 at z is (|z| - s)_+^2 / (2 q), which is
// finite. The gap is therefore, for every theta in [0, 1],
//   G(theta) = FY(theta) + sum_j {s_j |x_j| + q_j x_j^2 / 2 + theta x_j g_j
//                                 + (theta |g_j| - s_j)_+^2 / (2 q_j)},
// FY(theta) = L(t) + L*(theta u) - theta u't, which is zero at theta = 1.
// Each term of the sum is nonnegative by the Fenchel-Young inequality.
// G is convex in theta; minimum() returns its smallest value found, which is a
// valid bound whichever theta it belongs to.

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace sparsenal {

class RidgeGapTerms {
 public:
  void add(double x, double g, double s, double q) { terms.push_back(Term{x, g, s, q}); }
  double at(double theta) const {
    double v = 0.0;
    for (const Term& a : terms) v += value(a, theta);
    return v;
  }
  // enough: a value at which the search ends.
  template <class FY>
  double minimum(const FY& fy, double enough) const {
    double best = at(1.0);
    if (best <= enough) return best;
    const auto f = [&](double t) { const double v = fy(t) + at(t); if (v < best) best = v; return v; };
    double top = 1.0;                  // largest theta with theta |g_j| <= s_j where x_j = 0
    for (const Term& a : terms) if (a.x == 0.0 && std::abs(a.g) > a.s) top = std::min(top, a.s / std::abs(a.g));
    f(top);
    const double ratio = 0.5 * (std::sqrt(5.0) - 1.0);
    double lo = std::max(0.0, 1.0 - 4.0 * (1.0 - top) - 1e-3), hi = 1.0;
    double a = hi - ratio * (hi - lo), b = lo + ratio * (hi - lo), fa = f(a), fb = f(b);
    for (int k = 0; k < 60 && best > enough && hi - lo > 1e-12; ++k) {
      if (!(fa > fb)) { hi = b; b = a; fb = fa; a = hi - ratio * (hi - lo); fa = f(a); }
      else { lo = a; a = b; fa = fb; b = lo + ratio * (hi - lo); fb = f(b); }
    }
    return best;
  }

 private:
  struct Term { double x, g, s, q; };
  std::vector<Term> terms;
  // For theta |g| > s and x of the sign of -g the term is the square
  // (q |x| - (theta |g| - s))^2 / (2 q); the sum of its parts would cancel.
  static double value(const Term& a, double theta) {
    const double z = -theta * a.g, x = std::abs(a.x), over = std::abs(z) - a.s;
    if (a.x != 0.0 && z * a.x > 0.0) {
      if (over > 0.0) { const double d = a.q * x - over; return d * d / (2.0 * a.q); }
      return x * (0.5 * a.q * x - over);
    }
    const double e = std::max(0.0, over);
    return a.s * x + 0.5 * a.q * x * x + std::abs(z) * x + e * e / (2.0 * a.q);
  }
};

}  // namespace sparsenal
#endif
