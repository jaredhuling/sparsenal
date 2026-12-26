#ifndef SPARSENAL_ENGINE_GAP_H
#define SPARSENAL_ENGINE_GAP_H
// The coefficient certificate's first evaluation of a Gaussian point, taken
// by the engine that returned it. The certificate
// (coef_certificate.h, coef_certify_point) starts every point by forming
// r = A x - b and g = A'r, two O(n p) products, and the relative gap of the
// point's local convex model (coef_model_gap). An engine that has just
// certified the point holds both: its maintained residual and the full
// gradient of its own stationarity check. On wide designs this evaluation
// was a quarter to a third of a Gaussian MCP fit (n = 1000, p = 30,000); the
// R layer now reads the engine's gap and refines, as before, only the points
// whose residual passed and whose gap did not (and the points without an
// engine gap). The gap is the same function of the same point; only the
// rounding of r and g differs (a running residual against a fresh product).
// SSNAL_ENGINE_GAP=0 returns no engine gaps (A/B).
#include "coef_certificate.h"
#include <Rcpp.h>
#include <cmath>
#include <cstdlib>
#include <limits>

namespace sparsenal {

inline bool engine_gap_enabled() {
  const char* e = std::getenv("SSNAL_ENGINE_GAP");   // read per call (tests switch it)
  return !(e && e[0] == '0');
}

// Relative local gap at x from rr = A x - b and g = A'rr (theta: SSL only).
template <typename Design>
inline double engine_point_gap(const Design& A, const CoefPenaltySpec& S, const VectorXd& x,
                               const VectorXd& rr, const VectorXd& g, double lam,
                               double theta = std::numeric_limits<double>::quiet_NaN()) {
  const double F = 0.5 * rr.squaredNorm() + coef_penalty_value(S, x, lam, theta);
  CoefLocalModel M = coef_local_model(S, x, lam, theta);
  CoefProjCache pc;
  M.proj = &pc;
  return coef_model_gap(A, x, rr, g, S, M, F, nullptr).relative;
}

// Adds engine_gap and engine_rss (first nl points) to an engine's result
// when at least one point has an engine gap.
inline void engine_gap_output(Rcpp::List& out, const VectorXd& egap, const VectorXd& erss, int nl) {
  if (egap.size() < nl || erss.size() < nl || nl == 0) return;
  bool any = false;
  for (int j = 0; j < nl; ++j) any = any || std::isfinite(egap(j));
  if (!any) return;
  out["engine_gap"] = VectorXd(egap.head(nl));
  out["engine_rss"] = VectorXd(erss.head(nl));
}

}  // namespace sparsenal
#endif
