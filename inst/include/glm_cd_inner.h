#ifndef SPARSENAL_GLM_CD_INNER_H
#define SPARSENAL_GLM_CD_INNER_H

#include "mcp_face.h"
#include "sparsenal_types.h"
#include "sparse_design.h"
#include "sparse_pairs.h"
#include "ssnal_engine.h"   // SsnalResult (returned for a drop-in interface)
#include "glm_prof.h"       // PROF (env-gated; inert unless SSNAL_GLM_PROF set)
#include "penalty_twin.h"   // TWIN exact coordinate minimizer (prox_scalar)
#include <vector>
#include <cmath>
#include <limits>
#include <cstdlib>
#include <type_traits>

namespace sparsenal {

// ---------------------------------------------------------------------------
// Safeguarded Anderson acceleration for the active-set fixed-point cycle.
// Online type-II Anderson acceleration of the active-set CD cycle, objective-
// safeguarded so it cannot change the fixed point: every sweep, snapshot beta
// restricted to the (stable, within one active-cycle entry) aset; once K+1
// snapshots are available, extrapolate via the regularized least-squares
// combination of the K difference vectors, and accept the extrapolated
// iterate ONLY if it strictly lowers the exact subproblem objective. The
// profiling and benchmark evidence is recorded in the external remediation log.
// Discardable: this block is the entire feature; deleting the aa_on() guard
// site + this function restores byte-identical behavior.
inline bool glm_aa_on(bool default_on) {
  // Enabled by default after matched-path benchmarks showed 1.26x-1.87x gains
  // across tall/wide canonical binomial and Poisson paths with unchanged KKT.
  // Non-canonical paths default off because their short active cycles did not
  // amortize the safeguard. Keep an environment escape hatch for diagnosis and
  // A/B regression measurements.
  const char* e = std::getenv("SSNAL_GLM_AA");
  return e ? std::atoi(e) != 0 : default_on;
}
static const int kGlmAaK = 5;   // K difference vectors (K+1 = 6 snapshots)

// ---------------------------------------------------------------------------
// Exact MCP coordinate minimization. For coordinate curvature d > 0 and
// partial residual correlation g, minimize over all real b
//     h(b) = d b^2 / 2 - g b + MCP(|b|; l, gamma),
//     MCP(t) = l t - t^2/(2 gamma) for t <= gamma l,  gamma l^2/2 beyond.
// The minimizer has the sign of g, so with a = |g| and t = |b| >= 0:
//   t in [0, gamma l]: h = (d - 1/gamma) t^2/2 - (a - l) t, stationary at
//                      t1 = (a - l)/(d - 1/gamma) when d > 1/gamma and a > l;
//                      for d <= 1/gamma h is concave there, so its minimum is
//                      an endpoint (0 or gamma l);
//   t >= gamma l:      h = d t^2/2 - a t + gamma l^2/2, minimized at
//                      t2 = max(a/d, gamma l).
// Evaluating h at the admissible candidates {0, t1, gamma l, t2} gives the
// GLOBAL one-dimensional minimizer for every d > 0, including d gamma <= 1
// where the Breheny-Huang (2011) firm-threshold formula is not a minimizer.
// Ties go to the smaller |b| (exact zero preferred). Each update therefore
// never increases the subproblem objective, which is what the monotone CD
// argument needs; it reduces to the firm threshold when d gamma > 1.
inline double mcp_penalty_scalar(double t, double l, double gamma) {
  t = std::abs(t);
  return (t <= gamma * l) ? (l * t - t * t / (2.0 * gamma)) : (gamma * l * l / 2.0);
}
inline double mcp_coordinate_min(double g, double d, double l, double gamma) {
  const double a = std::abs(g);
  if (a == 0.0) return 0.0;
  const double knot = gamma * l;
  auto h = [&](double t) { return 0.5 * d * t * t - a * t + mcp_penalty_scalar(t, l, gamma); };
  double best_t = 0.0, best_h = 0.0;              // h(0) = 0
  auto consider = [&](double t) {
    const double v = h(t);
    if (v < best_h || (v == best_h && t < best_t)) { best_h = v; best_t = t; }
  };
  const double curv = d - 1.0 / gamma;
  if (curv > 0.0 && a > l) consider(std::min((a - l) / curv, knot));
  consider(knot);
  consider(std::max(a / d, knot));
  return (g > 0.0 ? best_t : -best_t);
}

// ---------------------------------------------------------------------------
// Restricted Newton steps for MCP-penalized least squares on the active set.
//
// The subproblem is F(b) = 1/2 b'Gb - c'b + sum_j MCP(|b_j|; l_j, gamma). On
// the active set A of the current point bA (all nonzero) each coordinate has
// a region: concave when |b_j| < gamma l_j, flat otherwise (l_j = 0 is always
// flat). Inside the cell of points with the same signs and regions, F
// restricted to A is the quadratic
//     1/2 u'G_AA u - c_A'u + sum_{concave} (l_j |u_j| - u_j^2/(2 gamma)) + const,
// with Hessian H = G_AA - (1/gamma) diag(concave) and stationary point
// H u = c_A - l s_concave (s = sign). When H is positive definite that point
// minimizes the cell quadratic, and F decreases monotonically along the
// segment to it, because F equals the cell quadratic on the closed cell.
//
// If the Newton point leaves the cell, the step stops at the first cell
// boundary on the segment (F still decreases), and the blocking coordinate
// changes cell: a coordinate reaching zero is fixed at zero and leaves the
// system, one reaching gamma l_j switches region. The system is then
// refactored and solved again, up to `max_pivots` times, which is a primal
// active-set method on the restricted problem; every segment lowers F. The
// objective change is also checked explicitly against rounding.
//
// Inputs are restricted to A. Returns moved = false when the first system is
// not positive definite (the MCP cell is locally nonconvex), a solve is not
// finite, or the admissible movement is negligible; full = true when the
// final system's Newton point was reached (a stationary point of F over the
// final support, inside its cell). With allow_partial = false (see
// mcp_partial_newton_after) only the full step of the first system is taken, so
// signs and regions are unchanged; any other outcome is moved = false.
struct McpNewtonStep { bool moved = false, full = false, indefinite = false; int pivots = 0; };
// Factor of the first Newton system, kept across restricted Newton attempts
// that share one weighted Gram (one frozen-weight window of the GLM outer
// loop; see GlmWindowGram). It is keyed on the support A of the attempt: the
// first system of the lasso step is G_AA itself, so an attempt on the same
// support in the same window has the same matrix and the same factor.
struct NewtonFactorCache {
  bool valid = false;
  std::vector<int> key;
  Eigen::LLT<MatrixXd> llt;
  // Factor updates: the factor of G[S, S] for the window's Gram G
  // and the last system's support S, repaired to the next system's support
  // instead of refactored (lasso_newton_factor_update_enabled below).
  CholFactor upd;
  void reset() { valid = false; key.clear(); upd.reset(); }
};
// Factor updates in the lasso restricted Newton step. Within one
// frozen-weight window the systems of the lasso step are principal blocks
// G[S, S] of the window's Gram (see GlmWindowGram), for the support S of each
// attempt and of each pivot (a coordinate reaching zero leaves S). The
// factor of the previous system is repaired to the new support, a dropped
// coordinate by an O(|S|^2) rank-one update and an entering one by bordering
// from the Gram's entries (O(|S|^2)), instead of a fresh O(|S|^3 / 3)
// factorization per system. On the census binomial large path (n = 5000,
// |S| up to 1900) the 298 attempts of the default fit spent 28 s in
// factorizations. The repair rule is that of the certificate's polish (at
// most |S| / 4 changes, a fresh factor after 2|S| + 16 repairs), and the
// pivot test on the factor's diagonal is unchanged. The step is accepted
// only when it lowers the subproblem objective, as before.
// SSNAL_GLM_NEWTON_FACTOR_UPDATE=0 restores a factorization per system.
inline bool lasso_newton_factor_update_enabled() {
  const char* e = std::getenv("SSNAL_GLM_NEWTON_FACTOR_UPDATE");
  return !(e && std::atoi(e) == 0);
}
inline double mcp_restricted_objective(const MatrixXd& GAA, const VectorXd& cA,
    const VectorXd& u, const VectorXd& lA, double gamma) {
  double f = 0.5 * u.dot(GAA * u) - cA.dot(u);
  for (int t = 0; t < u.size(); ++t) f += mcp_penalty_scalar(u(t), lA(t), gamma);
  return f;
}
inline int mcp_newton_max_pivots() {
  static const int k = [] { const char* e = std::getenv("SSNAL_MCP_NEWTON_PIVOTS");
    return e ? std::max(0, std::atoi(e)) : 8; }();
  return k;
}
// Sweeps of one coordinate-descent solve after which partial (truncated,
// pivoting or block) Newton moves are allowed. Before that, only a full step
// that keeps every sign and region is taken: it lands on the minimizer of the
// current cell, which is where coordinate descent converges when it stays in
// that cell. Partial moves can change cells (and so, on a nonconvex problem,
// the local solution reached), and are reserved for subproblems on which
// coordinate descent is slow: nearly singular active sets, such as the
// saturated tail of a square design, where coordinate descent alone needed up
// to 10^5 sweeps per lambda. The threshold of 100 sweeps was chosen on the
// n = p = 1000 Gaussian design (about 30 s against 90 to 180 s at 300 and
// 1000 sweeps), with no change in the objective gaps on the tall designs.
inline int mcp_partial_newton_after() {
  static const int k = [] { const char* e = std::getenv("SSNAL_MCP_PARTIAL_AFTER");
    return e ? std::max(0, std::atoi(e)) : 100; }();
  return k;
}
McpNewtonStep mcp_active_newton(const MatrixXd& GAA, const VectorXd& cA,
    VectorXd& bA, const VectorXd& lA, double gamma, bool allow_partial,
    NewtonFactorCache* fcache = nullptr, const std::vector<int>* fkey = nullptr);
#ifdef SPARSENAL_DEFINE_NEWTON
McpNewtonStep mcp_active_newton(const MatrixXd& GAA, const VectorXd& cA,
    VectorXd& bA, const VectorXd& lA, double gamma, bool allow_partial,
    NewtonFactorCache* fcache, const std::vector<int>* fkey) {
  McpNewtonStep out;
  const int a = bA.size();
  if (a == 0) return out;
  const bool full_only = !allow_partial;
  const int max_pivots = full_only ? 0 : mcp_newton_max_pivots();
  // region: 0 fixed at zero, 1 concave, 2 flat, 3 frozen at its current
  // nonzero value (block Newton; see below)
  std::vector<char> rg(a);
  for (int t = 0; t < a; ++t)
    rg[t] = (lA(t) > 0.0 && std::abs(bA(t)) < gamma * lA(t)) ? 1 : 2;
  VectorXd cur = bA;
  bool frozen_mode = false;
  for (int piv = 0; piv <= max_pivots; ++piv) {
    std::vector<int> F, X;
    for (int t = 0; t < a; ++t) {
      if (rg[t] == 1 || rg[t] == 2) F.push_back(t);
      else if (rg[t] == 3) X.push_back(t);
    }
    const int f = (int)F.size();
    if (f == 0) { out.full = !frozen_mode; break; }
    MatrixXd H(f, f);
    VectorXd rhs(f);
    for (int u = 0; u < f; ++u) {
      const int tu = F[u];
      for (int v = 0; v < f; ++v) H(v, u) = GAA(F[v], tu);
      // Coordinates outside F: zeros contribute nothing to c - G u; frozen
      // nonzero coordinates move to the right-hand side.
      double r = cA(tu);
      for (int t : X) r -= GAA(tu, t) * cur(t);
      rhs(u) = r;
      if (rg[tu] == 1) {
        H(u, u) -= 1.0 / gamma;
        rhs(u) -= lA(tu) * (cur(tu) > 0.0 ? 1.0 : -1.0);
      }
    }
    // The cached factor applies to the first system of an attempt only when
    // every coordinate is free and none is concave with a finite gamma (the
    // lasso step, gamma = 1e300): that system is then G_AA on the support.
    const bool cacheable = fcache && fkey && piv == 0 && !frozen_mode && f == a &&
                           gamma >= 1e300;
    // A cacheable factor is computed in place in the cache, so no second
    // copy of it is ever held.
    Eigen::LLT<MatrixXd> llt_local;
    Eigen::LLT<MatrixXd>* lp = cacheable ? &fcache->llt : &llt_local;
    bool ok;
    if (cacheable && fcache->valid && fcache->key == *fkey) {
      ok = true;
      diag_work(Work::glm_newton_factor_reused);
    } else {
      kernel_factorize(*lp,H);
      ok = lp->info() == Eigen::Success;
      if (ok) {
        // Reject numerically singular factors: the smallest pivot relative to
        // the largest diagonal entry of H bounds how far the step can be trusted.
        const auto Ld = lp->matrixLLT().diagonal();
        const double hmax = H.diagonal().cwiseAbs().maxCoeff();
        ok = Ld.minCoeff() > 0.0 && Ld.minCoeff() * Ld.minCoeff() > 1e-12 * hmax;
      }
      if (cacheable) { fcache->valid = ok; fcache->key = *fkey; }
    }
    const Eigen::LLT<MatrixXd>& llt = *lp;
    if (!ok) {
      // A nonconvex cell (G_AA - D/gamma indefinite). Block Newton instead:
      // freeze the concave coordinates at their current values and solve for
      // the flat ones, whose block G_FF is positive semidefinite; the cell
      // quadratic is convex in that block, so the same descent argument
      // holds. Coordinate descent then moves the frozen ones.
      if (frozen_mode || full_only) { if (piv == 0) out.indefinite = true; break; }
      bool any = false;
      for (int t = 0; t < a; ++t) if (rg[t] == 1) { rg[t] = 3; any = true; }
      if (!any) { out.indefinite = true; break; }
      frozen_mode = true;
      out.indefinite = true;
      --piv;
      continue;
    }
    const VectorXd bN = llt.solve(rhs);
    if (!bN.allFinite()) break;
    // Largest step s in (0, 1] keeping every free coordinate in its cell,
    // written in the oriented coordinate v = sign(cur) b(s) = |cur| + s m.
    double s = 1.0; int block = -1, kind = 0;   // kind 1: zero, 2: to flat, 3: to concave
    for (int u = 0; u < f; ++u) {
      const int t = F[u];
      if (!(lA(t) > 0.0)) continue;              // unpenalized: no cell boundary
      const double sg = cur(t) > 0.0 ? 1.0 : -1.0;
      const double v0 = std::abs(cur(t));
      const double m = sg * (bN(u) - cur(t));
      const double knot = gamma * lA(t);
      if (m < 0.0) {
        const double sz = v0 / (-m);
        if (sz < s) { s = sz; block = t; kind = 1; }
        if (rg[t] == 2) {
          const double sk = (v0 - knot) / (-m);
          if (sk < s) { s = sk; block = t; kind = 3; }
        }
      } else if (m > 0.0 && rg[t] == 1) {
        const double sk = (knot - v0) / m;
        if (sk < s) { s = sk; block = t; kind = 2; }
      }
    }
    if (s < 0.0) s = 0.0;
    for (int u = 0; u < f; ++u) cur(F[u]) += s * (bN(u) - cur(F[u]));
    if (block < 0) { out.full = !frozen_mode; break; }
    // Move the blocking coordinate across its boundary; snap rounding. In
    // block mode a flat coordinate reaching the knot is frozen there.
    if (kind == 1) { cur(block) = 0.0; rg[block] = 0; }
    else if (kind == 2) { rg[block] = 2; }
    else { rg[block] = frozen_mode ? 3 : 1; }
    for (int u = 0; u < f; ++u) {
      const int t = F[u];
      if ((rg[t] == 1 || rg[t] == 2) && lA(t) > 0.0 &&
          std::abs(cur(t)) <= 1e-14 * (1.0 + std::abs(bA(t)))) {
        cur(t) = 0.0; rg[t] = 0;
      }
    }
    ++out.pivots;
  }
  if (full_only && !out.full) return out;
  const double f0 = mcp_restricted_objective(GAA, cA, bA, lA, gamma);
  const double f1 = mcp_restricted_objective(GAA, cA, cur, lA, gamma);
  if (!std::isfinite(f1) || !(f1 < f0 - 1e-15 * (1.0 + std::abs(f0)))) { out.full = false; return out; }
  bA = cur;
  out.moved = true;
  return out;
}
#endif

// Lasso restricted Newton step with factor updates (see
// lasso_newton_factor_update_enabled): mcp_active_newton above for the lasso
// step on a window Gram, with the factor of each system repaired from the
// previous one. Kept out of line, as a separate function, so that the code
// generated for mcp_active_newton and its callers (MCP among them) is the
// base code: with the update block inlined into mcp_active_newton, the MCP
// coordinate-descent loop of the same instantiation ran about 28% slower with
// identical iterates.
McpNewtonStep lasso_active_newton_update(const MatrixXd& GAA, const VectorXd& cA,
    VectorXd& bA, const VectorXd& lA, double gamma, bool allow_partial,
    NewtonFactorCache* fcache = nullptr, const std::vector<int>* fkey = nullptr,
    const MatrixXd* Gwin = nullptr);
#ifdef SPARSENAL_DEFINE_NEWTON
McpNewtonStep lasso_active_newton_update(const MatrixXd& GAA, const VectorXd& cA,
    VectorXd& bA, const VectorXd& lA, double gamma, bool allow_partial,
    NewtonFactorCache* fcache, const std::vector<int>* fkey,
    const MatrixXd* Gwin) {
  McpNewtonStep out;
  const int a = bA.size();
  if (a == 0) return out;
  // The lasso step (gamma = 1e300, every coordinate in the concave region
  // with curvature correction 1e-300, which leaves G unchanged) with the
  // window's Gram Gwin and the attempt's global indices fkey.
  CholFactor* cfu = (fcache && fkey && Gwin && gamma >= 1e300) ? &fcache->upd : nullptr;
  const bool full_only = !allow_partial;
  const int max_pivots = full_only ? 0 : mcp_newton_max_pivots();
  // region: 0 fixed at zero, 1 concave, 2 flat, 3 frozen at its current
  // nonzero value (block Newton; see below)
  std::vector<char> rg(a);
  for (int t = 0; t < a; ++t)
    rg[t] = (lA(t) > 0.0 && std::abs(bA(t)) < gamma * lA(t)) ? 1 : 2;
  VectorXd cur = bA;
  bool frozen_mode = false;
  for (int piv = 0; piv <= max_pivots; ++piv) {
    std::vector<int> F, X;
    for (int t = 0; t < a; ++t) {
      if (rg[t] == 1 || rg[t] == 2) F.push_back(t);
      else if (rg[t] == 3) X.push_back(t);
    }
    const int f = (int)F.size();
    if (f == 0) { out.full = !frozen_mode; break; }
    // Factor-update route: the system is G[S, S] with S the global indices
    // of F; its factor is repaired from the previous system's.
    VectorXd bN;
    bool via_upd = false;
    if (cfu && !frozen_mode) {
      std::vector<int> S(f);
      for (int u = 0; u < f; ++u) S[u] = (*fkey)[F[u]];
      std::vector<int> Ss = S;
      std::sort(Ss.begin(), Ss.end());
      bool ok = false;
      if (cfu->valid()) {
        const std::vector<int>& prev = cfu->sorted_set();
        std::vector<int> drops, adds;
        std::set_difference(prev.begin(), prev.end(), Ss.begin(), Ss.end(), std::back_inserter(drops));
        std::set_difference(Ss.begin(), Ss.end(), prev.begin(), prev.end(), std::back_inserter(adds));
        if ((int)(drops.size() + adds.size()) <= std::max(1, f / 4) &&
            cfu->repairs_since_factor() <= 2L * f + 16) {
          ok = true;
          for (int j : drops) if (!cfu->drop(j)) { ok = false; break; }
          if (ok) for (int j : adds) if (!cfu->append(*Gwin, j, 0.0)) { ok = false; break; }
          ok = ok && cfu->sorted_set() == Ss;
          // Drift check of the repaired factor (the carried-factor test, O(f^2)):
          // refactor when its backward error against
          // G[S, S] exceeds kCholCarryBackwardTol.
          if (ok && cfu->repairs_since_factor() > 0 &&
              !(cfu->backward_error(*Gwin, 0.0, VectorXd::Zero(f)) <= kCholCarryBackwardTol)) {
            ok = false;
            diag_work(Work::glm_newton_factor_drift);
          }
          if (ok) diag_work(Work::glm_newton_factor_repaired);
        }
      }
      if (!ok) {
        ok = cfu->factorize(*Gwin, Ss, 0.0, VectorXd::Zero(f));
        if (ok) diag_work(Work::glm_newton_factor_refactored);
      }
      if (ok) {
        // The pivot test of the route below, on the repaired factor.
        const VectorXd Ld = cfu->factor_diagonal();
        double hmax = 0.0;
        for (int u = 0; u < f; ++u) hmax = std::max(hmax, std::abs((*Gwin)(S[u], S[u])));
        ok = Ld.minCoeff() > 0.0 && Ld.minCoeff() * Ld.minCoeff() > 1e-12 * hmax;
      }
      if (ok) {
        // Right-hand side as below (no frozen coordinate in this route), in
        // sorted global order for the factor.
        std::vector<int> rank(f);
        {
          std::vector<int> ord(f);
          for (int u = 0; u < f; ++u) ord[u] = u;
          std::sort(ord.begin(), ord.end(), [&](int u, int v) { return S[u] < S[v]; });
          for (int q = 0; q < f; ++q) rank[ord[q]] = q;
        }
        VectorXd rs(f);
        for (int u = 0; u < f; ++u) {
          const int tu = F[u];
          double r = cA(tu);
          if (rg[tu] == 1) r -= lA(tu) * (cur(tu) > 0.0 ? 1.0 : -1.0);
          rs(rank[u]) = r;
        }
        const VectorXd w = cfu->solve_sorted(rs);
        bN.resize(f);
        for (int u = 0; u < f; ++u) bN(u) = w(rank[u]);
        via_upd = true;
      } else {
        cfu->reset();
      }
    }
    MatrixXd H(via_upd ? 0 : f, via_upd ? 0 : f);
    VectorXd rhs(via_upd ? 0 : f);
    if (!via_upd) {
    for (int u = 0; u < f; ++u) {
      const int tu = F[u];
      for (int v = 0; v < f; ++v) H(v, u) = GAA(F[v], tu);
      // Coordinates outside F: zeros contribute nothing to c - G u; frozen
      // nonzero coordinates move to the right-hand side.
      double r = cA(tu);
      for (int t : X) r -= GAA(tu, t) * cur(t);
      rhs(u) = r;
      if (rg[tu] == 1) {
        H(u, u) -= 1.0 / gamma;
        rhs(u) -= lA(tu) * (cur(tu) > 0.0 ? 1.0 : -1.0);
      }
    }
    // The cached factor applies to the first system of an attempt only when
    // every coordinate is free and none is concave with a finite gamma (the
    // lasso step, gamma = 1e300): that system is then G_AA on the support.
    const bool cacheable = fcache && fkey && piv == 0 && !frozen_mode && f == a &&
                           gamma >= 1e300;
    // A cacheable factor is computed in place in the cache, so no second
    // copy of it is ever held.
    Eigen::LLT<MatrixXd> llt_local;
    Eigen::LLT<MatrixXd>* lp = cacheable ? &fcache->llt : &llt_local;
    bool ok;
    if (cacheable && fcache->valid && fcache->key == *fkey) {
      ok = true;
      diag_work(Work::glm_newton_factor_reused);
    } else {
      kernel_factorize(*lp,H);
      ok = lp->info() == Eigen::Success;
      if (ok) {
        // Reject numerically singular factors: the smallest pivot relative to
        // the largest diagonal entry of H bounds how far the step can be trusted.
        const auto Ld = lp->matrixLLT().diagonal();
        const double hmax = H.diagonal().cwiseAbs().maxCoeff();
        ok = Ld.minCoeff() > 0.0 && Ld.minCoeff() * Ld.minCoeff() > 1e-12 * hmax;
      }
      if (cacheable) { fcache->valid = ok; fcache->key = *fkey; }
    }
    const Eigen::LLT<MatrixXd>& llt = *lp;
    if (!ok) {
      // A nonconvex cell (G_AA - D/gamma indefinite). Block Newton instead:
      // freeze the concave coordinates at their current values and solve for
      // the flat ones, whose block G_FF is positive semidefinite; the cell
      // quadratic is convex in that block, so the same descent argument
      // holds. Coordinate descent then moves the frozen ones.
      if (frozen_mode || full_only) { if (piv == 0) out.indefinite = true; break; }
      bool any = false;
      for (int t = 0; t < a; ++t) if (rg[t] == 1) { rg[t] = 3; any = true; }
      if (!any) { out.indefinite = true; break; }
      frozen_mode = true;
      out.indefinite = true;
      --piv;
      continue;
    }
    bN = llt.solve(rhs);
    }
    if (!bN.allFinite()) break;
    // Largest step s in (0, 1] keeping every free coordinate in its cell,
    // written in the oriented coordinate v = sign(cur) b(s) = |cur| + s m.
    double s = 1.0; int block = -1, kind = 0;   // kind 1: zero, 2: to flat, 3: to concave
    for (int u = 0; u < f; ++u) {
      const int t = F[u];
      if (!(lA(t) > 0.0)) continue;              // unpenalized: no cell boundary
      const double sg = cur(t) > 0.0 ? 1.0 : -1.0;
      const double v0 = std::abs(cur(t));
      const double m = sg * (bN(u) - cur(t));
      const double knot = gamma * lA(t);
      if (m < 0.0) {
        const double sz = v0 / (-m);
        if (sz < s) { s = sz; block = t; kind = 1; }
        if (rg[t] == 2) {
          const double sk = (v0 - knot) / (-m);
          if (sk < s) { s = sk; block = t; kind = 3; }
        }
      } else if (m > 0.0 && rg[t] == 1) {
        const double sk = (knot - v0) / m;
        if (sk < s) { s = sk; block = t; kind = 2; }
      }
    }
    if (s < 0.0) s = 0.0;
    for (int u = 0; u < f; ++u) cur(F[u]) += s * (bN(u) - cur(F[u]));
    if (block < 0) { out.full = !frozen_mode; break; }
    // Move the blocking coordinate across its boundary; snap rounding. In
    // block mode a flat coordinate reaching the knot is frozen there.
    if (kind == 1) { cur(block) = 0.0; rg[block] = 0; }
    else if (kind == 2) { rg[block] = 2; }
    else { rg[block] = frozen_mode ? 3 : 1; }
    for (int u = 0; u < f; ++u) {
      const int t = F[u];
      if ((rg[t] == 1 || rg[t] == 2) && lA(t) > 0.0 &&
          std::abs(cur(t)) <= 1e-14 * (1.0 + std::abs(bA(t)))) {
        cur(t) = 0.0; rg[t] = 0;
      }
    }
    ++out.pivots;
  }
  if (full_only && !out.full) return out;
  const double f0 = mcp_restricted_objective(GAA, cA, bA, lA, gamma);
  const double f1 = mcp_restricted_objective(GAA, cA, cur, lA, gamma);
  if (!std::isfinite(f1) || !(f1 < f0 - 1e-15 * (1.0 + std::abs(f0)))) { out.full = false; return out; }
  bA = cur;
  out.moved = true;
  return out;
}
#endif

// Sweeps of coordinate descent between restricted Newton attempts. A Newton
// attempt on an active set of size a costs about a^3/3 + a^2 (factor and
// objective checks) plus forming G_AA (`gram_cost`), and one CD sweep costs
// about `sweep_cost`; attempting only after that many sweeps' worth of work
// keeps the Newton work below the CD work it can replace, so easy subproblems
// (which converge in a few sweeps) never pay for it.
inline int mcp_newton_interval(int a, double sweep_cost, double gram_cost) {
  const double newton = (double)a * a * a / 3.0 + gram_cost;
  const double k = newton / std::max(sweep_cost, 1.0);
  return (int)std::min(1e6, std::max(8.0, std::ceil(k)));
}
// MCP cell of a coefficient: 0 at zero, +-1 in the concave region
// (|b| < gamma l), +-2 in the flat region. A sweep that changes no cell has
// kept the support, signs and regions that define the Newton system.
inline int mcp_cell(double b, double l, double gamma) {
  if (b == 0.0) return 0;
  const int r = (l > 0.0 && std::abs(b) < gamma * l) ? 1 : 2;
  return b > 0.0 ? r : -r;
}
// Attempt rule. A Newton attempt is made once the active set, signs and
// regions have been unchanged for two consecutive sweeps and at least 30% of
// the cost-balanced interval has passed (so a subproblem converging in a few
// sweeps never pays for a factorization), or unconditionally once the full
// interval has passed.
inline bool mcp_newton_due(int since, int stable, int interval) {
  static const double frac = [] {
    const char* e = std::getenv("SSNAL_MCP_NEWTON_FRAC");
    return e ? std::atof(e) : 0.3; }();
  static const int need = [] {
    const char* e = std::getenv("SSNAL_MCP_NEWTON_STABLE");
    return e ? std::atoi(e) : 2; }();
  return since >= interval ||
      (stable >= need && since >= std::max(2.0, frac * interval));
}
// Per-stage CD sweep budget for the Gaussian MCP path when the restricted
// Newton acceleration is on (the budget was 100000 per stage before it).
static const int kMcpCdSweepCap = 20000;
inline bool mcp_newton_enabled() {
  const char* e = std::getenv("SSNAL_MCP_NEWTON");
  return !(e && std::atoi(e) == 0);
}

// ---------------------------------------------------------------------------
// Latest sweep at which a lasso restricted Newton attempt is due within one
// coordinate-descent solve of max_sweeps sweeps (see glm_cd_solve_one).
// SSNAL_GLM_NEWTON_BUDGET_DIV sets the divisor (default 8; 0 restores the
// flop-balanced interval alone, for A/B measurement). Read once per solve, so
// one R process can alternate the two settings.
// MCP: the attempt interval is replaced by the same cap only at
// sweeps where it exceeds the whole budget, where no attempt could happen.
// Solves whose interval stays within the budget are unchanged, and so are
// the stationary points they reach. SSNAL_GLM_MCP_NEWTON_BUDGET=0 restores
// the uncapped interval (for A/B measurement); read once per solve.
inline int mcp_newton_budget_interval(int max_sweeps) {
  const char* e = std::getenv("SSNAL_GLM_MCP_NEWTON_BUDGET");
  if (e && std::atoi(e) == 0) return std::numeric_limits<int>::max();
  return std::max(1, max_sweeps / 8);
}
inline int lasso_newton_budget_interval(int max_sweeps) {
  const char* e = std::getenv("SSNAL_GLM_NEWTON_BUDGET_DIV");
  const int div = e ? std::max(0, std::atoi(e)) : 8;
  if (div == 0) return std::numeric_limits<int>::max();
  // At least one sweep, and never more than the budget allows (the cost
  // floor of 8 sweeps in mcp_newton_interval would exceed a budget below 8).
  return std::max(1, max_sweeps / div);
}
// Early lasso restricted Newton (dense designs). Once the support and signs of the
// active cycle have been unchanged for two consecutive sweeps, the lasso
// subproblem on that support is a linear system, and one restricted Newton
// step finishes it. The attempt is made early when the contraction rate of
// coordinate descent predicts that reaching the move tolerance would cost
// more sweeps than the step: predicted = log(move_tol / move) / log(rate),
// with rate the larger of the last two move ratios, against
// SSNAL_GLM_NEWTON_EARLY_C (default 1) times the flop-balanced interval.
// A sweep is a memory-bound column pass while the Gram of the step is a
// cache-blocked product, so the step costs fewer sweeps than the interval
// (about 0.1 to 0.2 of it at n = 4500, a = 1800). Scales of 0.1 to 0.5 were
// as fast on large active sets, but on moderate active sets at large n,
// where coordinate descent with Anderson acceleration converges faster than
// its linear rate predicts, they made paths 12 to 25% slower; a scale of 1
// keeps the large-set gain and removes most of that loss.
// SSNAL_GLM_NEWTON_EARLY=0 turns the rule off. The step is kept only when it lowers the subproblem objective,
// so the fixed points of the solve are unchanged.
inline double lasso_newton_early_scale() {
  const char* e = std::getenv("SSNAL_GLM_NEWTON_EARLY");
  if (e && std::atoi(e) == 0) return 0.0;
  const char* c = std::getenv("SSNAL_GLM_NEWTON_EARLY_C");
  return c ? std::max(0.0, std::atof(c)) : 1.0;
}

// ---------------------------------------------------------------------------
// Restricted Newton step for twin.b. On v = |b| > 0 its
// rho is quadratic on each cell [lo_r, hi_r) of a fixed knot sequence, so
// rho'(v) = kappa_r v + slope_r and rho''(v) = kappa_r there. For twin.b:
//   cell 0  (0, 1.5 tau):      kappa = -2/tau^2, slope =  2/tau  (concave)
//   cell 1  [1.5 tau, 2 tau):  kappa = +2/tau^2, slope = -4/tau  (convex)
//   cell 2  [2 tau, inf):      kappa = 0,        slope = 0       (flat)
// With the support A, the signs s and the cells fixed, the restricted
// objective F(u) = 1/2 u'G_AA u - c_A'u + sum_t l_t rho(|u_t|) equals the
// quadratic 1/2 u'(G_AA + diag(l kappa))u - (c_A - l s slope)'u + const on the
// closed cell (rho is C^1 at the knots, so F matches it there as well). When
// H = G_AA + diag(l kappa) is positive definite the Newton point
// H^{-1}(c_A - l s slope) is that quadratic's minimizer, and F decreases along
// the segment to it as long as the segment stays in the cell. The step is the
// MCP active-set step (mcp_active_newton) with these cells: stop at the first
// cell boundary, move the blocking coordinate to its new cell (to zero, where
// it leaves the system, from cell 0), refactor, up to mcp_newton_max_pivots().
//
// Where H can be indefinite: only the concave cells contribute negative
// diagonal terms, -2 l / tau^2 for twin.b. The exact coordinate minimizer
// keeps a coordinate in cell 0 only when G_jj > 2 l / tau^2 (the scalar loss
// is otherwise concave there and its global prox leaves the cell), so every
// 1 x 1 block is positive at a coordinate-descent point, but the joint matrix
// need not be. The guard is MCP's: the factor is rejected when Cholesky fails
// or its smallest pivot is below 1e-6 sqrt(max diag H); then, once partial moves
// are allowed, the concave coordinates are frozen at their current values and
// the step is taken in the convex and flat coordinates, whose block
// G_FF + diag(l kappa_F) with kappa_F >= 0 is positive semidefinite (a free
// coordinate that reaches a concave cell is frozen at the knot). Before
// partial moves are allowed only a full step that keeps every sign and cell
// is taken. Every candidate is accepted only when the exact restricted
// objective (with the true rho) is lower by more than its rounding error
// (relative 1e-14 of the magnitudes of its terms, which matter on nearly
// collinear tails where ||u|| reaches 1e4 to 1e5), so the fixed points of
// coordinate descent and its stopping rule are unchanged. A step that lands
// exactly on a knot can leave its coordinate in the cell below the knot; the
// resulting zero-length move across that knot is not charged to the pivot
// budget (at most 2 |A| such moves per step). twin.a (1/v tail) and the
// exponential shape are not piecewise quadratic and do not use the step. The
// internal (h, w) family (variant 3) is also piecewise quadratic but is not
// offered by sparsenal() and is not tested, so it does not use the step either.
//
// What changes on nearly collinear designs. Each point is still a certified
// stationary point, but on a nearly singular active Gram the step reaches a
// coordinate-descent fixed point that plain coordinate descent approached only
// slowly. Before, the tail of the path (small lambda) ended wherever the sweep
// cap stopped that slow drift, and variables were admitted at those
// intermediate points. On the Tecator spectra (n = 172, p = 100) the late
// points therefore differ: sparser, with objectives 7% to 131% higher than
// before at points 74 to 100 of 100. On synthetic AR designs with correlation
// 0.99 to 0.999 (n = 150 to 300, p = 60 to 150) the late objectives moved in
// both directions, from -4.4% to +18%. Both the old and the new tail points
// are strict local minima, and both depend on incidental choices: the old ones
// on the sweep cap, the new ones on the warm start (restarting the path at a
// later lambda reaches other certified minima, some far lower). Prediction
// error on held-out data was equivalent.
//
// Environment: SPARSENAL_NO_TWIN_NEWTON=1 turns the step off. The step shares
// MCP's tuning knobs: SSNAL_MCP_NEWTON_PIVOTS (pivot budget, default 8),
// SSNAL_MCP_PARTIAL_AFTER (sweeps before partial moves, default 100),
// SSNAL_MCP_NEWTON_FRAC and SSNAL_MCP_NEWTON_STABLE (attempt rule, see
// mcp_newton_due). SSNAL_MCP_NEWTON=0 does not affect it.
struct TwinCells {
  int nreg = 0;
  double lo[4], hi[4], kappa[4], slope[4];
  int region(double v) const {           // v > 0
    for (int r = 0; r + 1 < nreg; ++r) if (v < hi[r]) return r;
    return nreg - 1;
  }
};
inline bool twin_cells_make(const TwinPenalty& tw, TwinCells& tc) {
  double knots[3]; int nk;
  if (tw.variant == 1) { knots[0] = tw.m_b(); knots[1] = tw.d_b(); nk = 2; }
  else return false;
  tc.nreg = nk + 1;
  for (int r = 0; r < tc.nreg; ++r) {
    tc.lo[r] = r == 0 ? 0.0 : knots[r - 1];
    tc.hi[r] = r < nk ? knots[r] : std::numeric_limits<double>::infinity();
    const double mid = r < nk ? 0.5 * (tc.lo[r] + tc.hi[r]) : tc.lo[r] + tw.tau;
    tc.kappa[r] = tw.rho_second(mid);
    tc.slope[r] = tw.rho_prime(mid) - tc.kappa[r] * mid;
  }
  return true;
}
inline bool twin_newton_enabled() {
  const char* e = std::getenv("SPARSENAL_NO_TWIN_NEWTON");
  return !(e && std::atoi(e) != 0);
}
// The restricted objective, and in `scale` the sum of the magnitudes of its
// terms, which bounds its rounding error (relative to scale).
inline double twin_restricted_objective(const MatrixXd& GAA, const VectorXd& cA,
    const VectorXd& u, const VectorXd& lA, const TwinPenalty& tw, double& scale) {
  const double q = 0.5 * u.dot(GAA * u), l = cA.dot(u);
  double pen = 0.0;
  for (int t = 0; t < u.size(); ++t) if (lA(t) > 0.0) pen += lA(t) * tw.rho(std::abs(u(t)));
  scale = std::abs(q) + std::abs(l) + std::abs(pen);
  return q - l + pen;
}
McpNewtonStep twin_active_newton(const MatrixXd& GAA, const VectorXd& cA,
    VectorXd& bA, const VectorXd& lA, const TwinPenalty& tw, const TwinCells& tc,
    bool allow_partial);
#ifdef SPARSENAL_DEFINE_NEWTON
McpNewtonStep twin_active_newton(const MatrixXd& GAA, const VectorXd& cA,
    VectorXd& bA, const VectorXd& lA, const TwinPenalty& tw, const TwinCells& tc,
    bool allow_partial) {
  McpNewtonStep out;
  const int a = bA.size();
  if (a == 0) return out;
  const bool full_only = !allow_partial;
  const int max_pivots = full_only ? 0 : mcp_newton_max_pivots();
  // rg: cell index >= 0 (free), -1 fixed at zero, -2 frozen at its current
  // nonzero value (block Newton). sg: the sign, fixed over the step.
  std::vector<int> rg(a);
  std::vector<double> sg(a);
  for (int t = 0; t < a; ++t) {
    sg[t] = bA(t) > 0.0 ? 1.0 : -1.0;
    rg[t] = bA(t) == 0.0 ? -1 : tc.region(std::abs(bA(t)));
  }
  VectorXd cur = bA;
  bool frozen_mode = false;
  int zero_moves = 0;   // zero-length knot crossings, not charged to max_pivots
  for (int piv = 0; piv <= max_pivots; ++piv) {
    std::vector<int> F, X;
    for (int t = 0; t < a; ++t) {
      if (rg[t] >= 0) F.push_back(t);
      else if (rg[t] == -2) X.push_back(t);
    }
    const int f = (int)F.size();
    if (f == 0) { out.full = !frozen_mode; break; }
    MatrixXd H(f, f);
    VectorXd rhs(f);
    for (int u = 0; u < f; ++u) {
      const int tu = F[u];
      for (int v = 0; v < f; ++v) H(v, u) = GAA(F[v], tu);
      double r = cA(tu);
      for (int t : X) r -= GAA(tu, t) * cur(t);
      if (lA(tu) > 0.0) {
        H(u, u) += lA(tu) * tc.kappa[rg[tu]];
        r -= lA(tu) * sg[tu] * tc.slope[rg[tu]];
      }
      rhs(u) = r;
    }
    Eigen::LLT<MatrixXd> llt;
    kernel_factorize(llt,H);
    bool ok = llt.info() == Eigen::Success;
    if (ok) {
      const auto Ld = llt.matrixLLT().diagonal();
      const double hmax = H.diagonal().cwiseAbs().maxCoeff();
      ok = Ld.minCoeff() > 0.0 && Ld.minCoeff() * Ld.minCoeff() > 1e-12 * hmax;
    }
    if (!ok) {
      if (frozen_mode || full_only) { if (piv == 0) out.indefinite = true; break; }
      bool any = false;
      for (int t = 0; t < a; ++t)
        if (rg[t] >= 0 && lA(t) > 0.0 && tc.kappa[rg[t]] < 0.0) { rg[t] = -2; any = true; }
      if (!any) { out.indefinite = true; break; }
      frozen_mode = true;
      out.indefinite = true;
      --piv;
      continue;
    }
    const VectorXd bN = llt.solve(rhs);
    if (!bN.allFinite()) break;
    // Largest s in (0, 1] keeping every free coordinate in its cell, in the
    // oriented coordinate v = sg |b|: v(s) = v0 + s m.
    double s = 1.0; int block = -1, dir = 0;
    for (int u = 0; u < f; ++u) {
      const int t = F[u];
      if (!(lA(t) > 0.0)) continue;              // unpenalized: no cell boundary
      const int r = rg[t];
      const double v0 = sg[t] * cur(t);
      const double m = sg[t] * (bN(u) - cur(t));
      if (m < 0.0) {
        const double sk = (v0 - tc.lo[r]) / (-m);
        if (sk < s) { s = sk; block = t; dir = -1; }
      } else if (m > 0.0 && r + 1 < tc.nreg) {
        const double sk = (tc.hi[r] - v0) / m;
        if (sk < s) { s = sk; block = t; dir = 1; }
      }
    }
    if (s < 0.0) s = 0.0;
    for (int u = 0; u < f; ++u) cur(F[u]) += s * (bN(u) - cur(F[u]));
    if (block < 0) { out.full = !frozen_mode; break; }
    // Move the blocking coordinate across its boundary (snapped to it); in
    // block mode a coordinate entering a concave cell is frozen at the knot.
    const int r = rg[block];
    if (dir < 0 && r == 0) { cur(block) = 0.0; rg[block] = -1; }
    else {
      const int nr = r + dir;
      cur(block) = sg[block] * (dir < 0 ? tc.lo[r] : tc.hi[r]);
      rg[block] = (frozen_mode && tc.kappa[nr] < 0.0) ? -2 : nr;
    }
    for (int u = 0; u < f; ++u) {
      const int t = F[u];
      if (rg[t] >= 0 && lA(t) > 0.0 &&
          std::abs(cur(t)) <= 1e-14 * (1.0 + std::abs(bA(t)))) {
        cur(t) = 0.0; rg[t] = -1;
      }
    }
    if (s == 0.0 && zero_moves < 2 * a) { ++zero_moves; --piv; continue; }
    ++out.pivots;
  }
  if (full_only && !out.full) return out;
  double sc0 = 0.0, sc1 = 0.0;
  const double f0 = twin_restricted_objective(GAA, cA, bA, lA, tw, sc0);
  const double f1 = twin_restricted_objective(GAA, cA, cur, lA, tw, sc1);
  const double round = 1e-14 * (1.0 + std::max(sc0, sc1));
  if (!std::isfinite(f1) || !(f1 < f0 - round)) { out.full = false; return out; }
  bA = cur;
  out.moved = true;
  return out;
}
#endif

// Exact MCP coordinate descent on a fixed Gram G = A^T A (Gaussian paths with
// n >= p, where A is constant along the whole lambda path). The gradient
// c = A^T b - G x is maintained exactly: a coordinate change delta costs one
// O(p) column update, and reading g_j = c_j + G_jj x_j is O(1), so a full scan
// over all p coordinates costs O(p) plus O(p) per change. Active-set cycling
// until the largest move is at most move_tol, then a full scan; converged when
// a full scan changes nothing by more than move_tol and admits nothing.
struct McpGramCdResult { VectorXd x; int sweeps = 0; bool converged = false; };
inline McpGramCdResult mcp_gram_cd_solve(const MatrixXd& G, const VectorXd& Atb,
    double lambda, double gamma, VectorXd x, double move_tol, int max_sweeps,
    const TwinPenalty* twin = nullptr, const VectorXd* pf = nullptr, McpFace* face = nullptr) {
  KernelFrame profile(Kernel::coordinate);
  if (twin || !mcp_face_enabled()) face = nullptr;
  const int p = G.cols();
  VectorXd c = Atb;
  for (int k = 0; k < p; ++k) if (x(k) != 0.0) c.noalias() -= G.col(k) * x(k);
  std::vector<int> act;
  int cell_changes = 0;
  long moves = 0;   // coordinate moves, each an O(p) gradient update
  // TWIN restricted Newton (see twin_active_newton): piecewise-
  // quadratic shapes only, with SPARSENAL_NO_TWIN_NEWTON=1 as the off switch.
  TwinCells tcells;
  const bool twin_newton = twin && twin_newton_enabled() && twin_cells_make(*twin, tcells);
  auto twin_cell = [&](double b) -> int {
    if (b == 0.0) return 0;
    const int r = tcells.region(std::abs(b)) + 1;
    return b > 0.0 ? r : -r;
  };
  auto update = [&](int j) -> double {
    const double d = G(j, j);
    if (d <= 0.0) return 0.0;
    // TWIN: the exact coordinate minimizer of d/2 b^2 - g b + lambda rho(|b|) is
    // the global scalar prox at v = g/d with t = lambda/d.
    const double gj = c(j) + d * x(j);
    const double lj = (pf && pf->size()) ? lambda * (*pf)(j) : lambda;   // penalty.factor
    const double bnew = twin ? twin->prox_scalar(gj / d, lj / d)
                             : mcp_coordinate_min(gj, d, lj, gamma);
    const double delta = bnew - x(j);
    if (delta != 0.0) {
      if (!twin && mcp_cell(x(j), lj, gamma) != mcp_cell(bnew, lj, gamma)) ++cell_changes;
      else if (twin_newton && twin_cell(x(j)) != twin_cell(bnew)) ++cell_changes;
      c.noalias() -= G.col(j) * delta; x(j) = bnew;
      ++moves;
    }
    return std::abs(delta);
  };
  // Restricted Newton acceleration (MCP, see mcp_active_newton; piecewise-
  // quadratic TWIN, see twin_active_newton). CD keeps
  // the role of identifying the support and regions and of certifying
  // convergence; Newton only moves the active coordinates to a lower
  // objective, so the fixed points and the stopping rule are unchanged.
  const bool newton_on = twin ? twin_newton : mcp_newton_enabled();
  McpGramCdResult out;
  auto newton_attempt = [&]() -> bool {
    std::vector<int> A;
    for (int k = 0; k < p; ++k) if (x(k) != 0.0) A.push_back(k);
    const int a = (int)A.size();
    if (a == 0) return false;
    diag_work(twin ? Work::twin_newton_attempted : Work::mcp_newton_attempted);
    if (face) {
      const bool moved = face->run(G, [&](int j) { return (pf && pf->size()) ? lambda * (*pf)(j) : lambda; }, gamma, x, c, 4 * a + 50);
      if (moved) diag_work(Work::mcp_newton_accepted);
      return moved;
    }
    MatrixXd GAA(a, a); VectorXd cA(a), bA(a), lA(a);
    for (int s = 0; s < a; ++s) {
      const int js = A[s];
      for (int t = 0; t < a; ++t) GAA(t, s) = G(A[t], js);
      cA(s) = Atb(js); bA(s) = x(js);
      lA(s) = (pf && pf->size()) ? lambda * (*pf)(js) : lambda;
    }
    const VectorXd b0 = bA;
    const McpNewtonStep st = twin ?
        twin_active_newton(GAA, cA, bA, lA, *twin, tcells, out.sweeps >= mcp_partial_newton_after()) :
        mcp_active_newton(GAA, cA, bA, lA, gamma, out.sweeps >= mcp_partial_newton_after());
    if (!st.moved) return false;
    if (twin) diag_work(st.full ? Work::twin_newton_accepted : Work::twin_newton_truncated);
    else diag_work(st.full ? Work::mcp_newton_accepted : Work::mcp_newton_truncated);
    for (int s = 0; s < a; ++s) {
      const double delta = bA(s) - b0(s);
      if (delta != 0.0) { c.noalias() -= G.col(A[s]) * delta; x(A[s]) = bA(s); }
    }
    return true;
  };
  // Backoff: an attempt that cannot move (the cell is not convex, or no
  // descent was possible) doubles the interval to the next attempt, so
  // factorizations are not repeated on a system that cannot be used.
  int since_newton = 0, stable = 0, backoff = 1;
  double work = 0.0;   // CD work since the last attempt, in flops
  while (out.sweeps < max_sweeps) {
    act.clear();
    for (int k = 0; k < p; ++k) if (x(k) != 0.0) act.push_back(k);
    stable = 0;
    for (;;) {
      ++out.sweeps; diag_work(Work::cd_sweeps); diag_algorithm(Algorithm::coordinate_descent);
      double mv = 0.0;
      cell_changes = 0;
      moves = 0;
      for (int j : act) mv = std::max(mv, update(j));
      stable = cell_changes ? 0 : stable + 1;
      if (mv <= move_tol || out.sweeps >= max_sweeps) break;
      // Work actually done by this sweep: a coordinate reads plus an O(p)
      // gradient update per move. A Newton attempt costs about a^3/3 for the
      // factor plus a^2 to copy G_AA; mcp_newton_interval converts that into
      // sweeps of the measured average cost.
      const int a = (int)act.size();
      work += (double)a + (double)moves * p;
      ++since_newton;
      if (newton_on) {
        const double per_sweep = work / since_newton;
        if (mcp_newton_due(since_newton, stable,
              face ? 8 * backoff : backoff * mcp_newton_interval(a, per_sweep, (double)a * a))) {
          since_newton = 0; stable = 0; work = 0.0;
          if (!newton_attempt()) backoff = std::min(backoff * 2, 1 << 12);
        }
      }
    }
    ++out.sweeps; diag_work(Work::cd_sweeps);
    double mv = 0.0; bool admitted = false;
    for (int j = 0; j < p; ++j) {
      const bool was = x(j) != 0.0;
      mv = std::max(mv, update(j));
      if (!was && x(j) != 0.0) admitted = true;
    }
    if (!admitted && mv <= move_tol) { out.converged = true; break; }
  }
  out.x = x;
  return out;
}

// ---------------------------------------------------------------------------
// Weighted Gram of one frozen-weight window. The GLM outer loop
// reuses its working weights, and with them the weighted design Atil, across
// outer steps until a weight refresh; the caller (glm_solve_one) owns this
// object and invalidates it at every refresh, so G = Atil' Atil stays exact.
// It is formed lazily, by one cache-blocked rank update, and serves
//   (1) the restricted Newton step of every coordinate descent solve in the
//       window, which otherwise formed G_AA = Atil_A' Atil_A from the n x a
//       columns at every attempt (on the census binomial large path, 405
//       attempts at a of about 1850 and n = 5000 took 110 of 180 s), with the
//       factor of its first system kept for attempts on the same support;
//   (2) on tall reduced designs (n >= 16 p), the active cycle itself, run in
//       covariance form: a coordinate update reads g_j = Atil_j' btil -
//       sum_k G_jk beta_k in O(|active|) instead of an O(n) column pass, the
//       Anderson safeguard evaluates the objective by quadratic forms, and the
//       Newton right-hand side comes from the same Gram.
// Only dense reduced designs of at most kGlmWindowGramMaxP columns use it
// (the Gram is p x p doubles). SSNAL_GLM_WGRAM=0 turns both uses off and
// SSNAL_GLM_WGRAM_CD=0 the covariance active cycle alone (A/B switches, read
// once per glm_solve_one call).
struct GlmWindowGram {
  SparsePairs pairs;
  std::vector<char> computed;  // empty for a complete Gram, else membership by column
  MatrixXd G;
  bool valid = false;
  NewtonFactorCache newton;
  bool on = true;      // SSNAL_GLM_WGRAM
  bool cd_on = true;   // SSNAL_GLM_WGRAM_CD
  bool newton_update = lasso_newton_factor_update_enabled();
  // The covariance active cycle runs from n >= gcd_ratio p (16 for the GLM
  // drivers; the Cox driver lowers it, eta_solve.h).
  int gcd_ratio = 16;
  // Quantities indexed by physical column depend on the working design
  // alone. Reuse them even when the dense Gram is disabled or too large.
  VectorXd norms, moments;
  bool columns_valid = false;
  template<class Design> void prepare_columns(const Design& A) {
    if (columns_valid) return;
    norms.resize(A.cols());
    if constexpr (std::is_same<Design, SparseAffineDesign>::value) {
      moments.resize(A.cols());
      for (int j = 0; j < A.cols(); ++j) norms(j) = A.column_norm2(j, &moments(j));
    } else {
      for (int j = 0; j < A.cols(); ++j) norms(j) = design_column_norm2(A, j);
    }
    columns_valid = true;
  }
  void invalidate() { pairs.reset(); computed.clear(); valid = columns_valid = false; newton.reset(); }
};

// In a fixed-weight lasso regression only the principal block on the
// proposed support is read by the Newton solve. Keep the original column
// indices for factor updates. Entries outside the computed block are never
// read. A weight change clears the membership mask along with the factor.
template<class Dense>
inline const MatrixXd& glm_support_gram(GlmWindowGram& window, const Dense& X,
                                        const std::vector<int>& active, bool check) {
  const int p = X.cols(), a = active.size();
  auto& present = window.computed;
  auto& G = window.G;
  if (!window.valid) {
    window.newton.reset();
    G.resize(p, p);
    diag_work(Work::glm_restricted_gram);
    present.assign(p, 0);
    const MatrixXd block = design_gram(design_subset(X, active));
    if (glm_prof_on()) {
      auto& prof = glm_prof();
      ++prof.support_builds;
      prof.support_pairs += 1LL * a * (a + 1) / 2;
      prof.full_pairs += 1LL * p * (p + 1) / 2;
    }
    for (int j = 0; j < a; ++j) {
      present[active[j]] = 1;
      for (int i = 0; i < a; ++i) G(active[i], active[j]) = block(i, j);
    }
    window.valid = true;
    diag_work(Work::glm_window_gram_built);
  } else {
    // Complete the cross-products against *all* earlier columns, including
    // those just dropped. A dropped column may enter again in this window.
    std::vector<int> add;
    for (int j : active) if (!present[j]) add.push_back(j);
    if (!add.empty()) {
      if (glm_prof_on()) {
        const long k = add.size();
        const long old = std::count(present.begin(), present.end(), 1);
        glm_prof().support_pairs += k > 8 ? k * p : k * old + k * (k + 1) / 2;
        glm_prof().support_added += k;
      }
      if (add.size() > 8) {
        const MatrixXd cross = X.transpose() * design_subset(X, add);
        for (int k = 0; k < (int)add.size(); ++k) {
          const int j = add[k];
          present[j] = 1;
          for (int i = 0; i < p; ++i)
            if (present[i]) G(i, j) = G(j, i) = cross(i, k);
        }
      } else {
        for (int j : add) {
          present[j] = 1;
          for (int i = 0; i < p; ++i)
            if (present[i]) G(i, j) = G(j, i) = X.col(i).dot(X.col(j));
        }
      }
    }
    diag_work(Work::glm_window_gram_reused);
  }
  if (check) {
    const MatrixXd ref = design_gram(design_subset(X, active));
    for (int i = 0; i < a; ++i)
      for (int j = 0; j < a; ++j)
        if (!(std::abs(G(active[i], active[j]) - ref(i, j)) <=
              1e-10 * (1.0 + std::abs(ref(i, j)))))
          diag_work(Work::glm_window_gram_check_failed);
  }
  return G;
}


template<class Design>
inline VectorXd twin_active_sweep(const Design& A, const VectorXd& b,
                                  const VectorXd& x, const TwinPenalty& pen,
                                  double lambda, const GlmWindowGram& window) {
  diag_work(Work::cd_sweeps);
  CdResidual<Design> r(A, b, window.moments.size() ? &window.moments : nullptr);
  for (int j = 0; j < x.size(); ++j)
    if (x(j) != 0.0) r.subtract(j, x(j));
  VectorXd dx = VectorXd::Zero(x.size());
  for (int j = 0; j < x.size(); ++j) {
    const double d = window.norms(j);
    if (x(j) == 0.0 || d <= 0.0) continue;
    const double v = (r.dot(j) + d * x(j)) / d;
    dx(j) = pen.prox_scalar(v, lambda * pen.fac(j) / d) - x(j);
    if (dx(j) != 0.0) r.subtract(j, dx(j));
  }
  return dx;
}

static const int kGlmWindowGramMaxP = 3000;
inline bool glm_window_gram_env(const char* name) {
  const char* e = std::getenv(name);
  return !(e && std::atoi(e) == 0);
}
// Check mode for the covariance active cycle (tests): every read of the
// maintained residual is compared with btil - Atil beta formed afresh.
inline bool glm_window_gram_check() {
  const char* e = std::getenv("SSNAL_GLM_WGRAM_CHECK");
  return e && std::atoi(e) != 0;
}

// ---------------------------------------------------------------------------
// glmnet-style weighted coordinate descent for the IRLS reweighted-lasso
// subproblem (selected via glm_method="cd" / canonical auto-route in glm_solve.h).
//
// The driver hands us the SAME weighted-LS data the SSNAL inner solve consumes:
//   Atil (n x p) : row-scaled, column-centered design  s_i*(A_ij - abar_j),
//                  s = sw/sqrt(n)  (sw = sqrt working weight)
//   btil (n)     : row-scaled, centered working response  s_i*(z_i - zbar)
// so the inner subproblem is EXACTLY the standard lasso on (Atil, btil):
//     min_beta (1/2)||Atil beta - btil||^2 + lambda ||beta||_1.
// The 1/n and the working weights w_i are already folded into the row scaling,
// so a coordinate j has weighted second derivative d_j = ||Atil_j||^2 and
// weighted gradient term Atil_j^T r where r = btil - Atil beta is the (scaled)
// working residual. The intercept is profiled OUT by column centering and is
// recovered by the caller, so CD does NOT touch it -- consistent with the SSNAL
// inner solve it replaces.
//
// PER-SWEEP ECONOMY (the fix to the poisson-big regression). The original spike
// did a FULL O(n*p) violator sweep every outer cycle. Here the full sweeps are
// made RARE and CHEAP:
//   (1) Active-set restriction. Cycle ONLY over the current nonzero ("strong")
//       set until it stabilizes. A full all-coordinate pass is taken only to
//       admit/expel, never per active-set iteration.
//   (2) Strong-rule screened full sweep. When a full pass is needed, the
//       candidate set is restricted by the sequential strong rule: a coordinate
//       outside the active set can enter only if |Atil_j^T r| >= strong_thr
//       (= max(2*lambda - lambda_prev, 0)). The gradient c = Atil^T r is
//       formed in ONE batched matvec (BLAS, O(np) but ~1 pass, far cheaper than
//       p separate column dots), then only the screened candidates are updated.
//       A final UNSCREENED KKT pass certifies (the safety net) -- and is the only
//       remaining all-p pass, taken once per subproblem solve in the common case.
//   (3) Covariance / lazy Gram update (n > p only). Within ONE reweighting
//       (Atil fixed) the column dot-products Atil_j^T Atil_k for active k are
//       cached lazily and the active-set residual correlation is maintained as
//       g_j = Atb_j - sum_{k active} G_jk beta_k, so a coordinate update inside
//       the hot active-set cycle costs O(|active|) instead of O(n). Rebuilt each
//       call (Atil changes per reweighting); the win is across the many CD SWEEPS
//       within one reweighting. For p >= n the naive O(n) residual path is used.
//
// Returns an SsnalResult (x = beta; the dual y is unused -- returned zeroed).
// sigma is passed through unchanged.
// ---------------------------------------------------------------------------
// Gradient at a converged point of glm_cd_solve_one (see grad_out
// there): c = Atil'r with r = btil - Atil beta at the returned beta, r, and ||r||.
struct CdGradient {
  VectorXd c, r;
  double rnorm = 0.0;
  bool valid = false;
  SparseCdValues* cache = nullptr;
  SparsePairs* pairs = nullptr;
  const VectorXd* prior_score = nullptr;
  bool exact_residual = false;  // request the full sparse product before screening
};
// SSNAL_CD_GRAD_REUSE=0 restores the certifying coordinate pass (A/B).
inline bool cd_grad_reuse_enabled() {
  const char* e = std::getenv("SSNAL_CD_GRAD_REUSE");   // read per call (tests switch it)
  return !(e && e[0] == '0');
}

// The working response changes between GLM steps even when the weighted
// design does not. For unchanged support S, the previous Cholesky factor
// solves G_SS delta = A_S' r - lambda * pf_S * sign(beta_S). Use this
// candidate only inside the current orthant and on strict descent. The
// active cycle and both admission checks still run after a successful step.
template<class Design>
inline bool glm_lasso_factor_start(const Design& A, const VectorXd& b,
    const CholFactor& factor, const std::vector<int>& support, double lambda,
    const VectorXd& pf, VectorXd& beta, CdResidual<Design>& residual) {
  if (!factor.valid() || support.empty() || factor.sorted_set() != support)
    return false;
  const int a = support.size();
  const VectorXd diagonal = factor.factor_diagonal();
  if (!(diagonal.minCoeff() > 1e-6 * diagonal.maxCoeff())) return false;
  VectorXd rhs(a), signed_penalty(a);
  for (int i = 0; i < a; ++i) {
    const int j = support[i];
    signed_penalty(i) = std::copysign(lambda * (pf.size() ? pf(j) : 1.0), beta(j));
    rhs(i) = residual.dot(j) - signed_penalty(i);
  }
  const VectorXd delta = factor.solve_sorted(rhs);
  if (!delta.allFinite()) return false;
  VectorXd proposed = b;
  double penalty_change = 0.0;
  for (int i = 0; i < a; ++i) {
    const int j = support[i];
    const double next = beta(j) + delta(i);
    if (!(next * beta(j) > 0.0) || !std::isfinite(next)) return false;
    proposed.noalias() -= A.col(j) * next;
    penalty_change += signed_penalty(i) * (next - beta(j));
  }
  const double old_sq = residual.norm2();
  const double change = 0.5 * (proposed.squaredNorm() - old_sq) + penalty_change;
  if (!(change < -32 * std::numeric_limits<double>::epsilon() * (1 + old_sq)))
    return false;
  for (int i = 0; i < a; ++i) beta(support[i]) += delta(i);
  residual.reset(proposed);
  diag_work(Work::glm_newton_factor_reused);
  return true;
}

template <typename Design>
SsnalResult glm_cd_solve_one_impl(const Design& Atil, const VectorXd& btil,
                                    double lambda, VectorXd beta,
                                    double sigma, double tol, int max_sweeps,
                                    double lambda_prev,
                                    const VectorXd& pf,
                                    bool aa_default_on,
                                    const VectorXd* cached_norms,
                                    const VectorXd* cached_moments,
                                    double mcp_gamma,
                                    const TwinPenalty* twin,
                                    bool lasso_newton,
                                    GlmWindowGram* wg,
                                    CdGradient* grad_out, bool active_window = false) {
  KernelFrame profile(Kernel::coordinate);
  if (grad_out) grad_out->valid = false;
  // mcp_gamma > 0 selects the exact MCP coordinate minimizer (see
  // mcp_coordinate_min) and the MCP value in the Anderson safeguard; 0 keeps
  // the lasso soft-threshold code path unchanged.
  // twin != nullptr selects the TWIN exact coordinate minimizer (the global
  // scalar prox at v = g/d, t = lambda/d) and the TWIN value in the safeguard.
  const bool mcp = mcp_gamma > 0.0 && !twin;
  const int n = Atil.rows(), p = Atil.cols();
  const bool prof = glm_prof_on();
  // Per-coordinate penalty.factor threshold: lj = lambda for coordinate j when
  // pf is empty (byte-identical to the pre-pf code), else lambda*pf(j). Used at
  // every place `lambda` bounds a coordinate soft-threshold / admission test.
  const char* sweep = std::getenv("SSNAL_SPARSE_SWEEP");
  const bool sparse_screen = std::is_same<Design, SparseAffineDesign>::value &&
    grad_out && grad_out->exact_residual && !mcp && !twin && !(sweep && sweep[0] == '0');
  auto lam_j = [&](int j) -> double { return pf.size() ? lambda * pf(j) : lambda; };

  // Column norms d_j = ||Atil_j||^2 (weighted second derivatives).
  if (wg && !cached_norms) {
    wg->prepare_columns(Atil);
    cached_norms = &wg->norms;
    if (wg->moments.size()) cached_moments = &wg->moments;
  }
  VectorXd d(p);
  if (cached_norms) d = *cached_norms;
  else for (int j = 0; j < p; ++j) d(j) = design_column_norm2(Atil, j);

  // Working residual r = btil - Atil*beta, maintained incrementally on the
  // naive path; on the covariance path the equivalent g_j is recovered from
  // Atb and the cached Gram instead.
  CdResidual<Design> residual_raw(Atil, btil, cached_moments);
  if constexpr (std::is_same<Design, SparseAffineDesign>::value)
    if (grad_out) residual_raw.use_cache(grad_out->cache);
  // Covariance mode moves beta without updating the residual. r_stale marks
  // that state. Every read of the residual goes through this guard: a read
  // while r_stale is set (the residual has diverged from beta) is counted as
  // glm_window_gram_stale_read, a logic error the tests require to be absent.
  // The covariance path rebuilds the residual (rebuild_r) before each read.
  bool r_stale = false;
  struct GuardedResidual {
    CdResidual<Design>& r; const bool& stale;
    void read_check() const { if (stale) diag_work(Work::glm_window_gram_stale_read); }
    void reset(const VectorXd& b) { r.reset(b); }
    void subtract(int j, double delta) { r.subtract(j, delta); }
    double dot(int j) const { read_check(); return r.dot(j); }
    decltype(auto) value() const { read_check(); return r.value(); }
    double norm2() const { read_check(); return r.norm2(); }
  } residual{residual_raw, r_stale};
  for (int j = 0; j < p; ++j)
    if (beta(j) != 0.0) residual.subtract(j, beta(j));

  // Initial construction anchors the sparse residual at the current beta.
  // Later coordinate or Anderson updates require a new anchor before the
  // full-gradient screen and the following unscreened convergence check.
  bool residual_changed = false;
  // Check mode (SSNAL_GLM_WGRAM_CHECK=1, tests): the covariance-form
  // quantities are compared with the same quantities formed afresh from
  // Atil, btil and beta; a mismatch counts glm_window_gram_check_failed.
  const bool wg_check = glm_window_gram_check();
  auto fresh_residual = [&](const VectorXd& b) -> VectorXd {
    VectorXd r = btil;
    for (int k = 0; k < p; ++k) if (b(k) != 0.0) r.noalias() -= Atil.col(k) * b(k);
    return r;
  };

  const double btil_sc = 1.0 + btil.norm();
  const double move_tol = tol * btil_sc;

  // Sequential strong-rule threshold for admitting a column into the full sweep.
  // Falls back to plain lambda when no previous lambda is available (the final
  // unscreened KKT pass certifies either way).
  const double strong_thr =
      (lambda_prev > 0.0) ? std::max(2.0 * lambda - lambda_prev, 0.0) : lambda;

  // ---- covariance-update toggle. The idea: cache active column dot-products
  // Atil_j^T Atil_k once per reweighting and reuse them across CD sweeps so an
  // active-cycle coordinate update costs O(|active|) not O(n). MEASURED to be a
  // NET LOSS in this driver (see report): the GLM outer loop refreshes the
  // working weights nearly every outer step on the hard configs, so Atil (hence
  // the Gram) is rebuilt per reweighting and there are too few CD sweeps per
  // reweighting to amortize the O(np)-per-column Gram builds. Default OFF;
  // overridable via SSNAL_GLM_CD_COV (1=force on) only for measurement.
  bool cov = false;
  { const char* e = std::getenv("SSNAL_GLM_CD_COV");
    if (e) cov = (std::atoi(e) != 0); }

  SparsePairs* working_pairs = nullptr;
  if constexpr (std::is_same<Design, SparseAffineDesign>::value) {
    if (wg && active_window && lasso_newton && !cov && !twin && !mcp && cached_moments) {
      const char* opt = std::getenv("SSNAL_GLM_PAIRS");
      if (!(opt && opt[0] == '0')) working_pairs = &wg->pairs;
    }
  }
  // Window Gram (see GlmWindowGram): dense reduced designs only.
  if constexpr (!is_dense_matrix_design<Design>::value) wg = nullptr;
  if (wg && (!wg->on || p > kGlmWindowGramMaxP || p == 0)) wg = nullptr;
  auto wg_gram = [&]() -> const MatrixXd& {
    if (!wg->valid || !wg->computed.empty()) {
      wg->computed.clear();
      if constexpr (is_dense_matrix_design<Design>::value) wg->G = design_gram(Atil);
      wg->valid = true;
      wg->newton.reset();
      diag_work(Work::glm_window_gram_built);
    } else {
      diag_work(Work::glm_window_gram_reused);
      if (wg_check) {
        // The reused Gram must still be that of the current Atil (a missed
        // invalidation at a weight refresh shows here).
        if constexpr (is_dense_matrix_design<Design>::value) {
          const MatrixXd G0 = design_gram(Atil);
          if ((G0 - wg->G).cwiseAbs().maxCoeff() > 1e-10 * (1.0 + G0.cwiseAbs().maxCoeff()))
            diag_work(Work::glm_window_gram_check_failed);
        }
      }
    }
    return wg->G;
  };
  // Covariance active cycle on the window Gram (tall reduced designs). A
  // covariance update reads one scattered Gram entry per ever-active column,
  // while a residual update is a contiguous (vectorized) pass over n rows;
  // at n = 4 p (binomial MCP, n = 2000, p = 500) the covariance cycle took
  // 25.7 s against 11.5 s with the same 16,350 sweeps, and at n = 100 p
  // (binomial and Poisson tall) it halves the path. It is used from n = 16 p.
  // Not for TWIN: its exact coordinate minimizer is a global scalar prox
  // with jumps, and the rounding of the covariance form moved one synthetic
  // large path (n = 2000, p = 500) to another stationary point (objective
  // 1.6e-4 apart); TWIN has no Newton step, so it keeps the residual cycle.
  const MatrixXd* Gw = nullptr;
  const bool gcd = wg && wg->cd_on && !twin && n >= wg->gcd_ratio * p;
  if (gcd) {
    const double start = prof ? glm_prof_now() : 0.0;
    Gw = &wg_gram(); cov = true;
    if (prof) glm_prof().t_nt_gram += glm_prof_now() - start;
    // Curvatures from the same Gram the gradient uses, so g_j and d_j beta_j
    // carry the same rounding.
    for (int j = 0; j < p; ++j) d(j) = (*Gw)(j, j);
  }

  // Covariance state (built lazily). Atb_j = Atil_j^T btil. For an active set S,
  // g_j = Atil_j^T r + d_j beta_j = Atb_j - sum_{k in S} G_jk beta_k + d_j beta_j.
  // G columns are cached the first time a coordinate is touched on the cov path.
  VectorXd Atb;
  std::vector<int> gcol(p, -1);   // index into Gcache of column j (-1 = absent)
  std::vector<VectorXd> Gcache;   // each is the p-vector Atil^T Atil_j
  std::vector<char> active(p, 0);
  // aset = EVER-active set within this call (membership is monotone; an expelled
  // coordinate keeps its slot with beta==0). in_aset prevents duplicate slots, so
  // grad_cov's sum over aset never double-counts a re-admitted column.
  std::vector<char> in_aset(p, 0);
  std::vector<int> aset;
  if (cov) Atb.noalias() = Atil.transpose() * btil;   // O(np), one batched matvec
  for (int j = 0; j < p; ++j)
    if (beta(j) != 0.0) { active[j] = 1; in_aset[j] = 1; aset.push_back(j); }

  // ensure column j's Gram column is cached (cov path only)
  auto ensure_gcol = [&](int j) -> const VectorXd& {
    if (gcol[j] < 0) {
      gcol[j] = (int)Gcache.size();
      Gcache.emplace_back(Atil.transpose() * Atil.col(j));   // O(np) once
    }
    return Gcache[gcol[j]];
  };

  // gradient term g_j on the covariance path: Atb_j - sum_{k active} G_jk beta_k
  // + d_j beta_j. We keep a running "fitted dot" via the cached G columns.
  // To avoid recomputing the sum from scratch each visit, maintain Gb_j only for
  // coordinates as we touch them; simpler+robust: recompute over the (small)
  // active set, which is O(|aset|).
  auto grad_cov = [&](int j) -> double {
    if (gcd) {
      double s = Atb(j) + d(j) * beta(j);
      const double* Gj = Gw->data() + (size_t)j * p;
      for (int k : aset) { const double bk = beta(k); if (bk != 0.0) s -= Gj[k] * bk; }
      if (wg_check) {
        const double f = Atil.col(j).dot(fresh_residual(beta)) + d(j) * beta(j);
        if (std::abs(s - f) > 1e-9 * (1.0 + std::abs(f) + std::abs(Atb(j)) + d(j) * std::abs(beta(j))))
          diag_work(Work::glm_window_gram_check_failed);
      }
      return s;
    }
    const VectorXd& Gj = ensure_gcol(j);
    double s = Atb(j) + d(j) * beta(j);
    for (int k : aset) if (beta(k) != 0.0) s -= Gj(k) * beta(k);
    return s;
  };

  // One coordinate update; returns |delta|.
  auto update_naive = [&](int j) -> double {
    if (d(j) <= 0.0) return 0.0;
    const double lj = lam_j(j);
    const double gj = residual.dot(j) + d(j) * beta(j);
    double bnew;
    if (twin)          bnew = twin->prox_scalar(gj / d(j), lj / d(j));
    else if (mcp)      bnew = mcp_coordinate_min(gj, d(j), lj, mcp_gamma);
    else if (gj > lj)  bnew = (gj - lj) / d(j);
    else if (gj < -lj) bnew = (gj + lj) / d(j);
    else                   bnew = 0.0;
    const double delta = bnew - beta(j);
    if (delta != 0.0) {
      residual.subtract(j, delta);
      residual_changed = true;
      beta(j) = bnew;
      const bool nz = (bnew != 0.0);
      if (nz && !in_aset[j]) { in_aset[j] = 1; aset.push_back(j); }
      active[j] = nz;
    }
    return std::abs(delta);
  };
  auto update_cov = [&](int j) -> double {
    if (d(j) <= 0.0) return 0.0;
    const double lj = lam_j(j);
    const double gj = grad_cov(j);
    double bnew;
    if (twin)          bnew = twin->prox_scalar(gj / d(j), lj / d(j));
    else if (mcp)      bnew = mcp_coordinate_min(gj, d(j), lj, mcp_gamma);
    else if (gj > lj)  bnew = (gj - lj) / d(j);
    else if (gj < -lj) bnew = (gj + lj) / d(j);
    else                   bnew = 0.0;
    const double delta = bnew - beta(j);
    if (delta != 0.0) {
      beta(j) = bnew;
      r_stale = true;   // beta moved; the residual was not updated
      const bool nz = (bnew != 0.0);
      if (nz && !in_aset[j]) { in_aset[j] = 1; aset.push_back(j); }
      active[j] = nz;
    }
    return std::abs(delta);
  };
  auto update_coord = [&](int j) -> double {
    return cov ? update_cov(j) : update_naive(j);
  };

  // Visit a block only when both members are active. Neither can enter
  // from zero here, so the active list and Anderson snapshots keep their shape.
  SparsePairs* pairs = grad_out && !cov && !mcp && !twin && cached_moments
                       ? grad_out->pairs : working_pairs;
  auto update_block = [&](int j, int k) -> double {
    const double a=d(j), b=d(k), g=pairs->cross[j];
    if constexpr (std::is_same<Design, SparseAffineDesign>::value) {
      if (wg_check && std::abs(Atil.col(j).dot(Atil.col(k)) - g) > 1e-10 * (1 + std::abs(g)))
        diag_work(Work::glm_window_gram_check_failed);
    }
    const double u=residual.dot(j)+a*beta(j)+g*beta(k);
    const double v=residual.dot(k)+b*beta(k)+g*beta(j);
    double x, y;
    if (!SparsePairs::solve(a,b,g,u,v,lam_j(j),lam_j(k),x,y)) {
      const double dx=update_coord(j);
      return std::max(dx,update_coord(k));
    }
    diag_work(Work::cd_pair_updates);
    const double dx=x-beta(j), dy=y-beta(k);
    if (dx != 0) { residual.subtract(j,dx); residual_changed=true; }
    if (dy != 0) { residual.subtract(k,dy); residual_changed=true; }
    beta(j)=x; beta(k)=y;
    active[j]=(x!=0); active[k]=(y!=0);
    return std::max(std::abs(dx),std::abs(dy));
  };

  // rebuild r from beta (needed when entering a phase that uses the naive
  // residual after cov updates moved beta without touching r).
  auto rebuild_r = [&]() {
    residual.reset(btil);
    for (int j = 0; j < p; ++j)
      if (beta(j) != 0.0) residual.subtract(j, beta(j));
    residual_changed = false;
    r_stale = false;
  };
  // Every read of the residual on the covariance path goes through here. A
  // stale residual is never returned: reading one is counted (a logic error
  // the tests require to be absent) and repaired first. In check mode the
  // residual is also compared with btil - Atil beta formed afresh.
  auto checked_residual = [&]() -> VectorXd {
    if (r_stale) rebuild_r();
    VectorXd r = residual.value();
    if (wg_check && (fresh_residual(beta) - r).norm() > 1e-9 * (1.0 + btil.norm()))
      diag_work(Work::glm_window_gram_check_failed);
    return r;
  };

  const bool aa_on = glm_aa_on(aa_default_on);
  const bool mcp_newton = mcp && mcp_newton_enabled();
  // Restricted Newton step for the lasso (lasso_newton, set by the GLM lasso
  // outer solver only): mcp_active_newton with an infinite concavity
  // parameter has no concave region, so its cell quadratic is the signed
  // lasso quadratic, G_AA u = c_A - lambda s_A on the current support; a
  // coordinate reaching zero leaves the system (pivot), and the step is kept
  // only when it lowers the subproblem objective, so the fixed points of the
  // CD solve are unchanged. Attempts follow the cost-balanced interval of the
  // MCP residual route. On near-separated and highly correlated designs,
  // where the active cycle needed hundreds of sweeps per outer step, this
  // cut the CD sweeps of a binomial path from 100,305 to 899.
  const bool lasso_step = lasso_newton && !mcp && !twin;
  if constexpr (is_dense_matrix_design<Design>::value) {
    if (active_window && lasso_step && wg && wg->valid && wg->newton_update && !cov)
      glm_lasso_factor_start(Atil, btil, wg->newton.upd, aset, lambda, pf, beta, residual_raw);
  }
  const bool any_newton = mcp_newton || lasso_step;
  const double newton_gamma = mcp ? mcp_gamma : 1e300;
  int since_newton = 0, backoff = 1;   // see mcp_gram_cd_solve
  const int lasso_budget_interval = lasso_step ?
      lasso_newton_budget_interval(max_sweeps) : std::numeric_limits<int>::max();
  const int mcp_budget_interval = mcp_newton ?
      mcp_newton_budget_interval(max_sweeps) : std::numeric_limits<int>::max();
  // Dense designs only: on a sparse design the Gram of the step is a sparse
  // product, not a cache-blocked one, and early attempts cost more than the
  // sweeps they replace (the census sparse binomial CV took 2.9 times
  // as long with them).
  const double early_c = (lasso_step && !std::is_same<Design, SparseAffineDesign>::value) ?
      lasso_newton_early_scale() : 0.0;
  int early_stable = 0;          // consecutive active sweeps without a sign change
  double early_mv1 = -1.0, early_mv2 = -1.0;   // maxmove of the last two sweeps

  std::vector<int> candidates;
  // This is a scheduling hint only. Use current residuals for every
  // update and retain all full-gradient checks below. With a large
  // lambda jump the strong rule would nominate every column.
  const bool precheck = grad_out && grad_out->prior_score && strong_thr > 0.0 &&
                        !cov && !mcp && !twin;
  if (precheck) {
    const VectorXd& previous = *grad_out->prior_score;
    for (int j = 0; j < p; ++j)
      if (!active[j] && std::abs(previous(j)) >= (pf.size() ? strong_thr * pf(j) : strong_thr))
        candidates.push_back(j);
  }
  int sweeps = 0;
  bool converged = false;
  while (sweeps < max_sweeps) {
    // (1) Active-set cycling over the CURRENT nonzero set until it stabilizes.
    //     Iterate the compact active list (cheap; O(|aset|) per coordinate on
    //     the cov path, O(n) on the naive path).
    { double _tca = prof ? glm_prof_now() : 0.0;   // PROBE Part 2: active-cycle wall
    // Reset the Anderson history at each new active cycle and when
    // early admission can change the dimension within a cycle.
    std::vector<VectorXd> aa_hist;
    // On the default residual-updating path, keep the matching residuals when
    // the active set is large. Since r(beta) = b - A beta is affine and the
    // Anderson coefficients sum to one, r(beta_AA) is the same coefficient
    // combination of these residuals. This changes proposal construction from
    // O(n*|aset|) column axpys to O(n*K); below 2*(K+1), storing an n-vector on
    // every sweep would cost more than rebuilding from the small active set.
    std::vector<VectorXd> aa_rhist;
    early_stable = 0; early_mv1 = early_mv2 = -1.0;   // a new active cycle
    int visited = 0;
    double last_move = 0.0;
    int slow = 0;
    for (;;) {
      ++sweeps; diag_work(Work::cd_sweeps); diag_algorithm(Algorithm::coordinate_descent);
      if (prof) glm_prof().cd_sweeps++;
      double maxmove = 0.0;
      // A dropped coordinate keeps its slot in aset. Visit new slots
      // after early admission and whenever a new active cycle starts.
      const int m = (int)aset.size();
      if constexpr (std::is_same<Design, SparseAffineDesign>::value) {
        // Gaussian matches last for the path. With changing weights,
        // wait for three slow reductions before starting a search.
        if (pairs && (!working_pairs || pairs->found || slow >= 3)) {
          if (pairs->mate.empty()) pairs->init(Atil);
          for (; visited<m; ++visited) {
            const int j = aset[visited];
            if (pairs->mate[j] == -2) pairs->visit(Atil, j, d, *cached_moments);
          }
        }
      }
      int sign_changes = 0;
      if (early_c > 0.0) {
        for (int t = 0; t < m; ++t) {
          const int j = aset[t];
          if (!active[j]) continue;
          const double b0 = beta(j);
          maxmove = std::max(maxmove, update_coord(j));
          if ((b0 > 0.0) != (beta(j) > 0.0) || (b0 < 0.0) != (beta(j) < 0.0)) ++sign_changes;
        }
        // Admissions happen only on the full sweeps, so a sweep without sign
        // changes keeps the support and signs of the active cycle.
        early_stable = sign_changes == 0 ? early_stable + 1 : 0;
      } else if (pairs && pairs->found) {
        for (int j : aset) if (active[j]) {
          const int k=pairs->mate[j];
          if (k<0 || !active[k]) maxmove=std::max(maxmove,update_coord(j));
          else if (j<k) maxmove=std::max(maxmove,update_block(j,k));
        }
      } else {
        for (int t = 0; t < m; ++t) {
          const int j = aset[t];
          if (active[j]) maxmove = std::max(maxmove, update_coord(j));
        }
      }

      if (working_pairs && !working_pairs->found) {
        slow = last_move > 0.0 && maxmove > 0.72 * last_move ? slow + 1 : 0;
        last_move = maxmove;
      }
      if (!candidates.empty() && sweeps == 2 && sweeps < max_sweeps) {
        ++sweeps; diag_work(Work::cd_sweeps);
        if (prof) glm_prof().cd_sweeps++;
        for (int j : candidates)
          if (!active[j]) update_coord(j);
        aa_hist.clear();
        aa_rhist.clear();
        if (sweeps >= max_sweeps) break;
        continue;
      }
      // ---- Anderson acceleration attempt (SSNAL_GLM_AA; no-op when off). ----
      if (aa_on && m > 0) {
        const bool keep_rhist = !cov && m >= 2 * (kGlmAaK + 1);
        VectorXd snap(m);
        for (int t = 0; t < m; ++t) snap(t) = beta(aset[t]);
        aa_hist.push_back(std::move(snap));
        if (keep_rhist) aa_rhist.push_back(residual.value());
        if ((int)aa_hist.size() > kGlmAaK + 1) {
          aa_hist.erase(aa_hist.begin());
          if (keep_rhist) aa_rhist.erase(aa_rhist.begin());
        }
        if ((int)aa_hist.size() == kGlmAaK + 1) {
          if (prof) glm_prof().aa_attempts++;
          // U = [x_1-x_0, ..., x_K-x_{K-1}] (m x K); solve (U^T U + reg I) z = 1,
          // c = z / sum(z), beta_AA = sum_i c_i * x_{i+1} (type-II).
          Eigen::MatrixXd U(m, kGlmAaK);
          for (int i = 0; i < kGlmAaK; ++i) U.col(i) = aa_hist[i + 1] - aa_hist[i];
          Eigen::MatrixXd UtU = U.transpose() * U;
          const double tr = UtU.trace();
          if (tr > 0.0 && std::isfinite(tr)) {
            const double reg = 1e-8 * tr / (double)kGlmAaK;
            for (int i = 0; i < kGlmAaK; ++i) UtU(i, i) += reg;
            const Eigen::VectorXd ones = Eigen::VectorXd::Ones(kGlmAaK);
            const Eigen::VectorXd z = UtU.ldlt().solve(ones);
            const double zsum = z.sum();
            if (std::isfinite(zsum) && std::abs(zsum) > 1e-14) {
              const Eigen::VectorXd c = z / zsum;
              VectorXd beta_aa = VectorXd::Zero(m);
              for (int i = 0; i < kGlmAaK; ++i) beta_aa += c(i) * aa_hist[i + 1];
              // Safeguard: exact objective at beta_AA vs the current objective.
              // Residual history makes this O(n*K) for a large active set; the
              // small-set/covariance fallback is O(n*m), m = |aset|. Accept ONLY
              // on strict descent -- this is what makes AA correct: the fixed
              // point is unchanged, worst case the proposal is discarded.
              VectorXd r_aa;
              double l1_aa = 0.0;
              for (int t = 0; t < m; ++t) {
                const double bv = beta_aa(t);
                if (bv != 0.0) {
                  l1_aa += (pf.size() ? pf(aset[t]) : 1.0) * std::abs(bv);
                }
              }
              if (gcd) {
                // objective by quadratic forms on the window Gram (no n-vector)
              } else if (keep_rhist) {
                r_aa = VectorXd::Zero(n);
                for (int i = 0; i < kGlmAaK; ++i)
                  r_aa.noalias() += c(i) * aa_rhist[i + 1];
              } else {
                r_aa = btil;
                for (int t = 0; t < m; ++t) {
                  const double bv = beta_aa(t);
                  if (bv != 0.0) r_aa.noalias() -= Atil.col(aset[t]) * bv;
                }
              }
              // Current objective. On the naive path (default) the maintained r
              // IS exactly btil - Atil*beta, so reuse it directly -- rebuilding it
              // would be a second wasted O(n*m) pass. On the cov path r is stale
              // during the active cycle (update_cov moves beta without touching r),
              // so rebuild there. l1_cur is over aset only (matches l1_aa; inactive
              // coords are 0 in both beta and beta_aa, so they cancel in F_aa-F_cur).
              double l1_cur = 0.0;
              for (int t = 0; t < m; ++t)
                if (beta(aset[t]) != 0.0)
                  l1_cur += (pf.size() ? pf(aset[t]) : 1.0) * std::abs(beta(aset[t]));
              double sq_cur;
              double dq_g = 0.0;   // gcd: 1/2 (||r(beta_aa)||^2 - ||r(beta)||^2)
              if (gcd) {
                // From the difference delta = beta_aa - beta on aset, with
                // c = Atil'r(beta) = Atb - G beta:
                //   1/2 ||r(beta_aa)||^2 - 1/2 ||r(beta)||^2
                //     = -delta'c + 1/2 delta'G delta,
                // read from the window Gram by index (no m x m copy), which
                // avoids the cancellation of ||btil||^2 - 2 b'Atb + b'G b.
                // The current value (for the acceptance scale only) is
                // ||btil||^2 - b'Atb - b'c.
                double bAtb = 0.0, bc = 0.0;
                for (int t = 0; t < m; ++t) {
                  const int jt = aset[t];
                  const double* Gt = Gw->data() + (size_t)jt * p;
                  double ct = Atb(jt), gd = 0.0;
                  for (int u = 0; u < m; ++u) {
                    const int ju = aset[u];
                    ct -= Gt[ju] * beta(ju);
                    gd += Gt[ju] * (beta_aa(u) - beta(ju));
                  }
                  const double dt = beta_aa(t) - beta(jt);
                  dq_g += -dt * ct + 0.5 * dt * gd;
                  bAtb += beta(jt) * Atb(jt); bc += beta(jt) * ct;
                }
                sq_cur = btil.squaredNorm() - bAtb - bc;
                if (wg_check) {
                  VectorXd baf = beta;
                  for (int t = 0; t < m; ++t) baf(aset[t]) = beta_aa(t);
                  const double f = 0.5 * (fresh_residual(baf).squaredNorm() -
                                          fresh_residual(beta).squaredNorm());
                  if (std::abs(f - dq_g) > 1e-9 * (1.0 + btil.squaredNorm()))
                    diag_work(Work::glm_window_gram_check_failed);
                }
              } else if (!cov) {
                sq_cur = residual.norm2();
              } else {
                VectorXd r_cur = btil;
                for (int t = 0; t < m; ++t) {
                  const double bv = beta(aset[t]);
                  if (bv != 0.0) r_cur.noalias() -= Atil.col(aset[t]) * bv;
                }
                sq_cur = r_cur.squaredNorm();
              }
              double pen_aa = lambda * l1_aa, pen_cur = lambda * l1_cur;
              if (mcp) {
                pen_aa = pen_cur = 0.0;
                for (int t = 0; t < m; ++t) {
                  const double lt = lam_j(aset[t]);
                  pen_aa  += mcp_penalty_scalar(beta_aa(t), lt, mcp_gamma);
                  pen_cur += mcp_penalty_scalar(beta(aset[t]), lt, mcp_gamma);
                }
              }
              if (twin) {
                pen_aa = pen_cur = 0.0;
                for (int t = 0; t < m; ++t) {
                  const double lt = lam_j(aset[t]);
                  pen_aa  += lt * twin->rho(std::abs(beta_aa(t)));
                  pen_cur += lt * twin->rho(std::abs(beta(aset[t])));
                }
              }
              const double F_cur = 0.5 * sq_cur             + pen_cur;
              const double F_aa  = gcd ? F_cur + dq_g + (pen_aa - pen_cur)
                                       : 0.5 * r_aa.squaredNorm() + pen_aa;
              const double tiny = 1e-12 * (1.0 + std::abs(F_cur));
              // In covariance form the decrease itself is compared, not two
              // large objective values.
              bool accept_aa = gcd ? (dq_g + (pen_aa - pen_cur)) < -tiny : F_aa < F_cur - tiny;
              if constexpr (std::is_same<Design, SparseAffineDesign>::value) {
                if (accept_aa && !cov) {
                  // Residual histories can accumulate roundoff during an
                  // active cycle. The inexpensive comparison above can reject
                  // a proposal, but acceptance requires fresh residuals for
                  // both coefficient vectors under the original subproblem.
                  VectorXd proposed = VectorXd::Zero(p);
                  for (int t = 0; t < m; ++t)
                    proposed(aset[t]) = beta_aa(t);
                  r_aa = btil - Atil * proposed;
                  const VectorXd r_current = btil - Atil * beta;
                  const double exact_current = 0.5 * r_current.squaredNorm() + pen_cur;
                  const double exact_proposed = 0.5 * r_aa.squaredNorm() + pen_aa;
                  accept_aa = exact_proposed < exact_current -
                    1e-12 * (1.0 + std::abs(exact_current));
                }
              }
              if (accept_aa) {
                if (prof) glm_prof().aa_accepts++;
                for (int t = 0; t < m; ++t) {
                  const int j = aset[t];
                  const double bv = beta_aa(t);
                  beta(j) = bv;
                  active[j] = (bv != 0.0);
                }
                if (gcd) r_stale = true;      // beta jumped; residual not formed
                else residual.reset(r_aa);
                residual_changed = true;
                aa_hist.clear();   // state jumped; restart the difference history
                aa_rhist.clear();
              }
            }
          }
        }
      }

      if (maxmove <= move_tol || sweeps >= max_sweeps) break;

      // Restricted Newton acceleration (MCP, and the GLM lasso through
      // lasso_newton; residual path). A sweep costs about n a column
      // operations; forming G_AA costs n a^2. The
      // Newton move lowers the subproblem objective (mcp_active_newton), so
      // the active cycle, full sweeps and stopping rule are unchanged.
      if constexpr (is_dense_matrix_design<Design>::value ||
                    std::is_same<Design, SparseAffineDesign>::value) {
        if (any_newton && (!cov || gcd)) {
          std::vector<int> A;
          for (int t = 0; t < m; ++t) if (active[aset[t]]) A.push_back(aset[t]);
          const int a = (int)A.size();
          // Residual route: forming G_AA (n a^2) dominates and there is no
          // Gram to reuse, so attempts follow the cost-balanced interval only
          // (no early attempt on cell stability), with the factorizations of
          // the pivots counted in the cost.
          int interval = mcp_newton_interval(a, 2.0 * n * a,
                (double)n * a * a + (double)a * a * a);
          // The flop-balanced interval is about a/2 + 2a^2/(3n) sweeps and
          // exceeds the per-solve sweep budget once the active set is large
          // (a above about 1440 at n = 5000 for the budget of 1000): no attempt can
          // then happen and coordinate descent alone stalls at the budget on
          // every outer step. For the lasso the attempt is due no
          // later than an eighth of the budget, so it always happens (subject
          // to the backoff after attempts that cannot move). For MCP an
          // earlier attempt can change the local solution reached, so the
          // interval is capped only where it exceeds the whole budget (no
          // attempt could happen); solves whose interval stays within the
          // budget are unchanged. Late on a binomial path this rule returned
          // higher objectives, but neither rule returns a
          // minimizer at those values (the objective has none there; see
          // .glm_mcp_unbounded_descent in R/fit.R), so the objective gate for
          // stationary points does not apply to them.
          interval = std::min(interval, lasso_budget_interval);
          if (mcp && interval > max_sweeps) interval = std::min(interval, mcp_budget_interval);
          if (a > 0) ++since_newton;
          bool early_due = false;
          if (early_c > 0.0 && a > 0 && early_stable >= 2 && since_newton >= 3 &&
              early_mv1 > 0.0 && early_mv2 > 0.0) {
            // Contraction rate of the active cycle (the larger of the last two
            // move ratios; Anderson jumps make single ratios noisy).
            const double r1 = maxmove / early_mv1, r2 = early_mv1 / early_mv2;
            const double rate = std::max(r1, r2);
            const double need = rate >= 1.0 ? 1e300 :
                std::log(move_tol / maxmove) / std::log(rate);
            // The Gram is already available after the first successful
            // construction in this window. Charge a gather and a possible
            // refactorization, without the n*a^2 construction cost. For
            // moderate dense systems a blocked Gram build is also cheaper
            // per flop than a sweep of separate column updates.
            double cost = interval;
            if (active_window && !cov && wg && wg->valid) {
              const double factor = double(a) * a * a / 3.0;
              cost = std::min(cost, std::max(4.0, (factor + double(a) * a) / (2.0 * n * a)));
            } else if (active_window && !cov && n <= 1500 && a <= 300) {
              cost *= 0.25;
            }
            early_due = need > early_c * backoff * cost;
          }
          early_mv2 = early_mv1; early_mv1 = maxmove;
          if (a > 0 && (since_newton >= backoff * interval || early_due)) {
            since_newton = 0;
            diag_work(Work::mcp_newton_attempted);
            double _tng = prof ? glm_prof_now() : 0.0;
            // With a window Gram (formed for the covariance cycle, or formed
            // here once the support covers at least half the columns, where
            // it costs at most four times G_AA and serves every later attempt
            // of the window) G_AA is gathered from it.
            const MatrixXd* Gn = Gw;
            if (!Gn && wg && (wg->valid || 2 * a >= p)) {
              if constexpr (is_dense_matrix_design<Design>::value) {
                if (!wg->computed.empty() ||
                    (!wg->valid && active_window && lasso_step && !cov &&
                     // Copying a tall block and adding columns individually
                     // can cost more than a single blocked symmetric update.
                     a >= 24 && 10*a < 9*p &&
                     (n <= 4*p || !glm_window_gram_env("SSNAL_GLM_ADAPT_GRAM")) &&
                     glm_window_gram_env("SSNAL_GLM_SUPPORT_GRAM")))
                  Gn = &glm_support_gram(*wg, Atil, A, wg_check);
              }
              if (!Gn) Gn = &wg_gram();
            }
            MatrixXd GAA;
            if (Gn) {
              GAA.resize(a, a);
              for (int b2 = 0; b2 < a; ++b2)
                for (int a2 = 0; a2 < a; ++a2) GAA(a2, b2) = (*Gn)(A[a2], A[b2]);
            } else {
              GAA = design_gram(design_subset(Atil, A));
            }
            if (prof) { glm_prof().t_nt_gram += glm_prof_now() - _tng; glm_prof().nt_attempts++; }
            double _tns = prof ? glm_prof_now() : 0.0;
            VectorXd bA(a), lA(a);
            for (int s = 0; s < a; ++s) { bA(s) = beta(A[s]); lA(s) = lam_j(A[s]); }
            VectorXd cA = GAA * bA;
            if (gcd) {
              // Atil_A' r = Atb_A - G(A, aset) beta(aset), from the Gram
              for (int s = 0; s < a; ++s) {
                double v = Atb(A[s]);
                const double* Gj = Gw->data() + (size_t)A[s] * p;
                for (int k : aset) { const double bk = beta(k); if (bk != 0.0) v -= Gj[k] * bk; }
                cA(s) += v;
              }
            } else {
              for (int s = 0; s < a; ++s) cA(s) += residual.dot(A[s]);
            }
            const VectorXd b0 = bA;
            // The lasso problem is convex, so pivoting moves are taken from
            // the first attempt (MCP reserves them for slow subproblems,
            // because they can change the local solution reached).
            const bool fc = Gn != nullptr && !mcp;   // lasso: first system is G_AA
            const McpNewtonStep st = (fc && wg->newton_update)
                ? lasso_active_newton_update(GAA, cA, bA, lA, newton_gamma, true, &wg->newton, &A, Gn)
                : mcp_active_newton(GAA, cA, bA, lA, newton_gamma,
                    mcp ? sweeps >= mcp_partial_newton_after() : true,
                    fc ? &wg->newton : nullptr, fc ? &A : nullptr);
            if (prof) { glm_prof().t_nt_solve += glm_prof_now() - _tns; if (st.moved) glm_prof().nt_moved++; }
            if (!st.moved) backoff = std::min(backoff * 2, 1 << 12);
            if (st.moved) {
              diag_work(st.full ? Work::mcp_newton_accepted : Work::mcp_newton_truncated);
              for (int s = 0; s < a; ++s) {
                const int j = A[s];
                const double delta = bA(s) - b0(s);
                if (delta != 0.0) {
                  if (gcd) r_stale = true;
                  else residual.subtract(j, delta);
                  residual_changed = true;
                  beta(j) = bA(s);
                  active[j] = (bA(s) != 0.0);
                }
              }
              aa_hist.clear();
              aa_rhist.clear();
            }
          }
        }
      }
    }
    if (prof) glm_prof().t_cd_active += glm_prof_now() - _tca; }

    // (2) Strong-rule screened full sweep to admit violators. Form the full
    //     gradient c = Atil^T r in one batched matvec; on the cov path r is
    //     rebuilt from beta first. Only screen-passing inactive columns are
    //     considered for admission -- a cheap O(p) scan after the one matvec.
    if (cov) rebuild_r();
    else if constexpr (std::is_same<Design, SparseAffineDesign>::value) {
      // Re-anchor once per active cycle, where residual accuracy affects
      // screening and convergence. If no inactive coefficient is admitted,
      // the screen leaves beta unchanged, so the full certifying pass below
      // starts from this same fresh residual. Skipping a replay is safe only
      // when no update has occurred since its previous construction.
      if (grad_out && !mcp && !twin && grad_out->exact_residual) {
        // The Gaussian certificate uses this very gradient. Match the
        // original-design product, including its order of summation.
        residual.reset(btil - Atil * beta);
        residual_changed = false;
      } else if (residual_changed) rebuild_r();
    }
    VectorXd c;
    { double _t0 = prof ? glm_prof_now() : 0.0;
      if (cov) { const VectorXd rc = checked_residual(); c.noalias() = Atil.transpose() * rc; }
      else c.noalias() = Atil.transpose() * residual.value();   // O(np) batched
      if (prof) glm_prof().t_matvec += glm_prof_now() - _t0; }
    ++sweeps; diag_work(Work::cd_sweeps); diag_algorithm(Algorithm::coordinate_descent);
    if (prof) { glm_prof().cd_sweeps++; glm_prof().cd_full_sweeps++; }
    bool admitted = false;
    { double _tcf = prof ? glm_prof_now() : 0.0;   // PROBE Part 2: full-sweep wall (strong-rule admission)
    for (int j = 0; j < p; ++j) {
      if (active[j]) continue;
      const double thr_j = pf.size() ? strong_thr * pf(j) : strong_thr;
      if (std::abs(c(j)) < thr_j) continue;     // strong-rule screen
      const bool was = (beta(j) != 0.0);
      // Before the first admission the residual still corresponds to c.
      // The lasso update of a zero coefficient below its threshold is zero.
      if (sparse_screen && !admitted && !was && std::abs(c(j)) < lam_j(j)) continue;
      const double mv = update_coord(j);
      if (!was && beta(j) != 0.0) admitted = true;
      (void)mv;
    }
    if (prof) glm_prof().t_cd_fullsweep += glm_prof_now() - _tcf; }
    if (admitted) continue;   // re-cycle the (now larger) active set

    // (grad_out given; the Gaussian MCP, TWIN and lasso coordinate
    // routes). No coordinate moved since c was formed (the screen above
    // admitted nothing), so c is the exact gradient at beta and the
    // certifying pass below, one more O(n) dot product per coordinate, would
    // only recompute it. The pass's convergence test is evaluated from c
    // instead: every coordinate's exact minimizer at beta, no zero coordinate
    // entering and every move at most move_tol. On success beta is returned
    // as it is, with c and ||r|| for the caller's stationarity residual (one
    // O(n p) product per call instead of three); otherwise the pass runs.
    // The convergence test is the pass's, evaluated at one point (Jacobi)
    // instead of along the sweep (Gauss-Seidel); the returned point is
    // admitted only by the caller's certificate either way.
    if (grad_out && !cov && cd_grad_reuse_enabled()) {
      double mv = 0.0;
      bool enter = false;
      for (int j = 0; j < p && !enter; ++j) {
        if (d(j) <= 0.0) continue;
        const double lj = lam_j(j);
        const double gj = c(j) + d(j) * beta(j);
        double bnew;
        if (twin)          bnew = twin->prox_scalar(gj / d(j), lj / d(j));
        else if (mcp)      bnew = mcp_coordinate_min(gj, d(j), lj, mcp_gamma);
        else if (gj > lj)  bnew = (gj - lj) / d(j);
        else if (gj < -lj) bnew = (gj + lj) / d(j);
        else                   bnew = 0.0;
        if (beta(j) == 0.0) { if (bnew != 0.0) enter = true; continue; }
        mv = std::max(mv, std::abs(bnew - beta(j)));
      }
      if (!enter && mv <= move_tol) {
        ++sweeps; diag_work(Work::cd_sweeps);
        grad_out->c = std::move(c);
        grad_out->r = residual.value();
        grad_out->rnorm = grad_out->r.norm();
        grad_out->valid = true;
        diag_work(Work::cd_gradient_reused);
        converged = true;
        break;
      }
    }

    // (3) Certifying full pass over ALL columns. With the active set stationary
    //     (step 1) and no strong-rule admissions (step 2), this pass (a) re-checks
    //     every inactive column UNSCREENED -- the safety net for any strong-rule
    //     miss -- and (b) takes a final exact update of the active coefficients so
    //     they are tightened to move_tol rather than left at the looser value the
    //     forcing-sequence active cycle stopped at (this materially improves the
    //     direction handed to the outer prox-Newton loop and keeps the outer
    //     GLM-KKT residual at the gate on poisson). It is the only remaining all-p
    //     update pass and runs ~once per subproblem solve in the common case.
    //     Dropping it was measured to loosen poisson KKT past the 1e-6 gate, so it
    //     is kept unconditionally. (The covariance idea would have made it cheaper
    //     but did not pay -- see the cov note above.)
    if (cov) rebuild_r();
    ++sweeps; diag_work(Work::cd_sweeps); diag_algorithm(Algorithm::coordinate_descent);
    if (prof) { glm_prof().cd_sweeps++; glm_prof().cd_full_sweeps++; }
    double maxmove = 0.0;
    bool admitted2 = false;
    { double _tcf2 = prof ? glm_prof_now() : 0.0;   // PROBE Part 2: full-sweep wall (certifying pass)
    for (int j = 0; j < p; ++j) {
      const bool was = (beta(j) != 0.0);
      const double mv = update_coord(j);
      maxmove = std::max(maxmove, mv);
      if (!was && beta(j) != 0.0) admitted2 = true;
    }
    if (prof) glm_prof().t_cd_fullsweep += glm_prof_now() - _tcf2; }
    if (!admitted2 && maxmove <= move_tol) { converged = true; break; }
  }

  // A solve that ends at the sweep budget without passing its convergence
  // test (the signature of the missed Newton attempts).
  if (!converged) diag_work(Work::cd_sweep_cap);
  SsnalResult res;
  res.x = beta;
  res.y = VectorXd::Zero(n);
  res.iter = sweeps;
  res.kkt = 0.0;
  res.converged = converged;
  res.sigma = sigma;
  return res;
}

// Compiled once, in the file that defines SPARSENAL_DEFINE_ENGINES.
#define SPARSENAL_GLM_CD_SOLVE_ONE_IMPL(Design) \
  SsnalResult glm_cd_solve_one_impl<Design> \
    (const Design& Atil, const VectorXd& btil, double lambda, VectorXd beta, double sigma, double tol, int \
    max_sweeps, double lambda_prev, const VectorXd& pf, bool aa_default_on, const VectorXd* cached_norms, \
    const VectorXd* cached_moments, double mcp_gamma, const TwinPenalty* twin, bool lasso_newton, \
    GlmWindowGram* wg, CdGradient* grad_out, bool active_window)
#ifdef SPARSENAL_DEFINE_ENGINES
template SPARSENAL_GLM_CD_SOLVE_ONE_IMPL(DenseDesignMap);
template SPARSENAL_GLM_CD_SOLVE_ONE_IMPL(SparseAffineDesign);
#else
extern template SPARSENAL_GLM_CD_SOLVE_ONE_IMPL(DenseDesignMap);
extern template SPARSENAL_GLM_CD_SOLVE_ONE_IMPL(SparseAffineDesign);
#endif
#undef SPARSENAL_GLM_CD_SOLVE_ONE_IMPL

// The coordinate-descent solve (see glm_cd_solve_one_impl), unchanged
// signature.
template <typename Design>
inline SsnalResult glm_cd_solve_one(const Design& Atil, const VectorXd& btil,
                                    double lambda, VectorXd beta,
                                    double sigma, double tol, int max_sweeps,
                                    double lambda_prev = -1.0,
                                    const VectorXd& pf = VectorXd(),
                                    bool aa_default_on = true,
                                    const VectorXd* cached_norms = nullptr,
                                    const VectorXd* cached_moments = nullptr,
                                    double mcp_gamma = 0.0,
                                    const TwinPenalty* twin = nullptr,
                                    bool lasso_newton = false,
                                    GlmWindowGram* wg = nullptr, bool active_window = false) {
  return glm_cd_solve_one_impl(design_view(Atil), btil, lambda, std::move(beta), sigma, tol, max_sweeps,
                               lambda_prev, pf, aa_default_on, cached_norms, cached_moments,
                               mcp_gamma, twin, lasso_newton, wg, nullptr, active_window);
}

// The same solve that also returns the gradient at a converged point
// (CdGradient), as a separately named entry so that an argument
// added to glm_cd_solve_one later cannot bind to grad. Used by the Gaussian
// MCP and TWIN coordinate routes (coordinate_paths.h) and the sparse lasso
// coordinate path (gaussian_cd_path.h); Anderson acceleration on, no window
// Gram, no lasso Newton step, as at those call sites before.
template <typename Design>
inline SsnalResult glm_cd_solve_one_grad(const Design& Atil, const VectorXd& btil,
                                         double lambda, VectorXd beta,
                                         double sigma, double tol, int max_sweeps,
                                         double lambda_prev, const VectorXd& pf,
                                         const VectorXd* cached_norms,
                                         const VectorXd* cached_moments,
                                         double mcp_gamma, const TwinPenalty* twin,
                                         CdGradient& grad) {
  return glm_cd_solve_one_impl(design_view(Atil), btil, lambda, std::move(beta), sigma, tol, max_sweeps,
                               lambda_prev, pf, true, cached_norms, cached_moments,
                               mcp_gamma, twin, false, nullptr, &grad);
}

}  // namespace sparsenal

#endif  // SPARSENAL_GLM_CD_INNER_H
