#ifndef SPARSENAL_ENGINE_H
#define SPARSENAL_ENGINE_H

#include "penalty_lasso.h"
#include "penalty_mcp.h"
#include "penalty_ssl.h"
#include "penalty_twin.h"
#include "cv_worker.h"
#include "sparsenal_types.h"
#include "sparse_design.h"
#include "solver.h"
#include "chol_update.h"
#include "work_buffer.h"
#include "glm_prof.h"  // PROF (env-gated; inert unless SSNAL_GLM_PROF set)
#include "path_stop.h"
#include "proximal_merit.h"
#include "penalty_stationarity.h"
#include <vector>
#include <algorithm>

namespace sparsenal {

// Temporary diagnostics (env SSNAL_DIAG=1): total inner Newton steps, total
// factorizations (cache misses), max active-set size, and how often |J| > n.
struct SsnalDiag {
  long inner = 0, factor = 0, maxJ = 0, n = 0, Jgtn = 0;
};
// thread_local: the threaded fold route (src/utilities.cpp) reaches the
// unconditional counter updates below from worker threads.
inline SsnalDiag& ssnal_diag() { static thread_local SsnalDiag d; return d; }

// ---------------------------------------------------------------------------
// Inner-Newton Cholesky repair caps (shared by ALL penalties via CholFactor).
//
// When the active set J changes by `delta` columns at the same sigma, we can
// either rank-1 update/downdate the maintained factor in place ("repair") or
// throw it away and refactor from scratch in O(k^3/3). A repair of `delta`
// columns costs ~ delta * 1.5 k^2 flops at memory bandwidth. Repair wins while
//     delta * 1.5 k^2  <  k^3 / 3   <=>   delta < k / 4.5  ~  k / 2 (allowing
// for the fact that the in-place ops run at near-cache speed, which the flop
// count understates). The earlier conservative cap (k/8, abs 32) refactored far
// more often than the measured breakeven warranted; these constants track the
// actual crossover.
//   chol_repair_delta_cap(k) = k/2 : per-step delta ceiling for taking a repair.
//   chol_repair_budget(k)    = max(64, 8k) : cumulative repairs allowed before a
//     fresh factorize is forced anyway (bounds accumulated downdate error and
//     keeps the amortized repair cost below one factorize).
inline long chol_repair_delta_cap(long k) { return std::max(1L, k / 2); }
inline long chol_repair_budget(long k) {
  // Test hook: SSNAL_CHOL_REPAIR_BUDGET=<n>, n >= 0, replaces the
  // budget so a test can exhaust it; unset in normal use.
  if (const char* e = std::getenv("SSNAL_CHOL_REPAIR_BUDGET")) {
    char* end = nullptr;
    const long v = std::strtol(e, &end, 10);
    if (end != e && *end == '\0' && v >= 0) return v;
  }
  return std::max(64L, 8L * k);
}

// Path-level carry of the reduced Newton factor. A lambda path at
// fixed G holds sigma constant over long stretches while the active set moves
// by a few columns per point, so the factor of M = diag(dadd) + G[J,J] left
// by one point is exact for the next point's first Newton system up to those
// columns. The path drivers keep one CholFactor across points; the solve keys
// it on (sorted J, sigma, addends) exactly as it does within a point, and
// repairs or refactors through the same caps. Before its first use in a new
// point a carried factor must also pass a backward-error check (O(k^2));
// otherwise it is refactored. SSNAL_CHOL_CARRY=0 restores the cold factor per
// point. Read per path call, so a test can toggle it (chol_carry_enabled(),
// chol_update.h).
// Largest backward error accepted for a carried factor. A fresh Cholesky
// factor of a k x k SPD matrix reaches O(k eps), about 4e-13 at k = 2000.
constexpr double kCholCarryBackwardTol = 1e-10;

// Check of a carried factor before its first solve in a new lambda, shared
// by the dual-space and Gram-space solves. The exact key (sorted J, sigma,
// addends) already decides reuse and repair; this check measures the factor
// against the caller's current G, sigma and addends on a hashed +-1 probe
// (CholFactor::backward_error). It guards against a G that changed under a
// carried factor (G is not part of the key; within one ssnal_solve_path call
// it is fixed) and against rounding drift accumulated by repairs across
// lambdas; a failure refactors. Counts carried factors and rejections.
inline bool chol_carry_validate(CholFactor& chol, const MatrixXd& G,
                                const std::vector<int>& idx, double sigma,
                                const VectorXd& dadd, bool ready) {
  if (!(ready && chol.check_pending())) return ready;
  chol.clear_check();
  diag_work(Work::factor_carried);
  if (!chol_carry_force_reject() &&
      chol.backward_error(G, sigma, dadd) <= kCholCarryBackwardTol) return true;
  diag_work(Work::factor_carry_rejected);
  diag_work(Work::factor_refactored);
  ssnal_diag().factor++;
  return chol.factorize(G, idx, sigma, dadd);
}

struct SsnalResult {
  VectorXd x;
  VectorXd y;
  int iter;
  double kkt;
  bool converged;
  double sigma;
};

// ---------------------------------------------------------------------------
// Dual-space solver: operates on the n-dimensional dual variable y. The
// gradient g = y + b - A x~ is formed directly (exact, no cancellation), so this
// is the numerically robust path -- it works with A (condition number kappa),
// not A^T A (kappa^2). When a precomputed Gram G is supplied, the Newton system's
// active block M = (1/sigma)I + G[J,J] is extracted from G in O(k^2) instead of
// recomputing A_J^T A_J in O(k^2 n); the gradient/matvecs stay in dual space.
// Penalty must provide static prox/active/value/kkt_residual (see LassoPenalty).
// ---------------------------------------------------------------------------
template <typename Penalty, typename Design>
SsnalResult ssnal_solve_one_impl(const Design& A, const VectorXd& b, double lambda,
                            VectorXd x, VectorXd y, double sigma, int solver_code,
                            double tol, int max_outer, int max_inner,
                            double sigma_scale, double sigma_max,
                            const MatrixXd* G,
                            const VectorXd* Atb, double bb,
                            CholFactor* chol_ext,
                            const Penalty& pen,
                            WorkMatrix* aj_ext) {
  sigma_max=proximal_sigma_limit(pen,sigma_max);
  sigma=bounded_proximal_sigma(pen,sigma,sigma_max);
  bool converged = false;
  int outer_iter = 0;
  double Rlast = -1.0;   // last computed KKT residual; reused by the return
  const int n = A.rows(), p = A.cols();
  VectorXd Aty = A.transpose() * y;  // maintained incrementally below
  // Wide (p >> n) with a precomputed Gram: route the two O(n p) per-step matvecs
  // -- A^T d and the KKT's A^T(Ax-b) -- through G, giving O(p k) and O(p*nnz(x)).
  // For square/tall-ish active sets (k ~ n ~ p) the dense matvecs vectorize
  // better, so keep them there; this flag gates the swap to the wide regime.
  const bool wide = (G != nullptr && Atb != nullptr && p > 2 * n);
  // Which KKT residual to use is a SEPARATE decision from the A^T d routing
  // above. `wide` is right for A^T d (d is a dense n-vector, no sparsity to
  // exploit, so the Gram only wins when p > 2n). But kkt_residual_gram
  // accumulates Gx over only the NONZERO columns of x, so it costs
  // O(p * nnz(x)) against the dense form's O(np) -- it wins whenever
  // nnz(x) < n, which on a lasso path is essentially always. Gating it on
  // `wide` left n>p / big / tall paying a full O(np) pass per ALM outer step.
  const bool kkt_via_gram = (G != nullptr && Atb != nullptr);
  // Measurement override for the A^T d route. The default remains the
  // accuracy-protecting wide-only policy documented at the use site below.
  bool gram_atd = wide ||
      (Penalty::prefer_tall_gram_atd() && G != nullptr && Atb != nullptr &&
       n > 2 * p);
  { const char* e = std::getenv("SSNAL_GRAM_ATD");
    if (e) gram_atd = std::atoi(e) != 0 && G != nullptr && Atb != nullptr; }
  // Recover A_J^T(-grad) from the cached Gram block instead of a dense A_J^T
  // matvec. MCP enables this when G and A^T b already exist: its long inner
  // solves amortize the active-block cache across every tested shape. Other
  // penalties retain the direct route. The environment variable is an A/B
  // override, with 0 selecting the legacy dense product.
  bool gram_ajtrhs = Penalty::prefer_gram_ajtrhs() &&
      G != nullptr && Atb != nullptr;
  { const char* e = std::getenv("SSNAL_GRAM_AJTRHS");
    if (e) gram_ajtrhs = std::atoi(e) != 0 && G != nullptr && Atb != nullptr; }
  int ls_max = Penalty::line_search_max_trials();
  { const char* e = std::getenv("SSNAL_LS_MAX");
    if (e) {
      const int v = std::atoi(e);
      if (v >= 1 && v <= 30) ls_max = v;
    }
  }
  auto kkt = [&](const VectorXd& xx) {
    return kkt_via_gram ? pen.kkt_residual_gram(xx, *G, *Atb, bb, lambda)
                        : pen.kkt_residual(xx, A, b, lambda);
  };
  // Cache the Cholesky of the Newton block M = (1/sigma)I + G[J,J]. M depends
  // only on the active set J and sigma; sigma is fixed within an outer iteration,
  // so once J stabilizes (typical after the first inner step), both the O(k^2)
  // Gram extraction and the O(k^3) factorization are skipped on later inner steps
  // -- the cubic Newton floor that dominates the square / moderate-wide regimes.
  // Only used on the G-extraction path (the no-G solver factors A_J directly).
  // When chol_ext is supplied (GLM frozen-weight window), the factor PERSISTS
  // across ssnal_solve_one calls -- it is keyed on (sorted active set, sigma),
  // so it self-invalidates whenever sigma changes (each ALM outer step) or the
  // set shifts (existing exact-match/append/drop repair). The caller resets it
  // on a weight refresh (when GWW changes), keeping reuse exact. Defaults to a
  // local cold factor so all other callers are unaffected.
  CholFactor chol_local;
  CholFactor& chol = chol_ext ? *chol_ext : chol_local;
  // A is fixed for this solve. Materializing A[,J] on every Newton step was a
  // large, exact-copy cost for non-convex penalties, whose inner loops can take
  // tens of thousands of steps while J is unchanged. Cache it by the complete
  // sorted active-set key; a cache hit changes no arithmetic below.
  // The copy lives in a WorkMatrix (work_buffer.h): the caller's
  // path-level buffer when given (aj_ext), so a path reallocates it only when
  // |J| outgrows its capacity instead of at every change of |J|. Only the
  // storage is shared between calls; each call refills it before first use.
  WorkMatrix aj_local, gjj_local;
  WorkMatrix& aj_buf = aj_ext ? *aj_ext : aj_local;
  int AJ_cols = 0;
  std::vector<int> AJ_idx_cache;
  bool AJ_cache_valid = false;
  bool GJJ_cache_valid = false;
  diag_algorithm(Algorithm::ssnal_dual);
  for (int k = 0; k < max_outer; ++k) {
    diag_work(Work::ssnal_outer);
    outer_iter = k + 1;
    for (int j = 0; j < max_inner; ++j) {
      diag_work(Work::newton_inner);
      const double t = sigma * lambda;
      VectorXd arg = x - sigma * Aty;
      auto act = pen.active(arg, t, sigma);
      int kct = 0; for (int i = 0; i < act.size(); ++i) kct += act(i) ? 1 : 0;
      // Per-coordinate diagonal of the prox Jacobian (active order) and the
      // active prox value. For the lasso vj is all-ones and xtilA = v -/+ t, so
      // every expression below reduces EXACTLY to the original soft-threshold
      // code path. Non-convex penalties supply a true per-coordinate diagonal.
      VectorXd vj = pen.jac_active(arg, act, t, sigma);
      VectorXd xtilA = pen.prox_active(arg, act, t, sigma);
      VectorXd xtilJ(kct);
      std::vector<int> idx;
      idx.reserve(kct);
      for (int i = 0, c = 0; i < act.size(); ++i) if (act(i)) {
        xtilJ(c) = xtilA(c);
        idx.push_back(i);
        ++c;
      }
      if (!AJ_cache_valid || idx != AJ_idx_cache) {
        Eigen::Map<MatrixXd> AJw = aj_buf.view(n, kct, p);
        for (int c = 0; c < kct; ++c) AJw.col(c) = A.col(idx[c]);
        AJ_cols = kct;
        if (gram_ajtrhs) {
          Eigen::Map<MatrixXd> GJJw = gjj_local.square(kct, p);
          for (int bcol = 0; bcol < kct; ++bcol)
            for (int a = 0; a < kct; ++a)
              GJJw(a, bcol) = (*G)(idx[a], idx[bcol]);
          GJJ_cache_valid = true;
        }
        AJ_idx_cache = idx;
        AJ_cache_valid = true;
        if (glm_prof_on()) glm_prof().inner_aj_rebuilds++;
      }
      // Views of the cached blocks (same layout as a MatrixXd of their shape).
      const Eigen::Map<const MatrixXd> AJ(aj_buf.view(n, AJ_cols, p).data(), n, AJ_cols);
      const bool _gp = glm_prof_on();  // PROF GP7: chol_rest sub-split timers
      double _tm = _gp ? glm_prof_now() : 0.0;  // PROF GP7: iv_matvec (grad apply)
      VectorXd grad = y + b - AJ * xtilJ;               // 1 matvec (active cols)
      if (_gp) glm_prof().t_iv_matvec += glm_prof_now() - _tm;
      if (grad.norm() < tol) break;
      if (_gp) glm_prof().inner_newton_iters++;  // PROF GP7: inner Newton step taken
      { SsnalDiag& dg = ssnal_diag(); dg.inner++; dg.n = n;
        if (kct > dg.maxJ) dg.maxJ = kct;
        if (kct > n) dg.Jgtn++;
      }
      VectorXd d, Atd;
      bool atd_done = false;
      if (G && kct > n) {
        // |J| > n: the reduced system M is |J| x |J|, but the equivalent dual
        // system V = I + sigma A_J A_J^T is only n x n -- solve the smaller one
        // directly. The active set balloons past n transiently in p >> n
        // problems (e.g. ill-conditioned wide), where these few steps carry a
        // disproportionate O(|J|^3) cost. The M-cache is for the reduced system,
        // so invalidate it here. d is then a general n-vector with no sparse
        // structure, so A^T d is an honest O(n p) matvec.
        ssnal_diag().factor++;
        if (glm_prof_on()) glm_prof_record_factor(0, idx, n, false);  // kct>n V-solve
        const bool _pf = glm_prof_on(); double _tf = _pf ? glm_prof_now() : 0.0;  // PROF GP6: this whole dense V build+solve is "factorize" cost
        MatrixXd V = MatrixXd::Identity(n, n);
        // (I + sigma AJ diag(vj) AJ^T) = (I + sigma AJS AJS^T), AJS = AJ sqrt(vj).
        // Identity Jacobian (lasso): vj == 1, so AJS == AJ -- skip the n x k copy.
        if (Penalty::jac_is_identity()) {
          add_gram(V, AJ, sigma);
        } else {
          MatrixXd AJS = AJ * vj.cwiseSqrt().asDiagonal();
          add_gram(V, AJS, sigma);
        }
        d = V.selfadjointView<Eigen::Lower>().llt().solve(-grad);
        if (_pf) glm_prof().t_fac += glm_prof_now() - _tf;
        { double _tm2 = _gp ? glm_prof_now() : 0.0;  // PROF GP7: iv_matvec (dense A^T d, kct>n)
        Atd = A.transpose() * d;
        if (_gp) glm_prof().t_iv_matvec += glm_prof_now() - _tm2; }
        atd_done = true;
        chol.reset();
      } else if (G) {
        // Per-index diagonal addend for the reduced Newton block M = diag(dadd)
        // + G[J,J], in idx (sorted-J) order. Lasso: dadd = 1/sigma uniformly.
        VectorXd dadd(kct);
        // Engine assumes vj > 0 (prox-Jacobian diagonal is positive); the path drivers
        // enforce this via the sigma-cap (e.g. sigma < gamma for MCP). vj==0 would make
        // M singular at factorize time.
        for (int a = 0; a < kct; ++a) dadd(a) = 1.0 / (sigma * vj(a));
        const bool same_sigma = chol.valid() && chol.sigma_val() == sigma;
        // PROF: snapshot chol state BEFORE any repair mutates it, to attribute
        // the trigger of a subsequent full factorize.
        const bool prof_was_valid = chol.valid();
        const bool prof_same_set = chol.valid() && chol.sorted_set() == idx;
        // dadd matches the cached factor only if the active set AND the per-index
        // addends agree. For the lasso dadd is uniform 1/sigma and unchanging, so
        // dadd_matches is always true when the set+sigma match.
        bool ready = same_sigma && chol.sorted_set() == idx &&
                     chol.dadd_matches(dadd);
        if (!ready) {
          // Repair only if the addends on the RETAINED coordinates are unchanged
          // (a moving vj on a shared coordinate breaks the bordered update). For
          // the lasso the addends never change, so the repair gate is unaffected.
          if (same_sigma && chol.dadd_matches_retained(idx, dadd)) {
            std::vector<int> adds, drops;
            std::set_difference(idx.begin(), idx.end(),
                chol.sorted_set().begin(), chol.sorted_set().end(),
                std::back_inserter(adds));
            std::set_difference(chol.sorted_set().begin(), chol.sorted_set().end(),
                idx.begin(), idx.end(), std::back_inserter(drops));
            const long delta = (long)(adds.size() + drops.size());
            // PROF: record the J-change delta distribution (decision gate for
            // loosening the repair caps). Recorded for EVERY same-sigma J-change,
            // independent of whether the repair below is taken.
            if (glm_prof_on()) glm_prof_record_jdelta(delta, kct);
            // Breakeven (measured): one in-place repair op costs ~1.5 k^2
            // flops at memory speed vs k^3/3 for a fresh factor; repair wins
            // while delta < k/2 (see chol_repair_delta_cap), bounded by a
            // cumulative repair budget before forcing a fresh factorize.
            if (delta <= chol_repair_delta_cap(kct) &&
                chol.repairs_since_factor() + delta <= chol_repair_budget(kct)) {
              const bool _pf = glm_prof_on(); double _tf = _pf ? glm_prof_now() : 0.0;  // PROF GP6: repair = factorize cost
              for (int jd : drops) if (!chol.drop(jd)) break;
              if (chol.valid())
                for (int ja : adds) {
                  // addend for coordinate ja: find its position in idx.
                  int ai = (int)(std::lower_bound(idx.begin(), idx.end(), ja)
                                 - idx.begin());
                  if (!chol.append(*G, ja, dadd(ai))) break;
                }
              ready = chol.valid() && chol.sorted_set() == idx;
              if (ready) diag_work(Work::factor_repaired);
              if (_pf) glm_prof().t_fac += glm_prof_now() - _tf;
            }
          }
          if (!ready) {
            ssnal_diag().factor++;
            diag_work(Work::factor_refactored);
            if (glm_prof_on()) {
              // Attribute the trigger of this full O(k^3) factorize:
              //   - factor was invalid on entry: caller reset it on a weight
              //     refresh (or first-ever use) => weight (3) unless the window
              //     tracker says no W change is pending, in which case first/other.
              //   - valid + same set but different sigma => sigma (1).
              //   - valid + same sigma but set differs (repair declined/failed)
              //     => J-set change (2).
              //   - valid + different sigma AND different set: dominant change is
              //     sigma (the repair path is gated on same_sigma, so a sigma
              //     change always forces a refactor regardless of the set) => (1).
              int trig;
              bool sigma_only = false;
              if (!prof_was_valid) {
                trig = glm_prof_win().pending_weight ? 3 : 0;
                glm_prof_win().pending_weight = false;
              } else if (prof_same_set) {
                trig = 1;             // only sigma differs (set identical)
                sigma_only = true;    // G[J,J] unchanged -> Gram extract redundant
              } else if (same_sigma) {
                trig = 2;             // same sigma, set changed, repair not taken
              } else {
                trig = 1;             // sigma changed (and set too)
              }
              glm_prof_record_factor(trig, idx, kct, sigma_only);
            }
            { const bool _pf = glm_prof_on(); double _tf = _pf ? glm_prof_now() : 0.0;  // PROF GP6: full factorize
              ready = chol.factorize(*G, idx, sigma, dadd);
              if (_pf) glm_prof().t_fac += glm_prof_now() - _tf; }
          }
        }
        // A factor carried in from the previous lambda (and possibly repaired
        // above) is checked once before its first solve in this lambda.
        ready = chol_carry_validate(chol, *G, idx, sigma, dadd, ready);
        // Woodbury with the maintained Gram-block factor:
        // d = rhs - AJ M^{-1}(AJ^T rhs).
        VectorXd rhs = -grad;
        VectorXd AJtg;
        if (gram_ajtrhs && GJJ_cache_valid) {
          // A_J^T(-grad) = G[J,J] xtil_J - (A^T y)_J - (A^T b)_J.
          // The complete sorted active-set key makes GJJ_cache exact for J.
          double _tgr = _gp ? glm_prof_now() : 0.0;
          const Eigen::Map<const MatrixXd> GJJ_cache(
              gjj_local.square(kct, p).data(), kct, kct);
          AJtg.noalias() = GJJ_cache * xtilJ;
          for (int c = 0; c < kct; ++c)
            AJtg(c) -= Aty(idx[c]) + (*Atb)(idx[c]);
          if (_gp) glm_prof().t_iv_gram += glm_prof_now() - _tgr;
        } else {
          double _tm3 = _gp ? glm_prof_now() : 0.0;  // PROF GP7: iv_matvec (AJ^T rhs)
          AJtg = AJ.transpose() * rhs;
          if (_gp) glm_prof().t_iv_matvec += glm_prof_now() - _tm3;
        }
        VectorXd w;
        if (ready) {
          const bool _ps = glm_prof_on(); double _ts = _ps ? glm_prof_now() : 0.0;  // PROF GP6: triangular backsolve
          w = chol.solve_sorted(AJtg);
          if (_ps) glm_prof().t_slv += glm_prof_now() - _ts;
        } else {
          // Factorization failure (M is PD by construction, so this is a
          // pathological numerical case): solve inline without caching.
          const bool _pf = glm_prof_on(); double _tf = _pf ? glm_prof_now() : 0.0;  // PROF GP6: inline build+solve = factorize cost
          MatrixXd M(kct, kct);
          for (int bcol = 0; bcol < kct; ++bcol)
            for (int a = 0; a < kct; ++a)
              M(a, bcol) = (*G)(idx[a], idx[bcol]);
          M.diagonal() += dadd;
          w = M.ldlt().solve(AJtg);
          if (_pf) glm_prof().t_fac += glm_prof_now() - _tf;
        }
        { double _tm4 = _gp ? glm_prof_now() : 0.0;  // PROF GP7: iv_matvec (AJ*w to form d)
        d = rhs - AJ * w;
        if (_gp) glm_prof().t_iv_matvec += glm_prof_now() - _tm4; }
        // NOTE (measured 2026-07-24, do NOT enable this merely for `kct < n`):
        // the identity below makes the Gram route exact in real arithmetic and
        // it IS cheaper whenever k < n, so gating it on `wide` (p > 2n) looks
        // like a mis-gating. It is not. The Gram carries kappa^2 conditioning,
        // and this Atd feeds the INCREMENTALLY maintained Aty (Aty += alpha*Atd),
        // so the error compounds across inner steps. Widening the gate to
        // kct < n measured NO speed gain and degraded big 2000x500 accuracy
        // from max_kkt 1.0e-09 to 1.7e-07. The `wide` gate is an accuracy
        // guard, not just a cost heuristic. MCP is the narrow exception: its
        // very long inner solves amortize this route when the reduced problem is
        // clearly tall (n > 2|W|), while square MCP measured a regression.
        if (gram_atd) {
          // A^T d = -Aty - Atb + G[:,J] (xtilJ - w), O(p k) instead of O(n p).
          double _tgr = _gp ? glm_prof_now() : 0.0;  // PROF GP7: iv_gram (A^T d Gram-col accumulation)
          VectorXd coef = xtilJ - w;
          Atd = -Aty - *Atb;
          for (int c = 0; c < kct; ++c) Atd.noalias() += G->col(idx[c]) * coef(c);
          if (_gp) glm_prof().t_iv_gram += glm_prof_now() - _tgr;
          atd_done = true;
        }
      } else {
        // (I + sigma AJ diag(vj) AJ^T) d = -grad. Column-scale AJ by sqrt(vj)
        // so (AJS)(AJS)^T = AJ diag(vj) AJ^T. Lasso vj=1 => AJS == AJ exactly,
        // so the identity Jacobian passes bare AJ and skips the n x k copy.
        if (Penalty::jac_is_identity()) {
          d = newton_solve(solver_code, AJ, sigma, -grad);
        } else {
          MatrixXd AJS = AJ * vj.cwiseSqrt().asDiagonal();
          d = newton_solve(solver_code, AJS, sigma, -grad);
        }
      }
      if (!atd_done) {
        double _tm5 = _gp ? glm_prof_now() : 0.0;  // PROF GP7: iv_matvec (dense A^T d)
        Atd = A.transpose() * d;           // 1 matvec
        if (_gp) glm_prof().t_iv_matvec += glm_prof_now() - _tm5;
      }
      double yy = y.squaredNorm(), by = b.dot(y);
      double yd = y.dot(d), dd = d.squaredNorm(), bd = b.dot(d);
      auto psi_alpha = [&](double alpha) {
        VectorXd argi = arg - (sigma * alpha) * Atd;
        VectorXd xt = pen.prox(argi, t, sigma);
        const double base=0.5*(yy+2.0*alpha*yd+alpha*alpha*dd)+(by+alpha*bd);
        if constexpr (Penalty::is_one_homogeneous())
          return base-(1.0/sigma)*x.dot(x-xt)+(1.0/(2.0*sigma))*(x-xt).squaredNorm();
        return base+proximal_merit_term(x,argi,xt,lambda,sigma,pen);
      };
      double _tls = _gp ? glm_prof_now() : 0.0;  // PROF GP7: iv_ls (line-search prox evals)
      double f0 = psi_alpha(0.0), gd = grad.dot(d), alpha = 1.0;
      bool accepted = false;
      for (int ls = 0; ls < ls_max; ++ls) {
        if (_gp) glm_prof().inner_ls_trials++;  // PROF GP7: inner line-search trial
        if (psi_alpha(alpha) <= f0 + 1e-4 * alpha * gd) { accepted = true; break; }
        alpha *= 0.5;
      }
      // Preserve the old exhausted-search fallback magnitude when a policy
      // truncates the empirically futile tail. A late legacy acceptance can be
      // bypassed, so penalty-specific regression tests certify path agreement.
      if (!accepted && ls_max < 30) alpha = std::ldexp(1.0, -30);
      if (_gp) glm_prof().t_iv_ls += glm_prof_now() - _tls;
      if constexpr (!Penalty::is_one_homogeneous()) {
        if (!accepted) { diag_work(Work::line_search_exhausted); break; }
      }
      y += alpha * d;
      Aty += alpha * Atd;
      if (!accepted) { diag_work(Work::line_search_exhausted); break; }
    }
    x = pen.prox(x - sigma * Aty, sigma * lambda, sigma);
    // Keep the residual: x does not change between here and the return, so
    // recomputing kkt(x) there would repeat a full O(np) (or O(p*nnz)) pass.
    Rlast = kkt(x);
    if (Rlast < tol) { converged = true; break; }
    sigma = std::min(sigma * sigma_scale, sigma_max);
  }
  return SsnalResult{x, y, outer_iter,
                     Rlast >= 0.0 ? Rlast : kkt(x), converged, sigma};
}

// Compiled once, in the file that defines SPARSENAL_DEFINE_ENGINES.
#define SPARSENAL_SSNAL_SOLVE_ONE(Penalty, Design) \
  SsnalResult ssnal_solve_one_impl<Penalty, Design> \
    (const Design& A, const VectorXd& b, double lambda, VectorXd x, VectorXd y, double sigma, int \
    solver_code, double tol, int max_outer, int max_inner, double sigma_scale, double sigma_max, const \
    MatrixXd* G, const VectorXd* Atb, double bb, CholFactor* chol_ext, const Penalty& pen, WorkMatrix* \
    aj_ext)
#ifdef SPARSENAL_DEFINE_ENGINES
template SPARSENAL_SSNAL_SOLVE_ONE(LassoPenalty, DenseDesignMap);
template SPARSENAL_SSNAL_SOLVE_ONE(MCPPenalty, DenseDesignMap);
template SPARSENAL_SSNAL_SOLVE_ONE(SSLPenalty, DenseDesignMap);
template SPARSENAL_SSNAL_SOLVE_ONE(TwinPenalty, DenseDesignMap);
template SPARSENAL_SSNAL_SOLVE_ONE(LassoPenalty, SparseAffineDesign);
template SPARSENAL_SSNAL_SOLVE_ONE(MCPPenalty, SparseAffineDesign);
template SPARSENAL_SSNAL_SOLVE_ONE(SSLPenalty, SparseAffineDesign);
template SPARSENAL_SSNAL_SOLVE_ONE(TwinPenalty, SparseAffineDesign);
#else
extern template SPARSENAL_SSNAL_SOLVE_ONE(LassoPenalty, DenseDesignMap);
extern template SPARSENAL_SSNAL_SOLVE_ONE(MCPPenalty, DenseDesignMap);
extern template SPARSENAL_SSNAL_SOLVE_ONE(SSLPenalty, DenseDesignMap);
extern template SPARSENAL_SSNAL_SOLVE_ONE(TwinPenalty, DenseDesignMap);
extern template SPARSENAL_SSNAL_SOLVE_ONE(LassoPenalty, SparseAffineDesign);
extern template SPARSENAL_SSNAL_SOLVE_ONE(MCPPenalty, SparseAffineDesign);
extern template SPARSENAL_SSNAL_SOLVE_ONE(SSLPenalty, SparseAffineDesign);
extern template SPARSENAL_SSNAL_SOLVE_ONE(TwinPenalty, SparseAffineDesign);
#endif
#undef SPARSENAL_SSNAL_SOLVE_ONE
template <typename Penalty, typename Design>
inline SsnalResult ssnal_solve_one(const Design& A, const VectorXd& b, double lambda,
                            VectorXd x, VectorXd y, double sigma, int solver_code,
                            double tol, int max_outer, int max_inner,
                            double sigma_scale, double sigma_max,
                            const MatrixXd* G,
                            const VectorXd* Atb, double bb,
                            CholFactor* chol_ext,
                            const Penalty& pen,
                            WorkMatrix* aj_ext = nullptr) {
  return ssnal_solve_one_impl<Penalty>(design_view(A), b, lambda, x, y, sigma, solver_code, tol, max_outer,
      max_inner, sigma_scale, sigma_max, G, Atb, bb, chol_ext, pen, aj_ext);
}

// ---------------------------------------------------------------------------
// Gram-space solver: the same SSNAL iteration written entirely in p-space.
//
// Given G = A^T A (p x p), Atb = A^T b (p), bb = ||b||^2, the dual variable y is
// never materialized; we carry only Aty = A^T y (p) and scalars yy = ||y||^2,
// by = b^T y. Each inner step is O(p k + k^2 + k^3), INDEPENDENT of n -- the
// decisive win for tall (n >> p). Restricted to tall problems by the caller: in
// the n ~= p / collinear regime, forming A^T A squares the condition number and
// the ||g||^2 = (yy+2by+bb) - 2(...) + (...) expression cancels catastrophically,
// so the dual-space solver is used there instead.
//
// The dual state is re-derived from the warm-start x at entry via the primal-dual
// optimality relation y = A x - b (so Aty = Gx - Atb, etc.). This refresh each
// lambda keeps Aty from drifting across the whole path.
// ---------------------------------------------------------------------------
struct GramResult {
  VectorXd x;
  int iter;
  double kkt;
  bool converged;
  double sigma;
};

template <typename Penalty>
GramResult ssnal_solve_one_gram(const MatrixXd& G, const VectorXd& Atb, double bb,
                                double lambda, VectorXd x, double sigma, double tol,
                                int max_outer, int max_inner, double sigma_scale,
                                double sigma_max, const Penalty& pen,
                                CholFactor* chol_ext = nullptr) {
  KernelFrame profile(Kernel::ssnal_gram);
  sigma_max=proximal_sigma_limit(pen,sigma_max);
  sigma=bounded_proximal_sigma(pen,sigma,sigma_max);
  const int p = G.cols();
  bool converged = false;
  int outer_iter = 0;
  double Rlast = -1.0;   // last computed KKT residual; reused by the return
  int ls_max = Penalty::line_search_max_trials();
  { const char* e = std::getenv("SSNAL_LS_MAX");
    if (e) {
      const int v = std::atoi(e);
      if (v >= 1 && v <= 30) ls_max = v;
    }
  }

  // Gx for a sparse x, summing only active columns.
  auto gram_times = [&](const VectorXd& xx) {
    VectorXd Gx = VectorXd::Zero(p);
    for (int i = 0; i < p; ++i) if (xx(i) != 0.0) Gx.noalias() += G.col(i) * xx(i);
    return Gx;
  };
  auto kkt_gram = [&](const VectorXd& xx) {
    VectorXd Gx = gram_times(xx);
    VectorXd r = original_stationarity_map(xx,VectorXd(Gx-Atb),lambda,pen);
    double axmb2 = xx.dot(Gx) - 2.0 * xx.dot(Atb) + bb;
    if (axmb2 < 0.0) axmb2 = 0.0;
    return r.norm() / (1.0 + xx.norm() + std::sqrt(axmb2));
  };

  // Initialize the dual state from x via y = A x - b.
  VectorXd Gx0 = gram_times(x);
  VectorXd Aty = Gx0 - Atb;
  double yy = x.dot(Gx0) - 2.0 * x.dot(Atb) + bb;
  if (yy < 0.0) yy = 0.0;
  double by = x.dot(Atb) - bb;

  // Cache the active Gram block GJJ and its Cholesky M = (1/sigma)I + GJJ. Both
  // depend only on (active set J, sigma); sigma is fixed within an outer
  // iteration, so once J stabilizes the O(k^2) extraction and O(k^3)
  // factorization are skipped on later inner steps. Unlike the dual solver, the
  // Gram block itself is reused too (Gxt = GJJ xtilJ and the dd term need it).
  MatrixXd cachedGJJ;
  // chol_ext: a path-level factor carried across lambdas; it is
  // keyed on (sorted J, sigma, addends) like the local one, so a mismatch
  // repairs or refactors it. cachedGJJ stays local: its first use in a call
  // extracts the block afresh.
  CholFactor chol_local;
  CholFactor& chol = chol_ext ? *chol_ext : chol_local;
  std::vector<int> cachedIdx;   // tracks cachedGJJ (chol keeps its own set)
  double cachedSigma = -1.0;
  bool haveCache = false;

  diag_algorithm(Algorithm::ssnal_gram);
  for (int k = 0; k < max_outer; ++k) {

    diag_work(Work::ssnal_outer);
    outer_iter = k + 1;
    for (int j = 0; j < max_inner; ++j) {
      diag_work(Work::newton_inner);
      const double t = sigma * lambda;
      VectorXd arg = x - sigma * Aty;
      auto act = pen.active(arg, t, sigma);
      int kct = 0; for (int i = 0; i < p; ++i) kct += act(i) ? 1 : 0;
      // Per-coordinate prox-Jacobian diagonal + active prox value (active order).
      // Lasso: vj all-ones, xtilA = v -/+ t -> reduces to the old soft-threshold.
      VectorXd vj = pen.jac_active(arg, act, t, sigma);
      VectorXd xtilA = pen.prox_active(arg, act, t, sigma);
      std::vector<int> idx; idx.reserve(kct);
      VectorXd xtilJ(kct), AtyJ(kct), AtbJ(kct), dadd(kct);
      for (int i = 0, c = 0; i < p; ++i) if (act(i)) {
        xtilJ(c) = xtilA(c);
        AtyJ(c) = Aty(i);
        AtbJ(c) = Atb(i);
        // Engine assumes vj > 0 (prox-Jacobian diagonal is positive); the path drivers
        // enforce this via the sigma-cap (e.g. sigma < gamma for MCP). vj==0 would make
        // M singular at factorize time.
        dadd(c) = 1.0 / (sigma * vj(c));  // M = diag(dadd) + G[J,J], idx order
        idx.push_back(i);
        ++c;
      }
      // Reuse the cached Gram block + factor only when set, sigma AND the
      // per-index addends all match (the addends move only for non-lasso vj).
      const bool reuse = haveCache && cachedSigma == sigma && idx == cachedIdx &&
                         chol.dadd_matches(dadd);
      // Extract into a local when not reusing; only commit to the cache after
      // the break check passes, so cachedGJJ and cachedIdx never desync (a stale
      // pair could be wrongly reused once sigma saturates at sigma_max).
      MatrixXd GJJ_local;
      if (!reuse) {
        GJJ_local.resize(kct, kct);
        for (int bcol = 0; bcol < kct; ++bcol)
          for (int a = 0; a < kct; ++a)
            GJJ_local(a, bcol) = G(idx[a], idx[bcol]);
      }
      const MatrixXd& GJJ = reuse ? cachedGJJ : GJJ_local;

      VectorXd Gxt = GJJ * xtilJ;                        // k
      VectorXd AJtg = AtyJ + AtbJ - Gxt;                 // A_J^T g
      double gn2 = (yy + 2.0 * by + bb)
                   - 2.0 * (AtyJ + AtbJ).dot(xtilJ)
                   + xtilJ.dot(Gxt);
      if (gn2 < 0.0) gn2 = 0.0;
      if (std::sqrt(gn2) < tol) break;

      if (!reuse) {
        const bool same_sigma = chol.valid() && chol.sigma_val() == sigma;
        bool ready = same_sigma && chol.sorted_set() == idx &&
                     chol.dadd_matches(dadd);
        if (!ready && same_sigma && chol.dadd_matches_retained(idx, dadd)) {
          std::vector<int> adds, drops;
          std::set_difference(idx.begin(), idx.end(),
              chol.sorted_set().begin(), chol.sorted_set().end(),
              std::back_inserter(adds));
          std::set_difference(chol.sorted_set().begin(), chol.sorted_set().end(),
              idx.begin(), idx.end(), std::back_inserter(drops));
          const long delta = (long)(adds.size() + drops.size());
          if (delta <= chol_repair_delta_cap(kct) &&
              chol.repairs_since_factor() + delta <= chol_repair_budget(kct)) {
            for (int jd : drops) if (!chol.drop(jd)) break;
            if (chol.valid())
              for (int ja : adds) {
                int ai = (int)(std::lower_bound(idx.begin(), idx.end(), ja)
                               - idx.begin());
                if (!chol.append(G, ja, dadd(ai))) break;
              }
            ready = chol.valid() && chol.sorted_set() == idx;
            if (ready) diag_work(Work::factor_repaired);
          }
        }
        if (!ready) {
          ssnal_diag().factor++;
          diag_work(Work::factor_refactored);
          ready = chol.factorize(G, idx, sigma, dadd);
        }
        ready = chol_carry_validate(chol, G, idx, sigma, dadd, ready);
        if (!ready) engine_stop("ssnal_solve_one_gram: Newton factorization failed");
        cachedGJJ.swap(GJJ_local);   // commit; GJJ_local now emptied
        cachedIdx = idx;
        cachedSigma = sigma;
        haveCache = true;
      }
      VectorXd nAJtg = -AJtg;
      VectorXd w = chol.solve_sorted(nAJtg);
      VectorXd coef = xtilJ - w;                         // k

      VectorXd Atd = -Aty - Atb;                         // O(p k)
      for (int c = 0; c < kct; ++c) Atd.noalias() += G.col(idx[c]) * coef(c);

      double yd = -yy - by + AtyJ.dot(coef);
      double bd = -by - bb + AtbJ.dot(coef);
      double dd = gn2 + 2.0 * AJtg.dot(w) + w.dot(cachedGJJ * w);
      double gd = -gn2 - AJtg.dot(w);

      auto psi_alpha = [&](double alpha) {
        VectorXd argi = arg - (sigma * alpha) * Atd;
        VectorXd xt = pen.prox(argi, t, sigma);
        const double base=0.5*(yy+2.0*alpha*yd+alpha*alpha*dd)+(by+alpha*bd);
        if constexpr (Penalty::is_one_homogeneous())
          return base-(1.0/sigma)*x.dot(x-xt)+(1.0/(2.0*sigma))*(x-xt).squaredNorm();
        return base+proximal_merit_term(x,argi,xt,lambda,sigma,pen);
      };
      double f0 = psi_alpha(0.0), alpha = 1.0;
      bool accepted = false;
      for (int ls = 0; ls < ls_max; ++ls) {
        if (psi_alpha(alpha) <= f0 + 1e-4 * alpha * gd) { accepted = true; break; }
        alpha *= 0.5;
      }
      if (!accepted && ls_max < 30) alpha = std::ldexp(1.0, -30);
      if constexpr (!Penalty::is_one_homogeneous()) {
        if (!accepted) { diag_work(Work::line_search_exhausted); break; }
      }
      Aty += alpha * Atd;
      yy += 2.0 * alpha * yd + alpha * alpha * dd;
      by += alpha * bd;
      if (!accepted) { diag_work(Work::line_search_exhausted); break; }
    }
    x = pen.prox(x - sigma * Aty, sigma * lambda, sigma);
    // Re-anchor the dual state on x via y = A x - b. The incremental yy/by/Aty
    // updates inside the inner loop drift (the ||g||^2 scalar is a cancelling
    // difference of large Gram terms); refreshing every outer iteration -- not
    // just per lambda -- keeps that scalar accurate on hard lambdas that need
    // many outer steps. Gx is reused for the KKT test below.
    VectorXd Gx = gram_times(x);
    VectorXd r = original_stationarity_map(x,VectorXd(Gx-Atb),lambda,pen);
    double axmb2 = x.dot(Gx) - 2.0 * x.dot(Atb) + bb;
    if (axmb2 < 0.0) axmb2 = 0.0;
    // This ratio IS the Gram-space KKT residual, so keep it: the return would
    // otherwise redo gram_times(x) plus a full-p prox on the identical iterate.
    Rlast = r.norm() / (1.0 + x.norm() + std::sqrt(axmb2));
    if (Rlast < tol) {
      converged = true; break;
    }
    Aty = Gx - Atb;
    yy = x.dot(Gx) - 2.0 * x.dot(Atb) + bb;
    if (yy < 0.0) yy = 0.0;
    by = x.dot(Atb) - bb;
    sigma = std::min(sigma * sigma_scale, sigma_max);
  }
  return GramResult{x, outer_iter,
                    Rlast >= 0.0 ? Rlast : kkt_gram(x), converged, sigma};
}

// Compiled once, in the file that defines SPARSENAL_DEFINE_ENGINES.
#define SPARSENAL_SSNAL_SOLVE_ONE_GRAM(Penalty) \
  GramResult ssnal_solve_one_gram<Penalty> \
    (const MatrixXd& G, const VectorXd& Atb, double bb, double lambda, VectorXd x, double sigma, double tol, \
    int max_outer, int max_inner, double sigma_scale, double sigma_max, const Penalty& pen, CholFactor* \
    chol_ext)
#ifdef SPARSENAL_DEFINE_ENGINES
template SPARSENAL_SSNAL_SOLVE_ONE_GRAM(LassoPenalty);
template SPARSENAL_SSNAL_SOLVE_ONE_GRAM(MCPPenalty);
#else
extern template SPARSENAL_SSNAL_SOLVE_ONE_GRAM(LassoPenalty);
extern template SPARSENAL_SSNAL_SOLVE_ONE_GRAM(MCPPenalty);
#endif
#undef SPARSENAL_SSNAL_SOLVE_ONE_GRAM

// Solve the full lambda path in one call. A and b are copied once into native
// column-major storage; warm starts carry across consecutive lambdas.
template <typename Penalty>
struct SsnalPathResult {
  MatrixXd beta;       // p x nl
  std::vector<int> iter;
  int nfit = -1;        // lambdas actually solved; -1 => all
  // The sigma the path would carry into a next lambda (max(sigma, 1) after the
  // last solve); -1 when the path did not record it (working-set path).
  double sigma_next = -1.0;
};

// ---------------------------------------------------------------------------
// Working-set path for wide problems (p >> n). Most of the p columns never
// enter the model, yet every full-p operation (prox, A^T d, the KKT gradient)
// costs O(p). glmnet wins here by only ever touching a small candidate set.
//
// Per lambda: (1) a sequential strong rule picks a working set W from the
// gradient at the warm solution; (2) the restricted problem on columns W is
// solved with the dense dual solver, building the small Gram A_W^T A_W on the
// fly (so no p x p Gram is needed -- this is what makes p > 3000 tractable);
// (3) the full gradient A^T(Ax-b) is checked for KKT violators outside W, which
// are added and the restricted solve repeated until none remain (exact: the
// strong rule is only a heuristic, the violator check is the safety net). The
// full gradient is carried across lambdas, so the steady state is one O(n p)
// pass per lambda -- the same floor as glmnet's KKT check.
// ---------------------------------------------------------------------------
template <typename Penalty, typename Design>
SsnalPathResult<Penalty> ssnal_solve_path_wide(const Design& A, const VectorXd& b,
    const VectorXd& lambda, double sigma_init, double tol, int max_outer,
    int max_inner, double sigma_scale, double sigma_max, const Penalty& pen,
    PathStop stop = PathStop()) {
  const int n = A.rows(), p = A.cols(), nl = lambda.size();
  SsnalPathResult<Penalty> out;
  out.beta = MatrixXd::Zero(p, nl);
  out.iter.resize(nl);
  // Ever-active tracking for pmax: columns nonzero at ANY lambda solved so far
  // (not the current df), matching glmnet's semantics.
  std::vector<char> seen(p, 0);

  const VectorXd Atb = A.transpose() * b;     // O(n p), once
  const double bb = b.squaredNorm();

  VectorXd x = VectorXd::Zero(p), y = VectorXd::Zero(n);
  double sigma = sigma_init;
  double lam_prev = lambda(0);
  // Full gradient A^T(Ax-b) at the current x; x = 0 => grad = -Atb (no matvec).
  VectorXd grad_full = -Atb;

  std::vector<char> inW(p, 0);
  // Path-level storage for the engine's copy of the active columns.
  WorkMatrix aj_path;
  WorkMatrix* aj_ptr = work_buffer_enabled() ? &aj_path : nullptr;
  for (int j = 0; j < nl; ++j) {
    DiagnosticPoint diagnostic_point(j);
    const double lam = lambda(j);
    const double thr = 2.0 * lam - lam_prev;   // sequential strong rule
    std::fill(inW.begin(), inW.end(), 0);
    // Geometric working set (celer/BLITZ-style): ever-active columns plus the
    // top-K strong-rule survivors ranked by the per-unit violation score
    // |grad_i| (the lasso instance of a penalty-generic score: block norm for
    // group lasso, dual-constraint slack for genlasso). Correlated designs can
    // push thousands of gradients just under lambda; admitting them all makes
    // the O(n w^2) GWW build dominate. Cap the initial set and grow
    // geometrically on KKT violations -- the full-gradient recheck keeps the
    // result exact regardless.
    int support = 0;
    for (int i = 0; i < p; ++i)
      if (x(i) != 0.0) { inW[i] = 1; ++support; }
    const int K = std::max(2 * support, 50);
    std::vector<int> cand; cand.reserve(p);
    for (int i = 0; i < p; ++i)
      if (!inW[i] && std::abs(grad_full(i)) > thr) cand.push_back(i);
    if ((int)cand.size() > K) {
      std::nth_element(cand.begin(), cand.begin() + K, cand.end(),
          [&](int a, int c) { return std::abs(grad_full(a)) > std::abs(grad_full(c)); });
      cand.resize(K);
    }
    for (int i : cand) inW[i] = 1;

    int total_iter = 0;
    // Declared outside the while loop so the final iteration's residual (A *
    // x - b, at the x this lambda settles on) survives past the loop for the
    // deviance bookkeeping below -- no separate matvec needed there.
    VectorXd resid;
    while (true) {
      diag_work(Work::sieve_rounds);
      std::vector<int> W;
      W.reserve(p);
      for (int i = 0; i < p; ++i) if (inW[i]) W.push_back(i);
      const int w = static_cast<int>(W.size());

      if (w == 0) {                            // empty model (e.g. lambda_max)
        x.setZero();
      } else {
        MatrixXd AW(n, w);
        VectorXd AtbW(w), xW(w);
        for (int c = 0; c < w; ++c) {
          AW.col(c) = A.col(W[c]);
          AtbW(c) = Atb(W[c]);
          xW(c) = x(W[c]);
        }
        MatrixXd GWW;
        // symmetric: half the flops of a general GEMM (see the main Gram build)
        GWW.setZero(w, w);
        add_gram(GWW, AW.transpose());
        GWW.triangularView<Eigen::StrictlyUpper>() = GWW.transpose();
        SsnalResult r = ssnal_solve_one<Penalty>(AW, b, lam, xW, y, sigma,
            1 /* direct */, tol, max_outer, max_inner, sigma_scale, sigma_max,
            &GWW, &AtbW, bb, nullptr, pen, aj_ptr);
        total_iter += r.iter;
        x.setZero();
        for (int c = 0; c < w; ++c) x(W[c]) = r.x(c);
        y = r.y;
        sigma = std::max(r.sigma, 1.0);
      }

      // Full KKT gradient; admit the worst violators only (W at most doubles
      // per round -- geometric growth; exact via repeated recheck, and W only
      // grows so the loop terminates in <= p rounds).
      // Hoisted so the deviance bookkeeping below (when needed) reuses this
      // residual instead of paying a second O(n p) matvec for A * x - b.
      resid.noalias() = A * x - b;
      grad_full.noalias() = A.transpose() * resid;
      const double vthr = lam * (1.0 + 1e-9);
      std::vector<int> viol;
      for (int i = 0; i < p; ++i)
        if (!inW[i] && std::abs(grad_full(i)) > vthr) viol.push_back(i);
      if (viol.empty()) break;
      const int cap = std::max(w, 1);
      if ((int)viol.size() > cap) {
        std::nth_element(viol.begin(), viol.begin() + cap, viol.end(),
            [&](int a, int c) { return std::abs(grad_full(a)) > std::abs(grad_full(c)); });
        viol.resize(cap);
      }
      for (int i : viol) inW[i] = 1;
    }
    out.beta.col(j) = x;
    out.iter[j] = total_iter;
    lam_prev = lam;

    // Path-stop bookkeeping: df is the nonzero count of THIS lambda's solve;
    // ever-active accumulates across all lambdas solved so far. Deviance is the
    // original-scale Gaussian RSS, matching what src/gaussian_paths.cpp's post-hoc pass
    // computes. Only paid when a devmax/fdev rule can actually fire (see
    // PathStop::needs_deviance); when it is needed, `resid` was already formed
    // above for the KKT gradient, so no extra O(n p) matvec is spent here.
    {
      int df = 0;
      for (int i = 0; i < p; ++i)
        if (x(i) != 0.0) { ++df; seen[i] = 1; }
      int ever_active = 0;
      for (int i = 0; i < p; ++i) ever_active += seen[i];
      const double dev = stop.needs_deviance()
          ? static_cast<double>(n) * resid.squaredNorm() : 0.0;
      if (stop.should_stop(df, ever_active, dev)) { out.nfit = j + 1; break; }
    }
  }
  return out;
}

template <typename Penalty, typename Design>
SsnalPathResult<Penalty> ssnal_solve_path(const Design& A, const VectorXd& b,
                                          const VectorXd& lambda,
                                          double sigma_init, int solver_code,
                                          double tol, int max_outer, int max_inner,
                                          double sigma_scale, double sigma_max,
                                          const Penalty& pen,
                                          bool allow_wide = true,
                                          PathStop stop = PathStop(),
                                          MatrixXd* gram_out = nullptr,
                                          const VectorXd* x_init = nullptr,
                                          VectorXd* atb_out = nullptr) {
  // gram_out / atb_out: when the path formed the Gram matrix, G = A'A and
  // A'b are moved there at the end (the certificate's polish and its Gram
  // evaluation, lasso_certificate.h); left empty otherwise.
  // A dense map is read in place, as in ssnal_solve_one.
  if constexpr (!std::is_same<Design, MatrixXd>::value &&
                !std::is_same<Design, SparseAffineDesign>::value &&
                !is_dense_design_map<Design>::value)
    return ssnal_solve_path<Penalty>(MatrixXd(A), b, lambda, sigma_init, solver_code, tol, max_outer, max_inner, sigma_scale, sigma_max, pen, allow_wide, stop, gram_out, x_init, atb_out);
  // x_init (optional, length p): the primal starting point of the first
  // lambda; the dual starts at the residual A x_init - b that the dual-space
  // solver's fixed point y = A x - b assigns to it. Null (the default) is the
  // cold start, unchanged. The Huber path (R/robust-separable.R) passes the
  // previous path point, whose penalty factors differ from this call's.
  const bool warm = x_init != nullptr && x_init->size() == A.cols();

  const int n = A.rows(), p = A.cols(), nl = lambda.size();
  SsnalPathResult<Penalty> out;
  out.beta = MatrixXd::Zero(p, nl);
  out.iter.resize(nl);

  const bool diag_on = std::getenv("SSNAL_DIAG") != nullptr;
  if (diag_on) ssnal_diag() = SsnalDiag{};

  // Very wide (p above the Gram cap): restrict each solve to a small working set
  // of columns, building small A_W^T A_W on the fly so no p x p Gram is needed.
  // Below the cap the full-Gram dual path is faster -- especially when columns
  // are correlated and the strong rule's working set balloons -- so working-set
  // is reserved for the regime where the Gram is simply unaffordable.
  // CG (solver_code 2) keeps the matrix-free path below.
  if (allow_wide && !warm && solver_code != 2 && p > 3000 && p > 2 * n) {
    return ssnal_solve_path_wide<Penalty>(A, b, lambda, sigma_init, tol,
        max_outer, max_inner, sigma_scale, sigma_max, pen, stop);
  }

  // Form the Gram once unless CG was requested (matrix-free) or p exceeds the cap
  // (~p^2 doubles, ~72MB at p=3000). Above the cap, the dual no-Gram path runs.
  const bool have_gram = (solver_code != 2 && p <= 3000);
  MatrixXd G;
  VectorXd Atb;
  double bb = 0.0;
  if (have_gram) {
    // G = A^T A is SYMMETRIC, so a general GEMM computes both triangles and
    // wastes exactly half its flops. rankUpdate fills only the lower triangle
    // (the BLAS dsyrk kernel R's own crossprod uses); mirror it once in O(p^2),
    // negligible against the O(n p^2 / 2) saved. Callers (CholFactor's G(r,c)
    // gathers, the G->col() reads) touch both triangles, so the mirror is
    // required, not optional.
    G = design_gram(A);
    Atb = A.transpose() * b;
    bb = b.squaredNorm();
  }

  // Tall + Gram: try the n-independent Gram-space solver. If any lambda fails to
  // converge (pathological conditioning the squared Gram can't handle), discard
  // and fall back to the robust dual-space path below.
  //
  // Truncation interacts with which solver ends up producing the returned
  // coefficients. The should_stop check inside the loop below can now end this
  // speculative attempt early, on a prefix that converged cleanly. On an
  // ill-conditioned tall design where the squared Gram would eventually
  // diverge further down the SAME path, an untruncated fit keeps running this
  // loop past where a truncated fit would have stopped, reaches the divergent
  // lambda, sets all_converged = false, and falls through to the dual-space
  // solver for the whole path; a truncated fit on that identical design can
  // stop before reaching the divergent lambda and return the Gram-space
  // prefix directly. The two fits then come from different solvers over the
  // lambdas they share, not just different lambda counts.
  //
  // This is accepted, not fixed. The two solvers already agree to ~1e-12
  // whenever both converge, which is the invariant the truncation tests above
  // rely on, so the guarantee here is bit-identical GIVEN the same solver
  // selection, not identical solver selection regardless of truncation. On
  // the divergent-tail case specifically, correctness is certified the way
  // the rest of this file certifies a hard-to-verify solve: the final KKT
  // residual is below the solve tolerance and the penalized objective agrees
  // with what the alternative solver would give, not that the coefficient
  // vectors match bit for bit. Restoring strict solver-selection identity
  // would mean always running this speculative Gram attempt over the FULL
  // untruncated path before deciding whether to keep it, which forfeits
  // exactly the saving truncation exists for on this shape (measured 14%
  // slower on tall designs). So closing this gap is a deliberate non-goal.
  if (have_gram && n >= 3 * p) {
    MatrixXd beta_try(p, nl);
    std::vector<int> iter_try(nl);
    VectorXd x = warm ? *x_init : VectorXd::Zero(p);
    double sigma = sigma_init;
    bool all_converged = true;
    // Own copy: this is a speculative attempt that is discarded wholesale on any
    // convergence failure (see below), so its PathStop state must not leak into
    // the dual-space fallback's own fresh attempt from lambda 0.
    PathStop stop_try = stop;
    int nfit_try = -1;
    std::vector<char> seen(p, 0);
    const bool carry_try = chol_carry_enabled();
    CholFactor chol_try;   // carried across lambdas when carry_try
    for (int j = 0; j < nl; ++j) {
      DiagnosticPoint diagnostic_point(j);
      // The Gram-space attempt is speculative: a point it cannot finish sends
      // the whole path to the dual-space solver below. On high-df points of
      // correlated tall designs it can approach tol very slowly (88 to 203
      // outer iterations per point at tol = 1e-8 on n = 10000, p = 2000,
      // against at most 11 on points it handles well) before failing, and the
      // point where it fails moves with tol, which made tol = 1e-8 up to 20
      // times slower than 1e-9. A budget of 30 outer iterations hands such
      // points to the dual path early. The budget is empirical, not derived.
      constexpr int kGramOuterBudget = 30;
      chol_try.mark_carried();
      GramResult r = ssnal_solve_one_gram<Penalty>(G, Atb, bb, lambda(j), x, sigma,
          tol, std::min(max_outer, kGramOuterBudget), max_inner, sigma_scale, sigma_max, pen,
          carry_try ? &chol_try : nullptr);
      beta_try.col(j) = r.x;
      iter_try[j] = r.iter;
      x = r.x; sigma = std::max(r.sigma, 1.0);
      if (!r.converged) { diag_work(Work::gram_prefix_rejected); all_converged = false; break; }

      int df = 0;
      for (int i = 0; i < p; ++i)
        if (r.x(i) != 0.0) { ++df; seen[i] = 1; }
      int ever_active = 0;
      for (int i = 0; i < p; ++i) ever_active += seen[i];
      // Cheap deviance, only when a devmax/fdev rule can fire (see
      // PathStop::needs_deviance): n * ||A x - b||^2 = n * (x'Gx - 2 x'Atb +
      // bb), O(p^2) via the Gram G (already in scope here) instead of an
      // O(n p) matvec that touches A.
      const double dev = stop_try.needs_deviance()
          ? static_cast<double>(n) * (r.x.dot(G * r.x) - 2.0 * r.x.dot(Atb) + bb)
          : 0.0;
      if (stop_try.should_stop(df, ever_active, dev)) { nfit_try = j + 1; break; }
    }
    if (all_converged) {
      const int keep = (nfit_try > 0) ? nfit_try : nl;
      // out.beta / out.iter were pre-sized (zeroed) above; write only the
      // solved prefix so no uninitialized tail from beta_try/iter_try ever
      // leaks into the returned struct.
      out.beta.leftCols(keep) = beta_try.leftCols(keep);
      std::copy(iter_try.begin(), iter_try.begin() + keep, out.iter.begin());
      out.nfit = nfit_try;
      out.sigma_next = sigma;
      if (gram_out) gram_out->swap(G);   // reused by the certificate's polish
      if (atb_out) atb_out->swap(Atb);
      return out;
    }
  }

  // Dual-space path: Gram-extraction for the Newton block when G is available,
  // matrix-free / fresh-Gram otherwise.
  const MatrixXd* Gptr = have_gram ? &G : nullptr;
  VectorXd x = VectorXd::Zero(p), y = VectorXd::Zero(n);
  if (warm) { x = *x_init; y = A * x - b; }
  double sigma = sigma_init;
  std::vector<char> seen(p, 0);
  // Path-level Newton factor: carried from point to point when the
  // Gram is available (the factor is of a Gram block, so the no-Gram route
  // has nothing to carry).
  const bool carry = have_gram && chol_carry_enabled();
  CholFactor chol_path;
  // Path-level storage for the engine's copy of A[,J].
  WorkMatrix aj_path;
  WorkMatrix* aj_ptr = work_buffer_enabled() ? &aj_path : nullptr;
  for (int j = 0; j < nl; ++j) {
    DiagnosticPoint diagnostic_point(j);
    chol_path.mark_carried();
    SsnalResult r = ssnal_solve_one<Penalty>(A, b, lambda(j), x, y, sigma,
        solver_code, tol, max_outer, max_inner, sigma_scale, sigma_max, Gptr,
        have_gram ? &Atb : nullptr, bb, carry ? &chol_path : nullptr, pen, aj_ptr);
    out.beta.col(j) = r.x;
    out.iter[j] = r.iter;
    x = r.x; y = r.y; sigma = std::max(r.sigma, 1.0);

    int df = 0;
    for (int i = 0; i < p; ++i)
      if (r.x(i) != 0.0) { ++df; seen[i] = 1; }
    int ever_active = 0;
    for (int i = 0; i < p; ++i) ever_active += seen[i];
    // Cheap deviance, only when a devmax/fdev rule can fire (see
    // PathStop::needs_deviance). When the Gram is available it equals
    // n * (x'Gx - 2 x'Atb + bb), O(p^2) and never touches A; otherwise fall
    // back to the direct O(n p) residual matvec.
    double dev = 0.0;
    if (stop.needs_deviance()) {
      dev = have_gram
          ? static_cast<double>(n) * (r.x.dot(G * r.x) - 2.0 * r.x.dot(Atb) + bb)
          : static_cast<double>(n) * (A * r.x - b).squaredNorm();
    }
    if (stop.should_stop(df, ever_active, dev)) { out.nfit = j + 1; break; }
  }
  if (diag_on) {
    SsnalDiag& d = ssnal_diag();
    Rcpp::Rcerr << "[SSNAL_DIAG] n=" << n << " p=" << p
                << " inner=" << d.inner << " factor=" << d.factor
                << " maxJ=" << d.maxJ << " Jgtn=" << d.Jgtn << "\n";
  }
  out.sigma_next = sigma;
  if (gram_out && have_gram) gram_out->swap(G);   // reused by the certificate's polish
  if (atb_out && have_gram) atb_out->swap(Atb);
  return out;
}

}  // namespace sparsenal

#endif  // SPARSENAL_ENGINE_H
