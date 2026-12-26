#ifndef SPARSENAL_GLM_PROF_H
#define SPARSENAL_GLM_PROF_H

// PROF: env-gated GLM-direct/AS profiling. ALL of this is inert unless the
// environment variable SSNAL_GLM_PROF is set (checked ONCE, cached). When off,
// the only cost is a single boolean test at each instrumentation site -- the
// timers are never read and the accumulators never touched, so the solver
// behaves identically (same results, same control flow). Surgical, clearly
// marked, and trivially revertible. Accumulates per full path; printed at
// path end via REprintf.

#include <chrono>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <Rcpp.h>

namespace sparsenal {

struct GlmProf {
  // wall-time accumulators (seconds)
  double t_total = 0.0;       // whole path
  double t_matvec = 0.0;      // #1 dense n x p matvecs (eta=A*x, A^T(...), Atil^T Atil*x)
  double t_gram = 0.0;        // #3 working-set Gram GWW build
  double t_chol = 0.0;        // #4 inner Newton factorize + solve (via SSNAL_DIAG counts elsewhere; here wall of the inner solve call)
  // GP6 split (Measurement 1): partition the inner-Newton "chol" wall into the
  // factorize-only vs solve-only components. t_fac accumulates the wall of the
  // full O(k^3) factorize + the cholupdate-repair (append/drop) calls; t_slv
  // accumulates the wall of every triangular .solve_sorted(...) backsolve (the
  // O(k^2) per-Newton-step applications). Both are subsets of the inner solve and
  // are env-gated like everything else here. They are NOT subtracted from t_chol;
  // they are reported additionally so the split is unambiguous.
  double t_fac = 0.0;         // factorize-only wall (chol.factorize + repair append/drop + kct>n V-solve)
  double t_slv = 0.0;         // solve-only wall (chol.solve_sorted triangular backsolves)
  double t_ls = 0.0;          // #5 line-search deviance evals (obj_at)
  // GP7 split (Part A): partition the chol_rest wall (= t_chol - t_fac - t_slv)
  // -- the inner-loop wall NOT spent in the Newton factorize/backsolve -- into:
  //   t_iv_matvec : inner Newton-system applies (AJ*xtilJ to form grad, AJ^T rhs,
  //                 AJ*w to form d, A^T d on the non-wide path, the dense kct>n
  //                 A^T d) -- the dense active-column matvecs of the inner solve.
  //   t_iv_gram   : the wide-path Gram-column accumulation of A^T d
  //                 (Atd += G->col(idx[c])*coef(c)) -- the O(p k) sparse-structured
  //                 A^T d that replaces the dense matvec in the p >> n regime.
  //   t_iv_ls     : inner line-search psi_alpha prox evaluations (Penalty::prox +
  //                 the quadratic-form objective inside the backtracking loop).
  // "other" inner-solve cost = chol_rest - these three (active-set build, KKT
  // residual eval, scalar bookkeeping). All env-gated like everything else.
  double t_iv_matvec = 0.0;   // inner Newton-apply dense matvecs
  double t_iv_gram = 0.0;     // wide-path A^T d Gram-column accumulation
  double t_iv_ls = 0.0;       // inner line-search psi_alpha prox evals
  // GP8 (matrix-free GLM SSN-CG spike): wall + counters for the CG inner solve.
  double t_cg = 0.0;          // wall of the matrix-free (P)CG Newton solve
  long cg_iters = 0;          // total CG iterations over the path
  long cg_fallbacks = 0;      // # Newton systems that fell back to exact Cholesky
  // GP9 (mode-2 stale-Cholesky precond): # times the stale reduced factor
  // M = (1/sigma)I + A_J^T A_J was rebuilt (the "refresh"). The verdict metric
  // vs the direct path's fac_total: mode-2 only wins if refreshes << factorizations.
  long cg_precond_refresh = 0;
  // inner Newton iteration accounting (Part A): total inner Newton steps summed
  // over all outer prox-Newton steps and all lambda, plus the total line-search
  // trials inside the inner solve (psi_alpha calls past alpha=0) to get the mean
  // line-search trials per inner step. (outer_iters is the outer prox-Newton
  // count already; mean inner/outer = inner_newton_iters / outer_iters.)
  long inner_newton_iters = 0;   // total inner SSNAL Newton steps (ssnal_diag.inner mirror, but path-scoped)
  long inner_ls_trials = 0;      // total inner line-search trial evals (alpha-halving steps)
  long inner_aj_rebuilds = 0;    // active-design A[,J] materializations (cache misses)
  // GLM-A CD spike (SSNAL_GLM_CD): total CD sweeps and of those the full
  // (all-column) violator sweeps, summed over every inner subproblem solve.
  long cd_sweeps = 0;
  long cd_full_sweeps = 0;
  // Probe Part 2 (gap-safe screening go/no-go): split the CD inner-solve wall
  // (charged en bloc to t_chol at the glm_solve.h call site) into the
  // O(|active|) active-set cycle (NOT removable by a safe screen) vs the O(np)
  // full-column strong-rule + certifying sweeps (the work a permanent safe
  // screen could discard). Env-gated like every other timer; inert when
  // SSNAL_GLM_PROF is unset. The gradient matvec inside step 2 is already
  // counted in t_matvec and is NOT included here.
  double t_cd_active = 0.0;     // active-set cycle loop wall
  double t_cd_fullsweep = 0.0;  // strong-rule admission + certifying full sweeps
  // Restricted Newton attempts inside the CD active cycle (lasso and MCP):
  // wall of forming G_AA (gram) and of the pivoting solve, attempt counts.
  double t_nt_gram = 0.0;
  double t_nt_solve = 0.0;
  long nt_attempts = 0;
  long support_builds = 0, support_added = 0;
  long long support_pairs = 0, full_pairs = 0;
  long nt_moved = 0;
  // Safeguarded Anderson acceleration (canonical links default ON;
  // non-canonical links default OFF; SSNAL_GLM_AA overrides):
  // count how often the online type-II Anderson extrapolation was attempted
  // (ring buffer full, K+1 snapshots available) vs accepted by the objective
  // safeguard (F_AA < F_cur - tiny). Env-gated like every other counter here;
  // both stay 0 when acceleration is disabled.
  long aa_attempts = 0;
  long aa_accepts = 0;
  // GLM-CDSN hybrid spike (SSNAL_GLM_CDSN): per-phase accounting for the
  // CD-identify -> SSNAL-polish handoff, summed over every inner subproblem.
  //   hyb_calls         : # hybrid inner subproblem solves
  //   hyb_cd_sweeps     : CD sweeps spent in the IDENTIFY phase (handoff <-)
  //   hyb_sn_newton     : SSNAL Newton steps spent in the POLISH phase (-> handoff)
  //   hyb_as_at_handoff : sum of |active set| at the handoff (mean = /hyb_calls)
  //   t_cd_phase        : wall of the CD identify phase
  //   t_sn_phase        : wall of the SSNAL polish phase
  //   hyb_polish_skip   : # subproblems where the polish was skipped (CD already
  //                       at inner_tol, or active set empty) -- the banked-negative
  //                       diagnostic.
  long hyb_calls = 0;
  long hyb_cd_sweeps = 0;
  long hyb_sn_newton = 0;
  long hyb_as_at_handoff = 0;
  long hyb_polish_skip = 0;
  double t_cd_phase = 0.0;
  double t_sn_phase = 0.0;
  // counters
  long outer_iters = 0;       // total outer prox-Newton iterations (glm_solve_one)
  long ls_trials = 0;         // total line-search trial evals (obj_at calls in LS)
  long weight_refresh = 0;    // weight-refresh count
  long as_rounds = 0;         // AS round count (reduced solves over all lambdas)
  long Isum = 0;              // sum of |I| (AS working set) over all glm_solve_one calls
  long Iresolve_sum = 0;      // sum of the set glm_solve_one actually re-screens/solves (final |W|) per call
  long gsolve_calls = 0;      // # glm_solve_one calls (to average |I| vs |W|)
  // --- Cholesky factorization TRIGGER attribution (idea A/B amortization study).
  // Every full O(k^3) factorize at the persisted-factor site is attributed to the
  // ONE thing that changed since the previous factorize/repair of that factor.
  long fac_total = 0;        // total full factorizations (chol.factorize calls + kct>n V-solves)
  long fac_sigma = 0;        // (i)   sigma changed (same set, valid factor, but sigma differs)
  long fac_jset = 0;         // (ii)  active set J changed and repair was not taken/failed
  long fac_weight = 0;       // (iii) weight refresh (factor was reset by caller -> invalid) but not first-ever
  long fac_other = 0;        // (iv)  first-ever / kct>n / pathological inline
  // factor-size accounting (cost ~ k^3): sum of k and k^3 over the full factorizations
  double fac_k_sum = 0.0;    // sum of k over all full factorizations (for mean k)
  double fac_k3_sum = 0.0;   // sum of k^3 (cost weight)
  double fac_k_costw_sum = 0.0; // sum of k * k^3 (for cost-weighted mean k)
  // --- (J,W)-window amortization: count consecutive sigma-only changes while
  // (active set J, IRLS weights W) are held fixed. A window opens on a weight
  // refresh or a J change; sigma-steps within a window are the amortizable count.
  long win_count = 0;        // number of (J,W) windows that had >=1 factorization
  long win_sigma_steps_sum = 0; // sum over windows of (sigma-driven factors in that window)
  long win_sigma_steps_max = 0; // max sigma-driven factors in any single window
  long win_factors_sum = 0;  // sum over windows of (total factors in window)
  // --- J-delta distribution (cap-loosening decision gate). For every J-change
  // detected at the persisted-factor repair site (same sigma, valid factor, set
  // differs from the cached one), record delta = #adds + #drops vs the previous
  // factor's set, and the current k. This is the population the repair caps gate;
  // we want its mean/median/p90/max and delta/k to decide if loosening helps.
  long jd_count = 0;          // number of J-changes observed
  long jd_delta_sum = 0;      // sum of delta
  long jd_delta_max = 0;      // max delta
  double jd_ratio_sum = 0.0;  // sum of delta/k
  std::vector<int> jd_deltas; // all deltas (for median / p90)
  std::vector<int> jd_ks;     // k at each J-change (paired with jd_deltas)
  // --- redundant Gram-rebuild study (idea A): how many factorizations were
  // sigma-only (G[J,J] identical, only (1/sigma)I diagonal shifted) -> the Gram
  // block extraction at those steps is redundant work A would eliminate.
  long gram_extract_sigma_only = 0; // factorizations where only sigma changed (set+weights same)
  bool enabled = false;
};

inline GlmProf& glm_prof() { static GlmProf p; return p; }

// ---------------------------------------------------------------------------
// GLMGEN_PROF: env-gated GLM-GENLASSO per-path breakdown (INSTRUMENT-ONLY).
// Reuses the SAME env gate (SSNAL_GLM_PROF) and timer (glm_prof_now) as the
// GLM-direct profiler. ALL inert unless SSNAL_GLM_PROF is set. Splits the
// per-path wall into the four buckets the CD-via-AL GO/NO-GO decision hinges
// on: the Atil reweighted-design rebuild, the dense Gram build (AAt wide-form
// + AtA tall-form), the FACTOR work (z-form H0 Cholesky + dense free-set Hf
// LLT; y-form Hyy build + Schur Cholesky), and matvec/other/line-search.
// Accumulated across the WHOLE call to glm_genlasso_path (all lambda, all IRLS
// reweightings, all ALM/Newton steps); printed once at path end via REprintf.
// Cadence counters confirm how many Atil rebuilds / factor builds per path.
struct GlmGenProf {
  double t_total = 0.0;     // whole glm_genlasso_path call
  double t_atil = 0.0;      // (1) Atil column rebuild on weight refresh
  double t_gram_aat = 0.0;  // (2a) AAt = Atil*Atil^T (wide y-form path-level)
  double t_gram_ata = 0.0;  // (2b) AtA = A^T A (tall z-form, per engine call)
  double t_gram_hyy = 0.0;  // (2c) y-form Hyy = sigma A_S A_S^T build (per inner)
  double t_fac_z = 0.0;     // (3a) z-form: H0 LLT (per ALM) + dense free-set Hf build+LLT (per Newton)
  double t_fac_y = 0.0;     // (3b) y-form: Schur do_refresh (W + S_y build + LLT) + sparse Hzz LLT
  double t_matvec = 0.0;    // (4) dense matvecs (engine A*x, A^T*r, applies) outside the above
  double t_ls = 0.0;        // (5) outer penalized-objective line-search deviance evals (obj_at)
  // cadence counters (per whole path)
  long atil_rebuilds = 0;   // # Atil rebuilds (weight-refresh events)
  long aat_builds = 0;      // # AAt path-level builds (wide)
  long ata_builds = 0;      // # AtA builds (tall z-form engine calls)
  long hyy_builds = 0;      // # Hyy builds (y-form inner steps)
  long facz_h0 = 0;         // # z-form H0 Cholesky factorizations
  long facz_hf = 0;         // # z-form dense free-set Hf LLT
  long facy_schur = 0;      // # y-form Schur do_refresh factorizations
  long facy_hzz = 0;        // # y-form sparse Hzz LLT
  long engine_calls = 0;    // # ssnal_genlasso_one(_yform) calls (one per accepted+trial IRLS step)
  long irls_steps = 0;      // # IRLS outer steps (engine solves attempted)
  bool wide = false;        // regime of the last path (n < p)
};
inline GlmGenProf& glmgen_prof() { static GlmGenProf p; return p; }
inline void glmgen_prof_reset() { glmgen_prof() = GlmGenProf{}; }

inline void glmgen_prof_report(const char* tag, int n, int p, int m, int nl) {
  GlmGenProf& d = glmgen_prof();
  const double tot = d.t_total > 0 ? d.t_total : 1e-12;
  auto pct = [&](double t) { return 100.0 * t / tot; };
  const double t_gram = d.t_gram_aat + d.t_gram_ata + d.t_gram_hyy;
  const double t_fac = d.t_fac_z + d.t_fac_y;
  const double other = d.t_total - d.t_atil - t_gram - t_fac - d.t_matvec - d.t_ls;
  REprintf("[GLMGEN_PROF] %s n=%d p=%d m=%d nl=%d wide=%d total=%.1fms\n",
           tag, n, p, m, nl, d.wide ? 1 : 0, 1000.0 * d.t_total);
  REprintf("[GLMGEN_PROF]   atil=%.1fms(%.1f%%) gram=%.1fms(%.1f%%) "
           "factor=%.1fms(%.1f%%) matvec=%.1fms(%.1f%%) lsdev=%.1fms(%.1f%%) "
           "other=%.1fms(%.1f%%)\n",
           1000.0 * d.t_atil, pct(d.t_atil),
           1000.0 * t_gram, pct(t_gram),
           1000.0 * t_fac, pct(t_fac),
           1000.0 * d.t_matvec, pct(d.t_matvec),
           1000.0 * d.t_ls, pct(d.t_ls),
           1000.0 * other, pct(other));
  REprintf("[GLMGEN_PROF]   GRAM-SPLIT aat=%.1fms(%.1f%%) ata=%.1fms(%.1f%%) "
           "hyy=%.1fms(%.1f%%)\n",
           1000.0 * d.t_gram_aat, pct(d.t_gram_aat),
           1000.0 * d.t_gram_ata, pct(d.t_gram_ata),
           1000.0 * d.t_gram_hyy, pct(d.t_gram_hyy));
  REprintf("[GLMGEN_PROF]   FAC-SPLIT zform(H0+Hf)=%.1fms(%.1f%%) "
           "yform(Schur+Hzz)=%.1fms(%.1f%%)\n",
           1000.0 * d.t_fac_z, pct(d.t_fac_z),
           1000.0 * d.t_fac_y, pct(d.t_fac_y));
  REprintf("[GLMGEN_PROF]   CADENCE irls_steps=%ld atil_rebuilds=%ld engine_calls=%ld "
           "ata_builds=%ld aat_builds=%ld hyy_builds=%ld\n",
           d.irls_steps, d.atil_rebuilds, d.engine_calls,
           d.ata_builds, d.aat_builds, d.hyy_builds);
  REprintf("[GLMGEN_PROF]   FAC-COUNTS z_H0=%ld z_Hf=%ld y_Schur=%ld y_Hzz=%ld\n",
           d.facz_h0, d.facz_hf, d.facy_schur, d.facy_hzz);
}

// Window-tracker state for the (J,W)-amortization study. A window is a maximal
// run with FIXED active set J and FIXED IRLS weights W. W changes are signaled by
// the caller (weight refresh resets the persisted factor); J changes are detected
// here by comparing the factorized set to the last one within the same W epoch.
struct GlmProfWin {
  bool open = false;            // a window is currently accumulating
  std::vector<int> cur_set;     // active set J of the current window
  long w_epoch = -1;            // monotone weight-refresh id (W identity)
  long sigma_steps = 0;         // sigma-driven factors in the current window
  long total_factors = 0;       // all factors in the current window
  bool pending_weight = true;   // next factorize is the first after a W change
                                // (true initially so the very first factor of a
                                //  weight-frozen path is a weight/first trigger);
                                //  set by glm_prof_weight_epoch().
};
inline GlmProfWin& glm_prof_win() { static GlmProfWin w; return w; }

// Called by the caller (glm_solve.h) on every weight refresh: bumps the weight
// epoch so the next factorize is attributed to a weight change, and closes any
// open window.
inline void glm_prof_weight_epoch() {
  GlmProf& d = glm_prof();
  GlmProfWin& w = glm_prof_win();
  if (w.open) {
    d.win_count++;
    d.win_sigma_steps_sum += w.sigma_steps;
    if (w.sigma_steps > d.win_sigma_steps_max) d.win_sigma_steps_max = w.sigma_steps;
    d.win_factors_sum += w.total_factors;
  }
  w.open = false;
  w.cur_set.clear();
  w.sigma_steps = 0;
  w.total_factors = 0;
  w.w_epoch++;
  w.pending_weight = true;
}

// Record one FULL O(k^3) factorization and attribute its trigger.
//   trigger: 0=other/first/kct>n, 1=sigma, 2=Jset, 3=weight
//   set    : the active set being factorized (sorted), for window tracking
//   k      : factor size
//   sigma_only_gram: true iff only sigma changed (set+W identical) -> the Gram
//                    block extraction was redundant (idea A target).
inline void glm_prof_record_factor(int trigger, const std::vector<int>& set,
                                   int k, bool sigma_only_gram) {
  GlmProf& d = glm_prof();
  GlmProfWin& w = glm_prof_win();
  d.fac_total++;
  switch (trigger) {
    case 1: d.fac_sigma++; break;
    case 2: d.fac_jset++; break;
    case 3: d.fac_weight++; break;
    default: d.fac_other++; break;
  }
  const double kd = (double)k;
  d.fac_k_sum += kd;
  d.fac_k3_sum += kd * kd * kd;
  d.fac_k_costw_sum += kd * (kd * kd * kd);
  if (sigma_only_gram) d.gram_extract_sigma_only++;

  // Window bookkeeping. A J change (set differs from current window's set within
  // the same W epoch) closes the current window and opens a new one.
  if (!w.open) {
    w.open = true; w.cur_set = set; w.sigma_steps = 0; w.total_factors = 0;
  } else if (set != w.cur_set) {
    // close current, open new (J change)
    d.win_count++;
    d.win_sigma_steps_sum += w.sigma_steps;
    if (w.sigma_steps > d.win_sigma_steps_max) d.win_sigma_steps_max = w.sigma_steps;
    d.win_factors_sum += w.total_factors;
    w.cur_set = set; w.sigma_steps = 0; w.total_factors = 0;
  }
  w.total_factors++;
  if (trigger == 1) w.sigma_steps++;  // sigma-only factor within the window
}

// Record one observed active-set change (delta columns vs the previous factor's
// set) at the persisted-factor repair site. k is the current active-set size.
inline void glm_prof_record_jdelta(long delta, int k) {
  GlmProf& d = glm_prof();
  d.jd_count++;
  d.jd_delta_sum += delta;
  if (delta > d.jd_delta_max) d.jd_delta_max = delta;
  if (k > 0) d.jd_ratio_sum += (double)delta / (double)k;
  d.jd_deltas.push_back((int)delta);
  d.jd_ks.push_back(k);
}

inline bool glm_prof_on() {
  static int cached = -1;
  if (cached < 0) cached = (std::getenv("SSNAL_GLM_PROF") != nullptr) ? 1 : 0;
  return cached == 1;
}

inline double glm_prof_now() {
  return std::chrono::duration<double>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

inline void glm_prof_reset() {
  glm_prof() = GlmProf{}; glm_prof().enabled = true;
  glm_prof_win() = GlmProfWin{};
}

// Close any still-open window so its counts are included in the report totals.
inline void glm_prof_win_flush() {
  GlmProf& d = glm_prof();
  GlmProfWin& w = glm_prof_win();
  if (w.open) {
    d.win_count++;
    d.win_sigma_steps_sum += w.sigma_steps;
    if (w.sigma_steps > d.win_sigma_steps_max) d.win_sigma_steps_max = w.sigma_steps;
    d.win_factors_sum += w.total_factors;
    w.open = false;
  }
}

inline void glm_prof_report(const char* tag, int n, int p, int nl) {
  GlmProf& d = glm_prof();
  const double tot = d.t_total > 0 ? d.t_total : 1e-12;
  auto pct = [&](double t) { return 100.0 * t / tot; };
  const double other = d.t_total - d.t_matvec - d.t_gram - d.t_chol - d.t_ls;
  REprintf("[GLM_PROF] %s n=%d p=%d nl=%d total=%.1fms\n",
           tag, n, p, nl, 1000.0 * d.t_total);
  REprintf("[GLM_PROF]   matvec=%.1fms(%.1f%%) gram=%.1fms(%.1f%%) "
           "chol=%.1fms(%.1f%%) lsdev=%.1fms(%.1f%%) other=%.1fms(%.1f%%)\n",
           1000.0 * d.t_matvec, pct(d.t_matvec),
           1000.0 * d.t_gram, pct(d.t_gram),
           1000.0 * d.t_chol, pct(d.t_chol),
           1000.0 * d.t_ls, pct(d.t_ls),
           1000.0 * other, pct(other));
  // GP6 split of the chol wall into factorize vs solve (Measurement 1).
  const double chol_rest = d.t_chol - d.t_fac - d.t_slv;
  REprintf("[GLM_PROF]   CHOL-SPLIT factorize=%.1fms(%.1f%%) "
           "solve=%.1fms(%.1f%%) chol_rest=%.1fms(%.1f%%)\n",
           1000.0 * d.t_fac, pct(d.t_fac),
           1000.0 * d.t_slv, pct(d.t_slv),
           1000.0 * chol_rest, pct(chol_rest));
  // GP7 (Part A): sub-breakdown of the chol_rest wall.
  const double iv_other = chol_rest - d.t_iv_matvec - d.t_iv_gram - d.t_iv_ls;
  REprintf("[GLM_PROF]   CHOLREST-SPLIT iv_matvec=%.1fms(%.1f%%) "
           "iv_gram=%.1fms(%.1f%%) iv_ls=%.1fms(%.1f%%) iv_other=%.1fms(%.1f%%)\n",
           1000.0 * d.t_iv_matvec, pct(d.t_iv_matvec),
           1000.0 * d.t_iv_gram, pct(d.t_iv_gram),
           1000.0 * d.t_iv_ls, pct(d.t_iv_ls),
           1000.0 * iv_other, pct(iv_other));
  // GP8: matrix-free CG inner-solve report (only meaningful when SSNAL_GLM_CG=1).
  const double mean_cg = d.inner_newton_iters ? (double)d.cg_iters / (double)d.inner_newton_iters : 0.0;
  REprintf("[GLM_PROF]   CG t_cg=%.1fms(%.1f%%) cg_iters=%ld mean_cg_per_newton=%.2f "
           "cg_fallbacks=%ld cg_precond_refresh=%ld\n",
           1000.0 * d.t_cg, pct(d.t_cg), d.cg_iters, mean_cg, d.cg_fallbacks,
           d.cg_precond_refresh);
  const double mean_in_out = d.outer_iters ? (double)d.inner_newton_iters / (double)d.outer_iters : 0.0;
  const double mean_ls_in = d.inner_newton_iters ? (double)d.inner_ls_trials / (double)d.inner_newton_iters : 0.0;
  const double aj_reuse = d.inner_newton_iters
      ? 1.0 - (double)d.inner_aj_rebuilds / (double)d.inner_newton_iters : 0.0;
  REprintf("[GLM_PROF]   INNER inner_newton_iters=%ld mean_inner_per_outer=%.2f "
           "inner_ls_trials=%ld mean_ls_per_inner=%.2f "
           "AJ_rebuilds=%ld AJ_reuse=%.1f%%\n",
           d.inner_newton_iters, mean_in_out, d.inner_ls_trials, mean_ls_in,
           d.inner_aj_rebuilds, 100.0 * aj_reuse);
  if (d.cd_sweeps) {
    const double mean_cd_out = d.outer_iters ? (double)d.cd_sweeps / (double)d.outer_iters : 0.0;
    REprintf("[GLM_PROF]   CD cd_sweeps=%ld cd_full_sweeps=%ld mean_sweeps_per_outer=%.2f\n",
             d.cd_sweeps, d.cd_full_sweeps, mean_cd_out);
    REprintf("[GLM_PROF]   CD-SPLIT active=%.1fms(%.1f%%) fullsweep=%.1fms(%.1f%%)\n",
             1000.0 * d.t_cd_active, pct(d.t_cd_active),
             1000.0 * d.t_cd_fullsweep, pct(d.t_cd_fullsweep));
    if (d.support_builds)
      REprintf("[GLM_PROF]   SUPPORT builds=%ld added=%ld pairs=%lld full=%lld\n",
               d.support_builds, d.support_added, d.support_pairs, d.full_pairs);
    if (d.nt_attempts)
      REprintf("[GLM_PROF]   NEWTON attempts=%ld moved=%ld gram=%.1fms solve=%.1fms\n",
               d.nt_attempts, d.nt_moved, 1000.0 * d.t_nt_gram, 1000.0 * d.t_nt_solve);
    if (d.aa_attempts) {
      const double aa_rate = (double)d.aa_accepts / (double)d.aa_attempts;
      REprintf("[GLM_PROF]   AA aa_attempts=%ld aa_accepts=%ld accept_rate=%.3f\n",
               d.aa_attempts, d.aa_accepts, aa_rate);
    }
  }
  if (d.hyb_calls) {
    const double mean_cd = (double)d.hyb_cd_sweeps / (double)d.hyb_calls;
    const double mean_sn = (double)d.hyb_sn_newton / (double)d.hyb_calls;
    const double mean_as = (double)d.hyb_as_at_handoff / (double)d.hyb_calls;
    REprintf("[GLM_PROF]   CDSN hyb_calls=%ld cd_sweeps/call=%.2f sn_newton/call=%.2f "
             "|AS|@handoff=%.1f polish_skip=%ld\n",
             d.hyb_calls, mean_cd, mean_sn, mean_as, d.hyb_polish_skip);
    REprintf("[GLM_PROF]   CDSN t_cd_phase=%.1fms(%.1f%%) t_sn_phase=%.1fms(%.1f%%)\n",
             1000.0 * d.t_cd_phase, pct(d.t_cd_phase),
             1000.0 * d.t_sn_phase, pct(d.t_sn_phase));
  }
  const double avgI = d.gsolve_calls ? (double)d.Isum / d.gsolve_calls : 0.0;
  const double avgW = d.gsolve_calls ? (double)d.Iresolve_sum / d.gsolve_calls : 0.0;
  REprintf("[GLM_PROF]   outer_iters=%ld ls_trials=%ld weight_refresh=%ld "
           "as_rounds=%ld gsolve_calls=%ld avg|I|=%.1f avg|W_rescreen|=%.1f\n",
           d.outer_iters, d.ls_trials, d.weight_refresh, d.as_rounds,
           d.gsolve_calls, avgI, avgW);
  // --- factorization trigger attribution + amortization study ---
  glm_prof_win_flush();
  const double ft = d.fac_total ? (double)d.fac_total : 1.0;
  auto fpct = [&](long c) { return 100.0 * (double)c / ft; };
  const double mean_k = d.fac_total ? d.fac_k_sum / (double)d.fac_total : 0.0;
  const double costw_mean_k = d.fac_k3_sum > 0 ? d.fac_k_costw_sum / d.fac_k3_sum : 0.0;
  REprintf("[GLM_PROF]   FAC total=%ld  sigma=%ld(%.1f%%) Jset=%ld(%.1f%%) "
           "weight=%ld(%.1f%%) other=%ld(%.1f%%)\n",
           d.fac_total, d.fac_sigma, fpct(d.fac_sigma), d.fac_jset, fpct(d.fac_jset),
           d.fac_weight, fpct(d.fac_weight), d.fac_other, fpct(d.fac_other));
  REprintf("[GLM_PROF]   FAC mean_k=%.1f cost_weighted_mean_k=%.1f  "
           "redundant_gram_rebuilds(sigma-only)=%ld\n",
           mean_k, costw_mean_k, d.gram_extract_sigma_only);
  const double win_mean_sig = d.win_count ? (double)d.win_sigma_steps_sum / (double)d.win_count : 0.0;
  const double win_mean_fac = d.win_count ? (double)d.win_factors_sum / (double)d.win_count : 0.0;
  REprintf("[GLM_PROF]   WINDOWS(J,W)=%ld  sigma_steps/window mean=%.2f max=%ld  "
           "factors/window mean=%.2f\n",
           d.win_count, win_mean_sig, d.win_sigma_steps_max, win_mean_fac);
  // --- J-delta distribution (cap-loosening decision gate) ---
  if (d.jd_count > 0) {
    std::vector<int> ds = d.jd_deltas;
    std::sort(ds.begin(), ds.end());
    const long n = (long)ds.size();
    auto q = [&](double f) {
      long i = (long)(f * (n - 1) + 0.5);
      if (i < 0) i = 0;
      if (i >= n) i = n - 1;
      return ds[i];
    };
    const double mean_d = (double)d.jd_delta_sum / (double)d.jd_count;
    const double mean_ratio = d.jd_ratio_sum / (double)d.jd_count;
    // mean k over the J-change population (the cost-relevant denominator).
    double ksum = 0.0;
    for (int kk : d.jd_ks) ksum += kk;
    const double mean_k_jc = d.jd_ks.empty() ? 0.0 : ksum / (double)d.jd_ks.size();
    REprintf("[GLM_PROF]   JDELTA count=%ld  mean=%.1f median=%d p90=%d max=%ld "
             "mean(delta/k)=%.3f mean_k=%.1f\n",
             d.jd_count, mean_d, q(0.5), q(0.9), d.jd_delta_max,
             mean_ratio, mean_k_jc);
  }
}

}  // namespace sparsenal

#endif  // SPARSENAL_GLM_PROF_H
