#ifndef SPARSENAL_ADAPTIVE_SIEVING_SGL_H
#define SPARSENAL_ADAPTIVE_SIEVING_SGL_H

#include "sparsenal_types.h"
#include "ssnal_engine.h"          // SsnalResult (driver-facing reduced-solve type)
#include "ssnal_engine_sgl.h"      // ssnal_sgl_solve_one, SglResult, sgl_group_index
#include "glm_sgl_solve.h"         // GLM-SGL inner solve (glm_sgl_path on reduced cols)
#include "adaptive_sieving.h"      // generic as_solve_path<Policy>, PathResult
#include "adaptive_sieving_glm.h"  // GlmPathResult (and the GLM AS driver, generalized)
#include "families.h"
#include "glm_solve.h"             // glm_link_is_canonical
#include <vector>
#include <algorithm>
#include <cmath>
#include <limits>

namespace sparsenal {

// ---------------------------------------------------------------------------
// Adaptive Sieving (AS) for the sparse group lasso (SGL).
//
// The AS "atom" for SGL is a GROUP. The working set I is a set of active GROUP
// indices; reduce(I) selects the columns of all coordinates in those groups and
// builds a RE-INDEXED reduced group map (groups in I renumbered 0..|I|-1, with
// the matching weight subset). The reduced problem is solved by the EXISTING
// SGL engine (ssnal_sgl_solve_one for Gaussian, the GLM-SGL inner solve for
// GLM) on the reduced columns -- nothing is reimplemented.
//
// Certification is the FULL-problem group-norm KKT condition: for each inactive
// group g, the residual ||soft(g_g, alpha*lam)||_2 must not exceed
// (1-alpha)*lam*w_g, where g = A^T(A beta - b) (Gaussian) or the GLM weighted
// gradient (GLM). The loop grows I by the worst-violating groups until clean,
// at which point every group off I is optimal at zero and the scattered length-p
// beta equals the full-solve path exactly.
//
// Reuse map:
//   * Gaussian: GroupSglSievePolicy plugs into the generic as_solve_path<Policy>
//     in adaptive_sieving.h (it satisfies the same concept: ReducedProblem,
//     zero_dual, init_set, reduce, solve_reduced, expand, full_gradient,
//     violations, grow). solve_reduced wraps ssnal_sgl_solve_one's SglResult
//     into the driver-facing SsnalResult.
//   * GLM: GlmGroupSglSievePolicy plugs into the (now templated) GLM AS driver
//     glm_as_solve_path<Policy> in adaptive_sieving_glm.h. Its reduced solve runs
//     the validated IRLS-over-SSNAL SGL loop on the reduced design.
// ---------------------------------------------------------------------------

// Soft-threshold helper for the group-norm KKT test (||soft(g_g, t)||_2).
inline double sgl_group_soft_norm(const VectorXd& g,
                                  const std::vector<int>& gcoords, double t) {
  double s = 0.0;
  for (int j : gcoords) {
    double a = std::abs(g(j)) - t;
    if (a > 0.0) s += a * a;
  }
  return std::sqrt(s);
}

// ===========================================================================
// Gaussian SGL sieve policy (atom = group) for the generic as_solve_path driver.
// ===========================================================================
template <typename Design>
struct GroupSglSievePolicyT {
  Design A;                 // owned copy so references can't dangle (PHYSICAL n x p_orig)
  VectorXd b;
  VectorXd Atb;               // LOGICAL P-gradient -A^T b expanded (see ctor)
  VectorXi gid;               // length-P 0-based group ids (latent groups)
  VectorXd w;                 // length-ng group weights
  double alpha;
  int n_, p_, ng_;            // p_ == LOGICAL column count P (== A.cols() if no colmap)
  std::vector<std::vector<int>> groups;   // group -> LOGICAL coord indices (full problem)
  // Optional expanded->physical column map (overlapping group lasso reduction).
  // When set, A stays PHYSICAL (n x p_orig), the AS works in the LOGICAL [0,P)
  // latent space, and column reads resolve through oc(). Null => identity =>
  // byte-for-byte the non-overlap path.
  VectorXi colmap;            // length-P logical->physical; empty when not overlap
  bool has_cm;

  GroupSglSievePolicyT(const Design& A_, const VectorXd& b_, const VectorXi& gid_,
                      const VectorXd& w_, double alpha_,
                      const VectorXi* colmap_ = nullptr)
      : A(A_), b(b_), gid(gid_), w(w_), alpha(alpha_),
        n_(A_.rows()),
        p_(colmap_ ? (int)colmap_->size() : (int)A_.cols()),
        ng_((int)w_.size()),
        groups(sgl_group_index(gid_, (int)w_.size())),
        colmap(colmap_ ? *colmap_ : VectorXi()),
        has_cm(colmap_ != nullptr) {
    // Atb is the LOGICAL P-vector A^T b expanded by column replication (the
    // KKT-stop normalizer ||A^T b||_inf is the same in physical/logical since the
    // expand only replicates entries). expand() is defined below via oc().
    VectorXd phys = A.transpose() * b;
    Atb.resize(p_);
    for (int c = 0; c < p_; ++c) Atb(c) = phys(oc(c));
  }

  // Resolve a LOGICAL (expanded) column index to its PHYSICAL column.
  int oc(int k) const { return has_cm ? colmap(k) : k; }

  // The "reduced problem" carries the reduced columns AND the reduced group map
  // (groups renumbered 0..|I|-1) + the weight subset, so the engine sees a valid
  // partition over the reduced coordinate space.
  struct ReducedProblem {
    Design AI;                          // n x (#reduced coords)
    VectorXd bI;                          // == b (reduced solve uses same response)
    VectorXi rgid;                        // reduced group ids 0..|I|-1
    VectorXd rw;                          // weights of the groups in I
    std::vector<std::vector<int>> rgroups;// reduced group -> reduced coord lists
    std::vector<int> coords;              // reduced coord c -> full coord index
  };

  int p() const { return p_; }
  VectorXd zero_dual() const { return VectorXd::Zero(n_); }

  // Full gradient A^T(A beta - b), exact; beta is sparse so A*beta is a few axpys.
  // beta_full is LOGICAL (length P); X~ beta = A (S beta) so each nonzero latent
  // coord adds its scatter onto the physical column oc(i), and the returned
  // gradient is expanded back to the logical P-space.
  VectorXd full_gradient(const VectorXd& beta_full) const {
    VectorXd Ax = design_mapped_product(A, beta_full, has_cm ? &colmap : nullptr);
    VectorXd phys = A.transpose() * (Ax - b);
    if (!has_cm) return phys;
    VectorXd e(p_);
    for (int c = 0; c < p_; ++c) e(c) = phys(oc(c));
    return e;
  }

  // Per-group KKT slack used by init_set's strong rule and the violation test:
  // group g is "live" at threshold t iff ||soft(g_g, alpha*t)||_2 > (1-alpha)*t*w_g.
  bool group_live(const VectorXd& g, int grp, double thr) const {
    double sn = sgl_group_soft_norm(g, groups[grp], alpha * thr);
    return sn > (1.0 - alpha) * thr * w(grp);
  }

  // init_set = active groups (carried) U group strong-rule at thr = 2*lam_k-lam_prev.
  // prev_I is the realized GROUP working set from the previous lambda; we re-admit
  // any group still satisfying the strong rule at the prior lambda (so the active
  // groups survive), then add strong-rule groups at the sequential threshold.
  // The full-problem recheck makes the result exact regardless of seeding.
  std::vector<int> init_set(const std::vector<int>& prev_I,
                            const VectorXd& g_prev, double lam_k,
                            double lam_prev) const {
    std::vector<char> inW(ng_, 0);
    // Carry previously-working groups that are still strong at the prior lambda.
    for (int grp : prev_I)
      if (group_live(g_prev, grp, lam_prev)) inW[grp] = 1;
    // Sequential strong rule at thr = 2*lam_k - lam_prev.
    const double thr = 2.0 * lam_k - lam_prev;
    for (int grp = 0; grp < ng_; ++grp)
      if (!inW[grp] && group_live(g_prev, grp, thr)) inW[grp] = 1;

    std::vector<int> I;
    for (int grp = 0; grp < ng_; ++grp) if (inW[grp]) I.push_back(grp);
    return I;
  }

  // reduce: gather the coords of all groups in I, renumber groups 0..|I|-1.
  ReducedProblem reduce(const std::vector<int>& I) const {
    ReducedProblem r;
    r.bI = b;
    const int nI = (int)I.size();
    r.rw.resize(nI);
    r.rgroups.assign(nI, {});
    // Count reduced coords.
    int nc = 0;
    for (int gi = 0; gi < nI; ++gi) nc += (int)groups[I[gi]].size();
    std::vector<int> physical(nc);
    r.rgid.resize(nc);
    r.coords.resize(nc);
    int c = 0;
    for (int gi = 0; gi < nI; ++gi) {
      const int grp = I[gi];
      r.rw(gi) = w(grp);
      for (int j : groups[grp]) {
        // Copy the PHYSICAL column for this logical coord. Each latent copy is a
        // DISTINCT reduced column (the reduced groups are disjoint), so the
        // reduced solve is an ordinary non-overlap SGL with NO colmap, even when
        // several latent coords map to the same physical column.
        physical[c] = oc(j);
        r.rgid(c) = gi;
        r.coords[c] = j;
        r.rgroups[gi].push_back(c);
        ++c;
      }
    }
    r.AI = design_subset(A, physical);
    return r;
  }

  // solve_reduced: run the existing Gaussian SGL engine on the reduced columns
  // with the re-indexed group map, then wrap the SglResult into an SsnalResult
  // (the driver's reduced-solve type). x_warm/y_warm are reduced-space warm starts.
  SsnalResult solve_reduced(const ReducedProblem& red, double lam,
                            const VectorXd& x_warm, const VectorXd& y_warm,
                            double sigma, int /*solver_code*/, double tol,
                            int max_outer, int max_inner, double /*sigma_scale*/,
                            double sigma_max) const {
    const double lam1 = alpha * lam, lam2 = (1.0 - alpha) * lam;
    // Solve the reduced sub-problem to a tighter tol than the driver's
    // certification tol. The engine's relative-KKT measures the fixed-point
    // residual, which at mixed alpha (L1 + group) translates to a looser
    // *objective* accuracy than its face value; solving 10x below the cert tol
    // makes the accepted within-support beta accurate enough that the path
    // objective matches the full solve to <= tol (without it, the AS objective
    // can sit ~4e-6 above the full at a dense mid-path lambda for alpha~0.5).
    const double tol_solve = 0.1 * tol;
    SglResult s = ssnal_sgl_solve_one(red.AI, red.bI, red.rgid, red.rw, red.rgroups,
                                      lam1, lam2, x_warm, y_warm, sigma, tol_solve,
                                      max_outer, max_inner, sigma_max);
    SsnalResult out;
    out.x = s.beta; out.y = s.y; out.iter = s.outer; out.kkt = s.kkt;
    // Certify at the driver tol (the engine solved below tol_solve <= tol, so a
    // genuinely converged solve reports kkt < tol_solve < tol).
    out.converged = (s.kkt < tol); out.sigma = s.sigma;
    return out;
  }

  // expand: scatter reduced primal into length-p (zeros off the groups in I).
  void expand(const std::vector<int>& I, const VectorXd& red_x,
              VectorXd& beta_full) const {
    beta_full.setZero();
    int c = 0;
    for (int grp : I)
      for (int j : groups[grp]) beta_full(j) = red_x(c++);
  }

  // Group-norm KKT violators: groups g with
  // ||soft(g_g, alpha*lam)||_2 > (1-alpha)*lam*w_g*(1+1e-9), ranked worst-first
  // by the scaled overshoot so grow()'s geometric cap keeps the worst groups.
  // Returns ALL violating groups (incl. those in I); the dedicated SGL driver
  // filters those already in the working set.
  std::vector<int> violations_impl(const VectorXd& g, double lam_k) const {
    const double f = 1.0 + 1e-9;
    std::vector<std::pair<double,int>> v;
    for (int grp = 0; grp < ng_; ++grp) {
      double sn = sgl_group_soft_norm(g, groups[grp], alpha * lam_k);
      double thr = (1.0 - alpha) * lam_k * w(grp) * f;
      if (sn > thr) v.push_back({sn - thr, grp});
    }
    // Note: this includes groups already in I; the driver filters via inI when
    // it adds them (grow() returns indices, driver skips those already in I).
    std::sort(v.begin(), v.end(),
              [](const std::pair<double,int>& a, const std::pair<double,int>& c){
                return a.first > c.first; });
    std::vector<int> out; out.reserve(v.size());
    for (auto& pr : v) out.push_back(pr.second);
    return out;
  }

  // grow: add the worst violators (pre-ranked), geometric cap at current |I|.
  std::vector<int> grow(const std::vector<int>& I,
                        const std::vector<int>& viol_in) const {
    std::vector<int> viol = viol_in;
    const int cap = std::max((int)I.size(), 1);
    if ((int)viol.size() > cap) viol.resize(cap);
    return viol;
  }

  // FULL-problem relative-KKT of beta_full at this lambda, computed EXACTLY as the
  // non-sieve engine (ssnal_sgl_solve_one) reports it: the SGL fixed-point residual
  //   kkt_abs = || beta - prox_p(beta - A^T(A beta - b)) ||_inf,
  // normalized by scale = 1 + ||beta||_inf + ||A^T b||_inf, with
  // lam1 = alpha*lam, lam2 = (1-alpha)*lam. This mirrors the non-sieve path's
  // per-lambda kkt so AS convergence is reported on the same scale.
  double full_kkt(const VectorXd& beta_full, double lam, const VectorXd& g) const {
    const double lam1 = alpha * lam, lam2 = (1.0 - alpha) * lam;
    VectorXd fp = sgl_prox(beta_full - g, gid, w, lam1, lam2);
    double kkt_abs = (beta_full - fp).cwiseAbs().maxCoeff();
    double scale = 1.0 + beta_full.cwiseAbs().maxCoeff() + Atb.cwiseAbs().maxCoeff();
    return kkt_abs / scale;
  }
};

// ---------------------------------------------------------------------------
// Gaussian SGL AS path.
//
// The generic as_solve_path driver works at COORDINATE granularity (its inI mask
// and its `I` working set are length-p coordinate indices). For SGL the atom is a
// GROUP, so we run a DEDICATED driver here that mirrors as_solve_path's control
// flow but maintains the working set as a set of GROUP indices and certifies via
// the group-norm KKT. The reduced solve REUSES ssnal_sgl_solve_one on the reduced
// columns -- not reimplemented. This keeps the group bookkeeping clean instead of
// shoehorning groups into the coord-indexed generic driver.
// ---------------------------------------------------------------------------
template <typename Design>
inline PathResult sgl_as_solve_path(
    const GroupSglSievePolicyT<Design>& pol, const VectorXd& lambda, double sigma_init,
    double tol, int max_outer, int max_inner, double sigma_max,
    const Eigen::MatrixXd& warm_beta, VectorXd& kkt) {
  const int p = pol.p_;
  const int nl = lambda.size();
  PathResult out;
  out.beta = MatrixXd::Zero(p, nl);
  out.iter.resize(nl);

  // One column seeds the first lambda only, to continue an earlier path.
  const bool use_warm = (warm_beta.cols() == nl || warm_beta.cols() == 1) && warm_beta.rows() == p;

  std::vector<int> I_prev;                          // group working set
  const bool reuse = gaussian_reuse_enabled("SSNAL_SGL_GRAD_REUSE");
  kkt.resize(nl);
  VectorXd g_prev = -pol.Atb;
  double lam_prev = lambda(0);
  VectorXd beta_full = VectorXd::Zero(p);
  // Carry the reduced DUAL y across LAMBDAS (sigma is NOT carried -- see the
  // per-lambda init below). The dual lives in R^n independent of the working set,
  // so the previous lambda's converged dual is a valid warm start for the next
  // lambda's first AS round, mirroring how the full path warm-starts across
  // lambda. Without it, a dense mid-path lambda whose strong-rule init set is
  // near-full would start its reduced solve from a cold dual and stall.
  VectorXd y_path = VectorXd::Zero(pol.n_);

  for (int j = 0; j < nl; ++j) {

    DiagnosticPoint diagnostic_point(j);
    const double lam = lambda(j);
    if (use_warm && j < warm_beta.cols()) {
      beta_full = warm_beta.col(j);
      g_prev = pol.full_gradient(beta_full);
    }

    std::vector<int> I = pol.init_set(I_prev, g_prev, lam, lam_prev);
    std::vector<char> inI(pol.ng_, 0);
    for (int grp : I) inI[grp] = 1;

    int total_iter = 0;
    VectorXd g_full = g_prev;
    // Carry the reduced DUAL y across AS rounds AND across lambdas (y_path); the
    // dual lives in R^n independent of the working set, so the previous solve's
    // dual is always a valid warm start. Re-zeroing y each round forced a near-cold
    // start on a near-full working set, making the reduced solve hit its outer cap
    // (redKKT ~ 0.5); the violation check then ran on a WRONG gradient -> spurious
    // violators -> over-grown support -> suboptimal stationary point. Carrying the
    // warm dual lets the reduced solve converge in budget (like the full path's
    // ~13 passes). sigma is RESET to sigma_init per lambda (NOT carried): the SGL
    // engine doubles sigma unconditionally each outer pass, so carrying a grown
    // sigma into the next lambda is the documented "stale-sigma stalls the inner
    // Newton line search" failure mode that leaves a dense mid-path lambda capped.
    // The full path likewise resets sigma per lambda and only carries the primal;
    // we additionally carry the dual, which is what closes the gap in budget.
    double sigma = sigma_init;
    VectorXd y_carry = y_path;             // reduced dual carried across lambdas + rounds

    // Consecutive non-converged re-solves of the SAME working set; after
    // SGL_AS_MAX_RESOLVE we raise the reduced outer budget so we don't spin.
    const int SGL_AS_MAX_RESOLVE = 5;
    const int SGL_AS_MAX_OUTER_CEIL = 16 * max_outer;  // budget ceiling at a stall
    int resolve_streak = 0;
    int eff_max_outer = max_outer;
    // One-shot cold restart of the reduced solve: a warm dual/primal carried from
    // a different active set can land the inner Newton in a line-search stall
    // (step -> 0) at a dense mid-path lambda under high correlation, where the
    // warm re-solve keeps capping. The engine's own glm_sgl_path uses exactly this
    // cold-restart-on-stall trick; cold (x=0, y=0, sigma_init) often converges
    // where the stalled warm point cannot. Armed once per lambda after the warm
    // budget has been raised yet still caps.
    bool cold_restart = false;
    bool cold_tried = false;

    while (true) {

      diag_work(Work::sieve_rounds); diag_algorithm(Algorithm::adaptive_sieving);
      bool reduced_converged = true;
      if (I.empty()) {
        beta_full.setZero();
        y_carry = pol.zero_dual();
      } else {
        auto red = pol.reduce(I);
        // Reduced warm primal: gather beta over the coords of groups in I.
        // On a cold restart, zero the primal/dual and reset sigma.
        VectorXd x_warm(red.AI.cols());
        if (cold_restart) {
          x_warm.setZero();
          y_carry = pol.zero_dual();
          sigma = sigma_init;
          cold_restart = false;   // single shot
        } else {
          int c = 0;
          for (int grp : I)
            for (int jj : pol.groups[grp]) x_warm(c++) = beta_full(jj);
        }
        SsnalResult r = pol.solve_reduced(red, lam, x_warm, y_carry, sigma, 1, tol,
                                          eff_max_outer, max_inner, 1.5, sigma_max);
        total_iter += r.iter;
        reduced_converged = r.converged;   // == (s.kkt < tol)
        pol.expand(I, r.x, beta_full);
        sigma = std::max(r.sigma, 1.0);
        y_carry = r.y;                      // carry warm dual into next round
      }

      // Full-problem group-norm KKT certification.
      g_full = pol.full_gradient(beta_full);
      std::vector<int> viol_all = pol.violations_impl(g_full, lam);
      std::vector<int> viol;
      for (int grp : viol_all) if (!inI[grp]) viol.push_back(grp);

      // GROW-GATE: only trust the gradient (and grow) when the reduced solve
      // CONVERGED this round. A non-converged reduced solve has a wrong gradient,
      // so its violations are spurious. Re-solve the SAME working set (with the
      // now-warmer carried dual/primal) until it converges. Safety: after a streak
      // of non-converged re-solves, raise the reduced outer budget.
      if (!reduced_converged && !I.empty()) {
        ++resolve_streak;
        if (resolve_streak >= SGL_AS_MAX_RESOLVE) {
          resolve_streak = 0;
          // Escalation ladder at a stubborn lambda where the reduced solve caps:
          //   1) try a one-shot COLD restart at the current budget (breaks the
          //      warm-start line-search stall the engine notes under correlation),
          //   2) then geometrically RAISE the outer budget (the full path needs
          //      ~13 passes; a hard reduced sub-problem can need many more),
          //   3) only after both are exhausted at the high ceiling, accept the
          //      current best (backstop) so we never spin forever.
          if (!cold_tried) {
            cold_restart = true;   // next iteration solves from cold
            cold_tried = true;
          } else if (eff_max_outer < SGL_AS_MAX_OUTER_CEIL) {
            eff_max_outer = std::min(eff_max_outer * 2, SGL_AS_MAX_OUTER_CEIL);
            cold_tried = false;    // re-allow a cold restart at the new budget
          } else {
            break;                 // hard backstop: accept best
          }
        }
        continue;   // do NOT compute violations / grow off a wrong gradient
      }
      resolve_streak = 0;

      if (viol.empty()) break;
      std::vector<int> add = pol.grow(I, viol);
      for (int grp : add) { if (!inI[grp]) { inI[grp] = 1; I.push_back(grp); } }
    }

    // Every exit from the loop has evaluated the logical gradient at
    // beta_full, including the iteration-limit exit and overlapping groups.
    if (!reuse) g_full = pol.full_gradient(beta_full);
    else diag_work(Work::sgl_gradient_reused);
    kkt(j) = pol.full_kkt(beta_full, lam, g_full);
    out.beta.col(j) = beta_full;
    out.iter[j] = total_iter;

    I_prev = I;
    g_prev = g_full;
    lam_prev = lam;
    // Carry the converged dual into the next lambda's first AS round (sigma is
    // intentionally reset per lambda, see the per-lambda init above).
    y_path = y_carry;
  }
  return out;
}

// ===========================================================================
// GLM SGL sieve policy (atom = group) for the templated glm_as_solve_path driver.
// ===========================================================================
template <typename Design>
struct GlmGroupSglSievePolicyT {
  const Design& A;
  const VectorXd& y;
  const VectorXd& pw;
  const VectorXd& off;
  int code;
  fglm::FamilyParams params;
  VectorXi gid;
  VectorXd w;
  double alpha;
  int n_, p_, ng_;            // p_ == LOGICAL column count P (== A.cols() if no colmap)
  std::vector<std::vector<int>> groups;   // group -> LOGICAL coord indices
  // Optional expanded->physical column map (overlap reduction). A stays PHYSICAL
  // (n x p_orig); AS works in the LOGICAL [0,P) latent space; reads via oc().
  VectorXi colmap;
  bool has_cm;
  // Inner-solve selector forwarded to the reduced glm_sgl_path solve(s)
  // (1 = block-CD default, 0 = SSNAL-SGL inner opt-out, -1 = built-in default).
  int sgl_inner;

  GlmGroupSglSievePolicyT(const Design& A_, const VectorXd& y_, const VectorXd& pw_,
                         const VectorXd& off_, int code_,
                         const fglm::FamilyParams& params_, const VectorXi& gid_,
                         const VectorXd& w_, double alpha_,
                         const VectorXi* colmap_ = nullptr,
                         int sgl_inner_ = -1)
      : A(A_), y(y_), pw(pw_), off(off_), code(code_), params(params_),
        gid(gid_), w(w_), alpha(alpha_), n_(A_.rows()),
        p_(colmap_ ? (int)colmap_->size() : (int)A_.cols()),
        ng_((int)w_.size()), groups(sgl_group_index(gid_, (int)w_.size())),
        colmap(colmap_ ? *colmap_ : VectorXi()), has_cm(colmap_ != nullptr),
        sgl_inner(sgl_inner_) {}

  int p() const { return p_; }
  int ng() const { return ng_; }
  const std::vector<std::vector<int>>& group_map() const { return groups; }

  // Resolve a LOGICAL column index to its PHYSICAL column.
  int oc(int k) const { return has_cm ? colmap(k) : k; }
  // Expand a physical p_orig-vector to a logical P-vector by column replication.
  VectorXd expand(const VectorXd& phys) const {
    if (!has_cm) return phys;
    VectorXd e(p_);
    for (int c = 0; c < p_; ++c) e(c) = phys(oc(c));
    return e;
  }
  // Scatter (S) a logical P-vector to physical p_orig: latent copies accumulate
  // onto their original column. X~ x = A (S x).
  VectorXd scatter(const VectorXd& logical) const {
    if (!has_cm) return logical;
    VectorXd s = VectorXd::Zero(A.cols());
    for (int c = 0; c < p_; ++c) s(oc(c)) += logical(c);
    return s;
  }

  // Full-problem GLM weighted gradient at (beta, a0), SAME callback expression as
  // adaptive_sieving_glm.h / glm_solve.h (canonical vs general link). 1/n scaling,
  // sign, offset and intercept handling all match the GLM engine's stop gradient.
  VectorXd full_gradient(const VectorXd& beta_full, double a0) const {
    VectorXd eta = a0 * VectorXd::Ones(n_) + off;
    eta += design_mapped_product(A, beta_full, has_cm ? &colmap : nullptr);
    Eigen::ArrayXd ea = eta.array();
    Eigen::ArrayXd mua(n_);
    fglm::linkinv(code, params, ea, mua);
    VectorXd mu = mua.matrix();
    VectorXd resid;
    if (glm_link_is_canonical(code)) {
      resid = pw.cwiseProduct(mu - y);
    } else {
      Eigen::ArrayXd mek(n_), vak(n_);
      fglm::mu_eta(code, params, ea, mek);
      fglm::variance(code, params, mua, vak);
      resid = (pw.array() * (mu - y).array() * mek / vak).matrix();
    }
    return expand(A.transpose() * resid) / (double)n_;  // logical P-gradient
  }

  bool group_live(const VectorXd& g, int grp, double thr) const {
    double sn = sgl_group_soft_norm(g, groups[grp], alpha * thr);
    return sn > (1.0 - alpha) * thr * w(grp);
  }

  // init_set = previously-active groups (still strong at prior lambda) U group
  // strong-rule at thr = 2*lam_k - lam_prev. beta_prev re-derives support directly.
  std::vector<int> init_set(const std::vector<int>& prev_I,
                            const VectorXd& g_prev, double lam_k, double lam_prev,
                            const VectorXd& beta_prev) const {
    std::vector<char> inW(ng_, 0);
    // Carry groups that have nonzero support from the previous solve.
    for (int grp : prev_I) {
      bool nz = false;
      for (int j : groups[grp]) if (beta_prev(j) != 0.0) { nz = true; break; }
      if (nz) inW[grp] = 1;
    }
    const double thr = 2.0 * lam_k - lam_prev;
    for (int grp = 0; grp < ng_; ++grp)
      if (!inW[grp] && group_live(g_prev, grp, thr)) inW[grp] = 1;

    std::vector<int> I;
    for (int grp = 0; grp < ng_; ++grp) if (inW[grp]) I.push_back(grp);
    return I;
  }

  // Group-norm KKT violators on the GLM gradient (worst-first). Returns ALL groups
  // that violate; the driver filters those already in I.
  std::vector<int> violations_impl(const VectorXd& g, double lam_k) const {
    const double f = 1.0 + 1e-9;
    std::vector<std::pair<double,int>> v;
    for (int grp = 0; grp < ng_; ++grp) {
      double sn = sgl_group_soft_norm(g, groups[grp], alpha * lam_k);
      double thr = (1.0 - alpha) * lam_k * w(grp) * f;
      if (sn > thr) v.push_back({sn - thr, grp});
    }
    std::sort(v.begin(), v.end(),
              [](const std::pair<double,int>& a, const std::pair<double,int>& c){
                return a.first > c.first; });
    std::vector<int> out; out.reserve(v.size());
    for (auto& pr : v) out.push_back(pr.second);
    return out;
  }

  std::vector<int> grow(const std::vector<int>& I,
                        const std::vector<int>& viol_in) const {
    std::vector<int> viol = viol_in;
    const int cap = std::max((int)I.size(), 1);
    if ((int)viol.size() > cap) viol.resize(cap);
    return viol;
  }

  double full_kkt(const VectorXd& beta_full, double a0, double lam) const {
    const VectorXd eta = a0 * VectorXd::Ones(n_) +
      design_mapped_product(A, beta_full, has_cm ? &colmap : nullptr) + off;
    return glm_sgl_kkt(A, y, pw, off, code, params, gid, w, alpha, beta_full, eta,
                       lam, [&](const VectorXd& v) { return expand(v); });
  }
};

// ---------------------------------------------------------------------------
// GLM SGL AS path. Dedicated GLM-SGL driver mirroring glm_as_solve_path's control
// flow but at GROUP granularity, certifying via the group-norm GLM-gradient KKT.
// The reduced solve REUSES the validated IRLS-over-SSNAL SGL loop (glm_sgl_path)
// on the reduced design with a re-indexed group map. We carry beta/a0 across
// lambdas; warm_beta seeds the per-lambda primal (inert by default).
// ---------------------------------------------------------------------------
template <typename Design>
inline GlmPathResult glm_sgl_as_solve_path(
    const GlmGroupSglSievePolicyT<Design>& pol, double sigma_init, double tol, int max_irls,
    int max_outer, int max_inner, const VectorXd& lambda,
    const Eigen::MatrixXd& warm_beta = Eigen::MatrixXd(), double a0_init = 0.0) {
  const int p = pol.p_;
  const int n = pol.n_;
  const int nl = lambda.size();

  GlmPathResult out;
  out.beta = MatrixXd::Zero(p, nl);
  out.a0 = VectorXd::Zero(nl);
  out.dev = VectorXd::Zero(nl);
  out.iter.resize(nl);

  // One column seeds the first lambda only, to continue an earlier path.
  const bool use_warm = (warm_beta.cols() == nl || warm_beta.cols() == 1) && warm_beta.rows() == p;

  std::vector<int> I_prev;
  VectorXd beta_full = VectorXd::Zero(p);
  double a0 = a0_init;
  VectorXd g_prev = pol.full_gradient(beta_full, a0);
  double lam_prev = lambda(0);

  for (int j = 0; j < nl; ++j) {

    DiagnosticPoint diagnostic_point(j);
    const double lam = lambda(j);
    if (use_warm && j < warm_beta.cols()) {
      beta_full = warm_beta.col(j);
      g_prev = pol.full_gradient(beta_full, a0);
    }

    std::vector<int> I = pol.init_set(I_prev, g_prev, lam, lam_prev, beta_full);
    std::vector<char> inI(pol.ng_, 0);
    for (int grp : I) inI[grp] = 1;

    int total_iter = 0;
    VectorXd g_full = g_prev;
    double dev = std::numeric_limits<double>::quiet_NaN();

    // Consecutive non-converged re-solves of the SAME working set; after
    // GLM_SGL_AS_MAX_RESOLVE we raise the reduced IRLS budget so we don't spin.
    // The GLM-SGL reduced solver (glm_sgl_path) re-zeros its inner dual per IRLS
    // step, so there is no external dual to carry across AS rounds; the carried
    // warm state is the reduced (beta, a0) -- already preserved through beta_full
    // / a0 between rounds. Convergence is read off the engine's reported relative
    // -KKT: r.kkt(0) < tol means the reduced solve converged this round.
    const int GLM_SGL_AS_MAX_RESOLVE = 5;
    int resolve_streak = 0;
    int eff_max_irls = max_irls;

    while (true) {

      diag_work(Work::sieve_rounds); diag_algorithm(Algorithm::adaptive_sieving);
      // Build the reduced design + re-indexed group map for the groups in I.
      int nc = 0;
      for (int grp : I) nc += (int)pol.groups[grp].size();

      bool reduced_converged;
      if (I.empty()) {
        // EMPTY working set: every group is off the support, so the reduced
        // problem is the unpenalized INTERCEPT-ONLY GLM (beta == 0, only a0).
        // The penalized engine glm_sgl_path cannot be called with a 0-column
        // design / 0 groups (it indexes a length-0 group map and factors an
        // empty Newton system -> the segfault). Fit the intercept directly by
        // IRLS: a0 <- weighted mean of the working response (abar == 0 with no
        // columns), which is exactly the engine's profiled-intercept update.
        beta_full.setZero();
        for (int it = 0; it < eff_max_irls; ++it) {
          VectorXd eta = a0 * VectorXd::Ones(n) + pol.off;
          Eigen::ArrayXd ea = eta.array(), mua(n), mea(n), va(n);
          fglm::linkinv(pol.code, pol.params, ea, mua);
          fglm::mu_eta(pol.code, pol.params, ea, mea);
          fglm::variance(pol.code, pol.params, mua, va);
          VectorXd mu = mua.matrix(), me = mea.matrix();
          Eigen::ArrayXd pwa = pol.pw.array(), swa(n);
          if (!fglm::stable_weights(pol.code, pol.params, mua, mea, pwa, swa))
            swa = (pwa * mea.square() / va).sqrt();
          VectorXd wv = swa.matrix().cwiseProduct(swa.matrix());
          double sumw = wv.sum();
          VectorXd z = (eta - pol.off) + (pol.y - mu).cwiseQuotient(me);
          double a0new = wv.dot(z) / sumw;
          double da0 = std::abs(a0new - a0);
          a0 = a0new;
          ++total_iter;
          if (da0 < tol * (0.1 + std::abs(a0))) break;
        }
        dev = std::numeric_limits<double>::quiet_NaN();
        reduced_converged = true;   // intercept-only fit is exact at convergence
      } else {
        std::vector<int> physical(nc);
        VectorXi rgid(nc);
        VectorXd rw((int)I.size());
        std::vector<int> coords(nc);
        VectorXd xI_warm(nc);   // reduced-space warm primal (carried beta over I)
        {
          int c = 0;
          for (int gi = 0; gi < (int)I.size(); ++gi) {
            const int grp = I[gi];
            rw(gi) = pol.w(grp);
            for (int jj : pol.groups[grp]) {
              // PHYSICAL column for this logical coord; each latent copy is a
              // DISTINCT reduced column, so the reduced GLM-SGL solve is an
              // ordinary non-overlap problem (no colmap into glm_sgl_path).
              physical[c] = pol.oc(jj);
              rgid(c) = gi;
              coords[c] = jj;
              xI_warm(c) = beta_full(jj);
              ++c;
            }
          }
        }

        // Reduced single-lambda GLM-SGL solve via the validated path engine, WARM
        // started from the carried (beta restricted to I, a0). This mirrors how the
        // full glm_sgl_path warm-starts across lambda, so the reduced solve lands on
        // the SAME converged iterate -> AS == full to tol (not just both optimal).
        VectorXd lam1(1); lam1(0) = lam;
        Design AI = design_subset(pol.A, physical);
        // The reduced solve stops on the GLM-gradient map (honest_kkt), while
        // the point is reported and certified on pol.full_kkt; as in the
        // Gaussian sieve policy, solve the reduced problem at 0.1 tol so the
        // reported residual lands below tol rather than at its edge.
        GlmSglPath r = glm_sgl_path(AI, pol.y, pol.pw, pol.off, pol.code, pol.params,
                                    lam1, rgid, rw, pol.alpha, sigma_init, 0.1 * tol,
                                    eff_max_irls, max_outer, max_inner, xI_warm, a0,
                                    /*colmap=*/nullptr, pol.sgl_inner);
        total_iter += r.iter[0];
        // expand: scatter reduced beta into length-p (zeros off groups in I).
        beta_full.setZero();
        for (int c = 0; c < nc; ++c) beta_full(coords[c]) = r.beta(c, 0);
        a0 = r.a0(0);
        dev = r.kkt(0);
        reduced_converged = (r.kkt(0) < tol);
      }

      // GROW-GATE: only certify/grow off a CONVERGED reduced solve. If the reduced
      // solve hit its IRLS budget (relative-KKT still above tol), its gradient is
      // wrong -> spurious violators. Re-solve the SAME working set (warmer from the
      // carried beta/a0) until it converges; raise the IRLS budget after a streak.
      if (!reduced_converged && !I.empty()) {
        ++resolve_streak;
        if (resolve_streak >= GLM_SGL_AS_MAX_RESOLVE) {
          eff_max_irls = std::min(eff_max_irls * 2, 4 * max_irls);
          resolve_streak = 0;
          if (eff_max_irls >= 4 * max_irls) {
            // Hard backstop: accept best-available rather than spin forever.
            g_full = pol.full_gradient(beta_full, a0);
            break;
          }
        }
        continue;
      }
      resolve_streak = 0;

      // Full-problem group-norm KKT certification on the GLM gradient.
      g_full = pol.full_gradient(beta_full, a0);
      std::vector<int> viol_all = pol.violations_impl(g_full, lam);
      std::vector<int> viol;
      for (int grp : viol_all) if (!inI[grp]) viol.push_back(grp);

      if (viol.empty()) break;
      std::vector<int> add = pol.grow(I, viol);
      for (int grp : add) { if (!inI[grp]) { inI[grp] = 1; I.push_back(grp); } }
    }

    out.beta.col(j) = beta_full;
    out.a0(j) = a0;
    out.dev(j) = dev;
    out.iter[j] = total_iter;
    I_prev = I;
    g_prev = g_full;
    lam_prev = lam;
  }
  return out;
}

using GroupSglSievePolicy = GroupSglSievePolicyT<MatrixXd>;
using GlmGroupSglSievePolicy = GlmGroupSglSievePolicyT<MatrixXd>;

}  // namespace sparsenal

#endif  // SPARSENAL_ADAPTIVE_SIEVING_SGL_H
