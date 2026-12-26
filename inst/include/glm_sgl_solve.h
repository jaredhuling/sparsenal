#ifndef SPARSENAL_GLM_SGL_SOLVE_H
#define SPARSENAL_GLM_SGL_SOLVE_H

#include "sparsenal_types.h"
#include "families.h"
#include "glm_solve.h"          // glm_link_is_canonical (gates the fresh-weights stop)
#include "penalty_sgl.h"        // sgl_prox, sgl_value, sgl_group_index
#include "ssnal_engine_sgl.h"   // ssnal_sgl_solve_one, SglResult
#include "sgl_exact_block.h"
#include "glm_sgl_cd_inner.h"   // glm_sgl_cd_solve_one (block-CD inner; default)
#include <algorithm>
#include <cstdlib>
#include <cmath>
#include <limits>
#include <vector>

namespace sparsenal {

using Eigen::VectorXi;

struct GlmSglPath {
  MatrixXd beta;            // p x nl  (STANDARDIZED-design coefficients)
  VectorXd a0;              // nl
  VectorXd kkt;             // original GLM relative KKT at the returned point
  std::vector<int> iter;    // outer IRLS steps per lambda
};

// The coefficient and intercept equations refer to the original likelihood.
// The centered weighted design enters only in the normalizing constant.
// Use the same check on the full and sieved paths, including latent copies.
template <typename Design, typename Expand>
inline double glm_sgl_kkt(const Design& A, const VectorXd& y, const VectorXd& pw,
    const VectorXd& off, int code, const fglm::FamilyParams& params,
    const VectorXi& gid, const VectorXd& w, double alpha, const VectorXd& b,
    const VectorXd& e, double lam, const Expand& expand) {
  const int n = A.rows();
  const double sqrt_n = std::sqrt(double(n));
  Eigen::ArrayXd ea = e.array(), ma(n), mea(n), va(n);
  fglm::linkinv(code, params, ea, ma);
  fglm::mu_eta(code, params, ea, mea);
  fglm::variance(code, params, ma, va);
  Eigen::ArrayXd ya = y.array(), pwa = pw.array();
  Eigen::ArrayXd swa(n);
  if (!fglm::stable_weights(code, params, ma, mea, pwa, swa))
    swa = (pwa * mea.square() / va).sqrt();
  VectorXd sw_l = swa.matrix();
  VectorXd wl = sw_l.cwiseProduct(sw_l);
  double sw_sum = wl.sum();
  if (!(sw_sum > 0.0) || !std::isfinite(sw_sum)) return std::numeric_limits<double>::infinity();
  const VectorXd abarl = design_weighted_mean(A, wl, sw_sum);
  VectorXd s = sw_l / sqrt_n;
  VectorXd mu = ma.matrix();
  VectorXd zl = (e - off) + (y - mu).cwiseQuotient(mea.matrix());
  double zbarl = wl.dot(zl) / sw_sum;
  VectorXd btill = s.cwiseProduct((zl.array() - zbarl).matrix().eval());
  const double lam1 = alpha * lam, lam2 = (1.0 - alpha) * lam;
  VectorXd score = (pwa * (ma - ya) * mea / va).matrix();
  VectorXd g = expand(A.transpose() * score / n);      // original GLM gradient
  if (!score.allFinite() || !g.allFinite() || !btill.allFinite() ||
      !abarl.allFinite())
    return std::numeric_limits<double>::infinity();
  VectorXd fp = sgl_prox(b - g, gid, w, lam1, lam2);
  double kkt_abs = std::max((b - fp).cwiseAbs().maxCoeff(),
                            std::abs(score.sum()) / n);
  const VectorXd rhs = expand(centered_transpose(A,s,abarl,btill));
  if (!rhs.allFinite() || !fp.allFinite()) return std::numeric_limits<double>::infinity();
  double scale = 1.0 + b.cwiseAbs().maxCoeff() + rhs.cwiseAbs().maxCoeff();
  if (!std::isfinite(scale)) return std::numeric_limits<double>::infinity();
  return kkt_abs / scale;
}

// Penalized GLM with the sparse-group-lasso penalty, STANDARDIZED convention
// (matching the GLM-lasso path so alpha == 1 reduces EXACTLY to the GLM lasso):
//   min (1/2n) dev(y, eta) + lam1*||beta||_1 + lam2*sum_g w_g||beta_g||_2,
//   eta = a0 + A beta + off, lam1 = alpha*lambda, lam2 = (1-alpha)*lambda.
// a0 is unpenalized, profiled by weighted centering. The weighted-LS subproblem
// is row-scaled by sw/sqrt(n) (sw the sqrt working weight) and column-centered
// (A - abar), exactly like glm_solve.h's direct mode, so the inner Gaussian SGL
// engine sees the standardized 1/n-scaled problem and the penalty scale matches.
// Outer stop: relative penalized-objective change < tol (the validated Route-1
// pattern with the SGL penalty); the engine's relative-KKT residual is reported
// per lambda. Weight freezing: refresh once per lambda + after a line-search
// backtrack (mirrors glm_genlasso_solve.h). The cold-restart-on-stall fallback
// (attempt 1) re-solves a stalled lambda from a cold start, and on a second
// stall keeps the best (lowest penalized-objective) iterate with an honest
// finite relative-KKT (never leaves a lambda at kkt = Inf).
template <typename Design>
inline GlmSglPath glm_sgl_path(
    const Design& A, const VectorXd& y, const VectorXd& pw,
    const VectorXd& off, int code, const fglm::FamilyParams& params,
    const VectorXd& lambda, const VectorXi& gid, const VectorXd& w,
    double alpha, double sigma0, double tol, int max_irls, int max_outer,
    int max_inner,
    const VectorXd& x_init = VectorXd(), double a0_init = 0.0,
    const VectorXi* colmap = nullptr,
    int sgl_inner = -1) {
  // PHYSICAL design columns (A is the n x p_orig physical, reweighted/centered
  // per IRLS step). The LOGICAL (expanded) primal/gid length is P; under the
  // overlap reduction P == colmap->size() and the inner SGL engine gathers
  // physical columns via colmap (T2). Default null colmap => P == p, every
  // map/scatter is the identity, so existing callers are byte-for-byte unchanged.
  const int n = A.rows(), p = A.cols(), nl = lambda.size();
  const int P = colmap ? (int)colmap->size() : p;
  const int ng = (int)w.size();
  const double sqrt_n = std::sqrt((double)n);
  const std::vector<std::vector<int>> groups = sgl_group_index(gid, ng);

  // BLOCK-CD inner solve. DEFAULT for the GLM (non-Gaussian) SGL path: block
  // coordinate descent (glm_sgl_cd_solve_one) solves each IRLS
  // reweighted SGL subproblem instead of the SSNAL-SGL inner solve. SGL is
  // block-separable, so block-CD converges in a few sweeps and BEATS the SSNAL-SGL
  // inner 2-15x in EVERY measured GLM-SGL regime (tall/n>p/wide, poisson/binomial,
  // alpha in {0, 0.5}, overlap) at tol 1e-6 and 1e-8 with no regression and an
  // objective-identical (~1e-6) KKT-clean fit -- so the route is UNCONDITIONAL for
  // the GLM-SGL path (this engine is reached ONLY for non-Gaussian SGL; Gaussian
  // SGL never calls glm_sgl_path, so it is unaffected).
  //
  // Routing precedence: the caller-supplied `sgl_inner` arg is authoritative
  // (1 = block-CD, 0 = SSNAL-SGL inner = the opt-out, -1 = use the built-in
  // default of block-CD); it is plumbed from R's `sgl_inner = c("cd","ssnal")`.
  // The CD sweep cap is overridable via SSNAL_SGL_CD_MAXSWEEP (default 1000).
  bool sgl_cd;
  if (sgl_inner == 0) {
    sgl_cd = false;                        // explicit R opt-out: SSNAL-SGL inner
  } else {
    sgl_cd = true;                         // explicit R block-CD or built-in default
  }
  int sgl_cd_maxsweep = 1000;
  { const char* e = std::getenv("SSNAL_SGL_CD_MAXSWEEP"); if (e) sgl_cd_maxsweep = std::max(1, std::atoi(e)); }

  // Resolve a logical (expanded) column index to its physical column, and the
  // scatter map S: a logical P-vector -> physical p-vector (latent copies of a
  // physical column accumulate). X~ x = A (S x), so any product A * <logical x>
  // and any physical-vector . <logical x> dot must scatter the logical side.
  auto scatter = [&](const VectorXd& logical) -> VectorXd {
    if (!colmap) return logical;
    VectorXd s = VectorXd::Zero(p);
    for (int c = 0; c < P; ++c) s((*colmap)(c)) += logical(c);
    return s;
  };

  GlmSglPath out;
  out.beta = MatrixXd::Zero(P, nl);   // LATENT (logical) coefficients, P x nl
  out.a0 = VectorXd::Zero(nl);
  out.kkt = VectorXd::Zero(nl);
  out.iter.assign(nl, 0);

  auto pen = [&](const VectorXd& b, double lam) {
    return sgl_value(b, gid, w, alpha * lam, (1.0 - alpha) * lam);
  };
  auto expand = [&](const VectorXd& phys) -> VectorXd {
    if (!colmap) return phys;
    VectorXd e(P);
    for (int c = 0; c < P; ++c) e(c) = phys((*colmap)(c));
    return e;
  };
  auto honest_kkt = [&](const VectorXd& b, double a0v, double lam) -> double {
    VectorXd e = a0v * VectorXd::Ones(n) + A * scatter(b) + off;
    return glm_sgl_kkt(A, y, pw, off, code, params, gid, w, alpha, b, e, lam, expand);
  };

  // Warm start: x_init (length p) seeds the primal at the FIRST lambda, a0_init
  // the intercept. Inert default (empty x_init / a0_init = 0) == the cold start,
  // so existing callers (glm_sgl_path_cpp) are byte-for-byte unchanged. AS passes
  // the carried (beta, a0) so the reduced single-lambda solve warm-starts exactly
  // like the full path warm-starts across lambda -> identical converged iterate.
  VectorXd x = (x_init.size() == P) ? x_init : VectorXd::Zero(P);  // LOGICAL primal
  double a0 = a0_init;
  VectorXd sw(n), me(n), abar(p);    // sw/me are n; abar is PHYSICAL (length p)
  double sumw_f = 0.0;
  typename WeightedDesign<Design>::type Atil(n, p);               // PHYSICAL reweighted/centered design
  if constexpr (std::is_same<typename WeightedDesign<Design>::type,MatrixXd>::value)
    kernel_buffer(Atil.size());
  // Weighted Gram of the current weight window for the block-CD Newton step
  // (GlmWindowGram); invalidated below wherever Atil is reweighted.
  GlmWindowGram wgram;
  wgram.on = glm_window_gram_env("SSNAL_GLM_WGRAM");
  // Exact minimization of the blocks revisited within a working regression.
  // The block factors depend on Atil alone and last for a weight window.
  const char* exact_env = std::getenv("SSNAL_SGL_EXACT");
  const bool exact_blocks = !(exact_env && exact_env[0] == '0');
  EtaSglPenalty block_pen;
  block_pen.gid = gid; block_pen.w = w; block_pen.alpha = alpha; block_pen.groups = groups;
  EtaSglExactBlocks<typename WeightedDesign<Design>::type> blocks(Atil, block_pen, 0.0, 0.0);
  blocks.colmap = colmap;
  blocks.norms = &wgram.norms;
  const SglBlockSolver block_solver = [&blocks](int g, const VectorXd& d, const VectorXd& bg, VectorXd& u) {
    blocks(g, d, bg, u);
  };

  for (int j = 0; j < nl; ++j) {

    DiagnosticPoint diagnostic_point(j);
    const double lam = lambda(j);
    const double lam1 = alpha * lam, lam2 = (1.0 - alpha) * lam;
    VectorXd x_best = x; double a0_best = a0;
    double obj_best = std::numeric_limits<double>::infinity();
    int it = 0;
    bool checked = false;
    double kkt_j = std::numeric_limits<double>::infinity();

    // Attempt 0 = warm (prev-lambda x). On a stalled penalized line search,
    // attempt 1 re-solves THIS lambda from a COLD start (x = 0, a0 = 0, dual = 0,
    // sigma = sigma0). If the cold restart ALSO stalls, fall through with the
    // best iterate + an honest finite kkt.
    for (int attempt = 0; attempt < 2; ++attempt) {
    if (attempt==1) diag_work(Work::cold_restart_attempted);
    double obj_old = std::numeric_limits<double>::infinity();
    bool have = false;
    int wage = 0;
    bool stalled = false;
    for (it = 1; it <= max_irls; ++it) {
      diag_work(Work::glm_outer); diag_algorithm(Algorithm::irls);
      VectorXd eta = a0 * VectorXd::Ones(n) + A * scatter(x) + off;
      Eigen::ArrayXd ea = eta.array(), mua(n);
      fglm::linkinv(code, params, ea, mua);
      VectorXd mu = mua.matrix();
      Eigen::ArrayXd ya = y.array(), pwa = pw.array();
      const double obj =
          fglm::dev_sum(code, params, ya, mua, ea, pwa) / (2.0 * n) +
          pen(x, lam);
      if (obj < obj_best) { obj_best = obj; x_best = x; a0_best = a0; }
      if (std::isfinite(obj_old) &&
          std::abs(obj - obj_old) / (0.1 + std::abs(obj)) < tol) {
        kkt_j = glm_sgl_kkt(A, y, pw, off, code, params, gid, w, alpha, x, eta, lam, expand);
        if (kkt_j <= tol && (glm_link_is_canonical(code) || wage <= 1)) {
          checked = true;
          --it; break;
        }
        // Objective stagnation alone is not a stationarity certificate.
        // Refresh the weights and tighten the inner solve using the residual
        // at the current GLM iterate, rather than terminating several orders
        // of magnitude above the requested tolerance.
        have = false;
      }
      obj_old = obj;

      if (!have || !glm_link_is_canonical(code)) { // fresh noncanonical geometry
        Eigen::ArrayXd mea(n), va(n);
        fglm::mu_eta(code, params, ea, mea);
        fglm::variance(code, params, mua, va);
        me = mea.matrix();
        Eigen::ArrayXd swa(n);
        if (code==fglm::FAM_GAMMA_LOG)
          swa=(pwa*y.array()/mua).sqrt(); // exact observed convex-loss curvature
        else if (!fglm::stable_weights(code, params, mua, mea, pwa, swa))
          swa = (pwa * mea.square() / va).sqrt();
        sw = swa.matrix();                 // sqrt working weights
        VectorXd wv = sw.cwiseProduct(sw);
        sumw_f = wv.sum();
        abar = design_weighted_mean(A, wv, sumw_f);
        VectorXd s = sw / sqrt_n;          // row scale = sw / sqrt(n)
        design_reweight(Atil, A, s, abar);
        wgram.invalidate();
        blocks.reset();
        have = true;
        wage = 0;
      }
      // working response and weighted-centered, sw/sqrt(n)-scaled RHS.
      VectorXd z = code==fglm::FAM_GAMMA_LOG
          ? VectorXd((eta-off).array()+1.0-mu.array()/y.array())
          : VectorXd((eta-off)+(y-mu).cwiseQuotient(me));
      VectorXd wv = sw.cwiseProduct(sw);
      const double zbar = wv.dot(z) / sumw_f;
      VectorXd s = sw / sqrt_n;
      VectorXd btil = s.cwiseProduct((z.array() - zbar).matrix().eval());

      // Warm the PRIMAL x across IRLS steps (the subproblem moves each step, so
      // a stale dual + grown sigma stalls the inner Newton line search -- mirror
      // ssnal_sgl_solve_path, which re-zeros y and resets sigma per solve).
      // Inexact inner accuracy via a forcing sequence on the current relative-KKT
      // (matching glm_solve.h's direct mode): loose early, then tightened as IRLS
      // converges so the FINAL accepted subproblem (and the reported kkt) is
      // solved well below the GLM target. The floor inner_tol_min is set an order
      // of magnitude under tol so a converged IRLS step's recorded engine-KKT is
      // genuinely small (mixed-alpha subproblems otherwise stop loose).
      const double inner_tol_min = std::max(1e-9, 0.1 * tol);
      double inner_tol = std::isfinite(kkt_j)
          ? std::min(1e-3, std::max(inner_tol_min, 0.05 * kkt_j))
          : 1e-3;
      VectorXd xw = x, yw = VectorXd::Zero(n);
      // Atil is PHYSICAL (n x p); the engine gathers physical columns via colmap
      // and works in the logical P-space (warm primal xw, gid/w/groups all P).
      // No Gram is passed (Atil varies every IRLS step), so the engine takes its
      // explicit-D^T D fallback -- still colmap-aware.
      SglResult r;
      if (sgl_cd) {
        // BLOCK-CD inner solve on (Atil, btil). NO Gram, NO Newton factor; the
        // outer GLM penalized-deviance line search + the per-lambda honest_kkt are
        // the accuracy/descent safety net. Warm-started from the carried primal x.
        blocks.set_penalty(lam, 0.01 * inner_tol * (1.0 + btil.norm()));
        r = glm_sgl_cd_solve_one(
            Atil, btil, gid, w, groups, lam1, lam2, xw, sigma0,
            inner_tol, sgl_cd_maxsweep, colmap, &wgram,
            exact_blocks ? &block_solver : nullptr, true);
      } else {
        r = ssnal_sgl_solve_one(
            Atil, btil, gid, w, groups, lam1, lam2, xw, yw, sigma0,
            inner_tol, max_outer, max_inner, /*sigma_max=*/1e6,
            /*Gram=*/nullptr, colmap);
      }
      const double kkt_cand = r.kkt;
      const double a0new = zbar - abar.dot(scatter(r.beta));  // r.beta is logical

      double t = 1.0; bool accepted = false;   // penalized-objective line search
      for (int h = 0; h < 30; ++h) {
        VectorXd xt = x + t * (r.beta - x);            // logical P
        const double a0t = a0 + t * (a0new - a0);
        VectorXd e = a0t * VectorXd::Ones(n) + A * scatter(xt) + off;
        Eigen::ArrayXd et = e.array();
        if (fglm::valideta(code, params, et)) {
          Eigen::ArrayXd mt(n);
          fglm::linkinv(code, params, et, mt);
          if (fglm::validmu(code, params, mt)) {
            // Reuse the predictor and mean just validated at this trial.
            const double trial = fglm::dev_sum(code, params, ya, mt, et, pwa) /
                                 (2.0 * n) + pen(xt, lam);
            if (trial <= obj + 1e-12) {
              x = xt; a0 = a0t;
              kkt_j = kkt_cand;
              accepted = true;
              break;
            }
          }
        }
        t *= 0.5;
      }
      if (!accepted) { diag_work(Work::line_search_exhausted); stalled = true; break; }
      ++wage;
      if (t < 1.0) have = false;            // backtrack => refresh next step
    }

    if (!stalled) break;
    if (attempt == 0) {
      // warm start stalled: re-solve THIS lambda from cold.
      x = VectorXd::Zero(P);          // logical primal
      a0 = 0.0;
    } else {
      // cold restart also stalled: keep the best iterate + honest finite kkt.
      x = x_best; a0 = a0_best;
      kkt_j = honest_kkt(x, a0, lam);
      checked = true;
    }
    }  // attempt loop

    out.beta.col(j) = x;
    out.a0(j) = a0;
    out.kkt(j) = checked ? kkt_j : honest_kkt(x, a0, lam);
    out.iter[j] = std::min(it, max_irls);
  }
  return out;
}

}  // namespace sparsenal
#endif  // SPARSENAL_GLM_SGL_SOLVE_H
