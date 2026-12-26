#ifndef SPARSENAL_GLM_SGL_CD_INNER_H
#define SPARSENAL_GLM_SGL_CD_INNER_H

#include "sparsenal_types.h"
#include "penalty_sgl.h"        // sgl_prox, sgl_value, sgl_active_groups
#include "ssnal_engine_sgl.h"   // SglResult (drop-in interface)
#include "glm_prof.h"           // PROF (env-gated; inert unless SSNAL_GLM_PROF set)
#include "glm_cd_inner.h"       // GlmWindowGram
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <limits>
#include <vector>

namespace sparsenal {

using Eigen::VectorXi;

// Optional exact block minimizer for the block update of glm_sgl_cd_solve_one
// (EtaSglExactBlocks, sgl_exact_block.h): called with the group g, the block
// gradient Atil_g' r at the current residual and the current block b_g, it
// writes the minimizer u of the block problem with the other blocks fixed.
// Without it every step is a proximal gradient step on the energy bound t_g.
using SglBlockSolver = std::function<void(int, const VectorXd&, const VectorXd&, VectorXd&)>;

// ---------------------------------------------------------------------------
// BLOCK coordinate descent inner solver for the IRLS reweighted SPARSE-GROUP-
// LASSO subproblem (the DEFAULT inner solve in glm_sgl_solve.h). SGL is
// BLOCK-SEPARABLE (group-L2 + L1, prox is groupwise), so block-CD converges in
// a few sweeps like the lasso CD -- NOT the slow ADMM that sank the genlasso
// CD-via-AL (D-coupled, non-separable). This header mirrors glm_cd_inner.h.
//
// The driver hands us the SAME weighted-LS data the SSNAL-SGL inner solve
// consumes:
//   Atil (n x p) : row-scaled, column-centered weighted design s_i*(A_ij-abar_j),
//                  s = sw/sqrt(n) (sw = sqrt working weight). PHYSICAL (n x p);
//                  under the overlap reduction the LOGICAL design column for a
//                  latent coordinate j is Atil.col(colmap(j)).
//   btil (n)     : row-scaled, centered weighted working response s_i*(z_i-zbar)
// so the inner subproblem is EXACTLY the standard SGL on (Atil, btil):
//   min_beta 1/2||Atil beta - btil||^2 + lam1||beta||_1 + lam2 sum_g w_g||beta_g||_2.
// The 1/n and the working weights are folded into the row scaling; the intercept
// is profiled OUT by centering and recovered by the caller (block-CD does NOT
// touch it), consistent with the SSNAL inner solve it replaces.
//
// GROUP UPDATE (the block prox-gradient step). For group g with partial residual
//   res_{-g} = btil - sum_{h != g} Atil_h beta_h,
// the group subproblem  min_{b_g} 1/2||Atil_g b_g - res_{-g}||^2
//   + lam1||b_g||_1 + lam2 w_g||b_g||_2  has NO closed form for a non-orthonormal
// within-group Gram. We take the standard sparsegl groupwise MAJORIZATION step:
// with a per-group Lipschitz bound t_g >= ||Atil_g^T Atil_g||_2 (we use the
// cheap Frobenius/column-energy bound t_g = ||Atil_g||_F^2 = sum_{j in g}
// ||Atil_j||^2, a valid majorant of the spectral norm), the majorized update is
// the SGL BLOCK PROX of the gradient step
//   b_g <- prox_{(1/t_g)p_g}( beta_g + (1/t_g) Atil_g^T (res - Atil_g beta_g) )
//        = group-soft( soft( z_g, lam1/t_g ), lam2 w_g / t_g ),
//   z_g = beta_g + (1/t_g) Atil_g^T res_g,  res_g = res + Atil_g beta_g.
// We reuse the existing single-group prox helper (the same arithmetic sgl_prox
// applies per group) rather than re-deriving. The working residual res = btil -
// Atil beta is maintained INCREMENTALLY: a group move delta_g = b_g - beta_g
// costs O(n * |g|) via res -= Atil_g delta_g (matching the lasso CD's O(n) per
// coordinate). t_g uses the Frobenius bound rather than a power-iterated spectral
// norm because the IRLS outer loop rebuilds Atil nearly every step, so the
// majorant is recomputed per reweighting and the slightly looser bound (more
// damping) is cheaper and still converges in a few block sweeps; the outer
// penalized-deviance line search guards descent regardless.
//
// PER-SWEEP ECONOMY (mirrors glm_cd_inner.h):
//   (1) Active-group cycling. Cycle ONLY over the current nonzero groups until
//       the support stabilizes. A full all-group violator pass is taken only to
//       admit/expel, never per active-set iteration.
//   (2) Strong-rule screened full sweep. When a full pass is needed, the group
//       gradient G_g = Atil_g^T res is formed (per active candidate group) and a
//       group enters only if its post-L1-soft norm clears the group threshold
//       (the SGL group KKT: ||soft(Atil_g^T res, lam1)||_2 > lam2 w_g) screened
//       by the sequential strong rule on lam2. A final UNSCREENED group-KKT pass
//       certifies (the safety net) and is the only remaining all-g pass.
//
// Returns an SglResult (beta = the CD iterate; dual y unused, returned zeroed).
// sigma is passed through unchanged. kkt is the honest SGL relative-KKT of the
// returned iterate (so the caller sees a comparable measure to the SSNAL inner).
// ---------------------------------------------------------------------------
template <typename Design>
inline SglResult glm_sgl_cd_solve_one(
    const Design& Atil, const VectorXd& btil,
    const VectorXi& gid, const VectorXd& w,
    const std::vector<std::vector<int>>& groups,
    double lam1, double lam2,
    VectorXd beta,                 // warm primal (length P); cold = 0
    double sigma, double tol, int max_sweeps,
    const VectorXi* colmap = nullptr,
    GlmWindowGram* wg = nullptr,
    const SglBlockSolver* exact = nullptr,
    bool defer_exact = false) {
  const int n = Atil.rows();
  const int P = colmap ? (int)colmap->size() : (int)Atil.cols();
  const int ng = (int)w.size();
  const bool prof = glm_prof_on();

  // Logical column index -> physical Atil column.
  auto oc = [&](int j) -> int { return colmap ? (*colmap)(j) : j; };

  // Per-group majorant t_g = sum_{j in g} ||Atil_j||^2 (Frobenius energy bound on
  // the within-group Gram spectral norm). Overlapping groups may reference
  // the same physical column. Count its energy once per membership.
  if (wg) wg->prepare_columns(Atil);
  VectorXd tg = VectorXd::Zero(ng);
  for (int j = 0; j < P; ++j) {
    const double cn = wg ? wg->norms(oc(j)) : design_column_norm2(Atil, oc(j));
    tg(gid(j)) += cn;
  }

  // Working residual res = btil - Atil*beta (= btil - sum_j Atil_{oc(j)} beta_j),
  // maintained incrementally.
  CdResidual<Design> residual(Atil, btil, wg && wg->moments.size() ? &wg->moments : nullptr);
  for (int j = 0; j < P; ++j)
    if (beta(j) != 0.0) residual.subtract(oc(j), beta(j));

  const double btil_sc = 1.0 + btil.norm();
  const double move_tol = tol * btil_sc;

  int pattern_changes = 0;   // coordinates changing between zero and nonzero
  // Active-group bookkeeping (monotone ever-active slots; expelled groups keep
  // their slot with beta_g == 0). A group is "active" iff any of its coords != 0.
  std::vector<char> active(ng, 0);
  std::vector<char> in_aset(ng, 0);
  std::vector<int> aset;
  auto grp_nonzero = [&](int g) -> bool {
    for (int j : groups[g]) if (beta(j) != 0.0) return true;
    return false;
  };
  for (int g = 0; g < ng; ++g)
    if (grp_nonzero(g)) { active[g] = 1; in_aset[g] = 1; aset.push_back(g); }

  // With defer_exact the first step on a group is majorized, so a group
  // visited once needs no factor of its Gram. Both kinds of step have the
  // same fixed points. For a single column the majorized step is exact.
  std::vector<int> visits(exact && defer_exact ? ng : 0, 0);

  // One block (group) update; returns the L_inf coefficient move within the group.
  // Computes the within-group gradient g_g = Atil_g^T res, forms the prox argument
  // z_g = beta_g + (1/t_g) g_g, applies the SGL block prox (soft by lam1/t_g then
  // group-soft by lam2 w_g/t_g), and updates res incrementally. Reuses sgl_prox on
  // the single group (gid restricted to g, weight w_g).
  auto update_group = [&](int g) -> double {
    const std::vector<int>& gc = groups[g];
    const int kg = (int)gc.size();
    if (kg == 0 || tg(g) <= 0.0) return 0.0;
    if (exact && (!defer_exact || (kg > 1 && ++visits[g] > 1))) {
      VectorXd gr(kg), bg(kg), u(kg);
      for (int t = 0; t < kg; ++t) { gr(t) = residual.dot(oc(gc[t])); bg(t) = beta(gc[t]); }
      (*exact)(g, gr, bg, u);
      double maxmove = 0.0;
      bool nz = false;
      for (int t = 0; t < kg; ++t) {
        const double bnew = u(t);
        const int j = gc[t];
        const double delta = bnew - beta(j);
        if ((bnew == 0.0) != (beta(j) == 0.0)) ++pattern_changes;
        if (delta != 0.0) {
          residual.subtract(oc(j), delta);
          beta(j) = bnew;
          maxmove = std::max(maxmove, std::abs(delta));
        }
        nz = nz || bnew != 0.0;
      }
      if (nz && !in_aset[g]) { in_aset[g] = 1; aset.push_back(g); }
      active[g] = nz;
      return maxmove;
    }
    const double inv_t = 1.0 / tg(g);
    // z_g = beta_g + (1/t_g) Atil_g^T res
    VectorXd zg(kg);
    for (int t = 0; t < kg; ++t)
      zg(t) = beta(gc[t]) + inv_t * residual.dot(oc(gc[t]));
    // SGL block prox at step 1/t_g: scalar soft by lam1/t_g, then group-soft by
    // lam2 w_g / t_g.
    VectorXd vg = soft_threshold(zg, lam1 * inv_t);
    const double nv = vg.norm();
    const double thr = lam2 * w(g) * inv_t;
    double scale = 0.0;
    if (nv > 0.0) scale = std::max(1.0 - thr / nv, 0.0);
    double maxmove = 0.0;
    for (int t = 0; t < kg; ++t) {
      const double bnew = vg(t) * scale;
      const int j = gc[t];
      const double delta = bnew - beta(j);
      if ((bnew == 0.0) != (beta(j) == 0.0)) ++pattern_changes;
      if (delta != 0.0) {
        residual.subtract(oc(j), delta);
        beta(j) = bnew;
        maxmove = std::max(maxmove, std::abs(delta));
      }
    }
    const bool nz = (scale > 0.0 && nv > 0.0);
    if (nz && !in_aset[g]) { in_aset[g] = 1; aset.push_back(g); }
    active[g] = nz;
    return maxmove;
  };

  // Honest SGL relative-KKT of the current iterate: ||beta - prox(beta - grad)|| /
  // (1 + ||beta||_inf + ||Atil^T btil||_inf), grad = Atil^T(Atil beta - btil) =
  // -Atil^T res. The fixed-point map uses the FULL-step prox (lam1, lam2). This is
  // the same convention glm_sgl_solve.h's honest_kkt / the engine report.
  // The RHS and working design are fixed throughout this inner solve.
  // Preserve the old column accumulation order, computing its scale once.
  const double center_dot=design_center_dot(Atil,btil);
  double atb_scale=0.0;
  for(int j=0;j<P;++j)
    atb_scale=std::max(atb_scale,std::abs(design_column_dot(Atil,oc(j),btil,center_dot)));
  auto sgl_kkt = [&]() -> double {
    // logical gradient g = -Atil^T res (expand physical to logical via colmap)
    VectorXd g(P);
    for (int j = 0; j < P; ++j) g(j) = -residual.dot(oc(j));
    VectorXd fp = sgl_prox(beta - g, gid, w, lam1, lam2);
    const double kkt_abs = (beta - fp).cwiseAbs().maxCoeff();
    // ||Atil^T btil||_inf in logical space
    const double scale = 1.0 + beta.cwiseAbs().maxCoeff() + atb_scale;
    return kkt_abs / scale;
  };

  // Restricted Newton finish on the nonzero coordinates S (sgl_newton_enabled).
  // On a fixed support and sign pattern with every active group norm
  // positive, the subproblem
  //   f(b) = 1/2 ||btil - Atil b||^2 + lam1 ||b||_1 + lam2 sum_g w_g ||b_g||
  // is smooth in b_S, with gradient -Atil_S' r + lam1 sign(b_S)
  // + lam2 w_g b_g / ||b_g|| and Hessian Atil_S' Atil_S + lam2 w_g / ||b_g||
  // (I - u u'), u = b_g / ||b_g||. The block steps of the cycle above are
  // proximal-gradient steps on the Frobenius majorant t_g of each group, which
  // contract slowly on correlated groups (about 0.998 per sweep on an AR(1)
  // 0.9 design with 40 active groups, so every inner solve ran into the
  // 1000-sweep cap). A damped Newton step is taken on S once the zero
  // pattern has been unchanged for two sweeps; the step is truncated at the
  // first coordinate that reaches zero and accepted only on an Armijo
  // decrease of f, so the fixed points and the stopping rule (moves at most
  // move_tol and the certifying passes) are those of the block CD.
  // SSNAL_SGL_CD_NEWTON=0 switches it off (A/B).
  bool newton_on = false;
  // Dense designs: MatrixXd (the GLM path) or a map of a work buffer (the
  // linear-predictor driver eta_solve_one); the GLM instantiation is
  // unchanged.
  if constexpr (is_dense_matrix_design<Design>::value) {
    const char* e = std::getenv("SSNAL_SGL_CD_NEWTON");
    newton_on = !(e && std::atoi(e) == 0) && colmap == nullptr && P <= 2000;
  }
  int stable = 0, since_newton = 0, backoff = 1;
  auto objective_at = [&](const VectorXd& b, const VectorXd& r) -> double {
    double f = 0.5 * r.squaredNorm() + lam1 * b.lpNorm<1>();
    for (int g = 0; g < ng; ++g) {
      double s2 = 0.0;
      for (int j : groups[g]) s2 += b(j) * b(j);
      f += lam2 * w(g) * std::sqrt(s2);
    }
    return f;
  };
  auto newton_attempt = [&]() -> bool {
    if constexpr (!is_dense_matrix_design<Design>::value) return false;
    else {
      std::vector<int> Sx;
      for (int j = 0; j < P; ++j) if (beta(j) != 0.0) Sx.push_back(j);
      const int k = (int)Sx.size();
      // A support at least as large as the rows makes the block of
      // Atil_S' Atil_S singular up to the group-norm curvature; skip it.
      if (k == 0 || k >= n) return false;
      diag_work(Work::sgl_newton_attempted);
      // Only the active block Atil_S' Atil_S is formed, O(n k^2); a full
      // P x P Gram per IRLS step made wide designs slower. Within one
      // frozen-weight window (GlmWindowGram) the block is gathered
      // from the window's Gram instead, once the support covers at least half
      // the columns (the full Gram then costs at most four blocks and serves
      // every later attempt of the window).
      MatrixXd AS(n, k);
      kernel_buffer(AS.size());
      for (int a = 0; a < k; ++a) AS.col(a) = Atil.col(Sx[a]);
      MatrixXd GSS(k, k);
      const bool use_wg = wg && wg->on && P <= kGlmWindowGramMaxP &&
                          (wg->valid || 2 * k >= P);
      if (use_wg) {
        if (!wg->valid) {
          wg->G = design_gram(Atil);
          wg->valid = true;
          diag_work(Work::glm_window_gram_built);
        } else {
          diag_work(Work::glm_window_gram_reused);
          if (glm_window_gram_check()) {   // a missed invalidation shows here
            const MatrixXd G0 = design_gram(Atil);
            if ((G0 - wg->G).cwiseAbs().maxCoeff() > 1e-10 * (1.0 + G0.cwiseAbs().maxCoeff()))
              diag_work(Work::glm_window_gram_check_failed);
          }
        }
        for (int a = 0; a < k; ++a)
          for (int b2 = 0; b2 < k; ++b2) GSS(b2, a) = wg->G(Sx[b2], Sx[a]);
      } else {
        GSS.setZero();
        add_gram(GSS, AS.transpose());
        GSS.triangularView<Eigen::StrictlyUpper>() = GSS.transpose();
      }
      std::vector<double> gnorm(ng, 0.0);
      for (int g = 0; g < ng; ++g) {
        double s2 = 0.0;
        for (int j : groups[g]) s2 += beta(j) * beta(j);
        gnorm[g] = std::sqrt(s2);
      }
      bool moved = false;
      for (int it = 0; it < 5; ++it) {
        const VectorXd& r = residual.value();
        VectorXd grad(k);
        MatrixXd H(k, k);
        for (int a = 0; a < k; ++a) {
          const int j = Sx[a];
          for (int b2 = 0; b2 < k; ++b2) H(b2, a) = GSS(b2, a);
          grad(a) = -residual.dot(j) + lam1 * (beta(j) > 0.0 ? 1.0 : -1.0)
                    + lam2 * w(gid(j)) * beta(j) / gnorm[gid(j)];
        }
        for (int a = 0; a < k; ++a) {
          const int ga = gid(Sx[a]);
          const double c = lam2 * w(ga) / gnorm[ga];
          for (int b2 = 0; b2 < k; ++b2) {
            if (gid(Sx[b2]) != ga) continue;
            H(b2, a) += (a == b2 ? c : 0.0) - c * beta(Sx[a]) * beta(Sx[b2]) / (gnorm[ga] * gnorm[ga]);
          }
        }
        Eigen::LLT<MatrixXd> llt;
        kernel_factorize(llt,H);
        if (llt.info() != Eigen::Success) break;
        const VectorXd d = llt.solve(-grad);
        if (!d.allFinite()) break;
        const double slope = grad.dot(d);
        if (!(slope < 0.0)) break;
        double amax = 1.0; int hit = -1;
        for (int a = 0; a < k; ++a) {
          const double b0 = beta(Sx[a]);
          if (lam1 > 0.0 && b0 * d(a) < 0.0) { const double at = -b0 / d(a); if (at < amax) { amax = at; hit = a; } }
        }
        const VectorXd q = AS * d;
        const double f0 = objective_at(beta, r);
        double alpha = amax; bool acc = false;
        VectorXd bt = beta, rt;
        for (int ls = 0; ls < 30; ++ls) {
          bt = beta;
          for (int a = 0; a < k; ++a) bt(Sx[a]) += alpha * d(a);
          if (alpha == amax && hit >= 0) bt(Sx[hit]) = 0.0;
          rt = r - alpha * q;
          if (alpha == amax && hit >= 0) rt.noalias() -= Atil.col(Sx[hit]) * (0.0 - (beta(Sx[hit]) + alpha * d(hit)));
          const double f1 = objective_at(bt, rt);
          if (std::isfinite(f1) && f1 <= f0 + 1e-4 * alpha * slope) { acc = true; break; }
          alpha *= 0.5;
        }
        if (!acc) break;
        beta = bt;
        residual.reset(rt);
        moved = true;
        // Group norms and the support for the next step (a zeroed coordinate
        // leaves S; a group whose norm reaches zero ends the attempt).
        bool group_zero = false;
        for (int g = 0; g < ng; ++g) {
          double s2 = 0.0;
          for (int j : groups[g]) s2 += beta(j) * beta(j);
          if (gnorm[g] > 0.0 && s2 == 0.0) group_zero = true;
          gnorm[g] = std::sqrt(s2);
        }
        if (group_zero || hit >= 0) break;
        if (std::abs(alpha * d.lpNorm<Eigen::Infinity>()) <= move_tol) break;
      }
      if (moved) {
        diag_work(Work::sgl_newton_accepted);
        for (int g = 0; g < ng; ++g) active[g] = grp_nonzero(g);
      }
      return moved;
    }
  };

  int sweeps = 0;
  while (sweeps < max_sweeps) {
    // (1) Active-group cycling over the CURRENT nonzero groups until stable.
    for (;;) {
      ++sweeps; diag_work(Work::cd_sweeps); diag_algorithm(Algorithm::block_cd);
      if (prof) glm_prof().cd_sweeps++;
      double maxmove = 0.0;
      const int m = (int)aset.size();
      pattern_changes = 0;
      for (int t = 0; t < m; ++t) {
        const int g = aset[t];
        if (active[g]) maxmove = std::max(maxmove, update_group(g));
      }
      if (maxmove <= move_tol || sweeps >= max_sweeps) break;
      if (newton_on) {
        stable = pattern_changes ? 0 : stable + 1;
        ++since_newton;
        int ns = 0;
        for (int j = 0; j < P; ++j) ns += beta(j) != 0.0;
        // An attempt costs about |S|^3 / 3 (factor) against n |S| per sweep.
        const double ratio = (double)ns * ns / (3.0 * std::max(1, n));
        const int interval = backoff * (int)std::max(5.0, std::ceil(ratio));
        if (ns > 0 && stable >= 2 && since_newton >= interval) {
          since_newton = 0;
          if (!newton_attempt()) backoff = std::min(backoff * 2, 1 << 10);
        }
      }
    }

    // (2) Full group-violator sweep. For every inactive group, test the SGL group
    //     KKT admission rule: g enters iff ||soft(Atil_g^T res, lam1)||_2 >
    //     lam2 w_g (the block survives the L1-then-block-soft step). The group
    //     gradient Atil_g^T res is formed per candidate group (O(n*|g|)); a full
    //     pass over inactive groups is O(np). Then update any admitted group.
    ++sweeps; diag_work(Work::cd_sweeps); diag_algorithm(Algorithm::block_cd);
    if (prof) { glm_prof().cd_sweeps++; glm_prof().cd_full_sweeps++; }
    bool admitted = false;
    for (int g = 0; g < ng; ++g) {
      if (active[g]) continue;
      const std::vector<int>& gc = groups[g];
      const int kg = (int)gc.size();
      if (kg == 0) continue;
      VectorXd gg(kg);
      for (int t = 0; t < kg; ++t) gg(t) = residual.dot(oc(gc[t]));
      const double sn = soft_threshold(gg, lam1).norm();
      if (sn <= lam2 * w(g)) continue;       // group KKT-satisfied: stays out
      update_group(g);
      if (active[g]) admitted = true;
    }

    if (admitted) continue;            // re-cycle the (now larger) active set

    // (3) Certifying full pass: re-cycle the active groups one more time so the
    //     active coefficients are tightened to move_tol (improves the direction
    //     handed to the outer prox-Newton loop), and re-confirm no inactive group
    //     violates. With no admission AND the active moves below move_tol the
    //     subproblem is solved to the forcing tol.
    double maxmove = 0.0;
    const int m = (int)aset.size();
    ++sweeps; diag_work(Work::cd_sweeps); diag_algorithm(Algorithm::block_cd);
    if (prof) glm_prof().cd_sweeps++;
    for (int t = 0; t < m; ++t) {
      const int g = aset[t];
      if (active[g]) maxmove = std::max(maxmove, update_group(g));
    }
    if (!admitted && maxmove <= move_tol) break;
  }

  SglResult res_out;
  res_out.beta = beta;
  res_out.y = VectorXd::Zero(n);
  res_out.sigma = sigma;
  res_out.kkt = sgl_kkt();
  res_out.outer = sweeps;
  return res_out;
}

}  // namespace sparsenal

#endif  // SPARSENAL_GLM_SGL_CD_INNER_H
