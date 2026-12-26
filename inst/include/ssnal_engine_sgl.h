#ifndef SSNAL_ENGINE_SGL_H
#define SSNAL_ENGINE_SGL_H
// Dedicated SSNAL engine for the GAUSSIAN sparse group lasso (SGL):
//
//   min_x  1/2 ||A x - b||^2 + lam1 ||x||_1 + lam2 sum_g w_g ||x_g||_2
//
// over groups that PARTITION {0,...,p-1}. lam1 = alpha*lambda, lam2 = (1-alpha)*lambda.
//
// A dedicated engine (separate from the lasso/genlasso engines) is REQUIRED: the
// lasso engine's inner Newton step selects ACTIVE COLUMNS with an identity
// active-set Jacobian, but SGL's active-GROUP Jacobian is the dense block
// (I - Sigma_g) (paper_3 eq 12/30), so the Newton matrix is the dense-block
// I + sigma A M A^T with M block-diagonal -- not a column selection.
//
// Structure mirrors ssnal_engine_genlasso.h: two-level inexact ALM (Algorithm 1),
// inner semismooth Newton (Algorithm 2) with a dense Cholesky on the n x n matrix
// I + sigma A M A^T assembled via the second-order-sparsity formula (eq 30), an
// Armijo line search, a SCALE-AWARE (relative) outer KKT stop, the sigma-doubling
// schedule, and path warm-starts of (x, y, sigma) across lambda.
//
// References (paper_3_group.pdf):
//   eq (26)  psi(y) = <b,y> + 1/2||y||^2 + p*(Prox..) + sigma/2 ||Prox_p(...)||^2
//   eq (27)  grad psi(y) = b + y - sigma A Prox_p(sigma^{-1} x~ - A^T y)
//   eq (29)  Newton system (I + sigma A M A^T) d = -grad psi(y)
//   eq (30)  A M A^T = sum_{l in Xi_>} (1 - lam2 w_l/||v_l||) A_l A_l^T
//                                     + (lam2 w_l/||v_l||^3) (A_l s_l)(A_l s_l)^T
//            with Xi_l = {j in group l : v_j != 0}, A_l = A columns at Xi_l,
//            s_l = v restricted to Xi_l, and v = soft(u, lam1), u = sigma^{-1}x~ - A^T y.
//   eq (23)  primal update x = sigma Prox_p(sigma^{-1} x~ - A^T y).

#include "sparsenal_types.h"
#include "sparse_design.h"
#include "penalty_sgl.h"
#include <Eigen/Cholesky>
#include <vector>
#include <limits>
#include <algorithm>
#include <cmath>

namespace sparsenal {

using Eigen::VectorXi;

struct SglResult { VectorXd beta; VectorXd y; double sigma; double kkt; int outer; };

// Solve one SGL problem for fixed (lam1, lam2). Warm starts: primal x, dual y, sigma.
// gid: length-p 0-based group ids; w: length-ngroups weights; groups: precomputed
// group -> coord index lists (sgl_group_index). Inner SSN works in the dual y in R^n.
template <typename Design>
SglResult ssnal_sgl_solve_one_impl(
    const Design& A, const VectorXd& b,
    const VectorXi& gid, const VectorXd& w,
    const std::vector<std::vector<int>>& groups,
    double lam1, double lam2,
    VectorXd x,                 // warm primal (length P); cold = 0
    VectorXd y,                 // warm dual   (length n); cold = 0
    double sigma, double tol, int max_outer, int max_inner,
    double sigma_max,
    const MatrixXd* Gram,    // optional precomputed A^T A (p_orig x p_orig)
    const VectorXi* colmap) {
  diag_algorithm(Algorithm::sgl_ssnal);  // optional expanded->physical column map (length P)
  const int n = A.rows();
  // Logical (expanded) column count: P == colmap->size() under the overlap
  // reduction, else A.cols() (default-null => byte-identical to the non-overlap
  // path). ALL logical lengths (primal x, prox output, gid, active-set indexing)
  // use P; A.cols()/A.rows() stay the PHYSICAL design dimensions.
  const int P = colmap ? (int)colmap->size() : (int)A.cols();
  const int ng = (int)w.size();

  // Resolve a logical (expanded/active) column index to its physical column.
  auto oc = [&](int k) -> int { return colmap ? (*colmap)(k) : k; };
  // Expand a physical p_orig-vector to a logical P-vector by column replication.
  auto expand = [&](const VectorXd& phys) -> VectorXd {
    if (!colmap) return phys;
    VectorXd e(P);
    for (int c = 0; c < P; ++c) e(c) = phys(oc(c));
    return e;
  };
  // Scatter (S) a logical P-vector to the physical p_orig space: accumulate each
  // latent copy onto its original column. X~ gamma = A (S gamma), so any
  // full product A * <logical> must scatter first.
  auto scatter = [&](const VectorXd& logical) -> VectorXd {
    if (!colmap) return logical;
    VectorXd s = VectorXd::Zero(A.cols());
    for (int c = 0; c < P; ++c) s(oc(c)) += logical(c);
    return s;
  };

  // Scale-aware (relative) outer-stop normalizer (lambda-independent within a
  // solve): 1 + ||x||_inf + ||A^T b||_inf, matching the lasso/genlasso KKT.
  // Expanded to the logical P space so the active-set/prox arithmetic is over
  // the latent groups.
  const VectorXd Atb = expand(A.transpose() * b);
  const double Atb_scale = Atb.cwiseAbs().maxCoeff();

  // Line-search surrogate for the dual-ALM inner Newton. The minimized dual
  // objective psi(y) has gradient grad psi(y) = b + y - sigma A Prox_p(u),
  // u = sigma^{-1} x~ - A^T y (eq 27). The Armijo test uses gd = <grad, d>, so
  // the surrogate MUST have exactly this gradient for the sufficient-decrease
  // test to be meaningful. The correct y-dependent form (matching the genlasso
  // engine's Lval = 1/2||y||^2 + <b,y> + sigma/2 ||soft(q)||^2) is
  //   psi_val(y) = 1/2||y||^2 + <b,y> + sigma/2 ||Prox_p(u)||^2,
  // because d/du [ 1/2 ||Prox_p(u)||^2 ] = Prox_p(u) for the prox of any closed
  // convex p (verified by finite difference), giving
  //   d/dy psi_val = y + b - sigma A Prox_p(u) = grad psi  exactly.
  // The previous form sigma/2 (||u||^2 - ||u-Prox_p||^2) did NOT have this
  // gradient: its directional derivative had the wrong sign/scale, so Armijo
  // backtracked to step ~ 0 on a genuine descent direction and the inner loop
  // stalled (burning max_inner steps and never tripping the outer KKT stop).
  auto psi_val = [&](const VectorXd& yy) -> double {
    VectorXd u  = x / sigma - expand(A.transpose() * yy);
    VectorXd pu = sgl_prox(u, gid, w, lam1, lam2);          // Prox_p(u)
    return 0.5 * yy.squaredNorm() + b.dot(yy) + 0.5 * sigma * pu.squaredNorm();
  };

  double kkt = std::numeric_limits<double>::infinity();
  int k = 0;
  for (k = 1; k <= max_outer; ++k) {
    diag_work(Work::ssnal_outer);
    // ---- inner semismooth Newton on psi(y) ----
    for (int it = 0; it < max_inner; ++it) {
      diag_work(Work::newton_inner);
      VectorXd grad;
      VectorXd v;
      VectorXd nrm2;
      {
        VectorXd u  = x / sigma - expand(A.transpose() * y); // u = sigma^{-1} x~ - A^T y
        VectorXd pu = sgl_prox(u, gid, w, lam1, lam2);      // Prox_p(u)
        grad = b + y - sigma * (A * scatter(pu));           // grad psi (eq 27)

        double gnorm = grad.norm();
        double inner_tol = std::min(1e-3, std::max(1e-12, 0.1 * kkt));
        if (gnorm < inner_tol) break;

        // v = soft(u, lam1) (post-L1 vector). Active groups: ||v_g|| > lam2 w_g.
        v = soft_threshold(u, lam1);
        // per-group squared norm of v
        nrm2 = VectorXd::Zero(ng);
        for (int j = 0; j < P; ++j) nrm2(gid(j)) += v(j) * v(j);
      }

      // Pre-scan the active groups to collect, for each active group l with
      // ||v_l|| > thr_l = lam2 w_l, its active L1 coords Xi_l = {j in l : v_j != 0}
      // and coefficients c1 = 1 - thr_l/||v_l||, c2 = thr_l/||v_l||^3. The eq (30)
      // operator sigma A M A^T = sum_l [ sigma c1 A_l A_l^T + sigma c2 (A_l s_l)(A_l s_l)^T ].
      // This factors as D D^T with D = [B | C]:
      //   block B_l = sqrt(sigma c1) A_l   (n x |Xi_l| columns)
      //   col   c_l = sqrt(sigma c2) (A_l s_l)   (n x 1)
      // giving r = sum_l |Xi_l| active params and r2 = #active groups, so D has
      // r + r2 columns. The Newton matrix is H = I + D D^T.
      struct ActGrp { std::vector<int> xi; VectorXd sl; double c1; double c2; };
      std::vector<ActGrp> act;
      int active_r = 0, active_r2 = 0;                       // active params (r) / groups (r2)
      {
      for (int g = 0; g < ng; ++g) {
        double nv = std::sqrt(nrm2(g));
        double thr = lam2 * w(g);
        if (!(nv > thr)) continue;                          // inactive group: M block = 0
        // collect active L1 coords within the group (v_j != 0)
        const std::vector<int>& gcoords = groups[g];
        std::vector<int> xi; xi.reserve(gcoords.size());
        for (int j : gcoords) if (v(j) != 0.0) xi.push_back(j);
        const int kxi = (int)xi.size();
        if (kxi == 0) continue;
        ++active_r2; active_r += kxi;                        // this group is active
        ActGrp ag;
        ag.c1 = 1.0 - thr / nv;
        ag.c2 = thr / (nv * nv * nv);
        ag.sl.resize(kxi);
        for (int c = 0; c < kxi; ++c) ag.sl(c) = v(xi[c]);
        ag.xi = std::move(xi);
        act.push_back(std::move(ag));
      }
      }  // end t_assemble (pre-scan)
      const int rcols = active_r + active_r2;                // # columns of D (r + r2)

      // Choose SMW (Woodbury) when r + r2 < n (tall n>>p, small active set);
      // dense n x n Cholesky otherwise (wide / large active set). Both produce the
      // SAME Newton direction d (SMW is exact).
      const bool use_smw = (rcols > 0) && ((double)rcols <= 0.7 * (double)n);

      VectorXd d;
      {
      KernelFrame profile(rcols==0 ? Kernel::sgl_empty_system : Kernel::sgl_system);
      if (rcols==0) {
        diag_work(Work::sgl_identity_system);
        d=-grad; // M=0, so H=I exactly. No observation-sized allocation.
      } else if (use_smw) {
        // Woodbury: (I + D D^T) d = -grad  =>  d = rhs - D (I + D^T D)^{-1} (D^T rhs),
        // rhs = -grad, with D = [B | C] (n x rcols), G2 = I + D^T D (rcols x rcols SPD).
        //
        // D = A_act R where A_act = columns of A at the union of active L1 coords
        // (n x r), and R (r x rcols) sparsely mixes them: each B-column (group g,
        // coord i) = sqrt(sigma c1_g) A_i; each C-column (group g) =
        // sqrt(sigma c2_g) sum_{i in Xi_g} s_g(i) A_i. Hence
        //   G2 = I + R^T (A_act^T A_act) R = I + R^T G_act R,
        // and G_act is the r x r principal submatrix of the precomputed Gram
        // A^T A. Assembling G2 from Gram lookups is O(r^2 rcols) and INDEPENDENT
        // of n -- vs O(n rcols^2) for the explicit D^T D, the dominant cost on
        // tall problems (~68% of solve time). The Woodbury matvecs D^T rhs and
        // D t stay O(n r) (cheap) and reuse A_act. Algebraically identical to
        // D^T D (verified max|Δβ| <= 1e-9 on the A/B). Falls back to the explicit
        // D^T D when no Gram is supplied (sieve / GLM callers with a varying A).
        if (Gram != nullptr) {
          // ---- collect the active L1 coord list and per-group slices ----
          // acoord: concatenated active coords; gslc[g] = [start,len) into acoord.
          std::vector<int> acoord; acoord.reserve(active_r);
          std::vector<std::pair<int,int>> gslc; gslc.reserve(act.size());
          for (const ActGrp& ag : act) {
            gslc.emplace_back((int)acoord.size(), (int)ag.xi.size());
            for (int j : ag.xi) acoord.push_back(j);
          }
          const int r = active_r;
          // ---- D^T rhs and D coefficients via A_act^T rhs (O(n r)) ----
          VectorXd rhs = -grad;
          VectorXd Aar(r);                                   // A_act^T rhs
          for (int c = 0; c < r; ++c) Aar(c) = A.col(oc(acoord[c])).dot(rhs);
          // R^T (A_act^T rhs) = D^T rhs  (length rcols)
          VectorXd Dtr(rcols);
          { int col = 0; int gi = 0;
            for (const ActGrp& ag : act) {                   // B-columns
              const int st = gslc[gi].first, kxi = gslc[gi].second; ++gi;
              const double sB = (ag.c1 != 0.0) ? std::sqrt(sigma * ag.c1) : 0.0;
              for (int c = 0; c < kxi; ++c) Dtr(col++) = sB * Aar(st + c);
            }
            gi = 0;
            for (const ActGrp& ag : act) {                   // C-columns
              const int st = gslc[gi].first, kxi = gslc[gi].second; ++gi;
              const double sC = std::sqrt(sigma * ag.c2);
              double acc = 0.0;
              for (int c = 0; c < kxi; ++c) acc += ag.sl(c) * Aar(st + c);
              Dtr(col++) = sC * acc;
            }
          }
          // ---- G2 = I + R^T G_act R  (Gram-block lookups, O(r^2 rcols)) ----
          // First G_act R (r x rcols): for each D-column, G_act times its R-column.
          // R-column of a B-column (g,i): sB e_{pos(i)}. R-column of a C-column g:
          // sum_i sC s_g(i) e_{pos(i)}. So (G_act R)[:,col] is a scaled Gram row
          // combination. Build GR (r x rcols) then G2 = R^T (GR).
          MatrixXd GR(r, rcols);
          { int col = 0; int gi = 0;
            for (const ActGrp& ag : act) {                   // B-columns
              const int st = gslc[gi].first, kxi = gslc[gi].second; ++gi;
              const double sB = (ag.c1 != 0.0) ? std::sqrt(sigma * ag.c1) : 0.0;
              for (int c = 0; c < kxi; ++c) {
                const int jc = oc(acoord[st + c]);
                for (int rr = 0; rr < r; ++rr) GR(rr, col) = sB * (*Gram)(oc(acoord[rr]), jc);
                ++col;
              }
            }
            gi = 0;
            for (const ActGrp& ag : act) {                   // C-columns
              const int st = gslc[gi].first, kxi = gslc[gi].second; ++gi;
              const double sC = std::sqrt(sigma * ag.c2);
              for (int rr = 0; rr < r; ++rr) {
                double acc = 0.0;
                for (int c = 0; c < kxi; ++c)
                  acc += ag.sl(c) * (*Gram)(oc(acoord[rr]), oc(acoord[st + c]));
                GR(rr, col) = sC * acc;
              }
              ++col;
            }
          }
          // G2[a,b] = (R-column a)^T (GR[:,b]); R-columns are sparse as above.
          MatrixXd G2 = MatrixXd::Zero(rcols, rcols);
          { int col = 0; int gi = 0;
            for (const ActGrp& ag : act) {                   // rows from B-columns
              const int st = gslc[gi].first, kxi = gslc[gi].second; ++gi;
              const double sB = (ag.c1 != 0.0) ? std::sqrt(sigma * ag.c1) : 0.0;
              for (int c = 0; c < kxi; ++c) {
                const int rpos = st + c;
                for (int bcol = 0; bcol < rcols; ++bcol) G2(col, bcol) = sB * GR(rpos, bcol);
                ++col;
              }
            }
            gi = 0;
            for (const ActGrp& ag : act) {                   // rows from C-columns
              const int st = gslc[gi].first, kxi = gslc[gi].second; ++gi;
              const double sC = std::sqrt(sigma * ag.c2);
              for (int bcol = 0; bcol < rcols; ++bcol) {
                double acc = 0.0;
                for (int c = 0; c < kxi; ++c) acc += ag.sl(c) * GR(st + c, bcol);
                G2(col, bcol) = sC * acc;
              }
              ++col;
            }
          }
          G2.diagonal().array() += 1.0;
          Eigen::LLT<MatrixXd> llt;
          kernel_factorize(llt,G2);
          if (llt.info() != Eigen::Success) {
            double eps = 1e-10 * std::max(1.0, G2.diagonal().maxCoeff());
            for (int t = 0; t < 5 && llt.info() != Eigen::Success; ++t) {
              MatrixXd G3 = G2; G3.diagonal().array() += eps;
              kernel_factorize(llt,G3); eps *= 10.0;
            }
          }
          VectorXd t = llt.solve(Dtr);                       // (I + D^T D)^{-1} D^T rhs
          // d = rhs - D t = rhs - A_act (R t). Build R t (length r) then A_act (R t).
          VectorXd Rt = VectorXd::Zero(r);
          { int col = 0; int gi = 0;
            for (const ActGrp& ag : act) {                   // B-columns
              const int st = gslc[gi].first, kxi = gslc[gi].second; ++gi;
              const double sB = (ag.c1 != 0.0) ? std::sqrt(sigma * ag.c1) : 0.0;
              for (int c = 0; c < kxi; ++c) Rt(st + c) += sB * t(col++);
            }
            gi = 0;
            for (const ActGrp& ag : act) {                   // C-columns
              const int st = gslc[gi].first, kxi = gslc[gi].second; ++gi;
              const double sC = std::sqrt(sigma * ag.c2);
              const double tc = t(col++);
              for (int c = 0; c < kxi; ++c) Rt(st + c) += sC * ag.sl(c) * tc;
            }
          }
          VectorXd ARt = VectorXd::Zero(n);
          for (int c = 0; c < r; ++c) ARt.noalias() += Rt(c) * A.col(oc(acoord[c]));
          d = rhs - ARt;
        } else {
          // No Gram: explicit D^T D fallback (sieve / GLM reduced solves).
          MatrixXd D(n, rcols);
          kernel_buffer(D.size());
          {
          int col = 0;
          for (const ActGrp& ag : act) {
            const int kxi = (int)ag.xi.size();
            if (ag.c1 != 0.0) {                               // B_l = sqrt(sigma c1) A_l
              double sB = std::sqrt(sigma * ag.c1);
              for (int c = 0; c < kxi; ++c) D.col(col++) = sB * A.col(oc(ag.xi[c]));
            } else {                                          // c1 == 0: B_l columns are 0
              for (int c = 0; c < kxi; ++c) D.col(col++).setZero();
            }
          }
          for (const ActGrp& ag : act) {                      // c_l = sqrt(sigma c2) (A_l s_l)
            const int kxi = (int)ag.xi.size();
            VectorXd Als = VectorXd::Zero(n);
            for (int c = 0; c < kxi; ++c) Als.noalias() += ag.sl(c) * A.col(oc(ag.xi[c]));
            D.col(col++) = std::sqrt(sigma * ag.c2) * Als;
          }
          }  // end D build
          MatrixXd G2 = D.transpose() * D;
          G2.diagonal().array() += 1.0;
          Eigen::LLT<MatrixXd> llt;
          kernel_factorize(llt,G2);
          if (llt.info() != Eigen::Success) {
            double eps = 1e-10 * std::max(1.0, G2.diagonal().maxCoeff());
            for (int t = 0; t < 5 && llt.info() != Eigen::Success; ++t) {
              MatrixXd G3 = G2; G3.diagonal().array() += eps;
              kernel_factorize(llt,G3); eps *= 10.0;
            }
          }
          VectorXd rhs = -grad;
          VectorXd t   = llt.solve(D.transpose() * rhs);
          d = rhs - D * t;
        }
      } else {
        // ---- Dense / wide Newton solve of H d = -grad, H = I + sigma A M A^T.
        // Two routes producing the SAME direction d:
        //   (CG)    matrix-free preconditioned CG -- NEVER forms the n x n H.
        //           The matvec H v = v + sigma A (M (A^T v)) factors the eq (30)
        //           operator: t = A_act^T v (O(n r)); Mt = per-group active-group
        //           Jacobian scaling (O(r)); H v = v + sigma A_act Mt (O(n r)).
        //           This is O(n r) per CG iter vs O(n^2 r) to ASSEMBLE H, the
        //           ~62-80% wide-solve bottleneck. Mirrors the genlasso
        //           CG-stale path: cheap (diagonal) preconditioner, CG-to-tol,
        //           iteration cap + dense-assembly fall-back on non-convergence
        //           (exactness guard). Diagonal precond here (vs genlasso's
        //           stale factor) because H changes structurally every inner
        //           step (active groups move), so a stale factor rarely applies;
        //           the diagonal 1 + sigma diag(A M A^T) is rebuilt each step in
        //           O(n r) -- same order as one matvec -- and converges in few iters.
        //   (DIRECT) the original assemble-then-Cholesky, used for TINY n (where
        //           assembly is cheap and CG overhead/iteration is not worth it)
        //           and as the CG non-convergence fall-back.
        //
        // Flat active-coord list shared by both routes' matvec/diag/assembly:
        //   acoord = concatenated active L1 coords; gslc[g] = [start,len) slice.
        std::vector<int> acoord; acoord.reserve(active_r);
        std::vector<std::pair<int,int>> gslc; gslc.reserve(act.size());
        for (const ActGrp& ag : act) {
          gslc.emplace_back((int)acoord.size(), (int)ag.xi.size());
          for (int j : ag.xi) acoord.push_back(j);
        }
        const int r = active_r;

        // CG gate: use CG only for large n (where O(n^2 r) assembly dominates
        // O(n r) matvecs). For tiny n the dense Cholesky is cheaper; keep DIRECT.
        const int SGL_CG_NMIN = 150;
        const bool use_cg = (n >= SGL_CG_NMIN) && (r > 0);

        bool cg_ok = false;
        if (use_cg) {
          // Matrix-free matvec  H v = v + sigma * A_act * (M * (A_act^T v)).
          auto Hmul = [&](const VectorXd& vv) -> VectorXd {
            // t = A_act^T v   (length r, over active coords)
            VectorXd t(r);
            for (int c = 0; c < r; ++c) t(c) = A.col(oc(acoord[c])).dot(vv);
            // Mt = block-diagonal active-group Jacobian applied to t:
            //   (M t)_Xig = c1_g t_Xig + c2_g s_g (s_g^T t_Xig)
            VectorXd Mt(r);
            { int gi = 0;
              for (const ActGrp& ag : act) {
                const int st = gslc[gi].first, kxi = gslc[gi].second; ++gi;
                double sdot = 0.0;
                for (int c = 0; c < kxi; ++c) sdot += ag.sl(c) * t(st + c);
                const double c2s = ag.c2 * sdot;
                for (int c = 0; c < kxi; ++c)
                  Mt(st + c) = ag.c1 * t(st + c) + c2s * ag.sl(c);
              }
            }
            // H v = v + sigma * A_act * Mt
            VectorXd out = vv;
            for (int c = 0; c < r; ++c) out.noalias() += (sigma * Mt(c)) * A.col(oc(acoord[c]));
            return out;
          };

          // Jacobi preconditioner: diag(H)_i = 1 + sigma * diag(A M A^T)_i, with
          //   diag(A M A^T)_i = sum_g [ c1_g sum_{c in Xi_g} A_{i,c}^2
          //                            + c2_g ( sum_c s_g(c) A_{i,c} )^2 ].
          // O(n r) to form -- same order as one matvec.
          VectorXd Mdiag = VectorXd::Ones(n);
          { int gi = 0;
            for (const ActGrp& ag : act) {
              const int st = gslc[gi].first, kxi = gslc[gi].second; ++gi;
              VectorXd Als = VectorXd::Zero(n);                 // A_g s_g
              for (int c = 0; c < kxi; ++c) {
                const auto col = A.col(oc(acoord[st + c]));
                if (ag.c1 != 0.0) Mdiag.noalias() += (sigma * ag.c1) * col.cwiseAbs2();
                Als.noalias() += ag.sl(c) * col;
              }
              Mdiag.noalias() += (sigma * ag.c2) * Als.cwiseAbs2();
            }
          }
          VectorXd Minv = Mdiag.cwiseInverse();

          // Preconditioned CG for H d = rhs (rhs = -grad). SPD, so standard CG.
          // Tol coupled to grad scale (mirrors genlasso cg_tol ~ rhs.norm()).
          const VectorXd rhs = -grad;
          const double cg_tol = 1e-10 * (1.0 + rhs.norm());
          const int cg_cap = std::min(2 * n, 500);
          VectorXd xcg = VectorXd::Zero(n);
          VectorXd rcg = rhs;                                   // r = rhs - H xcg, xcg=0
          VectorXd zcg = Minv.cwiseProduct(rcg);
          VectorXd pcg = zcg;
          double rz = rcg.dot(zcg);
          for (int it2 = 0; it2 < cg_cap; ++it2) {
            diag_work(Work::cg_iterations);
            VectorXd Hp = Hmul(pcg);
            double pHp = pcg.dot(Hp);
            if (!(pHp > 0.0)) break;                            // breakdown -> fallback
            double alpha = rz / pHp;
            xcg.noalias() += alpha * pcg;
            rcg.noalias() -= alpha * Hp;
            if (rcg.norm() <= cg_tol) { cg_ok = true; break; }
            zcg = Minv.cwiseProduct(rcg);
            double rz_new = rcg.dot(zcg);
            pcg = zcg + (rz_new / rz) * pcg;
            rz = rz_new;
          }
          if (cg_ok) { d = xcg; }
        }

        if (!cg_ok) {
          // DIRECT: assemble H = I + sigma A M A^T via eq (30) and Cholesky-solve.
          // (tiny-n route AND CG non-convergence fall-back: exactness guard.)
          MatrixXd H = MatrixXd::Zero(n, n);
          {
          for (const ActGrp& ag : act) {
            const int kxi = (int)ag.xi.size();
            MatrixXd Al(n, kxi);
            for (int c = 0; c < kxi; ++c) Al.col(c) = A.col(oc(ag.xi[c]));
            if (ag.c1 != 0.0) H.noalias() += ag.c1 * (Al * Al.transpose());   // A_l A_l^T
            VectorXd Als = Al * ag.sl;                        // A_l s_l (length n)
            H.noalias() += ag.c2 * (Als * Als.transpose());   // rank-1
          }
          H *= sigma;
          H.diagonal().array() += 1.0;                        // I + sigma A M A^T
          }  // end H build

          // d = -H^{-1} grad (dense Cholesky; H is SPD: I + sigma * PSD).
          Eigen::LLT<MatrixXd> llt;
          kernel_factorize(llt,H);
          if (llt.info() != Eigen::Success) {
            // ridge bump on the rare non-PD (numerical) case, then refactor.
            double eps = 1e-10 * std::max(1.0, H.diagonal().maxCoeff());
            for (int t = 0; t < 5 && llt.info() != Eigen::Success; ++t) {
              MatrixXd H2 = H; H2.diagonal().array() += eps;
              kernel_factorize(llt,H2); eps *= 10.0;
            }
          }
          d = llt.solve(-grad);
        }
      }

      } // Newton-system profile scope
      // Armijo line search: psi(y + step d) <= psi(y) + mu*step*<grad, d>.
      {
      const double mu = 1e-4;
      double gd = grad.dot(d);
      double psi0 = psi_val(y);
      double step = 1.0;
      VectorXd ynew = y + step * d;
      bool diagnostic_accepted = false;
      for (int ls = 0; ls < 40; ++ls) {
        if (psi_val(ynew) <= psi0 + mu * step * gd) { diagnostic_accepted=true; break; }
        step *= 0.5;
        if (step < 1e-12) break;
        ynew = y + step * d;
      }
      if (!diagnostic_accepted) diag_work(Work::line_search_exhausted);
      y = ynew;
      }  // end t_ls
    }

    // ---- ALM primal update (eq 23) + relative-KKT outer stop ----
    VectorXd u   = x / sigma - expand(A.transpose() * y);
    VectorXd pu  = sgl_prox(u, gid, w, lam1, lam2);
    VectorXd xnew = sigma * pu;                              // x^{k+1} = sigma Prox_p(u)

    // Fixed-point KKT residual: at optimum xnew = Prox_p(xnew - A^T(A xnew - b)).
    // xnew is logical-P; X~ xnew = A (S xnew), and the gradient expands back.
    VectorXd resid = A * scatter(xnew) - b;
    VectorXd g     = expand(A.transpose() * resid);
    VectorXd fp    = sgl_prox(xnew - g, gid, w, lam1, lam2);
    double kkt_abs = (xnew - fp).cwiseAbs().maxCoeff();
    double scale   = 1.0 + xnew.cwiseAbs().maxCoeff() + Atb_scale;
    kkt = kkt_abs / scale;

    x = xnew;
    if (kkt < tol) break;
    sigma = std::min(sigma * 2.0, sigma_max);
  }

  return SglResult{ x, y, sigma, kkt, k };
}

// Compiled once, in the file that defines SPARSENAL_DEFINE_ENGINES.
#define SPARSENAL_SSNAL_SGL_SOLVE_ONE(Design) \
  SglResult ssnal_sgl_solve_one_impl<Design> \
    ( const Design& A, const VectorXd& b, const VectorXi& gid, const VectorXd& w, const \
    std::vector<std::vector<int>>& groups, double lam1, double lam2, VectorXd x, VectorXd y, double sigma, \
    double tol, int max_outer, int max_inner, double sigma_max, const MatrixXd* Gram, const VectorXi* \
    colmap)
#ifdef SPARSENAL_DEFINE_ENGINES
template SPARSENAL_SSNAL_SGL_SOLVE_ONE(DenseDesignMap);
template SPARSENAL_SSNAL_SGL_SOLVE_ONE(SparseAffineDesign);
#else
extern template SPARSENAL_SSNAL_SGL_SOLVE_ONE(DenseDesignMap);
extern template SPARSENAL_SSNAL_SGL_SOLVE_ONE(SparseAffineDesign);
#endif
#undef SPARSENAL_SSNAL_SGL_SOLVE_ONE
template <typename Design>
inline SglResult ssnal_sgl_solve_one(
    const Design& A, const VectorXd& b,
    const VectorXi& gid, const VectorXd& w,
    const std::vector<std::vector<int>>& groups,
    double lam1, double lam2,
    VectorXd x,                 // warm primal (length P); cold = 0
    VectorXd y,                 // warm dual   (length n); cold = 0
    double sigma, double tol, int max_outer, int max_inner,
    double sigma_max = 1e6,
    const MatrixXd* Gram = nullptr,    // optional precomputed A^T A (p_orig x p_orig)
    const VectorXi* colmap = nullptr) {
  return ssnal_sgl_solve_one_impl(design_view(A), b, gid, w, groups, lam1, lam2, x, y, sigma, tol,
      max_outer, max_inner, sigma_max, Gram, colmap);
}

// Path over lambda (descending). lam1 = alpha*lambda, lam2 = (1-alpha)*lambda.
// Warm-starts (x, y, sigma) carry across lambda.
template <typename Design>
inline std::vector<SglResult> ssnal_sgl_solve_path(
    const Design& A, const VectorXd& b,
    const VectorXd& lambda, const VectorXi& gid, const VectorXd& w,
    double alpha, double sigma0, double tol, int max_outer, int max_inner,
    double sigma_max = 1e6,
    const VectorXi* colmap = nullptr,
    const VectorXd* x_init = nullptr) {
  const int n = A.rows();
  const int p = A.cols();                  // PHYSICAL columns (Gram dim / gate)
  // Logical (expanded) column count for primal/gid lengths.
  const int P = colmap ? (int)colmap->size() : p;
  const int ng = (int)w.size();
  std::vector<std::vector<int>> groups = sgl_group_index(gid, ng);

  std::vector<SglResult> out;
  out.reserve(lambda.size());

  // Precompute the Gram A^T A ONCE for the whole path. The inner Newton SMW
  // solve (the tall-problem bottleneck, ~87% of solve time) assembles
  // G2 = I + D^T D from Gram-block lookups instead of the O(n rcols^2) explicit
  // D^T D -- an n-independent assembly. The Gram is INVARIANT across all
  // lambdas / outer iters / inner steps (it is A^T A), so it is formed once and
  // shared. Only worth it when p is not much larger than n (the SMW path is
  // taken and the p x p Gram is affordable); for wide p >> n we skip it and the
  // engine falls back to the explicit D^T D (rcols there is large / dense path).
  MatrixXd Gram;
  const MatrixXd* Gptr = nullptr;
  if (p <= 2 * n && (!std::is_same<Design, SparseAffineDesign>::value || p <= 3000)) {                          // tall / square / mildly wide
    if constexpr (std::is_same<Design, SparseAffineDesign>::value)
      Gram = design_gram(A);
    else Gram.noalias() = A.transpose() * A;
    Gptr = &Gram;
  }

  // Warm-start the PRIMAL x across lambda; re-zero the dual y and reset sigma to
  // sigma0 each solve. Carrying a stale dual y (tied to a different lambda's
  // active set) together with a grown sigma stalls the inner Newton line search
  // (step -> 0, burning all inner/outer iters). This mirrors the genlasso wide
  // engine, which re-zeros y per call and only carries the primal across lambda.
  // x_init (optional, length P) seeds the first lambda's primal the same way;
  // null is the cold start, unchanged.
  VectorXd x = (x_init && x_init->size() == P) ? *x_init : VectorXd::Zero(P);
  for (int j = 0; j < lambda.size(); ++j) {
    DiagnosticPoint diagnostic_point(j);
    double lam1 = alpha * lambda(j);
    double lam2 = (1.0 - alpha) * lambda(j);
    VectorXd y = VectorXd::Zero(n);
    SglResult r = ssnal_sgl_solve_one(A, b, gid, w, groups, lam1, lam2,
                                      x, y, sigma0,
                                      tol, max_outer, max_inner, sigma_max,
                                      Gptr, colmap);
    out.push_back(r);
    x = r.beta;   // seed next lambda's primal
  }
  return out;
}

}  // namespace sparsenal
#endif  // SSNAL_ENGINE_SGL_H
