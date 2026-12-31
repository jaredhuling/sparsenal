#ifndef SSNAL_ENGINE_GENLASSO_H
#define SSNAL_ENGINE_GENLASSO_H
// Li, Sun and Toh (2018, doi:10.1137/16M1097572) develop SSNAL for the
// lasso. Their fused lasso paper (doi:10.1137/17M1136390, eqs. 1 and 2)
// uses successive differences. Here a separate constrained dual variable
// represents each row of an arbitrary D. See Mathematical details, Section 5.
#include "sparsenal_types.h"   // brings in Eigen typedefs (VectorXd, MatrixXd)
#include "glm_prof.h"          // PROF (env-gated; inert unless SSNAL_GLM_PROF set)
#include "genlasso_schur_operator.h"
#include "genlasso_forest.h"
#include "genlasso_coefficient.h"
#include "sparse_design.h"
#include "freeset_solve.h"     // SF1 shared sparse free-set Newton solver
#include "genlasso_graph_newton.h"
#include <functional>
#include "genlasso_edge_solver.h"  // edge block: edge (LLT) or saddle (LDLT) form
#include "path_stop.h"         // glmnet-parity dfmax/pmax/fdev/devmax path truncation
#include "genlasso_certificate.h"  // genlasso_kkt, genlasso_gap_term
#include <Eigen/SparseCore>
#include <Eigen/SparseCholesky>
#include <vector>
#include <limits>
#include <algorithm>

namespace sparsenal {

// Fixed pattern for [ H  C_F' ; C_F  -eps I ] when the free set F changes.
// Keep all eligible rows, with zero couplings and zero RHS on omitted rows.
// These isolated equations have solution zero. Only the symbolic analysis
// survives across iterations. H has a fixed pattern and only its diagonal
// changes during this solve.
class FixedSparseSaddle {
  using Sparse = Eigen::SparseMatrix<double>;
  Sparse K;
  LdltFillProbe ldlt;
  Eigen::VectorXi diagonal;
  std::vector<char> used;
  int first = 0;
  bool failed = false;

 public:
  bool solve(const Sparse& H, const Sparse& C, int offset,
             const std::vector<int>& free, const VectorXd& g,
             double eps, VectorXd& dz, const VectorXd* center = nullptr) {
    if (failed || !(eps > 0.0)) return false;
    const int p = H.rows(), m = C.rows() - offset;
    if (!K.rows()) {
      first = offset;
      std::vector<Eigen::Triplet<double>> entries;
      // Eigen and the residual check both read the lower triangle.
      entries.reserve(H.nonZeros() + C.nonZeros() + m);
      for (int j = 0; j < p; ++j) {
        for (Sparse::InnerIterator it(H,j); it; ++it)
          if (it.row() >= j) entries.emplace_back(it.row(),j,it.value());
        for (Sparse::InnerIterator it(C,j); it; ++it) {
          if (it.row() < first) continue;
          const int row = p + it.row() - first;
          entries.emplace_back(row,j,it.value());
        }
      }
      for (int i = 0; i < m; ++i) entries.emplace_back(p+i,p+i,-eps);
      K.resize(p+m,p+m);
      K.setFromTriplets(entries.begin(),entries.end());
      diagonal.resize(p+m);
      for (int j = 0; j < K.cols(); ++j)
        diagonal(j) = &K.coeffRef(j,j) - K.valuePtr();
      used.resize(m);
      KernelFrame frame(Kernel::symbolic_analysis);
      ldlt.analyzePattern(K);
      // A graph with many long-range edges can induce a dense factor.
      // Discard this route before numerical factorization in that case.
      if (ldlt.flops() > graph_pcg_flops_threshold() ||
          (center && ldlt.flops() > 256.0*(p+m))) {
        failed = true;
        return false;
      }
    }
    if (offset != first || K.cols() != p+m) return false;
    std::fill(used.begin(),used.end(),0);
    VectorXd rhs = VectorXd::Zero(p+m);
    for (int i = 0; i < (int)free.size(); ++i) {
      used[free[i]-first] = 1;
      rhs(p+free[i]-first) = -g(i);
    }
    for (int j = 0; j < p; ++j) {
      K.valuePtr()[diagonal(j)] = H.coeff(j,j);
      // Couplings are the trailing entries in each column, in the same
      // sorted order as C. Explicit zero entries retain the pattern.
      int pos = K.outerIndexPtr()[j+1];
      for (int k = C.outerIndexPtr()[j+1]-1; k >= C.outerIndexPtr()[j]; --k) {
        const int r = C.innerIndexPtr()[k]-first;
        if (r < 0) break;
        K.valuePtr()[--pos] = used[r] ? C.valuePtr()[k] : 0.0;
      }
    }
    for (int i = 0; i < m; ++i) K.valuePtr()[diagonal(p+i)] = -eps;
    {
      KernelFrame frame(Kernel::factorization);
      ldlt.factorize(K);
    }
    if (ldlt.info()!=Eigen::Success) { failed=true; return false; }
    KernelFrame frame(Kernel::linear_solve);
    // Profiling the intercept changes K by -a a', a = (u,0).
    // Apply the same rank-one correction to every refinement solve.
    VectorXd w;
    double delta = 1.0;
    if (center) {
      VectorXd a = VectorXd::Zero(p+m);
      a.head(p) = *center;
      w = ldlt.solve(a);
      delta -= center->dot(w.head(p));
      if (!(delta > 1e-6) || !std::isfinite(delta) || !w.allFinite()) return false;
    }
    auto solve_rhs = [&](const VectorXd& b) {
      VectorXd x = ldlt.solve(b);
      if (center) x += (center->dot(x.head(p)) / delta) * w;
      return x;
    };
    VectorXd sol = solve_rhs(rhs);
    for (int r = 0; r <= 3; ++r) {
      if (!sol.allFinite()) break;
      VectorXd resid = rhs - K.selfadjointView<Eigen::Lower>() * sol;
      if (center) resid.head(p) += center->dot(sol.head(p)) * (*center);
      if (!resid.allFinite()) break;
      const double error = resid.lpNorm<Eigen::Infinity>();
      bool accurate = error <= 1e-12;
      // Large opposing dual increments can cancel to the rounding limit.
      // After refinement check each residual against the terms in its own
      // equation, with a separate ceiling relative to the RHS.
      if (!accurate && center && r == 3 &&
          error <= 1e-10 * (1.0 + rhs.lpNorm<Eigen::Infinity>())) {
        VectorXd scale = rhs.cwiseAbs();
        for (int j = 0; j < K.cols(); ++j)
          for (Sparse::InnerIterator it(K,j); it; ++it) {
            const int i = it.row();
            scale(i) += std::abs(it.value() * sol(j));
            if (i != j) scale(j) += std::abs(it.value() * sol(i));
          }
        scale.head(p) += center->cwiseAbs().dot(sol.head(p).cwiseAbs()) * center->cwiseAbs();
        const double roundoff = 16.0 * std::numeric_limits<double>::epsilon();
        accurate = scale.allFinite() &&
            (resid.array().abs() <= 1e-12 + roundoff * scale.array()).all();
      }
      if (accurate) {
        dz.resize(g.size());
        for (int i = 0; i < g.size(); ++i) dz(i) = sol(p+free[i]-first);
        return true;
      }
      if (r < 3) sol += solve_rhs(resid);
    }
    failed = true;
    return false;
  }
};


// sigma: the ALM penalty parameter of the last outer step (0 when not set),
// which callers solving a sequence of nearby problems may start from.
struct GenlassoResult { VectorXd beta; VectorXd z; double kkt; int outer; double sigma = 0.0;
  bool exact = false; };   // exact: from genlasso_denoise_exact

// Cholesky factors of H0 = A'A + I/sigma, keyed by sigma, shared by the
// engine calls of one path that use the same A'A (Gaussian tall paths and the
// LLA stages of generalized MCP). Every call starts at sigma0 and doubles
// sigma, so the calls refactor the same few matrices: on a genMCP path with
// p = 1000, 5727 factorizations of about 25 ms. A cached factor is the one
// that would be recomputed, so the iterates are unchanged. Factors are kept
// up to a memory budget (default 512 MB).
struct GenlassoH0Cache {
  const MatrixXd* AtA = nullptr;
  std::vector<std::pair<double, Eigen::LLT<MatrixXd>>> items;
  std::size_t max_items = 0;
  explicit GenlassoH0Cache(const MatrixXd* ata, double budget_bytes = 512.0 * 1024 * 1024)
      : AtA(ata) {
    const double each = 8.0 * (double)ata->rows() * (double)ata->rows();
    max_items = each > 0 ? (std::size_t)std::max(0.0, std::floor(budget_bytes / each)) : 0;
  }
  // Fills llt with the factor of AtA + I/sigma; false when AtA differs.
  bool factor(const MatrixXd& ata, double sigma, Eigen::LLT<MatrixXd>& llt) {
    if (&ata != AtA) return false;
    for (const auto& it : items) if (it.first == sigma) { llt = it.second; return true; }
    // Evaluated straight into the factor's storage (no p x p temporary); the
    // entries equal ata + I/sigma exactly.
    kernel_factorize(llt,ata + MatrixXd::Identity(ata.rows(), ata.cols()) * (1.0 / sigma));
    if (llt.info() == Eigen::Success && items.size() < max_items) items.emplace_back(sigma, llt);
    return true;
  }
};

// After stationarity passes, the engines keep stepping while the full
// certificate is above tol and at least halves per outer step (at most
// kGapSteps steps). Rank-deficient D (grids) close the gap this way in a step
// or two; where the gap stalls (badly conditioned trend filters) the first
// non-halving step ends the solve and the polish takes over.
constexpr int kGapSteps = 5;

// n cap for the path-level A A^T precompute (~72 MB of doubles at the cap, the
// same budget as the lasso Gram). Above it, Hyy is built from active columns.
static const int GENLASSO_AAT_NMAX = 3000;

// At zero threshold soft(q,0)=q, including q=0: its Jacobian is the identity.
// At a positive threshold, zero is a valid Clarke choice at the two knots.
inline VectorXd genlasso_soft_jacobian(const VectorXd& q,double threshold) {
  if(threshold==0.0)return VectorXd::Ones(q.size());
  return (q.array().abs()>threshold).select(VectorXd::Ones(q.size()),VectorXd::Zero(q.size()));
}

// Solve the inner Newton system for the y-form via Schur elimination of z2.
//   [ Hyy  Hyz ] [dy   ]   [g_y  ]
//   [ Hyz^T Hzz] [dz_F ] = [g_z,F]
// with Hyy = I + sigma A Pbar A^T (n x n dense), Hyz = sigma A Pbar Df^T
// (n x nf dense), Hzz = sigma Df Pbar Df^T + eps I (nf x nf SPARSE).
// Eliminate z2 (keeps Hzz sparse; eliminating y would dense-ify everything):
//   u  = Hzz^{-1} g_zF;  W = Hzz^{-1} Hyz^T;  S_y = Hyy - Hyz W  (n x n SPD)
//   dy = S_y^{-1}(g_y - Hyz u);  dz_F = u - W dy.
// On Cholesky failure, bump eps geometrically and refactor.
struct YformNewtonStep { VectorXd dy; VectorXd dzf; };

// CG-stale: reuse a recent dense S_y Cholesky as a CG preconditioner across
// inner steps (free set ~80% small-delta, so a recent factor preconditions in
// ~1-2 CG iters per Phase-0). Refresh on sigma change, large free-set delta, or
// every GLC_REFRESH steps. Matrix-free matvec never forms the Hyz*W GEMM.
struct SchurPrecond {
  Eigen::LLT<MatrixXd> fac;
  std::vector<int> freeidx;
  double sigma = -1.0;
  int since_refresh = 0;
  bool valid = false;
};
static const int GLC_REFRESH = 4;  // tuned: best wall time at beta-equivalence
static const double GLC_DELTA_FRAC = 0.10;
inline long glc_free_delta(const std::vector<int>& a, const std::vector<int>& b) {
  std::vector<int> d; std::set_symmetric_difference(a.begin(),a.end(),b.begin(),b.end(), std::back_inserter(d));
  return (long)d.size();
}

inline YformNewtonStep newton_step_yform(
    const MatrixXd& AP,                          // n x p : A * Pbar
    const MatrixXd& Hyy,                         // n x n : I + sigma AP A^T
    const Eigen::SparseMatrix<double>& DfT,      // p x nf : free rows of D, transposed
    const Eigen::SparseMatrix<double>& DfP,      // nf x p : Df * Pbar
    const VectorXd& g_y,                         // length n
    const VectorXd& g_zF,                        // length nf
    double sigma,
    SchurPrecond* pc = nullptr,                  // CG-stale state (y-form caller)
    const std::vector<int>& freeidx = std::vector<int>(),
    double response_norm = 0.0) {                // > 0: gradient-proportional edge regularization
  const bool _gpf = glm_prof_on();                // PROF (3b) y-form factor work
  const int nf = (int)DfT.cols();
  YformNewtonStep out;
  if (nf == 0) {                                 // no free z2 (covers m == 0)
    const double _tf = _gpf ? glm_prof_now() : 0.0;
    out.dy = Hyy.llt().solve(g_y);
    if (_gpf) { glmgen_prof().t_fac_y += glm_prof_now() - _tf;
                glmgen_prof().facy_schur++; }
    out.dzf = VectorXd();                         // empty
    return out;
  }
  MatrixXd Hyz = sigma * (AP * DfT);             // n x nf (dense * sparse -> dense)
  // Hzz = sigma Df P Df^T + eps I, edge or saddle form (genlasso_edge_solver.h),
  // with the operator route's gradient-proportional regularization
  // (genlasso_edge_regularization); with response_norm = 0 the 1e-9 floor.
  GenlassoEdgeSolver hzz_llt;
  const double _tfz = _gpf ? glm_prof_now() : 0.0;  // PROF (3b) sparse Hzz factor
  const bool hzz_ok = hzz_llt.compute(DfP, DfT,
      sigma, genlasso_edge_regularization(g_y, g_zF, response_norm));
  if (_gpf) { glmgen_prof().t_fac_y += glm_prof_now() - _tfz;
              glmgen_prof().facy_hzz++; }
  if (!hzz_ok)
    Rcpp::stop("genlasso y-form: sparse Hzz Cholesky failed after eps bumps");
  VectorXd u = hzz_llt.solve(g_zF);              // nf (always needed)
  VectorXd rhs = g_y - Hyz * u;                  // n  (Schur RHS)

  // Matrix-free Schur operator: S_y v = Hyy v - Hyz (Hzz^{-1} (Hyz^T v)).
  // ONE sparse Hzz solve per matvec; never forms the Hyz*W GEMM.
  auto Sop = [&](const VectorXd& v) {
    return (Hyy * v - Hyz * (hzz_llt.solve(VectorXd(Hyz.transpose() * v)))).eval();
  };

  // Decide whether to refresh (exact direct solve + re-seed) or CG-on-stale.
  bool refresh = !pc || !pc->valid || pc->sigma != sigma ||
                 pc->since_refresh >= GLC_REFRESH ||
                 glc_free_delta(pc->freeidx, freeidx) > (long)(GLC_DELTA_FRAC * nf);

  // Build a fresh exact factor (W + S_y + LLT) into a target. Used by the
  // refresh branch and by the CG fall-back. Returns dy via direct solve.
  auto do_refresh = [&](Eigen::LLT<MatrixXd>& fac) -> VectorXd {
    const double _tf = _gpf ? glm_prof_now() : 0.0;  // PROF (3b) Schur W+S_y build+LLT
    MatrixXd W = hzz_llt.solve(MatrixXd(Hyz.transpose()));  // nf x n
    MatrixXd S_y = Hyy - Hyz * W;                  // n x n SPD
    fac.compute(S_y);
    double seps = 1e-12 * std::max(1.0, S_y.diagonal().maxCoeff());
    for (int tryi = 0; tryi < 5 && fac.info() != Eigen::Success; ++tryi) {
      MatrixXd S2 = S_y; S2.diagonal().array() += seps;
      fac.compute(S2); seps *= 10.0;
    }
    if (fac.info() != Eigen::Success)
      Rcpp::stop("genlasso y-form: dense Schur Cholesky failed after eps bumps");
    VectorXd _r = fac.solve(rhs);
    if (_gpf) { glmgen_prof().t_fac_y += glm_prof_now() - _tf;
                glmgen_prof().facy_schur++; }
    return _r;
  };

  if (refresh) {
    if (pc) {
      out.dy = do_refresh(pc->fac);
      pc->freeidx = freeidx; pc->sigma = sigma;
      pc->valid = true; pc->since_refresh = 0;
    } else {
      Eigen::LLT<MatrixXd> fac;
      out.dy = do_refresh(fac);                    // no persistent state
    }
    // dzf = u - W dy = u - Hzz^{-1}(Hyz^T dy); one Hzz solve, no full W kept.
    out.dzf = u - hzz_llt.solve(VectorXd(Hyz.transpose() * out.dy));
  } else {
    ++pc->since_refresh;
    // Preconditioned CG (Hestenes-Stiefel) with M^{-1} = pc->fac.solve(.) (the
    // stale factor). x0 = stale direct solve -> usually 1-2 iters to tol.
    const double cg_tol = 1e-9 * (1.0 + rhs.norm());
    const int cg_cap = 100;
    VectorXd xcg = pc->fac.solve(rhs);
    VectorXd r = rhs - Sop(xcg);
    bool converged = (r.norm() <= cg_tol);
    if (!converged) {
      VectorXd zpc = pc->fac.solve(r);
      VectorXd pdir = zpc;
      double rz = r.dot(zpc);
      for (int it = 0; it < cg_cap; ++it) {
        diag_work(Work::cg_iterations);
        VectorXd Ap = Sop(pdir);
        double alpha = rz / pdir.dot(Ap);
        xcg += alpha * pdir;
        r -= alpha * Ap;
        if (r.norm() <= cg_tol) { converged = true; break; }
        zpc = pc->fac.solve(r);
        double rz_new = r.dot(zpc);
        pdir = zpc + (rz_new / rz) * pdir;
        rz = rz_new;
      }
    }
    if (!converged) {
      // CG stalled: rebuild the exact factor (also re-seeds the preconditioner)
      // and direct-solve. Guarantees correctness.
      xcg = do_refresh(pc->fac);
      pc->freeidx = freeidx; pc->sigma = sigma; pc->since_refresh = 0;
    }
    out.dy = xcg;
    out.dzf = u - hzz_llt.solve(VectorXd(Hyz.transpose() * out.dy));
  }
  return out;
}

// One immutable D per path (or per reduced problem / MCP majorization).
// Form only the structures the selected engine needs. No working weights,
// design products, free sets or iterates belong here.
class GenlassoOperator {
  using Sparse = Eigen::SparseMatrix<double>;
  const Sparse& D_;
  Sparse stacked_, transposed_;
  GraphRows rows_;
  ForestGeometry forest_;
  GraphSchurGeometry geometry_;
  bool scanned_ = false, checked_forest_ = false, checked_geometry_ = false;

 public:
  explicit GenlassoOperator(const Sparse& d) : D_(d) {}
  const GraphRows& rows() {
    if (!scanned_) { rows_.init(D_); scanned_ = true; }
    return rows_;
  }
  const ForestGeometry& forest(const Sparse& dt) {
    if (!checked_forest_) { forest_.init(dt); checked_forest_ = true; }
    return forest_;
  }
  const GraphSchurGeometry& geometry(const Sparse& dt) {
    if (!checked_geometry_) { geometry_.init(dt); checked_geometry_ = true; }
    return geometry_;
  }
  const Sparse& stacked() {
    if (stacked_.cols() == 0) {
      const int p = D_.cols();
      stacked_.resize(p + D_.rows(), p);
      stacked_.reserve(p + D_.nonZeros());
      // In each CSC column, the identity entry precedes the rows of D.
      for (int j = 0; j < p; ++j) {
        stacked_.startVec(j);
        stacked_.insertBack(j, j) = 1;
        for (Sparse::InnerIterator it(D_, j); it; ++it)
          stacked_.insertBack(p + it.row(), j) = it.value();
      }
      stacked_.finalize();
      transposed_ = stacked_.transpose();
    }
    return stacked_;
  }
  const Sparse& transposed() const { return transposed_; }
};

// ---------------------------------------------------------------------------
// y-form dual-ALM semismooth Newton for the WIDE regime (n < p).
//
// Newton variable is (y in R^n, free z2 in R^m); the top Hessian block
// I + sigma A Pbar A^T is n x n, so wide problems stay cheap (the z-form's
// nf x nf block with nf ~ p+m is what hangs there). Solves the SAME problem
//   min_x 1/2||A x - b||^2 + lam1||x||_1 + lam2||D x||_1
// and returns beta plus z = [z1; z2] for KKT/interface parity.
//
// Validated in R against genlasso (err ~1e-13 tall, kkt ~1e-9 wide). Uses a
// KKT-ONLY outer stop at the passed `tol`: gating additionally on dx lets sigma
// run to its cap and the iterate diverge from an already-found solution. The
// outer stop is RELATIVE (scale-aware): the absolute stationarity residual is
// normalized by 1 + ||x||_inf + ||A^T b||_inf, so tol is a relative tolerance
// (~1e-7, the standard) consistent with the lasso engine's gram KKT. The raw
// genlasso problem (no 1/n, no standardization) lives at scale ~1e3-1e4, so an
// absolute tol=1e-7 was ~1e-11 relative — unreachable with sigma capped at 1e3,
// causing genuinely-converged iterates (~1e-7 relative in ~6 outer iters) to
// oscillate and burn all max_outer iters. sigma is capped at 1e3 (not 1e8): in
// the wide regime a larger sigma ill-conditions the Newton subproblem so the KKT
// residual plateaus / oscillates and never trips a stricter stop. The 1e3 cap
// mirrors the lasso engine's wide-regime cap (see fit.R).
template <typename Design>
GenlassoResult ssnal_genlasso_one_yform(
    const Design& A, const VectorXd& b,
    const Eigen::SparseMatrix<double>& D,
    double lam1, double lam2,
    VectorXd x,                              // warm primal (length p); cold = 0
    VectorXd z,                              // warm dual [z1;z2] (length p+m); cold = 0
    double sigma0, double tol, int max_outer, int max_inner,
    const MatrixXd* AAt = nullptr,                 // path-level A A^T (n x n) or null
    const Eigen::SparseMatrix<double>* Dtp = nullptr, GenlassoOperator* path_op = nullptr) {
  diag_algorithm(Algorithm::genlasso_y);  // path-level D^T or null
  const int n = A.rows();
  const int p = A.cols();
  const int m = D.rows();
  Eigen::SparseMatrix<double> Dt_local;
  if (!Dtp) Dt_local = D.transpose();        // build locally only when not hoisted
  const Eigen::SparseMatrix<double>& Dt = Dtp ? *Dtp : Dt_local;  // p x m (D fixed)
  // Dual y paired with the warm primal: at an ALM fixed point
  // grad_y = y + b - A x = 0, so y = A x - b. A cold call (x = 0) keeps
  // y = 0: -b carries no extra information there, and on a badly scaled
  // design (test-genlasso-gram.R, a 1e12 column) the outer KKT then stalls
  // at rounding level (2e-5) instead of certifying.
  VectorXd y  = x.isZero(0.0) ? VectorXd(VectorXd::Zero(n)) : VectorXd(A * x - b);
  VectorXd z2 = z.tail(m);                   // warm z2 from caller (cold = 0)
  VectorXd z1_last=VectorXd::Zero(p);
  // Warm z2 may come from a larger lam2 whose box was wider; clamp into the
  // current box so no coordinate starts (and stays) infeasible.
  z2 = z2.cwiseMax(-lam2).cwiseMin(lam2);
  double sigma = sigma0;
  double kkt = std::numeric_limits<double>::infinity();
  double kkt_stat = std::numeric_limits<double>::infinity();   // steers the solve (see genlasso_kkt)
  double kkt_prev = std::numeric_limits<double>::infinity();
  int gap_steps = 0;
  // Outer ALM stop is SCALE-AWARE (relative), mirroring the dual-space/gram KKT
  // convention used in the lasso engine (r.norm()/(1+||x||+sqrt(axmb2))). The raw
  // genlasso problem (no 1/n, no standardization) lives at scale ~1e3-1e4, so an
  // ABSOLUTE tol=1e-7 is ~1e-11 relative — unreachable with sigma capped at 1e3.
  // Normalize by 1 + ||xnew||_inf + ||A^T b||_inf; Atb_scale is lambda-independent
  // within a solve so we compute the O(np) matvec ONCE here, not per outer iter.
  const double Atb_scale = (A.transpose() * b).cwiseAbs().maxCoeff();

  auto soft = [](const VectorXd& v, double t) -> VectorXd {
    return v.unaryExpr([t](double a) {
      double mag = std::abs(a) - t;
      return mag > 0.0 ? std::copysign(mag, a) : 0.0;
    });
  };
  auto Lval = [&](const VectorXd& yy, const VectorXd& zz2) -> double {
    VectorXd qq = A.transpose() * yy + Dt * zz2 - x / sigma;
    VectorXd ss = soft(qq, lam1);
    return 0.5 * yy.squaredNorm() + b.dot(yy) + 0.5 * sigma * ss.squaredNorm();
  };

  int k = 0;
  SchurPrecond schur_pc;   // persists across inner steps; sigma change invalidates
  SchurOperatorPrecond operator_pc;
  // A is immutable during this engine call. Weighted GLM refreshes invoke a
  // new engine and therefore cannot reuse stale geometry. Restrict the extra
  // n-by-n cache to the existing capped AAt regime; pure L1-free problems
  // keep their existing full-Gram path.
  MatrixXd active_gram_cache;
  std::vector<int> cached_mask;
  bool cached_valid=false, cached_complement=false;
  const bool operator_route=genlasso_operator_route(n,p,m);
  const double b_norm=b.norm();
  GenlassoOperator local_op(D);
  auto& op = path_op ? *path_op : local_op;
  const auto* graph_geometry = operator_route ? &op.geometry(Dt) : nullptr;
  const bool reuse_gram=!operator_route && AAt!=nullptr && lam1>0.0 && n<=GENLASSO_AAT_NMAX;
  const bool forest_route=lam1==0.0 && n<=GENLASSO_AAT_NMAX;
  const auto* forest = forest_route ? &op.forest(Dt) : nullptr;


  // An accepted step that changes L by no more than rounding means the
  // subproblem is solved to working precision; further inner steps only burn
  // the iteration cap (observed at tight tol with second-difference D).
  constexpr double kRoundingL = 8.0 * std::numeric_limits<double>::epsilon();
  for (k = 1; k <= max_outer; ++k) {
    diag_work(Work::ssnal_outer);
    for (int it = 0; it < max_inner; ++it) {
      diag_work(Work::newton_inner);
      VectorXd q = A.transpose() * y + Dt * z2 - x / sigma;
      VectorXd s = soft(q, lam1);
      VectorXd gy  = y + b + sigma * (A * s);            // length n
      VectorXd gz2 = sigma * (D * s);                    // length m

      // free set of z2 (minimization box [-lam2, lam2])
      std::vector<int> freeidx; freeidx.reserve(m);
      for (int i = 0; i < m; ++i) {
        if(lam2==0.0)continue;  // singleton box has no free tangent coordinate
        bool at_hi = z2(i) >=  lam2 - 1e-12;
        bool at_lo = z2(i) <= -lam2 + 1e-12;
        bool active = (at_hi && gz2(i) < 0) || (at_lo && gz2(i) > 0);
        if (!active) freeidx.push_back(i);
      }
      int nf = (int)freeidx.size();

      // projected-gradient stopping test for the inner solve
      double pgsq = gy.squaredNorm();
      for (int r = 0; r < nf; ++r) pgsq += gz2(freeidx[r]) * gz2(freeidx[r]);
      double inner_tol = std::min(1e-3, std::max(1e-12, 0.1 * kkt_stat));
      if (std::sqrt(pgsq) < inner_tol) break;

      VectorXd Pbar = genlasso_soft_jacobian(q,lam1);
      std::vector<int> actidx; actidx.reserve(p);        // q-active cols: |q_j| > lam1
      for (int j = 0; j < p; ++j) if (Pbar(j) != 0.0) actidx.push_back(j);
      const int nact = (int)actidx.size();

      // Consistent free set. A z2 coordinate at its bound with an inward
      // gradient is free, but the coupled Newton direction can still push it
      // outward; the projection then pins it, and the clipped direction is no
      // longer the Newton step of its subspace, so the line search falls to
      // tiny steps (October 2026 hub-graph traces: 83 percent of steps below
      // 0.1 and inner solves hitting max_inner). Such
      // coordinates are fixed at the bound and the step is recomputed until
      // no free bound coordinate moves outward; each pass removes at least
      // one coordinate, so the loop is finite.
      YformNewtonStep ns;
      for (;;) {
      Eigen::SparseMatrix<double> DfT(p, nf);            // p x nf: free rows of D^T
      {
        std::vector<Eigen::Triplet<double>> trip;
        trip.reserve(Dt.nonZeros());
        for (int r = 0; r < nf; ++r)
          for (Eigen::SparseMatrix<double>::InnerIterator it(Dt, freeidx[r]); it; ++it)
            trip.emplace_back((int)it.row(), r, it.value());
        DfT.setFromTriplets(trip.begin(), trip.end());
      }
      Eigen::SparseMatrix<double> Df = DfT.transpose();         // nf x p (sparse)
      Eigen::SparseMatrix<double> DfP = Df * Pbar.asDiagonal(); // nf x p (sparse)
      VectorXd gzf(nf);
      for(int r=0;r<nf;++r)gzf(r)=gz2(freeidx[r]);
      bool component_solved=false;
      if(forest && forest->valid) {
        if(nact==p)component_solved=genlasso_forest_newton(A,DfT,gy,gzf,sigma,*forest,freeidx,ns);
        else diag_work(Work::genlasso_component_active_skipped);
      }
      if(component_solved)schur_pc.valid=false;
      else {
      bool operator_solved=false;
      if(operator_route) {
        diag_work(Work::genlasso_schur_operator_attempted);
        SchurOperatorInfo info;
        operator_solved=genlasso_schur_operator_newton(A,Pbar,DfT,DfP,gy,gzf,sigma,ns,&info,
            &operator_pc,freeidx,graph_geometry,b_norm);
        if(operator_solved) {
          diag_work(Work::genlasso_schur_operator_accepted);
          diag_algorithm(Algorithm::genlasso_schur_operator);
        } else {
          if(info.factor_failed)diag_work(Work::genlasso_schur_factor_failed);
          else if(info.exhausted)diag_work(Work::genlasso_schur_cg_exhausted);
          else diag_work(Work::genlasso_schur_guard_failed);
        }
        schur_pc.valid=false;
      }
      if(!operator_solved) {
      if(operator_route && genlasso_large_schur(n,p,nf)) {
        // A rejected operator step never allocates the large dense blocks.
        // Projected gradient uses the existing objective/box line search and
        // original outer certificate; exhaustion remains visible.
        diag_work(Work::genlasso_gradient_fallback);
        ns.dy=gy;ns.dzf=gzf;
      } else {
      MatrixXd AP(n,p);
      if constexpr(std::is_same<Design,MatrixXd>::value)AP=A*Pbar.asDiagonal();
      else {
        diag_dense_fallback();
        for(int j=0;j<p;++j)AP.col(j)=Pbar(j)*A.col(j);
      }
      // Hyy = I + sigma A Pbar A^T = I + sigma A_S A_S^T (build from active cols).
      const bool _gpy = glm_prof_on();
      const double _tgy = _gpy ? glm_prof_now() : 0.0;  // PROF (2c) y-form Hyy build
      MatrixXd Hyy(n, n);
      if (!reuse_gram) {
        if (AAt != nullptr && nact == p) {
          Hyy.noalias() = sigma * (*AAt);
        } else {
          MatrixXd AS(n, nact);
          for (int c = 0; c < nact; ++c) AS.col(c) = A.col(actidx[c]);
          Hyy.noalias() = sigma * (AS * AS.transpose());
        }
      } else if (nact == p) {
        Hyy.noalias() = sigma * (*AAt); cached_valid=false;
      } else if (nact == 0) {
        Hyy.setZero(); cached_valid=false;
      } else {
        if (cached_valid && cached_mask==actidx) {
          diag_work(Work::genlasso_gram_cache_hit);
        } else {
          cached_complement=(p-nact)<nact/2.0;
          if (cached_complement) {
            MatrixXd AT(n,p-nact); int c=0;
            for (int j=0; j<p; ++j) if (Pbar(j)==0.0) AT.col(c++)=A.col(j);
            active_gram_cache.noalias()=AT*AT.transpose();
            active_gram_cache=(*AAt)-active_gram_cache;
            diag_work(Work::genlasso_gram_complement);
          } else {
            MatrixXd AS(n,nact);
            for (int c=0; c<nact; ++c) AS.col(c)=A.col(actidx[c]);
            active_gram_cache.noalias()=AS*AS.transpose();
          }
          cached_mask=actidx; cached_valid=true;
        }
        Hyy.noalias()=sigma*active_gram_cache;
      }
      Hyy.diagonal().array() += 1.0;
      if (_gpy) { glmgen_prof().t_gram_hyy += glm_prof_now() - _tgy;
                  glmgen_prof().hyy_builds++; }

      if (reuse_gram && cached_valid && cached_complement) {
        bool rebuild=false;
        try {
          ns=newton_step_yform(AP,Hyy,DfT,DfP,gy,gzf,sigma,&schur_pc,freeidx,b_norm);
          // Validate against the original first-block operator, independently
          // of the subtraction-built Gram. This also detects cancellation.
          const VectorXd v=A.transpose()*ns.dy+DfT*ns.dzf;
          const VectorXd r=ns.dy+sigma*(A*(Pbar.array()*v.array()).matrix())-gy;
          rebuild=!r.allFinite() || r.norm()>5e-9*(1.0+gy.norm());
        } catch (const std::exception&) { rebuild=true; }
        if (rebuild) {
          diag_work(Work::genlasso_gram_guard_fallback);
          MatrixXd AS(n,nact);
          for (int c=0; c<nact; ++c) AS.col(c)=A.col(actidx[c]);
          active_gram_cache.noalias()=AS*AS.transpose();
          Hyy.noalias()=sigma*active_gram_cache;
          Hyy.diagonal().array()+=1.0;
          cached_complement=false; schur_pc.valid=false;
          ns=newton_step_yform(AP,Hyy,DfT,DfP,gy,gzf,sigma,&schur_pc,freeidx,b_norm);
        }
      } else {
        ns=newton_step_yform(AP,Hyy,DfT,DfP,gy,gzf,sigma,&schur_pc,freeidx,b_norm);
      }
      }
      }
      }
      std::vector<int> keep; keep.reserve(nf);
      for (int r = 0; r < nf; ++r) {
        const double zi = z2(freeidx[r]), v = zi - ns.dzf(r);
        const bool out = (zi >=  lam2 - 1e-12 && v >  lam2) ||
                         (zi <= -lam2 + 1e-12 && v < -lam2);
        if (!out) keep.push_back(freeidx[r]);
      }
      if ((int)keep.size() == nf) break;
      diag_work(Work::genlasso_freeset_repass);
      freeidx.swap(keep); nf = (int)freeidx.size();
      }
      VectorXd dy = ns.dy;

      // line search; project z2 free coords to the box.
      double L_old = Lval(y, z2);
      double step = 1.0;
      bool at_rounding = false;
      VectorXd ynew = y, z2new = z2;
      for (;;) {
        ynew = y - step * dy;
        z2new = z2;
        for (int r = 0; r < nf; ++r) {
          double v = z2(freeidx[r]) - step * ns.dzf(r);
          v = std::min(std::max(v, -lam2), lam2);
          z2new(freeidx[r]) = v;
        }
        double Lnew = Lval(ynew, z2new);
        const bool accepted = Lnew <= L_old + 1e-14;
        if (accepted || step < 1e-12) {
          if (!accepted) diag_work(Work::line_search_exhausted);
          at_rounding = std::abs(L_old - Lnew) <= kRoundingL * (1.0 + std::abs(L_old));
          break;
        }
        step *= 0.5;
      }
      y = ynew; z2 = z2new;
      if (at_rounding) break;
    }

    VectorXd q = A.transpose() * y + Dt * z2 - x / sigma;
    VectorXd s = soft(q, lam1);
    VectorXd xnew = -sigma * s;                          // = x - sigma*(s + x/sigma); beta
    VectorXd z1   = q.unaryExpr([lam1](double a) {       // clamp(-q, [-lam1, lam1])
      return std::min(std::max(-a, -lam1), lam1);
    });
    const VectorXd resid=A*xnew-b;
    const VectorXd grad=A.transpose()*resid;
    // Relative stop: normalize the absolute stationarity residual by the raw
    // problem scale. kkt itself is the RELATIVE measure (matches lasso gram KKT).
    kkt = genlasso_kkt(xnew,grad,D,z1,z2,lam1,lam2,Atb_scale,0.5*resid.squaredNorm(),&kkt_stat);
    z1_last=z1;
    x = xnew;
    if (kkt < tol) break;
    if (kkt_stat < tol && (++gap_steps > kGapSteps || !(kkt <= 0.5 * kkt_prev))) break;
    kkt_prev = kkt;
    sigma = std::min(sigma * 2.0, 1e3);
  }

  // Keep the dual paired with the accepted primal recovery. Rebuilding q
  // after updating x (and possibly sigma) changes z1 to a different iterate.
  VectorXd zout(p + m); zout.head(p) = z1_last; zout.tail(m) = z2;
  return GenlassoResult{ x, zout, kkt, k, sigma };
}

// Compiled once, in the file that defines SPARSENAL_DEFINE_GENLASSO.
#define SPARSENAL_SSNAL_GENLASSO_ONE_YFORM(Design) \
  GenlassoResult ssnal_genlasso_one_yform<Design> \
    ( const Design& A, const VectorXd& b, const Eigen::SparseMatrix<double>& D, double lam1, double lam2, \
    VectorXd x, VectorXd z, double sigma0, double tol, int max_outer, int max_inner, const MatrixXd* AAt, \
    const Eigen::SparseMatrix<double>* Dtp, GenlassoOperator* path_op)
#ifdef SPARSENAL_DEFINE_GENLASSO
template SPARSENAL_SSNAL_GENLASSO_ONE_YFORM(MatrixXd);
template SPARSENAL_SSNAL_GENLASSO_ONE_YFORM(SparseAffineDesign);
#else
extern template SPARSENAL_SSNAL_GENLASSO_ONE_YFORM(MatrixXd);
extern template SPARSENAL_SSNAL_GENLASSO_ONE_YFORM(SparseAffineDesign);
#endif
#undef SPARSENAL_SSNAL_GENLASSO_ONE_YFORM

// Solve min_x 1/2||A x - b||^2 + lam1||x||_1 + lam2||D x||_1  (dense reference port).
//
// SF3 design dispatch (TALL / z-form branch only; the WIDE y-form is unchanged):
//   mode 1 (is_identity, A = I, denoising): H0 = (1+1/sigma) I -> H0^{-1} = cval I,
//           cval = sigma/(sigma+1); NO dense AtA / H0llt formed. The free-set
//           Newton step (Hf + eps I) dz = gf, Hf = cval Cf Cf^T, goes through the
//           SF1 mode-1 sparse LDLT helper. Cf = sparse free rows of C.
//   mode 2 (h0_is_sparse, sparse A): H0 = AtA_sparse + (1/sigma) I (sparse LLT);
//           the free-set step uses the SF1 mode-2 quasi-definite saddle helper.
//   mode 3 (else, dense A): dense coefficient H0, with a sparse-row
//           coefficient/operator route for large edge-heavy free sets. Smaller
//           problems retain the established dense Cf/Hf/llt path.
// Free-set repass after an O(p) graph Newton step (SSNAL_GRAPH_REPASS=0 disables).
inline bool graph_repass_enabled() {
  const char* e = std::getenv("SSNAL_GRAPH_REPASS");
  return !(e && e[0] == '0');
}
// Sparse-design free-set repass (SSNAL_SPARSE_REPASS=0 disables; A/B only).
inline bool sparse_repass_enabled() {
  static const bool on = [] { const char* e = std::getenv("SSNAL_SPARSE_REPASS"); return !(e && e[0] == '0'); }();
  return on;
}

// Weighted denoising, 1/2 sum w (x - y)^2 + lam ||D x||_1 (w null: 1), when D is
// a chain (fused1d_exact.h), has rows of second differences (trend_exact.h) or
// differences on another graph (graph_exact.h): the exact solvers, the last two
// started from the dual z = [0; z2]. Returns
// false, with r untouched, for any other D and when the solution does not pass
// genlasso_kkt at tol. The IRLS steps of a GLM and the stages of generalized
// MCP without a design matrix are such problems (defined in src/utilities.cpp).
bool genlasso_denoise_exact(const Eigen::SparseMatrix<double>& D, const VectorXd& y,
    const VectorXd* w, double lam, double tol, const VectorXd& z, GenlassoResult& r);

GenlassoResult ssnal_genlasso_one(
    const MatrixXd& A, const VectorXd& b,
    const Eigen::SparseMatrix<double>& D,
    double lam1, double lam2,
    VectorXd x, VectorXd z,                 // warm starts (x: p, z: p+m)
    double sigma0, double tol, int max_outer, int max_inner,
    const MatrixXd* AAt = nullptr,
    const Eigen::SparseMatrix<double>* Dtp = nullptr,
    bool is_identity = false,                            // mode 1: A = I (denoising)
    const Eigen::SparseMatrix<double>* AtAs = nullptr,   // mode 2: sparse A^T A
    const VectorXd* Atb_in = nullptr,
    const MatrixXd* AtAd = nullptr,
    GenlassoH0Cache* h0cache = nullptr,     // path-level H0 factors (see above)
    const VectorXd* obs_w = nullptr, GenlassoOperator* path_op = nullptr,
    CenteredSparseGram* centered = nullptr);
#ifdef SPARSENAL_DEFINE_GENLASSO
GenlassoResult ssnal_genlasso_one(
    const MatrixXd& A, const VectorXd& b,
    const Eigen::SparseMatrix<double>& D,
    double lam1, double lam2,
    VectorXd x, VectorXd z,                 // warm starts (x: p, z: p+m)
    double sigma0, double tol, int max_outer, int max_inner,
    const MatrixXd* AAt,
    const Eigen::SparseMatrix<double>* Dtp,
    bool is_identity,                            // mode 1: A = I (denoising)
    const Eigen::SparseMatrix<double>* AtAs,   // mode 2: sparse A^T A
    const VectorXd* Atb_in,
    const MatrixXd* AtAd,
    GenlassoH0Cache* h0cache,     // path-level H0 factors (see above)
    const VectorXd* obs_w, GenlassoOperator* path_op,
    CenteredSparseGram* centered) {
  KernelFrame profile(Kernel::generalized_inner);
  // Weighted denoising (mode 1 with observation weights w): H0 = W + I/sigma is
  // diagonal, so every mode-1 operation keeps its cost with H0^{-1} = diag(1/h).
  const bool wid = is_identity && obs_w != nullptr;
  VectorXd hvec, hinv;
  const bool h0_is_sparse = AtAs || centered;
  const int p = (is_identity || h0_is_sparse || AtAd) ? (int)D.cols() : (int)A.cols();
  // A full-rank inactive operator can leave no reduced coefficient direction.
  // beta is then fixed at the empty vector; every zero dual is feasible.
  if (p==0) return GenlassoResult{VectorXd(0),VectorXd::Zero(D.rows()),0.0,0};
  if (lam1 == 0.0 && D.rows() > 0 && (is_identity || (AtAs && Atb_in && AtAs->nonZeros() == p))) {
    GenlassoResult r;
    if (is_identity) {
      if (genlasso_denoise_exact(D, b, obs_w, lam2, tol, z, r)) return r;
    } else {
      const VectorXd gram = AtAs->diagonal();        // diagonal A'A = W, A'b = W y
      if (gram.minCoeff() > 1e-12 * gram.maxCoeff() &&
          genlasso_denoise_exact(D, Atb_in->cwiseQuotient(gram), &gram, lam2, tol, z, r)) return r;
    }
  }
  // Wide problems (n < p): the z-form below forms an nf x nf (nf ~ p+m) Newton
  // block each inner iteration and hangs. Route to the y-form (n x n top block).
  // mode 1/2 are TALL-only (denoising A = I has n = p; sparse-X is fill-gated to
  // the tall path in the wrapper), so the wide-route check only applies to dense.
  // Wide dense fits whose rows of D are all graph rows take the z-form: its
  // Newton steps (genlasso_graph_newton.h, through the n x n Woodbury factor
  // of H0) cost O(np) each, and they avoid the y-form's crawl on sparse fused
  // problems, where the soft-threshold set of the y-form moves by hundreds of
  // coordinates per step and two thirds of the steps were below 0.1 (October
  // 2026, n = 200, p = 1000 grid: 5165 Newton steps and 71 s, against 718
  // steps and 14 s). SSNAL_WIDE_ZFORM=0 restores the y-form (A/B measurement).
  // glm_genlasso_path (glm_genlasso_solve.h) re-derives this route as yform_route; keep the two in step.
  GenlassoOperator local_op(D);
  auto& op = path_op ? *path_op : local_op;
  bool wide_graph_z = false;
  if (!is_identity && !h0_is_sparse && !AtAd && A.rows() < p) {
    const char* e = std::getenv("SSNAL_WIDE_ZFORM");
    if (!(e && e[0] == '0') && D.rows() > 0) wide_graph_z = op.rows().valid;
  }
  // Warm starts kept for the y-form safeguard at the end (wide z-form only).
  const VectorXd x_in = wide_graph_z ? x : VectorXd(), z_in = wide_graph_z ? z : VectorXd();
  if (!wide_graph_z && !is_identity && !h0_is_sparse && !AtAd && A.rows() < p)
    return ssnal_genlasso_one_yform(A, b, D, lam1, lam2, x, z,
                                    sigma0, tol, max_outer, max_inner, AAt, Dtp, &op);
  diag_algorithm(Algorithm::genlasso_z);
  if (h0_is_sparse) diag_algorithm(Algorithm::sparse_z);
  const int m = D.rows();
  const int pm = p + m;
  // gamma == 0 means lam1 == 0: the identity (I) block of C is unpenalized, so
  // its z1 box collapses to {0} and z1 plays no role -> C = D (pure genlasso).
  // gamma > 0 keeps the stacked C = [I; D]. We detect via lam1 == 0 (the path
  // sets lam1 = gamma * lam2, so gamma == 0 <=> lam1 == 0).
  const bool pure_gl = (lam1 == 0.0);
  const bool compact_dense = !is_identity && !h0_is_sparse &&
      (genlasso_large_free(pm,p) || wide_graph_z);   // wide z-form keeps C sparse
  // C = [I; D] is stored sparsely in every mode. The dense (pm x p) copy,
  // about 2 p^2 doubles for a chain, is kept only as an A/B measurement
  // switch (SSNAL_GENLASSO_DENSE_C=1); the products C x, C'z and the free-row
  // block Cf take the same entries from the sparse rows.
  const bool dense_c = [&] {
    if (is_identity || h0_is_sparse || compact_dense) return false;
    const char* e = std::getenv("SSNAL_GENLASSO_DENSE_C");
    return e != nullptr && e[0] == '1';
  }();
  MatrixXd C;
  if (dense_c) {
    C = MatrixXd::Zero(pm, p);
    C.topRows(p) = MatrixXd::Identity(p, p);
    C.bottomRows(m) = MatrixXd(D);
  }
  // Sparse C = [I; D] for modes 1/2 and the large-row mode-3 route. The I
  // rows have box width lam1, not operator weights. We keep the full [I; D] layout (pm x p)
  // so freeidx / lam indexing matches the dense path exactly; the I block is
  // simply unused (z1 box {0}) when pure_gl.
  const Eigen::SparseMatrix<double> empty;
  const auto& Cs = dense_c ? empty : op.stacked();
  const auto& CsT = op.transposed();
  (void)pure_gl;  // pure_gl is implied by lam1 == 0 -> z1 box {0}; no special path
  VectorXd lam(pm);
  lam.head(p).setConstant(lam1);
  lam.tail(m).setConstant(lam2);
  // Warm z may come from a larger lambda whose box was wider; clamp into the
  // current box so no coordinate starts (and stays) infeasible. Mirrors the
  // y-form's z2 clamp — without it a warm-started coordinate outside the box
  // is classified "active", never projected, and the engine converges (in the
  // stationarity-only KKT measure) to the wrong subproblem solution.
  for (int i = 0; i < pm; ++i)
    z(i) = std::min(std::max(z(i), -lam(i)), lam(i));
  const int n = is_identity ? p : (AtAd ? (int)b.size() : (int)A.rows());
  const bool wide = (!is_identity && !h0_is_sparse && n < p);  // dense-only Woodbury
  // Atb = A^T b. mode 1 (A = I): Atb = b. mode 2 (sparse A): precomputed Atb_in
  // (dense A is a dummy). mode 3 (dense): A^T b.
  VectorXd Atb = is_identity ? (wid ? VectorXd(obs_w->cwiseProduct(b)) : b)
                 : (Atb_in ? *Atb_in : VectorXd(A.transpose() * b));
  // Scale-aware (relative) outer stop, same convention as the y-form / lasso gram
  // KKT: Atb_scale is lambda-independent so the matvec is reused (Atb above).
  const double Atb_scale = Atb.cwiseAbs().maxCoeff();
  // AtA only needed for the dense (tall) path; skip forming p x p when wide /
  // modes 1/2 (which never form a dense p x p).
  const bool _gp = glm_prof_on();   // PROF (env-gated; inert unless set)
  // A caller-supplied path-level Gram (AtAd) is used in place, without a copy.
  MatrixXd AtA_local;
  if (!wide && !is_identity && !h0_is_sparse && !AtAd) {
    const double _tg = _gp ? glm_prof_now() : 0.0;  // PROF (2b) AtA build (tall z-form)
    // Symmetric rank-n update: one triangle, half the flops of the full
    // product (GLM paths rebuild this weighted Gram at every engine call).
    AtA_local = MatrixXd::Zero(p, p);
    add_gram(AtA_local, A.transpose());
    AtA_local.triangularView<Eigen::StrictlyUpper>() = AtA_local.transpose();
    if (_gp) { glmgen_prof().t_gram_ata += glm_prof_now() - _tg;
               glmgen_prof().ata_builds++; }
  }
  const MatrixXd& AtA = AtAd ? *AtAd : AtA_local;
  // Graph rows for the tall dense free-set step (genlasso_graph_newton.h).
  // A diagonal sparse A'A (GLM denoising: the working weights W) keeps the
  // graph step available, with H0 = diag(W + 1/sigma).
  bool h0s_diagonal = AtAs && AtAs->nonZeros() == p;
  for (int j = 0; j < p && h0s_diagonal; ++j)
    for (Eigen::SparseMatrix<double>::InnerIterator it(*AtAs, j); it; ++it)
      if (it.row() != j) { h0s_diagonal = false; break; }
  VectorXd h0s_diag;   // diag(H0) in that case, refreshed with sigma
  const GraphRows no_graph;
  const char* graph_switch = std::getenv("SSNAL_GRAPH_NEWTON");
  const auto& graph_rows = (!wide || wide_graph_z) && (!h0_is_sparse || h0s_diagonal || centered) &&
      !(graph_switch && graph_switch[0] == '0') ? op.rows() : no_graph;
  Eigen::LLT<MatrixXd> H0llt;                        // used when !wide (mode 3)
  Eigen::LLT<MatrixXd> Vllt;                         // used when wide  (V = I + sigma A A^T)
  ShiftedSparseGram sparse_gram;
  const auto& H0s = sparse_gram.matrix();
  FreeSetFactor free_factor;
  FixedSparseSaddle fixed_saddle;
  // Include the identity rows only if their box has positive width.
  // Retain the compact system for small or heavily constrained problems.
  const int first = pure_gl ? p : 0;
  const bool fixed_pattern = [&]() {
    if (!AtAs || h0s_diagonal || p < 48 || m == 0 || m > 4.0*p ||
        AtAs->nonZeros() > 32.0*p || std::getenv("SSNAL_NO_FIXED_GRAPH"))
      return false;
    const auto& rows = op.rows();
    if (!rows.valid) return false;
    // Eliminating an edge can connect its endpoints in the Gram graph.
    // If most edges are new, keeping even the inactive ones can create
    // substantial fill. Require at least a quarter of the pairs to be
    // present already. This is a cost heuristic, not a rank condition.
    int common = 0;
    for (int i = 0; i < m; ++i)
      if (rows.a[i] >= 0 && AtAs->coeff(rows.a[i], rows.b[i]) != 0.0)
        ++common;
    return common >= 0.25*m;
  }();
  VectorXd row_diag;  // one entry per fixed row of [I; D], valid for one shift

  MatrixXd H0_dense;  // retained only for the bounded free-set coefficient route
  double cval_id = 0.0;                              // mode 1: sigma/(sigma+1)
  double sigma = sigma0, kkt = std::numeric_limits<double>::infinity();
  double kkt_prev = std::numeric_limits<double>::infinity();
  int gap_steps = 0;
  int k = 0;
  // Precision floor. With badly conditioned D (cond(DD') ~ p^4 for second
  // differences) and sigma up to 1e8, a tight tol can lie below what double
  // precision resolves: the inner solve reaches rounding, x stops moving, and
  // the outer loop would spin to max_outer at a constant KKT. Stop the inner
  // loop at rounding, and the outer loop after three consecutive outer steps
  // that end at rounding with x unchanged; the point is then returned with its
  // honest (uncertified) KKT.
  constexpr double kRoundingG = 8.0 * std::numeric_limits<double>::epsilon();
  int frozen_outer = 0;
  for (k = 1; k <= max_outer; ++k) {
    diag_work(Work::ssnal_outer);
    bool inner_at_rounding = false;
    // H0 = A^T A + (1/sigma) I. Dispatch on the design:
    //   mode 1 (A=I): H0 = (1+1/sigma) I -> H0^{-1} = cval_id I, cval_id =
    //                 sigma/(sigma+1). NO dense / sparse p x p formed.
    //   mode 2 (sparse A): H0s = AtA_sparse + (1/sigma) I, sparse LLT.
    //   mode 3 (dense): the existing dense p x p Cholesky (or Woodbury if wide).
    if (is_identity) {
      cval_id = sigma / (sigma + 1.0);
      if (wid) { hvec = obs_w->array() + 1.0 / sigma; hinv = hvec.cwiseInverse(); }
    } else if (centered) {
      // An empty result requests a dense retry from the original warm start.
      if (!centered->shift(1.0/sigma)) return GenlassoResult{};
      if (!graph_rows.valid) row_diag.setConstant(pm, -1.0);
    } else if (h0_is_sparse) {
      sparse_gram.update(*AtAs, 1.0 / sigma, &CsT);
      if (h0s_diagonal) h0s_diag = H0s.diagonal();
      if (H0s.nonZeros() != p) row_diag.setConstant(pm, -1.0);
    } else if (!wide) {
      const double _tf = _gp ? glm_prof_now() : 0.0;  // PROF (3a) z-form H0 LLT
      if (!(h0cache && h0cache->factor(AtA, sigma, H0llt))) {
        // H0 PD for all n,p; evaluated into the factor without a p x p temporary.
        kernel_factorize(H0llt,AtA + MatrixXd::Identity(p, p) * (1.0 / sigma));
      }
      if (compact_dense) { H0_dense = AtA; H0_dense.diagonal().array() += 1.0 / sigma; }
      if (_gp) { glmgen_prof().t_fac_z += glm_prof_now() - _tf;
                 glmgen_prof().facz_h0++; }
    } else {
      MatrixXd V = sigma * (A * A.transpose());      // V = I + sigma A A^T (full SPD)
      V.diagonal().array() += 1.0;
      kernel_factorize(Vllt,V);
    }
    // H0^{-1} applied to a vector / matrix M. Dispatch:
    //   mode 1: cval_id * M. mode 2: sparse LLT. mode 3 tall: H0llt.solve.
    //   mode 3 wide (Woodbury): sigma I - sigma^2 A^T (I + sigma A A^T)^{-1} A.
    auto H0solve_vec = [&](const VectorXd& r) -> VectorXd {
      if (is_identity)  return wid ? VectorXd(r.cwiseProduct(hinv)) : VectorXd(cval_id * r);
      if (centered) return centered->solve(r);
      if (h0_is_sparse) return sparse_gram.solve(r);
      if (!wide) return H0llt.solve(r);
      auto woodbury = [&](const VectorXd& v) -> VectorXd {
        return sigma * v - sigma * sigma * (A.transpose() * Vllt.solve(A * v));
      };
      VectorXd xr = woodbury(r);
      if (wide_graph_z) {
        // One step of iterative refinement against H0 = A'A + I/sigma
        // itself: the Woodbury terms cancel to about sigma ||AA'|| times
        // rounding, which limited the outer KKT of the wide z-form (residuals
        // stalling at 4e-5 to 4e-4 on some path points).
        const VectorXd res = r - A.transpose() * (A * xr) - xr / sigma;
        xr += woodbury(res);
      }
      return xr;
    };
    auto H0solve_mat = [&](const MatrixXd& M) -> MatrixXd {
      if (!wide) return H0llt.solve(M);
      return sigma * M - sigma * sigma * (A.transpose() * Vllt.solve(A * M));
    };
    const std::function<VectorXd(const VectorXd&)> H0solve_fn = H0solve_vec;
    VectorXd d0 = Atb + (1.0 / sigma) * x;
    // C^T applied to a length-pm dual vector (sparse rows; dense only under
    // the A/B switch above).
    auto Ct_mul = [&](const VectorXd& zz) -> VectorXd {
      if (dense_c) return C.transpose() * zz;
      return Cs.transpose() * zz;
    };
    for (int it = 0; it < max_inner; ++it) {
      diag_work(Work::newton_inner);
      VectorXd rhs = d0 - Ct_mul(z);                 // x(z) = H0^{-1} rhs
      VectorXd xz  = H0solve_vec(rhs);
      VectorXd grad = dense_c ? VectorXd(C * xz) : VectorXd(Cs * xz);   // grad g(z)
      std::vector<int> freeidx; freeidx.reserve(pm);
      VectorXd pg = grad;
      for (int i = 0; i < pm; ++i) {
        if (lam(i)==0.0) { pg(i)=0.0; continue; }
        bool at_hi = z(i) >=  lam(i) - 1e-12;
        bool at_lo = z(i) <= -lam(i) + 1e-12;
        bool active = (at_hi && grad(i) > 0) || (at_lo && grad(i) < 0);
        if (active) pg(i) = 0; else freeidx.push_back(i);
      }
      if (pg.norm() < tol) break;
      int nf = (int)freeidx.size();
      VectorXd gf;
      VectorXd dzf;
      // Consistent free set, as in the y-form: a free coordinate at its bound
      // that the Newton direction pushes outward is fixed at the bound and the
      // direction recomputed (October 2026 traces on a tall grid: every step
      // clipped 6 to 135 such coordinates and the line search accepted only
      // steps of 0.25 to 0.5). Each pass removes at least one coordinate.
      for (;;) {
      bool graph_step = false;
      gf.resize(nf);
      for (int r = 0; r < nf; ++r) gf(r) = grad(freeidx[r]);
      if (centered && !graph_rows.valid) {
        double diagmax = 0.0;
        for (int i : freeidx) {
          double& value = row_diag(i);
          if (value < 0.0) value = centered->row_quadratic(CsT,i,nf);
          if (!std::isfinite(value) || value < 0.0) return GenlassoResult{};
          diagmax = std::max(diagmax, value);
        }
        const double eps = 1e-9 * std::max(1.0,diagmax);
        if (!fixed_saddle.solve(centered->uncentered(),Cs,first,freeidx,gf,eps,
                                dzf,&centered->center_vector()))
          return GenlassoResult{};
      } else if (centered) {
        // If projection fails, retry the quadratic with the dense Gram.
        if (!genlasso_graph_newton(nullptr,1.0/sigma,p,graph_rows,freeidx,rhs,
              &H0solve_fn,gf,0.0,dzf,nullptr,nullptr,centered))
          return GenlassoResult{};
        graph_step = true;
      } else if ((is_identity || h0s_diagonal) && graph_rows.valid &&
          genlasso_graph_newton(nullptr, is_identity ? 1.0 / cval_id : 1.0 / sigma, p, graph_rows,
                                freeidx, rhs, nullptr, gf, 0.0, dzf,
                                h0s_diagonal ? &h0s_diag : (wid ? &hvec : nullptr))) {
        graph_step = true;
        // Denoising (Gaussian, or GLM with diagonal H0) on graph rows: the
        // vertex-Laplacian step (genlasso_graph_newton.h). Any other row
        // structure, or a step that fails its check, uses the edge or saddle
        // factorization below.
      } else if (is_identity || h0_is_sparse) {
        // ---- sparse-free-set-Newton (modes 1 & 2) -------------------------
        // Cf = sparse free rows of C. The Levenberg eps_lev MATCHES the dense
        // path's 1e-9 * max(1, max_i Hf_ii): mode 1 Hf = cval Cf Cf^T so
        // Hf_ii = cval ||Cf.row(i)||^2 (closed form); mode 2 Hf_ii =
        // Cf.row(i) H0^{-1} Cf.row(i)^T via selected entries or a solve.
        Eigen::SparseMatrix<double> Cf(nf, p);
        const bool padded = fixed_pattern && nf >= (pm-first)*0.6;
        auto build_free = [&]() {
          std::vector<Eigen::Triplet<double>> ft;
          ft.reserve(Cs.nonZeros());
          // CsT (= C^T, p x pm) columns are the rows of C; iterate the free ones.
          for (int r = 0; r < nf; ++r)
            for (Eigen::SparseMatrix<double>::InnerIterator it2(CsT, freeidx[r]);
                 it2; ++it2)
              ft.emplace_back(r, (int)it2.row(), it2.value());
          Cf.setFromTriplets(ft.begin(), ft.end());
          Cf.makeCompressed();
        };
        if (!padded) build_free();
        double diagmax = 0.0;
        if (is_identity) {
          // Row norms in one pass over the nonzeros: Cf is column-major, so
          // Cf.row(r) scans every column (98 percent of k-NN denoising time
          // at p = 1e4 in the October 2026 profile).
          VectorXd rn = VectorXd::Zero(nf);
          if (wid) {
            // Hf = Cf diag(1/h) Cf' = (Cf diag(1/sqrt h))(...)': scale the
            // columns once and take the unit mode-1 solve below.
            for (int k = 0; k < Cf.outerSize(); ++k) {
              const double sk = std::sqrt(hinv(k));
              for (Eigen::SparseMatrix<double>::InnerIterator it(Cf, k); it; ++it) {
                it.valueRef() *= sk; rn(it.row()) += it.value() * it.value();
              }
            }
            diagmax = nf ? rn.maxCoeff() : 0.0;
          } else {
          for (int k = 0; k < Cf.outerSize(); ++k)
            for (Eigen::SparseMatrix<double>::InnerIterator it(Cf, k); it; ++it)
              rn(it.row()) += it.value() * it.value();
          diagmax = cval_id * (nf ? rn.maxCoeff() : 0.0);
          }
        } else {
          // max_r Cf_r H0^{-1} Cf_r'. For a diagonal H0 (the GLM identity
          // gauge, H0 = W + I/sigma) this is sum_j Cf_rj^2 / H0_jj in O(nnz);
          // otherwise use the current factor to evaluate each quadratic form.
          if (H0s.nonZeros() == p) {  // the shift inserts every diagonal
            const VectorXd inv_h = H0s.diagonal().cwiseInverse();
            const Eigen::SparseMatrix<double, Eigen::RowMajor> CfR(Cf);
            for (int r = 0; r < nf; ++r) {
              double acc = 0.0;
              for (Eigen::SparseMatrix<double, Eigen::RowMajor>::InnerIterator it(CfR, r); it; ++it)
                acc += it.value() * it.value() * inv_h(it.col());
              diagmax = std::max(diagmax, acc);
            }
          } else {
            // A row can leave and reenter the free set. Its quadratic
            // form depends on its original index and H0 only.
            for (int i : freeidx) {
              double& value = row_diag(i);
              if (value < 0.0) {
                value = sparse_gram.row_quadratic(CsT, i, nf);
              }
              diagmax = std::max(diagmax, value);
            }
          }
        }
        double eps_lev = 1e-9 * std::max(1.0, diagmax);
        if (!padded || !fixed_saddle.solve(H0s, Cs, first, freeidx, gf, eps_lev, dzf)) {
          if (padded) build_free();
          dzf = is_identity
              ? sparsenal::sparse_freeset_solve(1, wid ? 1.0 : cval_id, nullptr, Cf, gf, eps_lev, nullptr, &free_factor)
              : sparsenal::sparse_freeset_solve(2, 0.0, &H0s, Cf, gf, eps_lev, nullptr, &free_factor);
        }
      } else if ((!wide || wide_graph_z) && graph_rows.valid &&
                 genlasso_graph_newton(wide ? nullptr : &AtA, 1.0 / sigma, p, graph_rows, freeidx, rhs,
                     &H0solve_fn, gf,
                     wide ? std::numeric_limits<double>::infinity()
                          : 0.5 * ((double)nf * p * p + (double)nf * nf * p + (double)nf * nf * nf / 3.0),
                     dzf, nullptr, wide ? &A : nullptr, nullptr, &xz)) {
        // Graph rows: vertex-Laplacian step (genlasso_graph_newton.h).
      } else if (wide_graph_z) {
        // The wide z-form has no p x p factor for the dense routes. Take the
        // gradient step scaled by a bound on the largest eigenvalue of
        // Hf = Cf H0^{-1} Cf': H0^{-1} <= sigma I, and ||Cf||^2 is at most
        // 1 + 2 max_v (sum of c^2 over the free rows at v) (Gershgorin on
        // Cf'Cf). The box line search below keeps it an ascent step.
        diag_work(Work::genlasso_gradient_fallback);
        VectorXd deg = VectorXd::Zero(p);
        for (int i : freeidx) {
          if (i < p) continue;
          const int e = i - p;
          if (graph_rows.a[e] < 0) continue;
          const double c2 = graph_rows.c[e] * graph_rows.c[e];
          deg(graph_rows.a[e]) += c2; deg(graph_rows.b[e]) += c2;
        }
        dzf = gf / (sigma * (1.0 + 2.0 * (p ? deg.maxCoeff() : 0.0)));
      } else if (compact_dense) {
        const double _tf = _gp ? glm_prof_now() : 0.0;
        // Keep the original row layout and free set, but never store dense C.
        std::vector<Eigen::Triplet<double>> entries;
        entries.reserve(Cs.nonZeros());
        for(int r=0;r<nf;++r)
          for(Eigen::SparseMatrix<double>::InnerIterator it(CsT,freeidx[r]);it;++it)
            entries.emplace_back(it.row(),r,it.value());
        Eigen::SparseMatrix<double> CfT(p,nf);
        CfT.setFromTriplets(entries.begin(),entries.end());CfT.makeCompressed();
        if(genlasso_large_free(nf,p)) {
          const double epsilon=genlasso_free_epsilon(CfT,H0llt);
          diag_work(Work::genlasso_coefficient_attempted);
          if(genlasso_coefficient_newton(H0_dense,H0llt,CfT,xz,gf,epsilon,dzf)) {
            diag_work(Work::genlasso_coefficient_accepted);
            diag_algorithm(Algorithm::genlasso_coefficient);
          } else {
            diag_work(Work::genlasso_coefficient_rejected);
            diag_work(Work::genlasso_operator_attempted);
            diag_algorithm(Algorithm::genlasso_operator);
            if(genlasso_operator_newton(CfT,H0llt,gf,epsilon,dzf))
              diag_work(Work::genlasso_operator_accepted);
            else {
              // Projected ascent with the existing box/descent search. No
              // oversized dense fallback; an exhausted solve remains subject
              // to the original outer KKT and iteration budget.
              diag_work(Work::genlasso_operator_exhausted);
              diag_work(Work::genlasso_gradient_fallback);
              dzf=gf/std::max(1.0,epsilon/1e-9);
            }
          }
        } else {
          // An edge block is affordable, or its dimension is at most 2p.
          // Bound the extra row-sized workspace; preserve the dense equations.
          const MatrixXd Cf=MatrixXd(CfT.transpose());
          MatrixXd Hf=Cf*H0solve_mat(Cf.transpose());
          const double epsilon=1e-9*std::max(1.0,Hf.diagonal().maxCoeff());
          Hf.diagonal().array()+=epsilon;
          dzf=Hf.llt().solve(gf);
        }
        if (_gp) glmgen_prof().t_fac_z += glm_prof_now() - _tf;
      } else {
        // ---- smaller dense mode-3 path: established equations -----
        const double _tf = _gp ? glm_prof_now() : 0.0;  // PROF (3a) dense free-set Hf build+LLT
        MatrixXd Cf(nf, p);
        if (dense_c) for (int r = 0; r < nf; ++r) Cf.row(r) = C.row(freeidx[r]);
        else {
          Cf.setZero();
          for (int r = 0; r < nf; ++r)
            for (Eigen::SparseMatrix<double>::InnerIterator it(CsT, freeidx[r]); it; ++it)
              Cf(r, it.row()) = it.value();
        }
        MatrixXd Hf = Cf * H0solve_mat(Cf.transpose()); // Cf H0^{-1} Cf^T
        double eps = 1e-9 * std::max(1.0, Hf.diagonal().maxCoeff());
        Hf.diagonal().array() += eps;                   // Levenberg
        dzf = Hf.llt().solve(gf);
        if (_gp) { glmgen_prof().t_fac_z += glm_prof_now() - _tf;
                   glmgen_prof().facz_hf++; }
      }
      std::vector<int> keep; keep.reserve(nf);
      for (int r = 0; r < nf; ++r) {
        const int i = freeidx[r];
        const double v = z(i) + dzf(r);
        const bool out = (z(i) >=  lam(i) - 1e-12 && v >  lam(i)) ||
                         (z(i) <= -lam(i) + 1e-12 && v < -lam(i));
        if (!out) keep.push_back(i);
      }
      // Repass rule. Dense designs (mode 3) always repass. After a graph
      // step the repass is cheap (SSNAL_GRAPH_REPASS=0 disables it). Without
      // a graph step, a repass requires another numerical factorization
      // and can require a new ordering, so it is used only for
      // a sparse design whose H0 = X'X + I/sigma is not diagonal. There, on
      // fusion graphs with many more rows than coefficients (all pairs of 46
      // groups, 6210 rows for 322 coefficients), every step without it
      // clipped 10 to 50 free rows, the line search accepted steps of 1e-9,
      // the inner loop stopped at rounding with a projected gradient near 1,
      // and the ALM ran to its 200 iteration limit with relative KKT
      // residuals of 1e-3 to 4e-2 (November 2026); with it the same points
      // certify in 8 outer iterations. Denoising (mode 1, A = I) and the GLM
      // identity gauge (mode 2 with diagonal H0 = W + I/sigma) do not repass:
      // on k-NN denoising (p = 1e4) the extra factorizations outweighed the
      // fewer Newton steps (149 s against 115 s), and on Poisson and binomial
      // trend filtering with x = NULL (p = 3000) they added about 6200
      // factorizations per path for no change in the Newton step count, 8 to
      // 17 percent of the time. SSNAL_SPARSE_REPASS=0 turns off the
      // sparse-design repass (A/B measurement).
      const bool repass = graph_step ? graph_repass_enabled()
          : (!is_identity && !(h0_is_sparse && (h0s_diagonal || !sparse_repass_enabled())));
      if (!repass || (int)keep.size() == nf || keep.empty()) break;
      diag_work(Work::genlasso_freeset_repass);
      freeidx.swap(keep); nf = (int)freeidx.size();
      }
      // line search on g, project to box
      auto gval = [&](const VectorXd& zz) {
        VectorXd r = d0 - Ct_mul(zz);
        return -0.5 * r.dot(H0solve_vec(r));
      };
      double g_old = -0.5 * rhs.dot(xz), step = 1.0;
      VectorXd znew = z;
      for (;;) {
        znew = z;
        for (int r = 0; r < nf; ++r) {
          double v = z(freeidx[r]) + step * dzf(r);
          v = std::min(std::max(v, -lam(freeidx[r])), lam(freeidx[r]));
          znew(freeidx[r]) = v;
        }
        const double g_new = gval(znew);
        const bool accepted = g_new >= g_old - 1e-14;
        if (accepted || step < 1e-10) {
          if (!accepted) diag_work(Work::line_search_exhausted);
          inner_at_rounding = std::abs(g_new - g_old) <= kRoundingG * (1.0 + std::abs(g_old));
          break;
        }
        step *= 0.5;
      }
      z = znew;
      if (inner_at_rounding) break;
    }
    VectorXd xnew = H0solve_vec(d0 - Ct_mul(z));
    // KKT (RAW scale): stationarity A^T(A xnew - b) + C^T z. Dispatch on design:
    //   mode 1 (A=I): A^T(A xnew - b) = xnew - b.
    //   mode 2 (sparse): AtA_sparse xnew - Atb.
    //   mode 3 (dense): A^T(A xnew - b) written INLINE (byte-identical).
    // The loss 1/2||A xnew - b||^2 feeds the certificate's gap term; mode 2
    // has only A'A and A'b, so the certificate falls back to its own scale.
    VectorXd grad_loss;
    double loss = -1.0;
    if (is_identity) {
      grad_loss = xnew-b;
      if (wid) { loss = 0.5*grad_loss.dot(obs_w->cwiseProduct(grad_loss)); grad_loss = obs_w->cwiseProduct(grad_loss); }
      else loss = 0.5*grad_loss.squaredNorm();
    } else if (centered) {
      grad_loss = centered->product(xnew) - xnew/sigma - Atb;
      loss = std::max(0.0, 0.5*xnew.dot(grad_loss) - 0.5*Atb.dot(xnew) + 0.5*b.squaredNorm());
    } else if (h0_is_sparse)
      grad_loss = (*AtAs)*xnew-Atb;
    else if (AtAd) {
      grad_loss=(*AtAd)*xnew-Atb;   // 1/2 x'A'Ax - b'Ax + 1/2 b'b with A'Ax = grad + A'b
      loss = std::max(0.0, 0.5*xnew.dot(grad_loss) - 0.5*Atb.dot(xnew) + 0.5*b.squaredNorm());
    } else {
      const double _tm = _gp ? glm_prof_now() : 0.0;  // PROF (4) KKT matvec A^T(A x - b)
      const VectorXd resid = A*xnew-b;
      grad_loss = A.transpose()*resid; loss = 0.5*resid.squaredNorm();
      if (_gp) glmgen_prof().t_matvec += glm_prof_now() - _tm;
    }
    double kkt_stat;   // steers the outer stop (see genlasso_kkt)
    kkt=genlasso_kkt(xnew,grad_loss,D,z.head(p),z.tail(m),lam1,lam2,Atb_scale,loss,&kkt_stat);
    const bool x_frozen = (xnew - x).lpNorm<Eigen::Infinity>() <=
        kRoundingG * (1.0 + x.lpNorm<Eigen::Infinity>());
    x = xnew;
    // KKT-only RELATIVE stop at the caller's tol (mirrors the y-form): the old
    // dx-gate existed only because a warm x false-triggers it; removing it makes
    // the z-form warm-startable across lambdas and GLM outer steps.
    if (kkt < tol) break;
    if (kkt_stat < tol && (++gap_steps > kGapSteps || !(kkt <= 0.5 * kkt_prev))) break;
    kkt_prev = kkt;
    frozen_outer = (inner_at_rounding && x_frozen) ? frozen_outer + 1 : 0;
    if (frozen_outer >= 3) break;
    // The wide z-form applies H0^{-1} by Woodbury, sigma I - sigma^2 A'(I +
    // sigma AA')^{-1} A, whose two terms cancel to about sigma ||AA'|| times
    // rounding; cap sigma as the y-form does (1e3). Tall and denoising
    // fits factor H0 directly and keep the 1e8 cap.
    sigma = std::min(sigma * 2.0, wide ? 1e3 : 1e8);
  }
  // Safeguard for the wide z-form: a point it leaves uncertified (or
  // non-finite, as on a design with a column scaled by 1e12, where the
  // Woodbury terms cancel completely) is re-solved by the y-form from the
  // original warm start; the smaller residual is kept.
  if (wide_graph_z && !(kkt <= tol)) {
    GenlassoResult yr = ssnal_genlasso_one_yform(A, b, D, lam1, lam2, x_in, z_in,
                                                 sigma0, tol, max_outer, max_inner, AAt, Dtp, &op);
    if (!(kkt <= yr.kkt)) return yr;
  }
  return GenlassoResult{ x, z, kkt, k, sigma };
}
#endif

// Path over lambda2 (lam1 = gamma * lam2), lambda descending.
//
// BOTH forms warm-start from the previous lambda's converged (x, z). This is
// safe because both outer stops are now KKT-only at the caller's tol: the
// z-form's old dx-gate (which a warm x would false-trigger) has been removed
// (A1), matching the y-form. Wide (n<p) y-form: the dual y is re-zeroed inside
// ssnal_genlasso_one_yform each call; only (x, z2) carry over.
// `stop` threads glmnet-parity dfmax/pmax/fdev/devmax path truncation into all
// three per-lambda loops below, mirroring ssnal_engine.h's ssnal_solve_path:
// df/ever_active are always cheap (just the beta nonzero mask), so computed
// unconditionally; the deviance is the Gaussian RSS ||A x - b||^2 on the SAME
// (raw, unstandardized) A/b the genlasso oracle already solves on -- the
// penalty differs from the lasso, the loss does not -- and is GATED behind
// stop.needs_deviance() so it costs nothing when devmax/fdev can't fire.
// Unlike ssnal_solve_path, there is no separate SsnalPathResult::nfit: `out`
// is only ever pushed up to and including the lambda that trips should_stop,
// so its size() already IS the retained-column count the caller needs.
// Face of a generalized-lasso point (PathStop::first_face): a hash of the
// signs of the duals at their bounds, z1_j = +-lam1 (active coefficients;
// none when lam1 = 0) and z2_i = +-lam2 (rows of D that are not fused). The
// engines project the duals onto their boxes, so a dual at its bound is
// exactly at it.
inline unsigned long long genlasso_face_signature(const VectorXd& z, int p, double lam1, double lam2) {
  unsigned long long h = 1469598103934665603ULL;          // FNV-1a
  auto mix = [&](long long v) {
    for (int k = 0; k < 8; ++k) { h ^= (unsigned long long)((v >> (8 * k)) & 0xff); h *= 1099511628211ULL; }
  };
  for (int i = 0; i < (int)z.size(); ++i) {
    const double bound = i < p ? lam1 : lam2;
    if (!(bound > 0.0)) continue;
    if (z(i) >= bound) mix(2LL * i + 1); else if (z(i) <= -bound) mix(2LL * i);
  }
  return h;
}

std::vector<GenlassoResult> ssnal_genlasso_path(
    const MatrixXd& A, const VectorXd& b,
    const Eigen::SparseMatrix<double>& D,
    const VectorXd& lambda, double gamma,
    double sigma0, double tol, int max_outer, int max_inner,
    bool is_identity = false,                            // A = I (denoising): mode 1
    const Eigen::SparseMatrix<double>* Xsparse = nullptr,  // sparse A: mode 2
    PathStop stop = PathStop(),
    // Warm start for a path that continues a predicted prefix
    // (genlasso_predictor.h): initial (x, z), the prefix's ever-active mask,
    // and the index of lambda(0) in the caller's path for the diagnostics.
    const VectorXd* x0 = nullptr, const VectorXd* z0 = nullptr,
    const std::vector<char>* seen0 = nullptr, int j0 = 0,
    const VectorXd* obs_w = nullptr);
#ifdef SPARSENAL_DEFINE_GENLASSO
std::vector<GenlassoResult> ssnal_genlasso_path(
    const MatrixXd& A, const VectorXd& b,
    const Eigen::SparseMatrix<double>& D,
    const VectorXd& lambda, double gamma,
    double sigma0, double tol, int max_outer, int max_inner,
    bool is_identity,                            // A = I (denoising): mode 1
    const Eigen::SparseMatrix<double>* Xsparse,  // sparse A: mode 2
    PathStop stop,
    // Warm start for a path that continues a predicted prefix
    // (genlasso_predictor.h): initial (x, z), the prefix's ever-active mask,
    // and the index of lambda(0) in the caller's path for the diagnostics.
    const VectorXd* x0, const VectorXd* z0,
    const std::vector<char>* seen0, int j0,
    const VectorXd* obs_w) {             // mode 1 observation weights
  const int p = is_identity ? (int)D.cols() :
      (Xsparse ? (int)Xsparse->cols() : (int)A.cols());
  const int m = D.rows();
  const int n = is_identity ? p :
      (Xsparse ? (int)Xsparse->rows() : (int)A.rows());
  const Eigen::SparseMatrix<double> Dt = D.transpose();   // hoisted once (D fixed)
  GenlassoOperator op(D);

  std::vector<GenlassoResult> out;
  out.reserve(lambda.size());
  VectorXd x = (x0 && x0->size() == p) ? *x0 : VectorXd(VectorXd::Zero(p));
  VectorXd z = (z0 && z0->size() == p + m) ? *z0 : VectorXd(VectorXd::Zero(p + m));
  // Ever-active mask for pmax: columns nonzero at ANY lambda solved so far,
  // shared across whichever single mode below actually runs.
  std::vector<char> seen = (seen0 && (int)seen0->size() == p) ? *seen0 : std::vector<char>(p, 0);

  // ---- DENOISING (mode 1, A = I): sparse-free-set z-form, NO AtA -----------
  if (is_identity) {
    for (int j = 0; j < lambda.size(); ++j) {
      DiagnosticPoint diagnostic_point(j + j0);
      GenlassoResult r = ssnal_genlasso_one(
          A, b, D, gamma * lambda(j), lambda(j),
          x, z, sigma0, tol, max_outer, max_inner, nullptr, &Dt,
          /*is_identity=*/true, nullptr, nullptr, nullptr, nullptr, obs_w, &op);
      out.push_back(r);
      x = r.beta; z = r.z;

      int df = 0;
      for (int i = 0; i < p; ++i) if (x(i) != 0.0) { ++df; seen[i] = 1; }
      int ever_active = 0;
      for (int i = 0; i < p; ++i) ever_active += seen[i];
      // A = I here, so A x - b = x - b; no matvec either way.
      const double dev = !stop.needs_deviance() ? 0.0 : obs_w
          ? (obs_w->array() * (x - b).array().square()).sum() : (x - b).squaredNorm();
      if (stop.should_stop(df, ever_active, dev, out.back().kkt <= tol,
                           stop.first_face(genlasso_face_signature(z, p, gamma * lambda(j), lambda(j)), out.back().kkt <= tol))) break;
    }
    return out;
  }

  // ---- SPARSE DESIGN (mode 2): sparse AtA, sparse-free-set saddle z-form ----
  if (Xsparse != nullptr) {
    if(n<p && genlasso_operator_route(n,p,m)) {
      // Keep a raw CSC design in the wide y-form; forming X'X before shape
      // dispatch or converting X to dense defeats the product-based route.
      const SparseAffineDesign design=uncentered_design(*Xsparse);
      for(int j=0;j<lambda.size();++j) {
        DiagnosticPoint diagnostic_point(j + j0);
        GenlassoResult r=ssnal_genlasso_one_yform(design,b,D,gamma*lambda(j),lambda(j),
            x,z,sigma0,tol,max_outer,max_inner,nullptr,&Dt,&op);
        out.push_back(r);x=r.beta;z=r.z;
        int df=0;
        for(int i=0;i<p;++i)if(x(i)!=0.0){++df;seen[i]=1;}
        int ever_active=0;for(int i=0;i<p;++i)ever_active+=seen[i];
        const double dev=stop.needs_deviance() ? (design*x-b).squaredNorm() : 0.0;
        if(stop.should_stop(df,ever_active,dev,out.back().kkt<=tol,
                            stop.first_face(genlasso_face_signature(z,p,gamma*lambda(j),lambda(j)),out.back().kkt<=tol)))break;
      }
      return out;
    }
    if(n<p) {
      diag_dense_fallback();
      const MatrixXd Ad=MatrixXd(*Xsparse);
      return ssnal_genlasso_path(Ad,b,D,lambda,gamma,sigma0,tol,max_outer,max_inner,
          false,nullptr,stop,x0,z0,seen0,j0);
    }
    Eigen::SparseMatrix<double> AtAs = pruned_product(Xsparse->transpose(), *Xsparse);
    AtAs.makeCompressed();
    // Fill-check: a sparse X whose Gram is dense gains nothing from the saddle and
    // pays the LDLT overhead. When the Gram fill exceeds 25% of p^2, take the
    // dense coefficient-Gram z-form (mode 3) below, without densifying X.
    const double fill = (double)AtAs.nonZeros();
    if (n >= p && fill <= 0.25 * (double)p * (double)p) {
      const VectorXd Atb = Xsparse->transpose() * b;     // A^T b (dense A is dummy)
      const double bb = b.squaredNorm();
      for (int j = 0; j < lambda.size(); ++j) {
        DiagnosticPoint diagnostic_point(j + j0);
        GenlassoResult r = ssnal_genlasso_one(
            A, b, D, gamma * lambda(j), lambda(j),
            x, z, sigma0, tol, max_outer, max_inner, nullptr, &Dt,
            /*is_identity=*/false, &AtAs, &Atb, nullptr, nullptr, nullptr, &op);
        out.push_back(r);
        x = r.beta; z = r.z;

        int df = 0;
        for (int i = 0; i < p; ++i) if (x(i) != 0.0) { ++df; seen[i] = 1; }
        int ever_active = 0;
        for (int i = 0; i < p; ++i) ever_active += seen[i];
        // ||X x - b||^2 = x'AtAs x - 2 x'Atb + bb, O(p^2)-ish via the already
        // -formed sparse Gram, never touching Xsparse with a fresh O(nnz) matvec.
        const double dev = stop.needs_deviance()
            ? (x.dot(AtAs * x) - 2.0 * x.dot(Atb) + bb) : 0.0;
        if (stop.should_stop(df, ever_active, dev, out.back().kkt <= tol,
                             stop.first_face(genlasso_face_signature(z, p, gamma * lambda(j), lambda(j)), out.back().kkt <= tol))) break;
      }
      return out;
    }
    // Dense coefficient Gram (tall, Gram fill above 25%): the mode-3 dense
    // z-form, with A'A taken from the sparse product already formed above
    // instead of from an n x p dense copy of X. The equations are those of the
    // dense tall path, which also passes its path-level Gram to the engine
    // (H0 factors and the Gram form of the KKT); the deviance is evaluated
    // from the CSC design. Only the n x p copy and its O(n p^2) dense Gram
    // product are removed.
    diag_dense_fallback();
    {
      MatrixXd AtA = MatrixXd(AtAs);
      AtA.triangularView<Eigen::StrictlyUpper>() = AtA.transpose();
      { Eigen::SparseMatrix<double> release; AtAs.swap(release); }
      const VectorXd Atb = Xsparse->transpose() * b;
      const MatrixXd dummy = MatrixXd::Zero(1, 1);
      GenlassoH0Cache h0cache(&AtA);
      for (int j = 0; j < lambda.size(); ++j) {
        DiagnosticPoint diagnostic_point(j + j0);
        GenlassoResult r = ssnal_genlasso_one(
            dummy, b, D, gamma * lambda(j), lambda(j),
            x, z, sigma0, tol, max_outer, max_inner, nullptr, &Dt, false, nullptr,
            &Atb, &AtA, &h0cache, nullptr, &op);
        out.push_back(r);
        x = r.beta; z = r.z;
        int df = 0;
        for (int i = 0; i < p; ++i) if (x(i) != 0.0) { ++df; seen[i] = 1; }
        int ever_active = 0;
        for (int i = 0; i < p; ++i) ever_active += seen[i];
        const double dev = stop.needs_deviance() ? ((*Xsparse) * x - b).squaredNorm() : 0.0;
        if (stop.should_stop(df, ever_active, dev, out.back().kkt <= tol,
                             stop.first_face(genlasso_face_signature(z, p, gamma * lambda(j), lambda(j)), out.back().kkt <= tol))) break;
      }
      return out;
    }
  }

  // ---- DENSE DESIGN (mode 3): UNCHANGED shape dispatch ---------------------
  const bool wide = (n < p);                   // warm starts target the wide y-form
  MatrixXd AAt;                                // n x n, only when wide and affordable
  const MatrixXd* AAtp = nullptr;
  if (wide && n <= GENLASSO_AAT_NMAX && !genlasso_operator_route(n,p,m)) {
    AAt.noalias() = A * A.transpose();         // path-level constant for lam1 == 0
    AAtp = &AAt;
  }
  // Tall: A^T A and A^T b are path-level constants; form them once instead of
  // once per lambda inside ssnal_genlasso_one.
  MatrixXd AtA;
  VectorXd Atb;
  if (!wide) { AtA.noalias() = A.transpose() * A; Atb = A.transpose() * b; }
  GenlassoH0Cache h0cache(&AtA);
  for (int j = 0; j < lambda.size(); ++j) {
    DiagnosticPoint diagnostic_point(j + j0);
    // tall now warm-starts too (A1): the z-form stop is KKT-only, so the
    // dx-gate that forced cold restarts is gone.
    GenlassoResult r = ssnal_genlasso_one(
        A, b, D, gamma * lambda(j), lambda(j),
        x, z, sigma0, tol, max_outer, max_inner, AAtp, &Dt, false, nullptr,
        wide ? nullptr : &Atb, wide ? nullptr : &AtA, wide ? nullptr : &h0cache, nullptr, &op);
    out.push_back(r);
    x = r.beta; z = r.z;   // seed next lambda, both regimes (A1); the dual y is
                           // re-zeroed and z box-clamped inside the solvers

    int df = 0;
    for (int i = 0; i < p; ++i) if (x(i) != 0.0) { ++df; seen[i] = 1; }
    int ever_active = 0;
    for (int i = 0; i < p; ++i) ever_active += seen[i];
    // The gated O(n p) matvec gives the deviance (tall paths also hold AtA,
    // but the direct residual avoids its cancellation) -- paid only when a
    // devmax/fdev rule can actually fire.
    const double dev = stop.needs_deviance() ? (A * x - b).squaredNorm() : 0.0;
    if (stop.should_stop(df, ever_active, dev, out.back().kkt <= tol,
                         stop.first_face(genlasso_face_signature(z, p, gamma * lambda(j), lambda(j)), out.back().kkt <= tol))) break;
  }
  return out;
}
#endif

} // namespace sparsenal
#endif
