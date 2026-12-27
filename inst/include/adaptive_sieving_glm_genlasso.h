#ifndef SPARSENAL_ADAPTIVE_SIEVING_GLM_GENLASSO_H
#define SPARSENAL_ADAPTIVE_SIEVING_GLM_GENLASSO_H

#include "sparsenal_types.h"
#include "families.h"
#include "glm_solve.h"            // glm_link_is_canonical
#include "glm_genlasso_solve.h"   // glm_genlasso_path (reduced IRLS+intercept engine)
#include "genlasso_reduce.h"
#include "null_basis.h"
#include "genlasso_graph_newton.h"   // GraphRows, incidence_ls_dual
#include <Eigen/SparseCore>
#include <Eigen/SparseQR>
#include <vector>
#include <algorithm>
#include <cmath>
#include <limits>

namespace sparsenal {

// ---------------------------------------------------------------------------
// Adaptive Sieving (AS) for the GLM generalized lasso
//   min_beta  deviance(A beta + a0 + off) + lambda ||D beta||_1     (gamma = 0).
//
// This is the GLM analogue of the Gaussian genlasso AS (adaptive_sieving_
// genlasso.h) and the GLM-lasso AS (adaptive_sieving_glm.h). It combines the
// two cleanly:
//
//   * working-set growth, reduce(I) = genlasso_reduce, the
//     dual recovery (D^T z2 = -g with z2_I fixed) and the FULL-dual-feasibility
//     termination are taken UNCHANGED from the Gaussian genlasso AS -- only the
//     gradient g changes;
//   * g is the GLM WEIGHTED gradient g = A^T grad_loss(beta) at the expanded
//     beta and the profiled intercept a0, computed with the SAME family-callback
//     expression as adaptive_sieving_glm.h (canonical fast path vs mu_eta/
//     variance, prior weights, sign). The ONE difference vs the GLM-lasso AS
//     gradient is the 1/n scaling: the GLM-genlasso ENGINE uses the RAW
//     convention (NO 1/n; see glm_genlasso_solve.h), so the gradient and the
//     box threshold lambda must both be raw. We therefore drop the 1/n here so
//     g, the recovered z2, and the box |z2| <= lambda are all on the engine's
//     scale -- exactly the scale at which the engine certifies optimality.
//
//   * the reduced solve REUSES the existing GLM-genlasso engine glm_genlasso_
//     path on the reduced design (AN, DIN) with a single-element lambda; IRLS +
//     intercept profiling happen inside that call. Its final reduced dual
//     z = [z1 (k); z2 (|I|)] is captured (z_last) so the active-row duals z2_I
//     can be FIXED exactly as the Gaussian AS fixes them from ssnal_genlasso_one.
//
// TERMINATION = full GLM dual-feasibility: grow I until no dropped row has a
// recovered |z2_i| > lambda. This is the exactness anchor (independent of
// violation-ranking quality); at termination beta == the full-solve path.
// ---------------------------------------------------------------------------

struct GlmGenlassoPathResult {
  MatrixXd beta;          // p x nl
  VectorXd a0;            // nl
  VectorXd kkt;           // full GLM stationarity residual per lambda
  std::vector<int> iter;  // total IRLS iterations across AS rounds per lambda
  MatrixXd z2;            // full-length z2 per lambda (m x nl), the duality-gap hint
};

template <typename Design>
struct GlmGenlassoSievePolicyT {
  Design A;
  VectorXd y;
  VectorXd pw;                       // prior weights
  VectorXd off;                      // offset
  int code;
  fglm::FamilyParams params;
  Eigen::SparseMatrix<double> D;     // m x p
  Eigen::SparseMatrix<double> Dt;    // p x m (hoisted once)
  int n_, p_, m_;
  GraphRows graph_rows;              // incidence rows: Laplacian dual recovery

  GlmGenlassoSievePolicyT(const Design& A_, const VectorXd& y_,
                         const VectorXd& pw_, const VectorXd& off_, int code_,
                         const fglm::FamilyParams& params_,
                         const Eigen::SparseMatrix<double>& D_)
      : A(A_), y(y_), pw(pw_), off(off_), code(code_), params(params_),
        D(D_), Dt(D_.transpose()),
        n_(A_.rows()), p_(A_.cols()), m_(D_.rows()) {
    graph_rows.init(D);
  }

  int p() const { return p_; }
  int m() const { return m_; }

  // Full-problem GLM weighted gradient g = A^T grad_loss(beta) at the EXPANDED
  // beta and intercept a0, using the SAME family-callback expression as
  // adaptive_sieving_glm.h:: full_gradient, EXCEPT NO 1/n (the GLM-genlasso
  // engine uses the raw convention; see header note above).
  //   eta = a0 + A beta + off,  mu = linkinv(eta)
  //   canonical links:  g = A^T [ pw .* (mu - y) ]
  //   else:             g = A^T [ pw .* (mu - y) .* mu_eta / variance ]
  VectorXd full_gradient(const VectorXd& beta_full, double a0) const {
    VectorXd eta = a0 * VectorXd::Ones(n_) + off +
        design_support_product(A, beta_full);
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
    return A.transpose() * resid;   // RAW: no 1/n
  }

  // reduce(I) -> N, AN, DIN via genlasso_reduce.
  GenlassoReduced reduce(const std::vector<int>& I) const {
    return genlasso_reduce(A, D, I);
  }

  // expand: beta = N gamma (length p).
  VectorXd expand(const GenlassoReduced& red, const VectorXd& gamma) const {
    return red.N * gamma;
  }

  // Project a full-length warm beta onto the reduced coordinates gamma so the
  // reduced solve resumes the SAME solution branch as the previous lambda:
  //   gamma = argmin ||N gamma - beta_warm|| = (N^T N)^{-1} N^T beta_warm.
  // For the general (orthonormal-column) null basis N^T N = I, so this is just
  // N^T beta_warm; for the structured (disjoint-indicator) basis N^T N is the
  // diagonal of component sizes, so it is the per-block average — both correct.
  VectorXd project_gamma(const GenlassoReduced& red,
                         const VectorXd& beta_warm) const {
    const int k = (int)red.N.cols();
    if (k == 0) return VectorXd();
    VectorXd Ntb = red.N.transpose() * beta_warm;
    Eigen::SparseMatrix<double> NtN = pruned_product(red.N.transpose(), red.N);
    NtN.makeCompressed();
    Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt(NtN);
    if (ldlt.info() == Eigen::Success) {
      VectorXd g = ldlt.solve(Ntb);
      if (ldlt.info() == Eigen::Success) return g;
    }
    return Ntb;   // fallback (orthonormal N: exact anyway)
  }

  // Solve the reduced GLM generalized lasso on (AN, DIN) at lambda via the
  // EXISTING engine (single-element lambda), WARM-STARTED from the projected
  // previous-lambda beta and intercept (pins the solution branch). IRLS +
  // intercept profiling happen inside. Returns the reduced primal gamma
  // (= path.beta col 0), profiled a0, engine KKT, IRLS iters, dual z=[z1;z2].
  GlmGenlassoPath solve_reduced(const GenlassoReduced& red, double lam,
                                double sigma0, double tol, int max_irls,
                                int max_outer, int max_inner,
                                const VectorXd& gamma_warm, double a0_warm,
                                bool have_warm) const {
    VectorXd lamv(1); lamv(0) = lam;
    if (have_warm && gamma_warm.size() == red.AN.cols()) {
      return glm_genlasso_path(red.AN, y, pw, off, code, params, red.DIN, lamv,
                               /*gamma=*/0.0, sigma0, tol, max_irls, max_outer,
                               max_inner, &gamma_warm, &a0_warm, nullptr);
    }
    return glm_genlasso_path(red.AN, y, pw, off, code, params, red.DIN, lamv,
                             /*gamma=*/0.0, sigma0, tol, max_irls, max_outer,
                             max_inner);
  }

  // recover z2 (length m): active rows i in I are FIXED to z2_active; dropped
  // rows recovered by min-norm LS of D_Ic^T z2_Ic = -g - D_I^T z2_I (chains
  // included; see GenlassoSievePolicy::recover_z2). IDENTICAL to
  // GenlassoSievePolicy::recover_z2 -- only the gradient g feeding it is GLM.
  void recover_z2(const VectorXd& g, const std::vector<int>& I,
                  const VectorXd& z2_active, VectorXd& z2) const {
    z2.setZero(m_);
    std::vector<char> inI(m_, 0);
    for (int t = 0; t < (int)I.size(); ++t) { inI[I[t]] = 1; z2(I[t]) = z2_active(t); }
    std::vector<int> Ic; Ic.reserve(m_);
    for (int i = 0; i < m_; ++i) if (!inI[i]) Ic.push_back(i);
    if (Ic.empty()) return;
    VectorXd rhs = -g - Dt * z2;
    VectorXd zl;
    if (incidence_ls_dual(graph_rows, Ic, p_, rhs, zl)) {
      for (int c = 0; c < (int)Ic.size(); ++c) z2(Ic[c]) = zl(c);
      return;
    }
    Eigen::SparseMatrix<double> DicT(p_, (int)Ic.size());
    {
      std::vector<Eigen::Triplet<double>> trip; trip.reserve(Dt.nonZeros());
      for (int c = 0; c < (int)Ic.size(); ++c)
        for (Eigen::SparseMatrix<double>::InnerIterator it(Dt, Ic[c]); it; ++it)
          trip.emplace_back((int)it.row(), c, it.value());
      DicT.setFromTriplets(trip.begin(), trip.end());
      DicT.makeCompressed();
    }
    Eigen::SparseQR<Eigen::SparseMatrix<double>, Eigen::COLAMDOrdering<int>> qr;
    qr.compute(DicT);
    VectorXd zic = qr.solve(rhs);
    for (int c = 0; c < (int)Ic.size(); ++c) z2(Ic[c]) = zic(c);
  }

  // init_set: carry previous I plus any row whose previously-recovered dual now
  // exceeds the (smaller) new box. IDENTICAL to GenlassoSievePolicy::init_set.
  std::vector<int> init_set(const std::vector<int>& prev_I,
                            const VectorXd& z2_prev, double lam) const {
    std::vector<char> inI(m_, 0);
    std::vector<int> I;
    for (int i : prev_I) if (!inI[i]) { inI[i] = 1; I.push_back(i); }
    const double vthr = lam * (1.0 + 1e-9);
    if (z2_prev.size() == m_) {
      std::vector<std::pair<double,int>> cand;
      for (int i = 0; i < m_; ++i)
        if (!inI[i] && std::abs(z2_prev(i)) > vthr)
          cand.push_back({std::abs(z2_prev(i)), i});
      std::sort(cand.begin(), cand.end(), std::greater<>());
      for (auto& c : cand) { inI[c.second] = 1; I.push_back(c.second); }
    }
    std::sort(I.begin(), I.end());
    return I;
  }

  // violations: rows i not in I with |z2_i| > lam (box-infeasible), worst-first.
  std::vector<int> violations(const VectorXd& z2, const std::vector<char>& inI,
                              double lam) const {
    const double vthr = lam * (1.0 + 1e-9);
    std::vector<int> viol;
    for (int i = 0; i < m_; ++i)
      if (!inI[i] && std::abs(z2(i)) > vthr) viol.push_back(i);
    std::sort(viol.begin(), viol.end(),
        [&](int a, int c) { return std::abs(z2(a)) > std::abs(z2(c)); });
    return viol;
  }

  // grow: add worst violators, geometric-doubling cap at current |I| (>=1).
  std::vector<int> grow(const std::vector<int>& I,
                        const std::vector<int>& viol_in) const {
    std::vector<int> viol = viol_in;
    const int cap = std::max((int)I.size(), 1);
    if ((int)viol.size() > cap) viol.resize(cap);
    return viol;
  }
};

// ---------------------------------------------------------------------------
// GLM genlasso AS path driver. Mirrors as_genlasso_solve_path's loop structure
// but threads the GLM reduced solve (IRLS + intercept inside) and the GLM
// gradient. Termination on FULL GLM box-feasibility (the exactness anchor).
// ---------------------------------------------------------------------------
using GlmGenlassoSievePolicy = GlmGenlassoSievePolicyT<MatrixXd>;

template <typename Design>
inline GlmGenlassoPathResult glm_as_genlasso_solve_path(
    const GlmGenlassoSievePolicyT<Design>& pol, const VectorXd& lambda, double sigma0,
    double tol, int max_irls, int max_outer, int max_inner,
    const Eigen::MatrixXd& warm_beta = Eigen::MatrixXd()) {
  const int p = pol.p();
  const int m = pol.m();
  const int nl = (int)lambda.size();

  GlmGenlassoPathResult out;
  out.beta = MatrixXd::Zero(p, nl);
  out.a0 = VectorXd::Zero(nl);
  out.kkt = VectorXd::Zero(nl);
  out.iter.assign(nl, 0);
  out.z2 = MatrixXd::Constant(m, nl, std::numeric_limits<double>::quiet_NaN());

  // Optional external warm start: column j overrides the full-length warm primal
  // beta_warm for lambda_j (the driver projects it to reduced gamma via
  // project_gamma) AND seeds the initial working set from its active D-rows. The
  // intercept warm a0_warm continues to carry. Empty -> fully inert.
  const bool use_warm_ext = (warm_beta.cols() == nl && warm_beta.rows() == p);
  const double warm_jump_thr = 1e-9;

  std::vector<int> I_prev;             // empty at the first lambda
  VectorXd z2_prev = VectorXd::Zero(m);
  VectorXd beta_warm = VectorXd::Zero(p);   // full-length warm primal across lambdas
  double a0_warm = 0.0;
  bool have_warm = false;                   // cold at the very first lambda

  for (int j = 0; j < nl; ++j) {

    DiagnosticPoint diagnostic_point(j);
    const double lam = lambda(j);
    std::vector<int> I = pol.init_set(I_prev, z2_prev, lam);
    if (use_warm_ext) {
      // Override the full-length warm primal with the supplied column; project to
      // gamma happens below. Seed the working set from D beta_warm's active rows.
      beta_warm = warm_beta.col(j);
      have_warm = true;
      VectorXd Dbeta = pol.D * beta_warm;
      std::vector<char> inI0(m, 0);
      for (int i : I) inI0[i] = 1;
      for (int i = 0; i < m; ++i)
        if (!inI0[i] && std::abs(Dbeta(i)) > warm_jump_thr) { inI0[i] = 1; I.push_back(i); }
      std::sort(I.begin(), I.end());
    }
    std::vector<char> inI(m, 0);
    for (int i : I) inI[i] = 1;

    int total_iter = 0;
    VectorXd beta_full = VectorXd::Zero(p);
    VectorXd z2_full = VectorXd::Zero(m);
    double a0 = 0.0;
    double kkt = std::numeric_limits<double>::infinity();

    while (true) {

      diag_work(Work::sieve_rounds); diag_algorithm(Algorithm::adaptive_sieving);
      GenlassoReduced red = pol.reduce(I);
      // Project the carried full-length warm primal onto the current reduced
      // coordinates so the engine resumes the same branch (critical when the
      // problem is non-unique, e.g. tiny lambda + quasi-separated binomial).
      VectorXd gamma_warm = have_warm ? pol.project_gamma(red, beta_warm)
                                      : VectorXd();
      GlmGenlassoPath r = pol.solve_reduced(red, lam, sigma0, tol, max_irls,
                                            max_outer, max_inner, gamma_warm,
                                            a0_warm, have_warm);
      total_iter += r.iter.empty() ? 0 : r.iter[0];
      VectorXd gamma = r.beta.col(0);
      beta_full = pol.expand(red, gamma);
      a0 = r.a0(0);
      // Reconstruct a full dual, then certify the original expanded model.
      // GLM full gradient at the expanded (beta, a0) -- this is the GLM stationarity
      // gradient the recovered dual must balance.
      VectorXd g = r.domain.dual.size() ? VectorXd(pol.A.transpose()*r.domain.dual)
                                        : pol.full_gradient(beta_full, a0);

      // active-row duals from the reduced solve: z_last = [z1 (k); z2 (|I|)];
      // the tail is z2 on the active D-rows in I's (sorted) order (DIN preserves I).
      const int nI = (int)I.size();
      VectorXd z2_active = (nI > 0 && r.z_last.size() >= nI)
                               ? VectorXd(r.z_last.tail(nI)) : VectorXd::Zero(nI);
      pol.recover_z2(g, I, z2_active, z2_full);
      VectorXd dual=VectorXd::Zero(p+m); dual.tail(m)=z2_full;
      kkt=glm_genlasso_kkt(pol.A,pol.y,pol.pw,pol.off,pol.code,pol.params,
          pol.D,0.0,lam,beta_full,a0,dual,nullptr,&r.domain);

      std::vector<int> viol = pol.violations(z2_full, inI, lam);
      if (viol.empty()) break;          // no box violation -> full GLM dual-feasible
      std::vector<int> add = pol.grow(I, viol);
      bool grew = false;
      for (int i : add) if (!inI[i]) { inI[i] = 1; I.push_back(i); grew = true; }
      if (!grew)
        Rcpp::stop("AS GLM genlasso: working set failed to grow with unresolved violations");
      std::sort(I.begin(), I.end());
    }

    if (!std::isfinite(kkt) || kkt>tol) {
      VectorXd dual=VectorXd::Zero(p+m); dual.tail(m)=z2_full;
      VectorXd lamv(1); lamv(0)=lam;
      const auto full=glm_genlasso_path(pol.A,pol.y,pol.pw,pol.off,pol.code,
          pol.params,pol.D,lamv,0.0,sigma0,tol,max_irls,max_outer,max_inner,
          &beta_full,&a0,&dual);
      beta_full=full.beta.col(0); a0=full.a0(0); kkt=full.kkt(0);
      z2_full=full.z_last.tail(m); total_iter+=full.iter[0];
    }
    out.beta.col(j) = beta_full;
    out.a0(j) = a0;
    out.kkt(j) = kkt;
    if (z2_full.size() == m) out.z2.col(j) = z2_full;
    out.iter[j] = total_iter;

    I_prev = I;
    z2_prev = z2_full;
    beta_warm = beta_full;     // carry full-length primal + intercept to next lambda
    a0_warm = a0;
    have_warm = true;
  }
  return out;
}

}  // namespace sparsenal

#endif  // SPARSENAL_ADAPTIVE_SIEVING_GLM_GENLASSO_H
