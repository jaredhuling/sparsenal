#ifndef SPARSENAL_GLM_GAP_REFIT_H
#define SPARSENAL_GLM_GAP_REFIT_H
// GLM duality-gap helpers of R/genlasso-gap.R (.genlasso_glm_gap), shared by
// the R-callable exports in src/fusion_certificates.cpp and the C++ local-gap
// certificate of the nonconvex generalized penalties (ncg_local_gap.h).
#include "glm_lasso_certificate.h"   // glm_eval_at_eta, glm_lasso_fenchel_young
#include <Eigen/OrderingMethods>
#include <limits>
#include <vector>

namespace sparsenal {

// Rounding scale of the computed scores u_i = pw_i (mu_i - y_i) mu'_i / V_i
// (raw): the difference mu_i - y_i is formed from numbers of size |mu_i| +
// |y_i|, and eta_i itself carries a rounding of eps |eta_i|, which moves u_i
// by w_i eps |eta_i| (w_i = pw_i mu'_i^2 / V_i). So
//   uscale_i = w_i ((|mu_i| + |y_i|) / |mu'_i| + |eta_i|),
// and |fl(u_i) - u_i| is a small multiple of eps uscale_i (the scale of the
// null(D) residual check for GLM fits).
inline VectorXd glm_score_scale(const GlmLassoEval& e, const VectorXd& y) {
  const int n = e.eta.size();
  VectorXd s(n);
  for (int i = 0; i < n; ++i) {
    const double me = std::abs(e.me(i));
    s(i) = e.w(i) * ((me > 0 ? (std::abs(e.mu(i)) + std::abs(y(i))) / me : 0.0) + std::abs(e.eta(i)));
    if (!std::isfinite(s(i))) s(i) = 0.0;
  }
  return s;
}

struct GlmGapRefit {
  bool valid = false, score_ok = false;
  VectorXd eta, uscale, delta, u;   // u raw scale
  double loss0 = 0.0, loss = 0.0, score = 0.0;   // raw scale
};

// Minimize sum_i phi_i(eta0_i + (M delta)_i + off_i) + lin'delta, phi_i = 1/2 pw_i
// dev_i, over delta, by Fisher scoring with step halving as
// glm_lasso_refit_unpenalized. M (n x k) holds the intercept and the images
// A N of a basis of null(D), the directions the penalty does not see (lin
// empty), or the intercept and A itself with lin = (0, t) for the Lagrangian
// dual point of R/genlasso-gap.R. Returns eta = eta0 + M delta (without
// offset), delta, u = phi'(eta + off) (raw scale, no 1/n), the loss before
// and after, and the largest remaining score |M'u + lin|_inf relative to
// sum |u_i|.
inline GlmGapRefit glm_gap_refit(const Eigen::Ref<const MatrixXd>& M,
    const VectorXd& eta0, const VectorXd& yv, const VectorXd& pwv, const VectorXd& offv,
    int code, const fglm::FamilyParams& params, const VectorXd& lv, int max_iter = 50) {
  GlmGapRefit out;
  const int n = eta0.size(), k = M.cols();
  // Fisher scoring works in units of 1/n (glm_eval_at_eta); the linear term too.
  const VectorXd lvn = lv / (double)n;
  auto eval = [&](const VectorXd& eta) { return glm_eval_at_eta(yv, pwv, code, params, VectorXd(eta + offv)); };
  VectorXd eta = eta0, delta_total = VectorXd::Zero(k);
  GlmLassoEval e = eval(eta);
  if (!e.valid) return out;
  const double loss0 = e.loss;
  double obj = e.loss;                         // loss + lin'delta (1/n units)
  VectorXd grad = k ? VectorXd(M.transpose() * e.u + lvn) : VectorXd();
  // Forward-error scale of the computed scores M'u + lin (raw units; Higham
  // 2002, section 3.1): column j of M'u is a length-n dot product, computed
  // with error at most n eps sum_i |M_ij| |u_i|, and each u_i itself carries
  // a rounding error of order eps uscale_i (glm_score_scale). The refit stops,
  // and the scores count as vanished, when every |(M'u + lin)_j| is within
  // twice that (a fixed 1e-12 sum |u_i| could be
  // unreachable at large n).
  const double eps = std::numeric_limits<double>::epsilon();
  const MatrixXd Mabs = M.cwiseAbs();
  auto score_ok = [&](const GlmLassoEval& ee, const VectorXd& g) {
    if (k == 0) return true;
    const VectorXd uabs = (ee.u * (double)n).cwiseAbs();
    const VectorXd usc = glm_score_scale(ee, yv);
    const VectorXd thr = 2.0 * eps * ((double)n * (Mabs.transpose() * uabs) + Mabs.transpose() * usc +
                                      lv.cwiseAbs());
    return ((g * (double)n).cwiseAbs().array() <= thr.array()).all();
  };
  for (int it = 0; it < max_iter && k > 0; ++it) {
    if (!(grad.cwiseAbs().maxCoeff() > 1e-15 * e.u.cwiseAbs().sum())) break;
    if (score_ok(e, grad)) break;
    // Curvature: the observed second derivative of phi_i, by a central
    // difference of phi_i' (two evaluations), where it is positive and
    // finite; the Fisher weight otherwise. For the canonical links the two
    // agree; for the others Fisher scoring alone converges only linearly
    // (about 0.97 per step for the Gamma log link, glm_lasso_certificate.h)
    // and stalled above the score test on small refits.
    VectorXd wv = e.w;
    {
      const VectorXd hstep = (1e-5 * (1.0 + eta.array().abs())).matrix();
      GlmLassoEval ep = eval(VectorXd(eta + hstep)), em = eval(VectorXd(eta - hstep));
      if (ep.valid && em.valid)
        for (int i = 0; i < n; ++i) {
          const double c = (ep.u(i) - em.u(i)) * (double)n / (2.0 * hstep(i));
          if (std::isfinite(c) && c > 0.0) wv(i) = c;
        }
    }
    MatrixXd H = M.transpose() * (wv.array() / (double)n).matrix().asDiagonal() * M;
    Eigen::LDLT<MatrixXd> ldlt(H);
    if (ldlt.info() != Eigen::Success) break;
    const VectorXd delta = -ldlt.solve(grad);
    if (!delta.allFinite()) break;
    const VectorXd step = M * delta;
    // A step is accepted when it lowers the objective (loss + lin'delta), or
    // when it halves the score norm. Near the minimizer the decrease of a
    // Newton step, about g'H^{-1}g / 2, falls below the rounding of the loss,
    // which is of the size of its terms' components (for the Gamma log link
    // -log(y/mu) and (y - mu)/mu, which cancel), not of the loss itself; a
    // loss comparison then lets rounding noise reject full steps (binomial,
    // n = 10^4: the refit stalled at a relative score of 5.5e-9; Gamma log,
    // n = 40: 2.8e-11). The score norm is the merit there. For a convex loss
    // an accepted step that raises the objective raises it by at most
    // |g_new| |step| <= |g_old| |step| / 2, which can exceed the predicted
    // decrease g'H^{-1}g / 2 by up to a factor cond(H). Validity does not rest
    // on the line search: the refit gain is clipped at 0 (a rise only makes
    // the bound looser), and dual feasibility is decided by score_ok at the
    // final point (wording corrected in round 3).
    bool accepted = false; double t = 1.0;
    for (int ls = 0; ls < 30; ++ls, t *= 0.5) {
      const VectorXd et_eta = eta + t * step;
      GlmLassoEval et = eval(et_eta);
      if (!et.valid) continue;
      const double ot = et.loss + lvn.dot(VectorXd(delta_total + t * delta));
      const VectorXd gt = M.transpose() * et.u + lvn;
      if (ot < obj || gt.norm() < 0.5 * grad.norm()) {
        eta = et_eta; e = et; grad = gt; obj = ot; delta_total += t * delta; accepted = true; break;
      }
    }
    if (!accepted) break;
  }
  const double su = e.u.cwiseAbs().sum();
  out.valid = true; out.eta = eta;
  out.score_ok = score_ok(e, grad);
  out.uscale = glm_score_scale(e, yv);
  out.delta = delta_total;
  out.u = e.u * (double)n; out.loss0 = loss0 * n; out.loss = e.loss * n;
  out.score = k ? grad.cwiseAbs().maxCoeff() / (su > 0 ? su : 1.0) : 0.0;
  return out;
}

// Fenchel-Young term sum_i [phi_i(t_i) + phi_i*(s u_i) - s u_i t_i] >= 0 at
// eta (without offset), raw scale: exact deviance form for the canonical links,
// the per-observation supremum otherwise (glm_lasso_fenchel_young), and the
// convexity bound (1 - s) L if that fails. See glm_lasso_certificate.h.
inline double glm_gap_fenchel_young(const VectorXd& eta, const VectorXd& yv, const VectorXd& pwv,
    const VectorXd& off, int code, const fglm::FamilyParams& params, double s) {
  const int n = eta.size();
  GlmLassoEval e = glm_eval_at_eta(yv, pwv, code, params, VectorXd(eta + off));
  if (!e.valid) return std::numeric_limits<double>::infinity();
  if (s >= 1.0) return 0.0;
  double fy;
  if (code == fglm::FAM_GAUSSIAN_IDENTITY || code == fglm::FAM_BINOMIAL_LOGIT ||
      code == fglm::FAM_POISSON_LOG || code == fglm::FAM_GAMMA_INVERSE) {
    fy = glm_canonical_fenchel_young(code, params, yv, pwv, e, s, n);
  } else {
    fy = glm_lasso_fenchel_young(yv, pwv, code, params, e, s, n);
  }
  if (!std::isfinite(fy) || fy < 0.0) fy = (1.0 - s) * e.loss;
  return fy * n;
}

// Symbolic fill of a sparse Cholesky factor, before any numeric work (the
// memory gate of .genlasso_row_space_solver).
// A: a symmetric matrix (both triangles stored). The pattern is reordered by
// approximate minimum degree (Eigen's AMD, as CHOLMOD's default ordering), the
// elimination tree is formed (Liu's algorithm with path compression), and the
// nonzeros of L are counted row by row through the row subtrees (row k of L
// is the set of nodes reached from the nonzeros of A(0:k-1, k) up the tree,
// Davis 2006, section 4.1). The count stops as soon as it exceeds `cap`, so
// the work is O(nnz(A) + min(nnz(L), cap)) and the memory O(p). Returns
// nnz(L) (diagonal included), or cap + 1 when the factor would exceed cap.
// The count is exact for this ordering; for the factor CHOLMOD builds with its
// own ordering it is an estimate (n1).
inline double chol_fill_estimate(const Eigen::SparseMatrix<double>& As, double cap) {
  const int n = As.cols();
  if (n == 0) return 0.0;
  Eigen::AMDOrdering<int> amd;
  Eigen::PermutationMatrix<Eigen::Dynamic, Eigen::Dynamic, int> Pinv;
  amd(As, Pinv);
  const Eigen::PermutationMatrix<Eigen::Dynamic, Eigen::Dynamic, int> P = Pinv.inverse();
  Eigen::SparseMatrix<double> Ap;
  Ap = As.selfadjointView<Eigen::Lower>().twistedBy(P);   // full symmetric, permuted
  Ap.makeCompressed();
  std::vector<int> parent(n, -1), ancestor(n, -1), mark(n, -1);
  for (int k = 0; k < n; ++k) {
    for (Eigen::SparseMatrix<double>::InnerIterator it(Ap, k); it; ++it) {
      int i = (int)it.row();
      while (i != -1 && i < k) {               // traverse from i to the root
        const int inext = ancestor[i];
        ancestor[i] = k;                        // path compression
        if (inext == -1) { parent[i] = k; break; }
        i = inext;
      }
    }
  }
  double count = n;
  for (int k = 0; k < n; ++k) {
    mark[k] = k;
    for (Eigen::SparseMatrix<double>::InnerIterator it(Ap, k); it; ++it) {
      int i = (int)it.row();
      if (i >= k) continue;
      while (i != -1 && mark[i] != k) {         // row subtree of row k
        mark[i] = k; count += 1.0; i = parent[i];
      }
      if (count > cap) return cap + 1.0;
    }
  }
  return count;
}

}  // namespace sparsenal

#endif  // SPARSENAL_GLM_GAP_REFIT_H
