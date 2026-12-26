#ifndef SPARSENAL_GLM_MCP_LLA_H
#define SPARSENAL_GLM_MCP_LLA_H

#include "families.h"
#include "mcp_direct.h"
#include "penalty_mcp.h"
#include "sparsenal_types.h"
#include "sparse_design.h"
#include <algorithm>
#include <cmath>
#include <limits>

namespace sparsenal {

inline bool mcp_glm_link_is_canonical(int code) {
  return code == fglm::FAM_GAUSSIAN_IDENTITY ||
      code == fglm::FAM_BINOMIAL_LOGIT ||
      code == fglm::FAM_POISSON_LOG;
}

// Exact MCP-penalized GLM diagnostics at one standardized-space point.  The
// objective and beta KKT normalization deliberately match glm_solve_one.
struct McpGlmEval {
  double dev = std::numeric_limits<double>::infinity();
  double objective = std::numeric_limits<double>::infinity();
  double kkt = std::numeric_limits<double>::infinity();
  double max_abs_eta = std::numeric_limits<double>::infinity();
  bool valid = false;
};

template <typename Design>
inline McpGlmEval mcp_glm_eval(
    const Design& A, const VectorXd& y, const VectorXd& pw,
    const VectorXd& off, int code, const fglm::FamilyParams& params,
    const VectorXd& beta, double a0, double lambda,
    const MCPPenalty& pen) {
  McpGlmEval out;
  const int n = A.rows();
  VectorXd eta = a0 * VectorXd::Ones(n) + A * beta + off;
  Eigen::ArrayXd ea = eta.array();
  if (!eta.allFinite() || !fglm::valideta(code, params, ea)) return out;
  Eigen::ArrayXd mua(n);
  fglm::linkinv(code, params, ea, mua);
  if (!mua.matrix().allFinite() || !fglm::validmu(code, params, mua)) return out;

  out.dev = fglm::dev_sum(
      code, params, y.array(), mua, ea, pw.array());
  VectorXd grad;
  if (mcp_glm_link_is_canonical(code)) {
    grad = (A.transpose() * (pw.cwiseProduct(mua.matrix() - y))) /
        static_cast<double>(n);
  } else {
    Eigen::ArrayXd me(n), va(n);
    fglm::mu_eta(code, params, ea, me);
    fglm::variance(code, params, mua, va);
    if (!me.matrix().allFinite() || !va.matrix().allFinite()) return out;
    grad = (A.transpose() *
        (pw.array() * (mua - y.array()) * me / va).matrix()) /
        static_cast<double>(n);
  }
  VectorXd map = pen.stationarity_map(beta, grad, lambda);
  out.kkt = map.norm() / (1.0 + beta.norm() + grad.norm());
  out.objective = out.dev / (2.0 * n) + pen.value(beta, lambda);
  out.max_abs_eta = eta.cwiseAbs().maxCoeff();
  out.valid = std::isfinite(out.dev) && std::isfinite(out.objective) &&
      std::isfinite(out.kkt) && std::isfinite(out.max_abs_eta);
  return out;
}

inline bool mcp_is_binomial(int code) {
  return code >= fglm::FAM_BINOMIAL_LOGIT &&
      code <= fglm::FAM_BINOMIAL_LOG;
}

// LLA starts every lambda from a finite convex-lasso anchor.  A candidate may
// improve the nonconvex objective while nevertheless running down a separated
// logistic flat-tail direction.  Keep all binomial LLA/direct candidates in a
// generous but finite neighborhood of that anchor.  This is deliberately a
// branch guard, not a convergence test; full MCP KKT remains mandatory.
inline bool mcp_glm_branch_safe(int code, const McpGlmEval& candidate,
                                const VectorXd& beta,
                                const McpGlmEval& anchor,
                                const VectorXd& beta_anchor) {
  if (!candidate.valid) return false;
  if (!mcp_is_binomial(code)) return true;
  const double eta_cap = std::max(30.0, anchor.max_abs_eta + 5.0);
  const double beta_cap = std::max(10.0, 2.0 * beta_anchor.norm() + 2.0);
  const double coordinate_cap =
      std::max(10.0, 2.0 * beta_anchor.cwiseAbs().maxCoeff() + 2.0);
  return candidate.max_abs_eta <= eta_cap && beta.norm() <= beta_cap &&
      beta.cwiseAbs().maxCoeff() <= coordinate_cap;
}

struct McpGlmDirectResult {
  VectorXd beta;
  double a0 = 0.0;
  McpGlmEval eval;
  int corrections = 0;
  int accepted_steps = 0;
  bool converged = false;
  bool curvature_failed = false;
  bool separation_rejected = false;
};

// Local MCP corrector applied only AFTER LLA has selected a finite branch.
// Each iteration forms the ordinary centered/scaled IRLS quadratic and solves
// its MCP KKT system directly.  Full GLM objective descent, full GLM KKT, and
// the lasso-anchor separation guard arbitrate the result.
template <typename Design>
inline McpGlmDirectResult mcp_glm_direct_correct(
    const Design& A, const VectorXd& y, const VectorXd& pw,
    const VectorXd& off, int code, const fglm::FamilyParams& params,
    double lambda, const MCPPenalty& pen, VectorXd beta, double a0,
    const VectorXd& beta_anchor, const McpGlmEval& anchor, double tol,
    int max_correct = 5) {
  McpGlmDirectResult out;
  out.beta = beta;
  out.a0 = a0;
  out.eval = mcp_glm_eval(
      A, y, pw, off, code, params, beta, a0, lambda, pen);
  if (!out.eval.valid) return out;
  if (out.eval.kkt <= tol) {
    out.converged = true;
    return out;
  }

  const int n = A.rows(), p = A.cols();
  const double sqrt_n = std::sqrt(static_cast<double>(n));
  const double inner_tol = std::max(1e-12, std::min(1e-8, 0.1 * tol));
  for (int it = 0; it < max_correct; ++it) {
    VectorXd eta = a0 * VectorXd::Ones(n) + A * beta + off;
    Eigen::ArrayXd ea = eta.array(), mua(n), mea(n), va(n);
    if (!fglm::valideta(code, params, ea)) break;
    fglm::linkinv(code, params, ea, mua);
    if (!fglm::validmu(code, params, mua)) break;
    fglm::mu_eta(code, params, ea, mea);
    fglm::variance(code, params, mua, va);
    if (!mea.matrix().allFinite() || !va.matrix().allFinite()) break;

    Eigen::ArrayXd swa(n);
    if (!fglm::stable_weights(code, params, mua, mea, pw.array(), swa))
      swa = (pw.array() * mea.square() / va).sqrt();
    VectorXd sw = swa.matrix();
    if (!sw.allFinite()) break;
    VectorXd wvec = sw.cwiseProduct(sw);
    const double sumw = wvec.sum();
    if (!std::isfinite(sumw) || sumw <= 0.0) break;

    VectorXd z = (eta - off).array() + (y.array() - mua) / mea;
    if (!z.allFinite()) break;
    VectorXd abar(p);
    abar = design_weighted_mean(A,wvec,sumw);
    const double zbar = wvec.dot(z) / sumw;
    VectorXd s = sw / sqrt_n;
    VectorXd btil = s.cwiseProduct((z.array() - zbar).matrix());
    typename WeightedDesign<Design>::type Atil(n,p);
    design_reweight(Atil,A,s,abar);

    MatrixXd G = design_gram(Atil);
    VectorXd Atb = Atil.transpose() * btil;
    McpDirectResult dr = mcp_direct_solve_one(
        G, Atb, btil.squaredNorm(), lambda, beta, inner_tol, 5, pen);
    ++out.corrections;
    if (dr.curvature_failed) out.curvature_failed = true;
    if (!dr.converged) break;

    VectorXd db = dr.x - beta;
    const double da0 = (zbar - abar.dot(dr.x)) - a0;
    bool accepted = false;
    VectorXd beta_new = beta;
    double a0_new = a0;
    McpGlmEval eval_new;
    double step = 1.0;
    const double obj_allow = 1e-12 * (1.0 + std::abs(out.eval.objective));
    for (int h = 0; h < 20; ++h) {
      VectorXd candidate = beta + step * db;
      const double a0_candidate = a0 + step * da0;
      McpGlmEval ce = mcp_glm_eval(
          A, y, pw, off, code, params, candidate, a0_candidate, lambda, pen);
      const bool branch_ok = mcp_glm_branch_safe(
          code, ce, candidate, anchor, beta_anchor);
      if (!branch_ok && ce.valid && mcp_is_binomial(code))
        out.separation_rejected = true;
      if (branch_ok && ce.objective <= out.eval.objective + obj_allow) {
        beta_new.swap(candidate);
        a0_new = a0_candidate;
        eval_new = ce;
        accepted = true;
        break;
      }
      step *= 0.5;
    }
    if (!accepted) break;
    beta.swap(beta_new);
    a0 = a0_new;
    out.eval = eval_new;
    ++out.accepted_steps;
    if (out.eval.kkt <= tol) break;
  }

  out.beta = beta;
  out.a0 = a0;
  out.converged = out.eval.valid && out.eval.kkt <= tol;
  return out;
}

}  // namespace sparsenal

#endif  // SPARSENAL_GLM_MCP_LLA_H
