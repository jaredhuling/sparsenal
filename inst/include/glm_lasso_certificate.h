#ifndef SPARSENAL_GLM_LASSO_CERTIFICATE_H
#define SPARSENAL_GLM_LASSO_CERTIFICATE_H
// Duality-gap certificate and proximal Newton polish for the GLM lasso on the
// standardized design A (columns as the GLM drivers receive them):
//
//   F(x, a0) = L(x, a0) + lambda sum_j c_j |x_j|,
//   L = (1/2n) sum_i dev_i(y_i, mu_i),  mu_i = linkinv(a0 + (A x)_i + o_i),
//
// with c_j = pf_j (1 without pf). It is applied only where the loss is convex
// in the linear predictor (residual_type "optimality" in
// sparsenal_capabilities()); the R caller decides that.
//
// Duality gap (derivation). Write phi_i(t) = (1/2n) dev_i at the linear
// predictor t + o_i, so L = sum_i phi_i(t_i) with t = a0 1 + A x. Each phi_i
// is convex, and its infimum over its domain is 0, because the deviance is
// nonnegative and approaches 0 as mu_i -> y_i; hence phi_i*(0) = -inf phi_i = 0.
// Fenchel-Young gives phi_i(s) >= v s - phi_i*(v) for all s, v. For v with
//   (i) sum_i v_i = 0 (free intercept), (ii) (A'v)_j = 0 for c_j = 0,
//   (iii) |(A'v)_j| <= lambda c_j otherwise,
// every (z, b0) satisfies, with s = b0 1 + A z, v's = z'A'v, and Hoelder's
// inequality lambda c_j |z_j| >= -z_j (A'v)_j:
//   F(z, b0) >= v's - sum phi_i*(v_i) - z'A'v = -sum_i phi_i*(v_i),
// so F(x*, a0*) >= -sum phi_i*(v_i). Take v = theta u, u_i = phi_i'(t_i) (the
// gradient of L in the linear predictor). For canonical links phi_i* is
// explicit and the bound is evaluated exactly (glm_lasso_gap below); for the
// other convex links, convexity of phi_i* and
// phi_i*(0) = 0 give phi_i*(theta u_i) <= theta phi_i*(u_i), and Fenchel-Young
// holds with equality at u_i = phi_i'(t_i): phi_i*(u_i) = u_i t_i - phi_i(t_i).
// Therefore, with g = A'u and sum u_i = 0,
//   F(x*, a0*) >= theta (L - u't) = theta (L - x'g),
//   F(x, a0) - F(x*, a0*) <= (1 - theta) L + sum_j (lambda c_j |x_j| + theta x_j g_j),
// a sum of nonnegative terms when theta = min(1, min_j lambda c_j / |g_j|)
// over the penalized coordinates, which makes (iii) hold. For canonical links
// the term (1 - theta) L is replaced by the exact, smaller, Fenchel-Young sum
// computed in glm_lasso_gap.
//
// Conditions (i)-(ii) need the scores of the intercept and of the
// unpenalized coordinates to vanish. The solver's point satisfies them only to
// its tolerance, so the gap is evaluated at (x_r, a0_r), the point obtained by
// minimizing L over the intercept and the unpenalized coordinates with the
// penalized ones fixed (Newton steps with step halving,
// glm_lasso_refit_unpenalized; at its limit the scores vanish up to rounding). Because F(x_r, a0_r) <= F(x, a0),
//   F(x, a0) - F* = [F(x, a0) - F(x_r, a0_r)] + [F(x_r, a0_r) - F*]
//                 <= [F(x, a0) - F(x_r, a0_r)] + gap(x_r, a0_r),
// which bounds the excess objective of the returned point itself, without
// changing it. The certificate divides this bound by F(x, a0): relative <= tol
// implies (F - F*) / F* <= tol / (1 - tol).
#include "sparsenal_types.h"
#include "families.h"
#include "sparse_design.h"
#include "consistent_solve.h"
#include "glm_domain.h"
#include "glm_solve.h"
#include "glm_observed_info.h"
#include "lasso_certificate.h"
#include "support_times.h"
#include "penalty_lasso.h"
#include <Eigen/Cholesky>
#include <string>
#include <algorithm>
#include <functional>
#include <cmath>
#include <limits>
#include <vector>
#include <cstdlib>
#ifdef SPARSENAL_REFIT_TRACE
#include <cstdio>
#endif

namespace sparsenal {

// Only the forward product can omit zero coefficients. The certificate
// still checks every column against the score at the required intercept.
template <class Design>
inline VectorXd glm_cert_product(const Design& A, const VectorXd& x) {
  const char* use = std::getenv("SSNAL_GLM_CERT_SUPPORT");
  if (use && use[0] == '0') return A * x;
  return support_times(A, x);
}


struct GlmLassoEval {
  bool valid = false;
  VectorXd eta, mu, me, u, w;   // u = dL/dt (includes 1/n); w = prior weight * me^2 / V
  double loss = std::numeric_limits<double>::infinity();
};

// The loss and its derivatives in the linear predictor at eta (offset
// included); glm_lasso_eval forms eta = a0 + A x + off first.
//
// For the binomial logit every field is formed from eta directly: with
// r_i = exp(-|eta_i|), p_i = 1 / (1 + exp(-eta_i)) and q_i = 1 - p_i are
// 1 / (1 + r_i) and r_i / (1 + r_i) in the order set by the sign of eta_i,
// each accurate to rounding; mu_i = p_i,
// u_i = pw_i ((1 - y_i) p_i - y_i q_i) / n (= pw_i (p_i - y_i) / n), the
// curvature mu_eta_i = max(p_i q_i, eps) with Fisher weight w_i = pw_i mu_eta_i
// (so the working response z = eta + (y - mu) / mu_eta keeps the model score
// w (z - eta) equal to pw (y - p)), and the loss is the softplus form of the deviance
// (the terms of fglm::dev_from_eta_sum), one exp and one log1p per
// observation. The generic route forms 1 - mu_i from mu_i, whose cancellation
// error eps / (1 - mu_i) enters V(mu) and -log(1 - mu_i) for a misfit
// observation with mu_i near 1, and it follows R's thresholds at |eta| = 30
// (mu_eta = eps), which no longer match the exact weights. On a saturated
// binomial 2000 x 500 path, one observation with y_i = 0 at eta_i = 16
// carried a score error of 2e-13 against sum_i |u_i| = 0.09 and a loss error
// of about 1e-14 relative, so the intercept refit in glm_lasso_gap rejected
// the Newton step that zeroes the score (the loss appeared to rise) and the
// score check reported an infinite gap, although the exact scores at the
// refit point vanish to 1e-17 relative.
//
// The floor eps on the curvature is that of R's logit mu_eta, which is eps
// for |eta| > 30 (inside, p q >= 9e-14). The weights enter only the curvature
// of the refinement steps (intercept refit, support Newton, polish), whose
// steps are accepted on the exact objective and certified by the exact gap,
// so the floor does not affect a certificate's validity. Without it the
// weights of well-separated observations (about exp(-|eta|)) vanish, and on
// near-collinear binomial paths with |eta| up to 450 the refinement systems
// became nearly singular: on eight such designs the certified points fell
// from 580 (R's clamped curvature) to 573, and with the floor they are 578.
inline void glm_logit_pq(double t, double& p, double& q) {
  const double r = std::exp(-std::abs(t)), big = 1.0 / (1.0 + r), small = r / (1.0 + r);
  p = t >= 0.0 ? big : small; q = t >= 0.0 ? small : big;
}
inline GlmLassoEval glm_eval_at_eta(const VectorXd& y, const VectorXd& pw, int code,
                                    const fglm::FamilyParams& params, VectorXd eta) {
  GlmLassoEval e;
  const int n = eta.size();
  if (!eta.allFinite()) return e;
  e.eta = std::move(eta);
  if (code == fglm::FAM_BINOMIAL_LOGIT) {
    e.mu.resize(n); e.me.resize(n); e.u.resize(n); e.w.resize(n);
    double dev = 0.0;
    for (int i = 0; i < n; ++i) {
      const double t = e.eta(i);
      double pi, qi; glm_logit_pq(t, pi, qi);
      const double l = std::log1p(std::exp(-std::abs(t)));
      const double yi = y(i);
      const double wq = std::max(pi * qi, std::numeric_limits<double>::epsilon());
      e.mu(i) = pi; e.me(i) = wq;
      e.u(i) = pw(i) * ((1.0 - yi) * pi - yi * qi) / (double)n;
      e.w(i) = pw(i) * wq;
      double a = 0.0;
      if (yi > 0.0)       a += yi * ((t < 0.0 ? -t : 0.0) + l);
      if (1.0 - yi > 0.0) a += (1.0 - yi) * ((t > 0.0 ? t : 0.0) + l);
      if (yi > 0.0 && yi < 1.0) a += yi * std::log(yi) + (1.0 - yi) * std::log(1.0 - yi);
      dev += 2.0 * pw(i) * a;
    }
    e.loss = dev / (2.0 * n);
    e.valid = std::isfinite(e.loss) && e.u.allFinite();
    return e;
  }
  Eigen::ArrayXd ea = e.eta.array(), mu(n), me(n), var(n);
  if (!fglm::valideta(code, params, ea)) return e;
  fglm::linkinv(code, params, ea, mu);
  if (!fglm::validmu(code, params, mu)) return e;
  fglm::mu_eta(code, params, ea, me);
  fglm::variance(code, params, mu, var);
  e.mu = mu.matrix(); e.me = me.matrix();
  e.u = (pw.array() * (mu - y.array()) * me / var / (double)n).matrix();
  e.w = (pw.array() * me.square() / var).matrix();
  e.loss = fglm::dev_resids_sum(code, params, y.array(), mu, pw.array()) / (2.0 * n);
  e.valid = std::isfinite(e.loss) && e.u.allFinite();
  return e;
}

// Observed information of the loss: derivation and switches in
// glm_observed_info.h. In the units of GlmLassoEval::w.
inline VectorXd glm_observed_weights(const GlmLassoEval& e, const VectorXd& y, const VectorXd& pw,
                                     int code, const fglm::FamilyParams& params) {
  if (glm_observed_equals_fisher(code)) return e.w;
  return glm_observed_weight_array(code, params, y.array(), pw.array(), e.eta.array(),
                                   e.mu.array(), e.me.array(), e.w.array()).matrix();
}

// Weights of a polish step's quadratic model (glm_model_weight_array).
inline bool glm_model_weights(const GlmLassoEval& e, const VectorXd& y, const VectorXd& pw,
                              int code, const fglm::FamilyParams& params, VectorXd& wv) {
  Eigen::ArrayXd w;
  const bool obs = glm_model_weight_array(code, params, y.array(), pw.array(), e.eta.array(),
                                          e.mu.array(), e.me.array(), e.w.array(), w);
  wv = w.matrix();
  return obs;
}

// Separation test of the refits. A refit has no minimizer when the
// loss decreases toward an infimum it does not attain. For the binomial and
// Poisson losses this happens when the fitted means of some observations go
// to a boundary of the mean space where the loss attains its infimum only in
// the limit (binomial: mu -> 0 with y = 0 or mu -> 1 with y = 1; Poisson:
// mu -> 0 with y = 0); for the logit, probit, cloglog and Poisson log links
// the linear predictor then diverges, for the binomial log and the Poisson
// identity and square root links it runs to the finite edge of the domain.
// The Gamma losses (log: y e^{-t} + t; identity and inverse alike) tend to
// +inf at both ends of t and have no such direction. The Gaussian log and
// inverse losses do (y = 0 with t -> -inf for the log link, |t| -> inf for
// the inverse link), but they are not tested here: their refits stop only on
// vanishing scores, no acceptable step or the budget, which leaves such a
// point uncertified as before, at the cost of the iterations.
//
// The test is true when, after an accepted step, some observation with
// positive weight sits within 1e-8 of such a boundary and the step at least
// halved its distance to it (mu, or 1 - mu for the binomial with y = 1). This
// is evidence of divergence, not of slow convergence: along a separating
// direction the boundary distances fall geometrically at every step (a
// logistic observation at mu = 1e-8 moved by Delta t has its distance
// multiplied by about e^{-Delta t}, and Newton or Fisher steps under
// separation move t by order 1), while in a converging refit each
// observation's mean converges, so its distance ratio per step tends to 1
// and passes 0.5 after finitely many steps. Requiring a factor 2 per step
// (Delta t >= log 2 for the logit) rather than any outward move, as the first
// version of this test did, keeps a well-fitted extreme observation that
// drifts outward by geometrically shrinking amounts from counting.
//
// The family code clamps the probit and cloglog means at eps from 0 and 1
// (families.h), so once such a mean reaches the clamp its distance cannot
// halve again: a separated probit or cloglog block then ends on no
// acceptable step or on the budget rather than on this rule. Reaching 1e-8
// from an ordinary start also takes many steps (about 18 for the logit), so
// separated refits often end near the budget either way. In every case the
// point's scores do not vanish and its gap is not established, so only the
// cost differs.
//
// coef_glm_refit stops on separation only after three consecutive accepted
// Fisher steps that pass this test and do not halve the scores; the same
// signal during its observed-information phase only switches it to Fisher
// steps. So a refit is no longer stopped on a slow rate alone, as the old
// rule did; it is stopped only while some boundary distance keeps halving.
inline bool glm_refit_toward_boundary(int code, const VectorXd& y, const VectorXd& pw,
                                      const GlmLassoEval& before, const GlmLassoEval& after) {
  const bool binom = code == fglm::FAM_BINOMIAL_LOGIT || code == fglm::FAM_BINOMIAL_PROBIT ||
                     code == fglm::FAM_BINOMIAL_CLOGLOG || code == fglm::FAM_BINOMIAL_LOG;
  const bool pois = code == fglm::FAM_POISSON_LOG || code == fglm::FAM_POISSON_IDENTITY ||
                    code == fglm::FAM_POISSON_SQRT;
  if (!binom && !pois) return false;
  const double edge = 1e-8;
  for (int i = 0; i < (int)y.size(); ++i) {
    if (!(pw(i) > 0.0)) continue;
    // distances to 0 and to 1 after and before the step
    double lo1 = after.mu(i), hi1 = 1.0 - after.mu(i), lo0 = before.mu(i), hi0 = 1.0 - before.mu(i);
    if (code == fglm::FAM_BINOMIAL_LOGIT) {
      glm_logit_pq(after.eta(i), lo1, hi1); glm_logit_pq(before.eta(i), lo0, hi0);
    }
    if (y(i) == 0.0 && lo1 <= edge && lo1 <= 0.5 * lo0) return true;
    if (binom && y(i) == 1.0 && hi1 <= edge && hi1 <= 0.5 * hi0) return true;
  }
  return false;
}

// Counts of one refit (iterations, Newton and Fisher steps, switches, the
// reason it stopped), copied to `sink` when the refit returns. Built with
// SPARSENAL_REFIT_TRACE defined, and with SSNAL_GLM_REFIT_TRACE=1 at run time,
// one line per refit is also printed on stderr (diagnosis builds only).
struct GlmRefitTrace {
  const char* site; int code, k;
  int iters = 0, fisher = 0, newton = 0, switched = 0;
  const char* stop = "budget";
  double last_ratio = std::numeric_limits<double>::quiet_NaN();
  GlmRefitTrace* sink = nullptr;
  bool print = true;   // false for a receiving copy
  GlmRefitTrace(const char* s, int c, int kk, GlmRefitTrace* out = nullptr)
      : site(s), code(c), k(kk), sink(out) {}
  ~GlmRefitTrace() {
    if (sink) {
      sink->site = site; sink->code = code; sink->k = k; sink->iters = iters; sink->fisher = fisher;
      sink->newton = newton; sink->switched = switched; sink->stop = stop; sink->last_ratio = last_ratio;
    }
#ifdef SPARSENAL_REFIT_TRACE
    const char* e = std::getenv("SSNAL_GLM_REFIT_TRACE");
    if (print && e && e[0] == '1')
      std::fprintf(stderr, "T59REFIT site=%s code=%d k=%d it=%d newton=%d fisher=%d stop=%s ratio=%.4g switched=%d\n",
                   site, code, k, iters, newton, fisher, stop, last_ratio, switched);
#endif
  }
};

// Fenchel-Young term of the canonical links at v = theta u:
//   sum_i [phi_i(t_i) + phi_i*(theta u_i) - theta u_i t_i] = sum_i (pw_i / n) KL(m_i || mu_i),
// m_i = theta mu_i + (1 - theta) y_i (half the unit deviance of m_i against
// mu_i). For the logit it is formed from eta (p_i, q_i as in glm_eval_at_eta,
// 1 - m_i = theta q_i + (1 - theta)(1 - y_i)), so that it stays finite and
// free of the 1 - mu cancellation for saturated observations; elsewhere by
// the family deviance. Returns NaN or a negative value on failure; the
// callers then use the first-order bound (1 - theta) L.
inline double glm_canonical_fenchel_young(int code, const fglm::FamilyParams& params,
    const VectorXd& y, const VectorXd& pw, const GlmLassoEval& e, double theta, int n) {
  if (code == fglm::FAM_BINOMIAL_LOGIT) {
    auto xlog = [](double a, double b) { return a > 0.0 ? a * std::log(a / b) : 0.0; };
    double total = 0.0;
    for (int i = 0; i < (int)y.size(); ++i) {
      double pi, qi; glm_logit_pq(e.eta(i), pi, qi);
      const double m = theta * pi + (1.0 - theta) * y(i);
      const double mc = theta * qi + (1.0 - theta) * (1.0 - y(i));
      total += pw(i) / n * (xlog(m, pi) + xlog(mc, qi));
    }
    return total;
  }
  const Eigen::ArrayXd q = theta * e.mu.array() + (1.0 - theta) * y.array();
  return fglm::dev_resids_sum(code, params, q, e.mu.array(), pw.array()) / (2.0 * n);
}

template <typename Design>
GlmLassoEval glm_lasso_eval(const Design& A, const VectorXd& y, const VectorXd& pw,
                            const VectorXd& off, int code, const fglm::FamilyParams& params,
                            const VectorXd& x, double a0) {
  if (!x.allFinite() || !std::isfinite(a0)) return GlmLassoEval();
  VectorXd eta = a0 * VectorXd::Ones(A.rows()) + glm_cert_product(A, x) + off;
  return glm_eval_at_eta(y, pw, code, params, std::move(eta));
}

inline double glm_lasso_penalty(const VectorXd& x, double lam, const VectorXd& pf) {
  double s = 0.0;
  for (int j = 0; j < x.size(); ++j) if (x(j) != 0.0) {
    const double c = lasso_weight(pf, j);
    if (std::isinf(c)) return std::numeric_limits<double>::infinity();
    s += c * std::abs(x(j));
  }
  return lam * s;
}

// The loss at (x, a0) from a stored product Ax = A x: the same arithmetic as
// glm_lasso_eval (the product is formed into its own vector there as well),
// without repeating the O(n p) product when only a0 changes.
inline GlmLassoEval glm_lasso_eval_ax(const VectorXd& Ax, const VectorXd& y, const VectorXd& pw,
    const VectorXd& off, int code, const fglm::FamilyParams& params, const VectorXd& x, double a0) {
  if (!x.allFinite() || !std::isfinite(a0)) return GlmLassoEval();
  VectorXd eta = a0 * VectorXd::Ones(Ax.size()) + Ax + off;
  return glm_eval_at_eta(y, pw, code, params, std::move(eta));
}

// Minimize L over (a0, x_U), U = unpenalized coordinates, with the others
// fixed: Newton steps on the (1 + |U|)-parameter smooth problem, with the
// observed information for the non-canonical links (Fisher scoring is the
// fallback; glm_observed_weights). Steps are
// accepted only if L does not increase beyond rounding; the caller keeps the
// original point if L(refit) > L(original). With `Ax` (= A x) and `e` (the
// loss at the incoming point) the incoming evaluation is reused, and when U
// is empty (only a0 moves) every trial point is evaluated from Ax; on return
// `e` holds the loss at the returned point.
// Rounding level of the loss, a sum of n terms: about sqrt(n) eps when the
// rounding errors of the terms are independent and up to n eps when they are
// not (rows of a sparse design without an active predictor share one linear
// predictor and one error). With a fixed 1e-14 the refit rejected steps that
// zero the intercept score, and accurate points were reported with an
// infinite gap.
inline double glm_loss_rounding(int n) {
  return std::max(1e-14, n * std::numeric_limits<double>::epsilon());
}
template <typename Design>
void glm_lasso_refit_unpenalized(const Design& A, const VectorXd& y, const VectorXd& pw,
    const VectorXd& off, int code, const fglm::FamilyParams& params,
    const std::vector<int>& U, VectorXd& x, double& a0,
    const VectorXd* Ax = nullptr, GlmLassoEval* e_io = nullptr) {
  const int n = A.rows(), k = 1 + (int)U.size();
  MatrixXd M(n, k);
  M.col(0).setOnes();
  for (int c = 0; c < (int)U.size(); ++c) M.col(c + 1) = lasso_design_col(A, U[c]);
  GlmLassoEval e_local;
  GlmLassoEval& e = e_io ? *e_io : e_local;
  if (!e_io) e = glm_lasso_eval(A, y, pw, off, code, params, x, a0);
  if (!e.valid) return;
  // Non-canonical links: Newton steps with the observed information
  // (glm_observed_weights), Fisher scoring when that matrix is not positive
  // definite or its step finds no acceptable point.
  const bool observed = glm_refit_newton_enabled() && !glm_observed_equals_fisher(code);
  GlmRefitTrace tr("lasso", code, k);
  VectorXd grad = M.transpose() * e.u;
  // Step direction from the weights wv (units of GlmLassoEval::w); with
  // `check`, only for a positive definite matrix.
  auto direction = [&](const VectorXd& wv, bool check, VectorXd& delta) {
    MatrixXd H = M.transpose() * (wv.array() / (double)n).matrix().asDiagonal() * M;
    Eigen::LDLT<MatrixXd> ldlt(H);
    if (check && !(ldlt.info() == Eigen::Success && ldlt.isPositive() && ldlt.vectorD().minCoeff() > 0.0)) return false;
    return regular_solve(ldlt, VectorXd(-grad), delta) || singular_solve(H, VectorXd(-grad), delta);
  };
  // Accept a step that does not raise L beyond rounding and either lowers L
  // or shrinks the scores (near the minimizer L is flat to rounding while
  // the Newton step still reduces the scores quadratically).
  auto search = [&](const VectorXd& delta) {
    double t = 1.0;
    for (int ls = 0; ls < 30; ++ls, t *= 0.5) {
      VectorXd xt = x; double at = a0 + t * delta(0);
      for (int c = 0; c < (int)U.size(); ++c) xt(U[c]) += t * delta(c + 1);
      GlmLassoEval et = (Ax && U.empty()) ? glm_lasso_eval_ax(*Ax, y, pw, off, code, params, xt, at)
                                          : glm_lasso_eval(A, y, pw, off, code, params, xt, at);
      if (!et.valid || !(et.loss <= e.loss + glm_loss_rounding(n) * std::abs(e.loss))) continue;
      const VectorXd gt = M.transpose() * et.u;
      if (et.loss < e.loss || gt.norm() < grad.norm()) {
        tr.last_ratio = gt.norm() / grad.norm();
        x = xt; a0 = at; e = et; grad = gt; return true;
      }
    }
    return false;
  };
  for (int it = 0; it < 30; ++it) {
    // Stop when the scores vanish relative to their natural scale sum |u_i|.
    if (!(grad.norm() > 1e-15 * e.u.cwiseAbs().sum())) { tr.stop = "converged"; return; }
    tr.iters = it + 1;
    VectorXd delta;
    if (observed && direction(glm_observed_weights(e, y, pw, code, params), true, delta) && search(delta)) {
      ++tr.newton; continue;
    }
    ++tr.fisher;
    if (!direction(e.w, false, delta)) { tr.stop = "singular"; return; }
    if (!search(delta)) { tr.stop = "no_step"; return; }
  }
}

// Fenchel-Young sum for a link without an explicit conjugate:
//   sum_i [phi_i(t_i) + phi_i*(v_i) - v_i t_i] = sum_i sup_s [v_i (s - t_i) - (phi_i(s) - phi_i(t_i))],
// v_i = theta u_i. The concave objective in s is maximized where
// phi_i'(s) = v_i; v_i lies between 0 and u_i = phi_i'(t_i), so the maximizer
// lies on the side of t_i toward the point where mu = y. It is bracketed and
// then found by secant steps (the first through t_i and the far end of the
// bracket; the Fisher curvature w_i mu'^2 / (n V) only when the secant slope
// is not positive), safeguarded by bisection, stopped when
// |phi_i'(s) - v_i| is at rounding level (an observation that does not
// converge makes the whole sum NaN). Newton steps with the Fisher curvature
// alone (until November 2026) converge only linearly for non-canonical links,
// where the Fisher curvature differs from phi_i'' (for the Gamma log link
// phi_i'' = (y_i / mu_i) / n against the Fisher 1 / n: an observation with
// y_i = 2 mu_i contracts its error by about 0.97 per step), so 200 steps could
// end above the tolerance and the whole bound fell back to (1 - theta) L.
// The value at the computed s is lower than the supremum by a term quadratic
// in that residual (at most about (1e-10 |u_i|)^2 / curvature), negligible
// against tol. Returns NaN when an observation fails, so the caller falls back to
// the first-order bound.
inline double glm_lasso_fenchel_young(const VectorXd& y, const VectorXd& pw, int code,
    const fglm::FamilyParams& params, const GlmLassoEval& e, double theta, int n) {
  double total = 0.0;
  Eigen::ArrayXd ea(1), mu(1), me(1), var(1), yy(1), ww(1);
  auto phi = [&](double s, double& deriv, double& curv) {
    ea(0) = s;
    if (!fglm::valideta(code, params, ea)) return std::numeric_limits<double>::quiet_NaN();
    fglm::linkinv(code, params, ea, mu);
    if (!fglm::validmu(code, params, mu)) return std::numeric_limits<double>::quiet_NaN();
    fglm::mu_eta(code, params, ea, me);
    fglm::variance(code, params, mu, var);
    deriv = ww(0) * (mu(0) - yy(0)) * me(0) / var(0) / n;
    curv = ww(0) * me(0) * me(0) / var(0) / n;
    return fglm::dev_resids_sum(code, params, yy, mu, ww) / (2.0 * n);
  };
  for (int i = 0; i < (int)y.size(); ++i) {
    if (!(pw(i) > 0.0)) continue;
    const double u = e.u(i), v = theta * u, t = e.eta(i);
    if (v == u || u == 0.0) continue;
    yy(0) = y(i); ww(0) = pw(i);
    double d0, c0;
    const double phi_t = phi(t, d0, c0);
    if (!std::isfinite(phi_t)) return std::numeric_limits<double>::quiet_NaN();
    // Bracket the root of phi'(s) = v: phi' is nondecreasing, phi'(t) = u, and
    // v lies strictly between 0 and u, so the root lies on the side of t
    // where phi' moves toward 0. Expand a step from t until phi' passes v
    // (failing if the family's clamping flattens phi' first), then combine
    // secant steps with bisection inside the bracket.
    const double dir = u > 0.0 ? -1.0 : 1.0;
    double far = t, d_far = d0, c_far = c0, phi_far = phi_t;
    double width = std::max(1e-3, (c0 > 0.0 ? std::abs(u - v) / c0 : 1.0));
    bool bracketed = false;
    for (int h = 0; h < 200; ++h, width *= 2.0) {
      const double cand = t + dir * width;
      double dc, cc;
      const double pc = phi(cand, dc, cc);
      if (!std::isfinite(pc) || !std::isfinite(dc)) { width *= 0.25; if (width < 1e-300) break; continue; }
      far = cand; d_far = dc; c_far = cc; phi_far = pc;
      if ((d_far - v) * (d0 - v) <= 0.0) { bracketed = true; break; }
      if (std::abs(d_far - d0) <= 1e-15 * std::abs(u) && h > 4)
        return std::numeric_limits<double>::quiet_NaN();   // phi' flat: clamped
    }
    if (!bracketed) return std::numeric_limits<double>::quiet_NaN();
    double lo = t, hi = far;   // root between lo and hi (unordered)
    double s = far, d = d_far, c = c_far, phi_s = phi_far;
    double s_prev = t, d_prev = d0, res_prev = std::numeric_limits<double>::infinity();
    for (int it = 0; it < 200; ++it) {
      const double res = d - v;
      if (std::abs(res) <= 1e-14 * std::abs(u)) break;
      // keep the bracket: replace the end whose residual has the sign of res
      if ((res > 0.0) == ((d0 - v) > 0.0)) lo = s; else hi = s;
      // secant slope through the last two points (phi' is nondecreasing, so
      // it is positive unless they coincide), Fisher curvature otherwise;
      // bisection when the step leaves the bracket or the residual did not
      // halve, so the bracket at least halves every second step
      double slope = (s != s_prev) ? (d - d_prev) / (s - s_prev) : c;
      if (!(slope > 0.0) || !std::isfinite(slope)) slope = c;
      double cand = (slope > 0.0) ? s - res / slope : 0.5 * (lo + hi);
      if (!(cand > std::min(lo, hi) && cand < std::max(lo, hi)) || std::abs(res) > 0.5 * std::abs(res_prev))
        cand = 0.5 * (lo + hi);
      if (cand == s) break;
      double dn, cn;
      const double pn = phi(cand, dn, cn);
      if (!std::isfinite(pn) || !std::isfinite(dn)) return std::numeric_limits<double>::quiet_NaN();
      s_prev = s; d_prev = d; res_prev = res;
      s = cand; d = dn; c = cn; phi_s = pn;
    }
    if (!(std::abs(d - v) <= 1e-10 * std::abs(u))) return std::numeric_limits<double>::quiet_NaN();
    total += std::max(0.0, v * (s - t) - (phi_s - phi_t));
  }
  return total;
}

struct GlmLassoGap {
  double bound = std::numeric_limits<double>::infinity();     // >= F(x, a0) - F*
  double objective = std::numeric_limits<double>::infinity(); // F(x, a0)
  double relative = std::numeric_limits<double>::infinity();
  double deviance = std::numeric_limits<double>::infinity();
};

// Evaluations reused between the certificate's steps: a product A x and the
// loss evaluated from it are passed on to the next step at the same point
// instead of being formed again. Each reused value is the same arithmetic as
// the evaluation it replaces (glm_lasso_eval forms the product into its own
// vector as well), so the certificate's numbers are unchanged; only repeated
// O(n p) products are saved. The reuse is on unless the environment variable
// SSNAL_GLM_CERT_FAST is 0 (glm_lasso_cert_reuse_enabled, read on the main
// thread when the certificate call or its CV job is built).
inline bool glm_lasso_cert_reuse_enabled() {
  const char* e = std::getenv("SSNAL_GLM_CERT_FAST");
  return !(e && e[0] == '0');
}

struct GlmLassoPointEval {
  VectorXd Ax;        // A x
  GlmLassoEval e;     // the loss at (x, a0) from Ax
  bool valid() const { return Ax.size() > 0 && e.valid; }
};

// The design with its product at one point already formed: `A * x` returns
// the stored Ax (x must be the point it was formed at), every other use goes
// to A. glm_original_kkt (glm_solve.h) evaluated on it forms the same residual
// as on A, since there the product is also formed into its own vector before
// the sums, without repeating the O(n p) product.
template <typename Design>
struct GlmLassoKnownProduct {
  const Design& A;
  const VectorXd& Ax;
  int rows() const { return A.rows(); }
  int cols() const { return A.cols(); }
  const VectorXd& operator*(const VectorXd&) const { return Ax; }
  auto transpose() const { return A.transpose(); }
};

// The relative KKT residual of glm_original_kkt at (x, a0); with `reuse` and
// a valid `cur` (A x and the loss at this point) the product is not repeated.
template <typename Design>
double glm_lasso_kkt(const Design& A, const VectorXd& y, const VectorXd& pw,
    const VectorXd& off, int code, const fglm::FamilyParams& params, double lam,
    const VectorXd& x, double a0, const LassoPenalty& pen, bool reuse,
    const GlmLassoPointEval* cur) {
  if (reuse && cur && cur->valid()) {
    const GlmLassoKnownProduct<Design> K{A, cur->Ax};
    return glm_original_kkt<LassoPenalty>(K, y, pw, off, code, params, lam, x, a0, pen);
  }
  const VectorXd Ax = glm_cert_product(A, x);
  const GlmLassoKnownProduct<Design> K{A, Ax};
  return glm_original_kkt<LassoPenalty>(K, y, pw, off, code, params, lam, x, a0, pen);
}

// The point after its intercept refit, with the gradient A'u there. The path
// certificate forms these for a block of points with one matrix product.
struct GlmLassoRefitPoint { GlmLassoPointEval at; GlmLassoEval er; double ar = 0.0; VectorXd g; };

// With `reuse`, `at` (optional) holds A x and the loss at (x, a0); when absent
// they are formed once here, and `at_out` (optional) receives them for the
// caller's next step at the same point.
template <typename Design>
GlmLassoGap glm_lasso_gap(const Design& A, const VectorXd& y, const VectorXd& pw,
    const VectorXd& off, int code, const fglm::FamilyParams& params,
    double lam, const VectorXd& pf, const VectorXd& x, double a0,
    bool reuse = false, const GlmLassoPointEval* at = nullptr, GlmLassoPointEval* at_out = nullptr,
    const GlmLassoRefitPoint* pre = nullptr) {
  GlmLassoGap out;
  if (!x.allFinite() || !std::isfinite(a0)) return out;
  // With reuse, one product A x is formed for the loss at (x, a0) and the
  // trial points of the intercept refit, and the loss at the refit point is
  // the refit's own last evaluation. Each evaluation is the same arithmetic
  // as glm_lasso_eval at that point.
  VectorXd Ax_local;
  GlmLassoEval e0;
  if (!reuse) {
    e0 = glm_lasso_eval(A, y, pw, off, code, params, x, a0);
  } else if (at && at->valid()) {
    e0 = at->e;
  } else {
    Ax_local = glm_cert_product(A, x);
    e0 = glm_lasso_eval_ax(Ax_local, y, pw, off, code, params, x, a0);
  }
  const VectorXd* Ax = !reuse ? nullptr : ((at && at->valid()) ? &at->Ax : &Ax_local);
  if (at_out && reuse && e0.valid) { at_out->Ax = *Ax; at_out->e = e0; }
  const double pen = glm_lasso_penalty(x, lam, pf);
  if (!e0.valid || !std::isfinite(pen)) return out;
  out.objective = e0.loss + pen;
  out.deviance = 2.0 * A.rows() * e0.loss;
  std::vector<int> U;
  if (pf.size()) for (int j = 0; j < x.size(); ++j) if (pf(j) == 0.0) U.push_back(j);
  VectorXd xr = x; double ar = a0;
  GlmLassoEval er = e0;
  if (pre) {
    er = pre->er; ar = pre->ar;
  } else if (reuse) {
    glm_lasso_refit_unpenalized(A, y, pw, off, code, params, U, xr, ar, Ax, &er);
  } else {
    glm_lasso_refit_unpenalized(A, y, pw, off, code, params, U, xr, ar);
    er = glm_lasso_eval(A, y, pw, off, code, params, xr, ar);
  }
  if (!pre && (!er.valid || !(er.loss <= e0.loss + glm_loss_rounding(A.rows()) * std::abs(e0.loss)))) { xr = x; ar = a0; er = e0; }
  VectorXd g;
  if (pre) g = pre->g; else g = A.transpose() * er.u;
  // Conditions (i)-(ii) are used below by dropping a0 sum(u) and (A'u)_U. The
  // refit can stop early (singular Fisher matrix, no acceptable step, budget)
  // or be reverted, so check that the remaining scores are at rounding level,
  // |sum u| + ||(A'u)_U||_inf <= 1e-12 sum |u_i|; otherwise the bound is not
  // established and the point is reported with an infinite gap (uncertified).
  {
    double su = 0.0;
    for (int j : U) su = std::max(su, std::abs(g(j)));
    if (!(std::abs(er.u.sum()) + su <= 1e-12 * er.u.cwiseAbs().sum())) return out;
  }
  for (int j : U) g(j) = 0.0;   // vanish at the refit point, to the tolerance above
  double theta = 1.0;
  for (int j = 0; j < x.size(); ++j) {
    const double c = lasso_weight(pf, j);
    if (!(c > 0.0) || std::isinf(c)) continue;
    const double a = std::abs(g(j));
    if (a > lam * c) theta = std::min(theta, lam * c / a);
  }
  double lin = 0.0;
  for (int j = 0; j < x.size(); ++j) if (xr(j) != 0.0) {
    const double c = lasso_weight(pf, j);
    lin += std::max(0.0, lam * c * std::abs(xr(j)) + theta * xr(j) * g(j));
  }
  const double refit_gain = std::max(0.0, e0.loss - er.loss);   // same penalty: U unpenalized
  // Fenchel-Young term sum_i [phi_i(t_i) + phi_i*(theta u_i) - theta u_i t_i] >= 0.
  // Canonical links: phi_i is c_i (b(eta) - y eta) + const with c_i = w_i / n,
  // and for v = theta u_i the supremum defining phi_i* is attained where
  // b'(eta) = q_i := theta mu_i + (1 - theta) y_i, which gives
  //   phi_i(t_i) + phi_i*(theta u_i) - theta u_i t_i = c_i [half unit deviance of
  //   q_i against mu_i] = c_i KL(q_i || mu_i)
  // (Bernoulli, Poisson, Gaussian and Gamma divergences), computed below with
  // the family deviance at "response" q. It is second order in 1 - theta, as
  // in the Gaussian case. Other links: the same supremum, computed per
  // observation by glm_lasso_fenchel_young; if that fails, the convexity bound
  // phi_i*(theta u_i) <= theta phi_i*(u_i) + (1 - theta) phi_i*(0), with
  // phi_i*(0) = 0, gives the first-order (1 - theta) L.
  double fy;
  if (theta >= 1.0) fy = 0.0;
  else if (code == fglm::FAM_GAUSSIAN_IDENTITY || code == fglm::FAM_BINOMIAL_LOGIT ||
           code == fglm::FAM_POISSON_LOG || code == fglm::FAM_GAMMA_INVERSE) {
    fy = glm_canonical_fenchel_young(code, params, y, pw, er, theta, A.rows());
    if (!std::isfinite(fy) || fy < 0.0) fy = (1.0 - theta) * er.loss;
  } else {
    fy = glm_lasso_fenchel_young(y, pw, code, params, er, theta, A.rows());
    if (!std::isfinite(fy) || fy < 0.0) fy = (1.0 - theta) * er.loss;
  }
  out.bound = refit_gain + fy + lin;
  out.relative = out.objective > 0.0 ? out.bound / out.objective
                 : (out.bound == 0.0 ? 0.0 : std::numeric_limits<double>::infinity());
  return out;
}

// Curvature kept across the polish's steps. Each step of the
// polish below forms the quadratic model's weights at the current point,
// the weighted design and, inside the active-set solve, the support's Gram
// matrix (n k^2) and its factor; on the census binomial large path at
// tol = 1e-4 its 49 steps over 25 points spent most of their time there.
// After a step that the line search accepted at full length, the next step
// keeps the model's weights, weighted design and factor (a proximal
// quasi-Newton step with the previous curvature, which Lee, Sun and Saunders
// (2014) cover with the same sufficient-decrease line search) and only
// updates the linear term to the current score; the factor is then repaired
// as the support changes instead of rebuilt. A step shorter than the full
// step, a failed active-set solve or a non-descent direction forms the model
// afresh at the next step. SSNAL_POLISH_CURVATURE_REUSE=0 forms it at every
// step.
// The certificate's switches, read from the environment on the main thread
// when the certificate call or its CV job is built, and installed for the
// thread that runs it (GlmCertScope in glm_lasso_certify_core), so a worker
// thread reads no environment. Outside a certificate call the environment
// is read directly.
struct GlmCertSwitches {
  bool curvature = true, pivot = true;
};
inline GlmCertSwitches glm_cert_switches_from_env() {
  auto on = [](const char* k) { const char* e = std::getenv(k); return !(e && std::atoi(e) == 0); };
  GlmCertSwitches w;
  w.curvature = on("SSNAL_POLISH_CURVATURE_REUSE");
  w.pivot = on("SSNAL_CERT_NEWTON_PIVOT");
  return w;
}
// Counts of the certificate's refinements (observational), returned by the
// certificate entries as `work` (glm_cert_work_names).
struct GlmCertCounts { double pivots = 0, kept_steps = 0, fresh_steps = 0; };
struct GlmCertContext { bool active = false; GlmCertSwitches sw; GlmCertCounts counts; };
inline GlmCertContext& glm_cert_context() { thread_local GlmCertContext c; return c; }
inline bool glm_polish_curvature_reuse_enabled() {
  const GlmCertContext& c = glm_cert_context();
  if (c.active) return c.sw.curvature;
  const char* e = std::getenv("SSNAL_POLISH_CURVATURE_REUSE");
  return !(e && std::atoi(e) == 0);
}
// Installs the switches for this thread for the duration of one certificate
// call and resets the counts; restores the previous state on exit.
struct GlmCertScope {
  GlmCertContext saved;
  explicit GlmCertScope(const GlmCertSwitches& sw)
      : saved(glm_cert_context()) {
    GlmCertContext& c = glm_cert_context();
    c.active = true; c.sw = sw; c.counts = GlmCertCounts();
    lasso_polish_counts() = LassoPolishCounts();
    lasso_polish_sparse_gram_count() = 0;
  }
  // polish repairs, polish rebuilds, sparse first Grams, support Newton
  // pivots, polish steps on kept curvature, polish steps on a fresh model
  std::vector<double> work() const {
    const GlmCertContext& c = glm_cert_context();
    return {lasso_polish_counts().repaired, lasso_polish_counts().rebuilt,
            lasso_polish_sparse_gram_count(), c.counts.pivots, c.counts.kept_steps,
            c.counts.fresh_steps};
  }
  ~GlmCertScope() { glm_cert_context() = saved; }
};
inline std::vector<std::string> glm_cert_work_names() {
  return {"polish_factor_repaired", "polish_factor_rebuilt", "polish_sparse_gram",
          "support_newton_pivots", "polish_kept_curvature_steps", "polish_fresh_steps"};
}

// Proximal Newton polish (Lee, Sun and Saunders, 2014, SIAM J. Optim. 24,
// 1420-1443, with exact subproblems): at (x, a0) the loss is replaced by its
// quadratic model in the linear predictor (the observed information of
// glm_model_weights for the non-canonical links; the Fisher
// matrix when that is switched off or not positive at every observation, a
// proximal quasi-Newton step), the resulting weighted Gaussian lasso, with
// the intercept profiled out by weighted centering, is solved exactly by
// lasso_active_set_polish, and a backtracking line search on F accepts the
// step when F decreases by at least 1e-4 t Delta, where
//   Delta = u'(da 1 + A dx) + P(x + dx) - P(x) < 0
// is the decrease predicted by the model (Lee, Sun and Saunders, 2014,
// condition 2.19 with alpha = 1e-4). Iterates until the certificate passes.
template <typename Design>
bool glm_lasso_polish(const Design& A, const VectorXd& y, const VectorXd& pw,
    const VectorXd& off, int code, const fglm::FamilyParams& params,
    double lam, const LassoPenalty& pen, double tol, VectorXd& x, double& a0,
    int max_outer = 30, bool reuse = false, const GlmLassoPointEval* at = nullptr) {
  const int n = A.rows(), p = A.cols();
  bool moved = false;
  // With `reuse`, `cur` holds A x and the loss at the current point (x, a0).
  GlmLassoPointEval cur;
  if (reuse && at) cur = *at;
  // Curvature kept across steps (glm_polish_curvature_reuse_enabled
  // above): the model's weights, its weighted design and the factor of the
  // active-set solve, refreshed after any step that was not a full step.
  const bool keep_model = glm_polish_curvature_reuse_enabled();
  bool have_model = false, refresh = true;
  VectorXd wv, abar, s;
  double sumw = 0.0;
  typename WeightedDesign<Design>::type Atil(n, p);
  FaceCache model_factor;
  for (int outer = 0; outer < max_outer; ++outer) {
    if (reuse && !cur.valid()) {
      cur.Ax = glm_cert_product(A, x); cur.e = glm_lasso_eval_ax(cur.Ax, y, pw, off, code, params, x, a0);
    }
    const GlmLassoEval e = reuse ? cur.e : glm_lasso_eval(A, y, pw, off, code, params, x, a0);
    if (!e.valid) break;
    const double F = e.loss + glm_lasso_penalty(x, lam, pen.pf);
    const bool fresh = !keep_model || !have_model || refresh;
    if (fresh) glm_cert_context().counts.fresh_steps += 1;
    else glm_cert_context().counts.kept_steps += 1;
    // Quadratic model of the loss in the linear predictor: weights wv and
    // working response z with wv_i (z_i - t_i) = -n u_i (the negative
    // score), t_i = eta_i - off_i. With the Fisher weights this is the IRLS
    // response t_i + (y_i - mu_i) / mu'_i; with the observed weights
    // (glm_model_weights) the model is the second-order Taylor
    // expansion of the loss and the step a proximal Newton step.
    VectorXd z(n);
    if (fresh) {
      const bool obs = glm_model_weights(e, y, pw, code, params, wv);
      for (int i = 0; i < n; ++i) {
        if (!(wv(i) > 0.0) || !std::isfinite(wv(i)) || e.me(i) == 0.0) { wv(i) = 0.0; z(i) = e.eta(i) - off(i); }
        else if (obs) z(i) = e.eta(i) - off(i) - (double)n * e.u(i) / wv(i);
        else z(i) = e.eta(i) - off(i) + (y(i) - e.mu(i)) / e.me(i);
      }
      sumw = wv.sum();
      if (!(sumw > 0.0)) break;
      abar = design_weighted_mean(A, wv, sumw);
      s = wv.cwiseSqrt() / std::sqrt((double)n);
      design_reweight(Atil, A, s, abar);
      model_factor.reset();
      have_model = true; refresh = false;
    } else {
      // Kept weights wv: the model's linear term is the current score u, so
      // wv_i (z_i - t_i) = -n u_i as above (for the Fisher weights the
      // working response t_i + (y_i - mu_i) / mu'_i is this same value).
      for (int i = 0; i < n; ++i)
        z(i) = wv(i) > 0.0 ? e.eta(i) - off(i) - (double)n * e.u(i) / wv(i) : e.eta(i) - off(i);
    }
    const double zbar = wv.dot(z) / sumw;
    const VectorXd btil = s.cwiseProduct((z.array() - zbar).matrix());
    VectorXd xn = x;
    const bool okp = lasso_active_set_polish(Atil, btil, lam, pen.pf, xn, nullptr,
                                             keep_model ? &model_factor : nullptr);
    if (!okp) { if (!fresh) { refresh = true; continue; } break; }
    const double an = zbar - abar.dot(xn);
    const VectorXd dx = xn - x;
    const double da = an - a0;
    const VectorXd Adx = A * dx;
    const double Delta = e.u.dot(Adx) + da * e.u.sum() +
        glm_lasso_penalty(xn, lam, pen.pf) - glm_lasso_penalty(x, lam, pen.pf);
    // When the predicted decrease is at rounding level the point is optimal
    // to rounding in objective, but the model's minimizer can still repair a
    // dual infeasibility of that size, which the (first-order) gap sees. The
    // full step is then taken if it does not raise F beyond rounding.
    const double fl = 1e-14 * std::abs(F);
    if (!(Delta < -fl)) {
      if (!fresh && !(std::abs(Delta) <= fl)) { refresh = true; continue; }
      if (!(std::abs(Delta) <= fl) || (dx.norm() == 0.0 && da == 0.0)) break;
      const VectorXd xt = x + dx;
      GlmLassoPointEval nxt;
      if (reuse) { nxt.Ax = glm_cert_product(A, xt); nxt.e = glm_lasso_eval_ax(nxt.Ax, y, pw, off, code, params, xt, a0 + da); }
      else nxt.e = glm_lasso_eval(A, y, pw, off, code, params, xt, a0 + da);
      const GlmLassoEval& et = nxt.e;
      if (!et.valid || !(et.loss + glm_lasso_penalty(xt, lam, pen.pf) <= F + fl)) break;
      x = xt; a0 += da; moved = true;
      if (reuse) cur = std::move(nxt);
      const double kkt = glm_lasso_kkt(A, y, pw, off, code, params, lam, x, a0, pen, reuse, &cur);
      const GlmLassoGap gp = glm_lasso_gap(A, y, pw, off, code, params, lam, pen.pf, x, a0, reuse, &cur);
      if (kkt <= tol && gp.relative <= tol) break;
      refresh = true;   // a kept model at rounding level: form it afresh
      continue;
    }
    bool accepted = false;
    double t = 1.0;
    for (int ls = 0; ls < 40; ++ls, t *= 0.5) {
      const VectorXd xt = x + t * dx;
      const double at_ = a0 + t * da;
      GlmLassoPointEval nxt;
      if (reuse) { nxt.Ax = glm_cert_product(A, xt); nxt.e = glm_lasso_eval_ax(nxt.Ax, y, pw, off, code, params, xt, at_); }
      else nxt.e = glm_lasso_eval(A, y, pw, off, code, params, xt, at_);
      const GlmLassoEval& et = nxt.e;
      if (!et.valid) continue;
      const double Ft = et.loss + glm_lasso_penalty(xt, lam, pen.pf);
      if (Ft <= F + 1e-4 * t * Delta) {
        x = xt; a0 = at_; accepted = true;
        // A full step that achieved less than half the decrease its model
        // predicted: the model no longer describes the loss well.
        if (t == 1.0 && !(F - Ft >= 0.5 * -Delta)) refresh = true;
        if (reuse) cur = std::move(nxt);
        break;
      }
    }
    if (!accepted) { if (!fresh) { refresh = true; continue; } break; }
    moved = true;
    // A step shorter than the full step: the model no longer describes the
    // loss well enough, so the next step forms it afresh.
    if (t < 1.0) refresh = true;
    // Stall rule: the polish ends after a step that needed 20 or more
    // halvings (t <= 2^-20). This is an empirical rule, not a bound: the
    // Armijo test guarantees a decrease of at least 1e-4 t |Delta|, and the
    // decrease can be as large as about t |F'(x; dx)|. It was chosen from
    // the saturated tail of a 2000 x 500 binomial path, where the
    // polish took 30 steps of about 30 halvings each, 1 to 2 s per point, and
    // certified none of them. The rule cannot make a reported certificate
    // unsound: the polish only proposes a candidate, and whether the returned
    // point is certified is decided by the residual test and the duality gap
    // evaluated at that point (glm_lasso_certify_point), after which the
    // re-solve still runs for a point that fails. It can in principle forgo
    // a certification that further polishing would reach; none was observed
    // on the designs tried, among them eight near-collinear binomial designs.
    if (t <= std::ldexp(1.0, -20)) break;
    const double kkt = glm_lasso_kkt(A, y, pw, off, code, params, lam, x, a0, pen, reuse, &cur);
    const GlmLassoGap gp = glm_lasso_gap(A, y, pw, off, code, params, lam, pen.pf, x, a0, reuse, &cur);
    if (kkt <= tol && gp.relative <= tol) break;
  }
  return moved;
}

// Buffers kept across the points of one certificate call.
struct GlmLassoWorkspace {
  MatrixXd cols;   // columns A_J of a dense design (glm_lasso_support_newton)
};

// Columns J of the design, in the design's own storage.
inline MatrixXd glm_lasso_columns(const MatrixXd& A, const std::vector<int>& J) {
  MatrixXd out(A.rows(), (int)J.size());
  for (int c = 0; c < (int)J.size(); ++c) out.col(c) = A.col(J[c]);
  return out;
}
inline SparseAffineDesign glm_lasso_columns(const SparseAffineDesign& A, const std::vector<int>& J) {
  return A.subset(J);
}

// Cheap first attempt, the GLM counterpart of lasso_support_cg: Newton steps
// on the smooth problem obtained by fixing the support J of x and its signs,
//   min over (a0, x_J) of L(x, a0) + lambda sum_J c_j sign(x_j) x_j,
// with the matrix H = M'(W/n)M, M = [1, A_J], W the Fisher or observed
// weights (glm_model_weights), applied matrix-free
// (2 n |J| per product) and the Newton system solved by conjugate gradients
// to ||res|| ||x_J|| <= 0.1 tol F (the Cauchy-Schwarz bound on the active part
// of the gap, as in the Gaussian case), at most 100 iterations. A step is
// accepted by backtracking on F only if no coordinate changes sign, so every
// accepted point lies in the same orthant and lowers F. At most four steps;
// returns true only when the certificate passes. When the support or signs
// are wrong, or H is badly conditioned, it fails and the caller continues
// with the re-solve and the proximal Newton polish.
// Pivots. A loose engine point often carries a coordinate that
// the solution sets to zero: the Newton step on its support then crosses
// zero, and the step used to fail there, sending the point to the proximal
// Newton polish (16 of the 25 polished points of the census binomial large
// path at tol = 1e-4, and all 9 of the binomial sparse path). With `pivot`,
// a step whose full length would cross zero is tried first at the first
// crossing, where the blocking coordinate is exactly zero; the objective is
// the smooth signed function on the closed orthant there, so the same
// sufficient-decrease test applies. When it is accepted, the coordinate
// leaves the support and the Newton steps restart on the smaller support
// (a primal active-set method that only removes coordinates, as the
// restricted Newton step of the engine; glm_cd_inner.h). A coordinate the
// solution needs to add still fails the certificate and goes to the polish.
// At most kGlmSupportNewtonPivots pivots (the engine's pivot budget,
// mcp_newton_max_pivots). SSNAL_CERT_NEWTON_PIVOT=0 restores the failure at
// the first crossing.
static const int kGlmSupportNewtonPivots = 8;
inline bool glm_support_newton_pivot_enabled() {
  const GlmCertContext& c = glm_cert_context();
  if (c.active) return c.sw.pivot;
  const char* e = std::getenv("SSNAL_CERT_NEWTON_PIVOT");
  return !(e && std::atoi(e) == 0);
}
template <typename Design>
bool glm_lasso_support_newton_once(const Design& A, const VectorXd& y, const VectorXd& pw,
    const VectorXd& off, int code, const fglm::FamilyParams& params, double lam,
    const LassoPenalty& pen, double tol, VectorXd& x, double& a0, double& kkt_out,
    GlmLassoGap* gap_out, bool reuse, const GlmLassoPointEval* at,
    GlmLassoWorkspace* ws, bool* pivoted) {
  const int n = A.rows();
  std::vector<int> J;
  for (int j = 0; j < x.size(); ++j)
    if (x(j) != 0.0 || (pen.pf.size() && pen.pf(j) == 0.0)) J.push_back(j);
  const int k = J.size();
  if (k == 0 || k >= n) return false;
  VectorXd sgn(k);
  for (int c = 0; c < k; ++c) {
    const double cw = lasso_weight(pen.pf, J[c]);
    sgn(c) = cw == 0.0 ? 0.0 : lam * cw * (x(J[c]) > 0.0 ? 1.0 : (x(J[c]) < 0.0 ? -1.0 : 0.0));
  }
  // The Newton steps on the columns AJ = A_J (a matrix or a map of the
  // workspace buffer; the same arithmetic either way).
  auto run = [&](const auto& AJ) -> bool {
    // With `reuse`, `cur` holds A x and the loss at the current point (x, a0).
    GlmLassoPointEval cur;
    if (reuse && at) cur = *at;
    for (int step = 0; step < 4; ++step) {
      if (reuse && !cur.valid()) {
        cur.Ax = glm_cert_product(A, x); cur.e = glm_lasso_eval_ax(cur.Ax, y, pw, off, code, params, x, a0);
      }
      const GlmLassoEval e = reuse ? cur.e : glm_lasso_eval(A, y, pw, off, code, params, x, a0);
      if (!e.valid) return false;
      const double F = e.loss + glm_lasso_penalty(x, lam, pen.pf);
      VectorXd xJ(k);
      for (int c = 0; c < k; ++c) xJ(c) = x(J[c]);
      VectorXd grad(k + 1);
      grad(0) = e.u.sum();
      grad.tail(k) = AJ.transpose() * e.u + sgn;
      // Fisher matrix, or the observed one (glm_model_weights)
      VectorXd wmod;
      glm_model_weights(e, y, pw, code, params, wmod);
      const VectorXd wn = wmod / (double)n;
      auto Hmul = [&](const VectorXd& v) {
        const VectorXd Mv = (AJ * VectorXd(v.tail(k))).array() + v(0);
        const VectorXd q = wn.cwiseProduct(Mv);
        VectorXd out(k + 1);
        out(0) = q.sum(); out.tail(k) = AJ.transpose() * q;
        return out;
      };
      const double target = 0.1 * tol * F / std::max(xJ.norm(), 1e-300);
      VectorXd d = VectorXd::Zero(k + 1), res = -grad, dir = res;
      double rr = res.squaredNorm();
      bool reached = std::sqrt(rr) <= target;
      for (int it = 0; it < 100 && !reached; ++it) {
        const VectorXd Hd = Hmul(dir);
        const double dHd = dir.dot(Hd);
        if (!(dHd > 0.0)) return false;
        const double alpha = rr / dHd;
        d += alpha * dir; res -= alpha * Hd;
        const double rr_new = res.squaredNorm();
        dir = res + (rr_new / rr) * dir; rr = rr_new;
        reached = std::sqrt(rr) <= target;
      }
      if (!reached || !d.allFinite()) return false;
      const double slope = grad.dot(d);
      if (!(slope < 0.0)) return false;
      // First crossing of zero along the step (pivot route): tb < 1 when the
      // full step would change a sign.
      double tb = 1.0;
      if (pivoted) {
        for (int c = 0; c < k; ++c) {
          if (sgn(c) == 0.0 || !(d(c + 1) * xJ(c) < 0.0)) continue;
          tb = std::min(tb, -xJ(c) / d(c + 1));
        }
      }
      bool accepted = false;
      for (double t = tb < 1.0 ? tb : 1.0; t > 1e-6; t *= 0.5) {
        VectorXd xt = x; bool flip = false, at_bound = false;
        for (int c = 0; c < k; ++c) {
          double v = xJ(c) + t * d(c + 1);
          if (tb < 1.0 && t == tb && sgn(c) != 0.0 && d(c + 1) * xJ(c) < 0.0 &&
              -xJ(c) / d(c + 1) <= tb * (1.0 + 1e-14)) {
            v = 0.0; at_bound = true;   // the blocking coordinate(s), exactly zero
          } else if (sgn(c) != 0.0 && !(v * xJ(c) > 0.0)) { flip = true; break; }
          xt(J[c]) = v;
        }
        if (flip) return false;
        if (at_bound) {
          const double at_ = a0 + t * d(0);
          GlmLassoPointEval nxt;
          if (reuse) { nxt.Ax = glm_cert_product(A, xt); nxt.e = glm_lasso_eval_ax(nxt.Ax, y, pw, off, code, params, xt, at_); }
          else nxt.e = glm_lasso_eval(A, y, pw, off, code, params, xt, at_);
          if (nxt.e.valid && nxt.e.loss + glm_lasso_penalty(xt, lam, pen.pf) <= F + 1e-4 * t * slope) {
            x = xt; a0 = at_; *pivoted = true;
            glm_cert_context().counts.pivots += 1;
            return false;   // restart on the smaller support
          }
          continue;
        }
        const double at_ = a0 + t * d(0);
        GlmLassoPointEval nxt;
        if (reuse) { nxt.Ax = glm_cert_product(A, xt); nxt.e = glm_lasso_eval_ax(nxt.Ax, y, pw, off, code, params, xt, at_); }
        else nxt.e = glm_lasso_eval(A, y, pw, off, code, params, xt, at_);
        const GlmLassoEval& et = nxt.e;
        if (!et.valid) continue;
        if (et.loss + glm_lasso_penalty(xt, lam, pen.pf) <= F + 1e-4 * t * slope) {
          x = xt; a0 = at_; accepted = true;
          if (reuse) cur = std::move(nxt);
          break;
        }
      }
      if (!accepted) return false;
      kkt_out = glm_lasso_kkt(A, y, pw, off, code, params, lam, x, a0, pen, reuse, &cur);
      const GlmLassoGap gp = glm_lasso_gap(A, y, pw, off, code, params, lam, pen.pf, x, a0, reuse, &cur);
      if (gap_out) *gap_out = gp;
      if (kkt_out <= tol && gp.relative <= tol) return true;
    }
    return false;
  };
  // Dense designs with a workspace: the columns are copied into a buffer kept
  // across the points of the path. A fresh n x |J| matrix per point costs
  // about four times the copy itself (first-touch page faults on the new
  // memory: 5.6 against 1.5 ms for 10000 x 700 columns). The buffer grows by
  // doubling, up to min(p, n) columns (k < n here).
  if constexpr (std::is_same<Design, MatrixXd>::value) {
    if (ws) {
      if (ws->cols.rows() != n || ws->cols.cols() < k) {
        const int cap = std::min<int>(A.cols(), n);
        const int grown = ws->cols.rows() == n ? 2 * (int)ws->cols.cols() : 0;
        ws->cols.resize(n, std::min(cap, std::max(k, grown)));
      }
      Eigen::Map<MatrixXd, Eigen::Aligned16> AJ(ws->cols.data(), n, k);
      for (int c = 0; c < k; ++c) AJ.col(c) = A.col(J[c]);
      return run(AJ);
    }
  }
  const auto AJ = glm_lasso_columns(A, J);
  return run(AJ);
}

template <typename Design>
bool glm_lasso_support_newton(const Design& A, const VectorXd& y, const VectorXd& pw,
    const VectorXd& off, int code, const fglm::FamilyParams& params, double lam,
    const LassoPenalty& pen, double tol, VectorXd& x, double& a0, double& kkt_out,
    GlmLassoGap* gap_out = nullptr, bool reuse = false, const GlmLassoPointEval* at = nullptr,
    GlmLassoWorkspace* ws = nullptr) {
  const int max_piv = glm_support_newton_pivot_enabled() ? kGlmSupportNewtonPivots : 0;
  for (int piv = 0; ; ++piv) {
    bool pivoted = false;
    // After a pivot the incoming evaluation no longer describes the point.
    const bool ok = glm_lasso_support_newton_once(A, y, pw, off, code, params, lam, pen, tol,
        x, a0, kkt_out, gap_out, reuse, piv == 0 ? at : nullptr, ws,
        piv < max_piv ? &pivoted : nullptr);
    if (ok || !pivoted) return ok;
  }
}

struct GlmLassoPointCertificate {
  double kkt = std::numeric_limits<double>::infinity();
  double relative_gap = std::numeric_limits<double>::infinity();
  double deviance = std::numeric_limits<double>::infinity();
  bool polished = false;
};

// `kkt` is the solver's reported residual for (x, a0); it is kept unless the
// point is replaced. A point failing the test is first refined by Newton
// steps on its support (glm_lasso_support_newton), then by the proximal Newton
// polish, and last re-solved by the path's own solver, warm-started at the
// point, with a tolerance tightened in proportion to the shortfall (`resolve`,
// at most two rounds): the gap is first order in the stationarity error, so a
// point that passes the residual test at tol usually needs a residual about
// tol / relative_gap times smaller. Measured on the standing binomial
// benchmarks, the re-solve cost 3 to 4 path points per call, more than the
// polish, so it is kept for points the polish cannot finish. Closed-domain
// links (binomial log, Poisson identity and square root) are only re-solved,
// by their domain ADMM route: their solutions can lie on the domain boundary,
// where the interior stationarity residual and the Fisher model of the two
// Newton refinements do not apply.
using GlmResolve = std::function<bool(VectorXd&, double&, double&, double)>;

template <typename Design>
GlmLassoPointCertificate glm_lasso_certify_point(const Design& A, const VectorXd& y,
    const VectorXd& pw, const VectorXd& off, int code, const fglm::FamilyParams& params,
    double lam, const LassoPenalty& pen, double tol, double kkt, VectorXd& x, double& a0,
    bool allow_polish, const GlmResolve& resolve = GlmResolve(), bool reuse = false,
    GlmLassoWorkspace* ws = nullptr, const GlmLassoRefitPoint* pre = nullptr) {
  GlmLassoPointCertificate out;
  out.kkt = kkt;
  GlmLassoPointEval at0;   // A x and the loss at the incoming point (with reuse)
  GlmLassoGap gp = glm_lasso_gap(A, y, pw, off, code, params, lam, pen.pf, x, a0, reuse, pre ? &pre->at : nullptr, &at0, pre);
  out.relative_gap = gp.relative; out.deviance = gp.deviance;
  // As for the Gaussian lasso, only points whose residual passed are refined.
  if ((kkt <= tol && gp.relative <= tol) || !allow_polish || !(kkt <= tol)) return out;
  // Replace (x, a0) by a candidate when it is certified, or when it lowers
  // both the objective and the gap bound.
  // `known`: the gap at (xc, ac) when the caller already formed it there.
  auto consider = [&](const VectorXd& xc, double ac, double kc, const GlmLassoGap* known = nullptr) {
    const GlmLassoGap gc = (known && reuse) ? *known
                           : glm_lasso_gap(A, y, pw, off, code, params, lam, pen.pf, xc, ac, reuse);
    const bool pass_c = kc <= tol && gc.relative <= tol;
    if (pass_c || (gc.objective < gp.objective && gc.bound < gp.bound)) {
      x = xc; a0 = ac; gp = gc;
      out.kkt = kc; out.relative_gap = gc.relative; out.deviance = gc.deviance;
      out.polished = true;
    }
    return out.kkt <= tol && out.relative_gap <= tol;
  };
  if (!glm_has_convex_domain(code)) {
    VectorXd xc = x; double ac = a0, kc = 0.0;
    GlmLassoGap gs;
    // On success the support Newton step has evaluated the gap at its point.
    if (glm_lasso_support_newton(A, y, pw, off, code, params, lam, pen, tol, xc, ac, kc, &gs,
                                 reuse, &at0, reuse ? ws : nullptr) &&
        consider(xc, ac, kc, &gs)) return out;
    // The polish starts from the support Newton step's last point when that
    // step moved (each accepted step and pivot lowered F), with the pivot
    // route on; otherwise from the incoming point.
    const bool from_sn = glm_support_newton_pivot_enabled() && (ac != a0 || xc != x);
    VectorXd xp = from_sn ? xc : x; double ap = from_sn ? ac : a0;
    if (glm_lasso_polish(A, y, pw, off, code, params, lam, pen, tol, xp, ap, 30, reuse,
                         from_sn ? nullptr : &at0) &&
        consider(xp, ap, glm_original_kkt<LassoPenalty>(A, y, pw, off, code, params, lam, xp, ap, pen)))
      return out;
  }
  if (resolve) {
    for (int round = 0; round < 2; ++round) {
      const double shortfall = std::max(out.relative_gap / tol, out.kkt / tol);
      if (!std::isfinite(shortfall)) break;
      const double tol2 = std::max(1e-15, tol * std::min(0.1, 0.1 / shortfall));
      VectorXd xc = x; double ac = a0, kc = 0.0;
      if (!resolve(xc, ac, kc, tol2)) break;
      if (consider(xc, ac, kc)) return out;
    }
  }
  return out;
}

}  // namespace sparsenal
#endif
