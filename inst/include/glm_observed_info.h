#ifndef SPARSENAL_GLM_OBSERVED_INFO_H
#define SPARSENAL_GLM_OBSERVED_INFO_H
// ---------------------------------------------------------------------------
// Observed information of the loss in the linear predictor.
//
// The refits of the certificates (glm_lasso_refit_unpenalized in glm_lasso_certificate.h,
// coef_glm_refit in coef_certificate.h) minimize L = sum_i phi_i(t_i) over
// the intercept and a set U of coordinates, t = eta + offset. They used the
// Fisher weight w_i = pw_i mu'^2 / V as the curvature of phi_i. That is the
// second derivative of phi_i only for a canonical link; otherwise the steps
// are Fisher scoring, which converges linearly near the minimizer with rate
// the spectral radius of I - H_F^{-1} H_O (H_F, H_O the expected and observed
// matrices). On a Gamma log MCP path that rate rose from 0.37 to 0.75 along
// the path and the refit stopped on its slow-progress rule exactly where it
// passed 0.5 (section 6).
//
// Derivation. One observation, linear predictor t, mean mu = linkinv(t),
// mu' = dmu/dt, mu'' = d2mu/dt2, variance function V(mu), V' = dV/dmu, and
//   phi(t) = (pw / 2n) d(y, mu(t)),
// d the unit deviance. For each family here the derivative of d in mu is
//   d_mu(y, mu) = -2 (y - mu) / V(mu):
//   Gaussian  d = (y - mu)^2:                         d_mu = -2 (y - mu), V = 1;
//   binomial  d = 2[y log(y/mu) + (1-y) log((1-y)/(1-mu))]:
//             d_mu = 2[-y/mu + (1-y)/(1-mu)] = 2 (mu - y) / (mu (1 - mu)), V = mu (1 - mu);
//   Poisson   d = 2[y log(y/mu) - (y - mu)]:          d_mu = 2 (1 - y/mu) = 2 (mu - y) / mu, V = mu;
//   Gamma     d = 2[-log(y/mu) + (y - mu)/mu]:        d_mu = 2 (1/mu - y/mu^2) = 2 (mu - y) / mu^2, V = mu^2.
// By the chain rule
//   phi'(t)  = (pw / 2n) d_mu mu' = (pw / n) (mu - y) mu' / V          (= u in GlmLassoEval),
//   phi''(t) = (pw / n) [ mu' mu' / V + (mu - y) d/dt (mu' / V) ],
//   d/dt (mu' / V) = mu'' / V - mu' V' mu' / V^2,
// so, in the units of the Fisher weight (GlmLassoEval::w, without the 1/n),
//   w_obs = pw [ mu'^2 / V + (mu - y) (mu'' / V - mu'^2 V' / V^2) ].
// The first term is the Fisher weight w; the second has expectation 0 under
// E y = mu. It vanishes identically when mu' = c V for a constant c (the
// canonical links up to an affine change of t: c = 1 for Gaussian identity,
// binomial logit and Poisson log; c = -1 for Gamma inverse, where
// mu' = -1/t^2 = -mu^2): then mu'' = c V' mu' = c^2 V' V and the bracket is
// c^2 V' - c^2 V' = 0. For those links w_obs = w and nothing changes.
//
// Closed forms used below (each from the general formula):
//   Gamma log      mu' = mu'' = mu, V = mu^2, V' = 2 mu:
//                  1 + (mu - y)(1/mu - 2/mu) = 1 + (y - mu)/mu = y / mu;
//   Gamma identity mu' = 1, mu'' = 0: 1/mu^2 - 2 (mu - y)/mu^3 = (2y - mu) / mu^3;
//   Gaussian log   mu' = mu'' = mu, V = 1, V' = 0: mu^2 + (mu - y) mu = mu (2 mu - y);
//   the others (binomial probit, cloglog and log, Poisson identity and sqrt,
//   Gaussian inverse) by the general formula with the family's mu_eta,
//   d2mu_deta2, variance and dvariance.
// For the binomial probit and cloglog links phi is convex in t wherever the
// mean is inside its range (so w_obs >= 0 up to rounding there): phi =
// (pw / n)[-y log mu - (1-y) log(1 - mu)] + const with 0 <= y <= 1, and each
// of -log Phi(t), -log(1 - Phi(t)) = -log Phi(-t), -log(1 - exp(-e^t)) and
// -log exp(-e^t) = e^t is convex: (log Phi)'' = -phi(t)(t Phi(t) + phi(t)) /
// Phi^2 <= 0 because h(t) = t Phi(t) + phi(t) has h' = Phi > 0 and h -> 0 as
// t -> -inf; and d/dt[-log(1 - exp(-s))] with s = e^t is -s / (e^s - 1),
// increasing in t because s / (e^s - 1) has derivative
// (e^s - 1 - s e^s) / (e^s - 1)^2 < 0 (1 - s < e^{-s}). The argument is for
// the exact link. The family code clamps the probit and cloglog means to
// [eps, 1 - eps] and floors mu' at eps (families.h, R's conventions), so the
// computed loss is flat in t past the clamp (its second derivative is 0),
// while the general formula combines the floored mu' with the unclamped
// mu'' and can be large and negative there (probit, y = 0, t = 9: -8;
// cloglog, y = 0, t = 4: -52.6). At such an
// observation (mu or 1 - mu within 4 eps of 0, or mu' within 4 eps of its
// floor) the Fisher weight is used, which is consistent with the clamped loss
// to rounding (it is about eps there) and is positive.
// The observed weight is 0 for some observations at which the loss is linear
// in t: binomial log with y = 1 (w_obs = pw mu (1 - y) / (1 - mu)^2) and
// Poisson identity with y = 0 (w_obs = pw y / mu^2). For the Gamma identity,
// Gaussian log and Gaussian inverse links w_obs can be negative because those
// losses are not convex in t; the refits then check the matrix and fall back
// to Fisher scoring.
//
// Dispersion. The loss is the deviance over 2n, without the dispersion phi_d:
// the negative log-likelihood is L / phi_d plus terms free of the
// coefficients, so its gradient and observed information are those of L
// divided by the same constant, and the Newton direction H^{-1} g is the
// same. phi_d never enters the refit.
//
// The weights are returned in the units of the Fisher weight pw mu'^2 / V
// (without the 1/n). The Fisher weight replaces an entry that is not finite,
// a clamped binomial entry (above), and a nonnegative entry below 1e-8 times
// the Fisher weight (finding M2: for the Gamma log link with y near 0,
// w_obs = pw y / mu is tiny and the polish's working response
// t - n u / w_obs, about -mu / y, would be of order 1e10, which costs
// precision in the weighted least-squares subproblem). For the convex losses
// (every link here except Gamma identity and Gaussian log and inverse) a
// negative entry is rounding and is replaced as well. These replacements
// only change the step matrix, never what a step is accepted on. Negative
// entries of the nonconvex links are kept.
#include "families.h"
#include <Eigen/Dense>
#include <cmath>
#include <cstdlib>
#include <limits>

namespace sparsenal {

// Links whose observed and expected information coincide (mu' = c V above).
// Gamma inverse is one of them, unlike glm_link_is_canonical (glm_solve.h),
// which marks the links whose score carries no mu'/V factor (c = 1).
inline bool glm_observed_equals_fisher(int code) {
  return code == fglm::FAM_GAUSSIAN_IDENTITY || code == fglm::FAM_BINOMIAL_LOGIT ||
         code == fglm::FAM_POISSON_LOG || code == fglm::FAM_GAMMA_INVERSE;
}

// The observed-information Newton refits of the certificates and the
// restated separation rule are on unless SSNAL_GLM_REFIT_NEWTON is 0 (then Fisher
// scoring and the simpler slow-progress rule).
inline bool glm_refit_newton_enabled() {
  const char* e = std::getenv("SSNAL_GLM_REFIT_NEWTON");
  return !(e && e[0] == '0');
}

// The observed-information model of the polish steps (proximal Newton and
// support Newton of the coefficient and lasso certificates, the reduced
// Newton loops of the generalized lasso polish) is on unless
// SSNAL_GLM_POLISH_OBSERVED is 0 or the refits are switched off.
inline bool glm_polish_observed_enabled() {
  const char* e = std::getenv("SSNAL_GLM_POLISH_OBSERVED");
  return !(e && e[0] == '0') && glm_refit_newton_enabled();
}

// Observed weights at the linear predictor eta (offset included), mean mu,
// mu' = me, and Fisher weights wf (pw me^2 / V).
inline Eigen::ArrayXd glm_observed_weight_array(int code, const fglm::FamilyParams& params,
    const Eigen::ArrayXd& y, const Eigen::ArrayXd& pw, const Eigen::ArrayXd& eta,
    const Eigen::ArrayXd& mu, const Eigen::ArrayXd& me, const Eigen::ArrayXd& wf) {
  if (glm_observed_equals_fisher(code)) return wf;
  const Eigen::Index n = eta.size();
  Eigen::ArrayXd wo(n);
  if (code == fglm::FAM_GAMMA_LOG) {
    wo = pw * y / mu;
  } else if (code == fglm::FAM_GAMMA_IDENTITY) {
    wo = pw * (2.0 * y - mu) / mu.cube();
  } else if (code == fglm::FAM_GAUSSIAN_LOG) {
    wo = pw * mu * (2.0 * mu - y);
  } else {
    Eigen::ArrayXd d2(n), var(n), dv(n);
    fglm::d2mu_deta2(code, params, eta, mu, me, d2);
    fglm::variance(code, params, mu, var);
    fglm::dvariance(code, params, mu, dv);
    wo = pw * (me.square() / var + (mu - y) * (d2 / var - me.square() * dv / var.square()));
  }
  const bool binom = code == fglm::FAM_BINOMIAL_PROBIT || code == fglm::FAM_BINOMIAL_CLOGLOG ||
                     code == fglm::FAM_BINOMIAL_LOG;
  const double edge = 4.0 * std::numeric_limits<double>::epsilon();
  const bool convex = fglm::family_eta_convex(code, params);
  for (Eigen::Index i = 0; i < n; ++i) {
    const bool clamped = binom && (mu(i) <= edge || 1.0 - mu(i) <= edge || std::abs(me(i)) <= edge);
    // For the convex losses a negative entry can only be rounding (the exact
    // zeros of the binomial log link at y = 1 and the Poisson identity link at
    // y = 0 come out near -1e-16 relative), so it is treated as tiny.
    const bool tiny = convex ? wo(i) < 1e-8 * wf(i) : (wo(i) >= 0.0 && wo(i) < 1e-8 * wf(i));
    if (!std::isfinite(wo(i)) || clamped || tiny) wo(i) = wf(i);
  }
  return wo;
}

// Weights of the quadratic model of a polish step: the observed ones when
// the polish switch is on, the link is not one where they equal the Fisher
// weights, and every observed weight is positive wherever the Fisher weight
// is (so the model is convex and keeps every observation's linear term);
// the Fisher weights wf otherwise. Returns whether the observed ones were
// taken.
inline bool glm_model_weight_array(int code, const fglm::FamilyParams& params,
    const Eigen::ArrayXd& y, const Eigen::ArrayXd& pw, const Eigen::ArrayXd& eta,
    const Eigen::ArrayXd& mu, const Eigen::ArrayXd& me, const Eigen::ArrayXd& wf,
    Eigen::ArrayXd& out) {
  out = wf;
  if (!glm_polish_observed_enabled() || glm_observed_equals_fisher(code)) return false;
  const Eigen::ArrayXd wo = glm_observed_weight_array(code, params, y, pw, eta, mu, me, wf);
  for (Eigen::Index i = 0; i < wo.size(); ++i)
    if (wf(i) > 0.0 && !(wo(i) > 0.0)) return false;
  out = wo;
  return true;
}

// Step weights of the reduced Newton loops of the generalized lasso polish
// (genlasso_polish.h): the Fisher weights pw mu'^2 / V, or the observed ones
// under the conditions of glm_model_weight_array.
inline Eigen::ArrayXd glm_polish_weights(int code, const fglm::FamilyParams& params,
    const Eigen::ArrayXd& y, const Eigen::ArrayXd& pw, const Eigen::ArrayXd& eta,
    const Eigen::ArrayXd& mu, const Eigen::ArrayXd& me, const Eigen::ArrayXd& var) {
  const Eigen::ArrayXd wf = pw * me.square() / var;
  Eigen::ArrayXd out;
  glm_model_weight_array(code, params, y, pw, eta, mu, me, wf, out);
  return out;
}

}  // namespace sparsenal

#endif
