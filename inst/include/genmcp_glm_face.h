#ifndef SPARSENAL_GENMCP_GLM_FACE_H
#define SPARSENAL_GENMCP_GLM_FACE_H

// The loss of a GLM, 1/2 dev(y, b0 + A beta + off), for the Newton descent of
// genmcp_face_descent.h. The intercept is eliminated from each step.

#include "families.h"
#include "glm_observed_info.h"
#include "genmcp_face_descent.h"
#include "genlasso_domain_newton.h"

namespace sparsenal {

inline bool genmcp_glm_face_enabled() {
  const char* e = std::getenv("SSNAL_GENMCP_GLM_FACE");
  return !(e && e[0] == '0');
}

template <typename Design>
struct GenmcpGlmLoss {
  static constexpr bool kDiagonal = false;
  using ArrayXd = Eigen::ArrayXd;
  const Design& A;
  const VectorXd& off;
  const int code;
  const fglm::FamilyParams& params;
  const ArrayXd ya, pwa;
  double b0;
  MatrixXd Z, WZ;
  VectorXd eta, et, Zd, w, h0;
  ArrayXd mu, me, va;
  double g0 = 0.0, sw = 0.0, d0 = 0.0;
  const DomainLoss* domain = nullptr;   // replaces the loss when rows are held at zero

  GenmcpGlmLoss(const Design& A_, const VectorXd& y, const VectorXd& pw, const VectorXd& off_, int code_,
                const fglm::FamilyParams& params_, double a0)
      : A(A_), off(off_), code(code_), params(params_), ya(y.array()), pwa(pw.array()), b0(a0),
        mu(y.size()), me(y.size()), va(y.size()) {}
  double value(const VectorXd& at) {
    if (domain) return domain->value(at);
    const ArrayXd ea = at.array();
    if (!fglm::valideta(code, params, ea)) return std::numeric_limits<double>::infinity();
    fglm::linkinv(code, params, ea, mu);
    if (!fglm::validmu(code, params, mu)) return std::numeric_limits<double>::infinity();
    return 0.5 * fglm::dev_from_eta_sum(code, params, ya, ea, pwa);
  }
  bool fits(int K) const { return K < A.rows() && (double)K * A.rows() <= 16.0 * 1024 * 1024; }
  double start(const std::vector<int>& label, int K, const VectorXd& a) {
    Z = MatrixXd::Zero(A.rows(), K);
    for (int j = 0; j + 1 < (int)label.size(); ++j) {
      if (label[j] == K) continue;
      if constexpr (std::is_same<Design, SparseAffineDesign>::value) A.add_col(j, Z.col(label[j]));
      else Z.col(label[j]) += A.col(j);
    }
    return at_joined(a);
  }
  double at_joined(const VectorXd& a) {
    eta = (Z * a.head(Z.cols()) + off).array() + b0;
    return value(eta);
  }
  bool gradient(VectorXd& g) {
    if (domain) {
      VectorXd score;
      domain->derivatives(eta, score, w);
      sw = w.sum(); g0 = score.sum();
      if (!(sw > 0.0) || !w.allFinite() || !score.allFinite()) return false;
      g.head(Z.cols()) = Z.transpose() * score;
      return true;
    }
    // mu belongs to eta here: the accepted trial was the last one evaluated.
    fglm::mu_eta(code, params, eta.array(), me);
    fglm::variance(code, params, mu, va);
    const VectorXd score = (pwa * (mu - ya) * me / va).matrix();
    ArrayXd wa(eta.size());
    if (code == fglm::FAM_GAMMA_LOG) wa = pwa * ya / mu;
    else glm_model_weight_array(code, params, ya, pwa, eta.array(), mu, me, pwa * me.square() / va, wa);
    w = wa.matrix();
    sw = w.sum();
    if (!(sw > 0.0) || !w.allFinite() || !score.allFinite()) return false;
    g0 = score.sum();
    g.head(Z.cols()) = Z.transpose() * score;
    return true;
  }
  void hessian(MatrixXd& H, VectorXd& rhs) {
    WZ = w.cwiseMax(0.0).cwiseSqrt().asDiagonal() * Z;
    H = MatrixXd::Zero(Z.cols(), Z.cols());
    add_gram(H, WZ.transpose());
    h0 = Z.transpose() * w;
    add_gram(H, h0, -1.0 / sw);
    rhs += h0 * (g0 / sw);
  }
  void set_intercept(const VectorXd& e) { d0 = -(g0 + h0.dot(e)) / sw; }
  double intercept_slope() const { return g0 * d0; }
  void direction(const VectorXd& d) { Zd = (Z * d.head(Z.cols())).array() + d0; }
  double at(double s) { et = eta + s * Zd; return value(et); }
  void accept(double s) { eta = et; b0 += s * d0; }
  void join(const std::vector<int>& to, int K, int q) {
    MatrixXd Zn = MatrixXd::Zero(Z.rows(), q);
    for (int c = 0; c < K; ++c) if (to[c] < q) Zn.col(to[c]) += Z.col(c);
    Z.swap(Zn);
  }
};

// Lowers F from (beta, a0) and returns true, or returns false with the
// arguments unchanged. `steps` counts the Newton systems.
template <typename Design>
bool genmcp_glm_face_descend(const Design& A, const VectorXd& y, const VectorXd& pw,
                             const VectorXd& off, int code, const fglm::FamilyParams& params,
                             const FusedRows& fused, double lambda, double k, const VectorXd* rw,
                             int max_steps, VectorXd& beta, double& a0, double& objective, int& steps) {
  GenmcpGlmLoss<Design> loss(A, y, pw, off, code, params, a0);
  if (!genmcp_face_descend(loss, (int)A.cols(), fused, lambda, k, rw, max_steps, beta, objective, steps))
    return false;
  a0 = loss.b0;
  return true;
}

// The same for the likelihoods with a closed domain: Newton steps on the
// augmented Lagrangian of genlasso_domain_newton.h, with new multipliers after
// each round until the held rows are at zero. The intercept then moves by the
// remaining violation. The caller accepts the point by its MCP objective.
template <typename Design>
bool genmcp_domain_descend(const Design& A, const VectorXd& y, const VectorXd& pw,
                           const VectorXd& off, int code, const fglm::FamilyParams& params,
                           const FusedRows& fused, double lambda, double k, const VectorXd* rw,
                           int max_steps, VectorXd& nu, VectorXd& beta, double& a0, int& steps) {
  DomainLoss domain(y, pw, code);
  if (nu.size() == y.size()) domain.nu = nu;
  VectorXd eta = (A * beta + off).array() + a0;
  domain.scale(eta);
  double shift = 0.0;
  for (int round = 0; round < 10; ++round) {
    GenmcpGlmLoss<Design> loss(A, y, pw, off, code, params, a0);
    loss.domain = &domain;
    double F = std::numeric_limits<double>::infinity();
    if (!genmcp_face_descend(loss, (int)A.cols(), fused, lambda, k, rw, max_steps, beta, F, steps))
      return false;
    a0 = loss.b0;
    eta = (A * beta + off).array() + a0;
    domain.update(eta);
    shift = domain.shift(eta, a0);
    if (shift <= 1e-11 * (1.0 + eta.cwiseAbs().maxCoeff())) break;
  }
  nu = domain.nu;
  a0 += domain.s * shift;
  return true;
}

}  // namespace sparsenal
#endif
