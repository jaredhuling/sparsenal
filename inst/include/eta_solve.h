#ifndef SPARSENAL_ETA_SOLVE_H
#define SPARSENAL_ETA_SOLVE_H
// Linear-predictor driver eta_solve_one<Penalty, Loss>: the outer proximal Newton loop of
// glm_solve_one for a loss given as a function of the linear predictor,
// without the GLM special cases (no domain ADMM, no intercept, no Fisher
// weights). Per outer step:
//   1. L, its gradient u in eta and g = A'u; the stop is the relative
//      stationarity residual of the original objective,
//      ||x - prox(x - g)|| / (1 + ||x|| + ||g||) < tol (glm_solve_one's).
//   2. On a refresh (first step, line-search backtrack, or a stall of the
//      residual by the GLM freezing rule when freezing is on) the loss
//      supplies a curvature factor and the weighted design Atil; the working
//      response btil carries the exact current gradient, so a frozen factor
//      keeps an exact linear term (Section 2.4).
//   3. The subproblem min (1/2)||Atil x - btil||^2 + lambda P(x) is solved by
//      glm_inner_step, the family-free inner step shared with glm_solve_one.
//   4. Step-halving line search on L + P with the GLM driver's acceptance
//      rule (and its MCP guard on the coordinate-descent route).
// Loss interface (duck typed): has_intercept (false here), eval(eta, CoxEval&),
// value(eta), refresh_curvature(eta) (freeze the curvature at eta),
// rows() (rows of the curvature factor and of Atil), weighted_design(A, Atil,
// exact), working_response(Atil, x0, Ax, g, exact, btil). A is the dense
// design with rows in the loss's order.
//
// Penalties: those of glm_inner_step (lasso, MCP), and the sparse group lasso
// EtaSglPenalty, whose subproblem is solved by the block coordinate
// descent of the GLM sparse group lasso path (glm_sgl_cd_inner.h) through the
// eta_inner_step overload below. The TWIN penalties run through the
// generic step (the coordinate-descent inner solve takes TWIN's exact scalar
// coordinate minimizer, glm_cd_twin); their stop and eta_kkt use the
// curvature-consistent stationarity map of the GLM TWIN fits with the exact
// coordinate curvatures of the loss at the current point
// (eta_stationarity_map below).
#include "glm_solve.h"
#include "cox_loss.h"
#include "penalty_sgl.h"
#include "glm_sgl_cd_inner.h"
#include "coef_certificate.h"
#include "gaussian_group_bcd.h"
#include "eta_support_newton.h"
#include "sgl_exact_block.h"    // EtaSglPenalty, EtaSglExactBlocks
#include <cmath>
#include <cstdlib>
#include <functional>
#include <limits>

namespace sparsenal {

struct EtaSolveOptions {
  double tol = 1e-6;
  int max_irls = 100;
  int max_outer = 1000;
  int max_inner = 50;
  double sigma_scale = 5.0;
  double sigma_max = 1e6;
  int solver_code = 0;
  int glm_method = 2;        // 1 = SSNAL inner, 2 = coordinate descent inner
  bool exact = true;         // exact curvature factor (else diagonal model)
  bool freeze = true;        // weight freezing when n > p
  double cd_c = 0.001;       // CD forcing constant
  bool cd_aa = true;         // Anderson acceleration in the CD inner solve
};

struct EtaSolveResult {
  VectorXd x;
  double loss = 0.0;      // L at the returned point
  int iter = 0;
  int refresh = 0;        // curvature refreshes
  double sigma = 1.0;
  double kkt = std::numeric_limits<double>::infinity();
  bool converged = false;
  int diag_steps = 0;     // outer steps on the diagonal model (exact factor lost rows)
  int curv_mismatch = 0;  // steps whose frozen curvature was replaced by another caller
  int diag_lost = 0;      // 1 when the solve ended because the diagonal model also lost rows
  int twin_pg_steps = 0;  // TWIN: proximal gradient steps taken after a failed line search
  int gmcp_pg_steps = 0;  // group MCP: the same, for EtaGroupMcpPenalty
  int newton = 0;         // Newton steps on the support (eta_support_newton.h)
};

// Certificate check of the caller, consulted whenever the stationarity
// residual passes tol. It sees the current x of the reduced
// problem and returns kEtaAccept (stop), or kEtaTighten after lowering tol
// (in place): the solve then continues from the same frozen curvature,
// weighted design and inner caches instead of being restarted by the caller.
enum { kEtaAccept = 0, kEtaTighten = 1 };
using EtaCheck = std::function<int(const VectorXd&, double&)>;

// Curvature carried from one reduced solve to the next along a path:
// the window Gram G = Atil' Atil of the last solve, the design columns it
// belongs to (ids of the full design) and the loss's curvature epoch it was
// formed at. A solve that starts from the loss's frozen curvature reuses G on
// the columns it shares with that solve and borders it with the new ones.
struct EtaCarry {
  std::vector<int> W;
  MatrixXd G;
  long epoch = -1;
  bool have = false;
};
inline bool cox_carry_env() {
  const char* e = std::getenv("SPARSENAL_NO_COX_CARRY");
  return !(e && std::atoi(e) == 1);
}

// SPARSENAL_NO_COX_CONTINUE=1: restart the solve for each tightening of the
// certificate tolerance (the L2 behavior) instead of continuing it.
inline bool cox_continue_env() {
  const char* e = std::getenv("SPARSENAL_NO_COX_CONTINUE");
  return !(e && std::atoi(e) == 1);
}
// SPARSENAL_NO_COX_WORKBUF=1: each reduced solve allocates its own weighted
// design instead of sharing the path's work buffer.
inline bool cox_workbuf_env() {
  const char* e = std::getenv("SPARSENAL_NO_COX_WORKBUF");
  return !(e && std::atoi(e) == 1);
}

// SPARSENAL_NO_COX_GRAMCD=1: the covariance active cycle of the CD inner
// solve only from n >= 16 |W| (the GLM threshold) instead of n >= 4 |W|.
inline bool cox_gramcd_env() {
  const char* e = std::getenv("SPARSENAL_NO_COX_GRAMCD");
  return !(e && std::atoi(e) == 1);
}

inline bool cox_exact_hessian_env() {
  const char* e = std::getenv("SPARSENAL_NO_COX_EXACT_HESSIAN");
  return !(e && std::atoi(e) == 1);
}

// SPARSENAL_NO_COX_GROUP_EXACT=1: sparse group lasso subproblems by the majorized
// block coordinate descent of glm_sgl_cd_inner.h instead of exact block
// minimization.
inline bool cox_group_exact_env() {
  const char* e = std::getenv("SPARSENAL_NO_COX_GROUP_EXACT");
  return !(e && std::atoi(e) == 1);
}

// The subproblem step of eta_solve_one: glm_inner_step for the penalties it
// handles. For the sparse group lasso: the block coordinate
// descent of glm_sgl_cd_solve_one on (Atil, btil), warm started at x, with
// the exact block minimizer EtaSglExactBlocks as its block update, its
// restricted Newton finish on the window Gram of the inner state, and the
// forcing tolerance of the CD route of glm_inner_step (cd_c times the
// residual, tightened tenfold, to at most 1e-6 of its value, when an outer
// step does not lower the residual by 10% after a subproblem that returned
// within three sweeps). The block iterations stop at a hundredth of the
// sweep stopping threshold tol (1 + ||btil||). SPARSENAL_NO_COX_GROUP_EXACT=1
// takes the majorized block steps instead. Measured on simulated designs:
// exact blocks against majorized steps, and against the SSNAL sparse group
// lasso solver (ssnal_sgl_solve_one) as the subproblem solver past rows / 2
// nonzero coefficients, which was 3 to 15 times slower on n = 200, p = 2000
// paths and is not used.
template <typename Penalty, typename AtilT>
inline InnerStepResult eta_inner_step(const AtilT& Atil, const VectorXd& btil,
    double lambda, const VectorXd& x, const Penalty& pen, double kkt,
    double inner_tol, int inner_outer, double lambda_prev, double& sigma,
    double& sig_scaled, double wscale, const InnerStepPolicy& pol,
    InnerStepState& st, GlmWork& ws) {
  return glm_inner_step(Atil, btil, lambda, x, pen, kkt, inner_tol, inner_outer, lambda_prev,
                        sigma, sig_scaled, wscale, pol, st, ws);
}
template <typename AtilT>
inline InnerStepResult eta_inner_step(const AtilT& Atil, const VectorXd& btil,
    double lambda, const VectorXd& x, const EtaSglPenalty& pen, double kkt,
    double inner_tol, int inner_outer, double lambda_prev, double& sigma,
    double& sig_scaled, double wscale, const InnerStepPolicy& pol,
    InnerStepState& st, GlmWork& ws) {
  (void)inner_tol; (void)inner_outer; (void)lambda_prev; (void)sig_scaled; (void)wscale; (void)ws;
  InnerStepResult out;
  if (std::isfinite(st.cd_kkt_prev) && kkt > 0.9 * st.cd_kkt_prev && st.cd_prev_sweeps <= 3)
    st.cd_tighten = std::max(1e-6, 0.1 * st.cd_tighten);
  st.cd_kkt_prev = kkt;
  out.cd_inner_tol = std::min(1e-3, std::max(1e-12, pol.cd_c * st.cd_tighten * kkt));
  SglResult r;
  if (cox_group_exact_env()) {
    EtaSglExactBlocks<AtilT> blocks(Atil, pen, lambda, 0.01 * out.cd_inner_tol * (1.0 + btil.norm()));
    const SglBlockSolver solver = [&blocks](int g, const VectorXd& d, const VectorXd& bg, VectorXd& u) {
      blocks(g, d, bg, u);
    };
    r = glm_sgl_cd_solve_one(Atil, btil, pen.gid, pen.w, pen.groups,
                             pen.alpha * lambda, (1.0 - pen.alpha) * lambda, x, sigma,
                             out.cd_inner_tol, pol.cd_maxsweep, nullptr, &st.wgram, &solver);
  } else {
    r = glm_sgl_cd_solve_one(Atil, btil, pen.gid, pen.w, pen.groups,
                             pen.alpha * lambda, (1.0 - pen.alpha) * lambda, x, sigma,
                             out.cd_inner_tol, pol.cd_maxsweep, nullptr, &st.wgram);
  }
  st.cd_prev_sweeps = r.outer;
  out.x_trial = std::move(r.beta);
  return out;
}

// Group MCP penalty for the linear-predictor driver:
//   sum_g MCP(||x_g||_2; lambda w_g, gamma),
// MCP(t; mu, gamma) = mu t - t^2 / (2 gamma) for t <= gamma mu and
// gamma mu^2 / 2 beyond, over the non-overlapping groups gid (0-based,
// nondecreasing: the columns of a group are contiguous, which the block
// coordinate descent of gaussian_group_bcd.h needs), the convention of the
// GLM and Gaussian group MCP (grpreg's grMCP with w_g = sqrt(|g|)). gamma > 1.
// prox(v, t, sigma) is the proximal map of sigma P_lambda at v with
// t = sigma lambda (the MCPPenalty convention), radial per group: with
// s = ||v_g||, mu = lambda w_g, 0 when s <= sigma mu, v_g (s - sigma mu) /
// ((1 - sigma / gamma) s) when s <= gamma mu, v_g beyond (sigma < gamma). The
// driver's stop and eta_kkt use the unit-step map x - prox(x - g, lambda, 1),
// the residual of the GLM group MCP certificate (glm_group_mcp.h).
// SPARSENAL_NO_COX_GMCP_PG=1: no proximal gradient step after a failed line
// search of a group MCP solve (eta_solve_one).
inline bool cox_gmcp_pg_env() {
  const char* e = std::getenv("SPARSENAL_NO_COX_GMCP_PG");
  return !(e && std::atoi(e) == 1);
}
// SPARSENAL_NO_COX_GMCP_CG=1: the refits of the group MCP local gap solve their
// Newton systems directly (eta_refit_cg not used).
inline bool cox_gmcp_cg_env() {
  const char* e = std::getenv("SPARSENAL_NO_COX_GMCP_CG");
  return !(e && std::atoi(e) == 1);
}
// SPARSENAL_NO_COX_GMCP_GRAM=1: the block engine forms the Gram matrix of each
// group MCP subproblem itself (at every outer step).
inline bool cox_gmcp_gram_env() {
  const char* e = std::getenv("SPARSENAL_NO_COX_GMCP_GRAM");
  return !(e && std::atoi(e) == 1);
}
struct EtaGroupMcpPenalty {
  Eigen::VectorXi gid;
  VectorXd w;
  double gamma = 3.0;
  std::vector<std::vector<int>> groups;
  double value(const VectorXd& x, double lambda) const {
    double v = 0.0;
    for (int g = 0; g < (int)groups.size(); ++g) {
      double s2 = 0.0;
      for (int j : groups[g]) s2 += x(j) * x(j);
      v += group_mcp_value(std::sqrt(s2), lambda * w(g), gamma);
    }
    return v;
  }
  VectorXd prox(const VectorXd& v, double t, double sigma) const {
    VectorXd out = v;
    const double lambda = sigma > 0.0 ? t / sigma : 0.0;
    for (int g = 0; g < (int)groups.size(); ++g) {
      const double mu = lambda * w(g);
      double s2 = 0.0;
      for (int j : groups[g]) s2 += v(j) * v(j);
      const double s = std::sqrt(s2);
      if (s <= sigma * mu) { for (int j : groups[g]) out(j) = 0.0; }
      else if (s <= gamma * mu) {
        const double f = (s - sigma * mu) / ((1.0 - sigma / gamma) * s);
        for (int j : groups[g]) out(j) = v(j) * f;
      }
    }
    return out;
  }
};

// The group MCP subproblem min 1/2 ||Atil x - btil||^2 + sum_g MCP(||x_g||;
// lambda w_g, gamma): the exact block coordinate descent of the GLM
// group MCP (gaussian_group_bcd_path with GroupMcpRule; each block update is
// the global minimizer of its nonconvex block model, never above the current
// block), warm started at x, as glm_group_mcp_path calls it. Its tolerance is
// the GLM route's forcing tolerance, 0.1 times the outer residual (at most
// 1e-3), with that route's stall guard: an outer step that does not lower the
// residual by 10% tightens it tenfold (to at most 1e-6 of its value, never
// below 1e-12). The sweeps are capped at the coordinate-descent route's cap
// (pol.cd_maxsweep, 1000; the GLM route allows 100,000): on n = 200, p = 2000
// (150 events) one saturated point took 31 s of 100 outer steps at the
// 100,000 cap and 0.6 s at 1000, with the same residual (1.6e-5) and support;
// the block engine's rescue Newton step starts at a fifth of the cap.
template <typename AtilT>
inline InnerStepResult eta_inner_step(const AtilT& Atil, const VectorXd& btil,
    double lambda, const VectorXd& x, const EtaGroupMcpPenalty& pen, double kkt,
    double inner_tol, int inner_outer, double lambda_prev, double& sigma,
    double& sig_scaled, double wscale, const InnerStepPolicy& pol,
    InnerStepState& st, GlmWork& ws) {
  (void)inner_tol; (void)inner_outer; (void)lambda_prev; (void)sig_scaled; (void)wscale; (void)ws;
  (void)sigma;
  InnerStepResult out;
  if (std::isfinite(st.cd_kkt_prev) && kkt > 0.9 * st.cd_kkt_prev)
    st.cd_tighten = std::max(1e-6, 0.1 * st.cd_tighten);
  st.cd_kkt_prev = kkt;
  out.cd_inner_tol = std::max(1e-12, st.cd_tighten * std::min(1e-3, 0.1 * kkt));
  GroupMcpRule rule; rule.gamma = pen.gamma;
  VectorXd lam1(1); lam1(0) = lambda;
  const MatrixXd Ad = Atil;   // the block engine takes a MatrixXd
  // Gram route (rows >= columns): the Gram matrix Atil'Atil is formed once per
  // curvature refresh and kept in the inner state's window Gram (invalidated
  // at every refresh, ist.refresh), instead of at every outer step inside the
  // block engine (SPARSENAL_NO_COX_GMCP_GRAM=1: formed there each time).
  const MatrixXd* gin = nullptr;
  const int nr = (int)Atil.rows(), pc = (int)Atil.cols();
  if (nr >= pc && pc <= kGlmWindowGramMaxP && cox_gmcp_gram_env()) {
    if (!st.wgram.valid || st.wgram.G.rows() != pc) { st.wgram.G = design_gram(Atil); st.wgram.valid = true; }
    gin = &st.wgram.G;
  }
  const auto r = gaussian_group_bcd_path(Ad, btil, lam1, pen.gid, pen.w, out.cd_inner_tol, 0, 0, 0.0,
                                         pol.cd_maxsweep, rule, nullptr, &x, nullptr, nullptr, nullptr,
                                         nullptr, nullptr, nullptr, gin);
  out.x_trial = r[0].beta;
  // Dead columns (as in EtaSglExactBlocks): a column whose
  // squared norm is at most 1e-20 times the largest (a constant column, which
  // centering makes zero) does not move the loss, and the penalty is smallest
  // at 0, so its coefficient is set to exactly 0. The block engine otherwise
  // leaves rounding-level values there (eigenvector mixing of a singular
  // block; measured up to 1.7e-16 on n = 200, p = 20 with a constant column,
  // in a penalized and in an unpenalized group), which df counts.
  const VectorXd cn2 = Atil.colwise().squaredNorm().transpose();
  const double hmax = cn2.size() ? cn2.maxCoeff() : 0.0;
  for (int j = 0; j < pc; ++j) if (!(cn2(j) > 1e-20 * hmax)) out.x_trial(j) = 0.0;
  st.cd_prev_sweeps = r[0].outer;
  return out;
}

// Group MCP blocks of the Newton steps on the support (eta_support_newton.h).
template <> struct SupportGroups<EtaGroupMcpPenalty> { static constexpr bool value = true; };
inline RadialSlope support_slope(const EtaGroupMcpPenalty& pen, int g, double t, double lambda) {
  return mcp_radial(t, lambda * pen.w(g), pen.gamma);
}

// Stationarity map of the original objective at x (gradient g = A' grad L at
// the linear predictor eta). For the TWIN penalties it is the
// curvature-consistent map of the GLM TWIN fits (TwinPenalty::
// stationarity_map_curvature): coordinate j is stationary when x_j is the
// global minimizer of the coordinate model d_j/2 b^2 - (d_j x_j - g_j) b +
// lambda pf_j rho(|b|), with d_j = A_j' H A_j / n the exact coordinate
// curvature of the loss at eta (CoxLoss::coordinate_curvature, a const
// evaluation that leaves the frozen curvature of a running solve untouched);
// otherwise the unit-step map x - prox(x - g).
template <typename Penalty, typename Loss, typename AT>
inline VectorXd eta_stationarity_map(const AT& A, const Loss& loss, const VectorXd& eta,
                                     const VectorXd& x, const VectorXd& g, double lambda,
                                     const Penalty& pen) {
  if constexpr (std::is_same<Penalty, TwinPenalty>::value) {
    const VectorXd d = loss.coordinate_curvature(eta, A);
    if (d.size() != x.size()) return VectorXd::Constant(x.size(), std::numeric_limits<double>::infinity());
    return pen.stationarity_map_curvature(x, g, lambda, d);
  } else {
    (void)A; (void)loss; (void)eta;
    return original_stationarity_map(x, g, lambda, pen);
  }
}

template <typename Penalty, typename Loss>
inline double eta_kkt(const Eigen::Ref<const MatrixXd>& A, Loss& loss, const VectorXd& off,
                      double lambda, const VectorXd& x, const Penalty& pen,
                      double* loss_out = nullptr) {
  CoxEval e;
  const VectorXd eta = A * x + off;
  if (!loss.eval(eta, e)) return std::numeric_limits<double>::infinity();
  if (loss_out) *loss_out = e.value;
  const VectorXd g = A.transpose() * e.grad;
  const VectorXd map = eta_stationarity_map(A, loss, eta, x, g, lambda, pen);
  return map.norm() / (1.0 + x.norm() + g.norm());
}

template <typename Penalty, typename Loss>
inline EtaSolveResult eta_solve_one(const Eigen::Ref<const MatrixXd>& A, Loss& loss, const VectorXd& off,
                                    double lambda, VectorXd x, double sigma,
                                    const Penalty& pen, const EtaSolveOptions& opt,
                                    double lambda_prev = -1.0, GlmWork* work = nullptr,
                                    const EtaCheck* check = nullptr, EtaCarry* carry = nullptr,
                                    const std::vector<int>* Wids = nullptr,
                                    SupportGram<Loss>* sgram = nullptr) {
  static_assert(!Loss::has_intercept, "eta_solve_one: losses with an intercept use glm_solve_one");
  // n: rows of the curvature factor, the weighted design Atil and btil
  // (loss.rows()); the design A and eta have loss.n() rows.
  const int n = loss.rows(), p = A.cols(), nobs = A.rows();
  const double tol_req = opt.tol;   // the caller's tol (opt may alias state the check lowers)
  double tol = opt.tol;
  double sigma_max = proximal_sigma_limit(pen, opt.sigma_max);
  sigma = bounded_proximal_sigma(pen, sigma, sigma_max);
  const bool direct = true;
  const bool use_cd = (opt.glm_method == 2);
  int cd_maxsweep = 1000;
  { const char* e = std::getenv("SSNAL_GLM_CD_MAXSWEEP"); if (e) cd_maxsweep = std::max(1, std::atoi(e)); }
  const bool wf_enabled = opt.freeze && (n > p);
  const double WF_RHO = 0.7;

  GlmWork work_local;
  GlmWork& ws = work ? *work : work_local;
  GlmAtilType<MatrixXd> Atil = glm_make_atil<MatrixXd>(ws.atil, n, p, work ? 0 : p);
  InnerStepState ist(n, p);
  InnerStepPolicy ipol;
  ipol.direct = direct;
  ipol.cd = use_cd;
  ipol.cd_c = opt.cd_c;
  ipol.cd_aa = opt.cd_aa;
  ipol.wf_enabled = wf_enabled;
  ipol.cd_maxsweep = cd_maxsweep;
  ipol.solver_code = opt.solver_code;
  ipol.max_inner = opt.max_inner;
  ipol.sigma_scale = opt.sigma_scale;
  ipol.sigma_max = sigma_max;
  ipol.wsig = false;
  ipol.prof = false;
  double sig_scaled = -1.0;
  // Covariance active cycle from n >= 4 |W|. The window Gram of
  // the exact Cox curvature is formed for the restricted Newton steps anyway
  // (the working set is close to the support), so the coordinate updates can
  // read it instead of passing over n rows. Same sweeps and outer steps;
  // lasso paths of n = 10000, p = 1000 and n = 2000, p = 200 took 1.35 and
  // 1.45 times less, n = 5000, p = 1000 1.06 times less (ratio 2 gave the
  // same times; at n = 200, p = 2000 ratio 0 was 1.4 times slower, 2 to 8
  // unchanged). MCP paths were unchanged.
  if (cox_gramcd_env()) ist.wgram.gcd_ratio = 4;

  EtaSolveResult res;
  bool wf_have = false, wf_force = false;
  // Carried curvature (EtaCarry): start from the loss's frozen curvature,
  // reuse the carried Gram on the shared columns and border it with the new
  // ones. Until the first refresh of this solve the freezing rule asks for a
  // hundredfold residual decrease per step (CARRY_RHO) instead of WF_RHO,
  // since the curvature may be from an earlier lambda. CARRY_RHO = 0.01 was
  // chosen on the L3 designs (0.1 and 0.25 let a stale curvature run for many
  // slow steps; 0.003 and 0.001 refresh about as often as no carry). The first
  // step of a carried solve always uses the carried curvature (there is no
  // residual ratio yet); it is safe because every step is accepted only by the
  // line search on the true objective and the stop uses a fresh residual.
  bool carried = false;
  bool diag_window = false;   // the current window uses the diagonal model
  long own_epoch = -1;        // curvature epoch this solve's Atil was built from
  const double CARRY_RHO = 0.01;
  if (carry && Wids && wf_enabled && loss.has_curvature()) {
    loss.weighted_design(A, Atil, opt.exact);
    wf_have = true; carried = true; own_epoch = loss.curvature_epoch();
    if (carry->have && carry->epoch == loss.curvature_epoch() && ist.wgram.on) {
      int idmax = 0;
      for (int j : carry->W) idmax = std::max(idmax, j);
      for (int j : *Wids) idmax = std::max(idmax, j);
      std::vector<int> oldpos(idmax + 1, -1);
      for (int c = 0; c < (int)carry->W.size(); ++c) oldpos[carry->W[c]] = c;
      std::vector<int> from(p), fresh;
      for (int c = 0; c < p; ++c) { from[c] = oldpos[(*Wids)[c]]; if (from[c] < 0) fresh.push_back(c); }
      MatrixXd Gn(p, p);
      for (int b = 0; b < p; ++b) {
        if (from[b] < 0) continue;
        for (int a = 0; a < p; ++a) if (from[a] >= 0) Gn(a, b) = carry->G(from[a], from[b]);
      }
      if (!fresh.empty()) {
        MatrixXd An(n, (int)fresh.size());
        for (int k = 0; k < (int)fresh.size(); ++k) An.col(k) = Atil.col(fresh[k]);
        const MatrixXd C = Atil.transpose() * An;     // p x k
        for (int k = 0; k < (int)fresh.size(); ++k) {
          Gn.col(fresh[k]) = C.col(k);
          Gn.row(fresh[k]) = C.col(k).transpose();
        }
      }
      ist.wgram.G = std::move(Gn);
      ist.wgram.valid = true;
      ist.wgram.newton.reset();
    }
  }
  // Newton steps on the support (eta_support_newton.h) before the first and
  // after every outer step. The descent sweeps of the subproblem are then
  // limited to kShortSweeps, and get their full number again when two outer
  // steps in a row do not halve the residual.
  const int kShortSweeps = 10;
  const bool newton_on = opt.exact && opt.max_irls > 0 && cox_support_newton_env();
  SupportNewton<Penalty, Loss> support_newton(A, loss, off, pen, Wids ? sgram : nullptr, Wids);
  auto newton = [&]() {
    if (newton_on) res.newton += support_newton.run(lambda, 0.01 * tol, 20, x).steps;
  };
  int slow = 0;
  double kkt_last = std::numeric_limits<double>::infinity();
  int stuck = 0;                                              // TWIN only
  double obj_last = std::numeric_limits<double>::infinity();
  newton();
  double wf_kkt_prev = std::numeric_limits<double>::infinity();
  double kkt = std::numeric_limits<double>::infinity();
  int it = 0;
  CoxEval ev;
  VectorXd eta(nobs), Ax(nobs), btil(n);
  for (it = 1; it <= opt.max_irls; ++it) {
    diag_work(Work::glm_outer);
    diag_algorithm(Algorithm::direct_glm);
    Ax = A * x;
    eta = Ax + off;
    if (!loss.eval(eta, ev)) break;    // cannot happen from a finite start
    const VectorXd g = A.transpose() * ev.grad;
    const VectorXd kmap = eta_stationarity_map(A, loss, eta, x, g, lambda, pen);
    kkt = kmap.norm() / (1.0 + x.norm() + g.norm());
    if (kkt < tol) {
      if (!check || (*check)(x, tol) == kEtaAccept) { res.converged = true; break; }
    }

    bool refresh;
    if (!wf_enabled || !wf_have || wf_force) refresh = true;
    else refresh = (std::isfinite(wf_kkt_prev) && kkt > (carried ? CARRY_RHO : WF_RHO) * wf_kkt_prev);
    wf_kkt_prev = kkt;
    wf_force = false;
    if (refresh) {
      // eta was evaluated just above, so the freeze cannot fail; a failure
      // would leave an older curvature, so the solve stops instead.
      if (!loss.refresh_curvature(eta)) break;
      loss.weighted_design(A, Atil, opt.exact);
      ist.refresh(n);
      wf_have = true; carried = false; diag_window = false;
      own_epoch = loss.curvature_epoch();
      ++res.refresh;
    }
    // Nobody else may refreeze the loss inside a solve (the certificate
    // check works on copies); counted for the tests.
    if (loss.curvature_epoch() != own_epoch) ++res.curv_mismatch;
    if (!loss.working_response(Atil, x, Ax, ev.grad, opt.exact && !diag_window, btil)) {
      // The exact factor lost rows (gamma underflow, cox_loss.h): this window
      // uses the diagonal model, from a curvature frozen at x.
      if (!refresh) { if (!loss.refresh_curvature(eta)) break; own_epoch = loss.curvature_epoch(); ++res.refresh; }
      loss.weighted_design(A, Atil, false);
      ist.refresh(n);
      wf_have = true; carried = false; diag_window = true;
      loss.working_response(Atil, x, Ax, ev.grad, false, btil);
    }
    if (diag_window) ++res.diag_steps;
    // The diagonal model (fallback or SPARSENAL_NO_COX_EXACT_HESSIAN) also
    // loses rows: no model of this solve can carry the gradient, so take this
    // step and end the solve, as the exact route ends after an exhausted line
    // search, instead of spending max_irls steps (L3 re-review note A). The
    // point stays uncertified (fresh residual below), and the caller's warning
    // names the cause.
    const bool diag_lost = (diag_window || !opt.exact) && !loss.diag_carries(ev.grad);

    slow = kkt > 0.5 * kkt_last ? slow + 1 : 0;
    kkt_last = kkt;
    ipol.cd_maxsweep = newton_on && slow < 2 ? std::min(kShortSweeps, cd_maxsweep) : cd_maxsweep;
    const double inner_tol = std::min(1e-3, std::max(1e-12, 0.01 * kkt));
    InnerStepResult step = eta_inner_step(Atil, btil, lambda, x, pen, kkt,
        inner_tol, opt.max_outer, lambda_prev, sigma, sig_scaled, 1.0, ipol, ist, ws);
    VectorXd& x_trial = step.x_trial;

    // Line search on L + P (glm_solve_one's acceptance rule and MCP guard).
    const double obj_cur = ev.value + pen.value(x, lambda);
    VectorXd dx = x_trial - x;
    const bool mcp_guard = std::is_same<Penalty, MCPPenalty>::value && use_cd;
    auto directional_slope = [&]() {
      double slope = g.dot(dx);
      if constexpr (std::is_same<Penalty, MCPPenalty>::value) {
        for (int j = 0; j < p; ++j) {
          const double lj = lambda * (pen.pf.size() ? pen.pf(j) : 1.0);
          slope += x(j) == 0.0 ? lj * std::abs(dx(j)) :
            std::copysign(std::max(0.0, lj - std::abs(x(j)) / pen.gamma), x(j)) * dx(j);
        }
      }
      return slope;
    };
    double slope = mcp_guard ? directional_slope() : 0.0;
    VectorXd Adx = A * dx;
    double t = 1.0; bool accepted = false;
    if constexpr (std::is_same<Penalty, TwinPenalty>::value) {
      // The step of the subproblem can contain several jumps that together
      // raise F; a fraction of it is then accepted and the Newton steps undo
      // it. When F has stopped falling, the jump of one coefficient that
      // lowers F most is taken instead (twin_best_jump). The solve ends after
      // kStuck outer steps without progress.
      if (newton_on) {
        const int kStuck = 5;
        stuck = kkt > tol_req && obj_last - obj_cur <= 1e-10 * (1.0 + std::abs(obj_cur)) ? stuck + 1 : 0;
        obj_last = obj_cur;
        int at = -1; double b = 0.0;
        if (stuck > 0 && twin_best_jump(A, loss, eta, x, g, kmap, lambda, pen, ev.value, at, b)) {
          x(at) = b; accepted = true; t = 0.5;
        } else if (stuck > kStuck) {
          break;
        }
      }
    }
    for (int direction = 0; direction < (accepted ? 0 : mcp_guard ? 2 : 1); ++direction) {
      t = 1.0;
      const double rounding = 16.0 * std::numeric_limits<double>::epsilon() *
                              (1.0 + std::abs(obj_cur));
      for (int h = 0; h < 30; ++h) {
        const VectorXd xt = x + t * dx;
        const double lt = loss.value(Ax + t * Adx + off);
        if (!std::isfinite(lt)) { t *= 0.5; continue; }
        const double obj_t = lt + pen.value(xt, lambda);
        const bool decrease = !mcp_guard ? obj_t <= obj_cur + 1e-12 :
          (slope < 0.0 ? obj_t <= obj_cur + 1e-4 * t * slope + 1e-12 :
                         obj_t < obj_cur - rounding);
        if (decrease) { x = xt; accepted = true; break; }
        t *= 0.5;
      }
      if (accepted || direction != 0) break;
      if constexpr (std::is_same<Penalty, MCPPenalty>::value) {
        if (!mcp_guard) break;
        VectorXd tangent(p);
        for (int j = 0; j < p; ++j) {
          const double factor = pen.pf.size() ? pen.pf(j) : 1.0;
          tangent(j) = lambda > 0.0 ?
            std::max(0.0, factor - std::abs(x(j)) / (pen.gamma * lambda)) : 0.0;
        }
        diag_work(Work::lla_stages); diag_algorithm(Algorithm::lla);
        auto major = glm_cd_solve_one(Atil, btil, lambda, x, sigma, step.cd_inner_tol,
                                      cd_maxsweep, -1.0, tangent, true);
        x_trial = major.x;
        dx = x_trial - x;
        Adx = A * dx;
        slope = directional_slope();
        if (!std::isfinite(slope) || slope >= 0.0) { diag_work(Work::majorizer_rejected); break; }
      }
    }
    if constexpr (std::is_same<Penalty, TwinPenalty>::value) {
      // TWIN: a subproblem solution can move a coordinate across a
      // penalty mountain, and then every point of the segment from x is worse
      // on the true objective, so the line search fails while x is not
      // stationary (measured: n = 200, p = 30, a point left with first-order
      // residual 5.9e-3). Take a proximal gradient step on the true objective
      // instead: x+ = prox(x - s g, s lambda) with s halved until the
      // majorization L(x+) <= L(x) + g'(x+ - x) + ||x+ - x||^2 / (2 s) holds
      // and the objective decreases, which a nonstationary x always admits
      // for small s; the next outer step refreshes the curvature.
      if (!accepted) {
        double s = 1.0;
        for (int h = 0; h < 60 && !accepted; ++h, s *= 0.5) {
          const VectorXd xt = pen.prox(x - s * g, s * lambda, 1.0);
          const VectorXd dlt = xt - x;
          if (dlt.cwiseAbs().maxCoeff() == 0.0) break;
          const double lt = loss.value(A * xt + off);
          if (!std::isfinite(lt)) continue;
          const double major = ev.value + g.dot(dlt) + 0.5 / s * dlt.squaredNorm() + 1e-12 * (1.0 + std::abs(ev.value));
          if (lt <= major && lt + pen.value(xt, lambda) < obj_cur) { x = xt; accepted = true; t = 0.5; }
        }
        if (accepted) ++res.twin_pg_steps;
      }
    }
    if constexpr (std::is_same<Penalty, EtaGroupMcpPenalty>::value) {
      // Group MCP: the block coordinate descent returns the global
      // minimizer of each nonconvex block model, which need not be a descent
      // direction when the quadratic model is poor far from x (the GLM group
      // MCP's failure mode, glm_group_mcp.h); measured on n = 200, p = 2000
      // (150 events): the line search failed at two mid-path points left with
      // residuals 1.3e-4 and 3.2e-4. A proximal gradient step on the true
      // objective follows, x+ = prox_s(x - s g) (radial group MCP prox of step
      // s < gamma), with s halved until the majorization holds and the
      // objective decreases, which a nonstationary x always admits for small s.
      if (!accepted && cox_gmcp_pg_env()) {
        double s = 1.0;
        for (int h = 0; h < 60 && !accepted; ++h, s *= 0.5) {
          const VectorXd xt = pen.prox(x - s * g, s * lambda, s);
          const VectorXd dlt = xt - x;
          if (dlt.cwiseAbs().maxCoeff() == 0.0) break;
          const double lt = loss.value(A * xt + off);
          if (!std::isfinite(lt)) continue;
          const double major = ev.value + g.dot(dlt) + 0.5 / s * dlt.squaredNorm() + 1e-12 * (1.0 + std::abs(ev.value));
          if (lt <= major && lt + pen.value(xt, lambda) < obj_cur) { x = xt; accepted = true; t = 0.5; }
        }
        if (accepted) ++res.gmcp_pg_steps;
      }
    }
    if (!accepted) { diag_work(Work::line_search_exhausted); break; }
    newton();
    if (diag_lost) { ++res.diag_lost; break; }
    if (t < 1.0) wf_force = true;
  }
  if (carry) {
    if (Wids && !diag_window && ist.wgram.on && ist.wgram.valid && ist.wgram.G.rows() == p) {
      carry->G = std::move(ist.wgram.G); carry->W = *Wids;
      carry->epoch = loss.curvature_epoch(); carry->have = true;
    } else {
      carry->have = false;
    }
  }
  res.iter = std::min(it, opt.max_irls);
  if (res.converged) {
    // stopped at the top of the loop: kkt and ev are those of x, formed by
    // the same operations as eta_kkt (no second evaluation)
    res.kkt = kkt; res.loss = ev.value;
  } else {
    double lval = 0.0;
    res.kkt = eta_kkt(A, loss, off, lambda, x, pen, &lval);
    res.loss = lval;
  }
  res.converged = std::isfinite(res.kkt) && res.kkt <= tol_req;
  res.x = std::move(x);
  res.sigma = sigma;
  return res;
}

// Minimize L over the columns in U (all other coefficients fixed) by Newton
// steps with the exact Hessian A_U' H A_U / n (from the factor) and step
// halving on L. Used for the unpenalized head fit (lambda_max with
// penalty.factor 0) and the refit of the duality-gap certificate. Returns the
// number of steps; x is updated in place. Stops when the score on U is at
// rounding level relative to the gradient scale.
// max_j sum_i |A_ij| |u_i| column by column, without forming |A| (an n x p
// temporary on the full design).
template <class AT>
inline double eta_abs_scale(const AT& A, const VectorXd& u) {
  const VectorXd ua = u.cwiseAbs();
  double s = 0.0;
  for (int j = 0; j < A.cols(); ++j) s = std::max(s, A.col(j).cwiseAbs().dot(ua));
  return s;
}

// A x + off from the nonzero coordinates of x only (the refit and the gap of
// a sparse MCP point on the full design: O(n |supp x|) instead of O(n p)); the
// dense product when x has more than p / 4 nonzeros.
template <class AT>
inline VectorXd eta_support_eta(const AT& A, const VectorXd& x, const VectorXd& off) {
  int nnz = 0;
  for (int j = 0; j < x.size(); ++j) nnz += x(j) != 0.0;
  if (4 * nnz > (int)x.size()) return A * x + off;
  VectorXd eta = off;
  for (int j = 0; j < A.cols(); ++j) if (x(j) != 0.0) eta.noalias() += A.col(j) * x(j);
  return eta;
}

// The refitted point of eta_model_gap depends only on x and the refitted set
// U, not on lambda or the rest of the model, so it is kept here and reused when
// a later call has the same x and U exactly (a group MCP path whose
// groups are all past their knots returns the same point at every smaller
// lambda, and the refit of all p columns was 90% of a large path, n = 10000,
// p = 1000). Reuse gives the same xr as recomputing it (the refit is a
// deterministic function of x, U and the loss).
struct EtaRefitCache {
  bool have = false;
  bool hessian_free = false;   // refit Newton systems by eta_refit_cg (group MCP)
  VectorXd x, xr;
  std::vector<int> U;
  // Gram matrix of the columns gids at a nearby curvature (SupportGram): it
  // preconditions the refit when it holds all refitted columns.
  const std::vector<int>* gids = nullptr;
  const MatrixXd* G = nullptr;
};

// The Newton system of the refit by conjugate gradients with the kept Gram
// matrix as preconditioner; false when it does not hold the columns U or the
// iterations do not reach the residual of eta_refit_cg.
class EtaRefitKept {
 public:
  EtaRefitKept(const EtaRefitCache* rc, const std::vector<int>& U, int n) {
    const int k = (int)U.size();
    if (!rc || !rc->G || !rc->gids || 2 * k > n || rc->G->rows() != (Eigen::Index)rc->gids->size()) return;
    int top = -1;
    for (int j : *rc->gids) top = std::max(top, j);
    std::vector<int> pos(top + 1, -1), at(k);
    for (int c = 0; c < (int)rc->gids->size(); ++c) pos[(*rc->gids)[c]] = c;
    for (int c = 0; c < k; ++c) {
      if (U[c] > top || pos[U[c]] < 0) return;
      at[c] = pos[U[c]];
    }
    MatrixXd K(k, k);
    for (int b = 0; b < k; ++b) for (int a = 0; a < k; ++a) K(a, b) = (*rc->G)(at[a], at[b]);
    K.diagonal().array() += 1e-12 * std::max(1.0, K.diagonal().maxCoeff());
    llt_.compute(K);
    on_ = llt_.info() == Eigen::Success;
  }
  explicit operator bool() const { return on_; }
  template <typename Loss>
  bool solve(const MatrixXd& AU, const Loss& loss, const VectorXd& rhs, VectorXd& sol) const {
    const double r0 = rhs.norm();
    sol = VectorXd::Zero(rhs.size());
    if (!(r0 > 0.0)) return true;
    VectorXd r = rhs, z = llt_.solve(r), pd = z, q(rhs.size());
    double rz = r.dot(z);
    for (int it = 0; it < 30; ++it) {
      const VectorXd u = AU * pd;
      q.noalias() = AU.transpose() * (loss.apply_t(loss.apply(u)) / (double)loss.n());
      const double pq = pd.dot(q);
      if (!(pq > 0.0)) return false;
      const double a = rz / pq;
      sol += a * pd; r -= a * q;
      if (r.norm() <= 1e-8 * r0) return sol.allFinite();
      z = llt_.solve(r);
      const double rz2 = r.dot(z);
      pd = z + (rz2 / rz) * pd; rz = rz2;
    }
    return false;
  }
 private:
  Eigen::LLT<MatrixXd> llt_;
  bool on_ = false;
};

// Hessian-free Newton system of the refit (group MCP only): Jacobi
// preconditioned conjugate gradients on (BU'BU + ridge I) s = rhs with products
// BU'(BU v), 2 n k operations each, instead of forming BU'BU (n k^2) and its
// LDLT factor. At most max(10, k / 4) iterations, so a failure costs at most
// about half the direct solve; false then, and the caller solves directly.
// Converged at a residual 1e-11 times the right-hand side's (the Newton loop
// of the refit repeats until the scores reach rounding level).
bool eta_refit_cg(const MatrixXd& BU, const VectorXd& rhs, double ridge, VectorXd& sol);
#ifdef SPARSENAL_DEFINE_ETA
bool eta_refit_cg(const MatrixXd& BU, const VectorXd& rhs, double ridge, VectorXd& sol) {
  const int k = BU.cols();
  const VectorXd dinv = (BU.colwise().squaredNorm().transpose().array() + ridge).inverse().matrix();
  sol = VectorXd::Zero(k);
  VectorXd r = rhs, z = dinv.cwiseProduct(r), pd = z, q(k), t(BU.rows());
  double rz = r.dot(z);
  const double r0 = r.norm();
  if (!(r0 > 0.0)) return true;
  const int itmax = std::max(10, k / 4);
  for (int it = 0; it < itmax; ++it) {
    t.noalias() = BU * pd;
    q.noalias() = BU.transpose() * t;
    q += ridge * pd;
    const double pq = pd.dot(q);
    if (!(pq > 0.0)) return false;
    const double a = rz / pq;
    sol += a * pd; r -= a * q;
    if (r.norm() <= 1e-11 * r0) return sol.allFinite();
    z = dinv.cwiseProduct(r);
    const double rz2 = r.dot(z);
    pd = z + (rz2 / rz) * pd; rz = rz2;
  }
  return false;
}
#endif
template <typename Loss>
inline int eta_refit_columns(const MatrixXd& A, Loss& loss, const VectorXd& off,
                             VectorXd& x, const std::vector<int>& U, int maxit = 50,
                             double rtol = 1e-13, const EtaRefitCache* rc = nullptr) {
  const int n = A.rows(), k = (int)U.size();
  if (k == 0) return 0;
  const bool hessian_free = rc && rc->hessian_free;
  const EtaRefitKept kept(rc, U, n);
  MatrixXd AU(n, k);
  for (int c = 0; c < k; ++c) AU.col(c) = A.col(U[c]);
  CoxEval ev;
  int it = 0;
  double gprev = std::numeric_limits<double>::infinity();
  for (it = 0; it < maxit; ++it) {
    const VectorXd eta = eta_support_eta(A, x, off);
    if (!loss.eval(eta, ev)) break;
    const VectorXd gU = AU.transpose() * ev.grad;
    const double gn = gU.cwiseAbs().maxCoeff();
    const double scale = eta_abs_scale(AU, ev.grad);
    if (!(gn > rtol * std::max(scale, 1e-300))) break;
    if (it > 3 && !(gn < 0.5 * gprev)) break;   // no further progress
    gprev = gn;
    if (!loss.refresh_curvature(eta)) break;   // eta was evaluated just above
    VectorXd step;
    bool have_step = kept && kept.solve(AU, loss, VectorXd(-gU), step);
    MatrixXd BU;
    if (!have_step) {
      BU.resize(loss.rows(), k);
      loss.weighted_design(AU, BU, true);       // B A_U / sqrt(n): Hessian = BU'BU
    }
    if (!have_step && hessian_free && k >= 64) {
      const double ridge = 1e-12 * std::max(1.0, BU.colwise().squaredNorm().maxCoeff());
      have_step = eta_refit_cg(BU, VectorXd(-gU), ridge, step);
    }
    if (!have_step) {
    MatrixXd Hs = BU.transpose() * BU;
    const double ridge = 1e-12 * std::max(1.0, Hs.diagonal().maxCoeff());
    Hs.diagonal().array() += ridge;
    Eigen::LDLT<MatrixXd> ldlt(Hs);
    if (ldlt.info() != Eigen::Success) break;
    step = ldlt.solve(-gU);
    if (!step.allFinite()) break;
    }
    // The values of L have a rounding error of up to about 1e-13 (1 + |L|) for
    // large n, so they cannot confirm a smaller decrease. A step whose
    // predicted decrease is below that level is accepted when L is unchanged up
    // to the error; the scores then decide when the loop stops.
    const double unit = 1.0 + std::abs(ev.value);
    const double slack = -gU.dot(step) <= 1e-12 * unit ? 1e-12 * unit : 1e-15 * unit;
    double t = 1.0; bool ok = false;
    for (int h = 0; h < 40; ++h) {
      VectorXd xt = x;
      for (int c = 0; c < k; ++c) xt(U[c]) += t * step(c);
      const double lt = loss.value(eta_support_eta(A, xt, off));
      if (std::isfinite(lt) && lt <= ev.value + slack) { x = xt; ok = true; break; }
      t *= 0.5;
    }
    if (!ok) break;
  }
  return it;
}

// Duality-gap bound for the weighted lasso min L(A x + off) + sum_j c_j |x_j|
// at x (c_j >= 0; c_j = 0 marks an unpenalized coordinate). The unpenalized
// coordinates are refitted first (x_r), and
//   bound = [L(x) - L(x_r)] + (1 - theta) L(x_r)
//           + sum_j (c_j |x_r,j| + theta x_r,j g_j),
// theta = min(1, min_{c_j > 0} c_j / |g_j|), g = A' grad L(x_r): the
// non-canonical branch of glm_lasso_certificate.h with no intercept (L >= 0,
// inf L = 0, convex). The scores on the unpenalized coordinates must vanish
// at x_r (they enter with theta x_j g_j); if they do not reach rounding level
// the bound is +inf. Returns the bound divided by `fdiv` (the objective at x).
// The same bound when every c_j > 0 (no refit), from L(x) and g = A' grad L
// already computed at x.
inline double eta_weighted_lasso_gap_at(double Lx, const VectorXd& g, const VectorXd& x,
                                        const VectorXd& c, double fdiv) {
  const int p = x.size();
  double theta = 1.0;
  for (int j = 0; j < p; ++j)
    if (std::abs(g(j)) > 0.0) theta = std::min(theta, c(j) / std::abs(g(j)));
  double s = (1.0 - theta) * Lx;
  for (int j = 0; j < p; ++j) s += c(j) * std::abs(x(j)) + theta * x(j) * g(j);
  const double bound = std::max(0.0, s);
  return fdiv > 0.0 ? bound / fdiv : bound;
}

template <typename Loss>
inline double eta_weighted_lasso_gap(const MatrixXd& A, Loss& loss, const VectorXd& off,
                                     const VectorXd& x, const VectorXd& c, double fdiv,
                                     double* theta_out = nullptr, EtaRefitCache* rc = nullptr) {
  // Work on a copy: the refit refreezes the curvature, and this bound is also
  // evaluated by the certificate check inside a running solve, whose frozen
  // curvature must not change.
  Loss lc = loss;
  const int p = A.cols();
  std::vector<int> U;
  for (int j = 0; j < p; ++j) if (!(c(j) > 0.0)) U.push_back(j);
  const double L0 = lc.value(eta_support_eta(A, x, off));
  VectorXd xr = x;
  if (!U.empty()) {
    if (rc && rc->have && rc->U == U && rc->x.size() == x.size() && rc->x == x) xr = rc->xr;
    else {
      eta_refit_columns(A, lc, off, xr, U, 50, 1e-13, rc);
      if (rc) { rc->have = true; rc->x = x; rc->U = U; rc->xr = xr; }
    }
  }
  CoxEval ev;
  if (!lc.eval(eta_support_eta(A, xr, off), ev)) return std::numeric_limits<double>::infinity();
  const VectorXd g = A.transpose() * ev.grad;
  double theta = 1.0;
  for (int j = 0; j < p; ++j)
    if (c(j) > 0.0 && std::abs(g(j)) > 0.0) theta = std::min(theta, c(j) / std::abs(g(j)));
  // unpenalized scores at rounding level
  if (!U.empty()) {
    const double gscale = eta_abs_scale(A, ev.grad);
    for (int j : U)
      if (std::abs(g(j)) > 1e-9 * std::max(gscale, 1e-300) + 1e-14)
        return std::numeric_limits<double>::infinity();
  }
  double s = (1.0 - theta) * ev.value;
  for (int j = 0; j < p; ++j) s += c(j) * std::abs(xr(j)) + theta * xr(j) * g(j);
  const double pen_x = (c.array() * x.array().abs()).sum();
  const double pen_r = (c.array() * xr.array().abs()).sum();
  const double gain = std::max(0.0, (L0 + pen_x) - (ev.value + pen_r));
  if (theta_out) *theta_out = theta;
  const double bound = gain + std::max(0.0, s);
  return fdiv > 0.0 ? bound / fdiv : bound;
}

// Duality-gap bound of the local convex model of coef_certificate.h for a
// linear-predictor loss: the port of coef_glm_model_gap
// with the loss pieces of eta_weighted_lasso_gap. The coordinates the model
// leaves unpenalized (M.unpen) are refitted (eta_refit_columns, on a copy of
// the loss, so a solve's frozen curvature is untouched), the dual point is
// theta times the loss gradient at the refitted point xr, the penalty terms
// come from coef_model_dual_terms (shared with the GLM bound, so the
// penalty-model part is one implementation), and the loss term is the
// convexity bound (1 - theta) L(xr) of a convex loss with inf L = 0 (no exact
// conjugate is used). The scores of the refitted coordinates must reach
// rounding level (|g_j| <= 1e-9 times the gradient scale, as
// eta_weighted_lasso_gap; otherwise the bound is +inf). Dual feasibility needs
// them to be exactly zero, so the bound holds up to that score tolerance: the
// remainder enters as theta sum_U |xr_j| |g_j| (the term an exact refit would
// make zero, the GLM convention). For the sparse group lasso the model is the
// penalty itself, so the bound is on F(x) - min F. Returns the bound divided
// by fdiv (the objective at x; fdiv <= 0 returns the bound).
template <typename Loss>
inline double eta_model_gap(const MatrixXd& A, Loss& loss, const VectorXd& off,
                            const CoefPenaltySpec& S, const CoefLocalModel& M,
                            const VectorXd& x, double fdiv, EtaRefitCache* rc = nullptr) {
  const double inf = std::numeric_limits<double>::infinity();
  Loss lc = loss;
  const int p = A.cols();
  std::vector<int> U;
  for (int j = 0; j < p; ++j) if (M.unpen[j]) U.push_back(j);
  CoxEval e0;
  if (!lc.eval(eta_support_eta(A, x, off), e0)) return inf;
  VectorXd xr = x;
  CoxEval er = e0;
  if (!U.empty()) {
    const bool reuse = rc && rc->have && rc->U == U && rc->x.size() == x.size() && rc->x == x;
    if (reuse) xr = rc->xr;
    else {
      eta_refit_columns(A, lc, off, xr, U, 50, 1e-13, rc);
      if (rc) { rc->have = true; rc->x = x; rc->U = U; rc->xr = xr; }
    }
    if (!lc.eval(eta_support_eta(A, xr, off), er) ||
        !(er.value <= e0.value + (1e-14 + 4e-16 * A.rows()) * std::abs(e0.value))) {
      xr = x;
      if (!lc.eval(eta_support_eta(A, xr, off), er)) return inf;
    }
  }
  VectorXd g = A.transpose() * er.grad;
  double urem = 0.0;
  if (!U.empty()) {
    const double gscale = eta_abs_scale(A, er.grad);
    for (int j : U) {
      if (std::abs(g(j)) > 1e-9 * std::max(gscale, 1e-300) + 1e-14) return inf;
      urem += std::abs(xr(j)) * std::abs(g(j));
    }
    for (int j : U) g(j) = 0.0;
  }
  double theta, lin, quad;
  coef_model_dual_terms(S, M, xr, g, theta, lin, quad);
  const double refit_gain = std::max(0.0, e0.value - er.value);
  const double fy = theta >= 1.0 ? 0.0 : (1.0 - theta) * er.value;
  const double bound = refit_gain + fy + lin + quad + theta * urem;
  return fdiv > 0.0 ? bound / fdiv : bound;
}
// The same bound when the model has no unpenalized coordinate (no refit),
// from L(x) and g = A' grad L already computed at x.
inline double eta_model_gap_at(double Lx, const VectorXd& g, const CoefPenaltySpec& S,
                               const CoefLocalModel& M, const VectorXd& x, double fdiv) {
  double theta, lin, quad;
  coef_model_dual_terms(S, M, x, g, theta, lin, quad);
  const double fy = theta >= 1.0 ? 0.0 : (1.0 - theta) * Lx;
  const double bound = fy + lin + quad;
  return fdiv > 0.0 ? bound / fdiv : bound;
}

}  // namespace sparsenal
#endif  // SPARSENAL_ETA_SOLVE_H
