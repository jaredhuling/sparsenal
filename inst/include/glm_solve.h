#ifndef SPARSENAL_GLM_SOLVE_H
#define SPARSENAL_GLM_SOLVE_H

#include "cv_worker.h"
#include "sparsenal_types.h"
#include "families.h"
#include "penalty_lasso.h"
#include "penalty_mcp.h"
#include "penalty_twin.h"
#include "ssnal_engine.h"
#include "glm_cd_inner.h"        // GLM-A: weighted-CD inner solve (glm_method="cd")
#include "glm_domain.h"
#include "column_products.h"
#include "glm_prof.h"  // PROF (env-gated; inert unless SSNAL_GLM_PROF set)
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace sparsenal {

// ---------------------------------------------------------------------------
// penalty.factor plumbing for the templated GLM driver. glm_solve_one<Penalty>
// is instantiated for LassoPenalty, MCPPenalty, SSLPenalty, TwinPenalty; only
// LassoPenalty declares a `pf` member (the per-coordinate penalty.factor). These
// SFINAE helpers let glm_solve_one query "does pen have
// an active pf?" generically WITHOUT requiring the other penalty headers to
// declare a (dummy) pf member -- keeps this task's edits confined to
// glm_solve.h/glm_cd_inner.h/glm_paths.cpp per the plan's touch list.
template <typename P, typename = void>
struct has_pf_member : std::false_type {};
template <typename P>
struct has_pf_member<P, decltype((void)std::declval<const P&>().pf, void())>
    : std::true_type {};

template <typename P>
inline typename std::enable_if<has_pf_member<P>::value, const VectorXd&>::type
glm_pf_ref(const P& pen) { return pen.pf; }
template <typename P>
inline typename std::enable_if<!has_pf_member<P>::value, VectorXd>::type
glm_pf_ref(const P&) { return VectorXd(); }

// True iff `pen` carries a non-empty penalty.factor. For non-Lasso penalties
// this is always false (they have no `pf` member).
template <typename P>
inline bool glm_pf_active(const P& pen) { return glm_pf_ref(pen).size() > 0; }

// Concavity handed to the CD inner solve: gamma for MCP (exact MCP coordinate
// minimization), 0 for every other penalty (lasso soft threshold).
template <class P> inline double glm_cd_mcp_gamma(const P&) { return 0.0; }
inline double glm_cd_mcp_gamma(const MCPPenalty& pen) { return pen.gamma; }
// Weighted, weighted-centered coordinate curvature d_j = (1/n) sum_i w_i
// (A_ij - xbar_w,j)^2 at IRLS weights w (the intercept is re-optimized, so the
// centering matches the CD inner solve's working design).
template <typename Design>
inline VectorXd glm_weighted_curvature(const Design& A, const VectorXd& w) {
  const VectorXd mean=design_weighted_mean(A,w,w.sum());
  return centered_column_energy(A,w.cwiseSqrt(),mean)/double(A.rows());
}

// TWIN policy handed to the CD inner solve (exact coordinate minimizer), or null.
template <class P> inline const TwinPenalty* glm_cd_twin(const P&) { return nullptr; }
inline const TwinPenalty* glm_cd_twin(const TwinPenalty& pen) { return &pen; }

struct GlmSolveResult {
  VectorXd beta;   // p, standardized-space coefficients (no intercept)
  double a0;       // standardized-space intercept
  double dev;      // final deviance
  int irls_iter;   // outer iterations used
  double sigma;    // warm-start sigma to carry forward
  double kkt;      // final GLM-KKT residual (standardized space, flat lambda)
  bool converged;
  VectorXd loss_dual; // likelihood + intrinsic-domain subgradient, when used
  bool domain_constrained = false;
};

// Observation-space ADMM for the convex bounded-domain lasso. The coefficient
// step is the existing Gaussian lasso CD solve, with the intercept profiled
// out. The scalar likelihood step is exact, including finite boundary values.
// Boyd et al. (2011), sections 3.1--3.3; adaptation and scalar derivations are
// recorded in reviews/2026-10-07/remaining-repairs. Finite iteration budgets
// are governed by the complete original KKT residual, not iterate stagnation.
template <typename Design>
inline GlmSolveResult glm_domain_lasso_one(const Design& A,
    const VectorXd& y, const VectorXd& pw, const VectorXd& off, int code,
    const fglm::FamilyParams& params, double lambda, VectorXd x, double a0,
    double sigma, double tol, int max_irls, int max_outer, int max_inner,
    const LassoPenalty& pen) {
  const int n=A.rows(), p=A.cols();
  VectorXd center;
  typename WeightedDesign<Design>::type centered, scaled;
  if constexpr (is_dense_matrix_design<Design>::value) {
    center=A.colwise().mean();
    centered=A.rowwise()-center.transpose();
    scaled=centered/std::sqrt((double)n);
  } else {
    center=design_weighted_mean(A,VectorXd::Ones(n),(double)n);
    design_reweight(centered,A,VectorXd::Ones(n),center);
    design_reweight(scaled,A,VectorXd::Constant(n,1.0/std::sqrt((double)n)),center);
  }
  a0+=center.dot(x);
  VectorXd eta=a0*VectorXd::Ones(n)+centered*x+off;
  VectorXd aux=glm_domain_prox(eta,y,pw,code), u=VectorXd::Zero(n);
  const double rho=1.0;
  const double inner_tol=std::max(1e-13,std::min(1e-9,0.02*tol));
  const long long budget=(long long)max_irls*max_outer;
  const int maxit=(int)std::min(budget,(long long)std::numeric_limits<int>::max());
  double kkt=std::numeric_limits<double>::infinity();
  int it=0;
  for (it=1; it<=maxit; ++it) {
    diag_work(Work::admm_iterations); diag_algorithm(Algorithm::domain_admm);
    if (it%25==1) check_interrupt();
    const VectorXd target=aux-off-u;
    a0=target.mean();
    const VectorXd rhs=(target.array()-a0).matrix()/std::sqrt((double)n);
    if (p>0) {
      const auto r=glm_cd_solve_one(scaled,rhs,lambda/rho,x,sigma,
          inner_tol,std::max(1,max_inner),-1.0,pen.pf,false);
      x=r.x;
    }
    eta=a0*VectorXd::Ones(n)+centered*x+off;
    aux=glm_domain_prox(eta+u,y,pw,code,rho);
    u+=eta-aux;
    kkt=glm_domain_kkt(A,y,pw,off,code,lambda,x,a0-center.dot(x),aux,rho*u,pen);
    if (kkt<=0.5*tol) break;
  }
  // Recover a strictly valid finite predictor for R's family functions. This
  // is only an intercept move to the nearest floating-point interior; its
  // size is included in the returned predictor's KKT feasibility residual.
  const double margin=32.0*std::numeric_limits<double>::epsilon() *
      (1.0+eta.cwiseAbs().maxCoeff());
  if (code==6) a0-=std::max(0.0,eta.maxCoeff()+margin);
  else a0+=std::max(0.0,margin-eta.minCoeff());
  a0-=center.dot(x);
  const VectorXd dual=rho*u;
  kkt=glm_domain_kkt(A,y,pw,off,code,lambda,x,a0,aux,dual,pen);
  eta=a0*VectorXd::Ones(n)+A*x+off;
  Eigen::ArrayXd mu(n);
  fglm::linkinv(code,params,eta.array(),mu);
  const double dev=fglm::dev_sum(code,params,y.array(),mu,eta.array(),pw.array());
  return GlmSolveResult{x,a0,dev,std::min(it,maxit),sigma,kkt,
      std::isfinite(kkt) && kkt<=tol,dual,true};
}

// The same observation-space ADMM for TWIN on a closed likelihood domain
// (poisson/identity: eta >= 0). The coefficient step is the exact TWIN
// coordinate descent on the Gaussian ADMM subproblem (global scalar prox per
// coordinate); the likelihood step is the exact scalar domain prox, which
// reaches the boundary eta_i = 0 exactly when y_i = 0, so the boundary is
// handled by the prox and its normal enters the dual, never by clipping.
// The returned kkt is glm_domain_kkt with TWIN's unit-step prox map (the map
// that certifies Gaussian TWIN), including the domain normal and feasibility.
template <typename Design>
inline GlmSolveResult glm_domain_twin_one(const Design& A,
    const VectorXd& y, const VectorXd& pw, const VectorXd& off, int code,
    const fglm::FamilyParams& params, double lambda, VectorXd x, double a0,
    double tol, long long max_iter, int max_inner, const TwinPenalty& pen,
    double rho = 1.0) {
  const int n=A.rows(), p=A.cols();
  VectorXd center;
  typename WeightedDesign<Design>::type centered, scaled;
  if constexpr (is_dense_matrix_design<Design>::value) {
    center=A.colwise().mean();
    centered=A.rowwise()-center.transpose();
    scaled=centered/std::sqrt((double)n);
  } else {
    center=design_weighted_mean(A,VectorXd::Ones(n),(double)n);
    design_reweight(centered,A,VectorXd::Ones(n),center);
    design_reweight(scaled,A,VectorXd::Constant(n,1.0/std::sqrt((double)n)),center);
  }
  a0+=center.dot(x);
  VectorXd eta=a0*VectorXd::Ones(n)+centered*x+off;
  VectorXd aux=glm_domain_prox(eta,y,pw,code,rho), u=VectorXd::Zero(n);
  const double inner_tol=std::max(1e-13,std::min(1e-9,0.02*tol));
  const int maxit=(int)std::min(max_iter,(long long)std::numeric_limits<int>::max());
  double kkt=std::numeric_limits<double>::infinity();
  int it=0;
  for (it=1; it<=maxit; ++it) {
    diag_work(Work::admm_iterations); diag_algorithm(Algorithm::domain_admm);
    if (it%25==1) check_interrupt();
    const VectorXd target=aux-off-u;
    a0=target.mean();
    const VectorXd rhs=(target.array()-a0).matrix()/std::sqrt((double)n);
    if (p>0) {
      const auto r=glm_cd_solve_one(scaled,rhs,lambda/rho,x,1.0,
          inner_tol,std::max(1,max_inner),-1.0,pen.pf,false,nullptr,nullptr,
          0.0,&pen);
      x=r.x;
    }
    eta=a0*VectorXd::Ones(n)+centered*x+off;
    aux=glm_domain_prox(eta+u,y,pw,code,rho);
    u+=eta-aux;
    if (it%5==0 || it==1) {
      kkt=glm_domain_kkt(A,y,pw,off,code,lambda,x,a0-center.dot(x),aux,rho*u,pen);
      if (kkt<=0.5*tol) break;
    }
  }
  const double margin=32.0*std::numeric_limits<double>::epsilon() *
      (1.0+eta.cwiseAbs().maxCoeff());
  if (code==6) a0-=std::max(0.0,eta.maxCoeff()+margin);
  else a0+=std::max(0.0,margin-eta.minCoeff());
  a0-=center.dot(x);
  const VectorXd dual=rho*u;
  kkt=glm_domain_kkt(A,y,pw,off,code,lambda,x,a0,aux,dual,pen);
  eta=a0*VectorXd::Ones(n)+A*x+off;
  Eigen::ArrayXd mu(n);
  fglm::linkinv(code,params,eta.array(),mu);
  const double dev=fglm::dev_sum(code,params,y.array(),mu,eta.array(),pw.array());
  return GlmSolveResult{x,a0,dev,std::min(it,maxit),1.0,kkt,
      std::isfinite(kkt) && kkt<=tol,dual,true};
}

// Family-link codes whose GLM-loss gradient needs NO me/var factor (the factor
// is exactly +1 because mu_eta == variance identically): gaussian/identity,
// binomial/logit, poisson/log. NOTE: Gamma/inverse has factor -1 and
// invgauss/1/mu^2 has factor -1/2 in R's link convention -- "canonical" does
// NOT imply factor one, so they must take the corrected path.
inline bool glm_link_is_canonical(int code) {
  return code == 0 || code == 3 || code == 7;
}

// Original-objective coefficient and intercept residual at a declared model
// state. Shared with adaptive SSL so a theta update cannot leave a certificate
// for a different penalty parameter than the one returned to R.
template <typename Penalty, typename Design>
inline double glm_original_kkt(const Design& A, const VectorXd& y,
    const VectorXd& pw, const VectorXd& off, int code,
    const fglm::FamilyParams& params, double lambda, const VectorXd& x,
    double a0, const Penalty& pen) {
  const int n=A.rows();
  VectorXd eta=a0*VectorXd::Ones(n)+A*x+off;
  Eigen::ArrayXd ea=eta.array(), mu(n), me(n), var(n);
  if (!fglm::valideta(code,params,ea))
    return std::numeric_limits<double>::infinity();
  fglm::linkinv(code,params,ea,mu);
  if (!fglm::validmu(code,params,mu))
    return std::numeric_limits<double>::infinity();
  fglm::mu_eta(code,params,ea,me);
  fglm::variance(code,params,mu,var);
  VectorXd score=(pw.array()*(mu-y.array())*me/var).matrix();
  VectorXd g=A.transpose()*score/(double)n;
  VectorXd map;
  if constexpr (std::is_same<Penalty,TwinPenalty>::value) {
    // TWIN: curvature-consistent certificate (see TwinPenalty).
    const VectorXd w=(pw.array()*me.square()/var).matrix();
    map=pen.stationarity_map_curvature(x,g,lambda,glm_weighted_curvature(A,w));
  } else {
    map=original_stationarity_map(x,g,lambda,pen);
  }
  return std::max(map.norm(),std::abs(score.mean()))/(1.0+x.norm()+g.norm());
}

// Unified GLM solver: one outer prox-Newton loop wrapping ssnal_solve_one<Penalty>.
//   glm_method == 0 (irls)   : tight inner tol, full step, deviance stop (the
//                              shipped Route 1 behavior; the correctness oracle).
//   glm_method == 1 (direct) : inexact inner solve (forcing-sequence tol, capped
//                              outer iters), deviance line search, GLM-KKT stop.
// Both share the family layer and the weighted-centered, sw/sqrt(n)-row-scaled
// penalized-LS subproblem. GLM-KKT uses the original stationarity map; line search uses the
// penalized deviance objective (1/2n)*dev + Penalty::value.
// SSNAL_GLM_CD_STALL=0 switches the coordinate-descent stall guard off (A/B).
inline bool glm_cd_stall_guard() {
  const char* e = std::getenv("SSNAL_GLM_CD_STALL");
  return !(e && std::atoi(e) == 0);
}

// Fresh start at a new lambda. The direct-mode stop of
// glm_solve_one tests the relative KKT residual ||map|| / (1 + ||x|| + ||g||)
// at the top of the loop, before any step, so the previous lambda's solution
// could be accepted unchanged at the next lambda. Its denominator is large on
// a saturating binomial path (about 80 on the census binomial large design),
// so the unchanged point passed at tol, its deviance repeated the previous
// point's, and the fdev rule ended the path at a stop that the certified
// points did not confirm. A nonzero point is not the solution at a smaller
// lambda (its stationarity map changes with lambda on the support), so with
// `fresh` set (the incoming x is the previous lambda's solution) a nonzero
// incoming x is accepted only after one outer step. The lasso path drivers
// set it for the families whose lasso certificate forms a duality gap
// (glm_accept_match_for); SSNAL_GLM_ACCEPT_MATCH=0 turns it off.
struct GlmAcceptMatch {
  bool fresh = false;
  bool active_window = false;  // canonical lasso path only, excluding auxiliary solves
};
inline bool glm_accept_match_env() {
  const char* e = std::getenv("SSNAL_GLM_ACCEPT_MATCH");
  return !(e && std::atoi(e) == 0);
}
// Families whose lasso certificate forms a duality gap: the loss is convex in
// the linear predictor (not Gaussian log or inverse, not Gamma identity), and
// the link has an open domain (binomial log, Poisson identity and square
// root take the domain route, glm_domain_lasso_one).
inline bool glm_accept_match_family(int code, const fglm::FamilyParams& params) {
  return fglm::family_eta_convex(code, params) && !glm_has_convex_domain(code);
}
inline GlmAcceptMatch glm_accept_match_for(int code, const fglm::FamilyParams& params,
                                           bool fresh) {
  GlmAcceptMatch m;
  const char* flag = std::getenv("SSNAL_GLM_ACTIVE");
  m.active_window = (code == 3 || code == 7) && (!flag || std::atoi(flag) != 0);
  m.fresh = fresh && glm_accept_match_env() && glm_accept_match_family(code, params);
  return m;
}
// Storage for the working matrices of glm_solve_one: the weighted
// design Atil (n x p, dense designs), the working-set copy AtilW (n x |W|) and
// the inner engine's active columns. A caller that solves a sequence of
// reduced problems (adaptive sieving) keeps one for its path, so these are
// reallocated only when a block outgrows its buffer (work_buffer.h); without
// one, each call keeps its own for its outer steps.
struct GlmWork {
  WorkMatrix atil, atilw, aj;
  // Only unweighted row indices survive changes of weights or column map.
  std::vector<int> pair_rows;
};
// The weighted design: a view of the work buffer for dense designs (a MatrixXd
// or a map), the design's own weighted type otherwise.
template <typename Design>
using GlmAtilType = typename std::conditional<is_dense_matrix_design<Design>::value,
    Eigen::Map<MatrixXd>, typename WeightedDesign<Design>::type>::type;
template <typename Design>
inline GlmAtilType<Design> glm_make_atil(WorkMatrix& buf, int n, int p, int cols_max) {
  // cols_max bounds the slack (work_buffer.h): 0 (none) for a path-level
  // buffer, whose p is the width of each round's reduced design and grows from
  // round to round; p for a call-local buffer, which is sized once.
  if constexpr (is_dense_matrix_design<Design>::value) return buf.view(n, p, cols_max);
  else return GlmAtilType<Design>(n, p);
}
// The inner step of the outer proximal Newton loop: one penalized
// least-squares subproblem min (1/2)||Atil x - btil||^2 + lambda P(x),
// solved by coordinate descent (pol.cd) or by SSNAL on a KKT-checked working
// set (p <= 3000) or on the full design. It is family free: it sees only the
// weighted design and working response. Moved verbatim out of glm_solve_one
// (code motion only) so that the linear-predictor driver
// eta_solve_one (eta_solve.h) shares it; the three link-dependent policy
// choices of the GLM driver arrive as InnerStepPolicy fields (cd_c: CD
// forcing constant, 0.01 for logit and 0.001 otherwise; cd_aa: Anderson
// acceleration default of the CD solve, canonical links; wf_enabled: the
// weight-freezing window that allows the Gram-column cache and the persisted
// Newton factor). InnerStepState carries the caches across outer steps and is
// invalidated by refresh() whenever the weighted design changes.
struct InnerStepPolicy {
  bool direct = true;       // inexact outer loop (CD forcing sequence)
  bool cd = false;          // coordinate-descent inner solve
  double cd_c = 0.001;      // CD forcing constant
  bool cd_aa = true;        // Anderson acceleration default in the CD solve
  bool wf_enabled = false;  // weight freezing: Gram cache, factor persistence
  int cd_maxsweep = 1000;   // CD sweeps per subproblem
  int solver_code = 0;
  int max_inner = 0;
  double sigma_scale = 0.0;
  double sigma_max = 0.0;   // cap of the inner ALM sigma
  bool wsig = false;        // Penalty::needs_weighted_sigma()
  bool prof = false;        // glm_prof_on()
};
struct InnerStepState {
  // Stall guard for the coordinate-descent inner solve (glm_cd_stall_guard):
  // the KKT residual at the previous outer step and the factor applied to the
  // CD forcing tolerance.
  double cd_kkt_prev = std::numeric_limits<double>::infinity();
  double cd_tighten = 1.0;
  int cd_prev_sweeps = std::numeric_limits<int>::max();
  // Ever-active Gram-column cache, valid within a freeze window.
  std::vector<int> gslot;
  std::vector<int> gcache;
  MatrixXd Gc, AcG;
  // I-T3: persist the inner Newton Cholesky factor across outer IRLS steps
  // WITHIN a frozen-weight window. Under freezing GWW is stable across outer
  // steps, so the factor of (1/sigma)I + GWW[J,J] is reusable -- the CholFactor
  // self-invalidates on a sigma change (it keys on sigma) and repairs on an
  // active-set shift; we additionally reset it on every weight refresh, when
  // GWW changes. Threaded into ssnal_solve_one so the converged x is IDENTICAL
  // to the cold path (exact reuse -> same matrix -> same Newton direction).
  // Only active when wf_enabled. (A companion inner-dual warm-start was tried
  // and rejected -- see the y_dual cold-start note in glm_inner_step.)
  CholFactor chol_persist;
  // Weighted Gram of the current frozen-weight window for the coordinate
  // descent inner solve (GlmWindowGram, glm_cd_inner.h); invalidated at
  // every weight refresh, the only place Atil changes.
  GlmWindowGram wgram;
  InnerStepState(int n, int p) : gslot(p, -1), AcG(n, 0) {
    wgram.on = glm_window_gram_env("SSNAL_GLM_WGRAM");
    wgram.cd_on = glm_window_gram_env("SSNAL_GLM_WGRAM_CD");
  }
  // The design is about to change: invalidate the Gram cache; GWW changes
  // with the weights, so the persisted Newton factor is no longer valid for
  // the new subproblem; cold-restart it.
  void refresh(int n) {
    std::fill(gslot.begin(), gslot.end(), -1);
    gcache.clear(); Gc.resize(0, 0); AcG.resize(n, 0);
    chol_persist.reset();
    wgram.invalidate();
  }
};
struct InnerStepResult {
  VectorXd x_trial;      // subproblem solution
  double cd_inner_tol;   // CD forcing tolerance used (MCP majorizer reuses it)
  int lastW = -1;        // PROF: final working-set size (-1: not recorded)
};
template <typename Penalty, typename AtilT>
InnerStepResult glm_inner_step(const AtilT& Atil, const VectorXd& btil,
    double lambda, const VectorXd& x, const Penalty& pen, double kkt,
    double inner_tol, int inner_outer, double lambda_prev, double& sigma,
    double& sig_scaled, double wscale, const InnerStepPolicy& pol,
    InnerStepState& st, GlmWork& ws, bool active_window = false) {
  const int n = Atil.rows(), p = Atil.cols();
  const int solver_code = pol.solver_code, max_inner = pol.max_inner;
  const double sigma_scale = pol.sigma_scale;
  const bool prof = pol.prof;
  InnerStepResult out;
    // Newton subproblem  min (1/2)||Atil x - btil||^2 + lambda||x||_1.
    // KKT-checked active-set screening: build the |W| x |W| Gram and inner-solve
    // only on a working set W (current support + strong-rule violators), then
    // verify full-column KKT |Atil_j^T(Atil x - btil)| <= lambda and expand W on
    // any violation. The per-step O(n p^2) Gram becomes O(n|W|^2); the recheck
    // makes it exact regardless of the strong-rule heuristic. inW only grows, so
    // the loop terminates in <= p rounds (mirrors ssnal_solve_path_wide).
    // The inner dual is cold-started at zero each outer step. A warm dual from
    // the previous outer step was tried (I-T3) but REGRESSED big n>p badly
    // (inner Newton steps ~2x-4x, e.g. poisson 2634->11631) and broke exactness
    // (the inexact forcing-sequence inner solve converges to a DIFFERENT
    // KKT-valid point from a different start, ~8e-8 drift): the warm dual is
    // inconsistent with the changed working response btil and the ALM sigma
    // schedule must chew through it. Only the factor persistence below is kept.
    VectorXd y_dual = VectorXd::Zero(n);
    const double bb = btil.squaredNorm();
    SsnalResult r;
    VectorXd& x_trial = out.x_trial;
    x_trial = x;
    // Inner ALM sigma rescaled by the weighted-design scale (SSL / large-weight
    // GLM regimes; wscale == 1 and these are bit-identical to before for all
    // other penalties). The inner solve runs in the scaled-sigma space; the
    // returned sigma is un-scaled before carrying forward so the outer carry and
    // the next refresh stay in the original (unit-norm) sigma units.
    // Inner ALM sigma for the weighted (SSL) path. The inner Newton block is
    //   M = (1/sigma) I + Atil^T Atil[J,J].
    // The weighted Gram Atil^T Atil has spectral norm ~ wscale (the per-column
    // energy scale). A flat sigma cannot solve the ill-conditioned weighted
    // subproblem at ANY single value (small sigma => M ~ (1/sigma)I => the Newton
    // step degenerates to a tiny gradient-descent move and stalls; large sigma =>
    // the prox overshoots the huge gradient and diverges). The cure is to START
    // the ALM at the STABLE scale sigma_start ~ 1/wscale (so 1/sigma ~ ||G|| and
    // M is balanced) and let the sigma_scale ramp climb FREELY toward the full
    // (unscaled) cap: with the PD-surrogate Jacobian (jac_floor > 0) the inner
    // block stays PD at any sigma, so the later, larger-sigma ALM steps recover a
    // proper second-order Newton direction in every eigendirection -- the ramp,
    // not a single sigma, is what drives the dual to its KKT. The outer GLM-KKT
    // (true gradient, sigma = 1) remains the stationarity certificate.
    // sig_in carried in SCALED units (sig_scaled, in [stable-start, sigma_max]).
    // Decoupling it from the unscaled outer `sigma` is what keeps a later sparser
    // rung (smaller wscale) from re-inflating the inner sigma past the cap and
    // overshooting the (now small-active-block) prox. sig_max_in == sigma_max
    // lets the sigma_scale ramp climb within the tuned-stable window.
    const double sig_in     = (pol.wsig ? sig_scaled : sigma);
    const double sig_max_in = pol.sigma_max;
    double& cd_inner_tol = out.cd_inner_tol;
    cd_inner_tol = inner_tol;
    if (pol.cd) {
      // GLM-A: weighted coordinate descent on (Atil, btil). NO Gram, NO factor.
      // Warm-started from the incoming x; converges to cd_inner_tol. The driver's
      // outer GLM-KKT certificate (top of loop) + the line search below are the
      // accuracy/descent safety net; CD only reaches the same subproblem optimum
      // the SSNAL inner solve would, to its inner tol.
      //
      // CD INNER FORCING (the poisson-big fix). An inexact CD direction (loose
      // 0.01*kkt forcing, tuned for the SSNAL inner solve) makes the OUTER
      // prox-Newton loop need ~10x more steps on the log-link/large-mu regime
      // (poisson big: outer 440 -> ~4000) AND that step blowup defeats the
      // weight-freezing amortization (weight_refresh 111 -> ~4000), so the O(np)
      // Atil rebuild is paid every step -- the measured 0.6x regression. A TIGHTER
      // CD forcing constant collapses both (poisson big outer ~556, refresh 111
      // restored; 7994ms -> ~4650ms ~= SSNAL, no regression). The logit link does
      // NOT show the blowup and PREFERS the looser constant (tightening regresses
      // binomial ~15-25%), so the tighter floor is applied only to NON-logit
      // links (canonical log / others). Constant overridable via SSNAL_GLM_CD_C
      // for the policy sweep; compiled defaults: logit 0.01, non-logit 0.001.
      if (pol.direct) {
        double cd_c = pol.cd_c;
        // For moderate working problems allow larger coordinate moves in
        // the inexact solve while the outer score is decreasing. A stall
        // restores the usual accuracy for the rest of this lambda. The
        // subsequent line search, unscreened checks and gap are unchanged.
        if (active_window && n <= 1500 && p <= 1000 && st.cd_tighten == 1.0 &&
            kkt < 0.7 * st.cd_kkt_prev)
          cd_c *= 4.0;
        { const char* e = std::getenv("SSNAL_GLM_CD_C"); if (e) cd_c = std::atof(e); }
        // Stall guard. The CD stop is a coordinate-move test on the scale of
        // ||btil||, while the outer stop is the relative GLM-KKT residual; on
        // large-weight designs (log-link Poisson, tall) a forcing tolerance of
        // cd_c * kkt can then admit the warm start itself, the subproblem
        // returns after the three bookkeeping sweeps, and the outer KKT stays
        // flat until max_irls (100 outer steps at each of the last 14 points
        // of a 18000 x 200 Poisson path, uncertified). When an outer step does
        // not reduce the KKT residual by 10%, the forcing tolerance of the
        // next subproblems is tightened tenfold (to at most 1e-6 of its
        // value). The guard fires only on that stall signature: the previous
        // subproblem returned after at most the three bookkeeping sweeps
        // (active cycle, screened scan, certifying pass) and the residual did
        // not fall, so slowly converging but moving solves are untouched. The
        // fixed point, the outer certificate and tol are unchanged.
        if (glm_cd_stall_guard()) {
          if (std::isfinite(st.cd_kkt_prev) && kkt > 0.9 * st.cd_kkt_prev && st.cd_prev_sweeps <= 3)
            st.cd_tighten = std::max(1e-6, 0.1 * st.cd_tighten);
          st.cd_kkt_prev = kkt;
        }
        cd_inner_tol = std::min(1e-3, std::max(1e-12, cd_c * st.cd_tighten * kkt));
      }
      double _tc = prof ? glm_prof_now() : 0.0;  // PROF: charge CD to t_chol slot
      // CD inner already iterates the FULL length-p coordinate set (no working
      // set), so a full-p pf indexes correctly here with no extra routing --
      // pass it through via the SFINAE accessor (empty VectorXd for non-Lasso
      // penalties / no penalty.factor, byte-identical to before).
      r = glm_cd_solve_one(Atil, btil, lambda, x, sigma, cd_inner_tol,
                           pol.cd_maxsweep, lambda_prev, glm_pf_ref(pen),
                           pol.cd_aa, nullptr, nullptr,
                           glm_cd_mcp_gamma(pen), glm_cd_twin(pen),
                           std::is_same<Penalty, LassoPenalty>::value, &st.wgram, active_window);
      if (prof) glm_prof().t_chol += glm_prof_now() - _tc;
      sigma = std::max(r.sigma, 1.0);
      x_trial = r.x;
      st.cd_prev_sweeps = r.iter;
      if (prof) out.lastW = p;
    } else if (p <= 3000) {
      double _t0 = prof ? glm_prof_now() : 0.0;  // PROF #1 matvec
      const VectorXd Atb_full = Atil.transpose() * btil;          // O(np)
      VectorXd grad = Atil.transpose() * (Atil * x) - Atb_full;   // O(np)
      if (prof) glm_prof().t_matvec += glm_prof_now() - _t0;
      std::vector<char> inW(p, 0);
      // Bounded working set (mirrors ssnal_solve_path_wide): seed with the
      // ever-active columns (x != 0), then admit only the TOP strong-rule
      // candidates ranked by |grad|, capping the initial set at
      // K = max(2*support, 50). Correlated designs push ~p/2 gradients just over
      // the strong-rule threshold; admitting them all makes both the inner SSNAL
      // solve (O(n*w*#newton)+O(w^3*#factor)) and the O(n*w^2) GWW build dominate.
      // The full-gradient KKT recheck below re-admits any wrongly-excluded column,
      // so the converged x is IDENTICAL to the uncapped path -- the cap only
      // changes which columns enter the inner solve first, hence speed.
      const double thr = 0.9 * lambda;
      // penalty.factor: coordinate j's thresholds are lambda pf_j, so both the
      // screen and the KKT recheck below scale by pf_j (pf_j = 0: any nonzero
      // gradient), and candidates rank by |grad_j| / pf_j. The reduced solve
      // takes the penalty with pf restricted to the working set.
      const VectorXd& pfv = glm_pf_ref(pen);
      const bool use_pf = pfv.size() == p;
      auto fac = [&](int j) { return use_pf ? pfv(j) : 1.0; };
      auto score = [&](int j) {
        const double f = fac(j);
        return f > 0.0 ? std::abs(grad(j)) / f : std::numeric_limits<double>::infinity();
      };
      int support = 0;
      for (int j = 0; j < p; ++j)
        if (x(j) != 0.0) { inW[j] = 1; ++support; }
      const int K = std::max(2 * support, 50);
      std::vector<int> cand; cand.reserve(p);
      for (int j = 0; j < p; ++j)
        if (!inW[j] && std::abs(grad(j)) > thr * fac(j)) cand.push_back(j);
      if ((int)cand.size() > K - support) {
        const int keep = std::max(K - support, 0);
        std::nth_element(cand.begin(), cand.begin() + keep, cand.end(),
            [&](int a, int c) { return score(a) > score(c); });
        cand.resize(keep);
      }
      for (int j : cand) inW[j] = 1;
      const double vthr = lambda * (1.0 + 1e-9);
      while (true) {
        diag_work(Work::sieve_rounds);
        std::vector<int> W; W.reserve(p);
        for (int j = 0; j < p; ++j) if (inW[j]) W.push_back(j);
        const int w = (int)W.size();
        if (w == 0) {
          x_trial.setZero();
        } else {
          Eigen::Map<MatrixXd> AtilW = ws.atilw.view(n, w, p);
          VectorXd AtbW(w), xW(w);
          for (int c = 0; c < w; ++c) {
            AtilW.col(c) = Atil.col(W[c]);
            AtbW(c) = Atb_full(W[c]);
            xW(c) = x(W[c]);
          }
          MatrixXd GWW(w, w);
          double _tg = prof ? glm_prof_now() : 0.0;  // PROF #3 gram build
          if (pol.wf_enabled && (int)st.gcache.size() + w <= 4000) {
            // Ever-active Gram-column cache: valid within a freeze window
            // (invalidated on refresh); each column computed once per window.
            std::vector<int> newc;
            for (int c = 0; c < w; ++c) if (st.gslot[W[c]] < 0) newc.push_back(W[c]);
            if (!newc.empty()) {
              const int m0 = (int)st.gcache.size(), m1 = m0 + (int)newc.size();
              st.AcG.conservativeResize(n, m1);
              st.Gc.conservativeResize(m1, m1);
              for (int t = 0; t < (int)newc.size(); ++t) {
                st.gslot[newc[t]] = m0 + t;
                st.gcache.push_back(newc[t]);
                st.AcG.col(m0 + t) = Atil.col(newc[t]);
              }
              st.Gc.block(0, m0, m1, m1 - m0).noalias() =
                  st.AcG.transpose() * st.AcG.middleCols(m0, m1 - m0);
              st.Gc.block(m0, 0, m1 - m0, m0) =
                  st.Gc.block(0, m0, m0, m1 - m0).transpose();
            }
            for (int r2 = 0; r2 < w; ++r2)
              for (int c2 = 0; c2 < w; ++c2)
                GWW(r2, c2) = st.Gc(st.gslot[W[r2]], st.gslot[W[c2]]);
          } else {
            // symmetric: half the flops of a general GEMM
            GWW.setZero(w, w);
            add_gram(GWW, AtilW.transpose());
            GWW.triangularView<Eigen::StrictlyUpper>() = GWW.transpose();
          }
          if (prof) glm_prof().t_gram += glm_prof_now() - _tg;
          double _tc = prof ? glm_prof_now() : 0.0;  // PROF #4 inner Newton solve (chol-dominated)
          Penalty penW = pen;
          if constexpr (has_pf_member<Penalty>::value) {
            if (use_pf) { penW.pf.resize(w); for (int c = 0; c < w; ++c) penW.pf(c) = pfv(W[c]); }
          }
          r = ssnal_solve_one<Penalty>(AtilW, btil, lambda, xW, y_dual, sig_in,
              solver_code, inner_tol, inner_outer, max_inner, sigma_scale,
              sig_max_in, &GWW, &AtbW, bb,
              pol.wf_enabled ? &st.chol_persist : nullptr, penW, &ws.aj);
          if (prof) glm_prof().t_chol += glm_prof_now() - _tc;
          y_dual = r.y;
          if (pol.wsig) { sig_scaled = std::min(std::max(r.sigma, 1e-12), pol.sigma_max); sigma = std::max(r.sigma * wscale, 1.0); }
          else sigma = std::max(r.sigma, 1.0);
          x_trial.setZero();
          for (int c = 0; c < w; ++c) x_trial(W[c]) = r.x(c);
        }
        if (prof) out.lastW = w;  // PROF: record this round's working-set size
        { double _t0 = prof ? glm_prof_now() : 0.0;  // PROF #1 recheck matvec
        grad.noalias() = Atil.transpose() * (Atil * x_trial) - Atb_full;  // O(np)
        if (prof) glm_prof().t_matvec += glm_prof_now() - _t0; }
        // Full-gradient KKT recheck = the exact safety net. Admit only the worst
        // violators, geometrically (W at most doubles per round); exact via the
        // repeated recheck, and inW only grows so the loop ends in <= p rounds.
        std::vector<int> viol;
        for (int j = 0; j < p; ++j)
          if (!inW[j] && std::abs(grad(j)) > vthr * fac(j)) viol.push_back(j);
        if (viol.empty()) break;
        const int cap = std::max(w, 1);
        if ((int)viol.size() > cap) {
          std::nth_element(viol.begin(), viol.begin() + cap, viol.end(),
              [&](int a, int c) { return score(a) > score(c); });
          viol.resize(cap);
        }
        for (int j : viol) inW[j] = 1;
      }
    } else {
      r = ssnal_solve_one<Penalty>(Atil, btil, lambda, x, y_dual, sig_in,
          solver_code, inner_tol, inner_outer, max_inner, sigma_scale, sig_max_in,
          nullptr, nullptr, 0.0, nullptr, pen, &ws.aj);
      if (pol.wsig) { sig_scaled = std::min(std::max(r.sigma, 1e-12), pol.sigma_max); sigma = std::max(r.sigma * wscale, 1.0); }
      else sigma = std::max(r.sigma, 1.0);
      x_trial = r.x;
    }
    return out;
}

// Compiled once, in the file that defines SPARSENAL_DEFINE_GLM_ENGINES.
#define SPARSENAL_GLM_INNER_STEP(Penalty, AtilT) \
  InnerStepResult glm_inner_step<Penalty, AtilT> \
    (const AtilT& Atil, const VectorXd& btil, double lambda, const VectorXd& x, const Penalty& pen, double \
    kkt, double inner_tol, int inner_outer, double lambda_prev, double& sigma, double& sig_scaled, double \
    wscale, const InnerStepPolicy& pol, InnerStepState& st, GlmWork& ws, bool active_window)
#ifdef SPARSENAL_DEFINE_GLM_ENGINES
template SPARSENAL_GLM_INNER_STEP(LassoPenalty, Eigen::Map<MatrixXd>);
template SPARSENAL_GLM_INNER_STEP(MCPPenalty, Eigen::Map<MatrixXd>);
template SPARSENAL_GLM_INNER_STEP(SSLPenalty, Eigen::Map<MatrixXd>);
template SPARSENAL_GLM_INNER_STEP(TwinPenalty, Eigen::Map<MatrixXd>);
template SPARSENAL_GLM_INNER_STEP(LassoPenalty, SparseAffineDesign);
template SPARSENAL_GLM_INNER_STEP(MCPPenalty, SparseAffineDesign);
template SPARSENAL_GLM_INNER_STEP(SSLPenalty, SparseAffineDesign);
template SPARSENAL_GLM_INNER_STEP(TwinPenalty, SparseAffineDesign);
#else
extern template SPARSENAL_GLM_INNER_STEP(LassoPenalty, Eigen::Map<MatrixXd>);
extern template SPARSENAL_GLM_INNER_STEP(MCPPenalty, Eigen::Map<MatrixXd>);
extern template SPARSENAL_GLM_INNER_STEP(SSLPenalty, Eigen::Map<MatrixXd>);
extern template SPARSENAL_GLM_INNER_STEP(TwinPenalty, Eigen::Map<MatrixXd>);
extern template SPARSENAL_GLM_INNER_STEP(LassoPenalty, SparseAffineDesign);
extern template SPARSENAL_GLM_INNER_STEP(MCPPenalty, SparseAffineDesign);
extern template SPARSENAL_GLM_INNER_STEP(SSLPenalty, SparseAffineDesign);
extern template SPARSENAL_GLM_INNER_STEP(TwinPenalty, SparseAffineDesign);
#endif
#undef SPARSENAL_GLM_INNER_STEP

template <typename Penalty, typename Design>
GlmSolveResult glm_solve_one_impl(
    const Design& A, const VectorXd& y, const VectorXd& pw, const VectorXd& off,
    int code, const fglm::FamilyParams& params, double lambda,
    VectorXd x, double a0, double sigma, int solver_code, double tol,
    int max_irls, int max_outer, int max_inner, double sigma_scale,
    double sigma_max, int glm_method, const Penalty& pen,
    double lambda_prev, const GlmAcceptMatch& accept,
    GlmWork* work) {
  sigma_max=proximal_sigma_limit(pen,sigma_max);
  sigma=bounded_proximal_sigma(pen,sigma,sigma_max);
  const int n = A.rows(), p = A.cols();
  if constexpr (std::is_same<Penalty,LassoPenalty>::value) {
    if (glm_has_convex_domain(code))
      return glm_domain_lasso_one(A,y,pw,off,code,params,lambda,x,a0,sigma,
          tol,max_irls,max_outer,max_inner,pen);
  }
  const double sqrt_n = std::sqrt((double)n);
  const bool direct = (glm_method >= 1);   // 1 = direct (SSNAL inner), 2 = cd (CD inner); both use the inexact outer loop
  // SSL (or any fixed-scale prox) needs the inner ALM sigma rescaled by the IRLS
  // weight magnitude so sigma * ||Atil^T Atil|| = O(1) (see the penalty trait
  // comment). wscale = mean inner-design column energy ~ mean IRLS weight; it is
  // recomputed at each weight refresh. For all other penalties this is inert
  // (trait false => wscale stays 1 and the inner sigma is unchanged).
  const bool wsig = Penalty::needs_weighted_sigma();
  double wscale = 1.0;
  // Inner ALM sigma for the weighted path, carried across outer steps in the
  // SCALED (post-/wscale) units the inner solve actually runs in. Seeded lazily
  // at the first weight refresh to sigma_init/wscale (the stable Newton-balanced
  // start ~ 1/||weighted Gram||); thereafter it is the value the inner ALM ramped
  // to (clamped to the cap), carried directly so a later, sparser rung's smaller
  // wscale can NOT re-inflate it past the cap. -1 = not yet seeded.
  double sig_scaled = -1.0;
  // PROF: |I| = width of the design passed in (== AS working set for the sieve
  // path); record once per call. avg|W_rescreen| (final inner working set) is
  // recorded at the end of each outer step's working-set loop below.
  const bool prof = glm_prof_on();
  if (prof) { glm_prof().gsolve_calls++; glm_prof().Isum += p; }
  int prof_lastW = 0;  // PROF: final |W| of the most recent outer step

  // GLM-A weighted-CD inner solve, selected via the user-facing glm_method="cd"
  // (code 2) or auto-routed for canonical GLM-lasso. The per-outer-step
  // weighted-lasso subproblem on (Atil, btil) is solved by glmnet-style
  // warm-started coordinate descent (NO Gram, NO Cholesky) instead of
  // ssnal_solve_one. The outer GLM-KKT certificate at the top of the loop is
  // unchanged and remains the accuracy adjudicator. Cap on CD sweeps per
  // subproblem overridable via SSNAL_GLM_CD_MAXSWEEP (default 1000).
  bool glm_cd = (glm_method == 2);   // user-facing glm_method="cd"
  int glm_cd_maxsweep = 1000;
  { const char* e = std::getenv("SSNAL_GLM_CD_MAXSWEEP"); if (e) glm_cd_maxsweep = std::max(1, std::atoi(e)); }
  // Gamma/log has a globally convex loss with exact observation-space Hessian
  // diag(pw * y / mu). Use this positive curvature rather than Fisher scoring's
  // constant expected curvature. The existing objective line search globalizes
  // the Newton step; the selected inner solver and outer KKT test are unchanged.
  const bool gamma_log_newton = direct && code == fglm::FAM_GAMMA_LOG;

  VectorXd eta(n), mu(n), me(n), sw(n), z(n), zc(n), btil(n);
  GlmWork work_local;
  GlmWork& ws = work ? *work : work_local;
  GlmAtilType<Design> Atil = glm_make_atil<Design>(ws.atil, n, p, work ? 0 : p);
  VectorXd abar(p);
  VectorXd x_prev = x; double a0_prev = a0;
  double dev_old = std::numeric_limits<double>::infinity();
  double dev = dev_old, kkt = std::numeric_limits<double>::infinity();
  int it = 0; bool converged = false;

  bool final_checked = false;

  // Evaluate at the mean already computed for this EXACT coefficient and
  // intercept state. Validity checks and objective evaluation share that mean;
  // no predictors, curvature, or scores are carried across changed states.
  auto obj_from_mu = [&](const VectorXd& xx,
      const Eigen::ArrayXd& m, const Eigen::ArrayXd& e, double& dev_out) -> double {
    KernelFrame profile(Kernel::likelihood);
    const double _t0 = prof ? glm_prof_now() : 0.0;
    dev_out = fglm::dev_sum(code, params, y.array(), m, e, pw.array());
    const double r = dev_out / (2.0 * n) + pen.value(xx, lambda);
    if (prof) glm_prof().t_ls += glm_prof_now() - _t0;
    return r;
  };

  // Safeguarded weight freezing (direct mode only): reuse sw/me/abar/Atil and
  // the working-set Gram cache across outer steps; refresh when KKT progress
  // stalls or after a line-search backtrack. With the FROZEN me, the
  // subproblem's linear term equals the exact gradient for CANONICAL links
  // (w/me = pw exactly; the centering term cancels because abar and the
  // weights are frozen together). Noncanonical links refresh every iteration
  // because a stale me/variance ratio changes the subproblem's linear term.
  // WF_RHO is retained from the earlier canonical-link policy sweep.
  const double WF_RHO = 0.7;
  // Freezing pays only where the design/Gram rebuild dominates (n > p):
  // measured big 5761->4147ms, n>p 162->128ms, but wide (p > n) regressed ~10%
  // (gram share is small there and the iteration penalty wins). p > n keeps
  // the original every-step refresh.
  // Original gate: freezing only on the direct path with n > p.
  const bool wf_enabled = direct && (n > p) && glm_link_is_canonical(code);
  bool wf_have = false, wf_force = false;
  double wf_kkt_prev = std::numeric_limits<double>::infinity();
  double sumw_f = 0.0;
  // Caches of the inner step across outer steps (InnerStepState above) and
  // its policy; the three link-dependent choices are the GLM driver's.
  InnerStepState ist(n, p);
  if constexpr (std::is_same<Design, SparseAffineDesign>::value)
    ist.wgram.pairs.row_cache = &ws.pair_rows;
  InnerStepPolicy ipol;
  ipol.direct = direct;
  ipol.cd = glm_cd;
  ipol.cd_c = (code == 3) ? 0.01 : 0.001;   // logit 0.01, other links 0.001
  ipol.cd_aa = glm_link_is_canonical(code);
  ipol.wf_enabled = wf_enabled;
  ipol.cd_maxsweep = glm_cd_maxsweep;
  ipol.solver_code = solver_code;
  ipol.max_inner = max_inner;
  ipol.sigma_scale = sigma_scale;
  ipol.sigma_max = sigma_max;
  ipol.wsig = wsig;
  ipol.prof = prof;

  // Fresh start (GlmAcceptMatch above): `hold` makes the first top-of-loop
  // test take an outer step instead of accepting; it is cleared when a step
  // has been taken.
  bool hold = direct && accept.fresh && std::is_same<Penalty,LassoPenalty>::value &&
              (x.array() != 0.0).any();

  for (it = 1; it <= max_irls; ++it) {
    if (it % 25 == 1) check_interrupt();

    diag_work(Work::glm_outer);
    diag_algorithm(direct ? Algorithm::direct_glm : Algorithm::irls);
    if (prof) glm_prof().outer_iters++;  // PROF: outer prox-Newton iteration
    { double _t0 = prof ? glm_prof_now() : 0.0;  // PROF #1 matvec
    eta = a0 * VectorXd::Ones(n) + A * x + off;
    if (prof) glm_prof().t_matvec += glm_prof_now() - _t0; }

    // Validity guards: step-halve toward the previous iterate if eta/mu invalid.
    Eigen::ArrayXd ea = eta.array();
    if (!fglm::valideta(code, params, ea)) {
      for (int h = 0; h < 30 && !fglm::valideta(code, params, ea); ++h) {
        x = 0.5 * (x + x_prev); a0 = 0.5 * (a0 + a0_prev);
        eta = a0 * VectorXd::Ones(n) + A * x + off; ea = eta.array();
      }
    }
    Eigen::ArrayXd mua(n);
    fglm::linkinv(code, params, ea, mua);
    if (!fglm::validmu(code, params, mua)) {
      for (int h = 0; h < 30 && !fglm::validmu(code, params, mua); ++h) {
        x = 0.5 * (x + x_prev); a0 = 0.5 * (a0 + a0_prev);
        eta = a0 * VectorXd::Ones(n) + A * x + off; ea = eta.array();
        fglm::linkinv(code, params, ea, mua);
      }
    }
    mu = mua.matrix();

    // GLM-KKT (standardized space, flat lambda) via the penalty prox map.
    // True gradient g = (1/n) A^T [pw .* (mu - y) .* me/var]. Factor-one links
    // skip the factor entirely (bit-identical fast path); others evaluate
    // mu_eta/variance FRESH here -- the stop is the exactness anchor and must
    // not use frozen quantities.
    VectorXd g;
    { double _t0 = prof ? glm_prof_now() : 0.0;  // PROF #1 KKT-gradient matvec
    if (glm_link_is_canonical(code)) {
      g = (A.transpose() * (pw.cwiseProduct(mu - y))) / (double)n;
    } else {
      Eigen::ArrayXd mek(n), vak(n);
      fglm::mu_eta(code, params, ea, mek);
      fglm::variance(code, params, mua, vak);
      g = (A.transpose() *
           (pw.array() * (mu - y).array() * mek / vak).matrix()) / (double)n;
    }
    if (prof) glm_prof().t_matvec += glm_prof_now() - _t0; }
    VectorXd kmap;
    if constexpr (std::is_same<Penalty,TwinPenalty>::value) {
      Eigen::ArrayXd mek(n), vak(n);
      fglm::mu_eta(code, params, ea, mek);
      fglm::variance(code, params, mua, vak);
      const VectorXd wk = (pw.array() * mek.square() / vak).matrix();
      kmap = pen.stationarity_map_curvature(x, g, lambda, glm_weighted_curvature(A, wk));
    } else {
      kmap = original_stationarity_map(x,g,lambda,pen);
    }
    kkt = kmap.norm() / (1.0 + x.norm() + g.norm());
    // An unchanged warm start at a new lambda would have been accepted.
    if (direct && kkt < tol && hold && it == 1) diag_work(Work::glm_accept_fresh_held);
    if (direct && kkt < tol && !hold) {
      // Penalized-KKT (on x) does NOT certify the UNPENALIZED intercept a0. At
      // lambda_max the prox-step is x == 0 on iteration 1, so an immediate break
      // would leave a0 at its cold value (0) -- wrong whenever the null
      // intercept is nonzero (e.g. log(mean(y)) for Poisson). Before stopping,
      // take ONE deviance-line-searched intercept-only Newton step so a0 is fit
      // to the current mu. The raw Newton intercept move (a0_new = E_w[z] -
      // E_w[A x]) can overshoot badly for a log link (large-mu Poisson), so it
      // is guarded by the SAME penalized-deviance line search used for the full
      // step: t is halved until the objective does not increase. With x fixed
      // the penalty term is constant, so the line search reduces to plain
      // deviance descent in a0. On interior (warm-started) lambdas a0 is already
      // fit, da0 ~ 0, and t = 1 is accepted in one shot -- no slowdown.
      Eigen::ArrayXd meb(n), vab(n);
      fglm::mu_eta(code, params, ea, meb);
      fglm::variance(code, params, mua, vab);
      VectorXd wv;
      if (gamma_log_newton)
        wv = (pw.array() * y.array() / mua).matrix();
      else
        wv = (pw.array() * meb.square() / vab).matrix();
      double sumw = wv.sum();
      if (sumw > 0.0) {
        VectorXd zb;
        if (gamma_log_newton)
          zb = (eta - off).array() + 1.0 - mu.array() / y.array();
        else
          zb = (eta - off).array() + (y - mu).array() / meb;
        double zbar_b = wv.dot(zb) / sumw;
        VectorXd Ax = A * x;
        double axbar = wv.dot(Ax) / sumw;
        double a0_target = zbar_b - axbar;
        double da0 = a0_target - a0;
        double dev_cur; double obj_cur = obj_from_mu(x, mua, ea, dev_cur);
        double t = 1.0; double a0_new = a0;
        for (int h = 0; h < 30; ++h) {
          double a0t = a0 + t * da0;
          VectorXd et = a0t * VectorXd::Ones(n) + A * x + off;
          Eigen::ArrayXd eta_t = et.array();
          if (!fglm::valideta(code, params, eta_t)) { t *= 0.5; continue; }
          Eigen::ArrayXd mt(n); fglm::linkinv(code, params, eta_t, mt);
          if (!fglm::validmu(code, params, mt)) { t *= 0.5; continue; }
          double dev_t; double obj_t = obj_from_mu(x, mt, eta_t, dev_t);
          if (obj_t <= obj_cur + 1e-12) { a0_new = a0t; dev = dev_t; break; }
          t *= 0.5;
        }
        // The complete updated score below decides whether this intercept
        // step suffices; a small parameter move alone cannot certify it.
        a0 = a0_new;
      }
      // A small intercept move is insufficient: it can leave the original
      // score above tolerance, or move the coefficient score across tolerance.
      // Stop only when the complete certificate at the updated state passes.
      kkt=glm_original_kkt(A,y,pw,off,code,params,lambda,x,a0,pen);
      if (kkt<=tol) { final_checked = true; break; }
      x_prev = x; a0_prev = a0;
      const VectorXd next_eta = a0 * VectorXd::Ones(n) + A * x + off;
      Eigen::ArrayXd next_mu(n);
      fglm::linkinv(code, params, next_eta.array(), next_mu);
      obj_from_mu(x, next_mu, next_eta.array(), dev_old);
      continue;  // keep iterating to finish fitting the unpenalized intercept
    }

    Eigen::ArrayXd pwa = pw.array();
    // Refresh decision.
    //   irls / freezing-disabled : always refresh (unchanged behavior).
    //   direct + freezing : first use || forced (post-backtrack) || KKT stall
    //     (kkt > WF_RHO * kkt_prev).
    bool wf_refresh;
    if (!wf_enabled || !wf_have || wf_force) {
      wf_refresh = true;
    } else {
      wf_refresh = (std::isfinite(wf_kkt_prev) && kkt > WF_RHO * wf_kkt_prev);
    }
    wf_kkt_prev = kkt;
    wf_force = false;
    if (wf_refresh) {
      if (prof) { glm_prof().weight_refresh++; glm_prof_weight_epoch(); }  // PROF: weight refresh (W changes -> new (J,W) window epoch)
      Eigen::ArrayXd mea(n), va(n);
      fglm::mu_eta(code, params, ea, mea);
      fglm::variance(code, params, mua, va);
      me = mea.matrix();
      // sqrt working weight sw (fglm convention: stable_weights returns the sqrt).
      Eigen::ArrayXd swa(n);
      if (gamma_log_newton)
        swa = (pwa * y.array() / mua).sqrt();
      else if (!fglm::stable_weights(code, params, mua, mea, pwa, swa))
        swa = (pwa * mea.square() / va).sqrt();
      sw = swa.matrix();
      // the design is about to change: invalidate the inner-step caches
      ist.refresh(n);
      wf_have = true;
    }

    // Working response. The generic IRLS expression uses Fisher curvature;
    // Gamma/log uses the exact-curvature Newton response. In either case the
    // weighted quadratic's linear term is the exact current loss gradient.
    if (gamma_log_newton)
      z = (eta - off).array() + 1.0 - mu.array() / y.array();
    else
      z = (eta - off) + (y - mu).cwiseQuotient(me);

    // weighted centering (weights wvec = sw^2); under a freeze, weights/abar/
    // Atil are reused and only zbar/btil move with the working response.
    VectorXd wvec = sw.cwiseProduct(sw);
    if (wf_refresh) {
      sumw_f = wvec.sum();
      abar = design_weighted_mean(A, wvec, sumw_f);
      if (wsig && !glm_cd) {  // CD does not use the ALM step scale.
        // Weighted inner-design scale = the MEDIAN weighted column energy
        //   e_j = ||Atil_j||^2 = (1/n) sum_i wvec_i (A_ij - abar_j)^2,
        // wscale = median_j e_j. This sets the inner ALM prox-step sigma_in =
        // sigma/wscale into the O(1/L) regime the SSNAL dual ascent needs while
        // being ROBUST to the heavy-tailed IRLS weights of a log-link Poisson (a
        // few mu ~ 1e6 inflate both the MEAN and the column-MAX energy, which then
        // over-scale sigma so small the dual stalls; the median tracks the bulk
        // curvature). Floored at 1 so well-conditioned regimes (binomial,
        // w <= 1/4) keep sigma unchanged (never AMPLIFY sigma above its cap).
        VectorXd ce = centered_column_energy(A,sw,abar)/double(n);
        std::nth_element(ce.data(), ce.data()+p/2, ce.data()+p);
        wscale = std::max(1.0, ce[p / 2]);
        if (sig_scaled < 0.0)   // lazy seed: stable Newton-balanced start
          sig_scaled = std::min(std::max(sigma / wscale, 1e-12), sigma_max);
      }
    }
    double zbar = wvec.dot(z) / sumw_f;
    zc = z.array() - zbar;

    // row-scale by sw / sqrt(n); columns centered (A - abar) before scaling.
    VectorXd s = sw / sqrt_n;
    btil = s.cwiseProduct(zc);
    if (wf_refresh) design_reweight(Atil, A, s, abar);

    // Inner accuracy policy.
    double inner_tol = tol;
    int inner_outer = max_outer;
    if (direct) {
      // Forcing sequence: with active-set screening making each inner solve cheap,
      // a tighter direction (0.01*kkt vs 0.1) cuts outer iterations net-faster.
      // GP7 PROBE (env-gated, INERT by default): SSNAL_INNER_C overrides the 0.01
      // forcing constant so the sweep runs without recompiling. The env is read
      // per outer step (cheap; only on the direct path); when SSNAL_INNER_C is
      // unset the constant is EXACTLY 0.01 (the compiled default -- identical
      // control flow and result). An optional shape SSNAL_INNER_SHAPE=ramp uses a
      // coarse-early / tight-late schedule (c_eff = 0.1 while kkt>1e-3, else
      // 0.01). This is a measurement scaffold; the compiled default is 0.01. (Not
      // cached in a `static` so a single R process can sweep multiple c values.)
      double inner_c = 0.01;
      { const char* e = std::getenv("SSNAL_INNER_C"); if (e) inner_c = std::atof(e); }
      bool inner_shape = false;
      { const char* e = std::getenv("SSNAL_INNER_SHAPE");
        if (e && std::string(e) == "ramp") inner_shape = true; }
      double c_eff = inner_shape ? ((kkt > 1e-3) ? 0.1 : 0.01) : inner_c;
      inner_tol = std::min(1e-3, std::max(1e-12, c_eff * kkt));
    }
    if (wsig) {
      // Weighted (SSL) path: the residually ill-conditioned weighted subproblem
      // cannot always reach the very tight inner forcing tol 0.01*kkt once the
      // OUTER kkt is itself near tol, so without a floor the inner ALM burns its
      // whole budget chasing an unreachable target. FLOOR the inner tol (a good
      // Newton DIRECTION, not an exact inner solve, is all the outer loop needs --
      // the deviance line search + the outer GLM-KKT gate do the certification).
      // Keep the full inner_outer budget: the converging rungs legitimately need
      // a few hundred ALM steps, and the tol floor already stops the wasteful
      // over-solving on the near-converged steps.
      inner_tol = std::max(inner_tol, 1e-3 * kkt);
      inner_tol = std::max(inner_tol, 1e-8);
    }

    // Newton subproblem (glm_inner_step above).
    InnerStepResult step = glm_inner_step(Atil, btil, lambda, x, pen, kkt,
        inner_tol, inner_outer, lambda_prev, sigma, sig_scaled, wscale, ipol, ist, ws, accept.active_window && glm_cd && glm_cd_maxsweep == 1000);
    VectorXd& x_trial = step.x_trial;
    const double cd_inner_tol = step.cd_inner_tol;
    if (prof && step.lastW >= 0) prof_lastW = step.lastW;
    double a0_trial = zbar - abar.dot(x_trial);

    if (direct) {
      // Deviance line search on the penalized objective; step-halve toward x.
      double dev_cur; double obj_cur = obj_from_mu(x, mua, ea, dev_cur);
      VectorXd dx = x_trial - x; double da0 = a0_trial - a0;
      // A nonconvex quadratic subproblem minimizer can have an uphill local
      // direction even when a full jump is useful. Retain genuine decreasing
      // jumps, but do not accept an uphill step merely because halving makes
      // its increase fit inside the objective roundoff allowance.
      const bool mcp_guard = std::is_same<Penalty,MCPPenalty>::value &&
                             glm_cd && glm_link_is_canonical(code);
      const bool twin_guard = std::is_same<Penalty,TwinPenalty>::value &&
                              glm_cd && glm_link_is_canonical(code);
      auto directional_slope = [&]() {
        double slope = g.dot(dx) + pw.dot(mu-y) / (double)n * da0;
        if constexpr (std::is_same<Penalty,MCPPenalty>::value) {
          for (int j=0; j<p; ++j) {
            const double lj = lambda * (pen.pf.size() ? pen.pf(j) : 1.0);
            slope += x(j)==0.0 ? lj*std::abs(dx(j)) :
              std::copysign(std::max(0.0,lj-std::abs(x(j))/pen.gamma),x(j))*dx(j);
          }
        }
        if constexpr (std::is_same<Penalty,TwinPenalty>::value) {
          for (int j=0; j<p; ++j) {
            const double lj = lambda * pen.fac(j);
            slope += lj * pen.rho_prime(std::abs(x(j))) *
                (x(j)==0.0 ? std::abs(dx(j)) : (x(j)>0.0 ? dx(j) : -dx(j)));
          }
        }
        return slope;
      };
      const bool guarded = mcp_guard || twin_guard;
      double slope = guarded ? directional_slope() : 0.0;
      double t = 1.0; bool accepted = false; double dev_t;
      for (int direction = 0; direction < (guarded ? 2 : 1); ++direction) {
        t = 1.0;
        const double rounding = 16.0 * std::numeric_limits<double>::epsilon() *
                                (1.0 + std::abs(obj_cur));
        for (int h = 0; h < 30; ++h) {
          if (prof) glm_prof().ls_trials++;
          VectorXd xt = x + t * dx; double a0t = a0 + t * da0;
          VectorXd et = a0t * VectorXd::Ones(n) + A * xt + off;
          Eigen::ArrayXd eta_t = et.array();
          if (!fglm::valideta(code, params, eta_t)) { t *= 0.5; continue; }
          Eigen::ArrayXd mt(n); fglm::linkinv(code, params, eta_t, mt);
          if (!fglm::validmu(code, params, mt)) { t *= 0.5; continue; }
          double obj_t = obj_from_mu(xt, mt, eta_t, dev_t);
          // Retain the established objective allowance for a verified
          // downhill direction. Near stationarity, deviance cancellation can
          // exceed machine epsilon times the final averaged objective.
          const double armijo = mcp_guard ? 1e-4*t*slope : 0.0;
          const bool decrease = !guarded || slope < 0.0 ?
            obj_t <= obj_cur + armijo + 1e-12 : obj_t < obj_cur - rounding;
          if (decrease) {
            x = xt; a0 = a0t; dev = dev_t; accepted = true; break;
          }
          t *= 0.5;
        }
        if (accepted || direction != 0) break;
        if constexpr (std::is_same<Penalty,TwinPenalty>::value) {
          if (!twin_guard) break;
          // TWIN can decrease with |x|, so MCP's weighted lasso
          // majorizer does not apply. Try one sweep on the current
          // support. It proposes a direction only. The full residual
          // and original-loss coordinate checks still decide acceptance.
          dx = twin_active_sweep(Atil, btil, x, pen, lambda, ist.wgram);
          da0 = zbar - abar.dot(x + dx) - a0;
          slope = directional_slope();
          if (!std::isfinite(slope) || slope >= 0.0) break;
        }
        if constexpr (std::is_same<Penalty,MCPPenalty>::value) {
          if (!mcp_guard) break;
          // Tangent majorizer p(u) <= p(u0)+p'(u0)(u-u0), including
          // p'(0+) at zero (Zou and Li, 2008, Theorem 1). The profiled
          // intercept is recovered from the SAME working quadratic.
          VectorXd tangent(p);
          for (int j=0; j<p; ++j) {
            const double factor = pen.pf.size() ? pen.pf(j) : 1.0;
            tangent(j) = lambda > 0.0 ?
              std::max(0.0, factor-std::abs(x(j))/(pen.gamma*lambda)) : 0.0;
          }
          diag_work(Work::lla_stages); diag_algorithm(Algorithm::lla);
          auto major = glm_cd_solve_one(Atil,btil,lambda,x,sigma,cd_inner_tol,
              glm_cd_maxsweep,-1.0,tangent,true);
          x_trial = major.x; a0_trial = zbar-abar.dot(x_trial);
          dx = x_trial-x; da0 = a0_trial-a0;
          slope = directional_slope();
          // The finite inner solve must supply local descent. A certificate
          // failure remains explicit if it cannot do so.
          if (!std::isfinite(slope) || slope >= 0.0) {
            diag_work(Work::majorizer_rejected); break;
          }
        }
      }
      // A held fresh start (GlmAcceptMatch) whose step finds no descent
      // returns to the residual test at the top of the loop, which refits the
      // intercept before accepting; the hold is not repeated, so a later
      // failure ends the loop as below.
      if (!accepted && hold) { hold = false; continue; }
      if (!accepted) { diag_work(Work::line_search_exhausted); converged = (kkt < tol); break; }  // line-search stall: honest convergence flag
      if (t < 1.0) wf_force = true;   // backtrack = stale curvature evidence
      hold = false;   // a step was taken (GlmAcceptMatch)
      x_prev = x; a0_prev = a0; dev_old = dev;
      continue;  // direct mode stops on KKT at the top of the loop
    }

    // irls mode: full step + deviance convergence (shipped behavior).
    x = x_trial; a0 = a0_trial;
    eta = a0 * VectorXd::Ones(n) + A * x + off;
    Eigen::ArrayXd ea2 = eta.array();
    Eigen::ArrayXd mu2(n);
    fglm::linkinv(code, params, ea2, mu2);
    Eigen::ArrayXd ya = y.array();
    dev = fglm::dev_resids_sum(code, params, ya, mu2, pwa);
    if (std::abs(dev - dev_old) / (0.1 + std::abs(dev)) < tol) {
      converged = true; break;
    }
    dev_old = dev; x_prev = x; a0_prev = a0;
  }
  // PROF #2: record the final re-screened working-set size for this call (one
  // per glm_solve_one, pairs with Isum's per-call |I| for the double-screening
  // redundancy question).
  if (prof) glm_prof().Iresolve_sum += prof_lastW;
  // Only the successful direct stop has already checked the returned
  // coefficients AND intercept. Every other exit requires a fresh score.
  if (!final_checked)
    kkt = glm_original_kkt(A,y,pw,off,code,params,lambda,x,a0,pen);
  converged = std::isfinite(kkt) && kkt <= tol;
  return GlmSolveResult{x, a0, dev, std::min(it,max_irls), sigma, kkt, converged};
}

// Compiled once, in the file that defines SPARSENAL_DEFINE_GLM_ENGINES.
#define SPARSENAL_GLM_SOLVE_ONE(Penalty, Design) \
  GlmSolveResult glm_solve_one_impl<Penalty, Design> \
    ( const Design& A, const VectorXd& y, const VectorXd& pw, const VectorXd& off, int code, const \
    fglm::FamilyParams& params, double lambda, VectorXd x, double a0, double sigma, int solver_code, double \
    tol, int max_irls, int max_outer, int max_inner, double sigma_scale, double sigma_max, int glm_method, \
    const Penalty& pen, double lambda_prev, const GlmAcceptMatch& accept, GlmWork* work)
#ifdef SPARSENAL_DEFINE_GLM_ENGINES
template SPARSENAL_GLM_SOLVE_ONE(LassoPenalty, DenseDesignMap);
template SPARSENAL_GLM_SOLVE_ONE(MCPPenalty, DenseDesignMap);
template SPARSENAL_GLM_SOLVE_ONE(SSLPenalty, DenseDesignMap);
template SPARSENAL_GLM_SOLVE_ONE(TwinPenalty, DenseDesignMap);
template SPARSENAL_GLM_SOLVE_ONE(LassoPenalty, SparseAffineDesign);
template SPARSENAL_GLM_SOLVE_ONE(MCPPenalty, SparseAffineDesign);
template SPARSENAL_GLM_SOLVE_ONE(SSLPenalty, SparseAffineDesign);
template SPARSENAL_GLM_SOLVE_ONE(TwinPenalty, SparseAffineDesign);
#else
extern template SPARSENAL_GLM_SOLVE_ONE(LassoPenalty, DenseDesignMap);
extern template SPARSENAL_GLM_SOLVE_ONE(MCPPenalty, DenseDesignMap);
extern template SPARSENAL_GLM_SOLVE_ONE(SSLPenalty, DenseDesignMap);
extern template SPARSENAL_GLM_SOLVE_ONE(TwinPenalty, DenseDesignMap);
extern template SPARSENAL_GLM_SOLVE_ONE(LassoPenalty, SparseAffineDesign);
extern template SPARSENAL_GLM_SOLVE_ONE(MCPPenalty, SparseAffineDesign);
extern template SPARSENAL_GLM_SOLVE_ONE(SSLPenalty, SparseAffineDesign);
extern template SPARSENAL_GLM_SOLVE_ONE(TwinPenalty, SparseAffineDesign);
#endif
#undef SPARSENAL_GLM_SOLVE_ONE
template <typename Penalty, typename Design>
inline GlmSolveResult glm_solve_one(
    const Design& A, const VectorXd& y, const VectorXd& pw, const VectorXd& off,
    int code, const fglm::FamilyParams& params, double lambda,
    VectorXd x, double a0, double sigma, int solver_code, double tol,
    int max_irls, int max_outer, int max_inner, double sigma_scale,
    double sigma_max, int glm_method, const Penalty& pen,
    double lambda_prev = -1.0, const GlmAcceptMatch& accept = GlmAcceptMatch(),
    GlmWork* work = nullptr) {
  return glm_solve_one_impl<Penalty>(design_view(A), y, pw, off, code, params, lambda, x, a0, sigma,
      solver_code, tol, max_irls, max_outer, max_inner, sigma_scale, sigma_max, glm_method, pen,
      lambda_prev, accept, work);
}

}  // namespace sparsenal
#endif  // SPARSENAL_GLM_SOLVE_H
