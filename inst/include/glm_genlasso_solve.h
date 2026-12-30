#ifndef SPARSENAL_GLM_GENLASSO_SOLVE_H
#define SPARSENAL_GLM_GENLASSO_SOLVE_H

#include "sparsenal_types.h"
#include "families.h"
#include "glm_prof.h"               // PROF (env-gated; inert unless SSNAL_GLM_PROF set)
#include "glm_solve.h"              // glm_link_is_canonical (gates the fresh-weights stop)
#include "ssnal_engine_genlasso.h"  // ssnal_genlasso_one, GENLASSO_AAT_NMAX
#include "genlasso_domain.h"
#include "genlasso_face_fit.h"
#include "glm_face_newton.h"
#include "genlasso_domain_newton.h"
#include <memory>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <vector>
#include <string>

namespace sparsenal {

struct GlmGenlassoPath {
  MatrixXd beta;            // p x nl
  VectorXd a0;              // nl
  VectorXd kkt;             // complete original GLM KKT, per lambda
  std::vector<int> iter;    // IRLS steps and any domain repair iterations
  // Final penalty dual z = [z1 (p); z2 (m)] on the original loss scale.
  // Single-point sieving and MCP stages also need the observation dual
  // when the accepted point came from a likelihood-domain repair.
  VectorXd z_last;
  AnalysisDomain domain;  // only the final point, for sieving and MCP stages
  // z2 of every lambda's accepted dual (m x nl), the dual hint of the duality
  // gap (R/genlasso-gap.R); NaN where no step was accepted.
  MatrixXd z2;
};

// Speed options of the GLM generalized-lasso IRLS loop, set by the public path
// entry points (glm_fusion_paths.cpp). Each option only changes where a solve
// starts; the returned point is still accepted by the same certificate test or
// objective line search, at the same inner tolerances. Callers that pass no
// options (the sieve driver, genMCP's LLA stages) keep the original behavior.
struct GlmGenlassoSpeed {
  // Exact passes on the y-form route start from the IRLS candidate with the
  // lowest original stationarity measure when it beats the current point,
  // instead of the current point. The candidate is only a warm start of the
  // exact pass's subproblem; the current point moves only through the
  // certificate or the line search, as before. Off switch:
  // SPARSENAL_NO_GLM_EXACT_WARM=1.
  bool exact_warm_best = false;
  // Start of the first lambda (the path head) on the y-form route: the GLM
  // fit on null(D) from the lambda_max computation and its dual, so the head
  // point is certified without an engine solve when the seed passes. Off
  // switch (R side): SPARSENAL_NO_GLM_HEAD_SEED=1.
  bool head_seed = false;
  VectorXd head_beta, head_z;   // head_z: [z1; z2] in the engine's sign, or empty
  double head_a0 = 0.0;
};

// Off switches are on exactly when the variable is "1" (the R side uses
// identical(Sys.getenv(name), "1")).
inline bool glm_genlasso_env_off(const char* name) {
  const char* e = std::getenv(name);
  return e && std::string(e) == "1";
}

// IRLS needs an interior starting predictor even when the optimum can
// lie on the boundary. Use the link of a representative mean, centered
// for the offset, then move the intercept into the common feasible interval.
// The margin applies only to initialization. Subsequent steps retain the
// original domain checks, loss, and certificate.
inline bool genlasso_needs_interior(int code) {
  using namespace fglm;
  switch (code) {
    case FAM_BINOMIAL_LOG: case FAM_POISSON_IDENTITY: case FAM_POISSON_SQRT:
    case FAM_GAMMA_INVERSE: case FAM_GAMMA_IDENTITY: case FAM_GAUSSIAN_INVERSE:
    case FAM_INVGAUSS_INVMU2: case FAM_INVGAUSS_INVERSE: case FAM_TWEEDIE_INVERSE:
      return true;
    default: return false;
  }
}

inline double genlasso_cold_intercept(int code, const VectorXd& y,
                                      const VectorXd& pw, const VectorXd& off) {
  using namespace fglm;
  const double sw = pw.sum();
  const double mean = pw.dot(y) / sw;
  const double mu = std::max(mean, 1e-2);
  double target;
  switch (code) {
    case FAM_BINOMIAL_LOG:
      target = std::log(std::clamp(mean, 0.01, 0.99)); break;
    case FAM_POISSON_IDENTITY: case FAM_GAMMA_IDENTITY: target = mu; break;
    case FAM_POISSON_SQRT: target = std::sqrt(mu); break;
    case FAM_INVGAUSS_INVMU2: target = 1.0 / (mu * mu); break;
    case FAM_GAUSSIAN_INVERSE:
      // Either sign is admissible. Start on the branch of the response mean.
      target = 1.0 / std::copysign(std::max(std::abs(mean), 1e-2), mean);
      break;
    default: target = 1.0 / mu;
  }
  const double centered = target - pw.dot(off) / sw;
  return target < 0.0 ? std::min(centered, 0.5 * target - off.maxCoeff())
                      : std::max(centered, 0.5 * target - off.minCoeff());
}

// Complete original GLM certificate, shared by the full and sieved paths.
template <typename Design>
inline double glm_genlasso_kkt(const Design& A,const VectorXd& y,
    const VectorXd& pw,const VectorXd& off,int code,const fglm::FamilyParams& params,
    const Eigen::SparseMatrix<double>& D,double gamma,double lam,
    const VectorXd& b,double a0v,const VectorXd& dual,double* stationarity=nullptr,
    const AnalysisDomain* domain=nullptr, const VectorXd* eta=nullptr) {
  const int n=A.rows(),p=A.cols(),m=D.rows();
  if (dual.size()!=p+m || !b.allFinite() || !dual.allFinite())
    return std::numeric_limits<double>::infinity();
  VectorXd computed;
  if (!eta) computed = a0v * VectorXd::Ones(n) + A * b + off;
  const VectorXd& e = eta ? *eta : computed;
  Eigen::ArrayXd ea = e.array(), ma(n), mea(n), va(n);
  if (!fglm::valideta(code,params,ea)) return std::numeric_limits<double>::infinity();
  fglm::linkinv(code, params, ea, ma);
  if (!fglm::validmu(code,params,ma)) return std::numeric_limits<double>::infinity();
  VectorXd score;
  double likelihood=0.0;
  if (domain && domain->dual.size()) {
    likelihood=domain->residual(e,y,pw,code);
    score=domain->dual;
    if (!std::isfinite(likelihood)) return likelihood;
  } else {
    fglm::mu_eta(code, params, ea, mea);
    fglm::variance(code, params, ma, va);
    score = (pw.array() * (ma - y.array()) * mea / va).matrix();
  }
  VectorXd grad = A.transpose() * score;
  VectorXd z1 = dual.head(p), z2 = dual.tail(m), Db = D * b;
  const double lam1 = gamma * lam;
  const VectorXd station=grad+z1+D.transpose()*z2;
  double residual = std::max(p>0 ? station.cwiseAbs().maxCoeff() : 0.0,
                            std::abs(score.sum()));
  double feasibility=likelihood;
  for (int c = 0; c < p; ++c) {
    const double v = b(c) + z1(c);
    const double prox = std::copysign(std::max(0.0, std::abs(v)-lam1),v);
    residual = std::max(residual,std::abs(b(c)-prox));
    feasibility=std::max(feasibility,std::max(0.0,std::abs(z1(c))-lam1)/(1.0+lam1));
  }
  for (int r = 0; r < m; ++r) {
    const double v = Db(r) + z2(r);
    const double prox = std::copysign(std::max(0.0,std::abs(v)-lam),v);
    residual = std::max(residual,std::abs(Db(r)-prox));
    feasibility=std::max(feasibility,std::max(0.0,std::abs(z2(r))-lam)/(1.0+lam));
  }
  if (!std::isfinite(residual) || !score.allFinite() || !grad.allFinite() || !dual.allFinite())
    return std::numeric_limits<double>::infinity();
  // Complementarity in objective units (see genlasso_gap_term), loss = 1/2 deviance.
  // `stationarity` receives the measure without it, which steers the IRLS loop.
  if (stationarity) *stationarity = std::max(feasibility,residual / (1.0 +
      (p>0 ? b.cwiseAbs().maxCoeff() : 0.0) +
      (p>0 ? grad.cwiseAbs().maxCoeff() : 0.0) + lam*(1.0+gamma)));
  const double loss = 0.5 * fglm::dev_resids_sum(code, params, y.array(), ma, pw.array());
  feasibility = std::max(feasibility, genlasso_gap_term(b, Db, z1, z2, lam1, lam,
                                                        std::isfinite(loss) ? loss : -1.0));
  return std::max(feasibility,residual / (1.0 +
      (p>0 ? b.cwiseAbs().maxCoeff() : 0.0) +
      (p>0 ? grad.cwiseAbs().maxCoeff() : 0.0) + lam*(1.0+gamma)));
}

// Penalized GLM with the generalized-lasso penalty, RAW convention:
//   min (1/2) dev(y, eta) + gamma*lam*||beta||_1 + lam*||D beta||_1,
//   eta = a0 + A beta + off. a0 is unpenalized, profiled by raw weighted
// centering (Atil = W^(1/2)(A - 1 xbar_w'), btil = W^(1/2)(z - zbar_w),
// a0 = zbar_w - xbar_w' beta); the penalty only sees beta, so the engine's raw
// form is exact. NO 1/n anywhere (family=gaussian reduces exactly to the
// Gaussian genlasso path). Outer stopping uses the complete original GLM KKT
// certificate. Curvature is refreshed at every iteration; Gamma/log uses its
// observed convex-loss Hessian. Warm starts in both regimes:
// the engine's z-form stop is now KKT-only, so warm (x, z) is safe tall too.
// Optional warm-start pointers (x0: primal beta length p, a0_0: intercept,
// z0: dual length p+m) let the AS driver pin the SAME solution branch across
// lambdas (the full path warm-starts down the path; a single-lambda cold call
// can land on a different optimum when the problem is non-unique, e.g. tiny
// lambda with quasi-separated binomial data). Only attempt 0 uses the
// supplied start. Attempt 1 always starts from the cold predictor.
template <typename Design>
GlmGenlassoPath glm_genlasso_path(
    const Design& A, const VectorXd& y, const VectorXd& pw,
    const VectorXd& off, int code, const fglm::FamilyParams& params,
    const Eigen::SparseMatrix<double>& D, const VectorXd& lambda, double gamma,
    double sigma0, double tol, int max_irls, int max_outer, int max_inner,
    const VectorXd* x0 = nullptr, const double* a0_0 = nullptr,
    const VectorXd* z0 = nullptr,
    // Deviance floor (0 or less: inactive). An IRLS iterate whose deviance is
    // at or below it ends that lambda's solve: the caller (genMCP path
    // truncation, devmax) stops the path there, so solving a separated fit
    // to tolerance would be wasted work.
    double dev_floor = -1.0,
    // Carries exact_stalled (below) in and out, so a caller that solves one
    // lambda in several calls (the genMCP LLA stages) keeps it across them.
    bool* exact_stalled_io = nullptr,
    const GlmGenlassoSpeed* speed = nullptr,
    // Component columns of A kept between calls on one design (the LLA stages).
    GenlassoFaces* kept_faces = nullptr) {
  const int n = A.rows(), p = A.cols(), m = D.rows(), nl = lambda.size();
  const bool wide = (n < p);
  // Denoising (A = I, D 1 = 0, gamma = 0): solve in the gauge u = a0 1 + beta,
  // where the objective is L(u + off) + lam ||D u||_1 with the same value, the
  // same eta, and the same IRLS subproblems (each is min 1/2 (u - t)' W (u - t)
  // + lam ||D u||_1, the engine's sparse mode with A'A = W). The internal a0
  // stays 0; the certificate and the output use the canonical gauge
  // a0 = mean(u), beta = u - a0 1, which the oracle route also reports.
  constexpr bool kIdentity = std::is_same<Design,IdentityDesign>::value;
  constexpr bool kDense = std::is_same<Design,MatrixXd>::value;
  // PROF: env-gated GLM-genlasso per-path timing. Inert unless SSNAL_GLM_PROF set.
  // t_total accumulates ACROSS calls (AS invokes this once per lambda); the cpp
  // entry point resets the accumulator before the path and reports after.
  const bool _gp = glm_prof_on();
  const double _gp_t0 = _gp ? glm_prof_now() : 0.0;
  if (_gp) { glmgen_prof().wide = wide; }
  GlmGenlassoPath out;
  out.beta = MatrixXd::Zero(p, nl);
  out.a0 = VectorXd::Zero(nl);
  out.kkt = VectorXd::Zero(nl);
  out.iter.assign(nl, 0);
  out.z2 = MatrixXd::Constant(m, nl, std::numeric_limits<double>::quiet_NaN());

  const Eigen::SparseMatrix<double> Dt = D.transpose();   // truly path-constant
  GenlassoOperator op(D);
  CenteredSparseGram centered;
  const char* graph_switch = std::getenv("SSNAL_GRAPH_NEWTON");
  const bool try_graph = m>0 &&
      !(graph_switch && graph_switch[0]=='0') && !std::getenv("SSNAL_NO_DENSE_FACE");
  FusedRows fused;
  // An MCP stage without penalized rows (m = 0) counts as a graph there.
  const bool domain_code = !kIdentity && glm_has_convex_domain(code) && glm_domain_newton_enabled();
  if ((try_graph || (m == 0 && domain_code)) && !kIdentity) fused.init(D);
  GenlassoFaces own_faces;
  GenlassoFaces& faces = kept_faces ? *kept_faces : own_faces;
  bool use_centered = false;
  if constexpr (std::is_same<Design,SparseAffineDesign>::value) {
    const char* graph = std::getenv("SSNAL_GRAPH_NEWTON");
    use_centered = !wide && m > 0 && !(graph && graph[0] == '0') &&
        !glm_genlasso_env_off("SPARSENAL_NO_CENTERED_GRAM") &&
        (op.rows().valid || (m <= 4.0*p && D.nonZeros() <= 12.0*p)) &&
        CenteredSparseGram::eligible(A);
  }
  Eigen::SparseMatrix<double> Wd;
  if constexpr (kIdentity) {
    Wd.resize(n,n);
    Wd.setIdentity();  // one stored diagonal per row, including zero working weights
  }

  auto pen = [&](const VectorXd& b, double lam) {
    return gamma * lam * b.template lpNorm<1>() +
           lam * VectorXd(D * b).template lpNorm<1>();
  };
  // full = false returns the stationarity measure that steers the IRLS loop;
  // the reported certificate (full = true) adds the complementarity gap.
  auto honest_kkt = [&](const VectorXd& b,double a0v,double lam,const VectorXd& dual,
                        bool full = false, const VectorXd* eta = nullptr) {
    double stat = std::numeric_limits<double>::infinity(), cert;
    if constexpr (kIdentity) {
      const double c = n > 0 ? b.mean() : 0.0;
      cert = glm_genlasso_kkt(A,y,pw,off,code,params,D,gamma,lam,
                              VectorXd(b.array()-c),a0v+c,dual,&stat);
    } else cert = glm_genlasso_kkt(A,y,pw,off,code,params,D,gamma,lam,b,a0v,dual,&stat,nullptr,eta);
    return full || !std::isfinite(cert) ? cert : stat;
  };

  // Identity gauge: the certificate's intercept term |1's| equals |1'(s + D'z2)|
  // (D 1 = 0), so an inner stationarity error e can show as n e there. The
  // profiled intercept of the centered route zeroes it exactly; here the same
  // is done by minimizing the loss over u + c 1, a one-dimensional convex
  // problem that leaves the penalty unchanged and can only lower the objective.
  auto recenter = [&](VectorXd& u) {
    if constexpr (kIdentity) {
      Eigen::ArrayXd ya = y.array(), pwa = pw.array();
      auto loss_at = [&](const VectorXd& v, bool& ok) {
        Eigen::ArrayXd ea = (v + off).array(), ma(n);
        ok = fglm::valideta(code, params, ea);
        if (!ok) return std::numeric_limits<double>::infinity();
        fglm::linkinv(code, params, ea, ma);
        ok = fglm::validmu(code, params, ma);
        if (!ok) return std::numeric_limits<double>::infinity();
        return 0.5 * fglm::dev_from_eta_sum(code, params, ya, ea, pwa);
      };
      bool ok = true;
      double cur = loss_at(u, ok);
      if (!ok) return;
      for (int k = 0; k < 30; ++k) {
        Eigen::ArrayXd ea = (u + off).array(), ma(n), mea(n), va(n);
        fglm::linkinv(code, params, ea, ma);
        fglm::mu_eta(code, params, ea, mea);
        fglm::variance(code, params, ma, va);
        const Eigen::ArrayXd sc = pwa * (ma - ya) * mea / va;
        const double g = sc.sum();
        const double h = (pwa * mea.square() / va).sum();   // Fisher information along 1
        if (!(std::abs(g) > 1e-15 * (1.0 + sc.abs().sum())) || !(h > 0.0)) break;
        double step = -g / h; bool moved = false;
        // The predicted decrease g^2 / (2h) is below the rounding error of the
        // loss, so comparing loss values says nothing: take the last Newton step.
        if (0.5 * g * g / h <= 1e-14 * (1.0 + std::abs(cur))) {
          const VectorXd v = (u.array() + step).matrix();
          bool okv = true; loss_at(v, okv);
          if (okv) u = v;
          break;
        }
        for (int b = 0; b < 30; ++b) {
          const VectorXd v = (u.array() + step).matrix();
          bool okv = true; const double val = loss_at(v, okv);
          if (okv && val <= cur) { u = v; cur = val; moved = true; break; }
          step *= 0.5;
        }
        if (!moved) break;
      }
    }
  };

  VectorXd x(p), zwarm(p + m);
  const bool needs_interior = genlasso_needs_interior(code);
  const double initial = needs_interior ? genlasso_cold_intercept(code, y, pw, off) : 0.0;
  // Denoising stores the constant in u, since D times a constant is zero.
  auto cold_start = [&]() {
    x.setConstant(kIdentity ? initial : 0.0);
    zwarm.setZero();
    return kIdentity ? 0.0 : initial;
  };
  double a0 = cold_start();
  if (x0 && x0->size() == p) x = *x0;
  if (a0_0) a0 = *a0_0;
  if (z0 && z0->size() == p + m) zwarm = *z0;
  VectorXd z_accepted = VectorXd::Zero(p + m);  // dual at the last accepted step
  VectorXd me(n), sw(n), xbar(p);
  double sumw_f = 0.0;
  typename WeightedDesign<Design>::type Atil(n,p);
  MatrixXd AAt;
  const bool useAAt = wide && n <= GENLASSO_AAT_NMAX &&
      std::is_same<Design,MatrixXd>::value && !genlasso_operator_route(n,p,m);
  // The engine route the IRLS subproblems take on this path, as decided in
  // ssnal_genlasso_one (ssnal_engine_genlasso.h; keep the two in step): a
  // wide dense design goes to the y-form unless every
  // row of D is a graph row (the wide z-form; SSNAL_WIDE_ZFORM=0 restores the
  // y-form); a wide sparse design goes to the y-form on the operator route.
  bool yform_route = false;
  if constexpr (std::is_same<Design,MatrixXd>::value) {
    if (wide) {
      const char* e = std::getenv("SSNAL_WIDE_ZFORM");
      bool graph_z = false;
      if (!(e && e[0] == '0') && m > 0) graph_z = op.rows().valid;
      yform_route = !graph_z;
    }
  } else if constexpr (std::is_same<Design,SparseAffineDesign>::value) {
    yform_route = wide && genlasso_operator_route(n,p,m);
  }
  const bool use_warm_best = speed && speed->exact_warm_best && yform_route;
  // Head seed (GlmGenlassoSpeed::head_seed): primal and, when formed, the dual
  // of the null(D) fit; the first IRLS check certifies it at tol or the loop
  // continues from it as from any warm start. Used on the y-form route only:
  // there the head solve is the costly one (212 capped outer iterations on a
  // wide trend-filtering path); the z-form routes solve the head in a few
  // IRLS steps, and seeding them gained no time in the suite while moving two
  // later tall points to other certified points (objective 1e-9 to 7e-8
  // relative above the old ones).
  if (speed && speed->head_seed && yform_route && speed->head_beta.size() == p && !kIdentity) {
    x = speed->head_beta; a0 = speed->head_a0;
    if (speed->head_z.size() == p + m) { zwarm = speed->head_z; z_accepted = speed->head_z; }
  }

  // A reduced problem or nonconvex stage can supply its own warm start.
  // Keep it when feasible, including either sign of the predictor
  // for the Gaussian family with the inverse link.
  if (needs_interior && (a0_0 || x0 || (speed && speed->head_seed))) {
    const Eigen::ArrayXd eta = (A * x + off).array() + a0;
    Eigen::ArrayXd mu(n);
    fglm::linkinv(code, params, eta, mu);
    if (!fglm::valideta(code, params, eta) || !fglm::validmu(code, params, mu)) {
      a0 = cold_start(); z_accepted.setZero();
    }
  }

  for (int j = 0; j < nl; ++j) {

    DiagnosticPoint diagnostic_point(j);
    const double lam = lambda(j);
    // Best (lowest penalized-objective) feasible iterate seen across attempts;
    // used as the finite-kkt fallback if BOTH warm and cold restarts stall.
    VectorXd x_best = x; double a0_best = a0;
    VectorXd z_best = z_accepted;
    double obj_best = std::numeric_limits<double>::infinity();
    int it = 0;
    double kkt_j = std::numeric_limits<double>::infinity();
    // A likelihood with a closed domain: Newton steps that hold the linear
    // predictors at zero where the solution has them. When they fail,
    // the interior solve below runs, followed by the ADMM if needed.
    bool at_domain = false;
    if constexpr (!kIdentity) if (domain_code) {
      out.domain = AnalysisDomain{};
      VectorXd trial = x, z = z_accepted;
      double intercept = a0;
      AnalysisDomain state;
      auto check = [&]() {
        return glm_genlasso_kkt(A,y,pw,off,code,params,D,gamma,lam,trial,intercept,z,nullptr,&state);
      };
      auto newton = [&]() {
        return genlasso_domain_newton(A,y,pw,off,code,D,Dt,op,sigma0,max_irls,max_outer,max_inner,
            fused,faces,gamma,lam,tol,dev_floor,faces.nu,trial,intercept,z,state,it,check);
      };
      at_domain = newton();
      if (!at_domain && DomainLoss(y,pw,code).n_can > 0) {    // again from the constant fit
        trial.setZero(); intercept = initial; faces.nu.resize(0);
        at_domain = newton();
      }
      if (at_domain) {
        x = trial; a0 = intercept; z_accepted = z; zwarm = z;
        kkt_j = check();
        out.domain = std::move(state);
      } else faces.nu.resize(0);
    }
    // On a graph: active-set steps with kept weights and Newton steps on the
    // faces (glm_face_newton.h). The loop below continues from their last
    // point when they do not reach tol.
    bool by_faces = false;
    if constexpr (!kIdentity)
      if (try_graph && fused.valid && (fused.any_single || !yform_route) &&
          glm_face_newton_family(code) && glm_face_newton_enabled()) {
        const GlmFaceLoss loss{y, pw, code, params};
        auto certificate = [&](const VectorXd& b, double a0v, const VectorXd& dual, const VectorXd& eta) {
          return honest_kkt(b, a0v, lam, dual, true, &eta);
        };
        by_faces = glm_face_newton(A, loss, off, D, fused, faces, gamma*lam, lam, tol, max_irls, dev_floor,
                                   certificate, x, a0, z_accepted, kkt_j, it);
        if (by_faces) zwarm = z_accepted;
      }
    // Attempt 0 = warm (prev-lambda x/zwarm/a0). On a stalled penalized line
    // search, attempt 1 re-solves THIS lambda from a COLD start (x = 0,
    // dual/z = 0, interior intercept as at the first cold start; the engine
    // re-zeroes its internal dual y and box-clamps z each call). If the cold
    // restart ALSO stalls, fall through with the best iterate + honest finite kkt.
    for (int attempt = 0; attempt < 2 && !at_domain && !by_faces; ++attempt) {
    if (attempt==1) diag_work(Work::cold_restart_attempted);
    bool stalled = false;      // line search exhausted halvings with no descent
    // Inexact-IRLS safeguards: the returned point always comes from an inner
    // solve at the exact tolerance (last_exact), and a step from a loose inner
    // solve that the line search rejects is retried exactly (force_exact).
    // A loose pass must at least halve the outer residual; otherwise the next
    // pass is exact (accepted steps that barely move kkt would cycle).
    // An exact pass whose inner solve cannot reach its tolerance (near
    // separation the weights fall to rounding and X'WX is nearly singular, so
    // the inner proximal-point outer loop runs to max_outer) is not forced
    // again for lack of progress; a candidate certificate still forces one.
    bool last_exact = true, force_exact = false;
    // With an exact inner solver (genlasso_denoise_exact) a Newton step costs
    // O(n) and its error is squared, so up to three further steps bring a point
    // that passes at tol near rounding, where its own dual certifies the gap.
    int further = 0;
    bool exact_stalled = exact_stalled_io && *exact_stalled_io;
    double kkt_prev = std::numeric_limits<double>::infinity();
    // Best IRLS candidate of this attempt by its original certificate
    // (GlmGenlassoSpeed::exact_warm_best).
    VectorXd cand_x, cand_z; double cand_kkt = std::numeric_limits<double>::infinity();
    // Linear predictor and stationarity of the current point, when the step
    // that led to it evaluated them.
    VectorXd known_eta; double known_kkt = std::numeric_limits<double>::quiet_NaN();
    for (it = 1; it <= max_irls; ++it) {
      diag_work(Work::glm_outer); diag_algorithm(Algorithm::irls);
      if (_gp) glmgen_prof().irls_steps++;
      VectorXd eta = known_eta.size() ? std::move(known_eta) : VectorXd(a0 * VectorXd::Ones(n) + A * x + off);
      known_eta.resize(0);
      Eigen::ArrayXd ea = eta.array(), mua(n);
      fglm::linkinv(code, params, ea, mua);
      VectorXd mu = mua.matrix();
      Eigen::ArrayXd ya = y.array(), pwa = pw.array();
      const double dev_now = fglm::dev_from_eta_sum(code, params, ya, ea, pwa);
      const double obj = 0.5 * dev_now + pen(x, lam);
      if (dev_floor > 0.0 && dev_now <= dev_floor) {
        kkt_j = honest_kkt(x, a0, lam, z_accepted);
        break;
      }
      if (obj < obj_best) { obj_best = obj; x_best = x; a0_best = a0; z_best = z_accepted; }
      kkt_j = std::isnan(known_kkt) ? honest_kkt(x,a0,lam,z_accepted,false,&eta) : known_kkt;
      known_kkt = std::numeric_limits<double>::quiet_NaN();
      if (kkt_j<=tol && last_exact) { --it; break; }
      if (kkt_j<=tol) force_exact = true;      // certified only by a loose solve
      if (!last_exact && !exact_stalled && !(kkt_j <= 0.5 * kkt_prev)) force_exact = true;
      kkt_prev = kkt_j;
      const bool propose = !kIdentity && try_graph && fused.valid &&
          (fused.any_single || !yform_route);
      // Refresh curvature for the current original objective. A frozen Hessian
      // can stall warm path points as well as the initial null-space fit.
      {
        Eigen::ArrayXd mea(n), va(n);
        fglm::mu_eta(code, params, ea, mea);
        fglm::variance(code, params, mua, va);
        me = mea.matrix();
        Eigen::ArrayXd swa(n);
        if (code==fglm::FAM_GAMMA_LOG)
          swa=(pwa*y.array()/mua).sqrt();
        else if (!fglm::stable_weights(code, params, mua, mea, pwa, swa))
          swa = (pwa * mea.square() / va).sqrt();
        sw = swa.matrix();                            // sqrt weights, NO 1/n
      }
      const VectorXd w = sw.cwiseProduct(sw);
      sumw_f = w.sum();
      auto build_working_design = [&]() {
        if constexpr (!kIdentity) {
          const double start = _gp ? glm_prof_now() : 0.0;
          design_reweight(Atil,A,sw,xbar);
          if (_gp) {
            glmgen_prof().t_atil += glm_prof_now()-start;
            glmgen_prof().atil_rebuilds++;
          }
        }
      };
      if constexpr (!kIdentity) {
        xbar=design_weighted_mean(A,w,sumw_f);
        if (!propose || !kDense) build_working_design();
      }
      VectorXd z = code==fglm::FAM_GAMMA_LOG
          ? VectorXd((eta-off).array()+1.0-mu.array()/y.array())
          : VectorXd((eta-off)+(y-mu).cwiseQuotient(me));
      double zbar = 0.0;
      VectorXd btil, Atb_inner;
      std::unique_ptr<FaceDesignOf<Design>> face_model;
      if constexpr (kIdentity) {
        Atb_inner = w.cwiseProduct(z);                // A'b = W t; no centering
        btil = Atb_inner;                             // unused by the sparse mode
      } else {
        zbar = w.dot(z) / sumw_f;
        btil = sw.cwiseProduct((z.array() - zbar).matrix().eval());
        if (propose) {
          face_model.reset(new FaceDesignOf<Design>(design_view(A),btil,&sw,&xbar));
          Atb_inner = face_model->atb;
        } else Atb_inner = Atil.transpose()*btil;
      }

      // Match the original objective's absolute accuracy. A large working
      // response can inflate the quadratic's Atb scale by many orders of
      // magnitude; a fixed relative inner tolerance then leaves a material
      // original GLM residual (notably at high-mean Poisson path heads).
      const double beta_scale=p>0 ? x.cwiseAbs().maxCoeff() : 0.0;
      const double subscale=1.0+beta_scale+
          (p>0 ? Atb_inner.cwiseAbs().maxCoeff() : 0.0);
      const double original_scale=1.0+beta_scale+lam*(1.0+gamma);
      // Inexact-Newton forcing: an IRLS step far from the solution needs only a
      // fraction of its own outer residual from the inner solve,
      // tau_k = max(tol, 0.1 kkt_k). An exact pass (tau_k = tol) uses the
      // previous inner tolerance unchanged, and the safeguards above make the
      // returned point always come from an exact pass.
      const double tau_k=(force_exact || !std::isfinite(kkt_j)) ? tol : std::max(tol,0.1*kkt_j);
      const bool exact_pass = tau_k <= tol;
      force_exact = false;
      const double inner_tol=std::max(1e-13,
          std::min(exact_pass ? 1e-8 : std::max(1e-8,0.1*tau_k),
                   0.1*tau_k*original_scale/subscale));

      VectorXd xw = x, zw = zwarm;                    // warm both regimes (A1)
      // An exact pass starts from the best earlier candidate of this attempt
      // when its stationarity measure beats the current point's. A rejected
      // candidate can be far from optimal in objective (on a wide trend path
      // the rejected ones sat 9 to 10 objective units above the current point
      // while their stationarity measure was near 2e-6), so it never becomes
      // the accepted point here; it is a warm start for the same IRLS
      // subproblem (x did not move) or a nearby one (x moved by a short step),
      // so it changes only how fast the exact pass converges.
      if (exact_pass && use_warm_best && cand_kkt < kkt_j) { xw = cand_x; zw = cand_z; }
      GenlassoResult r;
      bool predicted = false;
      if constexpr (!kIdentity) if (propose) {
        faces.cache.reweighted();
        faces.kept_weights.resize(0);
        predicted = genlasso_face_fit(faces,*face_model,D,fused.edges,xw,gamma*lam,lam,
            Atb_inner.cwiseAbs().maxCoeff(),inner_tol,r,fused.any_single ? &fused.single : nullptr);
      }
      if (predicted) {
      } else if constexpr (kIdentity) {
        // Sparse mode with the diagonal Gram W (explicit zeros kept, so the
        // engine's H0 = W + I/sigma has every diagonal entry stored).
        Wd.diagonal() = w;
        const MatrixXd dummy=MatrixXd::Zero(1,1);
        r=ssnal_genlasso_one(dummy,btil,D,gamma*lam,lam,xw,zw,sigma0,inner_tol,
            max_outer,max_inner,nullptr,&Dt,false,&Wd,&Atb_inner,nullptr,nullptr,nullptr,&op);
      } else if constexpr (std::is_same<Design,SparseAffineDesign>::value) {
        if (n>=p) {
          const MatrixXd dummy=MatrixXd::Zero(1,1);
          if (use_centered) {
            if (centered.prepare(Atil, op.rows().valid ? nullptr : &Dt)) {
              r=ssnal_genlasso_one(dummy,btil,D,gamma*lam,lam,xw,zw,sigma0,inner_tol,
                  max_outer,max_inner,nullptr,&Dt,false,nullptr,&Atb_inner,nullptr,nullptr,nullptr,&op,&centered);
            }
            if (r.beta.size()!=p || !r.beta.allFinite() || !std::isfinite(r.kkt)) {
              diag_dense_fallback();
              use_centered = false;
            }
          }
          if (!use_centered) {
            const MatrixXd gram=design_gram(Atil);
            r=ssnal_genlasso_one(dummy,btil,D,gamma*lam,lam,xw,zw,sigma0,inner_tol,
                max_outer,max_inner,nullptr,&Dt,false,nullptr,&Atb_inner,&gram,nullptr,nullptr,&op);
          }
        } else if(n<p && genlasso_operator_route(n,p,m)) {
          r=ssnal_genlasso_one_yform(Atil,btil,D,gamma*lam,lam,xw,zw,sigma0,inner_tol,
              max_outer,max_inner,nullptr,&Dt,&op);
        } else {
          diag_dense_fallback();
          MatrixXd working(n,p);
          for (int c=0;c<p;++c) working.col(c)=Atil.col(c);
          r=ssnal_genlasso_one(working,btil,D,gamma*lam,lam,xw,zw,sigma0,inner_tol,
              max_outer,max_inner,nullptr,&Dt,false,nullptr,nullptr,nullptr,nullptr,nullptr,&op);
        }
      } else {
        if (propose) build_working_design();
        // A wide problem needs the current weighted Gram only on fallback.
        if (useAAt) {
          const double _tg = _gp ? glm_prof_now() : 0.0;
          if constexpr (std::is_same<Design,MatrixXd>::value) AAt.noalias()=Atil*Atil.transpose();
          if (_gp) { glmgen_prof().t_gram_aat += glm_prof_now() - _tg;
                     glmgen_prof().aat_builds++; }
        }
        r=ssnal_genlasso_one(Atil,btil,D,gamma*lam,lam,xw,zw,sigma0,inner_tol,
            max_outer,max_inner,useAAt ? &AAt : nullptr,&Dt,false,nullptr,&Atb_inner,nullptr,nullptr,nullptr,&op);
      }
      if (_gp && !predicted) glmgen_prof().engine_calls++;
      if (exact_pass && !(r.kkt < inner_tol)) {
        exact_stalled = true;
        if (exact_stalled_io) *exact_stalled_io = true;
      }
      // The recentered point serves the full step only. Shorter steps follow the
      // Newton direction, along which the objective decreases; the line to the
      // recentered point can leave the current point uphill.
      VectorXd newton;
      if constexpr (kIdentity) { newton = r.beta; recenter(r.beta); }
      const double a0new = kIdentity ? 0.0 : zbar - xbar.dot(r.beta);

      // A complete original-objective certificate already resolves a convex
      // problem. Check it at the full candidate before a penalized-objective
      // line search: roundoff in tiny fused differences, multiplied by a large
      // lambda, can otherwise reject a certified Newton step and stall forever.
      // Nonconvex likelihoods retain the descent line search.
      const bool convex_loss=glm_link_is_canonical(code) ||
          code==fglm::FAM_GAMMA_LOG || glm_has_convex_domain(code);
      const double candidate_kkt=honest_kkt(r.beta,a0new,lam,r.z);
      if (use_warm_best && std::isfinite(candidate_kkt) && candidate_kkt < cand_kkt) {
        cand_kkt = candidate_kkt; cand_x = r.beta; cand_z = r.z;
      }
      if (convex_loss && candidate_kkt<=tol) {
        x=r.beta; a0=a0new; z_accepted=r.z; zwarm=r.z;
        kkt_j=candidate_kkt;
        if (r.exact && candidate_kkt > 1e-4*tol && further < 3) {
          ++further; last_exact = false; force_exact = true; known_kkt = candidate_kkt;
          continue;
        }
        if (exact_pass) break;
        last_exact = false; force_exact = true;  // one exact pass from here
        known_kkt = candidate_kkt;
        continue;
      }

      double t = 1.0; bool accepted = false;          // penalized-objective line search
      for (int h = 0; h < 30; ++h) {
        const VectorXd xt = t == 1.0 ? r.beta : VectorXd(x + t * ((kIdentity ? newton : r.beta) - x));
        const double a0t = t == 1.0 ? a0new : a0 + t * (a0new - a0);
        VectorXd e = a0t * VectorXd::Ones(n) + A * xt + off;
        Eigen::ArrayXd et = e.array();
        if (fglm::valideta(code, params, et)) {
          Eigen::ArrayXd mt(n);
          fglm::linkinv(code, params, et, mt);
          if (fglm::validmu(code, params, mt)) {
            const double _tl = _gp ? glm_prof_now() : 0.0;  // PROF (5) LS deviance
            const double _obj_ls = 0.5*fglm::dev_from_eta_sum(code,params,ya,et,pwa) + pen(xt,lam);
            if (_gp) glmgen_prof().t_ls += glm_prof_now() - _tl;
            if (_obj_ls <= obj + 1e-12) {
              x = xt; a0 = a0t;
              z_accepted = r.z;                       // reduced dual at this accepted iterate
              if (t == 1.0) { zwarm = r.z; known_kkt = candidate_kkt; }   // dual warm only on full steps
              known_eta = std::move(e);
              accepted = true;
              last_exact = exact_pass;
              break;
            }
          }
        }
        t *= 0.5;
      }
      if (!accepted && !exact_pass) { force_exact = true; continue; }  // retry this step exactly
      if (!accepted) { diag_work(Work::line_search_exhausted); stalled = true; break; }
    }

    if (!stalled) break;            // converged/accepted on this attempt
    if (attempt == 0) {
      // Warm (prev-lambda) start stalled. Re-solve THIS lambda from COLD.
      a0 = cold_start();
      z_accepted.setZero();
    } else {
      // Cold restart also stalled: keep the best (lowest-objective) feasible
      // iterate found across BOTH attempts and record an HONEST finite KKT for
      // it (never leave the lambda at kkt = Inf, never silently skip it).
      x = x_best; a0 = a0_best;
      z_accepted = z_best;
      kkt_j = honest_kkt(x, a0, lam, z_accepted);
      // Reset the dual warm for the NEXT lambda so we do not propagate a
      // known-bad warm dual further down the path.
      zwarm = VectorXd::Zero(p + m);
    }
    }  // attempt loop

    if constexpr (kIdentity) {
      const double c = n > 0 ? x.mean() : 0.0;   // canonical gauge
      out.beta.col(j) = VectorXd(x.array() - c);
      out.a0(j) = a0 + c;
    } else {
      out.beta.col(j) = x;
      out.a0(j) = a0;
    }
    out.kkt(j) = at_domain || by_faces ? kkt_j : honest_kkt(x,a0,lam,z_accepted,true);
    out.iter[j]=std::min(it,max_irls);
    // Keep the inexpensive interior solution when it already certifies.
    // A boundary normal can be nonzero even at the optimum.
    if constexpr (!kIdentity) if (!at_domain) {
      out.domain = AnalysisDomain{};
      if (glm_has_convex_domain(code) && !(out.kkt(j)<=tol)) {
        VectorXd trial=x, z=z_accepted;
        double intercept=a0;
        AnalysisDomain state;
        auto check=[&]() {
          return glm_genlasso_kkt(A,y,pw,off,code,params,D,gamma,lam,
              trial,intercept,z,nullptr,&state);
        };
        const int steps=genlasso_domain_repair(A,y,pw,off,code,D,Dt,op,gamma,lam,
            sigma0,tol,max_irls,max_outer,max_inner,trial,intercept,z,state,check);
        const double cert=check();
        if (std::isfinite(cert) && (cert<=tol || cert<out.kkt(j))) {
          x=trial; a0=intercept; z_accepted=z; zwarm=z;
          out.beta.col(j)=x; out.a0(j)=a0; out.kkt(j)=cert;
          out.domain=std::move(state);
        }
        out.iter[j]+=std::min(steps,std::numeric_limits<int>::max()-out.iter[j]);
      }
    }
    if (z_accepted.size() == p + m) out.z2.col(j) = z_accepted.tail(m);
  }
  out.z_last = z_accepted;
  if (_gp) glmgen_prof().t_total += glm_prof_now() - _gp_t0;
  if (_gp && faces.attempts)
    REprintf("[GLMGEN_PROF] FACE attempts=%d accepted=%d systems=%d\n",faces.attempts,faces.accepted,faces.systems);
  return out;
}

// Compiled once, in the file that defines SPARSENAL_DEFINE_GLM_GENLASSO.
#define SPARSENAL_GLM_GENLASSO_PATH(Design) \
  GlmGenlassoPath glm_genlasso_path<Design> \
    ( const Design& A, const VectorXd& y, const VectorXd& pw, const VectorXd& off, int code, const \
    fglm::FamilyParams& params, const Eigen::SparseMatrix<double>& D, const VectorXd& lambda, double gamma, \
    double sigma0, double tol, int max_irls, int max_outer, int max_inner, const VectorXd* x0, const double* \
    a0_0, const VectorXd* z0, double dev_floor, bool* exact_stalled_io, const GlmGenlassoSpeed* speed, \
    GenlassoFaces* kept_faces)
#ifdef SPARSENAL_DEFINE_GLM_GENLASSO
template SPARSENAL_GLM_GENLASSO_PATH(MatrixXd);
template SPARSENAL_GLM_GENLASSO_PATH(SparseAffineDesign);
#else
extern template SPARSENAL_GLM_GENLASSO_PATH(MatrixXd);
extern template SPARSENAL_GLM_GENLASSO_PATH(SparseAffineDesign);
#endif
#undef SPARSENAL_GLM_GENLASSO_PATH

}  // namespace sparsenal
#endif  // SPARSENAL_GLM_GENLASSO_SOLVE_H
