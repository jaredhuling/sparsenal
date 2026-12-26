#ifndef SPARSENAL_ADAPTIVE_SIEVING_GLM_H
#define SPARSENAL_ADAPTIVE_SIEVING_GLM_H

#include "sparsenal_types.h"
#include "families.h"
#include "glm_solve.h"
#include "glm_active_newton.h"
#include "glm_prof.h"  // PROF (env-gated; inert unless SSNAL_GLM_PROF set)
#include "penalty_lasso.h"
#include "glm_path_resume.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <vector>

namespace sparsenal {

// ---------------------------------------------------------------------------
// Adaptive Sieving (AS) for the GLM lasso.
//
// The generic as_solve_path driver in adaptive_sieving.h is Gaussian/LS-
// specific: its reduced solve returns an SsnalResult (a single penalized-LS
// solve, no IRLS), it has no intercept, and its full_gradient(0) folds to
// -A^T b. The GLM problem instead needs (1) the existing IRLS prox-Newton
// engine glm_solve_one<Penalty> per reduced solve, (2) an unpenalized
// intercept a0 carried across rounds, and (3) a full-problem gradient that
// depends on the family callbacks (mu/variance/mu.eta) at eta = a0 + A beta +
// off. So we use a DEDICATED driver here that mirrors as_solve_path's control
// flow (init_set / reduce / solve_reduced / expand / gradient / violations /
// grow, warm-carrying I, beta, a0, sigma across lambdas) but threads the GLM
// state through.
//
// The reduced solve REUSES glm_solve_one<LassoPenalty> on the reduced design
// A[:,I] -- the GLM/SSNAL solver is not reimplemented. The IRLS happens inside
// that call. At termination the full-problem KKT gradient over all p columns
// has no violator outside I, so the variables off I are optimal at zero and the
// scattered length-p beta equals the full-solve path exactly.
//
// init_set / grow reuse LassoSievePolicy's strong-rule + geometric-doubling
// helpers (re-expressed here on the GLM gradient): the policy interface is the
// same, only the gradient and the reduced solve are GLM-specific.
// ---------------------------------------------------------------------------

template <typename Design>
struct GlmLassoSievePolicyT {
  const Design& A;
  const VectorXd& y;
  const VectorXd& pw;     // prior weights
  const VectorXd& off;    // offset
  int code;
  fglm::FamilyParams params;
  int n_, p_;

  GlmLassoSievePolicyT(const Design& A_, const VectorXd& y_, const VectorXd& pw_,
                      const VectorXd& off_, int code_,
                      const fglm::FamilyParams& params_)
      : A(A_), y(y_), pw(pw_), off(off_), code(code_), params(params_),
        n_(A_.rows()), p_(A_.cols()) {}

  int p() const { return p_; }

  // Full-problem GLM weighted gradient at the EXPANDED beta and intercept a0,
  // using the SAME family-callback expression as glm_solve.h (lines 116-132):
  //   eta = a0 + A beta + off,  mu = linkinv(eta)
  //   canonical links:  g = (1/n) A^T [ pw .* (mu - y) ]
  //   else:             g = (1/n) A^T [ pw .* (mu - y) .* mu_eta / variance ]
  // Sign, weighting, 1/n scaling, offset and intercept handling all match the
  // engine's stop-criterion gradient, so the AS KKT certification is the exact
  // same condition the engine converges to.
  VectorXd full_gradient(const VectorXd& beta_full, double a0,
                         double* intercept_score = nullptr) const {
    const bool prof = glm_prof_on(); double _t0 = prof ? glm_prof_now() : 0.0;  // PROF #1 AS full-grad matvec
    VectorXd eta = a0 * VectorXd::Ones(n_) + off;
    eta += design_support_product(A, beta_full);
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
    VectorXd g = (A.transpose() * resid) / (double)n_;
    if (intercept_score) *intercept_score = resid.mean();
    if (prof) glm_prof().t_matvec += glm_prof_now() - _t0;
    return g;
  }

  // Same normalized lasso prox-map residual reported by glm_solve_one, now
  // evaluated over every physical coordinate after the reduced solve is
  // scattered back to the full problem.
  double full_kkt(const VectorXd& beta_full, const VectorXd& g,
                  double lam_k, double intercept_score) const {
    VectorXd map = beta_full - soft_threshold(beta_full - g, lam_k);
    return std::max(map.norm(),std::abs(intercept_score)) /
             (1.0 + beta_full.norm() + g.norm());
  }

  // {previous support} U strong-rule seed |g| > 2*lam_k - lam_prev, capped to
  // K = max(2*support, 50) by |g| score. Mirrors LassoSievePolicy::init_set.
  std::vector<int> init_set(const std::vector<int>& prev_I,
                            const VectorXd& g_prev, double lam_k,
                            double lam_prev, const VectorXd& beta_prev) const {
    std::vector<char> inW(p_, 0);
    int support = 0;
    // Previous nonzero support: carried directly from the prior beta column.
    for (int i : prev_I)
      if (beta_prev(i) != 0.0) { inW[i] = 1; ++support; }

    const double thr = 2.0 * lam_k - lam_prev;   // sequential strong rule
    const int K = std::max(2 * support, 50);
    std::vector<int> cand; cand.reserve(p_);
    for (int i = 0; i < p_; ++i)
      if (!inW[i] && std::abs(g_prev(i)) > thr) cand.push_back(i);
    if ((int)cand.size() > K) {
      std::nth_element(cand.begin(), cand.begin() + K, cand.end(),
          [&](int a, int c) { return std::abs(g_prev(a)) > std::abs(g_prev(c)); });
      cand.resize(K);
    }
    for (int i : cand) inW[i] = 1;

    std::vector<int> I;
    I.reserve(support + (int)cand.size());
    for (int i = 0; i < p_; ++i) if (inW[i]) I.push_back(i);
    return I;
  }

  // KKT violators j not in I with |g_j| > lam*(1+1e-9), ranked worst-first.
  std::vector<int> violations(const VectorXd& g, const std::vector<char>& inI,
                              double lam_k) const {
    const double vthr = lam_k * (1.0 + 1e-9);
    std::vector<int> viol;
    for (int i = 0; i < p_; ++i)
      if (!inI[i] && std::abs(g(i)) > vthr) viol.push_back(i);
    std::sort(viol.begin(), viol.end(),
        [&](int a, int c) { return std::abs(g(a)) > std::abs(g(c)); });
    return viol;
  }

  // Geometric-doubling cap: add at most |I| worst violators per round.
  std::vector<int> grow(const std::vector<int>& I,
                        const std::vector<int>& viol_in) const {
    std::vector<int> viol = viol_in;
    const int cap = std::max((int)I.size(), 1);
    if ((int)viol.size() > cap) viol.resize(cap);
    return viol;
  }
};

struct GlmPathResult {
  double sigma_next = 1.0; // sigma carried out of the last solved lambda
  MatrixXd beta;          // p x nl
  VectorXd a0;            // nl
  VectorXd dev;           // nl
  VectorXd kkt;           // full-problem relative KKT per lambda
  std::vector<int> iter;  // total IRLS iterations (summed over AS rounds) per lambda
  std::vector<char> converged; // reduced solver + full KKT certified per lambda
  int nfit = -1;           // lambdas actually solved; -1 => all
};

// Dedicated GLM-lasso AS driver. Mirrors as_solve_path but carries GLM state
// (beta, a0, sigma, full gradient) and runs glm_solve_one on the reduced design
// per AS round. The signature of the per-lambda reduced solve matches
// glm_solve_one's argument list exactly so it is a drop-in reuse.
template <typename Design>
inline GlmPathResult glm_as_solve_path(
    const GlmLassoSievePolicyT<Design>& pol, const Design& A, const VectorXd& y,
    const VectorXd& pw, const VectorXd& off, int code,
    const fglm::FamilyParams& params, const VectorXd& lambda,
    double sigma_init, int solver_code, double tol, int max_irls, int max_outer,
    int max_inner, double sigma_scale, double sigma_max, int glm_method,
    const Eigen::MatrixXd& warm_beta = Eigen::MatrixXd(), double a0_init = 0.0,
    PathStop stop = PathStop(), const GlmPathResume& resume = GlmPathResume()) {
  const int p = pol.p();
  const int n = A.rows();
  const int nl = lambda.size();

  GlmPathResult out;
  out.beta = MatrixXd::Zero(p, nl);
  out.a0 = VectorXd::Zero(nl);
  out.dev = VectorXd::Zero(nl);
  out.kkt = VectorXd::Constant(nl, std::numeric_limits<double>::infinity());
  out.iter.resize(nl);
  out.converged.assign(nl, 0);
  // Ever-active tracking for pmax: columns nonzero at ANY lambda solved so
  // far (matches PathStop's glmnet-parity semantics; see path_stop.h).
  std::vector<char> seen(p, 0);
  const bool resumed = resume.on && resume.x.size() == p;
  if (resumed) {
    if ((int)resume.seen.size() == p) seen = resume.seen;
    stop.nsolved = resume.nsolved;
  }

  // Optional external warm start: column j seeds the per-lambda warm primal
  // (beta_full + gradient that init_set's strong rule reads). The intercept a0
  // continues to warm-carry. Empty -> fully inert.
  const bool use_warm = (warm_beta.cols() == nl && warm_beta.rows() == p);

  std::vector<int> I_prev;
  VectorXd beta_full = VectorXd::Zero(p);
  if (resumed) {
    beta_full = resume.x;
    for (int i = 0; i < p; ++i) if (beta_full(i) != 0.0) I_prev.push_back(i);
  }
  // Seed the first-lambda warm intercept from the LINK-VALID null intercept
  // (a0_init, computed in R). a0 = 0 lands on the degenerate variance = 0
  // boundary for bounded links; a0_init keeps mu interior. Default 0.0 leaves
  // canonical links exactly as before.
  double a0 = a0_init;
  // gradient at the all-zero (intercept-only at a0 = a0_init) start.
  VectorXd g_prev = pol.full_gradient(beta_full, a0);
  double sigma = sigma_init;
  double lam_prev = resumed ? resume.lambda_prev : lambda(0);
  // Path-level storage (work_buffer.h): the reduced design A[, I]
  // of each round (dense designs) and the working matrices of the reduced
  // solves (GlmWork, glm_solve.h), reallocated only when a block outgrows its
  // buffer instead of at every round. SSNAL_WORK_BUFFER=0 restores a copy per
  // round and storage per solve.
  const bool wbuf = work_buffer_enabled();
  WorkMatrix ai_buf;
  GlmWork gwork;
  GlmWork* gw = wbuf ? &gwork : nullptr;
  // Active-set Newton path solver (glm_active_newton.h) for logit and
  // log-link Poisson fits. A point it does not finish goes
  // to the reduced solves below; after three such points it is switched off.
  std::unique_ptr<GlmActiveNewton<Design>> face;
  if (glm_method == 2 && !use_warm && tol > 0.0 && glm_active_newton_family(code) &&
      glm_active_newton_enabled()) {
    face.reset(new GlmActiveNewton<Design>(A, y, pw, off, code, params));
    if (face->usable()) face->start(beta_full, a0, g_prev);
    else face.reset();
  }
  int face_failures = 0;

  for (int j = 0; j < nl; ++j) {

    DiagnosticPoint diagnostic_point(j);
    const double lam = lambda(j);

    if (use_warm) {
      beta_full = warm_beta.col(j);
      g_prev = pol.full_gradient(beta_full, a0);
    }

    bool face_solved = false;
    if (face) {
      face_solved = face->solve(lam, lam_prev, tol, max_irls);
      if (face_solved) diag_algorithm(Algorithm::active_newton);
    }
    std::vector<int> I;
    if (face_solved) face->coefficients(beta_full);
    else I = pol.init_set(I_prev, g_prev, lam, lam_prev, beta_full);
    std::vector<char> inI(p, 0);
    for (int i : I) inI[i] = 1;

    int total_iter = 0;
    VectorXd g_full = g_prev;
    double intercept_score = 0.0;
    double dev = std::numeric_limits<double>::quiet_NaN();
    bool reduced_converged = false;
    double domain_kkt = 0.0;
    VectorXd loss_dual;
    // Acceptance consistent with the certificate (GlmAcceptMatch,
    // glm_solve.h). The first round at a new lambda starts from the previous
    // lambda's solution; later rounds start from this lambda's own round.
    bool first_round = true;
    if (face_solved) {
      a0 = face->a0; dev = face->dev; g_full = face->gradient_bound();
      intercept_score = face->score; total_iter = face->steps;
      reduced_converged = true;
      for (int i = 0; i < p; ++i) if (beta_full(i) != 0.0) I.push_back(i);
    }

    while (!face_solved) {
      const GlmAcceptMatch accept = glm_accept_match_for(code, params,
          first_round && (j > 0 || resumed) && !use_warm);
      first_round = false;

      diag_work(Work::sieve_rounds); diag_algorithm(Algorithm::adaptive_sieving);
      if (glm_prof_on()) glm_prof().as_rounds++;  // PROF: AS reduced-solve round
      const int w = static_cast<int>(I.size());
      if (w == 0) {
        // Intercept-only fit: run the engine on an empty design so a0/dev are
        // set consistently with the full-solve path at lambda_max.
        auto AI = design_subset(A, std::vector<int>());   // Design, or MatrixXd for a map
        VectorXd xI(0);
        GlmSolveResult r = glm_solve_one<LassoPenalty>(
            AI, y, pw, off, code, params, lam, xI, a0, sigma, solver_code, tol,
            max_irls, max_outer, max_inner, sigma_scale, sigma_max, glm_method,
            LassoPenalty{}, (j > 0 || resumed) ? lam_prev : -1.0, accept, gw);
        total_iter += r.irls_iter;
        beta_full.setZero();
        a0 = r.a0;
        sigma = std::max(r.sigma, 1.0);
        dev = r.dev;
        reduced_converged = r.converged;
        loss_dual = r.loss_dual;
        domain_kkt = r.domain_constrained ? r.kkt : 0.0;
      } else {
        VectorXd xI(w);
        for (int c = 0; c < w; ++c) xI(c) = beta_full(I[c]);
        auto solve_reduced = [&](const auto& AI) {
          return glm_solve_one<LassoPenalty>(
              AI, y, pw, off, code, params, lam, xI, a0, sigma, solver_code, tol,
              max_irls, max_outer, max_inner, sigma_scale, sigma_max, glm_method,
              LassoPenalty{}, (j > 0 || resumed) ? lam_prev : -1.0, accept, gw);
        };
        GlmSolveResult r;
        bool solved = false;
        if constexpr (is_dense_matrix_design<Design>::value) {
          if (wbuf) {
            // A[, I] copied into the path-level buffer and read as a view.
            Eigen::Map<MatrixXd> AIw = ai_buf.view(n, w, p);
            for (int c = 0; c < w; ++c) AIw.col(c) = A.col(I[c]);
            r = solve_reduced(Eigen::Map<const MatrixXd>(AIw.data(), n, w));
            solved = true;
          }
        }
        if (!solved) r = solve_reduced(design_subset(A, I));
        total_iter += r.irls_iter;
        // expand: scatter reduced beta into length-p (zeros off I).
        beta_full.setZero();
        for (int c = 0; c < w; ++c) beta_full(I[c]) = r.beta(c);
        a0 = r.a0;
        sigma = std::max(r.sigma, 1.0);
        dev = r.dev;
        reduced_converged = r.converged;
        loss_dual = r.loss_dual;
        domain_kkt = r.domain_constrained ? r.kkt : 0.0;
      }

      // full-problem KKT gradient + violators outside I.
      if (loss_dual.size()==n) {
        // At an active likelihood boundary the complete subgradient includes
        // its domain normal. The interior IRLS score is not a valid screener.
        g_full=A.transpose()*loss_dual/(double)n;
        intercept_score=loss_dual.mean();
      } else g_full = pol.full_gradient(beta_full, a0, &intercept_score);
      std::vector<int> viol = pol.violations(g_full, inI, lam);

      if (viol.empty()) break;             // full-gradient KKT clean -> exact
      std::vector<int> add = pol.grow(I, viol);
      for (int i : add) { if (!inI[i]) { inI[i] = 1; I.push_back(i); } }
    }

    if (face && !face_solved) {
      if (++face_failures >= 3) face.reset();
      else face->start(beta_full, a0, g_full);
    }

    out.beta.col(j) = beta_full;
    out.a0(j) = a0;
    out.dev(j) = dev;
    out.kkt(j) = std::max(domain_kkt,
        pol.full_kkt(beta_full, g_full, lam, intercept_score));
    out.iter[j] = total_iter;
    out.converged[j] = reduced_converged && out.kkt(j) < tol;

    // Path-stop bookkeeping, threaded directly into AS's own per-lambda loop
    // (not just the oracle glm_solve_path_cpp loop) -- otherwise AS's default
    // routing (sieve = "auto" always selects AS for the GLM lasso path, see
    // R/fit.R) would make truncation cosmetic: AS would keep solving every
    // remaining lambda regardless of dfmax/pmax/fdev/devmax, exactly the
    // failure mode already known from the genlasso AS branch. `dev` here is
    // the GLM deviance glm_solve_one already computed for its own stopping
    // criterion (free reuse, no extra work).
    {
      int df = 0;
      for (int i = 0; i < p; ++i)
        if (beta_full(i) != 0.0) { ++df; seen[i] = 1; }
      int ever_active = 0;
      for (int i = 0; i < p; ++i) ever_active += seen[i];
      if (stop.should_stop(df, ever_active, dev)) { out.nfit = j + 1; break; }
    }

    I_prev = I;
    g_prev = g_full;
    lam_prev = lam;
  }
  out.sigma_next = sigma;
  return out;
}

using GlmLassoSievePolicy = GlmLassoSievePolicyT<MatrixXd>;

}  // namespace sparsenal

#endif  // SPARSENAL_ADAPTIVE_SIEVING_GLM_H
