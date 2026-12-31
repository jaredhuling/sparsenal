#ifndef SPARSENAL_ADAPTIVE_SIEVING_H
#define SPARSENAL_ADAPTIVE_SIEVING_H

#include "sparsenal_types.h"
#include "ssnal_engine.h"
#include "penalty_lasso.h"
#include "lasso_certificate.h"
#include "face_solver.h"
#include <stdexcept>
#include <vector>
#include <algorithm>

namespace sparsenal {

// ---------------------------------------------------------------------------
// Adaptive Sieving (AS): a penalty-generic working-set driver.
//
// For each lambda (decreasing), AS solves a REDUCED problem on a small working
// set I of features (the sieve), then CERTIFIES optimality on the FULL problem
// and GROWS I on KKT violation until clean. For a convex objective, exact full
// KKT conditions certify an optimum with the omitted coefficients set to zero.
// Coefficients need not be unique. Numerically we check the requested tolerance.
// See Tibshirani et al. (2012), Sec. 3.1, and Yuan et al. (arXiv:2306.17369v2),
// Algorithm 1. This is the same sequential-strong-rule + full-gradient KKT loop
// the wide path (ssnal_solve_path_wide) already runs for the lasso, refactored
// behind a Policy so other penalties (group/genlasso) can plug in their own
// init_set / reduce / expand / violations / grow without touching the driver.
//
// The reduced solve reuses the EXISTING engine (ssnal_solve_one<Penalty>) on the
// reduced inputs -- the SSNAL inner solver is not reimplemented here.
//
// The Policy concept (see LassoSievePolicy):
//   int p() const;                                  // full feature dimension
//   std::vector<int> init_set(const std::vector<int>& prev_I,
//                             const VectorXd& g_prev,
//                             double lam_k, double lam_prev) const;
//   ReducedProblem reduce(const std::vector<int>& I) const;  // submatrix etc.
//   void expand(const std::vector<int>& I, const VectorXd& red_x,
//               VectorXd& beta_full) const;         // scatter into length-p beta
//   VectorXd initial_gradient() const;
//   VectorXd full_gradient(const VectorXd& beta_full, VectorXd* residual = nullptr) const;
//   double record_check(beta, residual, gradient, lambda, checks, j) const;
//   std::vector<int> violations(const VectorXd& g,
//                               const std::vector<char>& inI,
//                               double lam_k) const;
//   std::vector<int> grow(const std::vector<int>& I,
//                         const std::vector<int>& viol) const; // geometric cap
//   SsnalResult solve_reduced(const ReducedProblem& red, double lam,
//                             const VectorXd& x_warm, const VectorXd& y_warm,
//                             double sigma, int solver_code, double tol,
//                             int max_outer, int max_inner, double sigma_scale,
//                             double sigma_max) const;
// ---------------------------------------------------------------------------

struct PathResult {
  MatrixXd beta;          // p x nl
  VectorXd dev;           // original-scale residual sum of squares per lambda
  std::vector<int> iter;  // total AS-round inner iterations per lambda
  // Informational status of the LAST reduced solve. The original-problem KKT
  // remains authoritative; -1 means no reduced solver ran (empty working set).
  std::vector<int> solver_converged;
  std::vector<std::string> solver_termination_reason;
  int nfit = -1;          // lambdas actually solved; -1 => all
};

template <class Policy>
PathResult as_solve_path(const Policy& pol, const VectorXd& lambda,
                         double sigma_init, int solver_code, double tol,
                         int max_outer, int max_inner, double sigma_scale,
                         double sigma_max,
                         const Eigen::MatrixXd& warm_beta = Eigen::MatrixXd(),
                         PathStop stop = PathStop(),
                         const VectorXd* x_init = nullptr,
                         double lam_prev_init = -1.0,
                         GaussianChecks* checks = nullptr) {
  const int p = pol.p();
  const int nl = lambda.size();
  PathResult out;
  if (checks && !gaussian_reuse_enabled("SSNAL_GAUSS_CHECK_REUSE")) checks = nullptr;
  if (checks) checks->init(nl);
  FaceCache face_cache;        // factor over the path, by original predictor
  face_cache.min_ratio = 1e-6;
  const bool try_signed = checks && !x_init && !warm_beta.size() && solver_code == 0 &&
      max_outer == 200 && max_inner == 50 && sigma_init == 1 && sigma_scale == 1.5 &&
      sigma_max == 1e3 && pol.signed_eligible() && gaussian_reuse_enabled("SSNAL_GAUSS_SIGNED");
  int cooldown = 0;
  VectorXd residual;
  out.beta = MatrixXd::Zero(p, nl);
  out.dev = VectorXd::Zero(nl);
  out.iter.resize(nl);
  out.solver_converged.assign(nl, -1);
  out.solver_termination_reason.assign(nl, "empty_working_set");
  std::vector<char> seen(p, 0);

  // Optional external warm start: when warm_beta is p x nl, column j seeds the
  // per-lambda warm primal at the START of lambda_j (overriding the path-warm
  // carry) so init_set derives the working set from the gradient there. Empty
  // (0 cols) -> fully inert: behavior identical to the path-warm-only path.
  const bool use_warm = (warm_beta.cols() == nl && warm_beta.rows() == p);

  // Warm state carried across lambdas: working set, dual warm-start, sigma, and
  // the full gradient at the current solution (so init_set's strong rule and the
  // first violation check are seeded without a fresh O(n p) pass at x = 0).
  std::vector<int> I_prev;                 // empty: support at the first lambda
  VectorXd g_prev = pol.initial_gradient();   // = -A^T b at x = 0
  VectorXd y_warm = pol.zero_dual();
  double sigma = sigma_init;
  double lam_prev = lambda(0);

  VectorXd beta_full = VectorXd::Zero(p);
  // Optional start of the first lambda (length p) and the lambda it solved,
  // used when this path continues one solved by another method (the certified
  // coordinate-descent prefix of a sparse Gaussian path). Null
  // (the default) keeps the cold start unchanged.
  if (x_init && x_init->size() == p) {
    beta_full = *x_init;
    g_prev = pol.full_gradient(beta_full);
    if (lam_prev_init > 0.0) lam_prev = lam_prev_init;
  }

  for (int j = 0; j < nl; ++j) {

    DiagnosticPoint diagnostic_point(j);
    const double lam = lambda(j);

    // Externally supplied warm primal for this lambda overrides the path carry:
    // seed beta_full (so x_warm restricted to I is the warm primal) and the
    // gradient that init_set's strong rule reads from.
    if (use_warm) {
      beta_full = warm_beta.col(j);
      g_prev = pol.full_gradient(beta_full);
    }

    std::vector<int> I = pol.init_set(I_prev, g_prev, lam, lam_prev);
    std::vector<char> inI(p, 0);
    for (int i : I) inI[i] = 1;

    int total_iter = 0;
    VectorXd g_full;              // assigned by every full recheck

    const bool attempt = try_signed && j > 0 && lam > 0 && lam < lam_prev &&
                         cooldown == 0 && checks->passed(j-1, tol);
    bool signed_accepted = false;
    if (cooldown) --cooldown;
    while (true) {

      diag_work(Work::sieve_rounds); diag_algorithm(Algorithm::adaptive_sieving);
      // (a) reduce + (b) solve the reduced problem with the existing engine,
      // warm-started from the current beta restricted to I and the carried dual.
      typename Policy::ReducedProblem red = pol.reduce(I);
      if (attempt && !total_iter && !I.empty() && I.size() <= 1024) {
        VectorXd reduced;
        diag_algorithm(Algorithm::signed_newton);
        // Solve at the new lambda from the preceding solution. Only the
        // certificate on the full design can accept the result, and a failure
        // leaves the warm start unchanged.
        const int w = (int)I.size();
        FaceRows rows;
        rows.p = w;
        rows.coord = VectorXd::Constant(w, lam);
        rows.id = &I;
        VectorXd start(w), grad0(w);
        for (int c = 0; c < w; ++c) { start(c) = beta_full(I[c]); grad0(c) = g_prev(I[c]); }
        FaceOptions opt;
        opt.max_systems = 50;
        opt.max_components = pol.n_ - 1;
        opt.refine = 0;
        opt.grad0 = &grad0;
        FaceResult face;
        const long built = face_cache.built, repaired = face_cache.repaired;
        const bool solved = face_solve(FaceGram(red.GII, red.AtbI), rows, face_cache, start, opt, face);
        total_iter += face.systems;
        diag_work(Work::signed_newton_steps, face.systems);
        diag_work(Work::signed_factor_reused, face_cache.repaired - repaired);
        diag_work(Work::signed_factor_built, face_cache.built - built);
        if (solved) {
          reduced = std::move(face.x);
          VectorXd proposal(p);
          pol.expand(I, reduced, proposal);
          g_full = pol.full_gradient(proposal, &residual);
          out.dev(j) = pol.record_check(proposal, residual, g_full, lam, *checks, j);
          if (checks->passed(j, tol) && pol.violations(g_full, inI, lam).empty()) {
            beta_full.swap(proposal);
            y_warm = residual;
            out.solver_converged[j] = 1;
            out.solver_termination_reason[j] = "converged";
            signed_accepted = true;
            diag_work(Work::signed_newton_accepted);
            break;
          }
        }
        diag_work(Work::signed_newton_rejected);
        face_cache.reset();
        cooldown = 2;
      }
      VectorXd x_warm(static_cast<int>(I.size()));
      for (int c = 0; c < (int)I.size(); ++c) x_warm(c) = beta_full(I[c]);

      if (I.empty()) {
        beta_full.setZero();    // empty model (e.g. lambda_max)
      } else {
        SsnalResult r = pol.solve_reduced(red, lam, x_warm, y_warm, sigma,
                                          solver_code, tol, max_outer, max_inner,
                                          sigma_scale, sigma_max);
        total_iter += r.iter;
        out.solver_converged[j] = r.converged ? 1 : 0;
        out.solver_termination_reason[j] = r.converged ? "converged" :
            (r.iter >= max_outer ? "iteration_limit" : "certificate_not_reached");
        // (c) expand: scatter reduced primal into length-p beta (zeros off I).
        pol.expand(I, r.x, beta_full);
        y_warm = r.y;
        sigma = std::max(r.sigma, 1.0);
      }

      // (d) full-problem KKT gradient + violators outside I.
      g_full = pol.full_gradient(beta_full, checks ? &residual : nullptr);
      std::vector<int> viol = pol.violations(g_full, inI, lam);

      // (e) clean -> done; else grow I (geometric cap) and re-solve.
      if (viol.empty()) break;
      std::vector<int> add = pol.grow(I, viol);
      for (int i : add) { if (!inI[i]) { inI[i] = 1; I.push_back(i); } }
    }

    out.beta.col(j) = beta_full;
    if (!signed_accepted) {
      out.dev(j) = checks ? pol.record_check(beta_full, residual, g_full, lam, *checks, j)
                          : pol.deviance(beta_full);
    }
    out.iter[j] = total_iter;

    int df = 0;
    for (int i = 0; i < p; ++i)
      if (beta_full(i) != 0.0) { ++df; seen[i] = 1; }
    int ever_active = 0;
    for (int i = 0; i < p; ++i) ever_active += seen[i];
    if (stop.should_stop(df, ever_active, out.dev(j))) {
      out.nfit = j + 1;
      break;
    }

    // Carry warm state to the next lambda.
    I_prev = I;
    g_prev = g_full;
    lam_prev = lam;
  }
  return out;
}

// ---------------------------------------------------------------------------
// Lasso instantiation. Reuses LassoPenalty + the wide-path mechanics:
//   * init_set    = {previous support} U {strong-rule seed |g| > 2*lam-lam_prev},
//                   capped to K = max(2*support, 50) by |g| score (celer-style).
//   * reduce      = submatrix A[:,I] and the small Gram A_I^T A_I built on the fly
//                   (the wide path's GWW), so no p x p Gram is needed.
//   * solve_reduced = ssnal_solve_one<LassoPenalty> on (A_I, b) with the Gram.
//   * violations  = j not in I with |g_j| > lam*(1+1e-9)  (wide-path vthr).
//   * grow        = worst violators, batch capped at |I| (geometric doubling).
// ---------------------------------------------------------------------------
// The design stays fixed over a Gaussian path. Store one principal
// submatrix, indexed by original predictor, including zero coefficients
// retained by the strong rule. Each fit (including each fold) owns its copy.
struct SieveGram {
  MatrixXd G;
  std::vector<int> slot;
  bool enabled = gaussian_reuse_enabled("SSNAL_GAUSS_COV_REUSE");
  const char* check_flag = std::getenv("SSNAL_GAUSS_COV_CHECK");
  bool check = check_flag && check_flag[0] == '1';

  void form(const MatrixXd& X, const std::vector<int>& I, int p, MatrixXd& out) {
    const int w = I.size();
    if (!enabled || w < 16 || X.rows() < 64 || w > 2048) {
      out.noalias() = X.transpose() * X;
      return;
    }
    if (slot.empty()) slot.assign(p, -1);
    std::vector<int> old(w), add;
    for (int i = 0; i < w; ++i) {
      old[i] = slot[I[i]];
      if (old[i] < 0) add.push_back(i);
    }
    // A fresh symmetric product uses w(w+1)/2 dot products. Completing k
    // columns uses kw, plus the gather. Leave a margin for the latter.
    if (3 * (int)add.size() > w) {
      out = design_gram(X);
    } else {
      out.resize(w, w);
      for (int j = 0; j < w; ++j) if (old[j] >= 0)
        for (int i = 0; i < w; ++i) if (old[i] >= 0)
          out(i, j) = G(old[i], old[j]);
      if (!add.empty()) {
        const MatrixXd cross = X.transpose() * design_subset(X, add);
        for (int k = 0; k < (int)add.size(); ++k) {
          out.col(add[k]) = cross.col(k);
          out.row(add[k]) = cross.col(k).transpose();
        }
      }
      if (check && !out.isApprox(design_gram(X), 1e-11))
        throw std::logic_error("Gaussian working-set Gram differs from fresh product");
    }
    std::fill(slot.begin(), slot.end(), -1);
    for (int j = 0; j < w; ++j) slot[I[j]] = j;
    G = out;
  }
};

// Store: how the full design is held. By default the policy owns a copy
// (Store = Design); Store = DenseDesignMap reads a dense design in place from
// memory the caller keeps alive for the policy's lifetime, with the
// reduced problems still MatrixXd.
template <typename Design, typename Store = Design>
struct LassoSievePolicyT {
  Store A;                // owned (copied once) so references can't dangle, or a map
  VectorXd b;
  VectorXd Atb;             // A^T b, formed once
  double bb;                // ||b||^2
  int n_, p_;
  // Storage for the engine's copy of the active columns, kept across the
  // rounds and lambdas of the path (work_buffer.h).
  mutable WorkMatrix aj_work;
  mutable SieveGram covariance;
  bool use_aj_work = work_buffer_enabled();

  LassoSievePolicyT(const Store& A_, const VectorXd& b_)
      : A(A_), b(b_), Atb(A_.transpose() * b_), bb(b_.squaredNorm()),
        n_(A_.rows()), p_(A_.cols()) {}

  struct ReducedProblem {
    Design AI;            // n x |I| submatrix or sparse column view
    MatrixXd GII;           // |I| x |I| Gram A_I^T A_I
    VectorXd AtbI;          // A_I^T b
  };

  int p() const { return p_; }
  VectorXd zero_dual() const { return VectorXd::Zero(n_); }

  double deviance(const VectorXd& beta_full) const {
    VectorXd resid = A * beta_full - b;
    return n_ * resid.squaredNorm();
  }

  bool signed_eligible() const {
    return std::is_same<Design, MatrixXd>::value && n_ >= 64 && p_ > 2*n_;
  }
  VectorXd initial_gradient() const { return -Atb; }

  // Only the forward product can be restricted to nonzero columns.
  // The transpose product always checks every predictor.
  VectorXd full_gradient(const VectorXd& beta_full, VectorXd* r = nullptr) const {
    VectorXd residual = design_support_product(A, beta_full) - b;
    VectorXd g = A.transpose() * residual;
    if (r) *r = std::move(residual);
    return g;
  }

  double record_check(const VectorXd& beta, const VectorXd& r, const VectorXd& g,
                      double lam, GaussianChecks& checks, int j) const {
    const double rss = r.squaredNorm();
    checks.kkt(j) = LassoPenalty{}.kkt_residual_rnorm(beta, g, std::sqrt(rss), lam);
    checks.gap(j) = lasso_duality_gap_rss(beta, rss, g, lam, VectorXd()).relative;
    return n_ * rss;
  }

  // {previous support} U strong-rule seed, capped to K by |g| (matches the wide
  // path). prev_I is the realized working set from the last lambda; its nonzero
  // entries are the support (zeros inside I are dropped via the support test on
  // g_prev's companion -- here we re-derive support from the prior beta column by
  // intersecting prev_I with the strong rule is unnecessary: we seed support from
  // |g| as well, and the violator recheck makes the result exact regardless).
  std::vector<int> init_set(const std::vector<int>& prev_I,
                            const VectorXd& g_prev, double lam_k,
                            double lam_prev) const {
    std::vector<char> inW(p_, 0);
    int support = 0;
    // Previous nonzero support: any prior working-set column whose gradient is at
    // (or above) lam_prev is on the L1 sphere => was active. This re-derives the
    // support without carrying the prior beta, matching the wide path's "ever
    // active" seed semantics. Use a slack so near-active columns are retained.
    const double act_thr = lam_prev * (1.0 - 1e-7);
    for (int i : prev_I)
      if (std::abs(g_prev(i)) >= act_thr) { inW[i] = 1; ++support; }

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

  ReducedProblem reduce(const std::vector<int>& I) const {
    const int w = static_cast<int>(I.size());
    ReducedProblem r;
    r.AI = design_subset(A, I);
    r.AtbI.resize(w);
    for (int c = 0; c < w; ++c) r.AtbI(c) = Atb(I[c]);
    if constexpr (std::is_same<Design, MatrixXd>::value)
      covariance.form(r.AI, I, p_, r.GII);
    else r.GII = design_gram(r.AI);     // O(n w^2), w small
    return r;
  }

  SsnalResult solve_reduced(const ReducedProblem& red, double lam,
                            const VectorXd& x_warm, const VectorXd& y_warm,
                            double sigma, int /*solver_code*/, double tol,
                            int max_outer, int max_inner, double sigma_scale,
                            double sigma_max) const {
    // Direct Newton (code 1) with the on-the-fly Gram, exactly as the wide path.
    return ssnal_solve_one<LassoPenalty>(red.AI, b, lam, x_warm, y_warm, sigma,
        1 /* direct */, tol, max_outer, max_inner, sigma_scale, sigma_max,
        &red.GII, &red.AtbI, bb, nullptr, LassoPenalty{},
        use_aj_work ? &aj_work : nullptr);
  }

  void expand(const std::vector<int>& I, const VectorXd& red_x,
              VectorXd& beta_full) const {
    beta_full.setZero();
    for (int c = 0; c < (int)I.size(); ++c) beta_full(I[c]) = red_x(c);
  }

  // KKT violators j not in I with |g_j| > lam*(1+1e-9), returned ranked
  // worst-first (by |g_j|) so grow()'s geometric truncation keeps the worst --
  // matching the wide path's nth_element pre-ranking.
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

  // Add the worst violators (viol is pre-ranked worst-first), batch capped at the
  // current |I| (geometric doubling -- |I| at most doubles per round, so the AS
  // loop terminates in <= p rounds; the recheck re-admits any still-violating
  // column dropped by the cap on the next round, so the result stays exact).
  std::vector<int> grow(const std::vector<int>& I,
                        const std::vector<int>& viol_in) const {
    std::vector<int> viol = viol_in;
    const int cap = std::max((int)I.size(), 1);
    if ((int)viol.size() > cap) viol.resize(cap);
    return viol;
  }
};

using LassoSievePolicy = LassoSievePolicyT<MatrixXd>;
using LassoSievePolicyMap = LassoSievePolicyT<MatrixXd, DenseDesignMap>;

}  // namespace sparsenal

#endif  // SPARSENAL_ADAPTIVE_SIEVING_H
