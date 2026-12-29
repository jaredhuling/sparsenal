#ifndef SPARSENAL_GROUPFUSED_TWIN_H
#define SPARSENAL_GROUPFUSED_TWIN_H
// Group fused TWIN denoising (generalized TWIN with singleton groups):
//   1/2 ||y - beta||^2 + lambda sum_g w_g rho(||(D beta)_g||; tau),
// rho the twin.a or twin.b shape (penalty_twin.h), raw scale, tau in the
// units of D beta.
//
// Majorize-minimize (research note, October 2026). Each stage majorizes
// rho(||u_g||) group by group at the current u0 = (D beta0)_g, t0 = ||u0||,
// n0 = u0 / t0:
//   t0 <= tau: the tangent line rho(t0) + rho'(t0)(||u|| - t0). rho is concave
//     and increasing up to its peak at tau and decreasing past its mountain,
//     so a tangent with nonnegative slope lies above rho everywhere (at t0 = 0
//     the slope is rho'(0+) = 2 / tau).
//   t0 > tau: the sharp quadratic rho(t0) + rho'(t0) n0'(u - u0)
//     + kappa_g / 2 ||u - u0||^2 (kappa_sharp below). Because rho'(t0) <= 0,
//     the worst direction for a given ||u|| is along n0, so the scalar bound
//     on t = ||u|| suffices.
// Each stage is therefore the group fused lasso with group weights
// w_g rho'(t0) on the first kind of group and the quadratic
//   sum_g qgrp_g / 2 ||(D beta)_g - v_g||^2, qgrp_g = lambda kappa_g w_g,
//   v_g = (t0 - rho'(t0) / kappa_g) n0,
// on the second, which the coefficient-space route
// (ssnal_groupfused_beta_path) solves with crow = qgrp o v. The single
// curvature-corrected majorizer with kappa = sup rho'' (1/tau^2 for twin.a,
// 2/tau^2 for twin.b) is also valid on every group, but kappa exceeds the true
// curvature wherever rho is flat or concave, so each stage moves large jumps by
// about 1 / (1 + lambda kappa w) of the remaining distance; the per-group
// majorizer needs about half the stages (October 2026 development study: 1.7
// to 2.7 times faster at p = 3000, with oracle mean squared error comparable
// on grid and k-nearest-neighbor graphs). The two reach different stationary
// points, and the per-group majorizer defines the estimator.
//
// Stages are solved inexactly, at a tolerance proportional to the current
// certificate and capped at 1e-4, warm started from the previous stage's
// coefficients, dual and sigma. A stage that raises the objective is re-solved
// more tightly, so every accepted stage decreases it; lambda is warm started
// down the path from the fused head, and the estimator is the certified
// stationary point this path reaches (the prototype study found the path
// solution a sounder estimator on graphs than the lowest objective among
// several starts).
//
// Certificate: beta is stationary when z satisfies beta - y + D'z = 0 and z_g
// is in lambda w_g d rho(||.||) at (D beta)_g. The dual is z = qrow o (D beta
// - v) + s, s the stage dual, which satisfies the first condition by stage
// stationarity. The second is checked in proximal form at the step
// tc = min(1, tau^2 / (4 lambda max w)), where the proximal subproblem is
// strongly convex: (D beta)_g = prox_{tc lambda w_g rho}((D beta)_g + tc z_g).
#include "ssnal_engine_groupfused.h"
#include "penalty_twin.h"
#include "path_stop.h"
#include "twin_sequence.h"
#include <cstdlib>
#include <string>
#include <memory>
#include <limits>
#include <vector>

namespace sparsenal {

struct GfTwinPathResult {
  MatrixXd beta, dual;
  VectorXd kkt, objective;
  std::vector<int> stages;
  int nfit = 0;
};

// twin_kappa_sharp (the sharp quadratic majorizer curvature, the closed-form
// supremum of twin_kappa_majorant) is in penalty_twin.h.

inline GfTwinPathResult groupfused_twin_path(
    const VectorXd& y, const Eigen::SparseMatrix<double>& D, const VectorXi& dgroups,
    const VectorXd& w, const VectorXd& lambda, int variant, double tau, double tol,
    int max_stage, PathStop* stop = nullptr) {
  const int p = (int)D.cols(), m = (int)D.rows(), nl = (int)lambda.size();
  const Eigen::SparseMatrix<double> Dt = D.transpose();
  GfGroups G0 = gf_make_groups(dgroups, w);
  const int ng = G0.ng;
  GfBetaBlocks B = gf_beta_blocks(Dt, G0);
  if (B.work > 4e6)
    Rcpp::stop("group fused TWIN: the groups of D are too large for the coefficient-space route");
  const TwinPenalty pen{variant, tau};
  const double kappa = variant == 0 ? 1.0 / (tau * tau) : 2.0 / (tau * tau);
  const MatrixXd Adummy = MatrixXd::Zero(1, 1);
  auto kappa_sharp = [&](double t0) { return twin_kappa_sharp(pen, tau, kappa, t0); };

  auto norms = [&](const VectorXd& u) {
    VectorXd t(ng);
    for (int g = 0; g < ng; ++g) {
      double s2 = 0.0;
      for (int i : G0.groups[g]) s2 += u(i) * u(i);
      t(g) = std::sqrt(s2);
    }
    return t;
  };
  auto objective = [&](const VectorXd& beta, const VectorXd& t, double lam) {
    double pen_val = 0.0;
    for (int g = 0; g < ng; ++g) pen_val += w(g) * pen.rho(t(g));
    return 0.5 * (y - beta).squaredNorm() + lam * pen_val;
  };
  auto certificate = [&](const VectorXd& beta, const VectorXd& u, const VectorXd& z, double lam) {
    const double inf = std::numeric_limits<double>::infinity();
    if (!beta.allFinite() || !z.allFinite()) return inf;
    const double stat = (beta - y + Dt * z).norm();
    const double tc = std::min(1.0, tau * tau / (4.0 * lam * w.maxCoeff()));
    double normal2 = 0.0;
    for (int g = 0; g < ng; ++g) {
      double q2 = 0.0;
      for (int i : G0.groups[g]) { const double q = u(i) + tc * z(i); q2 += q * q; }
      const double nq = std::sqrt(q2);
      const double r = nq > 0.0 ? std::abs(pen.prox_scalar(nq, tc * lam * w(g))) : 0.0;
      const double sc = nq > 0.0 ? r / nq : 0.0;
      for (int i : G0.groups[g]) {
        const double d = (u(i) - sc * (u(i) + tc * z(i))) / tc;
        normal2 += d * d;
      }
    }
    return std::max(stat, std::sqrt(normal2)) / (1.0 + beta.norm() + (beta - y).norm());
  };

  GfTwinPathResult out;
  out.beta = MatrixXd::Zero(p, nl); out.dual = MatrixXd::Zero(m, nl);
  out.kkt = VectorXd::Constant(nl, std::numeric_limits<double>::infinity());
  out.objective = out.kkt; out.stages.assign(nl, 0);
  VectorXd beta = VectorXd::Zero(p), s = VectorXd::Zero(m), z = VectorXd::Zero(m);
  std::vector<char> ever(p, 0);
  // First or second differences of a sequence, one row per group: Newton's method
  // on the objective itself (twin_sequence.h), from the solution at the previous
  // lambda. The stages below continue from its result when the certificate does
  // not pass. SSNAL_TWIN_SEQUENCE=0 is the off switch.
  const char* sq = std::getenv("SSNAL_TWIN_SEQUENCE");
  SequenceRows rows;
  VectorXd row_w;
  if (ng == m && !(sq && std::string(sq) == "0")) {
    rows = sequence_detect(D);
    if (rows.ok) { row_w.resize(m); for (int i = 0; i < m; ++i) row_w(i) = w(dgroups(i)); }
  }
  std::unique_ptr<TwinSequence> sequence;
  if (rows.ok) sequence.reset(new TwinSequence(rows, y, row_w, pen));
  int j = 0;
  for (j = 0; j < nl; ++j) {
    DiagnosticPoint diagnostic_point(j);
    const double lam = lambda(j);
    VectorXd L(1); L(0) = lam;
    double F = objective(beta, norms(D * beta), lam), cert = std::numeric_limits<double>::infinity();
    VectorXd beta_stage = beta;          // the last stage solution, which z certifies
    double F_stage = F;
    // Stage solves are inexact, at a tolerance proportional to the current
    // certificate (capped at 1e-4, and the cap shrinks with the factor below),
    // so early stages, whose linearization point
    // is still moving, cost few Newton steps. A stage that leaves F unchanged
    // without certifying, or that raises F, is a fixed point the inner
    // tolerance cannot resolve; the proportionality factor is then cut 1e3-fold.
    double shrink = 0.1, sig = 1.0;
    int q = 0;
    if (sequence) {
      const long before = sequence->steps;
      const bool found = sequence->solve(lam);
      diag_work(Work::newton_inner, sequence->steps - before);
      const VectorXd at = sequence->beta(), u = sequence->differences(m);
      const double Fn = objective(at, norms(u), lam);
      if (at.allFinite() && Fn <= F + 1e-9 * (1.0 + std::abs(F))) {
        diag_algorithm(Algorithm::twin_sequence);
        const VectorXd d = sequence->dual(m);
        beta = at; F = Fn; s = d; z = d; cert = certificate(at, u, d, lam);
        beta_stage = beta; F_stage = F;
      }
      if (!found || !(cert <= tol)) sequence->set(beta);
    }
    for (q = 0; q < max_stage && !(cert <= tol); ++q) {
      diag_work(Work::lla_stages); diag_algorithm(Algorithm::lla);
      const double stage_tol = std::max(1e-13, std::min(1e-3 * shrink, shrink * cert));
      const VectorXd u0 = D * beta;
      const VectorXd t0 = norms(u0);
      VectorXd a(ng), crow(m), qgrp(ng);
      for (int g = 0; g < ng; ++g) {
        if (t0(g) <= tau) {                     // the tangent line majorizes rho
          a(g) = t0(g) > 0.0 ? pen.rho_prime(t0(g)) : 2.0 / tau;
          qgrp(g) = 0.0;
          for (int i : G0.groups[g]) crow(i) = 0.0;
        } else {                                // the sharpest quadratic majorizer
          const double kg = kappa_sharp(t0(g)), dg = pen.rho_prime(t0(g));
          a(g) = 0.0;
          qgrp(g) = lam * kg * w(g);
          for (int i : G0.groups[g])            // qgrp o v, v = (t0 - rho'(t0)/kg) n0
            crow(i) = qgrp(g) * (t0(g) - dg / kg) * u0(i) / t0(g);
        }
      }
      VectorXd ws(ng);
      for (int g = 0; g < ng; ++g) ws(g) = w(g) * a(g);
      const GfGroups Gs = gf_make_groups(dgroups, ws);
      double sig_try = sig;                    // sigma carried from the previous stage
      GroupfusedResult r = ssnal_groupfused_beta_path(Adummy, y, D, Dt, Gs, B, L, stage_tol,
          300, 50, true, &beta, &s, nullptr, nullptr, &qgrp, &crow, &sig_try)[0];
      const VectorXd u = D * r.beta;
      const VectorXd t = norms(u);
      const double Fn = objective(r.beta, t, lam);
      const double allow = 1e-9 * (1.0 + std::abs(F));
      if (Fn > F + allow && stage_tol > 1e-13) {   // the stage raised F: re-solve
        shrink *= 1e-3; sig = 1.0;                  // tighter, from the default sigma
        continue;
      }
      if (std::abs(F - Fn) <= allow && stage_tol > 1e-13) shrink *= 1e-3;
      beta = r.beta; s = r.z2; F = Fn; sig = sig_try;
      VectorXd qrow(m);
      for (int g = 0; g < ng; ++g) for (int i : G0.groups[g]) qrow(i) = qgrp(g);
      z = qrow.cwiseProduct(u) - crow + s;
      cert = certificate(beta, u, z, lam);
      beta_stage = beta; F_stage = F;
      if (cert <= tol) { ++q; break; }
    }
    beta = beta_stage; F = F_stage;
    if (sequence && q > 0) sequence->set(beta);
    out.beta.col(j) = beta; out.dual.col(j) = z; out.kkt(j) = cert;
    out.objective(j) = F; out.stages[j] = std::min(q, max_stage);
    if (stop) {
      int df = 0, ever_active = 0;
      for (int i = 0; i < p; ++i) if (beta(i) != 0.0) { ++df; ever[i] = 1; }
      for (char e : ever) ever_active += e;
      if (stop->should_stop(df, ever_active, (beta - y).squaredNorm(), cert <= tol)) { ++j; break; }
    }
  }
  out.nfit = std::min(j, nl);
  return out;
}

// One majorize-minimize stage at beta0 (the majorant of the header built at
// beta0, solved by the coefficient-space route to `tol`, warm started from
// beta0 and the stage dual s0): the exact minimizer of the convex majorant
// for the local-gap refinement (R/nonconvex-gen-gap.R). Returns the
// stage solution and its analysis dual z = qrow o (D beta - v) + s.
struct GfTwinStage { VectorXd beta, z; double kkt_stage = 0.0; };
inline GfTwinStage groupfused_twin_stage(
    const VectorXd& y, const Eigen::SparseMatrix<double>& D, const VectorXi& dgroups,
    const VectorXd& w, double lam, int variant, double tau, const VectorXd& beta0,
    const VectorXd& s0, double tol) {
  const int m = (int)D.rows();
  const Eigen::SparseMatrix<double> Dt = D.transpose();
  GfGroups G0 = gf_make_groups(dgroups, w);
  const int ng = G0.ng;
  GfBetaBlocks B = gf_beta_blocks(Dt, G0);
  if (B.work > 4e6)
    Rcpp::stop("group fused TWIN: the groups of D are too large for the coefficient-space route");
  const TwinPenalty pen{variant, tau};
  const double kappa = variant == 0 ? 1.0 / (tau * tau) : 2.0 / (tau * tau);
  const VectorXd u0 = D * beta0;
  VectorXd a(ng), crow(m), qgrp(ng), t0(ng);
  for (int g = 0; g < ng; ++g) {
    double s2 = 0.0;
    for (int i : G0.groups[g]) s2 += u0(i) * u0(i);
    t0(g) = std::sqrt(s2);
    if (t0(g) <= tau) {
      a(g) = t0(g) > 0.0 ? pen.rho_prime(t0(g)) : 2.0 / tau;
      qgrp(g) = 0.0;
      for (int i : G0.groups[g]) crow(i) = 0.0;
    } else {
      const double kg = twin_kappa_sharp(pen, tau, kappa, t0(g)), dg = pen.rho_prime(t0(g));
      a(g) = 0.0; qgrp(g) = lam * kg * w(g);
      for (int i : G0.groups[g]) crow(i) = qgrp(g) * (t0(g) - dg / kg) * u0(i) / t0(g);
    }
  }
  VectorXd ws(ng);
  for (int g = 0; g < ng; ++g) ws(g) = w(g) * a(g);
  const GfGroups Gs = gf_make_groups(dgroups, ws);
  const MatrixXd Adummy = MatrixXd::Zero(1, 1);
  VectorXd L(1); L(0) = lam;
  double sig = 1.0;
  VectorXd b0 = beta0, z0 = s0.size() == m ? s0 : VectorXd(VectorXd::Zero(m));
  GroupfusedResult r = ssnal_groupfused_beta_path(Adummy, y, D, Dt, Gs, B, L, tol,
      300, 50, true, &b0, &z0, nullptr, nullptr, &qgrp, &crow, &sig)[0];
  GfTwinStage out;
  out.beta = r.beta; out.kkt_stage = r.kkt;
  const VectorXd u = D * r.beta;
  VectorXd qrow(m);
  for (int g = 0; g < ng; ++g) for (int i : G0.groups[g]) qrow(i) = qgrp(g);
  out.z = qrow.cwiseProduct(u) - crow + r.z2;
  return out;
}

}  // namespace sparsenal
#endif
