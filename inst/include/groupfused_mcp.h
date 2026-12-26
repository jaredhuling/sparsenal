#ifndef SPARSENAL_GROUPFUSED_MCP_H
#define SPARSENAL_GROUPFUSED_MCP_H
// Group fused MCP (Gaussian, raw scale), the group analogue of genMCP:
//   1/2 ||A beta - b||^2 + sum_g rho_g(||(D beta)_g||),
//   rho_g(t) = c MCP(t; lambda w_g / c, gamma)
//            = lambda w_g t - c t^2 / (2 gamma)   for t <= gamma lambda w_g / c,
//              gamma lambda^2 w_g^2 / (2 c)        beyond,
// with c the mean curvature of the loss per coefficient, genMCP's loss_scale
// (genmcp_lla.h): c = ||A||_F^2 / p with a design, and the mean observation
// weight (1 without weights) for denoising. The slope at zero is lambda w_g
// (so lambda_max is the group fused lasso's), and gamma is the ratio of loss
// curvature to penalty concavity. Before November 2026 c was nrow(A), and p
// for denoising, which put the denoising knot at gamma lambda w_g / p.
//
// LLA: rho_g(t) <= rho_g(t0) + rho_g'(t0)(t - t0), so each stage is the group
// fused lasso with group weights w_g omega_g, omega_g = max(0, 1 - c t0 /
// (gamma lambda w_g)), solved by the group fused engines on the routes of
// ssnal_groupfused_path (coefficient-space ALM for denoising and wide fits
// with rank-deficient D, z-form for tall fits and full-rank denoising, y-form
// otherwise), warm-started across stages. Direct second-order methods on MCP of
// graph differences meet indefinite faces (the summed concavity of the edges
// of a cut exceeds the loss curvature; genMCP, October 2026), so the stages
// stay convex. As in genmcp_lla.h: a warm attempt and, if it does not certify,
// a cold one, each with the first min(max_lla, 30) stages; the preferred
// attempt is finished; a stage that raises the objective is re-solved once
// more tightly. For tall selection designs an active-set correction
// is available before rejecting the stage.
//
// Certificate (the group analogue of genmcp_original_certificate): with the
// stage dual z (||z_g|| <= lambda w_g omega_g), stationarity
// grad + D'z = 0, feasibility ||z_g|| <= lambda w_g, and
// (D beta)_g = prox_{tau rho_g}((D beta)_g + tau z_g) at tau = min(1, gamma/(2c)),
// where the prox subproblem is strongly convex, so the last condition is
// z_g in the subdifferential of rho_g.
#include "ssnal_engine_groupfused.h"
#include "groupfused_face.h"
#include "overlap_face.h"
#include "path_stop.h"
#include <cstdlib>
#include <functional>
#include <limits>
#include <vector>

namespace sparsenal {

inline bool gfmcp_finish_tight() {
  const char* e = std::getenv("SSNAL_GFMCP_FINISH");
  return !(e && e[0] == '0');
}

inline bool gfmcp_tighten_on_objective() {
  const char* e = std::getenv("SSNAL_GFMCP_TIGHTEN");
  return e && e[0] == 'o';
}

inline double gfmcp_value(double t, double mu, double gamma, double n) {
  return t <= gamma * mu / n ? mu * t - n * t * t / (2.0 * gamma) : 0.5 * gamma * mu * mu / n;
}

struct GfMcpPathResult {
  MatrixXd beta, dual;
  VectorXd kkt, objective;
  std::vector<int> stages, cold;
  int nfit = 0;
};

// The solution of a stage in closed form, from lambda and the group weights.
using GfStage = std::function<GroupfusedResult(double, const VectorXd&)>;

inline GfMcpPathResult groupfused_mcp_lla_path(
    const MatrixXd& A, const VectorXd& b, const Eigen::SparseMatrix<double>& D,
    const VectorXi& dgroups, const VectorXd& w, const VectorXd& lambda, double gamma,
    double tol, int max_lla, int max_outer, int max_inner, bool is_identity,
    bool rank_deficient, PathStop* stop = nullptr,
    const VectorXd* obs_w = nullptr,        // denoising weights: 1/2 sum w (beta - b)^2
    const GfStage& closed_form = GfStage()) {
  const int p = is_identity ? (int)D.cols() : (int)A.cols();
  const int m = (int)D.rows(), nl = (int)lambda.size();
  // c of the header comment (named ns, the n it replaced).
  double ns = is_identity ? (obs_w ? obs_w->mean() : 1.0)
                          : A.squaredNorm() / (double)A.cols();
  if (!std::isfinite(ns) || !(ns > 0.0)) ns = 1.0;
  const bool wide = !is_identity && A.rows() < A.cols();
  const Eigen::SparseMatrix<double> Dt = D.transpose();
  const GfGroups G0 = gf_make_groups(dgroups, w);
  const int ng = G0.ng;

  // Route, as ssnal_groupfused_path.
  const int beta_sw = gf_beta_switch();
  bool beta_route = (is_identity || (wide && p <= 3000)) &&
                    (beta_sw == 1 || (beta_sw == -1 && rank_deficient));
  GfBetaBlocks B;
  if (beta_route) {
    B = gf_beta_blocks(Dt, G0);
    beta_route = B.work <= 4e6;
  }
  MatrixXd XtX, AAt;
  if (!is_identity && (!wide || beta_route)) XtX.noalias() = A.transpose() * A;
  // Only the penalty weights change across local linear approximations.
  VectorXd Xtb;
  if (!is_identity && !wide) Xtb.noalias() = A.transpose() * b;
  GfGroups stage_groups = G0;
  // H0 factors shared by every LLA stage and lambda of the tall z-form.
  GfH0Cache h0cache(&XtX, 1.0);   // the stages start at sigma0 = 1
  GfH0Cache* h0c = chol_carry_enabled() ? &h0cache : nullptr;
  const bool wid = is_identity && obs_w != nullptr;
  if (wide && !beta_route) AAt.noalias() = A * A.transpose();
  const double inner_tol = std::min(1e-8, std::max(1e-11, 0.1 * tol));

  // Dense designs on graphs: each stage by the active-set solver. Its fused
  // contrasts are exactly zero, so the finishing solve below is not needed.
  std::unique_ptr<GfFaceSolver> face;
  std::unique_ptr<OverlapFaceSolver> over;             // overlapping groups of coefficients
  if (!is_identity) over.reset(new OverlapFaceSolver(A, b, D));
  if (!is_identity && !over->usable) face.reset(new GfFaceSolver(A, b, D));
  bool face_stage = false;

  auto solve_stage = [&](double lam, const VectorXd& weff, const VectorXd& x,
                         const VectorXd& z, double itol) -> GroupfusedResult {
    stage_groups.w = weff;
    const GfGroups& G = stage_groups;
    face_stage = false;
    if (closed_form) { face_stage = true; return closed_form(lam, weff); }
    if (over && over->usable) {
      GroupfusedResult r;
      over->start(x, z, G, 1e-8 * (1 + x.cwiseAbs().maxCoeff()));
      if (over->solve(lam, G, itol, r)) { face_stage = true; return r; }
    }
    if (face && face->usable) {
      GroupfusedResult r;
      if (x.isZero(0.0)) face->state = GfFaceState();     // cold start
      if (face->solve(lam, G, itol, r)) { face_stage = true; return r; }
    }
    if (beta_route) {
      VectorXd L(1); L(0) = lam;
      GroupfusedResult r = ssnal_groupfused_beta_path(A, b, D, Dt, G, B, L, itol, max_outer,
          std::min(max_inner, 50), is_identity, &x, &z, is_identity ? nullptr : &XtX, obs_w)[0];
      // As in ssnal_groupfused_path: a stalled coefficient-space stage is
      // re-solved by the z-form from its iterate (denoising) and the more
      // stationary point kept.
      if (is_identity && r.kkt > itol) {
        GroupfusedResult rz = ssnal_groupfused_one_zform(A, b, D, G, lam, r.beta, r.z2, 1.0, itol,
            max_outer, max_inner, nullptr, &Dt, true, nullptr, nullptr, obs_w);
        if (rz.kkt < r.kkt) r = rz;
      }
      return r;
    }
    if (is_identity)
      return ssnal_groupfused_one_zform(A, b, D, G, lam, x, z, 1.0, itol, max_outer,
                                        max_inner, nullptr, &Dt, true, nullptr, nullptr, obs_w);
    if (!wide)
      return ssnal_groupfused_one_zform(A, b, D, G, lam, x, z, 1.0, itol, max_outer,
                                        max_inner, &XtX, &Dt, false, nullptr, &Xtb,
                                        nullptr, false, false, nullptr, /*allow_selection=*/true,
                                        h0c);
    // The wide y-form re-zeros its dual between solves (see ssnal_groupfused_path).
    return ssnal_groupfused_one(A, b, D, G, lam, x, VectorXd::Zero(m), 1.0, itol,
                                max_outer, max_inner, &AAt, &Dt);
  };
  auto loss_grad = [&](const VectorXd& beta, VectorXd& grad) {
    if (wid) {
      const VectorXd r = beta - b; grad = obs_w->cwiseProduct(r);
      return 0.5 * r.dot(grad);
    }
    if (is_identity) { grad = beta - b; return 0.5 * grad.squaredNorm(); }
    const VectorXd r = A * beta - b;
    grad.noalias() = A.transpose() * r;
    return 0.5 * r.squaredNorm();
  };
  auto norms = [&](const VectorXd& Db) {
    VectorXd t(ng);
    for (int g = 0; g < ng; ++g) {
      double s2 = 0.0;
      for (int i : G0.groups[g]) s2 += Db(i) * Db(i);
      t(g) = std::sqrt(s2);
    }
    return t;
  };
  auto penalty = [&](const VectorXd& t, double lam) {
    double v = 0.0;
    for (int g = 0; g < ng; ++g) v += gfmcp_value(t(g), lam * w(g), gamma, ns);
    return v;
  };
  auto certificate = [&](const VectorXd& beta, const VectorXd& grad, const VectorXd& Db,
                         const VectorXd& z, double lam) {
    const double inf = std::numeric_limits<double>::infinity();
    if (!beta.allFinite() || !z.allFinite() || !grad.allFinite()) return inf;
    const double tau = std::min(1.0, 0.5 * gamma / ns);
    double feas = 0.0, normal2 = 0.0;
    for (int g = 0; g < ng; ++g) {
      const auto& idx = G0.groups[g];
      const double mu = lam * w(g);
      double zn2 = 0.0, vn2 = 0.0;
      for (int i : idx) { zn2 += z(i) * z(i); const double v = Db(i) + tau * z(i); vn2 += v * v; }
      feas = std::max(feas, std::max(0.0, std::sqrt(zn2) - mu) / (1.0 + mu));
      const double vn = std::sqrt(vn2);
      // Radial prox of tau rho_g: 0 below tau mu, (vn - tau mu)/(1 - tau n/gamma)
      // up to the knot gamma mu / n, unchanged beyond.
      const double rn = vn <= tau * mu ? 0.0
          : (vn <= gamma * mu / ns ? (vn - tau * mu) / (1.0 - tau * ns / gamma) : vn);
      const double sc = vn > 0.0 ? rn / vn : 0.0;
      for (int i : idx) {
        const double d = (Db(i) - sc * (Db(i) + tau * z(i))) / tau;
        normal2 += d * d;
      }
    }
    const VectorXd station = grad + Dt * z;
    const double den = 1.0 + beta.norm() + grad.norm();
    return std::max(feas, std::max(station.norm(), std::sqrt(normal2)) / den);
  };

  struct Attempt {
    VectorXd beta, z; double objective = std::numeric_limits<double>::infinity();
    double kkt = std::numeric_limits<double>::infinity();
    int stages = 0; bool rejected = false, converged = false;
  };
  GfMcpPathResult out;
  out.beta = MatrixXd::Zero(p, nl); out.dual = MatrixXd::Zero(m, nl);
  out.kkt = VectorXd::Constant(nl, std::numeric_limits<double>::infinity());
  out.objective = out.kkt; out.stages.assign(nl, 0); out.cold.assign(nl, 0);
  VectorXd x = VectorXd::Zero(p), z = VectorXd::Zero(m);
  std::vector<char> ever(p, 0);
  int j = 0;
  for (j = 0; j < nl; ++j) {
    DiagnosticPoint diagnostic_point(j);
    const double lam = lambda(j);
    auto run_stages = [&](Attempt& ans, int budget) {
      // A stage that leaves the objective unchanged and the point uncertified
      // is an LLA fixed point that the inner tolerance cannot resolve: the
      // certificate divides the fused-edge differences by tau = min(1,
      // gamma/(2c)), so they must be solved to about tau times the tolerance.
      // Later stages are then solved three orders tighter (to 1e-13), as the
      // genMCP retry. An unchanged objective alone does not identify that
      // case: in slow, linear LLA convergence the objective falls by less than
      // the 1e-7 allowance per stage while the certificate still falls, and
      // on a 3-channel chain 72 percent of the stages were then solved to
      // 1e-13 at 26 ALM iterations each (November 2026). The tolerance is
      // therefore tightened only when the certificate did not fall either.
      // SSNAL_GFMCP_TIGHTEN=objective restores the objective-only rule (A/B).
      double stage_tol = inner_tol;
      for (int q = 0; q < budget; ++q) {
        diag_work(Work::lla_stages); diag_algorithm(Algorithm::lla);
        const VectorXd t = norms(D * ans.beta);
        VectorXd weff(ng);
        for (int g = 0; g < ng; ++g) {
          const double mu = lam * w(g);
          weff(g) = mu > 0.0 ? w(g) * std::max(0.0, 1.0 - ns * t(g) / (gamma * mu)) : 0.0;
        }
        GroupfusedResult r = solve_stage(lam, weff, ans.beta, ans.z, stage_tol);
        const double obj_prev = ans.objective;
        VectorXd grad;
        double objc = loss_grad(r.beta, grad) + penalty(norms(D * r.beta), lam);
        const double allow = 1e-7 * (1.0 + std::abs(ans.objective));
        if (!std::isfinite(objc) || objc > ans.objective + allow) {
          GroupfusedResult rt = solve_stage(lam, weff, r.beta, r.z2, std::max(1e-13, 1e-3 * inner_tol));
          VectorXd gt;
          const double objt = loss_grad(rt.beta, gt) + penalty(norms(D * rt.beta), lam);
          if (std::isfinite(objt) && (!std::isfinite(objc) || objt < objc)) { r = rt; objc = objt; grad = gt; }
        }
        // A rejected stage may have unresolved zero blocks. Retry the
        // same convex subproblem with the active-set correction used in
        // group fused lasso certification. Keep the original descent test.
        if ((!std::isfinite(objc) || objc > ans.objective + allow) &&
            !is_identity && !wide && gf_env_on("SSNAL_GF_ACTIVE_CORRECTION") &&
            gf_selection_enabled() && !gf_selection_map(D).empty()) {
          GfCorrectionScope correction(true);
          GroupfusedResult rc = solve_stage(lam, weff, ans.beta, ans.z,
              std::max(1e-13, 1e-3 * inner_tol));
          VectorXd gc;
          const double objc2 = loss_grad(rc.beta, gc) + penalty(norms(D * rc.beta), lam);
          if (std::isfinite(objc2) && objc2 <= ans.objective + allow) {
            r = rc; objc = objc2; grad = gc;
          }
        }
        if (!std::isfinite(objc) || objc > ans.objective + allow) {
          diag_work(Work::majorizer_rejected); ans.rejected = true; break;
        }
        const double kkt_prev = ans.kkt;
        ans.beta = r.beta; ans.z = r.z2; ans.objective = objc; ++ans.stages;
        ans.kkt = certificate(r.beta, grad, D * r.beta, r.z2, lam);
        if (ans.kkt <= tol) {
          // Finishing solve: a certified stage solved at a loose tolerance
          // leaves fused differences of about the inner tolerance, which add
          // lambda times their sum to the objective (2e-8 relative on a tall
          // design). The same stage is re-solved once at
          // the tight tolerance from its own solution; the result replaces
          // it when it is certified too. It is not counted as a stage.
          // SSNAL_GFMCP_FINISH=0 disables it (A/B measurement).
          if (!face_stage && stage_tol > 1e-13 && gfmcp_finish_tight()) {
            GroupfusedResult rf = solve_stage(lam, weff, r.beta, r.z2, 1e-13);
            VectorXd gf;
            const double objf = loss_grad(rf.beta, gf) + penalty(norms(D * rf.beta), lam);
            const double kf = certificate(rf.beta, gf, D * rf.beta, rf.z2, lam);
            if (std::isfinite(objf) && objf <= objc + allow && kf <= tol) {
              ans.beta = rf.beta; ans.z = rf.z2; ans.objective = objf; ans.kkt = kf;
            }
          }
          break;
        }
        if (std::abs(obj_prev - objc) <= allow && stage_tol > 1e-13 &&
            (gfmcp_tighten_on_objective() || !(ans.kkt < kkt_prev)))
          stage_tol = std::max(1e-13, 1e-3 * stage_tol);
      }
      ans.converged = ans.kkt <= tol;
    };
    auto start = [&](const VectorXd& b0, const VectorXd& z0) {
      Attempt a; a.beta = b0; a.z = z0;
      VectorXd g;
      a.objective = loss_grad(b0, g) + penalty(norms(D * b0), lam);
      return a;
    };
    const int explore = std::min(max_lla, 30);
    Attempt sel = start(x, z);
    // Overlapping groups: one convex stage, which can release or drop groups,
    // and then Newton steps on the objective itself. The stages below run only
    // when this does not certify the point.
    if (over && over->usable) {
      run_stages(sel, 1);
      GroupfusedResult r;
      over->start(sel.beta, sel.z, G0, 1e-8 * (1 + sel.beta.cwiseAbs().maxCoeff()));
      OverlapCurve curve;
      curve.kind = OverlapCurve::mcp; curve.gamma = gamma; curve.curv = ns;
      if (!sel.converged && !sel.rejected && over->solve(lam, G0, curve, inner_tol, r)) {
        VectorXd grad;
        const double obj = loss_grad(r.beta, grad) + penalty(norms(D * r.beta), lam);
        const double kkt = certificate(r.beta, grad, D * r.beta, r.z2, lam);
        if (kkt <= tol && obj <= sel.objective + 1e-10 * (1 + std::abs(sel.objective))) {
          sel.beta = r.beta; sel.z = r.z2; sel.objective = obj; sel.kkt = kkt; sel.converged = true;
        }
      }
    }
    if (!sel.converged) run_stages(sel, explore);
    // As genMCP: from a zero start the cold attempt would repeat the warm one.
    if ((!sel.converged || sel.rejected) && !(x.isZero(0.0) && z.isZero(0.0))) {
      diag_work(Work::cold_restart_attempted); out.cold[j] = 1;
      Attempt cold = start(VectorXd::Zero(p), VectorXd::Zero(m));
      run_stages(cold, explore);
      // Prefer a certified attempt, then the lower objective.
      if ((cold.converged && !sel.converged) ||
          (cold.converged == sel.converged && cold.objective < sel.objective)) {
        diag_work(Work::cold_restart_accepted); sel = cold;
      }
    }
    if (!sel.converged && !sel.rejected && sel.stages < max_lla)
      run_stages(sel, max_lla - sel.stages);
    x = sel.beta; z = sel.z;
    out.beta.col(j) = x; out.dual.col(j) = z; out.kkt(j) = sel.kkt;
    out.objective(j) = sel.objective; out.stages[j] = sel.stages;
    if (stop) {
      int df = 0, ever_active = 0;
      for (int i = 0; i < p; ++i) if (x(i) != 0.0) { ++df; ever[i] = 1; }
      for (char e : ever) ever_active += e;
      const double dev = wid ? (obs_w->array() * (x - b).array().square()).sum()
          : is_identity ? (x - b).squaredNorm() : (A * x - b).squaredNorm();
      if (stop->should_stop(df, ever_active, dev, sel.converged)) { ++j; break; }
    }
  }
  out.nfit = std::min(j, nl);
  return out;
}

}  // namespace sparsenal
#endif
