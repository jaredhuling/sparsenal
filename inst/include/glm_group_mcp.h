#ifndef SPARSENAL_GLM_GROUP_MCP_H
#define SPARSENAL_GLM_GROUP_MCP_H
// GLM group MCP on the standardized scale (the GLM-lasso convention):
//   min (1/2n) dev(y, a0 + A beta + off) + sum_g MCP(||beta_g||; lambda w_g, gamma),
// a0 unpenalized and profiled by weighted centering. Each IRLS step forms the
// weighted-centered, sw/sqrt(n)-row-scaled least-squares subproblem (as
// glm_sgl_solve.h) and solves its group-MCP problem by exact block coordinate
// descent warm-started at the current coefficients (gaussian_group_bcd.h). The
// step is accepted by a backtracking line search on the penalized GLM
// objective (continuous deviance) that accepts an increase of up to 1e-12, so
// the objective is not monotone: each accepted step can raise it by up to
// 1e-12. On the WDBC data, more than 30 consecutive steps
// toward a distant block-model minimizer each raised it by about 1e-12 with
// the residual flat, until max_irls. The block solver returns the global
// minimizer of each nonconvex block model, which need not be a descent
// direction when the quadratic model approximates the loss poorly far from
// the current point. On the cold restart only, a failed step or one accepted
// without a strict decrease falls back to local steps (see the loop); the warm
// attempt keeps the slack. A lambda is certified by the original-problem
// stationarity residual of glm_original_kkt with the radial group-MCP prox:
//   max(||map||, |mean score|) / (1 + ||beta|| + ||grad||).
#include "sparsenal_types.h"
#include "families.h"
#include "glm_solve.h"           // design_weighted_mean, design_reweight
#include "gaussian_group_bcd.h"
#include "path_stop.h"
#include <limits>
#include <vector>

namespace sparsenal {

struct GlmGroupMcpPath {
  MatrixXd beta; VectorXd a0, kkt, dev; std::vector<int> iter; int nfit = 0;
};

// SSNAL_GROUPMCP_STALL=0 switches the stall guard off (A/B).
inline bool glm_group_mcp_stall_guard() {
  const char* e = std::getenv("SSNAL_GROUPMCP_STALL");
  return !(e && std::atoi(e) == 0);
}
// SSNAL_GROUPMCP_LOCAL=0 switches the local fallback steps off (A/B).
inline bool glm_group_mcp_local_fallback() {
  const char* e = std::getenv("SSNAL_GROUPMCP_LOCAL");
  return !(e && std::atoi(e) == 0);
}
inline GlmGroupMcpPath glm_group_mcp_path(
    const MatrixXd& A, const VectorXd& y, const VectorXd& pw, const VectorXd& off,
    int code, const fglm::FamilyParams& params, const VectorXd& lambda,
    const VectorXi& gid, const VectorXd& w, double gamma, double tol, int max_irls,
    double a0_init, PathStop* stop = nullptr) {
  const int n = A.rows(), p = A.cols(), nl = lambda.size(), ng = (int)w.size();
  const double sqrt_n = std::sqrt((double)n);
  const std::vector<std::vector<int>> groups = sgl_group_index(gid, ng);
  GroupMcpRule rule; rule.gamma = gamma;
  auto pen = [&](const VectorXd& b, double lam) {
    double v = 0.0;
    for (int g = 0; g < ng; ++g) {
      double s2 = 0.0;
      for (int j : groups[g]) s2 += b(j) * b(j);
      v += group_mcp_value(std::sqrt(s2), lam * w(g), gamma);
    }
    return v;
  };
  struct State { VectorXd eta; Eigen::ArrayXd mu; double dev; bool ok; };
  auto state = [&](const VectorXd& b, double a0v) {
    State s; s.eta = a0v * VectorXd::Ones(n) + A * b + off;
    Eigen::ArrayXd ea = s.eta.array(); s.mu.resize(n);
    s.ok = fglm::valideta(code, params, ea);
    if (!s.ok) { s.dev = std::numeric_limits<double>::infinity(); return s; }
    fglm::linkinv(code, params, ea, s.mu);
    s.ok = fglm::validmu(code, params, s.mu);
    s.dev = s.ok ? fglm::dev_sum(code, params, y.array(), s.mu, ea, pw.array())
                 : std::numeric_limits<double>::infinity();
    return s;
  };
  auto certificate = [&](const VectorXd& b, const State& s, double lam) {
    Eigen::ArrayXd ea = s.eta.array(), me(n), va(n);
    fglm::mu_eta(code, params, ea, me);
    fglm::variance(code, params, s.mu, va);
    const VectorXd score = (pw.array() * (s.mu - y.array()) * me / va).matrix();
    const VectorXd g = A.transpose() * score / (double)n;
    const double eta_step = gamma > 1.0 ? 1.0 : 0.5 * gamma;
    double m2 = 0.0;
    for (int gi = 0; gi < ng; ++gi) {
      const auto& idx = groups[gi];
      VectorXd v((int)idx.size()), bg((int)idx.size());
      for (int t = 0; t < (int)idx.size(); ++t) { bg(t) = b(idx[t]); v(t) = bg(t) - eta_step * g(idx[t]); }
      m2 += ((bg - GroupMcpRule::prox(v, lam * w(gi), gamma, eta_step)) / eta_step).squaredNorm();
    }
    return std::max(std::sqrt(m2), std::abs(score.mean())) / (1.0 + b.norm() + g.norm());
  };

  GlmGroupMcpPath out;
  out.beta = MatrixXd::Zero(p, nl); out.a0 = VectorXd::Zero(nl);
  out.kkt = VectorXd::Zero(nl); out.dev = VectorXd::Zero(nl); out.iter.assign(nl, 0);
  VectorXd x = VectorXd::Zero(p);
  double a0 = a0_init;
  std::vector<char> ever(p, 0);
  MatrixXd Atil(n, p);
  int j = 0;
  for (j = 0; j < nl; ++j) {
    DiagnosticPoint diagnostic_point(j);
    diag_algorithm(Algorithm::irls);
    const double lam = lambda(j);
    double kkt = std::numeric_limits<double>::infinity();
    int it = 0;
    for (int attempt = 0; attempt < 2; ++attempt) {
      if (attempt == 1) { diag_work(Work::cold_restart_attempted); x.setZero(); a0 = a0_init; }
      bool stalled = false;
      // Stall guard (glm_group_mcp_stall_guard): the block CD stop is a
      // relative max-norm stationarity test on the weighted subproblem, the
      // outer certificate a relative 2-norm residual; with the forcing
      // tolerance 0.1 kkt the warm start itself can pass the inner test, the
      // block CD then returns it unchanged and the outer residual stays flat
      // (200 IRLS steps at each of 74 points of a 500 x 200 binomial path,
      // uncertified). An outer step that does not reduce the residual by 10%
      // tightens the inner tolerance, floor included, tenfold (at most 1e-6,
      // never below 1e-12).
      double kkt_prev = std::numeric_limits<double>::infinity(), tighten = 1.0;
      const bool guard = glm_group_mcp_stall_guard();
      // Only on the cold restart, i.e. only where the global steps alone
      // stalled from the warm start. A point the warm attempt finishes is
      // computed as before from its warm start, but once a restarted point
      // changes, later warm starts differ, so later points can move within
      // the certificate tolerance (objectives within 9.4e-10 on the WDBC
      // path; paths without a restart are unchanged). On a separable
      // 500 x 200 path the local steps from the warm start followed a
      // diverging branch, 25 s instead of 0.2 s, past the deviance stop.
      const bool local_fallback = attempt == 1 && glm_group_mcp_local_fallback();
      for (it = 1; it <= max_irls; ++it) {
        diag_work(Work::glm_outer);
        const State s = state(x, a0);
        kkt = certificate(x, s, lam);
        if (kkt <= tol) { --it; break; }
        if (guard) {
          if (kkt > 0.9 * kkt_prev) tighten = std::max(1e-6, 0.1 * tighten);
          kkt_prev = kkt;
        }
        const double obj = s.dev / (2.0 * n) + pen(x, lam);
        // Weighted-centered, sw/sqrt(n)-scaled subproblem at the current point.
        Eigen::ArrayXd ea = s.eta.array(), me(n), va(n), swa(n);
        fglm::mu_eta(code, params, ea, me);
        fglm::variance(code, params, s.mu, va);
        const Eigen::ArrayXd pwa = pw.array();
        if (code == fglm::FAM_GAMMA_LOG) swa = (pwa * y.array() / s.mu).sqrt();
        else if (!fglm::stable_weights(code, params, s.mu, me, pwa, swa))
          swa = (pwa * me.square() / va).sqrt();
        const VectorXd sw = swa.matrix(), wv = sw.cwiseProduct(sw);
        const double sumw = wv.sum();
        const VectorXd abar = design_weighted_mean(A, wv, sumw);
        design_reweight(Atil, A, VectorXd(sw / sqrt_n), abar);
        const VectorXd z = code == fglm::FAM_GAMMA_LOG
            ? VectorXd((s.eta - off).array() + 1.0 - s.mu / y.array())
            : VectorXd((s.eta - off).array() + (y.array() - s.mu) / me);
        const double zbar = wv.dot(z) / sumw;
        const VectorXd btil = (sw / sqrt_n).cwiseProduct((z.array() - zbar).matrix());
        const double inner_tol = std::max(1e-12, tighten * std::max(0.1 * tol, std::min(1e-3, 0.1 * kkt)));
        VectorXd lam1(1); lam1(0) = lam;
        const auto r = gaussian_group_bcd_path(Atil, btil, lam1, gid, w, inner_tol, 0, 0, 0.0,
                                               100000, rule, nullptr, &x);
        const VectorXd xn = r[0].beta;
        const double a0n = zbar - abar.dot(xn);
        double t = 1.0; bool accepted = false;
        double Fnew = std::numeric_limits<double>::infinity();
        const VectorXd x_start = x; const double a0_start = a0;
        for (int h = 0; h < 30; ++h) {
          const VectorXd xt = x + t * (xn - x);
          const double a0t = a0 + t * (a0n - a0);
          const State st = state(xt, a0t);
          if (st.ok && st.dev / (2.0 * n) + pen(xt, lam) <= obj + 1e-12) {
            x = xt; a0 = a0t; accepted = true; Fnew = st.dev / (2.0 * n) + pen(xt, lam); break;
          }
          t *= 0.5;
        }
        // Local fallbacks. The IRLS model uses the loss curvature, not
        // a majorizer, and the block solver returns the global minimizer of a
        // nonconvex block model. When every eigenvalue of a block's weighted
        // Gram matrix is below 1/gamma the model's minimizer can be a distant point
        // (on the WDBC path, beta_g = 0 for a group past its knot, because the
        // quadratic model underestimates the logistic loss there), the segment
        // toward it ascends, and the line search fails at a point that is not
        // stationary. Two local steps follow, each a descent direction unless
        // the point is stationary:
        //  (i) the Newton (Fisher scoring) step of the objective restricted to
        //      the nonzero groups (a0 included, the same IRLS weights, the
        //      group-MCP Hessian from smooth_block), taken when its matrix is
        //      positive definite; zero groups stay zero;
        // (ii) the proximal-gradient step of the certificate (radial prox,
        //      step eta), whose prox subproblem is strongly convex for eta <
        //      gamma, so u - x is a descent direction (F'(x; u - x) <= Q(u) -
        //      Q(x) < 0 for the convex prox model Q).
        // SSNAL_GROUPMCP_LOCAL=0 switches them off (A/B).
        auto try_dir = [&](const VectorXd& xd, double a0d) {
          double tt = 1.0;
          for (int h = 0; h < 60; ++h) {
            const VectorXd xt = x + tt * xd;
            const double a0t = a0 + tt * a0d;
            const State st = state(xt, a0t);
            if (st.ok && st.dev / (2.0 * n) + pen(xt, lam) < obj) { x = xt; a0 = a0t; return true; }
            tt *= 0.5;
          }
          return false;
        };
        // A global step accepted without a strict decrease (the 1e-12 slack)
        // can creep uphill toward a distant model minimizer at every step until
        // max_irls; it is set aside for the local steps and kept only when they
        // fail.
        bool weak = false; VectorXd x_weak; double a0_weak = 0.0;
        if (accepted && local_fallback && !(Fnew < obj)) {
          weak = true; x_weak = x; a0_weak = a0; x = x_start; a0 = a0_start; accepted = false;
        }
        if (!accepted && local_fallback) {
          diag_work(Work::groupmcp_local_attempted);
          Eigen::ArrayXd sc = pwa * (s.mu - y.array()) * me / va;   // score, as in the certificate
          const VectorXd gfull = A.transpose() * sc.matrix() / (double)n;
          const double ga = sc.mean();
          // (i) restricted Newton step
          std::vector<int> act;
          for (int gi = 0; gi < ng; ++gi) {
            double s2 = 0.0;
            for (int q : groups[gi]) s2 += x(q) * x(q);
            if (s2 > 0.0) act.push_back(gi);
          }
          if (!act.empty()) {
            std::vector<int> cols;
            for (int gi : act) for (int q : groups[gi]) cols.push_back(q);
            const int m = (int)cols.size();
            MatrixXd As(n, m + 1);
            As.col(0).setOnes();
            for (int c = 0; c < m; ++c) As.col(c + 1) = A.col(cols[c]);
            const MatrixXd Aw = sw.asDiagonal() * As;
            MatrixXd Hs = Aw.transpose() * Aw / (double)n;
            VectorXd gs(m + 1); gs(0) = ga;
            int pos = 1;
            for (int gi : act) {
              const int k = (int)groups[gi].size();
              VectorXd u(k);
              for (int q = 0; q < k; ++q) u(q) = x(groups[gi][q]);
              VectorXd pg; MatrixXd ph;
              rule.smooth_block(u, lam * w(gi), pg, ph);
              for (int q = 0; q < k; ++q) gs(pos + q) = gfull(groups[gi][q]) + pg(q);
              Hs.block(pos, pos, k, k) += ph;
              pos += k;
            }
            Eigen::LLT<MatrixXd> llt(Hs);
            if (llt.info() == Eigen::Success) {
              const VectorXd dstep = -llt.solve(gs);
              if (dstep.allFinite() && gs.dot(dstep) < 0.0) {
                VectorXd xd = VectorXd::Zero(p);
                for (int c = 0; c < m; ++c) xd(cols[c]) = dstep(c + 1);
                accepted = try_dir(xd, dstep(0));
                if (accepted) diag_work(Work::groupmcp_local_newton);
              }
            }
          }
          // (ii) proximal-gradient step
          if (!accepted) {
            const double eta_step = gamma > 1.0 ? 1.0 : 0.5 * gamma;
            VectorXd xd(p);
            for (int gi = 0; gi < ng; ++gi) {
              const auto& idx = groups[gi];
              VectorXd v((int)idx.size());
              for (int q = 0; q < (int)idx.size(); ++q) v(q) = x(idx[q]) - eta_step * gfull(idx[q]);
              const VectorXd u = GroupMcpRule::prox(v, lam * w(gi), gamma, eta_step);
              for (int q = 0; q < (int)idx.size(); ++q) xd(idx[q]) = u(q) - x(idx[q]);
            }
            accepted = try_dir(xd, -eta_step * ga);
            if (accepted) diag_work(Work::groupmcp_local_proxgrad);
          }
        }
        if (!accepted && weak) { x = x_weak; a0 = a0_weak; accepted = true; }
        if (!accepted) { diag_work(Work::line_search_exhausted); stalled = true; break; }
      }
      if (!stalled) break;
    }
    const State s = state(x, a0);
    out.beta.col(j) = x; out.a0(j) = a0; out.kkt(j) = certificate(x, s, lam);
    out.dev(j) = s.dev; out.iter[j] = std::min(it, max_irls);
    if (stop) {
      int df = 0, ever_active = 0;
      for (int i = 0; i < p; ++i) if (x(i) != 0.0) { ++df; ever[i] = 1; }
      for (char e : ever) ever_active += e;
      if (stop->should_stop(df, ever_active, s.dev, out.kkt(j) <= tol)) { ++j; break; }
    }
  }
  out.nfit = std::min(j, nl);
  return out;
}

}  // namespace sparsenal
#endif
