// [[Rcpp::depends(RcppEigen)]]
// Smaller routines.
#include "apple_products.h"
#include <RcppEigen.h>
#include <R_ext/Rdynload.h>
#include "ssnal_engine_groupfused.h"
#include "fused1d_exact.h"
#include "trend_exact.h"
#include "trend_level.h"
#include "trend_order_exact.h"
#include "graph_exact.h"
#include "graph_flow.h"
#include "families.h"
#include "penalty_twin.h"
#include "genlasso_reduce.h"
#include "cv_jobs.h"
#include "cv_worker.h"
#include "glm_prof.h"
#include "lasso_certificate.h"
#include "glm_lasso_certificate.h"
#include "cv_jobs_sieve.h"
#include <Eigen/Cholesky>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <limits>
#include <memory>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>

// ---- selection -----------------------------------------------------------
// Direct group penalties with D formed by stacking coordinate selections.
using namespace Rcpp;

// For rows selecting signed coordinates, positive block scales t_g
// give a diagonal quadratic surrogate. Every iterate provides both a
// primal direction and a dual decomposition, even for crossing groups.
// [[Rcpp::export(.selection_gauge_cpp)]]
Rcpp::List selection_gauge_cpp(Rcpp::NumericVector score, Rcpp::IntegerVector col,
                               Rcpp::IntegerVector id, Rcpp::NumericVector w, int maxit = 1000) {
  const int p = score.size(), m = col.size(), ng = w.size();
  if (!p || !ng || !m || id.size() != m)
    Rcpp::stop("Invalid selection dimensions.");
  std::vector<double> t(ng), norm(ng), d(p), v(p), witness(m);
  std::vector<int> j(m), g(m);
  double scale = 0.0;
  for (double x : score) {
    if (!std::isfinite(x))
      return Rcpp::List();
    scale = std::max(scale, std::abs(x));
  }
  if (!(scale > 0))
    return Rcpp::List();
  for (int i = 0; i < m; ++i) {
    if (col[i] < 1 || col[i] > p || id[i] < 1 || id[i] > ng)
      Rcpp::stop("Invalid selection indices.");
    j[i] = col[i] - 1;
    g[i] = id[i] - 1;
    t[g[i]] += 1;
  }
  for (int k = 0; k < ng; ++k) {
    if (!(t[k] > 0 && w[k] > 0) || !std::isfinite(w[k]))
      return Rcpp::List();
    t[k] = std::sqrt(t[k]);
  }
  double lower = 0, upper = R_PosInf;
  for (int it = 1; it <= maxit; ++it) {
    std::fill(d.begin(), d.end(), 0);
    for (int i = 0; i < m; ++i)
      d[j[i]] += w[g[i]] / t[g[i]];
    // For normalized score s, v_j = s_j/d_j and z_i = w_g v_j/t_g
    // give D'z = s after restoring row signs. A common scale on t
    // changes neither the direction ratio nor this decomposition.
    double dot = 0, tv = 0;
    for (int a = 0; a < p; ++a) {
      const double s = score[a] / scale;
      if (!std::isfinite(d[a]) || (d[a] == 0 && s != 0))
        return Rcpp::List();
      v[a] = d[a] > 0 ? s / d[a] : 0;
      dot += v[a] * s;
    }
    std::fill(norm.begin(), norm.end(), 0);
    for (int i = 0; i < m; ++i)
      norm[g[i]] += v[j[i]] * v[j[i]];
    double u = 0;
    for (int k = 0; k < ng; ++k) {
      norm[k] = std::sqrt(norm[k]);
      tv += w[k] * norm[k];
      u = std::max(u, norm[k] / t[k]);
    }
    if (!(tv > 0 && u > 0) || !std::isfinite(dot + tv + u))
      break;
    lower = std::max(lower, dot / tv);
    if (u < upper) {
      upper = u;
      for (int i = 0; i < m; ++i)
        witness[i] = v[j[i]] * (w[g[i]] / t[g[i]]) * scale;
    }
    if (upper <= lower * (1 + 1e-8))
      return Rcpp::List::create(Rcpp::_["lower"] = scale * lower,
                                Rcpp::_["upper"] = scale * upper, Rcpp::_["z"] = witness,
                                Rcpp::_["iterations"] = it);
    // The block norms suggest the next scales. Only the two bounds
    // determine success, even if the reweighting stalls at the floor.
    const double largest = *std::max_element(norm.begin(), norm.end());
    for (int k = 0; k < ng; ++k)
      t[k] = std::max(norm[k] / largest, 1e-100);
  }
  return Rcpp::List();
}

// Dense Gaussian path with unit selection rows and complete coverage.
// Try the same largest zero set as .groupfused_zero_point. An ambiguous
// decision leaves the original path untouched for general refinement.
// [[Rcpp::export(.selection_certify_cpp)]]
List selection_certify_cpp(const Eigen::Map<Eigen::MatrixXd> X,
                           const Eigen::Map<Eigen::VectorXd> y,
                           const Eigen::Map<Eigen::SparseMatrix<double>> D, Eigen::VectorXi id,
                           Eigen::VectorXd w, Eigen::VectorXd lambda,
                           const Eigen::Map<Eigen::MatrixXd> beta,
                           const Eigen::Map<Eigen::MatrixXd> dual, double tol, bool head) {
  using Eigen::VectorXd;
  const int p = X.cols(), m = D.rows(), ng = w.size(), nl = lambda.size();
  if (!p || !m || !ng || !nl || y.size() != X.rows() || !y.size() || D.cols() != p ||
      id.size() != m || id.minCoeff() < 0 || id.maxCoeff() >= ng || beta.rows() != p ||
      beta.cols() != nl || dual.rows() != m || dual.cols() != nl || !w.allFinite() ||
      w.minCoeff() <= 0 || !lambda.allFinite() || lambda.minCoeff() <= 0 || !std::isfinite(tol) ||
      tol <= 0)
    return List();
  const Eigen::SparseMatrix<double> op = D;
  const auto col = sparsenal::gf_selection_map(op);
  if (col.empty())
    return List();
  VectorXd count = VectorXd::Zero(p);
  for (int j : col)
    ++count(j);
  if (count.minCoeff() == 0)
    return List();
  const auto G = sparsenal::gf_make_groups(id, w);
  const double atb = (X.transpose() * y).cwiseAbs().maxCoeff();
  Eigen::MatrixXd B = beta, parts(nl, 3);
  VectorXd gap(nl);
  IntegerVector zeroed(nl), tier(nl);
  LogicalVector rejected(nl);
  for (int k = 0; k < nl; ++k) {
    const double lam = lambda(k);
    const VectorXd radius = w * lam, z = dual.col(k);
    if (!radius.allFinite() || radius.minCoeff() <= 0 || !z.allFinite())
      return List();
    // For a selection operator, D'D = diag(count). Distribute the
    // missing score equally among its copies, then scale into the balls.
    auto bound = [&](const VectorXd &b, const VectorXd &r, const VectorXd &score, double &F,
                     double &rel) {
      VectorXd u = z;
      sparsenal::gf_project_balls(u, G, lam);
      u += op * ((score - op.transpose() * u).cwiseQuotient(count));
      const VectorXd rho = score - op.transpose() * u;
      if (!rho.allFinite() || !u.allFinite())
        return false;
      double penalty = 0, ratio = 1;
      VectorXd cost(ng), ip(ng);
      for (int g = 0; g < ng; ++g) {
        double bn = 0, un = 0, prod = 0;
        for (int i : G.groups[g]) {
          const double t = b(col[i]);
          bn = std::hypot(bn, t);
          un = std::hypot(un, u(i));
          prod += t * u(i);
        }
        cost(g) = radius(g) * bn;
        ip(g) = prod;
        penalty += cost(g);
        ratio = std::max(ratio, un / radius(g));
      }
      if (!std::isfinite(ratio) || !cost.allFinite() || !ip.allFinite())
        return false;
      const double s = 1 / ratio;
      F = 0.5 * r.squaredNorm() + penalty;
      // Since P(b*) >= min(radius) ||b*||, an inexact equality costs
      // at most s ||rho|| (||b|| + F/min(radius)) in the objective bound.
      const double charge = s * rho.stableNorm() * (b.stableNorm() + F / radius.minCoeff());
      const double excess = 0.5 * (1 - s) * (1 - s) * r.squaredNorm() +
                            (cost - s * ip).cwiseMax(0.0).sum() + charge;
      rel = excess / F;
      return F > 0 && std::isfinite(F) && std::isfinite(rel) && rel <= tol;
    };
    const VectorXd b = beta.col(k), r = y - X * b, score = X.transpose() * r;
    double F;
    if (!bound(b, r, score, F, gap(k)))
      return List();
    std::vector<std::pair<double, int>> small;
    bool prox_nonzero = false;
    for (int g = 0; g < ng; ++g) {
      double bn = 0, vn = 0;
      for (int i : G.groups[g]) {
        const double a = b(col[i]), v = a + z(i);
        bn = std::hypot(bn, a);
        vn = std::hypot(vn, v);
      }
      if ((head && k == 0) || vn <= radius(g) || bn <= tol * (1 + bn)) {
        if (bn > 0) {
          ++zeroed[k];
          small.emplace_back(bn, g);
          prox_nonzero |= vn <= radius(g);
        }
        for (int i : G.groups[g])
          B(col[i], k) = 0;
      }
    }
    if (!zeroed[k]) {
      parts.row(k).setConstant(NA_REAL);
      continue;
    }
    const VectorXd bz = B.col(k), rz = y - X * bz, sz = X.transpose() * rz;
    const auto check = sparsenal::gf_certificate(bz, -sz, op, G, lam, z, atb);
    double Fz, rel;
    if (!(check.kkt() <= tol) || !bound(bz, rz, sz, Fz, rel) || Fz > F + F * gap(k)) {
      // Small active groups are common along deep chains. When every
      // prox-zero block is already zero, the remaining candidates are
      // exactly the prefixes tried by .groupfused_zero_point. Only
      // short-circuit a rejection if every trial must fail the KKT test
      // or the objective safeguard. Any viable trial needs full refinement.
      if ((head && k == 0) || prox_nonzero)
        return List();
      auto fails = [&](const VectorXd &trial, const VectorXd &residual) {
        const auto kkt =
            sparsenal::gf_certificate(trial, -X.transpose() * residual, op, G, lam, z, atb);
        if (kkt.kkt() > tol)
          return true;
        double value = 0.5 * residual.squaredNorm();
        for (int g = 0; g < ng; ++g) {
          double norm = 0;
          for (int i : G.groups[g])
            norm = std::hypot(norm, trial(col[i]));
          value += radius(g) * norm;
        }
        return std::isfinite(value) && value > F + F * gap(k);
      };
      if (!fails(bz, rz))
        return List();
      std::sort(small.begin(), small.end());
      for (int end = small.size() / 2; end > 0; end /= 2) {
        VectorXd trial = b;
        for (int j = 0; j < end; ++j)
          for (int i : G.groups[small[j].second])
            trial(col[i]) = 0;
        if (!fails(trial, y - X * trial))
          return List();
      }
      rejected[k] = true;
      zeroed[k] = 0;
      B.col(k) = b;
      parts.row(k).setConstant(NA_REAL);
      continue;
    }
    gap(k) = rel;
    parts.row(k) << check.stationarity, check.complementarity, check.feasibility;
    tier[k] = 1; // first set attempted, including small_set away from the head
  }
  return List::create(_["beta"] = B, _["gap"] = gap, _["parts"] = parts, _["zeroed"] = zeroed,
                      _["zero_tier"] = tier, _["zero_rejected"] = rejected);
}

// Trends of order three and four (trend_order_exact.h): the positions of the
// coefficients up to a linear function and, for a gradient g orthogonal to the
// null space of D, the dual z with D'z = g. NULL for any other D and when a
// position has no row.
// [[Rcpp::export]]
SEXP trend_order_head_cpp(const Eigen::Map<Eigen::SparseMatrix<double>> D, Rcpp::Nullable<Rcpp::NumericVector> g = R_NilValue) {
  const sparsenal::TrendOrderRows t = sparsenal::trend_order_detect(Eigen::SparseMatrix<double>(D));
  if (!t.ok || t.rows != (int)D.cols() - t.K) return R_NilValue;
  const int p = (int)D.cols();
  for (const int r : t.row) if (r < 0) return R_NilValue;
  if (g.isNotNull()) {
    const Eigen::VectorXd gv = Rcpp::as<Eigen::VectorXd>(g.get());
    if (gv.size() != p) return R_NilValue;
    sparsenal::TrendOrderSolver s(t, gv, nullptr);
    return Rcpp::wrap(s.row_dual());
  }
  Eigen::VectorXd x(p);
  for (int i = 0; i < p; ++i) x(i) = t.uneven() ? t.span(0, i) : (double)i;
  return List::create(_["x"] = x, _["order"] = t.K, _["mismatch"] = t.mismatch);
}

// ---- weighted denoising inside the IRLS and MCP loops --------------------
namespace sparsenal {
bool genlasso_denoise_exact(const Eigen::SparseMatrix<double>& D, const VectorXd& y,
    const VectorXd* w, double lam, double tol, const VectorXd& z, GenlassoResult& r) {
  const int p = (int)D.cols(), m = (int)D.rows();
  if (!(lam > 0.0) || !y.allFinite()) return false;
  auto on = [](const char* name) { const char* e = std::getenv(name); return !(e && std::string(e) == "0"); };
  const double Atb_scale = (w ? VectorXd(w->cwiseProduct(y)) : y).cwiseAbs().maxCoeff();
  if (on("SSNAL_FUSED1D_EXACT")) {
    const Fused1dChain ch = fused1d_detect_chain(D);
    if (ch.ok) {
      Fused1dWork ws;
      Fused1dPoint pt = fused1d_solve(ch, y, w, m, lam, ws);
      const Fused1dAudit au = fused1d_audit(ch, pt.beta, y, w, nullptr, pt.z2, 0.0, lam, Atb_scale);
      if (!(au.kkt <= tol)) return false;
      diag_algorithm(Algorithm::fused1d_exact);
      r.beta = std::move(pt.beta); r.z = VectorXd::Zero(p + m); r.z.tail(m) = pt.z2; r.kkt = au.kkt; r.outer = 1; r.exact = true;
      return true;
    }
  }
  const TrendRows t = on("SSNAL_TREND_EXACT") ? trend_detect(D) : TrendRows();
  if (t.ok) {
    const bool moved = !t.order.empty();
    const VectorXd yt = moved ? trend_place(t, y) : y, wt = moved && w ? trend_place(t, *w) : VectorXd();
    const VectorXd* wp = moved && w ? &wt : w;
    TrendSolver s(t, yt, wp);
    if (z.size() == p + m) s.start(z.tail(m), lam);
    s.solve(lam);
    VectorXd z2;
    const Fused1dAudit au = trend_audit(t, s, yt, wp, lam, Atb_scale, z2);
    if (!(au.kkt <= tol)) return false;
    diag_algorithm(Algorithm::trend_exact);
    r.beta = trend_columns(t, s.b); r.z = VectorXd::Zero(p + m); r.z.tail(m) = z2; r.kkt = au.kkt; r.outer = (int)s.rounds; r.exact = true;
    return true;
  }
  const TrendOrderRows to = on("SSNAL_TREND_EXACT") ? trend_order_detect(D) : TrendOrderRows();
  if (to.ok) {
    if (w && !(w->minCoeff() > 0.0)) return false;
    TrendOrderSolver s(to, y, w);
    if (z.size() == p + m) s.start(z.tail(m), lam);
    s.solve(lam);
    VectorXd z2;
    const Fused1dAudit au = trend_order_audit(to, s, y, w, lam, Atb_scale, z2);
    if (!(au.kkt <= tol)) return false;
    diag_algorithm(Algorithm::trend_exact);
    r.beta = s.b; r.z = VectorXd::Zero(p + m); r.z.tail(m) = z2; r.kkt = au.kkt; r.outer = (int)s.rounds; r.exact = true;
    return true;
  }
  if (on("SSNAL_GRAPH_EXACT") && (!w || w->minCoeff() > 0.0)) {
    const GraphRows g = graph_exact_detect(D);
    if (!g.valid) return false;
    GraphCutSolver s(g, y, w);
    if (z.size() == p + m) s.start(z.tail(m));
    s.solve(lam);
    const Fused1dAudit au = graph_audit(g, s.b, y, w, nullptr, s.z, 0.0, lam, Atb_scale);
    if (!(au.kkt <= tol)) return false;
    diag_algorithm(Algorithm::graph_exact);
    r.beta = s.b; r.z = VectorXd::Zero(p + m); r.z.tail(m) = s.z; r.kkt = au.kkt; r.outer = (int)s.rounds; r.exact = true;
    return true;
  }
  return false;
}
}  // namespace sparsenal

// ---- fused1d_exact -------------------------------------------------------
using namespace Rcpp;

// Exact Gaussian 1-D fused lasso path (inst/include/fused1d_exact.h), with the
// return shape of ssnal_genlasso_path_cpp. `recognized` is FALSE, and nothing
// is solved, when D has none of the forms below or for a graph with gamma > 0 and unequal
// observation weights; the caller then takes the general engine. A chain is a
// disjoint union of paths with weighted edges. gamma > 0 with equal weights c soft-thresholds
// each gamma = 0 solution at gamma lambda / c (fused1d_path), which is exact
// for chain D.
//
// With gamma = 0, a D of second differences (linear trend filtering, any
// spacing, any weights, several series) is solved by the working set of knots
// of inst/include/trend_exact.h, with the same return shape. Third and fourth
// differences (any spacing, rows of any scale) are solved in the same way by
// inst/include/trend_order_exact.h. Differences along
// the edges of any other graph (images, maps, trees; gamma as for a chain) are
// solved by minimum cuts (inst/include/graph_exact.h). `chain`, `trend` and
// `graph` turn the three solvers on.
// [[Rcpp::export]]
List fused1d_path_cpp(const Eigen::Map<Eigen::VectorXd> y,
                      const Eigen::Map<Eigen::SparseMatrix<double>> D,
                      Eigen::VectorXd lambda, double gamma, double tol,
                      int dfmax = -1, int pmax = -1,
                      double fdev = 1e-5, double devmax = 0.999,
                      double nulldev = 0.0,
                      Rcpp::Nullable<Rcpp::NumericVector> obs_weights = R_NilValue,
                      bool return_dual = false, bool dual_if_missed = false,
                      bool chain = true, bool trend = true, bool graph = true) {
  Eigen::SparseMatrix<double> Dc = D;
  const int p = Dc.cols(), m = Dc.rows();
  if (y.size() != p) Rcpp::stop("length(y) must equal ncol(D).");
  Eigen::VectorXd ow;
  if (obs_weights.isNotNull()) ow = Rcpp::as<Eigen::VectorXd>(obs_weights.get());
  if (ow.size() && ow.size() != p) Rcpp::stop("obs_weights must have one weight per coefficient.");
  bool unit = true;
  for (int i = 0; i < ow.size(); ++i) unit = unit && ow(i) == 1.0;
  const Eigen::VectorXd* owp = (ow.size() && !unit) ? &ow : nullptr;
  if (ow.size() && !unit && !(ow.minCoeff() > 0.0)) return List::create(_["recognized"] = false);
  // On graphs gamma > 0 needs equal weights (fused1d_path); all-equal non-unit weights
  // (for example weights = rep(0.3, n), which normalize to values that need
  // not be exactly 1) are kept as a common weight c.
  const bool equal_w = !owp || ow.maxCoeff() == ow.minCoeff();
  if (!(gamma >= 0.0)) return List::create(_["recognized"] = false);
  sparsenal::Fused1dChain ch;
  if (chain) ch = sparsenal::fused1d_detect_chain(Dc);
  sparsenal::TrendRows tr;
  if (!ch.ok && trend) tr = sparsenal::trend_detect(Dc);
  sparsenal::TrendOrderRows to;
  if (!ch.ok && !tr.ok && trend) to = sparsenal::trend_order_detect(Dc);
  // For positive gamma the level and difference subgradients must
  // be solved jointly on trends. See trend_level.h.
  const bool joint = gamma > 0 && (tr.ok || to.ok);
  // Tiny nonzero levels can affect support-based stopping. Preserve the
  // general engine when a support limit can bind.
  if (joint && ((dfmax >= 0 && dfmax < p) || (pmax >= 0 && pmax < p)))
    return List::create(_["recognized"] = false);
  if (gamma > 0 && !equal_w && !joint) return List::create(_["recognized"] = false);
  sparsenal::GraphRows gr;
  if (!ch.ok && !tr.ok && !to.ok && graph) gr = sparsenal::graph_exact_detect(Dc);
  if (!ch.ok && !tr.ok && !to.ok && !gr.valid) return List::create(_["recognized"] = false);

  sparsenal::DiagnosticSession diagnostics(lambda.size());
  PathStop stop;
  stop.dfmax = dfmax; stop.pmax = pmax; stop.fdev = fdev; stop.devmax = devmax;
  stop.nulldev = nulldev;
  const Eigen::VectorXd yv = y;
  std::vector<sparsenal::Fused1dAudit> audits;
  const std::vector<sparsenal::GenlassoResult> res =
      joint ? sparsenal::trend_level_path(Dc, yv, lambda, tol, stop, owp, gamma, audits)
      : ch.ok ? sparsenal::fused1d_path(ch, yv, Dc, lambda, tol, stop, owp, gamma, audits)
      : tr.ok ? sparsenal::trend_path(tr, yv, lambda, tol, stop, owp, audits)
      : to.ok ? sparsenal::trend_order_path(to, yv, lambda, tol, stop, owp, audits)
              : sparsenal::graph_path(gr, yv, lambda, tol, stop, owp, gamma, audits);
  if (joint && res.empty()) return List::create(_["recognized"] = false);
  const int nl = (int)res.size();
  Eigen::MatrixXd Beta(p, nl);
  Eigen::VectorXd kkt(nl), dev(nl), gap(nl); Eigen::VectorXi iters(nl);
  CharacterVector face(nl);
  for (int j = 0; j < nl; ++j) {
    Beta.col(j) = res[j].beta; kkt(j) = res[j].kkt; iters(j) = res[j].outer;
    // Duality gap from the point's own dual (fused1d_audit); R decides from it
    // and the KKT residual which points skip the active-set polish.
    gap(j) = audits[j].gap; dev(j) = audits[j].rss;
    face[j] = std::to_string(sparsenal::genlasso_face_signature(res[j].z, p, gamma * lambda(j), lambda(j)));
  }
  List out = List::create(_["recognized"] = true,
                          _["diagnostics"] = diagnostics.to_R(nl), _["beta"] = Beta,
                          _["lambda"] = lambda.head(nl), _["kkt"] = kkt, _["npasses"] = iters,
                          _["deviance"] = dev, _["nfit"] = nl, _["face"] = face,
                          _["gap"] = gap);
  if (return_dual && nl > 0) {
    out["dual_last"] = res[nl - 1].z;
    List du(nl);
    for (int j = 0; j < nl; ++j)
      if (!(res[j].kkt <= tol) && res[j].z.allFinite()) du[j] = Rcpp::wrap(res[j].z);
    out["dual_uncertified"] = du;
    // dual_if_missed: leave the duals out when every point is certified, since
    // R/fit.R reads them only for points that miss a certificate.
    if (dual_if_missed && ((kkt.array() <= tol) && (gap.array() <= tol)).all()) return out;
    Eigen::MatrixXd Z2(m, nl);
    for (int j = 0; j < nl; ++j) Z2.col(j) = res[j].z.tail(m);
    out["dual_z2"] = Z2;
  }
  return out;
}

// ---- graph_head ----------------------------------------------------------
// Exact path head of the generalized lasso on a graph (gamma = 0).
//
// For incidence rows c_e (e_i - e_j), the head condition D'z = -g with
// ||z||_inf <= lambda asks for a flow f_e = c_e z_e on the undirected edges,
// with |f_e| <= lambda |c_e|, whose net outflow at vertex i is -g_i. By
// Gale's feasibility theorem (max-flow min-cut), such a flow exists iff
//   lambda cut(S) - g(S) >= 0  for every vertex set S,
// where cut(S) = sum of |c_e| over edges with one end in S and
// g(S) = sum_{i in S} g_i. Hence
//   lambda_max = max_S g(S) / cut(S)
// over sets with cut(S) > 0 (a set with cut(S) = 0 and g(S) != 0 means g is
// outside the row space of D). Dinkelbach's iteration computes this maximum
// exactly: at lambda_k, the minimum of lambda_k cut(S) - g(S) is a minimum
// s-t cut (source -> i with capacity max(g_i, 0), i -> sink with capacity
// max(-g_i, 0), each edge lambda_k |c_e| in both directions), whose value is
// sum_i max(g_i, 0) + min_S (lambda_k cut(S) - g(S)), with S the vertices on
// the source side. If that minimum is nonnegative, lambda_k = lambda_max;
// otherwise lambda_{k+1} = g(S_k) / cut(S_k) > lambda_k. The ratios increase
// strictly and S_k ranges over finitely many sets, so the iteration ends.

// from, to: 0-based endpoints of each nonzero incidence row; w = |c_e|.
// Returns lambda_max, or NA when g is outside the row space of D or the
// iteration does not settle.
// [[Rcpp::export]]
double graph_head_lambda_max_cpp(Rcpp::IntegerVector from, Rcpp::IntegerVector to,
                                 Rcpp::NumericVector w, Rcpp::NumericVector g) {
  const int p = g.size(), m = from.size();
  double gscale = 0.0, wmax = 0.0;
  for (int i = 0; i < p; ++i) gscale += std::abs(g[i]);
  for (int e = 0; e < m; ++e) wmax = std::max(wmax, w[e]);
  if (!std::isfinite(gscale)) return NA_REAL;
  if (gscale == 0.0) return 0.0;
  // Lower bound from singletons: |g_i| / weighted degree.
  std::vector<double> deg(p, 0.0);
  for (int e = 0; e < m; ++e) { deg[from[e]] += w[e]; deg[to[e]] += w[e]; }
  double lambda = 0.0;
  for (int i = 0; i < p; ++i) {
    if (deg[i] > 0.0) lambda = std::max(lambda, std::abs(g[i]) / deg[i]);
    else if (std::abs(g[i]) > 1e-10 * gscale) return NA_REAL;
  }
  const double tol = 1e-12 * gscale;
  const std::vector<int> a(from.begin(), from.end()), b(to.begin(), to.end());
  const std::vector<double> c(w.begin(), w.end());
  const Eigen::VectorXd h = Rcpp::as<Eigen::VectorXd>(g);
  Eigen::VectorXd z, last;
  std::vector<char> side;
  for (int iter = 0; iter < 100; ++iter) {
    // The flow found for a smaller lambda is within the new capacities.
    last.swap(z);
    sparsenal::graph_flow_duals(p, a, b, c, h, lambda, z, &side, 1e-10, iter ? &last : nullptr);
    double gS = 0.0, cutS = 0.0;
    for (int i = 0; i < p; ++i) if (side[i]) gS += g[i];
    for (int e = 0; e < m; ++e) if (side[from[e]] != side[to[e]]) cutS += w[e];
    if (lambda * cutS - gS >= -tol) return lambda;
    if (cutS <= 0.0) return NA_REAL;          // g(S) > 0 on a closed set
    const double next = gS / cutS;
    if (!(next > lambda)) return lambda;      // rounding: no further increase
    lambda = next;
  }
  return NA_REAL;
}

// Return the flow witness from graph_flow_duals (graph_flow.h): duals z with
// D'z = h, |z| <= lam on the given edges (0-based endpoints), the feasibility
// flag, and the source side of the minimum cut.
// [[Rcpp::export]]
Rcpp::List graph_flow_duals_cpp(Rcpp::IntegerVector from, Rcpp::IntegerVector to,
                                      Rcpp::NumericVector c, Rcpp::NumericVector h,
                                      double lam) {
  const int p = h.size(), ne = from.size();
  std::vector<int> ea(from.begin(), from.end()), eb(to.begin(), to.end());
  std::vector<double> ec(c.begin(), c.end());
  Eigen::VectorXd hv(p);
  for (int i = 0; i < p; ++i) hv(i) = h[i];
  Eigen::VectorXd z;
  std::vector<char> side;
  const bool ok = sparsenal::graph_flow_duals(p, ea, eb, ec, hv, lam, z, &side);
  Rcpp::NumericVector zr(ne, NA_REAL);
  if (ok) for (int e = 0; e < ne; ++e) zr[e] = z(e);
  Rcpp::LogicalVector sr(p);
  for (int i = 0; i < p; ++i) sr[i] = side.empty() ? false : (bool)side[i];
  return Rcpp::List::create(Rcpp::_["feasible"] = ok, Rcpp::_["z"] = zr, Rcpp::_["source_side"] = sr);
}

// Bounds on the path head of a (group) fused penalty over a graph,
//   v(g) = min { max_k ||z_k|| / w_k : D'z = g } = max { g'b : sum_k w_k ||(D b)_k|| <= 1 },
// for the columns g of G, to find the columns whose v can be among the `top`
// largest. For any positive row weights c, b with D' C D b = g gives the
// feasible z = C D b, hence an upper bound, and the ratio of b, a lower bound.
// The weights are updated by c_k = w_k / ||(D b)_k|| (iteratively reweighted
// least squares for the minimum of sum_k w_k ||(D b)_k|| at fixed g'b), which
// brings the two bounds together. free: 1 for the vertices kept, 0 for one
// vertex of each component (its value is fixed at zero).
// [[Rcpp::export]]
Rcpp::List graph_head_screen_cpp(const Eigen::SparseMatrix<double>& D, const std::vector<int>& gid, const Eigen::VectorXd& w,
                                 const Eigen::Map<Eigen::MatrixXd> G, const std::vector<int>& free, int top, int rounds) {
  const int p = D.cols(), m = D.rows(), q = w.size(), B = G.cols();
  std::vector<int> pos(p, -1); int k = 0; for (int j = 0; j < p; ++j) if (free[j]) pos[j] = k++;
  std::vector<Eigen::Triplet<double>> tr;
  for (int j = 0; j < p; ++j) if (free[j]) for (Eigen::SparseMatrix<double>::InnerIterator it(D, j); it; ++it) tr.emplace_back(it.row(), pos[j], it.value());
  Eigen::SparseMatrix<double> A(m, k); A.setFromTriplets(tr.begin(), tr.end());
  Eigen::MatrixXd g(k, B); for (int j = 0; j < p; ++j) if (free[j]) g.row(pos[j]) = G.row(j);
  Eigen::SimplicialLLT<Eigen::SparseMatrix<double>> F; Eigen::SparseMatrix<double> At = A.transpose();
  F.analyzePattern(Eigen::SparseMatrix<double>(At * A));
  Eigen::MatrixXd C = Eigen::MatrixXd::Ones(m, B);
  Eigen::VectorXd lb = Eigen::VectorXd::Zero(B), ub = Eigen::VectorXd::Constant(B, R_PosInf), nk(q), u(m), b(k);
  std::vector<int> use(B); for (int s = 0; s < B; ++s) use[s] = s;
  int solves = 0;
  for (int it = 0; it < rounds && (int)use.size() > top; ++it) {
    for (int s : use) {
      F.factorize(Eigen::SparseMatrix<double>(At * C.col(s).asDiagonal() * A)); ++solves;
      if (F.info() != Eigen::Success) continue;
      b = F.solve(g.col(s)); u.noalias() = A * b; if (!u.allFinite()) continue;
      nk.setZero(); for (int e = 0; e < m; ++e) nk(gid[e]) += u(e) * u(e); nk = nk.cwiseSqrt();
      double hi = 0, tv = 0; for (int e = 0; e < m; ++e) hi = std::max(hi, C(e, s) * nk(gid[e]) / w(gid[e])); tv = nk.dot(w);
      ub(s) = std::min(ub(s), hi); if (tv > 0) lb(s) = std::max(lb(s), g.col(s).dot(b) / tv);
      const double small = 1e-4 * nk.maxCoeff(); for (int e = 0; e < m; ++e) C(e, s) = w(gid[e]) / std::max(nk(gid[e]), small);
      C.col(s) /= C.col(s).maxCoeff();
    }
    Eigen::VectorXd o = lb; std::nth_element(o.data(), o.data() + top - 1, o.data() + B, std::greater<double>());
    const double cut = o(top - 1) * (1 - 1e-7); std::vector<int> next; for (int s : use) if (ub(s) >= cut) next.push_back(s); use.swap(next);
    Rcpp::checkUserInterrupt();
  }
  Rcpp::IntegerVector keep(use.size()); for (size_t i = 0; i < use.size(); ++i) keep[i] = use[i] + 1;
  return Rcpp::List::create(Rcpp::Named("keep") = keep, Rcpp::Named("lower") = lb, Rcpp::Named("upper") = ub, Rcpp::Named("solves") = solves);
}

// ---- mgaussian -----------------------------------------------------------
using namespace Rcpp;

// Multi-response Gaussian lasso (family = "mgaussian") by exact block
// coordinate descent, never forming the (nK) x (pK) design I_K (x) X.
//
// Problem (X: n x p centered, Y: n x K centered, B: p x K, rows B_j):
//   f(B) = (1/2n) ||Y - X B||_F^2 + lambda sum_j w_j ||B_j||_2 .
// With the residual R = Y - X B and g_j = x_j' R / n (a K-vector), the block
// for predictor j in the expanded design has Hessian c_j I_K, c_j = ||x_j||^2/n,
// so minimizing over B_j with the other rows fixed is
//   min_b (c_j/2)||b||^2 - z'b + lambda w_j ||b||,  z = g_j + c_j B_j,
// whose solution is the closed-form group soft-threshold
//   B_j <- (1 - lambda w_j / ||z||)_+ z / c_j .
// One update costs O(nK) (x_j' R and the rank-one residual update).
//
// Update modes: option sparsenal.mgaussian_cov_mode (internal A/B and test switch: 0 residual,
// 1 covariance, -1 automatic) is passed as cov_mode.
// Path: warm starts down lambda, sequential strong rule (discard j when
// ||g_j|| < w_j (2 lambda - lambda_prev) at the previous solution), cycling on
// the active set until the largest block move c_j ||dB_j|| is below a
// threshold, one pass over the strong set, a full KKT scan over every
// predictor (violators join the strong set), and a tighter threshold when the
// relative KKT residual or the relative duality gap still exceeds tol.
//
// kkt = max_j r_j / gscale, with r_j = ||g_j - lambda w_j B_j/||B_j|| || for
// B_j != 0, max(||g_j|| - lambda w_j, 0) for B_j = 0 and ||g_j|| for w_j = 0,
// and gscale = max_j ||x_j' Y||/n (the score at the null model), so kkt is a
// relative stationarity residual. gap is the relative duality gap
// (primal - dual)/primal, initially using s R, s = min(1, lambda / max_j
// ||g_j||/w_j) (unavailable for a free row or zero lambda).
namespace {
typedef Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> RowMat;
struct MgState {
  const Eigen::MatrixXd& X; const Eigen::VectorXd& c; const Eigen::VectorXd& w;
  RowMat& B; Eigen::MatrixXd& R; int n; int K;
  Eigen::VectorXd g; Eigen::VectorXd z;
  // Covariance mode (no residual kept): with the Gram matrix Gm = X'X / n,
  // g_j = xy_j - sum_{k active} Gm(k, j) B_k, where xy = X'Y / n.
  bool cov = false;
  Eigen::MatrixXd xy;                       // X'Y / n (p x K)
  Eigen::MatrixXd Gm;                       // X'X / n (p x p), only in covariance mode
  const std::vector<int>* actp = nullptr;
  std::vector<char> has;                    // Gram column j is computed
  const Eigen::MatrixXd* Yp = nullptr;
  void ensure_col(int j) {
    if (!has[j]) { Gm.col(j) = X.transpose() * X.col(j) / (double)n; has[j] = 1; }
  }
  // Switch to covariance mode: the Gram columns of the active rows are needed.
  void to_cov() { for (int k : *actp) ensure_col(k); cov = true; }
  // Switch to residual mode: rebuild the residual exactly from B.
  void to_naive() {
    R = *Yp;
    for (int k : *actp) R.noalias() -= X.col(k) * B.row(k);
    cov = false;
  }
  MgState(const Eigen::MatrixXd& X_, const Eigen::VectorXd& c_, const Eigen::VectorXd& w_,
          RowMat& B_, Eigen::MatrixXd& R_)
    : X(X_), c(c_), w(w_), B(B_), R(R_), n((int)X_.rows()), K((int)R_.cols()),
      g(R_.cols()), z(R_.cols()) {}
  // Exact block update of predictor j; returns c_j ||change||.
  double update(int j, double lam) {
    if (cov) {
      ensure_col(j);
      g = xy.row(j).transpose();
      for (int k : *actp) g.noalias() -= Gm(k, j) * B.row(k).transpose();
    } else {
      g.noalias() = R.transpose() * X.col(j);
      g /= n;
    }
    z = g + c(j) * B.row(j).transpose();
    const double nz = z.norm(), thr = lam * w(j);
    double scale = 0.0;
    if (nz > thr) scale = (1.0 - thr / nz) / c(j);
    // new row = scale * z; change = new - old
    z = scale * z - B.row(j).transpose();
    const double mv = z.norm();
    if (mv > 0.0) {
      if (!cov) R.noalias() -= X.col(j) * z.transpose();
      B.row(j) += z.transpose();
    }
    return c(j) * mv;
  }
};
}

// [[Rcpp::export]]
List mgaussian_bcd_path_cpp(const Eigen::Map<Eigen::MatrixXd> Xm,
                            const Eigen::Map<Eigen::MatrixXd> Ym,
                            Eigen::VectorXd lambda, int nlambda, double lambda_min_ratio,
                            const Eigen::Map<Eigen::VectorXd> pf,
                            double tol, int max_sweeps,
                            double fdev, double devmax, int dfmax, int pmax, int cov_mode = -1) {
  const Eigen::MatrixXd X = Xm;   // column-major copy owned here (n x p)
  const int n = (int)X.rows(), p = (int)X.cols(), K = (int)Ym.cols();
  Eigen::MatrixXd Y = Ym;
  Eigen::VectorXd c(p), w = pf;
  for (int j = 0; j < p; ++j) c(j) = X.col(j).squaredNorm() / n;
  RowMat B = RowMat::Zero(p, K);
  Eigen::MatrixXd R = Y;
  const double yss = Y.squaredNorm();
  MgState st(X, c, w, B, R);
  // Covariance updates (cost O(|active| K) per block, no residual) when n >= p,
  // residual updates (O(nK) per block) otherwise, as glmnet's two modes.
  // The mode can change per outer iteration: covariance updates while the
  // active set is smaller than n/2 (columns of the Gram matrix are formed
  // lazily, n p flops each), residual updates otherwise. n >= p forms the
  // whole Gram matrix at once and stays in covariance mode.
  const bool capable = cov_mode != 0 && p <= 4000;
  std::vector<int> act;
  st.Yp = &Y; st.has.assign(p, 0);
  if (capable) {
    st.xy = (X.transpose() * Y) / (double)n;
    if (n >= p || cov_mode == 1) { st.Gm.noalias() = (X.transpose() * X) / (double)n; st.has.assign(p, 1); }
    else st.Gm.resize(p, p);
  }
  auto decide = [&]() {
    const bool want = capable && (cov_mode == 1 || n >= p || (double)act.size() < 0.5 * n);
    if (want && !st.cov) st.to_cov(); else if (!want && st.cov) st.to_naive();
  };

  // Unpenalized predictors are always active; fit them first.
  std::vector<char> active(p, 0);
  st.actp = &act;
  bool has_unpen = false;
  for (int j = 0; j < p; ++j) if (c(j) > 0 && w(j) == 0.0) { has_unpen = true; active[j] = 1; act.push_back(j); }
  if (has_unpen) {
    for (int s = 0; s < 100000; ++s) {
      double mv = 0.0;
      for (int j : act) mv = std::max(mv, st.update(j, 0.0));
      if (mv < 1e-14) break;
    }
  }
  // Full gradient norms at the current point.
  Eigen::MatrixXd G(p, K);
  Eigen::VectorXd gn(p);
  auto full_grad = [&]() {
    if (st.cov) { G = st.xy; for (int k : act) G.noalias() -= st.Gm.col(k) * B.row(k); }
    else G.noalias() = (X.transpose() * R) / (double)n;
    for (int j = 0; j < p; ++j) gn(j) = c(j) > 0 ? G.row(j).norm() : 0.0;
  };
  full_grad();
  double gscale = 0.0;
  { Eigen::MatrixXd G0 = (X.transpose() * Y) / (double)n;
    for (int j = 0; j < p; ++j) if (c(j) > 0) gscale = std::max(gscale, G0.row(j).norm());
    if (!(gscale > 0)) gscale = 1.0; }

  if (lambda.size() == 0) {
    double lmax = 0.0;
    for (int j = 0; j < p; ++j) if (c(j) > 0 && w(j) > 0) lmax = std::max(lmax, gn(j) / w(j));
    if (!(lmax > 0)) Rcpp::stop("every predictor is orthogonal to the responses or unpenalized; no lambda path");
    lambda = Eigen::VectorXd(nlambda);
    const double step = nlambda > 1 ? std::log(lambda_min_ratio) / (nlambda - 1) : 0.0;
    for (int l = 0; l < nlambda; ++l) lambda(l) = lmax * std::exp(step * l);
    lambda(0) = lmax;
  }
  const int L = (int)lambda.size();
  // Relative stationarity residual at the current B, from the current gradient G, gn.
  auto kkt_at = [&](double lam) {
    double r = 0.0;
    for (int j = 0; j < p; ++j) {
      if (!(c(j) > 0)) continue;
      const double bn = B.row(j).norm();
      double rj;
      if (w(j) == 0.0) rj = gn(j);
      else if (bn > 0) rj = (G.row(j).transpose() - (lam * w(j) / bn) * B.row(j).transpose()).norm();
      else rj = std::max(gn(j) - lam * w(j), 0.0);
      r = std::max(r, rj);
    }
    return r / gscale;
  };
  // For a feasible dual sR, expand the gap as a squared residual
  // plus rowwise slack. This avoids subtracting nearly equal objectives.
  // Y = XB + R, so <Y,R>/n = sum_j B_j' g_j + ||R||^2/n.
  const bool penalized = w.minCoeff() > 0;
  auto relative_gap = [&](double lam, double rss, double prim) {
    if (!penalized || lam <= 0 || !gn.allFinite()) return std::numeric_limits<double>::quiet_NaN();
    double m = 0;
    for (int j = 0; j < p; ++j) m = std::max(m, gn(j) / w(j));
    const double s = m > lam ? lam / m : 1.0;
    double gap = 0.5 * (1 - s) * (1 - s) * rss / n;
    for (int j : act)
      gap += std::max(lam * w(j) * B.row(j).norm() - s * B.row(j).dot(G.row(j)), 0.0);
    return gap / std::max(prim, 1e-300);
  };
  // A nearly zero residual is particularly sensitive to rescaling.
  // Fit the equalities X_A' U/n = lambda w_j B_j/||B_j|| on the active
  // rows by correcting R in span(X_A). This only proposes a dual point.
  // Scale it against ALL predictors and evaluate its own gap from scratch.
  // Skip large or singular systems. No change to B or the KKT test.
  auto improve_gap = [&](double lam, double prim, double& gap) {
    std::vector<int> idx;
    for (int j : act) if (B.row(j).squaredNorm() > 0) idx.push_back(j);
    const int q = idx.size();
    if (!q || q > n || q > 256 || double(n) * (q + K) + double(p) * K > 4e6) return;
    Eigen::MatrixXd A(n, q), delta(q, K);
    for (int i = 0; i < q; ++i) {
      const int j = idx[i];
      A.col(i) = X.col(j);
      delta.row(i) = (lam * w(j) / B.row(j).norm()) * B.row(j) - G.row(j);
    }
    Eigen::LLT<Eigen::MatrixXd> factor((A.transpose() * A) / double(n));
    if (factor.info() != Eigen::Success) return;
    factor.matrixL().solveInPlace(delta);
    factor.matrixU().solveInPlace(delta);
    if (!delta.allFinite()) return;
    Eigen::MatrixXd U = R + A * delta;
    Eigen::MatrixXd H = (X.transpose() * U) / double(n);
    if (!H.allFinite()) return;
    double m = 0;
    for (int j = 0; j < p; ++j) m = std::max(m, H.row(j).norm() / w(j));
    const double s = m > lam ? lam / m : 1.0;
    // P(B)-D(sU) = ||R-sU||^2/(2n) + sum_j (lambda w_j ||B_j|| - s <B_j,H_j>).
    double bound = (R - s * U).squaredNorm() / (2.0 * n);
    for (int j : idx)
      bound += std::max(lam * w(j) * B.row(j).norm() - s * B.row(j).dot(H.row(j)), 0.0);
    if (std::isfinite(bound)) gap = std::min(gap, bound / std::max(prim, 1e-300));
  };
  // Direct and covariance updates use the same final score check. In
  // residual mode rebuild R to remove drift before certifying a point.
  const Eigen::VectorXd yssk = Y.colwise().squaredNorm();
  Eigen::VectorXd rssk(K);
  int dual_attempts = 0;
  auto audit = [&](double lam, double& kkt, double& rss, double& prim, double& gap) {
    if (!st.cov) {
      R = Y;
      for (int j : act) R.noalias() -= X.col(j) * B.row(j);
    }
    full_grad();
    double pen = 0;
    for (int j : act) pen += w(j) * B.row(j).norm();
    if (st.cov) {
      // ||R_k||^2 = ||Y_k||^2 - n sum_j B_jk (xy_jk + G_jk).
      for (int k = 0; k < K; ++k) {
        double a = 0.0;
        for (int j : act) a += B(j, k) * (st.xy(j, k) + G(j, k));
        rssk(k) = std::max(yssk(k) - n * a, 0.0);
      }
      // Near interpolation the subtraction above can lose the RSS.
      if (rssk.sum() <= 1e-10 * yss) {
        R = Y;
        for (int j : act) R.noalias() -= X.col(j) * B.row(j);
        rssk = R.colwise().squaredNorm().transpose();
        G.noalias() = (X.transpose() * R) / (double)n;
        for (int j = 0; j < p; ++j) gn(j) = c(j) > 0 ? G.row(j).norm() : 0.0;
      }
    } else rssk = R.colwise().squaredNorm().transpose();
    rss = rssk.sum();
    prim = rss / (2.0 * n) + lam * pen;
    kkt = kkt_at(lam);
    gap = relative_gap(lam, rss, prim);
    // The first candidate can precede a change of support. Permit one
    // more solve when the KKT residual approaches the rounding floor.
    const bool retry = dual_attempts == 1 && kkt <= 64 * std::numeric_limits<double>::epsilon();
    if ((dual_attempts == 0 || retry) && kkt <= tol && gap > tol && std::isfinite(prim)) {
      ++dual_attempts;
      if (st.cov) {
        R = Y;
        for (int j : act) R.noalias() -= X.col(j) * B.row(j);
      }
      improve_gap(lam, prim, gap);
    }
    return std::isfinite(prim) && std::isfinite(kkt) && kkt <= tol &&
      (!penalized || lam <= 0 || (std::isfinite(gap) && gap <= tol));
  };
  std::vector<Eigen::VectorXd> rsskv;
  std::vector<double> kkts, gaps, rsss, objs;
  std::vector<int> dfs, passes;
  std::vector<int> conv;
  std::vector<RowMat> path;
  double lam_prev = lambda(0), dev_prev = 0.0;
  std::vector<char> in_s(p);
  std::vector<int> ever_active;
  std::vector<char> ever(p, 0);
  int nfit = 0;

  for (int l = 0; l < L; ++l) {
    const double lam = lambda(l);
    dual_attempts = 0;
    // Strong set: active plus sequential strong rule.
    for (int j = 0; j < p; ++j)
      in_s[j] = (c(j) > 0) && (active[j] || w(j) == 0.0 || gn(j) >= w(j) * (2.0 * lam - lam_prev));
    double tI = std::max(tol * gscale, 1e-15 * gscale);
    long sweeps = 0; bool ok = false;
    double kkt = std::numeric_limits<double>::infinity();
    bool checked = false;
    double rss = 0, prim = 0, gap = 0;
    for (int outer = 0; outer < 200 && sweeps < max_sweeps; ++outer) {
      // 1. cycle the active set to the threshold
      checked = false;
      decide();
      for (;;) {
        double mv = 0.0;
        for (size_t a = 0; a < act.size(); ++a) mv = std::max(mv, st.update(act[a], lam));
        ++sweeps;
        if (mv <= std::max(tI, std::numeric_limits<double>::epsilon() * gscale) ||
            sweeps >= max_sweeps) break;
      }
      // 2. one pass over the strong set; new nonzero rows join the active set
      bool joined = false;
      for (int j = 0; j < p; ++j) {
        if (!in_s[j] || active[j]) continue;
        st.update(j, lam);
        if (B.row(j).squaredNorm() > 0) { active[j] = 1; act.push_back(j); joined = true; }
      }
      if (joined) { std::sort(act.begin(), act.end()); continue; }
      // Reuse the full scan for screening, the KKT check and the gap.
      ok = audit(lam, kkt, rss, prim, gap);
      checked = true;
      bool violated = false;
      for (int j = 0; j < p; ++j)
        if (c(j) > 0 && !in_s[j] && gn(j) > w(j) * lam * (1.0 + 1e-12)) { in_s[j] = 1; violated = true; }
      if (violated) continue;
      if (ok) break;
      // Continue at this lambda with the current active rows. The measured
      // error controls the next scan, never the acceptance criteria.
      const double error = std::isfinite(gap) ? std::max(kkt, gap) : kkt;
      tI *= std::max(0.001, std::min(0.5, 0.75 * tol / error));
      if (tI < 1e-18 * gscale) break;
    }
    if (!checked) ok = audit(lam, kkt, rss, prim, gap);
    int df = 0;
    std::vector<int> keep;
    for (int j : act) {
      const bool present = B.row(j).squaredNorm() > 0;
      if (present || w(j) == 0.0) keep.push_back(j); else active[j] = 0;
      if (present) {
        ++df;
        if (!ever[j]) { ever[j] = 1; ever_active.push_back(j); }
      }
    }
    act.swap(keep);
    rsskv.push_back(rssk);
    kkts.push_back(kkt); gaps.push_back(gap); rsss.push_back(rss); objs.push_back(prim);
    dfs.push_back(df); passes.push_back((int)sweeps); conv.push_back(ok ? 1 : 0);
    path.push_back(B);
    ++nfit;
    lam_prev = lam;
    // Path truncation on the pooled deviance 1 - rss/||Y||^2 (fdev, devmax) and on
    // dfmax/pmax; glmnet's multi-response rule differs in detail (its paths can be a
    // few points longer), see ?sparsenal. Active only for an automatic lambda path.
    const double dev = yss > 0 ? 1.0 - rss / yss : 1.0;
    const int mnl = std::min(5, L);
    if ((int)ever_active.size() > pmax) break;
    if (dfmax > 0 && df > dfmax) break;
    if (l + 1 >= mnl) {
      if (dev - dev_prev < fdev * dev || dev > devmax) break;
    }
    dev_prev = dev;
  }

  Rcpp::NumericVector beta((R_xlen_t)p * K * nfit);
  for (int l = 0; l < nfit; ++l)
    for (int k = 0; k < K; ++k)
      for (int j = 0; j < p; ++j) beta[(R_xlen_t)l * p * K + (R_xlen_t)k * p + j] = path[l](j, k);
  beta.attr("dim") = Rcpp::IntegerVector::create(p, K, nfit);
  Rcpp::NumericMatrix rssk_m(nfit, K);
  for (int l = 0; l < nfit; ++l) for (int k = 0; k < K; ++k) rssk_m(l, k) = rsskv[l](k);
  return List::create(_["beta"] = beta, _["rss_by_response"] = rssk_m, _["lambda"] = Rcpp::NumericVector(lambda.data(), lambda.data() + nfit),
                      _["df"] = Rcpp::wrap(dfs), _["kkt"] = Rcpp::wrap(kkts), _["gap"] = Rcpp::wrap(gaps),
                      _["npasses"] = Rcpp::wrap(passes), _["converged"] = Rcpp::wrap(conv),
                      _["rss"] = Rcpp::wrap(rsss), _["objective"] = Rcpp::wrap(objs));
}

// ---- twin_lambda_max -----------------------------------------------------
// True-loss zero thresholds for TWIN GLM paths.
//
// Zero is coordinate-wise optimal for column j exactly when, for every b != 0,
//   L(0) <= L_j(b) + lambda rho(|b|),
// where L_j(b) is the (1/2n) deviance after moving coordinate j to b with the
// intercept re-optimized and L(0) is the null (intercept-only) value. Hence
//   lambda_j* = sup_{b != 0} [L(0) - L_j(b)] / rho(|b|),
// and the path head is max_j lambda_j*. A quadratic model of L at the null fit
// understates the gain from a jump when the GLM curvature falls away from the
// null point (binomial), so the head is computed on the true loss: a log-spaced
// grid of |b| in both signs, refined by golden-section search around the best
// grid point (twin_zero_thresholds). twin_zero_head finds the maximum for a
// loss convex in the linear predictor and rules out most columns early.

namespace {

template <class ColumnFn>
Eigen::VectorXd twin_zero_thresholds(ColumnFn column, int p, const Eigen::VectorXd& eta0,
    const Eigen::VectorXd& y, const Eigen::VectorXd& w, int code, double theta,
    double var_power, int variant, double tau) {
  fglm::FamilyParams params; params.theta = theta; params.var_power = var_power;
  sparsenal::TwinPenalty pen{variant, tau, 1e-3};
  const int n = y.size();
  const Eigen::ArrayXd ya = y.array(), wa = w.array();
  // (1/2n) deviance at eta + c (c a scalar intercept shift), re-optimized in c.
  auto loss_reopt = [&](const Eigen::VectorXd& eta) -> double {
    double c = 0.0, lv = std::numeric_limits<double>::infinity();
    for (int it = 0; it < 12; ++it) {
      Eigen::ArrayXd ea = eta.array() + c, mu(n), me(n), va(n);
      if (!fglm::valideta(code, params, ea)) return std::numeric_limits<double>::infinity();
      fglm::linkinv(code, params, ea, mu);
      if (!fglm::validmu(code, params, mu)) return std::numeric_limits<double>::infinity();
      fglm::mu_eta(code, params, ea, me); fglm::variance(code, params, mu, va);
      lv = fglm::dev_sum(code, params, ya, mu, ea, wa) / (2.0 * n);
      const double s1 = (wa * (mu - ya) * me / va).sum(), s2 = (wa * me.square() / va).sum();
      if (!(s2 > 0.0)) break;
      const double dc = -s1 / s2; c += dc;
      if (std::abs(dc) <= 1e-13 * (1.0 + std::abs(c))) {
        Eigen::ArrayXd eb = eta.array() + c, mb(n);
        fglm::linkinv(code, params, eb, mb);
        return fglm::dev_sum(code, params, ya, mb, eb, wa) / (2.0 * n);
      }
    }
    return lv;
  };
  const double L0 = loss_reopt(eta0);
  Eigen::VectorXd out = Eigen::VectorXd::Zero(p);
  const double bmin = 1e-3 * tau, bmax = std::max(5.0, 30.0 * tau);
  const int G = 120;
  for (int j = 0; j < p; ++j) {
    const Eigen::VectorXd col = column(j);
    auto ratio = [&](double b) -> double {
      const double r = pen.rho(std::abs(b));
      if (!(r > 0.0)) return -std::numeric_limits<double>::infinity();
      return (L0 - loss_reopt(eta0 + col * b)) / r;
    };
    double best = 0.0, best_lb = std::log(bmin); int best_sign = 1;
    for (int sgn = -1; sgn <= 1; sgn += 2)
      for (int g = 0; g < G; ++g) {
        const double lb = std::log(bmin) + (std::log(bmax) - std::log(bmin)) * g / (G - 1.0);
        const double r = ratio(sgn * std::exp(lb));
        if (r > best) { best = r; best_lb = lb; best_sign = sgn; }
      }
    // golden-section refinement on log|b| around the best grid point
    const double h = (std::log(bmax) - std::log(bmin)) / (G - 1.0);
    double lo = best_lb - h, hi = best_lb + h;
    const double gr = 0.5 * (std::sqrt(5.0) - 1.0);
    double c1 = hi - gr * (hi - lo), c2 = lo + gr * (hi - lo);
    double f1 = ratio(best_sign * std::exp(c1)), f2 = ratio(best_sign * std::exp(c2));
    for (int it = 0; it < 40; ++it) {
      if (f1 > f2) { hi = c2; c2 = c1; f2 = f1; c1 = hi - gr * (hi - lo); f1 = ratio(best_sign * std::exp(c1)); }
      else { lo = c1; c1 = c2; f1 = f2; c2 = lo + gr * (hi - lo); f2 = ratio(best_sign * std::exp(c2)); }
    }
    out(j) = std::max({best, f1, f2, 0.0});
  }
  return out;
}

// The largest of lambda_j* / pf_j over the columns with pf_j > 0, without
// computing the others in full. The gain G_j(b) = L(0) - L_j(b) is concave in b
// (the profile over the intercept of a convex loss is convex), G_j(0) = 0 and
// G_j'(0) = -g_j. It is therefore positive only on the side of -g_j, and the
// tangents at the points evaluated so far bound it from above. A column is
// dropped once this bound, divided by rho on a fine grid, cannot exceed the
// best value found; the point of the largest bound is evaluated next. Columns
// that can reach the best value are refined as in twin_zero_thresholds.
// Needs a loss convex in eta as computed, which excludes probit and cloglog
// (their fitted probabilities are capped). Returns -1 when an intercept is not found.
template <class ColumnFn>
double twin_zero_head(ColumnFn column, int p, const Eigen::VectorXd& eta0, const Eigen::VectorXd& y,
    const Eigen::VectorXd& w, int code, double theta, double var_power, int variant, double tau,
    const Eigen::VectorXd& pf) {
  fglm::FamilyParams params; params.theta = theta; params.var_power = var_power;
  sparsenal::TwinPenalty pen{variant, tau, 1e-3};
  const int n = y.size();
  const double inf = std::numeric_limits<double>::infinity();
  const Eigen::ArrayXd ya = y.array(), wa = w.array();
  Eigen::ArrayXd ea(n), mu(n), me(n), va(n), sc(n);
  const bool canonical = code == fglm::FAM_BINOMIAL_LOGIT || code == fglm::FAM_POISSON_LOG;
  // Loss at eta0 + b col with the intercept shift c optimized from its given
  // value; slope = derivative of the profile in b. The score in c increases
  // with c, so its sign brackets the root; steps outside the bracket bisect.
  // Newton steps, with the secant slope of the score when the information is
  // only the expected one. NaN when the root is not found.
  auto profile = [&](const Eigen::VectorXd& col, double b, double& c, double& slope) -> double {
    double lo = -inf, hi = inf, width = 1.0, cp = 0.0, sp = 0.0;
    bool ok = false;
    for (int it = 0; it < 150; ++it) {
      ea = eta0.array() + b * col.array() + c;
      if (!fglm::valideta(code, params, ea)) return inf;
      fglm::linkinv(code, params, ea, mu);
      if (!fglm::validmu(code, params, mu)) return inf;
      fglm::mu_eta(code, params, ea, me); fglm::variance(code, params, mu, va);
      sc = wa * (mu - ya) * me / va;
      const double s1 = sc.sum();
      double s2 = (wa * me.square() / va).sum();
      if (!std::isfinite(s1)) return inf;
      if (!canonical && it > 0 && (s1 - sp) / (c - cp) > 0.0) s2 = (s1 - sp) / (c - cp);
      cp = c; sp = s1;
      (s1 > 0.0 ? hi : lo) = c;
      double cn = s2 > 0.0 ? c - s1 / s2 : c + (s1 > 0.0 ? -width : width);
      if (std::abs(cn - c) <= 1e-11 * (1.0 + std::abs(c)) || s1 == 0.0) { ok = true; break; }
      if (std::isinf(lo) || std::isinf(hi)) {
        if (it > 2 || std::abs(cn - c) > width) cn = c + (cn > c ? width : -width);
        width *= 2.0;
      } else if (!(cn > lo && cn < hi) || it % 3 == 2) cn = 0.5 * (lo + hi);
      if (cn == c || hi - lo <= 1e-12 * (1.0 + std::abs(c))) { ok = true; break; }
      c = cn;
    }
    if (!ok) return std::numeric_limits<double>::quiet_NaN();
    slope = (sc * col.array()).sum() / n;
    return fglm::dev_sum(code, params, ya, mu, ea, wa) / (2.0 * n);
  };
  const Eigen::VectorXd zero = Eigen::VectorXd::Zero(n);
  double c0 = 0.0, unused = 0.0;
  const double L0 = profile(zero, 0.0, c0, unused);
  if (!std::isfinite(L0)) return -1.0;
  const Eigen::VectorXd r0 = sc.matrix() / n;
  Eigen::VectorXd g(p);
  std::vector<int> order;
  for (int j = 0; j < p; ++j) if (pf.size() == 0 || pf(j) > 0.0) { g(j) = column(j).dot(r0); order.push_back(j); }
  auto fac = [&](int j) { return pf.size() ? pf(j) : 1.0; };
  std::sort(order.begin(), order.end(), [&](int a, int b) { return std::abs(g(a)) / fac(a) > std::abs(g(b)) / fac(b); });
  const int G = 600;
  // One step of the 120-point grid of twin_zero_thresholds past its end, which
  // its refinement can reach.
  const double lmin = std::log(1e-3 * tau), lend = std::log(std::max(5.0, 30.0 * tau));
  const double lmax = lend + (lend - lmin) / 119.0, h = (lmax - lmin) / (G - 1.0);
  Eigen::ArrayXd grid(G), rho(G), bound(G);
  for (int i = 0; i < G; ++i) { grid(i) = std::exp(lmin + h * i); rho(i) = pen.rho(grid(i)); }
  double best = 0.0;
  for (int j : order) {
    if (g(j) == 0.0) continue;
    Rcpp::checkUserInterrupt();
    const Eigen::VectorXd col = column(j);
    const double sign = g(j) > 0.0 ? -1.0 : 1.0, scale = 1.0 / fac(j);
    bound = std::abs(g(j)) * grid;
    // The ratio tends to |g_j| / rho'(0) as b goes to zero.
    double c = c0, mine = scale * std::abs(g(j)) / pen.rho_prime(0.0); int at = 0;
    best = std::max(best, mine);
    bool in = false;
    for (int k = 0; k < 40; ++k) {
      int i; const double top = scale * (bound / rho).maxCoeff(&i);
      if (top <= best * (1.0 - 1e-3)) break;
      double slope; c = std::isfinite(c) ? c : c0;
      const double gain = L0 - profile(col, sign * grid(i), c, slope);
      if (std::isnan(gain)) return -1.0;
      // G(0) = 0, so a concave G stays negative past a point where it is.
      if (!(gain > 0.0)) {
        if (i == 0) break;
        bound.tail(G - i).setConstant(-inf);
      }
      if (!std::isfinite(gain)) { c = c0; continue; }
      if (scale * gain / rho(i) > mine) { mine = scale * gain / rho(i); at = i; }
      best = std::max(best, mine);
      in = mine > best * (1.0 - 1e-3);
      if (top <= mine * (1.0 + 1e-6)) break;
      // A tangent of G lies above G(0) = 0; one that does not comes from a
      // score lost to underflow at an extreme predictor.
      const double up = -sign * slope;
      if (gain - up * grid(i) >= -1e-12 * (1.0 + std::abs(gain))) bound = bound.min(gain + up * (grid - grid(i)));
      else bound(i) = -inf;
    }
    if (!in) continue;
    // Golden-section search on log b around the best grid point.
    const double gr = 0.5 * (std::sqrt(5.0) - 1.0);
    auto ratio = [&](double lb) { double cc = c0, s; const double b = std::exp(lb);
      const double v = L0 - profile(col, sign * b, cc, s); return std::isfinite(v) ? scale * v / pen.rho(b) : -inf; };
    double lo = lmin + h * std::max(at - 1, 0), hi = lmin + h * std::min(at + 1, G - 1);
    double c1 = hi - gr * (hi - lo), c2 = lo + gr * (hi - lo), f1 = ratio(c1), f2 = ratio(c2);
    for (int it = 0; it < 30; ++it) {
      if (f1 > f2) { hi = c2; c2 = c1; f2 = f1; c1 = hi - gr * (hi - lo); f1 = ratio(c1); }
      else { lo = c1; c1 = c2; f1 = f2; c2 = lo + gr * (hi - lo); f2 = ratio(c2); }
    }
    best = std::max(best, std::max(f1, f2));
  }
  return best;
}

}  // namespace

// Dense standardized design (columns already centered and scaled).
// [[Rcpp::export]]
Eigen::VectorXd twin_glm_zero_thresholds_dense_cpp(const Eigen::Map<Eigen::MatrixXd> X,
    Eigen::VectorXd eta0, Eigen::VectorXd y, Eigen::VectorXd w, int code, double theta,
    double var_power, int variant, double tau) {
  auto column = [&](int j) -> Eigen::VectorXd { return X.col(j); };
  return twin_zero_thresholds(column, X.cols(), eta0, y, w, code, theta, var_power, variant, tau);
}

// Sparse raw design with column center and scale: column j = (X_j - center_j) / scale_j.
// [[Rcpp::export]]
Eigen::VectorXd twin_glm_zero_thresholds_sparse_cpp(const Eigen::Map<Eigen::SparseMatrix<double>> X,
    Eigen::VectorXd center, Eigen::VectorXd scale, Eigen::VectorXd eta0, Eigen::VectorXd y,
    Eigen::VectorXd w, int code, double theta, double var_power, int variant, double tau) {
  const int n = X.rows();
  auto column = [&](int j) -> Eigen::VectorXd {
    Eigen::VectorXd c = Eigen::VectorXd::Constant(n, -center(j));
    for (Eigen::Map<Eigen::SparseMatrix<double>>::InnerIterator it(X, j); it; ++it) c(it.row()) += it.value();
    return c / scale(j);
  };
  return twin_zero_thresholds(column, X.cols(), eta0, y, w, code, theta, var_power, variant, tau);
}

// Path heads: the largest threshold over the columns, each divided by its
// penalty factor (pf empty: 1).
// [[Rcpp::export]]
double twin_glm_zero_head_dense_cpp(const Eigen::Map<Eigen::MatrixXd> X, Eigen::VectorXd eta0, Eigen::VectorXd y,
    Eigen::VectorXd w, int code, double theta, double var_power, int variant, double tau, Eigen::VectorXd pf) {
  auto column = [&](int j) -> Eigen::VectorXd { return X.col(j); };
  return twin_zero_head(column, X.cols(), eta0, y, w, code, theta, var_power, variant, tau, pf);
}

// [[Rcpp::export]]
double twin_glm_zero_head_sparse_cpp(const Eigen::Map<Eigen::SparseMatrix<double>> X, Eigen::VectorXd center,
    Eigen::VectorXd scale, Eigen::VectorXd eta0, Eigen::VectorXd y, Eigen::VectorXd w, int code, double theta,
    double var_power, int variant, double tau, Eigen::VectorXd pf) {
  const int n = X.rows();
  auto column = [&](int j) -> Eigen::VectorXd {
    Eigen::VectorXd c = Eigen::VectorXd::Constant(n, -center(j));
    for (Eigen::Map<Eigen::SparseMatrix<double>>::InnerIterator it(X, j); it; ++it) c(it.row()) += it.value();
    return c / scale(j);
  };
  return twin_zero_head(column, X.cols(), eta0, y, w, code, theta, var_power, variant, tau, pf);
}

// ---- additive ------------------------------------------------------------
// Gaussian additive block coordinate descent with original-data acceptance audits.
// Adapted from the validated sparsenal compiled additive prototype (GPL >= 2).
// Original implementation; no third-party algorithm source is copied here.
namespace {
using Vec = std::vector<double>;
constexpr double eps = std::numeric_limits<double>::epsilon();

double norm2(const Vec& x) {
    double scale=0; for(double v:x) scale=std::max(scale,std::abs(v));
    if(scale==0) return 0;
    long double sum=0; for(double v:x) {double u=v/scale;sum+=(long double)u*u;}
    return scale*std::sqrt((double)sum);
}
double squared(const Vec& x) {
    long double sum=0; for(double v:x)sum+=(long double)v*v;return (double)sum;
}
double penalty_value(double r,int penalty,double lambda,double gamma,double tau) {
    if(penalty==0)return lambda*r;
    if(penalty==1)return r<=gamma*lambda ? lambda*r-r*r/(2*gamma) : gamma*(lambda*lambda)/2;
    double u=r/tau;
    if(u<=1.5)return lambda*tau/2*(2*u-u*u);
    if(u<=2){double z=u-2;return lambda*tau/2*(z*z+.5);}
    return lambda*tau/4;
}
double radial(double s,int penalty,double lambda,double gamma,double tau) {
    if(penalty==0)return std::max(0.0,s-lambda);
    double candidates[6];int count=0;candidates[count++]=0;
    if(penalty==1) {
        double bend=gamma*lambda;
        // The piecewise closed-form minimizer supplies the interior candidate.
        double r=s<=lambda?0:(s>=bend?s:(s-lambda)/(1-1/gamma));
        if(r>0 && r<bend)candidates[count++]=r;
        candidates[count++]=bend;
        candidates[count++]=std::max(bend,s);
    } else {
        double a=1.5*tau,b=2*tau,den=1-lambda/tau;
        if(den>0){double r=(s-lambda)/den;if(r>0 && r<a)candidates[count++]=r;}
        candidates[count++]=a;
        double r=(s+2*lambda)/(1+lambda/tau);
        if(r>a && r<b)candidates[count++]=r;
        candidates[count++]=b;candidates[count++]=std::max(b,s);
    }
    // Compare a fixed, already ordered set. Keeping the boundary candidates
    // preserves the original smallest-radius rule for floating-point ties.
    double best=0,best_value=.5*s*s+penalty_value(0,penalty,lambda,gamma,tau);
    for(int i=1;i<count;++i) {
        double r=candidates[i];if(!std::isfinite(r) || r<0)continue;
        double d=r-s,value=.5*d*d+penalty_value(r,penalty,lambda,gamma,tau);
        if(value<best_value || (value==best_value && r<best)){best=r;best_value=value;}
    }
    return best;
}
Vec structure_prox(const Vec& v,const Vec& s,double mu,Rcpp::Function fallback,int& fallbacks) {
    Vec z=v; if(mu==0)return z;
    Vec scaled,weighted;bool any=false;
    for(size_t k=0;k<s.size();++k)if(s[k]>0){
        any=true;scaled.push_back(v[k]/std::sqrt(s[k]));weighted.push_back(std::sqrt(s[k])*v[k]);
    }
    if(!any)return z;
    if(norm2(scaled)<=mu){for(size_t k=0;k<s.size();++k)if(s[k]>0)z[k]=0;return z;}
    auto equation=[&](double h){
        Vec values;values.reserve(s.size());
        for(size_t k=0;k<s.size();++k)if(s[k]>0)values.push_back(std::sqrt(s[k])*v[k]/(h+mu*s[k]));
        return norm2(values)-1;
    };
    double f0=equation(0);
    if(f0<=0){for(size_t k=0;k<s.size();++k)if(s[k]>0)z[k]=0;return z;}
    double upper=norm2(weighted);
    if(!std::isfinite(upper)||upper<=0)Rcpp::stop("Curvature proximal root is not representable");
    double fu=equation(upper);
    while(fu>0 && upper<=std::numeric_limits<double>::max()/2){upper*=2;fu=equation(upper);}
    if(!std::isfinite(fu)||fu>0)Rcpp::stop("Could not bracket curvature proximal root");
    double lo=0,hi=upper,fl=f0,fh=fu;
    double tolerance=std::max(1e-14,1e-13*upper);
    for(int it=0;it<200 && hi-lo>tolerance;++it) {
        double mid=lo+(hi-lo)/2;if(mid==lo||mid==hi)break;
        double fm=equation(mid);if(fm>0){lo=mid;fl=fm;}else{hi=mid;fh=fm;}
    }
    // Near a zero root, retain the reference uniroot endpoint convention.
    if(lo==0) {
        ++fallbacks;
        return Rcpp::as<Vec>(fallback(Rcpp::wrap(v),Rcpp::wrap(s),mu));
    }
    double h=std::abs(fl)<std::abs(fh)?lo:hi;
    for(size_t k=0;k<s.size();++k)if(s[k]>0)z[k]=v[k]*h/(h+mu*s[k]);
    return z;
}
Vec block_update(const Vec& v,const Vec& s,double mu,double lambda,int penalty,
                 double gamma,double tau,Rcpp::Function fallback,int& fallbacks) {
    Vec z=structure_prox(v,s,mu,fallback,fallbacks);double n=norm2(z);
    if(n==0)return z;
    double r=radial(n,penalty,lambda,gamma,tau);
    double factor=penalty==0 ? (n<=lambda?0:1-lambda/n) : r/n;
    for(double& a:z)a*=factor;
    return z;
}
double block_value(const Vec& z,const Vec& v,const Vec& s,double mu,double lambda,int penalty,double gamma,double tau) {
    Vec d(z.size()),rough(z.size());
    for(size_t k=0;k<z.size();++k){d[k]=z[k]-v[k];rough[k]=std::sqrt(s[k])*z[k];}
    return .5*squared(d)+mu*norm2(rough)+penalty_value(norm2(z),penalty,lambda,gamma,tau);
}

struct ConvexAudit {
    double objective,dual,gap,relative_gap,fixed_point,dual_scale,dual_feasibility;
};
ConvexAudit convex_audit(const Vec& theta,const Vec& b,const Vec& residual,
    const Vec& score,const std::vector<std::vector<int>>& index,
    const std::vector<Vec>& roughness,double objective,double lambda,double mu,
    Rcpp::Function fallback,int& fallbacks) {
    const double theta_norm=norm2(theta);
    const double denominator=std::max(1.0,theta_norm);
    double fixed=0;
    for(size_t j=0;j<index.size();++j) {
        Vec z(index[j].size()),v(index[j].size());
        for(size_t k=0;k<z.size();++k) {
            z[k]=theta[index[j][k]];
            v[k]=z[k]+score[index[j][k]];
        }
        Vec update=block_update(v,roughness[j],mu,lambda,0,3,1,fallback,fallbacks);
        for(size_t k=0;k<z.size();++k)z[k]-=update[k];
        fixed=std::max(fixed,norm2(z)/denominator);
    }
    auto violation=[&](double scale) {
        double maximum=0;
        for(size_t j=0;j<index.size();++j) {
            Vec v(index[j].size());
            for(size_t k=0;k<v.size();++k)v[k]=scale*score[index[j][k]];
            Vec prox=structure_prox(v,roughness[j],mu,fallback,fallbacks);
            maximum=std::max(maximum,norm2(prox)/lambda);
        }
        return maximum;
    };
    double lo=0,hi=1;
    if(violation(1)<=1)lo=1;
    else for(int i=0;i<45;++i) {
        double mid=(lo+hi)/2;
        if(violation(mid)<=1)lo=mid;else hi=mid;
    }
    const double dual_scale=lo*(1-1e-12);
    long double dot=0,norm=0;
    for(size_t i=0;i<b.size();++i) {
        const double u=dual_scale*residual[i];
        dot+=(long double)b[i]*u;
        norm+=(long double)u*u;
    }
    const double dual=(double)(dot-0.5L*norm);
    const double gap=objective-dual;
    return {objective,dual,gap,
        gap/std::max({1.0,std::abs(objective),std::abs(dual)}),
        fixed,dual_scale,violation(dual_scale)};
}

std::vector<std::vector<int>> parse_groups(Rcpp::List groups,int q) {
    std::vector<std::vector<int>> index(groups.size());
    for(R_xlen_t j=0;j<groups.size();++j) {
        Rcpp::IntegerVector ix=groups[j];
        index[j].reserve(ix.size());
        for(int k:ix) {
            if(k<1 || k>q)Rcpp::stop("Invalid group index");
            index[j].push_back(k-1);
        }
    }
    return index;
}

} // anonymous namespace

// [[Rcpp::export(.sam_radial_cpp)]]
Rcpp::NumericVector sam_radial_cpp(Rcpp::NumericVector values,double lambda,int penalty,double gamma,double tau) {
    Rcpp::NumericVector out(values.size());
    for(R_xlen_t i=0;i<values.size();++i)out[i]=radial(values[i],penalty,lambda,gamma,tau);
    return out;
}
// [[Rcpp::export(.sam_structure_cpp)]]
Rcpp::NumericVector sam_structure_cpp(Rcpp::NumericVector v,Rcpp::NumericVector s,double mu,Rcpp::Function fallback) {
    int count=0;return Rcpp::wrap(structure_prox(Rcpp::as<Vec>(v),Rcpp::as<Vec>(s),mu,fallback,count));
}

// [[Rcpp::export(.sam_convex_audit_cpp)]]
Rcpp::List sam_convex_audit_cpp(Rcpp::NumericVector theta,
    Rcpp::NumericVector b,Rcpp::NumericVector residual,Rcpp::NumericVector score,
    Rcpp::List groups,Rcpp::List roughness,double objective,double lambda,double mu,
    Rcpp::Function curvature_fallback) {
    if(theta.size()!=score.size() || b.size()!=residual.size() ||
       groups.size()!=roughness.size() || lambda<=0)
        Rcpp::stop("Invalid convex audit dimensions or lambda");
    std::vector<std::vector<int>> index=parse_groups(groups,theta.size());
    std::vector<Vec> s(groups.size());
    for(R_xlen_t j=0;j<groups.size();++j) {
        s[j]=Rcpp::as<Vec>(roughness[j]);
        if(s[j].size()!=index[j].size())Rcpp::stop("Invalid convex audit block dimensions");
    }
    int fallbacks=0;
    ConvexAudit a=convex_audit(Rcpp::as<Vec>(theta),Rcpp::as<Vec>(b),
        Rcpp::as<Vec>(residual),Rcpp::as<Vec>(score),index,s,objective,lambda,mu,
        curvature_fallback,fallbacks);
    return Rcpp::List::create(Rcpp::Named("objective")=a.objective,
        Rcpp::Named("dual")=a.dual,Rcpp::Named("gap")=a.gap,
        Rcpp::Named("relative_gap")=a.relative_gap,
        Rcpp::Named("fixed_point")=a.fixed_point,
        Rcpp::Named("dual_scale")=a.dual_scale,
        Rcpp::Named("dual_feasibility")=a.dual_feasibility);
}

// [[Rcpp::export(.sam_fit_cpp)]]
Rcpp::List sam_fit_cpp(Rcpp::NumericMatrix A,Rcpp::NumericVector b,
    Rcpp::List groups,Rcpp::List roughness,Rcpp::List diagonal,
    Rcpp::Nullable<Rcpp::NumericMatrix> gram,Rcpp::Nullable<Rcpp::NumericVector> h_in,
    Rcpp::NumericVector start,double lambda,double mu,int penalty,double gamma,double tau,
    double tol,int maxit,double gram_error,Rcpp::Function direct_gate,Rcpp::Function curvature_fallback) {
    const int n=A.nrow(),q=A.ncol(),ng=groups.size();const double* ap=A.begin();
    if(n<1 || q<1 || ng<1 || penalty<0 || penalty>2 ||
       !std::isfinite(lambda) || lambda<=0 || !std::isfinite(mu) || mu<0 ||
       !std::isfinite(gamma) || gamma<=1 || !std::isfinite(tau) || tau<=0 ||
       !std::isfinite(tol) || tol<=0 || !std::isfinite(gram_error) || gram_error<0)
        Rcpp::stop("Invalid additive solver dimensions or parameters");
    const bool cached=gram.isNotNull();
    Rcpp::NumericMatrix G=cached?Rcpp::as<Rcpp::NumericMatrix>(gram):Rcpp::NumericMatrix(0,0);
    Rcpp::NumericVector h=cached?Rcpp::as<Rcpp::NumericVector>(h_in):Rcpp::NumericVector(0);
    if(start.size()!=q || b.size()!=n || roughness.size()!=ng || diagonal.size()!=ng || maxit<1)
        Rcpp::stop("Invalid compiled solver dimensions");
    if(cached && (G.nrow()!=q || G.ncol()!=q || h.size()!=q))Rcpp::stop("Invalid Gram dimensions");
    std::vector<std::vector<int>> index(ng);std::vector<Vec> s(ng);std::vector<Rcpp::NumericMatrix> D;
    D.reserve(ng);
    for(int j=0;j<ng;++j) {
        Rcpp::IntegerVector ix=groups[j];index[j].reserve(ix.size());
        for(int k:ix){if(k<1||k>q)Rcpp::stop("Invalid group index");index[j].push_back(k-1);}
        s[j]=Rcpp::as<Vec>(roughness[j]);D.push_back(Rcpp::as<Rcpp::NumericMatrix>(diagonal[j]));
        if(s[j].size()!=index[j].size() || D[j].nrow()!=(int)s[j].size() || D[j].ncol()!=(int)s[j].size())
            Rcpp::stop("Invalid block dimensions");
    }
    Vec theta(start.begin(),start.end()),residual(n),direct(n),score(q);
    auto reconstruct=[&](Vec& r){
        std::copy(b.begin(),b.end(),r.begin());
        for(int k=0;k<q;++k)if(theta[k]!=0){const double* col=ap+(size_t)n*k;double t=theta[k];for(int i=0;i<n;++i)r[i]-=col[i]*t;}
    };
    auto refresh_score=[&](){
        if(cached){std::copy(h.begin(),h.end(),score.begin());
            for(int k=0;k<q;++k)if(theta[k]!=0){const double* col=G.begin()+(size_t)q*k;for(int i=0;i<q;++i)score[i]-=col[i]*theta[k];}}
        else for(int k=0;k<q;++k){const double* col=ap+(size_t)n*k;long double v=0;for(int i=0;i<n;++i)v+=(long double)col[i]*direct[i];score[k]=(double)v;}
    };
    auto block=[&](int j){Vec z(index[j].size());for(size_t k=0;k<z.size();++k)z[k]=theta[index[j][k]];return z;};
    auto objective=[&](){double value=.5*squared(direct);
        for(int j=0;j<ng;++j){Vec z=block(j),rough(z.size());for(size_t k=0;k<z.size();++k)rough[k]=std::sqrt(s[j][k])*z[k];
            value+=mu*norm2(rough)+penalty_value(norm2(z),penalty,lambda,gamma,tau);}return value;};
    reconstruct(residual);direct=residual;if(cached)refresh_score();
    double obj=objective();bool artifact=false,converged=false;
    int iteration=0,rejections=0,fallbacks=0,gate_calls=0,inner_convex_checks=0;
    Vec trace,allowances;trace.reserve(maxit);allowances.reserve(maxit);
    for(int iter=0;iter<maxit;++iter) {
        if(iter%25==0)Rcpp::checkUserInterrupt();
        double old_obj=obj,change=0,allowance=0;
        for(int j=0;j<ng;++j) {
            Vec z=block(j),v=z;
            for(size_t k=0;k<v.size();++k) {
                int col=index[j][k];double a;
                if(cached)a=score[col];else{long double sum=0;const double* ac=ap+(size_t)n*col;
                    for(int i=0;i<n;++i) sum+=(long double)ac[i]*residual[i];
                    a=(double)sum;}
                v[k]+=a;
            }
            Vec updated=block_update(v,s[j],mu,lambda,penalty,gamma,tau,curvature_fallback,fallbacks);
            Vec delta(z.size());for(size_t k=0;k<z.size();++k)delta[k]=updated[k]-z[k];
            change=std::max(change,norm2(delta));
            if(penalty!=0) {
                double before=block_value(z,v,s[j],mu,lambda,penalty,gamma,tau);
                double after=block_value(updated,v,s[j],mu,lambda,penalty,gamma,tau);
                double a=.5*gram_error*squared(delta);allowance+=a;
                if(after-before>100*eps*std::max({1.0,std::abs(before),std::abs(after),std::abs(old_obj)})+a)artifact=true;
            }
            for(size_t k=0;k<delta.size();++k)if(delta[k]!=0) {
                int col=index[j][k];
                if(cached){const double* gc=G.begin()+(size_t)q*col;for(int i=0;i<q;++i)score[i]-=gc[i]*delta[k];}
                else{const double* ac=ap+(size_t)n*col;for(int i=0;i<n;++i)residual[i]-=ac[i]*delta[k];}
            }
            for(size_t k=0;k<z.size();++k)theta[index[j][k]]=updated[k];
        }
        reconstruct(direct);obj=objective();
        if(!std::isfinite(obj))Rcpp::stop("Compiled objective is not finite");
        trace.push_back(obj);allowances.push_back(allowance);iteration=iter+1;
        bool ready=false;
        if(penalty==0) {
            ready=change<=tol*std::max(1.0,norm2(theta));
            // Gram scores are refreshed on every L1 sweep, matching the
            // existing cache-drift control. Residual mode needs a fresh score
            // only when the change test nominates an audit candidate.
            if(cached || ready)refresh_score();
            if(ready) {
                ++inner_convex_checks;
                ConvexAudit audit=convex_audit(theta,Vec(b.begin(),b.end()),direct,
                    score,index,s,obj,lambda,mu,curvature_fallback,fallbacks);
                ready=audit.fixed_point<=tol && audit.relative_gap<=tol &&
                    audit.gap>=-1e-12;
            }
        } else {
            if(iter>0 && obj>trace[iter-1]+100*eps*std::max({1.0,std::abs(obj),std::abs(trace[iter-1])})+allowance)artifact=true;
            refresh_score();double fixed=0,improvement=0,tn=std::max(1.0,norm2(theta));bool negative=false;
            for(int j=0;j<ng;++j) {
                Vec z=block(j),v(z.size());
                for(size_t k=0;k<z.size();++k){v[k]=score[index[j][k]];for(size_t l=0;l<z.size();++l)v[k]+=D[j](k,l)*z[l];}
                Vec update=block_update(v,s[j],mu,lambda,penalty,gamma,tau,curvature_fallback,fallbacks);
                double before=block_value(z,v,s[j],mu,lambda,penalty,gamma,tau),after=block_value(update,v,s[j],mu,lambda,penalty,gamma,tau);
                double diff=before-after;
                if(diff < -100*eps*std::max({1.0,std::abs(before),std::abs(after),std::abs(obj)}))negative=true;
                improvement=std::max(improvement,std::max(0.0,diff)/std::max({1.0,std::abs(obj),std::abs(before)}));
                for(size_t k=0;k<z.size();++k) z[k]-=update[k];
                fixed=std::max(fixed,norm2(z)/tn);
            }
            ready=!artifact&&!negative&&fixed<=tol&&improvement<=tol;
        }
        if(ready) {
            ++gate_calls;
            if(Rcpp::as<bool>(direct_gate(Rcpp::wrap(theta)))){converged=true;break;}
            ++rejections;residual=direct;
        }
    }
    return Rcpp::List::create(Rcpp::Named("theta")=Rcpp::wrap(theta),Rcpp::Named("iterations")=iteration,
        Rcpp::Named("converged")=converged,Rcpp::Named("trace")=Rcpp::wrap(trace),
        Rcpp::Named("trace_gram_allowance")=Rcpp::wrap(allowances),Rcpp::Named("material_artifact")=artifact,
        Rcpp::Named("direct_gate_calls")=gate_calls,Rcpp::Named("direct_gate_rejections")=rejections,
        Rcpp::Named("curvature_root_fallbacks")=fallbacks,
        Rcpp::Named("inner_convex_checks")=inner_convex_checks);
}

// ---- standardize ---------------------------------------------------------
// Native preprocessing of a dense design: column centering and
// scaling in one compiled pass (R/utils-standardize.R, standardize_inputs),
// and the finiteness check of R/validate.R (.validate_x).
//
// Arithmetic. Without weights the center and scale are computed as
// colMeans(X) and sqrt(colMeans((X - center)^2)) compute them (a long double
// sum divided by n in long double, then rounded), and each entry as
// ((x - center) / scale) * row_mult / design_div, the operations and order
// of the R expressions they replace, so the result is the same to the last
// bit on platforms where R's LDOUBLE is the compiler's long double (the
// default build). With weights, R forms crossprod(weights, X) by BLAS, whose
// order of summation is not specified; here the weighted sums are
// accumulated in long double, which agrees to rounding.

namespace {

double ld_sum(const double* v, R_xlen_t n) {
  long double s = 0.0;
  for (R_xlen_t i = 0; i < n; ++i) s += v[i];
  return (double) s;
}

}  // namespace

// X: dense double matrix (n x p). weights: NULL or length n. standardize:
// scale to unit (weighted) mean square, otherwise scale 1. row_mult: NULL or
// length n, multiplies each row after scaling. design_div: each entry is
// divided by it at the end (1 for none). rows: NULL, or 1-based row indices: the
// result is then that of X[rows, , drop = FALSE], with weights
// and row_mult indexed by position in `rows`, formed without copying those
// rows first. Returns list(X = transformed design, center, scale); the input
// is not modified.
// [[Rcpp::export]]
Rcpp::List dense_standardize_cpp(SEXP X, SEXP weights, bool standardize, SEXP row_mult,
                                 double design_div = 1.0, SEXP rows = R_NilValue) {
  if (!Rf_isReal(X) || !Rf_isMatrix(X)) Rcpp::stop("dense_standardize: X must be a double matrix.");
  const R_xlen_t nx = Rf_nrows(X);
  const int p = Rf_ncols(X);
  // Row map: entry i of the result's column j is x[ri[i] + j * nx].
  std::vector<R_xlen_t> ri;
  if (!Rf_isNull(rows)) {
    if (TYPEOF(rows) != INTSXP) Rcpp::stop("dense_standardize: rows must be an integer vector.");
    const int* r = INTEGER(rows);
    ri.resize(XLENGTH(rows));
    for (R_xlen_t i = 0; i < (R_xlen_t) ri.size(); ++i) {
      if (r[i] == NA_INTEGER || r[i] < 1 || r[i] > nx) Rcpp::stop("dense_standardize: row index out of range.");
      ri[i] = r[i] - 1;
    }
  }
  const bool sub = !Rf_isNull(rows);
  const R_xlen_t n = sub ? (R_xlen_t) ri.size() : nx;
  const double* w = nullptr;
  if (!Rf_isNull(weights)) {
    if (!Rf_isReal(weights) || XLENGTH(weights) != n)
      Rcpp::stop("dense_standardize: weights must be a double vector with one entry per row used.");
    w = REAL(weights);
  }
  const double* rm = nullptr;
  if (!Rf_isNull(row_mult)) {
    if (!Rf_isReal(row_mult) || XLENGTH(row_mult) != n)
      Rcpp::stop("dense_standardize: row_mult must be a double vector with one entry per row used.");
    rm = REAL(row_mult);
  }
  if (!std::isfinite(design_div) || !(design_div > 0.0))
    Rcpp::stop("dense_standardize: design_div must be positive and finite.");
  const bool div = design_div != 1.0;
  const double sw = w ? ld_sum(w, n) : 0.0;   // sum(weights), as R's sum()
  R_xlen_t first = 0;
  if (w) while (first < n && w[first] == 0.0) ++first;
  Rcpp::NumericVector center(p), scale(p);
  Rcpp::Shield<SEXP> out(Rf_allocMatrix(REALSXP, (int) n, p));   // every entry is written below
  const double* x = REAL(X);
  double* o = REAL(out);
  // With `rows`, each column's training entries are gathered into a buffer,
  // so the arithmetic below reads the same values in the same order as on
  // X[rows, ].
  std::vector<double> buf(sub ? n : 0);
  for (int j = 0; j < p; ++j) {
    const double* xj = x + (R_xlen_t) j * nx;
    if (sub) {
      for (R_xlen_t i = 0; i < n; ++i) buf[i] = xj[ri[i]];
      xj = buf.data();
    }
    double* oj = o + (R_xlen_t) j * n;
    double c;
    if (w) {
      long double s = 0.0;
      for (R_xlen_t i = 0; i < n; ++i) { const double t = w[i] * xj[i]; s += t; }
      c = (double) s / sw;
    } else {
      long double s = 0.0;
      for (R_xlen_t i = 0; i < n; ++i) s += xj[i];
      s /= (long double) n;
      c = (double) s;
    }
    // Exact equality on the positive-weight rows is sufficient. Never
    // classify a small but genuine variance by a numerical threshold.
    if (first < n && c != xj[first]) {
      R_xlen_t i = first + 1;
      while (i < n && ((w && w[i] == 0.0) || xj[i] == xj[first])) ++i;
      if (i == n) c = xj[first];
    }
    double sc = 1.0;
    if (standardize) {
      long double s = 0.0;
      // The square is rounded to double in its own statement, as R forms
      // (X - center)^2 before summing; a fused multiply-add would skip that
      // rounding (clang contracts a * b + c within one expression).
      if (w) {
        for (R_xlen_t i = 0; i < n; ++i) {
          const double d = xj[i] - c;
          const double d2 = d * d;
          const double t = w[i] * d2;
          s += t;
        }
        sc = std::sqrt((double) s / sw);
      } else {
        for (R_xlen_t i = 0; i < n; ++i) {
          const double d = xj[i] - c;
          const double d2 = d * d;
          s += d2;
        }
        s /= (long double) n;
        sc = std::sqrt((double) s);
      }
      if (sc == 0.0) sc = 1.0;   // constant column
    }
    center[j] = c; scale[j] = sc;
    if (rm && div) {
      for (R_xlen_t i = 0; i < n; ++i) oj[i] = (((xj[i] - c) / sc) * rm[i]) / design_div;
    } else if (rm) {
      for (R_xlen_t i = 0; i < n; ++i) oj[i] = ((xj[i] - c) / sc) * rm[i];
    } else if (div) {
      for (R_xlen_t i = 0; i < n; ++i) oj[i] = ((xj[i] - c) / sc) / design_div;
    } else {
      for (R_xlen_t i = 0; i < n; ++i) oj[i] = (xj[i] - c) / sc;
    }
  }
  return Rcpp::List::create(Rcpp::Named("X") = (SEXP) out, Rcpp::Named("center") = center,
                            Rcpp::Named("scale") = scale);
}

// TRUE when every entry of a double or integer vector or matrix is finite
// (no NA, NaN or infinite value): the condition of .validate_x, in one pass
// without the copies of anyNA() plus range().
// [[Rcpp::export]]
bool dense_all_finite_cpp(SEXP x) {
  const R_xlen_t m = XLENGTH(x);
  if (Rf_isReal(x)) {
    const double* v = REAL(x);
    // x * 0 is 0 for a finite x and NaN otherwise; the sum is NaN exactly
    // when some entry is not finite. Blocks allow an early exit.
    const R_xlen_t block = 1 << 14;
    for (R_xlen_t s = 0; s < m; s += block) {
      const R_xlen_t e = std::min(m, s + block);
      double acc = 0.0;
      for (R_xlen_t i = s; i < e; ++i) acc += v[i] * 0.0;
      if (acc != 0.0) return false;
    }
    return true;
  }
  if (TYPEOF(x) == INTSXP) {
    const int* v = INTEGER(x);
    for (R_xlen_t i = 0; i < m; ++i) if (v[i] == NA_INTEGER) return false;
    return true;
  }
  Rcpp::stop("dense_all_finite: x must be double or integer.");
}

// ---- alo_info ------------------------------------------------------------
using namespace Rcpp;

namespace {
// Shared empty curvature block: passed to leverage_diag for the lasso/genlasso
// branches where ∇²r_S = 0 (the ℓ1 part has no active-set curvature).
static const Eigen::MatrixXd kNoExtra;  // 0 x 0
}  // namespace

// Active-tangent-space ALO geometry in original coefficient coordinates.
// R supplies the actual family/link, offsets, observed loss curvature and
// prior weights. The optional default geometry below covers canonical links
// and the three Gamma links. Q_i = z_i' (Z' diag(curvature) Z + P)^{-1} z_i;
// H_i = curvature_i * Q_i. Singular/indefinite total curvature returns NaNs.
// No implicit ridge is added and leverages are not clamped.
//
// SGL curvature is transformed from fitted standardized coordinates by
// beta_scale. lam2 uses SUM-loss units (R supplies n*(1-alpha)*lambda).
// For a positive L1 component, zero coordinates are excluded from the tangent
// space. Genlasso constraints include all inactive rows of the supplied D;
// the R wrapper augments D by gamma*I for sparse fusion. The intercept flag
// must match the actual fitted model.

namespace {

// Map eta -> mu and W = l''(mu) for the three supported losses.
inline void family_mu_w(int family_code,
                        const Eigen::ArrayXd& eta,
                        const Eigen::VectorXd& y,
                        Eigen::ArrayXd& mu,
                        Eigen::ArrayXd& w) {
  const int n = (int)eta.size();
  mu.resize(n);
  w.resize(n);
  switch (family_code) {
    case 1: {  // binomial / logit
      const double THRESH = 30.0, MTHRESH = -30.0;
      const double eps = std::numeric_limits<double>::epsilon();
      const double inveps = 1.0 / eps;
      for (int i = 0; i < n; ++i) {
        double e = eta[i];
        double tmp = (e < MTHRESH) ? eps : (e > THRESH) ? inveps : std::exp(e);
        double m = tmp / (1.0 + tmp);
        mu[i] = m;
        w[i] = m * (1.0 - m);
      }
      break;
    }
    case 2: {  // poisson / log
      const double eps = std::numeric_limits<double>::epsilon();
      for (int i = 0; i < n; ++i) {
        double m = std::exp(eta[i]);
        if (!(m > eps)) m = eps;
        mu[i] = m;
        w[i] = m;
      }
      break;
    }
    case 3: {  // Gamma / log: observed curvature y/mu
      const double eps = std::numeric_limits<double>::epsilon();
      for (int i = 0; i < n; ++i) {
        double m = std::exp(eta[i]);
        if (!(m > eps)) m = eps;
        mu[i] = m;
        w[i] = y[i]/m;
      }
      break;
    }
    case 4: {  // Gamma / inverse (canonical): mu = 1/eta, W = mu^2
      const double eps = std::numeric_limits<double>::epsilon();
      const double inveps = 1.0 / eps;
      for (int i = 0; i < n; ++i) {
        double e = eta[i];
        double m = 1.0 / e;
        if (!std::isfinite(m)) m = (e >= 0.0 ? 1.0 : -1.0) * inveps;
        mu[i] = m;
        w[i] = m * m;
      }
      break;
    }
    case 5: {  // Gamma / identity: observed curvature (2*y-mu)/mu^3
      const double eps = std::numeric_limits<double>::epsilon();
      for (int i = 0; i < n; ++i) {
        double m = eta[i];
        if (!(m > eps)) m = eps;  // Gamma mu must stay strictly positive
        mu[i] = m;
        w[i] = (2*y[i]-m)/(m*m*m);
      }
      break;
    }
    default: {  // 0 = gaussian / identity
      for (int i = 0; i < n; ++i) {
        mu[i] = eta[i];
        w[i] = 1.0;
      }
      break;
    }
  }
}

// Signed observed curvature is allowed. The total active Hessian must be
// positive definite. Return NaNs on singular/indefinite curvature rather than
// adding an undeclared ridge or manufacturing zero leverages.
inline bool leverage_diag(const Eigen::MatrixXd& M,
                         const Eigen::ArrayXd& w,
                         const Eigen::MatrixXd& extra,
                         Eigen::VectorXd& Hcol,
                         Eigen::VectorXd& Qcol) {
  const int n = (int)M.rows(), k = (int)M.cols();
  Hcol.setZero(n); Qcol.setZero(n);
  if (k == 0) return false;
  Eigen::MatrixXd G = M.transpose() * w.matrix().asDiagonal() * M;
  if (extra.rows() == k && extra.cols() == k) G.noalias() += extra;
  Eigen::LLT<Eigen::MatrixXd> llt(G);
  if (!G.allFinite() || llt.info() != Eigen::Success) {
    Hcol.setConstant(n,std::numeric_limits<double>::quiet_NaN());
    Qcol = Hcol; return true;
  }
  Eigen::VectorXd pivots = llt.matrixL().toDenseMatrix().diagonal();
  if (pivots.minCoeff() <= 1e-8*pivots.maxCoeff()) {
    Hcol.setConstant(n,std::numeric_limits<double>::quiet_NaN());
    Qcol = Hcol; return true;
  }
  Eigen::MatrixXd T = M.transpose();
  llt.matrixL().solveInPlace(T);
  for (int i = 0; i < n; ++i) {
    Qcol[i] = T.col(i).squaredNorm();
    Hcol[i] = w[i]*Qcol[i];
  }
  return true;
}

}  // namespace

template <typename Design>
Rcpp::List alo_leverage_impl(const Design& X,
                            Eigen::VectorXd y,
                            const Eigen::Map<Eigen::MatrixXd> beta,
                            const Eigen::Map<Eigen::VectorXd> a0,
                            Eigen::VectorXd weights,
                            int family_code,
                            Rcpp::Nullable<Rcpp::S4> D,
                            double gamma,
                            bool intercept,
                            double active_tol,
                            Rcpp::Nullable<Rcpp::IntegerVector> groups = R_NilValue,
                            Rcpp::Nullable<Rcpp::NumericVector> group_weights = R_NilValue,
                            Rcpp::Nullable<Rcpp::NumericVector> lam2 = R_NilValue,
                            Rcpp::Nullable<Rcpp::IntegerVector> colmap_r = R_NilValue,
                            Rcpp::Nullable<Rcpp::IntegerVector> dgroups = R_NilValue,
                            Rcpp::Nullable<Rcpp::NumericVector> lam_gf = R_NilValue,
                            Rcpp::Nullable<Rcpp::NumericMatrix> mu_override = R_NilValue,
                            Rcpp::Nullable<Rcpp::NumericMatrix> curvature_override = R_NilValue,
                            Rcpp::Nullable<Rcpp::NumericVector> beta_scale = R_NilValue,
                            bool sparse_group = false) {
  const int n = (int)X.rows();
  const int p_phys = (int)X.cols();   // physical design columns
  const int nl = (int)beta.cols();
  Eigen::MatrixXd mu_external, w_external;
  const bool external_mu = mu_override.isNotNull();
  const bool external_w = curvature_override.isNotNull();
  if (external_mu) mu_external = Rcpp::as<Eigen::MatrixXd>(mu_override.get());
  if (external_w) w_external = Rcpp::as<Eigen::MatrixXd>(curvature_override.get());
  if ((external_mu && (mu_external.rows()!=n || mu_external.cols()!=nl)) ||
      (external_w && (w_external.rows()!=n || w_external.cols()!=nl)))
    Rcpp::stop("ALO geometry matrices must have nrow(X) rows and ncol(beta) columns");
  Eigen::VectorXd scales = Eigen::VectorXd::Ones(p_phys);
  if (beta_scale.isNotNull()) scales = Rcpp::as<Eigen::VectorXd>(beta_scale.get());
  if (scales.size()!=p_phys || (scales.array()<=0).any())
    Rcpp::stop("beta_scale must contain one positive scale per physical column");

  // Optional expanded->physical column map (overlapping group lasso reduction).
  // When supplied, beta is the LATENT gamma (length P = colmap.size()) over the
  // DISJOINT latent groups, and physical column oc(c) = colmap[c] backs latent
  // column c. The active set / group-Hessian are over the LATENT groups; only
  // the design-column reads (and eta = a0 + X_S gamma_S) route through colmap.
  // Null => non-overlap: oc(c) = c, bit-identical to the prior behavior.
  Eigen::VectorXi cm;
  const bool has_colmap = colmap_r.isNotNull();
  if (has_colmap) {
    cm = Rcpp::as<Eigen::VectorXi>(colmap_r.get());
  }
  // Logical coefficient dimension: P (latent) under overlap, else p_phys.
  const int p = has_colmap ? (int)cm.size() : p_phys;
  auto oc = [&](int c) -> int { return has_colmap ? cm[c] : c; };
  if ((int)beta.rows() != p)
    Rcpp::stop("beta must have nrow == length(colmap) (or ncol(X) when null)");
  if ((int)a0.size() != nl)
    Rcpp::stop("a0 length must equal ncol(beta)");

  const bool is_sgl = groups.isNotNull();
  // Group fused lasso: D supplied AND per-row block ids supplied. Distinguished
  // from the plain genlasso (ℓ1 on D-rows) by the presence of `dgroups`.
  const bool is_groupfused = !is_sgl && D.isNotNull() && dgroups.isNotNull();
  const bool is_genlasso = !is_sgl && !is_groupfused && D.isNotNull();

  // Materialize D once (sparse) for the genlasso / group-fused paths.
  Eigen::SparseMatrix<double> Dc;
  if (is_genlasso || is_groupfused) {
    Dc = Rcpp::as<Eigen::Map<Eigen::SparseMatrix<double>>>(D.get());
    if ((int)Dc.cols() != p)
      Rcpp::stop("ncol(D) must equal ncol(X)");
  }

  // ---- Group-fused spec: D-row block ids (length m, 0-based contiguous), the
  // per-group weights w_g (reuse `group_weights`), and per-lambda penalty
  // strength lam_gf = lambda (reuse a dedicated arg). The active structure is the
  // set of D-rows whose block has ||(D beta)_g||_2 > tol; the group-ball
  // generalized Hessian is added to the reduced (fused) Gram. ----
  Eigen::VectorXi gf_dgid;        // length m, D-row -> block id
  Eigen::VectorXd gf_w;           // per-block weights
  Eigen::VectorXd gf_lam;         // per-lambda penalty strength (length nl)
  int gf_ng = 0;
  if (is_groupfused) {
    Rcpp::IntegerVector dg_r(dgroups.get());
    const int m = (int)Dc.rows();
    if ((int)dg_r.size() != m)
      Rcpp::stop("length(dgroups) must equal nrow(D)");
    gf_dgid = Rcpp::as<Eigen::VectorXi>(dg_r);
    int gmax = -1;
    for (int r = 0; r < m; ++r) gmax = std::max(gmax, (int)gf_dgid[r]);
    gf_ng = gmax + 1;
    if (group_weights.isNotNull()) {
      Rcpp::NumericVector gw_r(group_weights.get());
      if ((int)gw_r.size() != gf_ng)
        Rcpp::stop("length(group_weights) must equal #D-blocks");
      gf_w = Rcpp::as<Eigen::VectorXd>(gw_r);
    } else {
      gf_w = Eigen::VectorXd::Ones(gf_ng);
    }
    if (lam_gf.isNotNull()) {
      Rcpp::NumericVector lg_r(lam_gf.get());
      if ((int)lg_r.size() != nl)
        Rcpp::stop("length(lam_gf) must equal ncol(beta)");
      gf_lam = Rcpp::as<Eigen::VectorXd>(lg_r);
    } else {
      gf_lam = Eigen::VectorXd::Zero(nl);
    }
  }

  // ---- SGL group spec (0-based contiguous group ids; per-group weights; per-λ
  // group-penalty strength lam2 = (1-alpha)*lambda) ----
  std::vector<std::vector<int>> sgl_groups;   // group -> coordinate indices
  Eigen::VectorXd sgl_w;                       // per-group weights w_g
  Eigen::VectorXd sgl_lam2;                     // per-lambda lam2 (length nl)
  int sgl_ng = 0;
  if (is_sgl) {
    Rcpp::IntegerVector gid_r(groups.get());
    if ((int)gid_r.size() != p)
      Rcpp::stop("length(groups) must equal ncol(X)");
    int gmax = -1;
    for (int j = 0; j < p; ++j) gmax = std::max(gmax, (int)gid_r[j]);
    sgl_ng = gmax + 1;
    sgl_groups.assign(sgl_ng, std::vector<int>());
    for (int j = 0; j < p; ++j) sgl_groups[gid_r[j]].push_back(j);
    if (group_weights.isNotNull()) {
      Rcpp::NumericVector gw_r(group_weights.get());
      if ((int)gw_r.size() != sgl_ng)
        Rcpp::stop("length(group_weights) must equal #groups");
      sgl_w = Rcpp::as<Eigen::VectorXd>(gw_r);
    } else {
      sgl_w.resize(sgl_ng);
      for (int g = 0; g < sgl_ng; ++g)
        sgl_w[g] = std::sqrt((double)sgl_groups[g].size());
    }
    if (lam2.isNotNull()) {
      Rcpp::NumericVector l2_r(lam2.get());
      if ((int)l2_r.size() != nl)
        Rcpp::stop("length(lam2) must equal ncol(beta)");
      sgl_lam2 = Rcpp::as<Eigen::VectorXd>(l2_r);
    } else {
      sgl_lam2 = Eigen::VectorXd::Zero(nl);
    }
  }

  Eigen::MatrixXd H = Eigen::MatrixXd::Zero(n, nl);
  Eigen::MatrixXd Q = Eigen::MatrixXd::Zero(n, nl);
  Eigen::MatrixXd MU = Eigen::MatrixXd::Zero(n, nl);
  Eigen::MatrixXd WW = Eigen::MatrixXd::Zero(n, nl);
  Eigen::VectorXd dfS = Eigen::VectorXd::Zero(nl);

  for (int j = 0; j < nl; ++j) {
    Eigen::VectorXd bj = beta.col(j);
    double a0j = a0[j];

    // eta = a0 + X_S beta (original/physical space). Under overlap, beta is the
    // latent gamma and the linear predictor is X̃ gamma = X (S gamma), i.e. each
    // latent coord c contributes its value to physical column oc(c); summing the
    // latent copies that map to a physical column = beta = S gamma. So
    // eta_i = a0 + sum_c X_{i,oc(c)} gamma_c is exactly X (S gamma) and is
    // self-consistent with the reported beta = S gamma.
    Eigen::ArrayXd eta;
    if (has_colmap) {
      Eigen::VectorXd lin = Eigen::VectorXd::Zero(n);
      for (int c = 0; c < p; ++c) {
        const double v = bj[c];
        if (v != 0.0) lin.noalias() += v * X.col(oc(c));
      }
      eta = lin.array() + a0j;
    } else {
      eta = (X * bj).array() + a0j;
    }
    Eigen::ArrayXd mu, w;
    family_mu_w(family_code, eta, y, mu, w);
    if (external_mu) mu = mu_external.col(j).array();
    if (external_w) w = w_external.col(j).array();
    else w *= weights.array();
    MU.col(j) = mu.matrix();
    WW.col(j) = w.matrix();

    if (is_sgl) {
      // ---- SGL: active set = coords of groups with ||beta_g||_2 > tol, plus an
      // optional intercept col. The active-set penalty Hessian ∇²r_S is
      // block-diagonal over active groups (∇²r_g per group, 0 for intercept):
      //   ∇²r_g = (lam2 w_g / ||beta_g||)·(I - beta_g beta_gᵀ / ||beta_g||²).
      // The ℓ1 part contributes 0 to the active-set Hessian. G_aug = MᵀWM + ∇²r_S
      // then enters the same Cholesky leverage_diag as the lasso/genlasso paths.
      const double lam2j = sgl_lam2[j];
      // Identify active groups and total active-coordinate count.
      std::vector<int> act_g;          // active group ids
      act_g.reserve(sgl_ng);
      int kS = 0;
      std::vector<double> gnorm(sgl_ng, 0.0);
      for (int g = 0; g < sgl_ng; ++g) {
        double s2 = 0.0;
        for (int c : sgl_groups[g]) s2 += std::pow(bj[c]*scales[oc(c)],2);
        double nv = std::sqrt(s2);
        gnorm[g] = nv;
        if (nv > active_tol) {
          act_g.push_back(g);
          for (int c : sgl_groups[g])
            if (!sparse_group || std::abs(bj[c]*scales[oc(c)])>active_tol) ++kS;
        }
      }
      const int k = kS + (intercept ? 1 : 0);
      dfS[j] = (double)k;
      if (k == 0) continue;
      // Build M (active coords, group-by-group) and the block-diagonal ∇²r_S in
      // the SAME column ordering. Intercept (if any) is column 0 with 0 curvature.
      Eigen::MatrixXd M(n, k);
      Eigen::MatrixXd extra = Eigen::MatrixXd::Zero(k, k);
      int off = 0;
      if (intercept) { M.col(0).setOnes(); off = 1; }
      for (int gi = 0; gi < (int)act_g.size(); ++gi) {
        const int g = act_g[gi];
        std::vector<int> cols;
        for (int c : sgl_groups[g])
          if (!sparse_group || std::abs(bj[c]*scales[oc(c)])>active_tol) cols.push_back(c);
        const int gsz = (int)cols.size();
        // Place this group's columns and assemble beta_g for the curvature block.
        Eigen::VectorXd bg(gsz);
        for (int c = 0; c < gsz; ++c) {
          // Under overlap, latent coord cols[c] reads physical column oc(cols[c])
          // (the implicit expanded design X̃ column). Null colmap => oc = identity.
          M.col(off + c) = X.col(oc(cols[c]));
          bg[c] = bj[cols[c]]*scales[oc(cols[c])];
        }
        const double nv = gnorm[g];
        if (lam2j > 0.0 && nv > 0.0) {
          const double coef = lam2j * sgl_w[g] / nv;   // lam2 w_g / ||beta_g||
          // coef * (I - bg bgᵀ / nv²)
          Eigen::MatrixXd blk = Eigen::MatrixXd::Identity(gsz, gsz);
          blk.noalias() -= (1.0 / (nv * nv)) * (bg * bg.transpose());
          for (int a = 0; a < gsz; ++a)
            for (int b = 0; b < gsz; ++b)
              blk(a,b) *= coef*scales[oc(cols[a])]*scales[oc(cols[b])];
          extra.block(off, off, gsz, gsz) = blk;
        }
        off += gsz;
      }
      Eigen::VectorXd Hcol, Qcol;
      if (leverage_diag(M,w,extra,Hcol,Qcol)) { H.col(j)=Hcol; Q.col(j)=Qcol; }
    } else if (is_groupfused) {
      // ---- group fused lasso: penalty lambda sum_g w_g ||(D beta)_g||_2. ----
      // Active structure = D-rows in blocks g with ||(D beta)_g||_2 > tol. The
      // inactive blocks' rows are constrained to 0 in D beta, so reparameterize
      // beta = N gamma via the null space of the inactive D-rows (genlasso_reduce
      // with I = active rows). The reduced design is AN = X N (n x kr).
      //
      // GROUP-BALL HESSIAN (D-dual). For each active block g with v_g =(D beta)_g,
      //   ∇²r_g(beta) = (lambda w_g / ||v_g||) D_gᵀ (I - v̂_g v̂_gᵀ) D_g .
      // In the reduced parameterization (D beta)_g = (D_g N) gamma, so the reduced
      // curvature block is
      //   (lambda w_g / ||v_g||) (D_g N)ᵀ (I - v̂_g v̂_gᵀ) (D_g N) ,
      // assembled (summed over active blocks) into the kr x kr matrix `extra`.
      // D_g N rows come from DIN (= D_I N) at this block's active-row positions.
      const double lamj = gf_lam[j];
      Eigen::VectorXd Db = Dc * bj;
      const int m = (int)Db.size();
      // Block ell2 norms over ALL blocks (to decide active blocks).
      std::vector<double> bnorm(gf_ng, 0.0);
      for (int r = 0; r < m; ++r) {
        const int g = gf_dgid[r];
        bnorm[g] += Db[r] * Db[r];
      }
      for (int g = 0; g < gf_ng; ++g) bnorm[g] = std::sqrt(bnorm[g]);
      // Active D-rows I = rows in active blocks (sorted ascending by construction).
      std::vector<int> I;
      I.reserve(m);
      std::vector<int> Irow_block;     // block id parallel to I (for Hessian)
      Irow_block.reserve(m);
      for (int r = 0; r < m; ++r) {
        if (bnorm[gf_dgid[r]] > active_tol) {
          I.push_back(r);
          Irow_block.push_back(gf_dgid[r]);
        }
      }
      sparsenal::GenlassoReduced red =
          sparsenal::genlasso_reduce(X, Dc, I);
      Eigen::MatrixXd AN = red.AN;          // n x kr
      const int kr = (int)AN.cols();
      const int k = kr + (intercept ? 1 : 0);
      dfS[j] = (double)k;
      if (k == 0) continue;
      // Assemble the group-ball Hessian in reduced gamma space (kr x kr), then
      // pad to k x k (intercept column has zero curvature).
      Eigen::MatrixXd extra = Eigen::MatrixXd::Zero(k, k);
      if (lamj > 0.0 && kr > 0 && (int)I.size() > 0) {
        Eigen::MatrixXd DINd(red.DIN);     // |I| x kr, rows aligned to I
        const int off = intercept ? 1 : 0;
        // Walk contiguous runs of I that share a block id (I is grouped because
        // blocks are contiguous row-partitions; but be robust to interleaving by
        // accumulating per block).
        // Build, per active block, the matrix R_g = D_g N (rows of DINd for that
        // block) and accumulate (lambda w_g/||v_g||) R_gᵀ (I - v̂ v̂ᵀ) R_g.
        // First collect this block's local D beta vector v_g from Db at I rows.
        // Group rows by block id.
        std::vector<std::vector<int>> rows_of(gf_ng);
        for (int t = 0; t < (int)I.size(); ++t)
          rows_of[Irow_block[t]].push_back(t);   // t indexes rows of DINd
        for (int g = 0; g < gf_ng; ++g) {
          const std::vector<int>& rows = rows_of[g];
          if (rows.empty()) continue;
          const double nv = bnorm[g];
          if (!(nv > 0.0)) continue;
          const int gsz = (int)rows.size();
          Eigen::MatrixXd Rg(gsz, kr);       // D_g N
          Eigen::VectorXd vg(gsz);           // (D beta)_g
          for (int s = 0; s < gsz; ++s) {
            Rg.row(s) = DINd.row(rows[s]);
            vg[s] = Db[I[rows[s]]];
          }
          Eigen::VectorXd vhat = vg / nv;
          const double coef = lamj * gf_w[g] / nv;
          // Rg^T (I - vhat vhat^T) Rg = Rg^T Rg - (Rg^T vhat)(Rg^T vhat)^T
          Eigen::MatrixXd RtR = Rg.transpose() * Rg;            // kr x kr
          Eigen::VectorXd Rtv = Rg.transpose() * vhat;          // kr
          RtR.noalias() -= Rtv * Rtv.transpose();
          extra.block(off, off, kr, kr).noalias() += coef * RtR;
        }
      }
      Eigen::MatrixXd M(n, k);
      int off = 0;
      if (intercept) { M.col(0).setOnes(); off = 1; }
      if (kr > 0) M.block(0, off, n, kr) = AN;
      Eigen::VectorXd Hcol, Qcol;
      if (leverage_diag(M,w,extra,Hcol,Qcol)) { H.col(j)=Hcol; Q.col(j)=Qcol; }
    } else if (!is_genlasso) {
      // ---- lasso: active set S = {|beta_j| > tol}, optional intercept col ----
      std::vector<int> S;
      S.reserve(p);
      for (int c = 0; c < p; ++c)
        if (std::abs(bj[c]) > active_tol) S.push_back(c);
      const int kS = (int)S.size();
      const int k = kS + (intercept ? 1 : 0);
      dfS[j] = (double)k;
      if (k == 0) continue;  // cheap path: empty active set -> H = 0
      Eigen::MatrixXd M(n, k);
      int off = 0;
      if (intercept) { M.col(0).setOnes(); off = 1; }
      for (int c = 0; c < kS; ++c) M.col(off + c) = X.col(oc(S[c]));
      Eigen::VectorXd Hcol, Qcol;
      if (leverage_diag(M,w,kNoExtra,Hcol,Qcol)) { H.col(j)=Hcol; Q.col(j)=Qcol; }
    } else {
      // ---- genlasso: active D-rows I = {|(D beta)_r| > tol}; reduced design ----
      Eigen::VectorXd Db = Dc * bj;
      std::vector<int> I;
      I.reserve(Db.size());
      for (int r = 0; r < Db.size(); ++r)
        if (std::abs(Db[r]) > active_tol) I.push_back(r);
      // genlasso_reduce expects I = ACTIVE rows (free in D beta); it constrains
      // the INACTIVE rows to 0 and returns AN = X N (n x k_reduced).
      sparsenal::GenlassoReduced red =
          sparsenal::genlasso_reduce(X, Dc, I);
      Eigen::MatrixXd AN = red.AN;  // n x kr
      const int kr = (int)AN.cols();
      const int k = kr + (intercept ? 1 : 0);
      dfS[j] = (double)k;
      if (k == 0) continue;
      Eigen::MatrixXd M(n, k);
      int off = 0;
      if (intercept) { M.col(0).setOnes(); off = 1; }
      if (kr > 0) M.block(0, off, n, kr) = AN;
      Eigen::VectorXd Hcol, Qcol;
      if (leverage_diag(M,w,kNoExtra,Hcol,Qcol)) { H.col(j)=Hcol; Q.col(j)=Qcol; }
    }
  }

  return Rcpp::List::create(
      Rcpp::Named("H") = H,
      Rcpp::Named("Q") = Q,
      Rcpp::Named("dfS") = dfS,
      Rcpp::Named("mu") = MU,
      Rcpp::Named("W") = WW);
}

// [[Rcpp::export(.alo_leverage_cpp)]]
Rcpp::List alo_leverage_cpp(SEXP X,
                            Eigen::VectorXd y,
                            const Eigen::Map<Eigen::MatrixXd> beta,
                            const Eigen::Map<Eigen::VectorXd> a0,
                            Eigen::VectorXd weights,
                            int family_code,
                            Rcpp::Nullable<Rcpp::S4> D,
                            double gamma,
                            bool intercept,
                            double active_tol,
                            Rcpp::Nullable<Rcpp::IntegerVector> groups = R_NilValue,
                            Rcpp::Nullable<Rcpp::NumericVector> group_weights = R_NilValue,
                            Rcpp::Nullable<Rcpp::NumericVector> lam2 = R_NilValue,
                            Rcpp::Nullable<Rcpp::IntegerVector> colmap_r = R_NilValue,
                            Rcpp::Nullable<Rcpp::IntegerVector> dgroups = R_NilValue,
                            Rcpp::Nullable<Rcpp::NumericVector> lam_gf = R_NilValue,
                            Rcpp::Nullable<Rcpp::NumericMatrix> mu_override = R_NilValue,
                            Rcpp::Nullable<Rcpp::NumericMatrix> curvature_override = R_NilValue,
                            Rcpp::Nullable<Rcpp::NumericVector> beta_scale = R_NilValue,
                            bool sparse_group = false) {
  if (Rf_isS4(X)) {
    const auto raw=Rcpp::as<Eigen::Map<Eigen::SparseMatrix<double>>>(X);
    sparsenal::SparseAffineDesign A(raw,Eigen::VectorXd::Zero(raw.cols()),
        Eigen::VectorXd::Ones(raw.cols()),1.0);
    return alo_leverage_impl(A,y,beta,a0,weights,family_code,D,gamma,intercept,active_tol,groups,group_weights,lam2,colmap_r,dgroups,lam_gf,mu_override,curvature_override,beta_scale,sparse_group);
  }
  const Eigen::Map<Eigen::MatrixXd> A(REAL(X),Rf_nrows(X),Rf_ncols(X));
  return alo_leverage_impl(A,y,beta,a0,weights,family_code,D,gamma,intercept,active_tol,groups,group_weights,lam2,colmap_r,dgroups,lam_gf,mu_override,curvature_override,beta_scale,sparse_group);
}

// ---- cv_threads ----------------------------------------------------------
// Parallel cross-validation folds by threads (R/cv-threads.R).
//
// cv.sparsenal(threads = T) runs the folds' R code serially and solves their
// native engine calls on T worker threads of this process (no fork). Each
// batch entry is one fold's call of an entry point named below, with its
// complete argument list as the R wrapper would pass it. The arguments are
// converted on the main thread, the pure C++ compute() of each job runs on a
// worker thread (inst/include/cv_jobs.h), and the R results are built on the
// main thread again. A worker touches no R object and calls no R API: the
// designs are read through raw pointers into R memory held by the caller,
// diagnostics counters are thread_local, and the interrupt check and failure
// path of the reachable engines go through inst/include/cv_worker.h. A failed
// job returns NULL, and the R caller solves that fold serially. The main
// thread does not solve; it polls for user interrupts while the workers run.

using namespace sparsenal;

void sparsenal::CvJob::run() {
  try {
    compute();
  } catch (const std::exception& e) {
    failed = true; error = e.what();
  } catch (...) {
    failed = true; error = "unknown C++ exception";
  }
}

namespace {

SEXP arg(const Rcpp::List& a, const char* name) {
  if (!a.containsElementNamed(name)) Rcpp::stop(std::string("cv_thread_batch: missing argument ") + name);
  return a[name];
}
template <typename T> T as_arg(const Rcpp::List& a, const char* name) { return Rcpp::as<T>(arg(a, name)); }

const double* design_pointer(SEXP A, int& n, int& p) {
  if (!Rf_isReal(A) || !Rf_isMatrix(A)) Rcpp::stop("cv_thread_batch: the design must be a double matrix");
  n = Rf_nrows(A); p = Rf_ncols(A);
  return REAL(A);
}

std::unique_ptr<CvJob> parse_job(const std::string& entry, const Rcpp::List& a) {
  if (entry == "ssnal_solve_path_cpp") {
    auto j = std::make_unique<LassoPathJob>();
    j->A = design_pointer(arg(a, "A"), j->n, j->p);
    j->b = as_arg<Eigen::VectorXd>(a, "b"); j->lambda = as_arg<Eigen::VectorXd>(a, "lambda");
    j->sigma_init = as_arg<double>(a, "sigma_init"); j->solver_code = as_arg<int>(a, "solver_code");
    j->tol = as_arg<double>(a, "tol"); j->max_outer = as_arg<int>(a, "max_outer");
    j->max_inner = as_arg<int>(a, "max_inner"); j->sigma_scale = as_arg<double>(a, "sigma_scale");
    j->sigma_max = as_arg<double>(a, "sigma_max"); j->pf = nullable_vector(arg(a, "pf"));
    j->dfmax = as_arg<int>(a, "dfmax"); j->pmax = as_arg<int>(a, "pmax");
    j->fdev = as_arg<double>(a, "fdev"); j->devmax = as_arg<double>(a, "devmax");
    j->nulldev = as_arg<double>(a, "nulldev"); j->x0 = nullable_vector(arg(a, "x_init"));
    j->gram_certificate = lasso_gram_certificate_enabled();   // main thread
    if (!Rf_isNull(arg(a, "x_init")) && j->x0.size() != j->p)
      Rcpp::stop("x_init must have one entry per column of A");
    return j;
  }
  if (entry == "lasso_design_path_cpp") {
    auto j = std::make_unique<LassoDesignPathJob>();
    j->x = design_pointer(arg(a, "x"), j->n, j->p);
    j->b = as_arg<Eigen::VectorXd>(a, "b"); j->atb = as_arg<Eigen::VectorXd>(a, "atb");
    j->center = as_arg<Eigen::VectorXd>(a, "center"); j->scale = as_arg<Eigen::VectorXd>(a, "scale");
    j->row = nullable_vector(arg(a, "row")); j->used = as_arg<int>(a, "used");
    j->lambda = as_arg<Eigen::VectorXd>(a, "lambda"); j->tol = as_arg<double>(a, "tol");
    j->sigma_max = as_arg<double>(a, "sigma_max"); j->dfmax = as_arg<int>(a, "dfmax"); j->pmax = as_arg<int>(a, "pmax");
    j->fdev = as_arg<double>(a, "fdev"); j->devmax = as_arg<double>(a, "devmax"); j->nulldev = as_arg<double>(a, "nulldev");
    j->set_cross(arg(a, "cross")); j->pf = nullable_vector(arg(a, "pf"));
    j->check();
    return j;
  }
  if (entry == "glm_sieve_path_cpp") {
    auto j = std::make_unique<GlmSievePathJob>();
    j->A = design_pointer(arg(a, "A"), j->n, j->p);
    j->y = as_arg<Eigen::VectorXd>(a, "y"); j->weights = as_arg<Eigen::VectorXd>(a, "weights");
    j->offset = as_arg<Eigen::VectorXd>(a, "offset"); j->code = as_arg<int>(a, "code");
    j->theta = as_arg<double>(a, "theta"); j->var_power = as_arg<double>(a, "var_power");
    j->lambda = as_arg<Eigen::VectorXd>(a, "lambda"); j->sigma_init = as_arg<double>(a, "sigma_init");
    j->solver_code = as_arg<int>(a, "solver_code"); j->tol = as_arg<double>(a, "tol");
    j->max_irls = as_arg<int>(a, "max_irls"); j->max_outer = as_arg<int>(a, "max_outer");
    j->max_inner = as_arg<int>(a, "max_inner"); j->sigma_scale = as_arg<double>(a, "sigma_scale");
    j->sigma_max = as_arg<double>(a, "sigma_max"); j->glm_method = as_arg<int>(a, "glm_method");
    j->a0_init = as_arg<double>(a, "a0_init");
    SEXP wb = arg(a, "warm_beta");
    if (!Rf_isNull(wb)) j->warm_beta = Eigen::MatrixXd(Rcpp::as<Eigen::Map<Eigen::MatrixXd>>(wb));
    j->dfmax = as_arg<int>(a, "dfmax"); j->pmax = as_arg<int>(a, "pmax");
    j->fdev = as_arg<double>(a, "fdev"); j->devmax = as_arg<double>(a, "devmax");
    j->nulldev = as_arg<double>(a, "nulldev");
    // Second-pass continuation (GlmPathResume).
    SEXP xi = arg(a, "x_init");
    if (!Rf_isNull(xi)) {
      j->resume.on = true;
      j->resume.x = Rcpp::as<Eigen::VectorXd>(xi);
      j->resume.lambda_prev = as_arg<double>(a, "lambda_prev");
      j->resume.nsolved = as_arg<int>(a, "nsolved");
      SEXP sv = arg(a, "seen");
      if (!Rf_isNull(sv)) {
        Rcpp::LogicalVector lv(sv);
        j->resume.seen.assign(lv.size(), 0);
        for (int i = 0; i < lv.size(); ++i) j->resume.seen[i] = lv[i] == TRUE;
      }
    }
    return j;
  }
  if (entry == "glm_lasso_certify_cpp") {
    auto j = std::make_unique<GlmLassoCertifyJob>();
    j->cert_reuse = glm_lasso_cert_reuse_enabled();   // main thread
    { const GlmCertSwitches w = glm_cert_switches_from_env();   // main thread
      j->sw_curvature = w.curvature; j->sw_pivot = w.pivot; }
    j->A = design_pointer(arg(a, "A"), j->n, j->p);
    j->y = as_arg<Eigen::VectorXd>(a, "y"); j->weights = as_arg<Eigen::VectorXd>(a, "weights");
    j->offset = as_arg<Eigen::VectorXd>(a, "offset"); j->code = as_arg<int>(a, "code");
    j->theta = as_arg<double>(a, "theta"); j->var_power = as_arg<double>(a, "var_power");
    j->lambda = as_arg<Eigen::VectorXd>(a, "lambda"); j->beta = as_arg<Eigen::MatrixXd>(a, "beta");
    j->a0 = as_arg<Eigen::VectorXd>(a, "a0"); j->kkt = as_arg<Eigen::VectorXd>(a, "kkt");
    j->dev = as_arg<Eigen::VectorXd>(a, "dev"); j->tol = as_arg<double>(a, "tol");
    j->pf = nullable_vector(arg(a, "pf")); j->polish = as_arg<bool>(a, "polish");
    j->solver_code = as_arg<int>(a, "solver_code"); j->max_irls = as_arg<int>(a, "max_irls");
    j->max_outer = as_arg<int>(a, "max_outer"); j->max_inner = as_arg<int>(a, "max_inner");
    j->sigma_scale = as_arg<double>(a, "sigma_scale"); j->sigma_max = as_arg<double>(a, "sigma_max");
    j->glm_method = as_arg<int>(a, "glm_method"); j->first = as_arg<int>(a, "first");
    j->last = as_arg<int>(a, "last");
    const int nl = j->lambda.size();
    if (j->beta.cols() != nl || j->a0.size() != nl || j->kkt.size() != nl || j->dev.size() != nl ||
        j->beta.rows() != j->p)
      Rcpp::stop("glm_lasso_certify: path dimensions do not match.");
    return j;
  }
  if (entry == "ssnal_sieve_path_cpp") {
    auto j = std::make_unique<LassoSievePathJob>();
    j->A = design_pointer(arg(a, "A"), j->n, j->p);
    j->b = as_arg<Eigen::VectorXd>(a, "b"); j->lambda = as_arg<Eigen::VectorXd>(a, "lambda");
    j->sigma_init = as_arg<double>(a, "sigma_init"); j->solver_code = as_arg<int>(a, "solver_code");
    j->tol = as_arg<double>(a, "tol"); j->max_outer = as_arg<int>(a, "max_outer");
    j->max_inner = as_arg<int>(a, "max_inner"); j->sigma_scale = as_arg<double>(a, "sigma_scale");
    j->sigma_max = as_arg<double>(a, "sigma_max");
    SEXP wb = arg(a, "warm_beta");
    if (!Rf_isNull(wb)) j->warm_beta = Eigen::MatrixXd(Rcpp::as<Eigen::Map<Eigen::MatrixXd>>(wb));
    j->dfmax = as_arg<int>(a, "dfmax"); j->pmax = as_arg<int>(a, "pmax");
    j->fdev = as_arg<double>(a, "fdev"); j->devmax = as_arg<double>(a, "devmax");
    j->nulldev = as_arg<double>(a, "nulldev");
    return j;
  }
  if (entry == "sparse_ssnal_solve_path_cpp" || entry == "sparse_ssnal_sieve_path_cpp") {
    auto j = std::make_unique<SparseLassoPathJob>();
    j->sieve = entry == "sparse_ssnal_sieve_path_cpp";
    j->A = sparse_job_design(arg(a, "X"), as_arg<Eigen::VectorXd>(a, "center"),
                             as_arg<Eigen::VectorXd>(a, "scale"), true, arg(a, "row_scale"));
    j->b = as_arg<Eigen::VectorXd>(a, "b"); j->lambda = as_arg<Eigen::VectorXd>(a, "lambda");
    j->sigma_init = as_arg<double>(a, "sigma_init"); j->solver_code = as_arg<int>(a, "solver_code");
    j->tol = as_arg<double>(a, "tol"); j->max_outer = as_arg<int>(a, "max_outer");
    j->max_inner = as_arg<int>(a, "max_inner"); j->sigma_scale = as_arg<double>(a, "sigma_scale");
    j->sigma_max = as_arg<double>(a, "sigma_max");
    if (j->sieve) {
      SEXP wb = arg(a, "warm_beta");
      if (!Rf_isNull(wb)) j->warm_beta = Eigen::MatrixXd(Rcpp::as<Eigen::Map<Eigen::MatrixXd>>(wb));
    } else {
      j->pf = nullable_vector(arg(a, "pf"));
    }
    j->dfmax = as_arg<int>(a, "dfmax"); j->pmax = as_arg<int>(a, "pmax");
    j->fdev = as_arg<double>(a, "fdev"); j->devmax = as_arg<double>(a, "devmax");
    j->nulldev = as_arg<double>(a, "nulldev");
    j->allow_cd = as_arg<bool>(a, "allow_cd"); j->cd_max_sweeps = as_arg<int>(a, "cd_max_sweeps");
    j->cd_budget_growth = as_arg<bool>(a, "cd_budget_growth");
    j->active_path = as_arg<bool>(a, "active_path");
    j->covariance_cd = covariance_cd_requested();
    return j;
  }
  if (entry == "sparse_glm_sieve_path_cpp") {
    auto j = std::make_unique<SparseGlmSievePathJob>();
    j->A = sparse_job_design(arg(a, "X"), as_arg<Eigen::VectorXd>(a, "center"),
                             as_arg<Eigen::VectorXd>(a, "scale"), false);
    j->y = as_arg<Eigen::VectorXd>(a, "y"); j->weights = as_arg<Eigen::VectorXd>(a, "weights");
    j->offset = as_arg<Eigen::VectorXd>(a, "offset"); j->code = as_arg<int>(a, "code");
    j->theta = as_arg<double>(a, "theta"); j->var_power = as_arg<double>(a, "var_power");
    j->lambda = as_arg<Eigen::VectorXd>(a, "lambda"); j->sigma_init = as_arg<double>(a, "sigma_init");
    j->solver_code = as_arg<int>(a, "solver_code"); j->tol = as_arg<double>(a, "tol");
    j->max_irls = as_arg<int>(a, "max_irls"); j->max_outer = as_arg<int>(a, "max_outer");
    j->max_inner = as_arg<int>(a, "max_inner"); j->sigma_scale = as_arg<double>(a, "sigma_scale");
    j->sigma_max = as_arg<double>(a, "sigma_max"); j->glm_method = as_arg<int>(a, "glm_method");
    j->a0_init = as_arg<double>(a, "a0_init");
    SEXP wb = arg(a, "warm_beta");
    if (!Rf_isNull(wb)) j->warm_beta = Eigen::MatrixXd(Rcpp::as<Eigen::Map<Eigen::MatrixXd>>(wb));
    j->dfmax = as_arg<int>(a, "dfmax"); j->pmax = as_arg<int>(a, "pmax");
    j->fdev = as_arg<double>(a, "fdev"); j->devmax = as_arg<double>(a, "devmax");
    j->nulldev = as_arg<double>(a, "nulldev");
    // Second-pass continuation (GlmPathResume).
    SEXP xi = arg(a, "x_init");
    if (!Rf_isNull(xi)) {
      j->resume.on = true;
      j->resume.x = Rcpp::as<Eigen::VectorXd>(xi);
      j->resume.lambda_prev = as_arg<double>(a, "lambda_prev");
      j->resume.nsolved = as_arg<int>(a, "nsolved");
      SEXP sv = arg(a, "seen");
      if (!Rf_isNull(sv)) {
        Rcpp::LogicalVector lv(sv);
        j->resume.seen.assign(lv.size(), 0);
        for (int i = 0; i < lv.size(); ++i) j->resume.seen[i] = lv[i] == TRUE;
      }
    }
    return j;
  }
  if (entry == "sparse_glm_lasso_certify_cpp") {
    auto j = std::make_unique<SparseGlmLassoCertifyJob>();
    j->cert_reuse = glm_lasso_cert_reuse_enabled();   // main thread
    { const GlmCertSwitches w = glm_cert_switches_from_env();   // main thread
      j->sw_curvature = w.curvature; j->sw_pivot = w.pivot; }
    j->A = sparse_job_design(arg(a, "X"), as_arg<Eigen::VectorXd>(a, "center"),
                             as_arg<Eigen::VectorXd>(a, "scale"), false);
    j->y = as_arg<Eigen::VectorXd>(a, "y"); j->weights = as_arg<Eigen::VectorXd>(a, "weights");
    j->offset = as_arg<Eigen::VectorXd>(a, "offset"); j->code = as_arg<int>(a, "code");
    j->theta = as_arg<double>(a, "theta"); j->var_power = as_arg<double>(a, "var_power");
    j->lambda = as_arg<Eigen::VectorXd>(a, "lambda"); j->beta = as_arg<Eigen::MatrixXd>(a, "beta");
    j->a0 = as_arg<Eigen::VectorXd>(a, "a0"); j->kkt = as_arg<Eigen::VectorXd>(a, "kkt");
    j->dev = as_arg<Eigen::VectorXd>(a, "dev"); j->tol = as_arg<double>(a, "tol");
    j->pf = nullable_vector(arg(a, "pf")); j->polish = as_arg<bool>(a, "polish");
    j->solver_code = as_arg<int>(a, "solver_code"); j->max_irls = as_arg<int>(a, "max_irls");
    j->max_outer = as_arg<int>(a, "max_outer"); j->max_inner = as_arg<int>(a, "max_inner");
    j->sigma_scale = as_arg<double>(a, "sigma_scale"); j->sigma_max = as_arg<double>(a, "sigma_max");
    j->glm_method = as_arg<int>(a, "glm_method"); j->first = as_arg<int>(a, "first");
    j->last = as_arg<int>(a, "last");
    const int nl = j->lambda.size();
    if (j->beta.cols() != nl || j->a0.size() != nl || j->kkt.size() != nl || j->dev.size() != nl ||
        j->beta.rows() != j->A.cols())
      Rcpp::stop("glm_lasso_certify: path dimensions do not match.");
    return j;
  }
  Rcpp::stop("cv_thread_batch: unsupported entry " + entry);
}

}  // namespace

// Entry points the batch can solve on worker threads.
// [[Rcpp::export]]
Rcpp::CharacterVector cv_thread_entries_cpp() {
  return Rcpp::CharacterVector::create("lasso_design_path_cpp", "ssnal_solve_path_cpp", "glm_sieve_path_cpp",
                                       "glm_lasso_certify_cpp", "ssnal_sieve_path_cpp",
                                       "sparse_ssnal_solve_path_cpp", "sparse_ssnal_sieve_path_cpp",
                                       "sparse_glm_sieve_path_cpp", "sparse_glm_lasso_certify_cpp");
}

namespace {
// R_CheckUserInterrupt() long-jumps on an interrupt; run it inside
// R_ToplevelExec so the main thread can poll while workers run.
void check_interrupt_fn(void*) { R_CheckUserInterrupt(); }
bool pending_interrupt() { return !R_ToplevelExec(check_interrupt_fn, nullptr); }
}  // namespace

// jobs: list of list(entry = <name>, args = <named list>). A job whose
// arguments cannot be converted, or that fails on a worker, returns NULL and
// the R caller solves that fold serially.
// [[Rcpp::export]]
Rcpp::List cv_thread_batch_cpp(Rcpp::List jobs, int threads) {
  const int m = jobs.size();
  std::vector<std::unique_ptr<CvJob>> parsed(m);
  for (int i = 0; i < m; ++i) {
    try {
      Rcpp::List ji = jobs[i];
      parsed[i] = parse_job(Rcpp::as<std::string>(ji["entry"]), Rcpp::as<Rcpp::List>(ji["args"]));
    } catch (const std::exception&) {
      parsed[i].reset();
    }
  }
  // One-time static initializations happen here, before any worker starts.
#if !EIGEN_VERSION_AT_LEAST(3, 4, 90)
  Eigen::initParallel();               // not needed, and deprecated, in Eigen 5
#endif
  (void) glm_prof_on();
  std::atomic<bool> cancel(false);       // this batch's cancel flag
  std::atomic<int> next(0);
  int active = 0;                        // guarded by mu
  std::mutex mu;
  std::condition_variable done;
  auto work = [&]() {
    cv_worker_thread = true;
    cv_cancel_flag = &cancel;
    for (int i = next.fetch_add(1); i < m; i = next.fetch_add(1))
      if (parsed[i]) parsed[i]->run();
    cv_cancel_flag = nullptr;
    cv_worker_thread = false;
    { std::lock_guard<std::mutex> lk(mu); --active; }
    done.notify_one();
  };
  // The main thread coordinates: it starts the workers, polls for a user
  // interrupt every 100 ms (setting the cancel flag that the engines' checks
  // read), and joins. If a thread cannot be created, the jobs left are run by
  // the threads already started, or by the main thread when none started.
  const int nt = std::max(1, std::min(threads, m));
  cv_worker_count.store(nt);   // memory budgets per worker
  struct CountReset { ~CountReset() { cv_worker_count.store(1); } } count_reset;
  std::vector<std::thread> pool;
  for (int t = 0; t < nt; ++t) {
    { std::lock_guard<std::mutex> lk(mu); ++active; }
    try {
      pool.emplace_back(work);
    } catch (...) {
      std::lock_guard<std::mutex> lk(mu); --active;
      break;
    }
  }
  bool interrupted = false;
  if (pool.empty()) {
    { std::lock_guard<std::mutex> lk(mu); ++active; }
    work();
  } else {
    for (;;) {
      {
        // Wakes as soon as the last worker finishes, otherwise every 100 ms
        // to look for a user interrupt.
        std::unique_lock<std::mutex> lk(mu);
        if (done.wait_for(lk, std::chrono::milliseconds(100), [&] { return active == 0; })) break;
      }
      // Polled with the lock released: R_ProcessEvents can run R callbacks
      // in GUI front ends, and finishing workers must not wait on them. A
      // callback that starts another batch gets its own cancel flag.
      if (!interrupted && pending_interrupt()) { interrupted = true; cancel.store(true); }
    }
  }
  for (auto& th : pool) th.join();
  if (interrupted) throw Rcpp::internal::InterruptedException();
  Rcpp::List out(m);
  for (int i = 0; i < m; ++i)
    out[i] = (parsed[i] && !parsed[i]->failed) ? parsed[i]->finish() : R_NilValue;
  return out;
}

// The routines are called only through their registered symbols.
// [[Rcpp::init]]
void sparsenal_force_symbols(DllInfo* dll) { R_forceSymbols(dll, TRUE); }

// Whether large dense products use Apple's Accelerate library
// (apple_products.h). `on` changes it for this session; NA only asks.
// Returns the setting before the call, and NA where the library is not used.
// [[Rcpp::export]]
Rcpp::LogicalVector apple_products_cpp(Rcpp::LogicalVector on) {
#if defined(__APPLE__) && defined(__aarch64__)
  sparsenal::apple::Library& lib = sparsenal::apple::library();
  if (!lib.found) return Rcpp::LogicalVector::create(NA_LOGICAL);
  const bool before = lib.on;
  if (on.size() == 1 && on[0] != NA_LOGICAL) lib.on = on[0] != 0;
  return Rcpp::LogicalVector::create(before);
#else
  return Rcpp::LogicalVector::create(NA_LOGICAL);
#endif
}
