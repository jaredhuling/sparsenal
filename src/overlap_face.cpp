#ifndef EIGEN_DONT_PARALLELIZE  // also set in src/Makevars
#define EIGEN_DONT_PARALLELIZE
#endif
// [[Rcpp::depends(RcppEigen)]]
#define SPARSENAL_DEFINE_OVERLAP
#include "apple_products.h"
#include <RcppEigen.h>
#include "overlap_face.h"
#include "groupfused_mcp.h"
#include "groupfused_twin.h"
using namespace Rcpp;

// Upper bounds on the distance to the minimum of
//   Q(b) = 1/2 ||y - X b||^2 + sum_g psi_g(b_g)
// at each column of B, where the rows of group g select the coefficients
// `col` with the entries `entry` (b_g has the elements entry_i b_col(i)) and psi_g is either r_g ||u|| (curv_g = 0) or a quadratic with
// curvature curv_g > 0 and gradient r_g u / ||u|| at u = b_g. These are the
// penalty itself for the lasso and the convex majorants of the stages for MCP
// and TWIN. For theta with X'theta = D'z,
//   Q(b) - min Q <= 1/2 ||y - X b - theta||^2 + sum_g e_g,
//   e_g = r_g ||b_g|| - z_g'b_g with ||z_g|| <= r_g,   or
//   e_g = ||z_g - r_g b_g / ||b_g|| ||^2 / (2 curv_g).
// theta starts as the residual. Its part along the columns that no group
// penalizes is removed, the rest of X'theta - D'z is added to z, and theta and
// z are scaled into the balls. When this leaves a large bound (a group with
// a tiny radius), the residual is corrected on every nonzero coefficient.
// theta = 0 is tried first.
// [[Rcpp::export]]
List overlap_gap_cpp(const Eigen::Map<Eigen::MatrixXd> X, const Eigen::Map<Eigen::VectorXd> y, const IntegerVector col,
                     const Eigen::Map<Eigen::VectorXd> entry,
                     const IntegerVector gid, const Eigen::Map<Eigen::MatrixXd> R, const Eigen::Map<Eigen::MatrixXd> curv,
                     const Eigen::Map<Eigen::MatrixXd> B, const Eigen::Map<Eigen::MatrixXd> Z, const Eigen::Map<Eigen::VectorXd> accept) {
  const int n = X.rows(), p = X.cols(), m = col.size(), ng = R.rows(), nl = B.cols();
  if (B.rows() != p || Z.rows() != m || Z.cols() != nl || R.cols() != nl || curv.rows() != ng ||
      curv.cols() != nl || gid.size() != m || entry.size() != m || y.size() != n || accept.size() != nl) stop("Incompatible dimensions.");
  for (int i = 0; i < m; ++i) if (col[i] < 1 || col[i] > p || gid[i] < 1 || gid[i] > ng) stop("Invalid index.");
  const Eigen::MatrixXd Res = (-(X * B)).colwise() + y;
  const Eigen::MatrixXd Score = X.transpose() * Res;
  Eigen::VectorXd bound = Eigen::VectorXd::Constant(nl, R_PosInf), loss(nl);
  for (int j = 0; j < nl; ++j) {
    checkUserInterrupt();
    const Eigen::VectorXd b = B.col(j), res = Res.col(j);
    loss(j) = 0.5 * res.squaredNorm();
    if (!b.allFinite() || !Z.col(j).allFinite() || !res.allFinite()) continue;
    Eigen::VectorXd norm = Eigen::VectorXd::Zero(ng);
    for (int i = 0; i < m; ++i) { const double u = entry(i) * b(col[i] - 1); norm(gid[i] - 1) += u * u; }
    norm = norm.cwiseSqrt();
    // theta = 0 and z = 0 satisfy X'theta = D'z. This bound is small when the
    // fit interpolates y and no group with b_g != 0 is penalized.
    double none = loss(j);
    for (int g = 0; g < ng; ++g)
      none += curv(g, j) > 0 ? (norm(g) > 0 ? R(g, j) * R(g, j) / (2 * curv(g, j)) : 0.0) : std::max(0.0, R(g, j)) * norm(g);
    if (std::isfinite(none)) bound(j) = none;
    if (bound(j) <= accept(j)) continue;
    // The row of each coefficient that takes up X'theta - D'z: a group with
    // curvature, else the largest radius.
    std::vector<int> row(p, -1);
    for (int i = 0; i < m; ++i) {
      const int g = gid[i] - 1, c = col[i] - 1;
      if (!(R(g, j) > 0) && !(curv(g, j) > 0)) continue;
      auto rank = [&](int k) { const int h = gid[k] - 1; return curv(h, j) > 0 ? R_PosInf : R(h, j) * std::abs(entry(k)); };
      if (row[c] < 0 || rank(i) > rank(row[c])) row[c] = i;
    }
    for (int attempt = 0; attempt < 2; ++attempt) {
      Eigen::VectorXd miss = Score.col(j), z = Z.col(j);
      for (int i = 0; i < m; ++i) {
        if (!(R(gid[i] - 1, j) > 0) && !(curv(gid[i] - 1, j) > 0)) z(i) = 0;
        miss(col[i] - 1) -= entry(i) * z(i);
      }
      std::vector<int> fix;                      // coefficients corrected exactly
      for (int c = 0; c < p; ++c) if (row[c] < 0 || (attempt && b(c) != 0)) fix.push_back(c);
      Eigen::VectorXd theta = res;
      if (!fix.empty()) {
        const int k = fix.size();
        if (k > n || k > 3000) break;
        Eigen::MatrixXd A(n, k);
        Eigen::VectorXd e(k);
        for (int c = 0; c < k; ++c) { A.col(c) = X.col(fix[c]); e(c) = miss(fix[c]); }
        Eigen::MatrixXd H = Eigen::MatrixXd::Zero(k, k);
        sparsenal::add_gram(H, A.transpose());
        const Eigen::LLT<Eigen::MatrixXd> L(H);
        if (L.info() != Eigen::Success || !(L.rcond() > 1e-12)) break;
        Eigen::VectorXd d = L.solve(e);
        d += L.solve(e - A.transpose() * (A * d));
        theta -= A * d;
        miss += X.transpose() * (theta - res);
        // What is left there is rounding.
        const double noise = 1e-11 * (1 + Score.col(j).cwiseAbs().maxCoeff() + (X.transpose() * y).cwiseAbs().maxCoeff());
        bool small = true;
        for (int c : fix) { small = small && std::abs(miss(c)) <= noise; miss(c) = 0; }
        if (!small) break;
      }
      for (int c = 0; c < p; ++c) if (row[c] >= 0) z(row[c]) += miss(c) / entry(row[c]);
      Eigen::VectorXd size = Eigen::VectorXd::Zero(ng);
      for (int i = 0; i < m; ++i) size(gid[i] - 1) += z(i) * z(i);
      double s = 1;
      for (int g = 0; g < ng; ++g) if (!(curv(g, j) > 0) && size(g) > R(g, j) * R(g, j)) s = std::min(s, R(g, j) / std::sqrt(size(g)));
      double sum = 0.5 * (res - s * theta).squaredNorm();
      Eigen::VectorXd e = Eigen::VectorXd::Zero(ng);
      for (int i = 0; i < m; ++i) {
        const int g = gid[i] - 1;
        const double u = entry(i) * b(col[i] - 1);
        if (curv(g, j) > 0) {
          const double t = s * z(i) - (norm(g) > 0 ? R(g, j) * u / norm(g) : 0.0);
          e(g) += t * t / (2 * curv(g, j));
        } else e(g) -= s * z(i) * u;
      }
      for (int g = 0; g < ng; ++g) sum += curv(g, j) > 0 ? e(g) : std::max(0.0, R(g, j) * norm(g) + e(g));
      if (std::isfinite(sum)) bound(j) = std::min(bound(j), sum);
      if (bound(j) <= accept(j)) break;
    }
  }
  return List::create(_["bound"] = bound, _["loss"] = loss);
}

// TWIN on overlapping groups of coefficients with a dense design:
//   1/2 ||y - X b||^2 + lambda sum_g w_g rho(||b_g||; tau).
// Each point starts at the last one. A convex stage (the tangent line of rho on
// the groups at most tau, the quadratic majorizer beyond) can release or drop
// groups, then Newton steps minimize the objective itself.
// [[Rcpp::export]]
List overlap_twin_path_cpp(const Eigen::Map<Eigen::MatrixXd> X, const Eigen::Map<Eigen::VectorXd> y,
                           const Eigen::Map<Eigen::SparseMatrix<double>> D, const Eigen::VectorXi id,
                           const Eigen::VectorXd w, const Eigen::VectorXd lambda, int variant, double tau, double tol,
                           NumericVector path_stop) {
  using namespace sparsenal;
  if (path_stop.size() != 5) stop("path_stop must have 5 entries");
  DiagnosticSession diagnostics(lambda.size());
  const Eigen::SparseMatrix<double> op = D;
  const GfGroups G = gf_make_groups(id, w);
  const int m = op.rows(), p = op.cols(), ng = G.ng, nl = lambda.size();
  OverlapFaceSolver solver(X, y, op);
  if (!solver.usable) return List();
  std::vector<int> col;
  Eigen::VectorXd entry;
  overlap_rows(op, col, entry);
  OverlapCurve curve;
  curve.kind = OverlapCurve::twin;
  curve.pen = TwinPenalty{variant, tau};
  const double atb = (X.transpose() * y).cwiseAbs().maxCoeff();
  PathStop rule;
  rule.dfmax = (int)path_stop[0]; rule.pmax = (int)path_stop[1];
  rule.fdev = path_stop[2]; rule.devmax = path_stop[3]; rule.nulldev = path_stop[4];
  std::vector<char> ever(p, 0);
  auto norms = [&](const Eigen::VectorXd& b) {
    Eigen::VectorXd t = Eigen::VectorXd::Zero(ng);
    for (int i = 0; i < m; ++i) { const double u = entry(i) * b(col[i]); t(id(i)) += u * u; }
    return Eigen::VectorXd(t.cwiseSqrt());
  };
  // Residual of the stationarity conditions, with z_g = lambda w_g rho'(t) u/t
  // away from zero and ||z_g|| <= 2 lambda w_g / tau at zero.
  auto residual = [&](const Eigen::VectorXd& b, const Eigen::VectorXd& z, double lam) {
    Eigen::VectorXd miss = X.transpose() * (X * b - y);
    const Eigen::VectorXd t = norms(b);
    Eigen::VectorXd zn = Eigen::VectorXd::Zero(ng), off = Eigen::VectorXd::Zero(ng);
    for (int i = 0; i < m; ++i) {
      const int g = id(i);
      miss(col[i]) += entry(i) * z(i);
      zn(g) += z(i) * z(i);
      if (t(g) > 0) off(g) = std::max(off(g), std::abs(z(i) - lam * w(g) * curve.pen.rho_prime(t(g)) * entry(i) * b(col[i]) / t(g)));
    }
    double worst = miss.cwiseAbs().maxCoeff();
    const double small = 1e-8 * (1 + b.cwiseAbs().maxCoeff());   // zero to the tolerance
    for (int g = 0; g < ng; ++g)
      worst = std::max(worst, t(g) > small ? off(g) : std::sqrt(zn(g)) - curve.slope0(lam * w(g)));
    return worst / (1 + b.cwiseAbs().maxCoeff() + atb);
  };
  auto value = [&](const Eigen::VectorXd& b, double lam) {
    const Eigen::VectorXd t = norms(b);
    double f = 0.5 * (y - X * b).squaredNorm();
    for (int g = 0; g < ng; ++g) f += curve.value(t(g), lam * w(g));
    return f;
  };
  Eigen::MatrixXd B = Eigen::MatrixXd::Zero(p, nl), Z = Eigen::MatrixXd::Zero(m, nl);
  Eigen::VectorXd kkt = Eigen::VectorXd::Constant(nl, R_PosInf), objective(nl);
  IntegerVector steps(nl);
  Eigen::VectorXd b = Eigen::VectorXd::Zero(p), z = Eigen::VectorXd::Zero(m);
  int nfit = 0;
  for (int j = 0; j < nl; ++j) {
    checkUserInterrupt();
    DiagnosticPoint point(j);
    diag_algorithm(Algorithm::active_newton);
    const int before = solver.newton_steps;
    GroupfusedResult r;
    const Eigen::VectorXd from = b;
    const double f0 = value(b, lambda(j));
    solver.start(b, z, G, 1e-8 * (1 + b.cwiseAbs().maxCoeff()));
    bool ok = solver.solve(lambda(j), G, curve, tol, r);
    if (ok) { b = r.beta; z = r.z2; }
    if (ok && value(b, lambda(j)) > f0 + 1e-9 * (1 + std::abs(f0))) ok = false;
    B.col(j) = b; Z.col(j) = z;
    kkt(j) = ok ? residual(b, z, lambda(j)) : R_PosInf;
    objective(j) = value(b, lambda(j));
    steps[j] = solver.newton_steps - before;
    ++nfit;
    int df = 0, ever_active = 0;
    for (int i = 0; i < p; ++i) if (b(i) != 0) { ++df; ever[i] = 1; }
    for (char e : ever) ever_active += e;
    if (rule.should_stop(df, ever_active, (y - X * b).squaredNorm(), kkt(j) <= tol)) break;
  }
  return List::create(_["beta"] = B.leftCols(nfit), _["dual"] = Z.leftCols(nfit), _["kkt"] = kkt.head(nfit),
                      _["objective"] = objective.head(nfit), _["stages"] = IntegerVector(steps.begin(), steps.begin() + nfit), _["nfit"] = nfit,
                      _["diagnostics"] = diagnostics.to_R(nfit));
}

// Overlapping groups with a logistic or Poisson (log link) loss and an
// unpenalized intercept,
//   sum_i w_i loss(y_i, o_i + a + x_i'b) + lambda sum_g w_g ||b_g||,
// by proximal Newton steps. The quadratic problem of a step goes to the
// active-set solver. The gradient is exact at every step, and the Hessian is
// kept, also along the path, until the residual falls by less than a factor
// of 5. Coefficient j multiplies column phys[j] of X (latent copies share
// columns) and row i of the penalty selects coefficient rows[i] of group id[i],
// all from 0, with entry entry[i]. Returns an empty list when a point is not solved.
// [[Rcpp::export]]
List overlap_glm_path_cpp(const Eigen::Map<Eigen::MatrixXd> X, const Eigen::Map<Eigen::VectorXd> y,
                          const Eigen::Map<Eigen::VectorXd> weights, const Eigen::Map<Eigen::VectorXd> offset,
                          bool binomial, std::vector<int> phys, std::vector<int> rows,
                          const Eigen::VectorXd entry, const Eigen::VectorXi id,
                          const Eigen::VectorXd w, const Eigen::VectorXd lambda, double a0, double tol,
                          int max_steps = 100) {
  using namespace sparsenal;
  const int n = X.rows(), p = phys.size(), m = rows.size(), nl = lambda.size();
  if (!overlap_face_enabled() || y.size() != n || weights.size() != n || offset.size() != n || id.size() != m || entry.size() != m ||
      !(w.minCoeff() > 0) || !(weights.minCoeff() > 0)) return List();
  for (int j : phys) if (j < 0 || j >= X.cols()) stop("Invalid index.");
  for (int j : rows) if (j < 0 || j >= p) stop("Invalid index.");
  DiagnosticSession diagnostics(nl);
  const GfGroups G = gf_make_groups(id, w);
  auto design = [&](const Eigen::VectorXd& b) {
    Eigen::VectorXd u = Eigen::VectorXd::Zero(X.cols());
    for (int j = 0; j < p; ++j) u(phys[j]) += b(j);
    return Eigen::VectorXd(X * u);
  };
  auto mean = [&](const Eigen::VectorXd& eta) {
    return Eigen::VectorXd(binomial ? Eigen::VectorXd((1 + (-eta.array()).exp()).inverse()) : Eigen::VectorXd(eta.array().exp()));
  };
  auto loss = [&](const Eigen::VectorXd& eta) {
    if (!eta.allFinite()) return R_PosInf;
    double f = 0;
    for (int i = 0; i < n; ++i)
      f += weights(i) * ((binomial ? std::max(eta(i), 0.0) + std::log1p(std::exp(-std::abs(eta(i)))) : std::exp(eta(i))) - y(i) * eta(i));
    return f;
  };
  auto penalty = [&](const Eigen::VectorXd& b, double lam) {
    double f = 0;
    for (int g = 0; g < G.ng; ++g) {
      double s = 0;
      for (int i : G.groups[g]) { const double u = entry(i) * b(rows[i]); s += u * u; }
      f += w(g) * std::sqrt(s);
    }
    return lam * f;
  };
  Eigen::VectorXd b = Eigen::VectorXd::Zero(p), z = Eigen::VectorXd::Zero(m), xb = Eigen::VectorXd::Zero(n);
  double a = a0;
  Eigen::VectorXd eta = offset.array() + a;
  Eigen::VectorXd e = weights.cwiseProduct(mean(eta) - y);
  const double scale = 1 + (X.transpose() * e).cwiseAbs().maxCoeff();
  Eigen::MatrixXd B(p, nl), Z(m, nl), A;
  Eigen::VectorXd A0(nl), kkt(nl), objective(nl), W, sw, mx;
  IntegerVector steps(nl), hessians(nl);
  std::unique_ptr<OverlapFaceSolver> solver;
  kkt.setConstant(R_PosInf);
  // The relative gap of the certificate needs a smaller residual when little
  // deviance is left.
  double saturated = 0;
  for (int i = 0; i < n; ++i) {
    const double v = y(i);
    if (v > 0) saturated += weights(i) * v * ((binomial ? 0.0 : 1.0) - std::log(v));
    if (binomial && v < 1) saturated -= weights(i) * (1 - v) * std::log(1 - v);
  }
  const double none = loss(eta) - saturated;
  double tight = 1;                              // smaller when large coefficients multiply the residual
  auto goal = [&]() {
    const double left = none > 0 ? (loss(eta) - saturated) / none : 1.0;
    return 0.05 * tol * tight * std::max(0.02, std::min(1.0, 2 * left));
  };
  double total = 0;
  int solved = 0;                                // points of the path; the caller continues from there
  for (int j = 0; j < nl; ++j) {
    DiagnosticPoint point(j);
    diag_algorithm(Algorithm::active_newton);
    const double lam = lambda(j);
    double last = R_PosInf;
    bool refresh = !solver, done = false;
    int it = 0;
    for (; it < max_steps && !done; ++it) {
      checkUserInterrupt();
      const bool fresh = refresh;
      if (refresh) {
        const Eigen::VectorXd mu = mean(eta);
        W = weights.cwiseProduct(binomial ? Eigen::VectorXd(mu.array() * (1 - mu.array())) : mu).cwiseMax(1e-10 * weights.maxCoeff());
        sw = W.cwiseSqrt();
        total = W.sum();
        mx = X.transpose() * W / total;
        A.resize(n, X.cols());
        for (int k = 0; k < X.cols(); ++k) A.col(k) = sw.array() * (X.col(k).array() - mx(k));
        ++hessians[j];
        refresh = false;
      }
      // The working response with this Hessian and the current gradient.
      const Eigen::VectorXd working = xb.array() + a - e.array() / W.array();
      const double my = W.dot(working) / total;
      const Eigen::VectorXd yw = sw.array() * (working.array() - my);
      if (fresh) solver.reset(new OverlapFaceSolver(A, yw, phys, rows, entry)); else solver->set_response(yw);
      if (!solver->usable) return List();
      solver->accuracy = std::max(0.2 * goal(), std::min(1e-4, 0.02 * last));
      GroupfusedResult r;
      bool ok = false;
      // An accuracy that cannot be reached is relaxed, but not beyond what the
      // tolerance of the path needs.
      for (int attempt = 0; !ok && attempt < 3; ++attempt) {
        if (attempt) {
          if (solver->accuracy >= 0.2 * tol) break;
          solver->accuracy = std::min(0.2 * tol, 5 * solver->accuracy);
        }
        solver->start(b, z, G, 1e-8 * (1 + b.cwiseAbs().maxCoeff()));
        ok = solver->solve(lam, G, std::min(1e-8, 1e-3 * tol), r);
      }
      if (!ok) {
        if (fresh) break;
        refresh = true;
        continue;
      }
      double shift = 0;
      for (int k = 0; k < p; ++k) shift += mx(phys[k]) * r.beta(k);
      const Eigen::VectorXd db = r.beta - b, dx = design(db);
      const double da = my - shift - a, old = loss(eta), pen = penalty(b, lam);
      const double slope = e.dot(Eigen::VectorXd(dx.array() + da)) + penalty(r.beta, lam) - pen;
      double t = 1;
      bool moved = false;
      for (int h = 0; h < 30; ++h, t *= 0.5) {
        const Eigen::VectorXd next = eta.array() + t * (dx.array() + da);
        const double f = loss(next) + penalty(b + t * db, lam);
        if (std::isfinite(f) && f <= old + pen + 1e-4 * t * std::min(0.0, slope) + 1e-13 * (1 + std::abs(old + pen))) {
          b = t == 1 ? r.beta : Eigen::VectorXd(b + t * db);
          a += t * da;
          moved = true;
          break;
        }
      }
      xb = design(b);
      eta = xb + offset;
      eta.array() += a;
      e = weights.cwiseProduct(mean(eta) - y);
      z = r.z2;
      // Residual of the optimality conditions of the original loss.
      const Eigen::VectorXd g = X.transpose() * e;
      Eigen::VectorXd miss(p);
      for (int k = 0; k < p; ++k) miss(k) = g(phys[k]);
      for (int i = 0; i < m; ++i) miss(rows[i]) += entry(i) * z(i);
      double res = std::max(std::abs(e.sum()), miss.cwiseAbs().maxCoeff() / scale);
      for (int s = 0; s < G.ng; ++s) {
        double q = 0, zz = 0;
        for (int i : G.groups[s]) { const double u = z(i) + entry(i) * b(rows[i]); q += u * u; zz += z(i) * z(i); }
        const double rad = lam * w(s), keep = q > rad * rad ? rad / std::sqrt(q) : 1.0;
        for (int i : G.groups[s]) res = std::max(res, std::abs(z(i) - keep * (z(i) + entry(i) * b(rows[i]))));
        res = std::max(res, std::sqrt(zz) - rad);
      }
      kkt(j) = res;
      // The gap also contains the residual times the coefficients.
      if (res <= goal()) {
        const double part = miss.cwiseAbs().dot(b.cwiseAbs()) + std::abs(a * e.sum());
        const double most = 0.2 * tol * (loss(eta) - saturated + penalty(b, lam));
        if (part > most && tight > 1e-4) tight = std::max(1e-4, tight * std::max(0.01, 0.3 * most / part));
      }
      done = res <= goal() || (res <= tol && fresh && it > 0 && res > 0.3 * last);
      if (!done && !moved && fresh) { done = res <= tol; if (!done) break; }
      refresh = !moved || res > 0.2 * last;
      last = res;
    }
    if (!(kkt(j) <= tol)) break;
    B.col(j) = b; Z.col(j) = z; A0(j) = a; steps[j] = it;
    objective(j) = loss(eta) + penalty(b, lam);
    ++solved;
  }
  if (!solved) return List();
  return List::create(_["beta"] = B, _["a0"] = A0, _["dual"] = Z, _["kkt"] = kkt, _["objective"] = objective,
                      _["solved"] = solved, _["steps"] = steps, _["hessians"] = hessians, _["diagnostics"] = diagnostics.to_R(nl));
}
