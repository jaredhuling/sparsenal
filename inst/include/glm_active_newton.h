#ifndef SPARSENAL_GLM_ACTIVE_NEWTON_H
#define SPARSENAL_GLM_ACTIVE_NEWTON_H

#include "sparsenal_types.h"
#include "families.h"
#include "penalty_twin.h"
#include "glm_cd_inner.h"
#include "sparse_design.h"
#include "consistent_solve.h"
#include "score_history.h"
#include "solver_diagnostics.h"
#include "ridge_gap.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

namespace sparsenal {

// Path solver for the lasso, MCP and TWIN with a logistic likelihood or a
// Poisson or Gamma likelihood with the log link,
//   min  (1/n) sum_i w_i loss(y_i, a0 + off_i + x_i'b) + sum_j P(b_j; lambda pf_j),
// P(b; l) = l |b| for the lasso, MCP(|b|; l, gamma) for finite gamma and
// l rho(|b|) for TWIN (penalty_twin.h). The
// nonzero coefficients keep their signs between changes of the active set, so
// on that set the objective is smooth (piecewise for MCP) and is minimized by
// Newton steps with a line search on the original objective.
//   - One Cholesky factor of the weighted Gram matrix (with the intercept)
//     follows the whole path. Columns are appended and deleted exactly; the
//     weights in the factor are those of the last refactorization, and
//     conjugate gradients with this factor as preconditioner solve the system
//     with the current weights. A slow solve triggers a refactorization.
//     Sparse designs use the diagonal of the system instead while that is
//     cheaper, with the active columns copied into rows for the products.
//   - Entering columns first get a few coordinate-descent cycles on the
//     quadratic model, which sets their signs and lowers the objective.
//   - A coefficient that crosses zero leaves the active set.
//   - A point is accepted only after the predictor is recomputed from the
//     coefficients and the gradient of all p columns is checked.
// MCP adds these rules. The negative curvature of the penalty enters the
// Newton system; along a direction of negative curvature the system without it
// gives the direction, and the step is lengthened while the objective falls.
// Where a coordinate has two local minimizers, the lower one is taken (jump).
// The accepted point is refined until the scores of the coefficients past the
// knot are at rounding level, which its certificate needs (finish).
// Screening misses more columns than for the lasso, so all columns are checked
// at a rough solution before the accurate one.
// TWIN has the rules for MCP, and columns enter through the jumps, because zero
// is a local minimizer of every coordinate. Among the columns for which the
// quadratic model has a lower minimizer, the one whose entry lowers the
// objective most joins first (jump_twin, enter_best).
// With tilt > 0 (lasso and MCP) the penalty has the additional part
// tilt l b^2 / 2 for each coefficient, l = lambda pf_j the level of its first
// part (ridge_path.h). It enters the gradient, the Newton system and its
// factor, and the curvature of every coordinate.
// solve() returns false when it does not reach the target; the caller then
// uses the previous engine. SSNAL_GLM_ACTIVE_NEWTON=0 keeps that engine.
inline bool glm_active_newton_enabled() {
  const char* e = std::getenv("SSNAL_GLM_ACTIVE_NEWTON");
  return !e || std::atoi(e) != 0;
}
inline bool glm_active_newton_family(int code) {
  return code == fglm::FAM_BINOMIAL_LOGIT || code == fglm::FAM_POISSON_LOG || code == fglm::FAM_GAMMA_LOG;
}

// Most predictors are excluded without computing their scores, from bounds
// based on earlier residuals (score_history.h). For MCP and TWIN, whether zero
// is the lower minimizer of a coordinate also depends on its curvature
// sum_i w_i x_ij^2 (about the weighted mean for TWIN), which is bounded below
// in the same way from its values at earlier weights (curvature_floor). A
// jump is looked for with approximate values first (likely), and only when
// none is found do the bounds have to exclude the other predictors (undecided).
// SSNAL_GLM_SCORE_BOUNDS=0 computes the scores of all predictors at each point.
inline bool glm_score_bounds_enabled() {
  const char* e = std::getenv("SSNAL_GLM_SCORE_BOUNDS");
  return !(e && std::string(e) == "0");
}

// SSNAL_GLM_SINGLE=0 runs every product in double precision.
inline bool glm_single_enabled() {
  const char* e = std::getenv("SSNAL_GLM_SINGLE");
  return !(e && std::string(e) == "0");
}

// Columns of the design as the solver reads them. shift(j) is the multiple of
// the all-ones vector left out of column j; the intercept accounts for it.
// The active columns are kept in one dense block.
template <typename Design>
struct NewtonColumns {
  static constexpr bool sparse = false;
  const Design& X;
  const int n, p;
  MatrixXd XS;
  // Single-precision copies: of the active columns, for the conjugate-gradient
  // iterations, and of all columns, for the scores (score_bounds).
  Eigen::MatrixXf FS, FX;
  bool single = false;
  explicit NewtonColumns(const Design& X_) : X(X_), n(X_.rows()), p(X_.cols()) {}
  void copy_all() { FX = X.template cast<float>(); }
  // Scores X'v in single precision, summed in double over blocks of rows. The
  // error for column j is at most ||x_j|| times the value returned.
  double scores(const VectorXd& v, VectorXd& out) const {
    const int block = 2048;
    const Eigen::VectorXf f = v.cast<float>();
    out.setZero(p);
    Eigen::VectorXf part(p);
    for (int a = 0; a < n; a += block) {
      const int m = std::min(block, n - a);
      part.noalias() = FX.middleRows(a, m).transpose() * f.segment(a, m);
      out += part.cast<double>();
    }
    return (std::min(block, n) + 8.0) * 6.0e-8 * v.norm();
  }
  // out = [1 XS]' diag(w) [1 XS] q, in single precision.
  void normal(const Eigen::VectorXf& w, const VectorXd& q, int s, VectorXd& out) {
    fu.setConstant(n, (float)q(0));
    if (s) fu.noalias() += FS.leftCols(s) * q.tail(s).template cast<float>();
    fu.array() *= w.array();
    out(0) = fu.template cast<double>().sum();
    if (s) { fo.noalias() = FS.leftCols(s).transpose() * fu; out.tail(s) = fo.template cast<double>(); }
  }
  Eigen::VectorXf fu, fo;
  bool usable() const { return true; }
  double shift(int) const { return 0.0; }
  double dot(int j, const VectorXd& v) const { return X.col(j).dot(v); }
  VectorXd column_norms() const { return X.colwise().norm().transpose(); }
  // Sums of squares and sums of the columns with weights w, in single
  // precision when the copy exists. The errors for column j are at most the
  // value returned times ||x_j^2|| and ||x_j||.
  double moments(const VectorXd& w, VectorXd& square, VectorXd& sum) const {
    square.setZero(p); sum.setZero(p);
    if (!FX.size()) {
      VectorXd t(n);
      for (int j = 0; j < p; ++j) { t = w.cwiseProduct(X.col(j)); sum(j) = t.sum(); square(j) = t.dot(X.col(j)); }
      return 0.0;
    }
    const int block = 1024;
    const Eigen::VectorXf f = w.cast<float>();
    Eigen::VectorXf t(std::min(block, n));
    for (int j = 0; j < p; ++j) for (int a = 0; a < n; a += block) {
      const int m = std::min(block, n - a);
      t.head(m) = f.segment(a, m).cwiseProduct(FX.col(j).segment(a, m));
      sum(j) += t.head(m).sum(); square(j) += t.head(m).dot(FX.col(j).segment(a, m));
    }
    return (std::min(block, n) + 8.0) * 1.2e-7 * w.norm();
  }
  VectorXd square_norms() const { return X.array().square().matrix().colwise().norm().transpose(); }
  void add(int j, double c, VectorXd& out) const { out += c * X.col(j); }
  void wadd(int j, double c, const VectorXd& w, VectorXd& out) const {
    out.array() += c * w.array() * X.col(j).array();
  }
  double wnorm2(int j, const VectorXd& w) const { return (w.array() * X.col(j).array().square()).sum(); }
  void reserve(int c) {
    if (XS.cols() < c) {
      XS.conservativeResize(n, std::max(c, std::min(p, std::max(64, 2 * (int)XS.cols()))));
      FS.conservativeResize(n, XS.cols());
    }
  }
  void push(int j, int at) { reserve(at + 1); XS.col(at) = X.col(j); FS.col(at) = X.col(j).template cast<float>(); }
  void erase(int i, int s) {
    const int m = s - 1 - i;
    if (m <= 0) return;
    std::memmove(XS.data() + (size_t)n * i, XS.data() + (size_t)n * (i + 1), sizeof(double) * n * m);
    std::memmove(FS.data() + (size_t)n * i, FS.data() + (size_t)n * (i + 1), sizeof(float) * n * m);
  }
  template <typename V> void multiply(const V& v, int s, VectorXd& out) const {
    if (s) out.noalias() += XS.leftCols(s) * v;
  }
  VectorXd tmultiply(const VectorXd& r, int s) const { return XS.leftCols(s).transpose() * r; }
  // Lower triangle of [1 XS]' diag(w) [1 XS].
  void gram(const VectorXd& w, int s, MatrixXd& Q) const {
    const VectorXd sw = w.cwiseSqrt();
    MatrixXd A(n, s + 1);
    A.col(0) = sw;
    A.rightCols(s) = sw.asDiagonal() * XS.leftCols(s);
    Q.setZero(s + 1, s + 1);
    add_gram(Q, A.transpose());
  }
  // The last q active columns against [1 XS] (B) and among themselves (Q).
  void cross(const VectorXd& w, int s, int q, MatrixXd& B, MatrixXd& Q) const {
    const MatrixXd WN = w.asDiagonal() * XS.middleCols(s, q);
    B.resize(s + 1, q);
    B.row(0) = WN.colwise().sum();
    // The factor is a preconditioner: single precision is enough here.
    if (single && s) B.bottomRows(s) = (FS.leftCols(s).transpose() * WN.template cast<float>()).template cast<double>();
    else B.bottomRows(s).noalias() = XS.leftCols(s).transpose() * WN;
    Q.setZero(q, q);
    Q.triangularView<Eigen::Lower>() = XS.middleCols(s, q).transpose() * WN;
  }
  void pack(const VectorXd&, int) {}
  void packed_normal(const VectorXd&, double, const VectorXd&, VectorXd&) const {}
  double work(int s) const { return 2.0 * n * s; }
};

// Sparse designs: only the stored entries are read. The columns are scaled but
// not centered; shift(j) is the scaled center.
template <>
struct NewtonColumns<SparseAffineDesign> {
  static constexpr bool sparse = true;
  using It = SparseAffineDesign::Sparse::InnerIterator;
  const SparseAffineDesign& X;
  const int n, p;
  std::vector<int> act;
  double stored = 0.0;              // entries in the active columns
  explicit NewtonColumns(const SparseAffineDesign& X_) : X(X_), n(X_.rows()), p(X_.cols()) {}
  bool usable() const { return (X.row_scale.array() == 1.0).all(); }
  double shift(int j) const { return X.center(j) * X.invscale(j); }
  // Entries of column j: rows r[0..k), values x[0..k).
  struct Entries { const int* r; const double* x; int k; };
  Entries column(int j) const {
    const int c = X.columns[j], from = X.raw->outerIndexPtr()[c];
    return {X.raw->innerIndexPtr() + from, X.raw->valuePtr() + from, X.raw->outerIndexPtr()[c + 1] - from};
  }
  // Sum of f(i) over i < k in four partial sums, which avoids one serial chain
  // of additions.
  template <typename F> static double sum4(int k, F f) {
    double a = 0.0, b = 0.0, c = 0.0, d = 0.0;
    int i = 0;
    for (; i + 4 <= k; i += 4) { a += f(i); b += f(i + 1); c += f(i + 2); d += f(i + 3); }
    for (; i < k; ++i) a += f(i);
    return (a + b) + (c + d);
  }
  double dot(int j, const VectorXd& v) const {
    const Entries e = column(j);
    const double* y = v.data();
    return X.invscale(j) * sum4(e.k, [=](int i) { return e.x[i] * y[e.r[i]]; });
  }
  void add(int j, double c, VectorXd& out) const {
    const Entries e = column(j);
    double* o = out.data();
    c *= X.invscale(j);
    for (int i = 0; i < e.k; ++i) o[e.r[i]] += c * e.x[i];
  }
  void wadd(int j, double c, const VectorXd& w, VectorXd& out) const {
    const Entries e = column(j);
    double* o = out.data();
    const double* wt = w.data();
    c *= X.invscale(j);
    for (int i = 0; i < e.k; ++i) o[e.r[i]] += c * wt[e.r[i]] * e.x[i];
  }
  double wnorm2(int j, const VectorXd& w) const {
    const Entries e = column(j);
    const double* wt = w.data();
    return X.invscale(j) * X.invscale(j) * sum4(e.k, [=](int i) { return wt[e.r[i]] * e.x[i] * e.x[i]; });
  }
  double entries(int j) const { return column(j).k; }
  // Single precision and score bounds are for dense designs only.
  bool single = false;
  VectorXd column_norms() const { return VectorXd(); }
  double moments(const VectorXd&, VectorXd&, VectorXd&) const { return 0.0; }
  VectorXd square_norms() const { return VectorXd(); }
  void copy_all() {}
  double scores(const VectorXd&, VectorXd&) const { return 0.0; }
  void normal(const Eigen::VectorXf&, const VectorXd&, int, VectorXd&) {}
  void reserve(int) {}
  void push(int j, int at) { act.resize(at + 1); act[at] = j; stored += entries(j); }
  void erase(int i, int s) { stored -= entries(act[i]); act.erase(act.begin() + i); act.resize(s - 1); }
  template <typename V> void multiply(const V& v, int s, VectorXd& out) const {
    for (int i = 0; i < s; ++i) if (v(i) != 0.0) add(act[i], v(i), out);
  }
  VectorXd tmultiply(const VectorXd& r, int s) const {
    VectorXd o(s);
    for (int i = 0; i < s; ++i) o(i) = dot(act[i], r);
    return o;
  }
  void gram(const VectorXd& w, int s, MatrixXd& Q) const {
    // Row-wise copy of the active columns, then one pass over the rows.
    Q.setZero(s + 1, s + 1);
    Q(0, 0) = w.sum();
    std::vector<int> start(n + 1, 0);
    for (int i = 0; i < s; ++i) for (It it(*X.raw, X.columns[act[i]]); it; ++it) ++start[it.row() + 1];
    for (int i = 0; i < n; ++i) start[i + 1] += start[i];
    std::vector<int> col(start[n]), at(start.begin(), start.end() - 1);
    std::vector<double> val(start[n]);
    for (int i = 0; i < s; ++i) for (It it(*X.raw, X.columns[act[i]]); it; ++it) {
      const int k = at[it.row()]++;
      col[k] = i + 1; val[k] = it.value() * X.invscale(act[i]);
    }
    for (int r = 0; r < n; ++r) for (int a = start[r]; a < start[r + 1]; ++a) {
      const double v = w(r) * val[a];
      double* q = &Q(0, col[a]);
      Q(col[a], 0) += v;
      for (int b = a; b < start[r + 1]; ++b) q[col[b]] += v * val[b];
    }
  }
  // Row-wise copy of sqrt(w) times the active columns, for repeated products
  // with one set of weights.
  std::vector<int> pstart, pcol, pat;
  std::vector<double> pval;
  void pack(const VectorXd& root, int s) {
    pstart.assign(n + 1, 0);
    for (int i = 0; i < s; ++i) { const Entries e = column(act[i]); for (int k = 0; k < e.k; ++k) ++pstart[e.r[k] + 1]; }
    for (int i = 0; i < n; ++i) pstart[i + 1] += pstart[i];
    pcol.resize(pstart[n]); pval.resize(pstart[n]);
    pat.assign(pstart.begin(), pstart.end() - 1);
    for (int i = 0; i < s; ++i) {
      const Entries e = column(act[i]);
      const double sc = X.invscale(act[i]);
      for (int k = 0; k < e.k; ++k) { const int a = pat[e.r[k]]++; pcol[a] = i; pval[a] = sc * e.x[k] * root(e.r[k]); }
    }
  }
  // out = P'(P q - c root) for the packed block P, in one pass over the rows.
  void packed_normal(const VectorXd& q, double c, const VectorXd& root, VectorXd& out) const {
    out.setZero();
    const double *x = pval.data(), *v = q.data();
    const int* col = pcol.data();
    double* o = out.data();
    for (int r = 0; r < n; ++r) {
      const int a = pstart[r], k = pstart[r + 1] - a;
      if (!k) continue;
      const double* xr = x + a; const int* cr = col + a;
      const double t = sum4(k, [=](int i) { return xr[i] * v[cr[i]]; }) - c * root(r);
      for (int i = 0; i < k; ++i) o[cr[i]] += t * xr[i];
    }
  }
  void cross(const VectorXd& w, int s, int q, MatrixXd& B, MatrixXd& Q) const {
    B.resize(s + 1, q); Q.setZero(q, q);
    VectorXd u = VectorXd::Zero(n);
    for (int c = 0; c < q; ++c) {
      const int j = act[s + c];
      wadd(j, 1.0, w, u);
      double sum = 0.0;
      for (It it(*X.raw, X.columns[j]); it; ++it) sum += u(it.row());
      B(0, c) = sum;
      for (int i = 0; i < s; ++i) B(i + 1, c) = dot(act[i], u);
      for (int i = c; i < q; ++i) Q(i, c) = dot(act[s + i], u);
      for (It it(*X.raw, X.columns[j]); it; ++it) u(it.row()) = 0.0;
    }
  }
  double work(int) const { return 4.0 * stored; }
};

template <typename Design>
class GlmActiveNewton {
 public:
  double a0 = 0.0, score = 0.0, dev = 0.0;
  int steps = 0;
  double tilt = 0.0;                // ratio of the ridge part to the first part of the penalty
  VectorXd g;                       // full gradient at the accepted point
  // For the optimality residual: equal to g where g was computed, and a lower
  // bound in magnitude where score_bounds() excluded the predictor.
  const VectorXd& gradient_bound() const { return low.size() ? low : g; }

  GlmActiveNewton(const Design& X_, const VectorXd& y_, const VectorXd& pw_,
                  const VectorXd& off_, int code_, const fglm::FamilyParams& par_,
                  const VectorXd& pf_ = VectorXd(),
                  double gamma_ = std::numeric_limits<double>::infinity(), const TwinPenalty* twin_ = nullptr)
      : X(X_), cols(X_), y(y_), pw(pw_), off(off_), code(code_), par(par_), pf(pf_), gamma(gamma_), twin(twin_),
        convex(!twin_ && std::isinf(gamma_)), rise(twin_ ? twin_->rho_prime(0.0) : 1.0),
        n(X_.rows()), p(X_.cols()), pos(p, -1), eta(n), mu(n), w(n), r(n),
        en(n), mn(n), Xd(n), hcol(p), hstamp(p, -1) {
    cols.single = single_on;
    if (bounded() && single_on) cols.copy_all();
  }

  bool usable() const { return cols.usable(); }
  // The fit explains all but a thousandth of the null deviance (separated
  // classes, or as many columns as rows).
  bool saturated_fit() const { return dev <= 1e-3 * null_dev; }
  bool ran_away() const { return runaway; }
  void retreat() {
    const Kept k = kept;
    const int used = steps;
    start(k.beta, k.a0, k.g);
    a0 = k.a0; score = k.score; dev = k.dev; steps = used;
    runaway = true;
  }

  // State taken from another solve: coefficients, intercept, full gradient.
  void start(const VectorXd& beta, double a, const VectorXd& grad) {
    for (int j : S) pos[j] = -1;
    for (int i = S.size() - 1; i >= 0; --i) cols.erase(i, i + 1);
    S.clear(); bs.clear(); sg.clear(); fac = false;
    b0 = a; g = grad; low.resize(0); high.resize(0);
    for (int j = 0; j < p; ++j) if (beta(j) != 0.0) {
      ensure(S.size() + 1);
      cols.push(j, S.size());
      b0 -= beta(j) * cols.shift(j);
      pos[j] = S.size(); S.push_back(j); bs.push_back(beta(j)); sg.push_back(sign(beta(j), j));
    }
    refresh_predictor();
    // Loss of the saturated model, so that the target below can use the
    // deviance-based objective of the duality-gap certificate.
    if (!convex && null_dev == 0.0) null_dev = null_deviance();
    a0 = a; dev = deviance();
    saturated = Lc - dev / (2.0 * n);
  }

  // As start(), with the scores taken from the bounds. False when they are not
  // in use.
  bool start(const VectorXd& beta, double a, double lam) {
    if (!bounded() || !g.size()) return false;
    start(beta, a, VectorXd(g));
    residual();
    if (!score_bounds(lam)) full_scores(lam);
    return true;
  }

  void coefficients(VectorXd& beta) const {
    beta.setZero(p);
    for (size_t i = 0; i < S.size(); ++i) beta(S[i]) = bs[i];
  }

  bool solve(double lam, double lam_prev, double tol, int max_steps) {
    kept.on = runaway = false;
    if (twin) {
      // With separated classes the objective can decrease towards infinity.
      // The stationary point before the jumps that led there is returned, or
      // the starting point when there is none.
      keep_point();
      kept.on = false;
      if (attempt(lam, lam_prev, tol, max_steps)) return true;
      if (deviance() <= 1e-3 * null_dev) retreat();
      return runaway;
    }
    const bool done = attempt(lam, lam_prev, tol, max_steps);
    // A jump that ends in a saturated fit (separated classes: no minimizer) or
    // in no stationary point is undone, and no more are tried on this path.
    if (!kept.on || (done && dev > 1e-3 * null_dev)) return done;
    const int used_steps = steps;
    jumps_on = false;
    start(kept.beta, kept.a0, kept.g);
    const bool ok = attempt(lam, lam, tol, max_steps);
    steps += used_steps;
    return ok;
  }

 private:
  bool attempt(double lam, double lam_prev, double tol, int max_steps) {
    steps = 0; budget = convex ? max_steps : 4 * max_steps; level = lam;
    if (!std::isfinite(Lc)) return false;
    const double gnorm = g.norm();
    std::vector<int> C;
    for (int j = 0; j < p; ++j)
      if (pos[j] < 0 && std::abs(g(j)) >= rise * fj(j) * (2.0 * lam - lam_prev)) C.push_back(j);
    if (!S.empty() && lam < lam_prev) predict(lam, lam_prev);
    int failed = 0, jumps = 0;
    // MCP: screening misses more columns than for the lasso, so all columns are
    // checked at a rough solution before the accurate one.
    const double rough = convex ? 0.0 : rough_level * rise * lam;
    bool checked = rough == 0.0;
    for (int round = 0; round < round_cap; ++round) {
      check_interrupt();
      diag_work(Work::sieve_rounds);
      const double fine = target(tol, lam, gnorm), goal = checked ? fine : std::max(fine, rough);
      residual();
      const double excess = admit(C, lam, goal, round);
      double fres = 0.0;
      const int state = newton(lam, goal, excess, fres);
      if (state < 0) return false;
      if (state == 0 && ++failed > 2) return false;
      if (excess > goal || fres > goal) continue;
      if (!checked) {
        if (!score_bounds(lam)) full_scores(lam);
        const size_t before = C.size();
        for (int j = 0; j < p; ++j)
          if (pos[j] < 0 && std::abs(g(j)) > rise * lam * fj(j) + goal) C.push_back(j);
        if (C.size() == before) checked = true;
        else {
          std::sort(C.begin(), C.end());
          C.erase(std::unique(C.begin(), C.end()), C.end());
        }
        continue;
      }
      // Acceptance: predictor from the coefficients, gradient of every column.
      refresh_predictor(); residual();
      if (!score_bounds(lam)) full_scores(lam);
      score = r.sum();
      double worst = std::abs(score);
      for (size_t i = 0; i < S.size(); ++i)
        worst = std::max(worst, std::abs(g(S[i]) + slope(i, lam)));
      size_t before = C.size();
      for (int j = 0; j < p; ++j)
        if (pos[j] < 0 && std::abs(g(j)) > rise * lam * fj(j) + goal) C.push_back(j);
      if (C.size() == before) {
        if (worst <= 3.0 * goal) {
          dev = fglm::dev_sum(code, par, y.array(), mu.array(), eta.array(), pw.array());
          a0 = b0;
          for (size_t i = 0; i < S.size(); ++i) a0 += bs[i] * cols.shift(S[i]);
          if (jumps_on && !convex && std::isfinite(dev) && jumps < (twin ? 200 : 20) && jump(lam)) { ++jumps; checked = rough == 0.0; continue; }
          if (!convex && std::isfinite(dev)) finish(lam);
          return std::isfinite(dev);
        }
        if (++failed > 2) return false;
      } else {
        std::sort(C.begin(), C.end());
        C.erase(std::unique(C.begin(), C.end()), C.end());
      }
    }
    return false;
  }

  // Scores of all predictors from a full pass, kept with their residual. After
  // a pass in single precision, those that could exceed lam are computed again.
  void full_scores(double lam) {
    if (bounded()) {
      ScoreHistory::Known& k = history.add(r);
      if (single_on) {
        k.error = cols.scores(r, k.g);
        if (k.g.allFinite() && score_bounds(lam)) return;
        k.error = 0.0;
      }
      k.g = X.transpose() * r;
      g = k.g;
    } else g = X.transpose() * r;
    low.resize(0); high = g.cwiseAbs(); loose = 0.0;
  }
  bool bounded() const { return !cols.sparse && p >= 256 && score_bounds_on; }

  // Scores of the predictors that could exceed the slope of the penalty at
  // zero, l = rise * lam * pf (score_history.h). Predictors whose bound stays
  // below l are at zero in every optimality
  // condition, and g keeps the combination for screening. The others are
  // computed. False when they are too many or no scores are known.
  bool score_bounds(double lam) {
    if (!bounded() || history.known.empty()) return false;
    if (!norms.size()) norms = cols.column_norms();
    VectorXd at;
    const double left = history.combine(r, at);
    std::vector<int> need;
    for (int j = 0; j < p; ++j)
      if (pos[j] < 0 && !(std::abs(at(j)) + norms(j) * left < rise * lam * fj(j))) need.push_back(j);
    if ((int)need.size() > p / 6) return false;
    low.resize(p); high = at.cwiseAbs() + left * norms; loose = left;
    for (int j = 0; j < p; ++j)
      low(j) = std::copysign(std::max(0.0, std::abs(at(j)) - norms(j) * left), at(j));
    g = at;
    for (int j : need) exact(j);
    if (!S.empty()) {
      const VectorXd gs = cols.tmultiply(r, S.size());
      for (size_t i = 0; i < S.size(); ++i) low(S[i]) = g(S[i]) = gs(i);
    }
    return true;
  }
  void exact(int j) { low(j) = g(j) = cols.dot(j, r); high(j) = std::abs(g(j)); }

  // TWIN: lower bounds of the curvatures at the weights w.
  void curvature_floor(VectorXd& h) {
    VectorXd at;
    double left = squares.combine(w, at);
    h = at - left * fourth;
    left = sums.combine(w, at);
    h.array() -= (at.cwiseAbs() + left * norms).array().square() / (w.sum() + 1e-300);
  }
  void refresh_curvature() {
    if (!norms.size()) norms = cols.column_norms();
    if (!fourth.size()) fourth = cols.square_norms();
    ScoreHistory::Known &a = squares.add(w), &b = sums.add(w);
    a.error = b.error = cols.moments(w, a.g, b.g);
  }
  // Zero is the lower minimizer of coordinate j for every score up to a in
  // magnitude and every curvature from h.
  bool stays_zero(double a, double h, double l) const {
    return h > 0.0 && twin->prox_scalar(a / h, l / h) == 0.0;
  }
  // Predictors at zero that are likely to have a lower minimizer elsewhere,
  // with their scores, from the approximate scores and curvatures. A sum of n
  // terms with errors of norm e is taken to be accurate to 4 e / sqrt(n) times
  // the norm of the column, far less than the bound; more accurate values are
  // computed when many predictors are within that margin.
  std::vector<int> likely(double lam) {
    const double f = 4.0 / std::sqrt((double)n);
    if (squares.known.empty()) refresh_curvature();
    std::vector<int> at;
    for (int pass = 0; pass < 3; ++pass) {
      if (pass == 1) { if (!low.size()) continue; full_scores(lam); }
      if (pass == 2) refresh_curvature();
      VectorXd h, m;
      h = squares.combine(w, m) * -f * fourth; h += m;
      sums.combine(w, m); h.array() -= m.array().square() / (w.sum() + 1e-300);
      at.clear();
      for (int j = 0; j < p; ++j)
        if (pos[j] < 0 && !stays_zero(std::abs(g(j)) + f * loose * norms(j), h(j), lam * fj(j))) at.push_back(j);
      if ((int)at.size() <= std::max(16, p / 8)) break;
    }
    if (low.size()) for (int j : at) exact(j);
    return at;
  }
  // Predictors at zero for which the bounds do not show that zero is the lower
  // minimizer, with their scores. Needs the weights at the current point. When
  // they are many, the scores and then the curvatures are computed anew.
  // Curvatures given in `fixed` are used as they are.
  std::vector<int> undecided(double lam, const VectorXd* fixed = nullptr) {
    std::vector<int> at;
    VectorXd h;
    if (fixed) h = *fixed;
    else { if (squares.known.empty()) refresh_curvature(); curvature_floor(h); }
    for (int pass = 0;; ++pass) {
      at.clear();
      for (int j = 0; j < p; ++j)
        if (pos[j] < 0 && !stays_zero(high(j), h(j), lam * fj(j))) at.push_back(j);
      if ((int)at.size() <= std::max(16, p / 8) || pass == 2) break;
      if (pass == 0 && low.size()) full_scores(lam);
      else if (fixed) break;
      else { pass = 1; refresh_curvature(); curvature_floor(h); }
    }
    if (low.size()) for (int j : at) exact(j);
    return at;
  }
  double centered_curvature(int j) {
    const double m = cols.dot(j, w);
    return curv(j) - m * m / (w.sum() + 1e-300);
  }

 public:
  // Residual of the coordinatewise optimality conditions at the accepted point
  // (glm_original_kkt), with a lower bound of the gradient norm. Predictors
  // that the bounds exclude are at zero in the conditions. Negative when the
  // bounds are not in use. The conditions use the Fisher weights, which differ
  // from those of the Newton steps for the Gamma log link, where they are the
  // observation weights.
  // The coordinates examined, the only ones that can violate a condition, are
  // kept in `examined` with their coefficients, scores and curvatures.
  struct Examined { std::vector<int> col; VectorXd b, g, d; double gnorm = 0.0; } examined;
  double stationarity(double lam) {
    examined.col.clear();
    if (convex || !bounded() || !high.size()) return -1.0;
    std::vector<int> T;
    const bool observed = code == fglm::FAM_GAMMA_LOG;
    if (twin && observed && !fisher.size()) {
      const VectorXd u = pw / n;
      fisher.resize(p);
      for (int j = 0; j < p; ++j) { const double m = cols.dot(j, u); fisher(j) = cols.wnorm2(j, u) - m * m / (u.sum() + 1e-300); }
    }
    weights();
    if (twin) T = undecided(lam, observed ? &fisher : nullptr);
    else for (int j = 0; j < p; ++j) if (pos[j] < 0 && !(high(j) <= lam * fj(j))) { if (low.size()) exact(j); T.push_back(j); }
    const int s = S.size(), m = s + T.size();
    VectorXd b = VectorXd::Zero(m), gs(m), d(m), f(m);
    if (s) gs.head(s) = cols.tmultiply(r, s);
    for (int i = 0; i < m; ++i) {
      const int j = i < s ? S[i] : T[i - s];
      if (i < s) b(i) = bs[i]; else gs(i) = g(j);
      f(i) = fj(j); if (twin) d(i) = observed ? fisher(j) : centered_curvature(j);
    }
    VectorXd map;
    if (twin) { TwinPenalty pen = *twin; pen.pf = f; map = pen.stationarity_map_curvature(b, gs, lam, d); }
    else {
      if (tilt > 0.0) for (int i = 0; i < s; ++i) gs(i) += tilt * lam * f(i) * b(i);
      MCPPenalty pen{gamma}; pen.pf = f; map = pen.stationarity_map(b, gs, lam);
    }
    examined.gnorm = gradient_bound().norm();
    if (twin) {
      examined.col = S; examined.col.insert(examined.col.end(), T.begin(), T.end());
      examined.b = b; examined.g = gs; examined.d = d;
    }
    return std::max(map.norm(), std::abs(r.sum())) / (1.0 + b.norm() + examined.gnorm);
  }

  // Descent without Newton steps, for a point that solve() does not reach:
  // coordinate-descent cycles on the quadratic model over the active columns
  // and those that violate optimality, each with a line search on the
  // objective. Ends when the objective no longer falls.
  void slow_descent(double lam, int rounds = 500) {
    level = lam; fac = false;
    refresh_predictor(); residual(); full_scores(lam);
    for (int k = 0; k < rounds; ++k) {
      check_interrupt();
      std::vector<int> extra, zero;
      for (int j = 0; j < p; ++j) if (pos[j] < 0 && high(j) > rise * lam * fj(j)) { if (low.size()) exact(j); extra.push_back(j); }
      weights();
      if (!descend(lam, zero, 50, extra)) break;
      remove(zero);
      residual();
      if (!score_bounds(lam)) full_scores(lam);
    }
  }

  // Certificate of the penalty with a ridge part (ridge_path.h) at the current
  // point, after the loss has been minimized over the intercept and the
  // unpenalized coefficients. FY(theta) returns the Fenchel-Young term
  // sum_i {phi_i(t_i) + phi_i*(theta u_i) - theta u_i t_i} from the linear
  // predictor t, the means and u = phi'(t).
  struct RidgeCertificate { double kkt = 0.0, gap = 0.0, objective = 0.0; int df = 0; };
  template <class FY>
  RidgeCertificate certify(double lam, double tol, const FY& fenchel_young) {
    level = lam;
    refresh_predictor(); residual();
    const bool free = refit_free();
    if (!score_bounds(lam)) full_scores(lam);
    score = r.sum(); dev = deviance(); a0 = b0;
    const int s = S.size();
    for (int i = 0; i < s; ++i) a0 += bs[i] * cols.shift(S[i]);
    RidgeCertificate out;
    RidgeGapTerms terms;
    double map = 0.0, b2 = 0.0;
    VectorXd bv(s), gv(s), fv(s);
    for (int i = 0; i < s; ++i) { bv(i) = bs[i]; gv(i) = g(S[i]); fv(i) = fj(S[i]); }
    {
      VectorXd total = gv;
      for (int i = 0; i < s; ++i) total(i) += second(S[i]) * bs[i];
      if (convex) for (int i = 0; i < s; ++i) {
        const double v = bs[i] - total(i), l = lam * fv(i), d = bs[i] - (v > l ? v - l : v < -l ? v + l : 0.0);
        map += d * d;
      } else { MCPPenalty pen{gamma}; pen.pf = fv; map = pen.stationarity_map(bv, total, lam).squaredNorm(); }
    }
    for (int i = 0; i < s; ++i) {
      b2 += bs[i] * bs[i]; out.df += bs[i] != 0.0;
      if (fv(i) > 0.0) terms.add(bs[i], gv(i), std::abs(first_slope(i, lam)), second(S[i]));
    }
    for (int j = 0; j < p; ++j) if (pos[j] < 0) {
      const double l = lam * fj(j);
      if (!(high(j) > l)) continue;
      if (low.size()) exact(j);
      const double e = std::abs(g(j)) - l;
      if (e > 0.0) { map += e * e; terms.add(0.0, g(j), l, second(j)); }
    }
    out.kkt = std::max(std::sqrt(map), std::abs(score)) / (1.0 + std::sqrt(b2) + gradient_bound().norm());
    out.objective = dev / (2.0 * n) + penalty(lam);
    if (!free || !std::isfinite(out.objective)) { out.gap = std::numeric_limits<double>::infinity(); return out; }
    const double bound = terms.minimum([&](double t) { return fenchel_young(eta, mu, r, t); }, 0.1 * tol * out.objective);
    out.gap = out.objective > 0.0 ? bound / out.objective : (bound == 0.0 ? 0.0 : std::numeric_limits<double>::infinity());
    return out;
  }

 private:
  // Newton steps for the intercept and the unpenalized coefficients. False
  // when their scores do not vanish up to rounding.
  bool refit_free() {
    std::vector<int> U, add;
    if (pf.size()) for (int j = 0; j < p; ++j) if (pf(j) == 0.0) { if (pos[j] < 0) add.push_back(j); U.push_back(j); }
    if (!add.empty()) append(add, std::vector<double>(add.size(), 0.0));
    const int k = 1 + U.size();
    MatrixXd M = MatrixXd::Zero(n, k);
    M.col(0).setOnes();
    VectorXd one(n);
    for (int c = 1; c < k; ++c) { one.setZero(); cols.add(U[c - 1], 1.0, one); M.col(c) = one; }
    VectorXd s = M.transpose() * r, d, e(n), m(n);
    const auto small = [&](double c) { return s.cwiseAbs().maxCoeff() <= c * r.cwiseAbs().sum(); };
    for (int it = 0; it < 30 && !small(1e-15); ++it) {
      weights();
      const MatrixXd H = M.transpose() * w.asDiagonal() * M;
      if (!consistent_solve(H, VectorXd(-s), d)) break;
      bool ok = false;
      const double L0 = Lc, s0 = s.norm();
      const VectorXd r0 = r;
      for (double t = 1.0; t > 1e-8 && !ok; t *= 0.5) {
        e = eta + t * (M * d);
        const double L1 = loss(e, m);
        if (!(L1 <= L0 + slack(L0) * std::max(1.0, n * 1e-2))) continue;
        mu.swap(m); residual();
        const VectorXd s1 = M.transpose() * r;
        if (L1 < L0 || s1.norm() < 0.9 * s0) {
          ok = true; eta.swap(e); Lc = L1; s = s1; b0 += t * d(0);
          for (int c = 1; c < k; ++c) bs[pos[U[c - 1]]] += t * d(c);
        } else { mu.swap(m); r = r0; }
      }
      if (!ok) break;
    }
    return small(1e-12);
  }

  ScoreHistory history;             // up to four residuals with their scores
  VectorXd norms, low, high;        // column norms; bounds of the magnitudes of the scores
  ScoreHistory squares, sums;       // sums of squares and sums of the columns at earlier weights
  VectorXd fourth;                  // norms of the squared columns
  double loose = 0.0;               // factor of the column norms in the bounds of the scores
  VectorXd fisher;                  // Gamma log link: curvatures with the Fisher weights
  // The stationary point before the first jump at the current lambda.
  struct Kept { bool on = false; VectorXd beta, g; double a0 = 0.0, score = 0.0, dev = 0.0; } kept;
  bool jumps_on = true;
  bool runaway = false;
  static constexpr int dense_cycles = 3;
  static constexpr double rough_level = 0.01;
  static constexpr int round_cap = 200;
  double null_dev = 0.0;            // deviance of the intercept-only fit

  const bool score_bounds_on = glm_score_bounds_enabled(), single_on = glm_single_enabled();
  const Design& X;
  NewtonColumns<Design> cols;       // active columns
  const VectorXd &y, &pw, &off;
  int code;
  fglm::FamilyParams par;
  VectorXd pf;
  double gamma;                     // MCP concavity; infinite for the lasso
  const TwinPenalty* twin;          // TWIN penalty, or null
  const bool convex;                // the lasso
  const double rise;                // slope of the penalty at zero over lambda
  int n, p;
  std::vector<int> S, pos;          // active columns and their positions
  std::vector<double> bs, sg;       // coefficients and signs
  double b0 = 0.0;                  // intercept for the columns as stored
  MatrixXd L;                       // factor of [1 XS]'W0[1 XS]
  VectorXd w0;                      // weights in the factor
  bool fac = false;
  double Lc = 0.0;                  // loss at the current point
  double saturated = 0.0;
  int budget = 0;
  double level = 0.0;               // lambda of the current solve
  VectorXd eta, mu, w, r, en, mn, Xd;
  VectorXd hcol;                    // cached column curvatures
  std::vector<long> hstamp;
  long stamp = 0;

  void keep_point() {
    if (kept.on) return;
    coefficients(kept.beta);
    kept.g = g; kept.a0 = a0; kept.score = score; kept.dev = dev; kept.on = true;
  }
  double deviance() const { return fglm::dev_sum(code, par, y.array(), mu.array(), eta.array(), pw.array()); }
  double null_deviance() const {
    const double m = pw.dot(y) / pw.sum();
    const VectorXd mv = VectorXd::Constant(n, m);
    const double e = code == fglm::FAM_BINOMIAL_LOGIT ? std::log(m / (1.0 - m)) : std::log(m);
    const VectorXd ev = VectorXd::Constant(n, e);
    return fglm::dev_sum(code, par, y.array(), mv.array(), ev.array(), pw.array());
  }
  double fj(int j) const { return pf.size() ? pf(j) : 1.0; }
  // Curvature of the ridge part of coefficient j at the lambda of this solve.
  double second(int j) const { return tilt > 0.0 ? tilt * level * fj(j) : 0.0; }
  double sign(double b, int j) const { return fj(j) > 0.0 ? (b > 0.0 ? 1.0 : -1.0) : 0.0; }
  // Penalty of one coefficient at level l (MCP; the lasso when gamma is
  // infinite), its derivative on the active set and its negative curvature.
  double pen1(double b, double l) const {
    if (tilt > 0.0) return first1(b, l) + (b != 0.0 ? 0.5 * tilt * l * b * b : 0.0);
    return first1(b, l);
  }
  double first1(double b, double l) const {
    b = std::abs(b);
    if (convex) return l * b;
    if (twin) return l * twin->rho(b);
    return b <= gamma * l ? b * (l - b / (2.0 * gamma)) : 0.5 * gamma * l * l;
  }
  double slope(int i, double lam) const {
    if (tilt > 0.0) return first_slope(i, lam) + tilt * lam * fj(S[i]) * bs[i];
    return first_slope(i, lam);
  }
  double first_slope(int i, double lam) const {
    const double l = lam * fj(S[i]);
    if (convex) return l * sg[i];
    if (twin) return sg[i] * l * twin->rho_prime(std::abs(bs[i]));
    return sg[i] * std::max(0.0, l - std::abs(bs[i]) / gamma);
  }
  double curvature(int i, double lam) const {
    if (tilt > 0.0) return (!convex && piece(bs[i], lam * fj(S[i])) ? 1.0 / gamma : 0.0) - tilt * lam * fj(S[i]);
    if (convex) return 0.0;
    if (twin) return -lam * fj(S[i]) * twin->rho_second(std::abs(bs[i]));
    return std::abs(bs[i]) < gamma * lam * fj(S[i]) ? 1.0 / gamma : 0.0;
  }
  // Piece of the penalty that holds |b|.
  int piece(double b, double l) const {
    b = std::abs(b);
    if (!twin) return b < gamma * l;
    if (twin->variant == 0) return b <= twin->m_a();
    return (b < twin->m_b()) + (b <= twin->d_b());
  }
  // Minimizer of h b^2 / 2 - u b + penalty(b).
  double minimize1(double u, double h, double l) const {
    if (tilt > 0.0) h += tilt * l;
    if (convex) return u > l ? (u - l) / h : (u < -l ? (u + l) / h : 0.0);
    if (twin) return twin->prox_scalar(u / h, l / h);
    return mcp_coordinate_min(u, h, l, gamma);
  }
  // Residual at which a point stops: below the normalized residual test, and
  // small enough for the relative duality gap, about residual * ||b||_1 / F.
  double target(double tol, double lam, double gnorm) const {
    double bb = 0.0; for (double b : bs) bb += b * b;
    double goal = std::min(1e-3 * rise * lam, 0.3 * tol * (1.0 + std::sqrt(bb) + gnorm) / std::sqrt(S.size() + 1.0));
    const double pen = penalty(lam), f = Lc - saturated + pen;
    double size = pen / lam;
    if (twin || tilt > 0.0) { size = 0.0; for (size_t i = 0; i < S.size(); ++i) size += fj(S[i]) * std::abs(bs[i]); }
    if (size > 0.0 && f > 0.0) goal = std::min(goal, 0.25 * tol * f / size);
    return std::max(1e-13, goal);
  }
  void residual() {
    if (code == fglm::FAM_GAMMA_LOG) r = (pw.array() * (1.0 - y.array() / mu.array()) / n).matrix();
    else r = (pw.array() * (mu - y).array() / n).matrix();
  }
  // Curvature of column j under the current weights, computed once per weights.
  double curv(int j) {
    if (hstamp[j] != stamp) { hcol(j) = cols.wnorm2(j, w); hstamp[j] = stamp; }
    return hcol(j);
  }
  void weights() {
    ++stamp;
    if (code == fglm::FAM_BINOMIAL_LOGIT) w = (pw.array() * mu.array() * (1.0 - mu.array()) / n).matrix();
    else if (code == fglm::FAM_GAMMA_LOG) w = (pw.array() * y.array() / mu.array() / n).matrix();
    else w = (pw.array() * mu.array() / n).matrix();
  }
  double loss(const VectorXd& e, VectorXd& m) const {
    KernelFrame profile(Kernel::likelihood);
    if (code == fglm::FAM_BINOMIAL_LOGIT) {
      const Eigen::ArrayXd ex = (-e.array().abs()).exp();
      m = (e.array() >= 0.0).select(1.0 / (1.0 + ex), ex / (1.0 + ex)).matrix();
      return (pw.array() * (e.array().max(0.0) - y.array() * e.array() + (1.0 + ex).log())).sum() / n;
    }
    m = e.array().exp().matrix();
    if (code == fglm::FAM_GAMMA_LOG) return (pw.array() * (y.array() / m.array() + e.array())).sum() / n;
    return (pw.array() * (m.array() - y.array() * e.array())).sum() / n;
  }
  void refresh_predictor() {
    const int s = S.size();
    eta = off.array() + b0;
    cols.multiply(Eigen::Map<const VectorXd>(bs.data(), s), s, eta);
    Lc = loss(eta, mu);
  }
  double penalty(double lam) const {
    double v = 0.0;
    for (size_t i = 0; i < S.size(); ++i) v += pen1(bs[i], lam * fj(S[i]));
    return v;
  }
  static double slack(double f) { return 1e-14 * (1.0 + std::abs(f)); }

  void ensure(int c) {
    cols.reserve(c);
    if (chol && L.rows() < c + 1) {
      const int q = std::max(c + 1, 2 * (int)L.rows());
      MatrixXd T = MatrixXd::Zero(q, q);
      T.topLeftCorner(L.rows(), L.cols()) = L;
      L.swap(T);
    }
  }
  static double ridge(const MatrixXd& Q) { return 1e-11 * (Q.diagonal().mean() + 1e-300); }

  // Cholesky factorization of Q, whose diagonal includes the ridge `shift`. A
  // squared pivot below about 1e-6 of the diagonal, the error of the products
  // in single precision, means that the columns are linearly dependent.
  // Rounding error along the dependent direction is then divided by the pivot
  // in every preconditioned step and can produce very large coefficients with
  // the same linear predictor. The ridge is raised and `dependent` is set, and
  // the products are computed in double precision from then on.
  bool factorize(MatrixXd& Q, double shift, Eigen::LLT<MatrixXd>& f) {
    f.compute(Q);
    if (f.info() == Eigen::Success && f.matrixLLT().diagonal().cwiseAbs2().minCoeff() > 1e5 * shift) return true;
    dependent = true;
    Q.diagonal().array() += 1e5 * shift;
    f.compute(Q);
    return f.info() == Eigen::Success;
  }

  void refactor() {
    diag_work(Work::glm_newton_factor_refactored);
    const int s = S.size();
    ensure(s);
    weights();
    w0 = w.cwiseMax(1e-9 * w.maxCoeff());
    MatrixXd Q;
    cols.gram(w0, s, Q);
    const double shift = ridge(Q);
    Q.diagonal().array() += shift;
    if (tilt > 0.0) for (int i = 0; i < s; ++i) Q(i + 1, i + 1) += second(S[i]);
    Eigen::LLT<MatrixXd> f;
    dependent = false;
    diagonal = Q.diagonal().maxCoeff();
    fac = factorize(Q, shift, f);
    if (fac) L.topLeftCorner(s + 1, s + 1) = f.matrixL();
  }

  void append(const std::vector<int>& add, const std::vector<double>& b) {
    const int s = S.size(), q = add.size();
    if (!q) return;
    ensure(s + q);
    for (int j = 0; j < q; ++j) {
      cols.push(add[j], s + j);
      pos[add[j]] = s + j; S.push_back(add[j]); bs.push_back(b[j]);
      sg.push_back(b[j] != 0.0 ? sign(b[j], add[j]) : -sign(g(add[j]), add[j]));
    }
    if (!fac) return;
    MatrixXd B, Q;
    cols.cross(w0, s, q, B, Q);
    L.topLeftCorner(s + 1, s + 1).template triangularView<Eigen::Lower>().solveInPlace(B);
    const double shift = ridge(Q);
    diagonal = std::max(diagonal, Q.diagonal().maxCoeff());
    add_gram(Q, B.transpose(), -1.0);
    Q.diagonal().array() += shift;
    if (tilt > 0.0) for (int i = 0; i < q; ++i) Q(i, i) += second(add[i]);
    Eigen::LLT<MatrixXd> f;
    if (!factorize(Q, shift, f)) { fac = false; return; }
    L.block(s + 1, 0, q, s + 1) = B.transpose();
    L.block(s + 1, s + 1, q, q) = f.matrixL();
  }

  // Delete active position i; the trailing factor takes a rank-one update.
  void drop(int i) {
    const int s = S.size(), m = s - 1 - i;
    pos[S[i]] = -1;
    cols.erase(i, s);
    if (fac && m > 0) {
      const int a = i + 1;
      VectorXd v = L.col(a).segment(a + 1, m);
      for (int c = 0; c < a; ++c) std::memmove(&L(a, c), &L(a + 1, c), sizeof(double) * m);
      for (int c = 0; c < m; ++c) {
        const double lc = L(a + 1 + c, a + 1 + c), rr = std::hypot(lc, v(c)), co = rr / lc, si = v(c) / lc;
        double* to = &L(a + c, a + c);
        const double* from = &L(a + 1 + c, a + 1 + c);
        double* vp = v.data() + c;
        to[0] = rr;
        for (int h = 1; h < m - c; ++h) {
          const double z = (from[h] + si * vp[h]) / co;
          vp[h] = co * vp[h] - si * z;
          to[h] = z;
        }
      }
    }
    S.erase(S.begin() + i); bs.erase(bs.begin() + i); sg.erase(sg.begin() + i);
    for (int j = i; j < s - 1; ++j) pos[S[j]] = j;
  }

  // ([1 XS]'W[1 XS] - diag(0, c)) d = rhs by conjugate gradients, with c the
  // negative curvature of the penalty; Xd = [1 XS] d. A direction of negative
  // curvature sets `concave`, and the system is solved without c.
  // The largest residual is reduced to rel times that of rhs.
  // Preconditioner: the Cholesky factor, or, for sparse columns while it is
  // cheaper, the diagonal of the system with the intercept eliminated.
  bool system(const VectorXd& rhs, VectorXd& d, double rel, const VectorXd& c) {
    concave = false;
    const int s = S.size();
    if (cols.sparse) {
      // Rough times in ns: an iteration reads the stored entries twice; the
      // factor is solved about four times and rebuilt every tenth system.
      const double m = s, one = 0.4 * (cols.work(s) + 6.0 * n);
      const double direct = 4.0 * (0.7 * m * m + one) + 0.002 * m * m * m;
      chol = s > 0 && jacobi_its * one > (chol ? 0.7 : 1.0) * direct;
      if (!chol) {
        fac = false;
        if (solve_diagonal(rhs, d, rel, c)) return true;
        chol = true;
      }
    }
    if (!fac) refactor();
    if (!fac) return false;
    solve_factor(rhs, d, rel, c);
    return true;
  }

  void solve_factor(const VectorXd& rhs, VectorXd& d, double rel, const VectorXd& c) {
    const int s = S.size();
    const auto LL = L.topLeftCorner(s + 1, s + 1).template triangularView<Eigen::Lower>();
    auto prec = [&](VectorXd z) { LL.solveInPlace(z); LL.transpose().solveInPlace(z); return z; };
    const bool curved = c.size() && !c.isZero(0.0);
    const int cap = curved || deep ? 3 * max_cg : max_cg;
    VectorXd rs = rhs, z = prec(rs), q = z, Hq(s + 1), u(n), wu(n);
    // A solve to a few digits runs in single precision; Xd is then computed
    // from d in double precision, and the next residual from the predictor.
    const bool single = !cols.sparse && single_on && !deep && !dependent && rel >= 1e-4;
    Eigen::VectorXf fw;
    if (single) fw = w.template cast<float>();
    d = VectorXd::Zero(s + 1); Xd.setZero();
    double rz = rs.dot(z);
    const double stop = rel * rhs.cwiseAbs().maxCoeff();
    int it = 0;
    for (; it < cap && rs.cwiseAbs().maxCoeff() > stop; ++it) {
      if (single) cols.normal(fw, q, s, Hq);
      else {
        u.setConstant(q(0));
        cols.multiply(q.tail(s), s, u);
        wu = w.cwiseProduct(u);
        Hq(0) = wu.sum();
        if (s) Hq.tail(s) = cols.tmultiply(wu, s);
      }
      if (curved) Hq.tail(s) -= c.cwiseProduct(q.tail(s));
      const double k = q.dot(Hq);
      // Curvature at the level of rounding error (dependent columns) is zero.
      if (!(k > flat_curvature * diagonal * q.squaredNorm())) {
        if (!curved) break;
        if (c.maxCoeff() <= 0.0) break;
        solve_factor(rhs, d, rel, c.cwiseMin(0.0));
        concave = true;
        return;
      }
      const double al = rz / k;
      d += al * q; rs -= al * Hq;
      if (!single) Xd += al * u;
      z = prec(rs);
      const double rn = rs.dot(z);
      q = z + (rn / rz) * q; rz = rn;
    }
    if (single) { Xd.setConstant(d(0)); cols.multiply(d.tail(s), s, Xd); }
    diag_work(Work::cg_iterations, it);
    slow = it >= cap - 2; used = it;
  }

  // False when the iteration limit is reached.
  bool solve_diagonal(const VectorXd& rhs, VectorXd& d, double rel, const VectorXd& c) {
    const int s = S.size(), cap = 200;
    const double sw = w.sum();
    if (!(sw > 0.0)) return false;
    if (s == 0) {                    // intercept only
      d = VectorXd::Constant(1, rhs(0) / sw); Xd.setConstant(d(0));
      slow = false; used = 0;
      return true;
    }
    d = VectorXd::Zero(s + 1); Xd.setZero();
    VectorXd m = cols.tmultiply(w, s), h(s), rs(s), z, q, Hq(s), x = VectorXd::Zero(s);
    const VectorXd root = w.cwiseSqrt();
    cols.pack(root, s);
    const bool curved = c.size() && !c.isZero(0.0);
    for (int i = 0; i < s; ++i) {
      const double a = cols.wnorm2(S[i], w), b = a - m(i) * m(i) / sw;
      h(i) = std::max(b, 1e-8 * a + 1e-300);
      if (tilt > 0.0) h(i) += second(S[i]);
      rs(i) = rhs(i + 1) - m(i) * rhs(0) / sw;
    }
    z = rs.cwiseQuotient(h); q = z;
    double rz = rs.dot(z);
    const double stop = rel * rhs.cwiseAbs().maxCoeff();
    int it = 0;
    for (; it < cap && rs.cwiseAbs().maxCoeff() > stop; ++it) {
      cols.packed_normal(q, m.dot(q) / sw, root, Hq);
      if (curved) Hq -= c.cwiseProduct(q);
      const double k = q.dot(Hq);
      if (!(k > flat_curvature * q.cwiseAbs2().dot(h))) {
        if (!curved) break;
        concave = true;
        if (c.maxCoeff() <= 0.0) break;
        return solve_diagonal(rhs, d, rel, c.cwiseMin(0.0));
      }
      const double al = rz / k;
      x += al * q; rs -= al * Hq;
      z = rs.cwiseQuotient(h);
      const double rn = rs.dot(z);
      q = z + (rn / rz) * q; rz = rn;
    }
    diag_work(Work::cg_iterations, it);
    jacobi_its = 0.5 * jacobi_its + 0.5 * it;
    if (it >= cap) { jacobi_its = it; return false; }
    d.tail(s) = x;
    d(0) = (rhs(0) - m.dot(x)) / sw;
    Xd.setConstant(d(0));
    cols.multiply(x, s, Xd);
    slow = false; used = it;
    return true;
  }

  // Step t along d with the coefficients in `all` that crossed zero set to
  // zero (listed in `cross`); taken only if the objective falls below f0.
  bool projected(double t, const std::vector<int>& all, double lam, const VectorXd& d, double f0,
                 std::vector<int>& cross) {
    cross.clear();
    for (int i : all) if ((bs[i] + t * d(i + 1)) * sg[i] <= 0.0) cross.push_back(i);
    en = eta + t * Xd;
    double pn = penalty(lam, t, d);
    for (int i : cross) {
      const double over = bs[i] + t * d(i + 1);
      cols.add(S[i], -over, en); pn -= pen1(over, lam * fj(S[i]));
    }
    const double Ln = loss(en, mn);
    if (!(Ln + pn < f0)) return false;
    for (int i = 0; i < (int)S.size(); ++i) bs[i] += t * d(i + 1);
    for (int i : cross) bs[i] = 0.0;
    b0 += t * d(0); eta.swap(en); mu.swap(mn); Lc = Ln;
    return true;
  }

  // First-order prediction of the path from lam_prev to lam. Coefficients that
  // reach zero leave the active set; if that raises the objective, the step
  // ends at the first of them.
  void predict(double lam, double lam_prev) {
    const int s = S.size();
    weights();
    VectorXd rhs(s + 1), d, c = curvatures(lam_prev);
    rhs(0) = 0.0;
    for (int i = 0; i < s; ++i)
      rhs(i + 1) = tilt > 0.0 ?
        fj(S[i]) * (lam_prev - lam) * ((convex || piece(bs[i], lam_prev * fj(S[i])) ? sg[i] : 0.0) + tilt * bs[i]) :
        fj(S[i]) * sg[i] * (lam_prev - lam) * (twin ? twin->rho_prime(std::abs(bs[i])) : convex || c(i) > 0.0);
    if (rhs.isZero(0.0) || !system(rhs, d, 0.05, c)) return;
    double t = 1.0;
    std::vector<int> all, cross;
    for (int i = 0; i < s; ++i)
      if (sg[i] != 0.0 && (bs[i] + d(i + 1)) * sg[i] <= 0.0) {
        all.push_back(i); t = std::min(t, std::max(0.0, -bs[i] / d(i + 1)));
      }
    if (!all.empty() && projected(1.0, all, lam, d, Lc + penalty(lam), cross)) { remove(cross); return; }
    en = eta + t * Xd;
    const double Ln = loss(en, mn);
    if (!(Ln + penalty(lam, t, d) <= Lc + penalty(lam))) return;
    for (int i = 0; i < s; ++i) bs[i] += t * d(i + 1);
    b0 += t * d(0); eta.swap(en); mu.swap(mn); Lc = Ln;
  }

  // Penalty after a step of length t along d.
  double penalty(double lam, double t, const VectorXd& d) const {
    double v = 0.0;
    for (size_t i = 0; i < S.size(); ++i) v += pen1(bs[i] + t * d(i + 1), lam * fj(S[i]));
    return v;
  }
  VectorXd curvatures(double lam) const {
    if (convex && !(tilt > 0.0)) return VectorXd();
    VectorXd c(S.size());
    for (size_t i = 0; i < S.size(); ++i) c(i) = curvature(i, lam);
    return c;
  }

  // Candidates that violate optimality enter after coordinate descent on the
  // quadratic model restricted to them. Returns the largest violation.
  double admit(const std::vector<int>& C, double lam, double goal, int round) {
    std::vector<int> add;
    double excess = 0.0; int top = -1;
    const double total = r.sum();
    for (int j : C) if (pos[j] < 0) {
      g(j) = cols.dot(j, r) - cols.shift(j) * total;
      const double e = std::abs(g(j)) - rise * lam * fj(j);
      if (e > 0.5 * goal) { add.push_back(j); if (e > excess) { excess = e; top = j; } }
    }
    if (add.empty()) return 0.0;
    if (cols.sparse || (!convex && round > 0)) {
      if (!cols.sparse) { add.clear(); for (int j : C) if (pos[j] < 0) add.push_back(j); }
      settle(add, top, lam);
      return excess;
    }
    const int q = add.size();
    weights();
    VectorXd v = r, de = VectorXd::Zero(n), b = VectorXd::Zero(q), h(q);
    for (int i = 0; i < q; ++i) h(i) = cols.wnorm2(add[i], w) + 1e-300;
    const double sw = w.sum() + 1e-300;
    double shift0 = 0.0;
    for (int cycle = 0; cycle < 6; ++cycle) {
      diag_work(Work::cd_sweeps);
      double move = 0.0;
      for (int i = 0; i < q; ++i) {
        if (cycle > 0 && cycle < 5 && b(i) == 0.0) continue;
        const double bn = minimize1(b(i) * h(i) - cols.dot(add[i], v), h(i), lam * fj(add[i])), dl = bn - b(i);
        if (dl == 0.0) continue;
        cols.add(add[i], dl, de);
        cols.wadd(add[i], dl, w, v);
        b(i) = bn; move = std::max(move, h(i) * dl * dl);
      }
      const double d0 = -v.sum() / sw;
      shift0 += d0; de.array() += d0; v += d0 * w;
      if (move < 1e-3 * lam * lam) break;
    }
    std::vector<int> in; std::vector<double> bin;
    for (int i = 0; i < q; ++i) if (b(i) != 0.0) { in.push_back(add[i]); bin.push_back(b(i)); }
    double t = 1.0;
    for (int h2 = 0; h2 < 25; ++h2, t *= 0.5) {
      en = eta + t * de;
      const double Ln = loss(en, mn);
      double pn = 0.0;
      for (size_t i = 0; i < in.size(); ++i) pn += pen1(t * bin[i], lam * fj(in[i]));
      if (Ln + pn < Lc) {
        eta.swap(en); mu.swap(mn); b0 += t * shift0; Lc = Ln; residual();
        for (double& c : bin) c *= t;
        append(in, bin);
        return excess;
      }
    }
    append(std::vector<int>(1, top), std::vector<double>(1, 0.0));
    return excess;
  }

  // MCP: when gamma times the curvature h of a coordinate is below 1, its
  // one-dimensional objective has two local minimizers, zero and a point past
  // the knot. At a stationary point, looks for coordinates whose other local
  // minimizer is lower and moves them by coordinate descent. True when the
  // objective fell.
  bool jump(double lam) {
    weights();
    if (twin) return jump_twin(lam);
    const double base = gamma * w.sum();
    if (0.5 * base >= 1.0) return false;
    std::vector<int> in;
    const auto enters = [&](int j) {
      if (pos[j] >= 0) return;
      const double l = lam * fj(j), a = std::abs(g(j));
      if (!(l > 0.0) || a < 0.7 * l * std::sqrt(base)) return;
      const double gh = gamma * (curv(j) + second(j));
      if (gh < 1.0 && a > l * std::sqrt(gh) * (1.0 + 1e-6)) in.push_back(j);
    };
    const bool some = bounded() && high.size();
    // Predictors whose bounds fail the first test of enters() are passed over.
    for (int j = 0; j < p; ++j) {
      if (some && pos[j] < 0) {
        if (high(j) < 0.7 * lam * fj(j) * std::sqrt(base)) continue;
        if (low.size()) exact(j);
      }
      enters(j);
    }
    bool out = false;
    for (size_t i = 0; i < S.size() && !out; ++i) {
      const double l = lam * fj(S[i]), h = curv(S[i]) + second(S[i]);
      out = gamma * h < 1.0 && std::abs(bs[i]) < l * std::sqrt(gamma / h) * (1.0 - 1e-6);
    }
    if (in.empty() && !out) return false;
    keep_point();
    std::vector<int> zero;
    if (!descend(lam, zero, cols.sparse ? 20 : dense_cycles, in)) return false;
    remove(zero);
    residual();
    return true;
  }

  // TWIN: zero is a local minimizer of every coordinate, so columns enter this
  // way: those whose one-dimensional quadratic model has a lower minimizer
  // elsewhere, with the intercept profiled as in the certificate.
  bool jump_twin(double lam) {
    const double total = w.sum() + 1e-300;
    std::vector<std::pair<double, int>> found;
    bool out = false;
    const auto lower = [&](double b, double gr, double h, double l) {
      const double to = twin->prox_scalar(b - gr / h, l / h);
      if (to == b) return 0.0;
      const double fall = pen1(b, l) - pen1(to, l) - (to - b) * (gr + 0.5 * h * (to - b));
      return fall > 1e-9 * (pen1(b, l) + pen1(to, l)) ? fall : 0.0;
    };
    const auto check = [&](int j) {
      const double l = lam * fj(j);
      if (!(l > 0.0)) return;
      const int at = pos[j];
      const double m = cols.dot(j, w) - (cols.sparse ? cols.shift(j) * total : 0.0);
      double h = curv(j);
      if (cols.sparse) h += total * cols.shift(j) * cols.shift(j) - 2.0 * cols.shift(j) * cols.dot(j, w);
      h -= m * m / total;
      const double fall = h > 0.0 ? lower(at < 0 ? 0.0 : bs[at], g(j), h, l) : 0.0;
      if (!(fall > 0.0)) return;
      if (at < 0) found.emplace_back(-fall, j); else out = true;
    };
    if (bounded() && high.size()) {
      for (int j : S) check(j);
      for (int j : likely(lam)) check(j);
      if (found.empty() && !out) for (int j : undecided(lam)) check(j);
    } else for (int j = 0; j < p; ++j) check(j);
    if (found.empty() && !out) return false;
    keep_point();
    std::sort(found.begin(), found.end());
    if (!found.empty() && enter_best(found, lam)) return true;
    std::vector<int> in, zero;
    for (const auto& q : found) in.push_back(q.second);
    if (!descend(lam, zero, cols.sparse ? 20 : dense_cycles, in)) return false;
    remove(zero);
    residual();
    return true;
  }

  // The column among the leading candidates whose entry lowers the objective
  // most, with its coefficient and the intercept refitted, joins the active
  // set. False when none lowers it.
  bool enter_best(const std::vector<std::pair<double, int>>& found, double lam) {
    const double f0 = Lc + penalty(lam), total = w.sum() + 1e-300;
    double best = f0 - slack(f0), bb = 0.0, bc = 0.0, bl = 0.0;
    int at = -1;
    VectorXd col(n), e(n), m(n), be, bm;
    const VectorXd keep_w = w;
    for (size_t k = 0; k < found.size() && k < 10; ++k) {
      if (found[k].first > 0.2 * found[0].first) break;
      const int j = found[k].second;
      const double l = lam * fj(j);
      col.setZero(); cols.add(j, 1.0, col);
      // Start: minimizer of the quadratic model.
      double cw = col.dot(keep_w), h = col.cwiseAbs2().dot(keep_w) - cw * cw / total;
      double bj = twin->prox_scalar(-g(j) / h, l / h), c = -bj * cw / total, last = std::numeric_limits<double>::infinity();
      double pb = 0.0, pc = 0.0;
      for (int it = 0; it < 5; ++it) {
        e = eta + bj * col; e.array() += c;
        const double Ln = loss(e, m), F = Ln + f0 - Lc + pen1(bj, l);
        if (!(F < last)) break;
        const double gain = last - F;
        last = F; pb = bj; pc = c;
        if (F < best) { best = F; at = j; bb = bj; bc = c; bl = Ln; be = e; bm = m; }
        if (gain < 1e-3 * (f0 - F)) break;
        // Newton step in the coefficient and the intercept.
        mu.swap(m); weights(); residual(); mu.swap(m);
        const double s0 = r.sum(), s1 = col.dot(r) + (pb > 0.0 ? 1.0 : -1.0) * l * twin->rho_prime(std::abs(pb));
        const double a = w.sum(), b = col.dot(w), d = col.cwiseAbs2().dot(w) + std::max(0.0, l * twin->rho_second(std::abs(pb)));
        const double det = a * d - b * b;
        if (!(det > 0.0)) break;
        bj -= (a * s1 - b * s0) / det; c -= (d * s0 - b * s1) / det;
        if (bj * pb <= 0.0) break;
      }
    }
    if (at >= 0) {
      append(std::vector<int>(1, at), std::vector<double>(1, bb));
      b0 += bc; eta.swap(be); mu.swap(bm); Lc = bl;
    }
    residual();
    return at >= 0;
  }

  // Coordinate descent over the active and the entering columns together,
  // before the Newton steps. For sparse columns a cycle costs as much as a
  // conjugate-gradient step and the active set changes during the cycles; for
  // MCP the columns that enter one after another do so in one call.
  void settle(const std::vector<int>& add, int top, double lam) {
    weights();
    std::vector<int> zero;
    if (descend(lam, zero, cols.sparse ? 20 : dense_cycles, add)) remove(zero);
    else append(std::vector<int>(1, top), std::vector<double>(1, 0.0));
    residual();
  }
  void remove(std::vector<int>& at) {
    if (at.size() > 12 + S.size() / 20) fac = false;
    std::sort(at.rbegin(), at.rend());
    for (int i : at) drop(i);
  }

  // Coordinate-descent cycles on the quadratic model over the active columns
  // and the candidates `extra`, which join the active set if they end nonzero.
  // Coefficients at zero are visited in the first cycle and again when the
  // others have settled. Lists the zeroed positions in `zero`. False, and
  // nothing changed, when the objective does not fall.
  bool descend(double lam, std::vector<int>& zero, int cycles = 10,
               const std::vector<int>& extra = std::vector<int>()) {
    const int s = S.size(), m = s + extra.size();
    VectorXd v = r, de = VectorXd::Zero(n), h(m), b = VectorXd::Zero(m);
    const auto column = [&](int i) { return i < s ? S[i] : extra[i - s]; };
    const auto old = [&](int i) { return i < s ? bs[i] : 0.0; };
    for (int i = 0; i < m; ++i) { h(i) = curv(column(i)) + 1e-300; b(i) = old(i); }
    const double sw = w.sum() + 1e-300;
    double shift0 = 0.0;
    bool all = true;
    for (int cycle = 0; cycle < cycles; ++cycle) {
      diag_work(Work::cd_sweeps);
      double move = 0.0;
      for (int i = 0; i < m; ++i) {
        if (!all && b(i) == 0.0) continue;
        const int j = column(i);
        const double bn = minimize1(b(i) * h(i) - cols.dot(j, v), h(i), lam * fj(j)), dl = bn - b(i);
        if (dl == 0.0) continue;
        cols.wadd(j, dl, w, v);
        b(i) = bn; move = std::max(move, h(i) * dl * dl);
      }
      const double d0 = -v.sum() / sw;
      shift0 += d0; v += d0 * w;
      const bool settled = move < 1e-3 * lam * lam;
      if (settled && all) break;
      all = settled || cycle + 2 >= cycles;
    }
    if (s) cols.multiply(VectorXd(b.head(s) - Eigen::Map<const VectorXd>(bs.data(), s)), s, de);
    for (int i = s; i < m; ++i) if (b(i) != 0.0) cols.add(column(i), b(i), de);
    de.array() += shift0;
    const double f0 = Lc + penalty(lam);
    double t = 1.0;
    for (int k = 0; k < 10; ++k, t *= 0.5) {
      en = eta + t * de;
      double pn = 0.0;
      for (int i = 0; i < m; ++i) pn += pen1(old(i) + t * (b(i) - old(i)), lam * fj(column(i)));
      const double Ln = loss(en, mn);
      if (!(Ln + pn < f0 - slack(f0))) continue;
      zero.clear();
      for (int i = 0; i < s; ++i) {
        bs[i] = t == 1.0 ? b(i) : bs[i] + t * (b(i) - bs[i]);
        if (sg[i] == 0.0) continue;
        if (bs[i] == 0.0) zero.push_back(i); else sg[i] = sign(bs[i], S[i]);
      }
      std::vector<int> in; std::vector<double> bin;
      for (int i = s; i < m; ++i) if (b(i) != 0.0) { in.push_back(extra[i - s]); bin.push_back(t * b(i)); }
      append(in, bin);
      b0 += t * shift0; eta.swap(en); mu.swap(mn); Lc = Ln;
      return true;
    }
    return false;
  }

  // After a unit step along a direction of negative curvature: longer steps,
  // short of the first zero crossing, while the objective keeps falling.
  double extend(double lam, const VectorXd& d, double F, double Ln, double& t) {
    double limit = 1e3;
    for (size_t i = 0; i < S.size(); ++i)
      if (sg[i] != 0.0 && d(i + 1) * sg[i] < 0.0) limit = std::min(limit, -bs[i] / d(i + 1));
    VectorXd e1(n), m1(n);
    for (double u = 2.0; u < limit; u *= 2.0) {
      e1 = eta + u * Xd;
      const double L1 = loss(e1, m1), F1 = L1 + penalty(lam, u, d);
      if (!(F1 < F)) break;
      F = F1; Ln = L1; t = u; en.swap(e1); mn.swap(m1);
    }
    return Ln;
  }

  // MCP: the certificate needs the scores of the coefficients past the knot at
  // rounding level. Two Newton steps with accurate solves reach it with the
  // factor at hand; a step that changes a sign or a region is not taken.
  void finish(double lam) {
    const int s = S.size();
    for (int pass = 0; pass < 2; ++pass) {
      VectorXd rhs(s + 1), d;
      rhs(0) = -r.sum();
      if (s) rhs.tail(s) = -cols.tmultiply(r, s);
      for (int i = 0; i < s; ++i) rhs(i + 1) -= slope(i, lam);
      const double level = 5e-14 * r.cwiseAbs().sum() / std::sqrt(s + 1.0), now = rhs.cwiseAbs().maxCoeff();
      if (now <= level) return;
      weights();
      const VectorXd c = curvatures(lam);
      deep = true;
      const bool ok = system(rhs, d, std::max(1e-9, 0.5 * level / now), c);
      deep = false;
      if (!ok || concave) return;
      for (int i = 0; i < s; ++i) {
        const double b = bs[i] + d(i + 1), l = lam * fj(S[i]);
        if ((sg[i] != 0.0 && b * sg[i] <= 0.0) || piece(b, l) != piece(bs[i], l)) return;
      }
      const std::vector<double> bk = bs;
      const double b0k = b0;
      for (int i = 0; i < s; ++i) bs[i] += d(i + 1);
      b0 += d(0);
      refresh_predictor(); residual();
      double after = std::abs(r.sum());
      if (s) {
        VectorXd gs = cols.tmultiply(r, s);
        for (int i = 0; i < s; ++i) after = std::max(after, std::abs(gs(i) + slope(i, lam)));
      }
      const bool better = after < now;
      if (!better) { bs = bk; b0 = b0k; refresh_predictor(); residual(); }
      if (!better || pass == 1 || after <= level) break;
    }
    if (!score_bounds(lam)) full_scores(lam);
    score = r.sum();
    dev = fglm::dev_sum(code, par, y.array(), mu.array(), eta.array(), pw.array());
    a0 = b0;
    for (int i = 0; i < s; ++i) a0 += bs[i] * cols.shift(S[i]);
  }

  // Newton steps on the active set. 1: residual at the stop level; 0: no
  // further decrease; -1: no usable factor.
  int newton(double lam, double goal, double excess, double& fres) {
    VectorXd gs, d;
    // After a failed projected search: tighter linear solves, and coordinate
    // descent only while it removes several columns at a time.
    bool hard = false, sweep = true;
    for (int it = 0; it < 80; ++it) {
      const int s = S.size();
      VectorXd rhs(s + 1);
      rhs(0) = -r.sum();
      if (s) {
        gs = cols.tmultiply(r, s);
        for (int i = 0; i < s; ++i) rhs(i + 1) = -gs(i) - slope(i, lam);
      }
      fres = rhs.cwiseAbs().maxCoeff();
      if (!std::isfinite(fres)) return -1;
      if (fres <= (excess > goal ? std::max(goal, 0.1 * excess) : goal)) return 1;
      if (steps >= budget) return -1;
      // The loss has all but vanished: separated classes, no minimizer.
      if (twin && Lc - saturated <= 1e-9 * null_dev / (2.0 * n)) return -1;
      diag_work(Work::glm_outer); ++steps;
      weights();
      if (!system(rhs, d, hard ? 1e-3 : std::min(0.1, std::max(std::min(0.02, fres / (rise * lam)), 0.5 * goal / fres)), curvatures(lam)))
        return -1;
      const double f0 = Lc + penalty(lam), accept = f0 + slack(f0);
      std::vector<int> cross;
      for (int i = 0; i < s; ++i)
        if (sg[i] != 0.0 && (bs[i] + d(i + 1)) * sg[i] <= 0.0) cross.push_back(i);
      bool ok = false;
      // Projected search: at step t, coefficients that crossed are zero.
      double first = 1.0;
      for (int i : cross) first = std::min(first, std::max(0.0, -bs[i] / d(i + 1)));
      if (!cross.empty()) {
        const std::vector<int> all = cross;
        for (double t = 1.0; t > first && t > 0.01 && !ok; t *= 0.4) {
          ok = projected(t, all, lam, d, f0, cross);
        }
        if (!ok) {
          hard = true;
          if (sweep && descend(lam, cross)) { ok = true; sweep = cross.size() >= 3; }
        }
        if (!ok) cross = all;
      }
      if (!ok) {                    // up to the first crossing
        double t = 1.0; int hit = -1;
        for (int i : cross) {
          const double c = std::max(0.0, -bs[i] / d(i + 1));
          if (c < t || hit < 0) { t = std::min(t, c); hit = i; }
        }
        const double full = t;
        for (int h = 0; h < 30 && !ok; ++h, t *= 0.5) {
          en = eta + t * Xd;
          double Ln = loss(en, mn);
          double Fn = Ln + penalty(lam, t, d);
          if (!(Fn <= accept)) continue;
          ok = true;
          Ln = concave && cross.empty() && t == 1.0 ? extend(lam, d, Fn, Ln, t) : Ln;
          for (int i = 0; i < s; ++i) bs[i] += t * d(i + 1);
          b0 += t * d(0); eta.swap(en); mu.swap(mn); Lc = Ln;
          cross.clear();
          if (t == full && hit >= 0) cross.push_back(hit);
        }
      }
      if (!ok) return 0;
      remove(cross);
      residual();
      if (slow || (hard && convex && used >= 5)) fac = false;
    }
    return 0;
  }
  static constexpr int max_cg = 12;
  static constexpr double flat_curvature = 1e-13;   // relative to the diagonal of the system
  bool chol = true;                 // Cholesky preconditioner in use
  bool slow = false, concave = false, deep = false, dependent = false;
  double diagonal = 0.0;            // largest diagonal entry of the factored matrix
  int used = 0;                     // conjugate-gradient iterations of the last solve
  double jacobi_its = 10.0;         // running count for the diagonal preconditioner
};

// The solver inside a path driver that has another engine for the points it
// does not finish; after three such points it is switched off.
template <typename Design>
class GlmNewtonRoute {
 public:
  GlmNewtonRoute(bool wanted, const Design& A_, const VectorXd& y_, const VectorXd& pw_,
                 const VectorXd& off_, int code_, const fglm::FamilyParams& par_,
                 const VectorXd& pf, double gamma, const VectorXd& beta, double a0,
                 const TwinPenalty* twin = nullptr)
      : A(A_), y(y_), pw(pw_), off(off_), code(code_), par(par_) {
    if (!wanted || !glm_active_newton_family(code) || !glm_active_newton_enabled()) return;
    face.reset(new GlmActiveNewton<Design>(A, y, pw, off, code, par, pf, gamma, twin));
    if (face->usable()) face->start(beta, a0, gradient(beta, a0));
    else face.reset();
  }
  bool solve(double lam, double lam_prev, double tol, int max_steps, VectorXd& beta) {
    if (!face || !face->solve(lam, lam_prev, tol, max_steps)) return false;
    face->coefficients(beta);
    return true;
  }
  // Optimality residual at the accepted point, negative when not available.
  double stationarity(double lam) { return face ? face->stationarity(lam) : -1.0; }
  double a0() const { return face->a0; }
  double dev() const { return face->dev; }
  int steps() const { return face->steps; }
  bool saturated() const { return face->saturated_fit(); }
  // The objective decreased towards infinity; the point kept is finite.
  bool ran_away() const { return face && face->ran_away(); }
  void retreat(VectorXd& beta) { face->retreat(); face->coefficients(beta); }
  // Continues from a point that another step changed.
  void move(const VectorXd& beta, double a0, double lam) {
    if (face && !face->start(beta, a0, lam)) face->start(beta, a0, gradient(beta, a0));
  }
  const typename GlmActiveNewton<Design>::Examined& examined() const { return face->examined; }
  // The point came from the other engine.
  void restart(const VectorXd& beta, double a0) {
    if (!face) return;
    if (++failures >= 3) face.reset();
    else face->start(beta, a0, gradient(beta, a0));
  }

 private:
  const Design& A;
  const VectorXd &y, &pw, &off;
  int code;
  fglm::FamilyParams par;
  std::unique_ptr<GlmActiveNewton<Design>> face;
  int failures = 0;
  VectorXd gradient(const VectorXd& b, double a) const {
    const VectorXd eta = ((A * b + off).array() + a).matrix();
    Eigen::ArrayXd mu(eta.size());
    fglm::linkinv(code, par, eta.array(), mu);
    Eigen::ArrayXd r = pw.array() * (mu - y.array());
    if (code == fglm::FAM_GAMMA_LOG) r /= mu;
    return VectorXd(A.transpose() * VectorXd(r.matrix() / (double)A.rows()));
  }
};

}  // namespace sparsenal
#endif  // SPARSENAL_GLM_ACTIVE_NEWTON_H
