#ifndef SPARSENAL_COORDINATE_BLOCK_PATH_H
#define SPARSENAL_COORDINATE_BLOCK_PATH_H

// Path of 1/2 ||b - A x||^2 + sum_j P(x_j; lambda c_j) for a dense design, P
// the MCP or a TWIN penalty and c_j the penalty factors.
//
// Coordinate descent with Newton steps (mcp_gram_cd_solve) runs on the
// cross-products of a working set. The other predictors are at zero. After
// each solution, those for which zero may not be the coordinate minimizer are
// found from the score bounds of score_history.h, their scores are computed,
// and the ones for which it is not enter the working set. The solution then
// continues from the same point. An accepted point is therefore a stationary
// point of the full problem, and its residual and local gap are the same as
// with all predictors, since a predictor whose score is below its threshold
// contributes to neither. The design is read in place (lasso_block_path.h).
//
// With tilt > 0 the penalty has the additional ridge part
// tilt lambda c_j x_j^2 / 2. It is added to the diagonal of the
// cross-products, and the gap is that of ridge_gap.h. The lasso with a ridge
// part is the case of a gamma so large that no coefficient reaches the knot.

#include "lasso_block_path.h"
#include "coef_certificate.h"
#include "glm_cd_inner.h"
#include "score_history.h"
#include "ridge_gap.h"

namespace sparsenal {

struct CoordinateBlockPath {
  MatrixXd beta; VectorXd rss, kkt, gap; std::vector<int> sweeps;
  int nfit = 0, working = 0, passes = 0;
};

// Sparse design with columns (x_j - center_j) / (scale_j root_n), rows
// multiplied by `row`; the products read the stored entries only.
struct SparseScaledColumns {
  static constexpr bool stored = false;     // the working set is not copied
  using Sparse = Eigen::Map<Eigen::SparseMatrix<double>>;
  const Sparse& x; Eigen::Index n, p;
  const double* center; const double* scale; double root_n; const double* row = nullptr;
  double by(int j) const { return 1.0 / (scale[j] * root_n); }
  void column(int j, double* out) const {
    Eigen::Map<VectorXd> o(out, n); o.setConstant(-center[j] * by(j));
    for (Sparse::InnerIterator it(x, j); it; ++it) o(it.row()) += it.value() * by(j);
    if (row) o.array() *= Eigen::Map<const Eigen::ArrayXd>(row, n);
  }
  VectorXd norms(bool standardized) const {
    VectorXd out = VectorXd::Constant(p, 1 + 1e-9);
    if (standardized) return out;
    VectorXd a(n);
    for (Eigen::Index j = 0; j < p; ++j) { column(j, a.data()); out(j) = a.norm() * (1 + 1e-9); }
    return out;
  }
  VectorXd prepare(const VectorXd& r) const {
    if (!row) return r;
    return (r.array() * Eigen::Map<const Eigen::ArrayXd>(row, n)).matrix();
  }
  double dot(int j, const VectorXd& r, double sum) const {
    double v = 0;
    for (Sparse::InnerIterator it(x, j); it; ++it) v += it.value() * r(it.row());
    return (v - center[j] * sum) * by(j);
  }
  void cross(const VectorXd& r0, VectorXd& out) const {
    const VectorXd r = prepare(r0); const double sum = r.sum();
    out.resize(p);
    for (Eigen::Index j = 0; j < p; ++j) out(j) = dot(j, r, sum);
  }
  // A v - b for the coefficients v of the columns `at`.
  VectorXd residual(const std::vector<int>& at, const VectorXd& v, const VectorXd& b) const {
    VectorXd r = VectorXd::Zero(n); double shift = 0;
    for (int i = 0; i < (int)v.size(); ++i) if (v(i) != 0.0) {
      const double c = v(i) * by(at[i]);
      shift += center[at[i]] * c;
      for (Sparse::InnerIterator it(x, at[i]); it; ++it) r(it.row()) += it.value() * c;
    }
    r.array() -= shift;
    return prepare(r) - b;
  }
};

template <class Columns>
class CoordinateBlockSolver {
 public:
  // twin: the TWIN penalty, or null for the MCP with parameter gamma.
  CoordinateBlockSolver(const Columns& A_, const VectorXd& b_, const VectorXd& atb_, const VectorXd& norm_,
                        bool unit_, double gamma_, const TwinPenalty* twin_, const VectorXd& pf_, double tol_,
                        double tilt_ = 0.0, bool lasso_ = false)
      : A(A_), b(b_), atb(atb_), norm(norm_), unit(unit_), gamma(gamma_), twin(twin_), pf(pf_), tol(tol_),
        tilt(tilt_), lasso(lasso_),
        n((int)A_.n), p((int)A_.p), slot(p, -1), scale(1 + b_.norm()), bb(b_.squaredNorm()) {
    history.add(VectorXd(-b)).g = -atb;
    std::vector<int> open;
    if (pf.size()) for (int i = 0; i < p; ++i) if (pf(i) == 0.0) open.push_back(i);
    admit(open);
  }

  // Starts the path at the coefficients x0 of all predictors.
  void start(const VectorXd& x0) {
    std::vector<int> add;
    for (int i = 0; i < p; ++i) if (x0(i) != 0.0 && slot[i] < 0) add.push_back(i);
    admit(add);
    for (int i = 0; i < (int)work.size(); ++i) x(i) = x0(work[i]);
  }

  CoordinateBlockPath path(const VectorXd& lambda, PathStop& stop, int rows_used) {
    const int nl = lambda.size();
    CoordinateBlockPath out;
    out.beta = MatrixXd::Zero(p, nl); out.rss.resize(nl); out.kkt.resize(nl); out.gap.resize(nl);
    out.sweeps.assign(nl, 0);
    std::vector<char> seen(p, 0); int ever = 0;
    auto keep = [&](int k, const Point& q) {
      out.beta.col(k).setZero();
      for (int i = 0; i < (int)q.x.size(); ++i) out.beta(work[i], k) = q.x(i);
      out.rss(k) = q.rss; out.kkt(k) = q.kkt; out.gap(k) = q.gap;
    };
    for (int k = 0; k < nl; ++k) {
      DiagnosticPoint diagnostic_point(k);
      expect(lambda(k));
      const Point q = point(lambda(k), x);
      x = q.x; keep(k, q); out.sweeps[k] = q.sweeps; out.nfit = k + 1;
      int df = 0;
      for (int i = 0; i < (int)x.size(); ++i) if (x(i) != 0.0) { ++df; if (!seen[work[i]]) { seen[work[i]] = 1; ++ever; } }
      if (stop.should_stop(df, ever, rows_used * q.rss)) break;
    }
    // twin.a and twin.exp enter with a jump. Each point is compared with the
    // stationary point reached from its neighbor at the next smaller lambda,
    // which is not saturated unless the point is (coordinate_paths.h).
    if (twin && twin->variant != 1) for (int k = out.nfit - 2; k >= 0; --k) {
      DiagnosticPoint diagnostic_point(k);
      diag_work(Work::backward_refinement);
      VectorXd from(work.size()), old(work.size());
      for (int i = 0; i < (int)work.size(); ++i) { from(i) = out.beta(work[i], k + 1); old(i) = out.beta(work[i], k); }
      const double f0 = 0.5 * out.rss(k) + penalty(old, lambda(k));
      const Point q = point(lambda(k), from);
      if (!(q.kkt <= tol && q.gap <= tol) || !(0.5 * q.rss + penalty(q.x, lambda(k)) < f0)) continue;
      if (q.rss < 1e-3 * bb && !(out.rss(k) < 1e-3 * bb)) continue;
      keep(k, q);
    }
    out.working = work.size(); out.passes = passes;
    return out;
  }

 private:
  struct Point { VectorXd x; double rss = 0, kkt = 0, gap = 0; int sweeps = 0; };
  const Columns& A; const VectorXd &b, &atb, &norm;
  const bool unit;                               // every column has norm 1 or 0
  const double gamma; const TwinPenalty* twin; const VectorXd& pf; const double tol;
  const double tilt; const bool lasso;           // the ridge part, and whether the first part is the L1 norm
  const int n, p;
  std::vector<int> work, slot;                   // working set and its inverse
  MatrixXd W, M, G;                              // columns, cross-products, their leading block
  VectorXd rhs, pfw, x;                          // on the working set
  ScoreHistory history;
  McpFace face;                                  // Newton steps, with a factor kept along the path
  VectorXd at, high;                             // last scores (some approximate) and bounds of their magnitude
  const double scale, bb;
  int passes = 0;

  double cost(int i) const { return pf.size() ? pf(i) : 1.0; }
  double second(int i, double lam) const { return tilt > 0 ? tilt * lam * cost(i) : 0.0; }
  // Minimizer of d/2 u^2 - v u + P(u; t).
  double coordinate(double v, double d, double t) const {
    return twin ? twin->prox_scalar(v / d, t / d) : mcp_coordinate_min(v, d, t, gamma);
  }
  // Zero is the coordinate minimizer for every score up to v in magnitude. For
  // the MCP, v is also at most the slope of the penalty at zero, which the
  // stationarity residual requires.
  bool at_zero(double v, int i, double lam) const {
    const double t = lam * cost(i), d = (unit ? 1.0 : norm(i) * norm(i)) + second(i, lam);
    if (!twin && !(v <= t)) return false;
    if (lasso) return true;
    return d == 0.0 || coordinate(v, d, t) == 0.0;
  }
  // Largest score at which at_zero() holds when it is the same for all
  // predictors, slightly reduced.
  double threshold(double lam) const {
    if (!twin) return lam * (1 - 1e-9);
    double lo = 0, hi = lam;
    while (twin->prox_scalar(hi, lam) == 0.0) { lo = hi; hi *= 2; }
    for (int k = 0; k < 60 && hi - lo > 1e-10 * hi; ++k) { const double m = 0.5 * (lo + hi); (twin->prox_scalar(m, lam) == 0.0 ? lo : hi) = m; }
    return lo * (1 - 1e-9);
  }
  bool common() const { return unit && !pf.size() && (!(tilt > 0) || lasso || gamma >= 1); }

  void admit(const std::vector<int>& add) {
    if (add.empty()) return;
    const int w = work.size(), k = add.size();
    if ((int)M.cols() < w + k) {
      const int cap = std::min(p, std::max(w + k, std::max(64, 2 * w)));
      if constexpr (Columns::stored) W.conservativeResize(n, cap);
      M.conservativeResize(cap, cap); rhs.conservativeResize(cap);
    }
    for (int i = 0; i < k; ++i) {
      if constexpr (Columns::stored) A.column(add[i], W.data() + (Eigen::Index)(w + i) * n);
      slot[add[i]] = w + i; work.push_back(add[i]); rhs(w + i) = atb(add[i]);
    }
    if constexpr (!Columns::stored) {
      VectorXd a(n);
      for (int c = w; c < w + k; ++c) {
        A.column(work[c], a.data());
        const VectorXd q = A.prepare(a); const double sum = q.sum();
        for (int i = 0; i < c; ++i) M(i, c) = M(c, i) = A.dot(work[i], q, sum);
        M(c, c) = a.squaredNorm();
      }
    } else {
    if (w) {
      M.block(0, w, w, k).noalias() = W.leftCols(w).transpose() * W.middleCols(w, k);
      M.block(w, 0, k, w) = M.block(0, w, w, k).transpose();
    }
    MatrixXd D = MatrixXd::Zero(k, k);
    add_gram(D, W.middleCols(w, k).transpose());
    M.block(w, w, k, k) = D.template selfadjointView<Eigen::Lower>();
    }
    x.conservativeResize(w + k); x.tail(k).setZero();
    G = M.topLeftCorner(w + k, w + k);
    if (pf.size()) { pfw.resize(w + k); for (int i = 0; i < w + k; ++i) pfw(i) = pf(work[i]); }
  }
  // Predictors whose scores at the last point are close to the threshold of
  // the next lambda.
  void expect(double lam) {
    if (!at.size()) return;
    std::vector<int> add;
    if (common()) { const double t = 0.95 * threshold(lam); for (int i = 0; i < p; ++i) if (slot[i] < 0 && std::abs(at(i)) > t) add.push_back(i); }
    else for (int i = 0; i < p; ++i) if (slot[i] < 0 && !at_zero(std::abs(at(i)) / 0.95, i, lam)) add.push_back(i);
    limit(add); admit(add);
  }
  void limit(std::vector<int>& add) const {
    const std::size_t cap = std::max<std::size_t>(16, work.size() / 2);
    if (add.size() <= cap) return;
    auto larger = [&](int i, int j) { return std::abs(at(i)) * cost(j) > std::abs(at(j)) * cost(i); };
    std::nth_element(add.begin(), add.begin() + cap, add.end(), larger); add.resize(cap);
  }
  double penalty(const VectorXd& v, double lam) const {
    double s = 0;
    for (int i = 0; i < (int)v.size(); ++i) if (v(i) != 0.0) {
      const double t = lam * cost(work[i]);
      s += twin ? t * twin->rho(std::abs(v(i))) : lasso ? t * std::abs(v(i)) : coef_mcp_value(std::abs(v(i)), t, gamma);
      if (tilt > 0) s += 0.5 * tilt * t * v(i) * v(i);
    }
    return s;
  }
  // Predictors outside the working set for which zero is not the coordinate
  // minimizer at residual r. The scores of the others are bounds.
  std::vector<int> violations(const VectorXd& r, double lam) {
    std::vector<int> rest, add; high.resize(p);
    const double t = common() ? threshold(lam) : 0.0;
    auto zero = [&](double v, int i) { return common() ? v < t : at_zero(v * (1 + 1e-9), i, lam); };
    const double left = history.combine(r, at);
    for (int i = 0; i < p; ++i) {
      high(i) = std::abs(at(i)) + left * norm(i);
      if (slot[i] < 0 && !std::isinf(cost(i)) && !zero(high(i), i)) rest.push_back(i);
    }
    if ((int)rest.size() > std::max(16, p / 6)) {
      ScoreHistory::Known& k = history.add(r); A.cross(r, k.g); at = k.g; high = at.cwiseAbs(); ++passes;
    } else if (!rest.empty()) {
      const VectorXd pr = A.prepare(r); const double sum = pr.sum();
      for (int i : rest) { at(i) = A.dot(i, pr, sum); high(i) = std::abs(at(i)); }
    }
    for (int i : rest) if (!zero(std::abs(at(i)), i)) add.push_back(i);
    limit(add);
    return add;
  }
  double residual_of(const VectorXd& v, const VectorXd& r, const VectorXd& g, double lam) const {
    VectorXd map(v.size());
    if (tilt > 0) {
      VectorXd h = g;
      for (int i = 0; i < (int)v.size(); ++i) h(i) += second(work[i], lam) * v(i);
      if (lasso) for (int i = 0; i < (int)v.size(); ++i) {
        const double u = v(i) - h(i), t = lam * cost(work[i]);
        map(i) = v(i) - (u > t ? u - t : u < -t ? u + t : 0.0);
      } else { MCPPenalty pen{gamma}; pen.pf = pfw; map = pen.stationarity_map(v, h, lam); }
    } else if (!twin) { MCPPenalty pen{gamma}; pen.pf = pfw; map = pen.stationarity_map(v, g, lam); }
    else for (int i = 0; i < (int)v.size(); ++i) {   // with the curvature d of the coordinate, as for GLMs
      const double d = G(i, i);
      map(i) = d > 0.0 ? d * (v(i) - coordinate(d * v(i) - g(i), d, lam * cost(work[i]))) : 0.0;
    }
    return map.norm() / (1 + v.norm() + r.norm());
  }

  Point point(double lam, VectorXd v) {
    Point q;
    const int cap = 100000;
    double move = 0.1 * tol;
    // While a large working set still grows, its problems are solved to a
    // looser tolerance; the last one is solved again to the final tolerance.
    bool loose = true;
    if (tilt > 0) face = McpFace();              // the diagonal depends on lambda
    MatrixXd H;
    for (int round = 0; round < 1000; ++round) {
      check_interrupt();
      v.conservativeResizeLike(VectorXd::Zero(work.size()));
      if (work.size()) {
        if (tilt > 0 && H.cols() != G.cols()) { H = G; for (int i = 0; i < (int)work.size(); ++i) H(i, i) += second(work[i], lam); }
        const McpGramCdResult cd = mcp_gram_cd_solve(tilt > 0 ? H : G, rhs.head(work.size()), lam, gamma, v, (loose && work.size() >= 200 ? 1000.0 : 1.0) * move * scale, cap, twin, pf.size() ? &pfw : nullptr, &face);
        q.sweeps += cd.sweeps;
        if (!cd.x.allFinite()) break;
        v = cd.x;
        // Rounding at the first lambda can leave a coefficient of size 1e-17.
        for (int i = 0; i < (int)v.size(); ++i) if (std::abs(v(i)) * norm(work[i]) <= 1e-14 * scale) v(i) = 0.0;
      }
      VectorXd r;
      if constexpr (Columns::stored) {
        r = -b;
        for (int i = 0; i < (int)v.size(); ++i) if (v(i) != 0.0) r.noalias() += v(i) * W.col(i);
      } else r = A.residual(work, v, b);
      const std::vector<int> add = violations(r, lam);
      if (!add.empty()) { admit(add); continue; }
      if (loose && work.size() >= 200) { loose = false; continue; }
      finish(lam, v, r, q);
      if (q.kkt <= tol && q.gap <= tol) return q;
      if (move <= 1e-6 * tol) break;
      move *= 1e-2;
    }
    if (!q.x.size() || q.x.size() != (int)work.size()) q.x.conservativeResizeLike(VectorXd::Zero(work.size()));
    return q;
  }
  // Residual, gradient on the working set and local gap of v.
  void finish(double lam, const VectorXd& v, const VectorXd& r, Point& q) {
    const int w = work.size();
    q.x = v; q.rss = r.squaredNorm(); q.gap = 0;
    VectorXd g(w);
    if constexpr (Columns::stored) { if (w) g.noalias() = W.leftCols(w).transpose() * r; }
    else { const VectorXd q0 = A.prepare(r); const double sum = q0.sum(); for (int i = 0; i < w; ++i) g(i) = A.dot(work[i], q0, sum); }
    q.kkt = residual_of(v, r, g, lam);
    if (!w || !(q.kkt <= tol)) { if (!w) q.gap = 0; else q.gap = std::numeric_limits<double>::infinity(); return; }
    if (tilt > 0) { q.gap = ridge_gap(v, g, lam, q.rss); return; }
    CoefPenaltySpec S = coef_spec_make(twin ? COEF_TWIN : COEF_MCP, w, VectorXi(), VectorXd(), pfw);
    S.gamma = gamma; if (twin) { S.variant = twin->variant; S.tau = twin->tau; }
    CoefGramData gd; const VectorXd c = rhs.head(w); gd.G = &G; gd.Atb = &c; gd.bb = bb;
    const CoefLocalModel L = coef_local_model(S, v, lam, std::numeric_limits<double>::quiet_NaN());
    double F = 0, rs = 0; CoefGap o;
    if (coef_gap_gram(gd, v, S, L, coef_penalty_value(S, v, lam, std::numeric_limits<double>::quiet_NaN()), tol, F, rs, o)) q.gap = o.relative;
    else if constexpr (Columns::stored) q.gap = engine_gap(S, v, r, g, lam);
    else q.gap = std::numeric_limits<double>::infinity();
    q.gap += outside_gap(L, v, g, lam, q.rss, q.gap);
  }
  // Relative gap with the ridge part. For the MCP it is that of the model with
  // the tangent of the penalty at each coefficient. The dual point is a multiple
  // of r minus its projection P r on the unpenalized columns: the primal minus
  // the dual value then has the additional term ||P r||^2 / 2, and the score of
  // predictor j changes by at most ||a_j|| ||P r||.
  double ridge_gap(const VectorXd& v, const VectorXd& g, double lam, double rss) const {
    const int w = work.size();
    std::vector<int> U;
    for (int i = 0; i < w; ++i) if (cost(work[i]) == 0.0) U.push_back(i);
    VectorXd h = g; double shift = 0;
    if (!U.empty()) {
      const int k = U.size();
      MatrixXd Q(k, k); VectorXd u(k);
      for (int c = 0; c < k; ++c) { u(c) = g(U[c]); for (int i = 0; i < k; ++i) Q(i, c) = G(U[i], U[c]); }
      const VectorXd y = Eigen::ColPivHouseholderQR<MatrixXd>(Q).solve(u);
      shift = std::sqrt(std::max(0.0, u.dot(y)));
      for (int c = 0; c < k; ++c) h.noalias() -= y(c) * G.col(U[c]);
      for (int i : U) if (!(std::abs(h(i)) <= 1e-12 * std::sqrt(rss))) return std::numeric_limits<double>::infinity();
    }
    RidgeGapTerms terms;
    for (int i = 0; i < w; ++i) if (const double t = lam * cost(work[i]); t > 0)
      terms.add(v(i), h(i), lasso ? t : std::max(0.0, t - std::abs(v(i)) / gamma), second(work[i], lam));
    for (int i = 0; i < p; ++i) if (slot[i] < 0 && !std::isinf(cost(i))) {
      const double t = lam * cost(i), a = high(i) + shift * norm(i);
      if (a > t) terms.add(0.0, a, t, second(i, lam));
    }
    const double value = 0.5 * rss + penalty(v, lam);
    const double bound = 0.5 * shift * shift +
      terms.minimum([&](double t) { return 0.5 * (1 - t) * (1 - t) * rss; }, 0.1 * tol * value);
    return value > 0 ? bound / value : (bound == 0 ? 0.0 : std::numeric_limits<double>::infinity());
  }
  // The dual point of the gap is a multiple t of r projected off the columns
  // A_U that the local model leaves unpenalized. The projection changes the
  // scores outside the working set by at most ||a_j|| ||P_U r||, and t is
  // reduced to t / (1 + s) when one of them could exceed the slope of the
  // penalty by a fraction s. Returns the largest increase of the relative gap.
  double outside_gap(const CoefLocalModel& L, const VectorXd& v, const VectorXd& g, double lam, double rss, double gap) const {
    std::vector<int> U;
    for (int i = 0; i < (int)v.size(); ++i) if (L.unpen[i]) U.push_back(i);
    const int k = U.size();
    if (!k || !std::isfinite(gap)) return 0;
    MatrixXd Q(k, k); VectorXd u(k);
    for (int c = 0; c < k; ++c) { u(c) = g(U[c]); for (int i = 0; i < k; ++i) Q(i, c) = G(U[i], U[c]); }
    const double shift = std::sqrt(std::max(0.0, u.dot(Q.ldlt().solve(u)))), slope = lam * (twin ? twin->rho_prime(0.0) : 1.0);
    double s = 0;
    for (int i = 0; i < p; ++i) if (slot[i] < 0 && !std::isinf(cost(i))) s = std::max(s, (high(i) + shift * norm(i)) / (slope * cost(i)) - 1);
    if (!(s > 0)) return 0;
    const double value = 0.5 * rss + penalty(v, lam), room = std::sqrt(2 * gap * value / std::max(rss, 1e-300));
    return (s * (room + 0.5 * s) * rss + s * std::abs(v.dot(g))) / value;
  }
  double engine_gap(const CoefPenaltySpec& S, const VectorXd& v, const VectorXd& r, const VectorXd& g, double lam) const {
    const MatrixXd Aw = W.leftCols(work.size());
    CoefLocalModel L = coef_local_model(S, v, lam, std::numeric_limits<double>::quiet_NaN());
    CoefProjCache cache; L.proj = &cache;
    return coef_model_gap(Aw, v, r, g, S, L, 0.5 * r.squaredNorm() + coef_penalty_value(S, v, lam, std::numeric_limits<double>::quiet_NaN()), nullptr).relative;
  }
};

}  // namespace sparsenal
#endif
