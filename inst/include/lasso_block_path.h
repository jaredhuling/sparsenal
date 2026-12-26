#ifndef SPARSENAL_LASSO_BLOCK_PATH_H
#define SPARSENAL_LASSO_BLOCK_PATH_H

// Path of the Gaussian lasso, min 1/2 ||b - A x||^2 + lambda sum_j c_j |x_j|,
// for a dense or a sparse design. The c_j are the penalty factors, 1 by default. Predictors
// with c_j = 0 are in the working set from the start, and those with an
// infinite c_j never enter it.
//
// Problems restricted to a working set are solved for several consecutive
// lambda with the active-set solver of face_solver.h. Each solution is then
// checked on the full design. Write r = A x - b, so that the gradient of
// predictor j is a_j'r. If r = sum_i c_i r_i + e, where the gradients of the
// residuals r_i are known for all predictors, then
//   |a_j'r - sum_i c_i a_j'r_i| <= ||a_j|| ||e||.
// A predictor outside the working set whose bound is below lambda satisfies
// its optimality condition, and the products a_j'r are formed for the others
// only. The gradient at the last lambda of each block is formed for all
// predictors, so that the residuals in between are nearly combinations of
// known ones. The stationarity residual and the relative duality gap have the
// same values as with all products, because a predictor with |a_j'r| < lambda
// and x_j = 0 contributes to neither. A violation adds the predictors
// concerned to the working set, and the path resumes at that lambda.
//
// The columns of A are (x_j - c_j) / (s_j root_n). The original x can be read
// in place, so that no standardized copy of the design is formed. For a sparse
// design the working set is not copied either: cross-products and residuals
// read the stored entries, and the centers enter as a rank-one correction.

#include "penalty_lasso.h"
#include "face_solver.h"
#include "lasso_certificate.h"
#include "path_stop.h"
#include "sparse_design.h"
#include <functional>

namespace sparsenal {

struct ScaledColumns {
  static constexpr bool stored = true;       // the working set is copied
  const double* x; Eigen::Index n, p;
  const double* center = nullptr;   // null: x is A
  const double* scale = nullptr;
  double root_n = 1.0;
  const double* row = nullptr;      // multiplier of each row (square root of its weight, 0 for a row left out)
  void column(int j, double* out) const {
    Eigen::Map<const VectorXd> xj(x + j * n, n); Eigen::Map<VectorXd> o(out, n);
    if (center) o = (xj.array() - center[j]) * (1.0 / (scale[j] * root_n)); else o = xj;
    if (row) o.array() *= Eigen::Map<const Eigen::ArrayXd>(row, n);
  }
  // Upper bounds of the norms, which are at most 1 for standardized columns.
  VectorXd norms(bool standardized) const {
    VectorXd out = VectorXd::Constant(p, 1 + 1e-9);
    if (standardized) return out;
    VectorXd a(n);
    for (Eigen::Index j = 0; j < p; ++j) { column(j, a.data()); out(j) = a.norm() * (1 + 1e-9); }
    return out;
  }
  // The products below take row * r and its sum.
  VectorXd prepare(const VectorXd& r) const {
    if (!row) return r;
    return (r.array() * Eigen::Map<const Eigen::ArrayXd>(row, n)).matrix();
  }
  double dot(int j, const VectorXd& r, double sum) const {
    const double v = Eigen::Map<const VectorXd>(x + j * n, n).dot(r);
    return center ? (v - center[j] * sum) / (scale[j] * root_n) : v;
  }
  void cross(const VectorXd& r0, VectorXd& out) const {    // A'r
    const VectorXd r = prepare(r0);
    out.noalias() = Eigen::Map<const MatrixXd>(x, n, p).transpose() * r;
    if (!center) return;
    const double sum = r.sum();
    for (Eigen::Index j = 0; j < p; ++j) out(j) = (out(j) - center[j] * sum) / (scale[j] * root_n);
  }
};

// Sparse design A = diag(r) (X - 1 center') diag(1 / scale) of sparse_design.h.
struct SparseAffineColumns {
  static constexpr bool stored = false;      // the working set is not copied
  using Sparse = SparseAffineDesign::Sparse;
  using RowBlock = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  const SparseAffineDesign& A; Eigen::Index n, p;
  VectorXd norm, sum;                        // ||a_j|| and the weighted sums of the stored columns
  explicit SparseAffineColumns(const SparseAffineDesign& A_) : A(A_), n(A_.rows()), p(A_.cols()), norm(p), sum(p) {
    for (Eigen::Index j = 0; j < p; ++j) norm(j) = std::sqrt(A.column_norm2(j, &sum(j)));
  }
  void column(int j, double* out) const { Eigen::Map<VectorXd>(out, n) = A.col(j); }
  VectorXd norms() const { return norm * (1 + 1e-9); }
  VectorXd prepare(const VectorXd& r) const { return A.row_scale.cwiseProduct(r); }
  double dot(int j, const VectorXd& r, double sum) const {
    double v = 0;
    for (Sparse::InnerIterator it(*A.raw, A.columns[j]); it; ++it) v += it.value() * r(it.row());
    return (v - A.center(j) * sum) * A.invscale(j);
  }
  void cross(const VectorXd& r, VectorXd& out) const { out = A.transpose_product(r); }
  // r += A v for the coefficients v of the columns `at`.
  void add(const std::vector<int>& at, const VectorXd& v, VectorXd& r) const {
    double shift = 0;
    for (int i = 0; i < (int)v.size(); ++i) if (v(i) != 0.0) {
      const int j = at[i]; const double c = v(i) * A.invscale(j);
      shift += A.center(j) * c;
      for (Sparse::InnerIterator it(*A.raw, A.columns[j]); it; ++it) r(it.row()) += A.row_scale(it.row()) * it.value() * c;
    }
    if (shift != 0.0) r.noalias() -= shift * A.row_scale;
  }
  // Products of the columns at[0..] with those from position `from` on, in M.
  // Blocks of 8 columns are expanded, so that each stored entry is read once
  // per block. With x_i the stored column, m_i its center, W the sum of the
  // squared row scales and R their diagonal matrix,
  //   (x_i - m_i 1)' R^2 (x_j - m_j 1) = x_i' R^2 x_j - m_i 1'R^2 x_j - m_j 1'R^2 x_i + m_i m_j W,
  // where only the first term depends on the pair. A column whose center is
  // large relative to its norm is expanded with the center subtracted
  // instead, because the terms on the right would then nearly cancel.
  void products(const std::vector<int>& at, int from, MatrixXd& M) const {
    const int w = (int)at.size();
    const double W = A.row_weight_sum;
    using Eight = Eigen::Array<double, 1, 8>;
    RowBlock B = RowBlock::Zero(n, 8);
    for (int s = from; s < w; s += 8) {
      const int m = std::min(8, w - s);
      Eight total = Eight::Zero(), shift = Eight::Zero(); bool full = false;
      for (int c = 0; c < m; ++c) {
        const int j = at[s + c]; const double q = A.invscale(j), mid = A.center(j) * q;
        if (std::abs(mid) * std::sqrt(W) > 10 * norm(j)) {
          full = true;
          const VectorXd a = A.col(j);
          B.col(c) = A.row_scale.cwiseProduct(a); total(c) = B.col(c).sum();
        } else {
          for (Sparse::InnerIterator it(*A.raw, A.columns[j]); it; ++it) {
            const double r = A.row_scale(it.row()); B(it.row(), c) = r * r * it.value() * q;
          }
          total(c) = sum(j) - mid * W; shift(c) = mid;
        }
      }
      for (int i = 0; i < s + m; ++i) {
        const int j = at[i];
        Eight v = Eight::Zero();
        for (Sparse::InnerIterator it(*A.raw, A.columns[j]); it; ++it)
          v += it.value() * Eigen::Map<const Eight>(B.data() + 8 * (Eigen::Index)it.row());
        v = v * A.invscale(j) - shift * sum(j) - total * (A.center(j) * A.invscale(j));
        for (int c = 0; c < m; ++c) M(i, s + c) = M(s + c, i) = v(c);
      }
      if (full) B.setZero();
      else for (int c = 0; c < m; ++c) for (Sparse::InnerIterator it(*A.raw, A.columns[at[s + c]]); it; ++it) B(it.row(), c) = 0.0;
    }
  }
};

// Continuation of a path after the point x at `lambda`. seen: the predictors
// that were nonzero at an earlier point.
struct LassoPathStart { VectorXd x; double lambda = 0; std::vector<char> seen; };

struct LassoBlockPath {
  MatrixXd beta; VectorXd rss, kkt, gap; std::vector<int> systems;
  int nfit = 0;          // accepted points
  bool stopped = false;  // by the stopping rule
  int passes = 0, working = 0; long products = 0;
  std::vector<char> seen;                // predictors nonzero at some point
};

// norm: the norms ||a_j||. gram: A'A when it is known; no column of the design
// is then read, except for ||r||^2 at a nearly exact fit. pf: the c_j, or empty.
// start: continuation of an earlier path, or null. leave: called with the
// working set before each block but the first; the path ends when it is true.
template <class Columns>
LassoBlockPath lasso_block_path(const Columns& A, const VectorXd& b, const VectorXd& atb, const VectorXd& norm,
                                       const VectorXd& lambda, double tol, PathStop& stop, int rows_used, int block = 8,
                                       double margin = 0.95, double share = 0.3, const MatrixXd* gram = nullptr,
                                       const VectorXd& pf = VectorXd(), const LassoPathStart* start = nullptr,
                                       const std::function<bool(const std::vector<int>&)>& leave = nullptr) {
  const int n = (int)A.n, p = (int)A.p, nl = (int)lambda.size();
  LassoBlockPath out;
  out.beta = MatrixXd::Zero(p, nl); out.rss.resize(nl); out.kkt.resize(nl); out.gap.resize(nl); out.systems.assign(nl, 0);
  std::vector<int> work, slot(p, -1);            // working set and its inverse
  std::vector<char>& seen = out.seen; seen.assign(p, 0); int ever = 0;
  if (start) { seen = start->seen; for (char v : seen) ever += v != 0; }
  auto cost = [&](int i) { return pf.size() ? pf(i) : 1.0; };
  std::vector<int> open;                         // the unpenalized predictors
  if (pf.size()) for (int i = 0; i < p; ++i) if (pf(i) == 0.0) open.push_back(i);
  std::vector<int> dependent;                    // unpenalized predictors in the span of the others, kept at zero
  if (!Columns::stored && (double)n * open.size() > 1e8) return out;   // the expanded block below would be large
  if (open.size() > 1) {
    MatrixXd U(n, (int)open.size());
    for (int c = 0; c < (int)open.size(); ++c) A.column(open[c], U.data() + (Eigen::Index)c * n);
    Eigen::ColPivHouseholderQR<MatrixXd> qr(U); qr.setThreshold(1e-12);
    std::vector<int> lead;
    for (int c = 0; c < (int)open.size(); ++c) (c < qr.rank() ? lead : dependent).push_back(open[qr.colsPermutation().indices()(c)]);
    std::sort(lead.begin(), lead.end()); open.swap(lead);
  }
  const int free = (int)open.size();             // they are first in the working set
  for (int i : dependent) slot[i] = p;           // never candidates
  MatrixXd W, M, G;                              // columns, cross-products, their leading block
  VectorXd rhs, x;                               // A'b and the solution on the working set
  FaceCache cache; cache.min_ratio = 1e-6;
  auto admit = [&](const std::vector<int>& add) {
    if (add.empty()) return;
    const int w = (int)work.size(), k = (int)add.size();
    if (gram) {
      rhs.conservativeResize(w + k); x.conservativeResize(w + k); x.tail(k).setZero();
      for (int i = 0; i < k; ++i) { slot[add[i]] = w + i; work.push_back(add[i]); rhs(w + i) = atb(add[i]); }
      G.conservativeResize(w + k, w + k);
      for (int c = w; c < w + k; ++c) for (int i = 0; i <= c; ++i) G(i, c) = G(c, i) = (*gram)(work[i], work[c]);
      return;
    }
    if constexpr (!Columns::stored) {
      if (M.cols() < w + k) {
        const int cap = std::min(p, std::max(w + k, std::max(64, 2 * w)));
        M.conservativeResize(cap, cap); rhs.conservativeResize(cap);
      }
      for (int i = 0; i < k; ++i) { slot[add[i]] = w + i; work.push_back(add[i]); rhs(w + i) = atb(add[i]); }
      A.products(work, w, M);
      x.conservativeResize(w + k); x.tail(k).setZero();
      G = M.topLeftCorner(w + k, w + k);
      return;
    }
    if (W.cols() < w + k) {
      const int cap = std::min(p, std::max(w + k, std::max(64, 2 * w)));
      W.conservativeResize(n, cap); M.conservativeResize(cap, cap); rhs.conservativeResize(cap);
    }
    for (int i = 0; i < k; ++i) {
      A.column(add[i], W.data() + (Eigen::Index)(w + i) * n);
      slot[add[i]] = w + i; work.push_back(add[i]); rhs(w + i) = atb(add[i]);
    }
    if (w) {
      M.block(0, w, w, k).noalias() = W.leftCols(w).transpose() * W.middleCols(w, k);
      M.block(w, 0, k, w) = M.block(0, w, w, k).transpose();
    }
    MatrixXd D = MatrixXd::Zero(k, k);
    add_gram(D, W.middleCols(w, k).transpose());
    M.block(w, w, k, k) = D.selfadjointView<Eigen::Lower>();
    x.conservativeResize(w + k); x.tail(k).setZero();
    G = M.topLeftCorner(w + k, w + k);
  };
  // Residuals with known gradients for all predictors, the latest last. The
  // first is -b, the residual of the zero solution.
  // x holds the coefficients on the working set of that time, which later
  // sets extend.
  struct Known { double lam, rss; VectorXd r, g, x; };
  std::vector<Known> known(1);
  known[0].lam = lambda(0); known[0].rss = b.squaredNorm(); known[0].r = -b; known[0].g = -atb;

  // Check of the solution xk at lambda(k) with gradient gk on the working set.
  // Predictors outside the working set with a gradient above lambda go to
  // `extra`. Since r - r_i = W (xk - x_i) and W'(r - r_i) = gk - g_i, the
  // coefficients c (with sum one), the norm of e and ||r||^2 follow from
  // products of vectors on the working set. r itself is formed only when
  // products with it are needed.
  std::vector<int> extra, rest; std::vector<char> marked(p, 0);
  VectorXd mix(p);
  struct Check { double rss, kkt, gap; bool clean; };
  const double bnorm = b.norm();
  auto check = [&](const VectorXd& xk, const VectorXd& gk, double lam, bool full) {
    const int w = (int)work.size();
    double top = 0, map2 = 0, rss = 0; bool clean = true;
    VectorXd r, gw;
    auto residual = [&]() {
      const Known& a = known.back(); const int k = (int)a.x.size();
      int moved = 0, active = 0;
      for (int i = 0; i < w; ++i) { active += xk(i) != 0.0; moved += xk(i) != (i < k ? a.x(i) : 0.0); }
      if constexpr (!Columns::stored) {
        if (full || active <= moved) { r = -b; A.add(work, xk, r); }
        else { VectorXd d = xk; d.head(k) -= a.x; r = a.r; A.add(work, d, r); }
        return;
      }
      if (full || active <= moved) { r = -b; for (int i = 0; i < w; ++i) if (xk(i) != 0.0) r.noalias() += xk(i) * W.col(i); }
      else { r = a.r; for (int i = 0; i < w; ++i) { const double d = xk(i) - (i < k ? a.x(i) : 0.0); if (d != 0.0) r.noalias() += d * W.col(i); } }
    };
    // Projection of r off the unpenalized columns A_U, for the dual point: it
    // changes r by A_U u of norm `shift`, and the other gradients by at most
    // ||a_j|| shift.
    VectorXd u; double shift = 0;
    if (free) {
      const MatrixXd Q = G.topLeftCorner(free, free);
      u = Eigen::ColPivHouseholderQR<MatrixXd>(Q).solve(gk.head(free));
      shift = std::sqrt(std::max(0.0, u.dot(Q * u)));
    }
    auto outside = [&](int i, double a) {        // zero coefficient, |gradient| = a
      const double at = lam * cost(i);
      if (free) { const double h = a + shift * norm(i); if (h > at) top = std::max(top, h / cost(i)); }
      if (a <= at) return;
      top = std::max(top, a / cost(i)); map2 += (a - at) * (a - at);
      if (a > at * (1 + 1e-9)) { clean = false; if (!marked[i]) { marked[i] = 1; extra.push_back(i); } }
    };
    if (!full) {
      const int q = (int)known.size() - 1, first = std::max(0, q - 3), m = q - first;
      const Known& a = known[q];
      auto on = [&](const Known& v, VectorXd& xv, VectorXd& gv) {
        xv = VectorXd::Zero(w); xv.head(v.x.size()) = v.x; gv.resize(w);
        for (int i = 0; i < w; ++i) gv(i) = v.g(work[i]);
      };
      VectorXd xa, ga, xv, gv; on(a, xa, ga);
      VectorXd y = xk - xa, My = gk - ga;        // W y = r - r_q, My = W'W y
      rss = std::max(0.0, a.rss + y.dot(ga + gk));
      MatrixXd D(w, m), MD(w, m);
      for (int i = 0; i < m; ++i) { on(known[first + i], xv, gv); D.col(i) = xv - xa; MD.col(i) = gv - ga; }
      VectorXd c = VectorXd::Zero(m);
      if (m && w) {
        const MatrixXd P = D.transpose() * MD;
        Eigen::ColPivHouseholderQR<MatrixXd> qr; qr.setThreshold(1e-10); qr.compute(0.5 * (P + P.transpose()));
        c = qr.solve(D.transpose() * My);
        if (!c.allFinite() || c.cwiseAbs().sum() > 100) c.setZero();
        y.noalias() -= D * c; My.noalias() -= MD * c;
      }
      // The second term covers rounding error in the cross-products.
      const double e = std::sqrt(std::max(0.0, y.dot(My)) + 1e-13 * y.lpNorm<1>() * bnorm);
      mix = (1 - c.sum()) * a.g;
      for (int i = 0; i < m; ++i) mix.noalias() += c(i) * known[first + i].g;
      rest.clear();
      const double at = lam * (1 - 1e-9), room = e + shift;
      if (pf.size()) { for (int i = 0; i < p; ++i) if (std::abs(mix(i)) + room * norm(i) >= at * pf(i) && slot[i] < 0) rest.push_back(i); }
      else for (int i = 0; i < p; ++i) if (std::abs(mix(i)) + e * norm(i) >= at && slot[i] < 0) rest.push_back(i);
      if ((int)rest.size() > p / 4) full = true;
      else if (!rest.empty()) {
        residual();
        const VectorXd pr = A.prepare(r); const double sum = pr.sum(); out.products += rest.size();
        for (int i : rest) outside(i, std::abs(A.dot(i, pr, sum)));
      }
    }
    if (full) {
      Known v; v.lam = lam; v.x = xk;
      if (gram) {
        const Known& a = known.back(); const int k = (int)a.x.size();
        v.g = -atb; rss = a.rss;
        for (int i = 0; i < w; ++i) {
          if (xk(i) != 0.0) v.g.noalias() += xk(i) * gram->col(work[i]);
          rss += (xk(i) - (i < k ? a.x(i) : 0.0)) * (a.g(work[i]) + gk(i));
        }
        if (rss < 1e-6 * bnorm * bnorm) {
          VectorXd u(n); r = -b;
          for (int i = 0; i < w; ++i) if (xk(i) != 0.0) { A.column(work[i], u.data()); r.noalias() += xk(i) * u; }
          rss = r.squaredNorm();
        }
        v.rss = rss;
      } else { residual(); v.rss = rss = r.squaredNorm(); A.cross(r, v.g); }
      ++out.passes;
      for (int i = 0; i < p; ++i) if (slot[i] < 0) outside(i, std::abs(v.g(i)));
      for (int i : dependent) map2 += v.g(i) * v.g(i);
      gw.resize(w); for (int i = 0; i < w; ++i) gw(i) = v.g(work[i]);
      if (clean) { v.r = std::move(r); known.push_back(std::move(v)); if (known.size() > 4) known.erase(known.begin()); }
    } else gw = gk;
    Check o; o.rss = rss; o.clean = clean;
    if (!clean) return o;
    double x2 = 0;
    VectorXd h = gw;                             // gradient of the projected residual
    if (free) h.noalias() -= G.leftCols(free) * u;
    for (int i = 0; i < w; ++i) {
      const double at = lam * cost(work[i]), v = xk(i) - gw(i), d = xk(i) - (v > at ? v - at : v < -at ? v + at : 0.0);
      map2 += d * d; x2 += xk(i) * xk(i);
      if (i >= free) top = std::max(top, std::abs(h(i)) / cost(work[i]));
    }
    o.kkt = std::sqrt(map2) / (1 + std::sqrt(x2) + std::sqrt(o.rss));
    const double theta = top > lam ? lam / top : 1.0;
    double pen = 0, lin = 0;
    for (int i = 0; i < w; ++i) if (xk(i) != 0.0) {
      if (i < free) { lin += theta * std::abs(xk(i) * h(i)); continue; }      // h = 0 up to rounding
      const double t = lam * cost(work[i]) * std::abs(xk(i));
      pen += t; lin += std::max(0.0, t + theta * xk(i) * h(i));
    }
    const double primal = 0.5 * o.rss + pen;
    double gap = 0.5 * (1 - theta) * (1 - theta) * o.rss + lin;
    if (free) {
      gap += 0.5 * shift * shift;
      if (!(h.head(free).cwiseAbs().maxCoeff() <= 1e-12 * std::sqrt(o.rss))) gap = std::numeric_limits<double>::infinity();
    }
    o.gap = primal > 0 ? gap / primal : (gap == 0 ? 0.0 : std::numeric_limits<double>::infinity());
    return o;
  };
  auto accept = [&](int k, const VectorXd& xk, const Check& o) {
    out.rss(k) = o.rss; out.kkt(k) = o.kkt; out.gap(k) = o.gap;
    int df = 0;
    for (int i = 0; i < (int)xk.size(); ++i) if (xk(i) != 0.0) {
      const int v = work[i]; ++df; out.beta(v, k) = xk(i); if (!seen[v]) { seen[v] = 1; ++ever; }
    }
    out.nfit = k + 1;
    if (stop.should_stop(df, ever, rows_used * o.rss)) out.stopped = true;
  };
  VectorXd next;                                 // start of the next problem, when it is not x
  MatrixXd X, GX;                                // solutions of a block and their gradients
  int j = 0, size = std::min(block, 4);
  if (free) admit(open);
  if (start) {
    std::vector<int> add;
    for (int i = 0; i < p; ++i) if (start->x(i) != 0.0 && slot[i] < 0) add.push_back(i);
    admit(add);
    for (int i = 0; i < (int)work.size(); ++i) x(i) = start->x(work[i]);
    Known& v = known[0]; v.lam = start->lambda; v.x = x; v.r = -b;
    VectorXd a(n);
    for (int i = 0; i < (int)work.size(); ++i) if (x(i) != 0.0) { A.column(work[i], a.data()); v.r.noalias() += x(i) * a; }
    v.rss = v.r.squaredNorm(); A.cross(v.r, v.g);
  }
  auto none = [&]() {
    if (free) return false;
    for (int i = 0; i < p; ++i) if (std::abs(atb(i)) > lambda(0) * (1 + 1e-12) * cost(i)) return false;
    return true;
  };
  while (j < nl && !out.stopped) {
    if (j > 0 && leave && leave(work)) break;
    if (j == 0 && !start && none()) {     // the zero solution
      Check o = check(VectorXd(), VectorXd(), lambda(0), false);
      if (o.clean && o.kkt <= tol && o.gap <= tol) { accept(0, VectorXd(), o); ++j; continue; }
    }
    const int B = std::min(size, nl - j);
    // Predictors expected to reach their bound within the block: the gradient
    // is extrapolated linearly in lambda from the last two known ones.
    std::vector<int> add; add.swap(extra);
    {
      const Known& a = known.back(); const Known& o = known[known.size() > 1 ? known.size() - 2 : 0];
      const double l1 = lambda(j), l2 = lambda(j + B - 1), width = o.lam - a.lam;
      const double u1 = width > 0 ? (l1 - a.lam) / width : 0, u2 = width > 0 ? (l2 - a.lam) / width : 0;
      std::vector<std::pair<double, int>> near;
      for (int i = 0; i < p; ++i) if (slot[i] < 0 && !marked[i]) {
        const double d = o.g(i) - a.g(i);
        const double z = std::max(std::abs(a.g(i) + u1 * d) / l1, std::abs(a.g(i) + u2 * d) / l2) / cost(i);
        if (z > margin) near.push_back(std::make_pair(z, i));
      }
      int active = 0; for (int i = 0; i < (int)x.size(); ++i) active += x(i) != 0.0;
      const int cap = std::max(16, (int)(share * active));
      if ((int)near.size() > cap) {
        std::nth_element(near.begin(), near.begin() + cap, near.end(), std::greater<std::pair<double, int>>()); near.resize(cap);
      }
      for (int i : add) marked[i] = 0;
      for (const auto& e : near) add.push_back(e.second);
    }
    if (next.size() && !add.empty()) { next.conservativeResize(next.size() + add.size()); next.tail(add.size()).setZero(); }
    admit(add);
    const int w = (int)work.size(); const VectorXd small = rhs.head(w);
    X.setZero(w, B); GX.setZero(w, B);
    int solved = 0; const VectorXd next0 = next; std::vector<VectorXd> starts(B);
    for (int k = 0; k < B; ++k) {
      if (w) {
        FaceRows rows; rows.p = w; rows.coord = VectorXd::Constant(w, lambda(j + k)); rows.id = &work;
        if (pf.size()) for (int i = 0; i < w; ++i) rows.coord(i) *= pf(work[i]);
        FaceOptions opt; opt.max_systems = 400; opt.max_components = rows_used - 1; opt.refine = 0;
        FaceResult face;
        if (!face_solve(FaceGram(G, small), rows, cache, next.size() == w ? next : x, opt, face)) { cache.reset(); break; }
        x = face.x; next = face.start; GX.col(k) = face.grad; out.systems[j + k] += face.systems;
      }
      X.col(k) = x; starts[k] = next;
      solved = k + 1;
    }
    if (!solved) break;                          // the caller's engine continues from here
    // The last point first, for all predictors.
    const Check last = check(X.col(solved - 1), GX.col(solved - 1), lambda(j + solved - 1), true);
    bool clean = true;
    const int from = j;
    for (int k = 0; k < solved && !out.stopped; ++k) {
      const Check o = k + 1 < solved ? check(X.col(k), GX.col(k), lambda(from + k), gram != nullptr) : last;
      if (!o.clean) { clean = false; break; }
      if (!(o.kkt <= tol && o.gap <= tol)) { out.working = w; return out; }
      accept(from + k, X.col(k), o); ++j;
    }
    if (!clean) { if (j > from) { x = X.col(j - from - 1); next = starts[j - from - 1]; } else next = next0; }
    size = clean ? std::min(block, 2 * size) : std::max(2, size / 2);
    if (solved < B && clean) break;
  }
  out.working = (int)work.size();
  return out;
}

}  // namespace sparsenal
#endif
