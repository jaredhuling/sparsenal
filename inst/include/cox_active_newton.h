#ifndef SPARSENAL_COX_ACTIVE_NEWTON_H
#define SPARSENAL_COX_ACTIVE_NEWTON_H

#include "sparsenal_types.h"
#include "cox_loss.h"
#include "penalty_mcp.h"
#include "penalty_twin.h"
#include "score_history.h"
#include "solver_diagnostics.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace sparsenal {

// Path solver for the lasso, MCP and TWIN with the Cox partial likelihood,
//   min  L(X b + off) + sum_j P(b_j; lambda pf_j),   L as in cox_loss.h,
// the counterpart of glm_active_newton.h, with the same penalties P. The rows of X are in the sorted
// order of the loss. The nonzero coefficients keep their signs between changes
// of the active set, so on that set the objective is smooth and is minimized
// by Newton steps with a line search on the original objective.
//   - The Hessian of L is B'B / n (cox_loss.h). A product with it takes two
//     passes over the subjects, besides the products with the active columns.
//   - One Cholesky factor of X_S'(B'B / n)X_S follows the whole path. Columns
//     are appended and deleted exactly; the curvature in the factor is that of
//     the last refactorization, and conjugate gradients with this factor as
//     preconditioner solve the system with the current curvature. A slow solve
//     triggers a refactorization.
//   - Entering columns first get a few coordinate-descent cycles on the
//     quadratic model whose curvature is diag(h) less its weighted mean part,
//     which majorizes B'B. This sets their signs and lowers the objective.
//   - A coefficient that crosses zero leaves the active set.
//   - A point is accepted only after the linear predictor is recomputed from
//     the coefficients and every score is computed or bounded
//     (score_history.h).
// For MCP and TWIN the negative curvature of the penalty enters the Newton
// system, and a coordinate that has a lower local minimizer is moved there
// (jump). Whether it has one depends on its curvature in L. The curvatures of
// all columns are those of an earlier point, and only columns near their
// threshold get the current one (jump).
// solve() returns false when it does not reach the target; the caller then
// uses the general driver in cox.cpp, as SPARSENAL_NO_COX_ACTIVE_NEWTON=1 does.
inline bool cox_active_newton_env() {
  const char* e = std::getenv("SPARSENAL_NO_COX_ACTIVE_NEWTON");
  return !(e && std::atoi(e) == 1);
}

class CoxActiveNewton {
 public:
  int steps = 0;                    // Newton steps of the last solve
  double value = 0.0;               // L at the accepted point

  // gamma: concavity of MCP, infinite for the lasso; twin_: the TWIN penalty, or null.
  CoxActiveNewton(const MatrixXd& X_, const CoxLoss& loss_, const VectorXd& off_, const VectorXd& pf_,
                  double gamma_ = std::numeric_limits<double>::infinity(), const TwinPenalty* twin_ = nullptr)
      : X(X_), loss(loss_), kept(loss_), off(off_), pf(pf_), n(X_.rows()), p(X_.cols()), gamma(gamma_), twin(twin_),
        convex(!twin_ && std::isinf(gamma_)), rise(twin_ ? twin_->rho_prime(0.0) : 1.0), pos(p, -1) {
    norms = X.colwise().norm().transpose();
    FX = X.cast<float>();
  }

  // State taken from another solve. False when the loss is not finite there.
  bool start(const VectorXd& beta) {
    for (int j : S) pos[j] = -1;
    S.clear(); bs.clear(); sg.clear(); fac = false;
    for (int j = 0; j < p; ++j) if (beta(j) != 0.0) push(j, beta(j), 0.0);
    g.resize(0);
    return good = refresh_predictor();
  }
  // Scores and curvatures of all columns at the accepted point.
  void all_columns(VectorXd& scores, VectorXd& curv) {
    scores = X.transpose() * ev.grad;
    curv = dcol = loss.coordinate_curvature(eta, X);
  }
  // Curvatures of the columns at a recent point, for the jumps.
  void set_curvatures(const VectorXd& d) { dcol = d; }

  void coefficients(VectorXd& beta) const {
    beta.setZero(p);
    for (size_t i = 0; i < S.size(); ++i) beta(S[i]) = bs[i];
  }
  // Scores at the accepted point: exact for every column that could exceed
  // lambda pf; for the others a lower (low) and an upper (high) bound of the
  // magnitude, the latter below lambda pf.
  const VectorXd& score_low() const { return low; }
  VectorXd score_high() const { return high.binaryExpr(low, [](double h, double l) { return std::copysign(h, l); }); }

  bool solve(double lam, double lam_prev, double tol, int max_steps) {
    steps = 0; budget = convex ? max_steps : 4 * max_steps;
    if (!good) return false;
    if (!g.size()) full_scores(lam);
    const double gnorm = g.norm();
    std::vector<int> C;
    for (int j = 0; j < p; ++j)
      if (pos[j] < 0 && std::abs(g(j)) >= rise * fj(j) * (2.0 * lam - lam_prev)) C.push_back(j);
    if (!S.empty() && lam < lam_prev) predict(lam, lam_prev);
    int failed = 0, jumps = 0;
    // For MCP and TWIN screening misses more columns, so all of them are
    // checked at a rough solution before the accurate one.
    const double rough = convex ? 0.0 : 0.01 * rise * lam;
    bool checked = convex;
    for (int round = 0; round < 400; ++round) {
      check_interrupt();
      const double fine = target(tol, lam, gnorm), goal = checked ? fine : std::max(fine, rough);
      const double excess = admit(C, lam, goal, round);
      double fres = 0.0;
      const int state = newton(lam, goal, excess, fres);
      if (state < 0) return good = false;
      if (state == 0 && ++failed > 2) return good = false;
      if (excess > goal || fres > goal) continue;
      if (checked && !refresh_predictor()) return good = false;
      if (!score_bounds(lam)) full_scores(lam);
      double worst = 0.0;
      for (size_t i = 0; i < S.size(); ++i) worst = std::max(worst, std::abs(g(S[i]) + slope(i, lam)));
      const size_t before = C.size();
      for (int j = 0; j < p; ++j) if (pos[j] < 0 && std::abs(g(j)) > rise * lam * fj(j) + goal) C.push_back(j);
      if (C.size() != before) {
        std::sort(C.begin(), C.end());
        C.erase(std::unique(C.begin(), C.end()), C.end());
      } else if (!checked) {
        checked = true;
      } else if (worst <= 3.0 * goal) {
        if (!convex && jumps < (twin ? 200 : 20) && jump(lam)) { ++jumps; checked = false; continue; }
        if (!convex) finish(lam);
        value = Lc;
        return true;
      } else if (++failed > 2) return good = false;
    }
    return good = false;
  }

 private:
  const MatrixXd& X;
  CoxLoss loss, kept;               // curvature at the current point; in the factor
  const VectorXd& off;
  const VectorXd pf;
  const int n, p;
  const double gamma;               // MCP concavity; infinite for the lasso
  const TwinPenalty* twin;          // TWIN penalty, or null
  const bool convex;
  const double rise;                // slope of the penalty at zero over lambda pf
  std::vector<int> S, pos;          // active columns and their positions
  std::vector<double> bs, sg;       // coefficients and signs
  MatrixXd XS;                      // active columns
  Eigen::MatrixXf FS, FX;           // single-precision copies of the active and of all columns
  MatrixXd L;                       // factor of X_S' H X_S + ridge
  bool fac = false, good = false, slow = false, dependent = false, concave = false, deep = false;
  int budget = 0, used = 0;
  double Lc = 0.0;                  // loss at the current point
  VectorXd eta, en, Xd, g;
  CoxEval ev, et;                   // ev.grad: residual, the gradient in the predictor
  VectorXd norms, low, high;
  VectorXd dcol;                    // curvature of each column in L at a recent point
  ScoreHistory history;
  Eigen::VectorXf fu, fo;

  double fj(int j) const { return pf.size() ? pf(j) : 1.0; }
  double sign(double b, int j) const { return fj(j) > 0.0 ? (b > 0.0 ? 1.0 : -1.0) : 0.0; }
  // Loss at the offsets alone.
  double loss_scale() {
    if (!(null_loss > 0.0)) null_loss = std::max(1e-300, loss.value(off));
    return null_loss;
  }
  double null_loss = 0.0;
  static double slack(double f) { return 1e-14 * (1.0 + std::abs(f)); }
  // Penalty of one coefficient at level l, its slope and negative curvature
  // on the active set, and the piece of the penalty that holds |b|.
  double pen1(double b, double l) const {
    b = std::abs(b);
    if (convex) return l * b;
    if (twin) return l * twin->rho(b);
    return b <= gamma * l ? b * (l - b / (2.0 * gamma)) : 0.5 * gamma * l * l;
  }
  double slope(int i, double lam) const {
    const double l = lam * fj(S[i]);
    if (convex) return l * sg[i];
    if (twin) return sg[i] * l * twin->rho_prime(std::abs(bs[i]));
    return sg[i] * std::max(0.0, l - std::abs(bs[i]) / gamma);
  }
  VectorXd curvatures(double lam) const {
    if (convex) return VectorXd();
    VectorXd c(S.size());
    for (size_t i = 0; i < S.size(); ++i) {
      const double l = lam * fj(S[i]), b = std::abs(bs[i]);
      c(i) = twin ? -l * twin->rho_second(b) : (b < gamma * l ? 1.0 / gamma : 0.0);
    }
    return c;
  }
  int piece(double b, double l) const {
    b = std::abs(b);
    if (!twin) return b < gamma * l;
    if (twin->variant == 0) return b <= twin->m_a();
    return (b < twin->m_b()) + (b <= twin->d_b());
  }
  // Minimizer of h b^2 / 2 - u b + penalty(b).
  double minimize1(double u, double h, double l) const {
    if (convex) return u > l ? (u - l) / h : (u < -l ? (u + l) / h : 0.0);
    if (twin) return twin->prox_scalar(u / h, l / h);
    return mcp_coordinate_min(u, h, l, gamma);
  }
  double penalty(double lam) const {
    double v = 0.0;
    for (size_t i = 0; i < S.size(); ++i) v += pen1(bs[i], lam * fj(S[i]));
    return v;
  }
  double penalty(double lam, double t, const VectorXd& d) const {
    double v = 0.0;
    for (size_t i = 0; i < S.size(); ++i) v += pen1(bs[i] + t * d(i), lam * fj(S[i]));
    return v;
  }
  Eigen::Map<const VectorXd> coef() const { return Eigen::Map<const VectorXd>(bs.data(), bs.size()); }

  bool refresh_predictor() {
    eta = off;
    if (!S.empty()) eta.noalias() += XS.leftCols(S.size()) * coef();
    if (!loss.eval(eta, ev)) return false;
    Lc = ev.value;
    return true;
  }
  // Residual at which a point stops: below the normalized residual test, and
  // small enough for the relative duality gap, about residual * ||b||_1 / F.
  double target(double tol, double lam, double gnorm) const {
    double bb = 0.0; for (double b : bs) bb += b * b;
    double goal = std::min(1e-3 * rise * lam, 0.3 * tol * (1.0 + std::sqrt(bb) + gnorm) / std::sqrt(S.size() + 1.0));
    double size = 0.0;
    for (size_t i = 0; i < S.size(); ++i) size += fj(S[i]) * std::abs(bs[i]);
    const double f = Lc + penalty(lam);
    if (size > 0.0 && f > 0.0) goal = std::min(goal, 0.25 * tol * f / size);
    return std::max(1e-13, goal);
  }

  // Scores of all columns in single precision, summed in double over blocks of
  // rows; those that could exceed lam are computed again in double precision.
  void full_scores(double lam) {
    ScoreHistory::Known& k = history.add(ev.grad);
    const int block = 2048;
    const Eigen::VectorXf f = ev.grad.cast<float>();
    k.g.setZero(p);
    fo.resize(p);
    for (int a = 0; a < n; a += block) {
      const int m = std::min(block, n - a);
      fo.noalias() = FX.middleRows(a, m).transpose() * f.segment(a, m);
      k.g += fo.cast<double>();
    }
    k.error = (std::min(block, n) + 8.0) * 6.0e-8 * ev.grad.norm();
    if (k.g.allFinite() && score_bounds(lam)) return;
    k.error = 0.0;
    k.g = X.transpose() * ev.grad;
    g = k.g; low = g; high = g.cwiseAbs();
  }
  // Scores of the columns that could exceed lam pf, bounds for the others.
  // False when they are too many or no scores are known.
  bool score_bounds(double lam) {
    if (history.known.empty()) return false;
    VectorXd at;
    const double left = history.combine(ev.grad, at);
    std::vector<int> need;
    for (int j = 0; j < p; ++j)
      if (pos[j] < 0 && !(std::abs(at(j)) + norms(j) * left < rise * lam * fj(j))) need.push_back(j);
    if ((int)need.size() > std::max(16, p / 6)) return false;
    high = at.cwiseAbs() + left * norms;
    low.resize(p);
    for (int j = 0; j < p; ++j) low(j) = std::copysign(std::max(0.0, std::abs(at(j)) - norms(j) * left), at(j));
    g.swap(at);
    for (int j : need) exact(j);
    if (!S.empty()) {
      const VectorXd gs = XS.leftCols(S.size()).transpose() * ev.grad;
      for (size_t i = 0; i < S.size(); ++i) { low(S[i]) = g(S[i]) = gs(i); high(S[i]) = std::abs(gs(i)); }
    }
    return true;
  }

  void exact(int j) { low(j) = g(j) = X.col(j).dot(ev.grad); high(j) = std::abs(g(j)); }

  void push(int j, double b, double at_zero) {
    const int s = S.size();
    if (XS.cols() < s + 1) {
      const int c = std::max(s + 1, std::min(p, std::max(64, 2 * (int)XS.cols())));
      XS.conservativeResize(n, c); FS.conservativeResize(n, c);
    }
    XS.col(s) = X.col(j); FS.col(s) = FX.col(j);
    pos[j] = s; S.push_back(j); bs.push_back(b); sg.push_back(b != 0.0 ? sign(b, j) : at_zero);
  }
  void ensure(int c) {
    if (L.rows() >= c) return;
    MatrixXd T = MatrixXd::Zero(std::max(c, 2 * (int)L.rows()), std::max(c, 2 * (int)L.rows()));
    T.topLeftCorner(L.rows(), L.cols()) = L;
    L.swap(T);
  }
  static double ridge(double d) { return 1e-11 * (d + 1e-300); }
  // Cholesky factorization of Q, whose diagonal includes the ridge `shift`.
  // With linearly dependent columns (glm_active_newton.h) the ridge is raised
  // and the products are computed in double precision from then on.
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
    if (!loss.refresh_curvature(eta)) return;
    kept = loss;
    MatrixXd A(kept.rows(), s), Q = MatrixXd::Zero(s, s);
    kept.weighted_design(XS.leftCols(s), A, true);
    add_gram(Q, A.transpose());
    const double shift = ridge(Q.diagonal().mean());
    Q.diagonal().array() += shift;
    Eigen::LLT<MatrixXd> f;
    dependent = false;
    fac = factorize(Q, shift, f);
    if (fac) L.topLeftCorner(s, s) = f.matrixL();
  }
  static VectorXd hess(const CoxLoss& l, const VectorXd& v) { return l.apply_t(l.apply(v)) / (double)l.n(); }

  void append(const std::vector<int>& add, const std::vector<double>& b) {
    const int s = S.size(), q = add.size();
    if (!q) return;
    ensure(s + q);
    for (int j = 0; j < q; ++j) push(add[j], b[j], -sign(g(add[j]), add[j]));
    if (!fac) return;
    MatrixXd H(n, q), Q = MatrixXd::Zero(q, q);
    for (int j = 0; j < q; ++j) H.col(j) = hess(kept, XS.col(s + j));
    Q.triangularView<Eigen::Lower>() = XS.middleCols(s, q).transpose() * H;
    const double shift = ridge(Q.diagonal().mean());
    MatrixXd B;
    if (s) {
      if (dependent) B.noalias() = XS.leftCols(s).transpose() * H;
      else B = (FS.leftCols(s).transpose() * H.cast<float>()).cast<double>();
      L.topLeftCorner(s, s).triangularView<Eigen::Lower>().solveInPlace(B);
      add_gram(Q, B.transpose(), -1.0);
    }
    Q.diagonal().array() += shift;
    Eigen::LLT<MatrixXd> f;
    if (!factorize(Q, shift, f)) { fac = false; return; }
    if (s) L.block(s, 0, q, s) = B.transpose();
    L.block(s, s, q, q) = f.matrixL();
  }

  // Delete active position i; the trailing factor takes a rank-one update.
  void drop(int i) {
    const int s = S.size(), m = s - 1 - i;
    pos[S[i]] = -1;
    if (m > 0) {
      std::memmove(XS.data() + (size_t)n * i, XS.data() + (size_t)n * (i + 1), sizeof(double) * n * m);
      std::memmove(FS.data() + (size_t)n * i, FS.data() + (size_t)n * (i + 1), sizeof(float) * n * m);
    }
    if (fac && m > 0) {
      VectorXd v = L.col(i).segment(i + 1, m);
      for (int c = 0; c < i; ++c) std::memmove(&L(i, c), &L(i + 1, c), sizeof(double) * m);
      for (int c = 0; c < m; ++c) {
        const double lc = L(i + 1 + c, i + 1 + c), rr = std::hypot(lc, v(c)), co = rr / lc, si = v(c) / lc;
        double* to = &L(i + c, i + c);
        const double* from = &L(i + 1 + c, i + 1 + c);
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
  void remove(std::vector<int>& at) {
    if (at.size() > 12 + S.size() / 20) fac = false;
    std::sort(at.rbegin(), at.rend());
    for (int i : at) drop(i);
  }

  // (X_S' H X_S - diag(c)) d = rhs by preconditioned conjugate gradients at the
  // current curvature, with c the negative curvature of the penalty;
  // Xd = X_S d. A direction of negative curvature sets `concave`, and the
  // system is solved without the positive entries of c. The largest residual
  // is reduced to rel times that of rhs. A solve to a few digits runs in
  // single precision; Xd is then computed from d in double precision, and the
  // next residual from the predictor.
  bool system(const VectorXd& rhs, VectorXd& d, double rel, const VectorXd& c) {
    concave = false;
    if (!fac) refactor();
    else if (!loss.refresh_curvature(eta)) return false;
    if (!fac) return false;
    iterate(rhs, d, rel, c);
    return true;
  }
  void iterate(const VectorXd& rhs, VectorXd& d, double rel, const VectorXd& c) {
    const int s = S.size();
    const auto LL = L.topLeftCorner(s, s).triangularView<Eigen::Lower>();
    auto prec = [&](VectorXd z) { LL.solveInPlace(z); LL.transpose().solveInPlace(z); return z; };
    const bool curved = c.size() && !c.isZero(0.0), single = !dependent && !deep && rel >= 1e-4;
    const int cap = curved || deep ? 3 * max_cg : max_cg;
    VectorXd rs = rhs, z = prec(rs), q = z, Hq(s), u(n);
    d = VectorXd::Zero(s);
    double rz = rs.dot(z);
    const double stop = rel * rhs.cwiseAbs().maxCoeff();
    int it = 0;
    for (; it < cap && rs.cwiseAbs().maxCoeff() > stop; ++it) {
      if (single) {
        fu.noalias() = FS.leftCols(s) * q.cast<float>();
        u = fu.cast<double>();
        fu = hess(loss, u).cast<float>();
        fo.noalias() = FS.leftCols(s).transpose() * fu;
        Hq = fo.cast<double>();
      } else {
        u.noalias() = XS.leftCols(s) * q;
        Hq.noalias() = XS.leftCols(s).transpose() * hess(loss, u);
      }
      if (curved) Hq -= c.cwiseProduct(q);
      const double k = q.dot(Hq);
      if (!(k > 0.0)) {
        if (!curved || c.maxCoeff() <= 0.0) break;
        iterate(rhs, d, rel, c.cwiseMin(0.0));
        concave = true;
        return;
      }
      const double al = rz / k;
      d += al * q; rs -= al * Hq;
      z = prec(rs);
      const double rn = rs.dot(z);
      q = z + (rn / rz) * q; rz = rn;
    }
    Xd.noalias() = XS.leftCols(s) * d;
    diag_work(Work::cg_iterations, it);
    slow = it >= cap - 2; used = it;
  }

  // Takes the trial predictor en, whose evaluation is et.
  void accept() { eta.swap(en); std::swap(ev, et); Lc = ev.value; }

  // Step t along d with the coefficients in `all` that crossed zero set to
  // zero (listed in `cross`); taken only if the objective falls below f0.
  bool projected(double t, const std::vector<int>& all, double lam, const VectorXd& d, double f0,
                 std::vector<int>& cross) {
    cross.clear();
    for (int i : all) if ((bs[i] + t * d(i)) * sg[i] <= 0.0) cross.push_back(i);
    en = eta + t * Xd;
    double pn = penalty(lam, t, d);
    for (int i : cross) {
      const double over = bs[i] + t * d(i);
      en.noalias() -= over * XS.col(i); pn -= pen1(over, lam * fj(S[i]));
    }
    if (!loss.eval(en, et) || !(et.value + pn < f0)) return false;
    for (int i = 0; i < (int)S.size(); ++i) bs[i] += t * d(i);
    for (int i : cross) bs[i] = 0.0;
    accept();
    return true;
  }

  // First-order prediction of the path from lam_prev to lam. Coefficients that
  // reach zero leave the active set; if that raises the objective, the step
  // ends at the first of them.
  void predict(double lam, double lam_prev) {
    const int s = S.size();
    VectorXd rhs(s), d, c = curvatures(lam_prev);
    for (int i = 0; i < s; ++i)
      rhs(i) = fj(S[i]) * sg[i] * (lam_prev - lam) * (twin ? twin->rho_prime(std::abs(bs[i])) : convex || c(i) > 0.0);
    if (rhs.isZero(0.0) || !system(rhs, d, 0.05, c)) return;
    double t = 1.0;
    std::vector<int> all, cross;
    for (int i = 0; i < s; ++i) if (sg[i] != 0.0 && (bs[i] + d(i)) * sg[i] <= 0.0) {
      all.push_back(i); t = std::min(t, std::max(0.0, -bs[i] / d(i)));
    }
    const double f0 = Lc + penalty(lam);
    if (!all.empty() && projected(1.0, all, lam, d, f0, cross)) { remove(cross); return; }
    en = eta + t * Xd;
    if (!loss.eval(en, et) || !(et.value + penalty(lam, t, d) <= f0)) return;
    for (int i = 0; i < s; ++i) bs[i] += t * d(i);
    accept();
  }

  // Candidates that violate optimality enter after coordinate descent on the
  // majorizing quadratic model restricted to them. Returns the largest
  // violation.
  double admit(const std::vector<int>& C, double lam, double goal, int round) {
    std::vector<int> add;
    double excess = 0.0; int top = -1;
    for (int j : C) if (pos[j] < 0) {
      g(j) = X.col(j).dot(ev.grad);
      const double e = std::abs(g(j)) - rise * lam * fj(j);
      if (e > 0.5 * goal) { add.push_back(j); if (e > excess) { excess = e; top = j; } }
    }
    if (add.empty() || !loss.refresh_curvature(eta)) return excess;
    if (!convex && round > 0) {     // together with the active columns
      add.clear();
      for (int j : C) if (pos[j] < 0) add.push_back(j);
      std::vector<int> zero;
      if (descend(lam, zero, 10, add)) remove(zero);
      else append(std::vector<int>(1, top), std::vector<double>(1, 0.0));
      return excess;
    }
    const int q = add.size();
    const VectorXd w = loss.h() / (double)n;
    const double sw = w.sum() + 1e-300;
    VectorXd v = ev.grad, de = VectorXd::Zero(n), b = VectorXd::Zero(q), h(q);
    for (int i = 0; i < q; ++i) h(i) = (w.array() * X.col(add[i]).array().square()).sum() + 1e-300;
    for (int cycle = 0; cycle < 6; ++cycle) {
      diag_work(Work::cd_sweeps);
      double move = 0.0;
      for (int i = 0; i < q; ++i) {
        if (cycle > 0 && cycle < 5 && b(i) == 0.0) continue;
        const double bn = minimize1(b(i) * h(i) - X.col(add[i]).dot(v), h(i), lam * fj(add[i])), dl = bn - b(i);
        if (dl == 0.0) continue;
        de += dl * X.col(add[i]);
        v.array() += dl * w.array() * X.col(add[i]).array();
        b(i) = bn; move = std::max(move, h(i) * dl * dl);
      }
      v -= (v.sum() / sw) * w;      // the partial likelihood does not change with a shift of the predictor
      if (move < 1e-3 * lam * lam) break;
    }
    std::vector<int> in; std::vector<double> bin;
    for (int i = 0; i < q; ++i) if (b(i) != 0.0) { in.push_back(add[i]); bin.push_back(b(i)); }
    double t = 1.0;
    for (int k = 0; k < 25; ++k, t *= 0.5) {
      en = eta + t * de;
      double pn = 0.0;
      for (size_t i = 0; i < in.size(); ++i) pn += pen1(t * bin[i], lam * fj(in[i]));
      if (!loss.eval(en, et) || !(et.value + pn < Lc)) continue;
      accept();
      for (double& c : bin) c *= t;
      append(in, bin);
      return excess;
    }
    append(std::vector<int>(1, top), std::vector<double>(1, 0.0));
    return excess;
  }

  // Coordinate-descent cycles on the majorizing model over the active columns
  // and the candidates `extra`, which join the active set if they end nonzero.
  // Lists the zeroed positions in `zero`. False, and nothing changed, when the
  // objective does not fall. The curvature is that of eta.
  bool descend(double lam, std::vector<int>& zero, int cycles = 10, const std::vector<int>& extra = std::vector<int>()) {
    const int s = S.size(), m = s + extra.size();
    const VectorXd w = loss.h() / (double)n;
    const double sw = w.sum() + 1e-300;
    MatrixXd A(n, m), WA;
    if (s) A.leftCols(s) = XS.leftCols(s);
    for (int i = s; i < m; ++i) A.col(i) = X.col(extra[i - s]);
    WA = w.asDiagonal() * A;
    VectorXd v = ev.grad, h(m), b = VectorXd::Zero(m), b0;
    for (int i = 0; i < m; ++i) { h(i) = WA.col(i).dot(A.col(i)) + 1e-300; if (i < s) b(i) = bs[i]; }
    b0 = b;
    const auto level = [&](int i) { return lam * fj(i < s ? S[i] : extra[i - s]); };
    bool all = true;
    for (int cycle = 0; cycle < cycles; ++cycle) {
      diag_work(Work::cd_sweeps);
      double move = 0.0;
      for (int i = 0; i < m; ++i) {
        if (!all && b(i) == 0.0) continue;
        const double bn = minimize1(b(i) * h(i) - A.col(i).dot(v), h(i), level(i)), dl = bn - b(i);
        if (dl == 0.0) continue;
        v.noalias() += dl * WA.col(i);
        b(i) = bn; move = std::max(move, h(i) * dl * dl);
      }
      v -= (v.sum() / sw) * w;
      const bool settled = move < 1e-3 * lam * lam;
      if (settled && all) break;
      all = settled || cycle + 2 >= cycles;
    }
    const VectorXd de = A * (b - b0);
    const double f0 = Lc + penalty(lam);
    double t = 1.0;
    for (int k = 0; k < 10; ++k, t *= 0.5) {
      en = eta + t * de;
      double pn = 0.0;
      for (int i = 0; i < m; ++i) pn += pen1(b0(i) + t * (b(i) - b0(i)), level(i));
      if (!loss.eval(en, et) || !(et.value + pn < f0 - slack(f0))) continue;
      zero.clear();
      for (int i = 0; i < s; ++i) {
        bs[i] = t == 1.0 ? b(i) : bs[i] + t * (b(i) - bs[i]);
        if (sg[i] == 0.0) continue;
        if (bs[i] == 0.0) zero.push_back(i); else sg[i] = sign(bs[i], S[i]);
      }
      std::vector<int> in; std::vector<double> bin;
      for (int i = s; i < m; ++i) if (b(i) != 0.0) { in.push_back(extra[i - s]); bin.push_back(t * b(i)); }
      accept();
      append(in, bin);
      return true;
    }
    return false;
  }

  // Curvatures of the listed columns at eta.
  VectorXd current(const std::vector<int>& at) const {
    MatrixXd A(n, at.size());
    for (size_t i = 0; i < at.size(); ++i) A.col(i) = X.col(at[i]);
    return loss.coordinate_curvature(eta, A);
  }

  // At a stationary point, looks for coordinates with a lower local minimizer
  // elsewhere and moves them. True when the objective fell.
  bool jump(double lam) {
    if (dcol.size() != p) dcol = loss.coordinate_curvature(eta, X);
    if (dcol.size() != p) return false;
    std::vector<int> near;
    int inexact = 0;
    for (int pass = 0; pass < 2; ++pass) {
      near.clear(); inexact = 0;
      for (int j = 0; j < p; ++j) if (pos[j] < 0 && fj(j) > 0.0) {
        // Passed over: columns whose score is below 0.8 times the threshold at
        // the stored curvature.
        const double l = lam * fj(j), h = dcol(j);
        if (h > 0.0 && (twin ? twin->prox_scalar(1.25 * high(j) / h, l / h) == 0.0 : high(j) < 0.8 * l * std::sqrt(gamma * h)))
          continue;
        near.push_back(j); inexact += low(j) != g(j) || std::abs(g(j)) != high(j);
      }
      if (inexact <= std::max(32, p / 8)) break;
      VectorXd full = X.transpose() * ev.grad;
      g = full; low = full; high = full.cwiseAbs();
    }
    for (int j : near) exact(j);
    std::vector<int> at = S;
    at.insert(at.end(), near.begin(), near.end());
    if (at.empty()) return false;
    const VectorXd h = current(at);
    if (h.size() != (Eigen::Index)at.size()) return false;
    std::vector<std::pair<double, int>> found;
    std::vector<double> hf;
    bool out = false;
    for (size_t i = 0; i < at.size(); ++i) {
      const int j = at[i];
      dcol(j) = h(i);
      const double l = lam * fj(j), b = pos[j] < 0 ? 0.0 : bs[pos[j]];
      if (!(h(i) > 0.0) || !(l > 0.0)) continue;
      const double to = minimize1(b * h(i) - g(j), h(i), l);
      if (to == b) continue;
      const double fall = pen1(b, l) - pen1(to, l) - (to - b) * (g(j) + 0.5 * h(i) * (to - b));
      if (!(fall > 1e-9 * (pen1(b, l) + pen1(to, l)))) continue;
      if (pos[j] < 0) found.emplace_back(-fall, j); else out = true;
    }
    if (found.empty() && !out) return false;
    std::sort(found.begin(), found.end());
    if (twin && enter_best(found, lam)) return true;
    if (!loss.refresh_curvature(eta)) return false;
    std::vector<int> in, zero;
    for (const auto& q : found) in.push_back(q.second);
    if (descend(lam, zero, 10, in)) { remove(zero); return true; }
    return !twin && enter_best(found, lam);
  }

  // The column among the leading candidates whose entry lowers the objective
  // most, with its coefficient fitted, joins the active set.
  bool enter_best(const std::vector<std::pair<double, int>>& found, double lam) {
    const double pen = penalty(lam), f0 = Lc + pen;
    double best = f0 - slack(f0) - 1e-12 * std::abs(f0), bb = 0.0;
    int at = -1;
    VectorXd e(n);
    CoxEval here;
    for (size_t k = 0; k < found.size() && k < 10; ++k) {
      if (found[k].first > 0.2 * found[0].first) break;
      const int j = found[k].second;
      const double l = lam * fj(j);
      double h = dcol(j), b = minimize1(-g(j), h, l), last = std::numeric_limits<double>::infinity();
      for (int it = 0; it < 5 && b != 0.0; ++it) {
        e = eta + b * X.col(j);
        if (!loss.eval(e, here)) break;
        const double F = here.value + pen + pen1(b, l);
        if (!(F < last)) break;
        const double gain = last - F;
        last = F;
        if (F < best) { best = F; at = j; bb = b; en = e; et = here; }
        if (gain < 1e-3 * (f0 - F)) break;
        const double a = std::abs(b), up = twin ? l * twin->rho_prime(a) : std::max(0.0, l - a / gamma);
        h = loss.coordinate_curvature(e, X.col(j))(0) + (twin ? std::max(0.0, l * twin->rho_second(a)) : 0.0);
        if (!(h > 0.0)) break;
        const double to = b - (X.col(j).dot(here.grad) + (b > 0.0 ? up : -up)) / h;
        if (to * b <= 0.0) break;
        b = to;
      }
    }
    if (at < 0) return false;
    accept();
    append(std::vector<int>(1, at), std::vector<double>(1, bb));
    return true;
  }

  // The certificate of a nonconvex penalty needs the scores of the
  // coefficients that are not penalized further at rounding level. Two Newton
  // steps with accurate solves reach it; one that changes a sign or a piece of
  // the penalty is not taken.
  void finish(double lam) {
    const int s = S.size();
    for (int pass = 0; pass < 2 && s; ++pass) {
      VectorXd rhs = -(XS.leftCols(s).transpose() * ev.grad), d;
      for (int i = 0; i < s; ++i) rhs(i) -= slope(i, lam);
      const double level = 5e-14 * ev.grad.cwiseAbs().sum() / std::sqrt(s + 1.0), now = rhs.cwiseAbs().maxCoeff();
      if (now <= level) return;
      deep = true;
      const bool ok = system(rhs, d, std::max(1e-9, 0.5 * level / now), curvatures(lam));
      deep = false;
      if (!ok || concave || !d.allFinite()) return;
      for (int i = 0; i < s; ++i) {
        const double b = bs[i] + d(i), l = lam * fj(S[i]);
        if ((sg[i] != 0.0 && b * sg[i] <= 0.0) || piece(b, l) != piece(bs[i], l)) return;
      }
      const std::vector<double> before = bs;
      for (int i = 0; i < s; ++i) bs[i] += d(i);
      double after = std::numeric_limits<double>::infinity();
      if (refresh_predictor()) {
        const VectorXd gs = XS.leftCols(s).transpose() * ev.grad;
        after = 0.0;
        for (int i = 0; i < s; ++i) after = std::max(after, std::abs(gs(i) + slope(i, lam)));
      }
      const bool better = after < now;
      if (!better) { bs = before; refresh_predictor(); }
      if (!score_bounds(lam)) full_scores(lam);
      if (!better || after <= level) return;
    }
  }

  // After a unit step along a direction of negative curvature: longer steps,
  // short of the first zero crossing, while the objective keeps falling.
  double extend(double lam, const VectorXd& d, double F) {
    double limit = 1e3, t = 1.0;
    for (size_t i = 0; i < S.size(); ++i)
      if (sg[i] != 0.0 && d(i) * sg[i] < 0.0) limit = std::min(limit, -bs[i] / d(i));
    VectorXd e(n);
    CoxEval here;
    for (double u = 2.0; u < limit; u *= 2.0) {
      e = eta + u * Xd;
      if (!loss.eval(e, here)) break;
      const double F1 = here.value + penalty(lam, u, d);
      if (!(F1 < F)) break;
      F = F1; t = u; en.swap(e); std::swap(et, here);
    }
    return t;
  }

  // Newton steps on the active set. 1: residual at the stop level; 0: no
  // further decrease; -1: no usable factor.
  int newton(double lam, double goal, double excess, double& fres) {
    VectorXd rhs, d;
    bool hard = false, sweep = true;
    for (int it = 0; it < 80; ++it) {
      const int s = S.size();
      fres = 0.0;
      if (!s) return 1;
      rhs.noalias() = -(XS.leftCols(s).transpose() * ev.grad);
      for (int i = 0; i < s; ++i) rhs(i) -= slope(i, lam);
      fres = rhs.cwiseAbs().maxCoeff();
      if (!std::isfinite(fres)) return -1;
      if (fres <= (excess > goal ? std::max(goal, 0.1 * excess) : goal)) return 1;
      if (steps >= budget) return -1;
      if (twin && Lc <= 1e-9 * loss_scale()) return -1;       // the loss has all but vanished: no minimizer
      diag_work(Work::glm_outer); ++steps;
      if (!system(rhs, d, hard ? 1e-3 : std::min(0.1, std::max(std::min(0.02, fres / (rise * lam)), 0.5 * goal / fres)),
                  curvatures(lam))) return -1;
      const double f0 = Lc + penalty(lam), most = f0 + slack(f0);
      std::vector<int> cross;
      double first = 1.0;
      for (int i = 0; i < s; ++i) if (sg[i] != 0.0 && (bs[i] + d(i)) * sg[i] <= 0.0) {
        cross.push_back(i); first = std::min(first, std::max(0.0, -bs[i] / d(i)));
      }
      bool ok = false;
      if (!cross.empty()) {
        const std::vector<int> all = cross;
        for (double t = 1.0; t > first && t > 0.01 && !ok; t *= 0.4) ok = projected(t, all, lam, d, f0, cross);
        if (!ok) {
          hard = true;
          if (!convex && sweep && descend(lam, cross)) { ok = true; sweep = cross.size() >= 3; }
          else cross = all;
        }
      }
      if (!ok) {                    // up to the first crossing
        double t = first; int hit = -1;
        for (int i : cross) if (std::max(0.0, -bs[i] / d(i)) <= first) hit = i;
        for (int h = 0; h < 30 && !ok; ++h, t *= 0.5) {
          en = eta + t * Xd;
          if (!loss.eval(en, et) || !(et.value + penalty(lam, t, d) <= most)) continue;
          ok = true;
          const bool whole = t == first;
          if (concave && cross.empty() && t == 1.0) t = extend(lam, d, et.value + penalty(lam, 1.0, d));
          for (int i = 0; i < s; ++i) bs[i] += t * d(i);
          accept();
          cross.clear();
          if (whole && hit >= 0) cross.push_back(hit);
        }
      }
      if (!ok) return 0;
      remove(cross);
      if (slow || (hard && convex && used >= 5)) fac = false;
    }
    return 0;
  }
  static constexpr int max_cg = 12;
};

}  // namespace sparsenal
#endif  // SPARSENAL_COX_ACTIVE_NEWTON_H
