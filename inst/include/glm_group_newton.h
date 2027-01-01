#ifndef SPARSENAL_GLM_GROUP_NEWTON_H
#define SPARSENAL_GLM_GROUP_NEWTON_H
// Path solver for the (sparse) group lasso with squared error loss, a logistic
// likelihood, a Poisson or Gamma likelihood with the log link, or the Cox
// partial likelihood:
//   min (1/n) sum_i w_i loss(y_i, a0 + off_i + z_i'b)
//       + lambda [alpha ||b||_1 + (1 - alpha) sum_g v_g ||b_g||],  0 <= alpha < 1.
// The columns of a group may be shared with other groups (latent overlapping
// groups): z holds the copies, read from the design through colmap.
//   - Block coordinate descent on the quadratic model changes the set of
//     nonzero groups. It uses max(W) A_g'A_g as the block Hessian, so each
//     group is factored once for the whole path.
//   - With the zero coefficients held at zero the objective is smooth. Newton steps
//     with a line search on the objective itself minimize it.
//   - For large convex problems try conjugate gradients with the
//     penalty curvature in a block diagonal preconditioner.
//   - In the factored solvers, when the nonzero groups hold more columns
//     than rows, the coordinates
//     orthogonal to b_g within each group are eliminated, which leaves
//     systems of the size of the rows and of the number of groups.
//     Otherwise the weighted Gram matrix of an earlier step is kept as a
//     preconditioner for conjugate gradients.
//   - With a finite gamma the penalty is sum_g MCP(||b_g||; lambda v_g, gamma)
//     and alpha = 0. Block updates return the global minimizer of the block
//     of the quadratic model, so groups can jump between local minimizers.
//     Where the Newton system is not positive definite, the negative
//     curvature of the penalty is left out and the step is lengthened while
//     the objective falls.
//   - A point is accepted after the gradient of all groups is checked.
//   - The Hessian of the partial likelihood in the linear predictor is B'B
//     (cox_loss.h), and B and B' are applied in time proportional to the rows.
//     It takes the place of the diagonal weights in the Newton systems; the
//     block descent uses its diagonal majorizer h.
// The path ends at the first point that is not solved; the caller continues
// from there with the previous engine. SSNAL_GLM_GROUP_NEWTON=0 keeps that engine.
#include "sparsenal_types.h"
#include "families.h"
#include "cox_loss.h"
#include "gaussian_group_bcd.h"    // GroupBlock, group_block_solve
#include "path_stop.h"
#include "engine_gap.h"
#include "solver_diagnostics.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <memory>
#include <type_traits>
#include <vector>

namespace sparsenal {

inline bool glm_group_newton_enabled() {
  const char* e = std::getenv("SSNAL_GLM_GROUP_NEWTON");
  return !e || std::atoi(e) != 0;
}

class GlmGroupNewton {
 public:
  VectorXd engine_gap, engine_rss;  // Gaussian path in unit loss coordinates
  VectorXd dev;            // deviance of each point, with a stopping rule
  bool continue_gram = false;  // hand the remaining Gaussian points to block descent
  bool stopped = false;    // the stopping rule ended the path
  int newton = 0, sweeps = 0, factors = 0, cg = 0, checks = 0;

  GlmGroupNewton(const Eigen::Ref<const MatrixXd>& X, const VectorXd& y, const VectorXd& pw, const VectorXd& off,
                 int code, const std::vector<std::vector<int>>& groups, const VectorXd& v, double alpha, const VectorXi* colmap,
                 bool intercept = true, double gamma = std::numeric_limits<double>::infinity(), CoxLoss* cox = nullptr)
      : X_(X), y_(y), pw_(pw), off_(off), cox_(cox), code_(cox ? -1 : code), n_(X.rows()), G_((int)groups.size()), one_(intercept ? 1.0 : 0.0), alpha_(alpha), gamma_(gamma), mcp_(std::isfinite(gamma)), v_(v), grp_(groups),
        cols_(G_), blk_(G_), have_(G_, 0), x_(G_), gather_(G_), outer_(G_) {
    P_ = 0;
    for (int g = 0; g < G_; ++g) {
      const int k = (int)groups[g].size();
      P_ += k;
      cols_[g].resize(k);
      for (int t = 0; t < k; ++t) cols_[g][t] = colmap ? (*colmap)(groups[g][t]) : groups[g][t];
      x_[g] = VectorXd::Zero(k);
    }
  }

  // Coefficients at which the path starts.
  void start(const VectorXd& b) {
    act_.clear();
    for (int g = 0; g < G_; ++g) {
      for (int t = 0; t < size(g); ++t) x_[g](t) = b(grp_[g][t]);
      if (x_[g].squaredNorm() > 0.0) act_.push_back(g);
    }
  }

  // One point at a time (the Cox path of cox.cpp): begin() evaluates the
  // coefficients given to start(), and point() solves lambda from there.
  // `before` holds the coefficients two points back, or is empty.
  bool begin() {
    a0_ = 0.0;
    recompute();
    if (!derivatives()) return false;
    see();
    all_scores();
    return true;
  }
  bool point(double lambda, double prev, double tol, const VectorXd& before, double by, VectorXd& b, double& kkt) {
    if (before.size()) extrapolate(lambda, before, 0.0, by);
    if (!solve(lambda, prev, tol, kkt)) return false;
    b = VectorXd::Zero(P_);
    for (int g : act_) for (int t = 0; t < size(g); ++t) b(grp_[g][t]) = x_[g](t);
    return true;
  }

  // Fits the path; returns the number of points solved.
  int path(const VectorXd& lambda, double a0, double tol, MatrixXd& beta, VectorXd& a0s, VectorXd& kkts,
           std::vector<int>& iter, PathStop* stop = nullptr, const CoefPenaltySpec* spec = nullptr,
           int gram_tail = 0) {
    stopped = continue_gram = false;
    if (spec) { engine_gap.resize(lambda.size()); engine_rss.resize(lambda.size()); }
    dev = VectorXd::Zero(lambda.size());
    const int nl = (int)lambda.size();
    beta = MatrixXd::Zero(P_, nl); a0s = VectorXd::Zero(nl); kkts = VectorXd::Zero(nl); iter.assign(nl, 0);
    a0_ = one_ * a0;
    eta_ = off_.array() + a0_;
    for (int g : act_) eta_.noalias() += block(g) * x_[g];
    if (!derivatives()) return 0;
    intercept();
    see();
    all_scores();
    double prev = lambda(0);
    for (int j = 0; j < nl; ++j) {
      if (!(lambda(j) > 0.0)) return j;
      DiagnosticPoint point(j);
      diag_algorithm(Algorithm::active_newton);
      const int before = newton;
      double kkt = 0.0;
      if (j > 1) extrapolate(lambda(j), beta.col(j - 2), a0s(j - 1) - a0s(j - 2),
                             (lambda(j - 1) - lambda(j)) / (lambda(j - 2) - lambda(j - 1)));
      if (!solve(lambda(j), prev, tol, kkt)) return j;
      for (int g : act_) for (int t = 0; t < (int)grp_[g].size(); ++t) beta(grp_[g][t], j) = x_[g](t);
      if (spec) {
        // The last pass of solve recomputes the residual and scores every
        // active group. A skipped group is zero and both its stored and
        // current scores satisfy the zero group inequality at this lambda.
        // Neither score restricts the dual scale below one and the group
        // contributes zero to the gap at either score.
        const VectorXd rr = -r_ / n_;
        engine_rss(j) = (double)n_ * rr.squaredNorm();
        const DenseDesignMap A(X_.data(), n_, X_.cols());
        engine_gap(j) = engine_point_gap(A, *spec, beta.col(j), rr, -score_, lambda(j));
      }
      a0s(j) = a0_; kkts(j) = kkt; iter[j] = newton - before;
      prev = lambda(j);
      if (!stop && gram_tail > 0 && nl - j - 1 >= gram_tail) {
        // For the group lasso each selected group contributes all its
        // columns to a Newton step. Check this after solving the point,
        // before giving up the state kept for the next Newton step.
        int active = 0;
        for (int g : act_) active += size(g);
        if (active >= 40 && 10.0 * active >= P_) {
          continue_gram = true;
          return j + 1;
        }
      }
      if (stop) {
        int df = 0, ever = 0;
        ever_.resize(P_, 0);
        for (int c = 0; c < P_; ++c) { if (beta(c, j) != 0.0) { ++df; ever_[c] = 1; } ever += ever_[c]; }
        if (stop->should_stop(df, ever, dev(j) = deviance(), true)) { stopped = true; return j + 1; }
      }
    }
    return nl;
  }

 private:
  using ConstBlock = Eigen::Map<const MatrixXd>;
  const Eigen::Ref<const MatrixXd> X_;
  const VectorXd &y_, &pw_, &off_;
  CoxLoss* const cox_;                     // the partial likelihood, or null
  const int code_, n_, G_;
  const double one_, alpha_, gamma_;       // one_ = 0 without an intercept
  const bool mcp_;
  const VectorXd& v_;
  const std::vector<std::vector<int>>& grp_;
  std::vector<std::vector<int>> cols_;     // physical columns of each group
  std::vector<GroupBlock> blk_;            // A_g'A_g / n
  std::vector<char> have_;
  std::vector<VectorXd> x_;
  std::vector<MatrixXd> gather_;           // columns of groups that are not adjacent
  std::vector<std::vector<float>> outer_;  // A_g A_g' (outer)
  int missed_ = 0; bool twice_ = false;    // single precision was not enough
  std::vector<char> ever_;                 // coefficients that have been nonzero
  double stored_ = 0.0;                    // its entries
  std::vector<int> act_;                   // nonzero groups
  int P_;
  VectorXd seen_;                          // residual at the last scores
  double moved_ = 0.0;                     // distance the residual has moved
  std::vector<double> at_, reach_;         // of each group: moved_ at its last score, bound on ||A_g|| / sqrt(n)
  std::vector<int> fresh_;
  double a0_ = 0.0, loss_ = 0.0;
  VectorXd eta_, r_, W_, score_;    // r = w (y - mu), W the Hessian weights
  // Kept weighted Gram matrix of [1 D] (face) at the weights Wk_.
  std::vector<int> kept_, where_;
  MatrixXd K_;
  VectorXd Wk_;
  std::shared_ptr<CoxLoss> coxk_;          // the same for the partial likelihood

  void recompute() {
    eta_ = off_; eta_.array() += a0_;
    for (int g : act_) eta_.noalias() += block(g) * x_[g];
  }
  // H v / n for the Hessian H in the linear predictor.
  VectorXd weigh(const VectorXd& v) const {
    if (cox_) return cox_->apply_t(cox_->apply(v)) / n_;
    return (v.array() * (W_.array() / n_)).matrix();
  }

  // Starts lambda from the line through the last two solutions, over the
  // groups nonzero in both, when that lowers the objective.
  void extrapolate(double lambda, const VectorXd& b0, double da, double by) {
    if (!(by > 0.0) || !std::isfinite(by) || act_.empty()) return;
    by = std::min(by, 2.0);
    const double F = loss_ + penalty(lambda), a = a0_;
    const std::vector<int> act = act_;
    const VectorXd eta = eta_;
    std::vector<VectorXd> x(act.size());
    for (int b = 0; b < (int)act.size(); ++b) {
      const int g = act[b];
      x[b] = x_[g];
      VectorXd was(size(g));
      for (int t = 0; t < size(g); ++t) was(t) = b0(grp_[g][t]);
      if (was.squaredNorm() == 0.0) continue;
      VectorXd to = x[b] + by * (x[b] - was);
      if (to.dot(x[b]) <= 0.0) continue;
      if (alpha_ > 0.0) for (int t = 0; t < size(g); ++t) if (was(t) == 0.0 || to(t) * x[b](t) <= 0.0) to(t) = x[b](t);
      eta_.noalias() += block(g) * (to - x[b]);
      x_[g] = to;
    }
    a0_ += by * da; eta_.array() += by * da;
    const double L = loss(eta_);
    if (std::isfinite(L) && L + penalty(lambda) < F && derivatives()) return;
    a0_ = a; eta_ = eta;
    for (int b = 0; b < (int)act.size(); ++b) x_[act[b]] = x[b];
    derivatives();
  }

  int size(int g) const { return (int)grp_[g].size(); }
  ConstBlock block(int g) {
    const std::vector<int>& c = cols_[g];
    const int k = (int)c.size();
    bool adjacent = X_.outerStride() == n_;
    for (int t = 1; t < k && adjacent; ++t) adjacent = c[t] == c[0] + t;
    if (adjacent) return ConstBlock(X_.data() + (size_t)n_ * c[0], n_, k);
    if (gather_[g].cols() != k) {
      gather_[g].resize(n_, k);
      for (int t = 0; t < k; ++t) gather_[g].col(t) = X_.col(c[t]);
    }
    return ConstBlock(gather_[g].data(), n_, k);
  }
  static void decompose(const MatrixXd& A, GroupBlock& B) {
    const int k = (int)A.cols();
    MatrixXd H = MatrixXd::Zero(k, k);
    add_gram(H, A.transpose());
    Eigen::SelfAdjointEigenSolver<MatrixXd> es(H);
    B.size = k; B.e = es.eigenvalues().cwiseMax(0.0); B.Q = es.eigenvectors();
  }
  const GroupBlock& factor(int g) {
    if (!have_[g]) { decompose(block(g) / std::sqrt((double)n_), blk_[g]); have_[g] = 1; }
    return blk_[g];
  }

  double level(int g, double lambda) const { return (1.0 - alpha_) * lambda * v_(g); }
  static double soft(double v, double t) { return v > t ? v - t : (v < -t ? v + t : 0.0); }
  // Norm of the soft-thresholded score of group g.
  double excess(int g, double l1) const {
    double s = 0.0;
    for (int c : cols_[g]) { const double t = soft(score_(c), l1); s += t * t; }
    return std::sqrt(s);
  }

  double loss(const VectorXd& eta) const {
    if (cox_) return cox_->value(eta);
    double s = 0.0;
    if (code_ == fglm::FAM_GAUSSIAN_IDENTITY) s = 0.5 * (pw_.array() * (y_ - eta).array().square()).sum();
    else if (code_ == fglm::FAM_BINOMIAL_LOGIT)
      s = (pw_.array() * (eta.array().max(0.0) + (1.0 + (-eta.array().abs()).exp()).log() - y_.array() * eta.array())).sum();
    else if (code_ == fglm::FAM_POISSON_LOG) s = (pw_.array() * (eta.array().exp() - y_.array() * eta.array())).sum();
    else s = (pw_.array() * (y_.array() * (-eta.array()).exp() + eta.array())).sum();
    return s / n_;
  }
  double deviance() const {
    fglm::FamilyParams params;
    const Eigen::ArrayXd e = eta_.array();
    Eigen::ArrayXd m(n_);
    fglm::linkinv(code_, params, e, m);
    return fglm::dev_sum(code_, params, y_.array(), m, e, pw_.array());
  }
  bool derivatives() {
    if (cox_) {
      CoxEval ev;
      if (!cox_->eval(eta_, ev) || !cox_->refresh_curvature(eta_)) return false;
      r_ = -(double)n_ * ev.grad;
      W_ = cox_->h();
      loss_ = ev.value;
      return r_.allFinite() && W_.allFinite() && std::isfinite(loss_) && W_.sum() > 0.0;
    }
    if (code_ == fglm::FAM_GAUSSIAN_IDENTITY) {
      r_ = pw_.array() * (y_ - eta_).array();
      W_ = pw_;
    } else if (code_ == fglm::FAM_BINOMIAL_LOGIT) {
      const Eigen::ArrayXd m = 1.0 / (1.0 + (-eta_.array()).exp());
      r_ = pw_.array() * (y_.array() - m);
      W_ = pw_.array() * (m * (1.0 - m)).max(1e-12);
    } else if (code_ == fglm::FAM_POISSON_LOG) {
      const Eigen::ArrayXd m = eta_.array().exp();
      r_ = pw_.array() * (y_.array() - m);
      W_ = pw_.array() * m;
    } else {
      const Eigen::ArrayXd m = y_.array() * (-eta_.array()).exp();
      r_ = pw_.array() * (m - 1.0);
      W_ = pw_.array() * m;
    }
    loss_ = loss(eta_);
    return r_.allFinite() && W_.allFinite() && std::isfinite(loss_) && W_.sum() > 0.0;
  }
  void intercept() {
    if (one_ == 0.0) return;
    for (int it = 0; it < 50; ++it) {
      const double d = r_.sum() / W_.sum();
      a0_ += d; eta_.array() += d;
      derivatives();
      if (std::abs(d) < 1e-12 * (1.0 + std::abs(a0_))) break;
    }
  }
  double penalty(double lambda) const {
    double s = 0.0;
    if (mcp_) {
      for (int g : act_) s += group_mcp_value(x_[g].norm(), level(g, lambda), gamma_);
      return s;
    }
    for (int g : act_) {
      s += (1.0 - alpha_) * v_(g) * x_[g].norm();
      if (alpha_ > 0.0) s += alpha_ * x_[g].lpNorm<1>();
    }
    return lambda * s;
  }
  void see() {
    if (seen_.size() == n_) moved_ += (r_ - seen_).norm() / std::sqrt((double)n_);
    seen_ = r_;
  }
  void all_scores() {
    ++checks;
    score_.noalias() = X_.transpose() * seen_ / n_;
    at_.assign(G_, moved_);
  }
  static bool consecutive(const std::vector<int>& c) {
    for (size_t t = 1; t < c.size(); ++t) if (c[t] != c[0] + (int)t) return false;
    return true;
  }
  // Scores at the residual seen_, where they can matter at lambda. The score
  // of a group changes by at most ||A_g|| ||change of r|| / n, so a group
  // whose last score plus this bound stays below its level is zero there and
  // is not updated. `in` marks groups that are updated in any case.
  void scores(double lambda, const std::vector<char>* in) {
    if (reach_.empty()) { reach_.assign(G_, -1.0); fresh_.assign(G_, 0); }
    std::vector<int> todo;
    size_t width = 0;
    const size_t most = X_.cols() / 2;
    for (int g = 0; g < G_ && width <= most; ++g) {
      const double gone = moved_ - at_[g];
      if (gone == 0.0) continue;
      if (!(in && (*in)[g])) {
        if (reach_[g] < 0.0) {
          double q = 0.0;
          for (int c : cols_[g]) q += X_.col(c).squaredNorm();
          reach_[g] = std::sqrt(q / n_);
        }
        if (excess(g, alpha_ * lambda) + (1.0 + 1e-12) * reach_[g] * gone < level(g, lambda)) continue;
      }
      todo.push_back(g); width += cols_[g].size();
    }
    if (width > most) { all_scores(); return; }
    for (int g : todo) {
      const std::vector<int>& c = cols_[g];
      const int k = (int)c.size();
      if (k > 1 && consecutive(c)) score_.segment(c[0], k).noalias() = X_.middleCols(c[0], k).transpose() * seen_ / n_;
      else for (int t = 0; t < k; ++t) score_(c[t]) = X_.col(c[t]).dot(seen_) / n_;
      at_[g] = moved_;
      if (++fresh_[g] == 2 && k > 1) reach_[g] = std::sqrt(factor(g).e.maxCoeff());
    }
  }
  // Relative stationarity residual with the scores at hand.
  double residual(double lambda) const {
    double top = one_ * std::abs(r_.sum()) / n_, big = std::abs(a0_);
    std::vector<char> on(G_, 0);
    for (int g : act_) {
      on[g] = 1;
      const int k = size(g);
      VectorXd u(k);
      for (int t = 0; t < k; ++t) u(t) = soft(x_[g](t) + score_(cols_[g][t]), alpha_ * lambda);
      const double s = u.norm(), mu = level(g, lambda);
      if (mcp_) {
        const double eta = gamma_ > 1.0 ? 1.0 : 0.5 * gamma_;
        const VectorXd v = x_[g] + eta * (u - x_[g]);
        top = std::max(top, (x_[g] - GroupMcpRule::prox(v, mu, gamma_, eta)).cwiseAbs().maxCoeff() / eta);
        big = std::max(big, x_[g].cwiseAbs().maxCoeff());
        continue;
      }
      const double f = s > mu ? 1.0 - mu / s : 0.0;
      top = std::max(top, (x_[g] - f * u).cwiseAbs().maxCoeff());
      big = std::max(big, x_[g].cwiseAbs().maxCoeff());
    }
    for (int g = 0; g < G_; ++g) if (!on[g]) top = std::max(top, excess(g, alpha_ * lambda) - level(g, lambda));
    return top / (1.0 + big);
  }

  static double shrunk(const VectorXd& c, double l1) {
    if (l1 == 0.0) return c.norm();
    double s = 0.0;
    for (int t = 0; t < c.size(); ++t) { const double q = soft(c(t), l1); s += q * q; }
    return std::sqrt(s);
  }
  // Proximal gradient steps for one block with the lasso term.
  static VectorXd sparse_block(const GroupBlock& B, const VectorXd& c, double l1, double mu, VectorXd u) {
    const int k = (int)c.size();
    if (k == 1) { u(0) = soft(c(0), l1 + mu) / B.e(0); return u; }
    const double L = B.e.maxCoeff();
    for (int it = 0; it < 5; ++it) {
      VectorXd w = u + (c - B.Q * B.e.cwiseProduct(B.Q.transpose() * u)) / L;
      for (int t = 0; t < k; ++t) w(t) = soft(w(t), l1 / L);
      const double s = w.norm();
      w *= s * L > mu ? 1.0 - mu / (s * L) : 0.0;
      const double move = (w - u).cwiseAbs().maxCoeff();
      u = w;
      if (move <= 1e-3 * u.cwiseAbs().maxCoeff()) break;
    }
    return u;
  }

  // Block descent on the quadratic model over the groups E, then a line
  // search on the objective. Returns whether the nonzero groups changed.
  bool descend(double lambda, const std::vector<int>& E, int round, double goal) {
    // Rounds after the first few run the descent longer and more accurately:
    // with more nonzero groups than rows the Newton system is singular.
    // For the partial likelihood with the MCP the Newton steps do that: near
    // saturation the descent needs thousands of sweeps.
    const int most = round < 3 || (cox_ && mcp_) ? 40 : std::min(4000, 40 << std::min(round - 2, 7));
    const double small = round < 3 ? 1e-3 : 1e-3 * std::pow(0.5, round - 2);
    const double top = W_.maxCoeff(), sw = W_.sum(), F0 = loss_ + penalty(lambda);
    VectorXd R = r_, d = VectorXd::Zero(n_), step(n_);
    std::vector<VectorXd> xn(E.size());
    for (size_t e = 0; e < E.size(); ++e) xn[e] = x_[E[e]];
    double da = 0.0;
    const double l1 = alpha_ * lambda;
    const std::vector<int> was = act_;
    // Weights that differ much make max(W) a poor bound; a group visited
    // often then gets the Hessian at the current weights.
    const bool uneven = top * n_ > 2.0 * sw;
    const bool model = mcp_ && W_.minCoeff() < top;       // MCP blocks need the Hessian itself
    std::vector<int> visits(uneven ? E.size() : 0, 0);
    std::vector<GroupBlock> own(uneven || model ? E.size() : 0);
    // With squared error loss the quadratic model is the objective, so the
    // descent can finish the point. It does when the sweeps that its rate of
    // convergence predicts cost less than a Newton step.
    const bool exactly = code_ == fglm::FAM_GAUSSIAN_IDENTITY && !mcp_;
    double before = 0.0;
    for (int s = 0; s < (exactly ? std::max(most, 400) : most); ++s) {
      ++sweeps; diag_work(Work::cd_sweeps);
      bool changed = false;
      double move = 0.0, size1 = 0.0;
      for (size_t e = 0; e < E.size(); ++e) {
        const int g = E[e];
        const ConstBlock A = block(g);
        const double mu = level(g, lambda);
        VectorXd c = A.transpose() * R / n_;
        const bool zero = xn[e].squaredNorm() == 0.0;
        if (zero && shrunk(c, l1) <= mu) continue;
        const bool exact = model || (uneven && ++visits[e] > 2);
        if (exact && own[e].size == 0) decompose((W_ / n_).cwiseSqrt().asDiagonal() * A, own[e]);
        const GroupBlock& B = exact ? own[e] : factor(g);
        const double scale = exact ? 1.0 : top;
        VectorXd u;
        c /= scale;
        if (!zero) c.noalias() += B.Q * B.e.cwiseProduct(B.Q.transpose() * xn[e]);
        if (mcp_) {
          u = group_mcp_block_solve(B, c, mu / scale, gamma_ * scale, xn[e]);
          if (u.size() != c.size()) u = VectorXd::Zero(c.size());
        } else if (shrunk(c, l1 / scale) * scale <= mu) u = VectorXd::Zero(c.size());
        else if (l1 > 0.0) u = sparse_block(B, c, l1 / scale, mu / scale, xn[e]);
        else { u = group_block_solve(B, c, mu / scale); if (u.size() != c.size()) u = VectorXd::Zero(c.size()); }
        const VectorXd dx = u - xn[e];
        const double m = dx.cwiseAbs().maxCoeff();
        if (m == 0.0) continue;
        if (zero != (u.squaredNorm() == 0.0)) changed = true;
        else if (l1 > 0.0) for (int t = 0; t < u.size() && !changed; ++t) changed = (u(t) == 0.0) != (xn[e](t) == 0.0);
        step.noalias() = A * dx;
        d += step; R.array() -= W_.array() * step.array();
        move = std::max(move, m); size1 = std::max(size1, u.cwiseAbs().maxCoeff());
        xn[e] = u;
      }
      // The partial likelihood does not change with a shift of the predictor.
      const double a = (cox_ ? 1.0 : one_) * R.sum() / sw;
      da += one_ * a; d.array() += a; R.array() -= a * W_.array();
      if (exactly) {
        if (move <= 0.1 * goal) break;
        const double rate = before > 0.0 ? move / before : 1.0;
        before = move;
        if (!changed && s >= 2) {
          double k = 0.0;
          for (size_t e = 0; e < E.size(); ++e) if (xn[e].squaredNorm() > 0.0) k += (double)xn[e].size();
          const double newton = std::min((double)n_ * n_ * (n_ / 3.0 + 0.3 * k), k * k * (k / 3.0 + 0.3 * n_));
          const double left = rate < 1.0 ? std::log(0.1 * goal / move) / std::log(rate) : 1e9;
          // An operation of the descent takes about four times as long as one
          // inside the matrix products of a Newton step.
          if (left * 2.0 * n_ * k * 4.0 > newton) break;
          // A joint step with matrix products often costs only a few
          // sweeps. Switch sooner once the active set has settled.
          if (left > 8.0 && !pcg_skip_ && try_pcg(k)) break;
        }
        continue;
      }
      if (move <= small * size1 || (round < 3 && !changed && s >= 2)) break;
    }
    double t = 1.0;
    std::vector<VectorXd> x0(E.size());
    for (size_t e = 0; e < E.size(); ++e) x0[e] = x_[E[e]];
    const VectorXd eta0 = eta_;
    for (int h = 0; h < 30; ++h, t *= 0.5) {
      eta_ = eta0 + t * d;
      act_.clear();
      for (size_t e = 0; e < E.size(); ++e) {
        x_[E[e]] = t == 1.0 ? xn[e] : VectorXd(x0[e] + t * (xn[e] - x0[e]));
        if (x_[E[e]].squaredNorm() > 0.0) act_.push_back(E[e]);
      }
      const double L = loss(eta_);
      if (std::isfinite(L) && L + penalty(lambda) <= F0 + 1e-14 * (1.0 + std::abs(F0))) {
        a0_ += t * da;
        derivatives();
        return act_ != was;
      }
    }
    eta_ = eta0; act_.clear();
    for (size_t e = 0; e < E.size(); ++e) { x_[E[e]] = x0[e]; if (x0[e].squaredNorm() > 0.0) act_.push_back(E[e]); }
    return false;
  }

  // The nonzero groups; with a lasso term only their nonzero coefficients. D
  // holds the distinct columns of the design among them; copy(c) is the
  // column of D that coefficient c multiplies.
  struct Face {
    std::vector<int> at, sz, copy, ids;   // of each group: first coefficient, their number
    std::vector<int> pos;                 // position of each coefficient in its group
    int k = 0;
    VectorXd norm;
    VectorXd slope, along, across;        // P'(r), and the curvature along b_g and across it
    MatrixXd D;
  };
  void curvature(Face& f, double lambda, bool convex) const {
    const int m = (int)act_.size();
    f.slope.resize(m); f.along.setZero(m); f.across.resize(m);
    for (int b = 0; b < m; ++b) {
      const double mu = level(act_[b], lambda), r = f.norm(b);
      f.slope(b) = mcp_ ? std::max(mu - r / gamma_, 0.0) : mu;
      if (mcp_ && r < gamma_ * mu && !convex) f.along(b) = -1.0 / gamma_;
      f.across(b) = f.slope(b) / r;
    }
  }
  Face face() {
    Face f;
    const int m = (int)act_.size();
    f.at.resize(m); f.sz.resize(m); f.norm.resize(m);
    if ((int)where_.size() != X_.cols()) where_.assign(X_.cols(), -1);
    for (int b = 0; b < m; ++b) {
      const VectorXd& x = x_[act_[b]];
      f.at[b] = f.k; f.norm(b) = x.norm();
      for (int t = 0; t < x.size(); ++t) {
        if (alpha_ > 0.0 && x(t) == 0.0) continue;
        const int c = cols_[act_[b]][t];
        f.pos.push_back(t);
        if (where_[c] < 0) { where_[c] = (int)f.ids.size(); f.ids.push_back(c); }
        f.copy.push_back(where_[c]);
      }
      f.k = (int)f.pos.size(); f.sz[b] = f.k - f.at[b];
    }
    f.D.resize(n_, f.ids.size());
    for (int c = 0; c < (int)f.ids.size(); ++c) { f.D.col(c) = X_.col(f.ids[c]); where_[f.ids[c]] = -1; }
    return f;
  }
  VectorXd part(const Face& f, int b) const {
    VectorXd v(f.sz[b]);
    for (int t = 0; t < f.sz[b]; ++t) v(t) = x_[act_[b]](f.pos[f.at[b] + t]);
    return v;
  }
  template <typename V> VectorXd product(const Face& f, const V& q) const {
    // face() puts columns in order of first occurrence. With no repeats
    // f.copy is the identity, including for interleaved groups.
    if (f.k == f.D.cols()) return f.D * q;
    VectorXd s = VectorXd::Zero(f.ids.size());
    for (int c = 0; c < f.k; ++c) s(f.copy[c]) += q(c);
    return f.D * s;
  }
  VectorXd tproduct(const Face& f, const VectorXd& r) const {
    if (f.k == f.D.cols()) return f.D.transpose() * r;
    const VectorXd s = f.D.transpose() * r;
    VectorXd q(f.k);
    for (int c = 0; c < f.k; ++c) q(c) = s(f.copy[c]);
    return q;
  }

  // Lower triangle of A_g A_g' by columns, in single precision.
  const std::vector<float>& outer(int g) {
    std::vector<float>& K = outer_[g];
    if (K.empty()) {
      const ConstBlock A = block(g);
      MatrixXd F = MatrixXd::Zero(n_, n_);
      add_gram(F, A);
      K.resize((size_t)n_ * (n_ + 1) / 2);
      float* k = K.data();
      for (int j = 0; j < n_; ++j) for (int i = j; i < n_; ++i) *k++ = (float)F(i, j);
      stored_ += (double)K.size();
    }
    return K;
  }

  // Solver for the Newton system with the tangential coordinates eliminated,
  // the preconditioner of the conjugate gradients. Single precision (T) is
  // enough unless the system is badly conditioned.
  template <typename T>
  struct Reduced {
    Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> M, Q, C;
    Eigen::Matrix<T, Eigen::Dynamic, 1> s;
    std::shared_ptr<CoxLoss> cox;   // its B / sqrt(n) takes the place of diag(s)
    MatrixXd U;            // A_b u_b
    VectorXd curv;
    std::vector<VectorXd> u;
    std::vector<int> at;   // first column of each group in Q
    std::vector<char> open;   // no curvature across b_g: all coefficients stay in Q
  };
  template <typename T>
  bool reduce(const Face& f, double lambda, Reduced<T>& R) {
    constexpr bool single = std::is_same<T, float>::value;
    using Mat = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>;
    const T ridge = single ? T(1e-6) : T(1e-14);
    const int m = (int)act_.size();
    R.s = (W_ / n_).cwiseSqrt().template cast<T>();
    if (cox_) R.cox = std::make_shared<CoxLoss>(*cox_);
    R.U.resize(n_, m); R.curv.resize(m); R.u.resize(m); R.at.resize(m); R.open.assign(m, 0);
    int wide = 1;
    for (int b = 0; b < m; ++b) {
      R.open[b] = f.sz[b] > 1 && !(f.across(b) > 1e-7);
      R.at[b] = wide; wide += R.open[b] ? f.sz[b] : 1;
    }
    for (int b = 0; b < m; ++b) {
      R.u[b] = part(f, b) / f.norm(b);
      R.curv(b) = f.across(b);
      if (alpha_ == 0.0) R.U.col(b).noalias() = block(act_[b]) * R.u[b];
      else {
        R.U.col(b).setZero();
        for (int t = 0; t < f.sz[b]; ++t) R.U.col(b) += R.u[b](t) * f.D.col(f.copy[f.at[b] + t]);
      }
    }
    R.M.setZero(n_, n_);
    std::vector<int> direct;
    std::vector<const float*> from;
    std::vector<float> by;
    int cols = 0;
    for (int b = 0; b < m; ++b) {
      const int g = act_[b], k = f.sz[b];
      if (k == 1 || R.open[b]) continue;
      const bool keep = !single || alpha_ > 0.0 ? false : !outer_[g].empty() || (k >= 4 && stored_ + 0.5 * n_ * (n_ + 1.0) <= 4e7);
      if (keep) { from.push_back(outer(g).data()); by.push_back((float)(1.0 / R.curv(b))); }
      else { direct.push_back(b); cols += k; }
    }
    if constexpr (single) if (!from.empty()) {
      size_t at = 0;
      const int q = (int)from.size();
      for (int j = 0; j < n_; ++j) {
        const int len = n_ - j;
        Eigen::Map<Eigen::ArrayXf> to(R.M.data() + (size_t)n_ * j + j, len);
        using In = Eigen::Map<const Eigen::ArrayXf>;
        int b = 0;
        for (; b + 4 <= q; b += 4)
          to += by[b] * In(from[b] + at, len) + by[b + 1] * In(from[b + 1] + at, len) +
                by[b + 2] * In(from[b + 2] + at, len) + by[b + 3] * In(from[b + 3] + at, len);
        for (; b < q; ++b) to += by[b] * In(from[b] + at, len);
        at += len;
      }
    }
    if (cols) {
      Mat Z(n_, cols);
      int c = 0;
      for (int b : direct) {
        const double by = 1.0 / std::sqrt(R.curv(b));
        for (int t = 0; t < f.sz[b]; ++t) Z.col(c++) = (by * f.D.col(f.copy[f.at[b] + t])).template cast<T>();
      }
      add_gram(R.M, Z);
    }
    Mat V(n_, m);
    int c = 0;
    for (int b = 0; b < m; ++b) if (f.sz[b] > 1 && !R.open[b]) V.col(c++) = (R.U.col(b) / std::sqrt(R.curv(b))).template cast<T>();
    if (c) add_gram(R.M, V.leftCols(c), T(-1));
    if (cox_) {
      MatrixXd K = R.M.template cast<double>(), BK(n_, n_);
      K.template triangularView<Eigen::StrictlyUpper>() = K.transpose();
      cox_->weighted_design(K, BK, true);
      K = BK.transpose();
      cox_->weighted_design(K, BK, true);
      R.M = BK.template cast<T>();
    } else
      for (int j = 0; j < n_; ++j) R.M.col(j).tail(n_ - j).array() *= R.s(j) * R.s.tail(n_ - j).array();
    R.M.diagonal().array() += T(1) + ridge * R.M.diagonal().maxCoeff();
    ++factors;
    if (!factorize(R.M)) return false;
    R.Q.resize(n_, wide);
    R.Q.col(0) = T(one_) * R.s;
    if (cox_) {
      MatrixXd V(n_, wide), BV(n_, wide);
      V.col(0).setZero();
      for (int b = 0; b < m; ++b) {
        if (!R.open[b]) V.col(R.at[b]) = R.U.col(b);
        else for (int t = 0; t < f.sz[b]; ++t) V.col(R.at[b] + t) = f.D.col(f.copy[f.at[b] + t]);
      }
      cox_->weighted_design(V, BV, true);
      R.Q = BV.template cast<T>();
    } else for (int b = 0; b < m; ++b) {
      if (!R.open[b]) R.Q.col(R.at[b]) = R.s.cwiseProduct(R.U.col(b).template cast<T>());
      else for (int t = 0; t < f.sz[b]; ++t)
        R.Q.col(R.at[b] + t) = R.s.cwiseProduct(f.D.col(f.copy[f.at[b] + t]).template cast<T>());
    }
    R.M.template triangularView<Eigen::Lower>().solveInPlace(R.Q);
    R.C.setZero(wide, wide);
    add_gram(R.C, R.Q.transpose());
    R.C.diagonal().array() += ridge * R.C.diagonal().maxCoeff();
    for (int b = 0; b < m; ++b) if (!R.open[b]) R.C(R.at[b], R.at[b]) += T(f.along(b));
    return factorize(R.C);
  }
  template <typename Mat>
  static bool factorize(Mat& M) {
    Eigen::LLT<Eigen::Ref<Mat>> l(M);
    return l.info() == Eigen::Success;
  }
  template <typename T>
  VectorXd apply(const Face& f, const Reduced<T>& R, const VectorXd& h) const {
    const int m = (int)act_.size();
    VectorXd fv = VectorXd::Zero(f.k), rhs(R.Q.cols());
    rhs(0) = h(0);
    for (int b = 0; b < m; ++b) {
      const auto hb = h.segment(f.at[b] + 1, R.u[b].size());
      if (R.open[b]) { rhs.segment(R.at[b], hb.size()) = hb; continue; }
      const double c = R.u[b].dot(hb);
      rhs(R.at[b]) = c;
      if (hb.size() > 1) fv.segment(f.at[b], hb.size()) = (hb - c * R.u[b]) / R.curv(b);
    }
    Eigen::Matrix<T, Eigen::Dynamic, 1> e;
    if (R.cox) e = (R.cox->apply(product(f, fv)) / std::sqrt((double)n_)).template cast<T>();
    else e = R.s.cwiseProduct(product(f, fv).template cast<T>());
    R.M.template triangularView<Eigen::Lower>().solveInPlace(e);
    Eigen::Matrix<T, Eigen::Dynamic, 1> z = rhs.template cast<T>() - R.Q.transpose() * e;
    R.C.template triangularView<Eigen::Lower>().solveInPlace(z);
    R.C.template triangularView<Eigen::Lower>().transpose().solveInPlace(z);
    e.noalias() += R.Q * z;
    R.M.template triangularView<Eigen::Lower>().transpose().solveInPlace(e);
    const VectorXd w = tproduct(f, R.cox ? VectorXd(R.cox->apply_t(e.template cast<double>()) / std::sqrt((double)n_))
                                         : VectorXd(R.s.cwiseProduct(e).template cast<double>()));
    VectorXd d(f.k + 1);
    d(0) = z(0);
    for (int b = 0; b < m; ++b) {
      const VectorXd& u = R.u[b];
      if (R.open[b]) { d.segment(f.at[b] + 1, u.size()) = z.segment(R.at[b], u.size()).template cast<double>(); continue; }
      if (u.size() == 1) { d(f.at[b] + 1) = (double)z(R.at[b]) * u(0); continue; }
      VectorXd t = h.segment(f.at[b] + 1, u.size()) - w.segment(f.at[b], u.size());
      t -= u.dot(t) * u;
      d.segment(f.at[b] + 1, u.size()) = (double)z(R.at[b]) * u + t / R.curv(b);
    }
    return d;
  }

  // The Newton matrix times q.
  void multiply(const Face& f, double lambda, const VectorXd& q, VectorXd& out) const {
    VectorXd e = product(f, q.tail(f.k));
    e.array() += one_ * q(0);
    e = weigh(e);
    out.resize(f.k + 1);
    out(0) = one_ * e.sum();
    out.tail(f.k) = tproduct(f, e);
    for (int b = 0; b < (int)act_.size(); ++b) {
      VectorXd subset;
      const VectorXd& x = f.sz[b] == size(act_[b]) ? x_[act_[b]] : (subset = part(f, b));
      const double c = f.across(b);
      const auto qb = q.segment(f.at[b] + 1, x.size());
      out.segment(f.at[b] + 1, x.size()) += c * qb + ((f.along(b) - c) * x.dot(qb) / (f.norm(b) * f.norm(b))) * x;
    }
  }
  // Conjugate gradients to the relative residual rel. Return false on
  // loss of positive curvature or exhaustion of the iteration budget.
  template <typename Solve>
  bool conjugate(const Face& f, const VectorXd& g, double lambda, double rel, int most, const Solve& pre, VectorXd& x) {
    VectorXd r = g, z = pre(r), q = z, Hq;
    x = VectorXd::Zero(g.size());
    double rz = r.dot(z);
    const double goal = rel * g.norm();
    for (int it = 0; it < most; ++it) {
      ++cg; diag_work(Work::cg_iterations);
      multiply(f, lambda, q, Hq);
      const double c = q.dot(Hq);
      if (!(c > 0.0) || !(rz > 0.0)) return false;
      x += (rz / c) * q; r -= (rz / c) * Hq;
      if (r.norm() <= goal) return true;
      z = pre(r);
      const double rz1 = r.dot(z);
      q = z + (rz1 / rz) * q; rz = rz1;
    }
    return false;
  }

  // Conjugate gradients for a problem restricted to nonzero groups
  // (Curtis, Dai and Robinson, 2022, Algorithm 2 and Section 5). When observations
  // greatly outnumber active coefficients, multiplying by the design
  // at every iteration usually costs more than factoring.
  static bool pcg_enabled() {
    const char* e = std::getenv("SPARSENAL_GROUP_PCG");
    return !(e && e[0] == '0');
  }
  const bool pcg_ = pcg_enabled();
  int pcg_skip_ = 0, long_solves_ = 0;
  bool try_pcg(double k) const {
    // The partial likelihood requires two additional risk set passes
    // per product. Use the row factorization sooner for this loss.
    return pcg_ && !mcp_ && k >= 128 && n_ >= 128 && n_ <= 6.0 * k &&
           (long_solves_ < 2 || n_ <= 2.0 * k) &&
           (!cox_ || k < 2.0 * n_);
  }

  // A shared factor can give each group a large eigenvalue when the
  // full design has only one such direction. Estimate the mean squared
  // cosine across groups using at most eleven pairs of columns.
  static bool use_blocks(const Face& f) {
    const int m = (int)f.at.size(), s = std::min(12, m);
    double sum = 0.0;
    for (int i = 1; i < s; ++i) {
      const auto a = f.D.col(f.copy[f.at[(size_t)(i - 1) * m / s]]);
      const auto b = f.D.col(f.copy[f.at[(size_t)i * m / s]]);
      const double norms = a.squaredNorm() * b.squaredNorm();
      if (!(norms > 0.0) || !std::isfinite(norms)) return false;
      const double d = a.dot(b);
      sum += d * d / norms;
    }
    return sum < 0.04 * (s - 1);
  }

  // For nearly repeated groups, the weak curvature of a contrast
  // between the groups is absent from either diagonal block alone.
  // Use one block of the Jacobi preconditioner for both groups. Their
  // coefficients and penalty terms remain separate in every calculation.
  bool checked_pairs_ = false;
  std::vector<int> mate_;
  std::vector<MatrixXd> pair_gram_;

  void find_pairs() {
    checked_pairs_ = true;
    const char* e = std::getenv("SPARSENAL_GROUP_PAIR");
    if ((e && e[0] == '0') || alpha_ != 0.0 || P_ != X_.cols() ||
        G_ < 4 || G_ > 600 || P_ > 12000) return;
    // Compare the row sums of squares after normalizing each column
    // on the same sample. Changing signs or permuting the columns leaves
    // these sums unchanged. This heuristic only chooses a preconditioner.
    const int rows = 96;  // try_pcg requires n >= 128
    MatrixXd profile = MatrixXd::Zero(rows, G_);
    VectorXd v(rows);
    for (int g = 0; g < G_; ++g) {
      if (size(g) < 2 || size(g) > 24) continue;
      auto a = profile.col(g);
      for (int j : cols_[g]) {
        for (int i = 0; i < rows; ++i) v(i) = X_((Eigen::Index)i * n_ / rows, j);
        const double ss = v.squaredNorm();
        if (ss > 0.0 && std::isfinite(ss)) a.array() += v.array().square() / ss;
      }
      a.array() -= a.mean();
      a.normalize();
    }
    int count = 0;
    std::vector<int> mate(G_, -1);
    for (int g = 0; g < G_; ++g) {
      if (mate[g] >= 0 || size(g) < 2 || size(g) > 24) continue;
      double best = 0.0, second = 0.0;
      int h = -1;
      for (int j = g + 1; j < G_; ++j) {
        if (mate[j] >= 0 || size(j) != size(g)) continue;
        const double r = profile.col(g).dot(profile.col(j));
        if (r > best) { second = best; best = r; h = j; }
        else second = std::max(second, r);
      }
      // Skip indistinguishable profiles and ambiguous matches.
      if (h < 0 || best < 0.8 || best >= 1.0 - 1e-8 || best - second < 0.025) continue;
      mate[g] = h;
      mate[h] = g;
      ++count;
    }
    if (8 * count >= G_) {
      mate_.swap(mate);
      pair_gram_.resize(G_);
    }
  }

  // Form the two group block using all rows and the current penalty
  // curvature. A small diagonal addition makes the preconditioner
  // invertible when the columns are dependent. If the factorization
  // fails, the two individual blocks are still available.
  void pair_blocks(const Face& f, double w, const VectorXd& u,
                   std::vector<MatrixXd>& inv, std::vector<int>& link) {
    const int m = (int)act_.size();
    std::vector<int> slot(G_, -1);
    for (int b = 0; b < m; ++b) slot[act_[b]] = b;
    for (int b = 0; b < m; ++b) {
      const int g = act_[b], h = mate_[g];
      if (h < 0 || slot[h] <= b) continue;
      const int j = slot[h], d = f.sz[b];
      MatrixXd& H = pair_gram_[g];
      if (!H.size()) {
        const int i = f.at[b], k = f.at[j];
        H.resize(2 * d, 2 * d);
        for (int a = 0; a < 2 * d; ++a) {
          const auto x = f.D.col(f.copy[a < d ? i + a : k + a - d]);
          for (int t = 0; t <= a; ++t) {
            const auto y = f.D.col(f.copy[t < d ? i + t : k + t - d]);
            H(a, t) = H(t, a) = x.dot(y) / n_;
          }
        }
      }
      MatrixXd M = w * H;
      M.diagonal().array() += 1e-8 * M.diagonal().maxCoeff();
      for (int l = 0; l < 2; ++l) {
        const int a = l ? j : b;
        const auto v = u.segment(f.at[a], d);
        auto T = M.block(l * d, l * d, d, d);
        T.diagonal().array() += f.across(a);
        T.noalias() -= f.across(a) * (v * v.transpose());
      }
      if (!M.allFinite()) continue;
      Eigen::LLT<Eigen::Ref<MatrixXd>> llt(M);
      if (llt.info() != Eigen::Success) continue;
      MatrixXd P = llt.solve(MatrixXd::Identity(2 * d, 2 * d));
      if (!P.allFinite()) continue;
      inv[b].swap(P);
      link[b] = j;
      link[j] = b;
    }
  }

  // Block Jacobi preconditioning (Barrett et al., 1994, Section 3.2.1).
  // With loss curvature h I and penalty curvature c(I - vv'), divide by
  // h along the unit vector v and by h + c in orthogonal directions.
  bool iterative(const Face& f, const VectorXd& g, double lambda, double rel, VectorXd& x) {
    if (!try_pcg(f.k)) return false;
    if (pcg_skip_) { --pcg_skip_; return false; }
    const int m = (int)act_.size();
    const bool full = use_blocks(f);
    const double w = W_.mean();
    if (!(w > 0.0) || !std::isfinite(w)) return false;
    VectorXd h(m), scale(m), u(f.k);
    std::vector<MatrixXd> inv(m);
    for (int b = 0; b < m; ++b) {
      const int at = f.at[b], d = f.sz[b];
      const GroupBlock& B = factor(act_[b]);
      const double t = B.e.mean(), c = f.across(b);
      h(b) = w * t;
      if (!(h(b) > 0.0 && c >= 0.0) || !std::isfinite(h(b) + c)) return false;
      scale(b) = 1.0 / (h(b) + c);
      auto v = u.segment(at, d);
      v = part(f, b) / f.norm(b);
      if (full && d > 1 && d == B.e.size() && d <= 64 && B.e.maxCoeff() > 1.5 * t) {
        // In a correlated group use its Gram matrix instead of h I.
        // Invert the rank one downdate in the eigenbasis already used
        // for descent. The floor affects only the preconditioner. Compute
        // 1 - c v' D^{-1} v as a positive sum, D = Q diag(a + c) Q'.
        const VectorXd a = w * B.e.cwiseMax(1e-8 * t);
        if (!(a.minCoeff() > 0.0)) return false;
        const VectorXd z = (a.array() + c).inverse();
        const VectorXd q = B.Q.transpose() * v;
        const double den = (q.array().square() * a.array() * z.array()).sum();
        if (!(den > 0.0)) return false;
        const VectorXd y = B.Q * z.cwiseProduct(q);
        inv[b].noalias() = (B.Q * z.asDiagonal()) * B.Q.transpose();
        inv[b].noalias() += (c / den) * (y * y.transpose());
      }
    }
    if (!checked_pairs_) find_pairs();
    std::vector<int> link(m, -1);
    if (!mate_.empty()) pair_blocks(f, w, u, inv, link);
    const auto pre = [&](const VectorXd& r) {
      VectorXd z(f.k + 1);
      z(0) = r(0) / w;
      for (int b = 0; b < m; ++b) {
        const int at = f.at[b], d = f.sz[b];
        auto out = z.segment(at + 1, d);
        const auto t = r.segment(at + 1, d);
        const int j = link[b];
        if (j >= 0) {
          if (j < b) continue;  // both parts were filled together
          const int k = f.at[j] + 1;
          const auto a = r.segment(k, d);
          auto other = z.segment(k, d);
          out.noalias() = inv[b].topLeftCorner(d, d) * t;
          out.noalias() += inv[b].topRightCorner(d, d) * a;
          other.noalias() = inv[b].bottomLeftCorner(d, d) * t;
          other.noalias() += inv[b].bottomRightCorner(d, d) * a;
        } else if (inv[b].size()) out.noalias() = inv[b] * t;
        else {
          const auto v = u.segment(at, d);
          out = scale(b) * t + ((1.0 / h(b) - scale(b)) * v.dot(t)) * v;
        }
      }
      return z;
    };
    // A product costs order n k. The cost of forming the smaller Gram
    // matrix grows by another factor of min(n, k). Limit the number of
    // products accordingly. The cutoffs govern work, never accuracy.
    const int cap = std::min(100, std::max(18, std::min(f.k, n_) / 12));
    const int before = cg;
    if (conjugate(f, g, lambda, rel, cap, pre, x) && x.allFinite() && x.dot(g) > 0.0) {
      VectorXd Hx;
      multiply(f, lambda, x, Hx);
      if (Hx.allFinite() && (Hx - g).norm() <= rel * g.norm()) {
        // With many rows per active coefficient the cost of repeated
        // products can exceed that of reusing the weighted Gram matrix.
        // After two long solves, factor until the active set grows.
        if (n_ > 2.0 * f.k) long_solves_ = cg - before > 12 ? long_solves_ + 1 : 0;
        return true;
      }
    }
    // Nearby systems usually share the same ill conditioning. Give
    // the factored solver time to reuse its work before trying again.
    pcg_skip_ = 64;
    return false;
  }

  // Brings the kept Gram matrix to the current columns; true when it was
  // formed at the current weights.
  bool gram(const Face& f, bool fresh) {
    const int kd = (int)f.ids.size();
    const bool have = !fresh && Wk_.size() == n_;
    const bool fixed = code_ == fglm::FAM_GAUSSIAN_IDENTITY;   // constant weights
    if (have && kept_ == f.ids) return fixed;
    std::vector<int> from(kd, -1), add;
    if (have) {
      for (int c = 0; c < (int)kept_.size(); ++c) where_[kept_[c]] = c;
      for (int c = 0; c < kd; ++c) from[c] = where_[f.ids[c]];
      for (int c : kept_) where_[c] = -1;
    }
    for (int c = 0; c < kd; ++c) if (from[c] < 0) add.push_back(c);
    const bool all = 2 * (int)add.size() > kd;
    if (all) {
      Wk_ = W_;
      const VectorXd s = (W_ / n_).cwiseSqrt();
      MatrixXd B(n_, kd + 1);
      B.col(0) = one_ * s;
      if (cox_) {
        coxk_ = std::make_shared<CoxLoss>(*cox_);
        MatrixXd BD(n_, kd);
        cox_->weighted_design(f.D, BD, true);
        B.rightCols(kd) = BD;
      } else B.rightCols(kd) = s.asDiagonal() * f.D;
      K_.setZero(kd + 1, kd + 1);
      add_gram(K_, B.transpose());
      K_.triangularView<Eigen::StrictlyUpper>() = K_.transpose();
      ++factors;
    } else {
      MatrixXd N(kd + 1, kd + 1);
      N(0, 0) = K_(0, 0);
      for (int b = 0; b < kd; ++b) if (from[b] >= 0) {
        N(b + 1, 0) = N(0, b + 1) = K_(from[b] + 1, 0);
        for (int a = 0; a < kd; ++a) if (from[a] >= 0) N(a + 1, b + 1) = K_(from[a] + 1, from[b] + 1);
      }
      if (!add.empty()) {
        MatrixXd WA(n_, add.size());
        for (int c = 0; c < (int)add.size(); ++c) {
          if (cox_) WA.col(c) = coxk_->apply_t(coxk_->apply(f.D.col(add[c]))) / n_;
          else WA.col(c) = f.D.col(add[c]).cwiseProduct(Wk_) / n_;
        }
        const MatrixXd Y = f.D.transpose() * WA;
        for (int c = 0; c < (int)add.size(); ++c) {
          const int j = add[c] + 1;
          N(0, j) = N(j, 0) = one_ * WA.col(c).sum();
          N.col(j).tail(kd) = Y.col(c);
          N.row(j).tail(kd) = Y.col(c).transpose();
        }
      }
      K_.swap(N);
    }
    kept_ = f.ids;
    return all || fixed;
  }
  bool tall(const Face& f, const VectorXd& g, double lambda, double rel, VectorXd& x) {
    bool now = gram(f, false);
    for (int attempt = 0; attempt < 2; ++attempt) {
      MatrixXd M(f.k + 1, f.k + 1);
      M(0, 0) = K_(0, 0);
      for (int b = 0; b < f.k; ++b) {
        M(b + 1, 0) = K_(f.copy[b] + 1, 0);
        for (int a = b; a < f.k; ++a) M(a + 1, b + 1) = K_(f.copy[a] + 1, f.copy[b] + 1);
      }
      for (int b = 0; b < (int)act_.size(); ++b) {
        const VectorXd v = part(f, b);
        const int at = f.at[b] + 1, k = (int)v.size();
        const double c = f.across(b);
        M.block(at, at, k, k).noalias() += ((f.along(b) - c) / (f.norm(b) * f.norm(b))) * (v * v.transpose());
        M.diagonal().segment(at, k).array() += c;
      }
      M.diagonal().array() += 1e-13 * M.diagonal().maxCoeff();
      Eigen::LLT<Eigen::Ref<MatrixXd>> llt(M);
      if (llt.info() == Eigen::Success) {
        if (now) { x = llt.solve(g); return true; }
        if (conjugate(f, g, lambda, rel, 25, [&](const VectorXd& r) { return VectorXd(llt.solve(r)); }, x)) return true;
      }
      if (now) return false;
      now = gram(f, true);
    }
    return false;
  }
  static bool negative(const Face& f) { return f.along.size() && f.along.minCoeff() < 0.0; }
  bool wide(const Face& f, const VectorXd& g, double lambda, double rel, VectorXd& x) {
    if (!twice_) {
      Reduced<float>& R = near_;
      // The factor of the last step on the same coefficients is still a good
      // preconditioner when the solution has moved little.
      const bool again = !mcp_ && near_act_ == act_ && near_col_ == f.copy && near_ids_ == f.ids;
      if (again && conjugate(f, g, lambda, rel, 6, [&](const VectorXd& r) { return apply(f, R, r); }, x)) return true;
      near_act_.clear();
      if (reduce(f, lambda, R) &&
          conjugate(f, g, lambda, rel, 30, [&](const VectorXd& r) { return apply(f, R, r); }, x)) {
        near_act_ = act_; near_col_ = f.copy; near_ids_ = f.ids;
        return true;
      }
      if (negative(f)) return false;
      if (++missed_ > 3) twice_ = true;
    }
    Reduced<double> R;
    if (!reduce(f, lambda, R)) return false;
    return conjugate(f, g, lambda, rel, 50, [&](const VectorXd& r) { return apply(f, R, r); }, x) ||
           (x.allFinite() && x.dot(g) > 0.0);
  }

  // Stores the coefficients of the face and the list of nonzero groups.
  void put(const Face& f, const std::vector<int>& groups, const VectorXd& x) {
    act_.clear();
    for (int b = 0; b < (int)groups.size(); ++b) {
      VectorXd& xg = x_[groups[b]];
      xg.setZero();
      for (int c = f.at[b]; c < f.at[b] + f.sz[b]; ++c) xg(f.pos[c]) = x(c);
      if (xg.squaredNorm() > 0.0) act_.push_back(groups[b]);
    }
  }

  Reduced<float> near_;                  // factor of the last step (wide)
  std::vector<int> near_act_, near_col_, near_ids_;

  // Newton steps on the nonzero groups until the gradient there is small.
  bool polish(double lambda, double goal, int most) {
    if (act_.empty()) { intercept(); return true; }
    Face f = face();
    double last = std::numeric_limits<double>::infinity();
    for (int it = 0; it < most; ++it) {
      const int m = (int)act_.size();
      VectorXd h = tproduct(f, r_) / n_;
      const VectorXd s = h;
      const double hi = one_ * r_.sum() / n_;
      double big = std::abs(a0_);
      VectorXd x0(f.k);
      curvature(f, lambda, false);
      for (int b = 0; b < m; ++b) {
        const VectorXd x = part(f, b);
        x0.segment(f.at[b], x.size()) = x;
        h.segment(f.at[b], x.size()) -= f.across(b) * x;
        big = std::max(big, x.cwiseAbs().maxCoeff());
      }
      if (alpha_ > 0.0) for (int c = 0; c < f.k; ++c) h(c) -= std::copysign(alpha_ * lambda, x0(c));
      const double res = std::max(std::abs(hi), h.cwiseAbs().maxCoeff()) / (1.0 + big);
      if (res <= goal) return true;
      if (it > 3 && res > 0.9 * last && res <= 10.0 * goal) return true;
      last = res;
      VectorXd d; double di = 0.0;
      ++newton; diag_work(Work::newton_inner);
      VectorXd full(f.k + 1), dir;
      full(0) = hi; full.tail(f.k) = h;
      const double rel = std::max(0.2 * goal / res, std::min(0.03, 30.0 * res));
      const double byrow = n_ * (double)n_ * (n_ / 3.0 + 0.3 * f.k), bycol = f.k * (double)f.k * (f.k / 3.0 + 0.3 * n_);
      const bool rows = byrow < bycol;
      auto system = [&]() {
        if (iterative(f, full, lambda, rel, dir)) return true;
        return (rows ? wide(f, full, lambda, rel, dir) : tall(f, full, lambda, rel, dir)) && dir.allFinite();
      };
      bool bent = false;
      if (!system()) {
        if (!negative(f)) return false;
        bent = true;
        curvature(f, lambda, true);
        if (!system()) return false;
      }
      di = dir(0); d = dir.tail(f.k);
      // Groups that the step shrinks past zero, or by more than half when
      // zero is optimal in the block of the quadratic model.
      std::vector<char> zero(m, 0);
      bool any = false;
      for (int b = 0; b < m; ++b) {
        const auto x = x0.segment(f.at[b], f.sz[b]);
        const double along = x.dot(d.segment(f.at[b], f.sz[b])) / (f.norm(b) * f.norm(b));
        if (along >= -0.5) continue;
        VectorXd Ax = VectorXd::Zero(n_), c = s.segment(f.at[b], f.sz[b]);
        for (int t = 0; t < f.sz[b]; ++t) Ax += x(t) * f.D.col(f.copy[f.at[b] + t]);
        Ax = weigh(Ax);
        for (int t = 0; t < f.sz[b]; ++t) c(t) += f.D.col(f.copy[f.at[b] + t]).dot(Ax);
        if (along <= -1.0 || shrunk(c, alpha_ * lambda) <= level(act_[b], lambda)) { zero[b] = 1; any = true; }
      }
      const double slope = -(h.dot(d) + hi * di), F0 = loss_ + penalty(lambda);
      const std::vector<int> act0 = act_;
      const VectorXd eta0 = eta_, Ad = product(f, d);
      double t = 1.0;
      bool done = false, back = false, less = false;
      for (int k = 0; k < 40; ++k) {
        VectorXd xt = x0 + t * d;
        less = false;
        for (int b = 0; b < m; ++b) {
          auto xb = xt.segment(f.at[b], f.sz[b]);
          if (zero[b] || xb.dot(x0.segment(f.at[b], f.sz[b])) <= 0.0) { xb.setZero(); less = true; }
        }
        if (alpha_ > 0.0) for (int c = 0; c < f.k; ++c) if (xt(c) != 0.0 && xt(c) * x0(c) < 0.0) { xt(c) = 0.0; less = true; }
        eta_ = less ? VectorXd(eta0 + product(f, xt - x0)) : VectorXd(eta0 + t * Ad);
        eta_.array() += t * di;
        put(f, act0, xt);
        const double L = loss(eta_);
        if (std::isfinite(L) && L + penalty(lambda) <= F0 + 1e-4 * t * slope + 4e-15 * (1.0 + std::abs(F0))) { done = true; break; }
        if (any) { any = false; back = true; std::fill(zero.begin(), zero.end(), 0); }
        else t *= 0.5;
      }
      if (done && bent && t == 1.0) {
        // The model without the negative curvature gives short steps.
        double F = loss(eta_) + penalty(lambda);
        for (int k = 0; k < 12; ++k) {
          const std::vector<int> act1 = act_;
          const VectorXd eta1 = eta_;
          VectorXd xt = x0 + 2.0 * t * d;
          bool cut = false;
          for (int b = 0; b < m; ++b) {
            auto xb = xt.segment(f.at[b], f.sz[b]);
            if (zero[b] || xb.dot(x0.segment(f.at[b], f.sz[b])) <= 0.0) { xb.setZero(); cut = true; }
          }
          eta_ = eta0 + product(f, xt - x0);
          eta_.array() += 2.0 * t * di;
          std::vector<VectorXd> keep(m);
          for (int b = 0; b < m; ++b) keep[b] = x_[act0[b]];
          put(f, act0, xt);
          const double F1 = loss(eta_) + penalty(lambda);
          if (!(F1 < F - 1e-14 * (1.0 + std::abs(F)))) {
            for (int b = 0; b < m; ++b) x_[act0[b]] = keep[b];
            act_ = act1; eta_ = eta1;
            break;
          }
          F = F1; t *= 2.0; less = cut;
        }
      }
      if (!done) {
        eta_ = eta0;
        put(f, act0, x0);
        return res <= 10.0 * goal;
      }
      a0_ += t * di;
      if (!derivatives()) return false;
      if (back && it > 0) return true;       // the block descent settles the groups
      if (less) { if (act_.empty()) { intercept(); return true; } f = face(); }
      else for (int b = 0; b < m; ++b) f.norm(b) = x_[act_[b]].norm();
    }
    return false;
  }

  bool solve(double lambda, double prev, double tol, double& kkt) {
    // The gradient has to be accurate relative to lambda.
    const double goal = std::max(1e-12, 0.4 * tol * std::min(0.1, lambda));
    std::vector<char> in(G_, 0);
    std::vector<int> E;
    for (int g : act_) in[g] = 1;
    scores(std::max(0.0, 2.0 * lambda - prev), nullptr);
    for (int g = 0; g < G_; ++g) if (in[g] || excess(g, alpha_ * std::max(0.0, 2.0 * lambda - prev)) >= level(g, 2.0 * lambda - prev)) { in[g] = 1; E.push_back(g); }
    double last = std::numeric_limits<double>::infinity();
    int stuck = 0;
    for (int round = 0; round < 200; ++round) {
      Rcpp::checkUserInterrupt();
      if (!E.empty()) descend(lambda, E, round, goal);
      const bool ok = polish(lambda, goal, 30);
      recompute();
      if (!derivatives()) return false;
      see();
      scores(lambda, &in);
      kkt = residual(lambda);
      if (kkt <= 3.0 * goal) return true;
      for (int g = 0; g < G_; ++g) if (!in[g] && excess(g, alpha_ * lambda) > level(g, lambda)) { in[g] = 1; E.push_back(g); }
      if (!ok || !(kkt < 0.9 * last)) { if (++stuck > 20) return kkt <= tol; }
      last = std::min(last, kkt);
    }
    return kkt <= tol;
  }
};

}  // namespace sparsenal
#endif  // SPARSENAL_GLM_GROUP_NEWTON_H
