#ifndef SPARSENAL_ETA_SUPPORT_NEWTON_H
#define SPARSENAL_ETA_SUPPORT_NEWTON_H
// Newton steps on the support for the linear-predictor driver
// (eta_solve_one, eta_solve.h): with the zero coefficients fixed at zero, the
// objective F(x) = L(A x + off) + P(x; lambda) is smooth, and it is minimized
// here by Newton steps with a line search on F itself. The coordinate or block
// descent of the driver then only has to change the support, so it is stopped
// after a few sweeps.
//
// A block is one coefficient (lasso, MCP, TWIN) or the nonzero coefficients of
// one group. With r = ||x_b|| and u = x_b / r the penalty Hessian of a block is
//   a u u' + c (I - u u'),
// a the radial curvature (0 for the group lasso, -1/gamma for MCP before its
// knot, lambda rho'' for TWIN) and c = P'(r) / r the tangential curvature.
//   - The Hessian of L on the support is B'B, B the factor of CoxLoss. For a
//     support larger than about half the rows the tangential directions with
//     c > 0 are eliminated, which leaves systems of the size of the rows and
//     of the number of blocks.
//   - When the Hessian of F is not positive definite the negative curvatures
//     are left out, which gives a descent direction, and the step is
//     lengthened while F falls.
//   - A block whose radial coordinate crosses zero, or for which zero is
//     optimal in the quadratic model, is set to zero when F falls.
// SPARSENAL_NO_COX_SUPPORT_NEWTON=1 switches these steps off.
#include "group_reduced_solve.h"
#include "sparsenal_types.h"
#include "penalty_lasso.h"
#include "penalty_mcp.h"
#include "penalty_twin.h"
#include "sgl_exact_block.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <vector>

namespace sparsenal {

inline bool cox_support_newton_env() {
  const char* e = std::getenv("SPARSENAL_NO_COX_SUPPORT_NEWTON");
  return !(e && std::atoi(e) == 1);
}

// First and second derivative of a scalar penalty at t > 0.
struct RadialSlope { double d1, d2; };
inline RadialSlope mcp_radial(double t, double mu, double gamma) {
  return t < gamma * mu ? RadialSlope{mu - t / gamma, -1.0 / gamma} : RadialSlope{0.0, 0.0};
}
inline RadialSlope support_slope(const LassoPenalty& pen, int j, double, double lambda) {
  return {lambda * (pen.pf.size() ? pen.pf(j) : 1.0), 0.0};
}
inline RadialSlope support_slope(const MCPPenalty& pen, int j, double t, double lambda) {
  return mcp_radial(t, lambda * pen.fac(j), pen.gamma);
}
inline RadialSlope support_slope(const TwinPenalty& pen, int j, double t, double lambda) {
  const double mu = lambda * pen.fac(j);
  return mu > 0.0 ? RadialSlope{mu * pen.rho_prime(t), mu * pen.rho_second(t)} : RadialSlope{0.0, 0.0};
}
inline RadialSlope support_slope(const EtaSglPenalty& pen, int g, double, double lambda) {
  return {(1.0 - pen.alpha) * lambda * pen.w(g), 0.0};
}
template <class P> struct SupportGroups { static constexpr bool value = false; };
template <> struct SupportGroups<EtaSglPenalty> { static constexpr bool value = true; };
template <class P> double support_l1(const P&) { return 0.0; }
inline double support_l1(const EtaSglPenalty& pen) { return pen.alpha; }
template <class P> bool support_free(const P& pen, int b, double lambda) {
  if constexpr (SupportGroups<P>::value) return !(lambda * pen.w(b) > 0.0) && !(support_l1(pen) * lambda > 0.0);
  else return !(lambda * (pen.pf.size() ? pen.pf(b) : 1.0) > 0.0);
}

struct SupportNewtonResult { int steps = 0; };

// Gram matrix B'B of the support columns `ids` at the curvature frozen in
// `loss`, kept along the path. It preconditions the systems with the current
// curvature, and is formed again when that takes too many iterations.
template <typename Loss>
struct SupportGram {
  std::vector<int> ids;
  MatrixXd G;
  std::vector<Loss> loss;    // empty or one entry
  bool stale = true;
  int age = 0;               // Newton steps since it was formed
};

template <typename Penalty, typename Loss>
class SupportNewton {
  static constexpr bool kGroups = SupportGroups<Penalty>::value;
  struct Block { int at, k, id; bool free; double r, d1, a, c; };

 public:
  // ids: the columns of the full design behind those of A (nullptr: A itself).
  SupportNewton(const Eigen::Ref<const MatrixXd>& A, const Loss& loss, const VectorXd& off, const Penalty& pen,
                SupportGram<Loss>* gram, const std::vector<int>* ids)
      : A_(A), loss_(loss), off_(off), pen_(pen), sg_(gram ? gram : &own_), ids_(ids) {}

  // Minimize F over the nonzero coefficients of x; stops when the gradient on
  // the support is at most rtol on the scale of the driver's residual.
  SupportNewtonResult run(double lambda, double rtol, int max_steps, VectorXd& x) {
    SupportNewtonResult res;
    CoxEval ev;
    double best = std::numeric_limits<double>::infinity();
    int flat = 0;
    if (!support(x)) return res;
    VectorXd eta = eta_at(x);
    if (!loss_.eval(eta, ev)) return res;
    double F = ev.value + pen_.value(x, lambda);
    for (int it = 0; it < max_steps; ++it) {
      const int k = (int)idx_.size();
      if (k == 0) break;
      const VectorXd g0 = AS_.leftCols(k).transpose() * ev.grad;
      VectorXd g = g0;
      derivatives(x, lambda, g);
      const double fres = g.norm() / (1.0 + x.norm() + g0.norm());
      if (!(fres > rtol)) break;
      if (fres > 0.5 * best) { if (++flat > 3) break; } else flat = 0;
      best = std::min(best, fres);
      if (!loss_.refresh_curvature(eta)) break;
      fresh_ = false; ++sg_->age;
      int tang = 0;
      for (const Block& b : blk_) tang += b.k - 1;
      wide_ = 2 * k > loss_.rows() && tang > 0;
      if (wide_) {
        B_.resize(loss_.rows(), k);
        loss_.weighted_design(AS_.leftCols(k), B_, true);
      } else {
        gram();
      }
      VectorXd d;
      bool bent = false;
      if (!direction(g, false, d)) {
        bent = true;
        if (!direction(g, true, d)) break;
      }
      double slope = g.dot(d);
      if (!d.allFinite() || !(slope < 0.0)) break;
      const VectorXd xs = gather(x);
      std::vector<char> zero = model_zeros(g0, xs, d, lambda);
      const double noise = 1e-15 * (1.0 + std::abs(F)) * 4.0;
      double t = 1.0;
      bool ok = false;
      VectorXd xt, etat;
      double Ft = F;
      auto trial = [&](double s) {
        VectorXd v = xs + s * d;
        cut(xs, zero, v);
        xt = x;
        for (int c = 0; c < k; ++c) xt(idx_[c]) = v(c);
        etat = off_;
        etat.noalias() += AS_.leftCols(k) * v;
        const double Lt = loss_.value(etat);
        Ft = std::isfinite(Lt) ? Lt + pen_.value(xt, lambda) : std::numeric_limits<double>::infinity();
        return Ft;
      };
      for (int h = 0; h < 30; ++h, t *= 0.5) {
        trial(t);
        if (Ft <= F + 1e-4 * t * slope + noise) { ok = true; break; }
        if (h == 0) std::fill(zero.begin(), zero.end(), 0);
      }
      if (!ok) break;
      if (bent && t == 1.0) {
        for (int h = 0; h < 12; ++h) {
          const VectorXd xk = xt, ek = etat;
          const double Fk = Ft;
          if (!(trial(2.0 * t) < Fk - noise)) { xt = xk; etat = ek; Ft = Fk; break; }
          t *= 2.0;
        }
      }
      ++res.steps;
      bool dropped = false;
      for (int c = 0; c < k; ++c) if (xt(idx_[c]) == 0.0 && x(idx_[c]) != 0.0) dropped = true;
      x = xt; eta = etat;
      if (dropped && !support(x)) break;
      if (!loss_.eval(eta, ev)) break;
      F = ev.value + pen_.value(x, lambda);
    }
    return res;
  }

 private:
  const Eigen::Ref<const MatrixXd>& A_;
  Loss loss_;               // a copy: the driver's frozen curvature stays as it is
  const VectorXd& off_;
  const Penalty& pen_;
  std::vector<int> idx_;    // support, blocks contiguous
  std::vector<Block> blk_;
  MatrixXd AS_, B_;
  SupportGram<Loss> own_;
  SupportGram<Loss>* sg_;
  const std::vector<int>* ids_;
  bool wide_ = false;

  // H V / n for the columns of V, H the Hessian of the partial likelihood in
  // the linear predictor at the curvature frozen in `l`.
  static VectorXd hess(const Loss& l, const VectorXd& v) {
    return l.apply_t(l.apply(v)) / (double)l.n();
  }
  // Brings the kept Gram matrix to the current support.
  void gram(bool fresh = false) {
    const int k = (int)idx_.size();
    std::vector<int> id(k);
    for (int c = 0; c < k; ++c) id[c] = ids_ ? (*ids_)[idx_[c]] : idx_[c];
    if (!fresh && !sg_->stale && id == sg_->ids) return;
    int top = -1;
    std::vector<int> from(k, -1), add;
    if (!fresh && !sg_->stale) {
      for (int j : sg_->ids) top = std::max(top, j);
      std::vector<int> pos(top + 1, -1);
      for (int c = 0; c < (int)sg_->ids.size(); ++c) pos[sg_->ids[c]] = c;
      for (int c = 0; c < k; ++c) if (id[c] <= top) from[c] = pos[id[c]];
    }
    for (int c = 0; c < k; ++c) if (from[c] < 0) add.push_back(c);
    if (2 * (int)add.size() > k) {
      sg_->loss.assign(1, loss_);
      MatrixXd B(loss_.rows(), k);
      loss_.weighted_design(AS_.leftCols(k), B, true);
      sg_->G.setZero(k, k);
      add_gram(sg_->G, B.transpose());
      sg_->G.template triangularView<Eigen::StrictlyUpper>() = sg_->G.transpose();
      sg_->stale = false; sg_->age = 0;
      fresh_ = true;
    } else {
      MatrixXd G(k, k);
      for (int b = 0; b < k; ++b) if (from[b] >= 0)
        for (int a = 0; a < k; ++a) if (from[a] >= 0) G(a, b) = sg_->G(from[a], from[b]);
      MatrixXd HA(AS_.rows(), (int)add.size());
      for (int c = 0; c < (int)add.size(); ++c) HA.col(c) = hess(sg_->loss[0], AS_.col(add[c]));
      const MatrixXd X = AS_.leftCols(k).transpose() * HA;
      for (int c = 0; c < (int)add.size(); ++c) { G.col(add[c]) = X.col(c); G.row(add[c]) = X.col(c).transpose(); }
      sg_->G = std::move(G);
      fresh_ = false;
    }
    sg_->ids = std::move(id);
  }
  bool fresh_ = false;       // the kept Gram matrix is that of the current curvature

  // Penalty curvature times v.
  void add_curvature(const VectorXd& v, bool convex, VectorXd& out) const {
    for (const Block& b : blk_) {
      const double a = convex ? std::max(b.a, 0.0) : b.a, c = convex ? std::max(b.c, 0.0) : b.c;
      if (b.k == 1) { out(b.at) += a * v(b.at); continue; }
      const auto x = xs_.segment(b.at, b.k);
      const auto vb = v.segment(b.at, b.k);
      out.segment(b.at, b.k) += c * vb + ((a - c) * x.dot(vb) / (b.r * b.r)) * x;
    }
  }
  // Conjugate gradients with the kept Gram matrix (plus the penalty
  // curvature) as preconditioner.
  bool solve_kept(const VectorXd& g, bool convex, VectorXd& d) {
    const int k = (int)idx_.size();
    // A kept matrix of the last few steps also decides whether the system is
    // positive definite; an older one is formed again for that.
    const bool recent = !convex && sg_->age <= 5;
    for (int attempt = 0; attempt < 2; ++attempt) {
      MatrixXd K = sg_->G;
      const double top = K.diagonal().maxCoeff();
      for (const Block& b : blk_) {
        const double a = convex ? std::max(b.a, 0.0) : b.a, c = convex ? std::max(b.c, 0.0) : b.c;
        if (b.k == 1) { K(b.at, b.at) += a; continue; }
        const auto x = xs_.segment(b.at, b.k);
        K.block(b.at, b.at, b.k, b.k).noalias() += ((a - c) / (b.r * b.r)) * (x * x.transpose());
        K.diagonal().segment(b.at, b.k).array() += c;
      }
      K.diagonal().array() += 1e-13 * std::max(1.0, top);
      Eigen::LLT<MatrixXd> llt(K);
      if (llt.info() == Eigen::Success) {
        if (fresh_) { d = -llt.solve(g); return true; }
        const int most = 8 + k / 25;
        VectorXd r = -g, z = llt.solve(r), q = z, Kq(k);
        d = VectorXd::Zero(k);
        double rz = r.dot(z);
        const double goal = 1e-4 * r.norm();
        for (int it = 0; it < most; ++it) {
          const VectorXd u = AS_.leftCols(k) * q;
          Kq.noalias() = AS_.leftCols(k).transpose() * hess(loss_, u);
          add_curvature(q, convex, Kq);
          const double qk = q.dot(Kq);
          if (!(qk > 0.0)) { if (recent) return false; break; }
          const double s = rz / qk;
          d += s * q; r -= s * Kq;
          if (r.norm() <= goal) return true;
          z = llt.solve(r);
          const double rz2 = r.dot(z);
          q = z + (rz2 / rz) * q; rz = rz2;
        }
      } else if (fresh_ || recent) {
        return false;
      }
      gram(true);
    }
    return false;
  }

  VectorXd eta_at(const VectorXd& x) const {
    VectorXd eta = off_;
    if (!idx_.empty()) eta.noalias() += AS_.leftCols(idx_.size()) * gather(x);
    return eta;
  }
  VectorXd gather(const VectorXd& x) const {
    VectorXd v(idx_.size());
    for (int c = 0; c < (int)idx_.size(); ++c) v(c) = x(idx_[c]);
    return v;
  }
  bool support(const VectorXd& x) {
    idx_.clear(); blk_.clear();
    auto add = [&](int j) { idx_.push_back(j); };
    if constexpr (kGroups) {
      for (int g = 0; g < (int)pen_.groups.size(); ++g) {
        const int at = (int)idx_.size();
        for (int j : pen_.groups[g]) if (x(j) != 0.0) add(j);
        const int k = (int)idx_.size() - at;
        if (k) blk_.push_back({at, k, g, false, 0.0, 0.0, 0.0, 0.0});
      }
    } else {
      for (int j = 0; j < x.size(); ++j)
        if (x(j) != 0.0) { blk_.push_back({(int)idx_.size(), 1, j, false, 0.0, 0.0, 0.0, 0.0}); add(j); }
    }
    const int k = (int)idx_.size();
    if (AS_.cols() < k || AS_.rows() != A_.rows()) AS_.resize(A_.rows(), k);
    for (int c = 0; c < k; ++c) AS_.col(c) = A_.col(idx_[c]);
    return k > 0;
  }
  // Adds the penalty gradient to g and sets the block curvatures.
  void derivatives(const VectorXd& x, double lambda, VectorXd& g) {
    const double l1 = support_l1(pen_) * lambda;
    for (Block& b : blk_) {
      double s = 0.0;
      for (int c = b.at; c < b.at + b.k; ++c) s += x(idx_[c]) * x(idx_[c]);
      b.r = std::sqrt(s);
      b.free = support_free(pen_, b.id, lambda);
      const RadialSlope q = support_slope(pen_, b.id, b.r, lambda);
      b.d1 = q.d1; b.a = q.d2; b.c = b.k > 1 ? q.d1 / b.r : 0.0;
      for (int c = b.at; c < b.at + b.k; ++c) {
        const double v = x(idx_[c]);
        g(c) += q.d1 * v / b.r + (l1 > 0.0 ? std::copysign(l1, v) : 0.0);
      }
    }
    xs_ = gather(x);
  }
  VectorXd xs_;

  // Solves (B'B + C) d = -g; convex leaves out the negative curvatures.
  // Returns false when the matrix is not positive definite.
  bool direction(const VectorXd& g, bool convex, VectorXd& d) {
    if (!wide_) return solve_kept(g, convex, d);
    return reduced_group_solve(B_, blk_, xs_, g, convex, d);
  }

  // Blocks that the step shrinks by more than half and for which zero is
  // optimal in the quadratic model with the other blocks fixed.
  std::vector<char> model_zeros(const VectorXd& g0, const VectorXd& xs, const VectorXd& d, double lambda) const {
    std::vector<char> zero(blk_.size(), 0);
    const double l1 = support_l1(pen_) * lambda;
    for (int i = 0; i < (int)blk_.size(); ++i) {
      const Block& b = blk_[i];
      if (b.free || !(xs.segment(b.at, b.k).dot(d.segment(b.at, b.k)) < -0.5 * b.r * b.r)) continue;
      VectorXd q = g0.segment(b.at, b.k);
      if (wide_) q -= B_.middleCols(b.at, b.k).transpose() * (B_.middleCols(b.at, b.k) * xs.segment(b.at, b.k));
      else q -= sg_->G.block(b.at, b.at, b.k, b.k) * xs.segment(b.at, b.k);
      double s = 0.0;
      for (int c = 0; c < b.k; ++c) { const double e = std::max(0.0, std::abs(q(c)) - l1); s += e * e; }
      zero[i] = std::sqrt(s) <= support_slope(pen_, b.id, 1e-300, lambda).d1;
    }
    return zero;
  }
  // Sets to zero the marked blocks and those that crossed zero.
  void cut(const VectorXd& xs, const std::vector<char>& zero, VectorXd& v) const {
    const bool l1 = support_l1(pen_) > 0.0;
    for (int i = 0; i < (int)blk_.size(); ++i) {
      const Block& b = blk_[i];
      if (b.free) continue;
      if (zero[i] || xs.segment(b.at, b.k).dot(v.segment(b.at, b.k)) <= 0.0) v.segment(b.at, b.k).setZero();
      else if (l1) for (int c = b.at; c < b.at + b.k; ++c) if (xs(c) * v(c) < 0.0) v(c) = 0.0;
    }
  }
};

// TWIN: at a point that is stationary to first order the step of the
// subproblem consists of jumps of single coefficients to other local
// minimizers, and the coefficients can jump together in a way that raises F.
// This function finds the one jump that lowers F most. The coefficients tried
// are those whose entry in the residual map kmap is a jump; the values are the
// minimizer of the quadratic model and zero, or a grid when none of them
// lowers F. Returns false when no jump lowers F.
template <typename Loss>
bool twin_best_jump(const Eigen::Ref<const MatrixXd>& A, const Loss& loss, const VectorXd& eta, const VectorXd& x,
                    const VectorXd& g, const VectorXd& kmap, double lambda, const TwinPenalty& pen, double loss_x,
                    int& at, double& value) {
  const VectorXd d = loss.coordinate_curvature(eta, A);
  if (d.size() != x.size()) return false;
  double best = -1e-11 * (1.0 + std::abs(loss_x + pen.value(x, lambda)));
  bool found = false;
  std::vector<int> cand;
  auto attempt = [&](int j, double b) {
    if (b == x(j)) return;
    const double Lb = loss.value(eta + (b - x(j)) * A.col(j));
    if (!std::isfinite(Lb)) return;
    const double change = Lb - loss_x + lambda * pen.fac(j) * (pen.rho(std::abs(b)) - pen.rho(std::abs(x(j))));
    if (change < best) { best = change; at = j; value = b; found = true; }
  };
  for (int j = 0; j < x.size(); ++j) {
    const double dj = d(j) > 0.0 ? d(j) : 1.0, b = x(j) - kmap(j) / dj;
    if (std::abs(b - x(j)) <= 1e-3 * pen.tau) continue;      // a move within the same local minimum
    cand.push_back(j);
    attempt(j, b);
    attempt(j, 0.0);
  }
  if (found) return true;
  for (int j : cand) {
    const double dj = d(j) > 0.0 ? d(j) : 1.0;
    const double B = std::max({3.0 * std::abs(x(j)), 6.0 * pen.tau, 2.0 * std::abs(x(j) - kmap(j) / dj), 1.0});
    for (int i = 0; i <= 100; ++i) attempt(j, -B + 2.0 * B * i / 100.0);
  }
  return found;
}

}  // namespace sparsenal
#endif  // SPARSENAL_ETA_SUPPORT_NEWTON_H
