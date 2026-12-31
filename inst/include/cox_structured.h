#ifndef SPARSENAL_COX_STRUCTURED_H
#define SPARSENAL_COX_STRUCTURED_H
// Models with a penalty on D beta, by Newton steps on the loss. With l a convex
// loss of the linear predictor with infimum 0, on the scale of the given
// weights (the negative log partial likelihood of cox_loss.h less its
// infimum, or a loss of glm_profile_loss.h), the objective is
//   F(beta) = l(X beta + offset) + gamma lambda ||beta||_1 + sum_g P_g(||(D beta)_g||),
// where a unit g is a row of D or a group of rows and P_g is lambda w_g t or
// the MCP lambda w_g t - c t^2 / (2 gamma) up to its knot.
//
// The Hessian of l is B'B, so a Newton step minimizes
//   1/2 ||B X b - y||^2 + penalty,   y = B X beta - r,   B'r = grad l(beta),
// a Gaussian problem for the active-set solvers of face_solver.h (graphs),
// overlap_face.h (overlapping groups of coefficients) and groupfused_face.h
// (grouped differences). The general solvers take other matrices D and the
// problems these refuse. A line search uses F itself. The gradient is exact
// at every step; B is kept while the residual falls by a factor of 5.
//
// With the MCP a step minimizes the tangent majorizer of the penalty (or, for
// overlapping groups, the MCP itself), and on graphs Newton steps on F follow
// (genmcp_face_descent.h). The result is a stationary point.
//
// Units with a direction. For a unit with one row, the constraint u >= 0 is
// imposed by the term M max(-u, 0) = (M/2)|u| - (M/2)u, which changes the
// solution of the constrained problem only when M is smaller than its
// multiplier. The first part adds extra = M/2 to the slope of the unit, and
// the second is the linear term of tilted_loss.h. A solution with u >= 0 and
// its certificate are then those of the constrained problem.

#include "cox_loss.h"
#include <cstdlib>
#include "eta_solve.h"
#include "face_solver.h"
#include "genlasso_face_fit.h"
#include "genlasso_polish.h"
#include "genmcp_face_descent.h"
#include "genmcp_lla.h"
#include "groupfused_face.h"
#include "overlap_face.h"
#include "path_stop.h"
#include "signed_groups.h"
#include "ssnal_engine_genlasso.h"
#include "ssnal_engine_groupfused.h"
#include "tilted_loss.h"
#include <Eigen/SparseCholesky>
#include <memory>

namespace sparsenal {

// The design B X for face_solver.h. The factor is applied to sums of columns
// of X over a component, so B X is never formed.
template <class Loss>
struct LossFaceDesign {
  static constexpr bool kColumns = true, kDense = false, kLossDesign = true;
  using design = MatrixXd;
  const MatrixXd& A;
  const Loss& loss;
  VectorXd b, atb;
  const VectorXd* sw = nullptr;
  const VectorXd* mean = nullptr;
  const MatrixXd* gram = nullptr;
  mutable VectorXd at, image;             // the last argument of times() and its product with X
  double longest = 0.0;                   // bound for the norms of the columns of B X (0: not known)
  // With root > 0 the rows root * I follow those of B X: the proximal term
  // (root^2 / 2) ||x - center||^2.
  const double root;
  LossFaceDesign(const MatrixXd& X, const Loss& l, VectorXd y) : A(X), loss(l), b(std::move(y)), root(0.0) {
    atb = transpose(b);
  }
  LossFaceDesign(const MatrixXd& X, const Loss& l, const VectorXd& y, double r, const VectorXd& center)
      : A(X), loss(l), b(X.rows() + X.cols()), root(r) {
    b << y, r * center;
    atb = transpose(b);
  }
  int rows() const { return (int)A.rows() + (root > 0.0 ? (int)A.cols() : 0); }
  bool by_entries() const { return false; }
  VectorXd transpose(const VectorXd& r) const {
    if (root == 0.0) return A.transpose() * loss.apply_t(r);
    return A.transpose() * loss.apply_t(VectorXd(r.head(A.rows()))) + root * r.tail(A.cols());
  }
  VectorXd times(const VectorXd& x) const {
    at = x; image.noalias() = A * x;
    if (root == 0.0) return loss.apply(image);
    VectorXd out(rows());
    out << loss.apply(image), root * x;
    return out;
  }
  VectorXd residual(const VectorXd& x) const { return times(x) - b; }
  double score(const VectorXd& x, VectorXd& grad, bool with_grad = true) const {
    const VectorXd r = residual(x);
    if (with_grad) grad = transpose(r);
    return r.squaredNorm();
  }
  template <class Out> void add_raw(int j, Out&& out) const {
    out.head(A.rows()) += A.col(j);
    if (root > 0.0) out(A.rows() + j) += root;
  }
  template <class In, class Out> void weigh(const In& raw, double, Out&& out) const {
    out.head(A.rows()) = loss.apply(VectorXd(raw.head(A.rows())));
    if (root > 0.0) out.tail(A.cols()) = raw.tail(A.cols());
  }
};

// Whether the gradient changed as a Hessian predicts, to within 10%. With the
// MCP the residual can stop falling because components join and split, so it
// does not show whether a Hessian is out of date.
inline bool same_curvature(const VectorXd& change, const VectorXd& predicted) {
  return (change - predicted).norm() <= 0.1 * predicted.norm();
}

// l on the components of genmcp_face_descent.h.
template <class Loss>
struct LossOnComponents {
  static constexpr bool kDiagonal = false;
  const MatrixXd& A;
  const VectorXd& off;
  Loss loss;                            // a copy: its curvature changes here
  MatrixXd Z, held;                     // `held` is the last Hessian, kept while same_curvature()
  VectorXd eta, et, Zd, dir;
  VectorXd from, predicted;             // the last gradient and its change over the step from there
  bool changed = false;
  const MatrixXd* gram;                 // X'B'B X at an earlier point, or null
  std::vector<int> label;
  LossOnComponents(const MatrixXd& X, const VectorXd& o, const Loss& l, const MatrixXd* g)
      : A(X), off(o), loss(l), gram(g) {}
  double value(const VectorXd& e) const { return loss.n() * loss.value(e); }
  bool fits(int K) const { return K < A.rows() && (double)K * A.rows() <= 16.0 * 1024 * 1024; }
  double start(const std::vector<int>& at, int K, const VectorXd& a) {
    label = at;
    Z = MatrixXd::Zero(A.rows(), K);
    for (int j = 0; j < (int)A.cols(); ++j) if (label[j] < K) Z.col(label[j]) += A.col(j);
    return at_joined(a);
  }
  double at_joined(const VectorXd& a) { eta = Z * a.head(Z.cols()) + off; return value(eta); }
  bool gradient(VectorXd& g) {
    CoxEval ev;
    if (!loss.eval(eta, ev)) return false;
    const int K = (int)Z.cols();
    g.head(K) = Z.transpose() * ev.grad * (double)loss.n();
    if (predicted.size() == K) changed = !same_curvature(g.head(K) - from, predicted);
    from = g.head(K);
    predicted.resize(0);
    return true;
  }
  void hessian(MatrixXd& H, VectorXd&) {
    if (held.cols() != Z.cols() || changed) {
      changed = false;
      const bool first = held.cols() == 0;
      held = MatrixXd::Zero(Z.cols(), Z.cols());
      if (first && gram) {
        const int p = (int)label.size() - 1, K = (int)Z.cols();
        for (int b = 0; b < p; ++b) if (label[b] < K)
          for (int c = 0; c < p; ++c) if (label[c] < K) held(label[c], label[b]) += (*gram)(c, b);
      } else if (loss.refresh_curvature(eta)) {
        MatrixXd W(Z.rows(), Z.cols());
        loss.weighted_design(Z, W, true);
        add_gram(held, W.transpose(), (double)loss.n());
      }
    }
    H = held;
  }
  void set_intercept(const VectorXd&) {}
  double intercept_slope() const { return 0.0; }
  void direction(const VectorXd& d) { dir = d.head(Z.cols()); Zd = Z * dir; }
  double at(double s) { et = eta + s * Zd; return value(et); }
  void accept(double s) {
    eta = eta + s * Zd;
    if (held.cols() == dir.size()) predicted = s * (held.selfadjointView<Eigen::Lower>() * dir);
  }
  void join(const std::vector<int>& to, int K, int q) {
    MatrixXd Zn = MatrixXd::Zero(Z.rows(), q);
    for (int c = 0; c < K; ++c) if (to[c] < q) Zn.col(to[c]) += Z.col(c);
    Z.swap(Zn);
    predicted.resize(0);                // the gradient changes with the components
    if (held.cols() != K) return;
    MatrixXd T = MatrixXd::Zero(q, q);
    for (int a = 0; a < K; ++a) for (int b = a; b < K; ++b) if (to[a] < q && to[b] < q) {
      const int u = std::max(to[a], to[b]), v = std::min(to[a], to[b]);
      T(u, v) += held(b, a);
      if (u == v && a != b) T(u, v) += held(b, a);
    }
    held.swap(T);
  }
};

class GlmProfileLoss;

// Each column is a constant plus its deviations from that constant.
// Centering a working regression removes the constant. The first rows
// merely propose a shift. Store every nonzero difference without a cutoff.
class GlmRowIndex {
  struct Entry { int col; double x; };
  std::vector<std::vector<Entry>> rows;
 public:
  bool ready() const { return !rows.empty(); }
  void init(const MatrixXd& X) {
    const int n = X.rows(), p = X.cols();
    if (p < 40 || p > 2000 || n < 4 * p || n > 500000 ||
        std::getenv("SSNAL_NO_GLM_ROW_INDEX")) return;
    std::vector<std::vector<Entry>> temp(n);
    size_t count = 0;
    for (int j = 0; j < p; ++j) {
      const size_t start = count;
      double shift = 0;
      for (int i = 0; i < 5; ++i) {
        const double x = X(i, j);
        int votes = 0;
        for (int h = 0; h < 5; ++h) votes += X(h, j) == x;
        if (votes >= 3) { shift = x; break; }
      }
      for (int i = 0; i < n; ++i) {
        const double d = X(i, j) - shift;
        if (d == 0) continue;
        if (temp[i].size() >= 12 || ++count > 2000000 || !std::isfinite(d)) return;
        temp[i].push_back({j, d});
      }
      // A constant column can represent a stratum absent in a CV fold.
      // Preserve the dense solver's choice among equivalent solutions.
      if (count == start) return;
    }
    if (count <= 0.12 * n * p) rows.swap(temp);
  }

  // H = Z' V Z - (Z' v)(Z' v)' / sum(v), including all cross terms.
  // A large cancellation in a diagonal calls for direct centering.
  bool curvature(const VectorXd& v, int p, MatrixXd& H) const {
    H.setZero(p, p);
    VectorXd h = VectorXd::Zero(p);
    for (int i = 0; i < v.size(); ++i) {
      const auto& entries = rows[i];
      for (const auto& a : entries) {
        const double t = v(i) * a.x;
        h(a.col) += t;
        for (const auto& b : entries) {
          if (b.col > a.col) break;
          H(a.col, b.col) += t * b.x;
        }
      }
    }
    const double total = v.sum();
    if (!(total > 0) || !std::isfinite(total)) return false;
    for (int i = 0; i < p; ++i) {
      if (h(i) * (h(i) / total) > 0.99 * H(i, i)) return false;
      for (int j = 0; j <= i; ++j)
        H(j, i) = H(i, j) = H(i, j) - h(i) * (h(j) / total);
    }
    return H.allFinite();
  }
};


// Losses whose Hessian does not depend on the point (Gaussian).
template <class Loss> constexpr auto fixed_hessian(int) -> decltype(Loss::kFixedHessian) { return Loss::kFixedHessian; }
template <class Loss> constexpr bool fixed_hessian(long) { return false; }

template <class Loss>
class StructuredFit {
 public:
  using Sparse = Eigen::SparseMatrix<double>;
  using Base = base_loss_t<Loss>;
  struct Point {
    VectorXd beta, z1, z;               // duals of the two parts of the penalty
    double loss = 0.0, objective = 0.0, kkt = std::numeric_limits<double>::infinity();
    double gap = std::numeric_limits<double>::infinity();
    int steps = 0, hessians = 0, general = 0;
  };

  // X, off and `base` in the order of the loss. `id` is empty when each
  // row of D is a unit; w holds the weights of the units. mcp = 0: no MCP.
  StructuredFit(const MatrixXd& X_, const Loss& base, const VectorXd& off_, const Sparse& D_,
                const Sparse& N_, const VectorXi& id, const VectorXd& w_, double l1_, double mcp_,
                double curvature_, double tol_)
      : X(X_), loss(base), off(off_), D(D_), Dt(D_.transpose()), N(N_), w(w_), l1(l1_), mcp(mcp_),
        curvature(curvature_), tol(tol_), n(X_.rows()), nb(X_.rows() - (tilted<Loss>(0) ? 1 : 0)), p(X_.cols()), m(D_.rows()),
        graph_scope(D) {
    grouped = id.size() > 0;
    if (grouped) G = gf_make_groups(id, w);
    fused.init(D);
    if (VectorXd e; !grouped || !overlap_rows(D, selection, e)) selection.clear();
    if constexpr (std::is_same<Loss, GlmProfileLoss>::value)
      if (grouped && selection.empty() && mcp == 0 && gf_face_enabled()) index.init(X);
    CoxEval ev;
    Base own = base_of(loss);
    if (!own.eval(off.head(nb), ev)) Rcpp::stop("The loss cannot be evaluated at the offset.");
    scale = 1.0 + (X.topRows(nb).transpose() * ev.grad).cwiseAbs().maxCoeff() * nb;
    null_loss = ev.value * nb;
  }
  double null_value() const { return null_loss; }
  // Half the slope M for each unit with a direction and zero for the others.
  void set_directions(const VectorXd& e) { if (e.size() == units()) extra = e; }
  // The largest violation of u >= 0, relative to the largest |u|, beyond the
  // rounding error of D beta: equal coefficients have differences that are
  // zero only up to rounding.
  double reversal(const VectorXd& beta) const {
    if (!extra.size()) return 0.0;
    const VectorXd u = D * beta;
    VectorXd size = VectorXd::Zero(m);
    for (int j = 0; j < D.outerSize(); ++j)
      for (Eigen::SparseMatrix<double>::InnerIterator it(D, j); it; ++it) size(it.row()) += std::abs(it.value() * beta(j));
    double worst = 0.0;
    for (int i = 0; i < m; ++i) if (extra(unit_of(i)) > 0) worst = std::max(worst, -u(i) - 1e-12 * size(i));
    return worst > 0 ? worst / u.cwiseAbs().maxCoeff() : 0.0;
  }
  bool differences() const { return fused.valid; }       // each row is a coefficient or a difference of two
  // Solves stop once the loss is below this value (a path that ends there).
  double floor = 0.0;

  double value_at(const VectorXd& beta, double lam) const {
    const double f = n * loss.value(X * beta + off);
    return std::isfinite(f) ? f + penalty(beta, lam) : f;
  }

  // Minimizes from P.beta and returns whether the residual passes.
  bool solve(double lam, int max_steps, Point& P, double goal = -1.0) {
    if (!(goal > 0.0)) goal = 0.01 * tol;
    accuracy = goal;
    if (P.z1.size() != p) P.z1 = VectorXd::Zero(p);
    if (P.z.size() != m) P.z = VectorXd::Zero(m);
    VectorXd eta = X * P.beta + off, grad;
    CoxEval ev;
    if (!loss.eval(eta, ev)) return false;
    grad = X.transpose() * ev.grad * (double)n;
    double F = n * ev.value + penalty(P.beta, lam);
    double last = std::numeric_limits<double>::infinity();
    bool refresh = !curved;             // B from the previous solve is tried first
    P.steps = P.hessians = P.general = 0;
    P.kkt = residual(P.beta, grad, P.z1, P.z, lam);
    int flat = 0, wait = 1, still = 0, same = 0;
    bool was_fresh = false;
    double best = P.kkt;
    convex_steps = 0;
    for (; P.steps < max_steps && !(P.kkt <= goal); ++P.steps) {
      Rcpp::checkUserInterrupt();
      if (floor > 0.0 && loss_part(loss, eta) < floor) break;
      if (curved && fixed_hessian<Loss>(0)) { was_fresh = refresh; refresh = false; } else was_fresh = refresh;
      const bool fresh = was_fresh;
      if (refresh) {
        if (!loss.refresh_curvature(eta)) break;
        ++P.hessians;
        curved = true;
        faces.cache.reweighted();
        formed = false; over.reset(); graph.reset(); indexed_graph.reset(); for (auto& s : proximal) s.reset(); for (auto& s : stable) s.reset();
        refresh = false;
      }
      VectorXd r;
      const VectorXd score = ev.grad * (double)n;
      loss.solve_t(score, r);
      if (!((loss.apply_t(r) - score).norm() <= 1e-8 * score.norm()) && score.norm() > 0) {
        if (fresh) break;                 // B cannot represent the gradient
        refresh = true;
        continue;
      }
      const VectorXd y = loss.apply(eta - off) - r;
      const VectorXd eta_from = eta, grad_from = grad;

      VectorXd next, z1 = P.z1, z = P.z;
      bool tangent = true;              // the step minimizes a convex majorizer
      if (!step(y, P.beta, grad, lam, next, z1, z, tangent, P)) {
        if (fresh) break;
        refresh = true;
        continue;
      }
      // Line search on F. For a convex model the slope bounds the decrease;
      // the MCP model of overlapping groups only has to lower F.
      const VectorXd d = next - P.beta, dx = image.size() ? VectorXd(image - (eta - off)) : VectorXd(X * d);
      const double slope = tangent ? grad.dot(d) + majorizer(next, P.beta, lam) - majorizer(P.beta, P.beta, lam) : 0.0;
      const double room = 1e-13 * (1.0 + std::abs(F));
      bool moved = false;
      double t = 1.0;
      for (int h = 0; h < (tangent ? 40 : 6); ++h, t *= 0.5) {
        const VectorXd to = t == 1.0 ? next : VectorXd(P.beta + t * d);
        const double f = n * loss.value(eta + t * dx) + penalty(to, lam);
        if (std::isfinite(f) && f <= F + 1e-4 * t * std::min(0.0, slope) + room) {
          moved = true; P.beta = to; F = f;
          break;
        }
      }
      const bool known = moved && t == 1.0 && image.size() > 0;     // X beta is at hand
      if (!moved && !tangent) {           // tangent steps instead, more of them each time
        refresh = !fresh;
        if (fresh) { convex_steps = wait; wait = std::min(2 * wait, 64); }
        continue;
      }
      if (tangent && convex_steps > 0) --convex_steps;
      P.z1 = z1; P.z = z;
      auto evaluate = [&](bool have = false) {
        if (have) eta = image + off; else eta = X * P.beta + off;
        if (!loss.eval(eta, ev)) return false;
        grad = X.transpose() * ev.grad * (double)n;
        P.kkt = residual(P.beta, grad, P.z1, P.z, lam);
        return true;
      };
      if (!evaluate(known)) return false;
      if (P.kkt <= goal) break;
      // A small residual that no longer falls is at rounding level. Without a
      // fast solver for the rows of D, the model step comes from the general
      // solver, whose accuracy can stop the residual earlier.
      const bool rough = !fused.valid && !(graph && graph->usable) && !(over && over->usable);
      still = P.kkt <= (rough ? tol : 1e-4 * tol) && P.kkt > 0.5 * best ? still + 1 : 0;
      same = rough && P.kkt <= tol && P.kkt > 0.99 * best ? same + 1 : 0;
      best = std::min(best, P.kkt);
      if (same >= 3 || still >= (P.kkt <= 0.01 * tol ? 5 : 20)) break;
      if (!moved) { if (fresh && ++flat > 1) break; refresh = true; continue; }
      // On a graph, minimize F over the current components with its MCP.
      if (mcp > 0 && !grouped && fused.valid && P.kkt > tol) {
        LossOnComponents<Loss> reduced(X, off, loss, formed && AtA.cols() == p ? &AtA : nullptr);
        VectorXd to = P.beta;
        double f = F;
        int systems = 0;
        if (genmcp_face_descend(reduced, p, fused, lam, curvature / mcp, &w, 100, to, f, systems,
                                extra.size() ? &extra : nullptr) && f <= F) {
          P.beta = to; F = f;
          if (!evaluate()) return false;
        }
      }
      if (mcp > 0 && (grouped ? selection.empty() || extra.size() > 0 : !fused.valid) && P.kkt > goal && (t == 1.0 || (rough && P.kkt <= tol))) {
        VectorXd to = P.beta;
        double f = F;
        if (face_newton(lam, to, f, P.steps >= 2) && f <= F) {
          P.beta = to; F = f;
          if (!evaluate()) return false;
          // The duals of the last model have its accuracy; those of the point
          // itself are more accurate once its zero units are the right ones.
          VectorXd exact = P.z;
          if (rough && P.kkt > goal && l1 == 0.0 && face_duals(P.beta, grad, lam, exact)) {
            const double k = residual(P.beta, grad, P.z1, exact, lam);
            if (k < P.kkt) { P.kkt = k; P.z = exact; if (k <= goal) break; }
          }
        }
      }
      refresh = P.kkt > 0.2 * last || t < 1.0;
      if (refresh && mcp > 0 && !grouped && fused.valid)
        refresh = !same_curvature(grad - grad_from, X.transpose() * loss.apply_t(loss.apply(eta - eta_from)));
      last = P.kkt;
    }
    P.loss = loss_part(loss, eta);
    P.objective = n * loss.value(eta) + penalty(P.beta, lam);
    return P.kkt <= tol;
  }

  // The objective and the residual of a point with given duals.
  bool judge(double lam, Point& P) {
    CoxEval ev;
    const VectorXd eta = X * P.beta + off;
    if (!loss.eval(eta, ev)) return false;
    if (P.z1.size() != p) P.z1 = VectorXd::Zero(p);
    P.kkt = residual(P.beta, X.transpose() * ev.grad * (double)n, P.z1, P.z, lam);
    P.loss = loss_part(loss, eta);
    P.objective = n * loss.value(eta) + penalty(P.beta, lam);
    return P.kkt <= tol;
  }

  // Bound on (F(beta) - min F) / F(beta) for the convex penalties; for the
  // MCP, the same bound for its tangent majorizer at beta. For theta in (0, 1],
  // u = grad l and any z with X'u + z1 + D'z = 0, weak duality gives
  //   min F >= theta (l - u'X beta)   when theta z is in the dual set,
  // because l >= 0 has infimum 0 and hence l*(theta u) <= theta l*(u). So
  //   F - min F <= (1 - theta) l + sum_g (r_g ||u_g|| - theta z_g'u_g) + ...
  // z is first corrected to satisfy the equation. Its part in null(D) needs a
  // score of zero there, which a refit over null(D) provides.
  double gap(const Point& P, double lam) {
    const double bad = std::numeric_limits<double>::infinity();
    Base own = base_of(loss);
    const auto Xb = X.topRows(nb);
    VectorXd beta = P.beta, eta = Xb * beta + off.head(nb), z = P.z;
    if (extra.size()) for (int i = 0; i < m; ++i) z(i) -= extra(unit_of(i));   // the dual of the original penalty
    CoxEval ev;
    if (!own.eval(eta, ev)) return bad;
    const double l0 = nb * ev.value;
    double at = l0;
    VectorXd q = Xb.transpose() * ev.grad * (double)nb;
    const VectorXd u = D * beta;
    VectorXd radius(units()), norm(units());
    for (int g = 0; g < units(); ++g) { norm(g) = unit_norm(u, g); radius(g) = slope_at(norm(g), lam * w(g)); }
    // Rows whose dual can differ from zero: penalized units, and units at the
    // boundary of a constraint.
    const double flat = 1e-9 * (1.0 + (m ? u.cwiseAbs().maxCoeff() : 0.0));
    auto held = [&](int i) { const int g = unit_of(i); return radius(g) > 0.0 || (more(g) > 0.0 && norm(g) <= flat); };
    // Units past the MCP knot, or constrained without a penalty.
    const bool partly = mcp > 0.0 || (extra.size() && radius.minCoeff() <= 0.0);
    if (l1 == 0.0) {
      // The directions without a penalty: null(D), and for the MCP also those of
      // the units beyond its knot.
      const Sparse* free = &N;
      Sparse more;
      MatrixXd Xmore;
      if (partly) {
        std::vector<char> fixed(m, 0);
        for (int i = 0; i < m; ++i) fixed[i] = held(i);
        if (zero_basis(fixed, more) && more.cols() < nb) { free = &more; Xmore = Xb * more; } else free = nullptr;
      } else if (N.cols() > 0 && !XN.size()) XN = Xb * N;
      const MatrixXd& Xfree = partly ? Xmore : XN;
      if (free && free->cols() > 0) {
        Base copy = own;
        VectorXd move = VectorXd::Zero(free->cols());
        std::vector<int> all(free->cols());
        std::iota(all.begin(), all.end(), 0);
        eta_refit_columns(Xfree, copy, eta, move, all, 20, 1e-14);
        if (!move.allFinite()) return bad;
        beta += *free * move; eta += Xfree * move;
        if (!own.eval(eta, ev)) return bad;
        at = nb * ev.value;
        q = Xb.transpose() * ev.grad * (double)nb;
      }
      // z <- z - D (D'D)^+ (q + D'z) over the penalized rows.
      std::vector<char> on(m, 1);
      bool all = true;
      for (int i = 0; i < m; ++i) if (!held(i)) { on[i] = 0; all = false; z(i) = 0.0; }
      std::unique_ptr<Rows> part;
      if (!all) part.reset(new Rows(D, &on)); else if (!full_rows) full_rows.reset(new Rows(D, nullptr));
      const Rows& rows = all ? *full_rows : *part;
      if (!rows.ok) return bad;
      VectorXd rho = q + Dt * z;
      for (int it = 0; it < 12; ++it) {
        const double before = rho.cwiseAbs().maxCoeff();
        if (before <= 1e-15 * scale) break;
        const VectorXd zn = z - rows.K * rows.factor.solve(rho);
        const VectorXd rn = q + Dt * zn;
        if (!zn.allFinite() || !(rn.cwiseAbs().maxCoeff() < 0.9 * before)) break;
        z = zn; rho = rn;
      }
    }
    // A dual that exceeds its bound by rounding error is moved to the bound,
    // which can be close to zero (an MCP unit just below its knot, or a
    // direction at a small lambda). The change is part of `rest`.
    if (partly || extra.size()) for (int g = 0; g < units(); ++g) {
      const double a = unit_norm(z, g), r = radius(g);
      if (!(a > r) || a > r + 1e-9 * scale || reversed(z, g)) continue;
      if (grouped) for (int i : G.groups[g]) z(i) *= r / a; else z(g) *= r / a;
    }
    const VectorXd rest = q + Dt * z;             // -z1, or what is left of the equation
    double theta = 1.0;
    for (int g = 0; g < units(); ++g) {
      const double a = unit_norm(z, g), r = radius(g) + (reversed(z, g) ? 2.0 * extra(g) : 0.0);
      if (a > r) theta = std::min(theta, r / a);
    }
    const double r1 = l1 * lam;
    if (l1 > 0.0) { const double a = rest.cwiseAbs().maxCoeff(); if (a > r1) theta = std::min(theta, r1 / a); }
    else if (rest.cwiseAbs().maxCoeff() > (partly ? 1e-7 : 1e-9) * scale) return bad;
    double bound = std::max(0.0, l0 - at) + (1.0 - theta) * at;
    for (int g = 0; g < units(); ++g) bound += std::max(0.0, (radius(g) + (reversed(u, g) ? 2.0 * extra(g) : 0.0)) * norm(g) - theta * unit_dot(z, u, g));
    if (l1 > 0.0) for (int j = 0; j < p; ++j) bound += std::max(0.0, r1 * std::abs(beta(j)) + theta * rest(j) * beta(j));
    else bound += theta * rest.cwiseAbs().dot(beta.cwiseAbs());
    const double F = value_at(P.beta, lam);
    return F > 0.0 ? bound / F : bound;
  }

  int nonzero(const VectorXd& beta) const { int k = 0; for (int j = 0; j < p; ++j) k += beta(j) != 0.0; return k; }

 private:
  const MatrixXd& X;
  Loss loss;
  const VectorXd& off;
  const Sparse& D;
  const Sparse Dt;
  const Sparse& N;
  VectorXd w;
  double l1, mcp, curvature, tol;
  int n, nb, p, m;                      // nb: rows without that of the linear term
  VectorXd extra;                       // for units with a direction, or empty
  GraphSolveScope graph_scope;
  bool grouped = false, formed = false, curved = false;
  VectorXd image;                       // X times the last model step, when it is known
  double column_norm = 0.0;             // the largest norm of a column of X
  double prox_level = 0.0;              // mean squared column norm of B X, the scale of a proximal term
  double accuracy = 1e-8;               // of the model steps, tighter when a solve is repeated for its gap
  int convex_steps = 0;                 // tangent steps before the next MCP model
  double scale = 1.0, null_loss = 0.0;
  GfGroups G;
  FusedRows fused;
  std::vector<int> selection;           // coefficient of each row, for groups of coefficients
  GenlassoFaces faces;
  std::unique_ptr<OverlapFaceSolver> over, stable[3];
  std::unique_ptr<GfFaceSolver> graph, proximal[3];
  std::unique_ptr<GenlassoH0Cache> h0;
  MatrixXd At, XN, AAt, AtA;
  GlmRowIndex index;
  std::unique_ptr<GfFaceSolver> indexed_graph;
  SparseGram sparse;                    // AtA again, when it is sparse
  struct Rows {                         // (K'K + small ridge)^{-1} for rows K of D
    Sparse K;
    Eigen::SimplicialLDLT<Sparse> factor;
    bool ok = false;
    Rows(const Sparse& D, const std::vector<char>* on) : K(D) {
      if (on) K.prune([&](Eigen::Index r, Eigen::Index, double) { return (bool)(*on)[r]; });
      Sparse S = Sparse(K.transpose() * K);
      Sparse I(D.cols(), D.cols());
      I.setIdentity();
      double top = 0.0;
      for (int j = 0; j < S.cols(); ++j) top = std::max(top, S.coeff(j, j));
      S += (1e-10 * std::max(top, 1e-300)) * I;
      factor.compute(S);
      ok = factor.info() == Eigen::Success;
    }
  };
  std::unique_ptr<Rows> full_rows;

  int units() const { return grouped ? G.ng : m; }
  int unit_of(int i) const { return grouped ? G.gid(i) : i; }
  double unit_dot(const VectorXd& a, const VectorXd& b, int g) const {
    if (!grouped) return a(g) * b(g);
    double s = 0.0;
    for (int i : G.groups[g]) s += a(i) * b(i);
    return s;
  }
  double unit_norm(const VectorXd& a, int g) const { return grouped ? std::sqrt(unit_dot(a, a, g)) : std::abs(a(g)); }
  double unit_value(double t, double mu) const {
    if (!(mcp > 0)) return mu * t;
    const double knot = mcp * mu / curvature;
    return t <= knot ? mu * t - 0.5 * curvature * t * t / mcp : 0.5 * mu * knot;
  }
  double slope_at(double t, double mu) const { return mcp > 0 ? std::max(0.0, mu - curvature * t / mcp) : mu; }
  double more(int g) const { return extra.size() ? extra(g) : 0.0; }
  bool reversed(const VectorXd& v, int g) const { return more(g) > 0 && v(grouped ? G.groups[g][0] : g) < 0; }
  // The slope of the penalty of unit g at t, with that of its direction.
  double slope_of(int g, double t, double lam) const { return slope_at(t, lam * w(g)) + more(g); }
  double penalty(const VectorXd& beta, double lam) const {
    const VectorXd u = D * beta;
    double s = l1 > 0 ? l1 * lam * beta.lpNorm<1>() : 0.0;
    for (int g = 0; g < units(); ++g) { const double t = unit_norm(u, g); s += unit_value(t, lam * w(g)) + more(g) * t; }
    return s;
  }
  // The tangent majorizer of the penalty at `from`, up to a constant.
  double majorizer(const VectorXd& beta, const VectorXd& from, double lam) const {
    if (!(mcp > 0)) return penalty(beta, lam);
    const VectorXd u = D * beta, v = D * from;
    double s = 0.0;
    for (int g = 0; g < units(); ++g) s += slope_of(g, unit_norm(v, g), lam) * unit_norm(u, g);
    return s;
  }

  // Largest residual of the optimality conditions: the score equation, the
  // bounds on the duals, and u_g = prox(u_g + tau z_g) for each unit.
  double residual(const VectorXd& beta, const VectorXd& grad, const VectorXd& z1, const VectorXd& z,
                  double lam) const {
    if (!beta.allFinite() || !grad.allFinite() || !z.allFinite() || !z1.allFinite())
      return std::numeric_limits<double>::infinity();
    double res = (grad + z1 + Dt * z).cwiseAbs().maxCoeff() / scale;
    const double r1 = l1 * lam, size = 1.0 + beta.cwiseAbs().maxCoeff();
    if (l1 > 0) for (int j = 0; j < p; ++j) {
      const double v = beta(j) + z1(j), prox = std::copysign(std::max(0.0, std::abs(v) - r1), v);
      res = std::max(res, std::max(std::abs(beta(j) - prox) / size, (std::abs(z1(j)) - r1) / (1.0 + r1)));
    }
    const VectorXd u = D * beta;
    const double k = mcp > 0 ? curvature / mcp : 0.0, tau = k > 0 ? std::min(1.0, 0.5 / k) : 1.0;
    const double most = 1.0 + (m ? u.cwiseAbs().maxCoeff() : 0.0), per = k > 0 ? tau * scale : most;
    for (int g = 0; g < units(); ++g) {
      const double mu = lam * w(g);
      double v2 = 0.0;
      if (grouped) for (int i : G.groups[g]) { const double v = u(i) + tau * z(i); v2 += v * v; }
      else v2 = (u(g) + tau * z(g)) * (u(g) + tau * z(g));
      const double v = std::sqrt(v2), inner = v - tau * more(g);
      double to = inner <= tau * mu ? 0.0 : inner - tau * mu;
      if (k > 0 && to > 0) to = inner <= mu / k ? to / (1.0 - tau * k) : inner;
      const double keep = v > 0 ? to / v : 0.0;
      auto miss = [&](int i) { return std::abs(u(i) - keep * (u(i) + tau * z(i))) / per; };
      if (grouped) for (int i : G.groups[g]) res = std::max(res, miss(i)); else res = std::max(res, miss(g));
      res = std::max(res, (unit_norm(z, g) - mu - more(g)) / (1.0 + mu));
    }
    return res;
  }

  // Columns spanning {beta : (D beta)_i = 0 for the rows i in `zero`}: sums
  // over components for differences, a QR factorization for other rows of a
  // problem of moderate size.
  bool zero_basis(const std::vector<char>& zero, Sparse& out) const {
    std::vector<Eigen::Triplet<double>> t;
    if (fused.valid) {
      std::vector<int> root(p + 1), label(p + 1, -1);
      std::iota(root.begin(), root.end(), 0);
      auto find = [&](int u) { while (root[u] != u) { root[u] = root[root[u]]; u = root[u]; } return u; };
      for (int i = 0; i < m; ++i) if (zero[i]) {
        const int a = fused.single[i] >= 0 ? fused.single[i] : fused.edges.a[i];
        if (a >= 0) root[find(a)] = find(fused.single[i] >= 0 ? p : fused.edges.b[i]);
      }
      int q = 0;
      const int ground = find(p);
      for (int j = 0; j < p; ++j) if (find(j) != ground) {
        int& c = label[find(j)];
        if (c < 0) c = q++;
        t.emplace_back(j, c, 1.0);
      }
      out.resize(p, q);
    } else {
      if (p > 600) return false;
      std::vector<int> at(m, -1);
      int k = 0;
      for (int i = 0; i < m; ++i) if (zero[i]) at[i] = k++;
      MatrixXd C = MatrixXd::Zero(p, k);
      for (int j = 0; j < p; ++j) for (Sparse::InnerIterator it(D, j); it; ++it) if (at[it.row()] >= 0) C(j, at[it.row()]) = it.value();
      int rank = 0;
      MatrixXd Q = MatrixXd::Identity(p, p);
      if (k > 0) {
        Eigen::ColPivHouseholderQR<MatrixXd> qr(C);
        qr.setThreshold(1e-10);
        rank = qr.rank();
        Q = qr.householderQ() * Q;
      }
      for (int c = rank; c < p; ++c) for (int j = 0; j < p; ++j) if (std::abs(Q(j, c)) > 1e-15) t.emplace_back(j, c - rank, Q(j, c));
      out.resize(p, p - rank);
    }
    out.setFromTriplets(t.begin(), t.end());
    return out.cols() > 0;
  }

  // Newton steps on F with the units at zero held there; lowers f and returns
  // true, or returns false. Each norm has a kink at zero, which stops the line
  // search when a unit is about to vanish. With `join`, such units are set to
  // zero where the step passes near it, and the steps continue on the smaller
  // face. The first steps of a solve leave this to the majorizer, whose
  // choices lead to lower objectives on average.
  bool face_newton(double lam, VectorXd& beta, double& f, bool join) {
    const double start = f;
    const bool summed = fixed_hessian<Loss>(0) && p <= 4000;   // one p by p matrix gives each Hessian
    if (summed) { form(); if (AtA.cols() != p) { AtA = design_gram(At); sparse.init(AtA, sparse_gram_shift(X, AtA)); } }
    Loss local = loss;
    std::vector<char> zero(m, 0);
    std::vector<int> on;
    Sparse B;
    Eigen::SparseMatrix<double, Eigen::RowMajor> K;
    MatrixXd Z, W, H;
    VectorXd u, eta, us;
    SymFactor llt;
    CoxEval ev;
    auto hold = [&](int g) { if (grouped) for (int i : G.groups[g]) zero[i] = 1; else zero[g] = 1; };
    // The least squares projection onto the span of `basis`.
    auto project = [&](const Sparse& basis, const VectorXd& v, VectorXd& out) {
      const Sparse S = Sparse(basis.transpose() * basis);
      Eigen::SimplicialLDLT<Sparse> ls(S);
      if (ls.info() != Eigen::Success) return false;
      out = basis * VectorXd(ls.solve(VectorXd(basis.transpose() * v)));
      return out.allFinite();
    };
    auto face = [&](const Sparse& basis) {
      B = basis;
      K = Sparse(D * B);
      if (!summed) Z = X * B;
      on.clear();
      for (int g = 0; g < units(); ++g) if ((w(g) > 0 || more(g) > 0) && !zero[grouped ? G.groups[g][0] : g]) on.push_back(g);
      eta = X * beta + off;
      if (!loss.eval(eta, ev)) return false;
      f = n * ev.value + penalty(beta, lam);
      return true;
    };
    {
      u = D * beta;
      const double small = 1e-7 * (1.0 + (m ? u.cwiseAbs().maxCoeff() : 0.0));
      for (int g = 0; g < units(); ++g) if ((w(g) > 0 || more(g) > 0) && !(unit_norm(u, g) > small)) hold(g);
      Sparse basis;
      if (!zero_basis(zero, basis) || basis.cols() >= n) return false;
      if (!project(basis, beta, beta) || !face(basis)) return false;   // exact zeros in the held units
      if (!(f <= start + 1e-9 * (1.0 + std::abs(start)))) return false;
    }
    double before = std::numeric_limits<double>::infinity();
    bool renew = true;
    int cut = 0;
    for (int it = 0, joins = 0; it < 30 && joins < 200; ++it) {
      const int q = B.cols();
      if (renew) {                      // H is kept while the gradient falls quickly
        if (summed) {
          if (sparse.usable) {
            us = B.transpose() * sparse.u;
            H = MatrixXd(Sparse(B.transpose() * Sparse(sparse.S * B)));
            if (us.squaredNorm() > 0) H.noalias() -= us * us.transpose();
          } else {
            const MatrixXd half = AtA * B;
            H = B.transpose() * half;
          }
        } else {
          if (!local.refresh_curvature(eta)) break;
          W.resize(n, q);
          local.weighted_design(Z, W, true);
          H.setZero(q, q);
          add_gram(H, W.transpose(), (double)n);
          H.triangularView<Eigen::StrictlyUpper>() = H.transpose();
        }
      }
      VectorXd grad = summed ? VectorXd(B.transpose() * (X.transpose() * ev.grad)) : VectorXd(Z.transpose() * ev.grad);
      grad *= (double)n;
      u = D * beta;
      // The Hessian of F, or without its concave part that of the majorizer.
      auto assemble = [&](bool concave, MatrixXd& Q) {
        Q = H;
        std::vector<std::pair<int, double>> a;      // the gradient of the norm
        for (int g : on) {
          const double t = unit_norm(u, g), d1 = slope_of(g, t, lam);
          if (!(d1 > 0) || !(t > 0)) continue;
          a.clear();
          auto row = [&](int i) {
            for (typename decltype(K)::InnerIterator it1(K, i); it1; ++it1) {
              const double v = it1.value() * u(i) / t;
              auto at = std::find_if(a.begin(), a.end(), [&](const std::pair<int, double>& e) { return e.first == it1.col(); });
              if (at == a.end()) a.emplace_back(it1.col(), v); else at->second += v;
              if (grouped) for (typename decltype(K)::InnerIterator it2(K, i); it2; ++it2) Q(it1.col(), it2.col()) += d1 / t * it1.value() * it2.value();
            }
          };
          if (grouped) for (int i : G.groups[g]) row(i); else row(g);
          const double second = (concave ? -curvature / mcp : 0.0) - (grouped ? d1 / t : 0.0);
          for (const auto& e1 : a) {
            if (concave) grad(e1.first) += d1 * e1.second;
            if (second != 0.0) for (const auto& e2 : a) Q(e1.first, e2.first) += second * e1.second * e2.second;
          }
        }
      };
      MatrixXd Q;
      assemble(true, Q);
      const double size = grad.cwiseAbs().maxCoeff();
      if (!(size > 1e-14 * scale) || (it > 3 && size > 0.5 * before && size < 1e-9 * scale)) break;
      if (!renew && !summed && size > 0.2 * before) { renew = true; before = size; continue; }
      renew = false;
      before = size;
      const bool concave = !llt.compute(Q, us, false);
      if (concave) {
        assemble(false, Q);
        if (!llt.compute(Q, us, false)) break;
      }
      const VectorXd s = -llt.solve(grad);
      const double slope = grad.dot(s);
      if (!s.allFinite() || !(slope < 0)) break;
      const VectorXd db = B * s, de = summed ? VectorXd(X * db) : VectorXd(Z * s), du = D * db;
      // Where the step passes near zero in a unit, as a fraction of the step.
      std::vector<std::pair<double, int>> near;
      for (int g : on) {
        const double uu = unit_dot(u, u, g), ud = unit_dot(u, du, g), dd = unit_dot(du, du, g);
        if (!(ud < 0)) continue;
        if (uu - ud * ud / dd <= 0.25 * uu) near.emplace_back(-ud / dd, g);
      }
      double t = 1.0;
      // F is concave in some direction, and a longer step can lower it more.
      if (concave) {
        auto along = [&](double t) { return n * loss.value(eta + t * de) + penalty(beta + t * db, lam); };
        double last = along(1.0);
        for (int h = 0; h < 30 && std::isfinite(last) && last < f; ++h) {
          const double v = along(2.0 * t);
          if (!std::isfinite(v) || !(v < last)) break;
          t *= 2.0; last = v;
        }
      }
      bool moved = false, joined = false;
      for (int h = 0; h < 30; ++h, t *= 0.5) {
        const VectorXd to = beta + t * db;
        const double v = n * loss.value(eta + t * de) + penalty(to, lam);
        const bool lower = std::isfinite(v) && v <= f + 1e-4 * std::min(t, 1.0) * slope + 1e-13 * (1.0 + std::abs(f));
        if (join && h < 12 && std::any_of(near.begin(), near.end(), [&](const std::pair<double, int>& e) { return e.first <= t; })) {
          const std::vector<char> old = zero;
          for (const auto& e : near) if (e.first <= t) hold(e.second);
          Sparse basis;
          VectorXd other;
          if (zero_basis(zero, basis) && project(basis, to, other)) {
            const double vo = n * loss.value(X * other + off) + penalty(other, lam);
            if (std::isfinite(vo) && vo <= f + 1e-4 * std::min(t, 1.0) * slope && (!lower || vo <= v)) {
              beta = other;
              if (!face(basis)) return false;
              joined = moved = true;
              break;
            }
          }
          zero = old;
        }
        if (lower) { beta = to; f = v; moved = true; break; }
      }
      if (!moved) break;
      if (joined) { ++joins; --it; cut = 0; renew = true; before = std::numeric_limits<double>::infinity(); continue; }
      eta = X * beta + off;
      if (!loss.eval(eta, ev)) return false;
      // Short steps: a step of the majorizer decides which units vanish.
      cut = t < 0.5 ? cut + 1 : 0;
      if (cut >= 2) break;
    }
    return f <= start + 1e-13 * (1.0 + std::abs(start));
  }

  // Duals z of the point beta: the slope of the penalty in the units that are
  // not zero, and in the others the smallest change of z that satisfies
  // grad + D'z = 0. These can lie outside their balls when the zero units are
  // not those of a solution, which the residual shows.
  bool face_duals(const VectorXd& beta, const VectorXd& grad, double lam, VectorXd& z) const {
    const VectorXd u = D * beta;
    const double small = 1e-9 * (1.0 + (m ? u.cwiseAbs().maxCoeff() : 0.0));
    std::vector<char> held(m, 0);
    bool any = false;
    for (int i = 0; i < m; ++i) {
      const int g = unit_of(i);
      const double t = unit_norm(u, g);
      if (!(w(g) > 0 || more(g) > 0)) z(i) = 0.0;
      else if (t > small) z(i) = slope_of(g, t, lam) * u(i) / t;
      else held[i] = any = true;
    }
    if (any) {
      const Rows rows(D, &held);
      if (!rows.ok) return false;
      for (int it = 0; it < 3; ++it) z -= rows.K * rows.factor.solve(VectorXd(grad + Dt * z));
    }
    return z.allFinite();
  }

  void form() {                         // B X, for the solvers that need it
    if (formed) return;
    At.resize(n, p);
    loss.weighted_design(X, At, true);
    At *= std::sqrt((double)n);
    if (!grouped) { if (n < p) AAt.noalias() = At * At.transpose(); else { AtA = design_gram(At); h0.reset(new GenlassoH0Cache(&AtA)); } }
    formed = true;
  }

  // One Newton step: the minimizer of the quadratic model with response y.
  bool step(const VectorXd& y, const VectorXd& beta, const VectorXd& grad, double lam, VectorXd& next, VectorXd& z1, VectorXd& z,
            bool& tangent, Point& P) {
    const double itol = std::min(1e-8, std::max(1e-13, accuracy));    // relative to the model
    image.resize(0);
    if (!grouped) {
      VectorXd ww = w;
      const VectorXd u = D * beta;
      if (mcp > 0 || extra.size()) for (int i = 0; i < m; ++i) ww(i) = slope_of(i, std::abs(u(i)), lam) / lam;
      const bool plain = (ww.array() == 1.0).all();
      GenmcpWeightedD WD;
      FusedRows rows;
      if (!plain) { WD = genmcp_scale_rows(D, ww); rows.init(WD.D); }
      const Sparse& Dw = plain ? D : WD.D;
      const FusedRows& fr = plain ? fused : rows;
      const int mw = Dw.rows();
      GenlassoResult r;
      LossFaceDesign<Loss> model(X, loss, y);
      if constexpr (std::is_same<Loss, CoxLoss>::value) {
        if (!(column_norm > 0.0)) column_norm = std::sqrt(X.colwise().squaredNorm().maxCoeff());
        model.longest = column_norm * std::sqrt(loss.h().maxCoeff());      // B'B <= diag(h)
      }
      if (n >= 2 * p && p <= 2000 && (formed || 4 * (u.array() != 0.0).count() > p)) { form(); model.gram = &AtA; }
      const double top = std::max(model.atb.cwiseAbs().maxCoeff(), 1e-300);
      bool ok = fr.valid && genlasso_face_fit(faces, model, Dw, fr.edges, beta, l1 * lam, lam, top, itol, r,
                                              fr.any_single ? &fr.single : nullptr);
      // The MCP leaves large differences unpenalized. The model has no unique
      // minimizer, or a nearly singular Hessian, when the free components
      // outnumber what the curvature determines. A proximal term, which
      // vanishes at a solution, makes the minimizer unique.
      if (!ok && fr.valid && mcp > 0) {
        if (!(prox_level > 0.0)) {
          MatrixXd BX(n, p);
          loss.weighted_design(X, BX, true);
          prox_level = n * BX.squaredNorm() / p;
        }
        for (int k = 0; k < 3 && !ok && prox_level > 0.0; ++k) {
          const LossFaceDesign<Loss> near(X, loss, y, std::sqrt(std::pow(100.0, k - 2) * prox_level), beta);
          const double most = std::max(near.atb.cwiseAbs().maxCoeff(), 1e-300);
          GenlassoFaces own;
          ok = genlasso_face_fit(own, near, Dw, fr.edges, beta, l1 * lam, lam, most, itol, r,
                                 fr.any_single ? &fr.single : nullptr);
        }
      }
      if (!ok) {
        form();
        ++P.general;
        VectorXd z0 = VectorXd::Zero(p + mw);
        z0.head(p) = z1;
        for (int i = 0; i < mw; ++i) {
          const int from = plain ? i : WD.original_row[i];
          z0(p + i) = ww(from) > 0 ? std::max(-lam, std::min(lam, z(from) / ww(from))) : 0.0;
        }
        const Sparse Dwt = Dw.transpose();
        // The active set of the current point often solves the model; the
        // general solver finds the active set otherwise.
        PolishDesign design;
        design.dense = At.data(); design.n = n; design.p = p;
        if (n > p) { design.gram = &AtA; design.aty = &model.atb; }
        auto exact = [&](const VectorXd& from) {
          const GenlassoPolishResult e = genlasso_polish_one(design, y, VectorXd::Ones(n), VectorXd::Zero(n), -1,
              fglm::FamilyParams(), Dw, l1, lam, from, 0.0, itol);
          if (!e.accepted || e.z.size() != p + mw) return false;
          r.beta = e.beta; r.z = e.z; r.kkt = e.kkt;
          return true;
        };
        if (beta.isZero(0.0) || !exact(beta)) {
          // An MCP stage of a graph reaches this only when its free components
          // outnumber the rows of X; the stage then has no unique solution.
          const int cap = mcp > 0 && fr.valid ? 30 : 500;
          for (double loose : {1e-5, itol}) {
            r = ssnal_genlasso_one(At, y, Dw, l1 * lam, lam, beta, z0, 1.0, std::max(loose, itol), cap, cap,
                                   n < p ? &AAt : nullptr, &Dwt, false, nullptr, &model.atb,
                                   n < p ? nullptr : &AtA, n < p ? nullptr : h0.get());
            if (r.beta.allFinite() && exact(VectorXd(r.beta))) break;
          }
          if (!r.beta.allFinite() || !(r.kkt <= 1e-4)) return false;
        }
      }
      next = r.beta;
      if (model.at.size() == p && model.at == next) image = model.image;
      z1 = r.z.head(p);
      z.setZero();
      for (int i = 0; i < mw; ++i) { const int to = plain ? i : WD.original_row[i]; z(to) = ww(to) * r.z(p + i); }
      return true;
    }

    GroupfusedResult r;
    const double eps = 1e-8 * (1.0 + beta.cwiseAbs().maxCoeff());
    GfGroups H = G;                     // weights of the tangent majorizer
    if (mcp > 0 || extra.size()) {
      const VectorXd u = D * beta;
      for (int g = 0; g < G.ng; ++g) H.w(g) = slope_of(g, unit_norm(u, g), lam) / lam;
    }
    // The working quadratic has linear term H beta - grad. Keep the
    // model Hessian only until the next curvature refresh. The gradient,
    // line search and certificate always use the original dense design.
    if constexpr (std::is_same<Loss, GlmProfileLoss>::value) {
      if (index.ready() && !formed) {
        if (!indexed_graph) {
          if (index.curvature(loss.curvature_weights(), p, AtA))
            indexed_graph.reset(new GfFaceSolver(GfFaceSolver::FromGram{}, AtA, AtA * beta - grad, D));
        } else indexed_graph->set_response(AtA * beta - grad);
        if (indexed_graph && indexed_graph->usable) {
          if (beta.isZero(0.0)) indexed_graph->state = GfFaceState();
          else indexed_graph->start(beta, z, H, eps);
          if (indexed_graph->solve(lam, H, itol, r)) { next = r.beta; z = r.z2; return true; }
        }
        indexed_graph.reset();
      }
    }
    form();
    if (!selection.empty()) {
      if (!over) over.reset(new OverlapFaceSolver(At, y, D)); else over->set_response(y);
      if (over->usable) {
        over->start(beta, z, extra.size() ? H : G, eps);
        OverlapCurve curve;
        if (mcp > 0 && !extra.size() && convex_steps == 0 && P.kkt <= 0.05) {   // near the solution
          curve.kind = OverlapCurve::mcp; curve.gamma = mcp; curve.curv = curvature;
          if (over->solve(lam, G, curve, itol, r)) { next = r.beta; z = r.z2; tangent = false; return true; }
          over->start(beta, z, H, eps);
        }
        if (over->solve(lam, H, itol, r)) { next = r.beta; z = r.z2; return true; }
      }
      // Columns that the MCP no longer penalizes can be collinear, as the two
      // parts of a coefficient in a group with a common sign are. The proximal
      // term of the graph solver below is then a multiple of the identity
      // under the design.
      if (mcp > 0 && over->usable && p <= 5000) {
        for (int k = 0; k < 3; ++k) {
          const double rho = std::pow(100.0, k - 2) * At.squaredNorm() / p;
          VectorXd yr(n + p);
          yr << y, std::sqrt(rho) * beta;
          if (!stable[k]) {
            MatrixXd Ar = MatrixXd::Zero(n + p, p);
            Ar.topRows(n) = At;
            Ar.bottomRows(p).diagonal().setConstant(std::sqrt(rho));
            stable[k].reset(new OverlapFaceSolver(Ar, yr, D));
          } else stable[k]->set_response(yr);
          if (!stable[k]->usable) break;
          stable[k]->start(beta, z, H, eps);
          if (stable[k]->solve(lam, H, itol, r)) { next = r.beta; z = r.z2; return true; }
        }
      }
    } else {
      if (!graph) graph.reset(new GfFaceSolver(At, y, D)); else graph->set_response(At.transpose() * y);
      if (graph->usable) {
        if (beta.isZero(0.0)) graph->state = GfFaceState(); else graph->start(beta, z, H, eps);
        if (graph->solve(lam, H, itol, r)) { next = r.beta; z = r.z2; return true; }
        // The MCP leaves large groups unpenalized, and the model has no unique
        // minimizer when these have more free values than X has rows, nor may it
        // with levels that have no observations. A proximal term, which vanishes
        // at a solution, makes it unique.
        for (int k = 0; k < 3; ++k) {
          const double rho = std::pow(100.0, k - 2) * At.squaredNorm() / p;
          if (!proximal[k]) proximal[k].reset(new GfFaceSolver(At, y, D, rho));
          proximal[k]->set_response(At.transpose() * y + rho * beta);
          if (!proximal[k]->usable) break;
          proximal[k]->start(beta, z, H, eps);
          if (proximal[k]->solve(lam, H, itol, r)) { next = r.beta; z = r.z2; return true; }
        }
      }
    }
    ++P.general;
    VectorXd one(1);
    one(0) = lam;
    const int cap = mcp > 0 ? 30 : 500;
    r = ssnal_groupfused_path(At, y, D, G.gid, H.w, one, 1.0, itol, cap, cap)[0];
    if (!r.beta.allFinite() || !(r.kkt <= 1e-4)) return false;
    next = r.beta; z = r.z2;
    return true;
  }
};

// Whether each group has one row, each row is a coefficient or a difference of
// two coefficients, and at least one is a difference.
inline bool single_differences(const Eigen::SparseMatrix<double>& D, const VectorXi& id, int groups) {
  if (id.size() == 0 || groups != id.size()) return false;
  std::vector<char> seen(groups, 0);
  for (int i = 0; i < id.size(); ++i) { if (id(i) < 0 || id(i) >= groups || seen[id(i)]) return false; seen[id(i)] = 1; }
  FusedRows rows;
  rows.init(D);
  if (!rows.valid) return false;
  for (int i = 0; i < D.rows(); ++i) if (rows.single[i] < 0 && rows.edges.a[i] >= 0) return true;
  return false;
}

inline bool signed_groups_enabled() {
  const char* v = std::getenv("SSNAL_SIGNED_GROUPS");
  return !(v && v[0] == '0');
}

// The path. `id` (0-based) groups the rows of D and is empty when each row is
// penalized on its own; uw holds the weights of the groups or rows. l1 is the
// ratio of the lasso part, mcp the MCP parameter (0: none) and curvature its
// scale. stop_rule: dfmax, pmax, fdev, devmax and, if it is not twice the loss
// at the offset, the null deviance.
template <class Loss>
Rcpp::List structured_path(const MatrixXd& X, const Loss& loss, const VectorXd& off, const Eigen::SparseMatrix<double>& D,
                           const Eigen::SparseMatrix<double>& N, const VectorXi& id_, const VectorXd& uw_, double l1,
                           double mcp, double curvature, const VectorXd& lambda, const VectorXd& start, double tol,
                           int max_steps, const Rcpp::NumericVector& stop_rule, const VectorXd& extra_ = VectorXd(),
                           const std::vector<int>& pair = std::vector<int>()) {
  using Fit = StructuredFit<Loss>;
  const int p = X.cols(), m = D.rows(), nl = lambda.size();
  // With directions and the MCP, groups of one row each are solved as rows,
  // 4 to 6 times faster than as groups. Without directions the times are
  // similar, and with the lasso the groups are faster.
  VectorXi id = id_;
  VectorXd uw = uw_, extra = extra_;
  if (mcp > 0.0 && extra_.size() && single_differences(D, id_, (int)uw_.size())) {
    id.resize(0);
    uw.resize(m);
    for (int i = 0; i < m; ++i) uw(i) = uw_(id_(i));
    extra.resize(m);
    for (int i = 0; i < m; ++i) extra(i) = extra_(id_(i));
  }
  Fit fit(X, loss, off, D, N, id, uw, l1, mcp, curvature, tol);
  fit.set_directions(extra);
  PathStop rule;
  rule.dfmax = (int)stop_rule[0]; rule.pmax = (int)stop_rule[1];
  rule.fdev = stop_rule[2]; rule.devmax = stop_rule[3];
  rule.nulldev = stop_rule.size() > 4 ? (double)stop_rule[4] : 2.0 * fit.null_value();
  std::unique_ptr<Fit> majorizer;       // the convex problem of the same D
  if (mcp > 0.0) majorizer.reset(new Fit(X, loss, off, D, N, id, uw, l1, 0.0, curvature, 10.0 * tol));
  if (majorizer) majorizer->set_directions(extra);
  // For Gaussian group MCP, a small residual during an iteration need
  // not imply saturation at a stationary point. Finish that point and
  // include it in the usual PathStop test below. Dropping it here would
  // cause R to repeat the entire path with deviance stopping disabled.
  const bool gaussian_groups = fixed_hessian<Loss>(0) && id.size() && !extra.size();
  if (mcp > 0.0 && rule.devmax <= 1.0 && !gaussian_groups)
    majorizer->floor = fit.floor = 0.5 * (1.0 - rule.devmax) * rule.nulldev;
  MatrixXd B(p, nl), Z(m, nl);
  VectorXd kkt(nl), gap(nl), dev(nl), objective(nl), reversal(nl);
  Rcpp::IntegerVector steps(nl), hessians(nl), general(nl);
  std::vector<char> ever(p, 0);
  typename Fit::Point at, convex;
  at.beta = convex.beta = start;
  int done = 0;
  bool settled = false;
  // Groups of coefficients with constraints on signs have a solver of their own.
  using Direct = SignedGroups<base_loss_t<Loss>>;
  std::unique_ptr<Direct> direct;
  VectorXd warm, hull;
  bool away = false;                  // no finite minimizer was found
  Rcpp::LogicalVector unbounded(nl);
  if (extra.size() && l1 == 0.0 && !pair.empty() && signed_groups_enabled()) {
    const int nb = X.rows() - 1;
    direct.reset(new Direct(X.topRows(nb), base_of(loss), off.head(nb), D, id_, uw_, extra_, pair, mcp > 0 ? curvature / mcp : 0.0));
    if (direct->valid) { warm = direct->from(start); hull = warm; } else direct.reset();
  }
  auto quick = [&](double lam, typename Fit::Point& P) {
    if (!direct) return false;
    double F = 0.0;
    int used = 0;
    const VectorXd before = warm;
    bool ok = direct->solve(lam, mcp > 0, warm, F, used);
    away = direct->unbounded;
    if (mcp > 0) {                      // and from the solution of the convex problem
      double f = 0.0;
      const bool convex_ok = direct->solve(lam, false, hull, f, used);
      if (convex_ok) {
        VectorXd other = hull;
        if (direct->solve(lam, true, other, f, used) && (!ok || f < F - 1e-7 * (1.0 + std::abs(F)))) { warm = other; F = f; ok = true; }
      }
    }
    P.steps = used; P.hessians = P.general = 0;
    away = away && !ok;
    if (!ok && !away) return false;
    P.z1 = VectorXd::Zero(p);
    direct->expand(warm, lam, mcp > 0, P.beta, P.z);
    const bool passed = fit.judge(lam, P);
    if (!ok) warm = before;
    return ok && passed;
  };
  for (int j = 0; j < nl; ++j) {
    const VectorXd from = at.beta;
    const bool solved = quick(lambda(j), at);
    unbounded[j] = away;
    bool ok = solved || (!away && fit.solve(lambda(j), max_steps, at));
    if (at.loss < fit.floor && done > 0) break;   // the MCP path ends close to saturation
    // A second solve: from the head when the first fails, and for the MCP,
    // whose stationary point depends on the start, from the solution of the
    // convex problem (the lower objective is kept).
    // The MCP of differences needs none while its solution stays the same and
    // the second solve did not improve on it the last time. For other rows
    // this shortcut raised the objective by up to 0.9%.
    if (solved || away) {
    } else if (mcp > 0.0 ? !(ok && at.steps == 0 && settled && fit.differences()) : !ok && from != start) {
      typename Fit::Point other;
      other.beta = start;
      if (mcp > 0.0) {
        majorizer->solve(lambda(j), max_steps, convex);
        at.steps += convex.steps; at.hessians += convex.hessians; at.general += convex.general;
        other.beta = convex.beta;
      }
      const bool passed = fit.solve(lambda(j), max_steps, other);
      const double margin = 1e-7 * (1.0 + std::abs(at.objective));
      const int spent = at.steps + other.steps, used = at.hessians + other.hessians, general = at.general + other.general;
      settled = !(passed != ok ? passed : other.objective < at.objective - margin);
      if (!settled) { ok = passed; at = other; }
      at.steps = spent; at.hessians = used; at.general = general;
    }
    if (direct && !solved && !away) warm = direct->from(at.beta);
    at.gap = fit.gap(at, lambda(j));
    // A residual within the tolerance can leave a larger duality gap.
    for (double goal = 1e-4 * tol; ok && !(at.gap <= tol) && goal > 1e-13; goal *= 1e-2) {
      typename Fit::Point next = at;
      const bool passed = fit.solve(lambda(j), max_steps, next, goal);
      const int spent = at.steps + next.steps, used = at.hessians + next.hessians, general = at.general + next.general;
      const bool better = passed && next.kkt < at.kkt;
      if (better) next.gap = fit.gap(next, lambda(j));
      if (better && next.gap < at.gap) at = next;
      at.steps = spent; at.hessians = used; at.general = general;
      if (!better) break;
    }
    B.col(j) = at.beta; Z.col(j) = at.z;
    kkt(j) = at.kkt; gap(j) = at.gap; dev(j) = 2.0 * at.loss; objective(j) = at.objective; reversal(j) = fit.reversal(at.beta);
    steps[j] = at.steps; hessians[j] = at.hessians; general[j] = at.general;
    ++done;
    int df = 0, seen = 0;
    for (int i = 0; i < p; ++i) if (at.beta(i) != 0.0) { ++df; ever[i] = 1; }
    for (char e : ever) seen += e;
    VectorXd duals(p + m);
    duals << at.z1, at.z;
    const bool hold = id_.size() == 0 && mcp == 0.0 &&
        rule.first_face(genlasso_face_signature(duals, p, l1 * lambda(j), lambda(j)), ok);
    if (rule.should_stop(df, seen, dev(j), ok, hold)) break;
  }
  auto cut = [&](const VectorXd& v) { return VectorXd(v.head(done)); };
  auto cuti = [&](const Rcpp::IntegerVector& v) { return Rcpp::IntegerVector(v.begin(), v.begin() + done); };
  return Rcpp::List::create(Rcpp::Named("beta") = MatrixXd(B.leftCols(done)), Rcpp::Named("dual") = MatrixXd(Z.leftCols(done)),
                            Rcpp::Named("kkt") = cut(kkt), Rcpp::Named("gap") = cut(gap), Rcpp::Named("dev") = cut(dev),
                            Rcpp::Named("objective") = cut(objective), Rcpp::Named("nulldev") = 2.0 * fit.null_value(),
                            Rcpp::Named("steps") = cuti(steps), Rcpp::Named("hessians") = cuti(hessians),
                            Rcpp::Named("general") = cuti(general), Rcpp::Named("reversal") = cut(reversal),
                            Rcpp::Named("unbounded") = Rcpp::LogicalVector(unbounded.begin(), unbounded.begin() + done));
}

}  // namespace sparsenal
#endif
