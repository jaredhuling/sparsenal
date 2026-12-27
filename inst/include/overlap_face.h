#ifndef SPARSENAL_OVERLAP_FACE_H
#define SPARSENAL_OVERLAP_FACE_H
// Active-set Newton solver for the direct overlapping group penalties,
//   1/2 ||X b - y||^2 + sum_g phi(||b_g||; m_g),   m_g = lam w_g,
// where the groups may share coefficients (D of overlap_group_matrix(), whose
// rows each select one coefficient) and phi is the lasso, MCP or TWIN curve.
// The rows may be scaled: with entry a_i in row i, b_g has the elements
// a_i b_col(i), and the multipliers z act on the coefficients through a_i z_i.
//
// A coefficient is free when none of its groups is at zero. While the other
// groups stay away from zero the objective is smooth in the free coefficients,
// and Newton steps with a line search minimize it. A group that shrinks toward
// zero is set to zero when that does not raise the objective. At the minimum,
// vectors z_g on the zero groups with sum_g z_g = X'(y - X b) and
// ||z_g|| <= phi'(0+; m_g) certify the point. Cyclic projections find them, or
// leave a residual along which the objective decreases once some groups are
// released. The objective never increases, so with a nonconvex phi the result
// is a stationary point no worse than the start.
#include <Eigen/SparseCholesky>
#include "groupfused_face.h"
#include "penalty_twin.h"

namespace sparsenal {

// SSNAL_NO_OVERLAP_FACE=1 keeps the previous engines.
inline bool overlap_face_enabled() {
  const char* e = std::getenv("SSNAL_NO_OVERLAP_FACE");
  return !(e && e[0] == '1') && gf_beta_switch() == -1;
}

struct OverlapCurve {
  enum Kind { lasso, mcp, twin } kind = lasso;
  double gamma = 3.0, curv = 1.0;      // MCP: gamma and the loss curvature c (groupfused_mcp.h)
  TwinPenalty pen{1, 1.0};             // TWIN shape
  double value(double t, double m) const {
    if (kind == lasso) return m * t;
    if (kind == twin) return m * pen.rho(t);
    const double knot = gamma * m / curv;
    return t < knot ? m * t - 0.5 * curv * t * t / gamma : 0.5 * m * knot;
  }
  double slope0(double m) const { return kind == twin ? 2.0 * m / pen.tau : m; }
  double d1(double t, double m) const {
    if (kind == lasso) return m;
    return kind == twin ? m * pen.rho_prime(t) : std::max(0.0, m - curv * t / gamma);
  }
  double d2(double t, double m) const {
    if (kind == lasso) return 0.0;
    if (kind == twin) return m * pen.rho_second(t);
    return t < gamma * m / curv ? -curv / gamma : 0.0;
  }
};

// The coefficient selected by each row of D and its entry there; false when a
// row has no entry or several.
bool overlap_rows(const Eigen::SparseMatrix<double>& D, std::vector<int>& col, VectorXd& entry);
#ifdef SPARSENAL_DEFINE_OVERLAP
bool overlap_rows(const Eigen::SparseMatrix<double>& D, std::vector<int>& col, VectorXd& entry) {
  col.assign(D.rows(), -1);
  entry = VectorXd::Zero(D.rows());
  for (int j = 0; j < D.outerSize(); ++j)
    for (Eigen::SparseMatrix<double>::InnerIterator it(D, j); it; ++it) {
      if (it.value() == 0.0) continue;
      if (!std::isfinite(it.value()) || col[it.row()] >= 0) return false;
      col[it.row()] = j; entry(it.row()) = it.value();
    }
  for (int j : col) if (j < 0) return false;
  return !col.empty();
}
#endif

// The minimizer of ||u - a z||^2 (elementwise product) over ||z|| <= r, r > 0.
// At the boundary z = a u / (a^2 + t) with t >= 0 the root of ||z|| = r.
void overlap_ball_step(const VectorXd& a, const VectorXd& u, double r, VectorXd& z);
#ifdef SPARSENAL_DEFINE_OVERLAP
void overlap_ball_step(const VectorXd& a, const VectorXd& u, double r, VectorXd& z) {
  z = u.cwiseQuotient(a);
  if (z.norm() <= r) return;
  const Eigen::ArrayXd a2 = a.array().square(), w = (a.array() * u.array()).square();
  // ||z|| is between |a u| / (max a^2 + t) and |a u| / (min a^2 + t), and Newton
  // steps on 1/||z||, which is concave in t, increase to the root.
  double t = std::max(0.0, std::sqrt(w.sum()) / r - a2.maxCoeff());
  for (int it = 0; it < 100; ++it) {
    const Eigen::ArrayXd d = a2 + t;
    const double q = (w / d.square()).sum(), size = std::sqrt(q);
    const double step = (size / r - 1.0) * q / (w / d.cube()).sum();
    if (!(step > 1e-15 * (t + a2.minCoeff()))) break;
    t += step;
  }
  z = (a.array() * u.array() / (a2 + t)).matrix();
  const double size = z.norm();
  if (size > r) z *= r / size;
}
#endif

class OverlapFaceSolver {
 public:
  bool usable = false;
  int newton_steps = 0;
  double accuracy = 0;                           // looser relative accuracy for inner solves, 0 = full

  // Every row of D selects one coefficient.
  template <class Mat, class Vec>
  OverlapFaceSolver(const Mat& X_, const Vec& y_, const Eigen::SparseMatrix<double>& D) {
    if (!overlap_face_enabled() || X_.cols() != D.cols() || (double)X_.rows() * X_.cols() > 2e8) return;
    std::vector<int> all(X_.cols());
    for (size_t j = 0; j < all.size(); ++j) all[j] = j;
    std::vector<int> rows;
    VectorXd a;
    if (overlap_rows(D, rows, a)) init(X_, y_, all, rows, a);
  }
  // Coefficient j multiplies column phys_[j] of X, and row i of the penalty
  // selects coefficient rows[i] with entry a[i]. Latent groups have a
  // coefficient per copy.
  template <class Mat, class Vec>
  OverlapFaceSolver(const Mat& X_, const Vec& y_, const std::vector<int>& phys_, const std::vector<int>& rows,
                    const VectorXd& a) {
    init(X_, y_, phys_, rows, a);
  }
  // A new response with the same design keeps the cross products.
  void set_response(const VectorXd& y_) {
    if (!X.size()) return;              // the constructor did not accept the problem
    y = y_;
    Xty = tmult(y);
    scale = Xty.cwiseAbs().maxCoeff();
    usable = Xty.allFinite();
  }

  // Start from beta with the groups of norm at most eps at zero.
  void start(const VectorXd& beta, const VectorXd& z, const GfGroups& G, double eps) {
    b = beta; dual = z;
    active.assign(G.ng, 0);
    for (int g = 0; g < G.ng; ++g) active[g] = norm(b, G.groups[g]) > eps;
  }
  void reset() { active.clear(); }

  bool solve(double lam, const GfGroups& G, double tol, GroupfusedResult& fit) {
    return solve(lam, G, OverlapCurve(), tol, fit);
  }

  bool solve(double lam, const GfGroups& G, const OverlapCurve& phi, double tol, GroupfusedResult& fit) {
    if (!usable || !(lam > 0) || !std::isfinite(lam)) return false;
    if (!setup(G)) { usable = false; return false; }
    // An attempt from the last solution can stop on rounding error, for instance
    // when some coefficients have no observations. A convex problem is then
    // solved once more from zero.
    for (bool again = !active.empty() && phi.kind == OverlapCurve::lasso; ; again = false) {
      if (active.empty()) {
        active.assign(G.ng, 0);
        b = VectorXd::Zero(p); dual = VectorXd::Zero(col.size());
      }
      if (descend(lam, G, phi, tol, fit)) return true;
      reset();                                   // nothing is kept from a failed attempt
      if (!again) return false;
    }
  }

 private:
  MatrixXd X;
  VectorXd y, Xty, b, dual;
  int n = 0, p = 0, checked = -1;
  double scale = 0;
  std::vector<int> phys;                         // column of X of each coefficient
  std::vector<int> col;                          // coefficient selected by each row of D
  VectorXd ent, ent2;                            // the entry of each row and its square
  std::vector<char> plain;                       // groups whose entries are all 1
  std::vector<char> active;
  // Cross products of the columns that have been free, extended when needed.
  std::vector<int> where;
  MatrixXd Xc, gram;
  int cached = 0;

  template <class Mat, class Vec>
  void init(const Mat& X_, const Vec& y_, const std::vector<int>& phys_, const std::vector<int>& rows, const VectorXd& a) {
    if (rows.empty() || a.size() != (int)rows.size() || !a.allFinite() || a.cwiseAbs().minCoeff() == 0 || phys_.empty() || X_.rows() != y_.size()) return;
    phys = phys_; col = rows; ent = a; ent2 = a.cwiseAbs2();
    p = phys.size();
    X = X_; n = X.rows();
    where.assign(X.cols(), -1);
    set_response(y_);
  }
  VectorXd mult(const VectorXd& v) const {       // the design times coefficients
    VectorXd u = VectorXd::Zero(X.cols());
    for (int j = 0; j < p; ++j) u(phys[j]) += v(j);
    return X * u;
  }
  VectorXd tmult(const VectorXd& r) const {
    const VectorXd u = X.transpose() * r;
    VectorXd v(p);
    for (int j = 0; j < p; ++j) v(j) = u(phys[j]);
    return v;
  }

  double norm(const VectorXd& v, const std::vector<int>& rows) const {
    double s = 0;
    for (int i : rows) s += ent2(i) * v(col[i]) * v(col[i]);
    return std::sqrt(s);
  }

  bool setup(const GfGroups& G);

  void cache(const std::vector<int>& F);

  // Vectors z on the zero groups with sum_g D_g'z_g = h on their coefficients and
  // ||z_g|| <= r_g, by cyclic projection. Returns true when found, up to eps.
  // Otherwise v = h - sum_g D_g'z_g is close to the minimizer of
  // 1/2 ||v - h||^2 + sum_g r_g ||D_g v||, a direction in which to leave zero.
  bool project(const GfGroups& G, const VectorXd& h, const VectorXd& r, double eps, VectorXd& z, VectorXd& v) const;

  // The same problem by a proximal method of multipliers with Newton steps:
  // minimize sum_g dist(z_g, ball_g)^2 / 2 + e/2 ||z - z0||^2 subject to
  // sum_g D_g'z_g = h, through its smooth dual in one multiplier u per coefficient.
  // Returns 1 when z is found, 0 with a direction v = u that rules it out
  // (h'u > sum_g r_g ||D_g u||), and -1 when undecided.
  int project_newton(const GfGroups& G, const VectorXd& h, const VectorXd& r, double eps, VectorXd& z, VectorXd& v) const;

  // The smooth problem on the free coefficients F at x: value, gradient, and
  // the Newton system, whose penalty part is diag(d) - U U' with one column of
  // U per group.
  struct Face {
    std::vector<int> F, id;                      // free coefficients; active penalized groups
    std::vector<std::vector<int>> in;            // positions in F of each group
    std::vector<VectorXd> sq;                    // squared entries of the rows of D there
    VectorXd c, m;
    // X_F'X_F, or, when the reduced system is used, a matrix with the cross
    // products of the distinct columns of X_F, whose column at[i] belongs to i.
    MatrixXd Q, Xf;
    std::vector<int> at;
    VectorXd up(const VectorXd& v) const {
      VectorXd u = VectorXd::Zero(Xf.cols());
      for (int i = 0; i < v.size(); ++i) u(at[i]) += v(i);
      return Xf * u;
    }
    VectorXd down(const VectorXd& w) const {
      const VectorXd u = Xf.transpose() * w;
      VectorXd v(at.size());
      for (int i = 0; i < v.size(); ++i) v(i) = u(at[i]);
      return v;
    }
    bool reduced = false;
    OverlapCurve phi;
    double norm(const VectorXd& x, size_t u) const {
      double s = 0;
      for (size_t l = 0; l < in[u].size(); ++l) s += sq[u](l) * x(in[u][l]) * x(in[u][l]);
      return std::sqrt(s);
    }
    double value(const VectorXd& x) const {
      double f = (reduced ? 0.5 * up(x).squaredNorm() : 0.5 * x.dot(Q * x)) - c.dot(x);
      for (size_t u = 0; u < in.size(); ++u) f += phi.value(norm(x, u), m(u));
      return f;
    }
    VectorXd gradient(const VectorXd& x) const {
      VectorXd g = reduced ? down(up(x)) : VectorXd(Q * x);
      g -= c;
      for (size_t u = 0; u < in.size(); ++u) {
        const double t = norm(x, u);
        if (!(t > 0)) continue;
        const double k = phi.d1(t, m(u)) / t;
        for (size_t l = 0; l < in[u].size(); ++l) g(in[u][l]) += k * sq[u](l) * x(in[u][l]);
      }
      return g;
    }
    // Penalty curvature of group u, with S the diagonal of `sq`: a S - e S x x' S,
    // a = phi'(t)/t and e = (a - phi''(t)) / t^2. `flat` keeps only what is convex: the quadratic
    // majorizer of a concave curve.
    void curvature(const VectorXd& x, size_t u, bool flat, double& a, double& e) const {
      const double t = norm(x, u);
      a = t > 0 ? phi.d1(t, m(u)) / t : 0.0;
      e = t > 0 ? (a - phi.d2(t, m(u))) / (t * t) : 0.0;
      if (flat) { a = std::max(a, 0.0); e = 0.0; }
    }
  };

  // Newton direction s. `bent` reports steps taken with an indefinite Hessian.
  static bool newton(const Face& P, const VectorXd& x, const VectorXd& grad, double unit, VectorXd& s, bool& bent);

  // The step with H = diag(d) + X_F'X_F - U U' through matrices of the size of
  // the sample and of the number of groups.
  static bool reduced_step(const Face& P, const VectorXd& x, const VectorXd& grad, bool flat, double unit, VectorXd& s);

  bool descend(double lam, const GfGroups& G, const OverlapCurve& phi, double tol, GroupfusedResult& fit);

  // Groups with a norm far below the largest slow the Newton steps. Each is
  // set to zero once, when the objective does not change; the dual check
  // releases it again if it belongs to the solution.
  bool negligible(const Face& P, std::vector<char>& tested, VectorXd& x, double f);

  double objective(const GfGroups& G, const VectorXd& m, const OverlapCurve& phi, const VectorXd& a) const;

  // Along s a group with one coefficient reaches zero at a breakpoint of the
  // objective, which is convex for the lasso curve. When the best breakpoint
  // lowers the objective and is no worse than the full step, x moves there and
  // the group is set to zero. Where the loss is flat, as for times without
  // observations, the minimizer is a breakpoint, the step is very long, and
  // halving it would not reach that point.
  bool breakpoint(const Face& P, const VectorXd& s, VectorXd& x, double f);

  // Release zero groups along v: among a few sets of the groups that v changes
  // most, the one with the largest decrease gain^2 / (2 ||X u||^2).
  bool release(const GfGroups& G, const VectorXd& m, const VectorXd& radius, const OverlapCurve& phi,
               const VectorXd& h, const VectorXd& v, int& blind, double bar = R_PosInf);

  // gf_certificate for rows that select one coefficient.
  GroupfusedCertificate certificate(const GfGroups& G, double lam, const VectorXd& z, const VectorXd& grad) const;
};
#ifdef SPARSENAL_DEFINE_OVERLAP
bool OverlapFaceSolver::setup(const GfGroups& G) {                // no group may list a coefficient twice
  if (checked == G.ng) return true;
  std::vector<int> last(p, -1);
  for (int g = 0; g < G.ng; ++g) for (int i : G.groups[g]) {
    if (last[col[i]] == g) return false;
    last[col[i]] = g;
  }
  plain.assign(G.ng, 1);
  for (int g = 0; g < G.ng; ++g) for (int i : G.groups[g]) if (ent(i) != 1.0) plain[g] = 0;
  checked = G.ng;
  return true;
}
#endif
#ifdef SPARSENAL_DEFINE_OVERLAP
GroupfusedCertificate OverlapFaceSolver::certificate(const GfGroups& G, double lam, const VectorXd& z, const VectorXd& grad) const {
  std::vector<Eigen::Triplet<double>> tr;
  for (int i = 0; i < (int)col.size(); ++i) tr.emplace_back(i, col[i], ent(i));
  Eigen::SparseMatrix<double> D(col.size(), p);
  D.setFromTriplets(tr.begin(), tr.end());
  return gf_certificate(b, grad, D, G, lam, z, scale);
}
#endif
#ifdef SPARSENAL_DEFINE_OVERLAP
double OverlapFaceSolver::objective(const GfGroups& G, const VectorXd& m, const OverlapCurve& phi, const VectorXd& a) const {
  double f = 0.5 * (mult(a) - y).squaredNorm();
  for (int g = 0; g < G.ng; ++g) if (m(g) > 0) f += phi.value(norm(a, G.groups[g]), m(g));
  return f;
}
#endif
#ifdef SPARSENAL_DEFINE_OVERLAP
bool OverlapFaceSolver::release(const GfGroups& G, const VectorXd& m, const VectorXd& radius, const OverlapCurve& phi,
             const VectorXd& h, const VectorXd& v, int& blind, double bar) {
  VectorXd size = VectorXd::Zero(G.ng);
  for (int g = 0; g < G.ng; ++g) if (!active[g]) size(g) = norm(v, G.groups[g]) / radius(g);
  const double top = size.maxCoeff();
  if (!(top > 0)) return false;
  double best = 0, step = 0;
  VectorXd dir;
  std::vector<int> pick;
  size_t last = 0;
  for (double cut : {0.5, 0.2, 0.05, 0.01, 1e-4, 0.0}) {
    if (cut < 0.01 && !pick.empty()) break;    // groups far below the largest only if needed
    std::vector<int> set;
    VectorXd u = v;
    for (int g = 0; g < G.ng; ++g) if (!active[g]) {
      if (size(g) > cut * top) set.push_back(g); else for (int i : G.groups[g]) u(col[i]) = 0;
    }
    if (set.size() == last) continue;
    last = set.size();
    double support = 0;
    for (int g : set) support += radius(g) * norm(u, G.groups[g]);
    const double gain = h.dot(u) - support;
    if (!(gain > 0)) continue;
    double curve = mult(u).squaredNorm();
    for (int g = 0; g < G.ng; ++g) if (active[g] && m(g) > 0) {   // active groups that share coefficients
      const double t = norm(b, G.groups[g]), a = norm(u, G.groups[g]);
      if (t > 0 && a > 0) curve += std::max(0.0, phi.d1(t, m(g))) * a * a / t;
    }
    if (curve > 0 && gain * gain / curve > best) { best = gain * gain / curve; step = gain / curve; dir = u; pick = set; }
  }
  if (pick.empty()) return false;
  const bool strict = std::isfinite(bar);      // the objective has to fall below this value
  const double f0 = strict ? bar - 1e-14 * std::abs(bar) : objective(G, m, phi, b);
  for (int k = 0; k < 40; ++k, step *= 0.5) {
    const VectorXd next = b + step * dir;
    const double f = objective(G, m, phi, next);
    // A decrease below the resolution of the objective is accepted a few times.
    if (f < f0 || (!strict && k == 0 && f <= f0 + 1e-14 * std::abs(f0) && ++blind <= 10)) {
      b = next;
      for (int g : pick) if (norm(b, G.groups[g]) > 0) active[g] = 1;
      return true;
    }
  }
  return false;
}
#endif
#ifdef SPARSENAL_DEFINE_OVERLAP
bool OverlapFaceSolver::negligible(const Face& P, std::vector<char>& tested, VectorXd& x, double f) {
  const int q = P.in.size();
  if (!q) return false;
  VectorXd t(q);
  for (int u = 0; u < q; ++u) t(u) = P.norm(x, u);
  std::vector<int> set;
  for (int u = 0; u < q; ++u) if (t(u) <= 1e-6 * t.maxCoeff() && !tested[P.id[u]]) set.push_back(u);
  if (set.empty()) return false;
  VectorXd xn = x;
  for (int u : set) { tested[P.id[u]] = 1; for (int i : P.in[u]) xn(i) = 0; }
  if (!(P.value(xn) <= f + 1e-14 * std::abs(f))) return false;
  x = xn;
  for (int u : set) active[P.id[u]] = 0;
  return true;
}
#endif
#ifdef SPARSENAL_DEFINE_OVERLAP
bool OverlapFaceSolver::breakpoint(const Face& P, const VectorXd& s, VectorXd& x, double f) {
  const int k = x.size(), q = P.in.size();
  std::vector<std::pair<double, int>> at;
  for (int u = 0; u < q; ++u) if (P.in[u].size() == 1) {
    const int i = P.in[u][0];
    const double t = -x(i) / s(i);
    if (t > 0 && t <= 1) at.emplace_back(t, u);
  }
  if (at.empty()) return false;
  std::sort(at.begin(), at.end());
  // From the residuals: the cross products lose the small change of the loss.
  VectorXd r = -y, Xs = VectorXd::Zero(n);
  for (int i = 0; i < k; ++i) { r.noalias() += x(i) * X.col(phys[P.F[i]]); Xs.noalias() += s(i) * X.col(phys[P.F[i]]); }
  const double q1 = Xs.dot(r), q2 = Xs.squaredNorm();
  MatrixXd e = MatrixXd::Zero(3, q);           // squared norm, cross product and squared norm of the step
  for (int u = 0; u < q; ++u) for (size_t l = 0; l < P.in[u].size(); ++l) {
    const int i = P.in[u][l];
    e(0, u) += P.sq[u](l) * x(i) * x(i); e(1, u) += P.sq[u](l) * x(i) * s(i); e(2, u) += P.sq[u](l) * s(i) * s(i);
  }
  auto change = [&](double t) {                // of the objective
    double v = t * q1 + 0.5 * t * t * q2;
    for (int u = 0; u < q; ++u) {
      const double more = t * (2 * e(1, u) + t * e(2, u)), sum = std::sqrt(std::max(0.0, e(0, u) + more)) + std::sqrt(e(0, u));
      if (sum > 0) v += P.m(u) * more / sum;
    }
    return v;
  };
  size_t lo = 0, hi = at.size() - 1;
  while (lo < hi) {
    const size_t mid = (lo + hi) / 2;
    if (change(at[mid].first) <= change(at[mid + 1].first)) hi = mid; else lo = mid + 1;
  }
  const double t = at[lo].first, gain = change(t);
  if (!(gain < 0) || gain > change(1.0)) return false;
  VectorXd xn = x + t * s;
  xn(P.in[at[lo].second][0]) = 0;
  if (!(P.value(xn) <= f + 1e-12 * std::abs(f))) return false;
  x = xn;
  active[P.id[at[lo].second]] = 0;
  return true;
}
#endif
#ifdef SPARSENAL_DEFINE_OVERLAP
bool OverlapFaceSolver::descend(double lam, const GfGroups& G, const OverlapCurve& phi, double tol, GroupfusedResult& fit) {
  const int rows = col.size();
  const VectorXd m = lam * G.w;
  VectorXd radius(G.ng);
  for (int g = 0; g < G.ng; ++g) { radius(g) = phi.slope0(m(g)); if (!(m(g) > 0)) active[g] = 1; }
  const double unit = 1 + scale;
  const double target = accuracy > 0 ? accuracy : std::max(1e-12, std::min(1e-10, 0.01 * tol));
  const double slack = std::max(1e-10, 0.1 * target);
  const bool convex = phi.kind == OverlapCurve::lasso;
  int steps = 0, blind = 0;
  std::vector<char> tested(G.ng, 0);           // negligible groups set to zero once
  std::vector<char> left(G.ng, 0);             // coefficients that a step took past zero
  for (int pass = 0; pass < 1000; ++pass) {
    Rcpp::checkUserInterrupt();
    std::vector<char> zero(p, 0);
    for (int g = 0; g < G.ng; ++g) if (!active[g]) for (int i : G.groups[g]) zero[col[i]] = 1;
    Face P;
    P.phi = phi;
    for (int j = 0; j < p; ++j) { if (zero[j]) b(j) = 0; else P.F.push_back(j); }
    bool dropped = false;
    for (int g = 0; g < G.ng; ++g) if (active[g] && m(g) > 0) {
      if (norm(b, G.groups[g]) > 0) P.id.push_back(g); else { active[g] = 0; dropped = true; }
    }
    if (dropped) continue;
    const int k = P.F.size(), q = P.id.size();
    std::vector<int> at(p, -1);
    for (int i = 0; i < k; ++i) at[P.F[i]] = i;
    P.in.resize(q); P.m.resize(q); P.sq.resize(q);
    for (int u = 0; u < q; ++u) {
      P.m(u) = m(P.id[u]);
      std::vector<double> e2;
      for (int i : G.groups[P.id[u]]) if (at[col[i]] >= 0) { P.in[u].push_back(at[col[i]]); e2.push_back(ent2(i)); }
      P.sq[u] = Eigen::Map<const VectorXd>(e2.data(), e2.size());
    }
    P.c.resize(k);
    VectorXd x(k), grad, s;
    for (int i = 0; i < k; ++i) { P.c(i) = Xty(P.F[i]); x(i) = b(P.F[i]); }
    // Distinct columns of X among the free coefficients.
    std::vector<int> slot(X.cols(), -1), cols;
    P.at.resize(k);
    for (int i = 0; i < k; ++i) {
      int& c = slot[phys[P.F[i]]];
      if (c < 0) { c = cols.size(); cols.push_back(phys[P.F[i]]); }
      P.at[i] = c;
    }
    const double kd = k, cd = cols.size(), nd = std::min<double>(n, cd), qd = q;
    P.reduced = kd * kd * kd / 3 > nd * nd * (cd + nd / 3) + qd * qd * (nd + qd / 3);
    if (P.reduced) {
      const int c = cols.size();
      bool small = c < n;                      // the Cholesky factor of the cross products replaces X
      if (small) {
        cache(P.F);
        MatrixXd C(c, c);
        for (int j = 0; j < c; ++j) for (int i = 0; i < c; ++i) C(i, j) = gram(where[cols[i]], where[cols[j]]);
        const Eigen::LLT<MatrixXd> L(C);
        small = L.info() == Eigen::Success && L.rcond() > 1e-13;
        if (small) P.Xf = L.matrixU();
      }
      if (!small) {
        P.Xf.resize(n, c);
        for (int i = 0; i < c; ++i) P.Xf.col(i) = X.col(cols[i]);
      }
    } else {
      cache(P.F);
      P.Q.resize(k, k);
      for (int j = 0; j < k; ++j) for (int i = 0; i < k; ++i) P.Q(i, j) = gram(where[phys[P.F[i]]], where[phys[P.F[j]]]);
    }

    bool solved = k == 0, merged = false;
    double f = k ? P.value(x) : 0, gbest = std::numeric_limits<double>::infinity();
    int since = 0;                             // iterations without a smaller gradient
    for (int it = 0; it < 300 && !solved && !merged; ++it) {
      grad = P.gradient(x);
      const double gmax = grad.cwiseAbs().maxCoeff() / unit;
      bool bent = false;
      if (gmax < 0.5 * gbest) { gbest = gmax; since = 0; } else ++since;
      if (gmax <= 1e-15 || (since >= 6 && gmax <= 1e-8)) {
        // Full steps, kept when they lower the gradient. A step that takes a
        // single coefficient past zero stops there, and the coefficient leaves
        // (once): the objective can be too coarse to show the decrease.
        for (int more = 0; convex && more < 3 && grad.cwiseAbs().maxCoeff() > 1e-14 * unit; ++more) {
          if (!newton(P, x, grad, unit, s, bent)) break;
          double t = 1;
          int out = -1;
          bool same = s.allFinite();
          for (int u = 0; same && u < q; ++u) {
            if (P.in[u].size() == 1) {
              const int i = P.in[u][0];
              if (x(i) * (x(i) + s(i)) <= 0 && -x(i) / s(i) < t) { t = -x(i) / s(i); out = u; }
              continue;
            }
            double xs = 0, xx = 0;
            for (size_t l = 0; l < P.in[u].size(); ++l) { const int i = P.in[u][l]; const double e2 = P.sq[u](l); xs += e2 * x(i) * (x(i) + s(i)); xx += e2 * x(i) * x(i); }
            same = xs > 0.1 * xx;
          }
          if (!same) break;
          if (out >= 0) {
            if (left[P.id[out]]) break;
            left[P.id[out]] = 1;
            x += t * s; x(P.in[out][0]) = 0; active[P.id[out]] = 0;
            merged = true;
            break;
          }
          const VectorXd xn = x + s, gn = P.gradient(xn);
          if (!(gn.cwiseAbs().maxCoeff() < 0.5 * grad.cwiseAbs().maxCoeff())) break;
          x = xn; grad = gn;
        }
        if (merged) break;
        solved = true;
        break;
      }
      ++steps; ++newton_steps;
      if (!newton(P, x, grad, unit, s, bent)) return false;
      // Groups that a step of length t takes to about zero are set to zero.
      VectorXd xs(q), xx(q);
      for (int u = 0; u < q; ++u) {
        xs(u) = xx(u) = 0;
        for (size_t l = 0; l < P.in[u].size(); ++l) { const int i = P.in[u][l]; const double e2 = P.sq[u](l); xs(u) += e2 * x(i) * s(i); xx(u) += e2 * x(i) * x(i); }
      }
      double t0 = 1;
      std::vector<int> shrink;
      for (int h = 0; h < 40; ++h, t0 *= 0.5) {
        shrink.clear();
        for (int u = 0; u < q; ++u) if (xx(u) + t0 * xs(u) <= 0.1 * xx(u)) shrink.push_back(u);
        if (shrink.empty()) break;
        for (int from = 0; from < (h ? 1 : 2) && !merged; ++from) {
          VectorXd xn = from ? x : VectorXd(x + t0 * s);
          for (int u : shrink) for (int i : P.in[u]) xn(i) = 0;
          const double fn = P.value(xn);
          if (fn <= f + 1e-15 * std::abs(f)) { x = xn; merged = true; }
        }
        if (merged) { for (int u : shrink) active[P.id[u]] = 0; break; }
      }
      if (merged) break;
      if (convex && t0 < 1e-3 && breakpoint(P, s, x, f)) { merged = true; break; }
      if (it >= 4 && it % 4 == 0 && negligible(P, tested, x, f)) { merged = true; break; }
      const double slope = grad.dot(s);
      if (!bent && (gmax <= target || (it >= 12 && gmax <= 5e-10))) { solved = true; break; }
      // Below the resolution of the objective the full step is taken.
      if (!bent && t0 == 1 && -slope <= 1e-13 * (1 + std::abs(f)) && it < 60) { x += s; continue; }
      bool moved = false;
      double t = t0;                           // no group is near zero up to t0
      for (int h = 0; h < 40; ++h, t *= 0.5) {
        const double fn = P.value(x + t * s);
        if (!(fn <= f + 1e-4 * t * slope + 1e-15 * std::abs(f))) continue;
        // Longer steps while they descend, for an indefinite Hessian and when
        // the decrease is close to linear. A quadratic would give half the
        // slope; small groups that share coefficients can make the curvature
        // at the start of the step far larger than along it.
        const bool longer = h == 0 && (bent || (t == 1 && fn <= f + 0.75 * slope));
        x += t * s; f = std::min(f, fn); moved = true;
        for (int more = 0; longer && more < (bent ? 12 : 30); ++more) {
          const double f2 = P.value(x + t * s);
          if (!(f2 < f - 1e-14 * std::abs(f))) break;
          x += t * s; f = f2; t *= 2;
        }
        break;
      }
      if (!moved) { solved = gmax <= 1e-8; break; }
    }
    if (!solved && !merged && k) {
      // The steps stop early when some norms are far below the resolution of
      // the others. The dual check counts those groups as zero, so the other
      // coefficients decide whether the point is solved.
      VectorXd g = P.gradient(x);
      const double small = std::max(2e-9, accuracy) * (1 + x.cwiseAbs().maxCoeff());
      for (int u = 0; u < q; ++u) if (P.norm(x, u) <= small) for (int i : P.in[u]) g(i) = 0;
      solved = g.cwiseAbs().maxCoeff() <= std::max(1e-8, target) * unit;
    }
    if (solved && !merged && k && negligible(P, tested, x, f)) merged = true;
    for (int i = 0; i < k; ++i) b(P.F[i]) = x(i);
    if (merged) continue;
    if (!solved) return false;

    VectorXd r = y;
    for (int i = 0; i < k; ++i) if (x(i) != 0) r.noalias() -= x(i) * X.col(phys[P.F[i]]);
    const VectorXd score = tmult(r);
    // Multipliers of the groups at zero. A group with a norm below the
    // tolerance counts as one of them: with any z_g in its ball it adds at
    // most its norm to the residual ||z_g - proj(z_g + b_g)||. Norms can decay geometrically
    // along a chain of overlapping groups, which would otherwise be followed
    // down to the smallest numbers.
    const double small = std::max(2e-9, accuracy) * (1 + b.cwiseAbs().maxCoeff());
    const std::vector<char> positive = active;
    bool found = false, some = false, released = false;
    VectorXd h, v, z;
    int cut = -1;
    for (double limit : {small, 1e-2 * small, 1e-4 * small, 1e-6 * small, 0.0}) {
      active = positive;
      int count = 0;
      for (int g = 0; g < G.ng; ++g) if (limit > 0 && active[g] && m(g) > 0 && norm(b, G.groups[g]) <= limit) { active[g] = 0; ++count; }
      if (count == cut || (!count && limit > 0)) continue;   // the same groups, or none
      cut = count;
      some = count > 0;
      h = VectorXd::Zero(p); z = dual;
      for (int g = 0; g < G.ng; ++g) if (!active[g]) for (int i : G.groups[g]) h(col[i]) = score(col[i]);
      std::vector<char> covered(p, 0);
      for (int g = 0; g < G.ng; ++g) if (!active[g]) for (int i : G.groups[g]) covered[col[i]] = 1;
      for (int g = 0; g < G.ng; ++g) if (active[g]) {
        const double t = norm(b, G.groups[g]), a = t > 0 && m(g) > 0 ? phi.d1(t, m(g)) / t : 0.0;
        for (int i : G.groups[g]) { z(i) = a * ent(i) * b(col[i]); if (covered[col[i]]) h(col[i]) -= ent(i) * z(i); }
      }
      found = project(G, h, radius, slack * unit, z, v);
      // A residual that the certificate below allows is enough.
      if (!found && (some || accuracy > 0)) found = v.cwiseAbs().maxCoeff() <= std::max(accuracy > 0 ? 5e-9 : 0.0, 5 * target) * unit;
      if (found || !some) break;
      // Release from the point with the smallest groups at zero, where a step
      // is not held back by their norms, when that lowers the objective.
      const double before = objective(G, m, phi, b);
      const VectorXd kept = b;
      for (int g = 0; g < G.ng; ++g) if (positive[g] && !active[g]) for (int i : G.groups[g]) b(col[i]) = 0;
      if (release(G, m, radius, phi, h, v, blind, before)) { released = true; break; }
      b = kept;
    }
    if (released) continue;
    if (!found && release(G, m, radius, phi, h, v, blind)) continue;
    active = positive;
    if (!found && !(v.cwiseAbs().maxCoeff() <= std::max(1e-8, target) * unit)) return false;
    dual = z;
    // Residuals of the optimality conditions, as gf_certificate for the
    // lasso curve; the nonconvex paths apply their own certificate.
    VectorXd miss = -score;
    for (int i = 0; i < rows; ++i) miss(col[i]) += ent(i) * z(i);
    const double top = b.cwiseAbs().maxCoeff();
    const double station = miss.cwiseAbs().maxCoeff() / (1 + top + scale);
    fit = {b, z, station, steps, station, 0.0, 0.0};
    if (!convex || accuracy > 0) return true;  // the caller measures the residual of its own problem
    const auto check = certificate(G, lam, z, -score);
    if (!(check.kkt() <= std::max(std::max(1e-9, 10 * target), std::min(1e-8, tol)))) return false;
    fit = {b, z, check.kkt(), steps, check.stationarity, check.complementarity, check.feasibility};
    return true;
  }
  return false;
}
#endif
#ifdef SPARSENAL_DEFINE_OVERLAP
bool OverlapFaceSolver::reduced_step(const Face& P, const VectorXd& x, const VectorXd& grad, bool flat, double unit, VectorXd& s) {
  const int k = x.size(), n = P.Xf.rows(), q = P.in.size();
  VectorXd d = VectorXd::Zero(k), root(q);
  for (int u = 0; u < q; ++u) {
    double a, e;
    P.curvature(x, u, flat, a, e);
    root(u) = std::sqrt(std::max(0.0, e));
    for (size_t l = 0; l < P.in[u].size(); ++l) d(P.in[u][l]) += std::max(0.0, a) * P.sq[u](l);
  }
  d = d.cwiseMax(1e-9 * std::max(d.maxCoeff(), 1e-3 * unit));
  const VectorXd inv = d.cwiseInverse();
  MatrixXd M = MatrixXd::Identity(n, n);
  VectorXd each = VectorXd::Zero(P.Xf.cols());
  for (int i = 0; i < k; ++i) each(P.at[i]) += inv(i);
  add_gram(M, P.Xf * each.cwiseSqrt().asDiagonal());
  const Eigen::LLT<MatrixXd> L1(M);
  if (L1.info() != Eigen::Success) return false;
  std::vector<std::vector<std::pair<int, double>>> rows(k);   // of U
  MatrixXd XU = MatrixXd::Zero(n, q), T = MatrixXd::Identity(q, q);
  for (int u = 0; u < q; ++u) for (size_t l = 0; l < P.in[u].size(); ++l) {
    const int i = P.in[u][l];
    const double v = root(u) * P.sq[u](l) * x(i);
    rows[i].push_back({u, v});
    XU.col(u).noalias() += v * inv(i) * P.Xf.col(P.at[i]);
  }
  for (int i = 0; i < k; ++i) for (auto& r : rows[i]) for (auto& c : rows[i]) T(r.first, c.first) -= r.second * c.second * inv(i);
  L1.matrixL().solveInPlace(XU);
  T.noalias() += XU.transpose() * XU;
  Eigen::LLT<MatrixXd> L2(T);
  // T is nearly singular when the loss is flat along some groups. A small
  // ridge keeps the factor, which is only a preconditioner below.
  for (double ridge = 1e-12; L2.info() != Eigen::Success; ridge *= 100) {
    if (ridge > 1e-5 || (P.phi.kind != OverlapCurve::lasso && !flat)) return false;
    T.diagonal().array() += ridge;
    L2.compute(T);
  }
  auto Ut = [&](const VectorXd& v) { VectorXd o = VectorXd::Zero(q); for (int i = 0; i < k; ++i) for (auto& r : rows[i]) o(r.first) += r.second * v(i); return o; };
  auto Uv = [&](const VectorXd& v) { VectorXd o = VectorXd::Zero(k); for (int i = 0; i < k; ++i) for (auto& r : rows[i]) o(i) += r.second * v(r.first); return o; };
  auto base = [&](const VectorXd& v) { const VectorXd o = inv.cwiseProduct(v); return VectorXd(o - inv.cwiseProduct(P.down(L1.solve(P.up(o))))); };
  auto apply = [&](const VectorXd& v) { const VectorXd o = base(v); return VectorXd(o + base(Uv(L2.solve(Ut(o))))); };
  auto H = [&](const VectorXd& v) { return VectorXd(d.cwiseProduct(v) + P.down(P.up(v)) - Uv(Ut(v))); };
  // Conjugate gradients with this inverse as the preconditioner.
  s = VectorXd::Zero(k);
  VectorXd miss = -grad, w = apply(miss), dir = w;
  double rz = miss.dot(w);
  const double goal = 1e-13 * grad.norm();
  for (int it = 0; it < 12 && miss.norm() > goal; ++it) {
    const VectorXd Hd = H(dir);
    const double curv = dir.dot(Hd);
    if (!(curv > 0) || !(rz > 0)) {            // rounding: the preconditioned step alone
      if (it == 0) s = dir;
      break;
    }
    s += (rz / curv) * dir;
    miss -= (rz / curv) * Hd;
    w = apply(miss);
    const double next = miss.dot(w);
    dir = w + (next / rz) * dir;
    rz = next;
  }
  return true;
}
#endif
#ifdef SPARSENAL_DEFINE_OVERLAP
bool OverlapFaceSolver::newton(const Face& P, const VectorXd& x, const VectorXd& grad, double unit, VectorXd& s, bool& bent) {
  const int k = x.size();
  const bool convex = P.phi.kind == OverlapCurve::lasso;
  double a, e;
  bent = false;
  if (P.reduced) {
    for (int flat = 0; flat < (convex ? 1 : 2); ++flat)
      if (reduced_step(P, x, grad, flat, unit, s) && s.allFinite() && grad.dot(s) < 0) return true;
    return false;
  }
  MatrixXd H;
  for (int flat = 0; flat < 2; ++flat) {
    if (flat && convex) break;
    H = P.Q;
    for (size_t u = 0; u < P.in.size(); ++u) {
      P.curvature(x, u, flat, a, e);
      const auto& in = P.in[u];
      const VectorXd& sq = P.sq[u];
      for (size_t c = 0; c < in.size(); ++c) {
        H(in[c], in[c]) += a * sq(c);
        if (e != 0) for (size_t r = 0; r < in.size(); ++r) H(in[r], in[c]) -= e * sq(r) * sq(c) * x(in[r]) * x(in[c]);
      }
    }
    Eigen::LLT<MatrixXd> L(H);
    if (L.info() == Eigen::Success) { s = -L.solve(grad); if (s.allFinite()) return true; }
    if (!flat && !convex && k <= 600) {
      // Newton step with the absolute values of the curvatures, and near a
      // stationary point a move along the most negative one.
      const Eigen::SelfAdjointEigenSolver<MatrixXd> es(H);
      if (es.info() != Eigen::Success) continue;
      const VectorXd& ev = es.eigenvalues();
      const double floor = 1e-8 * ev.cwiseAbs().maxCoeff();
      const VectorXd q = es.eigenvectors().transpose() * grad;
      s = -es.eigenvectors() * q.cwiseQuotient(ev.cwiseAbs().cwiseMax(floor));
      bent = ev(0) < -floor;
      if (bent && grad.cwiseAbs().maxCoeff() < 1e-7 * unit)
        s += (q(0) > 0 ? -1e-2 : 1e-2) * x.norm() * es.eigenvectors().col(0);
      if (s.allFinite()) return true;
    }
  }
  const double top = H.diagonal().maxCoeff();
  for (double ridge = 1e-12; ridge < 1e-5; ridge *= 100) {
    H.diagonal().array() += ridge * top;
    const Eigen::LLT<MatrixXd> L(H);
    if (L.info() != Eigen::Success) continue;
    s = -L.solve(grad);
    if (s.allFinite() && grad.dot(s) < 0) return true;
  }
  return false;
}
#endif
#ifdef SPARSENAL_DEFINE_OVERLAP
int OverlapFaceSolver::project_newton(const GfGroups& G, const VectorXd& h, const VectorXd& r, double eps, VectorXd& z, VectorXd& v) const {
  std::vector<int> id(p, -1), sets;
  int k = 0;
  double entries = 0;
  for (int g = 0; g < G.ng; ++g) if (!active[g]) {
    sets.push_back(g);
    const double size = G.groups[g].size();
    entries += size * size;
    for (int i : G.groups[g]) if (id[col[i]] < 0) id[col[i]] = k++;
  }
  if (!k || entries > 4e6) return -1;
  VectorXd c(k), u = VectorXd::Zero(k);
  for (int j = 0; j < p; ++j) if (id[j] >= 0) c(id[j]) = h(j);
  double e = 1e-3;                             // reduced below
  VectorXd z0 = z, zu = z;
  Eigen::SimplicialLLT<Eigen::SparseMatrix<double>> L;
  bool analyzed = false;
  // The dual function at u, with its gradient c - S'z(u).
  auto dual_at = [&](const VectorXd& a, VectorXd& zn, VectorXd& g) {
    double f = c.dot(a);
    g = c;
    for (int s : sets) {
      double q = 0;
      for (int i : G.groups[s]) { const double w = z0(i) + ent(i) * a(id[col[i]]) / e; q += w * w; }
      const double t = std::sqrt(q), keep = t > r(s) ? (e * t + r(s)) / ((1 + e) * t) : 1.0;
      double lin = 0, dev = 0;
      for (int i : G.groups[s]) {
        const int j = id[col[i]];
        zn(i) = keep * (z0(i) + ent(i) * a(j) / e);
        g(j) -= ent(i) * zn(i);
        lin += ent(i) * a(j) * zn(i); dev += (zn(i) - z0(i)) * (zn(i) - z0(i));
      }
      const double out = std::max(0.0, keep * t - r(s));
      f += 0.5 * out * out + 0.5 * e * dev - lin;
    }
    return f;
  };
  std::vector<Eigen::Triplet<double>> tr;
  int work = 0;
  // z(u) scaled into the balls, and what is left of h.
  VectorXd zb, left, zk, lk;
  double least = v.cwiseAbs().maxCoeff();
  auto fit = [&]() {
    zb = zu; left = c;
    for (int s : sets) {
      double q = 0;
      for (int i : G.groups[s]) q += zu(i) * zu(i);
      const double keep = q > r(s) * r(s) ? r(s) / std::sqrt(q) : 1.0;
      for (int i : G.groups[s]) { zb(i) *= keep; left(id[col[i]]) -= ent(i) * zb(i); }
    }
    const double size = left.cwiseAbs().maxCoeff();
    if (size < least) { least = size; zk = zb; lk = left; }
    return size;
  };
  // Undecided: the smallest remainder so far replaces a larger one.
  auto undecided = [&]() {
    fit();
    if (zk.size()) {
      for (int s : sets) for (int i : G.groups[s]) z(i) = zk(i);
      v = h;
      for (int j = 0; j < p; ++j) if (id[j] >= 0) v(j) = lk(id[j]);
    }
    return -1;
  };
  for (int outer = 0; outer < 30; ++outer) {
    VectorXd g, gn, zn = zu;
    double f = dual_at(u, zu, g);
    for (int it = 0; it < 30 && g.cwiseAbs().maxCoeff() > 0.1 * eps; ++it) {
      if (++work > 150) return undecided();
      Rcpp::checkUserInterrupt();
      tr.clear();
      for (int s : sets) {
        const auto& ix = G.groups[s];
        double q = 0;
        for (int i : ix) { const double w = z0(i) + ent(i) * u(id[col[i]]) / e; q += w * w; }
        const double t = std::sqrt(q);
        const bool out = t > r(s);
        const double across = out ? (e * t + r(s)) / ((1 + e) * e * t) : 1 / e;
        const double along = out ? 1 / (1 + e) : 1 / e;
        for (int a : ix) {
          const int ja = id[col[a]];
          const double wa = t > 0 ? (z0(a) + ent(a) * u(ja) / e) / t : 0.0;
          for (int b : ix) {
            const int jb = id[col[b]];
            if (ja < jb) continue;
            const double wb = t > 0 ? (z0(b) + ent(b) * u(jb) / e) / t : 0.0;
            tr.emplace_back(ja, jb, ent(a) * ent(b) * ((a == b ? across : 0.0) + (along - across) * wa * wb));
          }
        }
      }
      Eigen::SparseMatrix<double> H(k, k);
      H.setFromTriplets(tr.begin(), tr.end());
      if (!analyzed) { L.analyzePattern(H); analyzed = true; }
      L.factorize(H);
      if (L.info() != Eigen::Success) return undecided();
      const VectorXd step = L.solve(g);
      const double slope = g.dot(step);
      if (!step.allFinite() || !(slope > 0)) return undecided();
      double t = 1, fn = f;
      bool ok = false;
      for (int half = 0; half < 30; ++half, t *= 0.5) {
        fn = dual_at(u + t * step, zn, gn);
        if (fn >= f + 1e-4 * t * slope - 1e-13 * (1 + std::abs(f))) { ok = true; break; }
      }
      if (!ok) break;
      u += t * step; f = fn; g = gn; zu.swap(zn);
    }
    const bool found = fit() <= eps;
    double support = 0;
    for (int s : sets) {
      double q = 0;
      for (int i : G.groups[s]) q += ent2(i) * u(id[col[i]]) * u(id[col[i]]);
      support += r(s) * std::sqrt(q);
    }
    const bool ruled = !found && c.dot(u) > support * (1 + 1e-9) + 1e-14;
    if (found || ruled) {
      for (int s : sets) for (int i : G.groups[s]) z(i) = zb(i);
      v = h;                                   // zero away from these coefficients
      for (int j = 0; j < p; ++j) if (id[j] >= 0) v(j) = found ? left(id[j]) : u(id[j]);
      return found;
    }
    for (int s : sets) for (int i : G.groups[s]) z0(i) = zu(i);
    e = std::max(1e-9, 0.1 * e);
  }
  return undecided();
}
#endif
#ifdef SPARSENAL_DEFINE_OVERLAP
bool OverlapFaceSolver::project(const GfGroups& G, const VectorXd& h, const VectorXd& r, double eps, VectorXd& z, VectorXd& v) const {
  v = h;
  for (int g = 0; g < G.ng; ++g) if (!active[g]) {
    double s = 0;
    for (int i : G.groups[g]) s += z(i) * z(i);
    const double shrink = s > r(g) * r(g) ? r(g) / std::sqrt(s) : 1.0;
    for (int i : G.groups[g]) { z(i) *= shrink; v(col[i]) -= ent(i) * z(i); }
  }
  // Every fifth pair of sweeps the last iterates are extrapolated (Anderson),
  // and the result is kept when it lowers ||v||.
  const int depth = 5;
  MatrixXd past(z.size(), depth + 1);
  int stored = 0;
  for (int it = 0; it < 5000; ++it) {
    if (it % 256 == 255) Rcpp::checkUserInterrupt();
    if (it == 60 || it == 600) {
      const int state = project_newton(G, h, r, eps, z, v);
      if (state >= 0) return state == 1;
    }
    if (it >= 10 && it % 2 == 0) {
      past.col(stored++) = z;
      if (stored == depth + 1) {
        stored = 0;
        const MatrixXd step = past.rightCols(depth) - past.leftCols(depth);
        MatrixXd K = step.transpose() * step;
        K.diagonal().array() += 1e-10 * K.trace() + 1e-300;
        VectorXd c = K.ldlt().solve(VectorXd::Ones(depth));
        c /= c.sum();
        VectorXd ze = past.rightCols(depth) * c, ve = h;
        if (ze.allFinite()) {
          for (int g = 0; g < G.ng; ++g) if (!active[g]) {
            double q = 0;
            for (int i : G.groups[g]) q += ze(i) * ze(i);
            const double keep = q > r(g) * r(g) ? r(g) / std::sqrt(q) : 1.0;
            for (int i : G.groups[g]) { ze(i) *= keep; ve(col[i]) -= ent(i) * ze(i); }
          } else for (int i : G.groups[g]) ze(i) = z(i);
          if (ve.squaredNorm() < v.squaredNorm()) { z = ze; v = ve; }
        }
      }
    }
    double moved = 0;
    for (int s = 0; s < G.ng; ++s) {
      const int g = it % 2 ? G.ng - 1 - s : s;
      if (active[g]) continue;
      const auto& ix = G.groups[g];
      if (!plain[g]) {
        const int k = ix.size();
        VectorXd a(k), u(k), zn;
        double left = 0;
        for (int l = 0; l < k; ++l) { a(l) = ent(ix[l]); u(l) = v(col[ix[l]]); left = std::max(left, std::abs(u(l))); }
        if (left == 0) continue;
        for (int l = 0; l < k; ++l) u(l) += a(l) * z(ix[l]);
        overlap_ball_step(a, u, r(g), zn);
        for (int l = 0; l < k; ++l) {
          moved = std::max(moved, std::abs(a(l) * (zn(l) - z(ix[l]))));
          z(ix[l]) = zn(l);
          v(col[ix[l]]) = u(l) - a(l) * zn(l);
        }
        continue;
      }
      double q = 0, big = 0;
      for (int i : ix) { const double u = z(i) + v(col[i]); q += u * u; big = std::max(big, std::abs(v(col[i]))); }
      if (big == 0) continue;
      const double t = std::sqrt(q), keep = t > r(g) ? r(g) / t : 1.0;
      for (int i : ix) {
        const double u = z(i) + v(col[i]), zn = keep * u;
        moved = std::max(moved, std::abs(zn - z(i)));
        v(col[i]) = keep < 1 ? u - zn : 0.0;
        z(i) = zn;
      }
    }
    if (v.cwiseAbs().maxCoeff() <= eps) return true;
    if (moved <= 1e-3 * eps) return false;
    if (it % 5 == 4) {                         // h'v > sum_g r_g ||v_g|| rules out such z
      double support = 0;
      for (int g = 0; g < G.ng; ++g) if (!active[g]) support += r(g) * norm(v, G.groups[g]);
      if (h.dot(v) > support * (1 + 1e-9) + 1e-14) return false;
    }
  }
  return false;
}
#endif
#ifdef SPARSENAL_DEFINE_OVERLAP
void OverlapFaceSolver::cache(const std::vector<int>& F) {
  std::vector<int> add;
  for (int j : F) if (where[phys[j]] == -1) { add.push_back(phys[j]); where[phys[j]] = -2; }
  const int k = add.size();
  if (!k) return;
  if (cached + k > Xc.cols()) {
    const int cap = std::min((int)X.cols(), std::max(cached + k, 2 * (int)Xc.cols()));
    Xc.conservativeResize(n, cap); gram.conservativeResize(cap, cap);
  }
  for (int i = 0; i < k; ++i) { Xc.col(cached + i) = X.col(add[i]); where[add[i]] = cached + i; }
  gram.block(0, cached, cached + k, k).noalias() = Xc.leftCols(cached + k).transpose() * Xc.middleCols(cached, k);
  gram.block(cached, 0, k, cached) = gram.block(0, cached, cached, k).transpose();
  cached += k;
}
#endif

}  // namespace sparsenal
#endif
