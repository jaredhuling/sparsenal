#ifndef SPARSENAL_GENMCP_FACE_DESCENT_H
#define SPARSENAL_GENMCP_FACE_DESCENT_H

// Newton descent on the generalized MCP objective on a graph,
//   F(beta) = loss(beta) + sum_i P_i(|(D beta)_i|),
//   P_i(t) = l_i t - k t^2 / 2 for t <= l_i / k, constant beyond,
// with l_i = lambda rw_i and k = loss_scale / gamma, between two LLA stages
// (genmcp_lla.h). The rows with (D beta)_i = 0 join the coefficients into
// components of equal value (a row of one coefficient joins it to the value
// zero), so beta = N a, and F is smooth in a while
// no other row changes sign. A step is limited by the first row that reaches
// zero, which then joins its two components. The Hessian includes the
// concavity of the penalty when the sum is positive definite; otherwise the
// curvature along its negative directions is replaced by its absolute value,
// so each direction is a descent direction; a line search on F accepts it.
// Components are never split here: the next LLA stage does that, and it also
// gives the certificate.
//
// The loss is a class with the reduced problem in a (GenmcpGaussianLoss below,
// GenmcpGlmLoss in genmcp_glm_face.h): fits(K), start(label, K, a),
// gradient(g), hessian(H, rhs), set_intercept(e), intercept_slope(),
// direction(d), at(s), accept(s), join(to, K, q) and at_joined(a). Component K
// is the one held at zero; it has no column.

#include "sparsenal_types.h"
#include "sparse_design.h"
#include "genlasso_face_fit.h"   // FusedRows
#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <vector>

namespace sparsenal {

// e <- |I - B B'|^{-1} e, with |.| the absolute value of the eigenvalues
// (at least 0.02).
inline void genmcp_absolute_curvature(const MatrixXd& B, VectorXd& e) {
  const int nc = (int)B.cols();
  Eigen::SelfAdjointEigenSolver<MatrixXd> eig(B.transpose() * B);
  if (eig.info() != Eigen::Success) return;
  const VectorXd& s = eig.eigenvalues();
  const VectorXd q = eig.eigenvectors().transpose() * (B.transpose() * e);
  VectorXd f(nc);
  for (int i = 0; i < nc; ++i)
    f(i) = s(i) > 1e-10 ? (1.0 / std::max(std::abs(1.0 - s(i)), 0.02) - 1.0) / s(i) * q(i) : 0.0;
  e += B * (eig.eigenvectors() * f);
}

struct GenmcpFaceRow { int u, v; double c, l, e; };   // t = c (a_u - a_v), e is a constant slope added to P_i

// The direction for denoising: H = diag(size) and the concavity k M'M of the
// rows M below the knot is a graph Laplacian, so H - k M'M has a sparse factor.
// When it is not positive definite, the curvature along its negative
// directions is replaced by its absolute value for up to 200 such rows. With
// more rows the concavity of each is scaled down until H is diagonally
// dominant, which gives a positive definite majorizer.
inline bool genmcp_diagonal_direction(const VectorXd& size, const std::vector<GenmcpFaceRow>& R,
                                      const VectorXd& a, double k, const VectorXd& rhs, VectorXd& e,
                                      bool& plain) {
  const int K = (int)size.size();
  std::vector<GenmcpFaceRow> low;
  for (const GenmcpFaceRow& r : R) if (r.c * std::abs(a(r.u) - a(r.v)) < r.l / k) low.push_back(r);
  const int nc = (int)low.size();
  if (nc == 0) { e = rhs.cwiseQuotient(size); return true; }
  auto solve = [&](const VectorXd* share) {
    std::vector<Eigen::Triplet<double>> t;
    t.reserve(K + 3 * (std::size_t)nc);
    for (int j = 0; j < K; ++j) t.emplace_back(j, j, size(j));
    for (const GenmcpFaceRow& r : low) {
      double q = k * r.c * r.c;
      if (share) q *= std::min(r.u < K ? (*share)(r.u) : 1.0, r.v < K ? (*share)(r.v) : 1.0);
      if (r.u < K) t.emplace_back(r.u, r.u, -q);
      if (r.v < K) t.emplace_back(r.v, r.v, -q);
      if (r.u < K && r.v < K) t.emplace_back(std::max(r.u, r.v), std::min(r.u, r.v), q);
    }
    Eigen::SparseMatrix<double> Q(K, K);
    Q.setFromTriplets(t.begin(), t.end());
    Eigen::SimplicialLLT<Eigen::SparseMatrix<double>, Eigen::Lower, Eigen::AMDOrdering<int>> llt(Q);
    if (llt.info() != Eigen::Success) return false;
    e = llt.solve(rhs);
    return e.allFinite();
  };
  if (solve(nullptr)) return true;
  plain = true;
  if (nc <= 200) {
    const VectorXd root = size.cwiseSqrt();
    MatrixXd B = MatrixXd::Zero(K, nc);
    for (int c = 0; c < nc; ++c) {
      if (low[c].u < K) B(low[c].u, c) = std::sqrt(k) * low[c].c / root(low[c].u);
      if (low[c].v < K) B(low[c].v, c) = -std::sqrt(k) * low[c].c / root(low[c].v);
    }
    e = rhs.cwiseQuotient(root);
    genmcp_absolute_curvature(B, e);
    e = e.cwiseQuotient(root);
    return true;
  }
  VectorXd total = VectorXd::Zero(K);
  for (const GenmcpFaceRow& r : low) {
    if (r.u < K) total(r.u) += k * r.c * r.c;
    if (r.v < K) total(r.v) += k * r.c * r.c;
  }
  VectorXd share(K);
  for (int j = 0; j < K; ++j) share(j) = total(j) > 0.0 ? std::min(1.0, 0.45 * size(j) / total(j)) : 1.0;
  return solve(&share);
}

// Lowers F from beta and returns true, or returns false with the arguments
// unchanged. `steps` counts the Newton systems. `added`, if given, has a
// constant slope for each row that is added to that of its MCP.
template <class Loss>
bool genmcp_face_descend(Loss& loss, int p, const FusedRows& fused, double lambda, double k,
                         const VectorXd* rw, int max_steps, VectorXd& beta, double& objective, int& steps,
                         const VectorXd* added = nullptr) {
  const int m = (int)fused.single.size();
  if (!fused.valid || p == 0) return false;
  const std::vector<double>& weight = fused.edges.c;

  // Components of equal coefficients, each at its mean. Component K is the
  // one held at zero; its value stays zero and it has no column.
  const double fuse = 1e-8 * (1.0 + beta.lpNorm<Eigen::Infinity>());
  std::vector<int> root(p + 1), label(p + 1, -1);
  std::iota(root.begin(), root.end(), 0);
  auto find = [&](int u) { while (root[u] != u) { root[u] = root[root[u]]; u = root[u]; } return u; };
  auto from = [&](int i) { return fused.single[i] >= 0 ? fused.single[i] : fused.edges.a[i]; };   // -1: empty row
  auto end = [&](int i) { return fused.single[i] >= 0 ? p : fused.edges.b[i]; };
  for (int i = 0; i < m; ++i)
    if (from(i) >= 0 && std::abs(beta(from(i)) - (end(i) == p ? 0.0 : beta(end(i)))) <= fuse) root[find(from(i))] = find(end(i));
  int K = 0;
  const int ground = find(p);
  for (int j = 0; j < p; ++j) if (find(j) == j && j != ground) label[j] = K++;
  label[ground] = K;
  for (int j = 0; j <= p; ++j) label[j] = label[find(j)];
  if (K == 0 || !loss.fits(K)) return false;
  VectorXd a = VectorXd::Zero(K + 1), size = VectorXd::Zero(K + 1);
  for (int j = 0; j < p; ++j) { a(label[j]) += beta(j); size(label[j]) += 1.0; }
  a.head(K) = a.head(K).cwiseQuotient(size.head(K)); a(K) = 0.0;

  using Row = GenmcpFaceRow;
  std::vector<Row> R;
  for (int i = 0; i < m; ++i) {
    if (from(i) < 0) continue;
    const int u = label[from(i)], v = label[end(i)];
    if (u != v) R.push_back({u, v, std::abs(weight[i]), rw ? lambda * (*rw)(i) : lambda, added ? (*added)(i) : 0.0});
  }
  auto penalty = [&](const VectorXd& at) {
    double s = 0.0;
    for (const Row& r : R) {
      const double t = r.c * std::abs(at(r.u) - at(r.v)), knot = r.l / k;
      s += (t <= knot ? r.l * t - 0.5 * k * t * t : 0.5 * r.l * knot) + r.e * t;
    }
    return s;
  };
  double F = loss.start(label, K, a) + penalty(a);
  const double start = objective;
  if (!(F <= start + 1e-9 * (1.0 + std::abs(start)))) return false;

  MatrixXd H;
  // After rows join, the rest of the step continues with the joined
  // components at their mean direction, weighted by curvature, while the
  // slope along it stays close to that of the step.
  VectorXd d, diag;
  double left = 0.0, first = 0.0;
  bool plain = false;
  int settled = 0, short_steps = 0;
  for (int it = 0; it < max_steps && K > 0; ++it) {
    VectorXd g = VectorXd::Zero(K + 1);
    if (!loss.gradient(g)) break;
    for (const Row& r : R) {
      const double diff = a(r.u) - a(r.v), t = r.c * std::abs(diff);
      const double d = (std::max(0.0, r.l - k * t) + r.e) * r.c * (diff > 0.0 ? 1.0 : -1.0);
      g(r.u) += d; g(r.v) -= d;
    }
    g(K) = 0.0;
    double slope = left > 0.0 ? g.dot(d) + loss.intercept_slope() : 0.0;
    const bool same = slope < 0.1 * left * first;
    if (!same) {
    left = 1.0; plain = false;
    VectorXd rhs = -g.head(K), e;
    if constexpr (Loss::kDiagonal) {
      ++steps;
      if (!genmcp_diagonal_direction(loss.G, R, a, k, rhs, e, plain)) break;
      diag = loss.G;
    } else {
    loss.hessian(H, rhs);
    diag = H.diagonal();
    MatrixXd Q = H;
    bool concave = false; int nc = 0;
    for (const Row& r : R) {
      if (r.c * std::abs(a(r.u) - a(r.v)) >= r.l / k) continue;
      const double q = k * r.c * r.c;
      if (r.u < K) Q(r.u, r.u) -= q;
      if (r.v < K) Q(r.v, r.v) -= q;
      if (r.u < K && r.v < K) Q(std::max(r.u, r.v), std::min(r.u, r.v)) += q;
      concave = true; ++nc;
    }
    ++steps;
    auto factor = [&](const MatrixXd& B, Eigen::LLT<MatrixXd>& llt) {
      llt.compute(B);
      if (llt.info() != Eigen::Success) return false;
      const VectorXd e = llt.matrixLLT().diagonal();
      return (e.array().square() > 1e-11 * diag.array()).all();
    };
    Eigen::LLT<MatrixXd> llt;
    if (factor(Q, llt)) e = llt.solve(rhs);
    else {
      if (!concave || !factor(H, llt)) break;
      plain = true;
      e = rhs;
      llt.matrixL().solveInPlace(e);
      // H - k M'M = L (I - B B') L' with B = sqrt(k) L^{-1} M', M the rows
      // below the knot. Along the eigenvectors of B B' the curvature 1 - s is
      // replaced by its absolute value.
      if (nc <= 200) {
        MatrixXd B = MatrixXd::Zero(K, nc);
        int c = 0;
        for (const Row& r : R) {
          if (r.c * std::abs(a(r.u) - a(r.v)) >= r.l / k) continue;
          if (r.u < K) B(r.u, c) = std::sqrt(k) * r.c;
          if (r.v < K) B(r.v, c) = -std::sqrt(k) * r.c;
          ++c;
        }
        llt.matrixL().solveInPlace(B);
        genmcp_absolute_curvature(B, e);
      }
      llt.matrixU().solveInPlace(e);
    }
    }
    d.resize(K + 1); d.head(K) = e; d(K) = 0.0;
    loss.set_intercept(e);
    first = slope = g.dot(d) + loss.intercept_slope();
    }
    if (!d.allFinite() || !std::isfinite(slope) || !(slope < 0.0)) break;
    const double rounding = 1e-13 * (1.0 + std::abs(F));
    // Two more steps once F no longer resolves the decrease: they still
    // reduce the gradient, which the certificate measures.
    if (-slope <= rounding && ++settled > 2) break;

    double limit = plain ? 1e6 : left;   // first row that reaches zero
    for (const Row& r : R) {
      const double t = a(r.u) - a(r.v), dt = d(r.u) - d(r.v);
      if (t * dt < 0.0) limit = std::min(limit, -t / dt);
    }
    loss.direction(d);

    bool moved = false;
    double s = std::min(left, limit);
    VectorXd at;
    for (int h = 0; h < 30; ++h, s *= 0.5) {
      at = a + s * d;
      const double Ft = loss.at(s) + penalty(at);
      if (Ft <= F + 1e-4 * s * slope + rounding) { F = Ft; moved = true; break; }
    }
    // Out of a concave region the step grows while F falls.
    while (moved && plain && s >= left && s < limit) {
      const double s2 = std::min(2.0 * s, limit);
      const VectorXd a2 = a + s2 * d;
      const double F2 = loss.at(s2) + penalty(a2);
      if (!(F2 < F)) { loss.at(s); break; }
      F = F2; at = a2; s = s2;
    }
    if (!moved) break;
    // Repeated short steps: the edge of the domain of the link.
    if (s < 0.01 * std::min(left, limit) && ++short_steps > 2) max_steps = 0;
    a = at; loss.accept(s);
    if (s < limit || (!plain && limit == left)) {
      left = 0.0;
      continue;
    }

    // Join the components of the rows that reached zero.
    const double near = 1e-12 * (1.0 + a.lpNorm<Eigen::Infinity>());
    std::vector<int> up(K + 1), to(K + 1, -1);
    std::iota(up.begin(), up.end(), 0);
    auto top = [&](int u) { while (up[u] != u) { up[u] = up[up[u]]; u = up[u]; } return u; };
    for (const Row& r : R) {
      const double t = a(r.u) - a(r.v), dt = d(r.u) - d(r.v);
      if (std::abs(t) <= near && t * dt <= near) up[top(r.u)] = top(r.v);
    }
    int q = 0;
    const int zero = top(K);
    for (int c = 0; c < K; ++c) if (top(c) == c && c != zero) to[c] = q++;
    if (q == K) break;
    to[zero] = q;
    for (int c = 0; c <= K; ++c) to[c] = to[top(c)];
    VectorXd an = VectorXd::Zero(q + 1), sn = VectorXd::Zero(q + 1), dn = an, hn = an;
    for (int c = 0; c < K; ++c) {
      if (to[c] == q) continue;
      an(to[c]) += a(c); sn(to[c]) += 1.0;
      dn(to[c]) += diag(c) * d(c); hn(to[c]) += diag(c);
    }
    a = an.cwiseQuotient(sn); d = dn.cwiseQuotient(hn);
    a(q) = 0.0; d(q) = 0.0;
    diag = hn.head(q);
    left = std::max(left - s, plain ? 0.1 : 0.0);
    loss.join(to, K, q);
    K = q;
    for (int j = 0; j <= p; ++j) label[j] = to[label[j]];
    std::vector<Row> keep;
    for (Row r : R) { r.u = to[r.u]; r.v = to[r.v]; if (r.u != r.v) keep.push_back(r); }
    R.swap(keep);
    F = loss.at_joined(a) + penalty(a);
  }
  if (!(F <= start + 1e-12 * (1.0 + std::abs(start)))) return false;
  for (int j = 0; j < p; ++j) beta(j) = a(label[j]);
  objective = F;
  return true;
}

// Denoising, 1/2 ||b - beta||^2: G holds the component sizes.
struct GenmcpIdentityLoss {
  static constexpr bool kDiagonal = true;
  const VectorXd& b;
  VectorXd G, r, Gd;
  double L = 0.0, rd = 0.0, dGd = 0.0;

  bool fits(int) const { return true; }
  double start(const std::vector<int>& label, int K, const VectorXd& a) {
    G = VectorXd::Zero(K); r = VectorXd::Zero(K); L = 0.0;
    for (int j = 0; j < b.size(); ++j) {
      const double e = a(label[j]) - b(j);
      L += 0.5 * e * e;
      if (label[j] < K) { G(label[j]) += 1.0; r(label[j]) += e; }
    }
    return L;
  }
  bool gradient(VectorXd& g) { g.head(r.size()) = r; return r.allFinite(); }
  void set_intercept(const VectorXd&) {}
  double intercept_slope() const { return 0.0; }
  void direction(const VectorXd& d) {
    Gd = G.cwiseProduct(d.head(G.size()));
    rd = r.dot(d.head(G.size())); dGd = Gd.dot(d.head(G.size()));
  }
  double at(double s) { return L + s * rd + 0.5 * s * s * dGd; }
  void accept(double s) { L = at(s); r += s * Gd; }
  void join(const std::vector<int>& to, int K, int q) {
    VectorXd Gn = VectorXd::Zero(q), rn = VectorXd::Zero(q);
    for (int c = 0; c < K; ++c) if (to[c] < q) { Gn(to[c]) += G(c); rn(to[c]) += r(c); }
    G.swap(Gn); r.swap(rn);
  }
  double at_joined(const VectorXd&) { return L; }
};

// Loss 1/2 ||b - A beta||^2 through G = N'A'A N and N'A'b. Along a step the
// loss changes by s r'd + s^2 d'G d / 2 with r = G a - N'A'b, so differences
// are exact to rounding of the change and not of ||b||^2.
template <class Design>
struct GenmcpGaussianLoss {
  const Design& A;
  const VectorXd& b;
  const MatrixXd* AtA;                          // tall designs: A'A, dense
  const Eigen::SparseMatrix<double>* sgram;     // or sparse
  const VectorXd* Atb;
  MatrixXd G;
  VectorXd r, Gd;
  double L = 0.0, rd = 0.0, dGd = 0.0;

  static constexpr bool kDiagonal = false;

  bool fits(int K) const {
    return K <= 3000 && (AtA || sgram || (K < A.rows() && (double)K * A.rows() <= 16.0 * 1024 * 1024));
  }
  double start(const std::vector<int>& label, int K, const VectorXd& a) {
    const int p = (int)label.size() - 1;
    VectorXd q = VectorXd::Zero(K + 1), full(p);
    for (int j = 0; j < p; ++j) full(j) = a(label[j]);
    const VectorXd e = A * full - b;
    L = 0.5 * e.squaredNorm();
    if (AtA) {
      MatrixXd T = MatrixXd::Zero(p, K + 1);
      for (int j = 0; j < p; ++j) if (label[j] < K) T.col(label[j]) += AtA->col(j);
      MatrixXd Tt = MatrixXd::Zero(K + 1, K);
      const MatrixXd Tr = T.leftCols(K).transpose();       // K x p, one column per coefficient
      for (int j = 0; j < p; ++j) if (label[j] < K) Tt.row(label[j]) += Tr.col(j).transpose();
      G = Tt.topRows(K);
    } else if (sgram) {
      G = MatrixXd::Zero(K, K);
      for (int j = 0; j < p; ++j) {
        if (label[j] == K) continue;
        for (Eigen::SparseMatrix<double>::InnerIterator it(*sgram, j); it; ++it)
          if (label[it.row()] < K) G(label[it.row()], label[j]) += it.value();
      }
    } else {
      MatrixXd Z = MatrixXd::Zero(A.rows(), K);
      for (int j = 0; j < p; ++j) if (label[j] < K) Z.col(label[j]) += A.col(j);
      G = MatrixXd::Zero(K, K);
      add_gram(G, Z.transpose());
      G.template triangularView<Eigen::StrictlyUpper>() = G.transpose();
      r = Z.transpose() * e;
      return L;
    }
    for (int j = 0; j < p; ++j) q(label[j]) += (*Atb)(j);
    r = G * a.head(K) - q.head(K);
    return L;
  }
  bool gradient(VectorXd& g) { g.head(r.size()) = r; return r.allFinite(); }
  void hessian(MatrixXd& H, VectorXd&) { H = G; }
  void set_intercept(const VectorXd&) {}
  double intercept_slope() const { return 0.0; }
  void direction(const VectorXd& d) {
    Gd = G * d.head(G.rows());
    rd = r.dot(d.head(G.rows())); dGd = Gd.dot(d.head(G.rows()));
  }
  double at(double s) { return L + s * rd + 0.5 * s * s * dGd; }
  void accept(double s) { L = at(s); r += s * Gd; }
  void join(const std::vector<int>& to, int K, int q) {
    MatrixXd T = MatrixXd::Zero(K, q), Gn = MatrixXd::Zero(q, q);
    VectorXd rn = VectorXd::Zero(q);
    for (int c = 0; c < K; ++c) if (to[c] < q) { T.col(to[c]) += G.col(c); rn(to[c]) += r(c); }
    for (int v = 0; v < q; ++v)
      for (int c = 0; c < K; ++c) if (to[c] < q) Gn(to[c], v) += T(c, v);
    G.swap(Gn); r.swap(rn);
  }
  double at_joined(const VectorXd&) { return L; }
};

}  // namespace sparsenal
#endif
