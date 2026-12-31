#ifndef SPARSENAL_GROUPFUSED_NESTED_H
#define SPARSENAL_GROUPFUSED_NESTED_H
#include "ssnal_engine_groupfused.h"
#include <numeric>

namespace sparsenal {

// Direct Gaussian group lasso with unit selection rows. Groups form a
// forest by inclusion. The Euclidean proximal composition visits subsets
// before supersets (Jenatton, Mairal, Obozinski and Bach, JMLR 2011,
// Corollary 1). Every candidate is checked on the original X and D.
struct NestedGroups {
  std::vector<int> col, up;

  bool build(const Eigen::SparseMatrix<double> &D, const GfGroups &G) {
    col = gf_selection_map(D);
    if (col.empty() || !G.ng || !G.w.allFinite() || G.w.minCoeff() <= 0)
      return false;
    up.resize(G.ng);
    std::iota(up.begin(), up.end(), 0);
    std::sort(up.begin(), up.end(),
              [&](int a, int b) { return G.groups[a].size() < G.groups[b].size(); });
    // A new set must lie in a single smallest previously seen container.
    // Updating the owner in place also detects repeated rows within a group.
    std::vector<int> owner(D.cols(), -1);
    bool nested = false;
    for (auto k = up.rbegin(); k != up.rend(); ++k) {
      const auto &rows = G.groups[*k];
      if (rows.empty())
        return false;
      const int parent = owner[col[rows.front()]];
      nested |= parent >= 0;
      for (int i : rows) {
        int &last = owner[col[i]];
        if (last != parent)
          return false;
        last = *k;
      }
    }
    return nested && std::find(owner.begin(), owner.end(), -1) == owner.end();
  }

  // In score units start at L*x - grad, remove a vector in each ball,
  // and divide the remainder by L. A subsequent group either leaves
  // the current block alone or scales the whole block by one number.
  // Thus the removed vectors remain valid subgradients at the end.
  // See Jenatton et al. (2011), Proximal Methods for Hierarchical Sparse Coding.
  void prox(const GfGroups &G, const VectorXd &rad, double L, VectorXd &v, VectorXd &z) const {
    for (int g : up) {
      double sq = 0;
      for (int i : G.groups[g])
        sq += v(col[i]) * v(col[i]);
      const double norm = std::sqrt(sq);
      const double f = norm > rad(g) ? rad(g) / norm : 1;
      for (int i : G.groups[g]) {
        double &a = v(col[i]);
        z(i) = f * a;
        a -= z(i);
      }
    }
    v /= L;
  }

  double penalty(const GfGroups &G, const VectorXd &rad, const VectorXd &b) const {
    double value = 0;
    for (int g : up) {
      double sq = 0;
      for (int i : G.groups[g])
        sq += b(col[i]) * b(col[i]);
      value += rad(g) * std::sqrt(sq);
    }
    return value;
  }

  // On the subspace fixing the zero groups, a nonzero block contributes
  // rad/||b_g|| (I - u_g u_g') to the Hessian. Assemble its restriction
  // directly. A subsequent full prox can always reactivate a zero group.
  void newton(const GfGroups &G, const VectorXd &rad, const MatrixXd &H, const VectorXd &grad,
              VectorXd &b) const {
    std::vector<int> idx, at(b.size(), -1);
    for (int j = 0; j < b.size(); ++j)
      if (b(j) != 0) {
        at[j] = idx.size();
        idx.push_back(j);
      }
    const int q = idx.size();
    if (!q)
      return;
    diag_work(Work::newton_inner);
    MatrixXd K(q, q);
    VectorXd rhs(q);
    for (int j = 0; j < q; ++j) {
      rhs(j) = -grad(idx[j]);
      for (int i = j; i < q; ++i)
        K(i, j) = H(idx[i], idx[j]);
    }
    std::vector<int> active;
    double P = 0;
    for (int g : up) {
      active.clear();
      double sq = 0;
      for (int i : G.groups[g]) {
        const int j = col[i];
        if (at[j] >= 0) {
          active.push_back(at[j]);
          sq += b(j) * b(j);
        }
      }
      if (active.empty())
        continue;
      const double norm = std::sqrt(sq);
      if (!(norm > 0))
        return;
      const double weight = rad(g) / norm;
      P += rad(g) * norm;
      for (int j : active) {
        const double bj = b(idx[j]);
        rhs(j) -= weight * bj;
        K(j, j) += weight;
        const double c = weight * (bj / norm);
        for (int i : active)
          if (i >= j)
            K(i, j) -= c * (b(idx[i]) / norm);
      }
    }
    if (!rhs.allFinite() || !std::isfinite(P))
      return;
    Eigen::LLT<MatrixXd> factor(K);
    if (factor.info() != Eigen::Success)
      return;
    const VectorXd step = factor.solve(rhs);
    const double gain = rhs.dot(step);
    if (!(gain > 0) || !std::isfinite(gain))
      return;
    VectorXd d = VectorXd::Zero(b.size());
    for (int i = 0; i < q; ++i)
      d(idx[i]) = step(i);
    const double slope = grad.dot(d), quad = d.dot(H * d);
    for (double t = 1; t >= 1.0 / 128; t *= 0.5) {
      const VectorXd trial = b + t * d;
      const double delta = t * (slope + 0.5 * t * quad) + penalty(G, rad, trial) - P;
      if (std::isfinite(delta) &&
          delta <= -1e-4 * t * gain + 16 * std::numeric_limits<double>::epsilon() * P) {
        b = trial;
        return;
      }
    }
  }

  // A proximal step is accepted only under quadratic majorization.
  // Try at most 40 prox/Newton pairs before the ordinary path solver.
  bool solve(const Eigen::Map<MatrixXd> &X, const Eigen::Map<VectorXd> &y,
             const Eigen::SparseMatrix<double> &D, const GfGroups &G, const MatrixXd &H,
             const VectorXd &xy, double lam, const VectorXd &start, double tol,
             GroupfusedResult &out) const {
    const VectorXd rad = lam * G.w;
    if (!(rad.minCoeff() > 0) || !rad.allFinite())
      return false;
    const double L0 = H.diagonal().maxCoeff(), scale = xy.cwiseAbs().maxCoeff();
    if (!(L0 > 0) || !std::isfinite(L0 + scale))
      return false;
    const double target = std::min(1e-11, tol * 0.01) * (1 + scale);
    VectorXd x = start, z(D.rows()), v, d, Hd;
    double L = L0;
    for (int k = 1; k <= 40; ++k) {
      const VectorXd grad = H * x - xy;
      L = std::max(L0, L * 0.5);
      for (;;) {
        v = L * x - grad;
        prox(G, rad, L, v, z);
        d = v - x;
        Hd.noalias() = H * d;
        if (!Hd.allFinite() || !std::isfinite(d.squaredNorm()))
          return false;
        if (d.dot(Hd) <= L * d.squaredNorm() * (1 + 1e-12))
          break;
        L *= 2;
        if (L > 2 * H.rows() * L0 || !std::isfinite(L))
          return false;
      }
      // At v, grad(v) + D'z = (H - L I)(v - x). This cheap test only
      // triggers a fresh KKT check. The usual dual gap is checked in R.
      if ((Hd - L * d).cwiseAbs().maxCoeff() <= target) {
        const VectorXd original = X.transpose() * (X * v - y);
        const auto c = gf_certificate(v, original, D, G, lam, z, scale);
        if (!(c.kkt() <= std::min(tol, 1e-8)))
          return false;
        out = {v, z, c.kkt(), k, c.stationarity, c.complementarity, c.feasibility};
        return true;
      }
      newton(G, rad, H, grad + Hd, v);
      x.swap(v);
    }
    return false;
  }
};

// Denoising, 1/2 ||b - y||^2: the proximal step from y with L = 1 is the
// solution. A weight of zero leaves its group alone.
inline GroupfusedResult gf_nested_denoise(const NestedGroups &tree, const VectorXd &y,
                                          const Eigen::SparseMatrix<double> &D, const GfGroups &G,
                                          const VectorXd &w, double lam) {
  GroupfusedResult r;
  r.beta = y;
  r.z2 = VectorXd::Zero(D.rows());
  tree.prox(G, lam * w, 1.0, r.beta, r.z2);
  GfGroups stage = G;
  stage.w = w;
  const auto c = gf_certificate(r.beta, VectorXd(r.beta - y), D, stage, lam, r.z2, y.cwiseAbs().maxCoeff());
  r.kkt = c.kkt(); r.outer = 1;
  r.stationarity = c.stationarity; r.complementarity = c.complementarity; r.feasibility = c.feasibility;
  return r;
}
inline bool gf_nested_enabled() {
  const char *sw = std::getenv("SSNAL_GF_NESTED");
  return !(sw && sw[0] == '0');
}

// The dense Newton model has at most p rows. Limit its size and the
// total work of the block outer products on very deep hierarchies.
inline void gf_nested_path(const Eigen::Map<MatrixXd> &A, const Eigen::Map<VectorXd> &b,
                           const Eigen::SparseMatrix<double> &D, const VectorXi &id,
                           const VectorXd &w, const VectorXd &lambda, double sigma0, double tol,
                           int max_outer, int max_inner, std::vector<GroupfusedResult> &res,
                           std::vector<int> &nested) {
  if (!gf_nested_enabled() || A.rows() < A.cols() || A.cols() != D.cols() ||
      A.rows() != b.size() || D.rows() <= D.cols() || A.cols() > 512 || !A.cols() ||
      id.size() != D.rows() || id.minCoeff() < 0 || id.maxCoeff() >= w.size())
    return;
  NestedGroups tree;
  const auto G = gf_make_groups(id, w);
  if (!tree.build(D, G))
    return;
  double work = 0;
  for (const auto &rows : G.groups)
    work += double(rows.size()) * rows.size();
  if (work > 4e6)
    return;
  const MatrixXd H = A.transpose() * A;
  const VectorXd xy = A.transpose() * b;
  VectorXd x = VectorXd::Zero(A.cols()), z = VectorXd::Zero(D.rows());
  const Eigen::SparseMatrix<double> Dt = D.transpose();
  GfH0Cache cache(&H, sigma0);
  nested.resize(lambda.size());
  res.reserve(lambda.size());
  for (int j = 0; j < lambda.size(); ++j) {
    DiagnosticPoint point(j);
    GroupfusedResult r;
    if (tree.solve(A, b, D, G, H, xy, lambda(j), x, tol, r)) {
      nested[j] = r.outer;
    } else {
      // Restart at the preceding accepted point. Never warm start with
      // an unchecked iterate or a partially updated dual decomposition.
      nested[j] = -1;
      r = ssnal_groupfused_one_zform(
          A, b, D, G, lambda(j), x, z, sigma0, tol, max_outer, max_inner, &H, &Dt, false, nullptr,
          &xy, nullptr, false, false, nullptr, true, chol_carry_enabled() ? &cache : nullptr);
    }
    x = r.beta;
    z = r.z2;
    res.push_back(std::move(r));
  }
}
} // namespace sparsenal
#endif
