#ifndef SPARSENAL_SGL_EXACT_BLOCK_H
#define SPARSENAL_SGL_EXACT_BLOCK_H

// The block problem of the (sparse) group lasso with the other blocks fixed.
// Shared by the GLM and Cox drivers; the design can be dense or sparse.

#include "sparse_design.h"
#include "penalty_sgl.h"
#include "gaussian_group_bcd.h"   // GroupBlock, group_block_solve
#include <algorithm>
#include <cmath>
#include <vector>

namespace sparsenal {

// Sparse group lasso penalty for the linear-predictor driver:
//   lambda [alpha ||x||_1 + (1 - alpha) sum_g w_g ||x_g||_2]
// over the non-overlapping groups gid (0-based, contiguous), the GLM sparse
// group lasso convention (glm_sgl_solve.h); alpha = 0 is the group lasso.
// value() and prox() give the objective and the stationarity map
// x - prox(x - g) of the driver's stop and of eta_kkt.
struct EtaSglPenalty {
  Eigen::VectorXi gid;
  VectorXd w;
  double alpha = 0.0;
  std::vector<std::vector<int>> groups;
  double value(const VectorXd& x, double lambda) const {
    return sgl_value(x, gid, w, alpha * lambda, (1.0 - alpha) * lambda);
  }
  VectorXd prox(const VectorXd& u, double lambda, double step) const {
    return sgl_prox(u, gid, w, alpha * lambda * step, (1.0 - alpha) * lambda * step);
  }
};

// Exact block minimizer for the sparse group lasso subproblem
//   min 1/2 ||Atil b - btil||^2 + lambda [alpha ||b||_1 + (1 - alpha) sum_g w_g ||b_g||]
// handed to glm_sgl_cd_solve_one as its block update: given the
// block gradient d = Atil_g' r and the block b_g, a minimizer of
//   1/2 u'H u - c'u + lam1 ||u||_1 + mu ||u||,  H = Atil_g' Atil_g,
// c = d + H b_g, lam1 = alpha lambda, mu = (1 - alpha) lambda w_g. A zero block
// stays zero exactly when ||S(d, lam1)|| <= mu (S the soft threshold).
//
// Singular blocks. Columns whose squared norm is at
// rounding level (at most 1e-20 times the largest of the design, e.g. a
// constant column, which centering makes zero) are left out of the block and
// get exactly 0. On the remaining columns H is used through its eigensystem
// with eigenvalues at most 1e-12 times the largest treated as zero (duplicate
// or collinear columns): the solution is taken in the range of H, i.e. the
// minimum-norm minimizer (for mu = lam1 = 0, u = H^+ c, the pseudo-inverse).
// Without this an unpenalized block (alpha = 0 and w_g = 0, or lambda = 0)
// divided rounding-level components of c by about 1e-300, the line search
// rejected every step, and paths froze uncertified.
//
// Then: one live column, the closed form S(c, lam1 + mu) / H; lam1 = 0 and
// mu = 0, the pseudo-inverse; lam1 = 0 and mu > 0, the secular equation on the
// range of H (group_block_solve, gaussian_group_bcd.h); lam1 > 0, accelerated
// proximal gradient iterations on the live columns (O(|g|^2) each, step
// 1 / lambda_max(H), adaptive restart) until the block moves by at most
// max(1e-14 (1 + max |u|), btol). Blocks are factored on first use.
template <typename AtilT>
struct EtaSglExactBlocks {
  const AtilT& A;
  const EtaSglPenalty& pen;
  double lam1, lam2, btol;
  const VectorXi* colmap = nullptr;         // logical to physical columns (latent overlap)
  const VectorXd* norms = nullptr;          // squared norms of the physical columns, if known
  double hmax = -1.0;                       // largest squared column norm (lazily)
  std::vector<MatrixXd> H;                  // Gram of the live columns
  std::vector<std::vector<int>> live;       // live positions within the group
  std::vector<GroupBlock> B;                // range of H: Q (m x r), e (r), size r
  std::vector<char> ready;
  EtaSglExactBlocks(const AtilT& A_, const EtaSglPenalty& p, double lambda, double btol_)
      : A(A_), pen(p), lam1(p.alpha * lambda), lam2((1.0 - p.alpha) * lambda), btol(btol_),
        H(p.w.size()), live(p.w.size()), B(p.w.size()), ready(p.w.size(), 0) {}
  static double soft(double v, double t) { return v > t ? v - t : (v < -t ? v + t : 0.0); }
  void reset() { hmax = -1.0; std::fill(ready.begin(), ready.end(), 0); }
  void set_penalty(double lambda, double btol_) {
    lam1 = pen.alpha * lambda; lam2 = (1.0 - pen.alpha) * lambda; btol = btol_;
  }
  int col(int j) const { return colmap ? (*colmap)(j) : j; }
  double column_norm2(int c) const { return norms && norms->size() == A.cols() ? (*norms)(c) : design_column_norm2(A, c); }
  void factor(int g) {
    if (hmax < 0.0) {
      hmax = 0.0;
      for (int j = 0; j < A.cols(); ++j) hmax = std::max(hmax, column_norm2(j));
    }
    const auto& idx = pen.groups[g];
    const int k = (int)idx.size();
    std::vector<int>& L = live[g];
    L.clear();
    for (int a = 0; a < k; ++a)
      if (column_norm2(col(idx[a])) > 1e-20 * hmax) L.push_back(a);
    const int m = (int)L.size();
    MatrixXd& Hg = H[g];
    if constexpr (std::is_same<AtilT, SparseAffineDesign>::value) {
      std::vector<int> cols(m);
      for (int a = 0; a < m; ++a) cols[a] = col(idx[L[a]]);
      Hg = design_gram(design_subset(A, cols));
    } else {
      Hg.resize(m, m);
      for (int a = 0; a < m; ++a)
        for (int c = 0; c <= a; ++c) Hg(a, c) = Hg(c, a) = A.col(col(idx[L[a]])).dot(A.col(col(idx[L[c]])));
    }
    GroupBlock& Bg = B[g];
    if (m == 0) { Bg.size = 0; Bg.Q.resize(0, 0); Bg.e.resize(0); }
    else if (m == 1) { Bg.size = 1; Bg.e = VectorXd::Constant(1, Hg(0, 0)); Bg.Q = MatrixXd::Ones(1, 1); }
    else {
      Eigen::SelfAdjointEigenSolver<MatrixXd> es(Hg);
      const VectorXd& ev = es.eigenvalues();
      const double cut = 1e-12 * std::max(ev.maxCoeff(), 0.0);
      std::vector<int> keep;
      for (int i = 0; i < m; ++i) if (ev(i) > cut) keep.push_back(i);
      const int r = (int)keep.size();
      Bg.size = r; Bg.Q.resize(m, r); Bg.e.resize(r);
      for (int i = 0; i < r; ++i) { Bg.Q.col(i) = es.eigenvectors().col(keep[i]); Bg.e(i) = ev(keep[i]); }
    }
    ready[g] = 1;
  }
  void operator()(int g, const VectorXd& d, const VectorXd& bg, VectorXd& u) {
    const int k = (int)bg.size();
    const double mu = lam2 * pen.w(g);
    u.setZero();
    if (bg.cwiseAbs().maxCoeff() == 0.0) {
      double s2 = 0.0;
      for (int a = 0; a < k; ++a) { const double t = soft(d(a), lam1); s2 += t * t; }
      if (!(std::sqrt(s2) > mu)) return;
    }
    if (!ready[g]) factor(g);
    const std::vector<int>& L = live[g];
    const int m = (int)L.size();
    const GroupBlock& Bg = B[g];
    if (m == 0 || Bg.size == 0) return;
    const MatrixXd& Hg = H[g];
    VectorXd bl(m), c(m), ul(m);
    for (int a = 0; a < m; ++a) { bl(a) = bg(L[a]); c(a) = d(L[a]); }
    c.noalias() += Hg * bl;
    auto put = [&]() { for (int a = 0; a < m; ++a) u(L[a]) = ul(a); };
    if (m == 1) {
      ul(0) = soft(c(0), lam1 + mu) / Hg(0, 0);
      put(); return;
    }
    if (lam1 == 0.0) {
      if (mu == 0.0) {
        const VectorXd ct = Bg.Q.transpose() * c;
        ul = Bg.Q * ct.cwiseQuotient(Bg.e);
      } else {
        const VectorXd cr = Bg.Q * (Bg.Q.transpose() * c);   // component in the range of H
        const VectorXd sol = group_block_solve(Bg, cr, mu);
        if (sol.size() == m) ul = sol; else ul.setZero();    // zero block: length r
      }
      put(); return;
    }
    double s2 = 0.0;
    for (int a = 0; a < m; ++a) { const double t = soft(c(a), lam1); s2 += t * t; }
    const double Lip = Bg.e.maxCoeff();
    if (!(std::sqrt(s2) > mu) || !(Lip > 0.0)) return;
    VectorXd y = bl, v(m);
    ul = bl;
    double t = 1.0;
    for (int it = 0; it < 1000; ++it) {
      v = y - (Hg * y - c) / Lip;
      double n2 = 0.0;
      for (int a = 0; a < m; ++a) { v(a) = soft(v(a), lam1 / Lip); n2 += v(a) * v(a); }
      const double nv = std::sqrt(n2);
      v *= nv > 0.0 ? std::max(0.0, 1.0 - mu / (Lip * nv)) : 0.0;
      const double tn = 0.5 * (1.0 + std::sqrt(1.0 + 4.0 * t * t));
      double dmax = 0.0, um = 0.0, dir = 0.0;
      for (int a = 0; a < m; ++a) {
        dmax = std::max(dmax, std::abs(v(a) - ul(a)));
        um = std::max(um, std::abs(v(a)));
        dir += (y(a) - v(a)) * (v(a) - ul(a));
      }
      if (dir > 0.0) { t = 1.0; y = v; }        // adaptive restart
      else { y = v + ((t - 1.0) / tn) * (v - ul); t = tn; }
      ul = v;
      if (dmax <= std::max(1e-14 * (1.0 + um), btol)) break;
    }
    put();
  }
};

}  // namespace sparsenal
#endif
