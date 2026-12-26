#ifndef SPARSENAL_GENLASSO_EDGE_SOLVER_H
#define SPARSENAL_GENLASSO_EDGE_SOLVER_H
// Solver for the y-form edge block  H = sigma * Df P Df^T + epsilon I  (nf x nf),
// shared by the dense y-form Newton step and the wide operator route.
//
// Edge form (default): H is formed and factored by sparse LLT, exactly as
// before. Every column j of Df with c_j free rows puts a c_j x c_j clique into
// H, so a hub vertex (star, scale-free, or all-pairs fusion graphs) makes H and
// its factor dense: a 3999-edge star gives 16M entries in H.
//
// Saddle form (chosen by freeset_edge_form_fills on R): P is the 0/1
// soft-threshold Jacobian (genlasso_soft_jacobian), so with R = Df restricted
// to the columns where P = 1, H = sigma R R^T + epsilon I and H u = g is the first block of the
// quasi-definite system
//     [ epsilon I    R        ] [u]   [g]
//     [ R^T       -(1/sigma) I] [w] = [0],      w = sigma R^T u,
// whose fill-reducing LDLT eliminates the sparse edge rows (two nonzeros each
// for a graph) and stays near the size of the graph Laplacian. The LDLT exists
// for any symmetric permutation of a quasi-definite matrix; its rounding error
// grows with the conditioning set by epsilon, so each solve is refined against
// the true H (two sparse products per pass) until the relative residual is
// at most 1e-13 or three passes have run.
#include <RcppEigen.h>
#include <algorithm>
#include <cmath>
#include <vector>
#include "freeset_solve.h"

namespace sparsenal {

class GenlassoEdgeSolver {
 public:
  typedef Eigen::SparseMatrix<double> SpMat;
  bool saddle = false;
  double epsilon = 0.0;

  // reg: the epsilon rule's scale-free factor (genlasso_edge_regularization);
  // epsilon = reg * max(1, max_i H_ii), bumped x10 on a failed factor (5 tries).
  // DfP = Df * diag(P) with P in {0, 1}, DfT = Df^T (p x nf).
  // Returns false if no factor succeeded.
  bool compute(const SpMat& DfP, const SpMat& DfT, double sigma, double reg) {
    nf_ = (int)DfT.cols();
    sigma_ = sigma;
    // Active columns: those with a nonzero entry of DfP (P_j = 1); R = Df there.
    const int p = (int)DfT.rows();
    std::vector<int> col(p, -1);
    for (int k = 0; k < DfP.outerSize(); ++k)
      for (SpMat::InnerIterator it(DfP, k); it; ++it)
        if (it.value() != 0.0) col[it.col()] = 0;
    int s = 0;
    for (int j = 0; j < p; ++j) if (col[j] == 0) col[j] = s++;
    {
      std::vector<Eigen::Triplet<double>> t;
      t.reserve(DfT.nonZeros());
      for (int r = 0; r < DfT.outerSize(); ++r)
        for (SpMat::InnerIterator it(DfT, r); it; ++it)
          if (col[it.row()] >= 0) t.emplace_back(r, col[it.row()], it.value());
      R_.resize(nf_, s);
      R_.setFromTriplets(t.begin(), t.end());
      R_.makeCompressed();
    }
    saddle = freeset_edge_form_fills(R_);
    double base = 1.0;
    if (!saddle) {
      H_ = (sigma * (DfP * DfT)).pruned();
      for (int k = 0; k < H_.outerSize(); ++k)
        for (SpMat::InnerIterator it(H_, k); it; ++it)
          if (it.row() == it.col()) base = std::max(base, it.value());
    } else {
      Eigen::VectorXd d = Eigen::VectorXd::Zero(nf_);   // H_ii = sigma sum_j R_ij^2
      for (int k = 0; k < R_.outerSize(); ++k)
        for (SpMat::InnerIterator it(R_, k); it; ++it) d(it.row()) += it.value() * it.value();
      if (nf_) base = std::max(base, sigma * d.maxCoeff());
    }
    epsilon = reg * base;
    SpMat I(nf_, nf_); I.setIdentity();
    for (int tryi = 0; tryi < 5; ++tryi) {
      if (!saddle) {
        llt_.compute(SpMat(H_ + epsilon * I));
        if (llt_.info() == Eigen::Success) return true;
      } else {
        const int ss = (int)R_.cols();
        std::vector<Eigen::Triplet<double>> t;
        t.reserve(2 * R_.nonZeros() + nf_ + ss);
        for (int i = 0; i < nf_; ++i) t.emplace_back(i, i, epsilon);
        for (int k = 0; k < R_.outerSize(); ++k)
          for (SpMat::InnerIterator it(R_, k); it; ++it) {
            t.emplace_back((int)it.row(), nf_ + (int)it.col(), it.value());
            t.emplace_back(nf_ + (int)it.col(), (int)it.row(), it.value());
          }
        for (int j = 0; j < ss; ++j) t.emplace_back(nf_ + j, nf_ + j, -1.0 / sigma);
        SpMat K(nf_ + ss, nf_ + ss);
        K.setFromTriplets(t.begin(), t.end());
        K.makeCompressed();
        ldlt_.compute(K);
        if (ldlt_.info() == Eigen::Success) return true;
      }
      epsilon *= 10.0;
    }
    return false;
  }

  Eigen::VectorXd solve(const Eigen::VectorXd& g) const {
    if (!saddle) return llt_.solve(g);
    return Eigen::VectorXd(solve_saddle(Eigen::MatrixXd(g)).col(0));
  }
  Eigen::MatrixXd solve(const Eigen::MatrixXd& G) const {
    if (!saddle) return llt_.solve(G);
    return solve_saddle(G);
  }

 private:
  int nf_ = 0;
  double sigma_ = 1.0;
  SpMat R_, H_;
  Eigen::SimplicialLLT<SpMat> llt_;
  Eigen::SimplicialLDLT<SpMat> ldlt_;

  Eigen::MatrixXd apply_H(const Eigen::MatrixXd& U) const {
    Eigen::MatrixXd RtU = R_.transpose() * U;
    return (sigma_ * (R_ * RtU) + epsilon * U).eval();
  }
  Eigen::MatrixXd first_block(const Eigen::MatrixXd& G) const {
    Eigen::MatrixXd rhs = Eigen::MatrixXd::Zero(nf_ + R_.cols(), G.cols());
    rhs.topRows(nf_) = G;
    return Eigen::MatrixXd(ldlt_.solve(rhs)).topRows(nf_);
  }
  Eigen::MatrixXd solve_saddle(const Eigen::MatrixXd& G) const {
    Eigen::MatrixXd U = first_block(G);
    const double gnorm = std::max(1.0, G.norm());
    for (int pass = 0; pass < 3; ++pass) {
      const Eigen::MatrixXd res = G - apply_H(U);
      if (!res.allFinite() || res.norm() <= 1e-13 * gnorm) break;
      U += first_block(res);
    }
    return U;
  }
};

}  // namespace sparsenal
#endif
