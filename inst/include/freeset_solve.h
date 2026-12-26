#ifndef SPARSENAL_FREESET_SOLVE_H
#define SPARSENAL_FREESET_SOLVE_H
#include <RcppEigen.h>
#include "sparse_factor.h"
#include <cstdlib>
#include <vector>
namespace sparsenal {
// TRUE when the edge-form block Cf Cf^T is predicted to fill far beyond the
// vertex-side (saddle) form. Each column j of Cf with c_j nonzeros puts a c_j x
// c_j clique into Cf Cf^T, so nnz(Cf Cf^T) <= sum_j c_j^2; eliminating the
// sparse rows of the saddle instead produces Cf^T Cf, with nnz <= sum_i r_i^2
// (r_i = row counts). The ratio of the two bounds is about 1 for chains and
// difference operators of any order, 2 for a 4-neighbor grid, 3.3 for a
// 5-nearest-neighbor graph, 6 for a preferential-attachment graph (whose edge
// factor is 42x the Laplacian's at p = 4000), q/2 for all-pairs fusion of q
// vertices, and m/4 for an m-edge star. Above 3 the saddle form is used.
// SSNAL_FREESET_SADDLE=0/1 forces the choice (for A/B measurement).
inline bool freeset_edge_form_fills(const Eigen::SparseMatrix<double>& Cf) {
  if (const char* e = std::getenv("SSNAL_FREESET_SADDLE")) {
    if (e[0] == '0') return false;
    if (e[0] == '1') return true;
  }
  const int nf = (int)Cf.rows(), p = (int)Cf.cols();
  std::vector<double> c(p, 0.0), r(nf, 0.0);
  for (int k = 0; k < Cf.outerSize(); ++k)
    for (Eigen::SparseMatrix<double>::InnerIterator it(Cf, k); it; ++it) {
      c[it.col()] += 1.0; r[it.row()] += 1.0;
    }
  double edge = 0.0, vert = 0.0;
  for (double v : c) edge += v * v;
  for (double v : r) vert += v * v;
  return nf > 0 && edge > 3.0 * vert;
}

// Solve (Hf + eps I) dz = gf, Hf = Cf H0^{-1} Cf^T, Cf sparse (nf x p).
// mode 1: H0 = (1/cval) I  -> Hf = cval * Cf Cf^T  -> sparse SimplicialLLT.
// mode 2: H0 sparse SPD     -> quasi-definite saddle [[H0, Cf^T],[Cf, -eps I]] SimplicialLDLT,
//         rhs=[0; -gf], dz = last nf entries  (=> (Hf + eps I) dz = gf).
// eps is Levenberg-retried (x10, up to 5 tries) on a failed factor; never returns NaN.
Eigen::VectorXd sparse_freeset_solve(
    int mode, double cval, const Eigen::SparseMatrix<double>* H0,
    const Eigen::SparseMatrix<double>& Cf, const Eigen::VectorXd& gf, double eps,
    const Eigen::VectorXd* curvature = nullptr, FreeSetFactor* workspace = nullptr);
#ifdef SPARSENAL_DEFINE_FREESET
Eigen::VectorXd sparse_freeset_solve(
    int mode, double cval, const Eigen::SparseMatrix<double>* H0,
    const Eigen::SparseMatrix<double>& Cf, const Eigen::VectorXd& gf, double eps,
    const Eigen::VectorXd* curvature, FreeSetFactor* workspace) {
  const int nf = (int)Cf.rows();
  if (nf == 0) return Eigen::VectorXd(0);
  FreeSetFactor local;
  FreeSetFactor& factor = workspace ? *workspace : local;
  auto& ldlt = factor.ldlt;
  if (mode == 1 && freeset_edge_form_fills(Cf)) {
    // Same system through the mode-2 saddle with H0 = (1/cval) I, whose
    // fill-reducing LDLT eliminates the sparse edge rows instead of forming
    // the dense hub cliques of Cf Cf^T.
    const int p = (int)Cf.cols();
    Eigen::SparseMatrix<double> H0d(p, p);
    H0d.reserve(Eigen::VectorXi::Constant(p, 1));
    for (int j = 0; j < p; ++j) H0d.insert(j, j) = 1.0 / cval;
    H0d.makeCompressed();
    return sparse_freeset_solve(2, 0.0, &H0d, Cf, gf, eps, curvature, &factor);
  }
  if (mode == 1) {
    Eigen::SparseMatrix<double> CCt = (cval * (Cf * Cf.transpose())).pruned();
    double e = eps;
    for (int t = 0; t < 5; ++t) {
      Eigen::SparseMatrix<double> Hf = CCt;
      for (int i = 0; i < nf; ++i)
        Hf.coeffRef(i,i) += e + (curvature ? (*curvature)(i) : 0.0);
      Hf.makeCompressed();
      // LDLT (not LLT): robust on near-singular SPD, e.g. the rank-deficient
      // graph-Laplacian Cf Cf^T, where LLT loses precision / forces eps to
      // escalate (over-damping the Newton step away from the dense solution).
      factor.compute(Hf);
      if (ldlt.info() == Eigen::Success) {
        Eigen::VectorXd dz = ldlt.solve(gf);
        if (ldlt.info() == Eigen::Success && dz.allFinite()) {
          // iterative refinement at the FIXED eps recovers full precision on
          // an ill-conditioned Hf, matching the dense (Hf + eps I) Newton step.
          for (int r = 0; r < 3; ++r) {
            Eigen::VectorXd resid = gf - Hf * dz;
            if (resid.lpNorm<Eigen::Infinity>() <= 1e-12) break;
            Eigen::VectorXd corr = ldlt.solve(resid);
            if (ldlt.info() != Eigen::Success || !corr.allFinite()) break;
            dz += corr;
          }
          if (dz.allFinite()) return dz;
        }
      }
      e *= 10.0;   // last-resort escalation only if the factor genuinely fails
    }
    return Eigen::VectorXd::Zero(nf);   // last-resort (caller's outer KKT still governs)
  }
  // mode 2: saddle K = [[H0, Cf^T],[Cf, -eps I]]
  const int p = (int)H0->rows();
  double e = eps;
  for (int t = 0; t < 5; ++t) {
    std::vector<Eigen::Triplet<double>> T;
    T.reserve(H0->nonZeros() + 2*Cf.nonZeros() + nf);
    for (int k = 0; k < H0->outerSize(); ++k)
      for (Eigen::SparseMatrix<double>::InnerIterator it(*H0,k); it; ++it)
        T.emplace_back((int)it.row(), (int)it.col(), it.value());
    for (int k = 0; k < Cf.outerSize(); ++k)
      for (Eigen::SparseMatrix<double>::InnerIterator it(Cf,k); it; ++it) {
        T.emplace_back(p + (int)it.row(), (int)it.col(), it.value());
        T.emplace_back((int)it.col(), p + (int)it.row(), it.value());
      }
    for (int i = 0; i < nf; ++i)
      T.emplace_back(p+i, p+i, -e-(curvature ? (*curvature)(i) : 0.0));
    Eigen::SparseMatrix<double> K(p+nf, p+nf);
    K.setFromTriplets(T.begin(), T.end()); K.makeCompressed();
    factor.compute(K);
    if (ldlt.info() == Eigen::Success) {
      Eigen::VectorXd rhs = Eigen::VectorXd::Zero(p+nf); rhs.tail(nf) = -gf;
      Eigen::VectorXd sol = ldlt.solve(rhs);
      if (ldlt.info() == Eigen::Success && sol.allFinite()) {
        // iterative refinement: the quasi-definite LDLT solve carries ~1e-6 error
        // on moderately conditioned saddles; one or two correction steps recover
        // the dense Newton step to full double precision.
        for (int r = 0; r < 3; ++r) {
          Eigen::VectorXd resid = rhs - K * sol;
          if (resid.lpNorm<Eigen::Infinity>() <= 1e-12) break;
          Eigen::VectorXd corr = ldlt.solve(resid);
          if (ldlt.info() != Eigen::Success || !corr.allFinite()) break;
          sol += corr;
        }
        if (sol.allFinite()) return sol.tail(nf);
      }
    }
    e *= 10.0;
  }
  return Eigen::VectorXd::Zero(nf);
}
#endif
} // namespace sparsenal
#endif
