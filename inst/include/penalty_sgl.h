#ifndef SPARSENAL_PENALTY_SGL_H
#define SPARSENAL_PENALTY_SGL_H

#include "sparsenal_types.h"
#include <vector>

namespace sparsenal {

using Eigen::VectorXi;

// Sparse group lasso penalty primitives for
//   p(x) = lam1 * ||x||_1 + lam2 * sum_g w_g * ||x_g||_2
// over NON-overlapping groups that PARTITION {0,...,p-1}.
//
// Group representation:
//   gid : length-p 0-based VectorXi, gid[j] = group of coordinate j.
//   w   : length-#groups VectorXd (#groups = gid.maxCoeff()+1), per-group weight.
//
// References (paper_3_group.pdf):
//   Prop 2.1 / eq (5): prox decomposes as Prox_phi o Prox_varphi, i.e. an L1
//     soft-threshold followed by a per-group block soft-threshold.
//   eq (11): projection onto the L2-ball B of radius lam2*w_g.
//   eq (12): generalized Jacobian Sigma_g of that projection.
//   The block of (I - P^* Sigma P) used by the engine is (I - Sigma_g); here we
//   return Sigma_g itself.

// Build group -> coordinate-index lists in a single pass. groups[g] holds the
// coordinate indices j with gid[j] == g, in increasing order of j.
inline std::vector<std::vector<int>> sgl_group_index(const VectorXi& gid,
                                                     int ngroups) {
  std::vector<std::vector<int>> groups(ngroups);
  const int p = gid.size();
  for (int j = 0; j < p; ++j) groups[gid(j)].push_back(j);
  return groups;
}

// prox of p at u: v = soft(u, lam1); then per group block soft-threshold
//   v_g <- v_g * max(1 - lam2*w_g / ||v_g||, 0)   (0 if ||v_g|| == 0).
inline VectorXd sgl_prox(const VectorXd& u, const VectorXi& gid,
                         const VectorXd& w, double lam1, double lam2) {
  const int p = u.size();
  const int ng = (int)w.size();
  // Step 1: scalar soft-threshold (Prox_varphi).
  VectorXd v = soft_threshold(u, lam1);
  // Step 2: per-group block soft-threshold (Prox_phi). Accumulate per-group
  // squared norm in one pass, then scale.
  VectorXd nrm2 = VectorXd::Zero(ng);
  for (int j = 0; j < p; ++j) nrm2(gid(j)) += v(j) * v(j);
  VectorXd scale(ng);
  for (int g = 0; g < ng; ++g) {
    double nv = std::sqrt(nrm2(g));
    double thr = lam2 * w(g);
    scale(g) = (nv > 0.0) ? std::max(1.0 - thr / nv, 0.0) : 0.0;
  }
  for (int j = 0; j < p; ++j) v(j) *= scale(gid(j));
  return v;
}

// value p(x) = lam1*||x||_1 + lam2*sum_g w_g*||x_g||_2, one pass.
inline double sgl_value(const VectorXd& x, const VectorXi& gid,
                        const VectorXd& w, double lam1, double lam2) {
  const int p = x.size();
  const int ng = (int)w.size();
  double l1 = 0.0;
  VectorXd nrm2 = VectorXd::Zero(ng);
  for (int j = 0; j < p; ++j) {
    l1 += std::abs(x(j));
    nrm2(gid(j)) += x(j) * x(j);
  }
  double grp = 0.0;
  for (int g = 0; g < ng; ++g) grp += w(g) * std::sqrt(nrm2(g));
  return lam1 * l1 + lam2 * grp;
}

// Active groups: group g is active iff the block survives the block-soft step,
// i.e. ||soft(u_g, lam1)||_2 > lam2*w_g.
inline std::vector<int> sgl_active_groups(const VectorXd& u, const VectorXi& gid,
                                          const VectorXd& w, double lam1,
                                          double lam2) {
  const int p = u.size();
  const int ng = (int)w.size();
  VectorXd v = soft_threshold(u, lam1);
  VectorXd nrm2 = VectorXd::Zero(ng);
  for (int j = 0; j < p; ++j) nrm2(gid(j)) += v(j) * v(j);
  std::vector<int> act;
  for (int g = 0; g < ng; ++g)
    if (std::sqrt(nrm2(g)) > lam2 * w(g)) act.push_back(g);
  return act;
}

// Per-group generalized-Jacobian block Sigma_g for the projection onto the
// L2-ball of radius lam2*w_g (paper_3 eq 12), given the post-L1 vector v_g:
//   ||v_g|| >  lam2*w_g : Sigma_g = (lam2*w_g/||v_g||)(I - v_g v_g^T/||v_g||^2)
//   ||v_g|| <  lam2*w_g : Sigma_g = I            (block fully shrunk)
//   ||v_g|| == lam2*w_g : pick t = 1 element -> Sigma_g = I - v_g v_g^T/||v_g||^2
inline MatrixXd sgl_group_jacobian(const VectorXd& vg, double wg, double lam2) {
  const int k = vg.size();
  MatrixXd Sig = MatrixXd::Identity(k, k);
  double nv2 = vg.squaredNorm();
  double nv = std::sqrt(nv2);
  double thr = lam2 * wg;
  if (nv > thr) {
    // (thr/nv) * (I - v v^T / nv2)
    Sig *= thr / nv;
    Sig.noalias() -= (thr / (nv * nv2)) * (vg * vg.transpose());
  } else if (nv == thr && nv > 0.0) {
    // boundary: t = 1 representative element of the set-valued Jacobian.
    Sig.noalias() -= (1.0 / nv2) * (vg * vg.transpose());
  }
  // nv < thr  -> Sigma_g = I (already set)
  return Sig;
}

}  // namespace sparsenal

#endif  // SPARSENAL_PENALTY_SGL_H
