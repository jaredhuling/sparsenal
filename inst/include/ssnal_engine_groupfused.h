#ifndef SSNAL_ENGINE_GROUPFUSED_H
#define SSNAL_ENGINE_GROUPFUSED_H
#include "sparsenal_types.h"   // Eigen typedefs (VectorXd, MatrixXd)
#include "penalty_sgl.h"       // sgl_group_index, sgl_group_jacobian
#include "freeset_solve.h"     // sparse_freeset_solve (mode 1 A=I / mode 2 sparse)
#include "genlasso_graph_newton.h"  // vertex-Laplacian step (interior rows)
#include "chol_update.h"       // chol_carry_enabled
#include "work_buffer.h"       // work_buffer_enabled
#include <Eigen/SparseCore>
#include <Eigen/SparseCholesky>
#include <Eigen/IterativeLinearSolvers>
#include <vector>
#include <memory>
#include <array>
#include <limits>
#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace sparsenal {

// ---------------------------------------------------------------------------
// Group fused lasso (Gaussian, RAW scale, no intercept):
//   min_beta 1/2 ||A beta - b||^2 + lam * sum_g w_g ||(D beta)_g||_2
// where the rows of D (m total) are partitioned into DISJOINT blocks g; block g
// is penalized by a group ell-2 norm with weight w_g. This is a genlasso x SGL
// hybrid: the genlasso y-form Schur skeleton (eliminate the D-dual z2, keep the
// D-block sparse) with the SGL per-block ell-2-ball projection and a
// tangent-projector generalized Jacobian on the dual z2.
//
// The y-form uses a fresh Schur factor as each block crosses its ball
// boundary or its tangent basis/constraint curvature changes. Alternative
// preconditioning is possible, but exact factor reuse requires the same
// operator. The z-form cache checks both basis and curvature.
//
// Pure group fusion => NO ell-1-on-beta block => lam1 = 0 => Pbar = I, s = q
// (no soft-threshold). The dual z2 lives in per-block ell-2-balls
// ||z2_g||_2 <= lam*w_g. Mirrors ssnal_genlasso_one_yform with these subs.
// ---------------------------------------------------------------------------

// z-form inner tolerance min(1e-3, max(1e-12, 0.1 kkt)), as in the
// generalized-lasso engine: early outer steps solve their subproblem loosely.
// SSNAL_GF_LOOSE_INNER=0 restores the former max(1e-13, min(tol_z, 0.1 kkt))
// (A/B only).
inline bool gf_loose_inner() {
  const char* e = std::getenv("SSNAL_GF_LOOSE_INNER");
  return !(e && e[0] == '0');
}

struct GroupfusedResult {
  VectorXd beta;
  VectorXd z2;
  double kkt;
  int outer;
  double stationarity;
  double complementarity;
  double feasibility;
};

// Threshold (on n) for HOISTING the n x n A A^T to the path level: when n is at
// most this, A A^T is formed ONCE in ssnal_groupfused_path and shared by every
// lambda's solve (Hyy = I + sigma A A^T is otherwise rebuilt each solve). This is
// purely a precompute-reuse switch, NOT a memory guard and NOT a feature cap:
// above the threshold each single-lambda solve simply forms its own A A^T (same
// result, just not shared). At n = 3000 the hoisted matrix is ~72 MB of doubles
// (the same budget as the lasso/genlasso Gram), hence the value.
static const int GROUPFUSED_AAT_HOIST_NMAX = 3000;

// Group structure for the m rows of D: gid[i] = block of D-row i (0-based);
// groups[g] = sorted list of D-row indices in block g; w[g] = block weight.
struct GfGroups {
  std::vector<std::vector<int>> groups;  // length ng
  VectorXi gid;                          // length m
  VectorXd w;                            // length ng
  int ng;
};

inline GfGroups gf_make_groups(const VectorXi& dgroups, const VectorXd& w) {
  GfGroups out;
  out.gid = dgroups;
  out.ng  = (int)w.size();
  out.w   = w;
  out.groups = sgl_group_index(dgroups, out.ng);
  return out;
}

// Block-boundary classification, shared by the Newton-step free-set builder and
// the projected-gradient norm. A block g is an OUTWARD-BOUNDARY block (its
// generalized Jacobian is the tangent projector I - u u^T, u = z2_g/||z2_g||)
// iff it sits on its ball boundary (||z2_g|| ~= lam*w_g) AND the descent step
// -g_z2 has an OUTWARD radial component (so an unconstrained move would leave the
// ball). The shared boundary tolerance is 1e-12*(1+rad). Interior and
// inward-boundary blocks are fully free. `nrm` and `udotg` (= u . g_z2_g) are
// returned so callers can reuse them (build u, project, etc.) without recompute.
inline bool gf_block_boundary(const std::vector<int>& idx, const VectorXd& z2,
                              const VectorXd& g_z2, double rad,
                              double& nrm, double& udotg) {
  double nrm2 = 0.0;
  for (int i : idx) nrm2 += z2(i) * z2(i);
  nrm = std::sqrt(nrm2);
  bool at_bd = (nrm > 0.0) && (nrm >= rad - 1e-12 * (1.0 + rad));
  udotg = 0.0;
  if (at_bd) for (int i : idx) udotg += (z2(i) / nrm) * g_z2(i);
  return at_bd && (udotg < 0.0);   // boundary => tangent-projector Jacobian
}

// Append, for an OUTWARD-BOUNDARY block, an orthonormal basis of its tangent
// subspace u^perp (k-1 columns, u = z2_g/||z2_g||) to a free-subspace basis T
// being built as triplets. Columns are placed at column offsets nf .. nf+k-2 and
// row indices idx[t]; the helper advances nf by k-1. Built via the Householder
// reflector mapping u -> e_0 (H = I - 2 v v^T / ||v||^2, v = u - sign(u_0) e_0):
// columns 1..k-1 of H span u^perp. Singleton blocks (k == 1) have tangent
// subspace {0} and add no columns. Shared verbatim by the y-form Newton step and
// the z-form Newton step (behavior-preserving extraction of identical inline
// code) so the two forms cannot drift.
inline void gf_tangent_basis(const std::vector<int>& idx, const VectorXd& z2,
                             double nrm,
                             std::vector<Eigen::Triplet<double>>& Ttrip,
                             int& nf) {
  const int k = (int)idx.size();
  if (k == 1) return;                       // tangent subspace is {0}: no free dir
  VectorXd u(k);
  for (int t = 0; t < k; ++t) u(t) = z2(idx[t]) / nrm;
  // Householder reflector mapping u -> e_0; columns 1..k-1 of H span u^perp.
  VectorXd v = u; v(0) -= (u(0) >= 0 ? 1.0 : -1.0);
  double vn2 = v.squaredNorm();
  for (int j = 1; j < k; ++j) {
    // column = e_j - (2 v_j / vn2) v
    double cf = (vn2 > 0.0) ? (2.0 * v(j) / vn2) : 0.0;
    for (int t = 0; t < k; ++t) {
      double val = (t == j ? 1.0 : 0.0) - cf * v(t);
      if (std::abs(val) > 1e-14) Ttrip.emplace_back(idx[t], nf + (j - 1), val);
    }
  }
  nf += (k - 1);
}

// Project z2 onto the per-block ell-2-balls ||z2_g|| <= lam*w_g (in place).
inline void gf_project_balls(VectorXd& z2, const GfGroups& G, double lam) {
  for (int g = 0; g < G.ng; ++g) {
    const std::vector<int>& idx = G.groups[g];
    double nrm2 = 0.0;
    for (int i : idx) nrm2 += z2(i) * z2(i);
    double nrm = std::sqrt(nrm2);
    double rad = lam * G.w(g);
    if (nrm > rad && nrm > 0.0) {
      double sc = rad / nrm;
      for (int i : idx) z2(i) *= sc;
    }
  }
}

struct GroupfusedCertificate {
  double stationarity;
  double complementarity;
  double feasibility;
  double kkt() const {
    return std::max(stationarity, std::max(complementarity, feasibility));
  }
};

// Complete original-problem KKT conditions, valid for arbitrary D rank:
//   grad_loss + D' z = 0, ||z_g|| <= lambda*w_g, and
//   (D beta)_g = prox_{lambda*w_g ||.||}((D beta)_g + z_g).
// The last equality is the subgradient/complementarity condition. Coefficient
// stationarity alone cannot certify the group penalty, even at full D rank.
GroupfusedCertificate gf_certificate(
    const VectorXd& beta, const VectorXd& grad_loss,
    const Eigen::SparseMatrix<double>& D, const GfGroups& G,
    double lam, const VectorXd& z, double Atb_scale);
#ifdef SPARSENAL_DEFINE_GROUPFUSED
GroupfusedCertificate gf_certificate(
    const VectorXd& beta, const VectorXd& grad_loss,
    const Eigen::SparseMatrix<double>& D, const GfGroups& G,
    double lam, const VectorXd& z, double Atb_scale) {
  const double inf = std::numeric_limits<double>::infinity();
  if (!beta.allFinite() || !grad_loss.allFinite() || !z.allFinite() ||
      !std::isfinite(Atb_scale)) return {inf, inf, inf};
  VectorXd Db = D * beta;
  VectorXd station = grad_loss + D.transpose() * z;
  const double scale = 1.0 + beta.cwiseAbs().maxCoeff() + Atb_scale;
  if (!Db.allFinite() || !station.allFinite() || !std::isfinite(scale))
    return {inf, inf, inf};
  GroupfusedCertificate out{station.cwiseAbs().maxCoeff()/scale, 0.0, 0.0};
  for (int g = 0; g < G.ng; ++g) {
    const auto& idx = G.groups[g];
    const double rad = lam * G.w(g);
    if (!std::isfinite(rad)) return {inf, inf, inf};
    double zn = 0.0, un = 0.0, vn = 0.0;
    for (int i : idx) {
      zn = std::hypot(zn, z(i));
      un = std::hypot(un, Db(i));
      vn = std::hypot(vn, Db(i)+z(i));
    }
    if (!std::isfinite(vn)) return {inf, inf, inf};
    const double shrink = vn > rad ? 1.0-rad/vn : 0.0;
    double normal = 0.0;
    for (int i : idx)
      normal = std::hypot(normal, Db(i)-shrink*(Db(i)+z(i)));
    out.complementarity = std::max(out.complementarity, normal/(1.0+un));
    out.feasibility = std::max(out.feasibility, std::max(0.0,zn-rad)/(1.0+rad));
  }
  return out;
}
#endif

// -------- Newton step (y-form) for the group-ball z2 ------------------------
// Newton variable (y in R^n, z2 in R^m). Hessian blocks (lam1 = 0, Pbar = I):
//   Hyy = I + sigma A A^T            (n x n dense, path-constant)
//   Hyz = sigma A D^T  S             (n x m: D-dual jacobian S applied)
//   Hzz = sigma D D^T  S + eps I     (m x m: block-tangent jacobian)
// where S = block-diagonal generalized Jacobian of the ball projection:
//   interior block (||z2_g|| < lam w_g)  -> S_g = I        (free, full move)
//   boundary block (||z2_g|| = lam w_g)  -> S_g = I - u u^T (tangent projector),
//     u = z2_g / ||z2_g||.
// Following penalty_sgl::sgl_group_jacobian, the projection-onto-ball Jacobian
// block is Sigma_g; the residual-side derivative we need for the dual Newton
// system is the block (I - Sigma_g) ... but for the genlasso y-form we directly
// build the Hzz/Hyz using the ACTIVE (free) z2 directions. A boundary block
// contributes only its TANGENT subspace; an interior block contributes fully.
//
// We mirror newton_step_yform's Schur elimination of z2. Because S is no longer
// a simple coordinate selection (interior) but also a tangent projector
// (boundary), we apply S on the dual side by forming, for the boundary blocks,
// the local dense projector and absorbing it into the relevant D-rows. The
// cleanest equivalent that keeps D sparse: split each block's contribution.
//
// Implementation: we form the "selected" D-dual operator E (m x m, block diag,
// sparse) = S (the jacobian). Then
//   Hyz = sigma (A D^T) E^T    (but E symmetric -> Hyz = sigma A D^T E)
//   Hzz = sigma (D D^T) E + eps I.
// To keep symmetry/SPD of the eliminated system, we work in the standard
// projected-Newton form used by genlasso: only the FREE/active directions enter
// (interior blocks fully, boundary blocks via tangent). We restrict to the set
// of "active" directions:
//   - interior block g: all |g| coordinates of z2_g are free,
//   - boundary block g: the tangent subspace of z2_g is free (dim |g| - 1).
// Concretely we build a sparse selector/basis T (m x nf) whose columns are an
// orthonormal-in-each-block basis of the free subspace, then
//   Hyz_f = sigma (A D^T) T   (n x nf),  Hzz_f = sigma T^T (D D^T) T + eps I.
// For an interior block T's columns are the |g| unit vectors; for a boundary
// block they are |g|-1 vectors spanning u^perp. The Newton increment in the
// free subspace is mapped back via T.
// ---------------------------------------------------------------------------

struct GfNewtonStep { VectorXd dy; VectorXd dz2; };  // dz2 length m (full)

inline GfNewtonStep gf_newton_step(
    const MatrixXd& A,                            // n x p
    const MatrixXd& Hyy,                          // n x n
    const Eigen::SparseMatrix<double>& D,         // m x p
    const Eigen::SparseMatrix<double>& Dt,        // p x m
    const VectorXd& g_y,                          // length n
    const VectorXd& g_z2,                         // length m
    const GfGroups& G, const VectorXd& z2, double lam,
    double sigma) {
  // A block is "boundary" (Jacobian = tangent projector) only when it sits on
  // the ball boundary AND the descent step (-g_z2) would push it further OUT
  // (radial outward component), mirroring the genlasso box "active" test
  // (at_hi && grad < 0). Otherwise it is "interior" (full identity block): this
  // covers strictly-interior blocks and boundary blocks whose step points back
  // inward (which must stay free so the Newton step can move them inward).
  const int m = (int)D.rows();
  GfNewtonStep out;

  // Build the per-block free-subspace basis T (m x nf) as triplets, and record
  // for boundary blocks the tangent structure. nf = sum over free dims.
  std::vector<Eigen::Triplet<double>> Ttrip;
  Ttrip.reserve(m);
  int nf = 0;
  std::vector<double> curvature;
  for (int g = 0; g < G.ng; ++g) {
    const std::vector<int>& idx = G.groups[g];
    const int k = (int)idx.size();
    double nrm, udotg;
    double rad = lam * G.w(g);
    if (rad == 0.0) continue;  // a zero-radius ball has no free direction
    bool boundary = gf_block_boundary(idx, z2, g_z2, rad, nrm, udotg);
    // Interior or inward-boundary block: fully free -> identity columns.
    // Outward-boundary block: only tangent directions (u^perp) are free.
    if (!boundary) {
      // interior: each coordinate is a free direction
      for (int t = 0; t < k; ++t) Ttrip.emplace_back(idx[t], nf + t, 1.0);
      nf += k;
      curvature.insert(curvature.end(), k, 0.0);
    } else {
      // Outward-boundary block: only its tangent subspace u^perp (k-1 cols) is
      // free. Singleton blocks add no column (the genlasso "pinned at box" case).
      gf_tangent_basis(idx, z2, nrm, Ttrip, nf);
      // Curvature of the active ball constraint in its tangent directions.
      // Omitting this term treats a sphere as a flat face and can stall the
      // projected Newton step even when coefficient stationarity is tiny.
      curvature.insert(curvature.end(), k-1, -udotg/rad);
    }
  }

  if (nf == 0) {                                  // no free dual directions
    out.dy = Hyy.llt().solve(g_y);
    out.dz2 = VectorXd::Zero(m);
    return out;
  }

  Eigen::SparseMatrix<double> T(m, nf);
  T.setFromTriplets(Ttrip.begin(), Ttrip.end());

  // DfT = D^T T  (p x nf, sparse);  Hyz = sigma A * DfT (n x nf dense)
  Eigen::SparseMatrix<double> DfT = pruned_product(Dt, T);
  // Dense-times-sparse: n nnz(DfT) flops (densifying DfT first cost n p nf).
  MatrixXd Hyz = sigma * (A * DfT);               // n x nf
  // Hzz_f = sigma * DfT^T DfT-equivalent? No: Hzz = sigma T^T (D D^T) T.
  // (D D^T) = (D^T)^T (D^T): DfT = D^T T => T^T D D^T T = DfT^T DfT.
  Eigen::SparseMatrix<double> Hzz = (sigma * (Eigen::SparseMatrix<double>(DfT.transpose()) * DfT)).pruned();
  for (int i=0; i<nf; ++i) Hzz.coeffRef(i,i) += curvature[i];

  double base = 1.0;
  for (int kk = 0; kk < Hzz.outerSize(); ++kk)
    for (Eigen::SparseMatrix<double>::InnerIterator it(Hzz, kk); it; ++it)
      if (it.row() == it.col()) base = std::max(base, it.value());
  double eps = 1e-9 * base;
  Eigen::SparseMatrix<double> I(nf, nf); I.setIdentity();
  Eigen::SimplicialLLT<Eigen::SparseMatrix<double>> hzz_llt;
  for (int tryi = 0; tryi < 6; ++tryi) {
    Eigen::SparseMatrix<double> Hzz_e = Hzz + eps * I;
    hzz_llt.compute(Hzz_e);
    if (hzz_llt.info() == Eigen::Success) break;
    eps *= 10.0;
  }
  if (hzz_llt.info() != Eigen::Success)
    Rcpp::stop("groupfused y-form: sparse Hzz Cholesky failed after eps bumps");

  // free-set gradient gf = T^T g_z2 (length nf)
  VectorXd gf = T.transpose() * g_z2;
  VectorXd u = hzz_llt.solve(gf);                 // nf
  VectorXd rhs = g_y - Hyz * u;                   // n

  // Dense Schur: S_y = Hyy - Hyz Hzz^{-1} Hyz^T (n x n SPD), direct solve.
  MatrixXd W = hzz_llt.solve(MatrixXd(Hyz.transpose()));  // nf x n
  MatrixXd S_y = Hyy - Hyz * W;                   // n x n
  Eigen::LLT<MatrixXd> fac(S_y);
  double seps = 1e-12 * std::max(1.0, S_y.diagonal().maxCoeff());
  for (int tryi = 0; tryi < 6 && fac.info() != Eigen::Success; ++tryi) {
    MatrixXd S2 = S_y; S2.diagonal().array() += seps;
    fac.compute(S2); seps *= 10.0;
  }
  if (fac.info() != Eigen::Success)
    Rcpp::stop("groupfused y-form: dense Schur Cholesky failed after eps bumps");
  out.dy = fac.solve(rhs);
  VectorXd dzf = u - hzz_llt.solve(VectorXd(Hyz.transpose() * out.dy));  // nf
  out.dz2 = T * dzf;                              // map back to R^m
  return out;
}

// -------- denoising free-set step: factor when cheap, CG when it fills -------
// Solves (cval Df Df' + diag(curvature) + eps I) dz = gf (Hf of the z-form with
// H0 = I / cval). The direct route factors, as sparse_freeset_solve does,
// either the edge form or the vertex saddle; on expander graphs (Erdos-Renyi,
// the hubs of preferential attachment) that factor fills to about q^2 entries
// and each Newton step cost about 0.2 s at p = 3000. When the symbolic analysis
// of that matrix predicts more than graph_pcg_flops_threshold() flops, the
// system is solved instead by Jacobi-preconditioned conjugate gradients with
// Df applied twice per iteration (O(nnz(Df))). gf = Df x(z) lies in range(Hf),
// so the system is consistent. A CG solve that misses its residual target
// within 500 iterations falls back to the factor, and the rest of that
// lambda's solve factors directly: at a degenerate lambda of an Erdos-Renyi
// path, uncapped CG failed 947 times and took most of the fit.
// SSNAL_GF_PCG=0/1 forces the factor / CG (A/B only).
inline int gf_pcg_forced() {
  if (const char* e = std::getenv("SSNAL_GF_PCG")) {
    if (e[0] == '0') return 0;
    if (e[0] == '1') return 1;
  }
  return -1;
}

// Symbolic analysis cached across Newton steps: the pattern of the factored
// matrix changes only when a block switches between interior and boundary,
// while the ordering and symbolic analysis took about 40% of a denoising step
// (grid, p = 3072, macOS sample profile). Keyed on the exact compressed
// pattern, so a reused analysis is the one a fresh call would compute.
struct GfDenoiseFactor {
  bool valid = false, saddle = false;
  bool cg_failed = false;   // CG missed its target in this solve: factor from now on
  double flops = 0.0;
  SparsePattern pattern;
  LdltFillProbe ldlt;
  bool same_pattern(const Eigen::SparseMatrix<double>& K, bool sad) const {
    return valid && sad == saddle && pattern.matches(K);
  }
  void analyze(const Eigen::SparseMatrix<double>& K, bool sad) {
    ldlt.analyzePattern(K);
    flops = ldlt.flops();
    pattern.record(K);
    saddle = sad; valid = true;
  }
};

inline VectorXd gf_denoise_freeset_step(double cval, const Eigen::SparseMatrix<double>& Df,
    const VectorXd& gf, double eps, const VectorXd& curvature, GfDenoiseFactor& cache) {
  const int nf = (int)Df.rows(), p = (int)Df.cols();
  if (nf == 0) return VectorXd(0);
  const bool saddle = freeset_edge_form_fills(Df);
  // The matrix the direct route factors, with the diagonal always present so
  // that a Levenberg retry keeps the pattern.
  auto build = [&](double e) {
    if (saddle) {
      std::vector<Eigen::Triplet<double>> T;
      T.reserve(p + 2 * Df.nonZeros() + nf);
      for (int j = 0; j < p; ++j) T.emplace_back(j, j, 1.0 / cval);
      for (int k = 0; k < Df.outerSize(); ++k)
        for (Eigen::SparseMatrix<double>::InnerIterator it(Df, k); it; ++it) {
          T.emplace_back(p + (int)it.row(), (int)it.col(), it.value());
          T.emplace_back((int)it.col(), p + (int)it.row(), it.value());
        }
      for (int i = 0; i < nf; ++i) T.emplace_back(p + i, p + i, -e - curvature(i));
      Eigen::SparseMatrix<double> K(p + nf, p + nf);
      K.setFromTriplets(T.begin(), T.end());
      K.makeCompressed();
      return K;
    }
    Eigen::SparseMatrix<double> Dg(nf, nf);
    std::vector<Eigen::Triplet<double>> T;
    T.reserve(nf);
    for (int i = 0; i < nf; ++i) T.emplace_back(i, i, e + curvature(i));
    Dg.setFromTriplets(T.begin(), T.end());
    Eigen::SparseMatrix<double> K = cval * (Df * Df.transpose());
    K = K + Dg;
    K.makeCompressed();
    return K;
  };
  Eigen::SparseMatrix<double> K = build(eps);
  if (!cache.same_pattern(K, saddle)) cache.analyze(K, saddle);
  const int forced = gf_pcg_forced();
  const bool use_cg = forced == 1 ||
      (forced < 0 && !cache.cg_failed && cache.flops > graph_pcg_flops_threshold());
  if (use_cg) {
    const Eigen::SparseMatrix<double> DfT = Df.transpose();
    VectorXd dg = curvature.array() + eps;            // Jacobi diagonal
    for (int k = 0; k < DfT.outerSize(); ++k)
      for (Eigen::SparseMatrix<double>::InnerIterator it(DfT, k); it; ++it)
        dg(k) += cval * it.value() * it.value();
    auto apply = [&](const VectorXd& v) -> VectorXd {
      VectorXd t = DfT * v;
      VectorXd out = cval * (Df * t);
      out.array() += (curvature.array() + eps) * v.array();
      return out;
    };
    VectorXd u = VectorXd::Zero(nf), r = gf;
    const double stop = 1e-10 * gf.norm();
    VectorXd zz = r.cwiseQuotient(dg), dir = zz;
    double rz = r.dot(zz);
    const int max_it = 500;
    for (int it = 0; it < max_it; ++it) {
      if (!(r.norm() > stop)) {
        diag_work(Work::genlasso_graph_pcg_accepted);
        return u;
      }
      const VectorXd Ad = apply(dir);
      const double den = dir.dot(Ad);
      if (!std::isfinite(rz) || rz <= 0.0 || !std::isfinite(den) || den <= 0.0) break;
      diag_work(Work::cg_iterations);
      const double alpha = rz / den;
      u += alpha * dir; r -= alpha * Ad;
      zz = r.cwiseQuotient(dg);
      const double next = r.dot(zz);
      dir = zz + (next / rz) * dir; rz = next;
    }
    diag_work(Work::genlasso_graph_pcg_failed);
    cache.cg_failed = true;
  }
  // Direct route (as sparse_freeset_solve): LDLT, refinement at the fixed eps,
  // eps escalated only when the factorization fails.
  double e = eps;
  for (int t = 0; t < 5; ++t) {
    if (t > 0) K = build(e);
    cache.ldlt.factorize(K);
    if (cache.ldlt.info() == Eigen::Success) {
      VectorXd rhs;
      if (saddle) { rhs = VectorXd::Zero(p + nf); rhs.tail(nf) = -gf; } else rhs = gf;
      VectorXd sol = cache.ldlt.solve(rhs);
      if (cache.ldlt.info() == Eigen::Success && sol.allFinite()) {
        for (int it = 0; it < 3; ++it) {
          const VectorXd resid = rhs - K * sol;
          if (resid.lpNorm<Eigen::Infinity>() <= 1e-12) break;
          const VectorXd corr = cache.ldlt.solve(resid);
          if (cache.ldlt.info() != Eigen::Success || !corr.allFinite()) break;
          sol += corr;
        }
        if (sol.allFinite()) return saddle ? VectorXd(sol.tail(nf)) : sol;
      }
    }
    e *= 10.0;
  }
  return VectorXd::Zero(nf);
}

// For interior rows I and tangent operator R = TT' D, put
// u = xz - H0^{-1} D' dz. The Newton equations imply D_I u = 0
// and diag(cT) dT = R u. Thus u = N alpha for the component indicators
// of I. Project H0 u + R' dT + D_I' dI = r onto N, solve for alpha,
// then recover dI from the remaining vertex demands. The caller checks
// both blocks in the original Newton equations before accepting this step.
inline bool gf_component_candidate(const MatrixXd& G, double shift,
    const GraphRows& rows, const std::vector<int>& interior,
    const Eigen::SparseMatrix<double>& TT, const Eigen::SparseMatrix<double>& R,
    const VectorXd& cT, const VectorXd& r, double budget, VectorXd& dz) {
  const int p = G.cols(), nI = interior.size();
  if (p < 96 || nI < p/3 || std::getenv("SSNAL_NO_GF_COMPONENT")) return false;
  std::vector<int> freeidx;
  freeidx.reserve(nI);
  for (int e : interior) freeidx.push_back(p+e);
  const GraphComponents graph(p,rows,freeidx);
  const auto& label = graph.label;
  const int q = graph.size.size();
  if (q > 0.65*p || double(q)*q*q/3 + 6.0*p*p > budget) return false;
  MatrixXd GN, M;
  dense_component_gram(G,label,graph.size,shift,GN,M);
  VectorXd b=VectorXd::Zero(q);
  for (int j=0;j<p;++j) b(label[j]) += r(j);
  // Sum each tangent row within components before taking outer products.
  Eigen::SparseMatrix<double> RN;
  if (cT.size()) {
    std::vector<Eigen::Triplet<double>> entries;
    entries.reserve(R.nonZeros());
    for (int j=0;j<p;++j)
      for (Eigen::SparseMatrix<double>::InnerIterator it(R,j);it;++it)
        entries.emplace_back(it.row(),label[j],it.value());
    RN.resize(cT.size(),q);
    RN.setFromTriplets(entries.begin(),entries.end());
    const Eigen::SparseMatrix<double> W =
        Eigen::SparseMatrix<double>(RN.transpose()) * cT.cwiseInverse().asDiagonal() * RN;
    for (int j=0;j<q;++j)
      for (Eigen::SparseMatrix<double>::InnerIterator it(W,j);it;++it)
        M(it.row(),j) += it.value();
  }
  Eigen::LLT<Eigen::Ref<MatrixXd>> factor(M);
  if (factor.info()!=Eigen::Success) return false;
  const VectorXd alpha=factor.solve(b);
  if (!alpha.allFinite()) return false;
  VectorXd demand = r - GN*alpha;
  for (int j=0;j<p;++j) demand(j) -= shift * alpha(label[j]);
  dz.setZero(TT.rows());
  if (cT.size()) {
    const VectorXd dT=(RN*alpha).cwiseQuotient(cT);
    demand -= R.transpose()*dT;
    dz = TT*dT;
  }
  VectorXd dI;
  if (!graph.flow(rows,freeidx,demand,dI)) return false;
  for (int k=0;k<nI;++k) dz(interior[k])=dI(k);
  return dz.allFinite();
}

// -------- tall z-form Newton step without the nf x nf matrix ----------------
// The free-set step solves (Hf) dz = gf with
//   Hf = Df H0^{-1} Df' + C,   Df = T'D,   gf = T' grad,
// C = diag(curvature): 0 on the rows of interior blocks (set I, whose free
// directions are the unit vectors of their D rows) and c_g = (u_g'grad_g)/rad_g
// > 0 on the k-1 tangent directions of an outward-boundary block (set T). In
// block form, with v = H0^{-1} (D_I'dz_I + Df_T'dz_T),
//   D_I v = gf_I,   Df_T v + C_T dz_T = gf_T.
// The second gives dz_T = C_T^{-1} (gf_T - Df_T v); substituting into
// H0 v = D_I'dz_I + Df_T'dz_T gives
//   M v = D_I'dz_I + b0,  M = H0 + Df_T' C_T^{-1} Df_T,  b0 = Df_T' C_T^{-1} gf_T,
// so D_I M^{-1} D_I' dz_I = gf_I - D_I M^{-1} b0. Since gf = T'D x(z) with
// H0 x(z) = r (r = d0 - D'z) and Df_T x(z) = gf_T, M x(z) = r + b0, so the
// right side is D_I M^{-1} r: the system genlasso_graph_newton solves (with H0
// replaced by M and the free rows I), when the rows of D are weighted incidence
// rows. Cost: one p x p Cholesky of M plus the vertex-Laplacian solve, against
// p^2 nf + nf^3/3 for forming and factoring Hf. The assembled step is checked
// against the full system with one H0 solve; on failure the caller's dense
// route runs.
inline bool gf_tangent_newton_step(
    const MatrixXd& XtX, double inv_sigma, const Eigen::SparseMatrix<double>& D,
    const Eigen::SparseMatrix<double>& Dt, const GraphRows& rows,
    const std::vector<int>& int_rows, const Eigen::SparseMatrix<double>& TT,
    const VectorXd& cT, const VectorXd& r, const VectorXd& xz, const VectorXd& grad,
    const std::function<VectorXd(const VectorXd&)>& H0solve, double budget,
    VectorXd& dz, MatrixXd* meff_buf = nullptr, MatrixXd* m_buf = nullptr) {
  const int p = (int)XtX.cols(), m = (int)D.rows(), nI = (int)int_rows.size();
  const int nT = (int)TT.cols();
  if (!rows.valid) return false;
  if ((double)p * p * p / 3.0 > budget) return false;
  if (nT > 0 && !(cT.minCoeff() > 0.0)) return false;
  Eigen::SparseMatrix<double> DfT;                       // nT x p
  if (nT > 0) DfT = pruned_product(Eigen::SparseMatrix<double>(TT.transpose()), D);
  const VectorXd gfT = TT.transpose() * grad;
  auto passes = [&](const VectorXd& direction) {
    if (!direction.allFinite()) return false;
    const VectorXd Du = D * H0solve(VectorXd(Dt * direction));
    double res2 = 0.0, gf2 = 0.0;
    for (int i : int_rows) {
      const double d = Du(i) - grad(i);
      res2 += d*d; gf2 += grad(i)*grad(i);
    }
    if (nT > 0) {
      const VectorXd rT = TT.transpose()*Du + cT.cwiseProduct(TT.transpose()*direction) - gfT;
      res2 += rT.squaredNorm(); gf2 += gfT.squaredNorm();
    }
    VectorXd ra = VectorXd::Zero(m), ca = VectorXd::Zero(p);
    for (int k = 0; k < D.outerSize(); ++k)
      for (Eigen::SparseMatrix<double>::InnerIterator it(D, k); it; ++it) {
        ra(it.row()) += std::abs(it.value()); ca(it.col()) += std::abs(it.value());
      }
    const double dmax = (m ? ra.maxCoeff() : 0.0) * (p ? ca.maxCoeff() : 0.0);
    const double floor_abs = 1e-12 * std::sqrt(dmax) * xz.norm();
    return std::sqrt(res2) <= 1e-8 * std::sqrt(gf2) + 1e-9 * direction.norm() + floor_abs + 1e-300;
  };
  if (gf_component_candidate(XtX,inv_sigma,rows,int_rows,TT,DfT,cT,r,budget,dz) &&
      passes(dz)) {
    diag_work(Work::groupfused_tangent_newton_accepted);
    return true;
  }
  // Meff and M are p x p; with the caller's buffers their storage
  // is reused from step to step (an assignment of the same shape does not
  // reallocate), and M is factored in place.
  MatrixXd meff_local, m_local;
  MatrixXd& Meff = meff_buf ? *meff_buf : meff_local;
  Meff = XtX;                                            // M - inv_sigma I
  VectorXd b0 = VectorXd::Zero(p);
  if (nT > 0) {
    const VectorXd cinv = cT.cwiseInverse();
    Eigen::SparseMatrix<double> W = Eigen::SparseMatrix<double>(DfT.transpose()) * cinv.asDiagonal() * DfT;
    for (int k = 0; k < W.outerSize(); ++k)
      for (Eigen::SparseMatrix<double>::InnerIterator it(W, k); it; ++it)
        Meff(it.row(), it.col()) += it.value();
    b0 = DfT.transpose() * gfT.cwiseProduct(cinv);
  }
  MatrixXd& M = m_buf ? *m_buf : m_local;
  M = Meff;
  M.diagonal().array() += inv_sigma;
  Eigen::LLT<Eigen::Ref<MatrixXd>> Mllt(M);
  if (Mllt.info() != Eigen::Success) return false;
  VectorXd zfull = VectorXd::Zero(m);                    // scattered dz_I
  if (nI > 0) {
    const VectorXd Dxm = D * VectorXd(Mllt.solve(r));
    VectorXd gfI(nI);
    std::vector<int> freeidx(nI);
    for (int k = 0; k < nI; ++k) { gfI(k) = Dxm(int_rows[k]); freeidx[k] = int_rows[k] + p; }
    const std::function<VectorXd(const VectorXd&)> Msolve =
        [&](const VectorXd& v) -> VectorXd { return Mllt.solve(v); };
    VectorXd dzI;
    if (!genlasso_graph_newton(&Meff, inv_sigma, p, rows, freeidx, r, &Msolve, gfI,
                               budget - (double)p * p * p / 3.0, dzI)) return false;
    for (int k = 0; k < nI; ++k) zfull(int_rows[k]) = dzI(k);
  }
  const VectorXd v = Mllt.solve(VectorXd(b0 + Dt * zfull));
  dz = zfull;
  if (nT > 0) {
    const VectorXd dzT = (gfT - DfT * v).cwiseQuotient(cT);
    dz += TT * dzT;
  }
  if (!passes(dz)) {
    diag_work(Work::groupfused_tangent_newton_rejected);
    return false;
  }
  diag_work(Work::groupfused_tangent_newton_accepted);
  return true;
}

// SSNAL_GF_TANGENT_NEWTON=0 keeps the dense nf x nf route (A/B only).
inline bool gf_tangent_newton_enabled() {
  const char* e = std::getenv("SSNAL_GF_TANGENT_NEWTON");
  return !(e && e[0] == '0');
}


// Selection-row elimination: on by default for every eligible caller (the
// caller must explicitly allow it). Undocumented diagnostic switch:
// SSNAL_GF_SELECTION_NEWTON starting with 0 turns it off; any other value,
// or none, leaves it on.
inline bool gf_selection_enabled() {
  const char* e = std::getenv("SSNAL_GF_SELECTION_NEWTON");
  return !(e && e[0] == '0');
}
// Radial part of the corrected step: each listed block, strictly inside its
// ball, moves along u = z_g/||z_g|| onto its sphere (dz_g += (r_g - ||z_g||) u).
// When every free block is forced (no free direction left), this is the whole
// step and the line search runs on it.
inline void gf_add_radial_moves(const GfGroups& G, const VectorXd& z, double lam,
                                const std::vector<int>& blocks, VectorXd& dz) {
  for (int g : blocks) {
    double nrm2 = 0.0;
    for (int i : G.groups[g]) nrm2 += z(i) * z(i);
    const double nrm = std::sqrt(nrm2), gap = lam * G.w(g) - nrm;
    if (nrm > 0.0 && gap > 0.0) for (int i : G.groups[g]) dz(i) += gap * z(i) / nrm;
  }
}
// Undocumented A/B switches for the z-form, read once per solve:
// SSNAL_GF_ACTIVE_CORRECTION and SSNAL_GF_ADAPTIVE_FORCING starting with 0 turn
// off the active-set correction and the adaptive forcing term.
inline bool gf_env_on(const char* name) {
  const char* e = std::getenv(name);
  return !(e && e[0] == '0');
}
// The active-set correction runs only when requested for a path call
// (ssnal_groupfused_path_cpp(active_correction = TRUE)): during certification,
// the points whose KKT residual failed on the default route are re-solved
// with it, so its cost falls only on those points. Set and restored by
// GfCorrectionScope.
inline bool& gf_active_correction_requested() { static bool on = false; return on; }
struct GfCorrectionScope {
  bool saved;
  explicit GfCorrectionScope(bool on) : saved(gf_active_correction_requested()) {
    gf_active_correction_requested() = on;
  }
  ~GfCorrectionScope() { gf_active_correction_requested() = saved; }
};
inline std::vector<int> gf_selection_map(const Eigen::SparseMatrix<double>& D) {
  std::vector<int> map(D.rows(), -1);
  for (int j=0; j<D.outerSize(); ++j)
    for (Eigen::SparseMatrix<double>::InnerIterator it(D,j); it; ++it) {
      if (it.value()==0.0) continue;
      if (it.value()!=1.0 || map[it.row()]>=0) return {};
      map[it.row()]=j;
    }
  for (int j:map) if (j<0) return {};
  return map;
}
// Free-set Newton step of the z-form for a D whose rows each select one
// coefficient (D_i = e_map(i)'), solved in coefficient space.
//   H0 = X'X + I/sigma, x = x(z) = H0^{-1}(d0 - D'z), grad = D x.
//   Original system: (T'D H0^{-1} D'T + C) dz_f = T' grad, dz = T dz_f, with T the
//   identity on interior blocks and the tangent basis of outward-boundary
//   blocks, C = c_g = (u'grad)/(lam w_g) > 0 on tangent columns.
// Unknown v = H0^{-1} D'dz (the increment of x). Interior rows give v_j = x_j
// on every coefficient j with an interior row (pinned). A boundary block gives
// dz_g = P_g (grad_g - S_g v) / c_g, P_g = I - u u'. With B = sum_g S_g'P_g S_g/c_g,
// H0 v = D'dz on the unpinned set U reads
//   (H0 + B)_UU v_U = B_UU x_U - (H0)_{U,Pn} x_Pn,
// and the interior duals of each pinned coefficient share
// (H0 v - S'dz_boundary)_j equally (the minimum-norm choice, which is the
// limit of the dense route's Levenberg step). v is solved for directly, so
// the step is not formed by cancelling quantities of the size of H0 x.
// Acceptance: the residual r of the original free system (rebuilt from D and
// the H0 factor, independently of the reduction) must satisfy
//   ||r|| <= eta ||P grad|| + 64 eps (||grad|| + ||D H0^{-1} D'dz||)
//            + 1e-9 max(1, max_j (H0^{-1})_jj) ||dz||,
// and, with the adaptive forcing term, model ascent Pg'dz - dz'K dz / 2 >= 0
// with Pg'dz > 0 (ascent, which a forcing term below 1 does not imply when the
// Newton matrix is ill conditioned). The first term is the inexact-Newton forcing term: the caller
// passes eta = max(1e-8, min(0.9, ||P grad|| / ||P grad_0||)), with P grad_0
// the projected gradient at the start of the inner solve (the Dembo,
// Eisenstat and Steihaug order condition eta = O(||P grad||), normalized;
// cap 0.9 as in Eisenstat and Walker 1996), or
// the fixed 1e-8 when the adaptive term is switched off. The second is the noise
// level of the final subtraction D H0^{-1} D'dz - grad and the block
// projections; it does not cover the forward error of the H0 solve. The third
// is on the scale of the dense route's Levenberg term 1e-9 max(1, max diag),
// since the diagonal of D H0^{-1} D' is (H0^{-1})_{map(i),map(i)}. A step
// that fails gets one step of iterative refinement of the reduced solve (same
// factor) and is checked again; a step that still fails falls back to the
// solve over the rows of D. max_j (H0^{-1})_jj is computed only when the
// first two terms fail, once per factor (hinv_max < 0: not yet computed), as
// the largest squared column norm of L^{-1}, H0 = L L' (a dense triangular
// solve against the identity, about p^3 flops). Blocks flagged in `force`
// (strictly inside their ball, outward gradient) are treated as boundary
// blocks, as in the caller's active-set correction.
bool gf_selection_newton_step(
    const MatrixXd& XtX, double inv_sigma, const Eigen::SparseMatrix<double>& D,
    const Eigen::SparseMatrix<double>& Dt, const GfGroups& G,
    const std::vector<int>& map, const VectorXd& z, double lam,
    const VectorXd& xz, const VectorXd& grad,
    const Eigen::LLT<MatrixXd>& Hfac, double& hinv_max, VectorXd& dz,
    double eta = 1e-8, bool ascent_check = false,
    const std::vector<char>* force = nullptr, double ug_floor = 0.0);
#ifdef SPARSENAL_DEFINE_GROUPFUSED
bool gf_selection_newton_step(
    const MatrixXd& XtX, double inv_sigma, const Eigen::SparseMatrix<double>& D,
    const Eigen::SparseMatrix<double>& Dt, const GfGroups& G,
    const std::vector<int>& map, const VectorXd& z, double lam,
    const VectorXd& xz, const VectorXd& grad,
    const Eigen::LLT<MatrixXd>& Hfac, double& hinv_max, VectorXd& dz,
    double eta, bool ascent_check,
    const std::vector<char>* force, double ug_floor) {
  const int p=XtX.cols(), m=D.rows();
  if ((int)map.size()!=m || !(inv_sigma>0.0) || !std::isfinite(inv_sigma) ||
      !std::isfinite(lam) || lam<0.0 || !xz.allFinite() ||
      !grad.allFinite()) return false;
  const VectorXd minus_grad=-grad;
  VectorXd counts=VectorXd::Zero(p), curvature=VectorXd::Zero(G.ng);
  VectorXd norms=VectorXd::Zero(G.ng);
  std::vector<char> boundary(G.ng,0);
  for (int g=0;g<G.ng;++g) {
    const double rad=lam*G.w(g);
    if (!std::isfinite(rad) || rad<0.0) return false;
    if (!(rad>0)) continue;
    double nrm, udotg;
    boundary[g]=gf_block_boundary(G.groups[g],z,minus_grad,rad,nrm,udotg);
    if (!boundary[g] && force && (*force)[g] && nrm>0.0) {
      udotg=0.0; for (int i:G.groups[g]) udotg+=(z(i)/nrm)*minus_grad(i);
      boundary[g]=udotg<0.0;
    }
    if (!std::isfinite(nrm) || !std::isfinite(udotg)) return false;
    norms(g)=nrm;
    if (boundary[g]) {
      curvature(g)=std::max(-udotg,ug_floor)/rad;
      if (!(curvature(g)>0) || !std::isfinite(curvature(g))) return false;
    } else for (int i:G.groups[g]) counts(map[i])+=1.0;
  }
  std::vector<int> free, pos(p,-1);
  for (int j=0;j<p;++j) if (counts(j)==0) {pos[j]=free.size();free.push_back(j);}
  const int nf=free.size();
  // y -> B y, B = sum_g S_g' P_g S_g / c_g over boundary blocks.
  auto Bapply=[&](const VectorXd& y)->VectorXd {
    VectorXd out=VectorXd::Zero(p);
    for(int g=0;g<G.ng;++g) if(boundary[g]) {
      double uy=0; for(int i:G.groups[g]) uy+=(z(i)/norms(g))*y(map[i]);
      for(int i:G.groups[g]) out(map[i])+=(y(map[i])-(z(i)/norms(g))*uy)/curvature(g);
    }
    return out;
  };
  VectorXd xP=VectorXd::Zero(p);                  // x on the pinned set, 0 elsewhere
  for(int j=0;j<p;++j) if(counts(j)>0) xP(j)=xz(j);
  VectorXd v=xP;
  MatrixXd M;
  Eigen::LLT<MatrixXd> fac;
  VectorXd rfree, vfree;
  if(nf>0) {
    M.resize(nf,nf);
    for(int j=0;j<nf;++j) for(int i=0;i<nf;++i) M(i,j)=XtX(free[i],free[j]);
    M.diagonal().array()+=inv_sigma;
    for(int g=0;g<G.ng;++g) if(boundary[g]) {
      const auto& idx=G.groups[g];
      const double ci=1.0/curvature(g);
      if (!std::isfinite(ci)) return false;
      for(int i:idx) if(pos[map[i]]>=0) {
        const int ii=pos[map[i]];
        M(ii,ii)+=ci;
        for(int j:idx) if(pos[map[j]]>=0)
          M(ii,pos[map[j]])-=ci*(z(i)/norms(g))*(z(j)/norms(g));
      }
    }
    if (!M.allFinite()) return false;
    fac.compute(M);
    if(fac.info()!=Eigen::Success) return false;
    // [B x]_U - [(H0 + B) xP]_U = B_UU x_U - (H0)_{U,Pn} x_Pn.
    const VectorXd bx=Bapply(xz);
    const VectorXd hp=XtX*xP+inv_sigma*xP+Bapply(xP);
    rfree.resize(nf); for(int i=0;i<nf;++i) rfree(i)=bx(free[i])-hp(free[i]);
    vfree=fac.solve(rfree);
    if (!vfree.allFinite()) return false;
  }
  // At most one step of iterative refinement of the reduced solve, taken only
  // when the first step fails the check (same factor, no new constant).
  for (int refine=0; refine<2; ++refine) {
    if (refine==1) {
      if (nf==0) return false;
      const VectorXd corr=fac.solve(VectorXd(rfree-M*vfree));
      if (!corr.allFinite()) return false;
      vfree+=corr;
    }
    for(int i=0;i<nf;++i) v(free[i])=vfree(i);
    dz=VectorXd::Zero(m);
    for(int g=0;g<G.ng;++g) if(boundary[g]) {
      double us=0; for(int i:G.groups[g]) us+=(z(i)/norms(g))*(grad(i)-v(map[i]));
      for(int i:G.groups[g]) dz(i)=((grad(i)-v(map[i]))-(z(i)/norms(g))*us)/curvature(g);
    }
    const VectorXd rem=XtX*v+inv_sigma*v-Dt*dz;
    for(int g=0;g<G.ng;++g) if(!boundary[g] && lam*G.w(g)>0)
      for(int i:G.groups[g]) dz(i)=rem(map[i])/counts(map[i]);
    if(!dz.allFinite()) return false;
    // Original free-system residual, independent of the reduced assembly.
    const VectorXd Hd=D*VectorXd(Hfac.solve(VectorXd(Dt*dz)));
    if (!Hd.allFinite()) return false;
    VectorXd residual=VectorXd::Zero(m), projected_grad=VectorXd::Zero(m);
    for(int g=0;g<G.ng;++g) {
      if(!(lam*G.w(g)>0)) continue;
      double ur=0, ug=0;
      if(boundary[g]) for(int i:G.groups[g]) {
        ur+=(z(i)/norms(g))*(Hd(i)-grad(i)); ug+=(z(i)/norms(g))*grad(i);
      }
      for(int i:G.groups[g]) {
        double rr=Hd(i)-grad(i), gg=grad(i);
        if(boundary[g]) {rr-=z(i)/norms(g)*ur;rr+=curvature(g)*dz(i);gg-=z(i)/norms(g)*ug;}
        residual(i)=rr;projected_grad(i)=gg;
      }
    }
    if (!residual.allFinite() || !projected_grad.allFinite()) return false;
    const double resnorm=residual.stableNorm(), gnorm=projected_grad.stableNorm();
    if (!std::isfinite(resnorm) || !std::isfinite(gnorm)) return false;
    // Noise level of the final subtraction Hd - grad and the projections, whose
    // inputs can be far larger than r near convergence (not the H0 solve's error).
    const double floor_r=64.0*std::numeric_limits<double>::epsilon()*
        (grad.stableNorm()+Hd.stableNorm());
    // Model ascent: the step does not lower the local quadratic model of g,
    // Pg'dz - dz'K dz / 2 >= 0 with dz'K dz = dz'(D H0^{-1} D'dz) + sum_g c_g ||dz_g||^2
    // (dz is tangent on boundary blocks). It implies Pg'dz > 0 for dz != 0.
    double dKd=dz.dot(Hd);
    for(int g=0;g<G.ng;++g) if(boundary[g] && lam*G.w(g)>0)
      for(int i:G.groups[g]) dKd+=curvature(g)*dz(i)*dz(i);
    const double pgdz=projected_grad.dot(dz);
    if (ascent_check && !(pgdz>0.0 && pgdz-0.5*dKd>=0.0)) {
      if (refine==0) continue;                    // refinement, then the same tests
      return false;
    }
    const double forcing=eta*gnorm+floor_r;
    if (resnorm<=forcing) return true;
    if (hinv_max<0.0) {
      const MatrixXd Linv=Hfac.matrixL().solve(MatrixXd::Identity(p,p));
      hinv_max=Linv.colwise().squaredNorm().maxCoeff();
      if (!std::isfinite(hinv_max)) { hinv_max=-1.0; return false; }
    }
    const double allowance=forcing+1e-9*std::max(1.0,hinv_max)*dz.stableNorm();
    if (std::isfinite(allowance) && resnorm<=allowance) return true;
  }
  return false;
}
#endif

// -------- single-lambda solve ----------------------------------------------
GroupfusedResult ssnal_groupfused_one(
    const MatrixXd& A, const VectorXd& b,
    const Eigen::SparseMatrix<double>& D,
    const GfGroups& G, double lam,
    VectorXd x,                                   // warm primal (p); cold = 0
    VectorXd z2,                                  // warm dual (m); cold = 0
    double sigma0, double tol, int max_outer, int max_inner,
    const MatrixXd* AAt = nullptr,
    const Eigen::SparseMatrix<double>* Dtp = nullptr);
#ifdef SPARSENAL_DEFINE_GROUPFUSED
GroupfusedResult ssnal_groupfused_one(
    const MatrixXd& A, const VectorXd& b,
    const Eigen::SparseMatrix<double>& D,
    const GfGroups& G, double lam,
    VectorXd x,                                   // warm primal (p); cold = 0
    VectorXd z2,                                  // warm dual (m); cold = 0
    double sigma0, double tol, int max_outer, int max_inner,
    const MatrixXd* AAt,
    const Eigen::SparseMatrix<double>* Dtp) {
  diag_algorithm(Algorithm::groupfused_y);
  const int n = (int)A.rows();
  const int p = (int)A.cols();
  Eigen::SparseMatrix<double> Dt_local;
  if (!Dtp) Dt_local = D.transpose();
  const Eigen::SparseMatrix<double>& Dt = Dtp ? *Dtp : Dt_local;
  VectorXd y = VectorXd::Zero(n);                 // dual y cold each call
  // clamp warm z2 into the current per-block balls
  gf_project_balls(z2, G, lam);
  double sigma = sigma0;
  double kkt = std::numeric_limits<double>::infinity();
  const double Atb_scale = (A.transpose() * b).cwiseAbs().maxCoeff();

  // augmented-Lagrangian value (lam1 = 0 => s = q, no soft-threshold)
  auto Lval = [&](const VectorXd& yy, const VectorXd& zz2) -> double {
    VectorXd ss = A.transpose() * yy + Dt * zz2 - x / sigma;
    return 0.5 * yy.squaredNorm() + b.dot(yy) + 0.5 * sigma * ss.squaredNorm();
  };

  // path-constant AAt: Hyy = I + sigma A A^T
  MatrixXd AAt_local;
  const MatrixXd* AAtuse = AAt;
  if (!AAtuse) { AAt_local.noalias() = A * A.transpose(); AAtuse = &AAt_local; }

  // ---- inner subproblem machinery -----------------------------------------
  // The ALM inner subproblem is the SMOOTH CONVEX QP
  //   min_{y in R^n, z2 in per-block balls}  L(y, z2),
  // L = 1/2||y||^2 + b^T y + sigma/2 ||A^T y + D^T z2 - x/sigma||^2.
  // grad_y  = y + b + sigma A s,   grad_z2 = sigma D s,   s = A^T y + D^T z2 - x/sigma.
  // The Hessian is H = I_blk + sigma [A;D-coupling] (PSD). We solve this RELIABLY
  // with an accelerated projected-gradient (FISTA) inner solver; the SSN step
  // (gf_newton_step) is tried first as an accelerator (fast local rate). At LARGE
  // sigma the y-form SSN block is ill-conditioned (the genlasso WIDE lesson) and
  // its projected step can saturate the balls / stall; FISTA then guarantees the
  // inner sub-problem is actually solved to inner_tol, so the outer multiplier
  // never drifts. sigma is also CAPPED (sigma_max) to keep the QP conditioned.
  //
  // FISTA needs a Lipschitz bound on grad. The (y,z2)-Hessian top eigenvalue is
  //   1 + sigma * lambda_max([A A^T, A D^T; D A^T, D D^T]) <= 1 + sigma * (||A||^2 + ||D||^2 + 2||A|| ||D||)
  //   = 1 + sigma (||A|| + ||D||)^2.  Estimate ||A||,||D|| (spectral) by a few
  // power iterations on A^T A and D^T D (path-constant; computed once below).
  auto pgnorm = [&](const VectorXd& gy, const VectorXd& gz2,
                    const VectorXd& zz2) -> double {
    double pgsq = gy.squaredNorm();
    for (int g = 0; g < G.ng; ++g) {
      const std::vector<int>& idx = G.groups[g];
      double nrm, udotg, rad = lam * G.w(g);
      if (rad == 0.0) continue;
      bool boundary = gf_block_boundary(idx, zz2, gz2, rad, nrm, udotg);
      if (!boundary) { for (int i : idx) pgsq += gz2(i) * gz2(i); }
      else { for (int i : idx) { double t = gz2(i) - udotg * (zz2(i) / nrm); pgsq += t * t; } }
    }
    return std::sqrt(pgsq);
  };
  // spectral norms via power iteration (path-constant; cheap, done once).
  auto specnorm_A = [&]() -> double {
    VectorXd v = VectorXd::Ones(p); v.normalize(); double s = 0;
    for (int t = 0; t < 30; ++t) { VectorXd w = A.transpose() * (A * v); s = w.norm(); if (s <= 0) break; v = w / s; }
    return std::sqrt(std::max(s, 0.0));
  };
  auto specnorm_D = [&]() -> double {
    VectorXd v = VectorXd::Ones(p); v.normalize(); double s = 0;
    for (int t = 0; t < 50; ++t) { VectorXd w = Dt * (D * v); s = w.norm(); if (s <= 0) break; v = w / s; }
    return std::sqrt(std::max(s, 0.0));
  };
  const double nA = specnorm_A();
  const double nD = specnorm_D();

  // Divergence safeguard (best-iterate + bounded stall). On the small-lambda
  // tail (especially the TALL n>=p regime, where the per-block balls are tiny so
  // the dual z2 is heavily ball-constrained) the y-form inner solve can fail to
  // drive the dual stationarity residual s small enough; since the primal
  // recovery is xnew = -sigma*s, a stalled inner solve at a large sigma AMPLIFIES
  // that residual into a blown-up beta, the next outer KKT explodes, and the
  // classic "grow sigma -> bigger residual -> grow sigma" feedback diverges
  // (observed without this guard: beta ~ +/-3e3, KKT ~ 1e2, ALL max_outer iters
  // burned). Guard: track the BEST (lowest-KKT) iterate and RETURN it (never the
  // last, possibly-blown-up, iterate); if the outer KKT fails to set a new best
  // for no_improve_max consecutive iters the inner solve cannot make progress at
  // any sigma reachable from here, so STOP. best_z2 is always ball-feasible by
  // construction, so the returned point is a valid (if inexact) dual-feasible
  // solution. This is a pure robustness wrapper around the existing exact step:
  // it never accepts a worse point and, on the well-behaved (monotone-KKT) wide
  // configs, best == last and the safeguard does not alter the return. It bounds — but cannot by itself solve — the
  // intrinsically hard tall deep-tail subproblem (see fit.R note); that case
  // converges when each lambda is solved cold with a large iteration budget but
  // not within the default path budget, and is the honest residual limitation.
  VectorXd best_x = x, best_z2 = z2;
  double best_kkt = std::numeric_limits<double>::infinity();
  GroupfusedCertificate best_certificate{best_kkt, best_kkt, best_kkt};
  int no_improve = 0;                 // consecutive outer iters without a new best
  const int no_improve_max = 30;
  // Consecutive outer iterations whose inner solve ended at the precision floor
  // without a new best KKT. Three end the solve: on a 150 x 300 Huber fit the
  // best KKT came at outer 8, every later inner solve ended at the floor, and
  // the remaining 30 outers (most of the 2.3 s) changed nothing returned.
  int floor_outer = 0;

  int k = 0;
  for (k = 1; k <= max_outer; ++k) {
    diag_work(Work::ssnal_outer);
    Rcpp::checkUserInterrupt();
    MatrixXd Hyy = sigma * (*AAtuse);
    Hyy.diagonal().array() += 1.0;
    double inner_tol = std::min(1e-3, std::max(1e-12, 0.1 * kkt));
    double Lip = 1.0 + sigma * (nA + nD) * (nA + nD);
    // FISTA momentum state.
    VectorXd ay = y, az2 = z2;       // extrapolated point
    double tk = 1.0;
    // Precision-limited regime: the Newton step's predicted decrease of L,
    // gd / 2, is below L's rounding level, so the Armijo test on L is decided
    // by rounding. With n = 300 Huber augmentations at large lambda, steps of
    // 1e-8 were accepted, the projected gradient did not move, and every outer
    // iteration used max_inner steps (9429 Newton steps, 21 s). In that regime a
    // step must instead not raise L beyond its rounding level and must reduce
    // the projected gradient norm by the factor (1 - 0.1 step). If the norm
    // still fails to improve by 1% over 20 such steps the inner solve is at its
    // precision floor and ends; the outer KKT certificate is unchanged.
    double pg_best_inner = std::numeric_limits<double>::infinity();
    int pg_stall = 0;
    bool prev_floor = false;
    bool inner_floor_exit = false;
    for (int it = 0; it < max_inner; ++it) {
      diag_work(Work::newton_inner);
      VectorXd s   = A.transpose() * y + Dt * z2 - x / sigma;
      VectorXd gy  = y + b + sigma * (A * s);
      VectorXd gz2 = sigma * (D * s);
      const double pg_now = pgnorm(gy, gz2, z2);
      if (pg_now < inner_tol) break;
      if (pg_now < 0.99 * pg_best_inner) { pg_best_inner = pg_now; pg_stall = 0; }
      else if (!prev_floor) pg_stall = 0;
      else if (++pg_stall >= 20) { inner_floor_exit = true; break; }

      // --- (1) SSN accelerator: try the Newton projected step with Armijo. ---
      GfNewtonStep ns = gf_newton_step(A, Hyy, D, Dt, gy, gz2, G, z2, lam, sigma);
      double L_old, L_round;
      {
        const double t1 = 0.5 * y.squaredNorm(), t2 = b.dot(y);
        const double t3 = 0.5 * sigma * s.squaredNorm();
        L_old = t1 + t2 + t3;
        L_round = 64.0 * std::numeric_limits<double>::epsilon() *
            (1.0 + t1 + std::abs(t2) + t3);
      }
      double gd = gy.dot(ns.dy) + gz2.dot(ns.dz2);
      const double mu = 1e-4;
      const bool at_floor = gd > 0.0 && 0.5 * gd <= L_round;
      prev_floor = at_floor;
      bool ssn_ok = false;
      VectorXd ynew, z2new; double step = 1.0;
      if (gd > 0.0) {
        for (int ls = 0; ls < 30; ++ls) {
          ynew = y - step * ns.dy;
          z2new = z2 - step * ns.dz2;
          gf_project_balls(z2new, G, lam);
          const double L_new = Lval(ynew, z2new);
          if (at_floor) {
            if (L_new <= L_old + L_round) {
              VectorXd sn = A.transpose() * ynew + Dt * z2new - x / sigma;
              VectorXd gyn = ynew + b + sigma * (A * sn);
              VectorXd gzn = sigma * (D * sn);
              if (pgnorm(gyn, gzn, z2new) <= (1.0 - 0.1 * step) * pg_now) { ssn_ok = true; break; }
            }
          } else if (L_new <= L_old - mu * step * gd) { ssn_ok = true; break; }
          step *= 0.5; if (step < 1e-8) break;
        }
      }
      if (gd > 0.0 && !ssn_ok) diag_work(Work::line_search_exhausted);
      if (ssn_ok) {
        y = ynew; z2 = z2new;
        ay = y; az2 = z2; tk = 1.0;     // reset FISTA momentum after an SSN step
      } else {
        // --- (2) Projected FISTA with quadratic-majorization backtracking. ---
        diag_work(Work::fista_iterations); diag_algorithm(Algorithm::fista);
        // Power iteration estimates can understate the spectral norm (Ones is
        // in a difference operator's nullspace). Verify the Lipschitz bound
        // on the actual step instead of silently using an unsafe estimate.
        VectorXd sa  = A.transpose() * ay + Dt * az2 - x / sigma;
        VectorXd gay = ay + b + sigma * (A * sa);
        VectorXd gaz = sigma * (D * sa);
        VectorXd yn, zn;
        const double La = Lval(ay,az2);
        for (int bt=0; bt<60; ++bt) {
          yn = ay - gay/Lip;
          zn = az2 - gaz/Lip;
          gf_project_balls(zn,G,lam);
          const VectorXd dy=yn-ay, dz=zn-az2;
          const double upper=La+gay.dot(dy)+gaz.dot(dz)+
              0.5*Lip*(dy.squaredNorm()+dz.squaredNorm());
          if (Lval(yn,zn) <= upper+1e-12*(1.0+std::abs(La))) break;
          Lip *= 2.0;
        }
        double tn = 0.5 * (1.0 + std::sqrt(1.0 + 4.0 * tk * tk));
        double mom = (tk - 1.0) / tn;
        ay = yn + mom * (yn - y);
        az2 = zn + mom * (zn - z2);
        y = yn; z2 = zn; tk = tn;
      }
    }

    VectorXd s = A.transpose() * y + Dt * z2 - x / sigma;
    VectorXd xnew = -sigma * s;                   // beta
    // KKT (RAW scale): stationarity A^T(A beta - b) + D^T z2.
    VectorXd grad_loss = A.transpose() * (A * xnew - b);
    const auto certificate = gf_certificate(xnew,grad_loss,D,G,lam,z2,Atb_scale);
    kkt = certificate.kkt();
    x = xnew;
    if (kkt < best_kkt * (1.0 - 1e-10)) {
      best_kkt = kkt; best_x = x; best_z2 = z2; no_improve = 0; floor_outer = 0;
      best_certificate = certificate;
    } else if ((floor_outer = inner_floor_exit ? floor_outer + 1 : 0) >= 3) {
      break;
    } else if (++no_improve >= no_improve_max) {
      // The inner solve cannot improve the outer KKT at any sigma reachable from
      // here (the tall small-lambda tail with tiny per-block balls is the known
      // limiter): stop and return the best feasible iterate rather than burning
      // all max_outer iters. best_z2 is ball-feasible by construction, so the
      // returned point is a valid (if inexact) dual-feasible solution.
      break;
    }
    if (kkt < tol) break;
    // sigma cap conditions the y-form Newton subproblem (the genlasso WIDE
    // lesson). At large sigma the (y, z2) AL Hessian is ill-conditioned and both
    // the SSN block and the FISTA fall-back stall on the small-lambda tail, so
    // the KKT plateaus. A LOW cap keeps it conditioned. Empirically the tall
    // (n >= p) y-form needs a much lower cap than the wide (n < p) regime, which
    // tolerates sigma up to 1e3 (mirrors the lasso/genlasso shape-aware caps).
    double sigcap = (n >= p) ? 30.0 : 1e3;
    sigma = std::min(sigma * 2.0, sigcap);
  }

  return GroupfusedResult{best_x, best_z2, best_kkt, k,
      best_certificate.stationarity, best_certificate.complementarity,
      best_certificate.feasibility};
}
#endif

// ---------------------------------------------------------------------------
// z-form (dual-on-D) semismooth Newton for the TALL regime (n >= p).
//
// Mirrors the genlasso z-form (ssnal_genlasso_one, the !wide branch) with the
// group-fusion specializations:
//   C = D                 (NO identity/ell-1 block; lam1 = 0)
//   box |z_i| <= lam       ->  per-block ell-2-balls ||z_g|| <= lam*w_g
//   0/1 coordinate Jacobian ->  block-tangent: interior block fully free,
//                               active boundary block contributes its TANGENT
//                               subspace I - u u^T (Householder basis, as the
//                               y-form does).
// Per sigma: H0 = X^T X + (1/sigma) I (p x p, PD for all n,p), Cholesky once.
//   d0 = X^T b + (1/sigma) x;  x(z) = H0^{-1}(d0 - D^T z);  grad = D x(z).
//   free-set Newton block  H_f = Df H0^{-1} Df^T  with Df = T^T D the free-set
//   D-row operator (T = m x nf orthonormal-per-block free-subspace basis, built
//   exactly as gf_newton_step's T). Reuses gf_block_boundary / gf_project_balls
//   / the KKT + best-iterate guard / the sigma schedule from the y-form. No
//   Woodbury (tall only). NO ell-1 z1 block; z out = z2 only (m), z1 = 0.
// H0 descriptor for the free-set Newton step (sparse-free-set-Newton):
//   mode 1 (is_identity): A = I (denoising). H0 = (1+1/sigma) I, so its inverse
//     is (sigma/(sigma+1)) I; the free-set operator Hf = cval * Df Df^T with
//     cval = sigma/(sigma+1). NO XtX / dense H0llt is ever formed (the whole
//     point: no dense p x p identity). Xtb = b, x(z) = cval (d0 - D^T z).
//   mode 2 (XtXs != null): X sparse. H0 = XtX_sparse + (1/sigma) I (sparse SPD);
//     the free set is solved via the quasi-definite saddle (sparse_freeset_solve
//     mode 2). XtX_sparse is path-constant.
//   mode 3 (else): X dense -> the dense H0 path.
// Dense H0 = X'X + I/sigma factors of one path. Every z-form call
// starts at sigma0 and doubles sigma per outer step (up to 1e8), so the calls
// of a tall dense path (and the LLA stages of group-fused MCP) factor the same
// few matrices again at every lambda. The cache keeps the factors of the
// first sigmas met, each by its exact value; a hit hands the call the stored
// factor (no copy), which is the factor the call would compute (same
// entries, same LLT), so the iterates are unchanged.
//
// Memory. Without the cache a z-form call holds X'X, the p x p H0 temporary
// and its factor: three p x p matrices. The cache factors straight from the
// expression X'X + I/sigma (no temporary), and a call using it holds no
// factor of its own, so with E entries the p x p working set is 1 + E (plus
// the call's own factor and temporary only when the cache is full and a
// sigma is not in it). A tangent-reduced Newton step adds two p x p work
// matrices (instead of three temporaries during the step); they are
// kept from step to step while tangent steps are accepted, so the working
// set is then 3 + E, and freed when a step is rejected, before the dense
// route runs. The number of entries E is capped in bytes: at
// least 3, and more while the factors fit in kBudgetBytes (32 MiB). From
// p = 1025 up (a factor of 8 MiB or more) E is 3, which keeps the cache's
// working set within 1.5 times the uncached three matrices; below, the
// factors take at most 32 MiB in all (p = 400: up to 26 factors of 1.2 MiB,
// where the cap of 3 entries cost group-fused MCP about a tenth of its
// speed). E is further capped by the number of distinct sigmas the doubling
// can reach from sigma0.
struct GfH0Cache {
  const MatrixXd* XtX = nullptr;
  std::vector<double> sig;
  std::vector<std::unique_ptr<Eigen::LLT<MatrixXd>>> fac;
  std::size_t max_items = 0;
  // p x p work matrices of the tangent-reduced Newton step
  // (gf_tangent_newton_step), kept for the path while tangent steps run: with
  // them the p x p working set is 3 + E; they are freed
  // when a step is rejected, before the dense route runs.
  MatrixXd tangent_meff, tangent_m;
  static constexpr std::size_t kMinEntries = 3;
  static constexpr double kBudgetBytes = 32.0 * 1024 * 1024;
  // Test hook: SSNAL_GF_H0_CACHE_MB=<MiB>, at least 0, replaces the budget
  // (0 restores the plain cap of 3 entries); unset in normal use.
  static double budget_bytes() {
    if (const char* e = std::getenv("SSNAL_GF_H0_CACHE_MB")) {
      char* end = nullptr;
      const double v = std::strtod(e, &end);
      if (end != e && *end == '\0' && v >= 0.0) return v * 1024.0 * 1024.0;
    }
    return kBudgetBytes;
  }
  static std::size_t entry_cap(Eigen::Index p) {
    const double bytes = 8.0 * static_cast<double>(p) * static_cast<double>(p);
    const double fit = bytes > 0.0 ? std::floor(budget_bytes() / bytes) : 0.0;
    return std::max(kMinEntries, static_cast<std::size_t>(std::min(fit, 64.0)));
  }
  GfH0Cache(const MatrixXd* xtx, double sigma0) : XtX(xtx) {
    std::size_t reach = 1;                        // sigma0, 2 sigma0, ..., 1e8
    for (double s = sigma0; s > 0 && s < 1e8 && reach < 64; s *= 2.0) ++reach;
    max_items = (xtx->rows() > 0) ? std::min(entry_cap(xtx->rows()), reach) : 0;
  }
  // The factor of xtx + I/sigma from the cache (computed and stored on a
  // miss while there is room); null when xtx is not the cached matrix or the
  // cache is full, in which case the caller factors it itself.
  const Eigen::LLT<MatrixXd>* get(const MatrixXd& xtx, double sigma) {
    if (&xtx != XtX) return nullptr;
    for (std::size_t i = 0; i < sig.size(); ++i)
      if (sig[i] == sigma) { diag_work(Work::gf_h0_cache_hit); return fac[i].get(); }
    if (sig.size() >= max_items) return nullptr;
    diag_work(Work::gf_h0_cache_miss);
    std::unique_ptr<Eigen::LLT<MatrixXd>> f(new Eigen::LLT<MatrixXd>());
    // Same entries as H0 = X'X; H0.diagonal() += 1/sigma (off-diagonal x + 0
    // is x exactly), evaluated into the factor's storage without a temporary.
    f->compute(xtx + MatrixXd::Identity(xtx.rows(), xtx.cols()) * (1.0 / sigma));
    if (f->info() != Eigen::Success) return nullptr;
    sig.push_back(sigma);
    fac.push_back(std::move(f));
    return fac.back().get();
  }
};

GroupfusedResult ssnal_groupfused_one_zform(
    const MatrixXd& A, const VectorXd& b,
    const Eigen::SparseMatrix<double>& D,
    const GfGroups& G, double lam,
    VectorXd x,                                   // warm primal (p); cold = 0
    VectorXd z2,                                  // warm dual (m); cold = 0
    double sigma0, double tol, int max_outer, int max_inner,
    const MatrixXd* XtX = nullptr,                // path-level dense X^T X (p x p) or null
    const Eigen::SparseMatrix<double>* Dtp = nullptr,
    bool is_identity = false,                     // mode 1: A = I (denoising)
    const Eigen::SparseMatrix<double>* XtXs = nullptr,    // mode 2: sparse X^T X
    const VectorXd* Xtb_in = nullptr,
    const VectorXd* obs_w = nullptr,              // mode 1 weights: 1/2 sum w (x - b)^2
    bool diagonal_bound = false,                 // opt-in conservative damping scale (Huber augmentation)
    bool strict_inner = false,                   // force the tight z-form inner tolerance
    // Sparse original design for the mode-3 KKT when A is a dummy and XtX was
    // formed from it: X'(X x - b) is evaluated from the CSC design.
    const Eigen::SparseMatrix<double>* Xkkt = nullptr,
    // Selection-row elimination (gf_selection_newton_step). Passed true only by
    // the dense tall z-form of ssnal_groupfused_path, its tall dense-Gram
    // fallback for a sparse design (the step reads only the dense Gram and
    // the H0 factor, not the design), and the MCP LLA stages. Robust
    // workspaces retain their solver.
    bool allow_selection = false,
    // Path-level dense H0 factors keyed by sigma; null = none.
    GfH0Cache* h0cache = nullptr);
#ifdef SPARSENAL_DEFINE_GROUPFUSED
GroupfusedResult ssnal_groupfused_one_zform(
    const MatrixXd& A, const VectorXd& b,
    const Eigen::SparseMatrix<double>& D,
    const GfGroups& G, double lam,
    VectorXd x,                                   // warm primal (p); cold = 0
    VectorXd z2,                                  // warm dual (m); cold = 0
    double sigma0, double tol, int max_outer, int max_inner,
    const MatrixXd* XtX,                // path-level dense X^T X (p x p) or null
    const Eigen::SparseMatrix<double>* Dtp,
    bool is_identity,                     // mode 1: A = I (denoising)
    const Eigen::SparseMatrix<double>* XtXs,    // mode 2: sparse X^T X
    const VectorXd* Xtb_in,
    const VectorXd* obs_w,              // mode 1 weights: 1/2 sum w (x - b)^2
    bool diagonal_bound,                 // opt-in conservative damping scale (Huber augmentation)
    bool strict_inner,                   // force the tight z-form inner tolerance
    // Sparse original design for the mode-3 KKT when A is a dummy and XtX was
    // formed from it: X'(X x - b) is evaluated from the CSC design.
    const Eigen::SparseMatrix<double>* Xkkt,
    // Selection-row elimination (gf_selection_newton_step). Passed true only by
    // the dense tall z-form of ssnal_groupfused_path, its tall dense-Gram
    // fallback for a sparse design (the step reads only the dense Gram and
    // the H0 factor, not the design), and the MCP LLA stages. Robust
    // workspaces retain their solver.
    bool allow_selection,
    // Path-level dense H0 factors keyed by sigma; null = none.
    GfH0Cache* h0cache) {
  diag_algorithm(Algorithm::groupfused_z);
  // Weighted denoising: H0 = W + I/sigma is diagonal, so mode 1 keeps its cost
  // with H0^{-1} = diag(1/h).
  const bool wid = is_identity && obs_w != nullptr;
  VectorXd hinv;
  if (XtXs != nullptr) diag_algorithm(Algorithm::sparse_z);           // mode 2: precomputed X^T b
  const int p = (is_identity || XtXs != nullptr || Xkkt != nullptr) ? (int)D.cols() : (int)A.cols();
  const int m = (int)D.rows();
  const bool h0_is_sparse = (XtXs != nullptr);
  Eigen::SparseMatrix<double> Dt_local;
  if (!Dtp) Dt_local = D.transpose();
  const Eigen::SparseMatrix<double>& Dt = Dtp ? *Dtp : Dt_local;
  // clamp warm z2 into the current per-block balls
  gf_project_balls(z2, G, lam);

  // ---- H0 setup (dispatch on the design) ----------------------------------
  // mode 3 (dense): hoist X^T X (dense). mode 1/2 NEVER form a dense XtX.
  MatrixXd XtX_local;
  const MatrixXd* XtXuse = nullptr;
  if (!is_identity && !h0_is_sparse) {
    XtXuse = XtX;
    if (!XtXuse) { XtX_local.noalias() = A.transpose() * A; XtXuse = &XtX_local; }
  }
  // Xtb = X^T b. mode 1 (A = I): Xtb = b. mode 2 (sparse X): use the precomputed
  // Xtb_in (the dense A passed in is a dummy). Dense paths also supply
  // the same A^T b across all lambdas with a fixed design and response.
  const VectorXd Xtb = is_identity ? (wid ? VectorXd(obs_w->cwiseProduct(b)) : b)
                       : (Xtb_in ? *Xtb_in : VectorXd(A.transpose() * b));
  const double Atb_scale = Xtb.cwiseAbs().maxCoeff();

  double sigma = sigma0;
  double kkt = std::numeric_limits<double>::infinity();
  Eigen::LLT<MatrixXd> H0llt_own;                  // dense H0 factor (mode 3 only)
  // The factor in use: the call's own, or a path-level cached one.
  const Eigen::LLT<MatrixXd>* H0fac = &H0llt_own;
  bool own_held = false;                           // H0llt_own holds a factor
  // mode 1/2 sparse H0 factor for the x(z) primal recovery and dual objective.
  ShiftedSparseGram sparse_gram;
  const auto& H0s = sparse_gram.matrix();
  FreeSetFactor free_factor;
  double cval_id = 0.0;                            // mode 1: sigma/(sigma+1)
  // Under group fusion beta is non-unique and the objective is nearly flat near
  // the optimum, so a relative-KKT stop at the caller's tol (1e-6) can leave an
  // ~1e-5 OBJECTIVE gap vs ground truth (CVXR) — one outer iteration short. The
  // objective is the exactness arbiter here, so the z-form drives the outer KKT
  // to a TIGHTER floor (min(tol, 1e-8)); empirically this closes the objective
  // gap to <1e-8 at ~1 extra cheap outer iter (p x p Cholesky), while a looser
  // caller tol still controls everything above this floor.
  // A re-solve with the active-set correction (the certification step's
  // re-solve of uncertified points) stops at the caller's tol: its purpose is
  // the certificate, which the duality gap then checks.
  const double tol_z = gf_active_correction_requested() ? tol : std::min(tol, 1e-8);

  // dual objective g(z) = -1/2 (d0 - D^T z)^T H0^{-1} (d0 - D^T z) (drop consts).
  // We MAXIMIZE g over the per-block balls; the Newton/line-search ascend g.
  // H0^{-1} is dispatched: mode 1 = cval_id * I; mode 2 = sparse LLT; mode 3 =
  // dense LLT.
  VectorXd d0;
  auto h0solve = [&](const VectorXd& r) -> VectorXd {
    if (is_identity)   return wid ? VectorXd(r.cwiseProduct(hinv)) : VectorXd(cval_id * r);
    if (h0_is_sparse)  return sparse_gram.solve(r);
    return H0fac->solve(r);
  };
  auto gval = [&](const VectorXd& zz) -> double {
    VectorXd r = d0 - Dt * zz;
    // Dense (mode 3): INLINE H0llt.solve (byte-identical to pre-SF2). modes 1/2:
    // h0solve dispatch.
    if (!is_identity && !h0_is_sparse) return -0.5 * r.dot(H0fac->solve(r));
    return -0.5 * r.dot(h0solve(r));
  };

  // best-iterate / bounded-stall safeguard (same policy as the y-form).
  VectorXd best_x = x, best_z2 = z2;
  double best_kkt = std::numeric_limits<double>::infinity();
  GroupfusedCertificate best_certificate{best_kkt, best_kkt, best_kkt};
  int no_improve = 0;
  const int no_improve_max = 30;

  // ---- Newton-factor cache (exact factor reuse across inner steps) ---------
  // Within ONE outer iteration sigma (hence H0) is FIXED. The free-set Newton
  // operator H_f = Df H0^{-1} Df^T depends ONLY on Df = T^T D, i.e. on the
  // free-subspace basis T. For interior blocks T's columns are fixed unit
  // vectors; for an OUTWARD-BOUNDARY block T's columns are the Householder
  // tangent basis u^perp built from u = z2_g/||z2_g||, which can DRIFT as z2_g's
  // direction changes even while the block stays "boundary". So a coarse F/B
  // signature is NOT a sound reuse key. Instead we cache the EXACT triplet set
  // that built T (cap_trip) plus the cached factorization; we reuse Hf's
  // Cholesky (and DfT_dense for the back-map) ONLY when (a) sigma is unchanged
  // (same outer, so H0 and H0llt are unchanged) AND (b) the freshly-built
  // triplets and active-ball curvature are identical to the cached ones. When both hold, the rebuilt
  // Df/DfT_dense/Hf would be bit-identical, so reusing the factor is EXACT (not
  // an approximation). This turns the ~hundreds of dense p x nf solves on the
  // deep-tail outers (where the active set freezes but the loop grinds to
  // max_inner) into ONE per stable run.
  // Tangent-reduced step (gf_tangent_newton_step): dense mode, incidence rows.
  const bool try_tangent = !is_identity && !h0_is_sparse && gf_tangent_newton_enabled();
  GraphRows grows;
  if (try_tangent) grows.init(D);
  // Work matrices of the tangent step: the path's (in the H0 cache) when
  // there is one, otherwise this call's, reused across its steps.
  MatrixXd tan_meff_local, tan_m_local;
  const bool tan_path = h0cache != nullptr && work_buffer_enabled();
  MatrixXd& tan_meff = tan_path ? h0cache->tangent_meff : tan_meff_local;
  MatrixXd& tan_m = tan_path ? h0cache->tangent_m : tan_m_local;
  const bool tall_design = Xkkt != nullptr ? Xkkt->rows() >= Xkkt->cols()
                                            : A.rows() >= A.cols();
  const std::vector<int> selection_map = (allow_selection && !is_identity &&
      !h0_is_sparse && tall_design && gf_selection_enabled())
      ? gf_selection_map(D) : std::vector<int>();
  GfDenoiseFactor dcache;                         // mode 1 symbolic-analysis cache
  std::vector<Eigen::Triplet<double>> cap_trip;   // triplets that built cached T
  int cap_nf = -1;                                // nf of cached factor (-1 = none)
  double sel_hinv_max = -1.0;                     // selection step: max_j (H0^{-1})_jj, lazy
  // Mode 2 exact damping diagonal: within one outer iteration H0 is fixed, so a
  // free row that is an untransformed D row has the same diagonal entry
  // D_i H0^{-1} D_i' at every inner step. Cache it by D row (-1 = not computed).
  VectorXd diag_row_cache;
  Eigen::LLT<MatrixXd> cap_Hf_llt;                // cached Hf Cholesky
  Eigen::SparseMatrix<double> cap_T;              // cached basis (for back-map)
  VectorXd cap_curvature;
  auto trip_equal = [](const std::vector<Eigen::Triplet<double>>& a,
                       const std::vector<Eigen::Triplet<double>>& b) -> bool {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
      if (a[i].row() != b[i].row() || a[i].col() != b[i].col() ||
          a[i].value() != b[i].value())            // bit-exact value match
        return false;
    return true;
  };

  // Precision floor (as in ssnal_engine_genlasso.h): stop the inner loop when
  // a line-search step changes g only at rounding, and the outer loop after
  // three consecutive outer steps that end at rounding with x unchanged. The
  // point is then returned with its honest KKT (the best iterate).
  constexpr double kRoundingG = 8.0 * std::numeric_limits<double>::epsilon();
  int frozen_outer = 0;
  // Active-set correction and adaptive forcing; A/B switches only.
  const bool active_correction = gf_active_correction_requested() &&
                                 gf_env_on("SSNAL_GF_ACTIVE_CORRECTION");
  const bool adaptive_forcing = gf_env_on("SSNAL_GF_ADAPTIVE_FORCING");
  int k = 0;
  for (k = 1; k <= max_outer; ++k) {
    diag_work(Work::ssnal_outer);
    Rcpp::checkUserInterrupt();
    bool inner_at_rounding = false;
    // H0 = X^T X + (1/sigma) I. Dispatch on the design:
    //   mode 1 (A=I): H0 = (1+1/sigma) I -> H0^{-1} = cval_id I, cval_id =
    //                 sigma/(sigma+1). NO dense p x p formed.
    //   mode 2 (sparse X): H0s = XtX_sparse + (1/sigma) I, sparse LLT.
    //   mode 3 (dense X): the existing dense p x p Cholesky.
    if (is_identity) {
      cval_id = sigma / (sigma + 1.0);
      if (wid) hinv = (obs_w->array() + 1.0 / sigma).inverse().matrix();
    } else if (h0_is_sparse) {
      sparse_gram.update(*XtXs, 1.0 / sigma, diagonal_bound ? nullptr : &Dt);
    } else if (const Eigen::LLT<MatrixXd>* hc = h0cache ? h0cache->get(*XtXuse, sigma) : nullptr) {
      H0fac = hc;
      if (own_held) { H0llt_own = Eigen::LLT<MatrixXd>(); own_held = false; }  // release
    } else {
      MatrixXd H0 = *XtXuse;
      H0.diagonal().array() += 1.0 / sigma;
      H0llt_own.compute(H0);                      // p x p PD for all n,p
      H0fac = &H0llt_own; own_held = true;
    }
    d0 = Xtb + (1.0 / sigma) * x;
    cap_nf = -1;                                  // sigma changed -> invalidate cache
    sel_hinv_max = -1.0;                          // max diag of the new H0^{-1}: lazy
    if (h0_is_sparse) diag_row_cache.setConstant(m, -1.0);
    // Adaptive inner tolerance: solve the inner sub-problem progressively more
    // accurately as the outer KKT shrinks (mirrors the y-form / lasso engines),
    // so that when the outer KKT measures < tol_z the iterate is genuinely
    // converged (not just inner-stalled at a loose fixed tol).
    const double inner_tol = (!strict_inner && gf_loose_inner())
        ? std::min(1e-3, std::max(1e-12, 0.1 * kkt))
        : std::max(1e-13, std::min(tol_z, 0.1 * kkt));
    double pg_first = -1.0;                         // ||P grad|| at the first inner step

    for (int it = 0; it < max_inner; ++it) {

      diag_work(Work::newton_inner);
      VectorXd rhs = d0 - Dt * z2;                 // x(z) = H0^{-1} rhs
      VectorXd xz  = h0solve(rhs);
      VectorXd grad = D * xz;                       // grad of g wrt z (length m)
      // Active-set correction (projected Newton, cf. Bertsekas 1982). A block
      // strictly inside its ball is free, and the Newton step can carry it
      // across its boundary; the projection then cuts that step back, and when
      // the block sits close to the boundary the line search can only accept a
      // tiny step (jamming). When the full step does not increase g and carries
      // such blocks, with an outward gradient, across their boundary by more
      // than their distance to it, those blocks are treated as active and the
      // step is solved again, once: tangent directions in the reduced Newton
      // system, plus a radial move onto the sphere decoupled from that system
      // (a projected-Newton step of Bertsekas type, not a semismooth Newton
      // step for the same equations). If no free direction is left, the radial
      // moves are the step.
      bool corrected = false;
      std::vector<char> force;                      // forced-active blocks (empty: none)
      // Selection elimination only needs the projected norm and free
      // dimension. Build explicit tangent columns only on rejection.
      bool build_basis = selection_map.empty();
      double eta_k = 1e-8;                          // forcing term of the selection step
    gf_reclassify:
      std::vector<int> snap;                        // forced blocks: radial move
      std::vector<std::array<double, 4>> curv_at;   // re-solve: (start, count, ug, rad) of tangent curvature
      std::vector<std::array<double, 4>> curvT_at;

      // Build the per-block free-subspace basis T (m x nf), exactly as
      // gf_newton_step: interior/inward-boundary block -> identity columns;
      // outward-boundary block -> Householder tangent basis (k-1 cols). The
      // ASCENT step is +grad, so the boundary test uses g_z2 = -grad (the
      // genlasso z-form ascends g, the y-form minimizes L; gf_block_boundary
      // expects the MINIMIZATION gradient, i.e. -grad here).
      VectorXd g_z2 = -grad;
      std::vector<Eigen::Triplet<double>> Ttrip;
      if (build_basis) Ttrip.reserve(m);
      int nf = 0;
      std::vector<double> curvature_values;
      std::vector<int> row_src;                     // D row of each free row, -1 if tangent
      // Interior rows and the tangent basis alone, for the tangent-reduced step.
      std::vector<int> int_rows;
      std::vector<Eigen::Triplet<double>> TtripT;
      std::vector<double> cTv;
      int nT = 0;
      // projected-gradient norm for the inner stop (tangent-project at boundary).
      double pgsq = 0.0;
      for (int g = 0; g < G.ng; ++g) {
        const std::vector<int>& idx = G.groups[g];
        const int kk = (int)idx.size();
        double nrm, udotg, rad = lam * G.w(g);
        if (rad == 0.0) continue;
        bool boundary = gf_block_boundary(idx, z2, g_z2, rad, nrm, udotg);
        bool forced = false;
        if (!boundary && corrected && force[g] && nrm > 0.0) {
          udotg = 0.0;
          for (int i : idx) udotg += (z2(i) / nrm) * g_z2(i);
          boundary = forced = (udotg < 0.0);
          if (forced) snap.push_back(g);
        }
        if (!boundary) {
          for (int i : idx) pgsq += grad(i) * grad(i);
          if (!build_basis) { nf += kk; continue; }
          for (int t = 0; t < kk; ++t) Ttrip.emplace_back(idx[t], nf + t, 1.0);
          nf += kk;
          curvature_values.insert(curvature_values.end(), kk, 0.0);
          row_src.insert(row_src.end(), idx.begin(), idx.end());
          if (grows.valid) int_rows.insert(int_rows.end(), idx.begin(), idx.end());
        } else {
          // tangent-projected ascent gradient at a boundary block:
          // grad - (u . grad) u, u = z2_g/||z2_g||. (gf_block_boundary's udotg
          // is u . g_z2 = -u . grad, so u . grad = -udotg.)
          double ug = -udotg;
          if (forced) for (int i : idx) pgsq += grad(i) * grad(i);   // still interior
          else for (int i : idx) { double tt = grad(i) - ug * (z2(i) / nrm); pgsq += tt * tt; }
          // Free directions of an outward-boundary block = its tangent subspace
          // u^perp (kk-1 cols); singleton blocks add none. Shared with the y-form.
          if (!build_basis) { nf += kk - 1; continue; }
          gf_tangent_basis(idx, z2, nrm, Ttrip, nf);
          if (active_correction && kk > 1)
            curv_at.push_back({(double)curvature_values.size(), (double)(kk-1), ug, rad});
          curvature_values.insert(curvature_values.end(), kk-1, ug/rad);
          row_src.insert(row_src.end(), kk-1, -1);
          if (grows.valid) {
            gf_tangent_basis(idx, z2, nrm, TtripT, nT);
            if (active_correction && kk > 1)
              curvT_at.push_back({(double)cTv.size(), (double)(kk-1), ug, rad});
            cTv.insert(cTv.end(), kk-1, ug/rad);
          }
        }
      }
      // Re-solve mode: the multiplier u'grad of an active block is floored at
      // ||Pg||, the resolution of the current iterate, and its tangent
      // curvature is that value divided by the radius r, so the tangent step
      // of a block whose multiplier is near zero (strict complementarity
      // nearly fails) stays bounded. The floor is inactive once ||Pg|| <
      // u'grad (a Levenberg-type regularization of the tangent rows).
      double ug_floor = 0.0;
      if (active_correction) {
        ug_floor = std::sqrt(pgsq);
        for (const auto& c : curv_at)
          for (int t = 0; t < (int)c[1]; ++t)
            curvature_values[(int)c[0] + t] = std::max(c[2], ug_floor) / c[3];
        for (const auto& c : curvT_at)
          for (int t = 0; t < (int)c[1]; ++t)
            cTv[(int)c[0] + t] = std::max(c[2], ug_floor) / c[3];
      }
      if (!corrected) {
        if (std::sqrt(pgsq) < inner_tol) break;
        // Adaptive forcing term in the sense of Eisenstat and Walker (1996):
        // the Dembo, Eisenstat and Steihaug order condition eta_k = O(||Pg_k||),
        // normalized by ||Pg|| at the start of this inner solve, capped at 0.9
        // (their experiments) and floored at the former fixed 1e-8.
        if (pg_first < 0.0) pg_first = std::sqrt(pgsq);
        eta_k = !adaptive_forcing ? 1e-8
            : std::max(1e-8, pg_first > 0.0 ? std::min(0.9, std::sqrt(pgsq) / pg_first) : 0.9);
      }

      if (nf > 0 || corrected) {
        VectorXd selection_dz;
        bool selection_done = false;
        if (nf > 0 && !build_basis) {
          diag_work(Work::groupfused_selection_attempted);
          selection_done = gf_selection_newton_step(*XtXuse, 1.0/sigma, D, Dt, G,
              selection_map, z2, lam, xz, grad, *H0fac, sel_hinv_max, selection_dz,
              eta_k, adaptive_forcing, corrected ? &force : nullptr, ug_floor);
          if (selection_done) diag_work(Work::groupfused_selection_accepted);
          else {
            diag_work(Work::groupfused_selection_rejected);
            // Recreate the same free space with the full basis. Keep
            // the active-set correction, including its forced blocks.
            build_basis = true;
            goto gf_reclassify;
          }
        }
        VectorXd curvature;
        if (build_basis && nf > 0)
          curvature = Eigen::Map<const VectorXd>(curvature_values.data(), nf);
        VectorXd dz;                                  // full Newton step (R^m)
        if (nf == 0) { dz = VectorXd::Zero(m); }        // every free block forced
        else if (selection_done) { dz=selection_dz; }
        else if (is_identity || h0_is_sparse) {
          // ---- sparse-free-set-Newton (modes 1 & 2) -------------------------
          // Build T and the free-set D-row operator Df = T^T D, then dispatch
          // the free-set step (Hf + eps I) dz_f = gf to sparse_freeset_solve.
          // The Levenberg scale eps_lev MATCHES the dense path's
          // 1e-9 * max(1, max_i Hf_ii): for mode 1 Hf = cval Df Df^T so
          // Hf_ii = cval ||Df.row(i)||^2 (closed form, no dense solve); for
          // mode 2 Hf = Df H0^{-1} Df^T, using selected inverse entries
          // or a solve with the shifted Gram factor for each diagonal.
          // All three modes use the same Levenberg regularization.
          Eigen::SparseMatrix<double> T(m, nf);
          T.setFromTriplets(Ttrip.begin(), Ttrip.end());
          Eigen::SparseMatrix<double> Df =
              pruned_product(Eigen::SparseMatrix<double>(T.transpose()), D);
          Df.makeCompressed();
          double diagmax = 0.0;
          if (is_identity) {
            // Row norms in one pass over the nonzeros (Df is column-major, so
            // Df.row(i) would scan every column; see ssnal_engine_genlasso.h).
            VectorXd rn = VectorXd::Zero(nf);
            // Weighted: Hf = Df diag(1/h) Df', the unit mode-1 operator of
            // Df diag(1/sqrt h); scale the columns once.
            if (wid)
              for (int k = 0; k < Df.outerSize(); ++k) {
                const double sk = std::sqrt(hinv(k));
                for (Eigen::SparseMatrix<double>::InnerIterator it(Df, k); it; ++it) it.valueRef() *= sk;
              }
            for (int k = 0; k < Df.outerSize(); ++k)
              for (Eigen::SparseMatrix<double>::InnerIterator it(Df, k); it; ++it)
                rn(it.row()) += it.value() * it.value();
            diagmax = (wid ? 1.0 : cval_id) * (nf ? rn.maxCoeff() : 0.0);
          } else {
            // H0 = X'X + I/sigma >= I/sigma, hence H0^{-1} <= sigma I.
            // Thus max diag(Df H0^{-1} Df') <= sigma max_i ||Df_i||^2.
            // The Huber augmentation opts into this conservative damping scale
            // to avoid nf back-solves at every inner iteration. It changes the
            // regularized Newton step; line search and original certificates
            // still determine acceptance. General group-fusion callers retain
            // the exact diagonal. Overflow falls back to the exact calculation.
            bool use_bound = false;
            if (diagonal_bound) {
              VectorXd rn = VectorXd::Zero(nf);
              for (int col = 0; col < Df.outerSize(); ++col)
                for (Eigen::SparseMatrix<double>::InnerIterator it(Df, col); it; ++it)
                  rn(it.row()) += it.value() * it.value();
              const double upper = sigma * rn.maxCoeff();
              use_bound = std::isfinite(upper) && upper >= 0.0;
              if (use_bound) diagmax = upper;
            }
            if (!use_bound) {
              Eigen::SparseMatrix<double> DfT = Eigen::SparseMatrix<double>(Df.transpose());
              for (int i = 0; i < nf; ++i) {
                const int r = row_src[i];
                double hii = (r >= 0) ? diag_row_cache(r) : -1.0;
                if (hii < 0.0) {
                  hii = sparse_gram.row_quadratic(DfT, i, nf);
                  if (r >= 0) diag_row_cache(r) = hii;
                }
                diagmax = std::max(diagmax, hii);
              }
            }
          }
          double eps_lev = 1e-9 * std::max(1.0, diagmax);
          VectorXd gf = T.transpose() * grad;        // nf : free-set ascent grad
          VectorXd dzf = is_identity
              ? gf_denoise_freeset_step(wid ? 1.0 : cval_id, Df, gf, eps_lev, curvature, dcache)
              : sparsenal::sparse_freeset_solve(2, 0.0, &H0s, Df, gf, eps_lev, &curvature, &free_factor);
          dz = T * dzf;                              // map back to R^m
        } else {
        // ---- dense path (mode 3): exact factor reuse --------
        // if sigma unchanged (cap_nf >= 0) and the freshly built triplets match
        // the cached ones bit-for-bit, T/Df/DfT_dense/Hf are all bit-identical to
        // the cached build, so reuse cap_T + cap_Hf_llt and skip the sparse
        // rebuild + the dense p x nf H0^{-1} solve entirely.
        const bool reuse = (cap_nf == nf) && trip_equal(Ttrip, cap_trip) &&
            cap_curvature.size()==nf && (cap_curvature.array()==curvature.array()).all();
        bool tangent_done = false;
        if (!reuse && grows.valid) {
          Eigen::SparseMatrix<double> TT(m, nT);
          TT.setFromTriplets(TtripT.begin(), TtripT.end());
          const VectorXd cT = Eigen::Map<VectorXd>(cTv.data(), nT);
          const std::function<VectorXd(const VectorXd&)> H0f =
              [&](const VectorXd& v) -> VectorXd { return H0fac->solve(v); };
          const double dense_cost = (double)p * p * nf + (double)nf * nf * nf / 3.0;
          tangent_done = gf_tangent_newton_step(*XtXuse, 1.0 / sigma, D, Dt, grows, int_rows,
                                                TT, cT, rhs, xz, grad, H0f, dense_cost, dz,
                                                &tan_meff, &tan_m);
          // A rejected (or skipped) tangent step hands over to the dense
          // route below; its two p x p work matrices are freed first, so
          // that route's peak is not raised by them.
          if (!tangent_done) { tan_meff.resize(0, 0); tan_m.resize(0, 0); }
        }
        if (!reuse && !tangent_done) {
          Eigen::SparseMatrix<double> T(m, nf);
          T.setFromTriplets(Ttrip.begin(), Ttrip.end());
          // Df = T^T D  (nf x p, sparse);  H_f = Df H0^{-1} Df^T  (nf x nf).
          Eigen::SparseMatrix<double> Df =
              pruned_product(Eigen::SparseMatrix<double>(T.transpose()), D);
          MatrixXd DfT_dense = MatrixXd(Eigen::SparseMatrix<double>(Df.transpose())); // p x nf
          MatrixXd Hf = Df * H0fac->solve(DfT_dense);   // nf x nf
          Hf.diagonal() += curvature;
          double eps = 1e-9 * std::max(1.0, Hf.diagonal().maxCoeff());
          Hf.diagonal().array() += eps;                // Levenberg
          cap_Hf_llt.compute(Hf);
          cap_T = T;
          cap_trip = Ttrip;
          cap_nf = nf;
          cap_curvature = curvature;
        }
        if (!tangent_done) {
          const Eigen::SparseMatrix<double>& T = cap_T;
          VectorXd gf = T.transpose() * grad;        // nf : free-set ascent grad
          VectorXd dzf = cap_Hf_llt.solve(gf);       // free-subspace Newton step
          dz = T * dzf;                               // map back to R^m
        }
        }

        // g_old = gval(z2) = -1/2 (d0 - Dt z2)^T H0^{-1}(d0 - Dt z2). But rhs =
        // d0 - Dt z2 and xz = H0^{-1} rhs were ALREADY formed at the top of this
        // inner iter, so reuse them instead of a redundant p x p back-solve
        // (bit-identical: same FP ops as gval(z2)).
        // Forced blocks: the radial part of the step moves each onto its sphere.
        gf_add_radial_moves(G, z2, lam, snap, dz);
        double g_old = -0.5 * rhs.dot(xz);
        double step = 1.0;
        VectorXd znew = z2;
        for (;;) {
          znew = z2 + step * dz;
          gf_project_balls(znew, G, lam);
          const double g_new = gval(znew);
          const bool accepted = g_new >= g_old - 1e-14;
          if (!accepted && step == 1.0 && active_correction && !corrected) {
            // Blocks strictly inside their ball, with an outward gradient,
            // that the full step carries across the boundary by more than
            // their distance to it (gap < overshoot): a jammed block lies
            // much closer to its sphere than the step overshoots it, while a
            // block far inside that the step barely crosses stays free.
            std::vector<char> cross(G.ng, 0);
            bool any = false;
            for (int g = 0; g < G.ng; ++g) {
              const double rad = lam * G.w(g);
              if (!(rad > 0.0)) continue;
              double nrm, udotg;
              if (gf_block_boundary(G.groups[g], z2, g_z2, rad, nrm, udotg) || !(nrm > 0.0)) continue;
              double ug = 0.0, a2 = 0.0;
              for (int i : G.groups[g]) {
                ug += z2(i) * grad(i);
                a2 += (z2(i) + dz(i)) * (z2(i) + dz(i));
              }
              const double an = std::sqrt(a2);
              if (ug > 0.0 && an > rad && rad - nrm < an - rad) { cross[g] = 1; any = true; }
            }
            if (any) {
              force.swap(cross);
              corrected = true;
              build_basis = selection_map.empty();
              diag_work(Work::groupfused_active_correction);
              goto gf_reclassify;
            }
          }
          if (accepted || step < 1e-10) {
            if (!accepted) diag_work(Work::line_search_exhausted);
            inner_at_rounding = std::abs(g_new - g_old) <= kRoundingG * (1.0 + std::abs(g_old));
            break;
          }
          step *= 0.5;
        }
        z2 = znew;
        if (inner_at_rounding) break;
      } else {
        break;                                       // no free dual directions
      }
    }

    // x(z) recovery. Dense (mode 3) uses the INLINE H0llt.solve expression to
    // stay byte-identical to the pre-SF2 engine; modes 1/2 use h0solve.
    VectorXd xnew = (!is_identity && !h0_is_sparse)
        ? VectorXd(H0fac->solve(d0 - Dt * z2))
        : h0solve(d0 - Dt * z2);
    // KKT (RAW scale): stationarity X^T(X xnew - b) + D^T z2. Dispatch on design:
    //   mode 1 (A=I): X^T(X xnew - b) = xnew - b.
    //   mode 2 (sparse): X^T X xnew - X^T b = XtX_sparse xnew - Xtb.
    //   mode 3 (dense): A^T(A xnew - b). The dense expression is written INLINE
    //     (identical FP op order to the pre-SF2 engine) to stay byte-identical.
    VectorXd grad_loss;
    if (is_identity)
      grad_loss = wid ? VectorXd(obs_w->cwiseProduct(xnew - b)) : VectorXd(xnew - b);
    else if (h0_is_sparse)
      grad_loss = (*XtXs) * xnew - Xtb;
    else if (Xkkt)
      grad_loss = Xkkt->transpose() * VectorXd((*Xkkt) * xnew - b);
    else
      grad_loss = A.transpose() * (A * xnew - b);
    const auto certificate = gf_certificate(xnew,grad_loss,D,G,lam,z2,Atb_scale);
    kkt = certificate.kkt();
    const bool x_frozen = (xnew - x).lpNorm<Eigen::Infinity>() <=
        kRoundingG * (1.0 + x.lpNorm<Eigen::Infinity>());
    frozen_outer = (inner_at_rounding && x_frozen) ? frozen_outer + 1 : 0;
    x = xnew;
    if (kkt < best_kkt * (1.0 - 1e-10)) {
      best_kkt = kkt; best_x = x; best_z2 = z2; no_improve = 0;
      best_certificate = certificate;
    } else if (++no_improve >= no_improve_max) {
      break;
    }
    if (kkt < tol_z || frozen_outer >= 3) break;
    sigma = std::min(sigma * 2.0, 1e8);              // tall z-form is well-conditioned
  }

  return GroupfusedResult{best_x, best_z2, best_kkt, k,
      best_certificate.stationarity, best_certificate.complementarity,
      best_certificate.feasibility};
}
#endif

// -------- coefficient-space (beta) ALM ---------------------------------------
// Split u = D beta with multiplier z. Minimizing the augmented Lagrangian over u
// leaves a convex, continuously differentiable function of beta alone:
//   psi(beta) = loss(beta) + tau/2 ||beta - beta_k||^2 + P(u*) + <z, D beta - u*>
//               + sigma/2 ||D beta - u*||^2,   q = z + sigma D beta,
//   u* = (q - Proj(q)) / sigma,   grad psi = grad loss + tau (beta - beta_k) + D' Proj(q),
// where Proj projects each block onto its ball ||.|| <= lam w_g. The multiplier
// update z <- Proj(q) keeps z dual feasible, so the certificate is the same as
// the z-form's. The generalized Hessian is
//   H_loss + tau I + sigma D' J D,   J_g = I inside the ball,
//   J_g = (r_g/||q_g||)(I - n n') outside (n = q_g/||q_g||),
// with every J_g between 0 and I. The step is a Newton step followed by an exact
// line search on psi along d: the curvature of psi jumps between sigma (inside a
// ball) and about 0 (outside), so Armijo halving cuts each step back to the
// first ball crossed, and on graphs whose fused set changes by thousands of
// groups between lambdas that crawls (Erdos-Renyi denoising, lambda 0.88:
// 6570 Newton steps with Armijo, 88 with the exact search). Along d, D beta and
// A beta move linearly, so each line-search evaluation costs O(n + m).
// tau = 0 for denoising (H_loss = I); for a wide design A'A is singular and the
// proximal term (the proximal method of multipliers) keeps H positive definite.
inline int gf_beta_switch() {          // SSNAL_GF_BETA: 0 off, 1 forced, unset automatic
  const char* e = std::getenv("SSNAL_GF_BETA");
  if (!e || !e[0]) return -1;
  return e[0] == '0' ? 0 : 1;
}

// Local blocks of D: column support S_g of each group's rows, D_g restricted to
// S_g, E_g' E_g, and (denoising) the positions of the S_g x S_g entries in the
// lower triangle of the sparse Newton matrix.
struct GfBetaBlocks {
  std::vector<std::vector<int>> cols;
  std::vector<MatrixXd> E, EtE;
  std::vector<std::vector<int>> pos;   // for a <= b (local), row-major over a
  double work = 0.0;                   // sum_g |S_g|^2
};

inline GfBetaBlocks gf_beta_blocks(const Eigen::SparseMatrix<double>& Dt, const GfGroups& G) {
  GfBetaBlocks B;
  B.cols.resize(G.ng); B.E.resize(G.ng); B.EtE.resize(G.ng);
  std::vector<int> loc(Dt.rows(), -1);
  for (int g = 0; g < G.ng; ++g) {
    std::vector<int>& c = B.cols[g];
    const std::vector<int>& idx = G.groups[g];
    for (int i : idx)
      for (Eigen::SparseMatrix<double>::InnerIterator it(Dt, i); it; ++it)
        if (loc[it.row()] < 0) { loc[it.row()] = (int)c.size(); c.push_back((int)it.row()); }
    MatrixXd& E = B.E[g];
    E.setZero((int)idx.size(), (int)c.size());
    for (int r = 0; r < (int)idx.size(); ++r)
      for (Eigen::SparseMatrix<double>::InnerIterator it(Dt, idx[r]); it; ++it)
        E(r, loc[it.row()]) += it.value();
    B.EtE[g] = E.transpose() * E;
    for (int j : c) loc[j] = -1;
    B.work += (double)c.size() * (double)c.size();
  }
  return B;
}

// Fixed sparsity pattern of I + sigma D' J D (lower triangle): the diagonal plus
// every S_g x S_g pair. Explicit zeros are kept, so one symbolic analysis serves
// the whole path.
inline void gf_beta_pattern(int p, GfBetaBlocks& B, Eigen::SparseMatrix<double>& H,
                            std::vector<int>& dpos) {
  std::vector<Eigen::Triplet<double>> trip;
  trip.reserve((size_t)p + (size_t)B.work);
  for (int i = 0; i < p; ++i) trip.emplace_back(i, i, 0.0);
  for (const auto& c : B.cols)
    for (int a : c) for (int bb : c) if (a > bb) trip.emplace_back(a, bb, 0.0);
  H.resize(p, p);
  H.setFromTriplets(trip.begin(), trip.end());
  H.makeCompressed();
  auto find = [&](int r, int col) {
    const int* first = H.innerIndexPtr() + H.outerIndexPtr()[col];
    const int* last = H.innerIndexPtr() + H.outerIndexPtr()[col + 1];
    return (int)(std::lower_bound(first, last, r) - H.innerIndexPtr());
  };
  dpos.resize(p);
  for (int i = 0; i < p; ++i) dpos[i] = find(i, i);
  B.pos.resize(B.cols.size());
  for (size_t g = 0; g < B.cols.size(); ++g) {
    const auto& c = B.cols[g];
    const int k = (int)c.size();
    B.pos[g].clear();
    for (int a = 0; a < k; ++a)
      for (int bb = a; bb < k; ++bb)
        B.pos[g].push_back(find(std::max(c[a], c[bb]), std::min(c[a], c[bb])));
  }
}


// -------- Woodbury form of the wide coefficient-space Newton system ----------
// For a dense design with n < p, the Newton matrix of the coefficient-space ALM
// below is
//   H = A'A + Lam,   Lam = tau I + sigma D' J D,
// a rank-n update of Lam. Lam is sparse, with the pattern of gf_beta_pattern
// (the diagonal plus every S_g x S_g pair), and positive definite because
// tau > 0 and every J_g lies between 0 and I. With W = Lam^{-1} A' (p x n) and
// C = I_n + A W, the Sherman-Morrison-Woodbury identity
//   H^{-1} r = Lam^{-1} r - W C^{-1} A Lam^{-1} r
// replaces the dense p x p Cholesky (p^3/3 flops) by one sparse Cholesky of
// Lam, a forward solve with the n columns of A' (2 nnz(L) n flops), the n x n
// product A Lam^{-1} A' (n^2 p flops) and an n x n Cholesky (gf_wood_solve
// forms them without W). Check of the identity: with u = Lam^{-1} r, t = C^{-1} A u and
// Lam W = A',
//   H (u - W t) = Lam u + A'A u - Lam W t - A'A W t = r + A'A u - A'(I + A W) t
//               = r + A'A u - A' C t = r,   since C t = A u.
// The identity can lose accuracy when Lam is ill conditioned (tau is 1e-6 of
// the mean diagonal of A'A, while sigma D'JD reaches 1e8 times that), so the
// step is checked against H itself, applied as A'(A d) + Lam d, and refined by
// conjugate gradients preconditioned with the Woodbury inverse (gf_wood_solve).
// The route is chosen by a flop count at the start of each path call; the
// sparse factor and solves are charged 8 times their flops (and the solve
// twice, as for a forward and a backward pass), a conservative allowance for
// sparse kernels running below the dense blocked rate.
// SSNAL_GF_WOODBURY=0 forces the dense Cholesky, 1 the Woodbury form.
// The value "reject" is a test switch: the Woodbury step is attempted and then
// treated as rejected, so the dense fallback of the same H runs (returns 2).
inline int gf_woodbury_switch() {
  const char* e = std::getenv("SSNAL_GF_WOODBURY");
  if (!e || !e[0]) return -1;
  if (e[0] == 'r') return 2;
  return e[0] == '0' ? 0 : 1;
}
// Sparse Cholesky of Lam that also reports the column counts of its factor
// (computed by the symbolic analysis): flops = sum c_k^2, nnz = sum c_k.
struct GfLamFactor : Eigen::SimplicialLLT<Eigen::SparseMatrix<double>, Eigen::Lower,
                                          Eigen::AMDOrdering<int>> {
  // off-diagonal elements of column k (the pointers of the LL' factor include
  // the diagonal); independent of how Eigen stores the counts
  double count(Eigen::Index k) const {
    const auto* outer = this->m_matrix.outerIndexPtr();
    return double(outer[k + 1] - outer[k]) - 1.0;
  }
  double flops() const {
    double f = 0.0;
    for (Eigen::Index k = 0; k < this->m_matrix.outerSize(); ++k) f += count(k) * count(k);
    return f;
  }
  double nnz() const {
    double f = 0.0;
    for (Eigen::Index k = 0; k < this->m_matrix.outerSize(); ++k) f += count(k);
    return f;
  }
};
// Woodbury solve of (A'A + Lam) d = rhs with Lam already factored, refined by
// preconditioned conjugate gradients on H itself. Returns true when the final
// residual, recomputed from H, satisfies
//   ||rhs - H d|| <= eta ||rhs|| + 64 eps (||A'(A d)|| + ||Lam d|| + ||rhs||),
// eta = 1e-8 (the fixed forcing term of the selection step); the second term is
// the noise level of the residual evaluation itself. On false the caller
// solves with the dense Cholesky.
inline bool gf_wood_solve(const MatrixXd& A, const MatrixXd& At,
                          const Eigen::SparseMatrix<double>& Lam, const GfLamFactor& Lfac,
                          const VectorXd& rhs, VectorXd& d, int max_cg = 10) {
  const int n = (int)A.rows(), p = (int)A.cols();
  // With P Lam P' = L L' (the sparse factor), V = L^{-1} P A' gives
  // A Lam^{-1} A' = V'V, so C = I + V'V needs only the forward solve, and
  //   H^{-1} r = P' L^{-T} (w - V C^{-1} V'w),   w = L^{-1} P r.
  // The forward solve runs row by row over a row-major V (each update is a
  // contiguous row operation of length n), which is several times faster than
  // a column-by-column sparse solve with n right-hand sides.
  typedef Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> RowMat;
  const auto& Lm = Lfac.matrixL().nestedExpression();      // CSC, lower, diagonal first
  RowMat V;
  {
    KernelFrame kf(Kernel::linear_solve);
    V = Lfac.permutationP() * At;
    for (int k = 0; k < p; ++k) {
      Eigen::SparseMatrix<double>::InnerIterator it(Lm, k);
      if (!it || it.row() != k || !(it.value() > 0.0)) return false;
      V.row(k) /= it.value();
      for (++it; it; ++it) V.row(it.row()).noalias() -= it.value() * V.row(k);
    }
  }
  if (!V.allFinite()) return false;
  MatrixXd C = MatrixXd::Identity(n, n);
  { KernelFrame kf(Kernel::gram); add_gram(C, V.transpose()); }
  Eigen::LLT<MatrixXd> Cfac;
  { KernelFrame kf(Kernel::factorization); Cfac.compute(C); }
  if (Cfac.info() != Eigen::Success) return false;
  const auto Lv = Lfac.matrixL();
  const auto Uv = Lfac.matrixU();
  auto apply = [&](const VectorXd& r) -> VectorXd {
    KernelFrame kf(Kernel::linear_solve);
    VectorXd w = Lfac.permutationP() * r;
    Lv.solveInPlace(w);
    const VectorXd t = Cfac.solve(VectorXd(V.transpose() * w));
    w.noalias() -= V * t;
    Uv.solveInPlace(w);
    return Lfac.permutationPinv() * w;
  };
  VectorXd hl(Lam.rows());
  auto Hmul = [&](const VectorXd& v, VectorXd& out) {
    KernelFrame kf(Kernel::product);
    out.noalias() = At * VectorXd(A * v);
    hl.noalias() = Lam.selfadjointView<Eigen::Lower>() * v;
    const double s = out.stableNorm() + hl.stableNorm();
    out += hl;
    return s;
  };
  const double eta = 1e-8, eps = std::numeric_limits<double>::epsilon();
  const double rn0 = rhs.stableNorm();
  d = apply(rhs);
  if (!d.allFinite()) return false;
  VectorXd Hd, r;
  double hs = Hmul(d, Hd);
  r = rhs - Hd;
  auto target = [&](double hsize) { return eta * rn0 + 64.0 * eps * (hsize + rn0); };
  if (!r.allFinite()) return false;
  if (r.stableNorm() <= target(hs)) return true;
  VectorXd z = apply(r), dir = z, Hp;
  double rz = r.dot(z);
  for (int k = 0; k < max_cg; ++k) {
    Hmul(dir, Hp);
    const double pHp = dir.dot(Hp);
    if (!(pHp > 0.0) || !std::isfinite(rz)) break;
    const double alpha = rz / pHp;
    d += alpha * dir;
    r -= alpha * Hp;
    if (!d.allFinite() || !r.allFinite()) return false;
    if (r.stableNorm() <= target(hs)) {
      hs = Hmul(d, Hd);                                  // confirm against H
      r = rhs - Hd;
      if (r.stableNorm() <= target(hs)) return true;
    }
    z = apply(r);
    const double rz_new = r.dot(z);
    dir = z + (rz_new / rz) * dir;
    rz = rz_new;
  }
  hs = Hmul(d, Hd);
  r = rhs - Hd;
  return d.allFinite() && r.stableNorm() <= target(hs);
}

std::vector<GroupfusedResult> ssnal_groupfused_beta_path(
    const MatrixXd& A, const VectorXd& b, const Eigen::SparseMatrix<double>& D,
    const Eigen::SparseMatrix<double>& Dt, const GfGroups& G, GfBetaBlocks& B,
    const VectorXd& lambda, double tol, int max_outer, int max_inner, bool is_identity,
    const VectorXd* beta0 = nullptr, const VectorXd* z0 = nullptr,
    const MatrixXd* XtX_in = nullptr,               // shared A'A (LLA stages)
    const VectorXd* obs_w = nullptr,                // denoising weights: A'A = diag(w)
    const VectorXd* qgrp = nullptr,                 // denoising quadratic term (see below)
    const VectorXd* crow = nullptr,
    double* sigma_io = nullptr);
#ifdef SPARSENAL_DEFINE_GROUPFUSED
std::vector<GroupfusedResult> ssnal_groupfused_beta_path(
    const MatrixXd& A, const VectorXd& b, const Eigen::SparseMatrix<double>& D,
    const Eigen::SparseMatrix<double>& Dt, const GfGroups& G, GfBetaBlocks& B,
    const VectorXd& lambda, double tol, int max_outer, int max_inner, bool is_identity,
    const VectorXd* beta0, const VectorXd* z0,
    const MatrixXd* XtX_in,               // shared A'A (LLA stages)
    const VectorXd* obs_w,                // denoising weights: A'A = diag(w)
    const VectorXd* qgrp,                 // denoising quadratic term (see below)
    const VectorXd* crow,
    double* sigma_io) {                   // initial sigma in, final sigma out
  const int p = (int)D.cols(), m = (int)D.rows();
  // Optional quadratic in the analysis coefficients (denoising only), the
  // majorizer of a TWIN stage (groupfused_twin.h): the loss gains
  // 1/2 sum_g qgrp_g ||(D beta)_g||^2 - crow'(D beta), whose gradient is
  // D'(q o D beta - crow), whose Hessian adds qgrp_g E_g'E_g to block g of the
  // Newton matrix (the pattern is unchanged), and whose curvature along d is
  // sum_g qgrp_g ||(D d)_g||^2.
  const bool quad = is_identity && qgrp != nullptr && crow != nullptr;
  // Weighted denoising, 1/2 sum_i w_i (beta_i - b_i)^2: the loss gradient is
  // W (beta - b), its Hessian diag(w) and the curvature along d is d'W d.
  const bool wid = is_identity && obs_w != nullptr;
  // Woodbury route for a wide dense design (see gf_wood_solve): Lam keeps the
  // fixed pattern of gf_beta_pattern, analyzed once per call; A'A is then
  // formed only if a step falls back to the dense Cholesky.
  const int nA = is_identity ? p : (int)A.rows();
  Eigen::SparseMatrix<double> Lam;
  std::vector<int> ldpos;
  GfLamFactor lfac;
  MatrixXd At;
  bool wood = false;
  const int wsw = (!is_identity && !quad && nA < p) ? gf_woodbury_switch() : 0;
  if (wsw != 0) {
    const double dn = (double)nA, dp = (double)p;
    const double dense_flops = dp * dp * dp / 3.0;
    const double gram_flops = 2.0 * dn * dn * dp + dn * dn * dn / 3.0;
    // The dense terms of the Woodbury count need no analysis: when they alone
    // reach the dense Cholesky count, the pattern of Lam is not built.
    if (wsw != -1 || gram_flops < dense_flops) {
      gf_beta_pattern(p, B, Lam, ldpos);
      bool take = wsw != -1;
      if (!take) {                                 // fill of the sparse factor
        GfLamFactor probe;
        probe.analyzePattern(Lam);
        take = probe.info() == Eigen::Success &&
               8.0 * (probe.flops() + 4.0 * probe.nnz() * dn) + gram_flops < dense_flops;
      }
      if (take) {
        lfac.analyzePattern(Lam);
        wood = lfac.info() == Eigen::Success;
      }
      if (wood) At = A.transpose();
      else { Eigen::SparseMatrix<double> release; Lam.swap(release); std::vector<int>().swap(ldpos); }
    }
  }
  // Consecutive rejected Woodbury steps; after two the dense factor is used
  // for the rest of the call (as the CG branch of denoising switches to its
  // factor), so a run of ill-conditioned systems does not pay both solves.
  int wood_rejected_run = 0;
  MatrixXd XtX_local;
  const MatrixXd* XtXp = XtX_in;
  auto ensure_xtx = [&]() {
    if (!XtXp) { XtX_local.noalias() = A.transpose() * A; XtXp = &XtX_local; }
  };
  if (!is_identity && !wood) ensure_xtx();
  VectorXd Xtb = is_identity ? (wid ? VectorXd(obs_w->cwiseProduct(b)) : b)
                             : VectorXd(A.transpose() * b);
  if (quad) Xtb += Dt * (*crow);
  VectorXd qrow;                                     // qgrp expanded to rows
  if (quad) { qrow.resize(m); for (int g = 0; g < G.ng; ++g) for (int i : G.groups[g]) qrow(i) = (*qgrp)(g); }
  const double Atb_scale = Xtb.cwiseAbs().maxCoeff();
  const double gscale = 1.0 + Xtb.norm();
  const double tau = is_identity ? 0.0
      : 1e-6 * (XtXp ? XtXp->diagonal().mean() : A.colwise().squaredNorm().mean());
  const double tol_z = quad ? tol : std::min(tol, 1e-8);      // as the z-form; MM stages set their own

  Eigen::SparseMatrix<double> Hs;
  std::vector<int> dpos;
  Eigen::SimplicialLLT<Eigen::SparseMatrix<double>, Eigen::Lower, Eigen::AMDOrdering<int>> sllt;
  // Denoising Newton systems H = W + sigma D'JD are factored when the
  // symbolic analysis predicts at most graph_pcg_flops_threshold() flops, and
  // otherwise solved by Jacobi-preconditioned conjugate gradients, the policy
  // of the z-form's free-set step. On expander-like graphs (Erdos-Renyi,
  // Barabasi-Albert) the factor fills while the graph Laplacian is well
  // conditioned. A CG solve that misses its target falls back to the factor
  // for the rest of the path. SSNAL_GF_PCG=0/1 forces the factor / CG.
  bool use_cg = false;
  double factor_flops = std::numeric_limits<double>::infinity();
  if (is_identity) {
    gf_beta_pattern(p, B, Hs, dpos);
    const int forced = gf_pcg_forced();
    if (forced == 1) use_cg = true;
    else if (forced < 0) {
      LdltFillProbe probe; probe.analyzePattern(Hs);
      factor_flops = probe.flops();
      use_cg = factor_flops > graph_pcg_flops_threshold();
    }
    if (!use_cg) sllt.analyzePattern(Hs);
  }
  Eigen::ConjugateGradient<Eigen::SparseMatrix<double>, Eigen::Lower,
                           Eigen::DiagonalPreconditioner<double>> pcg;
  MatrixXd Hd;
  Eigen::LLT<MatrixXd> dllt;

  std::vector<GroupfusedResult> out;
  out.reserve(lambda.size());
  VectorXd beta = beta0 ? *beta0 : (is_identity ? VectorXd(b) : VectorXd::Zero(p));
  VectorXd z = z0 ? *z0 : VectorXd::Zero(m);
  VectorXd q(m), P(m), Pt(m), qt(m), qn(G.ng), Db(m), Dd(m), res, Ad;
  VectorXd gl(p), grad(p), d(p), bk(p);
  double lam = 0.0;
  // Ball projection of qq into PP; optionally the block norms.
  auto project = [&](const VectorXd& qq, VectorXd& PP, VectorXd* qnorm) {
    PP = qq;
    for (int g = 0; g < G.ng; ++g) {
      const std::vector<int>& idx = G.groups[g];
      double s2 = 0.0;
      for (int i : idx) s2 += qq(i) * qq(i);
      const double nr = std::sqrt(s2), rad = lam * G.w(g);
      if (qnorm) (*qnorm)(g) = nr;
      if (nr > rad) { const double sc = nr > 0.0 ? rad / nr : 0.0; for (int i : idx) PP(i) *= sc; }
    }
  };
  for (int j = 0; j < lambda.size(); ++j) {
    DiagnosticPoint diagnostic_point(j);
    diag_algorithm(Algorithm::groupfused_beta);
    lam = lambda(j);
    gf_project_balls(z, G, lam);
    double sigma = sigma_io ? *sigma_io : 1.0, kkt = std::numeric_limits<double>::infinity();
    VectorXd best_beta = beta, best_z = z;
    double best_kkt = kkt;
    GroupfusedCertificate best_cert{kkt, kkt, kkt};
    int no_improve = 0, k = 0;
    Db = D * beta;
    if (!is_identity) res = A * beta - b;
    auto loss_grad = [&]() {
      if (wid) gl = obs_w->cwiseProduct(beta - b);
      else if (is_identity) gl = beta - b; else gl.noalias() = A.transpose() * res;
      if (quad) gl += Dt * VectorXd(qrow.cwiseProduct(Db) - *crow);
    };
    for (k = 1; k <= max_outer; ++k) {
      diag_work(Work::ssnal_outer);
      Rcpp::checkUserInterrupt();
      bk = beta;
      const double eps_in = std::max(1e-12, std::min(1e-3, 0.1 * kkt)) * gscale;
      q = z + sigma * Db;
      project(q, P, &qn);
      loss_grad();
      grad = gl + Dt * P;
      for (int it = 0; it < max_inner; ++it) {
        if (!(grad.norm() > eps_in)) break;
        diag_work(Work::newton_inner);
        // Newton matrix H_loss + tau I + sigma D' J D.
        bool ok = true;
        if (is_identity) {
          double* val = Hs.valuePtr();
          std::fill(val, val + Hs.nonZeros(), 0.0);
          for (int i = 0; i < p; ++i) val[dpos[i]] = wid ? (*obs_w)(i) : 1.0;
        } else if (wood) {
          double* val = Lam.valuePtr();
          std::fill(val, val + Lam.nonZeros(), 0.0);
          for (int i = 0; i < p; ++i) val[ldpos[i]] = tau;
        } else {
          Hd = *XtXp;
          Hd.diagonal().array() += tau;
        }
        for (int g = 0; g < G.ng; ++g) {
          const std::vector<int>& idx = G.groups[g];
          const std::vector<int>& c = B.cols[g];
          const int kc = (int)c.size();
          const double rad = lam * G.w(g);
          MatrixXd M = B.EtE[g];
          if (qn(g) > rad) {
            VectorXd nv((int)idx.size());
            for (int t = 0; t < (int)idx.size(); ++t) nv(t) = q(idx[t]) / qn(g);
            const VectorXd v = B.E[g].transpose() * nv;
            M -= v * v.transpose();
            M *= sigma * rad / qn(g);
          } else if (rad > 0.0) {
            M *= sigma;
          } else {
            M.setZero();                   // a zero-weight block projects to 0
          }
          if (quad) M += (*qgrp)(g) * B.EtE[g];
          if (is_identity || wood) {
            double* val = is_identity ? Hs.valuePtr() : Lam.valuePtr();
            int s = 0;
            for (int a = 0; a < kc; ++a)
              for (int bb = a; bb < kc; ++bb) val[B.pos[g][s++]] += M(a, bb);
          } else {
            for (int a = 0; a < kc; ++a)
              for (int bb = 0; bb < kc; ++bb) Hd(c[a], c[bb]) += M(a, bb);
          }
        }
        if (is_identity && use_cg) {
          pcg.setTolerance(1e-8);
          pcg.setMaxIterations(1000);
          pcg.compute(Hs);
          d = -pcg.solve(grad);
          for (int c = 0; c < (int)pcg.iterations(); ++c) diag_work(Work::cg_iterations);
          // Inexact Newton: a direction short of the CG tolerance is kept when
          // it is a descent direction, since the line search below governs
          // progress. Large sigma makes H ill conditioned for Jacobi CG, and
          // factoring instead costs about 3e10 flops per step on an
          // Erdos-Renyi graph with two signals at p = 1e4 (1118 s for 10
          // lambdas when a missed tolerance switched the path to the factor).
          // A missed tolerance switches the path to the factor when the factor
          // costs less than the CG solve just paid (iterations times the
          // matrix nonzeros, both stored halves); otherwise the inexact
          // descent direction is kept.
          const bool converged = pcg.info() == Eigen::Success;
          const double cg_cost = (double)pcg.iterations() * 2.0 * (double)Hs.nonZeros();
          ok = d.allFinite() && (converged || (factor_flops > cg_cost && grad.dot(d) < 0.0));
          if (!ok) {                                  // fall back to the factor
            use_cg = false;
            sllt.analyzePattern(Hs);
            sllt.factorize(Hs);
            ok = sllt.info() == Eigen::Success;
            if (ok) d = -sllt.solve(grad);
          }
        } else if (is_identity) {
          sllt.factorize(Hs);
          ok = sllt.info() == Eigen::Success;
          if (ok) d = -sllt.solve(grad);
        } else {
          bool solved = false;
          if (wood) {
            { KernelFrame kf(Kernel::factorization); lfac.factorize(Lam); }
            solved = lfac.info() == Eigen::Success &&
                     gf_wood_solve(A, At, Lam, lfac, VectorXd(-grad), d) &&
                     wsw != 2;                     // test switch: force the fallback
            diag_work(solved ? Work::groupfused_woodbury_accepted
                             : Work::groupfused_woodbury_fallback);
            if (!solved) {                         // dense Cholesky of the same H
              ensure_xtx();
              Hd = *XtXp;
              Hd += MatrixXd(Eigen::SparseMatrix<double>(Lam.selfadjointView<Eigen::Lower>()));
              if (++wood_rejected_run >= 2) wood = false;   // dense for the rest of the call
            } else {
              wood_rejected_run = 0;
            }
          }
          if (!solved) {
            dllt.compute(Hd);
            ok = dllt.info() == Eigen::Success;
            if (ok) d = -dllt.solve(grad);
          }
        }
        if (!ok || !d.allFinite()) break;
        const double slope = grad.dot(d);
        if (!(slope < 0.0)) break;
        Dd = D * d;
        double curv;
        if (wid) curv = (obs_w->array() * d.array().square()).sum();
        else if (is_identity) curv = d.squaredNorm();
        else { Ad = A * d; curv = Ad.squaredNorm(); }
        if (quad) curv += (qrow.array() * Dd.array().square()).sum();
        // psi'(t) along d: the loss and proximal parts are linear in t.
        const double gl_d = gl.dot(d), pk_d = tau * (beta - bk).dot(d), dd2 = tau * d.squaredNorm();
        auto dphi = [&](double t) {
          qt = z + sigma * (Db + t * Dd);
          project(qt, Pt, nullptr);
          return gl_d + t * curv + pk_d + t * dd2 + Pt.dot(Dd);
        };
        double t = 1.0;
        const double s1 = dphi(1.0);
        if (s1 > 0.0) {
          // psi is convex along d: safeguarded secant on psi'(t) = 0 over [0, 1],
          // stopping at |psi'(t)| <= 0.1 |psi'(0)|.
          double lo = 0.0, slo = slope, hi = 1.0, shi = s1;
          for (int ls = 0; ls < 60; ++ls) {
            const double wdt = hi - lo;
            t = (lo * shi - hi * slo) / (shi - slo);
            if (!std::isfinite(t) || t <= lo + 0.01 * wdt || t >= hi - 0.01 * wdt) t = 0.5 * (lo + hi);
            const double st = dphi(t);
            if (std::abs(st) <= 0.1 * std::abs(slope) || wdt < 1e-12) break;
            if (st > 0.0) { hi = t; shi = st; } else { lo = t; slo = st; }
          }
        }
        beta += t * d;
        Db += t * Dd;
        if (!is_identity) res += t * Ad;
        q = z + sigma * Db;
        project(q, P, &qn);
        loss_grad();
        grad = gl + tau * (beta - bk) + Dt * P;
        if (t * d.cwiseAbs().maxCoeff() <= 1e-15 * (1.0 + beta.cwiseAbs().maxCoeff())) break;
      }
      z = P;
      const GroupfusedCertificate cert = gf_certificate(beta, gl, D, G, lam, z, Atb_scale);
      kkt = cert.kkt();
      // For identity-design denoising, the scaled KKT certificate can be
      // small while the primal-dual objective gap is still material. Require
      // the gap as well before declaring convergence; z is dual feasible by
      // projection, so this is a direct bound on primal suboptimality.
      double rel_gap = 0.0;
      const bool check_gap = is_identity && !wid && !quad;
      if (check_gap && kkt < tol_z) {
        // Recompute D beta here rather than rely on the incrementally updated
        // Newton residual Db, so the objective check is independent of any
        // accumulated line-search roundoff.
        const VectorXd Db_check = D * beta;
        const VectorXd Dt_z = Dt * z;
        const VectorXd gap_resid = beta - b + Dt_z;
        double gap = 0.5 * gap_resid.squaredNorm();
        double tv = 0.0;
        bool valid_gap = Db_check.allFinite() && Dt_z.allFinite() &&
                         gap_resid.allFinite() && std::isfinite(gap);
        for (int g = 0; g < G.ng; ++g) {
          double db_norm = 0.0, db_dot_z = 0.0;
          for (int i : G.groups[g]) {
            db_norm = std::hypot(db_norm, Db_check(i));
            db_dot_z += Db_check(i) * z(i);
          }
          const double penalty_term = lam * G.w(g) * db_norm;
          const double group_gap = penalty_term - db_dot_z;
          const double roundoff = 64.0 * std::numeric_limits<double>::epsilon() *
              std::max(1.0, std::abs(penalty_term) + std::abs(db_dot_z));
          if (!std::isfinite(db_norm) || !std::isfinite(db_dot_z) ||
              !std::isfinite(penalty_term) || !std::isfinite(group_gap) ||
              group_gap < -roundoff) {
            valid_gap = false;
            break;
          }
          // The exact term is nonnegative by dual-ball feasibility. Discard
          // only its bounded per-group floating-point roundoff.
          gap += std::max(0.0, group_gap);
          tv += penalty_term;
        }
        const double loss = 0.5 * (beta - b).squaredNorm();
        const double primal = loss + tv;
        if (!std::isfinite(primal) || !std::isfinite(gap)) valid_gap = false;
        rel_gap = valid_gap ? gap / std::max(1.0, std::abs(primal))
                            : std::numeric_limits<double>::infinity();
      }
      const bool gap_ok = !check_gap || rel_gap <= tol_z;
      if (kkt < best_kkt) {
        best_kkt = kkt; best_beta = beta; best_z = z; best_cert = cert; no_improve = 0;
      } else {
        ++no_improve;
      }
      if (kkt < tol_z && gap_ok) {
        // Return the iterate whose KKT and direct suboptimality certificates
        // were both checked, even if an earlier iterate had a marginally
        // smaller normalized KKT residual.
        best_kkt = kkt; best_beta = beta; best_z = z; best_cert = cert;
        break;
      }
      if (no_improve >= 30 && !(check_gap && kkt < tol_z && !gap_ok)) break;
      // Raise sigma when complementarity (the split residual) lags stationarity.
      if (cert.complementarity > 10.0 * cert.stationarity) sigma = std::min(1e8, 5.0 * sigma);
      else if (cert.stationarity > 10.0 * cert.complementarity) sigma = std::max(1e-2, sigma / 5.0);
    }
    out.push_back({best_beta, best_z, best_kkt, std::min(k, max_outer), best_cert.stationarity,
                   best_cert.complementarity, best_cert.feasibility});
    beta = best_beta; z = best_z;
    if (sigma_io) *sigma_io = sigma;
  }
  return out;
}
#endif

// -------- path head for rank-deficient D ------------------------------------
// lambda_max = min { max_g ||z_g||/w_g : D'z = c } for a head gradient c
// orthogonal to null(D). For TV(beta) = sum_g w_g ||(D beta)_g|| and any beta
// with TV(beta) > 0, R(beta) = c'beta / TV(beta) <= lambda_max: with z* a
// certificate at lambda_max, c'beta = z*'D beta <= lambda_max TV(beta). Let
// beta(lam) solve the denoising problem min 1/2||beta||^2 - c'beta + lam TV(beta).
// Its optimality condition and the homogeneity of TV give
// c'beta = ||beta||^2 + lam TV(beta), so for lam < lambda_max (beta != 0)
//   R(beta(lam)) = lam + ||beta||^2 / TV(beta) > lam,
// and lam <- R(beta(lam)) increases monotonically to lambda_max. With
// F(lam) = 1/2 ||beta(lam)||^2 (convex, F' = -TV(beta)), the update is twice
// the Newton step for F = 0, which is exact when F is locally quadratic in
// lambda_max - lam (as it is near the head), so a few warm-started solves
// replace a bisection of feasibility solves. Every R(beta) is a certified lower
// bound whatever the solve accuracy, so the largest one is returned.
inline double groupfused_lambda_max_ratio(const VectorXd& c,
    const Eigen::SparseMatrix<double>& D, const VectorXi& dgroups,
    const VectorXd& w, double lam0, double tol, int max_iter = 50) {
  const int p = (int)D.cols(), m = (int)D.rows();
  GfGroups G = gf_make_groups(dgroups, w);
  const Eigen::SparseMatrix<double> Dt = D.transpose();
  const MatrixXd Adummy = MatrixXd::Zero(1, 1);
  auto tv = [&](const VectorXd& be) {
    const VectorXd Db = D * be;
    double t = 0.0;
    for (int g = 0; g < G.ng; ++g) {
      double s2 = 0.0;
      for (int i : G.groups[g]) s2 += Db(i) * Db(i);
      t += G.w(g) * std::sqrt(s2);
    }
    return t;
  };
  const double cscale = c.lpNorm<1>();
  double lam = lam0, best = lam0;
  VectorXd x = VectorXd::Zero(p), z2 = VectorXd::Zero(m);
  // D is rank deficient here, so the solves take the coefficient-space route
  // (the path's denoising route) unless it is switched off or too costly.
  GfBetaBlocks B;
  const int beta_sw = gf_beta_switch();
  bool use_beta = beta_sw != 0;
  if (use_beta) {
    B = gf_beta_blocks(Dt, G);
    use_beta = B.work <= 4e6;
  }
  for (int it = 0; it < max_iter; ++it) {
    GroupfusedResult r = use_beta
        ? ssnal_groupfused_beta_path(Adummy, c, D, Dt, G, B, VectorXd::Constant(1, lam), tol,
                                     300, 50, true, &x, &z2)[0]
        : ssnal_groupfused_one_zform(Adummy, c, D, G, lam, x, z2, 1.0, tol,
                                     300, 100, nullptr, &Dt, true);
    const double T = tv(r.beta);
    if (!(T > 1e-14 * (1.0 + cscale))) break;     // beta = 0: lam >= lambda_max
    const double R = c.dot(r.beta) / T;
    if (!(R > lam * (1.0 + 1e-10))) break;        // no further certified increase
    best = std::max(best, R);
    const bool done = (R - lam) <= 1e-8 * R;
    lam = R; x = r.beta; z2 = r.z2;
    if (done) break;
  }
  return best;
}

// -------- full path over lambda (descending), warm x,z2 ---------------------
std::vector<GroupfusedResult> ssnal_groupfused_path(
    const MatrixXd& A, const VectorXd& b,
    const Eigen::SparseMatrix<double>& D,
    const VectorXi& dgroups, const VectorXd& w,
    const VectorXd& lambda,
    double sigma0, double tol, int max_outer, int max_inner,
    bool is_identity = false,                       // A = I (denoising): mode 1
    const Eigen::SparseMatrix<double>* Xsparse = nullptr,   // sparse X: mode 2
    bool rank_deficient = false,                    // rank(D) < nrow(D): beta-form route
    const VectorXd* obs_w = nullptr,                // denoising weights (A = I only)
    bool diagonal_bound = false,                   // sparse-mode damping upper bound
    bool strict_inner = false,                     // force tight z-form inner tolerance
    const VectorXd* x0 = nullptr,                  // warm start of the first solve
    const VectorXd* z0 = nullptr);
#ifdef SPARSENAL_DEFINE_GROUPFUSED
std::vector<GroupfusedResult> ssnal_groupfused_path(
    const MatrixXd& A, const VectorXd& b,
    const Eigen::SparseMatrix<double>& D,
    const VectorXi& dgroups, const VectorXd& w,
    const VectorXd& lambda,
    double sigma0, double tol, int max_outer, int max_inner,
    bool is_identity,                       // A = I (denoising): mode 1
    const Eigen::SparseMatrix<double>* Xsparse,   // sparse X: mode 2
    bool rank_deficient,                    // rank(D) < nrow(D): beta-form route
    const VectorXd* obs_w,                // denoising weights (A = I only)
    bool diagonal_bound,                   // sparse-mode damping upper bound
    bool strict_inner,                     // force tight z-form inner tolerance
    const VectorXd* x0,                  // warm start of the first solve
    const VectorXd* z0) {

  // The sparse-design R path passes a 1 x 1 dummy `A`; the real dimensions live
  // in `Xsparse`.  Derive p/n from the active design representation, just as the
  // generalized-lasso engine does, or sparse fits are incorrectly initialized
  // as one-parameter/one-observation problems.
  const int p = (is_identity || Xsparse != nullptr)
                    ? (int)D.cols()
                    : (int)A.cols();
  const int m = (int)D.rows();
  const int n = is_identity
                    ? p
                    : (Xsparse != nullptr ? (int)Xsparse->rows()
                                          : (int)A.rows());
  GfGroups G = gf_make_groups(dgroups, w);
  const Eigen::SparseMatrix<double> Dt = D.transpose();

  std::vector<GroupfusedResult> out;
  out.reserve(lambda.size());
  VectorXd x = VectorXd::Zero(p), z2 = VectorXd::Zero(m);
  if (x0 && x0->size() == p && x0->allFinite()) x = *x0;
  if (z0 && z0->size() == m && z0->allFinite()) z2 = *z0;

  // ---- coefficient-space ALM: denoising and wide dense fits when D is rank
  // deficient (graphs with cycles), where the z-form and y-form crawl through
  // active-set changes. Full-row-rank D (chains, trees) keeps the dual forms,
  // whose outer rate does not depend on the smallest eigenvalue of D D'.
  // The block work cap keeps the per-step assembly (and the dense p x p Newton
  // matrix of the wide case, at most 72 MB) bounded.
  const int beta_sw = gf_beta_switch();
  const bool beta_shape = is_identity || (Xsparse == nullptr && n < p && p <= 3000);
  if (beta_shape && (beta_sw == 1 || (beta_sw == -1 && rank_deficient))) {
    GfBetaBlocks B = gf_beta_blocks(Dt, G);
    if (B.work <= 4e6) {
      std::vector<GroupfusedResult> res = ssnal_groupfused_beta_path(
          A, b, D, Dt, G, B, lambda, tol, max_outer, std::min(max_inner, 50), is_identity,
          nullptr, nullptr, nullptr, obs_w);
      // The coefficient-space ALM returns its best iterate when it stalls (on
      // grids with grouped signals, residuals up to 7e-4 at a few lambdas).
      // For denoising such a point is re-solved by the z-form from that
      // iterate and the more stationary point kept.
      if (is_identity)
        for (int j = 0; j < (int)res.size(); ++j) {
          if (!(res[j].kkt > tol)) continue;
          DiagnosticPoint diagnostic_point(j);
          GroupfusedResult r = ssnal_groupfused_one_zform(
              A, b, D, G, lambda(j), res[j].beta, res[j].z2, sigma0, tol, max_outer, max_inner,
              nullptr, &Dt, /*is_identity=*/true, nullptr, nullptr, obs_w, false, strict_inner);
          if (r.kkt < res[j].kkt) res[j] = r;
        }
      return res;
    }
  }

  // ---- DENOISING (mode 1, A = I): sparse-free-set z-form, NO XtX ------------
  if (is_identity) {
    for (int j = 0; j < lambda.size(); ++j) {
      DiagnosticPoint diagnostic_point(j);
      GroupfusedResult r = ssnal_groupfused_one_zform(
          A, b, D, G, lambda(j), x, z2, sigma0, tol, max_outer, max_inner,
          nullptr, &Dt, /*is_identity=*/true, nullptr, nullptr, obs_w, false, strict_inner);
      out.push_back(r);
      x = r.beta; z2 = r.z2;
    }
    return out;
  }

  // ---- SPARSE DESIGN (mode 2): sparse XtX, sparse-free-set saddle z-form ----
  if (Xsparse != nullptr) {
    Eigen::SparseMatrix<double> XtXs = pruned_product(Xsparse->transpose(), *Xsparse);
    XtXs.makeCompressed();
    // Fill-check: a sparse X whose Gram XtX is dense (e.g. a shared dense column)
    // gains nothing from the sparse saddle and pays the LDLT overhead. When the
    // Gram fill exceeds 25% of p^2, densify XtX and take the EXACT dense z-form
    // (mode 3) path instead — bit-identical to a dense fit.
    const double fill = (double)XtXs.nonZeros();
    // A tall design with a selection D (rows each selecting one coefficient,
    // as from overlap_group_matrix()) takes the dense Gram as well: the
    // selection-row reduction then solves each Newton system in at most p
    // coefficient directions, while the sparse free-set saddle solves over
    // the rows of D (140 s against 9.6 s on a 50000 x 1000 design
    // with 1990 rows). p <= 3000 bounds the dense Gram at 72 MB, the cap of
    // the coefficient-space route. SSNAL_GF_SELECTION_NEWTON=0 keeps the
    // sparse saddle.
    // A rejected selection step falls back to the dense free-set solve over the
    // rows of D, with a p x nf and an nf x nf matrix (nf <= m), which a sparse
    // design never formed before. The routing is therefore taken only when
    // 8 (m^2 + p m) bytes are at most 128 MB, about twice the 72 MB Gram cap;
    // larger m keeps the sparse saddle.
    const double dm = (double)m;
    const bool selection_dense = n >= p && p <= 3000 &&
        8.0 * (dm * dm + (double)p * dm) <= 128.0 * 1024.0 * 1024.0 &&
        gf_selection_enabled() && !gf_selection_map(D).empty();
    if (fill <= 0.25 * (double)p * (double)p && !selection_dense) {
      const VectorXd Xtb = Xsparse->transpose() * b;   // X^T b (dense A is dummy)
      for (int j = 0; j < lambda.size(); ++j) {
        DiagnosticPoint diagnostic_point(j);
        GroupfusedResult r = ssnal_groupfused_one_zform(
            A, b, D, G, lambda(j), x, z2, sigma0, tol, max_outer, max_inner,
            nullptr, &Dt, /*is_identity=*/false, &XtXs, &Xtb, nullptr, diagonal_bound, strict_inner);
        out.push_back(r);
        x = r.beta; z2 = r.z2;
      }
      return out;
    }
    // Dense fallback. Tall: the dense z-form on the coefficient Gram taken
    // from the sparse product above, without an n x p dense copy of X; the
    // KKT residual is evaluated from the CSC design. Wide: densify X and take
    // the standard dense shape dispatch.
    if (fill > 0.25 * (double)p * (double)p) diag_dense_fallback();   // not the selection route
    if (n >= p) {
      MatrixXd XtX = MatrixXd(XtXs);
      XtX.triangularView<Eigen::StrictlyUpper>() = XtX.transpose();
      { Eigen::SparseMatrix<double> release; XtXs.swap(release); }
      const VectorXd Xtb = Xsparse->transpose() * b;
      const MatrixXd dummy = MatrixXd::Zero(1, 1);
      GfH0Cache h0cache(&XtX, sigma0);
      GfH0Cache* h0c = chol_carry_enabled() ? &h0cache : nullptr;
      for (int j = 0; j < lambda.size(); ++j) {
        DiagnosticPoint diagnostic_point(j);
        GroupfusedResult r = ssnal_groupfused_one_zform(
            dummy, b, D, G, lambda(j), x, z2, sigma0, tol, max_outer, max_inner,
            &XtX, &Dt, false, nullptr, &Xtb, nullptr, false, strict_inner, Xsparse,
            /*allow_selection=*/true, h0c);
        out.push_back(r);
        x = r.beta; z2 = r.z2;
      }
      return out;
    }
    MatrixXd Ad = MatrixXd(*Xsparse);
    return ssnal_groupfused_path(Ad, b, D, dgroups, w, lambda, sigma0, tol,
                                 max_outer, max_inner, false, nullptr, rank_deficient,
                                 nullptr, false, strict_inner);
  }

  // SHAPE DISPATCH (auto by shape). n >= p (TALL): the z-form (dual-on-D) with a
  // p x p Cholesky H0 = X^T X + (1/sigma) I — well-conditioned, reaches the
  // tightened tol_z = min(tol, 1e-8) KKT on the deep small-lambda tail. n < p
  // (WIDE): y-form (dual-on-y, n x n top block).
  const bool use_zform = (n >= p);

  if (use_zform) {
    // TALL z-form: hoist X^T X (p x p) once; warm BOTH x and z2 across lambda
    // (the z-form stop is KKT-only and the dual z2 is box/ball-clamped per call,
    // so a warm dual is safe — mirrors the genlasso z-form path).
    MatrixXd XtX = A.transpose() * A;
    const VectorXd Xtb = A.transpose() * b;
    GfH0Cache h0cache(&XtX, sigma0);
    GfH0Cache* h0c = chol_carry_enabled() ? &h0cache : nullptr;
    for (int j = 0; j < lambda.size(); ++j) {
      DiagnosticPoint diagnostic_point(j);
      GroupfusedResult r = ssnal_groupfused_one_zform(
          A, b, D, G, lambda(j), x, z2, sigma0, tol, max_outer, max_inner,
          &XtX, &Dt, false, nullptr, &Xtb, nullptr, false, strict_inner,
          nullptr, /*allow_selection=*/true, h0c);
      out.push_back(r);
      x = r.beta; z2 = r.z2;
    }
    return out;
  }

  // WIDE y-form (unchanged).
  MatrixXd AAt;
  const MatrixXd* AAtp = nullptr;
  if (n <= GROUPFUSED_AAT_HOIST_NMAX) { AAt.noalias() = A * A.transpose(); AAtp = &AAt; }
  for (int j = 0; j < lambda.size(); ++j) {
    DiagnosticPoint diagnostic_point(j);
    GroupfusedResult r = ssnal_groupfused_one(
        A, b, D, G, lambda(j), x, z2, sigma0, tol, max_outer, max_inner,
        AAtp, &Dt);
    out.push_back(r);
    // Warm-start the PRIMAL x across lambda; RE-ZERO the dual z2 each solve. A
    // warm z2 tied to a larger lambda's (wider) ball, clamped into the current
    // (smaller) ball, starts (and often stays) saturated on the wrong blocks and
    // sends the y-form inner solve astray on the small-lambda tail (cold z2 per
    // lambda converges every lambda; warm z2 does not). This mirrors the SGL /
    // genlasso-wide engines, which re-zero the dual per call and carry only the
    // primal across lambda.
    x = r.beta; z2 = VectorXd::Zero(m);
  }
  return out;
}
#endif

} // namespace sparsenal
#endif
