#ifndef SPARSENAL_NCG_LOCAL_GAP_H
#define SPARSENAL_NCG_LOCAL_GAP_H
// Local-gap certificate of the MCP penalties in C++ (genMCP, Gaussian and GLM;
// group fused MCP): the per-point evaluation `point_gap` of .ncg_certify
// (R/nonconvex-gen-gap.R), which states the bounds and their proofs. The
// refinement of points that fail stays in R. This file evaluates the same
// bounds in the same order:
//   denoising: the bound (1) of .ncg_dn_bound;
//   Gaussian regression: construction (A) of .genlasso_gap_point on the
//     majorant's operator (R/genlasso-gap.R);
//   GLM: the refit bound of .genlasso_glm_gap.
// A point whose bound certifies (or, for GLMs without the Lagrangian dual
// point, any finite bound) is returned with status 0. Every other case
// returns status 1, and the R evaluation, which goes on to constructions (C)
// and (B) and to the branches not ported here (null bases other than graph
// components, row-space solvers other than the graph Laplacian), decides the
// point. So a status 0 value is the value the R evaluation would return, up
// to rounding.
//
// Linear algebra that differs from R's (same quantities, other algorithms):
// * Projection onto range(A N), N the component indicators of null(D_S): R
//   factors R_x N (R_x the QR factor of x) or A N by LINPACK QR; here the
//   k x k matrix N'(x'x)N is factored by Cholesky (x'x formed once per path,
//   N'(x'x)N by aggregation), the coefficients refined until the computed
//   null(D_S) part of A'(r - q) stops falling. The column rank decisions of
//   LINPACK (tol 1e-7 here, 1e-10 for the GLM refit directions [1, A N]) are
//   reproduced from the Cholesky diagonal, which is the residual norm of each
//   column after the earlier ones: a ratio above 1e-6 of the column norm
//   keeps every column (LINPACK would too); anything closer to the
//   threshold returns status 1.
// * Row-space solves of D_S (graph incidence rows): the restricted Laplacian
//   (D_S'D_S)[keep, keep] by a sparse Cholesky (Eigen, AMD), the branch of
//   .genlasso_row_space_solver for graphs. R reaches the sparse QR of D_S'
//   first when D_S has independent rows; both give the minimum-norm solution
//   of D_S'z = r on row(D_S).
// * GLM refit coefficients: the refit's accumulated step instead of a QR
//   least-squares fit of the change of eta.
// Where the bound is at rounding level the two evaluations can differ by
// more than rounding: the GLM Fenchel-Young term falls back to (1 - s) L when
// its computed value is negative (glm_gap_fenchel_young), and with s within
// 1e-9 of 1 a last-digit change of s flips that branch (6e-10 against
// 1.2e-11 relative gap at one point of a knn binomial path, tol 1e-6).
#include "sparsenal_types.h"
#include "null_basis.h"
#include "glm_gap_refit.h"
#include <Eigen/SparseCholesky>
#include <Eigen/OrderingMethods>
#include <cmath>
#include <deque>
#include <limits>
#include <memory>
#include <vector>

namespace sparsenal {

using NcgSp = Eigen::SparseMatrix<double>;

// Projection onto null(D) for a basis of component indicators (each column a
// 0/1 indicator, the columns disjoint and covering every coordinate), the
// structured null basis of null_basis.h.
struct NcgComponents {
  bool ok = false;
  int k = 0;
  std::vector<int> comp;      // coordinate -> component
  VectorXd size;              // coordinates per component
  bool from_basis(const NcgSp& N) {
    const int p = N.rows(); k = N.cols();
    comp.assign(p, -1); size = VectorXd::Zero(k);
    for (int c = 0; c < k; ++c)
      for (NcgSp::InnerIterator it(N, c); it; ++it) {
        if (it.value() != 1.0 || comp[it.row()] >= 0) return ok = false;
        comp[it.row()] = c; size(c) += 1.0;
      }
    for (int j = 0; j < p; ++j) if (comp[j] < 0) return ok = false;
    return ok = true;
  }
  VectorXd Nt(const VectorXd& v) const {               // N'v
    VectorXd out = VectorXd::Zero(k);
    for (int j = 0; j < (int)comp.size(); ++j) out(comp[j]) += v(j);
    return out;
  }
  VectorXd expand(const VectorXd& c) const {           // N c
    VectorXd out((int)comp.size());
    for (int j = 0; j < (int)comp.size(); ++j) out(j) = c(comp[j]);
    return out;
  }
  VectorXd null_part(const VectorXd& v) const {        // N (N'N)^{-1} N'v
    if (k == 0) return VectorXd::Zero(v.size());
    VectorXd m = Nt(v);
    for (int c = 0; c < k; ++c) m(c) /= size(c);
    return expand(m);
  }
};

// Row-space solver of a graph incidence operator Ds (rows c (e_i - e_j)):
// .genlasso_row_space_solver's graph branch. solve(r) returns z = Ds w with
// (Ds'Ds)[keep, keep] w_keep = (r - null part)[keep], keep every coordinate
// but the first of its component.
struct NcgGraphSolver {
  int state = 0;              // 0 not built, 1 ready, 2 zeros (nothing kept), -1 unavailable
  std::vector<int> keep;
  std::unique_ptr<Eigen::SimplicialLLT<NcgSp, Eigen::Lower, Eigen::AMDOrdering<int>>> llt;
  void build(const NcgSp& Ds, const NcgComponents& C) {
    state = -1;
    const int p = Ds.cols(), m = Ds.rows();
    if (!C.ok || C.k == 0) return;
    // graph incidence check, exact as .graph_incidence
    {
      Eigen::SparseMatrix<double, Eigen::RowMajor> R = Ds;
      for (int i = 0; i < m; ++i) {
        int cnt = 0; double a = 0.0, b = 0.0;
        for (Eigen::SparseMatrix<double, Eigen::RowMajor>::InnerIterator it(R, i); it; ++it) {
          if (it.value() == 0.0) continue;
          if (cnt == 0) a = it.value(); else b = it.value();
          ++cnt;
        }
        if (cnt != 0 && cnt != 2) return;
        if (cnt == 2 && a != -b) return;
      }
    }
    std::vector<char> seen(C.k, 0);
    keep.clear();
    for (int j = 0; j < p; ++j) { if (seen[C.comp[j]]) keep.push_back(j); else seen[C.comp[j]] = 1; }
    if (keep.empty()) { state = 2; return; }
    const NcgSp DtD = pruned_product(NcgSp(Ds.transpose()), Ds);
    std::vector<int> pos(p, -1);
    for (int a = 0; a < (int)keep.size(); ++a) pos[keep[a]] = a;
    std::vector<Eigen::Triplet<double>> tr;
    for (int c = 0; c < DtD.outerSize(); ++c) {
      if (pos[c] < 0) continue;
      for (NcgSp::InnerIterator it(DtD, c); it; ++it)
        if (pos[it.row()] >= 0) tr.emplace_back(pos[it.row()], pos[c], it.value());
    }
    const int q = (int)keep.size();
    NcgSp L(q, q); L.setFromTriplets(tr.begin(), tr.end()); L.makeCompressed();
    const double cap = 30.0 * ((double)Ds.nonZeros() + p);
    if (!(chol_fill_estimate(L, cap) <= cap)) return;     // R: Jacobi CG (not ported)
    llt.reset(new Eigen::SimplicialLLT<NcgSp, Eigen::Lower, Eigen::AMDOrdering<int>>());
    llt->compute(L);
    if (llt->info() != Eigen::Success) { llt.reset(); return; }
    state = 1;
  }
  // false: no solve (R: NULL); z empty means the caller treats it as failed.
  bool solve(const NcgSp& Ds, const NcgComponents& C, const VectorXd& r, VectorXd& z) const {
    if (state == 2) { z = VectorXd::Zero(Ds.rows()); return true; }
    if (state != 1) return false;
    const VectorXd rr = r - C.null_part(r);
    VectorXd rk((int)keep.size());
    for (int a = 0; a < (int)keep.size(); ++a) rk(a) = rr(keep[a]);
    const VectorXd wk = llt->solve(rk);
    if (llt->info() != Eigen::Success || !wk.allFinite()) return false;
    VectorXd w = VectorXd::Zero(Ds.cols());
    for (int a = 0; a < (int)keep.size(); ++a) w(keep[a]) = wk(a);
    z = Ds * w;
    return z.allFinite();
  }
};

// The operator of one bound: D (the majorant's rows: diag(sc) D_S for single
// rows, D_S with group radii for groups), its null space and row-space
// solver, and the rounding scales (R/genlasso-gap.R, .gl_operator_setup).
struct NcgOp {
  NcgSp D, Dt;                // rows of the bound's operator
  bool grp = false;
  std::vector<int> gidS;      // group (0-based within S) of each row
  VectorXd rad;               // group radii lam w_g (groups)
  int ngS = 0;
  double Dcap = 0.0, kD = 0.0;
  const NcgComponents* C = nullptr;
  // row-space solve: single rows use the solver of D_S and divide by sc
  const NcgGraphSolver* solver = nullptr;
  const NcgSp* Dsolve = nullptr;
  VectorXd sc;                // empty: no division
  bool solver_needed_missing = false;
  void finish() {
    Dt = D.transpose();
    Dcap = 0.0; kD = 0.0;
    for (int c = 0; c < D.outerSize(); ++c) {
      double s = 0.0; int nz = 0;
      for (NcgSp::InnerIterator it(D, c); it; ++it) { s += std::abs(it.value()); ++nz; }
      Dcap = std::max(Dcap, s); kD = std::max(kD, (double)nz);
    }
  }
  VectorXd gnorm(const VectorXd& u) const {
    VectorXd out = VectorXd::Zero(ngS);
    for (int i = 0; i < (int)gidS.size(); ++i) out(gidS[i]) += u(i) * u(i);
    return out.cwiseSqrt();
  }
  VectorXd proj2(const VectorXd& z, double lam) const {
    if (!grp) return z.cwiseMax(-lam).cwiseMin(lam);
    const VectorXd nr = gnorm(z);
    VectorXd out = z;
    for (int i = 0; i < (int)gidS.size(); ++i) {
      const int g = gidS[i];
      const double s = nr(g) > rad(g) ? (nr(g) > 0 ? rad(g) / nr(g) : 1.0) : 1.0;
      out(i) *= s;
    }
    return out;
  }
  double ratio2(const VectorXd& z, double lam) const {
    if (!grp) return (z.size() ? z.cwiseAbs().maxCoeff() : 0.0) / lam;
    const VectorXd nr = gnorm(z);
    double r = 0.0;
    for (int g = 0; g < ngS; ++g) r = std::max(r, nr(g) > 0 ? nr(g) / rad(g) : 0.0);
    return r;
  }
  double pen2(const VectorXd& Db, double lam) const {
    if (!grp) return lam * Db.cwiseAbs().sum();
    const VectorXd nr = gnorm(Db);
    return nr.dot(rad);
  }
  double lin2(const VectorXd& z, const VectorXd& Db, double lam, double s) const {
    double out = 0.0;
    if (!grp) {
      for (int i = 0; i < Db.size(); ++i) out += std::max(0.0, lam * std::abs(Db(i)) - s * z(i) * Db(i));
      return out;
    }
    const VectorXd nr = gnorm(Db);
    VectorXd ip = VectorXd::Zero(ngS);
    for (int i = 0; i < (int)gidS.size(); ++i) ip(gidS[i]) += z(i) * Db(i);
    for (int g = 0; g < ngS; ++g) out += std::max(0.0, rad(g) * nr(g) - s * ip(g));
    return out;
  }
  bool solve(const VectorXd& r, VectorXd& z) const {
    if (!solver || !solver->solve(*Dsolve, *C, r, z)) return false;
    if (sc.size()) z = z.cwiseQuotient(sc);
    return z.allFinite();
  }
};

struct NcgPattern {
  std::vector<int> S;
  NcgSp DS;
  std::vector<int> rows;
  bool comp_ok = false;
  NcgComponents C;
  // Gaussian: Cholesky of N'(x'x)N and the rank verdict
  bool gram_ok = false;
  Eigen::LLT<MatrixXd> gll;
  NcgGraphSolver solver;
};

struct NcgGapResult {
  int status = 0;             // 0 value final; 1 the R evaluation decides
  double rel = std::numeric_limits<double>::infinity();
  double bound = std::numeric_limits<double>::infinity();
  double F = std::numeric_limits<double>::infinity();
  double loss = std::numeric_limits<double>::infinity();
  VectorXd xi;                // denoising: the projected hint
};

struct NcgGapContext {
  int route = 0;              // 0 denoise, 1 gauss, 2 glm
  int p = 0, m = 0, n = 0, G = 0;
  bool single = true;
  Eigen::VectorXi gid;               // 0-based group of each row of D
  VectorXd gw;
  double gamma = 3.0, c = 1.0;
  NcgSp D;
  VectorXd y, wo;
  // The design, mapped onto the R matrix that `xr` keeps alive (no copy).
  Rcpp::NumericMatrix xr;
  Eigen::Map<const MatrixXd> x{nullptr, 0, 0};
  // x'x, formed only for tall designs of moderate p (ncg_gram_cap); otherwise
  // the Gram matrices of A N and [1, A N] are formed from A N itself, as R does.
  bool use_gram = false;
  static constexpr double ncg_gram_bytes = 1.28e8;   // cap per matrix for x'x and each k x k Gram (see gram_admissible)
  MatrixXd XtX;
  VectorXd xt1;               // x'1 (GLM, with use_gram)
  double Acol1 = 0.0;
  // GLM
  int code = 0; fglm::FamilyParams params; VectorXd pw, off; bool B_ok = false;
  std::deque<std::shared_ptr<NcgPattern>> cache;   // last four patterns (as .ncg_reg_pattern)

  static double amax(const VectorXd& v) { return v.size() ? v.cwiseAbs().maxCoeff() : 0.0; }

  VectorXd gnorm_all(const VectorXd& u) const {
    if (single) return u.cwiseAbs();
    VectorXd out = VectorXd::Zero(G);
    for (int i = 0; i < m; ++i) out(gid(i)) += u(i) * u(i);
    return out.cwiseSqrt();
  }
  double penalty(const VectorXd& t, double lam) const {
    double v = 0.0;
    for (int g = 0; g < G; ++g) {
      const double mu = lam * gw(g);
      v += t(g) <= gamma * mu / c ? mu * t(g) - c * t(g) * t(g) / (2.0 * gamma)
                                  : gamma * mu * mu / (2.0 * c);
    }
    return v;
  }
  VectorXd majorant(const VectorXd& t0, double lam) const {
    VectorXd r(G);
    for (int g = 0; g < G; ++g) r(g) = std::max(0.0, lam * gw(g) - c * t0(g) / gamma);
    return r;
  }

  // Pattern of the groups with r > 0 (cached; Gaussian also its Gram factor).
  std::shared_ptr<NcgPattern> pattern(const std::vector<int>& S) {
    for (auto& pt : cache) if (pt->S == S) return pt;
    auto pt = std::make_shared<NcgPattern>();
    pt->S = S;
    std::vector<char> inS(G, 0);
    for (int g : S) inS[g] = 1;
    for (int i = 0; i < m; ++i) if (inS[gid(i)]) pt->rows.push_back(i);
    pt->DS = select_rows(pt->rows);
    if (route == 1) {
      const NcgSp N = pt->DS.rows() == 0 ? identity_basis() : null_basis(pt->DS, 0);
      pt->comp_ok = verified(pt->DS, N) && pt->C.from_basis(N);
      if (pt->comp_ok) gram_factor(*pt);
    }
    cache.push_front(pt);
    if (cache.size() > 4) cache.pop_back();
    return pt;
  }
  NcgSp identity_basis() const {
    NcgSp I(p, p); I.setIdentity(); return I;
  }
  // .sparse_null_basis's check: the columns lie in null(Ds).
  static bool verified(const NcgSp& Ds, const NcgSp& N) {
    if (N.cols() == 0 || Ds.rows() == 0) return true;
    double dmax = 1.0;
    for (int c = 0; c < Ds.outerSize(); ++c)
      for (NcgSp::InnerIterator it(Ds, c); it; ++it) dmax = std::max(dmax, std::abs(it.value()));
    const NcgSp DN = Ds * N;
    double mx = 0.0;
    for (int c = 0; c < DN.outerSize(); ++c)
      for (NcgSp::InnerIterator it(DN, c); it; ++it) mx = std::max(mx, std::abs(it.value()));
    return mx <= 1e-7 * dmax;
  }
  NcgSp select_rows(const std::vector<int>& rows) const {
    std::vector<int> pos(m, -1);
    for (int a = 0; a < (int)rows.size(); ++a) pos[rows[a]] = a;
    std::vector<Eigen::Triplet<double>> tr;
    for (int c = 0; c < D.outerSize(); ++c)
      for (NcgSp::InnerIterator it(D, c); it; ++it)
        if (pos[it.row()] >= 0) tr.emplace_back(pos[it.row()], c, it.value());
    NcgSp out((int)rows.size(), p); out.setFromTriplets(tr.begin(), tr.end()); out.makeCompressed();
    return out;
  }
  // A N (n x k) by aggregating the columns of x over the components.
  MatrixXd xN(const NcgComponents& C) const {
    MatrixXd out = MatrixXd::Zero(n, C.k);
    for (int j = 0; j < p; ++j) out.col(C.comp[j]) += x.col(j);
    return out;
  }
  // N'(x'x)N: by aggregation of x'x when it is formed, otherwise as
  // (A N)'(A N); its Cholesky, and the LINPACK rank verdict.
  MatrixXd NtGN(const NcgComponents& C) const {
    const int k = C.k;
    if (!use_gram) {
      const MatrixXd AN = xN(C);
      MatrixXd H = MatrixXd::Zero(k, k);
      add_gram(H, AN.transpose());
      return MatrixXd(H.selfadjointView<Eigen::Lower>());
    }
    MatrixXd GN = MatrixXd::Zero(p, k);
    for (int j = 0; j < p; ++j) GN.col(C.comp[j]) += XtX.col(j);
    MatrixXd H = MatrixXd::Zero(k, k);
    for (int i = 0; i < p; ++i) H.row(C.comp[i]) += GN.row(i);
    return H;
  }
  // (k >= 1 always: from_basis accepts only bases whose columns cover every
  // coordinate, so the k = 0 case of R, null(D_S) = {0}, returns status 1.)
  // The k x k Gram is not formed when it cannot have full rank (k > n) or
  // would exceed ncg_gram_bytes; the point then returns status 1. The cap is
  // per matrix, not a bound on resident memory: the pattern cache keeps up to
  // four Cholesky factors of this size, and gram_factor holds the Gram and its
  // factor at once, so the worst case is about 4 + 2 times the cap (some
  // 0.75 GB at k near 4000 with n >= k), plus A N or [1, A N] (n x k doubles)
  // as the R evaluation also forms.
  bool gram_admissible(int k) const {
    return k <= n && 8.0 * k * k <= ncg_gram_bytes;
  }
  void gram_factor(NcgPattern& pt) const {
    if (!gram_admissible(pt.C.k)) { pt.gram_ok = false; return; }
    const MatrixXd H = NtGN(pt.C);
    pt.gll.compute(H);
    pt.gram_ok = rank_full(pt.gll, H, 1e-6);
  }
  // The margin: the computed L_jj carries a rounding error of about
  // sqrt(k eps) relative to the column norm, so the 1e-6 threshold keeps a
  // factor 1e4 from LINPACK's 1e-10 / 1e-7 only for k well below 1e4; at
  // larger k a wrong verdict only changes which projection is used, and the
  // rho_ok check still guards the bound (a valid bound or status 1).
  static bool rank_full(const Eigen::LLT<MatrixXd>& llt, const MatrixXd& H, double ratio) {
    if (llt.info() != Eigen::Success) return false;
    const MatrixXd& L = llt.matrixLLT();
    for (int j = 0; j < H.rows(); ++j) {
      const double cn = std::sqrt(H(j, j));
      if (!(cn > 0.0) || !(L(j, j) > ratio * cn) || !std::isfinite(L(j, j))) return false;
    }
    return true;
  }

  double round_scale(const NcgOp& op, const VectorXd& th, const VectorXd& z) const {
    return 2.0 * std::numeric_limits<double>::epsilon() *
        ((double)n * Acol1 * amax(th) + op.kD * op.Dcap * amax(z));
  }
  bool rho_ok(const NcgOp& op, const VectorXd& rho, const VectorXd& th, const VectorXd& z) const {
    const VectorXd rn = op.C->null_part(rho);
    const double sc = round_scale(op, th, z);
    return amax(rn) <= sc && amax(rho - rn) <= sc;
  }
  // .genlasso_gap_complete with th given. `missing` is set when a solve was
  // needed but this file has no solver for the operator.
  VectorXd complete(const NcgOp& op, const VectorXd& v, VectorXd z2, const VectorXd& th, bool& missing) const {
    auto rmax = [&](const VectorXd& rr, const VectorXd& z) {
      return amax(rr - op.C->null_part(rr)) <= round_scale(op, th, z);
    };
    VectorXd rr = v - op.Dt * z2; double res = amax(rr);
    if (rmax(rr, z2) || op.D.rows() == 0) return z2;
    if (!op.solver || op.solver->state < 1) { missing = true; return z2; }
    for (int it = 0; it < 4; ++it) {
      if (rmax(rr, z2)) break;
      VectorXd cu;
      if (!op.solve(rr, cu)) break;
      const VectorXd zn = z2 + cu; const VectorXd rrn = v - op.Dt * zn; const double rn = amax(rrn);
      if (!(rn < res)) break;
      z2 = zn; rr = rrn; res = rn;
    }
    return z2;
  }

  NcgGapResult point(const VectorXd& b, double a, double lam, const VectorXd& z, double tl) {
    NcgGapResult out;
    out.xi = z;
    if (!b.allFinite() || !std::isfinite(a)) return out;
    const VectorXd u = D * b;
    const VectorXd t0 = gnorm_all(u);
    const VectorXd r = majorant(t0, lam);
    double loss;
    VectorXd res;             // y - x b (gauss)
    GlmLassoEval ev;
    if (route == 0) loss = 0.5 * (wo.array() * (y - b).array().square()).sum();
    else if (route == 1) { res = y - x * b; loss = 0.5 * res.squaredNorm(); }
    else {
      ev = glm_eval_at_eta(y, pw, code, params, VectorXd((x * b).array() + a + off.array()));
      loss = ev.valid ? ev.loss * n : std::numeric_limits<double>::infinity();
    }
    const double F = loss + penalty(t0, lam);
    if (!std::isfinite(F)) return out;
    out.F = F; out.loss = loss;
    auto done = [&](double bound) {
      double rel = F > 0 ? bound / F : (bound == 0 ? 0.0 : std::numeric_limits<double>::infinity());
      if (!std::isfinite(rel)) rel = std::numeric_limits<double>::infinity();
      out.rel = rel; out.bound = bound;
      return out;
    };
    if (route == 0) return denoise(b, z, u, t0, r, done);
    double Qc = loss;
    for (int g = 0; g < G; ++g) Qc += r(g) * t0(g);
    const double tolp = tl * F / std::max(Qc, std::numeric_limits<double>::min());
    std::vector<int> S;
    for (int g = 0; g < G; ++g) if (r(g) > 0) S.push_back(g);
    if (S.empty()) { out.status = 1; return out; }
    if (route == 1) return gauss(b, lam, z, r, S, res, tolp, done);
    return glm(b, a, lam, z, r, S, tolp, done);
  }

  template <typename Done>
  NcgGapResult denoise(const VectorXd& b, const VectorXd& zin, const VectorXd& u, const VectorXd& t0,
                       const VectorXd& r, Done& done) {
    VectorXd z = (zin.size() == m && zin.allFinite()) ? zin : VectorXd::Zero(m);
    if (single) z = z.cwiseMax(-r).cwiseMin(r);
    else {
      const VectorXd nz = gnorm_all(z);
      for (int i = 0; i < m; ++i) {
        const int g = gid(i);
        z(i) *= nz(g) > r(g) ? (nz(g) > 0 ? r(g) / nz(g) : 0.0) : 1.0;
      }
    }
    const VectorXd v = D.transpose() * z;
    const VectorXd rr = y - b;
    const double t1 = 0.5 * ((wo.array() * rr.array() - v.array()).square() / wo.array()).sum();
    VectorXd ip;
    if (single) ip = z.cwiseProduct(u);
    else { ip = VectorXd::Zero(G); for (int i = 0; i < m; ++i) ip(gid(i)) += z(i) * u(i); }
    double comp = 0.0;
    for (int g = 0; g < G; ++g) comp += std::max(0.0, r(g) * t0(g) - ip(g));
    double bound = t1 + comp;
    if (!std::isfinite(bound)) bound = std::numeric_limits<double>::infinity();
    NcgGapResult o = done(bound);
    o.xi = z;
    return o;
  }

  // Construction (A) of .genlasso_gap_point on the majorant's operator.
  template <typename Done>
  NcgGapResult gauss(const VectorXd& b, double lam, const VectorXd& zin, const VectorXd& r,
                     const std::vector<int>& S, const VectorXd& res, double tolp, Done& done) {
    NcgGapResult fail; fail.status = 1;
    auto pt = pattern(S);
    if (!pt->comp_ok || !pt->gram_ok) return fail;
    NcgOp op;
    op.C = &pt->C;
    const int ms = (int)pt->rows.size();
    VectorXd hint(ms);
    if (single) {
      op.sc.resize(ms);
      for (int a = 0; a < ms; ++a) op.sc(a) = r(pt->rows[a]) / lam;
      op.D = op.sc.asDiagonal() * pt->DS;
      for (int a = 0; a < ms; ++a) hint(a) = zin(pt->rows[a]) / op.sc(a);
    } else {
      op.D = pt->DS; op.grp = true; op.ngS = (int)S.size();
      std::vector<int> posS(G, -1);
      for (int s = 0; s < (int)S.size(); ++s) posS[S[s]] = s;
      op.gidS.resize(ms); op.rad.resize(op.ngS);
      for (int a = 0; a < ms; ++a) { op.gidS[a] = posS[gid(pt->rows[a])]; hint(a) = zin(pt->rows[a]); }
      for (int s = 0; s < op.ngS; ++s) op.rad(s) = lam * (r(S[s]) / lam);
    }
    op.finish();
    if (pt->solver.state == 0) pt->solver.build(pt->DS, pt->C);
    op.solver = &pt->solver; op.Dsolve = &pt->DS;
    const VectorXd Db = op.D * b;
    const double Fq = 0.5 * res.squaredNorm() + op.pen2(Db, lam);
    if (!std::isfinite(Fq)) return fail;
    VectorXd z2 = (hint.size() == ms && hint.allFinite()) ? hint : VectorXd::Zero(ms);
    z2 = op.proj2(z2, lam);
    // (A): q = projection of r onto range(A N), vA = A'(r - q)
    const int k = pt->C.k;
    VectorXd q = VectorXd::Zero(n), vA = x.transpose() * res;
    if (k > 0) {
      VectorXd cvec = pt->gll.solve(pt->C.Nt(vA));
      auto eval = [&](const VectorXd& cc, VectorXd& qq, VectorXd& vv) {
        qq = x * pt->C.expand(cc); vv = x.transpose() * (res - qq);
        return amax(pt->C.Nt(vv));
      };
      VectorXd qb, vb;
      double gb = eval(cvec, qb, vb);
      for (int it = 0; it < 3 && gb > 0.0; ++it) {
        const VectorXd c2 = cvec + pt->gll.solve(pt->C.Nt(vb));
        VectorXd q2, v2;
        const double g2 = eval(c2, q2, v2);
        if (!(g2 < gb)) break;
        cvec = c2; qb = q2; vb = v2; gb = g2;
      }
      q = qb; vA = vb;
    }
    // .gl_bound_q(st, lam, beta, r, Db, qA, z2, F, vh = vA), gamma = 0
    const VectorXd th = k > 0 ? VectorXd(res - q) : res;
    bool missing = false;
    const VectorXd zc = complete(op, vA, z2, th, missing);
    if (missing) return fail;
    const double mz = op.ratio2(zc, lam);
    const VectorXd rho = vA - op.Dt * zc;
    double bound;
    if (!rho_ok(op, rho, th, zc)) bound = std::numeric_limits<double>::infinity();
    else {
      const double s = mz > 1 ? 1.0 / mz : 1.0;
      const VectorXd dq = k > 0 ? VectorXd((1.0 - s) * res + s * q) : VectorXd((1.0 - s) * res);
      const double charge = s * (rho.cwiseAbs().cwiseProduct(b.cwiseAbs())).sum();
      bound = 0.5 * dq.squaredNorm() + op.lin2(zc, Db, lam, s) + charge;
      if (!std::isfinite(bound)) bound = std::numeric_limits<double>::infinity();
    }
    if (!(bound <= tolp * Fq)) return fail;   // (C) and the rest: R
    return done(bound);
  }

  // The refit bound of .genlasso_glm_gap (gamma = 0) on D_w = diag(r_S / lam) D_S.
  template <typename Done>
  NcgGapResult glm(const VectorXd& b, double a, double lam, const VectorXd& zin, const VectorXd& r,
                   const std::vector<int>& S, double tolp, Done& done) {
    NcgGapResult fail; fail.status = 1;
    std::vector<int> rows;
    std::vector<char> inS(G, 0);
    for (int g : S) inS[g] = 1;
    for (int i = 0; i < m; ++i) if (inS[gid(i)]) rows.push_back(i);
    const int ms = (int)rows.size();
    VectorXd sc(ms), hint(ms);
    for (int s = 0; s < ms; ++s) { sc(s) = r(rows[s]) / lam; hint(s) = zin(rows[s]) / sc(s); }
    NcgOp op;
    op.D = sc.asDiagonal() * select_rows(rows);
    op.finish();
    const NcgSp N = null_basis(op.D, 0);
    NcgComponents C;
    if (!verified(op.D, N) || !C.from_basis(N)) return fail;
    op.C = &C;
    const int k = C.k;
    if (!gram_admissible(k + 1)) return fail;
    // [1, A N]: the rank verdict of LINPACK's qr(Mc, tol = 1e-10)
    MatrixXd Mc(n, k + 1);
    Mc.col(0).setOnes();
    Mc.rightCols(k).setZero();
    for (int j = 0; j < p; ++j) Mc.col(1 + C.comp[j]) += x.col(j);
    {
      MatrixXd H(k + 1, k + 1);
      if (use_gram) {
        H(0, 0) = n;
        H.block(0, 1, 1, k) = C.Nt(xt1).transpose();
        H.block(1, 0, k, 1) = C.Nt(xt1);
        H.block(1, 1, k, k) = NtGN(C);
      } else {
        H.setZero();
        add_gram(H, Mc.transpose());
        H = MatrixXd(H.selfadjointView<Eigen::Lower>());
      }
      Eigen::LLT<MatrixXd> llt(H);
      if (!rank_full(llt, H, 1e-6)) return fail;
    }
    NcgGraphSolver solver;
    const VectorXd Db = op.D * b;
    const double pen = lam * Db.cwiseAbs().sum();
    const VectorXd eta0 = (x * b).array() + a;
    const GlmGapRefit rf = glm_gap_refit(Mc, eta0, y, pw, off, code, params, VectorXd::Zero(k + 1));
    NcgGapResult bad = done(std::numeric_limits<double>::infinity());
    if (!rf.valid || !std::isfinite(rf.loss0)) return bad;
    const double Fq = rf.loss0 + pen;
    if (!rf.score_ok) return bad;
    const double gain = std::max(0.0, rf.loss0 - rf.loss);
    const double a0r = a + rf.delta(0);
    const VectorXd br = b + C.expand(rf.delta.tail(k));
    const VectorXd v = -(x.transpose() * rf.u);
    VectorXd zh = (hint.allFinite() ? hint : VectorXd::Zero(ms));
    zh = zh.cwiseMax(-lam).cwiseMin(lam);
    // .genlasso_gap_complete(stG, v, zh, rf$uscale): the solver is built on D_w
    op.solver = &solver; op.Dsolve = &op.D;
    auto rmax = [&](const VectorXd& rr, const VectorXd& zz) {
      return amax(rr - C.null_part(rr)) <= round_scale(op, rf.uscale, zz);
    };
    VectorXd za = zh;
    {
      VectorXd rr = v - op.Dt * za; double resn = amax(rr);
      if (!(rmax(rr, za) || ms == 0)) {
        solver.build(op.D, C);
        if (solver.state < 1) return fail;
        for (int it = 0; it < 4; ++it) {
          if (rmax(rr, za)) break;
          VectorXd cu;
          if (!op.solve(rr, cu)) break;
          const VectorXd zn = za + cu; const VectorXd rrn = v - op.Dt * zn; const double rn = amax(rrn);
          if (!(rn < resn)) break;
          za = zn; rr = rrn; resn = rn;
        }
      }
    }
    const double mz = amax(za);
    const double s = mz > lam ? lam / mz : 1.0;
    const VectorXd rho = v - op.Dt * za;
    double lin = 0.0;
    for (int i = 0; i < ms; ++i) lin += std::max(0.0, lam * std::abs(Db(i)) - s * za(i) * Db(i));
    const double fy = glm_gap_fenchel_young(rf.eta, y, pw, off, code, params, s);
    const double charge = s * (rho.cwiseAbs().cwiseProduct(br.cwiseAbs())).sum();
    double bound = !rho_ok(op, rho, rf.uscale, za) ? std::numeric_limits<double>::infinity()
        : gain + fy + lin + charge + s * std::abs(a0r * rf.u.sum());
    if (!std::isfinite(bound)) bound = std::numeric_limits<double>::infinity();
    if (!(bound / Fq <= tolp) && B_ok) return fail;   // (B) and the model dual: R
    return done(bound);
  }
};

}  // namespace sparsenal

#endif  // SPARSENAL_NCG_LOCAL_GAP_H
