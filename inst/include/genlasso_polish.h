#pragma once
// Active-set polish for generalized-lasso fits (Gaussian raw and GLM).
//
// Objective (raw scale): F(beta, a0) = loss(eta) + gamma*lam ||beta||_1 + lam ||D beta||_1,
// eta = a0 + A beta + off; Gaussian: loss = 1/2 ||y - A beta||^2, no intercept;
// GLM: loss = 1/2 deviance, unpenalized intercept.
//
// A certified point can satisfy the relative KKT test while its objective is
// still visibly above optimal when D is badly conditioned (second differences):
// stationarity along null(D) then reduces to a few equations that the
// column-scaled residual barely resolves. If the sign pattern of the point is
// right, the optimum minimizes the SMOOTH problem
//     loss(a0 + A beta + off) + c_lin' beta   over  {beta_J0 = 0, D_Z beta = 0},
// where Z are the fused rows, J0 the zero coefficients (gamma > 0 only; see the
// early return below: with gamma > 0 only points the solver left uncertified
// are polished), and
// c_lin = lam D_{Zc}' s + gamma lam t for the signs s = sign(D beta), t =
// sign(beta) off those sets. Zero coefficients are eliminated (free columns
// F = J0c), so beta_F = N c with N an orthonormal basis of null(C),
// C = D_Z[, F], from a Householder QR of C'. This is a small least-squares
// problem (Gaussian) or a small smooth convex problem solved by damped Newton
// (GLM). Duals: z2 = lam s and z1 = gamma lam t off the pattern, z2 on Z by
// least squares C' z2_Z = r_F through the same QR, and z1 on J0 from the
// stationarity equations there. A candidate is kept only if the package's
// original KKT certificate passes at tol and the original objective is lower.
// The pattern is read at four thresholds; the objective decides.
//
// QR of C': for difference operators each column of C' has contiguous,
// nondecreasing support, and a banded Householder QR costs O(p band^2); the
// basis and the duals then cost O(p band) per vector. Other D use Eigen's
// sparse QR with COLAMD ordering (left-looking, roughly quadratic in the
// number of constraints here), capped at 4000 fused rows.
#include "sparsenal_types.h"
#include "families.h"
#include "glm_observed_info.h"     // glm_polish_weights
// The reduced Newton loops below (component levels, reduced coefficients,
// intercept) weight their steps by glm_polish_weights: the observed
// information for the non-canonical links (Fisher scoring with SSNAL_GLM_POLISH_OBSERVED=0 or
// SSNAL_GLM_REFIT_NEWTON=0).
#include "genlasso_certificate.h"   // genlasso_kkt, genlasso_gap_term
#include "sparse_factor.h"
#include "genlasso_graph_pcg.h"     // graph_laplacian_solve
#include "graph_flow.h"             // graph_flow_duals
#include <Eigen/SparseCore>
#include <Eigen/SparseQR>
#include <Eigen/OrderingMethods>
#include <vector>
#include <limits>
#include <cmath>
#include <algorithm>

namespace sparsenal {

// Reduced GLM Newton system [s b'; b G] d = g with s = sum(w),
// b = B'w, G = B'WB, and B the component design. Eliminate the levels
// first so only two solves and a scalar intercept equation are needed.
// Unlike the shifted engine, G can be singular. Check the original system
// and leave the dense pivoted solve available for ill-conditioned faces.
inline bool polish_sparse_intercept(const Eigen::SparseMatrix<double>& G,
    const VectorXd& b, double s, const VectorXd& g, FreeSetFactor& workspace,
    VectorXd& step) {
  const int q = G.cols();
  if (!(s > 0.0)) return false;
  workspace.compute(G);
  auto& ld = workspace.ldlt;
  if (ld.info() != Eigen::Success || !(ld.vectorD().minCoeff() > 0.0)) return false;
  const VectorXd v = ld.solve(b), z = ld.solve(g.tail(q));
  const double denom = s - b.dot(v);
  if (!(denom > 1e-6*s)) return false;
  step(0) = (g(0) - b.dot(z)) / denom;
  step.tail(q) = z - v * step(0);
  if (!step.allFinite()) return false;
  const double limit = 1e-11 * (1.0 + g.lpNorm<Eigen::Infinity>());
  return std::abs(s*step(0) + b.dot(step.tail(q)) - g(0)) <= limit &&
      (G*step.tail(q) + step(0)*b - g.tail(q)).lpNorm<Eigen::Infinity>() <= limit;
}

// Reduced Gaussian normal equations G c = h, G = B'B positive semidefinite
// (q x q). G singular means the loss is flat along null(B) on this face, for
// example a population with fewer rows than columns whose slopes are not fused
// to any other population (an isolated vertex of the fusion graph). The face
// then has many minimizers; when h lies in range(G) the minimum-norm solution
// is one of them, and otherwise the reduced objective is unbounded on the face
// and the candidate fails the certificate. The minimum-norm choice fixes how
// non-identified coefficients are reported (for the isolated population above,
// its intercept and its constant predictor's slope share the level equally); it
// does not change fitted values or the objective, but an unpolished point on the
// same path can split them differently.
//
// Rank test and solve. The decision is made on the Jacobi-equilibrated
// Ge = S G S, S = diag(G)^(-1/2), so it does not depend on the scale of the
// columns of B (a test on G itself treated a full-rank G whose column scales
// differed by 1e8 as singular). Ge has unit diagonal and ||Ge|| <= q; a column
// with zero diagonal is a zero column of B, exactly unidentified.
//   1. LDLT of Ge. When its smallest pivot exceeds kPolishScreen = 1e-8 times
//      the largest, Ge is nonsingular (every pivot of a positive definite
//      matrix is at least its smallest eigenvalue, and rounding moves a pivot
//      by far less than this margin unless the leading block is nearly
//      singular itself), and G is solved by LDLT as before. Cholesky's error
//      does not depend on the column scaling (van der Sluis), so the solve on
//      G is as accurate as one on Ge.
//   2. Otherwise a symmetric eigensolver decides. The pivot is not used for
//      the decision: for an exactly singular Ge the last pivot is a rounding
//      residue amplified by the conditioning of the leading block (measured
//      up to 5e5 eps q), while the smallest eigenvalue stayed below 0.41 eps q
//      lambda_max (exactly singular matrices of size 5 to 200, 40 to 400 per
//      size, half with column scales spread over 1e8; November 2026).
//      Eigenvalues at most kPolishRankTol q lambda_max, kPolishRankTol =
//      8 eps, about 20 times that, are treated as zero. A positive definite
//      Ge under the cut has cond(Ge) > 1 / (8 eps q), where an LDLT solve
//      would also lose all digits of the corresponding component.
//      With no zero eigenvalue G is solved by LDLT. Otherwise c0 = S Ge+ S h
//      is a particular solution, S N0 (with the unit vectors of zero columns)
//      spans null(G), and projecting c0 off null(G) gives the minimum-norm
//      solution of the ORIGINAL system, the choice documented above (with a
//      repeated projection and two residual refinement steps, needed when the
//      column scales differ widely).
// Every candidate is checked by the certificate, so a misjudged face costs a
// polish candidate, not correctness.
constexpr double kPolishScreen = 1e-8;
constexpr double kPolishRankTol = 8.0 * std::numeric_limits<double>::epsilon();
struct PolishReducedSolve {
  bool singular = false; double min_pivot = 0.0, max_pivot = 0.0; int rank = -1;
  double min_eig = NAN, max_eig = NAN;
};
inline bool polish_normal_solve(const MatrixXd& G, const VectorXd& h, VectorXd& c,
                                PolishReducedSolve* info = nullptr) {
  const int q = (int)G.rows();
  PolishReducedSolve st;
  if (q == 0) { c = VectorXd(0); if (info) *info = st; return true; }
  VectorXd sc(q); std::vector<int> zero_cols;
  for (int j = 0; j < q; ++j) {
    const double dj = G(j, j);
    if (dj > 0.0 && std::isfinite(dj)) sc(j) = 1.0 / std::sqrt(dj);
    else { sc(j) = 0.0; zero_cols.push_back(j); }
  }
  const MatrixXd Ge = sc.asDiagonal() * G * sc.asDiagonal();
  auto ldlt_solve = [&]() {
    st.singular = false; st.rank = q; if (info) *info = st;
    Eigen::LDLT<MatrixXd> ld(G);
    if (ld.info() != Eigen::Success) return false;
    c = ld.solve(h);
    return c.allFinite();
  };
  if (zero_cols.empty()) {
    Eigen::LDLT<MatrixXd> lde(Ge);
    if (lde.info() == Eigen::Success) {
      st.min_pivot = lde.vectorD().minCoeff();
      st.max_pivot = lde.vectorD().cwiseAbs().maxCoeff();
      if (st.max_pivot > 0.0 && st.min_pivot > kPolishScreen * st.max_pivot) return ldlt_solve();
    }
  }
  Eigen::SelfAdjointEigenSolver<MatrixXd> es(Ge);
  if (es.info() != Eigen::Success) { if (info) *info = st; return false; }
  const VectorXd& lam = es.eigenvalues();
  const double lmax = lam.cwiseAbs().maxCoeff();
  st.min_eig = lam.minCoeff(); st.max_eig = lmax;
  const double cut = kPolishRankTol * q * lmax;
  std::vector<int> null_idx;
  for (int k = 0; k < q; ++k) if (!(lmax > 0.0 && lam(k) > cut)) null_idx.push_back(k);
  if (null_idx.empty() && zero_cols.empty()) return ldlt_solve();
  st.singular = true; st.rank = q - (int)null_idx.size(); if (info) *info = st;
  // Particular solution S Ge+ S r of G x = r (r in range(G)).
  auto particular = [&](const VectorXd& r) {
    const VectorXd Sr = sc.cwiseProduct(r);
    VectorXd u = VectorXd::Zero(q);
    for (int k = 0; k < q; ++k)
      if (lmax > 0.0 && lam(k) > cut) u += es.eigenvectors().col(k) * (es.eigenvectors().col(k).dot(Sr) / lam(k));
    return VectorXd(sc.cwiseProduct(u));
  };
  const VectorXd c0 = particular(h);
  // Basis of null(G): S times the null eigenvectors of Ge (a zero column maps
  // to zero under S and enters as its unit vector).
  MatrixXd V(q, null_idx.size() + zero_cols.size());
  int col = 0;
  for (int k : null_idx) {
    VectorXd v = sc.cwiseProduct(es.eigenvectors().col(k));
    if (v.squaredNorm() > 0.0) V.col(col++) = v;
  }
  for (int j : zero_cols) { V.col(col).setZero(); V(j, col++) = 1.0; }
  V.conservativeResize(q, col);
  // With badly scaled columns c0 can carry a null-space component far larger
  // than the minimum-norm solution, so the projection cancels; a second
  // projection and two refinement steps on the residual (each correction is
  // projected the same way) bring the residual back to working accuracy. The
  // null space itself is resolved only to about eps divided by the gap
  // between the zero and the smallest nonzero eigenvalue of the equilibrated
  // matrix, which bounds how far c is from exactly minimum-norm (two nearly
  // collinear columns left a null-space part of 1.6e-5). This affects only
  // how unidentified coefficients are split, not the objective, the fitted
  // values or the certificate.
  MatrixXd Q;
  if (col > 0) {
    Eigen::ColPivHouseholderQR<MatrixXd> vq(V);
    const int r = vq.rank();
    if (r > 0) Q = vq.householderQ() * MatrixXd::Identity(q, r);
  }
  auto project = [&](VectorXd x) {
    if (Q.cols() > 0) for (int pass = 0; pass < 2; ++pass) x -= Q * (Q.transpose() * x);
    return x;
  };
  c = project(c0);
  for (int it = 0; it < 2; ++it) c += project(particular(VectorXd(h - G * c)));
  return c.allFinite();
}
// Minimum-norm minimizer of 1/2 ||B c - y||^2 + s'c from a complete orthogonal
// decomposition of B itself (B rank deficient): c = B+ (y - (B+)' s), so that
// B'B c = B'y - s when s lies in range(B'), without forming B'B, whose
// condition number is the square of B's.
inline bool polish_rank_deficient_ls(const MatrixXd& B, const VectorXd& y, const VectorXd& s,
                                     VectorXd& c) {
  Eigen::CompleteOrthogonalDecomposition<MatrixXd> cod(B);
  const MatrixXd Bp = cod.pseudoInverse();             // q x n
  c = Bp * VectorXd(y - Bp.transpose() * s);
  return c.allFinite();
}

struct GenlassoPolishResult {
  VectorXd beta; double a0 = 0.0; double kkt = 0.0; double objective = 0.0;
  bool accepted = false; int reduced_dim = -1;
  VectorXd z;   // [z1; z2] of the accepted point (empty otherwise)
};

// A as dense, sparse, or the identity (signal approximator).
// The dense design is held as a column-major n x p buffer and mapped, so an
// R matrix or an Eigen::Map is used in place without a copy.
struct PolishDesign {
  const double* dense = nullptr;
  const Eigen::SparseMatrix<double>* sparse = nullptr;
  int n = 0, p = 0;
  // Optional A'A and A'y for a tall dense design: the Gaussian reduced solve
  // then costs p^2 q + p q^2 instead of n p q + n q^2 (genlasso_predictor.h).
  const MatrixXd* gram = nullptr;
  const VectorXd* aty = nullptr;
  Eigen::Map<const MatrixXd> dmap() const { return Eigen::Map<const MatrixXd>(dense, n, p); }
  VectorXd times(const VectorXd& b) const {
    if (dense) return dmap() * b;
    if (sparse) return (*sparse) * b;
    return b;
  }
  VectorXd ttimes(const VectorXd& r) const {
    if (dense) return dmap().transpose() * r;
    if (sparse) return sparse->transpose() * r;
    return r;
  }
  MatrixXd times(const MatrixXd& B) const {
    if (dense) return dmap() * B;
    if (sparse) return (*sparse) * B;
    return B;
  }
};

// Householder QR of a pf x r matrix whose column k is supported on rows
// [lo_k, hi_k] with lo, hi nondecreasing. Reflector t uses diagonal row t (the
// t-th independent column) and acts on rows [t, bot_t]; a column whose
// remaining part is negligible is dependent and gets no reflector.
struct BandedQR {
  // Reflectors are stored sparsely, on the rows they actually touch. Column k
  // maps to diagonal row d = rank, which can sit far above its first nonzero
  // row once boundary rows have been skipped; a dense reflector over [d, bot]
  // then stored and scanned the zero gap, costing O(p * boundaries) memory and
  // time on long chains (1.4 GB at p = 40000 for a binomial denoising polish).
  int pf = 0, rank = 0;
  std::vector<int> refl_bot;                     // per reflector: last row
  std::vector<std::vector<std::pair<int,double>>> v;  // per reflector: (row, value)
  std::vector<double> tau;
  std::vector<int> col_refl;                     // per column: reflector index or -1
  std::vector<std::vector<std::pair<int,double>>> R;  // per column: (reflector row, value)
  void compute(const Eigen::SparseMatrix<double>& Ct) {   // Ct: pf x r, column-major
    pf = Ct.rows(); const int r = Ct.cols();
    rank = 0; refl_bot.clear(); v.clear(); tau.clear();
    col_refl.assign(r, -1); R.assign(r, {});
    VectorXd buf = VectorXd::Zero(pf);
    std::vector<char> mark(pf, 0); std::vector<int> nz;   // nonzero rows of buf
    auto touch = [&](int i) { if (!mark[i]) { mark[i] = 1; nz.push_back(i); } };
    int first = 0;                                   // first reflector that can overlap
    for (int k = 0; k < r; ++k) {
      int lo = pf, hi = -1; double cnorm = 0.0;
      for (Eigen::SparseMatrix<double>::InnerIterator it(Ct, k); it; ++it) {
        buf(it.row()) = it.value(); touch((int)it.row());
        lo = std::min(lo, (int)it.row()); hi = std::max(hi, (int)it.row());
        cnorm += it.value() * it.value();
      }
      if (hi < 0) continue;
      cnorm = std::sqrt(cnorm);
      while (first < rank && refl_bot[first] < lo) ++first;
      for (int t = first; t < rank; ++t) {           // apply H_t on its support
        double s = 0.0;
        for (const auto& e : v[t]) s += e.second * buf(e.first);
        s *= tau[t];
        if (s != 0.0) for (const auto& e : v[t]) { buf(e.first) -= s * e.second; touch(e.first); }
      }
      const int d = rank;
      std::sort(nz.begin(), nz.end());
      double xn = 0.0; int bot = -1;
      for (int i : nz) {
        if (i < d) { if (buf(i) != 0.0) R[k].emplace_back(i, buf(i)); }
        else { xn += buf(i) * buf(i); bot = std::max(bot, i); }
      }
      xn = std::sqrt(xn);
      if (bot >= d && xn > 1e-12 * std::max(1.0, cnorm)) {
        // Reflector mapping buf[rows >= d] to beta e_d; support = {d} and the
        // nonzero rows >= d.
        const double alpha = buf(d), beta = alpha >= 0 ? -xn : xn;
        std::vector<std::pair<int,double>> vv;
        vv.emplace_back(d, alpha - beta);
        double vnorm2 = (alpha - beta) * (alpha - beta);
        for (int i : nz) if (i > d && buf(i) != 0.0) { vv.emplace_back(i, buf(i)); vnorm2 += buf(i) * buf(i); }
        refl_bot.push_back(bot); v.push_back(std::move(vv)); tau.push_back(vnorm2 > 0 ? 2.0 / vnorm2 : 0.0);
        R[k].emplace_back(d, beta);
        col_refl[k] = rank; ++rank;
      }
      for (int i : nz) { buf(i) = 0.0; mark[i] = 0; }
      nz.clear();
    }
  }
  void apply_reflector(int t, VectorXd& x) const {
    double s = 0.0;
    for (const auto& e : v[t]) s += e.second * x(e.first);
    s *= tau[t];
    if (s != 0.0) for (const auto& e : v[t]) x(e.first) -= s * e.second;
  }
  void apply_qt(VectorXd& x) const { for (int t = 0; t < rank; ++t) apply_reflector(t, x); }
  void apply_q(VectorXd& x) const { for (int t = rank - 1; t >= 0; --t) apply_reflector(t, x); }
  // Least squares Ct nu = rhs; dependent columns get nu = 0.
  VectorXd solve(const VectorXd& rhs) const {
    VectorXd y = rhs; apply_qt(y);
    const int r = col_refl.size();
    VectorXd nu = VectorXd::Zero(r);
    for (int k = r - 1; k >= 0; --k) {
      const int t = col_refl[k]; if (t < 0) continue;
      double diag = 0.0;
      for (const auto& e : R[k]) if (e.first == t) diag = e.second;
      nu(k) = y(t) / diag;
      for (const auto& e : R[k]) if (e.first < t) y(e.first) -= e.second * nu(k);
    }
    return nu;
  }
};

// code < 0: Gaussian raw objective (no intercept). Otherwise an fglm family code.
GenlassoPolishResult genlasso_polish_one(const PolishDesign& A, const VectorXd& y,
    const VectorXd& pw, const VectorXd& off, int code, const fglm::FamilyParams& params,
    const Eigen::SparseMatrix<double>& D, double gamma, double lam,
    const VectorXd& beta0, double a00, double tol, std::size_t max_basis_entries = 25000000,
    const VectorXd* beta_seed = nullptr, bool repair = true, bool predict = false,
    const MatrixXd* hints = nullptr);
#ifdef SPARSENAL_DEFINE_POLISH
GenlassoPolishResult genlasso_polish_one(const PolishDesign& A, const VectorXd& y,
    const VectorXd& pw, const VectorXd& off, int code, const fglm::FamilyParams& params,
    const Eigen::SparseMatrix<double>& D, double gamma, double lam,
    const VectorXd& beta0, double a00, double tol, std::size_t max_basis_entries,
    const VectorXd* beta_seed, bool repair, bool predict,
    const MatrixXd* hints) {
  const int n = A.n, p = A.p, m = D.rows();
  const bool gaussian = code < 0;
  const double lam1 = gamma * lam;
  const double kRound = 8.0 * std::numeric_limits<double>::epsilon();
  GenlassoPolishResult best;
  best.beta = beta0; best.a0 = a00;
  // gamma > 0: the duals of fused rows next to zero coefficients are not
  // unique and must satisfy |z2| <= lam and |z1| <= gamma lam jointly, a
  // box-constrained feasibility problem; a least-squares choice can violate
  // the boxes, and the certificate then rejects the candidate. Certified
  // points are left as they are; a point the solver left uncertified
  // (repair) is polished with the zero coefficients J0 read from the
  // pattern. This settles the head of a path with a small lasso weight, where
  // the fit is fused into null(D) at lambda up to 1e8 and the engine's
  // residual differences of about 1e-9 times |beta| make the complementarity
  // term lam ||D beta||_1 exceed tol.
  if (lam1 > 0.0 && !repair) return best;

  // Gaussian observation weights pw (weighted denoising, A = I); with
  // pw = 1 every Gaussian expression below is the unweighted one.
  const bool gweighted = gaussian && pw.size() == n && (pw.array() != 1.0).any();
  auto loss_at = [&](const VectorXd& eta, bool& ok) -> double {
    ok = true;
    if (gaussian) return gweighted ? 0.5 * (pw.array() * (y - eta).array().square()).sum()
                                   : 0.5 * (y - eta).squaredNorm();
    Eigen::ArrayXd ea = (eta + off).array(), ma(n);
    if (!fglm::valideta(code, params, ea)) { ok = false; return 0.0; }
    fglm::linkinv(code, params, ea, ma);
    if (!fglm::validmu(code, params, ma)) { ok = false; return 0.0; }
    Eigen::ArrayXd ya = y.array(), pwa = pw.array();
    return 0.5 * fglm::dev_sum(code, params, ya, ma, ea, pwa);
  };
  // Both the graph and banded QR routes fit component levels on B = A N.
  // Keep B sparse even when the component indicators are not normalized.
  auto fit_sparse_levels = [&](const Eigen::SparseMatrix<double>& Bs,
      const VectorXd& Nclin, VectorXd& c, double& a0) {
    const int q = Bs.cols();
    const Eigen::SparseMatrix<double> BsT = Bs.transpose();
    FreeSetFactor workspace;
    // Avoid a sparse copy of an effectively dense cross-product. Once the
    // component design is fixed, its structural fill cannot improve with
    // new weights. The dense route evaluates the product directly into H.
    bool try_sparse = q >= 48 && Bs.nonZeros() <= 8.0*n &&
                      !std::getenv("SSNAL_NO_SPARSE_INTERCEPT");
    auto fsmooth = [&](const VectorXd& cc, double aa) -> double {
      VectorXd eta = Bs * cc; eta.array() += aa; bool ok; const double l = loss_at(eta, ok);
      return ok ? l + Nclin.dot(cc) : std::numeric_limits<double>::infinity();
    };
    double f = fsmooth(c, a0); bool failed = !std::isfinite(f);
    for (int it = 0; it < 50 && !failed; ++it) {
      VectorXd eta = Bs * c; eta.array() += a0;
      Eigen::ArrayXd ea = (eta + off).array(), ma(n), mea(n), va(n);
      fglm::linkinv(code, params, ea, ma); fglm::mu_eta(code, params, ea, mea); fglm::variance(code, params, ma, va);
      const VectorXd score = (pw.array() * (ma - y.array()) * mea / va).matrix();
      const VectorXd wt = glm_polish_weights(code, params, y.array(), pw.array(), ea, ma, mea, va).matrix();
      VectorXd g(q + 1); g(0) = score.sum(); g.tail(q) = BsT * score + Nclin;
      if (g.cwiseAbs().maxCoeff() <= 1e-13 * (1.0 + std::abs(f))) break;
      const double total = wt.sum();
      const VectorXd Bw = BsT * wt;
      const Eigen::SparseMatrix<double> WBs = wt.asDiagonal() * Bs;
      VectorXd step(q+1);
      Eigen::SparseMatrix<double> G;
      if (try_sparse) {
        G = BsT * WBs;
        try_sparse = G.nonZeros() <= 12.0*q;
      }
      if (!try_sparse || !polish_sparse_intercept(G,Bw,total,g,workspace,step)) {
        MatrixXd H(q + 1, q + 1);
        H(0, 0) = total;
        H.block(0, 1, 1, q) = Bw.transpose(); H.block(1, 0, q, 1) = Bw;
        if (G.cols()) H.block(1, 1, q, q) = MatrixXd(G);
        else H.block(1, 1, q, q) = MatrixXd(BsT * WBs);
        Eigen::LDLT<MatrixXd> ld(H);
        if (ld.info() != Eigen::Success) { failed = true; break; }
        step = ld.solve(g);
      }
      if (!step.allFinite()) { failed = true; break; }
      double t = 1.0; bool moved = false;
      for (int h = 0; h < 40; ++h) {
        const double aa = a0 - t * step(0); const VectorXd cc = c - t * step.tail(q);
        const double fn = fsmooth(cc, aa);
        if (fn <= f) { moved = fn < f; a0 = aa; c = cc; f = fn; break; }
        t *= 0.5;
      }
      if (!moved) break;
    }
    return !failed && c.allFinite();
  };
  auto objective = [&](const VectorXd& b, double a0) -> double {
    VectorXd eta = A.times(b); if (!gaussian) eta.array() += a0;
    bool ok; const double l = loss_at(eta, ok);
    if (!ok) return std::numeric_limits<double>::infinity();
    return l + lam1 * b.lpNorm<1>() + lam * VectorXd(D * b).lpNorm<1>();
  };
  // Gradient of the loss in beta (and the intercept score sum for GLMs).
  auto loss_grad = [&](const VectorXd& b, double a0, double& score_sum, bool& ok) -> VectorXd {
    ok = true; score_sum = 0.0;
    VectorXd eta = A.times(b);
    if (gaussian) return gweighted ? A.ttimes(VectorXd(pw.cwiseProduct(eta - y)))
                                   : A.ttimes(VectorXd(eta - y));
    eta.array() += a0;
    Eigen::ArrayXd ea = (eta + off).array(), ma(n), mea(n), va(n);
    if (!fglm::valideta(code, params, ea)) { ok = false; return VectorXd(); }
    fglm::linkinv(code, params, ea, ma);
    if (!fglm::validmu(code, params, ma)) { ok = false; return VectorXd(); }
    fglm::mu_eta(code, params, ea, mea); fglm::variance(code, params, ma, va);
    VectorXd score = (pw.array() * (ma - y.array()) * mea / va).matrix();
    score_sum = score.sum();
    return A.ttimes(score);
  };
  // The package's own certificates, given full duals.
  auto certificate = [&](const VectorXd& b, double a0, const VectorXd& z1, const VectorXd& z2) -> double {
    double ss; bool ok; const VectorXd g = loss_grad(b, a0, ss, ok);
    if (!ok) return std::numeric_limits<double>::infinity();
    if (gaussian) {
      const double Atb_scale = (gweighted ? A.ttimes(VectorXd(pw.cwiseProduct(y))) : A.ttimes(y)).cwiseAbs().maxCoeff();
      bool okl; const double loss = loss_at(A.times(b), okl);
      return genlasso_kkt(b, g, D, z1, z2, lam1, lam, Atb_scale, loss);
    }
    // Same formula as glm_genlasso_kkt (glm_genlasso_solve.h), on this design.
    const VectorXd Db = D * b;
    const VectorXd station = g + z1 + D.transpose() * z2;
    double residual = std::max(p > 0 ? station.cwiseAbs().maxCoeff() : 0.0, std::abs(ss));
    double feasibility = 0.0;
    for (int cidx = 0; cidx < p; ++cidx) {
      const double vv = b(cidx) + z1(cidx);
      const double prox = std::copysign(std::max(0.0, std::abs(vv) - lam1), vv);
      residual = std::max(residual, std::abs(b(cidx) - prox));
      feasibility = std::max(feasibility, std::max(0.0, std::abs(z1(cidx)) - lam1) / (1.0 + lam1));
    }
    for (int rr = 0; rr < m; ++rr) {
      const double vv = Db(rr) + z2(rr);
      const double prox = std::copysign(std::max(0.0, std::abs(vv) - lam), vv);
      residual = std::max(residual, std::abs(Db(rr) - prox));
      feasibility = std::max(feasibility, std::max(0.0, std::abs(z2(rr)) - lam) / (1.0 + lam));
    }
    if (!std::isfinite(residual)) return std::numeric_limits<double>::infinity();
    {
      VectorXd eta = A.times(b); eta.array() += a0; bool okl; const double l = loss_at(eta, okl);
      feasibility = std::max(feasibility, genlasso_gap_term(b, Db, z1, z2, lam1, lam, okl ? l : -1.0));
    }
    return std::max(feasibility, residual / (1.0 + (p > 0 ? b.cwiseAbs().maxCoeff() : 0.0) +
        (p > 0 ? g.cwiseAbs().maxCoeff() : 0.0) + lam * (1.0 + gamma)));
  };

  // predict = true (path predictor): beta0 is the previous lambda's solution,
  // not a point to improve on, so any certified candidate is accepted.
  best.objective = predict ? std::numeric_limits<double>::infinity() : objective(beta0, a00);
  const VectorXd Db0 = D * beta0;
  const Eigen::SparseMatrix<double, Eigen::RowMajor> Dr(D);
  const bool identity_design = !A.dense && !A.sparse;
  // Incidence D (every row e_a - e_b up to scale): the null space of fused rows
  // is spanned by component indicators, which the GLM identity polish uses.
  bool incidence = true;
  for (int i = 0; i < m && incidence; ++i) {
    int nz = 0; double v0 = 0.0, v1 = 0.0;
    for (Eigen::SparseMatrix<double, Eigen::RowMajor>::InnerIterator it(Dr, i); it; ++it) {
      if (it.value() == 0.0) continue;
      if (nz == 0) v0 = it.value(); else v1 = it.value();
      ++nz;
    }
    if (nz != 0 && (nz != 2 || std::abs(v0 + v1) > 1e-12 * std::max(std::abs(v0), std::abs(v1))))
      incidence = false;
  }
  int last_nz = -1, last_nj = -1;
  const double thresholds[4] = {1e-10, 1e-8, 1e-6, 1e-4};
  // Patterns to try: a fused mask over the rows of D and the signs of the
  // others. The four threshold patterns of beta0 come first. If none
  // certifies, a primal-dual active-set sequence follows from a seed pattern
  // (the previous lambda's point, then the lowest-objective threshold
  // candidate): after each uncertified attempt, knots whose difference has
  // the wrong sign are fused and the fused row whose least-squares dual most
  // exceeds lam is freed with that dual's sign. This repairs points whose
  // knots are misplaced, which the thresholds cannot (trend filters at large
  // lam, where the engine leaves hundreds of tiny differences).
  // zero: the coefficients held at zero (J0), read at the same threshold as
  // the fused rows; always empty for gamma = 0.
  // csign: signs of the free coefficients when the pattern fixes them (dual
  // hints); otherwise they are read from the anchor or the point.
  // step: -1 threshold pattern, -2 dual-hint pattern, >= 0 active-set repair.
  struct Pattern { std::vector<char> fused; VectorXd sign; int step; VectorXd anchor; std::vector<char> zero; VectorXd csign; };
  std::vector<Pattern> queue;
  auto pattern_of = [&](const VectorXd& Db, const VectorXd& b, double rel) {
    const double sc = 1.0 + (m ? Db.cwiseAbs().maxCoeff() : 0.0);
    Pattern P; P.fused.assign(m, 0); P.sign = VectorXd::Zero(m); P.step = -1;
    for (int i = 0; i < m; ++i) {
      if (std::abs(Db(i)) <= rel * sc) P.fused[i] = 1;
      else P.sign(i) = (Db(i) > 0) - (Db(i) < 0);
    }
    P.zero.assign(p, 0);
    if (lam1 > 0.0) {
      const double bs = 1.0 + (p ? b.cwiseAbs().maxCoeff() : 0.0);
      for (int j = 0; j < p; ++j) if (std::abs(b(j)) <= rel * bs) P.zero[j] = 1;
    }
    return P;
  };
  for (double rel : thresholds) queue.push_back(pattern_of(Db0, beta0, rel));
  const int n_threshold = queue.size();
  // Dual hints (repair only): columns [z1; z2] in this file's sign convention
  // (g + z1 + D'z2 = 0), from the engine at the point or from the path-head
  // search. Each gives a pattern read from the duals at their bounds (fused:
  // |z2_i| < lam; zero, for gamma > 0: |z1_j| < lam1) and is tried, clipped
  // to its boxes, as a dual candidate next to the least-squares duals of the
  // candidate it gives. They are tried last, only when no threshold pattern,
  // seed or active-set step has certified, so points the existing candidates
  // settle are unchanged. The certificate and the objective decide as for
  // every candidate. Where the engine's primal is off along directions the design
  // barely sees, its duals can still be accurate, and at the path head the
  // least-squares duals miss the minimum-infinity-norm dual the 0.5 percent
  // margin needs.
  const bool use_hints = hints && repair && !predict && hints->rows() == p + m && hints->cols() > 0;
  auto pattern_of_dual = [&](const VectorXd& h) {
    Pattern P; P.fused.assign(m, 0); P.sign = VectorXd::Zero(m); P.step = -2;
    for (int i = 0; i < m; ++i) {
      const double v = h(p + i);
      if (std::abs(v) < lam) P.fused[i] = 1; else P.sign(i) = (v > 0) - (v < 0);
    }
    P.zero.assign(p, 0); P.csign = VectorXd::Zero(p);
    if (lam1 > 0.0)
      for (int j = 0; j < p; ++j) {
        if (std::abs(h(j)) < lam1) P.zero[j] = 1; else P.csign(j) = (h(j) > 0) - (h(j) < 0);
      }
    return P;
  };
  auto try_hints = [&](bool hint_pattern, const VectorXd& b, double a0, double& kkt, VectorXd& z1, VectorXd& z2) {
    if (!use_hints || !hint_pattern) return;
    for (int h = 0; h < hints->cols(); ++h) {
      const VectorXd c1 = hints->col(h).head(p).cwiseMax(-lam1).cwiseMin(lam1);
      const VectorXd c2 = hints->col(h).tail(m).cwiseMax(-lam).cwiseMin(lam);
      const double k2 = certificate(b, a0, c1, c2);
      if (k2 < kkt) { kkt = k2; z1 = c1; z2 = c2; }
    }
  };
  constexpr int kMaxActiveSetSteps = 40;
  VectorXd seed_beta; double seed_obj = std::numeric_limits<double>::infinity();
  bool hints_queued = false;
  for (std::size_t qi = 0; ; ++qi) {
    if ((int)qi == n_threshold && !best.accepted && repair) {
      // Active-set seeds, tried in turn until one certifies.
      if (beta_seed && beta_seed->size() == p) {
        Pattern P = pattern_of(VectorXd(D * *beta_seed), *beta_seed, 1e-8); P.step = 0;
        P.anchor = *beta_seed; queue.push_back(P);
      }
      // The new incumbent seed is useful only where bounded banded repair
      // is available. Preserve the previous seed policy on general graphs
      // and other non-banded operators, whose sparse QR can be expensive.
      bool incumbent_banded = gaussian && !identity_design;
      if (incumbent_banded) {
        const Pattern P = pattern_of(Db0, beta0, 1e-8);
        int last_lo = -1, last_hi = -1;
        for (int i = 0; i < m && incumbent_banded; ++i) if (P.fused[i]) {
          int lo = p, hi = -1;
          for (Eigen::SparseMatrix<double, Eigen::RowMajor>::InnerIterator it(Dr, i); it; ++it)
            if (it.value() != 0.0) { lo = std::min(lo, (int)it.col()); hi = std::max(hi, (int)it.col()); }
          if (hi < 0) continue;
          incumbent_banded = lo >= last_lo && hi >= last_hi && hi - lo <= 64;
          last_lo = lo; last_hi = hi;
        }
      }
      if (incumbent_banded || seed_beta.size() == p) {
        // A Gaussian face minimizer can cross several sign boundaries on a
        // correlated design. Start repair from the incumbent rather than the
        // unconstrained threshold minimizer, which can lie far outside its face.
        const VectorXd& seed = incumbent_banded ? beta0 : seed_beta;
        Pattern P = pattern_of(VectorXd(D * seed), seed, 1e-8); P.step = 0;
        P.anchor = seed; queue.push_back(P);
      }
    }
    if (qi >= queue.size() && !best.accepted && use_hints && !hints_queued) {
      for (int h = 0; h < hints->cols(); ++h) queue.push_back(pattern_of_dual(hints->col(h)));
      hints_queued = true;
    }
    if (qi >= queue.size() || (qi >= (std::size_t)n_threshold && best.accepted)) break;
    const Pattern pat = queue[qi];
    std::vector<int> Z, Zc, J0, J0c;
    for (int i = 0; i < m; ++i) (pat.fused[i] ? Z : Zc).push_back(i);
    // Zero coefficients J0 (gamma > 0 only); the others are free.
    for (int j = 0; j < p; ++j) (pat.zero[j] ? J0 : J0c).push_back(j);
    if (pat.step == -1) {
      if ((int)Z.size() == last_nz && (int)J0.size() == last_nj) continue;
      last_nz = Z.size(); last_nj = J0.size();
    }
    // Free columns F = J0c; C' = (D_Z[, F])' is pf x |Z|. Rows of D_Z that
    // vanish on F impose nothing and are dropped.
    const int pf = J0c.size();
    if (pf == 0) {
      // Every coefficient at zero (gamma > 0): beta = 0, with z2 the
      // least-squares solution of D'z2 = -g clipped to its box and z1 = -(g +
      // D'z2) (the path head). The certificate decides as for every candidate.
      if (!(lam1 > 0.0) || m == 0) continue;
      VectorXd bz = VectorXd::Zero(p); const double az = a00;
      double ssz; bool okz; const VectorXd gz = loss_grad(bz, az, ssz, okz);
      if (!okz) continue;
      std::vector<Eigen::Triplet<double>> tz; tz.reserve(D.nonZeros());
      bool bandz = true; int plo = -1, phi = -1;
      for (int i = 0; i < m; ++i) {
        int lo = p, hi = -1;
        for (Eigen::SparseMatrix<double, Eigen::RowMajor>::InnerIterator it(Dr, i); it; ++it) {
          if (it.value() == 0.0) continue;
          tz.emplace_back((int)it.col(), i, it.value());
          lo = std::min(lo, (int)it.col()); hi = std::max(hi, (int)it.col());
        }
        if (hi < 0) continue;
        if (lo < plo || hi < phi || hi - lo > 64) bandz = false;
        plo = lo; phi = hi;
      }
      if (!bandz && m > 4000) continue;
      Eigen::SparseMatrix<double> Dtz(p, m); Dtz.setFromTriplets(tz.begin(), tz.end()); Dtz.makeCompressed();
      VectorXd nu;
      const VectorXd mg = -gz;
      if (bandz) { BandedQR q0; q0.compute(Dtz); nu = q0.solve(mg); }
      else {
        Eigen::SparseQR<Eigen::SparseMatrix<double>, Eigen::COLAMDOrdering<int>> q0;
        q0.compute(Dtz); if (q0.info() != Eigen::Success) continue;
        nu = q0.solve(mg);
      }
      if (nu.size() != m || !nu.allFinite()) continue;
      VectorXd z2 = nu.cwiseMax(-lam).cwiseMin(lam);
      VectorXd z1 = -(gz + VectorXd(D.transpose() * z2));
      double kkt = certificate(bz, az, z1, z2);
      try_hints(pat.step == -2, bz, az, kkt, z1, z2);
      const double obj = objective(bz, az);
      if (kkt <= tol && std::isfinite(obj) &&
          (!std::isfinite(best.objective) ||
           obj < best.objective - kRound * (1.0 + std::abs(best.objective)))) {
        best.beta = bz; best.a0 = az; best.kkt = kkt; best.objective = obj;
        best.accepted = true; best.reduced_dim = 0;
        best.z.resize(p + m); best.z.head(p) = z1; best.z.tail(m) = z2;
      }
      continue;
    }
    std::vector<int> fpos(p, -1); for (int k = 0; k < pf; ++k) fpos[J0c[k]] = k;
    std::vector<int> Zuse; std::vector<Eigen::Triplet<double>> trip;
    bool banded = true; int prev_lo = -1, prev_hi = -1, band = 0;
    for (int i : Z) {
      int lo = pf, hi = -1; const int col = Zuse.size(); bool any = false;
      for (Eigen::SparseMatrix<double, Eigen::RowMajor>::InnerIterator it(Dr, i); it; ++it) {
        const int f = fpos[it.col()]; if (f < 0 || it.value() == 0.0) continue;
        trip.emplace_back(f, col, it.value()); lo = std::min(lo, f); hi = std::max(hi, f); any = true;
      }
      if (!any) continue;
      Zuse.push_back(i);
      if (lo < prev_lo || hi < prev_hi) banded = false;
      prev_lo = lo; prev_hi = hi; band = std::max(band, hi - lo);
    }
    const int r = Zuse.size();
    if (band > 64) banded = false;
    if (incidence && !banded && !(lam1 > 0.0)) {
      // gamma = 0 only (every coefficient free, z1 = 0); with gamma > 0 the
      // lasso term enters clin and z1, and the general branch below handles it.
      // Graph rows that are not a chain: null(D_Z) is spanned by the
      // indicators N of the connected components of the fused edges, so
      // beta = N c and the reduced problem lives on the component levels c,
      // without a sparse QR or a dense orthonormal basis.
      //   Gaussian: (N'A'A N) c = N'(A'y - clin), by aggregation.
      //   GLM, A = I: the levels separate; Newton steps on all at once.
      //   GLM, general A: damped Newton on (a0, c) with B = A N.
      // The duals on the fused edges are the minimum-norm least-squares
      // solution of D_Z' z_Z = h, h = -(g + D_Zc' z2_Zc): z_Z = D_Z u with
      // L u = h, L the weighted Laplacian of the fused edges (N'h = 0 at the
      // reduced optimum, so L u = h is consistent; graph_laplacian_solve).
      // The certificate below decides as for the other branches.
      std::vector<int> par(p);
      for (int j = 0; j < p; ++j) par[j] = j;
      auto find = [&](int j) { while (par[j] != j) { par[j] = par[par[j]]; j = par[j]; } return j; };
      std::vector<int> ea(r), eb(r); std::vector<double> ec(r);
      for (int k = 0; k < r; ++k) {
        int c0 = -1, c1 = -1; double v0 = 0.0;
        for (Eigen::SparseMatrix<double, Eigen::RowMajor>::InnerIterator it(Dr, Zuse[k]); it; ++it) {
          if (it.value() == 0.0) continue;
          if (c0 < 0) { c0 = it.col(); v0 = it.value(); } else c1 = it.col();
        }
        ea[k] = c0; eb[k] = c1; ec[k] = v0;
        const int r0 = find(c0), r1 = find(c1); if (r0 != r1) par[r0] = r1;
      }
      std::vector<int> comp(p), root_id(p, -1); int K = 0;
      for (int j = 0; j < p; ++j) {
        const int rt = find(j);
        if (root_id[rt] < 0) root_id[rt] = K++;
        comp[j] = root_id[rt];
      }
      if (K + (gaussian ? 0 : 1) > n ||
          (!identity_design && (double)K * K > (double)max_basis_entries)) continue;
      VectorXd s2 = VectorXd::Zero(m);
      for (int i : Zc) s2(i) = pat.sign(i);
      const VectorXd clin = lam * VectorXd(D.transpose() * s2);
      VectorXd S = VectorXd::Zero(K), cnt = VectorXd::Zero(K);   // N'clin, sizes
      for (int j = 0; j < p; ++j) { S(comp[j]) += clin(j); cnt(comp[j]) += 1.0; }
      auto expand = [&](const VectorXd& lv) { VectorXd u(p); for (int j = 0; j < p; ++j) u(j) = lv(comp[j]); return u; };
      auto indicator_image = [&]() {   // B = A N, n x K
        std::vector<Eigen::Triplet<double>> tn; tn.reserve(p);
        for (int j = 0; j < p; ++j) tn.emplace_back(j, comp[j], 1.0);
        Eigen::SparseMatrix<double> Nsp(p, K); Nsp.setFromTriplets(tn.begin(), tn.end());
        return MatrixXd(A.times(MatrixXd(Nsp)));
      };
      VectorXd beta(p); double a0 = a00;
      if (gaussian) {
        VectorXd cK;
        if (identity_design) {
          // N'WN is diagonal (component weights): the levels are weighted
          // component means.
          VectorXd rhsK = VectorXd::Zero(K), wK = VectorXd::Zero(K);
          for (int j = 0; j < p; ++j) { rhsK(comp[j]) += pw(j) * y(j); wK(comp[j]) += pw(j); }
          cK = (rhsK - S).cwiseQuotient(wK);
        } else {
          MatrixXd G = MatrixXd::Zero(K, K);
          VectorXd rhsK = VectorXd::Zero(K);
          if (A.gram && A.aty) {
            MatrixXd T = MatrixXd::Zero(K, p);
            for (int j = 0; j < p; ++j) T.row(comp[j]) += A.gram->col(j).transpose();
            for (int j = 0; j < p; ++j) G.col(comp[j]) += T.col(j);
            for (int j = 0; j < p; ++j) rhsK(comp[j]) += (*A.aty)(j);
          } else {
            const MatrixXd B = indicator_image();
            G.noalias() = B.transpose() * B;
            rhsK = B.transpose() * y;
          }
          if (!polish_normal_solve(G, VectorXd(rhsK - S), cK)) continue;
        }
        if (!cK.allFinite()) continue;
        beta = expand(cK);
      } else if (identity_design) {
        // Levels u_k of a0 + beta on each component; clin' 1 = lam s2' D 1 = 0,
        // so clin' beta = S' u. Newton steps with a backtracking search.
        VectorXd level = VectorXd::Zero(K);
        for (int j = 0; j < p; ++j) level(comp[j]) += beta0(j) + a0;
        level = level.cwiseQuotient(cnt);
        auto fval = [&](const VectorXd& lv) { bool okf; const double l = loss_at(expand(lv), okf);
          return okf ? l + S.dot(lv) : std::numeric_limits<double>::infinity(); };
        double f = fval(level); bool failed = !std::isfinite(f);
        for (int it = 0; it < 50 && !failed; ++it) {
          const VectorXd u = expand(level);
          Eigen::ArrayXd ea_ = (u + off).array(), ma(n), mea(n), va(n);
          fglm::linkinv(code, params, ea_, ma); fglm::mu_eta(code, params, ea_, mea); fglm::variance(code, params, ma, va);
          const Eigen::ArrayXd sc = pw.array() * (ma - y.array()) * mea / va;
          const Eigen::ArrayXd wt = glm_polish_weights(code, params, y.array(), pw.array(), ea_, ma, mea, va);
          VectorXd gl = S, hl = VectorXd::Zero(K);
          for (int j = 0; j < p; ++j) { gl(comp[j]) += sc(j); hl(comp[j]) += wt(j); }
          if (gl.cwiseAbs().maxCoeff() <= 1e-13 * (1.0 + std::abs(f))) break;
          if (!(hl.minCoeff() > 0.0)) { failed = true; break; }
          const VectorXd step = gl.cwiseQuotient(hl);
          double t = 1.0; bool moved = false;
          for (int bt = 0; bt < 40; ++bt) {
            const VectorXd lv = level - t * step; const double fn = fval(lv);
            if (fn <= f) { moved = fn < f; level = lv; f = fn; break; }
            t *= 0.5;
          }
          if (!moved) break;
        }
        if (failed || !level.allFinite()) continue;
        const VectorXd u = expand(level);
        a0 = u.mean(); beta = (u.array() - a0).matrix();
      } else {
        if (A.sparse && K >= 32 && A.sparse->nonZeros() <= 8.0*n) {
          std::vector<Eigen::Triplet<double>> tn;
          tn.reserve(p);
          for (int j = 0; j < p; ++j) tn.emplace_back(j, comp[j], 1.0);
          Eigen::SparseMatrix<double> Nsp(p,K);
          Nsp.setFromTriplets(tn.begin(),tn.end());
          VectorXd c = VectorXd(Nsp.transpose() * beta0).cwiseQuotient(cnt);
          if (!fit_sparse_levels((*A.sparse)*Nsp,S,c,a0)) continue;
          beta = expand(c);
        } else {
          const MatrixXd B = indicator_image();
          VectorXd c = VectorXd::Zero(K);
          for (int j = 0; j < p; ++j) c(comp[j]) += beta0(j);
          c = c.cwiseQuotient(cnt);
          auto fsmooth = [&](const VectorXd& cc, double aa) -> double {
            VectorXd eta = B * cc; eta.array() += aa; bool okf; const double l = loss_at(eta, okf);
            return okf ? l + S.dot(cc) : std::numeric_limits<double>::infinity();
          };
          double f = fsmooth(c, a0); bool failed = !std::isfinite(f);
          for (int it = 0; it < 50 && !failed; ++it) {
            VectorXd eta = B * c; eta.array() += a0;
            Eigen::ArrayXd ea_ = (eta + off).array(), ma(n), mea(n), va(n);
            fglm::linkinv(code, params, ea_, ma); fglm::mu_eta(code, params, ea_, mea); fglm::variance(code, params, ma, va);
            const VectorXd score = (pw.array() * (ma - y.array()) * mea / va).matrix();
            const VectorXd wt = glm_polish_weights(code, params, y.array(), pw.array(), ea_, ma, mea, va).matrix();
            VectorXd gN(K + 1); gN(0) = score.sum(); gN.tail(K) = B.transpose() * score + S;
            if (gN.cwiseAbs().maxCoeff() <= 1e-13 * (1.0 + std::abs(f))) break;
            MatrixXd H(K + 1, K + 1);
            H(0, 0) = wt.sum();
            const MatrixXd WB = wt.asDiagonal() * B;
            H.block(0, 1, 1, K) = WB.colwise().sum(); H.block(1, 0, K, 1) = H.block(0, 1, 1, K).transpose();
            H.block(1, 1, K, K) = B.transpose() * WB;
            Eigen::LDLT<MatrixXd> ld(H);
            if (ld.info() != Eigen::Success) { failed = true; break; }
            const VectorXd step = ld.solve(gN);
            if (!step.allFinite()) { failed = true; break; }
            double t = 1.0; bool moved = false;
            for (int bt = 0; bt < 40; ++bt) {
              const double aa = a0 - t * step(0); const VectorXd cc = c - t * step.tail(K);
              const double fn = fsmooth(cc, aa);
              if (fn <= f) { moved = fn < f; a0 = aa; c = cc; f = fn; break; }
              t *= 0.5;
            }
            if (!moved) break;
          }
          if (failed || !c.allFinite()) continue;
          beta = expand(c);
        }
      }
      double ss; bool ok; const VectorXd g = loss_grad(beta, a0, ss, ok);
      if (!ok) continue;
      VectorXd z2 = lam * s2;
      VectorXd z1 = VectorXd::Zero(p);
      if (r > 0) {
        const VectorXd h = -(g + VectorXd(D.transpose() * z2));
        std::vector<double> c2(r);
        for (int k = 0; k < r; ++k) c2[k] = ec[k] * ec[k];
        const std::vector<char> free_comp(K, 1);
        VectorXd u;
        if (!graph_laplacian_solve(p, ea, eb, c2, VectorXd::Zero(p), comp, free_comp, K, h, u)) continue;
        double zmax = 0.0;
        for (int k = 0; k < r; ++k) {
          z2(Zuse[k]) = ec[k] * (u(ea[k]) - u(eb[k]));
          zmax = std::max(zmax, std::abs(z2(Zuse[k])));
        }
        // The minimum-norm duals can leave the box although feasible duals
        // exist (near the path head the margin is 0.5 percent); a feasible
        // flow (graph_flow.h) then gives duals inside it.
        VectorXd zf;
        if (zmax > lam && graph_flow_duals(p, ea, eb, ec, h, lam, zf))
          for (int k = 0; k < r; ++k) z2(Zuse[k]) = zf(k);
      }
      double kkt = certificate(beta, a0, z1, z2);
      try_hints(pat.step == -2, beta, a0, kkt, z1, z2);
      const double obj = objective(beta, a0);
      if (pat.step < 0 && std::isfinite(obj) && obj < seed_obj) { seed_obj = obj; seed_beta = beta; }
      if (kkt <= tol && std::isfinite(obj) &&
          (!std::isfinite(best.objective) ||
           obj < best.objective - kRound * (1.0 + std::abs(best.objective)))) {
        best.beta = beta; best.a0 = a0; best.kkt = kkt; best.objective = obj;
        best.accepted = true; best.reduced_dim = K;
        best.z.resize(p + m); best.z.head(p) = z1; best.z.tail(m) = z2;
      }
      continue;
    }
    if (!banded && r > 4000) continue;
    Eigen::SparseMatrix<double> Ct(pf, std::max(r, 1));
    if (r > 0) Ct.setFromTriplets(trip.begin(), trip.end());
    Ct.makeCompressed();
    BandedQR bqr;
    Eigen::SparseQR<Eigen::SparseMatrix<double>, Eigen::COLAMDOrdering<int>> sqr;
    int rank = 0;
    if (r > 0) {
      if (banded) { bqr.compute(Ct); rank = bqr.rank; }
      else { sqr.compute(Ct); if (sqr.info() != Eigen::Success) continue; rank = sqr.rank(); }
    }
    const int q = pf - rank;
    if (q <= 0) {
      // The fused rows leave no free direction (null(D_Z[, F]) = {0}): the
      // face is beta = 0, with the intercept refit for GLMs. This is the head
      // of a path whose D has full column rank (a fusion operator stacked
      // over a multiple of the identity). Tried only with dual hints, whose
      // pattern reads it; the duals are least squares and the hints.
      if (!use_hints || pat.step != -2) continue;
      VectorXd bz = VectorXd::Zero(p); double az = a00;
      if (!gaussian) {
        auto lz = [&](double a) { VectorXd e = VectorXd::Constant(n, a); bool ok; const double l = loss_at(e, ok);
          return ok ? l : std::numeric_limits<double>::infinity(); };
        double f = lz(az); bool failed = !std::isfinite(f);
        for (int it = 0; it < 50 && !failed; ++it) {
          Eigen::ArrayXd ea_ = (VectorXd::Constant(n, az) + off).array(), ma(n), mea(n), va(n);
          fglm::linkinv(code, params, ea_, ma); fglm::mu_eta(code, params, ea_, mea); fglm::variance(code, params, ma, va);
          const double gs = (pw.array() * (ma - y.array()) * mea / va).sum();
          const double hs = glm_polish_weights(code, params, y.array(), pw.array(), ea_, ma, mea, va).sum();
          if (std::abs(gs) <= 1e-13 * (1.0 + std::abs(f))) break;
          if (!(hs > 0.0)) { failed = true; break; }
          double t = 1.0; bool moved = false;
          for (int bt = 0; bt < 40; ++bt) {
            const double an = az - t * gs / hs; const double fn = lz(an);
            if (fn <= f) { moved = fn < f; az = an; f = fn; break; }
            t *= 0.5;
          }
          if (!moved) break;
        }
        if (failed || !std::isfinite(az)) continue;
      }
      double ssz; bool okz; const VectorXd gz = loss_grad(bz, az, ssz, okz);
      if (!okz) continue;
      VectorXd z2 = VectorXd::Zero(m), z1 = VectorXd::Zero(p);
      for (int i : Zc) z2(i) = lam * pat.sign(i);
      if (r > 0) {
        const VectorXd rhs = -(gz + VectorXd(D.transpose() * z2));
        VectorXd rhsF(pf); for (int k = 0; k < pf; ++k) rhsF(k) = rhs(J0c[k]);
        const VectorXd nu = banded ? bqr.solve(rhsF) : VectorXd(sqr.solve(rhsF));
        if (nu.allFinite()) for (int k = 0; k < r; ++k) z2(Zuse[k]) = nu(k);
      }
      if (!J0.empty()) {
        const VectorXd st = gz + VectorXd(D.transpose() * z2);
        for (int j : J0) z1(j) = -st(j);
      }
      double kkt = certificate(bz, az, z1, z2);
      try_hints(pat.step == -2, bz, az, kkt, z1, z2);
      const double obj = objective(bz, az);
      if (kkt <= tol && std::isfinite(obj) &&
          (!std::isfinite(best.objective) ||
           obj < best.objective - kRound * (1.0 + std::abs(best.objective)))) {
        best.beta = bz; best.a0 = az; best.kkt = kkt; best.objective = obj;
        best.accepted = true; best.reduced_dim = 0;
        best.z.resize(p + m); best.z.head(p) = z1; best.z.tail(m) = z2;
      }
      continue;
    }
    // Linear term from the signs off the pattern.
    VectorXd s2 = VectorXd::Zero(m), t1 = VectorXd::Zero(p);
    for (int i : Zc) s2(i) = pat.sign(i);
    // Signs of the free coefficients: from the pattern's anchor when it has
    // one (active-set seeds and steps), else from the point being polished.
    if (lam1 > 0.0) {
      if (pat.csign.size() == p) { for (int j : J0c) t1(j) = pat.csign(j); }
      else {
        const VectorXd& sb = pat.anchor.size() == p ? pat.anchor : beta0;
        for (int j : J0c) t1(j) = (sb(j) > 0) - (sb(j) < 0);
      }
    }
    const VectorXd clin = lam * VectorXd(D.transpose() * s2) + lam1 * t1;
    VectorXd beta, feasible; double a0 = a00;
    if (gaussian && identity_design) {
      // A = I (signal approximator): the reduced problem
      // min 1/2 ||beta - y||_W^2 + clin' beta with beta_J0 = 0 and C' beta_F = 0
      // is solved by beta_J0 = 0 and, in u = W^{1/2} beta, the orthogonal
      // projection of v_F = (W^{1/2} y - W^{-1/2} clin)_F onto
      // null(C' W^{-1/2}), Q2 Q2' v_F, with Q2 the trailing columns of Q from
      // the QR of W^{-1/2} C (the rows of Ct scaled; W = I unweighted). This is
      // the general branch's N (N' v) without forming the dense p x q basis N
      // or factoring B = N (O(p q^2) per threshold).
      VectorXd vF(pf);
      for (int k = 0; k < pf; ++k) {
        const double sw = gweighted ? std::sqrt(pw(J0c[k])) : 1.0;
        vF(k) = sw * y(J0c[k]) - clin(J0c[k]) / sw;
      }
      if (r > 0) {
        if (gweighted) {
          Eigen::SparseMatrix<double> Cw = Ct;
          for (int kk = 0; kk < Cw.outerSize(); ++kk)
            for (Eigen::SparseMatrix<double>::InnerIterator it(Cw, kk); it; ++it)
              it.valueRef() /= std::sqrt(pw(J0c[it.row()]));
          if (banded) { BandedQR wq; wq.compute(Cw); wq.apply_qt(vF); vF.head(wq.rank).setZero(); wq.apply_q(vF); }
          else {
            Eigen::SparseQR<Eigen::SparseMatrix<double>, Eigen::COLAMDOrdering<int>> wq;
            wq.compute(Cw); if (wq.info() != Eigen::Success) continue;
            VectorXd w = wq.matrixQ().transpose() * vF;
            w.head(wq.rank()).setZero();
            vF = wq.matrixQ() * w;
          }
          if (!vF.allFinite() ||
              VectorXd(Cw.transpose() * vF).cwiseAbs().maxCoeff() > 1e-9 * (1.0 + vF.cwiseAbs().maxCoeff()))
            continue;
        } else {
          if (banded) { bqr.apply_qt(vF); vF.head(rank).setZero(); bqr.apply_q(vF); }
          else {
            VectorXd w = sqr.matrixQ().transpose() * vF;
            w.head(rank).setZero();
            vF = sqr.matrixQ() * w;
          }
          if (!vF.allFinite() ||
              VectorXd(Ct.transpose() * vF).cwiseAbs().maxCoeff() > 1e-9 * (1.0 + vF.cwiseAbs().maxCoeff()))
            continue;
        }
      }
      beta = VectorXd::Zero(p);
      for (int k = 0; k < pf; ++k)
        beta(J0c[k]) = gweighted ? vF(k) / std::sqrt(pw(J0c[k])) : vF(k);
    } else if (!gaussian && identity_design && incidence && !(lam1 > 0.0)) {
      // A = I, incidence D, gamma = 0 (gated: every column free): the fused
      // pattern ties each connected component C_k of the Z-edges to one level
      // c_k, and the reduced problem separates into
      //   min_{c_k} sum_{i in C_k} l_i(c_k + off_i) + c_k sum_{i in C_k} clin_i.
      // clin' 1 = lam s2' D 1 = 0, so clin' beta = clin' u for u = a0 1 + beta.
      // Newton steps on all levels at once, with a backtracking line search
      // on the full objective; O(p) per iteration, no basis is formed.
      std::vector<int> par(p);
      for (int j = 0; j < p; ++j) par[j] = j;
      auto find = [&](int j) { while (par[j] != j) { par[j] = par[par[j]]; j = par[j]; } return j; };
      for (int i : Zuse) {
        int c0 = -1, c1 = -1;
        for (Eigen::SparseMatrix<double, Eigen::RowMajor>::InnerIterator it(Dr, i); it; ++it) {
          if (it.value() == 0.0) continue;
          if (c0 < 0) c0 = it.col(); else c1 = it.col();
        }
        if (c0 >= 0 && c1 >= 0) { const int r0 = find(c0), r1 = find(c1); if (r0 != r1) par[r0] = r1; }
      }
      std::vector<int> comp(p), root_id(p, -1); int K = 0;
      for (int j = 0; j < p; ++j) { const int r = find(j); if (root_id[r] < 0) root_id[r] = K++; comp[j] = root_id[r]; }
      VectorXd level = VectorXd::Zero(K), cnt = VectorXd::Zero(K), S = VectorXd::Zero(K);
      for (int j = 0; j < p; ++j) { level(comp[j]) += beta0(j) + a0; cnt(comp[j]) += 1.0; S(comp[j]) += clin(j); }
      level = level.cwiseQuotient(cnt);
      auto expand = [&](const VectorXd& lv) { VectorXd u(p); for (int j = 0; j < p; ++j) u(j) = lv(comp[j]); return u; };
      auto fval = [&](const VectorXd& lv) { bool okf; const VectorXd u = expand(lv); const double l = loss_at(u, okf);
        return okf ? l + S.dot(lv) : std::numeric_limits<double>::infinity(); };
      double f = fval(level); bool failed = !std::isfinite(f);
      for (int it = 0; it < 50 && !failed; ++it) {
        const VectorXd u = expand(level);
        Eigen::ArrayXd ea = (u + off).array(), ma(n), mea(n), va(n);
        fglm::linkinv(code, params, ea, ma); fglm::mu_eta(code, params, ea, mea); fglm::variance(code, params, ma, va);
        const Eigen::ArrayXd sc = pw.array() * (ma - y.array()) * mea / va;
        const Eigen::ArrayXd wt = glm_polish_weights(code, params, y.array(), pw.array(), ea, ma, mea, va);
        VectorXd g = S, h = VectorXd::Zero(K);
        for (int j = 0; j < p; ++j) { g(comp[j]) += sc(j); h(comp[j]) += wt(j); }
        if (g.cwiseAbs().maxCoeff() <= 1e-13 * (1.0 + std::abs(f))) break;
        if (!(h.minCoeff() > 0.0)) { failed = true; break; }
        const VectorXd step = g.cwiseQuotient(h);
        double t = 1.0; bool moved = false;
        for (int b = 0; b < 40; ++b) {
          const VectorXd lv = level - t * step; const double fn = fval(lv);
          if (fn <= f) { moved = fn < f; level = lv; f = fn; break; }
          t *= 0.5;
        }
        if (!moved) break;
      }
      if (failed || !level.allFinite()) continue;
      const VectorXd u = expand(level);
      a0 = u.mean(); beta = (u.array() - a0).matrix();
    } else {
    // GLM with a sparse design and incidence D: null(D_Z) is spanned by the
    // indicators of the connected components of the fused rows, so the
    // normalized indicators are an orthonormal basis of the same subspace as
    // the dense QR basis below and the reduced problem is the same. B = A N is
    // then sparse (segment sums of the columns of A), and B'WB costs about
    // n (row nonzeros)^2 instead of n q^2: on a 20000 x 2000 binomial path at
    // q = 449 one lambda's polish took 142 s with the dense basis. Damped
    // Newton is invariant to the choice of basis; the certificate decides.
    bool sparse_basis_done = false;
    if (!gaussian && !identity_design && A.sparse && incidence && !(lam1 > 0.0) && q + 1 <= n) {
      std::vector<int> par(p);
      for (int j = 0; j < p; ++j) par[j] = j;
      auto find = [&](int j) { while (par[j] != j) { par[j] = par[par[j]]; j = par[j]; } return j; };
      for (int i : Zuse) {
        int c0 = -1, c1 = -1;
        for (Eigen::SparseMatrix<double, Eigen::RowMajor>::InnerIterator it(Dr, i); it; ++it) {
          if (it.value() == 0.0) continue;
          if (c0 < 0) c0 = it.col(); else c1 = it.col();
        }
        if (c0 >= 0 && c1 >= 0) { const int r0 = find(c0), r1 = find(c1); if (r0 != r1) par[r0] = r1; }
      }
      std::vector<int> comp(p), root_id(p, -1), size;
      int K = 0;
      for (int j = 0; j < p; ++j) {
        const int rt = find(j);
        if (root_id[rt] < 0) { root_id[rt] = K++; size.push_back(0); }
        comp[j] = root_id[rt]; ++size[comp[j]];
      }
      if (K == q) {
        std::vector<Eigen::Triplet<double>> tn; tn.reserve(p);
        for (int j = 0; j < p; ++j) tn.emplace_back(j, comp[j], 1.0 / std::sqrt((double)size[comp[j]]));
        Eigen::SparseMatrix<double> Nsp(p, q); Nsp.setFromTriplets(tn.begin(), tn.end());
        const Eigen::SparseMatrix<double> Bs = (*A.sparse) * Nsp;          // n x q, sparse
        VectorXd c = Nsp.transpose() * beta0;
        if (!fit_sparse_levels(Bs,Nsp.transpose()*clin,c,a0)) continue;
        beta = Nsp * c;
        sparse_basis_done = true;
      }
    }
    if (!sparse_basis_done) {
    // Size guards: the dense basis, and a reduced problem the data determine.
    if ((std::size_t)p * (std::size_t)q > max_basis_entries) continue;
    // A = I GLM without incidence structure (for example trend filters): the
    // dense Newton costs O(p q^2) per iteration, so keep it to small problems.
    if (!gaussian && identity_design && (double)p * (double)q > 1e6) continue;
    if (q + (gaussian ? 0 : 1) > n) continue;
    MatrixXd NF(pf, q);
    if (r == 0) NF = MatrixXd::Identity(pf, pf);
    else if (banded) {
      for (int kk = 0; kk < q; ++kk) { VectorXd e = VectorXd::Zero(pf); e(rank + kk) = 1.0; bqr.apply_q(e); NF.col(kk) = e; }
    } else {
      MatrixXd E = MatrixXd::Zero(pf, q);
      for (int kk = 0; kk < q; ++kk) E(rank + kk, kk) = 1.0;
      NF = sqr.matrixQ() * E;
    }
    if (!NF.allFinite()) continue;
    if (r > 0 && MatrixXd(Ct.transpose() * NF).cwiseAbs().maxCoeff() > 1e-9) continue;
    MatrixXd N = MatrixXd::Zero(p, q);
    for (int k = 0; k < pf; ++k) N.row(J0c[k]) = NF.row(k);
    if (gaussian && banded && pat.step >= 0 && pat.anchor.size() == p)
      feasible = N * (N.transpose() * pat.anchor);
    const VectorXd Nclin = N.transpose() * clin;
    VectorXd c;
    if (gaussian && A.gram && A.aty) {
      // (N'A'A N) c = N'A'y - Nclin by LDLT of the q x q Gram. It squares the
      // conditioning of A N; the certificate below rejects an inaccurate c.
      const MatrixXd G = N.transpose() * ((*A.gram) * N);
      if (!polish_normal_solve(G, VectorXd(N.transpose() * (*A.aty) - Nclin), c)) continue;
    } else if (gaussian) {
      const MatrixXd B = A.times(N);                       // n x q
      // min 1/2 ||B c - y||^2 + Nclin' c  <=>  (B'B) c = B'y - Nclin, via QR of B.
      Eigen::ColPivHouseholderQR<MatrixXd> bq(B);
      if (bq.rank() < q) {
        if (!polish_rank_deficient_ls(B, y, Nclin, c)) continue;
      } else {
      const MatrixXd R = bq.matrixR().topLeftCorner(q, q).template triangularView<Eigen::Upper>();
      const VectorXd Pt = bq.colsPermutation().transpose() * Nclin;
      const VectorXd w = R.transpose().triangularView<Eigen::Lower>().solve(Pt);
      const VectorXd Qty = (bq.householderQ().transpose() * y).head(q);
      const VectorXd u = R.triangularView<Eigen::Upper>().solve(VectorXd(Qty - w));
      c = bq.colsPermutation() * u;
      }
    } else {
      const MatrixXd B = A.times(N);                       // n x q
      // Damped Newton on (a0, c); the objective is smooth here.
      // With A = I and D 1 = 0 the intercept direction lies in range(N), so the
      // (a0, c) Hessian is singular along the gauge; a0 is then held fixed (its
      // row and column become the identity) and the step is taken in c alone.
      const bool fix_a0 = identity_design;
      c = N.transpose() * beta0;
      auto fsmooth = [&](const VectorXd& cc, double aa) -> double {
        VectorXd eta = B * cc; eta.array() += aa; bool ok; const double l = loss_at(eta, ok);
        return ok ? l + Nclin.dot(cc) : std::numeric_limits<double>::infinity();
      };
      double f = fsmooth(c, a0); bool failed = !std::isfinite(f);
      for (int it = 0; it < 50 && !failed; ++it) {
        VectorXd eta = B * c; eta.array() += a0;
        Eigen::ArrayXd ea = (eta + off).array(), ma(n), mea(n), va(n);
        fglm::linkinv(code, params, ea, ma); fglm::mu_eta(code, params, ea, mea); fglm::variance(code, params, ma, va);
        const VectorXd score = (pw.array() * (ma - y.array()) * mea / va).matrix();
        const VectorXd wt = glm_polish_weights(code, params, y.array(), pw.array(), ea, ma, mea, va).matrix();
        VectorXd g(q + 1); g(0) = score.sum(); g.tail(q) = B.transpose() * score + Nclin;
        if (g.cwiseAbs().maxCoeff() <= 1e-13 * (1.0 + std::abs(f))) break;
        MatrixXd H(q + 1, q + 1);
        H(0, 0) = wt.sum();
        const MatrixXd WB = wt.asDiagonal() * B;
        H.block(0, 1, 1, q) = WB.colwise().sum(); H.block(1, 0, q, 1) = H.block(0, 1, 1, q).transpose();
        H.block(1, 1, q, q) = B.transpose() * WB;
        if (fix_a0) { g(0) = 0.0; H.row(0).setZero(); H.col(0).setZero(); H(0, 0) = 1.0; }
        Eigen::LDLT<MatrixXd> ld(H);
        if (ld.info() != Eigen::Success) { failed = true; break; }
        const VectorXd step = ld.solve(g);
        if (!step.allFinite()) { failed = true; break; }
        double t = 1.0; bool moved = false;
        for (int h = 0; h < 40; ++h) {
          const double aa = a0 - t * step(0); const VectorXd cc = c - t * step.tail(q);
          const double fn = fsmooth(cc, aa);
          if (fn <= f) { moved = fn < f; a0 = aa; c = cc; f = fn; break; }
          t *= 0.5;
        }
        if (!moved) break;
      }
      if (failed || !c.allFinite()) continue;
    }
    beta = N * c;
    if (!gaussian && identity_design && p > 0) {
      // Canonical gauge a0 = mean(eta - off), beta = eta - off - a0 (D 1 = 0).
      const double shift = beta.mean(); beta.array() -= shift; a0 += shift;
    }
    }
    }
    // Duals: off the pattern from the signs; z2 on Z by least squares through
    // the QR of C'; z1 on J0 from the stationarity equations there.
    double ss; bool ok; const VectorXd g = loss_grad(beta, a0, ss, ok);
    if (!ok) continue;
    VectorXd z2 = lam * s2, z1 = lam1 * t1;
    if (r > 0) {
      const VectorXd rhs = -(g + VectorXd(D.transpose() * z2) + z1);
      VectorXd rhsF(pf); for (int k = 0; k < pf; ++k) rhsF(k) = rhs(J0c[k]);
      const VectorXd nu = banded ? bqr.solve(rhsF) : VectorXd(sqr.solve(rhsF));
      if (!nu.allFinite()) continue;
      for (int k = 0; k < r; ++k) z2(Zuse[k]) = nu(k);
    }
    if (!J0.empty()) {
      const VectorXd st = g + VectorXd(D.transpose() * z2);
      for (int j : J0) z1(j) = -st(j);
    }
    double kkt = certificate(beta, a0, z1, z2);
    try_hints(pat.step == -2, beta, a0, kkt, z1, z2);
    const double obj = objective(beta, a0);
    if (pat.step < 0 && std::isfinite(obj) && obj < seed_obj) { seed_obj = obj; seed_beta = beta; }
    if (kkt <= tol && std::isfinite(obj)) {
      if (!std::isfinite(best.objective) ||
          obj < best.objective - kRound * (1.0 + std::abs(best.objective))) {
        best.beta = beta; best.a0 = a0; best.kkt = kkt; best.objective = obj;
        best.accepted = true; best.reduced_dim = q;
        best.z.resize(p + m); best.z.head(p) = z1; best.z.tail(m) = z2;
      }
      continue;
    }
    // The repair needs unique least-squares duals and cheap factorizations:
    // banded patterns only (difference operators). On rank-deficient D such as
    // grids the minimum-norm duals can leave the box although feasible duals
    // exist, and each sparse QR step is costly (October 2026: 22 s, no gain).
    if (pat.step < 0 || pat.step >= kMaxActiveSetSteps || !banded) continue;
    // A feasible Gaussian face step stops at the FIRST sign boundary.
    // Jumping straight to the unrestricted face minimum can flip several
    // neighboring contrasts and cycle between incorrect patterns on highly
    // correlated designs. Along this segment the penalty remains linear and
    // the convex quadratic decreases; the original certificate still decides
    // acceptance. Projection above removes the incumbent's numerical residue
    // on the currently fused constraints.
    if (feasible.size() == p && feasible.allFinite()) {
      const VectorXd from = D * feasible, to = D * beta;
      const double round = 64.0 * std::numeric_limits<double>::epsilon() *
        (1.0 + (m ? from.cwiseAbs().maxCoeff() : 0.0));
      bool oriented = true; int hit = -1; double step = 1.0;
      for (int i : Zc) {
        const double a = pat.sign(i) * from(i), b = pat.sign(i) * to(i);
        if (a < -round) { oriented = false; break; }
        if (b <= 0.0 && a - b > 0.0) {
          const double t = std::max(0.0, a) / (a - b);
          if (t < step) { step = t; hit = i; }
        }
      }
      if (oriented && hit >= 0) {
        Pattern nx = pat; nx.step = pat.step + 1;
        nx.anchor = feasible + step * (beta - feasible);
        nx.fused[hit] = 1; nx.sign(hit) = 0.0;
        queue.push_back(nx); continue;
      }
    }
    // Next active-set pattern. A sign-feasible minimum can release the row
    // with the largest dual violation. Other loss/design branches retain the
    // existing bounded primal-dual repair.
    Pattern nx = pat; nx.step = pat.step + 1; nx.anchor = beta;
    bool changed = false;
    const VectorXd Db = D * beta;
    for (int i : Zc) if (!(pat.sign(i) * Db(i) > 0.0)) { nx.fused[i] = 1; nx.sign(i) = 0.0; changed = true; }
    int worst = -1; double worst_ratio = 1.0 + 1e-9;
    for (int i : Zuse) if (std::abs(z2(i)) > worst_ratio * lam) { worst_ratio = std::abs(z2(i)) / lam; worst = i; }
    if (worst >= 0) { nx.fused[worst] = 0; nx.sign(worst) = (z2(worst) > 0) - (z2(worst) < 0); changed = true; }
    if (changed) queue.push_back(nx);
  }
  return best;
}
#endif

}  // namespace sparsenal
