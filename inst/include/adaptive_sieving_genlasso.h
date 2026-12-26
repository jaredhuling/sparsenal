#ifndef SPARSENAL_ADAPTIVE_SIEVING_GENLASSO_H
#define SPARSENAL_ADAPTIVE_SIEVING_GENLASSO_H

#include "sparsenal_types.h"
#include "genlasso_reduce.h"
#include "null_basis.h"
#include "ssnal_engine_genlasso.h"
#include <Eigen/SparseCore>
#include <Eigen/SparseQR>
#include <vector>
#include <algorithm>
#include <cmath>

namespace sparsenal {

// ---------------------------------------------------------------------------
// Adaptive Sieving (AS) for the generalized lasso
//   min_beta  1/2 ||A beta - b||^2 + lambda ||D beta||_1     (gamma = 0).
//
// AS carries a working set I of ACTIVE D-rows (rows allowed a nonzero jump).
// Inactive rows are hard-constrained (D beta)_{Ic} = 0 via beta = N gamma where
// N spans null(D_{Ic}) (genlasso_reduce). The reduced problem
//   min_gamma 1/2 ||(A N) gamma - b||^2 + lambda ||(D_I N) gamma||_1
// is itself a smaller generalized lasso, solved by the EXISTING engine
// (ssnal_genlasso_one). We then CERTIFY optimality on the FULL problem via the
// true relative-KKT residual (same formula as the engine) and GROW I on any
// violation until clean. Termination on the FULL KKT residual is the exactness
// anchor: AS == full-solve regardless of violation-ranking quality.
//
// This is a DEDICATED driver (not the lasso as_solve_path): the genlasso reduced
// primal is gamma (length k, unrelated to the working-set indices), whereas the
// lasso driver warm-starts the reduced primal as beta restricted to I. Keeping a
// separate driver leaves LassoSievePolicy and as_solve_path byte-for-byte intact.
// ---------------------------------------------------------------------------

struct GenlassoPathResult {
  MatrixXd beta;          // p x nl
  VectorXd kkt;           // full relative-KKT residual per lambda
  VectorXd deviance;      // per-lambda Gaussian RSS ||A beta - b||^2 (raw scale,
                           // same convention as ssnal_genlasso_path). Gated on
                           // stop.needs_deviance() (see the per-lambda loop
                           // below): computed only when a devmax/fdev rule can
                           // actually fire, mirroring ssnal_genlasso_path.
  std::vector<int> iter;  // total inner outer-iterations across AS rounds per lambda
  int nfit = -1;           // lambdas actually solved; -1 => all (mirrors
                           // GlmPathResult::nfit in adaptive_sieving_glm.h)
  std::vector<unsigned long long> face;  // face signature per solved lambda
                           // (PathStop::first_face), for the R-side stop rule
                           // on the returned points
};

// ---------------------------------------------------------------------------
// GenlassoSievePolicy: owns A, b, D and the persistent factorizations. Methods
// mirror the LassoSievePolicy concept (init_set / reduce / solve_reduced /
// expand / violations / grow) plus full_kkt for the exactness-anchoring stop.
// ---------------------------------------------------------------------------
struct GenlassoSievePolicy {
  MatrixXd A;
  VectorXd b;
  Eigen::SparseMatrix<double> D;     // m x p
  Eigen::SparseMatrix<double> Dt;    // p x m (hoisted once)
  GraphRows graph_rows;              // incidence rows: Laplacian dual recovery
  VectorXd Atb;
  double Atb_scale;
  int n_, p_, m_;

  GenlassoSievePolicy(const MatrixXd& A_, const VectorXd& b_,
                      const Eigen::SparseMatrix<double>& D_)
      : A(A_), b(b_), D(D_), Dt(D_.transpose()),
        Atb(A_.transpose() * b_), n_(A_.rows()), p_(A_.cols()), m_(D_.rows()) {
    Atb_scale = Atb.cwiseAbs().maxCoeff();
    graph_rows.init(D);
  }

  int p() const { return p_; }
  int m() const { return m_; }

  // full gradient g = A^T (A beta - b). beta has few nonzeros only when N is
  // sparse-ish, but beta = N gamma is generally dense, so just do the matvec.
  VectorXd full_gradient(const VectorXd& beta_full) const {
    return A.transpose() * (A * beta_full) - Atb;
  }

  // reduce(I) -> N, AN, DIN via genlasso_reduce.
  GenlassoReduced reduce(const std::vector<int>& I) const {
    return genlasso_reduce(A, D, I);
  }

  // solve the reduced genlasso (lam1 = 0 for gamma = 0) warm-started in gamma, z.
  GenlassoResult solve_reduced(const GenlassoReduced& red, double lam,
                               VectorXd& gamma_warm, VectorXd& z_warm,
                               double& sigma, double tol,
                               int max_outer, int max_inner) const {
    const int k = (int)red.AN.cols();
    const int mi = (int)red.DIN.rows();
    // size warm starts to (k, k + mi); reuse if already sized, else cold.
    if (gamma_warm.size() != k) gamma_warm = VectorXd::Zero(k);
    if (z_warm.size() != k + mi) z_warm = VectorXd::Zero(k + mi);
    GenlassoResult r = ssnal_genlasso_one(red.AN, b, red.DIN, /*lam1=*/0.0, /*lam2=*/lam,
                                          gamma_warm, z_warm, sigma, tol,
                                          max_outer, max_inner);
    // GenlassoResult has no sigma field; the engine ramps sigma internally from
    // the passed sigma0 each call, so we keep the caller's sigma as-is.
    gamma_warm = r.beta; z_warm = r.z; (void)sigma;
    return r;
  }

  // expand: beta = N gamma (length p).
  VectorXd expand(const GenlassoReduced& red, const VectorXd& gamma) const {
    return red.N * gamma;
  }

  // ----- FULL relative-KKT residual (the exactness anchor). gamma = 0, so the
  //   l1-on-identity contribution z1 = 0; stationarity is A^T(A beta - b) + D^T z2
  //   = 0 with |z2| <= lam (box) and z2 = lam*sign(D beta) on active rows.
  //
  //   CRITICAL: the active-row duals z2_I are NOT free — the reduced solve already
  //   pinned them to the box (z2_i = lam*sign((D beta)_i) on jumps). We FIX those
  //   and recover ONLY the dropped-row duals z2_Ic from the residual stationarity
  //   D_Ic^T z2_Ic = -g - D_I^T z2_I. Recovering all of z2 by an unconstrained
  //   min-norm LS would let a wrong beta be certified optimal (the LS would shrink
  //   the residual regardless of complementary slackness) — that masked a wrong
  //   first-lambda solution for general D. With z2_I fixed the residual is the
  //   true stationarity gap and the dropped-row |z2_Ic| > lam are the violators.
  //   z2_active (length |I|, in the order of I) comes from the reduced solve's dual.
  //   Normalized by 1 + ||beta||_inf + ||A^T b||_inf (identical to ssnal_genlasso_one).
  double full_kkt(const VectorXd& beta_full, double lam,
                  const std::vector<int>& I, const VectorXd& z2_active,
                  VectorXd& z2_full) const {
    const VectorXd resid = A * beta_full - b;
    VectorXd g = A.transpose() * resid;             // A^T(A beta - b)
    recover_z2(g, beta_full, lam, I, z2_active, z2_full);
    return genlasso_kkt(beta_full,g,D,VectorXd::Zero(p_),z2_full,0.0,lam,Atb_scale,
                        0.5 * resid.squaredNorm());
  }

  // recover z2 (length m): active rows i in I are FIXED to z2_active; dropped rows
  // are recovered by min-norm LS of D_Ic^T z2_Ic = -g - D_I^T z2_I. Chains use
  // this too: a closed-form suffix sum of g re-derives the active-row duals as
  // well, and the reduced solve's stationarity error then accumulates along the
  // whole path, leaving active duals just outside the box (|z2|/lam = 1 + 1e-6
  // at n = 200, p = 1024). The complementarity term divides that absolute
  // error, about 1e-6 lam, by 1 + max|D beta| rather than by lam, so the full
  // KKT read about 1e-2 and the original-problem polish ran at nearly every lambda.
  void recover_z2(const VectorXd& g, const VectorXd& beta_full, double /*lam*/,
                  const std::vector<int>& I, const VectorXd& z2_active,
                  VectorXd& z2) const {
    z2.setZero(m_);
    std::vector<char> inI(m_, 0);
    for (int t = 0; t < (int)I.size(); ++t) { inI[I[t]] = 1; z2(I[t]) = z2_active(t); }
    // general D: active rows are FIXED (z2_I, set above). Recover the dropped-row
    // duals z2_Ic from the residual stationarity D_Ic^T z2_Ic = -g - D_I^T z2_I via
    // least-squares on D_Ic^T (p x |Ic|). SparseQR.solve gives the LS solution; on
    // an inconsistent rhs (I missing an active row) the LS residual surfaces as the
    // KKT gap, and an over-large recovered |z2_Ic| surfaces as a box violation —
    // either way AS keeps growing I until the FULL KKT is clean. Building the
    // |Ic|-column subproblem each round is O(nnz); the QR is on a fixed-D submatrix.
    std::vector<int> Ic; Ic.reserve(m_);
    for (int i = 0; i < m_; ++i) if (!inI[i]) Ic.push_back(i);
    if (Ic.empty()) return;        // all rows active: z2 fully pinned above.
    // rhs = -g - D_I^T z2_I  (D_I^T z2_I = Dt * z2 since z2 currently holds only z2_I).
    VectorXd rhs = -g - Dt * z2;
    // Incidence rows: the same least-squares solution through the Laplacian
    // of the dropped edges (incidence_ls_dual); otherwise the sparse QR below.
    VectorXd zl;
    if (incidence_ls_dual(graph_rows, Ic, p_, rhs, zl)) {
      for (int c = 0; c < (int)Ic.size(); ++c) z2(Ic[c]) = zl(c);
      return;
    }
    // D_Ic^T = columns of Dt indexed by Ic (Dt is p x m).
    Eigen::SparseMatrix<double> DicT(p_, (int)Ic.size());
    {
      std::vector<Eigen::Triplet<double>> trip; trip.reserve(Dt.nonZeros());
      for (int c = 0; c < (int)Ic.size(); ++c)
        for (Eigen::SparseMatrix<double>::InnerIterator it(Dt, Ic[c]); it; ++it)
          trip.emplace_back((int)it.row(), c, it.value());
      DicT.setFromTriplets(trip.begin(), trip.end());
      DicT.makeCompressed();
    }
    Eigen::SparseQR<Eigen::SparseMatrix<double>, Eigen::COLAMDOrdering<int>> qr;
    qr.compute(DicT);
    VectorXd zic = qr.solve(rhs);
    for (int c = 0; c < (int)Ic.size(); ++c) z2(Ic[c]) = zic(c);
  }

  // init_set: first lambda -> rows already violated at lambda (cheap seed from
  // g at beta = 0); subsequent lambda -> carry the previous converged I plus any
  // newly violated rows. prev_I is the realized working set from the last lambda.
  std::vector<int> init_set(const std::vector<int>& prev_I,
                            const VectorXd& z2_prev, double lam) const {
    std::vector<char> inI(m_, 0);
    std::vector<int> I;
    for (int i : prev_I) if (!inI[i]) { inI[i] = 1; I.push_back(i); }
    // seed any row whose recovered dual exceeds the (smaller) new box.
    const double vthr = lam * (1.0 + 1e-9);
    if (z2_prev.size() == m_) {
      std::vector<std::pair<double,int>> cand;
      for (int i = 0; i < m_; ++i)
        if (!inI[i] && std::abs(z2_prev(i)) > vthr)
          cand.push_back({std::abs(z2_prev(i)), i});
      std::sort(cand.begin(), cand.end(), std::greater<>());
      for (auto& c : cand) { inI[c.second] = 1; I.push_back(c.second); }
    }
    std::sort(I.begin(), I.end());
    return I;
  }

  // violations: rows i not in I with |z2_i| > lam (box-infeasible), ranked worst-first.
  std::vector<int> violations(const VectorXd& z2, const std::vector<char>& inI,
                              double lam) const {
    const double vthr = lam * (1.0 + 1e-9);
    std::vector<int> viol;
    for (int i = 0; i < m_; ++i)
      if (!inI[i] && std::abs(z2(i)) > vthr) viol.push_back(i);
    std::sort(viol.begin(), viol.end(),
        [&](int a, int c) { return std::abs(z2(a)) > std::abs(z2(c)); });
    return viol;
  }

  // grow: add worst violators, geometric-doubling cap at current |I| (>=1).
  std::vector<int> grow(const std::vector<int>& I,
                        const std::vector<int>& viol_in) const {
    std::vector<int> viol = viol_in;
    const int cap = std::max((int)I.size(), 1);
    if ((int)viol.size() > cap) viol.resize(cap);
    return viol;
  }
};


// ---------------------------------------------------------------------------
// Genlasso AS path driver. Mirrors as_solve_path's loop structure but with the
// gamma/z reduced warm state and the FULL-KKT termination.
// ---------------------------------------------------------------------------
inline GenlassoPathResult as_genlasso_solve_path(
    const GenlassoSievePolicy& pol, const VectorXd& lambda,
    double sigma_init, double tol, int max_outer, int max_inner,
    const Eigen::MatrixXd& warm_beta = Eigen::MatrixXd(),
    PathStop stop = PathStop(),
    // Continuation of a predicted prefix (genlasso_predictor.h): its last
    // point seeds the working set (knot rows) and the duals, `seen0` is its
    // ever-active mask, and j0 is the index of lambda(0) for diagnostics.
    const VectorXd* x0 = nullptr, const VectorXd* z0 = nullptr,
    const std::vector<char>* seen0 = nullptr, int j0 = 0) {
  const int p = pol.p();
  const int m = pol.m();
  const int nl = (int)lambda.size();

  GenlassoPathResult out;
  out.beta = MatrixXd::Zero(p, nl);
  out.kkt = VectorXd::Zero(nl);
  out.deviance = VectorXd::Zero(nl);
  out.iter.assign(nl, 0);
  // Ever-active mask for pmax: columns nonzero at ANY lambda solved so far
  // (mirrors ssnal_genlasso_path / glm_as_solve_path).
  std::vector<char> seen = (seen0 && (int)seen0->size() == p) ? *seen0 : std::vector<char>(p, 0);

  // Optional external warm start: when warm_beta is p x nl, column j seeds the
  // initial working set for lambda_j from the active D-rows of warm_beta.col(j)
  // (rows where |D beta| is nonzero). This is a valid warm start; the reduced
  // gamma is then re-derived cold for the seeded working set (the FULL-KKT
  // termination preserves exactness regardless of the initial working set, so
  // seeding only the active-row choice is sufficient). Empty -> fully inert.
  const bool use_warm = (warm_beta.cols() == nl && warm_beta.rows() == p);
  const double warm_jump_thr = 1e-9;

  std::vector<int> I_prev;            // empty at the first lambda
  VectorXd z2_prev = VectorXd::Zero(m);
  if (x0 && x0->size() == p) {
    const VectorXd Dx0 = pol.D * (*x0);
    for (int i = 0; i < m; ++i) if (std::abs(Dx0(i)) > warm_jump_thr) I_prev.push_back(i);
  }
  if (z0 && z0->size() == p + m) z2_prev = z0->tail(m);
  VectorXd gamma_warm, z_red_warm;    // reduced primal/dual carried across lambda
  double sigma = sigma_init;

  for (int j = 0; j < nl; ++j) {

    DiagnosticPoint diagnostic_point(j + j0);
    const double lam = lambda(j);
    std::vector<int> I = pol.init_set(I_prev, z2_prev, lam);
    if (use_warm) {
      // Seed the working set from D beta_warm's nonzero (active jump) rows. Union
      // with init_set's seed; the violator recheck grows it to exactness anyway.
      VectorXd Dbeta = pol.D * warm_beta.col(j);
      std::vector<char> inI0(m, 0);
      for (int i : I) inI0[i] = 1;
      for (int i = 0; i < m; ++i)
        if (!inI0[i] && std::abs(Dbeta(i)) > warm_jump_thr) { inI0[i] = 1; I.push_back(i); }
      std::sort(I.begin(), I.end());
      // Force a cold reduced gamma/z for the seeded working set (size changed).
      gamma_warm = VectorXd();
      z_red_warm = VectorXd();
    }
    std::vector<char> inI(m, 0);
    for (int i : I) inI[i] = 1;

    int total_iter = 0;
    VectorXd beta_full = VectorXd::Zero(p);
    VectorXd z2_full = VectorXd::Zero(m);
    GenlassoReduced red;
    double kkt = std::numeric_limits<double>::infinity();

    while (true) {

      diag_work(Work::sieve_rounds); diag_algorithm(Algorithm::adaptive_sieving);
      red = pol.reduce(I);
      // warm-restart gamma/z when k changed (I grew): the carried warm is sized to
      // the previous k; solve_reduced re-zeros on size mismatch.
      // The engine normalizes its KKT by 1 + ||gamma|| + ||(AN)^T b||_inf, and the
      // columns of AN sum whole fused segments, so a reduced residual at tol can
      // sit far above tol on the full scale 1 + ||beta|| + ||A^T b||_inf. Tighten
      // the reduced target by the ratio of the two data scales.
      // k = 0 (null(D_Ic) = {0}, e.g. full-rank D with I empty): no data scale.
      const double red_scale = red.AN.cols() > 0
          ? (red.AN.transpose() * pol.b).cwiseAbs().maxCoeff() : 0.0;
      const double tol_red = tol * std::min(1.0, (1.0 + pol.Atb_scale) / (1.0 + red_scale));
      GenlassoResult r = pol.solve_reduced(red, lam, gamma_warm, z_red_warm,
                                           sigma, tol_red, max_outer, max_inner);
      total_iter += r.outer;
      beta_full = pol.expand(red, r.beta);

      // active-row duals from the reduced solve: r.z = [z1_reduced (k); z2_reduced
      // (|DIN rows| = |I|)]; the tail is z2 on the active D-rows, in I's (sorted)
      // order (genlasso_reduce's rowSubset preserves the order of I).
      const int nI = (int)I.size();
      VectorXd z2_active = (nI > 0) ? VectorXd(r.z.tail(nI)) : VectorXd();
      kkt = pol.full_kkt(beta_full, lam, I, z2_active, z2_full);
      std::vector<int> viol = pol.violations(z2_full, inI, lam);

      // DONE iff no box-feasibility violation on any dropped row (|z2_i| <= lam).
      // Stationarity (kkt) and box-feasibility are INDEPENDENT: with z2_I fixed and
      // z2_Ic recovered by LS, a wrong working set can yield a near-zero stationarity
      // residual (the LS shrinks it) while a dropped active row sits at |z2| >> lam.
      // Breaking on kkt < tol alone certified a wrong beta at near-zero lambda (all
      // D-rows active, but I empty). The violation grow is the exactness anchor: we
      // keep adding violated rows until none remain, which forces I to cover every
      // active D-row, at which point beta = full-solve. kkt is recorded (the engine's
      // residual) but does NOT gate the loop.
      if (viol.empty()) break;      // clean: no box violations -> normal termination
      std::vector<int> add = pol.grow(I, viol);
      bool grew = false;
      for (int i : add) if (!inI[i]) { inI[i] = 1; I.push_back(i); grew = true; }
      // viol is non-empty here (checked above); failing to grow would silently
      // certify an infeasible solution. Logically unreachable today, but guard it.
      if (!grew)
        Rcpp::stop("AS genlasso: working set failed to grow with unresolved violations");
      std::sort(I.begin(), I.end());
      // I changed -> reduced dim changes; force cold gamma/z next solve.
      gamma_warm = VectorXd();
      z_red_warm = VectorXd();
    }

    // Null-space expansion and inactive-dual reconstruction can amplify a
    // reduced residual. If the expanded point misses the requested full KKT,
    // polish the original problem with this warm primal/dual. The final gate
    // remains the complete certificate; this never accepts an inexact point.
    if (!std::isfinite(kkt) || kkt>tol) {
      diag_work(Work::original_problem_polish);
      VectorXd z=VectorXd::Zero(p+m); z.tail(m)=z2_full;
      const auto full=ssnal_genlasso_one(pol.A,pol.b,pol.D,0.0,lam,
          beta_full,z,sigma,tol,max_outer,max_inner);
      beta_full=full.beta; z2_full=full.z.tail(m); kkt=full.kkt;
      total_iter+=full.outer;
    }
    out.beta.col(j) = beta_full;
    out.kkt(j) = kkt;
    // Raw-scale Gaussian RSS, matching ssnal_genlasso_path's dense-mode
    // formula (pol.A/pol.b are the same raw, unstandardized design/response
    // the oracle path solves on -- the penalty differs, the loss does not).
    // Gated on stop.needs_deviance() (see GenlassoPathResult): computed only
    // when a devmax/fdev rule can actually fire.
    const double dev = stop.needs_deviance()
        ? (pol.A * beta_full - pol.b).squaredNorm() : 0.0;
    out.deviance(j) = dev;
    out.iter[j] = total_iter;

    // Path-stop bookkeeping, threaded into AS's own per-lambda loop (mirrors
    // glm_as_solve_path in adaptive_sieving_glm.h). This sits at the END of
    // the OUTER per-lambda body, AFTER the inner sieving while-loop above has
    // certified this lambda against the FULL KKT (viol.empty() at loop exit)
    // -- never inside the inner rounds, which would abandon a lambda
    // mid-certification and return an uncertified beta_full/z2_full. df and
    // ever_active are computed on beta_full, the FULL length-p expanded
    // coefficient vector (beta_full = N * gamma, scattered back from the
    // reduced working-set solve via pol.expand), NOT on the reduced gamma or
    // the working set I -- I indexes active D-ROWS, not beta coordinates, so
    // counting nonzeros of the reduced primal would not even be the right
    // shape, let alone systematically undercount df/ever_active the way the
    // GLM AS driver's working-set-vs-full-vector trap does.
    {
      int df = 0;
      for (int i = 0; i < p; ++i)
        if (beta_full(i) != 0.0) { ++df; seen[i] = 1; }
      int ever_active = 0;
      for (int i = 0; i < p; ++i) ever_active += seen[i];
      // Face from the D-row duals (gamma = 0 here); see PathStop::first_face.
      unsigned long long face = 1469598103934665603ULL;
      { VectorXd zf(p + m); zf.head(p).setZero(); zf.tail(m) = z2_full;
        face = genlasso_face_signature(zf, p, 0.0, lambda(j)); }
      out.face.push_back(face);
      if (stop.should_stop(df, ever_active, dev, kkt <= tol, stop.first_face(face, kkt <= tol))) { out.nfit = j + 1; break; }
    }

    I_prev = I;
    z2_prev = z2_full;
  }
  return out;
}

}  // namespace sparsenal

#endif  // SPARSENAL_ADAPTIVE_SIEVING_GENLASSO_H
