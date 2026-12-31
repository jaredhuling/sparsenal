#ifndef SPARSENAL_FUSED1D_EXACT_H
#define SPARSENAL_FUSED1D_EXACT_H
// Exact solver for the Gaussian 1-D fused lasso signal approximator (x = NULL,
// a chain difference operator), in O(p) operations per lambda.
//
// Problem. For y in R^p, observation weights w_i > 0 and a D whose rows are
// edges of a path graph, row r = c_r (e_a - e_b) with c_r != 0,
//   minimize  F(beta) = 1/2 sum_i w_i (beta_i - y_i)^2 + lambda sum_r |c_r| |beta_a - beta_b|.
// Listing the vertices of one path component in order v_1, ..., v_L and
// writing l_k = lambda |c| for the edge between v_k and v_{k+1}, the problem
// separates over components into
//   minimize  sum_k w_k/2 (b_k - y_k)^2 + sum_k l_k |b_{k+1} - b_k|.
//
// Dynamic programming for chain total variation goes back to Johnson (2013,
// doi:10.1080/10618600.2012.681238). For the weighted recurrence see
// Kolmogorov, Pock and Rolinek (2016, arXiv:1502.07770v3, Algorithm 2
// and Section 4.1). Here a knot stores changes to both slope and intercept.
// The recovered edge duals feed the package's certificate below. Put
//   F_1(b) = w_1/2 (b - y_1)^2,
//   M_k(b) = min_u F_k(u) + l_k |b - u|,     F_{k+1}(b) = M_k(b) + w_{k+1}/2 (b - y_{k+1})^2.
// Each F_k is convex with a continuous, strictly increasing, piecewise linear
// derivative F_k' (every piece has slope at least w_k > 0). For fixed b the
// minimizing u of F_k(u) + l_k |b - u| solves 0 in F_k'(u) + l_k d|b - u|, so
// with b-_k and b+_k the points where F_k' equals -l_k and +l_k,
//   u*(b) = min(max(b, b-_k), b+_k),
// and M_k'(b) = F_k'(u*(b)) clipped, that is -l_k left of b-_k, F_k'(b)
// between, +l_k right of b+_k. The minimizer of the whole problem is then
// b_L = the root of F_L', and b_k = min(max(b_{k+1}, b-_k), b+_k) backwards.
//
// F_k' is stored as its leftmost and rightmost affine pieces and a deque of
// knots, each carrying the change (da, db) of the affine piece a b + c at that
// point. Clipping pops knots from the two ends (each knot is pushed once and
// popped at most once) and pushes the two new knots b-_k and b+_k, and adding
// the next quadratic changes only the two end pieces, so a component of
// length L costs O(L) operations.
//
// Dual. With g = W (beta - y) and s_k = g_1 + ... + g_k along a component,
// z2 on the edge between v_k and v_{k+1} with coefficient alpha_k on v_k is
// -s_k / alpha_k, which solves g + D'z2 = 0 (s_L = 0 at the optimum); on an
// edge whose ends differ it is set to lambda sign(D beta)_r exactly (the DP
// guarantees |s_k| = l_k there up to rounding), and elsewhere clamped to
// [-lambda, lambda]. The point is then certified by genlasso_kkt, the
// package's generalized-lasso certificate, unchanged.
#include "genlasso_certificate.h"
#include "ssnal_engine_genlasso.h"   // GenlassoResult, genlasso_face_signature
#include "path_stop.h"
#include "solver_diagnostics.h"
#include <Eigen/SparseCore>
#include <vector>
#include <cmath>
#include <algorithm>

namespace sparsenal {

// A path-graph (chain) decomposition of D: the vertices of each component in
// order, and for each consecutive pair the row of D and its coefficient on the
// earlier vertex. Vertices without an edge are components of length one.
struct Fused1dChain {
  bool ok = false;
  std::vector<int> order;       // vertices, component after component (size p)
  std::vector<int> comp_start;  // start of each component in `order`, plus p
  std::vector<int> edge_row;    // edge_row[k]: row joining order[k], order[k+1]; -1 at a component end
  std::vector<double> edge_alpha;  // coefficient of that row on order[k]
};

// Recognizes D as the incidence matrix of a disjoint union of paths with any
// nonzero edge weights: every row has exactly two nonzeros of equal magnitude
// and opposite sign, every vertex has degree at most two, and there is no
// cycle (which also excludes repeated edges). Any other D returns ok = false.
inline Fused1dChain fused1d_detect_chain(const Eigen::SparseMatrix<double>& D) {
  Fused1dChain out;
  const int p = D.cols(), m = D.rows();
  if (p < 1) return out;
  const Eigen::SparseMatrix<double, Eigen::RowMajor> Dr(D);
  std::vector<int> ea(m), eb(m);
  std::vector<double> va(m);
  std::vector<int> deg(p, 0);
  std::vector<int> nb1(p, -1), nb2(p, -1);   // incident rows
  for (int r = 0; r < m; ++r) {
    int nz = 0, c[2] = {-1, -1}; double v[2] = {0.0, 0.0};
    for (Eigen::SparseMatrix<double, Eigen::RowMajor>::InnerIterator it(Dr, r); it; ++it) {
      if (it.value() == 0.0) continue;
      if (nz < 2) { c[nz] = (int)it.col(); v[nz] = it.value(); }
      ++nz;
    }
    if (nz != 2 || c[0] == c[1] || !std::isfinite(v[0]) || !std::isfinite(v[1])) return out;
    if (std::abs(v[0] + v[1]) > 1e-12 * std::max(std::abs(v[0]), std::abs(v[1]))) return out;
    ea[r] = c[0]; eb[r] = c[1]; va[r] = v[0];
    for (int e = 0; e < 2; ++e) {
      const int u = c[e];
      if (deg[u] >= 2) return out;
      (deg[u] == 0 ? nb1[u] : nb2[u]) = r;
      ++deg[u];
    }
  }
  std::vector<char> seen(p, 0);
  out.order.reserve(p); out.edge_row.assign(p, -1); out.edge_alpha.assign(p, 0.0);
  for (int s = 0; s < p; ++s) {
    if (seen[s] || deg[s] == 2) continue;   // start each path at an end
    out.comp_start.push_back((int)out.order.size());
    int u = s, prev_row = -1;
    while (true) {
      seen[u] = 1; out.order.push_back(u);
      const int r = (nb1[u] >= 0 && nb1[u] != prev_row) ? nb1[u]
                  : ((nb2[u] >= 0 && nb2[u] != prev_row) ? nb2[u] : -1);
      if (r < 0) break;
      const int v = ea[r] == u ? eb[r] : ea[r];
      if (seen[v]) return out;   // unreachable for degree <= 2 started at an end
      out.edge_row[out.order.size() - 1] = r;
      out.edge_alpha[out.order.size() - 1] = ea[r] == u ? va[r] : -va[r];
      prev_row = r; u = v;
    }
  }
  if ((int)out.order.size() != p) return out;   // a vertex left over lies on a cycle
  out.comp_start.push_back(p);
  out.ok = true;
  return out;
}

// Workspace for the dynamic program, reused across components and lambdas.
struct Fused1dWork {
  std::vector<double> kx, ka, kb, bm, bp;
  std::vector<double> yo, wo, lo, bo;      // data in chain order (fused1d_solve)
  void reserve(int L) {
    const std::size_t cap = 2 * (std::size_t)L + 4;
    if (kx.size() < cap) { kx.resize(cap); ka.resize(cap); kb.resize(cap); }
    if (bm.size() < (std::size_t)L) { bm.resize(L); bp.resize(L); }
  }
};

// Solves one component: y, w of length L, l of length L - 1 (all l_k > 0),
// writing the minimizer to b.
inline void fused1d_dp(int L, const double* y, const double* w, const double* l,
                       double* b, Fused1dWork& ws) {
  if (L <= 0) return;
  if (L == 1) { b[0] = y[0]; return; }
  ws.reserve(L);
  double* kx = ws.kx.data(); double* ka = ws.ka.data(); double* kb = ws.kb.data();
  double* bm = ws.bm.data(); double* bp = ws.bp.data();
  int lo = L + 2, hi = L + 2;   // knots occupy [lo, hi)
  double aL = w[0], cL = -w[0] * y[0], aR = aL, cR = cL;
  for (int k = 0; k + 1 < L; ++k) {
    const double lam = l[k];
    // b-_k: pop knots from the left while F' at the knot is <= -lam.
    while (lo < hi && aL * kx[lo] + cL <= -lam) { aL += ka[lo]; cL += kb[lo]; ++lo; }
    const double t = (-lam - cL) / aL;
    // b+_k: pop knots from the right while F' at the knot is >= lam.
    while (lo < hi && aR * kx[hi - 1] + cR >= lam) { --hi; aR -= ka[hi]; cR -= kb[hi]; }
    const double u = (lam - cR) / aR;
    bm[k] = t; bp[k] = u;
    // M_k' is the constant -lam left of t and +lam right of u.
    --lo; kx[lo] = t; ka[lo] = aL; kb[lo] = cL + lam;
    kx[hi] = u; ka[hi] = -aR; kb[hi] = lam - cR; ++hi;
    // Add w_{k+1}/2 (b - y_{k+1})^2 to every piece (only the ends are stored).
    const double wk = w[k + 1], wy = wk * y[k + 1];
    aL = wk; cL = -lam - wy; aR = wk; cR = lam - wy;
  }
  while (lo < hi && aL * kx[lo] + cL <= 0.0) { aL += ka[lo]; cL += kb[lo]; ++lo; }
  b[L - 1] = -cL / aL;
  for (int k = L - 2; k >= 0; --k) b[k] = std::min(std::max(b[k + 1], bm[k]), bp[k]);
}

// The solution and dual z2 (one entry per row of D) at one lambda.
struct Fused1dPoint { VectorXd beta, z2; };

inline Fused1dPoint fused1d_solve(const Fused1dChain& ch, const VectorXd& y,
    const VectorXd* w, int m, double lambda, Fused1dWork& ws) {
  const int p = y.size();
  Fused1dPoint out; out.beta.resize(p); out.z2 = VectorXd::Zero(m);
  std::vector<double>&yo = ws.yo, &wo = ws.wo, &lo = ws.lo, &bo = ws.bo;
  yo.resize(p); wo.resize(p); lo.resize(p); bo.resize(p);
  for (int k = 0; k < p; ++k) { yo[k] = y(ch.order[k]); wo[k] = w ? (*w)(ch.order[k]) : 1.0; }
  if (lambda > 0.0) {
    for (int k = 0; k < p; ++k) lo[k] = ch.edge_row[k] >= 0 ? lambda * std::abs(ch.edge_alpha[k]) : 0.0;
    for (std::size_t c = 0; c + 1 < ch.comp_start.size(); ++c) {
      const int s = ch.comp_start[c], L = ch.comp_start[c + 1] - s;
      // At or above the component's lambda_max the solution is the weighted
      // mean m: with s_k = sum_{i<=k} w_i (m - y_i), the all-fused point is
      // optimal iff |s_k| <= l_k for every edge, i.e. lambda >= max_k |s_k| / |alpha_k|.
      // Returning m directly avoids the cancellation -lambda + (c + lambda) of
      // the dynamic program, whose error grows like lambda eps.
      double sw = 0.0, swy = 0.0;
      for (int k = s; k < s + L; ++k) { sw += wo[k]; swy += wo[k] * yo[k]; }
      const double mean = swy / sw;
      double cum = 0.0, lmax = 0.0;
      for (int k = s; k + 1 < s + L; ++k) {
        cum += wo[k] * (mean - yo[k]);
        lmax = std::max(lmax, std::abs(cum) / std::abs(ch.edge_alpha[k]));
      }
      if (lambda >= lmax) { for (int k = s; k < s + L; ++k) bo[k] = mean; continue; }
      fused1d_dp(L, yo.data() + s, wo.data() + s, lo.data() + s, bo.data() + s, ws);
    }
  } else {
    bo = yo;
  }
  for (int k = 0; k < p; ++k) out.beta(ch.order[k]) = bo[k];
  // Dual along each component.
  for (std::size_t c = 0; c + 1 < ch.comp_start.size(); ++c) {
    double s = 0.0;
    for (int k = ch.comp_start[c]; k + 1 < ch.comp_start[c + 1]; ++k) {
      s += wo[k] * (bo[k] - yo[k]);
      const int r = ch.edge_row[k];
      const double alpha = ch.edge_alpha[k];
      const double db = alpha * (bo[k] - bo[k + 1]);   // (D beta)_r
      double z;
      if (db > 0.0) z = lambda;
      else if (db < 0.0) z = -lambda;
      else z = std::min(std::max(-s / alpha, -lambda), lambda);
      out.z2(r) = z;
    }
  }
  return out;
}

// Accuracy of a denoising point from its own dual, in one O(p) pass. The
// relative duality gap (the bound of R/genlasso-gap.R, construction (C) for a diagonal
// design, with the dual already exact). Objective, with A = diag(sqrt(w)),
//   F(beta) = 1/2 sum w (y - beta)^2 + lam1 ||beta||_1 + lam ||D beta||_1.
// With z1, z2 clipped into their boxes, v = W (y - beta), e = v - z1 - D'z2
// and q = e / sqrt(w), theta = sqrt(w)(y - beta) - q satisfies
// A'theta = z1 + D'z2 exactly (up to the rounding of the products, the
// backward error the R certificate also accepts), so theta is dual feasible
// and weak duality gives
//   F(beta) - F* <= F(beta) - G(theta)
//     = 1/2 ||q||^2 + sum_j (lam1 |beta_j| - z1_j beta_j) + sum_r (lam |Db_r| - z2_r Db_r),
// every term nonnegative. No completion of z2 onto row(D) is needed because
// D'z2 is formed from z2 itself. Returned relative to F (0 when both are 0).
//
// The same pass forms genlasso_kkt (inst/include/genlasso_certificate.h), whose
// terms are maxima and sums over the same rows, and the weighted residual sum
// of squares. Separate passes cost more than the solve itself.
struct Fused1dAudit { double kkt, gap, rss; };
inline Fused1dAudit fused1d_audit(const Fused1dChain& ch, const VectorXd& beta, const VectorXd& y,
    const VectorXd* w, const VectorXd* z1, const VectorXd& z2, double lam1, double lam, double Atb_scale) {
  const double inf = std::numeric_limits<double>::infinity();
  auto clip = [](double v, double t) { return std::min(std::max(v, -t), t); };
  auto prox = [](double v, double t) { return std::copysign(std::max(0.0, std::abs(v) - t), v); };
  const int p = (int)beta.size();
  double bmax = 0.0, dmax = 0.0, station = 0.0, pb = 0.0, pd = 0.0, f1 = 0.0, f2 = 0.0;
  double rss = 0.0, pen = 0.0, comp = 0.0, bound = 0.0;
  double flow = 0.0, flowc = 0.0;    // entry of D'z2 from the preceding edge, as given and clipped
  for (int k = 0; k < p; ++k) {
    const int j = ch.order[k], r = ch.edge_row[k];
    const double bj = beta(j), wj = w ? (*w)(j) : 1.0, d = y(j) - bj, z1j = z1 ? (*z1)(j) : 0.0;
    double dtz = flow, dtzc = flowc;
    flow = flowc = 0.0;
    if (r >= 0) {
      const double al = ch.edge_alpha[k], zr = z2(r), zc = clip(zr, lam), Db = al * (bj - beta(ch.order[k + 1]));
      dtz += al * zr; dtzc += al * zc;
      flow = -al * zr; flowc = -al * zc;
      const double t = std::max(0.0, lam * std::abs(Db) - zc * Db);
      dmax = std::max(dmax, std::abs(Db));
      pd = std::max(pd, std::abs(Db - prox(Db + zr, lam)));
      f2 = std::max(f2, std::abs(zr) - lam);
      pen += lam * std::abs(Db); comp += t; bound += t;
    }
    const double z1c = clip(z1j, lam1), t = std::max(0.0, lam1 * std::abs(bj) - z1c * bj);
    const double q = wj * d - z1c - dtzc;
    bmax = std::max(bmax, std::abs(bj));
    station = std::max(station, std::abs(z1j + dtz - wj * d));
    pb = std::max(pb, std::abs(bj - prox(bj + z1j, lam1)));
    f1 = std::max(f1, std::abs(z1j) - lam1);
    rss += wj * d * d;
    pen += lam1 * std::abs(bj); comp += t; bound += t + 0.5 * q * q / wj;
  }
  Fused1dAudit out{inf, inf, rss};
  if (!beta.allFinite() || !z2.allFinite() || (z1 && !z1->allFinite()) || !std::isfinite(rss)) return out;
  const double F = 0.5 * rss + pen;
  double kkt = std::max(station / (1.0 + bmax + Atb_scale), std::max(pb / (1.0 + bmax), pd / (1.0 + dmax)));
  kkt = std::max(kkt, std::max(f1 / (1.0 + lam1), f2 / (1.0 + lam)));
  kkt = std::max(kkt, comp / (1.0 + F));
  if (std::isfinite(kkt)) out.kkt = kkt;
  if (std::isfinite(F) && std::isfinite(bound)) out.gap = F > 0.0 ? bound / F : (bound == 0.0 ? 0.0 : inf);
  return out;
}

// Path over lambda with the generalized-lasso engine's per-point certificate,
// stop rules and faces (ssnal_genlasso_path): genlasso_kkt with Atb_scale =
// max |W y| and the weighted loss, df/ever-active from the nonzero mask, the
// deviance sum w (beta - y)^2, and should_stop with the first-face hold.
//
// gamma > 0 (lam1 = gamma lambda) requires equal observation weights c (w
// null means c = 1). Let beta0 solve the gamma = 0 problem, so
// c (beta0 - y) + D'z2 = 0, and put beta = S(beta0, lam1 / c), z1 =
// c (beta0 - beta). Then c (beta - y) + z1 + D'z2 = 0, |z1| <= lam1 with
// z1 = lam1 sign(beta_j) where beta_j != 0, and z2 stays a subgradient
// because soft-thresholding by one common amount is monotone and keeps the
// sign of every difference or makes it zero (the argument of
// genlasso_soft_threshold.h). With unequal weights the thresholds would differ by
// coordinate and break fused blocks, so the caller refuses that case.
inline std::vector<GenlassoResult> fused1d_path(const Fused1dChain& ch,
    const VectorXd& y, const Eigen::SparseMatrix<double>& D, const VectorXd& lambda,
    double tol, PathStop& stop, const VectorXd* w, double gamma,
    std::vector<Fused1dAudit>& audits) {
  const int p = y.size(), m = D.rows();
  const VectorXd wy = w ? VectorXd(w->cwiseProduct(y)) : y;
  const double Atb_scale = p ? wy.cwiseAbs().maxCoeff() : 0.0;
  const double cw = (w && p) ? (*w)(0) : 1.0;   // the common weight when gamma > 0
  Fused1dWork ws;
  std::vector<char> seen(p, 0);
  std::vector<GenlassoResult> out;
  for (int j = 0; j < lambda.size(); ++j) {
    DiagnosticPoint diagnostic_point(j);
    diag_algorithm(Algorithm::fused1d_exact);
    const double lam = lambda(j), lam1 = gamma * lam;
    Fused1dPoint pt = fused1d_solve(ch, y, w, m, lam, ws);
    VectorXd z(p + m); z.head(p).setZero(); z.tail(m) = pt.z2;
    if (gamma > 0.0) {
      const double t = lam1 / cw;
      const VectorXd b0 = pt.beta;
      pt.beta = b0.unaryExpr([t](double v) {
        const double a = std::abs(v) - t;
        return a > 0.0 ? std::copysign(a, v) : 0.0;
      });
      z.head(p) = cw * (b0 - pt.beta);
    }
    VectorXd z1;
    if (gamma > 0.0) z1 = z.head(p);
    const Fused1dAudit au = fused1d_audit(ch, pt.beta, y, w, gamma > 0.0 ? &z1 : nullptr, pt.z2, lam1, lam, Atb_scale);
    const double kkt = au.kkt;
    audits.push_back(au);
    int df = 0;
    for (int i = 0; i < p; ++i) if (pt.beta(i) != 0.0) { ++df; seen[i] = 1; }
    int ever_active = 0;
    for (int i = 0; i < p; ++i) ever_active += seen[i];
    const auto face = genlasso_face_signature(z, p, lam1, lam);
    out.push_back(GenlassoResult{std::move(pt.beta), std::move(z), kkt, 0});
    if (stop.should_stop(df, ever_active, au.rss, kkt <= tol, stop.first_face(face, kkt <= tol))) break;
  }
  return out;
}

}  // namespace sparsenal
#endif
