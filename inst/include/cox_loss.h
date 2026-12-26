#ifndef SPARSENAL_COX_LOSS_H
#define SPARSENAL_COX_LOSS_H
// Cox proportional hazards loss (Breslow or Efron ties, case weights, strata) as a
// loss in the linear predictor, for the linear-predictor driver eta_solve_one
// (eta_solve.h).
//
// Data are held in SORTED order: by stratum, then time ascending, then status
// descending (deaths first inside a tie block). Every vector passed to or
// returned by this class (eta, gradient, rows of the weighted design) is in
// that order; the caller sorts the design rows and the offset once.
//
// Notation. Subject m has weight v_m >= 0, status d_m, linear predictor eta_m
// (offset included) and a_m = v_m exp(eta_m). Within a stratum the Breslow
// risk set of the distinct event time starting at sorted index s is the
// suffix {l >= s}, S_{>=m} = sum_{l >= m} a_l and S_{>m} = S_{>=m+1} (zero for
// the last subject of a stratum). For each tie block k (first index s_k) W_k
// is the sum of the death weights in the block. The negative log partial
// likelihood is
//   l(eta) = sum_k [ W_k log S_{>=s_k} - sum_{i in D_k} v_i eta_i ],
// and its infimum is c_sat = sum_k W_k log W_k (Jensen's inequality per
// block, Section 2.1), so the loss handed to the driver,
//   L(eta) = (l(eta) - c_sat) / n,
// is convex, nonnegative, with infimum 0: the convex-link duality gap of
// glm_lasso_certificate.h applies without an intercept. With the weights
// rescaled to sum to n (the R caller), L + lambda P is the objective of
// glmnet, ncvsurv and grpsurv.
//
// Efron ties. For a tie block with d >= 2 deaths of positive weight let E be
// the sum of a over its deaths, R the sum of a over the later sorted rows of
// the stratum (S = R + E), wb = W / d, f_r = 1 - r / d and S_r = R + f_r E.
// The block's term W log S is replaced by wb sum_{r < d} log S_r, the form of
// survival::coxph(ties = "efron"), and its part of c_sat by
// W log W + wb (log d! - d log d), the infimum of the term (R = 0, a
// proportional to v on the deaths). Blocks with one death are the same for
// both methods, so without ties the two losses are identical.
//   Gradient. Lambda grows by sum_r wb / S_r over the block for the rows after
// its deaths; for its deaths the increment is sum_r wb f_r / S_r.
//   Factor. H is the Laplacian of a graph whose edge weights a_i a_j q depend
// only on whether i and j are deaths of the current block: with
// q0 = Lambda_before / S, q_DD = q0 + sum_r wb f_r^2 / S_r^2 and
// q_DR = q0 + sum_r wb f_r / S_r^2. Eliminating a death multiplies q_DD and
// q_DR by the same number, so rho = q_DD / q_DR is constant within the block.
// With U_{>i} = R + rho sum_{later deaths} a and U_{>=i} = U_{>i} + rho a_i the
// row of a death i of the block is
//   sqrt(gamma_i) (e_i - (rho a on the later deaths, a on the later rows) / U_{>i}),
//   gamma_i = h_i U_{>i} / U_{>=i},
// that is, the Breslow row with the weights of the block's deaths multiplied
// by rho. After the block the edge weight among the remaining rows is
// Lambda_after / R, the Breslow form again. B keeps n rows, and the terms
// added are all positive.
//
// Gradient (Section 2.2): dl/deta_m = a_m Lambda_m - v_m d_m with
// Lambda_m = sum_{k : s_k <= m} W_k / S_{>=s_k}, a forward cumulative sum per
// stratum. h_m = a_m Lambda_m. Hessian diagonal H_mm = h_m - a_m^2 Q_m with
// Q_m = sum_{k : s_k <= m} W_k / S_{>=s_k}^2 (glmnet's working weight).
//
// Exact Hessian factor (Section 2.4): H = B'B with row m of B equal to
// sqrt(gamma_m) (e_m - a 1_{>m} / S_{>m}), gamma_m = h_m S_{>m} / S_{>=m}.
// Row m of B A is sqrt(gamma_m) (A_m - Abar_{>m}), Abar_{>m} the a-weighted
// mean of the later rows of the stratum: one reverse cumulative sum per column
// (O(np)). B 1 = 0 within each stratum, so no intercept or centering enters.
// The Newton model of L at eta0 is
//   L(eta0) + g'D + (1/2n) D'H D,  g = grad l / n,  D = A (x - x0),
// and with r solving B'r = grad l (a forward recursion, solve_t) it equals,
// up to a constant, (1/2) ||Atil x - btil||^2 with
//   Atil = B A / sqrt(n),  btil = Atil x0 - r / sqrt(n),
// the subproblem form the GLM inner step consumes. A stale factor (frozen
// weights) with a fresh gradient keeps the exact linear term, because the
// range of B' (the complement of the stratum indicators and the subjects with
// h_m = 0, which do not depend on eta) contains grad l, with one exception:
// when gamma_m underflows to 0 for a subject that is not the last of its
// stratum with a positive weight (subject m outweighs every later subject of
// its stratum by about e^709 or more, or a_m itself underflows, e.g. through
// extreme offsets), the equation of row m is lost and B'r = grad l has no
// solution in floating point. working_response() then reports failure (its
// residual check) and the driver takes that window with the diagonal model.
//
// Diagonal model (SPARSENAL_NO_COX_EXACT_HESSIAN=1, Section 2.3):
// diag(h) - sum_s h_s h_s' / 1'h_s over the strata s, which majorizes H (a
// weighted covariance argument within each stratum; H is block diagonal by
// stratum), i.e. the GLM construction with working weights h and one profiled
// intercept per stratum: Atil = diag(sqrt(h / n)) (A - abar_s(m)'), abar_s the
// h-weighted column means of stratum s, btil = sqrt(h / n) (z - zbar_s),
// z = A x0 - grad l / h. Its linear term is exact because grad l sums to zero
// within each stratum.
//
// Overflow and underflow: every risk-set sum is held relative to the running
// suffix maximum m_k = max {eta_l : l >= k in the stratum, v_l > 0}. The
// class stores a_k = v_k exp(eta_k - m_k), Stil_k = S_{>=k} exp(-m_k) (at
// least the largest term, so never 0 on a risk set with a positive weight),
// S_{>k} exp(-m_{k+1}) and dec_k = exp(m_{k+1} - m_k) <= 1, and every
// recursion over the sorted order rescales its accumulator by dec when the
// reference changes, so no exponent is ever positive and no risk-set sum
// underflows (one shift per stratum gave S = 0, an infinite
// loss, when a late risk set lay 745 below the stratum maximum). L, the
// gradient, gamma and every product with the factor are invariant to the
// references.
#include "sparsenal_types.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <vector>

namespace sparsenal {

// SPARSENAL_NO_COX_WDBLOCK=1: form the exact weighted design one column at a
// time (the L3 loop) instead of four columns per pass.
inline bool cox_wd_block_env() {
  const char* e = std::getenv("SPARSENAL_NO_COX_WDBLOCK");
  return !(e && std::atoi(e) == 1);
}

struct CoxEval {
  bool valid = false;
  double value = std::numeric_limits<double>::infinity();  // L = (l - c_sat) / n
  VectorXd grad;      // dL/deta (sorted order, includes the 1/n)
};

class CoxLoss {
 public:
  static constexpr bool has_intercept = false;

  // time, status, weights, strata (any integer codes) in ORIGINAL order; the
  // constructor computes the sort order (order()) and keeps everything sorted.
  CoxLoss(const VectorXd& time, const VectorXd& status, const VectorXd& w,
          const Eigen::VectorXi& strata, bool efron = false) {
    n_ = (int)time.size();
    ord_.resize(n_);
    std::iota(ord_.begin(), ord_.end(), 0);
    std::stable_sort(ord_.begin(), ord_.end(), [&](int i, int j) {
      if (strata(i) != strata(j)) return strata(i) < strata(j);
      if (time(i) != time(j)) return time(i) < time(j);
      return status(i) > status(j);
    });
    v_.resize(n_); d_.resize(n_);
    std::vector<int> st(n_);
    std::vector<double> t(n_);
    for (int k = 0; k < n_; ++k) {
      const int i = ord_[k];
      v_(k) = w(i); d_(k) = status(i) != 0.0 ? 1.0 : 0.0;
      st[k] = strata(i); t[k] = time(i);
    }
    last_.assign(n_, 0); first_.assign(n_, 0);
    blockW_ = VectorXd::Zero(n_);
    isblk_.assign(n_, 0);
    c_sat_ = 0.0;
    int bs = 0;
    for (int k = 0; k < n_; ++k) {
      const bool newstr = (k == 0) || st[k] != st[k - 1];
      const bool newblk = newstr || t[k] != t[k - 1];
      if (newstr) first_[k] = 1;
      if (k == n_ - 1 || st[k + 1] != st[k]) last_[k] = 1;
      if (newblk) { bs = k; isblk_[k] = 1; }
      blockW_(bs) += v_(k) * d_(k);
    }
    for (int k = 0; k < n_; ++k)
      if (isblk_[k] && blockW_(k) > 0.0) c_sat_ += blockW_(k) * std::log(blockW_(k));
    if (efron) {
      for (int k = 0; k < n_; ++k) {
        if (!isblk_[k]) continue;
        TieBlock b;
        b.s = b.e = k; b.d = 0;
        for (; b.e < n_ && (b.e == k || !isblk_[b.e]) && d_(b.e) > 0.0; ++b.e) b.d += v_(b.e) > 0.0;
        if (b.d < 2) continue;
        b.wb = blockW_(k) / b.d;
        b.sat = b.wb * (std::lgamma(b.d + 1.0) - b.d * std::log((double)b.d));
        c_sat_ += b.sat;
        isblk_[k] = 2;               // handled by the tie block, not by the Breslow term
        if (tie_.empty()) tie_.assign(n_, -1);
        for (int i = b.s; i < b.e; ++i) tie_[i] = (int)ties_.size();
        ties_.push_back(b);
      }
    }
    vd_eta_coef_ = (v_.array() * d_.array()).matrix();
    nstrata_ = 0;
    sid_.assign(n_, 0);
    for (int k = 0; k < n_; ++k) { if (first_[k]) ++nstrata_; sid_[k] = nstrata_ - 1; }
  }

  int n() const { return n_; }
  // Rows of the curvature factor B (and of the weighted design Atil): one per
  // subject.
  int rows() const { return n_; }
  const std::vector<int>& order() const { return ord_; }
  double c_sat() const { return c_sat_; }
  double total_weight() const { return v_.sum(); }
  // number of events with positive weight (an event
  // with weight 0 does not enter the partial likelihood)
  int events() const { int e = 0; for (int k = 0; k < n_; ++k) e += (d_(k) > 0.0 && v_(k) > 0.0); return e; }

  // Value and gradient of L at a sorted eta; also caches the quantities of the
  // curvature models at this eta (refresh_curvature uses them).
  bool eval(const VectorXd& eta, CoxEval& out) {
    out.valid = false;
    if (!eta.allFinite()) { out.value = std::numeric_limits<double>::infinity(); return false; }
    if (!pieces(eta, a_, Sge_, Sgt_, dec_, Lam_, m_, tsum_)) {
      out.value = std::numeric_limits<double>::infinity(); return false;
    }
    double l = 0.0;
    for (int k = 0; k < n_; ++k)
      if (isblk_[k] == 1 && blockW_(k) > 0.0)
        l += blockW_(k) * (std::log(Sge_(k)) + m_(k));
    l += tie_value(tsum_, m_);
    l -= vd_eta_coef_.dot(eta);
    out.value = (l - c_sat_) / (double)n_;
    out.grad = (a_.cwiseProduct(Lam_) - vd_eta_coef_) / (double)n_;
    out.valid = std::isfinite(out.value) && out.grad.allFinite();
    have_pieces_ = out.valid;
    if (have_pieces_) last_eta_ = eta;
    return out.valid;
  }
  // Value only (line search).
  double value(const VectorXd& eta) const {
    if (!eta.allFinite()) return std::numeric_limits<double>::infinity();
    VectorXd a, Sge, Sgt, dec, Lam, sh;
    TieSums ts;
    if (!pieces(eta, a, Sge, Sgt, dec, Lam, sh, ts, false)) return std::numeric_limits<double>::infinity();
    double l = 0.0;
    for (int k = 0; k < n_; ++k)
      if (isblk_[k] == 1 && blockW_(k) > 0.0) l += blockW_(k) * (std::log(Sge(k)) + sh(k));
    l += tie_value(ts, sh);
    l -= vd_eta_coef_.dot(eta);
    const double v = (l - c_sat_) / (double)n_;
    return std::isfinite(v) ? v : std::numeric_limits<double>::infinity();
  }

  // A frozen curvature is held (refresh_curvature has run).
  bool has_curvature() const { return fa_.size() == n_; }
  // Number of refresh_curvature calls so far (identifies a frozen curvature).
  long curvature_epoch() const { return epoch_; }
  // Freeze the curvature at the linear predictor eta (sorted), given
  // explicitly (E1 concern 1): the freeze no longer depends
  // on which point the last eval() saw. When eta is the point of the last
  // successful eval() (every caller so far), the pieces cached there are used
  // as they were, so the frozen factor is the same to the last bit as before;
  // otherwise the pieces are formed at eta. Returns false (curvature left
  // unchanged) when the loss is not finite at eta. The point of hess_diag(),
  // hvp() and the last eval() is not changed.
  bool refresh_curvature(const VectorXd& eta) {
    if (have_pieces_ && eta.size() == last_eta_.size() && eta == last_eta_) {
      freeze(a_, Sge_, Sgt_, dec_, Lam_, tsum_);
      return true;
    }
    if (!eta.allFinite()) return false;
    VectorXd a, Sge, Sgt, dec, Lam, sh;
    TieSums ts;
    if (!pieces(eta, a, Sge, Sgt, dec, Lam, sh, ts)) return false;
    freeze(a, Sge, Sgt, dec, Lam, ts);
    return true;
  }

  // Atil = B A / sqrt(n) (exact) or the diagonal model's design, A sorted.
  template <class AT, class OutT>
  void weighted_design(const AT& A, OutT& Atil, bool exact) {
    const int p = A.cols();
    const double rn = 1.0 / std::sqrt((double)n_);
    if (exact && !ties_.empty()) {
      int j = 0;
      for (; j + 4 <= p; j += 4) tie_design<4>(A, Atil, j, rn);
      for (; j < p; ++j) tie_design<1>(A, Atil, j, rn);
    } else if (exact) {
      // Four columns per pass: the reverse recursion of one column
      // is a chain of dependent multiply-adds, so interleaving independent
      // columns fills the pipeline; each column sees the same operations in
      // the same order as the one-column loop below, so the result is the same
      // to the last bit.
      int j = 0;
      if (cox_wd_block_env()) {
        for (; j + 4 <= p; j += 4) {
          const double* A0 = A.col(j).data();     const double* A1 = A.col(j + 1).data();
          const double* A2 = A.col(j + 2).data(); const double* A3 = A.col(j + 3).data();
          double* O0 = Atil.col(j).data();     double* O1 = Atil.col(j + 1).data();
          double* O2 = Atil.col(j + 2).data(); double* O3 = Atil.col(j + 3).data();
          double T0 = 0.0, T1 = 0.0, T2 = 0.0, T3 = 0.0;
          for (int k = n_ - 1; k >= 0; --k) {
            if (last_[k]) { T0 = 0.0; T1 = 0.0; T2 = 0.0; T3 = 0.0; }
            const double is = invSgt_(k), sq = sqg_(k), fd = fdec_(k), fa = fa_(k);
            const double ab0 = T0 * is, ab1 = T1 * is, ab2 = T2 * is, ab3 = T3 * is;
            O0[k] = sq * rn * (A0[k] - ab0); O1[k] = sq * rn * (A1[k] - ab1);
            O2[k] = sq * rn * (A2[k] - ab2); O3[k] = sq * rn * (A3[k] - ab3);
            T0 = T0 * fd + fa * A0[k]; T1 = T1 * fd + fa * A1[k];
            T2 = T2 * fd + fa * A2[k]; T3 = T3 * fd + fa * A3[k];
          }
        }
      }
      for (; j < p; ++j) {
        const double* Aj = A.col(j).data();
        double* Oj = Atil.col(j).data();
        double T = 0.0;   // sum_{l > k} a_l A_lj within the stratum (relative to m_{k+1})
        for (int k = n_ - 1; k >= 0; --k) {
          if (last_[k]) T = 0.0;
          const double ab = T * invSgt_(k);
          Oj[k] = sqg_(k) * rn * (Aj[k] - ab);
          T = T * fdec_(k) + fa_(k) * Aj[k];
        }
      }
    } else {
      const VectorXd s = (h_ / (double)n_).cwiseSqrt();
      std::vector<double> hs(nstrata_, 0.0), mean(nstrata_);
      for (int k = 0; k < n_; ++k) hs[sid_[k]] += h_(k);
      for (int j = 0; j < p; ++j) {
        const double* Aj = A.col(j).data();
        double* Oj = Atil.col(j).data();
        std::fill(mean.begin(), mean.end(), 0.0);
        for (int k = 0; k < n_; ++k) mean[sid_[k]] += h_(k) * Aj[k];
        for (int q = 0; q < nstrata_; ++q) mean[q] = hs[q] > 0.0 ? mean[q] / hs[q] : 0.0;
        for (int k = 0; k < n_; ++k) Oj[k] = s(k) * (Aj[k] - mean[sid_[k]]);
      }
    }
  }
  // btil for the current subproblem. Ax = A x0 (sorted), G = grad of L (with
  // the 1/n). Exact: btil = Atil x0 - r / sqrt(n) with B'r = n G.
  // Returns false when the exact factor cannot carry the gradient (the
  // residual of B'r = grad l is not at rounding level; header comment).
  template <class AtilT>
  bool working_response(const AtilT& Atil, const VectorXd& x0, const VectorXd& Ax,
                        const VectorXd& G, bool exact, VectorXd& btil) const {
    const double sn = std::sqrt((double)n_);
    if (exact) {
      VectorXd r;
      const VectorXd Gl = G * (double)n_;
      solve_t(Gl, r);
      btil = Atil * x0 - r / sn;
      const double gn = Gl.norm();
      return (apply_t(r) - Gl).norm() <= 1e-8 * gn || !(gn > 0.0);
    } else {
      std::vector<double> hs(nstrata_, 0.0), zbar(nstrata_, 0.0);
      VectorXd z(n_);
      for (int k = 0; k < n_; ++k) {
        z(k) = h_(k) > 0.0 ? Ax(k) - (double)n_ * G(k) / h_(k) : 0.0;
        hs[sid_[k]] += h_(k); zbar[sid_[k]] += h_(k) * z(k);
      }
      for (int q = 0; q < nstrata_; ++q) zbar[q] = hs[q] > 0.0 ? zbar[q] / hs[q] : 0.0;
      btil.resize(n_);
      for (int k = 0; k < n_; ++k)
        btil(k) = std::sqrt(h_(k) / (double)n_) * (z(k) - zbar[sid_[k]]);
      return true;
    }
  }
  // Whether the diagonal model at the frozen curvature carries the gradient G
  // (sorted, any scale): its rows with h_m = 0 get z_m = 0, so their gradient
  // entries are lost from the linear term. That happens only for a death whose
  // h_m underflows (a subject that dominates its risk set by about e^709 or
  // more, header comment); its entry -v_m d_m / n does not shrink as beta
  // moves, so the model cannot reach a stationary point.
  bool diag_carries(const VectorXd& G) const {
    double lost = 0.0;
    for (int k = 0; k < n_; ++k) if (!(h_(k) > 0.0)) lost += G(k) * G(k);
    const double gn = G.norm();
    return std::sqrt(lost) <= 1e-8 * gn || !(gn > 0.0);
  }
  // r with B'r = Gl (Gl = grad l, sorted), r_m = 0 where gamma_m = 0.
  void solve_t(const VectorXd& Gl, VectorXd& r) const {
    r.resize(n_);
    double run = 0.0, runD = 0.0;    // rows before / within the current tie block
    for (int k = 0; k < n_; ++k) {
      if (first_[k]) run = 0.0;
      const int t = tie_of(k);
      double s = Gl(k) + fa_(k) * (t < 0 ? run : run + frho_(t) * runD);
      if (gam_(k) > 0.0) { r(k) = s / sqg_(k); }
      else { r(k) = 0.0; s = 0.0; }
      if (t < 0) { run = run * fdec_(k) + s * invSgt_(k); continue; }
      run *= fdec_(k);
      runD = runD * fdec_(k) + s * invSgt_(k);
      if (k + 1 == ties_[t].e) { run += runD; runD = 0.0; }
    }
  }
  // B v and B' y with the frozen factor (tests).
  VectorXd apply(const VectorXd& u) const {
    VectorXd out(n_);
    double T = 0.0, D = 0.0;
    for (int k = n_ - 1; k >= 0; --k) {
      if (last_[k]) T = 0.0;
      const int t = tie_of(k);
      out(k) = sqg_(k) * (u(k) - (t < 0 ? T : T + frho_(t) * D) * invSgt_(k));
      if (t < 0) { T = T * fdec_(k) + fa_(k) * u(k); continue; }
      T *= fdec_(k);
      D = D * fdec_(k) + fa_(k) * u(k);
      if (k == ties_[t].s) { T += D; D = 0.0; }
    }
    return out;
  }
  VectorXd apply_t(const VectorXd& y) const {
    VectorXd out(n_);
    double run = 0.0, runD = 0.0;
    for (int k = 0; k < n_; ++k) {
      if (first_[k]) run = 0.0;
      const int t = tie_of(k);
      const double s = sqg_(k) * y(k);
      out(k) = s - fa_(k) * (t < 0 ? run : run + frho_(t) * runD);
      if (t < 0) { run = run * fdec_(k) + s * invSgt_(k); continue; }
      run *= fdec_(k);
      runD = runD * fdec_(k) + s * invSgt_(k);
      if (k + 1 == ties_[t].e) { run += runD; runD = 0.0; }
    }
    return out;
  }
  // Hessian of l: diagonal H_mm and the product H u at the eta of the last eval.
  VectorXd hess_diag() const {
    VectorXd out(n_);
    double Q = 0.0, QD = 0.0;
    for (int k = 0; k < n_; ++k) {
      if (first_[k]) Q = 0.0;
      else { const double g = dec_(k - 1) * dec_(k - 1); Q *= g; QD *= g; }
      const int t = tie_of(k);
      if (isblk_[k] == 1 && blockW_(k) > 0.0) Q += blockW_(k) / (Sge_(k) * Sge_(k));
      else if (isblk_[k] == 2) {
        const TieBlock& b = ties_[t];
        QD = Q;
        for (int r = 0; r < b.d; ++r) {
          const double f = 1.0 - (double)r / b.d, S = tsum_.R(t) + f * tsum_.E(t), g = b.wb / (S * S);
          Q += g; QD += g * f * f;
        }
      }
      out(k) = a_(k) * Lam_(k) - a_(k) * a_(k) * (t < 0 ? Q : QD);
    }
    return out;
  }
  VectorXd hvp(const VectorXd& u) const {
    VectorXd T(n_);
    double acc = 0.0;
    for (int k = n_ - 1; k >= 0; --k) {
      if (last_[k]) acc = 0.0;
      acc = acc * dec_(k) + a_(k) * u(k); T(k) = acc;
    }
    VectorXd out(n_);
    double c = 0.0, cD = 0.0;
    for (int k = 0; k < n_; ++k) {
      if (first_[k]) c = 0.0; else { c *= dec_(k - 1); cD *= dec_(k - 1); }
      const int t = tie_of(k);
      if (isblk_[k] == 1 && blockW_(k) > 0.0) c += blockW_(k) / (Sge_(k) * Sge_(k)) * T(k);
      else if (isblk_[k] == 2) {
        const TieBlock& b = ties_[t];
        double TR = b.e < n_ ? T(b.e) : 0.0, TD = 0.0;
        for (int i = b.e - 1; i >= b.s; --i) { TR *= dec_(i); TD = TD * dec_(i) + a_(i) * u(i); }
        cD = c;
        for (int r = 0; r < b.d; ++r) {
          const double f = 1.0 - (double)r / b.d, S = tsum_.R(t) + f * tsum_.E(t);
          const double g = b.wb / (S * S) * (TR + f * TD);
          c += g; cD += g * f;
        }
      }
      out(k) = a_(k) * Lam_(k) * u(k) - a_(k) * (t < 0 ? c : cD);
    }
    return out;
  }
  // Coordinate curvatures d_j = ||(B A)_j||^2 / n = A_j' H A_j / n at the
  // sorted linear predictor eta (H the Hessian of l at eta, B its exact
  // factor), the diagonal of the Hessian of L(A x + off) in x: the Cox
  // analogue of the GLM coordinate curvature glm_weighted_curvature (no
  // intercept, since B 1 = 0 within each stratum). Used by the TWIN
  // curvature-consistent stationarity map. A const method: it forms
  // the factor of eta in local storage (or reads the pieces of the last eval
  // when eta is that point) and never touches the frozen curvature, so
  // evaluations at trial points cannot change the curvature of a running
  // solve. One reverse recursion per column, O(n p), no n x p storage.
  // Returns an empty vector when the loss is not finite at eta.
  template <class AT>
  VectorXd coordinate_curvature(const VectorXd& eta, const AT& A) const {
    VectorXd la, lSge, lSgt, ldec, lLam, lsh;
    TieSums lts;
    const TieSums* pts = &tsum_;
    const VectorXd *pa, *pSge, *pSgt, *pdec, *pLam;
    if (have_pieces_ && eta.size() == last_eta_.size() && eta == last_eta_) {
      pa = &a_; pSge = &Sge_; pSgt = &Sgt_; pdec = &dec_; pLam = &Lam_;
    } else {
      if (!eta.allFinite() || !pieces(eta, la, lSge, lSgt, ldec, lLam, lsh, lts)) return VectorXd();
      pts = &lts;
      pa = &la; pSge = &lSge; pSgt = &lSgt; pdec = &ldec; pLam = &lLam;
    }
    const VectorXd& a = *pa; const VectorXd& Sge = *pSge; const VectorXd& Sgt = *pSgt;
    const VectorXd& dec = *pdec; const VectorXd& Lam = *pLam;
    VectorXd sq(n_), is(n_);
    for (int k = 0; k < n_; ++k) {
      const double h = a(k) * Lam(k);
      const double g = (Sge(k) > 0.0 && h > 0.0) ? h * (Sgt(k) * dec(k) / Sge(k)) : 0.0;
      sq(k) = std::sqrt(g);
      is(k) = Sgt(k) > 0.0 ? 1.0 / Sgt(k) : 0.0;
    }
    tie_rows(a, Sge, dec, Lam, *pts, [&](int k, double g, double U) {
      sq(k) = std::sqrt(g); is(k) = U > 0.0 ? 1.0 / U : 0.0;
    });
    const int p = A.cols();
    VectorXd d(p);
    for (int j = 0; j < p; ++j) {
      double T = 0.0, D = 0.0, s = 0.0;
      for (int k = n_ - 1; k >= 0; --k) {
        if (last_[k]) T = 0.0;
        const int t = tie_of(k);
        const double v = sq(k) * (A(k, j) - (t < 0 ? T : T + pts->rho(t) * D) * is(k));
        s += v * v;
        if (t < 0) { T = T * dec(k) + a(k) * A(k, j); continue; }
        T *= dec(k);
        D = D * dec(k) + a(k) * A(k, j);
        if (k == ties_[t].s) { T += D; D = 0.0; }
      }
      d(j) = s / (double)n_;
    }
    return d;
  }

  // Per-observation terms of the deviance 2 (l - c_sat) at a sorted eta: for
  // a death m in tie block k, 2 v_m (log S_k - eta_m - log W_k), zero for a
  // censored subject; they sum to the deviance (the saturated constant
  // W_k log W_k is shared among the block's deaths by weight). Efron blocks:
  // log S_k is replaced by the mean of log S_r and the saturated constant by
  // its Efron form, shared in the same way.
  VectorXd deviance_terms(const VectorXd& eta) const {
    VectorXd a, Sge, Sgt, dec, Lam, sh, out = VectorXd::Zero(n_);
    TieSums ts;
    if (!eta.allFinite() || !pieces(eta, a, Sge, Sgt, dec, Lam, sh, ts, false)) {
      out.setConstant(std::numeric_limits<double>::quiet_NaN()); return out;
    }
    int bs = 0;
    double ls = 0.0;
    for (int k = 0; k < n_; ++k) {
      if (isblk_[k]) {
        bs = k;
        if (isblk_[k] == 2) {
          const int t = tie_of(k);
          ls = (tie_logs(ts, t) - ties_[t].sat) / blockW_(k);
        } else ls = blockW_(k) > 0.0 ? std::log(Sge(k)) : 0.0;
      }
      if (d_(k) > 0.0 && v_(k) > 0.0)
        out(k) = 2.0 * v_(k) * (ls + sh(bs) - eta(k) - std::log(blockW_(bs)));
    }
    return out;
  }
  const VectorXd& h() const { return h_; }
  const VectorXd& gamma() const { return gam_; }
  const VectorXd& shift() const { return m_; }   // suffix maxima m_k

 private:
  // A tie block with d >= 2 deaths of positive weight: its deaths are the
  // sorted rows s, ..., e - 1; wb = W / d; sat, its part of c_sat beyond W log W.
  struct TieBlock { int s = 0, e = 0, d = 0; double wb = 0.0, sat = 0.0; };
  // Per tie block: R and E relative to m_s, and rho.
  struct TieSums { VectorXd R, E, rho; };
  int tie_of(int k) const { return tie_.empty() ? -1 : tie_[k]; }
  // wb sum_r log S_r (relative to m_s)
  double tie_logs(const TieSums& ts, int t) const {
    const TieBlock& b = ties_[t];
    double l = 0.0;
    for (int r = 0; r < b.d; ++r) l += std::log(ts.R(t) + (1.0 - (double)r / b.d) * ts.E(t));
    return b.wb * l;
  }
  double tie_value(const TieSums& ts, const VectorXd& m) const {
    double l = 0.0;
    for (int t = 0; t < (int)ties_.size(); ++t) l += tie_logs(ts, t) + blockW_(ties_[t].s) * m(ties_[t].s);
    return l;
  }
  // gamma and U_{>i} (relative to m_{i+1}) of the deaths of the tie blocks.
  template <class Fn>
  void tie_rows(const VectorXd& a, const VectorXd& Sge, const VectorXd& dec, const VectorXd& Lam,
                const TieSums& ts, Fn&& set) const {
    for (int t = 0; t < (int)ties_.size(); ++t) {
      const TieBlock& b = ties_[t];
      double U = (b.e < n_ && !last_[b.e - 1]) ? Sge(b.e) : 0.0;
      for (int k = b.e - 1; k >= b.s; --k) {
        const double h = a(k) * Lam(k), below = U * dec(k), all = below + ts.rho(t) * a(k);
        set(k, all > 0.0 && h > 0.0 ? h * (below / all) : 0.0, U);
        U = all;
      }
    }
  }
  // Columns j, ..., j + W - 1 of B A / sqrt(n) when there are tie blocks: T is
  // the a-weighted sum over the rows after the current block's deaths, D the
  // sum over the later deaths of the block.
  template <int W, class AT, class OutT>
  void tie_design(const AT& A, OutT& Atil, int j, double rn) const {
    const double* Aj[W];
    double* Oj[W];
    double T[W], D[W];
    for (int c = 0; c < W; ++c) { Aj[c] = A.col(j + c).data(); Oj[c] = Atil.col(j + c).data(); T[c] = D[c] = 0.0; }
    for (int k = n_ - 1; k >= 0; --k) {
      if (last_[k]) for (int c = 0; c < W; ++c) T[c] = 0.0;
      const double is = invSgt_(k), sq = sqg_(k) * rn, fd = fdec_(k), fa = fa_(k);
      const int t = tie_[k];
      if (t < 0) {
        for (int c = 0; c < W; ++c) {
          Oj[c][k] = sq * (Aj[c][k] - T[c] * is);
          T[c] = T[c] * fd + fa * Aj[c][k];
        }
        continue;
      }
      const double rho = frho_(t);
      for (int c = 0; c < W; ++c) {
        Oj[c][k] = sq * (Aj[c][k] - (T[c] + rho * D[c]) * is);
        T[c] *= fd;
        D[c] = D[c] * fd + fa * Aj[c][k];
      }
      if (k == ties_[t].s) for (int c = 0; c < W; ++c) { T[c] += D[c]; D[c] = 0.0; }
    }
  }
  // The frozen curvature from the pieces at one eta (the body of the former
  // refresh_curvature(), unchanged).
  void freeze(const VectorXd& a, const VectorXd& Sge, const VectorXd& Sgt, const VectorXd& dec,
              const VectorXd& Lam, const TieSums& ts) {
    ++epoch_;
    fa_ = a; fSgt_ = Sgt; fdec_ = dec;
    h_ = a.cwiseProduct(Lam);
    gam_.resize(n_);
    // gamma_m = h_m S_{>m} / S_{>=m}, with S_{>m} held relative to m_{m+1}
    for (int k = 0; k < n_; ++k)
      gam_(k) = (Sge(k) > 0.0 && h_(k) > 0.0) ? h_(k) * (Sgt(k) * dec(k) / Sge(k)) : 0.0;
    if (!ties_.empty()) {
      frho_ = ts.rho;
      tie_rows(a, Sge, dec, Lam, ts, [&](int k, double g, double U) { gam_(k) = g; fSgt_(k) = U; });
    }
    sqg_ = gam_.cwiseSqrt();
    invSgt_.resize(n_);
    for (int k = 0; k < n_; ++k) invSgt_(k) = fSgt_(k) > 0.0 ? 1.0 / fSgt_(k) : 0.0;
  }
  // At a sorted eta, relative to the suffix maxima m (header comment):
  // a_k = v_k exp(eta_k - m_k), Sge_k = S_{>=k} exp(-m_k), Sgt_k =
  // S_{>k} exp(-m_{k+1}) (0 for the last subject of a stratum), dec_k =
  // exp(m_{k+1} - m_k) (0 when no later subject of the stratum has a positive
  // weight), and Lam_k = Lambda_k exp(m_k), so that a_k Lam_k = h_k. ts: the
  // sums of the Efron tie blocks (rho only with need_lam).
  bool pieces(const VectorXd& eta, VectorXd& a, VectorXd& Sge, VectorXd& Sgt,
              VectorXd& dec, VectorXd& Lam, VectorXd& m, TieSums& ts, bool need_lam = true) const {
    a.resize(n_); Sge.resize(n_); Sgt.resize(n_); dec.resize(n_); m.resize(n_);
    const double NEG = -std::numeric_limits<double>::infinity();
    double mnext = NEG, Snext = 0.0;
    for (int k = n_ - 1; k >= 0; --k) {
      if (last_[k]) { mnext = NEG; Snext = 0.0; }
      double mk = mnext;
      if (v_(k) > 0.0 && eta(k) > mk) mk = eta(k);
      const double dk = (mnext == NEG) ? 0.0 : (mnext == mk ? 1.0 : std::exp(mnext - mk));
      const double ak = v_(k) > 0.0 ? v_(k) * std::exp(eta(k) - mk) : 0.0;
      a(k) = ak; dec(k) = dk; Sgt(k) = Snext; m(k) = mk;
      Sge(k) = ak + Snext * dk;
      mnext = mk; Snext = Sge(k);
    }
    for (int k = 0; k < n_; ++k)
      if (isblk_[k] && blockW_(k) > 0.0 && !(Sge(k) > 0.0 && std::isfinite(Sge(k)))) return false;
    const int nt = (int)ties_.size();
    if (nt > 0) {
      ts.R.resize(nt); ts.E.resize(nt);
      for (int t = 0; t < nt; ++t) {
        const TieBlock& b = ties_[t];
        double R = (b.e < n_ && !last_[b.e - 1]) ? Sge(b.e) : 0.0, E = 0.0;
        for (int k = b.e - 1; k >= b.s; --k) { R *= dec(k); E = E * dec(k) + a(k); }
        ts.R(t) = R; ts.E(t) = E;
      }
    }
    if (need_lam) {
      Lam.resize(n_);
      ts.rho.resize(nt);
      double L = 0.0, LD = 0.0;     // LD: Lambda of the deaths of the current tie block
      for (int k = 0; k < n_; ++k) {
        if (first_[k]) L = 0.0; else { L *= dec(k - 1); LD *= dec(k - 1); }
        const int t = tie_of(k);
        if (isblk_[k] == 1 && blockW_(k) > 0.0) L += blockW_(k) / Sge(k);
        else if (isblk_[k] == 2) {
          const TieBlock& b = ties_[t];
          double qDD = L / Sge(k), qDR = qDD;
          LD = L;
          for (int r = 0; r < b.d; ++r) {
            const double f = 1.0 - (double)r / b.d, S = ts.R(t) + f * ts.E(t), g = b.wb / S;
            L += g; LD += g * f;
            qDR += g * f / S; qDD += g * f * f / S;
          }
          ts.rho(t) = qDD / qDR;
        }
        Lam(k) = t < 0 ? L : LD;
      }
    }
    return true;
  }

  int n_ = 0, nstrata_ = 0;
  std::vector<int> ord_;
  VectorXd v_, d_, blockW_, vd_eta_coef_;
  std::vector<char> last_, first_, isblk_;
  std::vector<int> sid_;   // stratum index (0-based) of each sorted subject
  double c_sat_ = 0.0;
  std::vector<TieBlock> ties_;   // Efron only; empty when no event times are tied
  std::vector<int> tie_;         // tie block of each sorted row (-1: none), empty without tie blocks
  // state at the last eval
  VectorXd a_, Sge_, Sgt_, dec_, Lam_, m_;
  TieSums tsum_;
  bool have_pieces_ = false;
  VectorXd last_eta_;   // eta of the last successful eval (refresh_curvature)
  long epoch_ = 0;
  // frozen curvature
  VectorXd fa_, fSgt_, fdec_, h_, gam_, sqg_, invSgt_, frho_;
};

}  // namespace sparsenal
#endif  // SPARSENAL_COX_LOSS_H
