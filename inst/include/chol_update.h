#ifndef SPARSENAL_CHOL_UPDATE_H
#define SPARSENAL_CHOL_UPDATE_H

#include "sparsenal_types.h"
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <cmath>
#include <limits>
#include <cstdlib>
#include <cstring>
#include <cstdint>

namespace sparsenal {

// Newton factors carried along a lambda path (the lasso CholFactor
// below, the group-fusion H0 factors). SSNAL_CHOL_CARRY=0 switches every
// carry off; read per path call, so a test can toggle it.
inline bool chol_carry_enabled() {
  const char* e = std::getenv("SSNAL_CHOL_CARRY");
  return !(e && std::strcmp(e, "0") == 0);
}
// Test switch SSNAL_CHOL_CARRY=reject: carries stay on but every carried
// CholFactor fails its check, so the refactoring fallback runs.
inline bool chol_carry_force_reject() {
  const char* e = std::getenv("SSNAL_CHOL_CARRY");
  return e && std::strcmp(e, "reject") == 0;
}

// Maintained Cholesky factor of M = (1/sigma) I + G[J, J].
// The live factor is the lower-triangular top-left k_ x k_ block of the
// capacity-reserved buffer L_ (strict upper of the live block kept zero).
// Internal column order (fidx_) is append order, NOT sorted; callers pass
// rhs vectors in sorted-J order and solve_sorted() permutes both ways.
// All mutating ops are IN PLACE (no per-op allocation) -- the repair must be
// decisively cheaper than an O(k^3) refactorization or it is pointless.
// Every mutating op returns false on numerical failure and invalidates the
// factor; repairs are algebraically exact.
class CholFactor {
 public:
  bool valid() const { return valid_; }
  double sigma_val() const { return sigma_; }
  int size() const { return k_; }
  const std::vector<int>& sorted_set() const { return sidx_; }
  const std::vector<int>& order() const { return fidx_; }   // the order of dadd()
  long repairs_since_factor() const { return repairs_; }
  // Diagonal of the live factor (in its internal, append, order). For any
  // symmetric ordering of M, cond(M) >= (max_i L_ii / min_i L_ii)^2, so the
  // ratio is a lower bound on the conditioning whichever order the factor
  // was built in.
  VectorXd factor_diagonal() const { return L_.topLeftCorner(k_, k_).diagonal(); }
  // Smallest squared length of a column beyond the span of those before it,
  // relative to its squared length: about k * eps for dependent columns whose
  // rounding errors leave a positive pivot.
  double smallest_pivot() const {
    double out = 1.0;
    for (int r = 0; r < k_; ++r) out = std::min(out, L_(r, r) * L_(r, r) / L_.row(r).head(r + 1).squaredNorm());
    return out;
  }
  void reset() { valid_ = false; check_pending_ = false; }

  // Path-level carry. A path driver that hands this factor to the
  // next lambda's solve marks it; the solve then checks the factor (after any
  // repair) with backward_error() before its first use and refactors when the
  // check fails. A fresh factorize() clears the mark.
  void mark_carried() { if (valid_) check_pending_ = true; }
  bool check_pending() const { return valid_ && check_pending_; }
  void clear_check() { check_pending_ = false; }

  // Normwise backward error of the live factor against the caller's matrix
  // M = diag(dadd_sorted) + G[J,J] (dadd_sorted in sorted-J order, sigma the
  // caller's current sigma), measured on a deterministic +-1 probe v: with
  // w = M_factor^{-1} v,
  //   ||M w - v||_inf / (||M||_inf ||w||_inf + ||v||_inf).
  // The probe signs come from a hash of each coordinate's index, the set size
  // and the repair count, so an error orthogonal to one fixed direction (for
  // example M^{-1} 1) is not systematically invisible, and a replay (a CV fold
  // run again, a thread) sees the same probe. A freshly computed factor gives
  // a value of order k * eps; a factor of a different G, different addends or
  // a different sigma, or one whose repairs have drifted, gives a larger one.
  // O(k^2) (one gather of G[J,J] by columns), against O(k^3 / 3) for a fresh
  // factorization. Returns +inf for an invalid factor or mismatched input.
  double backward_error(const MatrixXd& G, double sigma,
                        const VectorXd& dadd_sorted) const;

  const VectorXd& dadd() const { return dadd_; }

  // Fresh O(k^3) factorization; idx must be sorted ascending. dadd is the
  // per-coordinate diagonal addend in idx order: M = diag(dadd) + G[J,J].
  // For the lasso, dadd is uniform 1/sig (recovers the old (1/sig)I + G[J,J]).
  bool factorize(const MatrixXd& G, const std::vector<int>& idx, double sig,
                 const VectorXd& dadd);

  // Adopt a factor computed elsewhere: Lk holds, in its lower
  // triangle, the Cholesky factor of G[J, J] with J = idx (sorted ascending)
  // in that order and no diagonal addend. O(k^2) copy; repairs start at zero.
  bool adopt_lower(const Eigen::Ref<const MatrixXd>& Lk, const std::vector<int>& idx);

  // Bordering append of index j as append() below, with the entries
  // G(i, j) for the members i of the set supplied by gcol(i) and G(j, j) by
  // gjj, for a caller that forms them from the design instead of holding the
  // full Gram. No diagonal addend.
  template <typename F>
  bool append_by(int j, const F& gcol, double gjj) {
    KernelFrame profile(Kernel::factor_repair);
    if (!valid_) return false;
    if (pos_.count(j)) { valid_ = false; return false; }
    VectorXd m(k_);
    for (int r = 0; r < k_; ++r) m(r) = gcol(fidx_[r]);
    return append_column(j, m, gjj);
  }
  // The same with the entries in the order of order(), overwritten.
  bool append_column(int j, VectorXd& m, double gjj) {
    const int k = k_;
    reserve(k + 1);
    L_.topLeftCorner(k, k).triangularView<Eigen::Lower>().solveInPlace(m);
    const double s2 = gjj - m.squaredNorm();
    if (!(s2 > 1e-12 * gjj) || !std::isfinite(s2)) { valid_ = false; return false; }
    L_.row(k).head(k) = m.transpose();
    L_.col(k).head(k).setZero();
    L_(k, k) = std::sqrt(s2);
    ++k_;
    fidx_.push_back(j);
    dadd_.conservativeResize(k_);
    dadd_(k_ - 1) = 0.0;
    pos_[j] = k;
    sidx_.insert(std::upper_bound(sidx_.begin(), sidx_.end(), j), j);
    ++repairs_;
    return true;
  }

  // Bordering append of index j (must not be in the set): O(k^2), no alloc
  // beyond amortized capacity growth. dadd_j is the diagonal addend for j
  // (e.g. 1/(sigma*vj_j)); the M block diagonal entry is G(j,j) + dadd_j.
  bool append(const MatrixXd& G, int j, double dadd_j);

  // Remove index j: in-place block shift + in-place rank-1 cholupdate of the
  // trailing block (always PD in exact arithmetic). O((k-q) * k), no alloc
  // beyond the m-vector v.
  bool drop(int j);

  // Replace column x_k of a cross-product matrix X'X by x_k + a x_i, for
  // positions i < k in order(): row k of the factor changes in its first i + 1
  // entries only.
  void combine(int k, int i, double a) { L_.row(k).head(i + 1) += a * L_.row(i).head(i + 1); }

  // Solve M w = v in place, in the order of order().
  void solve_in_place(VectorXd& v) const {
    KernelFrame profile(Kernel::linear_solve);
    const auto L = L_.topLeftCorner(k_, k_).triangularView<Eigen::Lower>();
    L.solveInPlace(v);
    L.transpose().solveInPlace(v);
  }

  // Solve M w = v; v and the returned w are in sorted-J order.
  VectorXd solve_sorted(const VectorXd& v) const;

 private:
  // Capacity grows by a quarter. Doubling held a 2k x 2k buffer,
  // four times the k x k factor (125 MB at k = 1980), for appends that move
  // the set by a few columns; a quarter still amortizes the O(k^2) copy over
  // k / 4 appends. The capacity changes only the buffer's outer stride, which
  // the triangular solves and the in-place repairs do not depend on.
  void reserve(int k);
  void rebuild_pos() {
    pos_.clear();
    for (int i = 0; i < (int)fidx_.size(); ++i) pos_[fidx_[i]] = i;
  }
 public:
  // True iff the stored diagonal addends match `dadd_sorted` (in sorted-J /
  // sidx_ order) exactly. Used to invalidate the cache when vj changes for the
  // same active set (penalties whose Jacobian moves between inner steps). For
  // the lasso dadd is uniform 1/sigma and unchanging, so this is always true.
  bool dadd_matches(const VectorXd& dadd_sorted) const {
    if (!valid_) return false;
    if (dadd_sorted.size() != (Eigen::Index)sidx_.size()) return false;
    for (int c = 0; c < (int)sidx_.size(); ++c)
      if (dadd_(pos_.at(sidx_[c])) != dadd_sorted(c)) return false;
    return true;
  }

  // True iff, for every coordinate present in BOTH the cached set and `idx`
  // (sorted), the stored addend equals the candidate `dadd` (in idx order). A
  // repair (drop/append) is only exact when the retained coordinates' addends
  // are unchanged; if a shared coordinate's addend moved, refactor instead. For
  // the lasso the addends never change so this is always true.
  bool dadd_matches_retained(const std::vector<int>& idx,
                             const VectorXd& dadd) const {
    if (!valid_) return false;
    for (int c = 0; c < (int)idx.size(); ++c) {
      auto it = pos_.find(idx[c]);
      if (it == pos_.end()) continue;          // newly added coordinate
      if (dadd_(it->second) != dadd(c)) return false;
    }
    return true;
  }

 private:
  MatrixXd L_;
  std::vector<int> fidx_, sidx_;
  VectorXd dadd_;   // diagonal addends, aligned to fidx_ (append order)
  std::unordered_map<int, int> pos_;
  int k_ = 0;
  double sigma_ = -1.0;
  long repairs_ = 0;
  bool valid_ = false;
  bool check_pending_ = false;
};
#ifdef SPARSENAL_DEFINE_CHOL
double CholFactor::backward_error(const MatrixXd& G, double sigma,
                      const VectorXd& dadd_sorted) const {
  if (!valid_) return std::numeric_limits<double>::infinity();
  const int k = k_;
  if (k == 0) return 0.0;
  if (sigma != sigma_ || dadd_sorted.size() != k)
    return std::numeric_limits<double>::infinity();
  VectorXd v(k);
  const std::uint64_t seed = 0x9E3779B97F4A7C15ULL * (std::uint64_t)(k + 1) +
                             0xBF58476D1CE4E5B9ULL * (std::uint64_t)(repairs_ + 1);
  for (int r = 0; r < k; ++r) {
    std::uint64_t z = seed + 0x94D049BB133111EBULL * (std::uint64_t)(sidx_[r] + 1);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;      // splitmix64 finalizer
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= z >> 31;
    v(r) = (z & 1ULL) ? 1.0 : -1.0;
  }
  const VectorXd w = solve_sorted(v);
  if (!w.allFinite()) return std::numeric_limits<double>::infinity();
  VectorXd Mw = VectorXd::Zero(k), rowabs = VectorXd::Zero(k);
  for (int c = 0; c < k; ++c) {          // column sidx_[c] of G (contiguous)
    const double* Gc = G.data() + (std::size_t)sidx_[c] * G.rows();
    const double wc = w(c);
    for (int r = 0; r < k; ++r) {
      const double g = Gc[sidx_[r]];
      Mw(r) += g * wc;
      rowabs(r) += std::abs(g);         // G symmetric: column sums = row sums
    }
  }
  double res = 0.0, mnorm = 0.0;
  for (int r = 0; r < k; ++r) {
    const double dr = dadd_sorted(r);
    res = std::max(res, std::abs(Mw(r) + dr * w(r) - v(r)));
    mnorm = std::max(mnorm, rowabs(r) + std::abs(dr));
  }
  const double den = mnorm * w.cwiseAbs().maxCoeff() + 1.0;
  const double be = res / den;
  return std::isfinite(be) ? be : std::numeric_limits<double>::infinity();
}
#endif
#ifdef SPARSENAL_DEFINE_CHOL
void CholFactor::reserve(int k) {
  if (L_.rows() >= k) return;
  const int cap = std::max(k + k / 4, 64);
  MatrixXd bigger = MatrixXd::Zero(cap, cap);
  if (k_ > 0) bigger.topLeftCorner(k_, k_) = L_.topLeftCorner(k_, k_);
  L_.swap(bigger);
}
#endif
#ifdef SPARSENAL_DEFINE_CHOL
VectorXd CholFactor::solve_sorted(const VectorXd& v) const {
  KernelFrame profile(Kernel::linear_solve);
  const int k = k_;
  VectorXd vi(k), w(k);
  for (int c = 0; c < k; ++c) vi(pos_.at(sidx_[c])) = v(c);
  L_.topLeftCorner(k, k).triangularView<Eigen::Lower>().solveInPlace(vi);
  L_.topLeftCorner(k, k).triangularView<Eigen::Lower>().transpose().solveInPlace(vi);
  for (int c = 0; c < k; ++c) w(c) = vi(pos_.at(sidx_[c]));
  return w;
}
#endif
#ifdef SPARSENAL_DEFINE_CHOL
bool CholFactor::drop(int j) {
  KernelFrame profile(Kernel::factor_repair);
  if (!valid_) return false;
  auto it = pos_.find(j);
  if (it == pos_.end()) { valid_ = false; return false; }
  const int q = it->second, k = k_, m = k - q - 1;
  VectorXd v = L_.col(q).segment(q + 1, m);
  // 1) shift rows q+1..k-1 of columns 0..q-1 up by one (forward order is
  //    alias-safe for an up-shift).
  for (int c = 0; c < q; ++c)
    for (int r = q; r < k - 1; ++r) L_(r, c) = L_(r + 1, c);
  // 2) move the trailing block T = L(q+1.., q+1..) one position up-left.
  //    Dest col c reads src col c+1 (not yet overwritten, increasing c);
  //    rows touched are r >= c only, so the zero upper region is preserved.
  for (int c = q; c < k - 1; ++c)
    for (int r = c; r < k - 1; ++r) L_(r, c) = L_(r + 1, c + 1);
  // 3) rank-1 update of the relocated trailing block with v, in place:
  //    Tnew Tnew^T = T T^T + v v^T.
  for (int i = 0; i < m; ++i) {
    const double Lii = L_(q + i, q + i);
    const double r = std::sqrt(Lii * Lii + v(i) * v(i));
    if (!(r > 0.0) || !std::isfinite(r)) { valid_ = false; return false; }
    const double c = r / Lii, s = v(i) / Lii;
    L_(q + i, q + i) = r;
    const int rem = m - i - 1;
    if (rem > 0) {
      auto Lcol = L_.col(q + i).segment(q + i + 1, rem);
      for (int t = 0; t < rem; ++t) {
        const double lnew = (Lcol(t) + s * v(i + 1 + t)) / c;
        v(i + 1 + t) = c * v(i + 1 + t) - s * lnew;
        Lcol(t) = lnew;
      }
    }
  }
  --k_;
  fidx_.erase(fidx_.begin() + q);
  // dadd_ tracks fidx_ (append order); the dropped coordinate sits at fidx
  // position q, so erase the same slot.
  for (int r = q; r < k_; ++r) dadd_(r) = dadd_(r + 1);
  dadd_.conservativeResize(k_);
  sidx_.erase(std::lower_bound(sidx_.begin(), sidx_.end(), j));
  rebuild_pos();
  ++repairs_;
  return true;
}
#endif
#ifdef SPARSENAL_DEFINE_CHOL
bool CholFactor::append(const MatrixXd& G, int j, double dadd_j) {
  KernelFrame profile(Kernel::factor_repair);
  if (!valid_) return false;
  if (pos_.count(j)) { valid_ = false; return false; }
  const int k = k_;
  reserve(k + 1);
  VectorXd m(k);
  for (int r = 0; r < k; ++r) m(r) = G(fidx_[r], j);
  const double mjj = G(j, j) + dadd_j;
  L_.topLeftCorner(k, k).triangularView<Eigen::Lower>().solveInPlace(m);
  const double s2 = mjj - m.squaredNorm();
  if (!(s2 > 1e-12 * mjj) || !std::isfinite(s2)) { valid_ = false; return false; }
  L_.row(k).head(k) = m.transpose();
  L_.col(k).head(k).setZero();
  L_(k, k) = std::sqrt(s2);
  ++k_;
  fidx_.push_back(j);
  // dadd_ stays aligned to fidx_ (append order).
  dadd_.conservativeResize(k_);
  dadd_(k_ - 1) = dadd_j;
  pos_[j] = k;
  sidx_.insert(std::upper_bound(sidx_.begin(), sidx_.end(), j), j);
  ++repairs_;
  return true;
}
#endif
#ifdef SPARSENAL_DEFINE_CHOL
bool CholFactor::adopt_lower(const Eigen::Ref<const MatrixXd>& Lk, const std::vector<int>& idx) {
  const int k = (int)idx.size();
  if (Lk.rows() != k || Lk.cols() != k) { valid_ = false; return false; }
  reserve(k);
  L_.topLeftCorner(k, k).setZero();
  L_.topLeftCorner(k, k).triangularView<Eigen::Lower>() = Lk.triangularView<Eigen::Lower>();
  k_ = k; fidx_ = idx; sidx_ = idx; sigma_ = 0.0; repairs_ = 0; valid_ = true;
  check_pending_ = false;
  dadd_ = VectorXd::Zero(k);
  rebuild_pos();
  return true;
}
#endif
#ifdef SPARSENAL_DEFINE_CHOL
bool CholFactor::factorize(const MatrixXd& G, const std::vector<int>& idx, double sig,
               const VectorXd& dadd) {
  KernelFrame profile(Kernel::factorization);
  const int k = (int)idx.size();
  reserve(k);
  // Use a contiguous k×k copy for the LLT: a non-contiguous Ref (outer
  // stride = buffer cap) takes a different Eigen code path whose roundoff
  // accumulates ~1e-7 relative error across a full lambda path.
  // The LLT runs in place on Mc: Eigen::LLT<MatrixXd> would hold
  // a second k x k copy for the duration of the factorization.
  MatrixXd Mc(k, k);
  for (int c = 0; c < k; ++c)
    for (int r = 0; r < k; ++r) Mc(r, c) = G(idx[r], idx[c]);
  Mc.diagonal() += dadd;
  Eigen::LLT<Eigen::Ref<MatrixXd>> llt(Mc);   // contiguous, reads lower
  if (llt.info() != Eigen::Success) { valid_ = false; return false; }
  L_.topLeftCorner(k, k) = llt.matrixL();
  k_ = k; fidx_ = idx; sidx_ = idx; sigma_ = sig; repairs_ = 0; valid_ = true;
  check_pending_ = false;   // a fresh factor needs no carry check
  // dadd_ is kept aligned to fidx_/sidx_ (here identical, both = idx).
  dadd_ = dadd;
  rebuild_pos();
  return true;
}
#endif

}  // namespace sparsenal
#endif  // SPARSENAL_CHOL_UPDATE_H
