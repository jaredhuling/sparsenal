#ifndef SPARSENAL_NULL_BASIS_H
#define SPARSENAL_NULL_BASIS_H

#include "sparsenal_types.h"   // brings in Eigen typedefs + RcppEigen
#include <Eigen/SparseCore>
#include <Eigen/SparseQR>
#include <vector>
#include <cmath>
#include <algorithm>

namespace sparsenal {

// ---------------------------------------------------------------------------
// null_basis(M, force_mode)
//
// Returns a sparse p x k matrix N whose columns span null(M), i.e. M * N == 0,
// where M is m' x p sparse.
//
//   force_mode = 0  auto   (structured iff the pattern detector fires)
//   force_mode = 1  force structured / banded fast path
//   force_mode = 2  force general SparseQR path
//   force_mode = 3  discrete B-spline path when the stencil check passes
//                   (see detect_difference_stencil below), else SparseQR
//
// In auto mode a matrix whose rows are all q-th order difference stencils,
// q >= 2 (trend filtering), gets the banded discrete B-spline basis described
// above dbspline_null_basis below instead of the dense SparseQR basis.
//
// A cancelling difference equates its two coefficients. A singleton fixes
// its coefficient to zero. Join every such coefficient to an extra vertex
// representing zero. The indicators of the other components span null(M).
//
// General path: SparseQR of M^T (p x m'). With rank r, the null space of M is
// spanned by the trailing p - r columns of the orthogonal factor Q of qr(M^T).
// We form those by applying matrixQ() to the trailing unit basis vectors.
// ---------------------------------------------------------------------------

namespace detail {

struct UnionFind {
  std::vector<int> parent;
  std::vector<int> rank_;
  explicit UnionFind(int n) : parent(n), rank_(n, 0) {
    for (int i = 0; i < n; ++i) parent[i] = i;
  }
  int find(int x) {
    while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
    return x;
  }
  void unite(int a, int b) {
    int ra = find(a), rb = find(b);
    if (ra == rb) return;
    if (rank_[ra] < rank_[rb]) std::swap(ra, rb);
    parent[rb] = ra;
    if (rank_[ra] == rank_[rb]) ++rank_[ra];
  }
};

// Require exact cancellation. A nearly cancelling row can change the rank
// when the endpoints are also linked by other edges.
inline bool is_structured(const Eigen::SparseMatrix<double>& M) {
  Eigen::SparseMatrix<double, Eigen::RowMajor> R = M;
  for (int i = 0; i < R.outerSize(); ++i) {
    int nnz = 0;
    double v1 = 0.0, v2 = 0.0;
    for (Eigen::SparseMatrix<double, Eigen::RowMajor>::InnerIterator it(R, i);
         it; ++it) {
      if (it.value() == 0.0) continue;
      ++nnz;
      if (nnz == 1) v1 = it.value();
      else if (nnz == 2) v2 = it.value();
      else return false;  // nnz > 2
    }
    if (nnz == 2 && v1 != -v2) return false;
  }
  return true;
}

inline Eigen::SparseMatrix<double> structured_null_basis(
    const Eigen::SparseMatrix<double>& M) {
  const int p = static_cast<int>(M.cols());
  UnionFind uf(p + 1);

  Eigen::SparseMatrix<double, Eigen::RowMajor> R = M;
  for (int i = 0; i < R.outerSize(); ++i) {
    int first = -1, second = -1;
    for (Eigen::SparseMatrix<double, Eigen::RowMajor>::InnerIterator it(R, i);
         it; ++it) {
      if (it.value() == 0.0) continue;
      if (first < 0) first = static_cast<int>(it.col());
      else { second = static_cast<int>(it.col()); break; }
    }
    if (first >= 0) uf.unite(first, second >= 0 ? second : p);
  }

  // Find the zero component after all unions, regardless of row order.
  const int zero = uf.find(p);
  std::vector<int> comp(p + 1, -1);
  int k = 0;
  for (int j = 0; j < p; ++j) {
    int r = uf.find(j);
    if (r != zero && comp[r] < 0) comp[r] = k++;
  }

  Eigen::SparseMatrix<double> N(p, k);
  std::vector<Eigen::Triplet<double>> trips;
  trips.reserve(p);
  for (int j = 0; j < p; ++j) {
    const int c = comp[uf.find(j)];
    if (c >= 0) trips.emplace_back(j, c, 1.0);
  }
  N.setFromTriplets(trips.begin(), trips.end());
  N.makeCompressed();
  return N;
}

inline Eigen::SparseMatrix<double> general_null_basis(
    const Eigen::SparseMatrix<double>& M) {
  const int p = static_cast<int>(M.cols());

  Eigen::SparseMatrix<double> Mt = M.transpose();  // p x m'
  Mt.makeCompressed();

  Eigen::SparseQR<Eigen::SparseMatrix<double>, Eigen::COLAMDOrdering<int>> qr;
  qr.compute(Mt);

  int r = static_cast<int>(qr.rank());
  int k = p - r;
  if (k < 0) k = 0;

  // Trailing columns of Q: apply matrixQ() to unit basis vectors e_r..e_{p-1}.
  // Q is p x p; selecting columns r..p-1 of Q gives an orthonormal basis of
  // null(M).
  Eigen::MatrixXd E = Eigen::MatrixXd::Zero(p, k);
  for (int c = 0; c < k; ++c) E(r + c, c) = 1.0;
  Eigen::MatrixXd Q = qr.matrixQ() * E;  // p x k, dense

  std::vector<Eigen::Triplet<double>> trips;
  trips.reserve(static_cast<size_t>(p) * k / 4 + 1);
  for (int c = 0; c < k; ++c) {
    for (int i = 0; i < p; ++i) {
      double v = Q(i, c);
      if (std::abs(v) >= 1e-12) trips.emplace_back(i, c, v);
    }
  }
  Eigen::SparseMatrix<double> N(p, k);
  N.setFromTriplets(trips.begin(), trips.end());
  N.makeCompressed();
  return N;
}

// ---------------------------------------------------------------------------
// Trend-filter (q-th order difference) path.
//
// Detection: every nonempty row of M must be c_r times the forward q-th
// difference stencil (-1)^(q-l) choose(q, l), l = 0..q, on the consecutive
// columns s_r..s_r+q, with one common order q >= 2 and any nonzero scale c_r
// (sign and scale per row are free; rows may come in any order and may repeat).
// This is exactly what rows of trendfilter_matrix(p, q) look like. Order 1 is
// left to the union-find path above. Irregular-grid operators
// (trendfilter_matrix_irregular) have non-binomial stencils and fail the check,
// so they keep the general SparseQR path. On success, `starts` holds the sorted
// distinct starts S = {s_r}.
//
// Basis: with knots K = {0..p-q-1} \ S, null(M) is the set of sequences whose
// q-th differences vanish off K, of dimension p - |S| = |K| + q. We return the
// |K| + q discrete B-splines on the extended knot sequence
//   t = (-q, ..., -1, K, p-q, ..., p-1),
// one per window t_a..t_{a+q}, evaluated by the discrete Cox-de Boor recursion
//   B_{i,1}(j) = 1{t_i <= j - q < t_{i+1}},
//   B_{i,r}(j) = (x - t_i)/(t_{i+r-1} - t_i) B_{i,r-1}(j)
//              + (t_{i+r} - x)/(t_{i+r} - t_{i+1}) B_{i+1,r-1}(j),  x = j - q + r - 1,
// whose weights are nonnegative on the support (no cancellation). Column a is
// supported on j in [t_a + q, t_{a+q}], so N is banded and D_I N has at most
// q + 1 nonzeros per row. Columns are scaled to unit Euclidean norm. The
// derivation, the dimension count and the independence proof are in the
// trend-basis bench README (October 16, 2026).
// ---------------------------------------------------------------------------
inline bool detect_difference_stencil(const Eigen::SparseMatrix<double>& M,
                                      int& q_out, std::vector<int>& starts) {
  const int p = static_cast<int>(M.cols());
  Eigen::SparseMatrix<double, Eigen::RowMajor> R = M;
  int q = -1;
  std::vector<double> stencil;          // (-1)^(q-l) choose(q, l)
  std::vector<int> cols; std::vector<double> vals;
  std::vector<int> S;
  S.reserve(R.outerSize());
  for (int i = 0; i < R.outerSize(); ++i) {
    cols.clear(); vals.clear();
    for (Eigen::SparseMatrix<double, Eigen::RowMajor>::InnerIterator it(R, i);
         it; ++it) {
      if (it.value() == 0.0) continue;
      cols.push_back(static_cast<int>(it.col()));
      vals.push_back(it.value());
    }
    if (cols.empty()) continue;                       // empty row: no constraint
    const int qi = static_cast<int>(cols.size()) - 1;
    if (qi < 2) return false;                          // order 0/1: not this path
    if (q < 0) {
      q = qi;
      if (q + 1 > p) return false;
      stencil.assign(q + 1, 0.0);
      double binom = 1.0;                              // choose(q, l)
      for (int l = 0; l <= q; ++l) {
        stencil[l] = (((q - l) % 2) ? -1.0 : 1.0) * binom;
        binom = binom * (q - l) / (l + 1);
      }
    } else if (qi != q) {
      return false;                                    // mixed orders
    }
    // consecutive columns (RowMajor inner iteration is in increasing column)
    for (int l = 1; l <= q; ++l) if (cols[l] != cols[0] + l) return false;
    // proportional to the stencil, with scale c taken from the last entry (+1)
    const double c = vals[q];
    double smax = 0.0;
    for (int l = 0; l <= q; ++l) smax = std::max(smax, std::abs(stencil[l]));
    const double tol = 1e-12 * std::abs(c) * smax;
    for (int l = 0; l <= q; ++l)
      if (std::abs(vals[l] - c * stencil[l]) > tol) return false;
    S.push_back(cols[0]);
  }
  if (q < 0) return false;                             // all rows empty
  std::sort(S.begin(), S.end());
  S.erase(std::unique(S.begin(), S.end()), S.end());
  q_out = q;
  starts.swap(S);
  return true;
}

inline Eigen::SparseMatrix<double> dbspline_null_basis(
    int p, int q, const std::vector<int>& starts) {
  const int nrow_full = p - q;                         // rows of the full operator
  std::vector<char> constrained(std::max(nrow_full, 0), 0);
  for (int s : starts) constrained[s] = 1;
  // extended knot sequence t = (-q..-1, K, p-q..p-1)
  std::vector<double> t;
  t.reserve(nrow_full + 2 * q);
  for (int l = -q; l < 0; ++l) t.push_back(l);
  for (int k = 0; k < nrow_full; ++k) if (!constrained[k]) t.push_back(k);
  for (int l = p - q; l < p; ++l) t.push_back(l);
  const int nb = static_cast<int>(t.size()) - q;       // = |K| + q

  std::vector<Eigen::Triplet<double>> trips;
  trips.reserve(static_cast<size_t>(q) * (p + q) + nb);
  std::vector<double> Bv(q);
  std::vector<double> colvals;
  for (int a = 0; a < nb; ++a) {
    const double* ta = &t[a];                          // ta[0..q]
    const int lo = std::max(0, static_cast<int>(ta[0]) + q);
    const int hi = std::min(p - 1, static_cast<int>(ta[q]));
    colvals.assign(std::max(hi - lo + 1, 0), 0.0);
    double ss = 0.0;
    for (int j = lo; j <= hi; ++j) {
      double x = j - q;
      for (int i = 0; i < q; ++i) Bv[i] = (ta[i] <= x && x < ta[i + 1]) ? 1.0 : 0.0;
      for (int r = 2; r <= q; ++r) {
        x = j - q + r - 1;
        const int nr = q + 1 - r;
        for (int i = 0; i < nr; ++i) {
          const double w1 = (x - ta[i]) / (ta[i + r - 1] - ta[i]);
          const double w2 = (ta[i + r] - x) / (ta[i + r] - ta[i + 1]);
          Bv[i] = w1 * Bv[i] + w2 * Bv[i + 1];
        }
      }
      colvals[j - lo] = Bv[0];
      ss += Bv[0] * Bv[0];
    }
    const double inv = ss > 0.0 ? 1.0 / std::sqrt(ss) : 1.0;
    for (int j = lo; j <= hi; ++j)
      if (colvals[j - lo] != 0.0) trips.emplace_back(j, a, colvals[j - lo] * inv);
  }
  Eigen::SparseMatrix<double> N(p, nb);
  N.setFromTriplets(trips.begin(), trips.end());
  N.makeCompressed();
  return N;
}

}  // namespace detail

// force_mode: 0 auto (union-find for differences, singletons and empty rows,
// else discrete B-splines if every row is a q-th difference stencil, q >= 2,
// else SparseQR); 1 union-find; 2 SparseQR; 3 discrete B-splines (falls back
// to SparseQR when the stencil check fails, so it can never return a wrong N).
inline Eigen::SparseMatrix<double> null_basis(
    const Eigen::SparseMatrix<double>& M, int force_mode = 0) {
  if (force_mode == 2) return detail::general_null_basis(M);
  if ((force_mode == 0 || force_mode == 1) && detail::is_structured(M))
    return detail::structured_null_basis(M);
  int q = 0;
  std::vector<int> S;
  if (detail::detect_difference_stencil(M, q, S))
    return detail::dbspline_null_basis(static_cast<int>(M.cols()), q, S);
  return detail::general_null_basis(M);
}

}  // namespace sparsenal

#endif  // SPARSENAL_NULL_BASIS_H
