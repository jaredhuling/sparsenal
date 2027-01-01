// Compensated products for nearly dependent unpenalized columns.
// Ogita, Rump and Oishi (2005), Accurate sum and dot product,
// SIAM J. Sci. Comput. 26, 1955-1988, Algorithms 3.1, 3.5 and 5.3.
// Each dot product includes its optional intercept before final rounding.
// [[Rcpp::depends(RcppEigen)]]
#include "sparsenal_types.h"
#include <algorithm>
#include <cmath>
#include <vector>

// [[Rcpp::export(.compensated_product)]]
Rcpp::NumericMatrix compensated_product(const Rcpp::NumericMatrix& X,
    const Rcpp::NumericMatrix& B, const Rcpp::NumericVector& a) {
  const int n = X.nrow(), p = X.ncol(), k = B.ncol();
  if (B.nrow() != p || (a.size() && a.size() != k))
    Rcpp::stop("Incompatible dimensions for a compensated product.");
  Rcpp::NumericMatrix ans(n, k);
  if (!n || !k) return ans;
  // Iterate down columns. Each row still accumulates products in
  // predictor order, with one compensated sum per observation. A zero
  // slope adds exactly zero unless an input is nonfinite. Check the
  // design once when a path can benefit from skipping zero slopes.
  const bool finite = k > 1 &&
    std::all_of(X.begin(), X.end(), [](double x) { return std::isfinite(x); });
  std::vector<double> correction(n);
  for (int j = 0; j < k; ++j) {
    Rcpp::checkUserInterrupt();
    double* out = ans.begin() + static_cast<R_xlen_t>(j) * n;
    std::fill(out, out + n, a.size() ? a[j] : 0.0);
    std::fill(correction.begin(), correction.end(), 0.0);
    for (int l = 0; l < p; ++l) {
      const double y = B(l, j);
      if (finite && y == 0.0) continue;
      const double* column = X.begin() + static_cast<R_xlen_t>(l) * n;
      for (int i = 0; i < n; ++i) {
        const double x = column[i], sum = out[i];
        const double prod = x * y;
        const double err = std::fma(x, y, -prod);
        const double next = sum + prod;
        const double t = next - sum;
        correction[i] += ((sum - (next - t)) + (prod - t)) + err;
        out[i] = next;
      }
    }
    for (int i = 0; i < n; ++i) out[i] += correction[i];
  }
  return ans;
}

// A small sample of the free block can request a full factorization.
// It cannot change the fitted design or the certificate. Selection and
// pair differences give connected components with one shared level each.
// A selection pins that component. Exactly opposite entries are required.

// [[Rcpp::export(.free_screen)]]
Rcpp::IntegerVector free_screen(SEXP x, SEXP D, Rcpp::IntegerVector free_cols,
                               SEXP weights, bool intercept, int n, int p,
                                double ratio) {
  using namespace Rcpp;
  IntegerVector skip;
  if (p < 1 || n < 1 || XLENGTH(free_cols) > p) return skip;
  std::vector<int> group(p, -1);
  int k = 0;
  if (Rf_isNull(D)) {
    for (int j : free_cols) {
      if (j < 1 || j > p || group[j - 1] >= 0) return skip;
      group[j - 1] = k++;
    }
  } else {
    S4 d(D);
    const IntegerVector dim = d.slot("Dim"), start = d.slot("p"), row = d.slot("i");
    const NumericVector val = d.slot("x");
    if (dim.size() != 2 || dim[1] != p || dim[0] < 0 || start.size() != p + 1 ||
        row.size() != val.size() || row.size() > 2.0 * dim[0]) return skip;
    std::vector<int> parent(p), first(dim[0], -1);
    std::vector<double> coefficient(dim[0], 0);
    for (int j = 0; j < p; ++j) parent[j] = j;
    auto find = [&](int a) {
      while (a != parent[a]) {
        parent[a] = parent[parent[a]];
        a = parent[a];
      }
      return a;
    };
    for (int j = 0; j < p; ++j) {
      if (start[j] < 0 || start[j + 1] > row.size()) return skip;
      for (int r = start[j]; r < start[j + 1]; ++r) {
        int i = row[r];
        if (i < 0 || i >= dim[0]) return skip;
        if (val[r] == 0) continue;
        if (first[i] == -1) {
          first[i] = j;
          coefficient[i] = val[r];
        } else {
          if (first[i] < 0 || coefficient[i] != -val[r]) return skip;
          parent[find(j)] = find(first[i]);
          first[i] = -2;
        }
      }
    }
    for (int j : first) if (j >= 0) group[find(j)] = -2;
    for (int j = 0; j < p; ++j) {
      int a = find(j);
      if (group[a] == -1) group[a] = k++;
      group[j] = group[a];
    }
  }
  // A design with disjoint pairs can have many free group means.
  // Bound the screening work here. R also bounds the full rank check.
  if (k < 1 || k > (Rf_isNull(D) ? 128 : 512) ||
      (Rf_isNull(D) && k + intercept > n)) return skip;
  // Dense and sparse designs use the same deterministic subsample.
  const bool weighted = !Rf_isNull(weights);
  NumericVector w;
  if (weighted) {
    w = as<NumericVector>(weights);
    if (w.size() != n) return skip;
  }
  const int want = std::min(n, std::max(32, 2 * k));
  std::vector<int> rows;
  for (int t = 0; t < want; ++t) {
    int i = static_cast<int>((n - 1.0) * t / std::max(1, want - 1));
    if (!weighted || w[i] > 0) rows.push_back(i);
  }
  const int m = static_cast<int>(rows.size());
  // In an analysis penalty, equality can mean that the free levels
  // interpolate every positive weight row. Check it on the full data.
  if (m > k + intercept || (m == k + intercept && Rf_isNull(D))) {
    std::vector<double> v(m * k, 0);
    if (Rf_isMatrix(x)) {
      NumericMatrix X = as<NumericMatrix>(x);
      if (X.nrow() != n || X.ncol() != p) return skip;
      for (int j = 0; j < p; ++j) if (group[j] >= 0) {
        double* a = v.data() + m * group[j];
        for (int r = 0; r < m; ++r) a[r] += X(rows[r], j);
      }
    } else {
      S4 X(x);
      const IntegerVector dim = X.slot("Dim"), start = X.slot("p"), row = X.slot("i");
      const NumericVector val = X.slot("x");
      if (dim.size() != 2 || dim[0] != n || dim[1] != p || start.size() != p + 1 ||
          row.size() != val.size()) return skip;
      for (int j = 0; j < p; ++j) if (group[j] >= 0) {
        if (start[j] < 0 || start[j + 1] < start[j] || start[j + 1] > row.size()) return skip;
        double* a = v.data() + m * group[j];
        auto it = row.begin() + start[j], end = row.begin() + start[j + 1];
        for (int r = 0; r < m && it != end; ++r) {
          it = std::lower_bound(it, end, rows[r]);
          if (it != end && *it == rows[r]) a[r] += val[it - row.begin()];
        }
      }
    }
    // The sample only decides whether to do a pivoted QR on the
    // positive weight rows. Use a tenfold margin for subsampling.
    const double limit = std::min(0.5, 10.0 * ratio);
    const double cutoff = limit * limit;
    double hi = m, lo = R_PosInf;
    if (k > 128) {
      // For a full rank matrix, the diagonal of the Cholesky
      // factor of X'X gives the successive residual lengths in
      // Gram-Schmidt. On larger blocks use matrix products to
      // compute them. A failed factorization requests the full QR.
      Eigen::Map<Eigen::MatrixXd> V(v.data(), m, k);
      hi = std::max(hi, V.colwise().squaredNorm().maxCoeff());
      if (intercept) V.rowwise() -= V.colwise().mean().eval();
      Eigen::MatrixXd G = Eigen::MatrixXd::Zero(k, k);
      sparsenal::add_gram(G, V.transpose());
      Eigen::LLT<Eigen::MatrixXd> factor(G);
      if (factor.info() == Eigen::Success && std::isfinite(hi))
        lo = factor.matrixLLT().diagonal().array().square().minCoeff();
      else lo = 0;
    } else {
      for (int j = 0; j < k; ++j) {
        double* a = v.data() + m * j;
        double mean = 0, norm2 = 0;
        for (int r = 0; r < m; ++r) { mean += a[r]; norm2 += a[r] * a[r]; }
        hi = std::max(hi, norm2);
        if (intercept) for (int r = 0; r < m; ++r) a[r] -= mean / m;
        for (int l = 0; l < j; ++l) {
          const double* q = v.data() + m * l;
          double dot = 0;
          for (int r = 0; r < m; ++r) dot += q[r] * a[r];
          for (int r = 0; r < m; ++r) a[r] -= dot * q[r];
        }
        norm2 = 0;
        for (int r = 0; r < m; ++r) norm2 += a[r] * a[r];
        lo = std::min(lo, norm2);
        if (!(lo > cutoff * hi)) { lo = 0; break; }
        double scale = 1.0 / std::sqrt(norm2);
        for (int r = 0; r < m; ++r) a[r] *= scale;
      }
    }
    if (lo > cutoff * hi) return skip;
  }
  IntegerVector id(p);
  for (int j = 0; j < p; ++j) id[j] = std::max(0, group[j] + 1);
  return id;
}
