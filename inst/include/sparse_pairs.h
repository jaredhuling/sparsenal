#ifndef SPARSENAL_SPARSE_PAIRS_H
#define SPARSENAL_SPARSE_PAIRS_H

#include "sparse_design.h"

namespace sparsenal {

// A matching of columns encountered on one fixed working design. Use
// three large entries to propose partners and the weighted, centered
// inner product to verify them. No ordering of the columns is assumed.
struct SparsePairs {
  std::vector<int> mate, owner;
  std::vector<double> cross;
  bool found = false;
  // The sparse GLM path owns this cache. Index by original column,
  // since the sieve can reorder columns between least squares solves.
  std::vector<int>* row_cache = nullptr;

  SparsePairs() = default;
  void reset() {
    mate.clear();
    owner.clear();
    cross.clear();
    found = false;
  }

  explicit SparsePairs(const SparseAffineDesign& A, bool enabled) {
    if (enabled) init(A);
  }
  void init(const SparseAffineDesign& A) {
    mate.assign(A.cols(), -2);  // unseen, -1 if seen but unpaired
    cross.resize(A.cols());
    owner.assign(3 * size_t(A.rows()), -1);
  }

  void visit(const SparseAffineDesign& A, int j, const VectorXd& d, const VectorXd& m) {
    if (mate[j] != -2) return;
    mate[j] = -1;
    if (!(d(j) > 0)) return;
    int local[3];
    int* row = local;
    if (row_cache) {
      if (row_cache->empty()) row_cache->assign(3 * size_t(A.raw->cols()), -2);
      row = row_cache->data() + 3 * size_t(A.columns[j]);
    }
    if (!row_cache || row[0] == -2) {
      std::fill(row, row + 3, -1);
      double top[3] = {};
      using It = SparseAffineDesign::Sparse::InnerIterator;
      for (It it(*A.raw, A.columns[j]); it; ++it) {
        const double v = std::abs(row_cache ? it.value() : A.row_scale(it.row()) * it.value());
        if (v <= top[2]) continue;
        int h = 2;
        while (h && v > top[h-1]) {
          top[h] = top[h-1]; row[h] = row[h-1]; --h;
        }
        row[h] = it.row(); top[h] = v;
      }
    }
    int seen[9], count = 0;
    for (int q = 0; q < 3; ++q) {
      const int i = row[q];
      if (i < 0) break;
      int* slots = owner.data() + 3 * size_t(i);
      for (int h=0; h<3; ++h) {
        const int k = slots[h];
        if (k < 0) break;
        if (mate[k] != -1) continue;
        // Repeated GLM searches require two shared rows before the
        // more expensive merge. At most three slots per distinct row.
        if (row_cache && std::find(seen, seen + count, k) == seen + count) {
          seen[count++] = k;
          continue;
        }
        if (match(A,j,k,d,m)) return;
      }
      slots[2] = slots[1]; slots[1] = slots[0]; slots[0] = j;
    }
  }

  bool match(const SparseAffineDesign& A, int j, int k, const VectorXd& d, const VectorXd& m) {
    using It = SparseAffineDesign::Sparse::InnerIterator;
    It a(*A.raw, A.columns[j]), b(*A.raw, A.columns[k]);
    double g = 0.0;
    while (a && b) {
      if (a.row() < b.row()) { ++a; continue; }
      if (a.row() > b.row()) { ++b; continue; }
      const double r = A.row_scale(a.row());
      g += (r * a.value()) * (r * b.value());
      ++a; ++b;
    }
    const double cj = A.center(j)*A.invscale(j), ck = A.center(k)*A.invscale(k);
    g = g*A.invscale(j)*A.invscale(k) - cj*m(k) - ck*m(j) + cj*ck*A.row_weight_sum;
    const double denom = d(j)*d(k);
    // Skip weak pairs and nearly singular systems. A poor proposal
    // only changes the order of visits. All full checks still apply.
    if (g*g > 0.49*denom && g*g < (1.0-1e-8)*denom) {
      found = true;
      mate[j] = k; mate[k] = j;
      cross[j] = cross[k] = g;
      return true;
    }
    return false;
  }

  // Test each axis by the KKT inequality for its missing coordinate.
  // Otherwise the two violations determine the signs by convexity of
  // the loss profiled over the other coordinate.
  static bool solve(double a, double b, double g, double u, double v,
                    double l, double h, double& x, double& y) {
    if (!std::isfinite(u) || !std::isfinite(v)) return false;
    const double x0 = std::copysign(std::max(0.0, std::abs(u)-l),u)/a;
    const double vy = v-g*x0;
    if (std::abs(vy) <= h) { x=x0; y=0; return std::isfinite(x); }
    const double y0 = std::copysign(std::max(0.0, std::abs(v)-h),v)/b;
    const double ux = u-g*y0;
    if (std::abs(ux) <= l) { x=0; y=y0; return std::isfinite(y); }
    const double det = a*b-g*g;
    const double s = u-std::copysign(l,ux), t = v-std::copysign(h,vy);
    x=std::fma(b,s,-g*t)/det; y=std::fma(-g,x,t)/b;
    return x*ux > 0.0 && y*vy > 0.0 && std::isfinite(x) && std::isfinite(y);
  }
};
} // namespace sparsenal
#endif
