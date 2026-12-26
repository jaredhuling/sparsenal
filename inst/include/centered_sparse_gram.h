#ifndef SPARSENAL_CENTERED_SPARSE_GRAM_H
#define SPARSENAL_CENTERED_SPARSE_GRAM_H
#include "sparse_design.h"
#include "sparse_factor.h"
#include "genlasso_graph_pcg.h"

namespace sparsenal {

// A profiled intercept subtracts uu' from the sparse uncentered Gram G.
// Factor B = G + shift I. Only its ordering can survive a weight change.
// The same representation applies after contraction to graph components.
class CenteredSparseGram {
  using Sparse = Eigen::SparseMatrix<double>;
  Sparse base;
  VectorXd diagonal, u, v;
  double denominator = 0.0;
  SparsePattern pattern;
  SparseRowQuadratic rows;
  FillProbeT<Eigen::SimplicialLLT<Sparse>> factor;
  bool diagonal_only = false;
  Eigen::LLT<MatrixXd> small;
  bool dense_reduced = false;

  VectorXd solve_base(const VectorXd& rhs) const {
    if (diagonal_only) return rhs.cwiseQuotient(base.diagonal());
    return factor.solve(rhs);
  }

  bool factorize(bool reduced = false) {
    dense_reduced = false;
    diagonal_only = base.nonZeros() == base.cols();
    if (!diagonal_only) {
      if (!pattern.matches(base)) {
        {
          KernelFrame frame(Kernel::symbolic_analysis);
          factor.analyzePattern(base);
          pattern.record(base);
        }
        if (factor.flops() > std::min(128.0 * base.rows(), graph_pcg_flops_threshold())) {
          pattern.outer.clear();
          // A sparse design need not give a sparse component matrix. Keep
          // a bounded dense factor here if doing so avoids a p by p retry.
          if (reduced && base.rows() <= 384) {
            MatrixXd M(base);
            M.noalias() -= u*u.transpose();
            kernel_factorize(small,M);
            dense_reduced = small.info() == Eigen::Success;
            return dense_reduced;
          }
          return false;
        }
      }
      KernelFrame frame(Kernel::factorization);
      factor.factorize(base);
      if (factor.info() != Eigen::Success) return false;
    }
    v = solve_base(u);
    denominator = 1.0 - u.dot(v);
    // A nearly aliased intercept can lose most of the significant digits
    // in this subtraction. Retry with the explicitly centered Gram.
    return denominator > 1e-6 && std::isfinite(denominator) && v.allFinite();
  }

 public:
  // Call once on a tall path. Bound the number of products before forming
  // X'WX. A row containing k stored predictors contributes at most k^2.
  static bool eligible(const SparseAffineDesign& x) {
    const int p = x.cols();
    if (p < 128 || x.rows() < p || !x.row_scale.isOnes(0.0)) return false;
    std::vector<int> count(x.rows(), 0);
    double work = 0;
    for (int col : x.columns)
      for (Sparse::InnerIterator it(*x.raw, col); it; ++it) {
        work += 1.0 + 2.0 * count[it.row()]++;
        if (work > 32.0 * x.rows()) return false;
      }
    return true;
  }

  // x has already been centered at the current weighted means. The
  // sparse values still hold the original columns, including implicit zeros.
  bool prepare(const SparseAffineDesign& x, const Sparse* dt = nullptr) {
    KernelFrame frame(Kernel::gram);
    const int p = x.cols();
    if (!(x.row_weight_sum > 0.0) || !std::isfinite(x.row_weight_sum)) return false;
    Sparse weighted(x.rows(), p);
    Eigen::Index nnz = 0;
    for (int col : x.columns)
      nnz += x.raw->outerIndexPtr()[col+1] - x.raw->outerIndexPtr()[col];
    weighted.reserve(nnz);
    for (int j = 0; j < p; ++j) {
      weighted.startVec(j);
      for (Sparse::InnerIterator it(*x.raw, x.columns[j]); it; ++it)
        weighted.insertBack(it.row(), j) = x.row_scale(it.row()) * it.value() * x.invscale(j);
    }
    weighted.finalize();
    base = weighted.transpose() * weighted;
    if (base.nonZeros() > 12.0 * p) return false;
    u = std::sqrt(x.row_weight_sum) * x.center.cwiseProduct(x.invscale);
    for (int j = 0; j < p; ++j) {
      const double d = base.coeffRef(j,j);
      if (d > 0.0 && d - u(j)*u(j) < 1e-7 * d) return false;
    }
    base.makeCompressed();
    if (dt) include_local_pairs(base,*dt);
    diagonal = base.diagonal();
    return true;
  }

  bool shift(double s) {
    rows.reset();
    base.diagonal() = (diagonal.array() + s).matrix();
    return factorize();
  }

  VectorXd solve(const VectorXd& rhs) const {
    if (dense_reduced) return small.solve(rhs);
    VectorXd ans = solve_base(rhs);
    ans += (v.dot(rhs) / denominator) * v;
    return ans;
  }

  const Sparse& uncentered() const { return base; }
  const VectorXd& center_vector() const { return u; }

  // c' (B-uu')^{-1} c = c' B^{-1} c + (c' v)^2 / (1-u'v).
  double row_quadratic(const Sparse& ct, int j, int requests) {
    double correction = 0.0, value = 0.0;
    for (Sparse::InnerIterator it(ct,j); it; ++it) {
      correction += it.value() * v(it.row());
      if (diagonal_only) value += it.value()*it.value() / base.valuePtr()[it.row()];
    }
    if (!diagonal_only) value = rows.evaluate(factor,ct,j,requests);
    return value + correction*correction / denominator;
  }

  VectorXd product(const VectorXd& x) const {
    return base*x - u.dot(x)*u;
  }

  // Form N' B N and N' u in component coordinates. A negative label
  // denotes a pinned component, whose indicator is omitted from N.
  bool contract(const CenteredSparseGram& full, const std::vector<int>& label, int q) {
    u.setZero(q);
    if (full.diagonal_only) {
      VectorXd sums = VectorXd::Zero(q);
      for (int j = 0; j < full.base.cols(); ++j) if (label[j] >= 0) {
        u(label[j]) += full.u(j);
        sums(label[j]) += full.base.valuePtr()[j];
      }
      base.resize(q,q);
      base.setIdentity();
      base.diagonal() = sums;
      return factorize(true);
    }
    std::vector<Eigen::Triplet<double>> entries;
    entries.reserve(full.base.nonZeros());
    for (int j = 0; j < full.base.cols(); ++j) {
      const int b = label[j];
      if (b < 0) continue;
      u(b) += full.u(j);
      for (Sparse::InnerIterator it(full.base,j); it; ++it) {
        const int a = label[it.row()];
        if (a >= 0) entries.emplace_back(a,b,it.value());
      }
    }
    base.resize(q,q);
    base.setFromTriplets(entries.begin(),entries.end());
    return factorize(true);
  }
};
} // namespace sparsenal
#endif
