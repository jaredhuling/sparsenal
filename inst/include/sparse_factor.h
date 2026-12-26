#ifndef SPARSENAL_SPARSE_FACTOR_H
#define SPARSENAL_SPARSE_FACTOR_H
#include <RcppEigen.h>
#include "kernel_profile.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <vector>

namespace sparsenal {

// These workspaces belong to one solve. Only the symbolic analysis can
// survive a change in matrix values. Equal sizes and nnz are insufficient.
struct SparsePattern {
  using Matrix = Eigen::SparseMatrix<double>;
  std::vector<int> outer, inner;

  bool matches(const Matrix& a) const {
    return a.isCompressed() && a.rows() == a.cols() &&
        (int)outer.size() == a.outerSize() + 1 && (int)inner.size() == a.nonZeros() &&
        std::equal(outer.begin(), outer.end(), a.outerIndexPtr()) &&
        std::equal(inner.begin(), inner.end(), a.innerIndexPtr());
  }

  void record(const Matrix& a) {
    outer.assign(a.outerIndexPtr(), a.outerIndexPtr() + a.outerSize() + 1);
    inner.assign(a.innerIndexPtr(), a.innerIndexPtr() + a.nonZeros());
  }
};

// A free-set change may alter the pattern at any Newton iteration. Retain
// only the most recent analysis. Factorize again even for a damping retry.
struct FreeSetFactor {
  SparsePattern pattern;
  Eigen::SimplicialLDLT<SparsePattern::Matrix> ldlt;

  void compute(const SparsePattern::Matrix& k) {
    if (!pattern.matches(k)) {
      KernelFrame frame(Kernel::symbolic_analysis);
      ldlt.analyzePattern(k);
      pattern.record(k);
    }
    KernelFrame frame(Kernel::factorization);
    ldlt.factorize(k);
  }
};

class SparseRowQuadratic {
  using Matrix = SparsePattern::Matrix;
  // Selected inverse of P H P' = L L'. Use the Takahashi recursion
  // only on the filled graph of L (Zammit-Mangion and Rougier, 2018).
  // The entries below a pivot form a clique in that graph. Missing entries
  // outside it are unknown, never presumed zero.
  Eigen::VectorXd selected_;
  bool selected_ready_ = false, attempted_ = false;

  static int position(const Matrix& L, int i, int j) {
    if (i < j) std::swap(i,j);
    const int* rows = L.innerIndexPtr();
    const int* end = rows + L.outerIndexPtr()[j+1];
    const int* at = std::lower_bound(rows + L.outerIndexPtr()[j], end, i);
    return at != end && *at == i ? static_cast<int>(at - rows) : -1;
  }

  bool select_inverse(const Eigen::SimplicialLLT<Matrix>& llt_) {
    attempted_ = true;
    if (llt_.cols() < 48 ||
        std::getenv("SSNAL_NO_SELECTED_INVERSE")) return false;
    const Matrix& L = llt_.matrixL().nestedExpression();
    const int n = L.cols();
    // Bound both storage and the sum of squared column lengths. For
    // large dense fronts, individual triangular solves remain preferable.
    if (!L.isCompressed() || L.nonZeros() > 12.0*n) return false;
    const int* ptr = L.outerIndexPtr();
    for (int j = 0; j < n; ++j)
      if (ptr[j+1] - ptr[j] > 32) return false;
    KernelFrame frame(Kernel::active_diagonal);
    selected_.resize(L.nonZeros());
    const int* row = L.innerIndexPtr();
    const double* val = L.valuePtr();
    for (int j = n-1; j >= 0; --j) {
      const int d = ptr[j], end = ptr[j+1];
      if (d == end || row[d] != j || !(val[d] > 0.0)) return false;
      double diag = 1.0 / val[d];
      for (int k = d+1; k < end; ++k) {
        double sum = 0.0;
        for (int r = d+1; r < end; ++r) {
          const int idx = position(L, row[k], row[r]);
          if (idx < 0) return false;
          sum += selected_(idx) * val[r];
        }
        selected_(k) = -sum / val[d];
        diag -= selected_(k) * val[k];
      }
      selected_(d) = diag / val[d];
      if (!(selected_(d) > 0.0) || !std::isfinite(selected_(d))) return false;
    }
    return true;
  }

 public:
  void reset() { selected_ready_ = attempted_ = false; }

  // Evaluate c' H^{-1} c for a column of the transposed operator.
  // A cancellation-prone difference or an uncovered pair uses the full solve.
  double evaluate(const Eigen::SimplicialLLT<Matrix>& llt_,
                  const Matrix& ct, int j, int requests) {
    const int begin = ct.outerIndexPtr()[j], end = ct.outerIndexPtr()[j+1];
    const bool simple = ct.isCompressed() && end > begin && end - begin <= 8;
    if (simple && !attempted_ && requests >= 16) selected_ready_ = select_inverse(llt_);
    if (simple && selected_ready_) {
      const Matrix& L = llt_.matrixL().nestedExpression();
      const auto& P = llt_.permutationP();
      auto index = [&](int k) {
        const int i = ct.innerIndexPtr()[k];
        return P.size() ? P.indices()(i) : i;
      };
      double diag = 0.0, cross = 0.0;
      for (int k = begin; k < end; ++k) {
        const int i = index(k);
        const double a = ct.valuePtr()[k];
        diag += a*a * selected_(L.outerIndexPtr()[i]);
        for (int r = begin; r < k; ++r) {
          const int pos = position(L,i,index(r));
          if (pos < 0) return full(llt_,ct,j);
          cross += a * ct.valuePtr()[r] * selected_(pos);
        }
      }
      const double value = diag + 2*cross;
      if (std::isfinite(value) && value > 1e-5 * diag) return value;
    }
    return full(llt_,ct,j);
  }

 private:
  static double full(const Eigen::SimplicialLLT<Matrix>& factor, const Matrix& ct, int j) {
    const Eigen::VectorXd c(ct.col(j));
    return c.dot(factor.solve(c));
  }
};

// Insert structural zeros for short local contrasts, so the Cholesky
// pattern contains every pair needed for their quadratic forms. A diagonal
// Gram already has a direct formula. Avoid widening a nonlocal design.
inline void include_local_pairs(SparsePattern::Matrix& gram,
                                const SparsePattern::Matrix& ct) {
  using Matrix = SparsePattern::Matrix;
  const int p = gram.cols();
  if (p < 48 || gram.nonZeros() > 12.0*p || ct.cols() > 5.0*p ||
      !ct.isCompressed() || std::getenv("SSNAL_NO_SELECTED_INVERSE")) return;
  int width = 0;
  for (int j = 0; j < p; ++j)
    for (Matrix::InnerIterator it(gram,j); it; ++it) {
      int d = std::abs(int(it.row())-j);
      if (d > 4 && d < p-4) return;
      width = std::max(width,d);
    }
  if (!width) return;
  std::vector<Eigen::Triplet<double>> zeros;
  for (int j = 0; j < ct.cols(); ++j) {
    const int a = ct.outerIndexPtr()[j], b = ct.outerIndexPtr()[j+1];
    const int* row = ct.innerIndexPtr();
    if (b-a < 3 || b-a > 5 || row[b-1]-row[a] > 4) continue;
    for (int i = a; i < b; ++i)
      for (int k = a; k < i; ++k)
        if (!gram.coeff(row[i],row[k])) {
          zeros.emplace_back(row[i],row[k],0.0);
          zeros.emplace_back(row[k],row[i],0.0);
        }
  }
  if (zeros.empty()) return;
  Matrix pattern(p,p);
  pattern.setFromTriplets(zeros.begin(),zeros.end());
  gram += pattern;
  gram.makeCompressed();
}

// Within one quadratic subproblem G is fixed. Insert any missing diagonal
// once, then form G + shift I from the original diagonal at each outer step.
// A new quadratic (including an IRLS weight update) owns a new workspace.
class ShiftedSparseGram {
  using Matrix = SparsePattern::Matrix;
  Matrix shifted_;
  Eigen::SimplicialLLT<Matrix> llt_;
  Eigen::VectorXd base_, root_;
  bool ready_ = false;

  SparseRowQuadratic rows_;

 public:
  double row_quadratic(const Matrix& ct, int j, int requests) {
    if (!root_.size()) return rows_.evaluate(llt_,ct,j,requests);
    const Eigen::VectorXd c(ct.col(j));
    return c.dot(solve(c));
  }

  const Matrix& matrix() const { return shifted_; }

  void update(const Matrix& gram, double shift, const Matrix* ct = nullptr) {
    rows_.reset();
    if (!ready_) {
      shifted_ = gram;
      if (ct) include_local_pairs(shifted_, *ct);
      base_ = gram.diagonal();
      for (int j = 0; j < gram.cols(); ++j)
        shifted_.coeffRef(j,j) = base_(j) + shift;
      shifted_.makeCompressed();
      if (shifted_.nonZeros() != gram.cols()) {
        KernelFrame frame(Kernel::symbolic_analysis);
        llt_.analyzePattern(shifted_);
      }
      ready_ = true;
    } else {
      shifted_.diagonal() = (base_.array() + shift).matrix();
    }
    if (shifted_.nonZeros() == gram.cols()) {
      // Preserve the two triangular divisions used by the LLT solver.
      root_ = shifted_.diagonal().cwiseSqrt();
    } else {
      KernelFrame frame(Kernel::factorization);
      llt_.factorize(shifted_);
      if (llt_.info() != Eigen::Success)
        Rcpp::stop("Sparse Cholesky factorization of the shifted Gram matrix failed.");
    }
  }

  Eigen::VectorXd solve(const Eigen::VectorXd& rhs) const {
    if (root_.size()) return rhs.cwiseQuotient(root_).cwiseQuotient(root_);
    return llt_.solve(rhs);
  }
};
} // namespace sparsenal
#endif
