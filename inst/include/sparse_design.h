#ifndef SPARSENAL_SPARSE_DESIGN_H
#define SPARSENAL_SPARSE_DESIGN_H

#include "sparsenal_types.h"
#include <memory>
#include <numeric>
#include <type_traits>
#include <vector>

namespace sparsenal {

// A = diag(row_scale) (X[, columns] - 1 center') diag(1 / scale).
// Centering is a rank-one correction; it never changes the CSC storage of X.
// Column views share ownership of X, including empty intercept-only views.
class SparseAffineDesign {
public:
  using Sparse = Eigen::SparseMatrix<double>;
  std::shared_ptr<const Sparse> raw;
  std::vector<int> columns;
  VectorXd center, invscale, row_scale;
  double row_weight_sum = 0.0;

  SparseAffineDesign() = default;
  SparseAffineDesign(int /*n*/, int /*p*/) {} // lazily initialized weighted design
  SparseAffineDesign(const Eigen::Map<Eigen::SparseMatrix<double>>& X,
                     const VectorXd& center_, const VectorXd& scale_, double r)
      : SparseAffineDesign(X, center_, scale_, VectorXd::Constant(X.rows(), r)) {}
  // Per-row scale: observation-weighted Gaussian fits pass sqrt(w_i / n).
  SparseAffineDesign(const Eigen::Map<Eigen::SparseMatrix<double>>& X,
                     const VectorXd& center_, const VectorXd& scale_, const VectorXd& r)
      : columns(X.cols()), center(center_),
        invscale(scale_.cwiseInverse()), row_scale(r) {
    auto storage = std::make_shared<Sparse>(X);
    // A fully stored column can be centered in its owned CSC values without
    // introducing entries. This also protects constant/nearly constant dense
    // columns in an otherwise sparse matrix from cancellation in lazy shifts.
    for (int j = 0; j < X.cols(); ++j)
      if (storage->outerIndexPtr()[j+1] - storage->outerIndexPtr()[j] == X.rows()) {
        for (Sparse::InnerIterator it(*storage, j); it; ++it) it.valueRef() -= center(j);
        center(j) = 0.0;
      }
    raw = storage;
    std::iota(columns.begin(), columns.end(), 0);
    row_weight_sum = row_scale.squaredNorm();
  }
  int rows() const { return row_scale.size(); }
  int cols() const { return columns.size(); }
  VectorXd operator*(const VectorXd& b) const {
    KernelFrame profile(Kernel::product);
    VectorXd out = VectorXd::Zero(rows());
    double shift = 0.0;
    for (int j = 0; j < cols(); ++j) if (b(j) != 0.0) {
      const double v = invscale(j) * b(j);
      shift += center(j) * v;
      for (Sparse::InnerIterator it(*raw, columns[j]); it; ++it)
        out(it.row()) += it.value() * v;
    }
    return row_scale.cwiseProduct((out.array() - shift).matrix());
  }
  VectorXd transpose_product(const VectorXd& b) const {
    KernelFrame profile(Kernel::transpose);
    const VectorXd rb = row_scale.cwiseProduct(b);
    const double sum = rb.sum();
    VectorXd out(cols());
    for (int j = 0; j < cols(); ++j) {
      double dot = 0.0;
      for (Sparse::InnerIterator it(*raw, columns[j]); it; ++it)
        dot += it.value() * rb(it.row());
      out(j) = invscale(j) * (dot - center(j) * sum);
    }
    return out;
  }
  struct Transpose {
    const SparseAffineDesign& A;
    VectorXd operator*(const VectorXd& b) const { return A.transpose_product(b); }
  };
  Transpose transpose() const { return Transpose{*this}; }
  VectorXd col(int j) const {
    KernelFrame profile(Kernel::column);
    VectorXd out = VectorXd::Constant(rows(), -center(j));
    for (Sparse::InnerIterator it(*raw, columns[j]); it; ++it)
      out(it.row()) += it.value();
    return row_scale.cwiseProduct(out) * invscale(j);
  }
  // out += column j. Only the stored entries are visited when it is not centered.
  template <class Out> void add_col(int j, Out&& out) const {
    if (center(j) != 0.0) { out += col(j); return; }
    KernelFrame profile(Kernel::column);
    for (Sparse::InnerIterator it(*raw, columns[j]); it; ++it)
      out(it.row()) += row_scale(it.row()) * it.value() * invscale(j);
  }
  SparseAffineDesign subset(const std::vector<int>& indices) const {
    SparseAffineDesign out;
    out.raw = raw; out.row_scale = row_scale;
    out.row_weight_sum = row_weight_sum;
    out.columns.resize(indices.size());
    out.center.resize(indices.size()); out.invscale.resize(indices.size());
    for (int j = 0; j < (int)indices.size(); ++j) {
      out.columns[j] = columns[indices[j]];
      out.center(j) = center(indices[j]); out.invscale(j) = invscale(indices[j]);
    }
    return out;
  }
  double column_norm2(int j, double* moment = nullptr) const {
    KernelFrame profile(Kernel::norm);
    // Two-pass centered sum, including implicit zeros. Avoid E[X^2]-E[X]^2
    // cancellation for constant and nearly constant stored columns.
    double ss = 0.0, stored_weight = 0.0, sum = 0.0;
    int count = 0;
    for (Sparse::InnerIterator it(*raw, columns[j]); it; ++it) {
      const double w = row_scale(it.row()) * row_scale(it.row());
      const double v = it.value() - center(j);
      ss += w * v * v; stored_weight += w; ++count;
      if (moment) sum += w * it.value();
    }
    if (moment) *moment = sum * invscale(j);
    const double missing = count == rows() ? 0.0 :
      std::max(0.0, row_weight_sum - stored_weight);
    return (ss + missing * center(j) * center(j)) * invscale(j) * invscale(j);
  }
  MatrixXd gram() const {
    KernelFrame profile(Kernel::gram);
    // A' A from the sparse uncentered product and rank-one corrections.
    // Callers bound p (p <= 3000) or, for tall GLM genlasso, use this p x p
    // Gram in place of an n x p dense working copy.
    std::vector<Eigen::Triplet<double>> entries;
    VectorXd m = VectorXd::Zero(cols());
    for (int j = 0; j < cols(); ++j)
      for (Sparse::InnerIterator it(*raw, columns[j]); it; ++it) {
        const double r = row_scale(it.row());
        const double v = it.value() * invscale(j);
        entries.emplace_back(it.row(), j, r * v);
        m(j) += r * r * v;
      }
    Sparse B(rows(), cols()); B.setFromTriplets(entries.begin(), entries.end());
    MatrixXd G = MatrixXd(B.transpose() * B);
    const VectorXd c = center.cwiseProduct(invscale);
    G.noalias() -= c * m.transpose();
    G.noalias() -= m * c.transpose();
    G.noalias() += row_weight_sum * c * c.transpose();
    for (int j = 0; j < cols(); ++j) {
      G(j,j) = column_norm2(j);
      // A truly constant column is zero even when the rank-one arithmetic
      // leaves a small cancellation error in its off-diagonal entries.
      if (G(j,j) == 0.0) { G.row(j).setZero(); G.col(j).setZero(); }
    }
    return G;
  }
};

// Gaussian sparse wrappers: the default row scale is 1/sqrt(n); an
// observation-weighted fit supplies sqrt(w_i / n) with sum(w) = n.
inline VectorXd gaussian_row_scale(int n, const Rcpp::Nullable<Rcpp::NumericVector>& r) {
  if (r.isNull()) return VectorXd::Constant(n, 1.0 / std::sqrt((double)n));
  const Rcpp::NumericVector v(r.get());
  if (v.size() != n) Rcpp::stop("row_scale must have one entry per row.");
  VectorXd out(n);
  for (int i = 0; i < n; ++i) {
    if (!std::isfinite(v[i]) || v[i] < 0.0) Rcpp::stop("row_scale must be finite and nonnegative.");
    out(i) = v[i];
  }
  return out;
}

inline double design_column_dot(const MatrixXd& A, int j, const VectorXd& b) {
  return A.col(j).dot(b);
}
inline double design_column_dot(const SparseAffineDesign& A, int j, const VectorXd& b) {
    KernelFrame profile(Kernel::column_dot);
  double dot = 0.0;
  for (SparseAffineDesign::Sparse::InnerIterator it(*A.raw, A.columns[j]); it; ++it)
    dot += it.value() * A.row_scale(it.row()) * b(it.row());
  return A.invscale(j) * (dot - A.center(j) * A.row_scale.dot(b));
}
// Cache the rank-one centering correction when several columns use one RHS.
inline double design_center_dot(const MatrixXd&,const VectorXd&){return 0.0;}
inline double design_center_dot(const SparseAffineDesign& A,const VectorXd& b){
  return A.row_scale.dot(b);
}
inline double design_column_dot(const MatrixXd& A,int j,const VectorXd& b,double){
  return A.col(j).dot(b);
}
inline double design_column_dot(const SparseAffineDesign& A,int j,const VectorXd& b,double center_dot){
  KernelFrame profile(Kernel::column_dot);
  double dot=0.0;
  for(SparseAffineDesign::Sparse::InnerIterator it(*A.raw,A.columns[j]);it;++it)
    dot+=it.value()*A.row_scale(it.row())*b(it.row());
  return A.invscale(j)*(dot-A.center(j)*center_dot);
}

inline VectorXd design_mapped_product(const MatrixXd& A, const VectorXd& b,
                                      const Eigen::VectorXi* colmap = nullptr) {
  VectorXd out = VectorXd::Zero(A.rows());
  for (int j = 0; j < b.size(); ++j)
    if (b(j) != 0.0) out.noalias() += A.col(colmap ? (*colmap)(j) : j) * b(j);
  return out;
}
inline VectorXd design_mapped_product(const SparseAffineDesign& A, const VectorXd& b,
                                      const Eigen::VectorXi* colmap = nullptr) {
  if (!colmap) return A * b;
  VectorXd physical = VectorXd::Zero(A.cols());
  for (int j = 0; j < b.size(); ++j) physical((*colmap)(j)) += b(j);
  return A * physical;
}

inline MatrixXd design_gram(const MatrixXd& A) {
  MatrixXd G = MatrixXd::Zero(A.cols(), A.cols());
  add_gram(G, A.transpose());
  G.triangularView<Eigen::StrictlyUpper>() = G.transpose();
  return G;
}
inline MatrixXd design_gram(const SparseAffineDesign& A) { return A.gram(); }
inline double design_column_norm2(const MatrixXd& A, int j) { return A.col(j).squaredNorm(); }
inline double design_column_norm2(const SparseAffineDesign& A, int j) { return A.column_norm2(j); }
inline VectorXd design_support_product(const MatrixXd& A, const VectorXd& b) {
  VectorXd out = VectorXd::Zero(A.rows());
  for (int j = 0; j < A.cols(); ++j) if (b(j) != 0.0) out.noalias() += A.col(j) * b(j);
  return out;
}
inline VectorXd design_support_product(const SparseAffineDesign& A, const VectorXd& b) { return A * b; }
inline MatrixXd design_subset(const MatrixXd& A, const std::vector<int>& I) {
  MatrixXd out(A.rows(), I.size());
  for (int j = 0; j < (int)I.size(); ++j) out.col(j) = A.col(I[j]);
  return out;
}
inline SparseAffineDesign design_subset(const SparseAffineDesign& A, const std::vector<int>& I) { return A.subset(I); }
// A dense design read in place from memory its caller keeps alive (an R matrix),
// instead of a MatrixXd copy: Eigen::Map<MatrixXd> as the exported
// entries receive it, or Eigen::Map<const MatrixXd>. The same loops as the
// MatrixXd overloads above; without these overloads a map would convert to a
// temporary MatrixXd at every call.
using DenseDesignMap = Eigen::Map<const MatrixXd>;
// The design as the shared solvers take it: every dense form as a DenseDesignMap,
// so that each solver is compiled for one dense type.
template <typename T> struct DesignView { using type = DenseDesignMap; };
template <> struct DesignView<SparseAffineDesign> { using type = const SparseAffineDesign&; };
inline DenseDesignMap design_view(const MatrixXd& A) { return DenseDesignMap(A.data(), A.rows(), A.cols()); }
inline DenseDesignMap design_view(const Eigen::Map<MatrixXd>& A) { return DenseDesignMap(A.data(), A.rows(), A.cols()); }
inline const DenseDesignMap& design_view(const DenseDesignMap& A) { return A; }
inline const SparseAffineDesign& design_view(const SparseAffineDesign& A) { return A; }
// SSNAL_CV_NATIVE_OVERHEAD=0 restores the copies (dense_design_map_enabled,
// sparsenal_types.h).
template <typename T> struct is_dense_design_map : std::false_type {};
template <> struct is_dense_design_map<Eigen::Map<MatrixXd>> : std::true_type {};
template <> struct is_dense_design_map<Eigen::Map<const MatrixXd>> : std::true_type {};
template <typename Derived>
inline MatrixXd design_gram(const Eigen::MapBase<Derived>& A) {
  MatrixXd G = MatrixXd::Zero(A.cols(), A.cols());
  add_gram(G, A.transpose());
  G.triangularView<Eigen::StrictlyUpper>() = G.transpose();
  return G;
}
template <typename Derived>
inline VectorXd design_support_product(const Eigen::MapBase<Derived>& A, const VectorXd& b) {
  VectorXd out = VectorXd::Zero(A.rows());
  for (int j = 0; j < A.cols(); ++j) if (b(j) != 0.0) out.noalias() += A.col(j) * b(j);
  return out;
}
template <typename Derived>
inline MatrixXd design_subset(const Eigen::MapBase<Derived>& A, const std::vector<int>& I) {
  MatrixXd out(A.rows(), I.size());
  for (int j = 0; j < (int)I.size(); ++j) out.col(j) = A.col(I[j]);
  return out;
}
// The remaining column helpers for maps: the reduced GLM designs
// and their weighted copies are views of path-level buffers (work_buffer.h),
// Eigen::Map<const MatrixXd> and Eigen::Map<MatrixXd>. Same loops as the
// MatrixXd overloads, so the values are the same; without these a view would
// convert to a temporary MatrixXd at every call.
template <typename Derived>
inline double design_column_dot(const Eigen::MapBase<Derived>& A, int j, const VectorXd& b) {
  return A.col(j).dot(b);
}
template <typename Derived>
inline double design_center_dot(const Eigen::MapBase<Derived>&, const VectorXd&) { return 0.0; }
template <typename Derived>
inline double design_column_dot(const Eigen::MapBase<Derived>& A, int j, const VectorXd& b, double) {
  return A.col(j).dot(b);
}
template <typename Derived>
inline VectorXd design_mapped_product(const Eigen::MapBase<Derived>& A, const VectorXd& b,
                                      const Eigen::VectorXi* colmap = nullptr) {
  VectorXd out = VectorXd::Zero(A.rows());
  for (int j = 0; j < b.size(); ++j)
    if (b(j) != 0.0) out.noalias() += A.col(colmap ? (*colmap)(j) : j) * b(j);
  return out;
}
template <typename Derived>
inline double design_column_norm2(const Eigen::MapBase<Derived>& A, int j) { return A.col(j).squaredNorm(); }
// Dense designs held as a MatrixXd or read through a map.
template <typename T> struct is_dense_matrix_design
    : std::integral_constant<bool, std::is_same<T, MatrixXd>::value || is_dense_design_map<T>::value> {};
// A = I_n for non-Gaussian generalized-lasso denoising (x = NULL). Provides
// only the products glm_genlasso_kkt and the GLM path loop use; nothing n x n
// is formed. The path loop solves it in the intercept-free gauge u = a0 1 + beta
// (valid when D 1 = 0 and gamma = 0) and branches on this type.
struct IdentityDesign {
  int n;
  explicit IdentityDesign(int n_ = 0, int = 0) : n(n_) {}
  int rows() const { return n; }
  int cols() const { return n; }
  VectorXd operator*(const VectorXd& v) const { return v; }
  struct Transposed { VectorXd operator*(const VectorXd& v) const { return v; } };
  Transposed transpose() const { return Transposed(); }
};

template <typename Design> struct WeightedDesign { using type = MatrixXd; };
template <> struct WeightedDesign<SparseAffineDesign> { using type = SparseAffineDesign; };
template <> struct WeightedDesign<IdentityDesign> { using type = IdentityDesign; };
// A sparse matrix as a design without centering or scaling (it keeps a copy).
inline SparseAffineDesign uncentered_design(const Eigen::SparseMatrix<double>& X) {
  SparseAffineDesign out;
  out.raw = std::make_shared<const Eigen::SparseMatrix<double>>(X);
  out.columns.resize(X.cols());
  std::iota(out.columns.begin(), out.columns.end(), 0);
  out.center = VectorXd::Zero(X.cols());
  out.invscale = VectorXd::Ones(X.cols());
  out.row_scale = VectorXd::Ones(X.rows());
  out.row_weight_sum = X.rows();
  return out;
}
inline VectorXd design_weighted_mean(const MatrixXd& A, const VectorXd& w, double sum) {
  VectorXd out(A.cols());
  for (int j = 0; j < A.cols(); ++j) out(j) = w.dot(A.col(j)) / sum;
  return out;
}
template <typename Derived>
inline VectorXd design_weighted_mean(const Eigen::MapBase<Derived>& A, const VectorXd& w, double sum) {
  VectorXd out(A.cols());
  for (int j = 0; j < A.cols(); ++j) out(j) = w.dot(A.col(j)) / sum;
  return out;
}
inline VectorXd design_weighted_mean(const SparseAffineDesign& A, const VectorXd& w, double sum) {
  return (A.transpose() * w) / sum;
}
inline void design_reweight(MatrixXd& out, const MatrixXd& A, const VectorXd& r, const VectorXd& mean) {
  for (int j = 0; j < A.cols(); ++j) out.col(j) = r.cwiseProduct((A.col(j).array() - mean(j)).matrix());
}
// Map forms: a weighted copy written into a view of a path-level
// buffer, and/or from a reduced design held as a view.
template <typename Derived>
inline void design_reweight(MatrixXd& out, const Eigen::MapBase<Derived>& A, const VectorXd& r, const VectorXd& mean) {
  for (int j = 0; j < A.cols(); ++j) out.col(j) = r.cwiseProduct((A.col(j).array() - mean(j)).matrix());
}
inline void design_reweight(Eigen::Map<MatrixXd>& out, const MatrixXd& A, const VectorXd& r, const VectorXd& mean) {
  for (int j = 0; j < A.cols(); ++j) out.col(j) = r.cwiseProduct((A.col(j).array() - mean(j)).matrix());
}
template <typename Derived>
inline void design_reweight(Eigen::Map<MatrixXd>& out, const Eigen::MapBase<Derived>& A, const VectorXd& r, const VectorXd& mean) {
  for (int j = 0; j < A.cols(); ++j) out.col(j) = r.cwiseProduct((A.col(j).array() - mean(j)).matrix());
}
inline void design_reweight(SparseAffineDesign& out, const SparseAffineDesign& A,
                            const VectorXd& r, const VectorXd& mean) {
  KernelFrame profile(Kernel::reweight);
  out = A;
  out.center += mean.cwiseQuotient(A.invscale);
  out.row_scale = r;
  out.row_weight_sum = r.squaredNorm();
}

template <typename Design> class CdResidual {
  const Design& A;
  VectorXd r;
public:
  CdResidual(const Design& A_, const VectorXd& b,
             const VectorXd* = nullptr) : A(A_), r(b) {}
  void reset(const VectorXd& b) { r = b; }
  void subtract(int j, double delta) { r.noalias() -= A.col(j) * delta; }
  double dot(int j) const {
    KernelFrame profile(Kernel::column_dot); return A.col(j).dot(r); }
  const VectorXd& value() const { return r; }
  double norm2() const { return r.squaredNorm(); }
};

// Uncentered first moments for the scalar shift in CdResidual.
inline void sparse_column_moments(const SparseAffineDesign& A, VectorXd& m) {
  m.resize(A.cols());
  for (int j = 0; j < A.cols(); ++j) {
    double sum = 0.0;
    for (SparseAffineDesign::Sparse::InnerIterator it(*A.raw, A.columns[j]); it; ++it) {
      const double s = A.row_scale(it.row()); sum += s * s * it.value();
    }
    m(j) = sum * A.invscale(j);
  }
}

// Path-local products of the fixed Gaussian row scales and stored
// entries. The offsets index logical columns, even with a column map.
// Limit the values to 4 MiB per fit and fall back to the raw CSC loop.
struct SparseCdValues {
  std::vector<double> x;
  std::vector<int> start;
  explicit SparseCdValues(const SparseAffineDesign& A) {
    const char* e = std::getenv("SSNAL_CSC_PACK");
    if (A.raw->isCompressed() && !(e && e[0] == '0')) start.assign(A.cols(), -1);
  }
  const double* get(const SparseAffineDesign& A, int j, int first, int last) {
    if (first == last) return nullptr;
    if (start[j] < 0) {
      if (x.size() + (last - first) > 524288) return nullptr;
      start[j] = x.size();
      const int* rows = A.raw->innerIndexPtr();
      const double* values = A.raw->valuePtr();
      for (int k=first; k<last; ++k) x.push_back(values[k]*A.row_scale(rows[k]));
    }
    return x.data() + start[j];
  }
};

// The centering part of each coordinate update is a scalar shift. Updating
// one coordinate touches only its stored entries; materialize a full residual
// only for a full gradient or the existing Anderson objective safeguard.
template <> class CdResidual<SparseAffineDesign> {
  const SparseAffineDesign& A;
  VectorXd r, m;
  SparseCdValues* cache = nullptr;
  double shift = 0.0, row_dot, row_norm2;
public:
  void use_cache(SparseCdValues* c) { if (c && !c->start.empty()) cache=c; }
  CdResidual(const SparseAffineDesign& A_, const VectorXd& b,
             const VectorXd* moments = nullptr) : A(A_), r(b), m(A.cols()) {
    row_dot = A.row_scale.dot(r); row_norm2 = A.row_scale.squaredNorm();
    if (moments) { m = *moments; return; }
    sparse_column_moments(A, m);
  }
  void reset(const VectorXd& b) { r = b; shift = 0.0; row_dot = A.row_scale.dot(r); }
  void subtract(int j, double delta) {
    const double v = A.invscale(j) * delta;
    if (cache) {
      const int* col = A.raw->outerIndexPtr() + A.columns[j];
      const int* rows = A.raw->innerIndexPtr();
      const double* values = cache->get(A, j, col[0], col[1]);
      if (values) {
        for (int k=col[0]; k<col[1]; ++k) r(rows[k]) -= values[k-col[0]]*v;
        shift += A.center(j) * v;
        row_dot -= m(j) * delta;
        return;
      }
    }
    for (SparseAffineDesign::Sparse::InnerIterator it(*A.raw, A.columns[j]); it; ++it)
      r(it.row()) -= A.row_scale(it.row()) * it.value() * v;
    shift += A.center(j) * v;
    row_dot -= m(j) * delta;
  }
  double dot(int j) const {
    KernelFrame profile(Kernel::column_dot);
    double s = 0.0;
    if (cache) {
      const int* col = A.raw->outerIndexPtr() + A.columns[j];
      const int* rows = A.raw->innerIndexPtr();
      const double* values = cache->get(A, j, col[0], col[1]);
      if (values) {
        for (int k=col[0]; k<col[1]; ++k) s += values[k-col[0]]*r(rows[k]);
        return A.invscale(j) * s + shift * m(j) -
          A.center(j) * A.invscale(j) * (row_dot + shift * row_norm2);
      }
    }
    for (SparseAffineDesign::Sparse::InnerIterator it(*A.raw, A.columns[j]); it; ++it)
      s += it.value() * A.row_scale(it.row()) * r(it.row());
    return A.invscale(j) * s + shift * m(j) -
      A.center(j) * A.invscale(j) * (row_dot + shift * row_norm2);
  }
  VectorXd value() const { return r + shift * A.row_scale; }
  double norm2() const { return value().squaredNorm(); }
};

} // namespace sparsenal
#endif
