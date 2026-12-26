#ifndef SPARSENAL_COLUMN_PRODUCTS_H
#define SPARSENAL_COLUMN_PRODUCTS_H

#include "sparse_design.h"

namespace sparsenal {

// Products with selected columns in the supplied order. For sparse
// A=diag(r)(X-1 c')diag(s), apply the row scale and mean correction
// once per product. No length-p coefficient or gradient is needed.
template<class Design>
inline VectorXd active_product(const Design& A, const std::vector<int>& J,
                               const VectorXd& v) {
  KernelFrame profile(Kernel::active_product);
  kernel_columns(J.size());
  VectorXd out=VectorXd::Zero(A.rows());
  for (int k=0;k<v.size();++k)
    if (v(k)!=0.0) out.noalias()+=A.col(J[k])*v(k);
  return out;
}
inline VectorXd active_product(const SparseAffineDesign& A,
                               const std::vector<int>& J,const VectorXd& v) {
  KernelFrame profile(Kernel::active_product);
  kernel_columns(J.size());
  VectorXd out=VectorXd::Zero(A.rows());
  double shift=0;
  for (int k=0;k<v.size();++k) if (v(k)!=0.0) {
    const int j=J[k];
    const double b=A.invscale(j)*v(k);
    shift+=A.center(j)*b;
    for (SparseAffineDesign::Sparse::InnerIterator it(*A.raw,A.columns[j]);it;++it)
      out(it.row())+=it.value()*b;
  }
  return A.row_scale.cwiseProduct((out.array()-shift).matrix());
}

template<class Design>
inline VectorXd active_transpose(const Design& A, const std::vector<int>& J,
                                const VectorXd& v) {
  KernelFrame profile(Kernel::active_transpose);
  kernel_columns(J.size());
  VectorXd out(J.size());
  for (int k=0;k<out.size();++k) out(k)=A.col(J[k]).dot(v);
  return out;
}
inline VectorXd active_transpose(const SparseAffineDesign& A,
                                 const std::vector<int>& J,const VectorXd& v) {
  KernelFrame profile(Kernel::active_transpose);
  kernel_columns(J.size());
  const VectorXd rv=A.row_scale.cwiseProduct(v);
  const double sum=rv.sum();
  VectorXd out(J.size());
  for (int k=0;k<out.size();++k) {
    const int j=J[k];
    double dot=0;
    for (SparseAffineDesign::Sparse::InnerIterator it(*A.raw,A.columns[j]);it;++it)
      dot+=it.value()*rv(it.row());
    out(k)=A.invscale(j)*(dot-A.center(j)*sum);
  }
  return out;
}

// Diagonal of A_J' diag(w) A_J for the iterative refit. The common
// contribution from implicit zeros needs just one pass over the observations.
template<class Design>
inline VectorXd active_weighted_diagonal(const Design& A,const std::vector<int>& J,
                                         const VectorXd& w) {
  KernelFrame profile(Kernel::active_diagonal);
  kernel_columns(J.size());
  VectorXd out(J.size());
  if constexpr (std::is_same<Design,SparseAffineDesign>::value) {
    const double total=w.dot(A.row_scale.cwiseAbs2());
    for (int k=0;k<out.size();++k) {
      const int j=J[k];
      const double c=A.center(j);
      double sq=0, stored=0;
      for (SparseAffineDesign::Sparse::InnerIterator it(*A.raw,A.columns[j]);it;++it) {
        const int i=it.row();
        const double weight=w(i)*A.row_scale(i)*A.row_scale(i);
        const double diff=it.value()-c;
        sq+=weight*diff*diff;
        stored+=weight;
      }
      out(k)=(sq+(total-stored)*c*c)*A.invscale(j)*A.invscale(j);
    }
  } else {
    for (int k=0;k<out.size();++k) out(k)=w.dot(A.col(J[k]).cwiseAbs2());
  }
  return out;
}

// Profiled curvature in a GLM. The input is the unweighted design. Dense
// columns are reduced in place without allocating an n by p working matrix.
// The sparse view retains its implicit zeros and the stable centered sum.
template<class Design>
inline VectorXd centered_column_energy(const Design& A,const VectorXd& root_w,
                                       const VectorXd& mean) {
  KernelFrame profile(Kernel::centered_energy);
  VectorXd out(A.cols());
  if constexpr (std::is_same<Design,SparseAffineDesign>::value) {
    SparseAffineDesign scaled;
    design_reweight(scaled,A,root_w,mean);
    for (int j=0;j<A.cols();++j) out(j)=scaled.column_norm2(j);
  } else {
    for (int j=0;j<A.cols();++j)
      out(j)=(root_w.array()*(A.col(j).array()-mean(j))).matrix().squaredNorm();
  }
  return out;
}

// Transpose of the working design applied to a single right-hand side.
// In a sparse design the working matrix is already a view of the raw data.
template<class Design>
inline VectorXd centered_transpose(const Design& A,const VectorXd& scale,
                                    const VectorXd& mean,const VectorXd& rhs) {
  KernelFrame profile(Kernel::centered_transpose);
  if constexpr (std::is_same<Design,SparseAffineDesign>::value) {
    SparseAffineDesign scaled;
    design_reweight(scaled,A,scale,mean);
    return scaled.transpose()*rhs;
  } else {
    VectorXd out(A.cols());
    for (int j=0;j<A.cols();++j)
      out(j)=(scale.array()*(A.col(j).array()-mean(j))).matrix().dot(rhs);
    return out;
  }
}

} // namespace sparsenal
#endif
