#ifndef SPARSENAL_GENLASSO_COEFFICIENT_H
#define SPARSENAL_GENLASSO_COEFFICIENT_H
#include "sparsenal_types.h"
#include <Eigen/SparseCore>
#include <algorithm>
#include <limits>

namespace sparsenal {

// Above 8 MiB and twice the coefficient dimension, replace the edge-sized
// dense block with coefficient factors / operator products. Grams and fill
// remain O(p^2); this is not an overall package memory limit.
static constexpr std::size_t GENLASSO_FREE_DENSE_BYTES = 8u * 1024u * 1024u;
inline bool genlasso_large_free(int nf, int p) {
  return nf > 2.0*p && static_cast<double>(nf)*nf*sizeof(double) >
      static_cast<double>(GENLASSO_FREE_DENSE_BYTES);
}

struct CoefficientNewtonInfo {
  double epsilon = 0.0;
  double residual = std::numeric_limits<double>::infinity();
  int iterations = 0;
};

// Exact diagonal scale without a p-by-nf solve buffer. The same epsilon as
// the dense free-set formulation is retained, including for redundant rows.
inline double genlasso_free_epsilon(const Eigen::SparseMatrix<double>& Ct,
    const Eigen::LLT<MatrixXd>& h0) {
  const int p=Ct.rows(),nf=Ct.cols(),block=32;
  double diagonal=0.0;
  for(int first=0;first<nf;first+=block) {
    const int width=std::min(block,nf-first);
    MatrixXd B=MatrixXd::Zero(p,width);
    for(int j=0;j<width;++j)
      for(Eigen::SparseMatrix<double>::InnerIterator it(Ct,first+j);it;++it)
        B(it.row(),j)=it.value();
    const MatrixXd solved=h0.solve(B);
    for(int j=0;j<width;++j) diagonal=std::max(diagonal,B.col(j).dot(solved.col(j)));
  }
  return 1e-9*std::max(1.0,diagonal);
}

inline VectorXd genlasso_free_product(const Eigen::SparseMatrix<double>& Ct,
    const Eigen::LLT<MatrixXd>& h0,double epsilon,const VectorXd& v) {
  const VectorXd coefficient=h0.solve(VectorXd(Ct*v));
  return (Ct.transpose()*coefficient+epsilon*v).eval();
}

// The engine's free gradient is C_f xz, hence it is in range(C_f).
// (C_f H0^-1 C_f' + epsilon I)^-1 C_f xz
//       = C_f (C_f' C_f + epsilon H0)^-1 H0 xz.
// This expression preserves every row and epsilon; it avoids the cancellation
// in the general Woodbury formula's (g-C_f q)/epsilon. No rank assumption.
inline bool genlasso_coefficient_newton(const MatrixXd& H0,
    const Eigen::LLT<MatrixXd>& h0,const Eigen::SparseMatrix<double>& Ct,
    const VectorXd& xz,const VectorXd& gf,double epsilon,VectorXd& dz,
    CoefficientNewtonInfo* info=nullptr) {
  MatrixXd M=epsilon*H0;
  M+=MatrixXd(Ct*Ct.transpose());
  Eigen::LLT<MatrixXd> factor(M);
  if(factor.info()!=Eigen::Success) return false;
  const VectorXd rhs=H0*xz;
  VectorXd q=factor.solve(rhs);
  if(!q.allFinite())return false;
  for(int i=0;i<3;++i) {
    const VectorXd r=rhs-M*q;
    if(r.norm()<=1e-12*(1.0+rhs.norm()))break;
    const VectorXd correction=factor.solve(r);
    if(!correction.allFinite())break;
    q+=correction;
  }
  dz=Ct.transpose()*q;
  const VectorXd residual=gf-genlasso_free_product(Ct,h0,epsilon,dz);
  const double error=residual.norm()/(1.0+gf.norm());
  if(info){info->epsilon=epsilon;info->residual=error;}
  return dz.allFinite() && residual.allFinite() && error<=5e-12;
}

// Bounded-memory fallback on the SAME SPD free-set system. CG also handles
// residual components outside range(C_f), including roundoff. Its result must
// pass a recomputed true residual; exhausting the budget is visible to callers.
inline bool genlasso_operator_newton(const Eigen::SparseMatrix<double>& Ct,
    const Eigen::LLT<MatrixXd>& h0,const VectorXd& gf,double epsilon,
    VectorXd& dz,CoefficientNewtonInfo* info=nullptr) {
  const int nf=Ct.cols();
  dz=VectorXd::Zero(nf);
  VectorXd residual=gf,direction=residual;
  double rr=residual.squaredNorm();
  const double target=1e-12*(1.0+gf.norm());
  const int cap=std::max(50,std::min(1000,2*static_cast<int>(Ct.rows())+10));
  for(int i=0;i<cap && std::sqrt(rr)>target;++i) {
    const VectorXd product=genlasso_free_product(Ct,h0,epsilon,direction);
    const double denominator=direction.dot(product);
    if(!std::isfinite(rr) || !std::isfinite(denominator) || denominator<=0.0)break;
    diag_work(Work::cg_iterations);
    const double alpha=rr/denominator;
    dz+=alpha*direction;residual-=alpha*product;
    const double next=residual.squaredNorm();
    if(info)info->iterations=i+1;
    if(!std::isfinite(next))break;
    if(std::sqrt(next)<=target) {
      residual=gf-genlasso_free_product(Ct,h0,epsilon,dz);
      if(residual.norm()<=target){rr=residual.squaredNorm();break;}
      direction=residual;rr=residual.squaredNorm();
    } else {direction=residual+(next/rr)*direction;rr=next;}
  }
  const VectorXd true_residual=gf-genlasso_free_product(Ct,h0,epsilon,dz);
  const double error=true_residual.norm()/(1.0+gf.norm());
  if(info){info->epsilon=epsilon;info->residual=error;}
  return dz.allFinite() && true_residual.allFinite() && error<=5e-12;
}

} // namespace sparsenal
#endif
