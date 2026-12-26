#ifndef SPARSENAL_GENLASSO_SCHUR_OPERATOR_H
#define SPARSENAL_GENLASSO_SCHUR_OPERATOR_H
#include "sparsenal_types.h"
#include "genlasso_graph_preconditioner.h"
#include "genlasso_edge_solver.h"
#include <Eigen/SparseCholesky>
#include <algorithm>
#include <limits>
#include <vector>
#include <type_traits>

namespace sparsenal {

// Observation-side storage only. The edge Gram and sparse factor can still
// fill; this policy is not a bound on the complete solver's memory.
static constexpr double GENLASSO_SCHUR_DENSE_BYTES = 8.0 * 1024.0 * 1024.0;
inline bool genlasso_large_schur(int n,int p,int nf) {
  return sizeof(double)*std::max({double(n)*n,double(n)*p,double(n)*nf}) >
      GENLASSO_SCHUR_DENSE_BYTES;
}
// Use the operator route only where its capped n-by-n Schur preconditioner
// always fits (n <= 1024). Above that, the graph preconditioner is often
// unavailable (components > n/2, or D without graph geometry); unpreconditioned
// CG then exhausts at large sigma and every step degrades to projected
// gradient. The established dense y-form route is kept there instead.
inline bool genlasso_operator_route(int n,int p,int m) {
  // SSNAL_GENLASSO_OPERATOR=0 disables the route (A/B measurement only).
  if(const char* e=std::getenv("SSNAL_GENLASSO_OPERATOR"))if(e[0]=='0')return false;
  return genlasso_large_schur(n,p,m) &&
      sizeof(double)*double(n)*n<=GENLASSO_SCHUR_DENSE_BYTES;
}

struct SchurOperatorInfo {
  double epsilon=0.0;
  double block1=std::numeric_limits<double>::infinity();
  double block2=std::numeric_limits<double>::infinity();
  int iterations=0;
  bool factor_failed=false;
  bool exhausted=false;
  bool graph_recognized=false;
  bool graph_preconditioner=false;
  int graph_components=-1;
};

struct SchurOperatorPrecond {
  Eigen::LLT<MatrixXd> factor;
  std::vector<int> freeidx;
  double sigma=-1.0;
  int age=0;
  bool valid=false;
};

template<class Design>
inline MatrixXd genlasso_schur_design_block(const Design& A,const MatrixXd& B) {
  MatrixXd out(A.rows(),B.cols());
  if constexpr(std::is_same<Design,MatrixXd>::value)out.noalias()=A*B;
  else for(int j=0;j<B.cols();++j)out.col(j)=A*VectorXd(B.col(j));
  return out;
}
template<class Design>
inline MatrixXd genlasso_schur_transpose_block(const Design& A,const MatrixXd& B) {
  MatrixXd out(A.cols(),B.cols());
  if constexpr(std::is_same<Design,MatrixXd>::value)out.noalias()=A.transpose()*B;
  else for(int j=0;j<B.cols();++j)out.col(j)=A.transpose()*VectorXd(B.col(j));
  return out;
}

inline int genlasso_schur_free_delta(const std::vector<int>& a,const std::vector<int>& b) {
  std::size_t i=0,j=0;int delta=0;
  while(i<a.size() && j<b.size()) {
    if(a[i]==b[j]){++i;++j;}
    else if(a[i]<b[j]){++i;++delta;}else{++j;++delta;}
  }
  return delta+(a.size()-i)+(b.size()-j);
}

// Constant c in epsilon/base = clamp(c ||g|| / ||b||, 1e-9, 1e-3). Insensitive
// over 5e-6 to 1e-4 on the trend, chain and cycle panel inputs (Oct 2026).
constexpr double GENLASSO_LM_SCALE=2e-5;
inline double genlasso_edge_regularization(const VectorXd& gy,const VectorXd& gz,
    double response_norm) {
  if(!(response_norm>0.0))return 1e-9;
  // SSNAL_GENLASSO_LM=0 pins the 1e-9 floor (A/B measurement only).
  if(const char* e=std::getenv("SSNAL_GENLASSO_LM"))if(e[0]=='0')return 1e-9;
  const double g=std::sqrt(gy.squaredNorm()+gz.squaredNorm());
  return std::max(1e-9,std::min(1e-3,GENLASSO_LM_SCALE*g/response_norm));
}

// The exact Schur complement of the epsilon-regularized free-edge block.
// Products use the original A and coefficient Jacobian P; AP, Hyy, Hyz, W,
// and the full W are never materialized. A capped Schur preconditioner may be
// assembled by products. Arbitrary g_z is retained,
// including components in ker(D_f' P). No range-generated RHS assumption.
template<class Design,class NewtonStep>
inline bool genlasso_schur_operator_newton(const Design& A,const VectorXd& P,
    const Eigen::SparseMatrix<double>& DfT,
    const Eigen::SparseMatrix<double>& DfP,const VectorXd& gy,const VectorXd& gz,
    double sigma,NewtonStep& out,SchurOperatorInfo* info=nullptr,
    SchurOperatorPrecond* pc=nullptr,const std::vector<int>& freeidx={},
    const GraphSchurGeometry* geometry=nullptr,double response_norm=0.0) {
  const int nf=DfT.cols();
  if(!P.size() || P.maxCoeff()==0.0) {
    const double epsilon=nf ? 1e-9 : 0.0;
    const VectorXd dz=nf ? VectorXd(gz/epsilon) : VectorXd();
    const double e2=(epsilon*dz-gz).norm()/(1.0+gz.norm());
    if(info){info->epsilon=epsilon;info->block1=0.0;info->block2=e2;}
    if(!gy.allFinite() || !dz.allFinite() || !std::isfinite(e2) || e2>5e-9)return false;
    out.dy=gy;out.dzf=dz;return true;
  }
  GenlassoEdgeSolver factor;   // edge (LLT) or saddle (LDLT) form, genlasso_edge_solver.h
  double epsilon=0.0;
  VectorXd u=VectorXd::Zero(nf);
  if(nf) {
    // Gradient-proportional (Levenberg-Marquardt) regularization of the edge
    // block. Ill-conditioned D (second differences: cond(DD') ~ (p/pi)^4) leaves
    // directions where the 1e-9 floor permits steps of size g/epsilon; those
    // carry inactive coordinates across soft-threshold kinks and the line search
    // collapses. Dividing ||g|| by the response norm makes the rule
    // dimensionless; it vanishes as g -> 0, so the endgame is unchanged.
    const bool ok=factor.compute(DfP,DfT,sigma,genlasso_edge_regularization(gy,gz,response_norm));
    epsilon=factor.epsilon;
    if(info)info->epsilon=epsilon;
    if(!ok) {
      if(info)info->factor_failed=true;
      return false;
    }
    u=factor.solve(gz);
    if(!u.allFinite())return false;
  }
  auto schur=[&](const VectorXd& v)->VectorXd {
    VectorXd adj=A.transpose()*v;
    if(nf) {
      const VectorXd z=factor.solve(VectorXd(sigma*(DfP*adj)));
      adj.noalias()-=DfT*z;
    }
    return (v+sigma*(A*VectorXd(P.cwiseProduct(adj)))).eval();
  };
  // The small preconditioner is capped by bytes. It is assembled by products,
  // never by storing Hyz or W, and is used only to accelerate checked CG.
  const int n=A.rows();
  GraphSchurPreconditioner graph;
  bool graph_preconditioner=geometry && graph.build(A,P,*geometry,freeidx,sigma);
  if(info) {
    info->graph_recognized=geometry && geometry->valid;
    info->graph_preconditioner=graph_preconditioner;
    info->graph_components=graph.components;
  }
  if(geometry && geometry->valid)
    diag_work(graph_preconditioner ? Work::genlasso_schur_graph_preconditioner : Work::genlasso_schur_graph_skipped);
  const bool preconditioner_fits=sizeof(double)*double(n)*n<=GENLASSO_SCHUR_DENSE_BYTES;
  bool factor_was_fresh=false;
  auto refresh_preconditioner=[&]() {
      MatrixXd M(n,n);
      for(int first=0;first<n;first+=16) {
        const int width=std::min(16,n-first);
        MatrixXd basis=MatrixXd::Zero(n,width);
        for(int j=0;j<width;++j)basis(first+j,j)=1.0;
        MatrixXd adj=genlasso_schur_transpose_block(A,basis);
        if(nf) {
          const MatrixXd edge=factor.solve(MatrixXd(sigma*(DfP*adj)));
          adj.noalias()-=DfT*edge;
        }
        adj.array().colwise()*=P.array();
        M.middleCols(first,width)=basis+sigma*genlasso_schur_design_block(A,adj);
      }
      M=(.5*(M+M.transpose())).eval();
      pc->factor.compute(M);pc->valid=pc->factor.info()==Eigen::Success;
      pc->sigma=sigma;pc->freeidx=freeidx;pc->age=0;
      diag_work(pc->valid ? Work::genlasso_schur_preconditioner : Work::genlasso_schur_preconditioner_failed);
      factor_was_fresh=true;
  };
  if(!graph_preconditioner && pc && preconditioner_fits) {
    const bool refresh=!pc->valid || pc->sigma!=sigma || pc->age>=4 ||
        genlasso_schur_free_delta(pc->freeidx,freeidx)>.10*nf;
    if(refresh)refresh_preconditioner();else ++pc->age;
  } else if(pc)pc->valid=false;
  auto precondition=[&](const VectorXd& v)->VectorXd {
    if(graph_preconditioner)return graph.apply(v);
    return pc && pc->valid ? VectorXd(pc->factor.solve(v)) : v;
  };
  VectorXd rhs=gy;
  if(nf)rhs.noalias()-=sigma*(A*VectorXd(P.cwiseProduct(VectorXd(DfT*u))));
  auto checked_direction=[&](const VectorXd& dy)->bool {
    VectorXd dz=VectorXd::Zero(nf);
    if(nf)dz=factor.solve(VectorXd(gz-sigma*(DfP*VectorXd(A.transpose()*dy))));
    const VectorXd adj=A.transpose()*dy+DfT*dz;
    const VectorXd r1=gy-dy-sigma*(A*VectorXd(P.cwiseProduct(adj)));
    const VectorXd r2=gz-sigma*(DfP*adj)-epsilon*dz;
    const double e1=r1.norm()/(1.0+gy.norm()),e2=r2.norm()/(1.0+gz.norm());
    if(info){info->block1=e1;info->block2=e2;}
    if(!dy.allFinite() || !dz.allFinite() || !r1.allFinite() || !r2.allFinite() ||
       !std::isfinite(e1) || !std::isfinite(e2) || e1>5e-9 || e2>5e-9)return false;
    out.dy=dy;out.dzf=dz;return true;
  };
  // A fresh or stale preconditioner direction can already solve the original
  // blocks to the acceptance precision. Avoid solving past that contract.
  if(checked_direction(precondition(rhs)))return true;
  int used=0;
  auto solve_schur=[&](const VectorXd& right,double scale)->VectorXd {
  VectorXd dy=precondition(right);
  VectorXd residual=right-schur(dy);
  VectorXd zpc=precondition(residual);
  double rz=residual.dot(zpc);
  const double target=1e-10*(1.0+scale);
  VectorXd direction=zpc;
  for(;used<100 && residual.norm()>target;) {
    const VectorXd Sd=schur(direction);
    const double denominator=direction.dot(Sd);
    if(!std::isfinite(rz) || rz<=0.0 || !std::isfinite(denominator) || denominator<=0.0)break;
    diag_work(Work::cg_iterations);
    const double alpha=rz/denominator;
    dy+=alpha*direction;residual-=alpha*Sd;
    const double next=residual.squaredNorm();
    ++used;
    if(info)info->iterations=used;
    if(!std::isfinite(next))break;
    if(std::sqrt(next)<=target) {
      residual=right-schur(dy);
      if(residual.norm()<=target)break;
      zpc=precondition(residual);direction=zpc;rz=residual.dot(zpc);
    } else {
      zpc=precondition(residual);const double next_rz=residual.dot(zpc);
      direction=zpc+(next_rz/rz)*direction;rz=next_rz;
    }
  }
  return dy;
  };
  VectorXd dy=solve_schur(rhs,gy.norm());
  VectorXd dz=VectorXd::Zero(nf);
  if(nf)dz=factor.solve(VectorXd(gz-sigma*(DfP*VectorXd(A.transpose()*dy))));
  for(int refine=0;refine<4;++refine) {
  const VectorXd adj=A.transpose()*dy+DfT*dz;
  const VectorXd r1=gy-dy-sigma*(A*VectorXd(P.cwiseProduct(adj)));
  const VectorXd r2=gz-sigma*(DfP*adj)-epsilon*dz;
  const double e1=r1.norm()/(1.0+gy.norm()),e2=r2.norm()/(1.0+gz.norm());
  if(info){info->block1=e1;info->block2=e2;}
  if(!dy.allFinite() || !dz.allFinite() || !r1.allFinite() || !r2.allFinite() ||
     !std::isfinite(e1) || !std::isfinite(e2))return false;
  if(e1<=5e-9 && e2<=5e-9) {out.dy=dy;out.dzf=dz;return true;}
  if(refine==3 || used>=100)break;
  VectorXd correction_rhs=r1;
  if(nf) {
    const VectorXd edge=factor.solve(r2);
    correction_rhs.noalias()-=sigma*(A*VectorXd(P.cwiseProduct(VectorXd(DfT*edge))));
  }
  const VectorXd cy=solve_schur(correction_rhs,r1.norm());
  dy+=cy;
  if(nf)dz+=factor.solve(VectorXd(r2-sigma*(DfP*VectorXd(A.transpose()*cy))));
  }
  // The established solver refreshes a stale factor on CG failure. Here the
  // refresh uses bounded blocks, and the direct candidate is checked against
  // both original equations instead of being accepted on factor status alone.
  if(!graph_preconditioner && pc && preconditioner_fits && !factor_was_fresh) {
    refresh_preconditioner();
    if(pc->valid && checked_direction(precondition(rhs)))return true;
  }
  if(graph_preconditioner && pc && preconditioner_fits) {
    graph_preconditioner=false;
    refresh_preconditioner();
    if(pc->valid && checked_direction(precondition(rhs)))return true;
  }
  if(info)info->exhausted=used>=100;
  return false;
}
}
#endif
