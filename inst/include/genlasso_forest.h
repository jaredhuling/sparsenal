#ifndef SPARSENAL_GENLASSO_FOREST_H
#define SPARSENAL_GENLASSO_FOREST_H
#include "sparsenal_types.h"
#include "genlasso_edge_solver.h"
#include <Eigen/SparseCholesky>
#include <vector>
#include <numeric>
#include <limits>

namespace sparsenal {
// Optional local information for numerical inspection; no global solver state.
struct ForestNewtonInfo {
  double epsilon=0.0;
  double block1=std::numeric_limits<double>::infinity();
  double block2=std::numeric_limits<double>::infinity();
};

struct ForestUnion {
  std::vector<int> parent, sizes;
  explicit ForestUnion(int p):parent(p),sizes(p,1) { std::iota(parent.begin(),parent.end(),0); }
  int find(int a) {
    while(parent[a]!=a) { parent[a]=parent[parent[a]]; a=parent[a]; }
    return a;
  }
  bool join(int a,int b) {
    a=find(a); b=find(b); if(a==b)return false;
    if(sizes[a]<sizes[b])std::swap(a,b);
    parent[b]=a; sizes[a]+=sizes[b]; return true;
  }
};

// Validate the complete operator once per immutable engine call. A forest
// remains a forest after any subset of edges is removed. Higher differences,
// cycles, parallel/zero rows, or unequal endpoint weights use the old solver.
struct ForestGeometry {
  bool valid=false;
  std::vector<int> from,to;
  void init(const Eigen::SparseMatrix<double>& Dt) {
    const int p=Dt.rows(),m=Dt.cols();
    from.resize(m);to.resize(m);ForestUnion all(p);
    for(int r=0;r<m;++r) {
      int count=0,j1=-1,j2=-1;double v1=0.0,v2=0.0;
      for(Eigen::SparseMatrix<double>::InnerIterator it(Dt,r);it;++it) {
        if(it.value()==0.0)continue;
        ++count;
        if(count==1){j1=it.row();v1=it.value();}
        else if(count==2){j2=it.row();v2=it.value();}
      }
      if(count!=2 || !std::isfinite(v1) || !std::isfinite(v2) || v1!=-v2 ||
         !all.join(j1,j2))return;
      from[r]=j1;to[r]=j2;
    }
    valid=true;
  }
};

// Component solve preconditions the ACTUAL epsilon-regularized Schur system.
// It never substitutes the unregularized kernel projection for that system.
template<class Design,class NewtonStep>
inline bool genlasso_forest_newton(const Design& A,
    const Eigen::SparseMatrix<double>& DfT,const VectorXd& gy,const VectorXd& gz,
    double sigma,const ForestGeometry& geometry,const std::vector<int>& freeidx,
    NewtonStep& out,ForestNewtonInfo* info=nullptr) {
  const int n=A.rows(),p=A.cols(),nf=DfT.cols(),c=p-nf;
  if(!geometry.valid || nf==0 || c<1 || c>n/2 ||
     sizeof(double)*std::max(double(n)*c,double(c)*c)>8.0*1024.0*1024.0) {
    diag_work(Work::genlasso_component_cost_skipped);return false;
  }
  diag_work(Work::genlasso_component_attempted);
  ForestUnion sets(p);
  for(int r:freeidx) if(!sets.join(geometry.from[r],geometry.to[r]))return false;
  std::vector<int> root_index(p,-1),label(p);int count=0;
  for(int j=0;j<p;++j) {
    const int r=sets.find(j);
    if(root_index[r]<0)root_index[r]=count++;
    label[j]=root_index[r];
  }
  if(count!=c)return false;
  std::vector<int> size(c,0);
  for(int j=0;j<p;++j)++size[label[j]];
  MatrixXd B=MatrixXd::Zero(n,c);
  for(int j=0;j<p;++j)B.col(label[j])+=A.col(j);
  for(int j=0;j<c;++j)B.col(j)/=std::sqrt((double)size[j]);
  MatrixXd Msmall=sigma*(B.transpose()*B);
  Msmall.diagonal().array()+=1.0;
  Eigen::LLT<MatrixXd> small(Msmall);
  if(small.info()!=Eigen::Success){diag_work(Work::genlasso_component_factor_failed);return false;}
  const Eigen::SparseMatrix<double> Df=DfT.transpose();
  // Edge block sigma Df Df^T + 1e-9 base I (P = I here), edge or saddle form
  // (genlasso_edge_solver.h); a star's hub makes the edge form dense.
  GenlassoEdgeSolver hzz;
  const bool hzz_ok=hzz.compute(Df,DfT,sigma,1e-9);
  const double epsilon=hzz.epsilon;
  if(info)info->epsilon=epsilon;
  if(!hzz_ok){diag_work(Work::genlasso_component_factor_failed);return false;}
  const VectorXd u=hzz.solve(gz);
  const VectorXd rhs=gy-sigma*(A*(DfT*u));
  auto precondition=[&](const VectorXd& r)->VectorXd {
    const VectorXd w=small.solve(VectorXd(B.transpose()*r));
    return (r-sigma*(B*w)).eval();
  };
  auto schur=[&](const VectorXd& v)->VectorXd {
    VectorXd adj=A.transpose()*v;
    const VectorXd z=hzz.solve(VectorXd(sigma*(Df*adj)));
    adj.noalias()-=DfT*z;
    return (v+sigma*(A*adj)).eval();
  };
  VectorXd dy=precondition(rhs);
  VectorXd residual=rhs-schur(dy);
  const double cg_tol=1e-9*(1.0+rhs.norm());
  bool converged=residual.allFinite() && residual.norm()<=cg_tol;
  if(!converged) {
    VectorXd z=precondition(residual),direction=z;
    double rz=residual.dot(z);
    for(int i=0;i<100;++i) {
      const VectorXd Sd=schur(direction);
      const double denominator=direction.dot(Sd);
      if(!std::isfinite(rz) || rz<=0.0 || !std::isfinite(denominator) || denominator<=0.0)break;
      diag_work(Work::cg_iterations);
      const double alpha=rz/denominator;
      dy+=alpha*direction;residual-=alpha*Sd;
      if(residual.allFinite() && residual.norm()<=cg_tol){converged=true;break;}
      z=precondition(residual);const double next=residual.dot(z);
      direction=z+(next/rz)*direction;rz=next;
    }
  }
  if(!converged){diag_work(Work::genlasso_component_cg_exhausted);return false;}
  const VectorXd dz=hzz.solve(VectorXd(gz-sigma*(Df*(A.transpose()*dy))));
  const VectorXd v=A.transpose()*dy+DfT*dz;
  const VectorXd r1=dy+sigma*(A*v)-gy;
  const VectorXd r2=sigma*(Df*v)+epsilon*dz-gz;
  const double e1=r1.norm()/(1.0+gy.norm()),e2=r2.norm()/(1.0+gz.norm());
  if(info){info->block1=e1;info->block2=e2;}
  if(!dy.allFinite() || !dz.allFinite() || !r1.allFinite() || !r2.allFinite() || e1>5e-9 || e2>5e-9) {
    diag_work(Work::genlasso_component_guard_failed);return false;
  }
  out.dy=dy;out.dzf=dz;diag_work(Work::genlasso_component_accepted);return true;
}
}
#endif
