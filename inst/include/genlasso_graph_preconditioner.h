#ifndef SPARSENAL_GENLASSO_GRAPH_PRECONDITIONER_H
#define SPARSENAL_GENLASSO_GRAPH_PRECONDITIONER_H
#include "genlasso_forest.h"
#include "sparse_design.h"
#include <algorithm>
#include <cmath>
#include <vector>
#include <type_traits>

namespace sparsenal {

// Kernel geometry of incidence rows; cycles, parallel edges and zero rows
// are allowed. Row weights remain in the exact regularized operator.
struct GraphSchurGeometry {
  bool valid=false;
  std::vector<int> from,to;
  void init(const Eigen::SparseMatrix<double>& Dt) {
    valid=false;
    const int m=Dt.cols();from.assign(m,-1);to.assign(m,-1);
    for(int r=0;r<m;++r) {
      int count=0,j1=-1,j2=-1;double v1=0.0,v2=0.0;
      for(Eigen::SparseMatrix<double>::InnerIterator it(Dt,r);it;++it) {
        if(it.value()==0.0)continue;
        ++count;
        if(count==1){j1=it.row();v1=it.value();}
        else if(count==2){j2=it.row();v2=it.value();}
      }
      if(count==0)continue;
      if(count!=2 || !std::isfinite(v1) || !std::isfinite(v2) || v1!=-v2)return;
      from[r]=j1;to[r]=j2;
    }
    valid=true;
  }
};

struct GraphSchurPreconditioner {
  MatrixXd B;
  Eigen::LLT<MatrixXd> factor;
  double sigma=0.0;
  int components=-1;
  bool valid=false;
  bool full=false;

  template<class Design>
  MatrixXd image_block(const Design& A,const std::vector<int>& members,
      const std::vector<int>& offsets,const std::vector<int>& size,int first,int width) const {
    MatrixXd block=MatrixXd::Zero(A.rows(),width);
    for(int k=0;k<width;++k) {
      const int c=first+k;const double normalization=1.0/std::sqrt(double(size[c]));
      if constexpr(std::is_same<Design,SparseAffineDesign>::value) {
        double shift=0.0;
        for(int t=offsets[c];t<offsets[c+1];++t) {
          const int j=members[t];const double v=A.invscale(j)*normalization;
          shift+=A.center(j)*v;
          for(SparseAffineDesign::Sparse::InnerIterator it(*A.raw,A.columns[j]);it;++it)
            block(it.row(),k)+=it.value()*v;
        }
        block.col(k)=A.row_scale.cwiseProduct((block.col(k).array()-shift).matrix());
      } else {
        for(int t=offsets[c];t<offsets[c+1];++t)block.col(k)+=A.col(members[t]);
        block.col(k)*=normalization;
      }
    }
    return block;
  }

  template<class Design>
  bool build(const Design& A,const VectorXd& P,const GraphSchurGeometry& geometry,
      const std::vector<int>& freeidx,double sigma_) {
    valid=false;components=-1;full=false;
    if(!geometry.valid)return false;
    const int n=A.rows(),p=A.cols();
    ForestUnion sets(p);std::vector<char> pinned(p,0);
    for(int r:freeidx) {
      const int u=geometry.from[r],v=geometry.to[r];
      if(u<0)continue;
      const bool au=P(u)!=0.0,av=P(v)!=0.0;
      if(au && av)sets.join(u,v);
      else if(au)pinned[u]=1;else if(av)pinned[v]=1;
    }
    std::vector<char> root_pinned(p,0);
    for(int j=0;j<p;++j)if(pinned[j])root_pinned[sets.find(j)]=1;
    std::vector<int> root_index(p,-1),label(p,-1),size;
    int c=0;
    for(int j=0;j<p;++j)if(P(j)!=0.0) {
      const int root=sets.find(j);
      if(root_pinned[root])continue;
      if(root_index[root]<0){root_index[root]=c++;size.push_back(0);}
      label[j]=root_index[root];++size[label[j]];
    }
    components=c;
    const bool small=c<=n/2 &&
        sizeof(double)*std::max(double(n)*c,double(c)*c)<=8.0*1024.0*1024.0;
    full=!small;
    if(full && sizeof(double)*double(n)*n>8.0*1024.0*1024.0)return false;
    std::vector<int> offsets(c+1,0);
    for(int j=0;j<c;++j)offsets[j+1]=offsets[j]+size[j];
    std::vector<int> members(offsets[c]),cursor=offsets;
    for(int j=0;j<p;++j)if(label[j]>=0)members[cursor[label[j]]++]=j;
    sigma=sigma_;
    if(full) {
      MatrixXd M=MatrixXd::Identity(n,n);
      for(int first=0;first<c;first+=16) {
        const MatrixXd block=image_block(A,members,offsets,size,first,std::min(16,c-first));
        M.noalias()+=sigma*(block*block.transpose());
      }
      factor.compute(M);
      valid=factor.info()==Eigen::Success;return valid;
    }
    B=image_block(A,members,offsets,size,0,c);
    if(c) {
      MatrixXd small=sigma*(B.transpose()*B);small.diagonal().array()+=1.0;
      factor.compute(small);
      if(factor.info()!=Eigen::Success)return false;
    }
    valid=B.allFinite();return valid;
  }
  VectorXd apply(const VectorXd& v) const {
    if(!components)return v;
    if(full)return factor.solve(v);
    const VectorXd w=factor.solve(VectorXd(B.transpose()*v));
    return (v-sigma*(B*w)).eval();
  }
  MatrixXd kernel_image_gram() const {
    if(!full)return B*B.transpose();
    const MatrixXd L=factor.matrixL();
    MatrixXd G=L*L.transpose();G.diagonal().array()-=1.0;
    return G/sigma;
  }
};

} // namespace sparsenal
#endif
