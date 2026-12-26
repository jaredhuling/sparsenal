#ifndef SPARSENAL_GROUPFUSED_PARTITION_H
#define SPARSENAL_GROUPFUSED_PARTITION_H

#include "ssnal_engine_groupfused.h"

namespace sparsenal {

// Recover a dual on the constrained rows of a cyclic graph. Project
// alternately with reflection (Douglas-Rachford) onto the product of
// balls and the affine space D_F' z_F = h. The correction to the affine
// space is D_F v for a potential v from a grounded Laplacian solve.
// A failed projection iteration alone does not imply infeasibility.
inline bool gf_cycle_dual(const GraphComponents& graph, const GraphRows& rows,
    const std::vector<int>& freeidx, const GfGroups& G, const VectorXd& h,
    double lam, const std::vector<char>& active, VectorXd& z,
    std::vector<int>& release, const VectorXd* previous) {
  const int p=h.size(), m=z.size();
  VectorXd u=VectorXd::Zero(m), projected(m), v, score(G.ng);
  // Reuse the old circulation only on constrained edges. The affine
  // projection below enforces the new score, which changes with W.
  if (previous)
    for (int j:freeidx) u(j-p)=(*previous)(j-p);
  for (int it=0;it<48;++it) {
    projected=u;
    gf_project_balls(projected,G,lam);
    VectorXd residual=h;
    for (int j:freeidx) {
      const int i=j-p;
      const double t=rows.c[i]*(2*projected(i)-u(i));
      residual(rows.a[i])-=t;
      residual(rows.b[i])+=t;
    }
    if (!graph_laplacian_solve(p,graph.ea,graph.eb,graph.c2,graph.dvec,
          graph.all_label,graph.free_comp,graph.free_comp.size(),residual,v)) return false;
    if (!v.allFinite()) return false;
    score.setZero();
    for (int j:freeidx) {
      const int i=j-p;
      const double change=rows.c[i]*(v(rows.a[i])-v(rows.b[i]));
      score(G.gid(i))+=change*change;
      z(i)=2*projected(i)-u(i)+change;
      u(i)=projected(i)+change;
    }
    if (!z.allFinite() || !score.allFinite()) return false;
    bool inside=true;
    double support=0;
    for (int g=0;g<G.ng;++g) if (!active[g]) {
      const double radius=lam*G.w(g);
      double norm=0;
      for (int i:G.groups[g]) norm=std::hypot(norm,z(i));
      if (norm>radius*(1+1e-11)) inside=false;
      score(g)=std::sqrt(score(g));
      support+=radius*score(g);
    }
    if (inside) return true;
    // For every feasible z, h'v <= sum_g radius_g ||D_g v||.
    // Use the large potential changes as a proposed boundary. This
    // only relaxes constraints and never certifies a point by itself.
    if (h.dot(v)>support+1e-9*(1+support)) {
      // With few independent cycles, opening a single block often
      // leaves a forest. Recompute the flow before opening more.
      if (int(freeidx.size())-p+int(graph.size.size())<=4) {
        Eigen::Index best;
        score.maxCoeff(&best);
        if (active[best]) return false;
        release.push_back(best);
        return true;
      }
      const double cut=0.4*score.maxCoeff();
      for (int g=0;g<G.ng;++g) if (!active[g] && score(g)>cut)
        release.push_back(g);
      return !release.empty();
    }
  }
  return false;
}


// F contains the rows in blocks currently constrained to zero. The
// components of this graph define N. Keep each remaining Euclidean norm
// intact in the smaller regression on XN with contrasts D_S N.
inline bool gf_partition_fit(const Eigen::Map<MatrixXd>& X, const Eigen::Map<VectorXd>& y,
    const Eigen::SparseMatrix<double>& D, const GraphRows& rows, const GfGroups& G,
    double lam, double sigma0, double tol, double scale,
    std::vector<char>& active, GroupfusedResult& fit,
    const VectorXd* previous_beta=nullptr, const VectorXd* previous_dual=nullptr) {
  const int p=X.cols(), m=D.rows();
  if (!(lam>0) || !std::isfinite(lam)) return false;
  int work=0;
  for (int pass=0;pass<=24;++pass) {
    std::vector<int> freeidx, kept, groups;
    freeidx.reserve(m);
    for (int g=0;g<G.ng;++g) {
      if (active[g]) groups.push_back(g);
      for (int i:G.groups[g]) {
        if (active[g]) kept.push_back(i);
        else freeidx.push_back(p+i);
      }
    }
    const GraphComponents graph(p,rows,freeidx);
    const int q=graph.size.size();
    if (kept.size()>256 || q>std::min(256,p/3) || q>X.rows()/2 ||
        double(X.rows())*q>8.0*1024*1024) return false;
    kernel_buffer(double(X.rows())*q);
    MatrixXd B=MatrixXd::Zero(X.rows(),q);
    const auto& label=graph.label;
    for (int j=0;j<p;++j) B.col(label[j])+=X.col(j);
    VectorXd alpha, z=VectorXd::Zero(m);
    const bool contrasts=std::any_of(kept.begin(),kept.end(),[&](int i) {
      return label[rows.a[i]]!=label[rows.b[i]];
    });
    if (!contrasts) {
      Eigen::LLT<MatrixXd> factor(B.transpose()*B);
      if (factor.info()!=Eigen::Success) return false;
      alpha=factor.solve(B.transpose()*y);
    } else {
      const int k=kept.size();
      VectorXi id(k);
      VectorXd weights(groups.size());
      std::vector<Eigen::Triplet<double>> terms;
      terms.reserve(2*k);
      int j=0;
      for (int h=0;h<(int)groups.size();++h) {
        const int g=groups[h];
        weights(h)=G.w(g);
        for (int i:G.groups[g]) {
          id(j)=h;
          if (label[rows.a[i]]!=label[rows.b[i]]) {
            terms.emplace_back(j,label[rows.a[i]],rows.c[i]);
            terms.emplace_back(j,label[rows.b[i]],-rows.c[i]);
          }
          ++j;
        }
      }
      Eigen::SparseMatrix<double> R(k,q);
      R.setFromTriplets(terms.begin(),terms.end());
      const auto small=gf_make_groups(id,weights);
      VectorXd a0=VectorXd::Zero(q), z0=VectorXd::Zero(k);
      if (previous_beta && previous_dual) {
        for (int i=0;i<p;++i) a0(label[i])+=(*previous_beta)(i)/graph.size[label[i]];
        for (int i=0;i<k;++i) z0(i)=(*previous_dual)(kept[i]);
      }
      auto reduced=ssnal_groupfused_one_zform(B,y,R,small,lam,std::move(a0),
          std::move(z0),sigma0,std::min(1e-10,0.01*tol),60,50);
      if (!std::isfinite(reduced.kkt) || reduced.kkt>std::min(1e-8,tol)) return false;
      work+=reduced.outer;
      alpha=std::move(reduced.beta);
      for (int i=0;i<k;++i) z(kept[i])=reduced.z2(i);
    }
    if (!alpha.allFinite()) return false;
    VectorXd beta(p);
    for (int j=0;j<p;++j) beta(j)=alpha(label[j]);
    const VectorXd grad=X.transpose()*(X*beta-y);
    const VectorXd h=-grad-D.transpose()*z;
    if (!h.allFinite()) return false;
    if (!graph.forest) {
      std::vector<int> blocks;
      if (!gf_cycle_dual(graph,rows,freeidx,G,h,lam,active,z,blocks,previous_dual)) return false;
      if (!blocks.empty()) {
        for (int g:blocks) active[g]=1;
        continue;
      }
    } else {
      // Stationarity along N makes the residual sum zero on each tree.
      // Recover the other dual rows by leaf elimination on that tree.
      VectorXd flow;
      if (!forest_flow(rows,freeidx,h,flow)) return false;
      for (int i=0;i<flow.size();++i) z(freeidx[i]-p)=flow(i);
      double worst=1.0+1e-10;
      int release=-1;
      for (int g=0;g<G.ng;++g) if (!active[g]) {
        double norm=0;
        for (int i:G.groups[g]) norm=std::hypot(norm,z(i));
        const double ratio=norm/(lam*G.w(g));
        if (ratio>worst) { worst=ratio; release=g; }
      }
      if (release>=0) {
        active[release]=1;
        continue;
      }
    }
    const auto c=gf_certificate(beta,grad,D,G,lam,z,scale);
    if (!(c.kkt()<std::min(1e-8,tol))) return false;
    fit={beta,z,c.kkt(),work,c.stationarity,c.complementarity,c.feasibility};
    return true;
  }
  return false;
}

// Try a certified prefix. A failed attempt contributes no warm start.
inline int gf_partition_prefix(const Eigen::Map<MatrixXd>& X, const Eigen::Map<VectorXd>& y,
    const Eigen::SparseMatrix<double>& D, const VectorXi& id, const VectorXd& w,
    const VectorXd& lambda, double sigma0, double tol, std::vector<GroupfusedResult>& out) {
  const int p=X.cols(), m=D.rows();
  if (X.rows()>=p || p<96 || !m || m>4*p || p!=D.cols() || X.rows()!=y.size() ||
      p-m>std::min(32,p/3) || p-m>X.rows()/2 || id.size()!=m || id.minCoeff()<0 ||
      id.maxCoeff()>=w.size() || !w.allFinite() || w.minCoeff()<=0 ||
      gf_beta_switch()!=-1 || std::getenv("SSNAL_NO_GF_PARTITION")) return 0;
  GraphRows rows;
  rows.init(D);
  if (!rows.valid || std::find(rows.a.begin(),rows.a.end(),-1)!=rows.a.end()) return 0;
  std::unique_ptr<GraphSolveScope> scope;
  if (m>=p) scope.reset(new GraphSolveScope(D));
  const auto G=gf_make_groups(id,w);
  std::vector<char> active(G.ng,0);
  const double scale=(X.transpose()*y).cwiseAbs().maxCoeff();
  for (int j=0;j<lambda.size();++j) {
    DiagnosticPoint point(j);
    GroupfusedResult r;
    if (!gf_partition_fit(X,y,D,rows,G,lambda(j),sigma0,tol,scale,active,r)) break;
    out.push_back(std::move(r));
  }
  return out.size();
}
} // namespace sparsenal
#endif
