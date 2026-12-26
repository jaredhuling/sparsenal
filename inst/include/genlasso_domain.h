#ifndef SPARSENAL_GENLASSO_DOMAIN_H
#define SPARSENAL_GENLASSO_DOMAIN_H

#include "cv_worker.h"
#include "glm_domain.h"
#include "ssnal_engine_genlasso.h"
#include "sparse_design.h"

namespace sparsenal {

// Observation duals have the scale of the summed loss. The two residuals
// check eta = phi and dual in the subdifferential at phi, including normals.
struct AnalysisDomain {
  VectorXd phi, dual;
  double residual(const VectorXd& eta, const VectorXd& y, const VectorXd& w,
                  int code) const {
    if (phi.size()!=eta.size() || dual.size()!=eta.size() ||
        !phi.allFinite() || !dual.allFinite() || !eta.allFinite())
      return std::numeric_limits<double>::infinity();
    const VectorXd map = phi - glm_domain_prox(phi+dual, y, w, code);
    if (!map.allFinite()) return std::numeric_limits<double>::infinity();
    return std::max((eta-phi).cwiseAbs().maxCoeff(), map.cwiseAbs().maxCoeff()) /
        (1.0 + eta.cwiseAbs().maxCoeff());
  }
};

// Observation-space ADMM for a stalled interior solve. The Gaussian
// problem uses lambda/rho. Keep both duals on the original scale outside
// that solve. Changing rho leaves the centered design and Gram unchanged.
template<class Design, class Check>
inline int genlasso_domain_repair(const Design& A, const VectorXd& y,
    const VectorXd& pw, const VectorXd& off, int code,
    const Eigen::SparseMatrix<double>& D, const Eigen::SparseMatrix<double>& Dt,
    GenlassoOperator& op, double gamma, double lam, double sigma0, double tol,
    int max_irls, int max_outer, int max_inner, VectorXd& x, double& a0,
    VectorXd& z, AnalysisDomain& state, Check check) {
  const int n=A.rows(), p=A.cols();
  const VectorXd ones=VectorXd::Ones(n);
  const VectorXd center=design_weighted_mean(A,ones,n);
  Design centered(n,p);
  design_reweight(centered,A,ones,center);
  MatrixXd gram, wide;
  if (n>=p) gram=design_gram(centered);
  else if constexpr (std::is_same<Design,SparseAffineDesign>::value) {
    if (!genlasso_operator_route(n,p,D.rows())) {
      diag_dense_fallback();
      wide.resize(n,p);
      for (int j=0;j<p;++j) wide.col(j)=centered.col(j);
    }
  }
  GenlassoH0Cache cache(&gram,64.0*1024*1024);
  VectorXd eta=(A*x+off).array()+a0;
  double rho=pw.mean();
  if (!(rho>0) || !std::isfinite(rho)) rho=1.0;
  const double initial=rho;
  if (!eta.allFinite() || !z.allFinite()) return 0;
  state.phi=glm_domain_prox(eta,y,pw,code,rho);
  state.dual=VectorXd::Zero(n);
  const int budget=static_cast<int>(std::min<long long>(
      static_cast<long long>(max_irls)*max_outer,std::numeric_limits<int>::max()));
  const double inner_tol=std::max(1e-13,std::min(1e-9,0.01*tol));
  int it=0;
  while (it<budget) {
    if (it%25==0) check_interrupt();
    ++it;
    diag_work(Work::admm_iterations);
    diag_algorithm(Algorithm::domain_admm);
    VectorXd rhs=state.phi-off-state.dual/rho;
    const double mean=rhs.mean();
    rhs.array()-=mean;
    if (p>0) {
      GenlassoResult r;
      const VectorXd scaled_z=z/rho;
      const double scaled_lam=lam/rho;
      if (n>=p) {
        const VectorXd atb=centered.transpose()*rhs;
        r=ssnal_genlasso_one(wide,rhs,D,gamma*scaled_lam,scaled_lam,x,scaled_z,sigma0,inner_tol,
            max_outer,max_inner,nullptr,&Dt,false,nullptr,&atb,&gram,&cache,nullptr,&op);
      } else if constexpr (std::is_same<Design,SparseAffineDesign>::value) {
        if (!wide.size())
          r=ssnal_genlasso_one_yform(centered,rhs,D,gamma*scaled_lam,scaled_lam,x,scaled_z,sigma0,inner_tol,
              max_outer,max_inner,nullptr,&Dt,&op);
        else r=ssnal_genlasso_one(wide,rhs,D,gamma*scaled_lam,scaled_lam,x,scaled_z,sigma0,inner_tol,
              max_outer,max_inner,nullptr,&Dt,false,nullptr,nullptr,nullptr,nullptr,nullptr,&op);
      } else r=ssnal_genlasso_one(centered,rhs,D,gamma*scaled_lam,scaled_lam,x,scaled_z,sigma0,inner_tol,
              max_outer,max_inner,nullptr,&Dt,false,nullptr,nullptr,nullptr,nullptr,nullptr,&op);
      x.swap(r.beta);
      z=rho*r.z;
    }
    a0=mean-center.dot(x);
    eta=(A*x+off).array()+a0;
    if (!eta.allFinite() || !z.allFinite()) break;
    const VectorXd previous=state.phi;
    const VectorXd relaxed=1.6*eta-0.6*previous;
    state.phi=glm_domain_prox(relaxed+state.dual/rho,y,pw,code,rho);
    state.dual+=rho*(relaxed-state.phi);
    // Balance disagreement and the change in the likelihood copy. Freeze
    // rho after the initial iterations. Acceptance always uses the original
    // KKT system at eta, without overrelaxation.
    if (it%20==0 && it<=400) {
      const double primal=(eta-state.phi).norm();
      const double change=rho*(state.phi-previous).norm()/initial;
      if (primal>3*change && rho<1024*initial) rho*=2;
      else if (change>3*primal && rho>initial/1024) rho*=0.5;
    }
    if (!state.dual.allFinite()) break;
    // The returned predictor must be valid for R family callbacks. Check
    // the displaced predictor itself, including the displacement in eta-phi.
    const double margin=32*std::numeric_limits<double>::epsilon()*
        (1.0+std::abs(a0)+eta.cwiseAbs().maxCoeff());
    if (code==6) a0-=std::max(0.0,eta.maxCoeff()+margin);
    else a0+=std::max(0.0,margin-eta.minCoeff());
    if (check()<=0.5*tol) break;
  }
  return it;
}

} // namespace sparsenal
#endif
