#ifndef SPARSENAL_GLM_DOMAIN_H
#define SPARSENAL_GLM_DOMAIN_H

#include "sparsenal_types.h"
#include <algorithm>
#include <cmath>
#include <limits>

namespace sparsenal {

// Closed convex likelihood domains, including finite boundary values:
// binomial/log: eta <= 0; Poisson/identity and sqrt: eta >= 0.
// These are intrinsic constraints of the declared likelihood, not a ridge or
// a clipping approximation. A boundary normal belongs in its subgradient.
inline bool glm_has_convex_domain(int code) {
  return code==6 || code==8 || code==9;
}

// prox_{w*loss/rho}(v), with outcome-only constants omitted. For binomial/log,
// loss = -y*eta -(1-y)*log(1-exp(eta)). For Poisson the losses are
// eta-y*log(eta) and eta^2-2*y*log(eta), respectively.
inline double glm_domain_prox_scalar(double v, double y, double w,
                                      int code, double rho=1.0) {
  if (code==6) {
    const double shifted=v+w*y/rho, strength=w*(1.0-y)/rho;
    if (strength==0.0) return std::min(0.0,shifted);
    double lo=std::min(shifted-1.0,-1.0), hi=std::min(shifted,0.0);
    auto score=[&](double z) {
      return z-shifted+strength/std::expm1(-z);
    };
    while (score(lo)>0.0) lo*=2.0;
    for (int it=0; it<80; ++it) {
      const double mid=lo+0.5*(hi-lo);
      if (mid==lo || mid==hi) break;
      if (score(mid)>0.0) hi=mid; else lo=mid;
    }
    return lo+0.5*(hi-lo);
  }
  const double q=code==8 ? rho : rho+2.0*w;
  const double a=code==8 ? rho*v-w : rho*v;
  const double c=code==8 ? w*y : 2.0*w*y;
  const double disc=std::hypot(a,2.0*std::sqrt(q)*std::sqrt(c));
  if (a>=0.0) return (0.5*a+0.5*disc)/q;
  return c>0.0 ? 2.0*c/(disc-a) : 0.0;
}

inline VectorXd glm_domain_prox(const VectorXd& v, const VectorXd& y,
    const VectorXd& w, int code, double rho=1.0) {
  KernelFrame profile(Kernel::domain_prox);
  VectorXd out(v.size());
  for (int i=0; i<v.size(); ++i)
    out(i)=glm_domain_prox_scalar(v(i),y(i),w(i),code,rho);
  return out;
}

// Independent of the ADMM stopping heuristics: check all original KKT
// conditions using the returned predictor and a likelihood/domain dual.
// dual is on the unaveraged observation loss; coefficient gradient is A'dual/n.
template <typename Penalty, typename Design>
inline double glm_domain_kkt(const Design& A, const VectorXd& y,
    const VectorXd& w, const VectorXd& off, int code, double lambda,
    const VectorXd& beta, double a0, const VectorXd& aux,
    const VectorXd& dual, const Penalty& pen) {
  const double inf=std::numeric_limits<double>::infinity();
  if (!beta.allFinite() || !std::isfinite(a0) || !aux.allFinite() ||
      !dual.allFinite()) return inf;
  const VectorXd eta=a0*VectorXd::Ones(y.size())+A*beta+off;
  if (!eta.allFinite()) return inf;
  const VectorXd g=A.transpose()*dual/(double)y.size();
  const VectorXd map=beta-pen.prox(beta-g,lambda,1.0);
  const double station=std::max(map.norm(),std::abs(dual.mean())) /
      (1.0+beta.norm()+g.norm());
  const double feasible=(eta-aux).cwiseAbs().maxCoeff() /
      (1.0+eta.cwiseAbs().maxCoeff());
  const VectorXd normal=aux-glm_domain_prox(aux+dual,y,w,code);
  return std::max(station,std::max(feasible,
      normal.cwiseAbs().maxCoeff()/(1.0+aux.cwiseAbs().maxCoeff())));
}

} // namespace sparsenal
#endif
