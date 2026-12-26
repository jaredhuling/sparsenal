#ifndef SPARSENAL_SSL_THETA_H
#define SPARSENAL_SSL_THETA_H
#include "penalty_ssl.h"
#include "solver_diagnostics.h"
#include <vector>

namespace sparsenal {
// Conditional maximization of sum log((1-theta)*psi0+theta*psi1)
// + log(theta)+log(1-theta), the SAME mixture/Beta(2,2) joint target.
// Its score is sum h_j + 1/theta - 1/(1-theta), and its derivative is
// -sum h_j^2 - 1/theta^2 - 1/(1-theta)^2 < 0. There is one interior maximum.
// Stationarity bounds it in [1/(p+2),(p+1)/(p+2)]. Stable density ratios avoid
// underflow even when both original Laplace densities round to zero.
// pf (penalty.factor): coordinate j has rates lambda0 pf_j and lambda1 pf_j;
// coordinates with pf_j = 0 are not in the mixture and do not enter.
inline double ssl_conditional_theta(const VectorXd& beta, double lambda0,
                                    double lambda1, double initial,
                                    const VectorXd* pf = nullptr) {
  KernelFrame profile(Kernel::ssl_theta);
  const bool use_pf = pf && pf->size() == beta.size();
  std::vector<int> idx;
  for (int j = 0; j < beta.size(); ++j) if (!use_pf || (*pf)(j) > 0.0) idx.push_back(j);
  const double p=idx.size();
  if (p==0 || lambda0==lambda1) return 0.5;
  VectorXd odds(idx.size());
  for (int k = 0; k < (int)idx.size(); ++k) {
    const int j = idx[k];
    odds(k) = std::log(lambda1)-std::log(lambda0)+
        (lambda0-lambda1)*(use_pf ? (*pf)(j) : 1.0)*std::abs(beta(j));
  }
  VectorXd ratio(odds.size());
  for(int j=0;j<odds.size();++j)ratio(j)=std::exp(-std::abs(odds(j)));
  double lo=1.0/(p+2.0), hi=(p+1.0)/(p+2.0);
  double th=std::min(hi,std::max(lo,initial));
  for (int k=0; k<128; ++k) {
    diag_work(Work::theta_inner_iterations);
    double score=1.0/th-1.0/(1.0-th);
    double derivative=-1.0/(th*th)-1.0/((1.0-th)*(1.0-th));
    for (int j=0; j<odds.size(); ++j) {
      const double r=ratio(j);
      const double h=odds(j)>=0.0 ? (1.0-r)/(th+(1.0-th)*r)
                                 : (r-1.0)/(1.0-th+th*r);
      score+=h; derivative-=h*h;
    }
    // This is the independently reported EM fixed-point residual, rather
    // than an unscaled score criterion that deteriorates with p.
    if (std::abs(score)*th*(1.0-th)/(p+2.0)<=1e-12) return th;
    if (score>0.0) lo=th; else hi=th;
    const double width=hi-lo;
    const double next=th-score/derivative;
    // Bracket contraction of at least 1/4 ensures the iteration bound is
    // ample for double precision, independent of the initial theta.
    th=(std::isfinite(next) && next>lo+0.25*width && next<hi-0.25*width)
        ? next : lo+0.5*width;
    if (th==lo || th==hi) break;
  }
  return th; // Joint diagnostics still independently govern certification.
}
} // namespace sparsenal
#endif
