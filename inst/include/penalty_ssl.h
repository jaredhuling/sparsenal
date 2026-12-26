#ifndef SPARSENAL_PENALTY_SSL_H
#define SPARSENAL_PENALTY_SSL_H

#include "sparsenal_types.h"
#include "support_times.h"
#include <cmath>
#include <algorithm>
#include <limits>

namespace sparsenal {

// Spike-and-slab lasso (SSL) penalty policy (Rockova & George 2018; the SSLASSO
// package supplies the mixture convention. Its threshold approximation is
// not used as an exact proximal map; see the scalar minimization below).
//
// The separable (fixed-theta) SSL prior puts on each coefficient a mixture of
// two Laplace densities psi_k(b) = (lambda_k/2) exp(-lambda_k |b|), k in {0,1}
// (lambda0 = spike rate >> lambda1 = slab rate). The penalty is the negative
// log mixture prior up to an additive constant:
//
//   pen(b) = -log[ (1-theta) psi0(b) + theta psi1(b) ].
//
// Per coordinate define
//   pstar(b)       = theta psi1(b) / (theta psi1(b) + (1-theta) psi0(b))
//   lambda_star(b) = lambda1 pstar(b) + lambda0 (1 - pstar(b))          (in [l1,l0])
// so that pen'(b) = lambda_star(|b|) sign(b). lambda_star is smooth and
// monotone DECREASING in |b| (large coefficients are penalised at the slab
// rate lambda1, small ones near the spike rate lambda0).
//
// PARAMETERIZATION CONVENTION. SSL is NOT a one-lambda penalty, so the policy
// carries its three parameters as members (lambda0, lambda1, theta) and does
// NOT use the engine's scalar `lambda`. The prox argument `t` is IGNORED (it is
// only kept for signature parity with the lasso/MCP policies); the prox of
// `sigma * pen` depends on (lambda0, lambda1, theta, sigma) alone. value()'s
// `lambda` argument is likewise ignored. These conventions must be mirrored by
// any later solver wiring (objective comparisons must use this same value()).
struct SSLPenalty {
  static constexpr bool is_one_homogeneous() { return false; }
  double lambda0;  // spike rate (large)
  double lambda1;  // slab rate (small);  require lambda1 <= lambda0
  double theta;    // mixing weight in (0,1)

  // OBJECTIVE WEIGHT on the SSL penalty term. The engine minimizes
  //   1/2 ||b - A x||^2 + value(x),  value(x) = pen_scale * sum_j pen_SSL(x_j),
  // and proxes sigma*value, i.e. prox of (sigma*pen_scale)*pen_SSL. SSLASSO
  // penalizes the RAW coefficient against the RAW gradient X_j^T r (column norm^2
  // = n). To reproduce that minimizer with a UNIT-norm engine design
  // A = Xs/sqrt(n), b = yc/sqrt(n) (which keeps the prox/sigma curvature cap on
  // the unit-norm scale the policy was transcribed for), the SSL objective must
  // carry weight pen_scale = 1/n: then
  //   1/(2n)||yc - Xs x||^2 + (1/n) sum pen_SSL(x)
  // has the SAME minimizer as 1/2||yc - Xs x||^2 + sum pen_SSL(x) (a global 1/n
  // factor), and equals ssl_obj at x = beta_std = beta*sd. With pen_scale the
  // sigma curvature cap relaxes to sigma*pen_scale < 4/(l0-l1)^2, i.e.
  // sigma < (1/pen_scale) * 4/(l0-l1)^2 = n * 4/(l0-l1)^2 -- back in the normal
  // sigma regime. Defaults to 1 (the isolation tests / unit-norm convention).
  double pen_scale = 1.0;

  // Effective prox step seen by the scalar helpers: prox of sigma*value =
  // prox of (sigma*pen_scale)*pen_SSL. Fold pen_scale into sigma once here.
  double seff(double sigma) const { return sigma * pen_scale; }

  // The SSL prox is a non-convex selection-threshold operator: zero below a
  // threshold Delta, then jumping to the nonzero stationary root, with a slope
  // != 1 on the active region. Its generalized Jacobian is a non-trivial
  // diagonal, so the engine must apply the AJ*sqrt(vj) column scaling.
  static constexpr bool jac_is_identity() { return false; }

  // GLM inner-solve sigma scaling. SSL's prox is calibrated in ABSOLUTE
  // coefficient units against a UNIT-norm design (lambda0/lambda1/pen_scale are
  // fixed, NOT continued per rung). In the GLM IRLS inner subproblem the design
  // Atil = (sw/sqrt(n)) (A - abar) has column energy ~ mean(IRLS weight w), so
  // for a log-link Poisson with large mu (w = mu up to 1e6+) the weighted Gram
  // Atil^T Atil has norm ~ wbar >> 1. A fixed inner ALM sigma = 1 then violates
  // sigma * ||Atil^T Atil|| = O(1) and the dual ascent stalls/diverges (verified:
  // innerKKT ~ 10-100 at the 5000-step cap), poisoning the outer prox-Newton step
  // (line search collapses to t ~ 1e-9). Returning true tells glm_solve_one to
  // divide the inner sigma by the weighted-design scale wbar = (1/n) sum_i w_i,
  // restoring the unit-norm regime the SSL prox was transcribed for. This rescales
  // ONLY the inner ALM step (a convergence-conditioning choice) and preserves
  // the subproblem objective. A nonconvex inner solve need not find its global
  // minimizer; the original GLM first-order residual is required.
  static constexpr bool needs_weighted_sigma() { return true; }
  static constexpr bool prefer_tall_gram_atd() { return false; }
  static constexpr bool prefer_gram_ajtrhs() { return false; }
  static constexpr int line_search_max_trials() { return 30; }

  // ---- transcribed scalar helpers (norm = 1, matching SSLASSO at unit norm) ----

  // pstar(|b|): posterior inclusion probability. Guards lambda1 == lambda0.
  double pstar(double b) const {
    if (lambda1 == lambda0) return theta;
    const double u = std::log(theta)-std::log1p(-theta)+
                     std::log(lambda1)-std::log(lambda0)+
                     std::abs(b)*(lambda0-lambda1);
    if (u>=0.0) return 1.0/(1.0+std::exp(-u));
    const double v=std::exp(u);
    return v/(1.0+v);
  }
  // lambda_star(|b|): self-adaptive rate in [lambda1, lambda0].
  double lambdastar(double b) const {
    if (lambda1 == lambda0) return lambda1;
    double a = pstar(b);
    return lambda1 + (1.0-a)*(lambda0-lambda1);
  }

  // P'' >= -rho, rho=pen_scale*(lambda0-lambda1)^2/4. Enforce sigma*rho
  // <= 1/2, so P+||.||^2/(2*sigma) is strongly convex, the scalar prox is
  // unique, and its active derivative lies in [1,2]. A PD Jacobian surrogate
  // alone does not establish any of these properties.
  double prox_sigma_limit(double requested) const {
    if (lambda0==lambda1 || pen_scale==0.0) return requested;
    // With penalty factors the largest rate gap is that of the largest factor.
    const double fmax = pf.size() ? pf.maxCoeff() : 1.0;
    if (!(fmax > 0.0)) return requested;
    const long double gap=((long double)lambda0-(long double)lambda1)*(long double)fmax;
    const long double bound=2.0L/((long double)pen_scale*gap*gap);
    const double cap=(double)std::min((long double)requested,bound);
    if (!(cap>0.0) || !std::isfinite(cap))
      Rcpp::stop("SSL proximal curvature cap is outside the representable numeric range");
    return cap;
  }

  // Zeros are exactly the original first-order conditions: at x_j!=0,
  // grad_j+sign(x_j)*pen_scale*lambda_star(|x_j|)=0; at zero the score lies
  // in that penalty's subgradient interval. This local weighted-l1 map is
  // continuous at zero and does not replace the global prox used by the solver.
  VectorXd stationarity_map(const VectorXd& x, const VectorXd& grad) const {
    VectorXd weight(x.size());
    for (int j=0; j<x.size(); ++j)
      weight(j)=pen_scale*(pf.size() ? scaled(pf(j)).lambdastar(x(j)) : lambdastar(x(j)));
    return x-soft_threshold(VectorXd(x-grad),weight);
  }
  // g(|b|) from SSLASSO (sign of the discriminant deciding the threshold form).
  double gfun(double b, double sigma) const {
    double v = lambdastar(b);
    return (v - lambda1) * (v - lambda1)
         + 2.0 / sigma * std::log(pstar(b));   // norm = 1
  }
  // The SSLASSO threshold formula is an upper bound in the separated-rate
  // regime (Rockova & George, Theorem 2.2), not the exact global switch point.
  double threshold(double sigma) const {
    if (lambda0 == lambda1) return sigma * lambda1;
    if (gfun(0.0, sigma) > 0.0)
      return std::sqrt(2.0 * sigma * std::log(1.0 / pstar(0.0))) + sigma * lambda1;
    return sigma * lambdastar(0.0);
  }

  // Stable negative log mixture, including the original additive constant.
  double scalar_value(double z) const {
    const double u = std::log1p(-theta) + std::log(lambda0/2.0)-lambda0*z;
    const double v = std::log(theta) + std::log(lambda1/2.0)-lambda1*z;
    const double m = std::max(u,v);
    return -m-std::log(std::exp(u-m)+std::exp(v-m));
  }

  // Exact global minimization of 0.5*(z-|a|)^2 + sigma*pen(z), z>=0.
  // Every positive minimizer solves F(z)=z-|a|+sigma*lambda_star(z)=0.
  // F'(z)=1-sigma*(l0-l1)^2*pstar(z)*(1-pstar(z)), with at most two
  // turning points. These split [0, |a|-sigma*l1] into monotone intervals.
  // Bracket every root, then compare its objective with the zero boundary.
  // Bisection does not require the old fixed-point iteration to contract.
  double prox_scalar_legacy(double a, double sigma) const {
    const double aa = std::abs(a);
    if (sigma<=0.0) return a;
    if (lambda0==lambda1)
      return std::copysign(std::max(0.0,aa-sigma*lambda1),a);
    const double upper = aa-sigma*lambda1;
    if (upper<=0.0) return 0.0;
    const double delta = lambda0-lambda1;
    const double t = sigma*delta*delta;
    double nodes[4]; int count=1; nodes[0]=0.0;
    if (t>4.0) {
      const double root = std::sqrt(1.0-4.0/t);
      const double pminus = 2.0/t/(1.0+root);
      const double logratio = std::log1p(-theta)-std::log(theta)+
                               std::log(lambda0)-std::log(lambda1);
      const double logit = std::log(pminus)-std::log1p(-pminus);
      const double c1 = (logratio+logit)/delta;
      const double c2 = (logratio-logit)/delta;
      if (c1>0.0 && c1<upper) nodes[count++]=c1;
      if (c2>0.0 && c2<upper) nodes[count++]=c2;
    }
    nodes[count++]=upper;
    // This algebraic form keeps F(upper)>=0 when the slab probability rounds
    // to one; subtracting aa and adding sigma*lambda1 can otherwise make the
    // endpoint spuriously negative and lose a root at the upper boundary.
    const double logodds=std::log(theta)-std::log1p(-theta)+
        std::log(lambda1)-std::log(lambda0);
    auto equation = [&](double z) {
      const double u=logodds+std::abs(z)*delta;
      const double v=std::exp(u>=0.0 ? -u : u);
      const double posterior=u>=0.0 ? 1.0/(1.0+v) : v/(1.0+v);
      return (z-upper)+sigma*delta*(1.0-posterior);
    };
    // The cap gives H'' >= 1/2 (up to upward cap rounding). Its unique
    // minimizer is zero if F(0)>=0, otherwise the bracketed positive root.
    // No difference of nearly equal mixture objectives is needed here.
    if (std::isfinite(t) && t<=2.0+16.0*std::numeric_limits<double>::epsilon()) {
      double lo=0.0, hi=upper, flo=equation(lo), fhi=equation(hi);
      if (flo>=0.0) return 0.0;
      if (fhi==0.0) return std::copysign(hi,a);
      for (int it=0; it<70; ++it) {
        const double mid=lo+0.5*(hi-lo), fm=equation(mid);
        if (mid==lo || mid==hi) break;
        if ((fm>=0.0)==(flo>=0.0)) { lo=mid; flo=fm; }
        else { hi=mid; fhi=fm; }
      }
      return std::copysign(lo+0.5*(hi-lo),a);
    }
    double best=0.0, best_diff=0.0;
    const double value0=scalar_value(0.0);
    auto consider = [&](double z) {
      const double diff=0.5*z*z-aa*z+sigma*(scalar_value(z)-value0);
      if (diff<best_diff) { best=z; best_diff=diff; }
    };
    for (int k=0; k<count-1; ++k) {
      double lo=nodes[k], hi=nodes[k+1];
      double flo=equation(lo), fhi=equation(hi);
      if (flo==0.0) consider(lo);
      if (fhi==0.0) consider(hi);
      if (flo==0.0 || fhi==0.0 || ((flo>0.0)==(fhi>0.0))) continue;
      for (int it=0; it<70; ++it) {
        const double mid=lo+0.5*(hi-lo), fm=equation(mid);
        if (mid==lo || mid==hi) break;
        if ((fm>=0.0)==(flo>=0.0)) { lo=mid; flo=fm; }
        else { hi=mid; fhi=fm; }
      }
      const double z=lo+0.5*(hi-lo);
      consider(z);
    }
    return std::copysign(best,a);
  }

  // Isolated candidate: Newton on the existing strongly convex capped calls,
  // followed by the legacy sign convention to floating-point adjacency.
  // Uncapped calls retain the legacy helper and its complete root enumeration.
  // Capped calls select their unique root directly; objective subtraction is
  // unnecessary and can misclassify a tiny positive minimum as zero.
  double prox_scalar(double a, double sigma) const {
    KernelFrame profile(Kernel::ssl_prox);
    const double aa=std::abs(a);
    if (sigma<=0.0) return a;
    if (lambda0==lambda1)
      return std::copysign(std::max(0.0,aa-sigma*lambda1),a);
    const double upper=aa-sigma*lambda1;
    if (upper<=0.0) return 0.0;
    const double delta=lambda0-lambda1, t=sigma*delta*delta;
    const double eps=std::numeric_limits<double>::epsilon();
    if (!(std::isfinite(t) && t<=2.0+16.0*eps))
      return prox_scalar_legacy(a,sigma);

    const double logodds=std::log(theta)-std::log1p(-theta)+
        std::log(lambda1)-std::log(lambda0);
    auto equation = [&](double z, double* derivative=nullptr) {
      const double u=logodds+std::abs(z)*delta;
      const double v=std::exp(u>=0.0 ? -u : u);
      const double posterior=u>=0.0 ? 1.0/(1.0+v) : v/(1.0+v);
      if (derivative) *derivative=1.0-t*posterior*(1.0-posterior);
      return (z-upper)+sigma*delta*(1.0-posterior);
    };
    double lo=0.0, hi=upper, flo=equation(lo), fhi=equation(hi);
    // Strong convexity under this cap makes a positive derivative root the
    // unique global minimizer. Direct root selection avoids cancellation at
    // zero and removes repeated log-mixture evaluations on every active call.
    auto finish = [&](double z) { return std::copysign(z,a); };
    // The derivative determines the boundary and endpoint minimizers.
    if (flo==0.0) return finish(lo);
    if (fhi==0.0) return finish(hi);
    if ((flo>0.0)==(fhi>0.0)) return 0.0;

    const double minimum_derivative=1.0-0.25*t;
    double point=lo+0.5*(hi-lo);
    double previous_residual=std::numeric_limits<double>::infinity();
    bool local_bracket=false;
    for (int iteration=0; iteration<20; ++iteration) {
      double derivative;
      const double residual=equation(point,&derivative);
      if (point==lo || point==hi) break;
      if ((residual>=0.0)==(flo>=0.0)) {lo=point;flo=residual;}
      else {hi=point;fhi=residual;}
      const double scale=std::max({std::abs(point),std::abs(upper),
          std::abs(sigma*delta),std::numeric_limits<double>::min()});
      // For a strictly increasing F, |F(point)|/min F' bounds root distance.
      // Rounded endpoint equations must verify this proposed smaller bracket.
      if (std::abs(residual)<=32.0*eps*scale) {
        const double radius=std::max(2.0*std::abs(residual)/minimum_derivative,
                                     16.0*eps*scale/minimum_derivative);
        const double left=std::max(lo,point-radius), right=std::min(hi,point+radius);
        const double fleft=equation(left), fright=equation(right);
        if (left<right && ((fleft>=0.0)==(flo>=0.0)) &&
            ((fright>=0.0)==(fhi>=0.0))) {
          lo=left;hi=right;flo=fleft;fhi=fright;local_bracket=true;break;
        }
      }
      const double proposal=point-residual/derivative;
      const bool improving=std::abs(residual)<0.75*previous_residual;
      point=(improving && std::isfinite(proposal) && derivative>0.0 &&
          proposal>lo && proposal<hi && proposal!=point)
          ? proposal : lo+0.5*(hi-lo);
      previous_residual=std::abs(residual);
    }
    if (!local_bracket) return prox_scalar_legacy(a,sigma);
    for (int iteration=0;iteration<70;++iteration) {
      const double midpoint=lo+0.5*(hi-lo), residual=equation(midpoint);
      if (midpoint==lo || midpoint==hi) break;
      if ((residual>=0.0)==(flo>=0.0)) {lo=midpoint;flo=residual;}
      else {hi=midpoint;fhi=residual;}
    }
    return finish(lo+0.5*(hi-lo));
  }

  // Scalar prox Jacobian dz/d(arg) on the active region. By implicit
  // differentiation of z = |a| - sigma*lambda_star(z):
  //   dz/d|a| = 1 / (1 + sigma * lambda_star'(z)),
  // and d prox/d arg = dz/d|a| (signs cancel). lambda_star'(z) = pstar'(z)(l1-l0)
  // with pstar'(z) = pstar(z)(1-pstar(z))(l0-l1) (z >= 0). Hence
  //   lambda_star'(z) = -(l0-l1)^2 pstar(z)(1-pstar(z)) <= 0,
  // so the active slope can exceed 1 (the non-convex signature). Returns 0 on
  // the inactive branch.
  // At a smooth strict scalar minimum this denominator is positive. It can
  // approach zero near a degenerate minimum; at a selection jump the prox is
  // not locally Lipschitz. Production directions clamp the branch slope into
  // [jac_floor,1/jac_floor] as a positive surrogate. This affects directions,
  // while eligibility still checks the original residual; it supplies no
  // unconditional superlinear convergence theorem.
  double jac_floor = 0.0;
  // Per-coordinate penalty factors (penalty.factor): coordinate i has slab and
  // spike rates lambda1 pf(i) and lambda0 pf(i), a per-coefficient prior scale.
  // pf(i) = 0 leaves the coordinate unpenalized (and out of the theta update).
  // Empty means 1 everywhere. Vector methods index the full coefficient vector.
  VectorXd pf;
  // The policy with both rates multiplied by c (no penalty factors).
  SSLPenalty scaled(double c) const {
    SSLPenalty q;
    q.lambda0 = lambda0 * c; q.lambda1 = lambda1 * c; q.theta = theta;
    q.pen_scale = pen_scale; q.jac_floor = jac_floor;
    return q;
  }

  double jac_scalar(double a, double sigma) const {
    double z = std::abs(prox_scalar(a, sigma));
    if (z==0.0) return 0.0;
    double ps = pstar(z);
    double dlam = -(lambda0 - lambda1) * (lambda0 - lambda1) * ps * (1.0 - ps);
    double denom = 1.0 + sigma * dlam;
    if (jac_floor > 0.0) {
      // PD surrogate: clamp the slope into [jac_floor, 1/jac_floor]. A
      // non-positive denom (exact slope blew up / went negative) maps to the
      // upper clamp 1/jac_floor (a large-but-finite positive slope).
      double slope = (denom > 0.0) ? (1.0 / denom) : (1.0 / jac_floor);
      if (slope < jac_floor) slope = jac_floor;
      if (slope > 1.0 / jac_floor) slope = 1.0 / jac_floor;
      return slope;
    }
    return 1.0 / denom;
  }

  // ---- policy interface (matches LassoPenalty / MCPPenalty) ----

  // proximal map of sigma*pen, applied elementwise. `t` ignored (see header).
  VectorXd prox(const VectorXd& v, double t, double sigma) const {
    (void)t;
    const double se = seff(sigma);
    const int p = v.size();
    VectorXd out(p);
    for (int i = 0; i < p; ++i)
      out(i) = pf.size() ? scaled(pf(i)).prox_scalar(v(i), se) : prox_scalar(v(i), se);
    return out;
  }

  // Active set is the support of the exact prox (zero wins objective ties).
  // Pass sigma explicitly: t=sigma*lambda is zero for SSL, whose scalar
  // lambda is a dummy. Legacy two-argument probes pass the step in t.
  Eigen::Array<bool, Eigen::Dynamic, 1> active(const VectorXd& v, double t, double sigma = -1.0) const {
    if (sigma<0.0) sigma = (t > 0.0 ? t : 1.0);
    Eigen::Array<bool,Eigen::Dynamic,1> out(v.size());
    for (int i=0; i<v.size(); ++i)
      out(i)=(pf.size() ? scaled(pf(i)).prox_scalar(v(i),seff(sigma)) : prox_scalar(v(i),seff(sigma)))!=0.0;
    return out;
  }

  // SSL penalty value sum_j pen(|x_j|), pen(b) = -log[(1-theta)psi0 + theta psi1].
  // The additive constant is kept (NOT dropped); document this so later
  // objective comparisons use the identical convention. `lambda` ignored.
  double value(const VectorXd& x, double lambda) const {
    (void)lambda;
    double s = 0.0;
    for (int i = 0; i < x.size(); ++i) {
      const double b = std::abs(x(i));
      if (!pf.size()) s += scalar_value(b);
      else if (pf(i) > 0.0) s += scaled(pf(i)).scalar_value(b);   // pf = 0: unpenalized
    }
    return pen_scale * s;
  }

  // Diagonal of the prox Jacobian on the ACTIVE set, in active order. t ignored;
  // sigma is the prox step.
  VectorXd jac_active(const VectorXd& arg,
                      const Eigen::Array<bool, Eigen::Dynamic, 1>& act,
                      double t, double sigma) const {
    (void)t;
    const double se = seff(sigma);
    int k = 0; for (int i = 0; i < act.size(); ++i) k += act(i) ? 1 : 0;
    VectorXd out(k);
    for (int i = 0, c = 0; i < act.size(); ++i) if (act(i))
      out(c++) = pf.size() ? scaled(pf(i)).jac_scalar(arg(i), se) : jac_scalar(arg(i), se);
    return out;
  }

  // Active prox VALUE in active order.
  VectorXd prox_active(const VectorXd& arg,
                       const Eigen::Array<bool, Eigen::Dynamic, 1>& act,
                       double t, double sigma) const {
    (void)t;
    const double se = seff(sigma);
    int k = 0; for (int i = 0; i < act.size(); ++i) k += act(i) ? 1 : 0;
    VectorXd out(k);
    for (int i = 0, c = 0; i < act.size(); ++i) if (act(i))
      out(c++) = pf.size() ? scaled(pf(i)).prox_scalar(arg(i), se) : prox_scalar(arg(i), se);
    return out;
  }

  // Original first-order stationarity, normalized as on the Gaussian routes.
  template <typename Design>
  double kkt_residual(const VectorXd& x, const Design& A,
                      const Eigen::Ref<const VectorXd>& b, double lambda) const {
    (void)lambda;
    VectorXd resid = support_times(A, x) - b;
    VectorXd grad = A.transpose() * resid;
    VectorXd map = stationarity_map(x,grad);
    return map.norm() / (1.0 + x.norm() + resid.norm());
  }

  // Same residual through a precomputed Gram G = A^T A, Atb = A^T b, bb = ||b||^2.
  double kkt_residual_gram(const VectorXd& x, const MatrixXd& G,
                           const VectorXd& Atb, double bb, double lambda) const {
    (void)lambda;
    const int p = G.cols();
    VectorXd Gx = VectorXd::Zero(p);
    for (int i = 0; i < p; ++i)
      if (x(i) != 0.0) Gx.noalias() += G.col(i) * x(i);
    VectorXd grad = Gx - Atb;
    VectorXd map = stationarity_map(x,grad);
    double axmb2 = x.dot(Gx) - 2.0 * x.dot(Atb) + bb;
    if (axmb2 < 0.0) axmb2 = 0.0;
    return map.norm() / (1.0 + x.norm() + std::sqrt(axmb2));
  }
};

}  // namespace sparsenal

#endif  // SPARSENAL_PENALTY_SSL_H
