#ifndef SPARSENAL_GAUSSIAN_CD_PATH_H
#define SPARSENAL_GAUSSIAN_CD_PATH_H

#include "glm_cd_inner.h"
#include "penalty_lasso.h"
#include "path_stop.h"
#include "lasso_certificate.h"
#include <functional>
#include <limits>

namespace sparsenal {

// Try residual CD when a p x p Gram would cost more bytes than the CSC input.
// Up to p = 3000 the full SSNAL path materializes that Gram; above it SSNAL runs
// on dense n x k active blocks instead (October 2026, n = 20000, 1% density:
// 1.1 GB and 43 s at p = 5000 against 0.3 GB and 0.5 s for CD). Residual CD
// itself stores no Gram: its working memory is O(n + p) beyond the CSC input
// and the p x nlambda coefficient output, at every p. This observable storage
// comparison rejects CSC inputs whose stored design costs more than the Gram
// buffer. It is a conservative storage screen, not a fill or conditioning
// claim: every returned point is certified below, complete-path speculative
// work is bounded, and a failed attempt falls back to SSNAL.
inline bool gaussian_cd_storage_eligible(const SparseAffineDesign& A) {
  const double gram_bytes = sizeof(double) * double(A.cols()) * A.cols();
  const double csc_bytes = (sizeof(double)+sizeof(int)) * double(A.raw->nonZeros()) +
    sizeof(int) * double(A.cols()+1);
  return gram_bytes > csc_bytes;
}

struct GaussianCdPath {
  MatrixXd beta;
  VectorXd deviance;
  GaussianChecks checks;
  std::vector<int> sweeps;
  int nfit = 0;
  int sweep_budget = 0;
  int total_sweeps = 0;
  int points_attempted = 0;
  bool certified = false;
  double work = 0.0;            // CD work on certified points (entries touched)
  double fallback_work = 0.0;   // modeled SSNAL work for the same points
  PathStop stop_after;          // path-stop state after the certified points
  std::vector<char> seen;       // predictors nonzero at some certified point
};

// Continuation of a path after the point x at `lambda` (SparseLassoPathJob).
// The path ends at a point that needs more than limit(df, nnz) sweeps, with df
// nonzero coefficients whose columns store nnz entries, or whose duality gap
// exceeds the tolerance.
struct GaussianCdStart {
  VectorXd x; double lambda = 0; std::vector<char> seen;
  std::function<double(double, double)> limit;
};

inline GaussianCdPath gaussian_cd_path(const SparseAffineDesign& A,
    const VectorXd& b, const VectorXd& lambda, const LassoPenalty& pen,
    double tol, PathStop stop, int max_sweeps = 10000, bool budget_growth = true,
    int fixed_sweeps = -1, const GaussianCdStart* start = nullptr) {
  const int p=A.cols(), nl=lambda.size();
  GaussianCdPath out;
  // One dimension-sized allowance plus three checking sweeps per requested
  // point bounds the COMPLETE speculative path. A dense sweep is O(n*p),
  // motivating a p-sized allowance relative to dense Gram operation order.
  // This is a conservative work proxy, not a bound by the actual sparse
  // Gram row-pair cost or wall-clock time; Anderson work also costs time.
  //
  // budget_growth (default): beyond that fixed allowance, a point
  // may continue while its work stays a small fraction of the modeled work of
  // one semismooth Newton (SSNAL) point at the current active set. Work is
  // counted in design entries touched:
  //   CD, one sweep:        nnz of the active columns + n, an active-set
  //                         sweep with its residual update;
  //   SSNAL, one point:     n * (df + 1)^2, one Gram or factorization pass
  //                         over the n x df active block, which every Newton
  //                         step of the dual or sieved route needs.
  // Before point k (S sweeps spent on the certified points) the allowance is
  //   max(a + 3(k+1) - S, c * n * (df + 1)^2 / u)
  // sweeps, with df and u = nnz of the active columns + n read at the last
  // certified point and c = cd_fallback_fraction. a = fixed_sweeps: p where p <=
  // 2n, and n / 4 on the wide branch,
  // which tried no CD before. With budget_growth the caller also keeps the
  // certified points of a rejected path and continues from the last of them
  // (src/gaussian_paths.cpp), so a rejection costs the rejected point's sweeps,
  // bounded by the maximum of the modeled and fixed allowances below.
  // On wide paths a growing active set may exhaust the initial n/4
  // sweeps while CD is still inexpensive. After eight successes allow
  // twice the preceding sweep count plus the checking passes, bounded
  // by one initial allowance and the fixed prefix budget. For a small
  // support, the last sweep count can exceed the number of coefficients
  // even on an inexpensive path. Extend the same reserve in that case
  // only for paths averaging at most 32 sweeps, with a last point of at
  // most 64. Retain the original rule on paths with larger supports.
  // work and fallback_work report the totals for the certified points.
  //
  // Calibration: on the designs where CD is 5
  // to 16 times faster than SSNAL (census sparse 2000 x 5000 and a CV fold,
  // an iid tall sparse design, 5000 x 1000) no certified point needed
  // a per-point ratio above 0.0071. On designs with nearly duplicated 0/1
  // columns, where SSNAL is faster, CD without this limit took 0.8 to 140
  // times as long as SSNAL, with whole-path ratios of 0.04 to 0.95; with
  // c = 0.03 those paths hand over within 8 to 20 points and run within load
  // noise of SSNAL alone.
  const double cd_fallback_fraction=0.03;
  const int n=A.rows();
  const int fixed=fixed_sweeps>=0 ? fixed_sweeps : p;
  std::vector<double> col_nnz(p);
  for (int j=0;j<p;++j)
    col_nnz[j]=A.raw->outerIndexPtr()[A.columns[j]+1]-A.raw->outerIndexPtr()[A.columns[j]];
  double active_nnz=0.0; int active_df=0;
  const int point_cap=max_sweeps;
  const long long fixed_path=1LL*p+3LL*nl;
  out.sweep_budget=static_cast<int>(std::min<long long>(
    std::numeric_limits<int>::max(),std::max<long long>(3,
      budget_growth ? 1LL*fixed+3LL : fixed_path)));
  out.beta=MatrixXd::Zero(p,nl); out.deviance.resize(nl);
  out.sweeps.resize(nl);
  const bool reuse = gaussian_reuse_enabled("SSNAL_GAUSS_CHECK_REUSE") &&
                     !lasso_has_unpenalized(pen.pf);
  if (reuse) out.checks.init(nl);
  // A is fixed for the Gaussian path. These quantities cannot be reused across
  // GLM reweighting windows, but need only one CSC pass here.
  VectorXd norms(p), moments(p);
  for (int j=0;j<p;++j) {
    norms(j)=A.column_norm2(j, &moments(j));
  }
  SparseCdValues cache(A);
  const char* joint = std::getenv("SSNAL_GAUSS_PAIRS");
  SparsePairs pairs(A, p>2LL*n && fixed<p && budget_growth && !(joint && joint[0]=='0'));
  const char* grow = std::getenv("SSNAL_GAUSS_RESERVE");
  const bool reserve = !(grow && grow[0]=='0');
  VectorXd previous_score;
  const char* early = std::getenv("SSNAL_EARLY_ADMIT");
  // Use the preceding full gradient to propose early admissions once.
  // The first two sweeps partially adjust the preceding active set.
  const bool early_admit = !lasso_has_unpenalized(pen.pf) && !(early && early[0] == '0');
  VectorXd beta=VectorXd::Zero(p);
  std::vector<char>& seen=out.seen; seen.assign(p,0);
  if (start) {
    beta=start->x; seen=start->seen; out.stop_after=stop;
    for (int k=0;k<p;++k) if (beta(k)!=0.0) { ++active_df; active_nnz+=col_nnz[k]; }
  }
  double movement=std::min(fixed<p && budget_growth ? 1e-8 : 1e-9,0.01*tol);
  int spent=0;            // sweeps of the earlier attempts at this point (start only)
  for (int j=0;j<nl;++j) {
    DiagnosticPoint point(j);
    // The helper can perform two terminal full passes after reaching its
    // nominal cap. Reserve them so even rejected work stays within the path
    // ceiling. No incomplete CD point is admitted using this budget alone.
    // Release each point's three checking credits only when it is reached.
    // A pathological early point cannot spend a later point's allowance.
    out.points_attempted=j+1;
    const long long fixed_prefix=1LL*p+3LL*out.points_attempted;
    long long allowance=std::min(fixed_path,fixed_prefix)-out.total_sweeps;
    if (budget_growth) {
      allowance=1LL*fixed+3LL*out.points_attempted-out.total_sweeps;
      if (fixed<p && j>=8 && active_df>=8 &&
          (active_df>=out.sweeps[j-1] ||
           (reserve && p>2LL*n && out.total_sweeps<=32LL*j && out.sweeps[j-1]<=64)) &&
          out.total_sweeps<=64LL*j && out.total_sweeps<fixed_prefix) {
        const long long recent=std::min<long long>(fixed,2LL*out.sweeps[j-1]+3);
        allowance=std::max(allowance,std::min(recent,fixed_prefix-out.total_sweeps));
      }
      const double u=active_nnz+n;
      const double by_cost=std::floor(cd_fallback_fraction*double(n)*(active_df+1.0)*(active_df+1.0)/u);
      if (by_cost>allowance) allowance=static_cast<long long>(std::min(by_cost,
        double(std::numeric_limits<int>::max()/2)));
      out.sweep_budget=static_cast<int>(std::min<long long>(std::numeric_limits<int>::max()/2,
        out.total_sweeps+std::max(0LL,allowance)));
    }
    if (start) {
      allowance=static_cast<long long>(std::min(1e6,std::max(6.0,2*start->limit(active_df,active_nnz)-spent)));
      out.sweep_budget=out.total_sweeps+static_cast<int>(allowance);
    }
    const int remaining=static_cast<int>(std::max(-1LL,std::min<long long>(allowance,
      std::numeric_limits<int>::max()/2)));
    if (remaining<3) {
      diag_work(Work::cd_path_rejected);
      if (out.nfit==0) out.stop_after=stop;
      return out;
    }
    // At the first knot a rounding-level violation of a threshold
    // can cause repeated admissions and deletions of the same column.
    // Test the zero solution directly. The caller applies the same
    // duality gap check as for every other CD point.
    if (j==0 && !start && fixed<p && budget_growth && !pen.pf.size()) {
      const VectorXd g=A.transpose()*b;
      const double peak=g.cwiseAbs().maxCoeff();
      const double kkt=pen.kkt_residual_rnorm(beta,-g,b.norm(),lambda(j));
      if (peak<=lambda(j)*(1+64*std::numeric_limits<double>::epsilon()) &&
          std::isfinite(kkt) && kkt<=tol) {
        diag_algorithm(Algorithm::coordinate_descent);
        out.deviance(j)=A.rows()*b.squaredNorm();
        if (early_admit) previous_score=g;
        out.sweeps[j]=0; out.nfit=1;
        if (reuse) {
          out.checks.kkt(j) = kkt;
          out.checks.gap(j) = lasso_duality_gap_rss(beta,b.squaredNorm(),-g,lambda(j),pen.pf).relative;
        }
        const bool stop_now=stop.should_stop(0,0,out.deviance(j));
        out.stop_after=stop;
        if (stop_now) break;
        continue;
      }
    }
    CdGradient cdg;
    cdg.cache = &cache;
    if (!pairs.mate.empty()) cdg.pairs = &pairs;
    cdg.exact_residual = reuse;
    if (early_admit && j > 0 && previous_score.size()==p && lambda(j)<lambda(j-1)) {
      cdg.prior_score = &previous_score;
    }
    auto fit=glm_cd_solve_one_grad(A,b,lambda(j),beta,1.0,
      movement,std::min(point_cap,remaining-2),j?lambda(j-1):start?start->lambda:-1.0,
      pen.pf,&norms,&moments,0.0,nullptr,cdg);
    out.total_sweeps+=fit.iter;
    beta=fit.x;
    VectorXd gradient;
    double certificate, rss;
    {
      KernelFrame profile(Kernel::certificate);
      if (cdg.valid) {
        // The gradient the solve returned at beta: the same residual
        // without forming A'(A beta - b) again.
        // The residual sum of squares from a fresh residual A beta - b
        // (O(nnz) on a sparse design), not the solve's running one.
        gradient=-cdg.c; rss=reuse ? cdg.r.squaredNorm() : (A*beta-b).squaredNorm();
        certificate=pen.kkt_residual_rnorm(beta,gradient,std::sqrt(rss),lambda(j));
      } else {
        const VectorXd residual=A*beta-b; gradient=A.transpose()*residual;
        rss=residual.squaredNorm();
        certificate=pen.kkt_residual_pre(beta,gradient,residual,lambda(j));
      }
    }
    // Movement is a termination heuristic only. Never accept CD on its helper's
    // placeholder kkt=0: use the full original design and requested tolerance.
    if (!fit.converged || !beta.allFinite() || !std::isfinite(certificate) ||
        certificate>tol) {
      diag_work(Work::cd_path_rejected);
      if (out.nfit==0) out.stop_after=stop;
      return out;
    }
    if (reuse) {
      out.checks.kkt(j) = certificate;
      out.checks.gap(j) = lasso_duality_gap_rss(beta,rss,gradient,lambda(j),pen.pf).relative;
    }
    if (start && !out.checks.passed(j,tol)) {
      // Converged to the movement tolerance, but not to the duality gap: the
      // point is solved again from here with a smaller movement tolerance.
      spent+=fit.iter;
      movement*=std::max(0.01,std::min(0.3,0.2*tol/out.checks.gap(j)));
      if (movement<1e-14 || spent>=2*start->limit(active_df,active_nnz)) { diag_work(Work::cd_path_rejected); return out; }
      previous_score.resize(0); --j; continue;
    }
    if (early_admit) previous_score=std::move(gradient);
    out.beta.col(j)=beta;
    out.deviance(j)=A.rows()*rss; out.sweeps[j]=spent+fit.iter;
    out.nfit=j+1;
    int df=0,ever=0; double nnz_now=0.0;
    for (int k=0;k<p;++k) { if(beta(k)!=0.0){++df;seen[k]=1;nnz_now+=col_nnz[k];} ever+=seen[k]; }
    out.work+=fit.iter*(std::max(active_nnz,nnz_now)+n);
    out.fallback_work+=double(n)*(df+1.0)*(df+1.0);
    active_nnz=nnz_now; active_df=df;
    const bool stop_now=stop.should_stop(df,ever,out.deviance(j));
    out.stop_after=stop;
    if (stop_now) break;
    // The first point also adjusts to the change of solver.
    if (start && j>0 && j+1<nl && out.sweeps[j]>1.2*start->limit(df,nnz_now)) return out;
    spent=0;
  }
  out.certified=true;
  return out;
}
} // namespace sparsenal
#endif
