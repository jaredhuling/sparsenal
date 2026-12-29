#ifndef EIGEN_DONT_PARALLELIZE  // also set in src/Makevars
#define EIGEN_DONT_PARALLELIZE
#endif
// [[Rcpp::depends(RcppEigen)]]
// Large solvers that several files use are compiled here only.
#define SPARSENAL_DEFINE_GROUPFUSED
#include "apple_products.h"
#include <RcppEigen.h>
#include "ssnal_engine_groupfused.h"
#include "groupfused_nested.h"
#include "groupfused_partition.h"
#include "groupfused_face.h"
#include "groupfused_mcp.h"
#include "overlap_face.h"
#include "groupfused_twin.h"
using namespace Rcpp;

// Internal algebra probe: checks the selection-row reduction independently of
// the path solver. No fitted-model or public API depends on this entry point.
// grad_multiplier != 1 makes grad inconsistent with x (a negative control).
// eta is the forcing term; ascent_check adds the model ascent test of the
// adaptive forcing rule (Pg'dz > 0 and Pg'dz - dz'K dz / 2 >= 0).
// [[Rcpp::export(.groupfused_selection_step_cpp)]]
List groupfused_selection_step_cpp(Eigen::MatrixXd gram,
    Eigen::SparseMatrix<double> D, Eigen::VectorXi id, Eigen::VectorXd weights,
    Eigen::VectorXd z, Eigen::VectorXd x, double inv_sigma = 1.0,
    double grad_multiplier = 1.0, double eta = 1e-8, bool ascent_check = false) {
  const int p = D.cols(), m = D.rows();
  if (p == 0 || m == 0 || gram.rows() != p || gram.cols() != p ||
      x.size() != p || z.size() != m || id.size() != m || weights.size() == 0 ||
      id.minCoeff() < 0 || id.maxCoeff() >= weights.size())
    stop("Invalid selection-step probe dimensions or group indices.");
  const auto map = sparsenal::gf_selection_map(D);
  Eigen::VectorXd dz = Eigen::VectorXd::Zero(m);
  bool accepted = false;
  if (!map.empty() && gram.allFinite() && std::isfinite(inv_sigma) && inv_sigma > 0) {
    const auto G = sparsenal::gf_make_groups(id, weights);
    Eigen::MatrixXd H = gram;
    H.diagonal().array() += inv_sigma;
    Eigen::LLT<Eigen::MatrixXd> fac(H);
    const Eigen::SparseMatrix<double> Dt = D.transpose();
    const Eigen::VectorXd grad = grad_multiplier * (D * x);
    double hinv_max = -1.0;
    if (fac.info() == Eigen::Success)
      accepted = sparsenal::gf_selection_newton_step(gram, inv_sigma, D, Dt, G,
          map, z, 1.0, x, grad, fac, hinv_max, dz, eta, ascent_check);
  }
  return List::create(_["eligible"] = !map.empty(), _["accepted"] = accepted,
                      _["direction"] = dz);
}

// Internal probe of the Woodbury solve of the wide coefficient-space Newton
// system (A'A + Lam) d = rhs (gf_wood_solve). Lam is symmetric positive
// definite; its lower triangle is used. The factor is taken of
// factor_scale * Lam (factor_scale != 1 gives a wrong factor, a negative
// control when max_cg = 0), while the acceptance check always uses Lam.
// [[Rcpp::export(.groupfused_wood_solve_cpp)]]
List groupfused_wood_solve_cpp(Eigen::MatrixXd A, Eigen::SparseMatrix<double> Lam,
    Eigen::VectorXd rhs, double factor_scale = 1.0, int max_cg = 10) {
  const int p = A.cols();
  if (Lam.rows() != p || Lam.cols() != p || rhs.size() != p || max_cg < 0)
    stop("Invalid Woodbury probe dimensions.");
  Eigen::SparseMatrix<double> L = Lam.triangularView<Eigen::Lower>();
  L.makeCompressed();
  Eigen::SparseMatrix<double> Lf = factor_scale * L;
  sparsenal::GfLamFactor fac;
  fac.compute(Lf);
  Eigen::VectorXd d = Eigen::VectorXd::Zero(p);
  bool accepted = false;
  if (fac.info() == Eigen::Success) {
    const Eigen::MatrixXd At = A.transpose();
    accepted = sparsenal::gf_wood_solve(A, At, L, fac, rhs, d, max_cg);
  }
  return List::create(_["accepted"] = accepted, _["direction"] = d);
}

// Internal probe of the radial part of the corrected z-form step: blocks
// (0-based) strictly inside their ball move onto their sphere; dz is the step
// before the radial moves (zero when no free direction is left).
// [[Rcpp::export(.groupfused_radial_step_cpp)]]
Eigen::VectorXd groupfused_radial_step_cpp(Eigen::VectorXi id, Eigen::VectorXd weights,
    Eigen::VectorXd z, double lam, std::vector<int> blocks, Eigen::VectorXd dz) {
  if (id.size() != z.size() || dz.size() != z.size() || weights.size() == 0 ||
      id.minCoeff() < 0 || id.maxCoeff() >= weights.size())
    stop("Invalid radial-step probe dimensions or group indices.");
  for (int g : blocks) if (g < 0 || g >= weights.size()) stop("Invalid block index.");
  const auto G = sparsenal::gf_make_groups(id, weights);
  sparsenal::gf_add_radial_moves(G, z, lam, blocks, dz);
  return dz;
}

// [[Rcpp::export]]
List ssnal_groupfused_path_cpp(const Eigen::Map<Eigen::MatrixXd> A,
                               const Eigen::Map<Eigen::VectorXd> b,
                               const Eigen::Map<Eigen::SparseMatrix<double>> D,
                               Eigen::VectorXi dgroups,
                               Eigen::VectorXd w,
                               Eigen::VectorXd lambda,
                               double sigma0, double tol,
                               int max_outer, int max_inner,
                               bool is_identity = false,
                               Rcpp::Nullable<Rcpp::S4> Xsparse = R_NilValue,
                               bool return_dual = false,
                               bool rank_deficient = false,
                               Rcpp::Nullable<Rcpp::NumericVector> obs_weights = R_NilValue,
                               bool diagonal_bound = false,
                               bool strict_inner = false,
                               bool active_correction = false,
                               Rcpp::Nullable<Rcpp::NumericVector> beta0 = R_NilValue,
                               Rcpp::Nullable<Rcpp::NumericVector> dual0 = R_NilValue,
                               bool allow_nested = false) {
  sparsenal::DiagnosticSession diagnostics(lambda.size());
  // Active-set correction of the z-form step, for the re-solve of points the
  // default route leaves uncertified (.groupfused_gap_certify).
  sparsenal::GfCorrectionScope correction_scope(active_correction);
  Eigen::SparseMatrix<double> Dc = D;
  // Design dispatch: is_identity (A = I, denoising) -> mode 1 (no XtX);
  // Xsparse given -> mode 2 (sparse XtX; engine fill-checks/falls back);
  // else the dense A path.
  std::vector<sparsenal::GroupfusedResult> res;
  Eigen::SparseMatrix<double> Xs;
  const Eigen::SparseMatrix<double>* Xsp = nullptr;
  if (Xsparse.isNotNull()) {
    Eigen::Map<Eigen::SparseMatrix<double>> Xm =
        Rcpp::as<Eigen::Map<Eigen::SparseMatrix<double>>>(Xsparse);
    Xs = Xm; Xsp = &Xs;
  }
  Eigen::VectorXd ow;
  if (obs_weights.isNotNull()) ow = Rcpp::as<Eigen::VectorXd>(obs_weights.get());
  if (ow.size() && (!is_identity || ow.size() != Dc.cols()))
    Rcpp::stop("obs_weights apply to denoising (is_identity) with one weight per coefficient.");
  // Optional warm start of the first lambda (primal and dual), used by the
  // re-solve of uncertified points.
  Eigen::VectorXd x0, z0;
  if (beta0.isNotNull()) x0 = Rcpp::as<Eigen::VectorXd>(beta0.get());
  if (dual0.isNotNull()) z0 = Rcpp::as<Eigen::VectorXd>(dual0.get());
  // Only the main dense Gaussian path opts in. The general solver
  // remains available for explicit budgets, refinements and warm starts.
  std::vector<int> nested;
  const bool main_path = allow_nested && !is_identity && !Xsp && !ow.size() &&
      !strict_inner && !active_correction && !x0.size() && !z0.size() &&
      max_outer == 500 && max_inner == 500;
  if (main_path && sparsenal::gf_selection_enabled())
    sparsenal::gf_nested_path(A, b, Dc, dgroups, w, lambda, sigma0, tol,
                              max_outer, max_inner, res, nested);
  if (allow_nested && is_identity && !ow.size() && sparsenal::gf_nested_enabled() &&
      dgroups.size() && w.size()) {
    sparsenal::NestedGroups tree;
    const auto G = sparsenal::gf_make_groups(dgroups, w);
    if (tree.build(Dc, G)) for (int j = 0; j < lambda.size(); ++j) {
      sparsenal::DiagnosticPoint point(j);
      res.push_back(sparsenal::gf_nested_denoise(tree, b, Dc, G, w, lambda(j)));
      nested.push_back(1);
    }
  }
  int prefix=0;
  // Graph contrasts: the active-set solver finishes most points. A point that it
  // leaves is solved by the engines below, from the previous solution.
  std::vector<int> face;
  const bool face_path = allow_nested && !is_identity && !ow.size() && !strict_inner &&
      !active_correction && !x0.size() && !z0.size() && max_outer==500 && max_inner==500;
  if (res.empty() && face_path && lambda.size() && w.size() && w.allFinite() && w.minCoeff()>0) {
    const auto G=sparsenal::gf_make_groups(dgroups,w);
    auto by_faces=[&](auto& solver) {
      if (solver.usable) for (int j=0;j<lambda.size();++j) {
        sparsenal::DiagnosticPoint point(j);
        sparsenal::GroupfusedResult r;
        const bool ok=solver.solve(lambda(j),G,tol,r);
        if (!ok) {
          const Eigen::VectorXd one=Eigen::VectorXd::Constant(1,lambda(j));
          const Eigen::VectorXd* from=res.empty() ? nullptr : &res.back().beta;
          std::vector<sparsenal::GroupfusedResult> other;
          if (!Xsp && A.rows()<A.cols() && A.cols()<=3000) {
            const Eigen::SparseMatrix<double> Dt=Dc.transpose();
            auto blocks=sparsenal::gf_beta_blocks(Dt,G);
            if (blocks.work<=4e6)
              other=sparsenal::ssnal_groupfused_beta_path(A,b,Dc,Dt,G,blocks,one,tol,max_outer,
                  std::min(max_inner,50),false,from,from ? &res.back().z2 : nullptr);
          }
          if (other.empty())
            other=sparsenal::ssnal_groupfused_path(A,b,Dc,dgroups,w,one,sigma0,tol,max_outer,max_inner,
                                                   false,Xsp,rank_deficient,nullptr,diagonal_bound,false,from,nullptr);
          r=std::move(other[0]);
          solver.start(r.beta,r.z2,G,1e-8*(1+r.beta.cwiseAbs().maxCoeff()));
        }
        face.push_back(ok);
        res.push_back(std::move(r));
      }
    };
    // Overlapping groups of coefficients, then differences on a graph.
    std::unique_ptr<sparsenal::OverlapFaceSolver> over(Xsp ? new sparsenal::OverlapFaceSolver(*Xsp,b,Dc)
                                                           : new sparsenal::OverlapFaceSolver(A,b,Dc));
    if (over->usable) by_faces(*over);
    else {
      std::unique_ptr<sparsenal::GfFaceSolver> graph(Xsp ? new sparsenal::GfFaceSolver(*Xsp,b,Dc)
                                                         : new sparsenal::GfFaceSolver(A,b,Dc));
      by_faces(*graph);
    }
  }
  if (res.empty() && main_path && (!rank_deficient ||
      (Dc.rows()>=Dc.cols() && Dc.cols()<=3000 && !std::getenv("SSNAL_NO_GF_CYCLE"))))
    prefix=sparsenal::gf_partition_prefix(A,b,Dc,dgroups,w,lambda,sigma0,tol,res);
  // After a small partition ceases to suffice, compare the dimensions
  // of the two Newton systems. Each two-row block retains at least one
  // tangent direction even on its boundary. The coefficient solver can
  // also use Woodbury when n is small. Keep the dual route for small
  // tangent spaces and large or expensive coefficient systems.
  const int p_dense=A.cols(), n_dense=A.rows();
  const bool adaptive = res.size()<static_cast<size_t>(lambda.size()) && main_path &&
      (!rank_deficient || prefix) && n_dense<p_dense && p_dense>=96 && p_dense<=3000 &&
      Dc.rows()-w.size()>=p_dense/4 && sparsenal::gf_beta_switch()==-1 &&
      !std::getenv("SSNAL_NO_GF_ADAPT");
  if ((prefix || adaptive) && prefix<lambda.size()) {
    const int left=lambda.size()-prefix;
    sparsenal::DiagnosticSession suffix(left);
    std::vector<sparsenal::GroupfusedResult> rest;
    const auto* start=prefix ? &res.back().beta : nullptr;
    if (adaptive) {
      sparsenal::GraphRows rows;
      rows.init(Dc);
      if (rows.valid) {
        const auto G=sparsenal::gf_make_groups(dgroups,w);
        double bound=0;
        for (const auto& group:G.groups) bound+=4.0*group.size()*group.size();
        if (bound<=4e6) {
          const Eigen::SparseMatrix<double> Dt=Dc.transpose();
          auto blocks=sparsenal::gf_beta_blocks(Dt,G);
          rest=sparsenal::ssnal_groupfused_beta_path(A,b,Dc,Dt,G,blocks,lambda.tail(left),
              tol,max_outer,std::min(max_inner,50),false,start,prefix ? &res.back().z2 : nullptr);
        }
      }
    }
    if (rest.empty())
      rest=sparsenal::ssnal_groupfused_path(A,b,Dc,dgroups,w,lambda.tail(left),
          sigma0,tol,max_outer,max_inner,false,nullptr,rank_deficient,nullptr,false,false,start,nullptr);
    for (int j=0;j<left;++j) {
      auto& rec=diagnostics.points[prefix+j];
      for (size_t k=0;k<rec.work.size();++k) rec.work[k]+=suffix.points[j].work[k];
      rec.algorithms|=suffix.points[j].algorithms;
      res.push_back(std::move(rest[j]));
    }
  }
  // On a wide dense problem the ordinary y-form has no z-form
  // active-set correction. Use the existing coefficient-space solver
  // for the certificate retry, subject to its usual storage limits.
  if (active_correction && !is_identity && !Xsp && A.rows()<A.cols() &&
      A.cols()<=3000 && !rank_deficient && sparsenal::gf_beta_switch()==-1 &&
      !x0.size() && !z0.size()) {
    const auto G=sparsenal::gf_make_groups(dgroups,w);
    const Eigen::SparseMatrix<double> Dt=Dc.transpose();
    auto blocks=sparsenal::gf_beta_blocks(Dt,G);
    if (blocks.work<=4e6)
      res=sparsenal::ssnal_groupfused_beta_path(A,b,Dc,Dt,G,blocks,lambda,tol,
          max_outer,std::min(max_inner,50),false);
  }
  if (res.empty())
    res = sparsenal::ssnal_groupfused_path(A, b, Dc, dgroups, w, lambda,
                                         sigma0, tol, max_outer, max_inner,
                                         is_identity, Xsp, rank_deficient,
                                         ow.size() ? &ow : nullptr, diagonal_bound, strict_inner,
                                         x0.size() ? &x0 : nullptr, z0.size() ? &z0 : nullptr);
  // For identity and sparse-X modes A is only a 1 x 1 R-side placeholder.  The
  // coefficient dimension is D.cols() in both modes; only the dense path carries
  // the true p in A.cols().
  const int p = (is_identity || Xsp != nullptr) ? (int)Dc.cols() : A.cols();
  const int nl = (int)res.size();
  Eigen::MatrixXd Beta(p, nl);
  Eigen::VectorXd kkt(nl); Eigen::VectorXi iters(nl);
  Eigen::VectorXd stationarity(nl), complementarity(nl), feasibility(nl);
  Eigen::MatrixXd dual;
  if (return_dual) dual.resize(Dc.rows(),nl);
  for (int j = 0; j < nl; ++j) {
    sparsenal::DiagnosticPoint diagnostic_point(j);
    Beta.col(j) = res[j].beta; kkt(j) = res[j].kkt; iters(j) = res[j].outer;
    stationarity(j) = res[j].stationarity;
    complementarity(j) = res[j].complementarity;
    feasibility(j) = res[j].feasibility;
    if (return_dual) dual.col(j) = res[j].z2;
  }
  auto trace = diagnostics.to_R(nl);
  CharacterVector routes = trace["algorithms"];
  for (int j=0;j<prefix;++j) routes[j]="groupfused-partition";
  for (int j=0;j<static_cast<int>(face.size());++j) if (face[j]) routes[j]="groupfused-face";
  for (int j = 0; j < static_cast<int>(nested.size()); ++j) {
    if (nested[j] > 0) routes[j] = "groupfused-nested";
    if (nested[j] < 0) routes[j] = "groupfused-nested+" + as<std::string>(routes[j]);
  }
  return List::create(Rcpp::Named("diagnostics") = trace, _["beta"] = Beta, _["lambda"] = lambda,
                      _["kkt"] = kkt, _["iter"] = iters,
                      _["kkt_stationarity"] = stationarity,
                      _["kkt_complementarity"] = complementarity,
                      _["kkt_feasibility"] = feasibility,
                      _["dual"] = return_dual ? wrap(dual) : R_NilValue);
}

// A single change of working weights for a dense group-fused GLM.
// NULL requests the ordinary solve, with no state from a failed attempt.
// [[Rcpp::export(.gf_reweight_cpp)]]
SEXP gf_reweight_cpp(const Eigen::Map<Eigen::MatrixXd> X, const Eigen::Map<Eigen::VectorXd> y,
    const Eigen::Map<Eigen::SparseMatrix<double>> D, Eigen::VectorXi id, Eigen::VectorXd w,
    double lam, double tol, Eigen::VectorXd beta, Eigen::VectorXd z, bool partition) {
  using namespace sparsenal;
  const int p=X.cols(), m=D.rows();
  if (y.size()!=X.rows() || D.cols()!=p || !m || id.size()!=m || id.minCoeff()<0 || id.maxCoeff()>=w.size() ||
      !w.allFinite() || w.minCoeff()<=0 || !(lam>0) || !std::isfinite(lam) ||
      beta.size()!=p || z.size()!=m || !beta.allFinite() || !z.allFinite() ||
      gf_beta_switch()!=-1) return R_NilValue;
  const Eigen::SparseMatrix<double> Dc=D;
  {
    // The active-set solvers, from the zero groups of the last fit.
    const auto G=gf_make_groups(id,w);
    GroupfusedResult result;
    auto solved=[&](auto& solver) {
      if (!solver.usable) return false;
      solver.start(beta,z,G,1e-8*(1+beta.cwiseAbs().maxCoeff()));
      return solver.solve(lam,G,tol,result);
    };
    OverlapFaceSolver over(X,y,Dc);
    bool ok=solved(over);
    if (!ok && !over.usable && p<=3000) { GfFaceSolver graph(X,y,Dc); ok=solved(graph); }
    if (ok) return List::create(_["beta"]=Eigen::MatrixXd(result.beta),
            _["dual"]=Eigen::MatrixXd(result.z2), _["kkt"]=result.kkt,
            _["diagnostics"]=List::create(_["algorithms"]="groupfused-face"));
  }
  if (p>3000 || p<96 || X.rows()>=p || m>4*p) return R_NilValue;
  GraphRows rows;
  rows.init(Dc);
  if (!rows.valid || std::find(rows.a.begin(),rows.a.end(),-1)!=rows.a.end())
    return R_NilValue;
  const auto G=gf_make_groups(id,w);
  gf_project_balls(z,G,lam);
  GroupfusedResult result;
  bool reduced=false;
  if (partition && !std::getenv("SSNAL_NO_GF_PARTITION")) {
    if (m>=p && std::getenv("SSNAL_NO_GF_CYCLE")) return R_NilValue;
    // A near-zero contrast proposes an equality. A previously released
    // group can fuse again. Only the full certificate accepts a proposal.
    std::vector<char> active(G.ng,0);
    for (int i=0;i<m;++i) {
      const double diff=beta(rows.a[i])-beta(rows.b[i]);
      if (std::abs(rows.c[i]*diff)>tol) active[id(i)]=1;
    }
    std::unique_ptr<GraphSolveScope> scope;
    if (m>=p) scope.reset(new GraphSolveScope(Dc));
    const double scale=(X.transpose()*y).cwiseAbs().maxCoeff();
    reduced=gf_partition_fit(X,y,Dc,rows,G,lam,1,tol,scale,active,result,&beta,&z);
    if (!reduced) return R_NilValue;
  } else {
    if (std::getenv("SSNAL_NO_GF_ADAPT")) return R_NilValue;
    double bound=0;
    for (const auto& group:G.groups) bound+=4.0*group.size()*group.size();
    if (bound>4e6) return R_NilValue;
    const Eigen::SparseMatrix<double> Dt=Dc.transpose();
    auto blocks=gf_beta_blocks(Dt,G);
    auto path=ssnal_groupfused_beta_path(X,y,Dc,Dt,G,blocks,Eigen::VectorXd::Constant(1,lam),
                                         tol,500,50,false,&beta,&z);
    if (path.empty() || !(path[0].kkt<=tol)) return R_NilValue;
    result=std::move(path[0]);
  }
  return List::create(_["beta"]=Eigen::MatrixXd(result.beta),
      _["dual"]=Eigen::MatrixXd(result.z2), _["kkt"]=result.kkt,
      _["diagnostics"]=List::create(_["algorithms"]=reduced ? "groupfused-partition" : "groupfused-beta"));
}


// [[Rcpp::export]]
List groupfused_certificate_cpp(const Eigen::Map<Eigen::MatrixXd> A,
    const Eigen::Map<Eigen::VectorXd> b,
    const Eigen::Map<Eigen::SparseMatrix<double>> D,
    Eigen::VectorXi dgroups, Eigen::VectorXd w, double lambda,
    Eigen::VectorXd beta, Eigen::VectorXd dual) {
  Eigen::SparseMatrix<double> Dc=D;
  const auto groups=sparsenal::gf_make_groups(dgroups,w);
  Eigen::VectorXd grad=A.transpose()*(A*beta-b);
  const double scale=(A.transpose()*b).cwiseAbs().maxCoeff();
  const auto cert=sparsenal::gf_certificate(beta,grad,Dc,groups,lambda,dual,scale);
  return List::create(_["kkt"]=cert.kkt(),
    _["stationarity"]=cert.stationarity,_["complementarity"]=cert.complementarity,
    _["feasibility"]=cert.feasibility);
}

// [[Rcpp::export]]
double groupfused_lambda_max_ratio_cpp(const Eigen::Map<Eigen::VectorXd> c,
                                       const Eigen::Map<Eigen::SparseMatrix<double>> D,
                                       Eigen::VectorXi dgroups, Eigen::VectorXd w,
                                       double lam0, double tol = 1e-8) {
  Eigen::SparseMatrix<double> Dc = D;
  return sparsenal::groupfused_lambda_max_ratio(c, Dc, dgroups, w, lam0, tol);
}

// Group fused MCP path (groupfused_mcp.h): 1/2 ||A beta - b||^2 +
// sum_g c MCP(||(D beta)_g||; lambda w_g / c, gamma), c the mean curvature per
// coefficient (groupfused_mcp.h), by LLA over the group
// fused engines. path_stop = c(dfmax, pmax, fdev, devmax, nulldev) or NULL.
// [[Rcpp::export]]
List groupfused_mcp_path_cpp(const Eigen::Map<Eigen::MatrixXd> A,
                             const Eigen::Map<Eigen::VectorXd> b,
                             const Eigen::Map<Eigen::SparseMatrix<double>> D,
                             Eigen::VectorXi dgroups, Eigen::VectorXd w,
                             Eigen::VectorXd lambda, double gamma, double tol,
                             int max_lla = 1000, int max_outer = 500, int max_inner = 500,
                             bool is_identity = false, bool rank_deficient = false,
                             Rcpp::Nullable<Rcpp::NumericVector> path_stop = R_NilValue,
                             Rcpp::Nullable<Rcpp::NumericVector> obs_weights = R_NilValue) {
  sparsenal::DiagnosticSession diagnostics(lambda.size());
  Eigen::SparseMatrix<double> Dc = D;
  Eigen::MatrixXd Am = A;
  Eigen::VectorXd bv = b;
  PathStop st;
  PathStop* stp = nullptr;
  if (path_stop.isNotNull()) {
    Rcpp::NumericVector v(path_stop.get());
    if (v.size() != 5) Rcpp::stop("path_stop must have 5 entries");
    st.dfmax = (int)v[0]; st.pmax = (int)v[1]; st.fdev = v[2]; st.devmax = v[3]; st.nulldev = v[4];
    stp = &st;
  }
  Eigen::VectorXd ow;
  if (obs_weights.isNotNull()) ow = Rcpp::as<Eigen::VectorXd>(obs_weights.get());
  if (ow.size() && (!is_identity || ow.size() != Dc.cols()))
    Rcpp::stop("obs_weights apply to denoising (is_identity) with one weight per coefficient.");
  // Denoising with nested groups: each stage in one pass.
  sparsenal::NestedGroups tree;
  sparsenal::GfGroups G;
  sparsenal::GfStage pass;
  if (is_identity && !ow.size() && sparsenal::gf_nested_enabled() && dgroups.size() && w.size()) {
    G = sparsenal::gf_make_groups(dgroups, w);
    if (tree.build(Dc, G)) pass = [&](double lam, const Eigen::VectorXd& stage) {
      return sparsenal::gf_nested_denoise(tree, bv, Dc, G, stage, lam);
    };
  }
  const auto r = sparsenal::groupfused_mcp_lla_path(Am, bv, Dc, dgroups, w, lambda, gamma, tol,
      max_lla, max_outer, max_inner, is_identity, rank_deficient, stp, ow.size() ? &ow : nullptr, pass);
  const int nf = r.nfit;
  Eigen::VectorXi stages(nf), cold(nf);
  for (int j = 0; j < nf; ++j) { stages(j) = r.stages[j]; cold(j) = r.cold[j]; }
  return List::create(Rcpp::Named("diagnostics") = diagnostics.to_R(nf),
                      _["beta"] = Eigen::MatrixXd(r.beta.leftCols(nf)),
                      _["dual"] = Eigen::MatrixXd(r.dual.leftCols(nf)),
                      _["lambda"] = Eigen::VectorXd(lambda.head(nf)),
                      _["kkt"] = Eigen::VectorXd(r.kkt.head(nf)),
                      _["objective"] = Eigen::VectorXd(r.objective.head(nf)),
                      _["lla_stages"] = stages, _["cold_restarts"] = cold, _["nfit"] = nf);
}

// Group fused TWIN denoising path (groupfused_twin.h): 1/2 ||y - beta||^2 +
// lambda sum_g w_g rho(||(D beta)_g||; tau), variant 0 = twin.a, 1 = twin.b.
// path_stop = c(dfmax, pmax, fdev, devmax, nulldev) or NULL.
// [[Rcpp::export]]
List groupfused_twin_path_cpp(const Eigen::Map<Eigen::VectorXd> y,
                              const Eigen::Map<Eigen::SparseMatrix<double>> D,
                              Eigen::VectorXi dgroups, Eigen::VectorXd w,
                              Eigen::VectorXd lambda, int variant, double tau, double tol,
                              int max_stage = 2000,
                              Rcpp::Nullable<Rcpp::NumericVector> path_stop = R_NilValue) {
  sparsenal::DiagnosticSession diagnostics(lambda.size());
  Eigen::SparseMatrix<double> Dc = D;
  PathStop st;
  PathStop* stp = nullptr;
  if (path_stop.isNotNull()) {
    Rcpp::NumericVector v(path_stop.get());
    if (v.size() != 5) Rcpp::stop("path_stop must have 5 entries");
    st.dfmax = (int)v[0]; st.pmax = (int)v[1]; st.fdev = v[2]; st.devmax = v[3]; st.nulldev = v[4];
    stp = &st;
  }
  const auto r = sparsenal::groupfused_twin_path(Eigen::VectorXd(y), Dc, dgroups, w, lambda,
                                                 variant, tau, tol, max_stage, stp);
  const int nf = r.nfit;
  Eigen::VectorXi stages(nf);
  for (int j = 0; j < nf; ++j) stages(j) = r.stages[j];
  return List::create(Rcpp::Named("diagnostics") = diagnostics.to_R(nf),
                      _["beta"] = Eigen::MatrixXd(r.beta.leftCols(nf)),
                      _["dual"] = Eigen::MatrixXd(r.dual.leftCols(nf)),
                      _["kkt"] = Eigen::VectorXd(r.kkt.head(nf)),
                      _["objective"] = Eigen::VectorXd(r.objective.head(nf)),
                      _["stages"] = stages, _["nfit"] = nf);
}

// One exact majorize-minimize stage of generalized / group fused TWIN at beta0
// (groupfused_twin_stage), for the local-gap refinement.
// [[Rcpp::export]]
List groupfused_twin_stage_cpp(const Eigen::Map<Eigen::VectorXd> y,
                               const Eigen::Map<Eigen::SparseMatrix<double>> D,
                               Eigen::VectorXi dgroups, Eigen::VectorXd w, double lambda,
                               int variant, double tau, Eigen::VectorXd beta0,
                               Eigen::VectorXd s0, double tol) {
  Eigen::SparseMatrix<double> Dc = D;
  const auto r = sparsenal::groupfused_twin_stage(Eigen::VectorXd(y), Dc, dgroups, w, lambda,
                                                  variant, tau, beta0, s0, tol);
  return List::create(_["beta"] = r.beta, _["dual"] = r.z, _["kkt_stage"] = r.kkt_stage);
}
