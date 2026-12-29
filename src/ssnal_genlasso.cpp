#ifndef EIGEN_DONT_PARALLELIZE  // also set in src/Makevars
#define EIGEN_DONT_PARALLELIZE
#endif
// [[Rcpp::depends(RcppEigen)]]
// Large solvers that several files use are compiled here only.
#define SPARSENAL_DEFINE_GENLASSO
#include "apple_products.h"
#include <RcppEigen.h>
#include "ssnal_engine_genlasso.h"
#include "adaptive_sieving_genlasso.h"
#include "genlasso_predictor.h"
#include "genlasso_face_fit.h"
#include "genlasso_soft_threshold.h"
using namespace Rcpp;

// Face signature of a generalized-lasso point as a decimal string (R has no
// 64-bit integers), for the stop rule that R evaluates on the returned points
// (.genlasso_first_face). Empty when the point carries no dual.
static std::string genlasso_face_string(const Eigen::VectorXd& z, int p, int m,
                                        double lam1, double lam2) {
  if (z.size() != p + m) return std::string();
  return std::to_string(sparsenal::genlasso_face_signature(z, p, lam1, lam2));
}

// Inspection hook for independent primal/dual KKT tests, including forced
// iteration exhaustion. Production paths do not retain every lambda's dual.
// [[Rcpp::export]]
List genlasso_solve_one_probe_cpp(const Eigen::Map<Eigen::MatrixXd> A,
    const Eigen::Map<Eigen::VectorXd> b,
    const Eigen::Map<Eigen::SparseMatrix<double>> D, double lambda, double gamma,
    double tol, int max_outer, int max_inner, bool precompute_aat = false) {
  Eigen::SparseMatrix<double> Dc=D;
  const int p=A.cols();
  sparsenal::DiagnosticSession diagnostics(1);
  sparsenal::DiagnosticPoint point(0);
  Eigen::MatrixXd AAt;
  if (precompute_aat) AAt.noalias()=A*A.transpose();
  const auto r=sparsenal::ssnal_genlasso_one(A,b,Dc,gamma*lambda,lambda,
      Eigen::VectorXd::Zero(p),Eigen::VectorXd::Zero(p+D.rows()),
      1.0,tol,max_outer,max_inner,precompute_aat ? &AAt : nullptr);
  return List::create(_["beta"]=r.beta,_["dual"]=r.z,_["kkt"]=r.kkt,_["diagnostics"]=diagnostics.to_R(1));
}

// [[Rcpp::export]]
List ssnal_genlasso_path_cpp(const Eigen::Map<Eigen::MatrixXd> A,
                             const Eigen::Map<Eigen::VectorXd> b,
                             const Eigen::Map<Eigen::SparseMatrix<double>> D,
                             Eigen::VectorXd lambda, double gamma,
                             double sigma0, double tol,
                             int max_outer, int max_inner,
                             bool is_identity = false,
                             Rcpp::Nullable<Rcpp::S4> Xsparse = R_NilValue,
                             int dfmax = -1, int pmax = -1,
                             double fdev = 1e-5, double devmax = 0.999,
                             double nulldev = 0.0,
                             Rcpp::Nullable<Rcpp::NumericVector> obs_weights = R_NilValue,
                             bool return_dual = false) {
  sparsenal::DiagnosticSession diagnostics(lambda.size());
  Eigen::SparseMatrix<double> Dc = D;
  // obs_weights: weighted denoising, 1/2 sum_i w_i (beta_i - b_i)^2 (A = I only).
  Eigen::VectorXd ow;
  if (obs_weights.isNotNull()) ow = Rcpp::as<Eigen::VectorXd>(obs_weights.get());
  if (ow.size() && (!is_identity || ow.size() != Dc.cols()))
    Rcpp::stop("obs_weights apply to denoising (is_identity) with one weight per coefficient.");
  const Eigen::VectorXd* owp = ow.size() ? &ow : nullptr;
  // Design dispatch (mirrors groupfused): is_identity (A = I, denoising) -> mode 1
  // (no AtA); Xsparse given -> mode 2 (sparse AtA; engine fill-checks/falls back);
  // else the dense A path (UNCHANGED).
  Eigen::SparseMatrix<double> Xs;
  const Eigen::SparseMatrix<double>* Xsp = nullptr;
  if (Xsparse.isNotNull()) {
    Eigen::Map<Eigen::SparseMatrix<double>> Xm =
        Rcpp::as<Eigen::Map<Eigen::SparseMatrix<double>>>(Xsparse);
    Xs = Xm; Xsp = &Xs;
  }
  PathStop stop;
  stop.dfmax = dfmax; stop.pmax = pmax; stop.fdev = fdev; stop.devmax = devmax;
  stop.nulldev = nulldev;
  // p comes from Dc.cols() for A=I (denoising) and sparse-X (dummy A is 1x1);
  // only the dense path carries p in A.cols().
  const int p = (is_identity || Xsp != nullptr) ? (int)Dc.cols() : A.cols();
  const int n = is_identity ? p : (Xsp != nullptr ? (int)Xsp->rows() : (int)A.rows());
  // Active-set predictor first (gamma = 0, banded D); the engine takes the
  // rest of the path from the last predicted point.
  auto run_path = [&](double gam, PathStop& st) {
    std::vector<sparsenal::GenlassoResult> out;
    int k = 0; bool stopped = false;
    Eigen::VectorXd xw = Eigen::VectorXd::Zero(p), zw = Eigen::VectorXd::Zero(p + Dc.rows());
    std::vector<char> seen(p, 0);
    // A regression on a graph can often be certified before forming A'A. After
    // the first unsuccessful prediction the usual solver takes the suffix.
    sparsenal::FusedRows rows;
    const char* graph = std::getenv("SSNAL_GRAPH_NEWTON");
    if (!is_identity && Dc.rows()>0 &&
        !(graph && graph[0]=='0') && !std::getenv("SSNAL_NO_GAUSSIAN_FACE"))
      rows.init(Dc);
    const Eigen::VectorXd bv = b;
    auto by_faces = [&](const auto& model) {
      sparsenal::GenlassoFaces faces;
      const double scale=model.atb.cwiseAbs().maxCoeff();
      if constexpr (std::is_same<typename std::decay<decltype(model)>::type,
                                 sparsenal::FaceDesign<sparsenal::DenseDesignMap>>::value)
        faces.longest=std::sqrt(model.A.colwise().squaredNorm().maxCoeff());
      for (; k<lambda.size(); ++k) {
        sparsenal::DiagnosticPoint point(k);
        sparsenal::GenlassoResult fit;
        if (!sparsenal::genlasso_face_fit(faces,model,Dc,rows.edges,xw,
              gam*lambda(k),lambda(k),scale,tol,fit,
              rows.any_single ? &rows.single : nullptr)) break;
        xw=fit.beta;
        zw=fit.z;
        out.push_back(std::move(fit));
        int df=0;
        for (int j=0;j<p;++j) if (xw(j)!=0) { ++df; seen[j]=1; }
        const int ever=std::count(seen.begin(),seen.end(),1);
        double dev=0.0;
        if (st.needs_deviance()) { Eigen::VectorXd g; dev=model.score(xw,g,false); }
        if (st.should_stop(df,ever,dev,true,
              st.first_face(sparsenal::genlasso_face_signature(zw,p,gam*lambda(k),lambda(k))))) {
          stopped=true;
          ++k;
          break;
        }
      }
    };
    if (rows.valid) {
      const char* gm = std::getenv("SSNAL_FACE_GRAM");
      if (Xsp) {
        const auto X = sparsenal::uncentered_design(*Xsp);
        by_faces(sparsenal::FaceDesign<typename std::decay<decltype(X)>::type>(X, bv));
      } else if (!(gm && gm[0]=='0') && sparsenal::genlasso_face_gram_pays(n, p, (int)lambda.size())) {
        // Every step then costs O(p^2) instead of passes over the n by p design.
        Eigen::MatrixXd G = Eigen::MatrixXd::Zero(p, p);
        sparsenal::add_gram(G, A.transpose());
        G.triangularView<Eigen::StrictlyUpper>() = G.transpose();
        const Eigen::VectorXd g = A.transpose() * bv;
        by_faces(sparsenal::FaceGram(G, g, bv.squaredNorm()));
      } else by_faces(sparsenal::FaceDesign<sparsenal::DenseDesignMap>(sparsenal::design_view(A), bv));
    } else if (gam == 0.0 && sparsenal::genlasso_predictor_banded(Dc)) {
      sparsenal::PolishDesign design; design.p = p; design.n = n;
      if (!is_identity) { if (Xsp != nullptr) design.sparse = Xsp; else design.dense = A.data(); }
      Eigen::MatrixXd AtA; Eigen::VectorXd Aty;   // tall dense: reduced solves via the Gram
      if (design.dense && n >= p && p <= sparsenal::GENLASSO_AAT_NMAX) {
        AtA.noalias() = A.transpose() * A; Aty = A.transpose() * b;
        design.gram = &AtA; design.aty = &Aty;
      }
      k = sparsenal::genlasso_predict_path(design, b, Dc, lambda, tol, st, out, xw, zw, seen, stopped, owp);
    }
    if (!stopped && k < lambda.size()) {
      const Eigen::VectorXd rest = lambda.tail(lambda.size() - k);
      auto tail = sparsenal::ssnal_genlasso_path(A, b, Dc, rest, gam,
                                                 sigma0, tol, max_outer, max_inner,
                                                 is_identity, Xsp, st,
                                                 k > 0 ? &xw : nullptr, k > 0 ? &zw : nullptr,
                                                 k > 0 ? &seen : nullptr, k, owp);
      out.insert(out.end(), tail.begin(), tail.end());
    }
    return out;
  };
  std::vector<sparsenal::GenlassoResult> res;
  // Sparse fused denoising by soft-thresholding a gamma = 0 path is exact
  // (genlasso_soft_threshold.h) but only as fast as the gamma = 0 solve, which
  // the lasso term otherwise speeds up: October 2026 it was faster on 4 of 8
  // graph denoising benchmarks and slower on 3 (grid p = 1e4: 681 s against a
  // 900 s timeout). Off until the gamma = 0 denoising solve is fast.
  constexpr bool kSoftThresholdRoute = false;
  if (kSoftThresholdRoute && is_identity && gamma > 0.0 && sparsenal::genlasso_soft_threshold_exact(Dc)) {
    // Sparse fused denoising: solve gamma = 0 at the same lambdas and
    // soft-threshold by gamma * lambda (exact; genlasso_soft_threshold_exact).
    // The stop rules are applied to the thresholded points, which are the fits.
    PathStop none; none.fdev = 0.0; none.devmax = 1.0; none.nulldev = 0.0;
    res = sparsenal::genlasso_soft_threshold_path(run_path(0.0, none), b, Dc, lambda, gamma, tol, stop);
  } else {
    res = run_path(gamma, stop);
  }
  // Path truncation removes work here too: `res` is only as long as what the
  // engine actually solved (PathStop may have broken its loop early), so nl
  // bounds this post-hoc pass exactly the way ssnal_solve_path_cpp's nfit does.
  const int nl = (int)res.size();
  Eigen::MatrixXd Beta(p, nl);
  Eigen::VectorXd kkt(nl), dev(nl); Eigen::VectorXi iters(nl);
  for (int j = 0; j < nl; ++j) {
    sparsenal::DiagnosticPoint diagnostic_point(j);
    Beta.col(j) = res[j].beta; kkt(j) = res[j].kkt; iters(j) = res[j].outer;
    // Raw-scale Gaussian RSS, same per-mode dispatch as the gated in-loop dev
    // (see ssnal_genlasso_path): no "n *" multiplier, since A/b here are the
    // RAW (uncentered, unscaled) genlasso design/response, not the lasso's
    // 1/sqrt(n)-prescaled ones.
    if (is_identity) {
      dev(j) = owp ? (ow.array() * (res[j].beta - b).array().square()).sum()
                   : (res[j].beta - b).squaredNorm();
    } else if (Xsp != nullptr) {
      Eigen::VectorXd resid = (*Xsp) * res[j].beta - b;
      dev(j) = resid.squaredNorm();
    }
  }
  if (!is_identity && Xsp == nullptr && nl > 0) {   // one product for the path
    Eigen::MatrixXd resid = A * Beta;
    resid.colwise() -= Eigen::VectorXd(b);
    dev = resid.colwise().squaredNorm().transpose();
  }
  CharacterVector face(nl);
  for (int j = 0; j < nl; ++j)
    face[j] = genlasso_face_string(res[j].z, p, (int)Dc.rows(), gamma * lambda(j), lambda(j));
  List out = List::create(Rcpp::Named("diagnostics") = diagnostics.to_R(nl), _["beta"] = Beta, _["lambda"] = lambda.head(nl),
                      _["kkt"] = kkt, _["npasses"] = iters,
                      _["deviance"] = dev, _["nfit"] = nl, _["face"] = face);
  // The dual (z1, z2) of the last solved point, for the path-head certificates
  // in R/family.R, which build an exact dual from it; and the duals of the
  // points left above tol, for the polish's dual-hint candidates.
  if (return_dual && nl > 0) {
    out["dual_last"] = res[nl - 1].z;
    List du(nl);
    for (int j = 0; j < nl; ++j)
      if (!(res[j].kkt <= tol) && res[j].z.size() == p + Dc.rows() && res[j].z.allFinite())
        du[j] = Rcpp::wrap(res[j].z);
    out["dual_uncertified"] = du;
    // z2 of every point (m x nl), the dual hint of the duality gap
    // (.genlasso_gap_certify in R/genlasso-gap.R); NaN where the engine left none.
    const int m = Dc.rows();
    Eigen::MatrixXd Z2 = Eigen::MatrixXd::Constant(m, nl, NA_REAL);
    for (int j = 0; j < nl; ++j)
      if (res[j].z.size() == p + m) Z2.col(j) = res[j].z.tail(m);
    out["dual_z2"] = Z2;
  }
  return out;
}

// Adaptive Sieving (AS) genlasso path (gamma = 0). Mirrors ssnal_genlasso_path_cpp's
// return shape; solves each lambda on a growing working set of active D-rows and
// certifies optimality against the FULL problem via the true relative-KKT residual,
// so the result reproduces the full-solve path exactly.
// [[Rcpp::export]]
List ssnal_genlasso_sieve_path_cpp(const Eigen::Map<Eigen::MatrixXd> A,
                                   const Eigen::Map<Eigen::VectorXd> b,
                                   const Eigen::Map<Eigen::SparseMatrix<double>> D,
                                   Eigen::VectorXd lambda, double gamma,
                                   double sigma0, double tol,
                                   int max_outer, int max_inner,
                                   Rcpp::Nullable<Rcpp::NumericMatrix> warm_beta = R_NilValue,
                                   int dfmax = -1, int pmax = -1,
                                   double fdev = 1e-5, double devmax = 0.999,
                                   double nulldev = 0.0) {
  sparsenal::DiagnosticSession diagnostics(lambda.size());
  (void)gamma;  // AS path is the gamma == 0 instantiation
  Eigen::SparseMatrix<double> Dc = D;
  sparsenal::GenlassoSievePolicy pol(Eigen::MatrixXd(A), Eigen::VectorXd(b), Dc);
  Eigen::MatrixXd wb = warm_beta.isNotNull()
      ? Eigen::MatrixXd(Rcpp::as<Eigen::Map<Eigen::MatrixXd>>(warm_beta.get()))
      : Eigen::MatrixXd();
  // Path-stop control, threaded directly into as_genlasso_solve_path's own
  // per-lambda loop (mirrors glm_sieve_path_cpp / GlmPathResult in glm_paths.cpp:
  // NOT the post-hoc R-side .path_stop_nfit replica the genlasso AS branch
  // used before -- see as_genlasso_solve_path for where in the nested
  // outer/inner loop structure the stop test fires).
  PathStop stop;
  stop.dfmax = dfmax; stop.pmax = pmax; stop.fdev = fdev; stop.devmax = devmax;
  stop.nulldev = nulldev;
  const int nl = (int)lambda.size();
  const int p = (int)A.cols(), m = (int)Dc.rows();
  // Active-set predictor first (banded D); AS takes the rest of the path,
  // seeded from the last predicted point.
  std::vector<sparsenal::GenlassoResult> pred;
  int k = 0; bool stopped = false;
  Eigen::VectorXd xw = Eigen::VectorXd::Zero(p), zw = Eigen::VectorXd::Zero(p + m);
  std::vector<char> seen(p, 0);
  if (sparsenal::genlasso_predictor_banded(Dc)) {
    sparsenal::PolishDesign design; design.p = p; design.n = (int)A.rows(); design.dense = A.data();
    Eigen::MatrixXd AtA; Eigen::VectorXd Aty;   // tall: reduced solves via the Gram
    if (design.n >= p && p <= sparsenal::GENLASSO_AAT_NMAX) {
      AtA.noalias() = A.transpose() * A; Aty = A.transpose() * b;
      design.gram = &AtA; design.aty = &Aty;
    }
    k = sparsenal::genlasso_predict_path(design, b, Dc, lambda, tol, stop, pred, xw, zw, seen, stopped);
  }
  Eigen::MatrixXd beta(p, nl); Eigen::VectorXd kkt(nl), dev(nl); Eigen::VectorXi iters(nl);
  CharacterVector face(nl);
  for (int j = 0; j < k; ++j) {
    face[j] = genlasso_face_string(pred[j].z, p, m, 0.0, lambda(j));
    beta.col(j) = pred[j].beta; kkt(j) = pred[j].kkt; iters(j) = 0;
    dev(j) = stop.needs_deviance() ? (A * pred[j].beta - b).squaredNorm() : 0.0;
  }
  int keep = k;
  if (!stopped && k < nl) {
    const Eigen::VectorXd rest = lambda.tail(nl - k);
    const Eigen::MatrixXd wrest = wb.cols() == nl ? Eigen::MatrixXd(wb.rightCols(nl - k)) : Eigen::MatrixXd();
    auto res = sparsenal::as_genlasso_solve_path(pol, rest, sigma0, tol,
                                                 max_outer, max_inner, wrest, stop,
                                                 k > 0 ? &xw : nullptr, k > 0 ? &zw : nullptr,
                                                 k > 0 ? &seen : nullptr, k);
    // Bound the return by what AS actually solved; path truncation removes
    // work rather than altering arithmetic, so retained columns are
    // bit-identical to an untruncated fit (see glm_sieve_path_cpp for the
    // identical trimming rationale). Every per-lambda field the driver
    // returns is trimmed here -- beta, kkt, npasses, deviance -- not just beta.
    const int got = (res.nfit > 0) ? res.nfit : (nl - k);
    for (int j = 0; j < got; ++j) {
      beta.col(k + j) = res.beta.col(j); kkt(k + j) = res.kkt(j);
      iters(k + j) = res.iter[j]; dev(k + j) = res.deviance(j);
      if (j < (int)res.face.size()) face[k + j] = std::to_string(res.face[j]);
    }
    keep = k + got;
  }
  return List::create(Rcpp::Named("diagnostics") = diagnostics.to_R(keep), _["beta"] = beta.leftCols(keep),
                      _["lambda"] = lambda.head(keep),
                      _["kkt"] = kkt.head(keep), _["npasses"] = iters.head(keep),
                      _["deviance"] = dev.head(keep),
                      _["nfit"] = keep,
                      _["face"] = CharacterVector(face.begin(), face.begin() + keep));
}

// Inspection hook for the same regularized Newton equations used by the path.
// [[Rcpp::export]]
List genlasso_component_probe_cpp(const Eigen::Map<Eigen::MatrixXd> A,
    const Eigen::Map<Eigen::SparseMatrix<double>> D,
    const Eigen::Map<Eigen::VectorXd> gy,const Eigen::Map<Eigen::VectorXd> gz,
    double sigma) {
  if(D.cols()!=A.cols() || gy.size()!=A.rows() || gz.size()!=D.rows() ||
     !std::isfinite(sigma) || sigma<=0.0)Rcpp::stop("Invalid Newton probe dimensions or sigma.");
  Eigen::SparseMatrix<double> Dc=D,Dt=Dc.transpose();
  sparsenal::ForestGeometry forest;forest.init(Dt);
  std::vector<int> freeidx(D.rows());std::iota(freeidx.begin(),freeidx.end(),0);
  sparsenal::DiagnosticSession diagnostics(1);sparsenal::DiagnosticPoint point(0);
  sparsenal::YformNewtonStep candidate;
  sparsenal::ForestNewtonInfo info;
  bool accepted=forest.valid && sparsenal::genlasso_forest_newton(
      Eigen::MatrixXd(A),Dt,Eigen::VectorXd(gy),Eigen::VectorXd(gz),sigma,forest,freeidx,candidate,&info);
  Eigen::MatrixXd Hyy=sigma*(A*A.transpose());Hyy.diagonal().array()+=1.0;
  auto original=sparsenal::newton_step_yform(Eigen::MatrixXd(A),Hyy,Dt,Dc,
      Eigen::VectorXd(gy),Eigen::VectorXd(gz),sigma,nullptr,freeidx);
  if(!accepted)candidate=original;
  return List::create(_["recognized"]=forest.valid,_["accepted"]=accepted,
      _["dy"]=candidate.dy,_["dz"]=candidate.dzf,
      _["baseline_dy"]=original.dy,_["baseline_dz"]=original.dzf,
      _["epsilon"]=info.epsilon,_["block1"]=info.block1,_["block2"]=info.block2,
      _["diagnostics"]=diagnostics.to_R(1));
}

// [[Rcpp::export]]
List genlasso_coefficient_probe_cpp(const Eigen::Map<Eigen::MatrixXd> H0,
    const Eigen::Map<Eigen::SparseMatrix<double>> Cf,
    const Eigen::Map<Eigen::VectorXd> xz,bool operator_only = false) {
  if(H0.rows()!=H0.cols() || H0.cols()!=Cf.cols() || xz.size()!=H0.cols() ||
     !H0.allFinite() || !xz.allFinite())Rcpp::stop("Invalid coefficient Newton probe inputs.");
  Eigen::MatrixXd H=H0;
  Eigen::LLT<Eigen::MatrixXd> factor(H);
  if(factor.info()!=Eigen::Success)Rcpp::stop("H0 must be positive definite.");
  Eigen::SparseMatrix<double> Ct=Cf.transpose();
  const Eigen::VectorXd gf=Cf*xz;
  const double epsilon=sparsenal::genlasso_free_epsilon(Ct,factor);
  Eigen::VectorXd dz;
  sparsenal::CoefficientNewtonInfo info;
  bool accepted=operator_only
    ? sparsenal::genlasso_operator_newton(Ct,factor,gf,epsilon,dz,&info)
    : sparsenal::genlasso_coefficient_newton(H,factor,Ct,xz,gf,epsilon,dz,&info);
  return List::create(_["accepted"]=accepted,_["dz"]=dz,_["epsilon"]=epsilon,
      _["residual"]=info.residual,_["iterations"]=info.iterations);
}

// Inspection hook: original regularized y/edge blocks, arbitrary gradient.
// [[Rcpp::export]]
List genlasso_schur_probe_cpp(const Eigen::MatrixXd& A,
    const Eigen::Map<Eigen::SparseMatrix<double>> D,const Eigen::VectorXd& P,
    const Eigen::VectorXd& gy,const Eigen::VectorXd& gz,double sigma,bool preconditioner = false) {
  if(D.cols()!=A.cols() || P.size()!=A.cols() || gy.size()!=A.rows() ||
     gz.size()!=D.rows() || !A.allFinite() || !P.allFinite() ||
     !gy.allFinite() || !gz.allFinite() || !std::isfinite(sigma) || sigma<=0.0)
    return List::create(_["valid"]=false,_["reason"]="Invalid Schur Newton probe inputs.");
  for(int j=0;j<P.size();++j)if(P(j)!=0.0 && P(j)!=1.0)
    return List::create(_["valid"]=false,_["reason"]="The coefficient Jacobian must have zero/one entries.");
  Eigen::SparseMatrix<double> Dt=D.transpose(),DP=D*P.asDiagonal();
  sparsenal::YformNewtonStep step;
  sparsenal::SchurOperatorInfo info;
  sparsenal::DiagnosticSession diagnostics(1);sparsenal::DiagnosticPoint point(0);
  sparsenal::SchurOperatorPrecond pc;
  sparsenal::GraphSchurGeometry geometry;geometry.init(Dt);
  std::vector<int> freeidx(D.rows());std::iota(freeidx.begin(),freeidx.end(),0);
  const bool accepted=sparsenal::genlasso_schur_operator_newton(A,P,Dt,DP,gy,gz,sigma,step,&info,
      preconditioner ? &pc : nullptr,freeidx,preconditioner ? &geometry : nullptr);
  sparsenal::GraphSchurPreconditioner inspection;
  const bool basis_valid=preconditioner && inspection.build(A,P,geometry,freeidx,sigma);
  const Eigen::MatrixXd basis_gram=basis_valid ? inspection.kernel_image_gram() : Eigen::MatrixXd();
  return List::create(_["valid"]=true,_["accepted"]=accepted,_["dy"]=step.dy,_["dz"]=step.dzf,
      _["epsilon"]=info.epsilon,_["block1"]=info.block1,_["block2"]=info.block2,
      _["iterations"]=info.iterations,_["exhausted"]=info.exhausted,
      _["factor_failed"]=info.factor_failed,_["graph_recognized"]=info.graph_recognized,
      _["graph_preconditioner"]=info.graph_preconditioner,_["graph_components"]=info.graph_components,
      _["basis_valid"]=basis_valid,_["basis_components"]=inspection.components,_["basis_gram"]=basis_gram,
      _["diagnostics"]=diagnostics.to_R(1));
}

// [[Rcpp::export]]
List genlasso_soft_jacobian_probe_cpp(const Eigen::VectorXd& q,double threshold) {
  if(!q.allFinite() || !std::isfinite(threshold) || threshold<0.0)
    return List::create(_["valid"]=false);
  return List::create(_["valid"]=true,_["jacobian"]=sparsenal::genlasso_soft_jacobian(q,threshold));
}

// Duality-gap refinement (R/genlasso-gap.R): re-solve single points of a
// Gaussian generalized-lasso path at a tighter tolerance, warm-started from
// the returned point and its dual (columns of X0 and Z0, Z0 = [z1; z2]). The
// same engine and objective as ssnal_genlasso_path_cpp; no stop rules.
// [[Rcpp::export]]
List genlasso_engine_refine_cpp(const Eigen::Map<Eigen::MatrixXd> A,
                                const Eigen::Map<Eigen::VectorXd> b,
                                const Eigen::Map<Eigen::SparseMatrix<double>> D,
                                Eigen::VectorXd lambda, double gamma,
                                const Eigen::Map<Eigen::MatrixXd> X0,
                                const Eigen::Map<Eigen::MatrixXd> Z0,
                                double tol, int max_outer = 200, int max_inner = 100,
                                bool is_identity = false,
                                Rcpp::Nullable<Rcpp::S4> Xsparse = R_NilValue,
                                Rcpp::Nullable<Rcpp::NumericVector> obs_weights = R_NilValue) {
  sparsenal::DiagnosticSession diagnostics(lambda.size());
  Eigen::SparseMatrix<double> Dc = D;
  Eigen::VectorXd ow;
  if (obs_weights.isNotNull()) ow = Rcpp::as<Eigen::VectorXd>(obs_weights.get());
  const Eigen::VectorXd* owp = ow.size() ? &ow : nullptr;
  Eigen::SparseMatrix<double> Xs;
  const Eigen::SparseMatrix<double>* Xsp = nullptr;
  if (Xsparse.isNotNull()) {
    Eigen::Map<Eigen::SparseMatrix<double>> Xm = Rcpp::as<Eigen::Map<Eigen::SparseMatrix<double>>>(Xsparse);
    Xs = Xm; Xsp = &Xs;
  }
  const int p = (is_identity || Xsp != nullptr) ? (int)Dc.cols() : A.cols();
  const int m = Dc.rows(), nl = lambda.size();
  if (X0.rows() != p || X0.cols() != nl || Z0.rows() != p + m || Z0.cols() != nl)
    Rcpp::stop("genlasso_engine_refine_cpp: dimension mismatch");
  Eigen::MatrixXd Beta(p, nl), Z2(m, nl), Z1(p, nl); Eigen::VectorXd kkt(nl);
  for (int j = 0; j < nl; ++j) {
    Rcpp::checkUserInterrupt();
    const Eigen::VectorXd x0 = X0.col(j), z0 = Z0.col(j);
    PathStop none; none.fdev = 0.0; none.devmax = 2.0; none.nulldev = 0.0;
    auto r = sparsenal::ssnal_genlasso_path(A, b, Dc, lambda.segment(j, 1), gamma, 1.0, tol,
                                            max_outer, max_inner, is_identity, Xsp, none,
                                            &x0, &z0, nullptr, j, owp);
    Beta.col(j) = r[0].beta; kkt(j) = r[0].kkt;
    if (r[0].z.size() == p + m) { Z1.col(j) = r[0].z.head(p); Z2.col(j) = r[0].z.tail(m); }
    else { Z1.col(j).setConstant(NA_REAL); Z2.col(j).setConstant(NA_REAL); }
  }
  return List::create(_["beta"] = Beta, _["kkt"] = kkt, _["dual_z1"] = Z1, _["dual_z2"] = Z2);
}
