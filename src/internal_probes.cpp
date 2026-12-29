// [[Rcpp::depends(RcppEigen)]]
// Entry points used by the tests only.
#include "apple_products.h"
#include <RcppEigen.h>
#include "chol_update.h"
#include "penalty_lasso.h"
#include "penalty_mcp.h"
#include "penalty_ssl.h"
#include "penalty_twin.h"
#include "proximal_merit.h"
#include "ssl_theta.h"
#include "ssnal_engine.h"
#include "face_solver.h"
#include "penalty_sgl.h"
#include "freeset_solve.h"
#include "genlasso_polish.h"
#include "null_basis.h"
#include "genlasso_reduce.h"
#include "alloc_release.h"
#include <cstdlib>
#include <cstring>
#include <vector>

// ---- chol_probe ----------------------------------------------------------
// Property-test probe for CholFactor: factorize on idx0, apply ops (col1:
// 1=append 2=drop, col2: 1-based index), and after every step compare
// solve_sorted() against a fresh dense LLT solve of the current M.
// [[Rcpp::export(.chol_probe)]]
Rcpp::List chol_probe(Eigen::Map<Eigen::MatrixXd> G, double sigma,
                      Rcpp::IntegerVector idx0, Rcpp::IntegerMatrix ops,
                      Eigen::Map<Eigen::VectorXd> rhs_seed) {
  using sparsenal::CholFactor;
  std::vector<int> idx(idx0.begin(), idx0.end());
  for (auto& v : idx) v -= 1;
  std::sort(idx.begin(), idx.end());
  CholFactor cf;
  // Lasso-equivalent uniform diagonal addend 1/sigma per active coordinate.
  Eigen::VectorXd dadd0 = Eigen::VectorXd::Constant((int)idx.size(), 1.0 / sigma);
  bool ok = cf.factorize(G, idx, sigma, dadd0);
  double maxdiff = 0.0;
  auto check = [&]() {
    if (!cf.valid()) return;
    const std::vector<int>& s = cf.sorted_set();
    const int k = (int)s.size();
    Eigen::MatrixXd M(k, k);
    for (int c = 0; c < k; ++c)
      for (int r = 0; r < k; ++r) M(r, c) = G(s[r], s[c]);
    M.diagonal().array() += 1.0 / sigma;
    Eigen::VectorXd v = rhs_seed.head(k);
    Eigen::VectorXd w1 = cf.solve_sorted(v);
    Eigen::VectorXd w2 = M.llt().solve(v);
    const double dlt = (w1 - w2).cwiseAbs().maxCoeff();
    if (dlt > maxdiff) maxdiff = dlt;
  };
  if (ok) check();
  for (int r = 0; ok && r < ops.nrow(); ++r) {
    const int op = ops(r, 0), j = ops(r, 1) - 1;
    ok = (op == 1) ? cf.append(G, j, 1.0 / sigma) : cf.drop(j);
    if (ok) check();
  }
  return Rcpp::List::create(Rcpp::Named("maxdiff") = maxdiff,
                            Rcpp::Named("valid") = ok,
                            Rcpp::Named("repairs") = (double)cf.repairs_since_factor());
}

// Probe for the carried-factor check: factor M' = diag(1/sigma) +
// Gfac[J,J] and return CholFactor::backward_error against G (the matrix the
// caller actually has). Gfac = G gives a fresh factor; a perturbed Gfac gives
// a factor of the wrong matrix, which the check must reject.
// [[Rcpp::export(.chol_backward_error_probe)]]
double chol_backward_error_probe(Eigen::Map<Eigen::MatrixXd> G,
                                 Eigen::Map<Eigen::MatrixXd> Gfac,
                                 Rcpp::IntegerVector idx0, double sigma) {
  using sparsenal::CholFactor;
  std::vector<int> idx(idx0.begin(), idx0.end());
  for (auto& v : idx) v -= 1;
  std::sort(idx.begin(), idx.end());
  const Eigen::VectorXd dadd = Eigen::VectorXd::Constant((int)idx.size(), 1.0 / sigma);
  Eigen::MatrixXd Gf = Gfac;
  CholFactor cf;
  if (!cf.factorize(Gf, idx, sigma, dadd)) return R_PosInf;
  Eigen::MatrixXd Gm = G;
  return cf.backward_error(Gm, sigma, dadd);
}

// Probe for the factor updates of the polish and the engine: adopt
// the factor of G[idx0, idx0] computed outside CholFactor (adopt_lower), then
// apply ops (col1: 1 = append_by with the entries of G, 2 = drop; col2:
// 1-based index), and after every step compare solve_sorted() against a
// fresh dense LLT solve of G[S, S] (no diagonal addend). Also returns the
// backward error of the final factor against G (the engine's drift check).
// [[Rcpp::export(.chol_probe_adopt)]]
Rcpp::List chol_probe_adopt(Eigen::Map<Eigen::MatrixXd> G, Rcpp::IntegerVector idx0,
                            Rcpp::IntegerMatrix ops, Eigen::Map<Eigen::VectorXd> rhs_seed) {
  using sparsenal::CholFactor;
  std::vector<int> idx(idx0.begin(), idx0.end());
  for (auto& v : idx) v -= 1;
  std::sort(idx.begin(), idx.end());
  const int k0 = (int)idx.size();
  Eigen::MatrixXd G0(k0, k0);
  for (int c = 0; c < k0; ++c) for (int r = 0; r < k0; ++r) G0(r, c) = G(idx[r], idx[c]);
  Eigen::LLT<Eigen::MatrixXd> llt(G0);
  CholFactor cf;
  bool ok = llt.info() == Eigen::Success && cf.adopt_lower(llt.matrixLLT(), idx);
  double maxdiff = 0.0;
  auto check = [&]() {
    if (!cf.valid()) return;
    const std::vector<int>& s = cf.sorted_set();
    const int k = (int)s.size();
    Eigen::MatrixXd M(k, k);
    for (int c = 0; c < k; ++c) for (int r = 0; r < k; ++r) M(r, c) = G(s[r], s[c]);
    Eigen::VectorXd v = rhs_seed.head(k);
    const double dlt = (cf.solve_sorted(v) - Eigen::VectorXd(M.llt().solve(v))).cwiseAbs().maxCoeff();
    if (dlt > maxdiff) maxdiff = dlt;
  };
  if (ok) check();
  for (int r = 0; ok && r < ops.nrow(); ++r) {
    const int op = ops(r, 0), j = ops(r, 1) - 1;
    ok = (op == 1) ? cf.append_by(j, [&](int i) { return G(i, j); }, G(j, j)) : cf.drop(j);
    if (ok) check();
  }
  const Eigen::MatrixXd Gm = G;
  const double be = ok ? cf.backward_error(Gm, 0.0, Eigen::VectorXd::Zero(cf.size())) : R_PosInf;
  return Rcpp::List::create(Rcpp::Named("maxdiff") = maxdiff, Rcpp::Named("valid") = ok,
                            Rcpp::Named("backward_error") = be,
                            Rcpp::Named("repairs") = (double)cf.repairs_since_factor());
}

// ---- contract_probes -----------------------------------------------------
template <typename Penalty>
Rcpp::List merit_probe(const Eigen::MatrixXd& A, const Eigen::VectorXd& b,
                      const Eigen::VectorXd& x, const Eigen::VectorXd& y,
                      double lambda, double sigma, const Penalty& pen) {
  Eigen::VectorXd v=x-sigma*A.transpose()*y;
  Eigen::VectorXd z=pen.prox(v,sigma*lambda,sigma);
  const double base=0.5*y.squaredNorm()+b.dot(y);
  return Rcpp::List::create(
      Rcpp::Named("value")=base+sparsenal::proximal_merit_term(x,v,z,lambda,sigma,pen),
      Rcpp::Named("legacy_value")=base+(z.squaredNorm()-x.squaredNorm())/(2.0*sigma),
      Rcpp::Named("gradient")=Eigen::VectorXd(y+b-A*z),
      Rcpp::Named("prox")=z);
}

// Isolation hooks exercise the SAME helper used by both native line searches.
// [[Rcpp::export(.proximal_merit_check)]]
Rcpp::List proximal_merit_check(Eigen::MatrixXd A, Eigen::VectorXd b,
    Eigen::VectorXd x, Eigen::VectorXd y, int penalty, double lambda,
    double sigma, double gamma=3.0, double tau=0.5,
    double lambda0=5.0, double lambda1=1.0, double theta=0.3) {
  if (!(sigma>0.0) || A.cols()!=x.size() || A.rows()!=y.size() || b.size()!=y.size())
    Rcpp::stop("Invalid merit probe dimensions or sigma");
  switch (penalty) {
    case 0: return merit_probe(A,b,x,y,lambda,sigma,sparsenal::LassoPenalty{});
    case 1: return merit_probe(A,b,x,y,lambda,sigma,sparsenal::MCPPenalty{gamma});
    case 2: return merit_probe(A,b,x,y,lambda,sigma,sparsenal::SSLPenalty{lambda0,lambda1,theta});
    case 3: case 4: case 5:
      return merit_probe(A,b,x,y,lambda,sigma,sparsenal::TwinPenalty{penalty-3,tau});
    default: Rcpp::stop("Unknown merit probe penalty");
  }
}

// [[Rcpp::export(.ssl_theta_check)]]
Rcpp::List ssl_theta_check(Eigen::VectorXd beta, double lambda0,
                          double lambda1, double initial) {
  if (!(lambda0>=lambda1 && lambda1>0.0 && initial>0.0 && initial<1.0) || !beta.allFinite())
    Rcpp::stop("Invalid conditional theta probe inputs");
  sparsenal::DiagnosticSession diagnostics(1);
  sparsenal::DiagnosticPoint point(0);
  const double theta=sparsenal::ssl_conditional_theta(beta,lambda0,lambda1,initial);
  sparsenal::SSLPenalty pen{lambda0,lambda1,theta};
  double posterior=0.0;
  for (int j=0; j<beta.size(); ++j) posterior+=pen.pstar(beta(j));
  return Rcpp::List::create(Rcpp::Named("theta")=theta,
      Rcpp::Named("residual")=std::abs(theta-(1.0+posterior)/(beta.size()+2.0)),
      Rcpp::Named("objective")=pen.value(beta,0.0)-std::log(theta)-std::log1p(-theta),
      Rcpp::Named("diagnostics")=diagnostics.to_R(1));
}

// [[Rcpp::export(.ssl_stationarity_check)]]
Rcpp::List ssl_stationarity_check(Eigen::VectorXd beta, Eigen::VectorXd grad,
    double lambda0, double lambda1, double theta, double pen_scale,
    double sigma_max=1.0) {
  if (beta.size()!=grad.size() || !beta.allFinite() || !grad.allFinite() ||
      !(lambda0>=lambda1 && lambda1>0 && theta>0 && theta<1 &&
        pen_scale>0 && sigma_max>0)) Rcpp::stop("Invalid SSL stationarity probe inputs");
  sparsenal::SSLPenalty pen{lambda0,lambda1,theta,pen_scale};
  return Rcpp::List::create(
      Rcpp::Named("map")=pen.stationarity_map(beta,grad),
      Rcpp::Named("unit_global_map")=Eigen::VectorXd(beta-pen.prox(beta-grad,0,1)),
      Rcpp::Named("sigma_cap")=pen.prox_sigma_limit(sigma_max));
}

// Exercise the Gram solver, including its stopping test and sigma carry guard.
// [[Rcpp::export(.ssl_gram_check)]]
Rcpp::List ssl_gram_check(Eigen::MatrixXd G, Eigen::VectorXd Atb, double bb,
    double lambda0, double lambda1, double theta, double pen_scale,
    double sigma=1.0, double sigma_max=1.0) {
  if (G.rows()!=G.cols() || G.cols()!=Atb.size() || !G.allFinite() ||
      !Atb.allFinite() || !(bb>=0 && lambda0>=lambda1 && lambda1>0 &&
        theta>0 && theta<1 && pen_scale>0 && sigma>0 && sigma_max>0))
    Rcpp::stop("Invalid SSL Gram probe inputs");
  sparsenal::SSLPenalty pen{lambda0,lambda1,theta,pen_scale};
  const auto r=sparsenal::ssnal_solve_one_gram(G,Atb,bb,0.0,
      Eigen::VectorXd::Zero(G.cols()),sigma,1e-9,5000,50,1.5,sigma_max,pen);
  return Rcpp::List::create(Rcpp::Named("beta")=r.x,
      Rcpp::Named("kkt")=r.kkt,Rcpp::Named("converged")=r.converged,
      Rcpp::Named("sigma")=r.sigma,Rcpp::Named("iter")=r.iter);
}

// ---- face_probe ----------------------------------------------------------
// Test entry of the active-set solver (inst/include/face_solver.h).

// Successive solutions of 1/2 ||b - A x||^2 + sum_j lambda gamma coord_j |x_j| +
// lambda ||D x||_1, each started from the last one (the first from `start`),
// with one cache. D has zero rows for the lasso. gram = TRUE uses A'A only.
// [[Rcpp::export(.face_solve_probe)]]
Rcpp::List face_solve_probe(const Eigen::MatrixXd& A, const Eigen::VectorXd& b,
                            const Eigen::SparseMatrix<double>& D, const Eigen::VectorXd& lambda,
                            double gamma, const Eigen::VectorXd& coord, bool gram,
                            const Eigen::VectorXd& start, int max_systems = 1000) {
  using namespace sparsenal;
  const int p = A.cols(), m = D.rows(), nl = lambda.size();
  if (D.cols() != p || coord.size() != p || start.size() != p || b.size() != A.rows())
    Rcpp::stop("Dimensions do not agree.");
  GraphRows edges;
  if (m) {
    edges.init(D);
    if (!edges.valid) Rcpp::stop("D must have difference rows.");
  }
  const VectorXd atb = A.transpose() * b;
  const MatrixXd G = gram ? design_gram(A) : MatrixXd();
  const FaceDesign<DenseDesignMap> design(design_view(A), b);
  const FaceGram cross(G, atb);
  FaceRows rows;
  rows.p = p;
  if (m) rows.edges = &edges;
  FaceCache cache;
  FaceOptions opt;
  opt.max_systems = max_systems;
  MatrixXd X(p, nl), Z = MatrixXd::Zero(p + m, nl);
  Rcpp::LogicalVector ok(nl);
  Rcpp::IntegerVector systems(nl), singles(nl);
  VectorXd x = start;
  for (int k = 0; k < nl; ++k) {
    rows.coord = lambda(k) * gamma * coord;
    rows.edge = lambda(k);
    opt.zero = m ? 1e-9 * (1.0 + x.cwiseAbs().maxCoeff()) : 0.0;
    FaceResult r;
    ok[k] = gram ? face_solve(cross, rows, cache, x, opt, r) : face_solve(design, rows, cache, x, opt, r);
    systems[k] = r.systems;
    singles[k] = r.singles;
    if (ok[k]) { x = r.x; Z.col(k) = r.z; }
    X.col(k) = x;
  }
  return Rcpp::List::create(Rcpp::Named("x") = X, Rcpp::Named("z") = Z, Rcpp::Named("solved") = ok,
                            Rcpp::Named("systems") = systems, Rcpp::Named("singles") = singles,
                            Rcpp::Named("factors_built") = (double)cache.built,
                            Rcpp::Named("factors_repaired") = (double)cache.repaired);
}

// ---- twin_test -----------------------------------------------------------
// Isolation probe for TwinPenalty (NOT wired into any solver path). Returns the
// full-length prox (including the zeros it sets where 0 is the global argmin) and
// the full-length prox-Jacobian diagonal (jac_active scattered back, 0 on
// inactive coords). The TWIN prox depends on (variant, tau, t) only -- the policy
// `sigma` argument is unused (t already folds in sigma via t = sigma*lambda) -- so
// no sigma is taken here. Mirrors the probes for the MCP and SSL below.
// [[Rcpp::export(.twin_prox_check)]]
Rcpp::List twin_prox_check(const Eigen::Map<Eigen::VectorXd> arg,
                           int variant, double tau, double t) {
  using sparsenal::TwinPenalty;
  TwinPenalty pen{variant, tau};
  const int p = arg.size();
  Eigen::VectorXd prox = pen.prox(arg, t, /*sigma=*/1.0);
  Eigen::Array<bool, Eigen::Dynamic, 1> act = pen.active(arg, t);
  Eigen::VectorXd ja = pen.jac_active(arg, act, t, /*sigma=*/1.0);
  Eigen::VectorXd jac = Eigen::VectorXd::Zero(p);
  for (int i = 0, c = 0; i < p; ++i) if (act(i)) jac(i) = ja(c++);
  return Rcpp::List::create(Rcpp::Named("prox") = prox,
                            Rcpp::Named("jac") = jac);
}

// TRUE when the zero model is coordinate-wise optimal for every column at the
// curvature-consistent TWIN certificate: prox(z_j / d_j, lambda / d_j) == 0.
// [[Rcpp::export]]
bool twin_all_zero_cpp(const Eigen::Map<Eigen::VectorXd> z, const Eigen::Map<Eigen::VectorXd> d,
                       int variant, double tau, double lam) {
  sparsenal::TwinPenalty pen{variant, tau, 1e-3};
  for (int j = 0; j < z.size(); ++j) {
    const double dj = d(j) > 0.0 ? d(j) : 1.0;
    if (pen.prox_scalar(z(j) / dj, lam / dj) != 0.0) return false;
  }
  return true;
}

// Set the process-wide (h, w) shape read by TWIN variant 3 (see
// twin_shape_state() in penalty_twin.h); returns the previous setting so the
// caller can restore it. Internal test hook; variant 3 is not user-facing.
// [[Rcpp::export(.twin_set_shape)]]
Rcpp::NumericVector twin_set_shape(double h, double w) {
  sparsenal::TwinShape& s = sparsenal::twin_shape_state();
  Rcpp::NumericVector old = Rcpp::NumericVector::create(s.h, s.w);
  s.h = h; s.w = w;
  return old;
}

// ---- mcp_test ------------------------------------------------------------
// Isolation probe for MCPPenalty: returns the full-length prox (including the
// zeros it sets on |arg| <= t) and the full-length prox-Jacobian diagonal
// (jac_active scattered back, 0 on inactive coords). lambda is accepted for
// signature parity / clarity but the prox is fully determined by (t, sigma).
// [[Rcpp::export(.mcp_prox_check)]]
Rcpp::List mcp_prox_check(const Eigen::Map<Eigen::VectorXd> arg,
                          double t, double sigma, double gamma, double lambda) {
  (void)lambda;
  using sparsenal::MCPPenalty;
  MCPPenalty pen{gamma};
  const int p = arg.size();
  Eigen::VectorXd prox = pen.prox(arg, t, sigma);
  Eigen::Array<bool, Eigen::Dynamic, 1> act = pen.active(arg, t);
  Eigen::VectorXd ja = pen.jac_active(arg, act, t, sigma);
  Eigen::VectorXd jac = Eigen::VectorXd::Zero(p);
  for (int i = 0, c = 0; i < p; ++i) if (act(i)) jac(i) = ja(c++);
  return Rcpp::List::create(Rcpp::Named("prox") = prox,
                            Rcpp::Named("jac") = jac);
}

// ---- sgl_test ------------------------------------------------------------
// [[Rcpp::export(.sgl_prox_check)]]
Eigen::VectorXd sgl_prox_check(const Eigen::VectorXd& u, const Eigen::VectorXi& gid,
                               const Eigen::VectorXd& w, double lam1, double lam2){
  return sparsenal::sgl_prox(u, gid, w, lam1, lam2);
}
// [[Rcpp::export(.sgl_value_check)]]
double sgl_value_check(const Eigen::VectorXd& x, const Eigen::VectorXi& gid,
                       const Eigen::VectorXd& w, double lam1, double lam2){
  return sparsenal::sgl_value(x, gid, w, lam1, lam2);
}
// Per-group generalized-Jacobian block Sigma_g for the L2-ball projection
// Pi(v) = v * min(1, lam2*wg/||v||) at the post-L1 vector vg (paper_3 eq 12).
// [[Rcpp::export(.sgl_jacobian_check)]]
Eigen::MatrixXd sgl_jacobian_check(const Eigen::VectorXd& vg, double wg,
                                   double lam2){
  return sparsenal::sgl_group_jacobian(vg, wg, lam2);
}

// ---- ssl_test ------------------------------------------------------------
// Isolation probe for SSLPenalty (NOT wired into any solver path). Returns the
// full-length prox (including the zeros it sets on |arg| <= Delta) and the
// full-length prox-Jacobian diagonal (jac_active scattered back, 0 on inactive
// coords). The SSL prox depends on (lambda0, lambda1, theta, sigma) only -- the
// `t` argument of the policy prox is ignored by convention -- so no `t`/`lambda`
// is taken here. Mirrors the probe for the MCP.
// [[Rcpp::export(.ssl_prox_check)]]
Rcpp::List ssl_prox_check(const Eigen::Map<Eigen::VectorXd> arg,
                          double lambda0, double lambda1, double theta,
                          double sigma) {
  using sparsenal::SSLPenalty;
  SSLPenalty pen{lambda0, lambda1, theta};
  const int p = arg.size();
  Eigen::VectorXd prox = pen.prox(arg, /*t=*/sigma, sigma);
  // Match the solver: SSL ignores lambda, so t=0 and sigma is explicit.
  Eigen::Array<bool, Eigen::Dynamic, 1> act = pen.active(arg, /*t=*/0.0, sigma);
  Eigen::VectorXd ja = pen.jac_active(arg, act, /*t=*/sigma, sigma);
  Eigen::VectorXd jac = Eigen::VectorXd::Zero(p);
  for (int i = 0, c = 0; i < p; ++i) if (act(i)) jac(i) = ja(c++);
  return Rcpp::List::create(Rcpp::Named("prox") = prox,
                            Rcpp::Named("jac") = jac);
}

// ---- freeset_test --------------------------------------------------------
// [[Rcpp::export(.freeset_solve_check)]]
Eigen::VectorXd freeset_solve_check(int mode, double cval,
    Rcpp::Nullable<Rcpp::S4> H0, const Eigen::Map<Eigen::SparseMatrix<double>> Cf,
    const Eigen::Map<Eigen::VectorXd> gf, double eps) {
  Eigen::SparseMatrix<double> H0s;
  const Eigen::SparseMatrix<double>* H0p = nullptr;
  if (H0.isNotNull()) {
    H0s = Rcpp::as<Eigen::Map<Eigen::SparseMatrix<double>>>(H0.get());
    H0p = &H0s;
  }
  Eigen::SparseMatrix<double> Cfs = Cf;
  return sparsenal::sparse_freeset_solve(mode, cval, H0p, Cfs, gf, eps);
}

// Test hook for the polish's reduced normal-equation solve: which branch the
// rank test takes for G, the extreme LDLT pivots of the equilibrated G, the
// rank, and the solution.
// [[Rcpp::export(.polish_normal_solve_check)]]
Rcpp::List polish_normal_solve_check(const Eigen::Map<Eigen::MatrixXd> G,
                                     const Eigen::Map<Eigen::VectorXd> h) {
  Eigen::VectorXd c;
  sparsenal::PolishReducedSolve info;
  const bool ok = sparsenal::polish_normal_solve(Eigen::MatrixXd(G), Eigen::VectorXd(h), c, &info);
  return Rcpp::List::create(Rcpp::Named("ok") = ok, Rcpp::Named("singular") = info.singular,
      Rcpp::Named("min_pivot") = info.min_pivot, Rcpp::Named("max_pivot") = info.max_pivot,
      Rcpp::Named("rank") = info.rank, Rcpp::Named("min_eig") = info.min_eig,
      Rcpp::Named("max_eig") = info.max_eig, Rcpp::Named("c") = c);
}

// ---- null_basis_test -----------------------------------------------------
// [[Rcpp::export(.null_basis_check)]]
Eigen::SparseMatrix<double> null_basis_check(const Eigen::SparseMatrix<double>& M,
                                             std::string force = "auto") {
  int mode = (force == "structured") ? 1 : (force == "general") ? 2 : (force == "trend") ? 3 : 0;
  return sparsenal::null_basis(M, mode);
}

// [[Rcpp::export(.genlasso_reduce_check)]]
Rcpp::List genlasso_reduce_check(const Eigen::MatrixXd& A,
                                 const Eigen::SparseMatrix<double>& D,
                                 std::vector<int> I) {
  auto r = sparsenal::genlasso_reduce(A, D, I);
  return Rcpp::List::create(Rcpp::_["N"] = r.N, Rcpp::_["AN"] = r.AN, Rcpp::_["DIN"] = r.DIN);
}

// ---- alloc_release_probe -------------------------------------------------
// Test probe for the allocator cache release (alloc_release.h).

// Allocates, touches and frees `mb` megabytes in blocks of distinct sizes
// (9 to 15 MB, above the macOS medium-block limit of 8 MB, so each goes
// through the allocator's large-block cache), then runs the release check
// once. A check runs first to set the gap's baseline. Returns the release count before
// and after, and the gap (resident size minus footprint, MB) before and after
// the check; the gaps are NA where the platform does not report them.
// [[Rcpp::export(.alloc_release_probe)]]
Rcpp::List alloc_release_probe(double mb) {
  using namespace sparsenal;
  release_allocator_cache();
  const long before = allocator_release_count().load();
  std::vector<void*> blocks;
  double done = 0.0;
  for (int i = 0; done < mb; ++i) {
    const std::size_t bytes = (std::size_t)(1 << 20) * (9 + i % 7) + 4096 * (std::size_t)i;
    void* b = std::malloc(bytes);
    if (!b) break;
    std::memset(b, 1, bytes);
    blocks.push_back(b);
    done += bytes / 1048576.0;
  }
  for (void* b : blocks) std::free(b);
  const long long g0 = alloc_os::cached_excess_bytes();
  release_allocator_cache();
  const long long g1 = alloc_os::cached_excess_bytes();
  const long after = allocator_release_count().load();
  return Rcpp::List::create(
      Rcpp::Named("count_before") = (double)before,
      Rcpp::Named("count_after") = (double)after,
      Rcpp::Named("gap_before") = g0 < 0 ? NA_REAL : g0 / 1048576.0,
      Rcpp::Named("gap_after") = g1 < 0 ? NA_REAL : g1 / 1048576.0);
}

// The number of releases so far in this process.
// [[Rcpp::export(.alloc_release_count)]]
double alloc_release_count() {
  return (double)sparsenal::allocator_release_count().load();
}
