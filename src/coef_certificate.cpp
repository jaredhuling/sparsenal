// [[Rcpp::depends(RcppEigen)]]
// Objective-scale certificate (relative gap of the convex local model) and
// refinement for the sparse group lasso and the nonconvex coefficient
// penalties; see inst/include/coef_certificate.h for the bound and its
// derivation. Each function takes a solved path in the engine's scaled
// coordinates and returns it with `gap` (relative model gap per point),
// `polished`, and the refined coefficients, residuals and (SSL) theta.
#define SPARSENAL_DEFINE_COEF
#include "apple_products.h"
#include "sparsenal_types.h"
#include "sparse_design.h"
#include "coef_certificate.h"
#include "gaussian_group_bcd.h"
#include "penalty_mcp.h"
#include "penalty_ssl.h"
#include "glm_solve.h"
#include "score_history.h"
#include <Rcpp.h>
#include <algorithm>
#include <cstdlib>
#include <string>

using namespace sparsenal;

namespace {

// Certificates of points from few columns of a dense design. A group of
// coefficients at zero (one coefficient for the penalties without groups)
// enters the gap only through the scaling of the dual point u, which is 1
// when the scores a_j'u of the group lie in the subdifferential of the penalty
// at zero. The gap is computed with the groups that are not at zero, and the
// others are checked with the bounds of score_history.h; those that the
// bounds do not settle have their scores computed, and join the columns when
// the scores are too large. The result is then the gap of the full problem.
class ReducedCertificate {
 public:
  ReducedCertificate(const Eigen::Map<Eigen::MatrixXd>& A_, const CoefPenaltySpec& S_)
      : A(A_), S(S_), in(S_.ngroups(), 0), W(A_.rows(), 0) {}
  static bool applies(int p) {
    const char* e = std::getenv("SSNAL_GLM_SCORE_BOUNDS");
    return p >= 256 && !(e && std::string(e) == "0");
  }
  // Both return false when the columns would be more than a third of the design.
  bool glm(const VectorXd& y, const VectorXd& pw, const VectorXd& off, int code, const fglm::FamilyParams& params,
           const VectorXd& x, double a0, double lam, double theta, CoefGlmGap& out) {
    return run(x, lam, theta, [&](const VectorXd& xw, VectorXd& u) {
      const CoefLocalModel M = coef_local_model(R, xw, lam, theta);
      out = coef_glm_model_gap(W, y, pw, off, code, params, R, M, xw, a0, coef_penalty_value(R, xw, lam, theta));
      u = out.u;
      return std::isfinite(out.relative) && u.allFinite();
    });
  }
  // rss = ||A x - b||^2.
  bool gaussian(const VectorXd& b, const VectorXd& x, double lam, double theta, CoefGap& out, double& rss) {
    return run(x, lam, theta, [&](const VectorXd& xw, VectorXd& u) {
      const CoefLocalModel M = coef_local_model(R, xw, lam, theta);
      const VectorXd r = W * xw - b, g = W.transpose() * r;
      rss = r.squaredNorm();
      const bool free = std::find(M.unpen.begin(), M.unpen.end(), 1) != M.unpen.end();
      if (free && Gram.cols() < W.cols()) {
        const int k = Gram.cols(), w = W.cols();
        MatrixXd G(w, w);
        G.topLeftCorner(k, k) = Gram;
        G.rightCols(w - k).noalias() = W.transpose() * W.rightCols(w - k);
        G.bottomLeftCorner(w - k, k) = G.topRightCorner(k, w - k).transpose();
        Gram.swap(G);
      }
      CoefGramCache cache(W);
      cache.colfn = [this](int j) { return VectorXd(Gram.col(j)); };
      out = coef_model_gap(W, xw, r, g, R, M, 0.5 * rss + coef_penalty_value(R, xw, lam, theta), free ? &cache : nullptr, &u);
      return std::isfinite(out.relative) && u.allFinite();
    });
  }

 private:
  const Eigen::Map<Eigen::MatrixXd>& A;
  const CoefPenaltySpec& S;
  CoefPenaltySpec R;               // the penalty on the columns used
  CoefRefitCache rcache;
  std::vector<int> cols, used;     // columns and groups used so far
  std::vector<char> in;
  MatrixXd W, Gram;
  ScoreHistory history; VectorXd norm;

  template <typename Gap>
  bool run(const VectorXd& x, double lam, double theta, const Gap& gap) {
    const int p = A.cols(), G = S.ngroups();
    const CoefLocalModel M = coef_local_model(S, x, lam, theta);
    const auto zero = [&](int g, const VectorXd& h) { return coef_group_theta(S.groups[g], h, M.c1, M.c2(g)) >= 1.0; };
    std::vector<int> add;
    for (int g = 0; g < G; ++g) if (!in[g]) {
      bool any = M.quad[g];
      for (int j : S.groups[g]) any = any || x(j) != 0.0 || M.unpen[j];
      if (any) add.push_back(g);
    }
    for (int round = 0; round < 10; ++round) {
      size_t k = cols.size();
      for (int g : add) k += S.groups[g].size();
      if (3 * k > (size_t)p) return false;
      admit(add);
      VectorXd xw(cols.size()), u;
      for (size_t i = 0; i < cols.size(); ++i) xw(i) = x(cols[i]);
      if (!gap(xw, u)) return false;
      add.clear();
      std::vector<int> open;
      size_t width = 0;
      if (!history.known.empty()) {
        VectorXd at; const double left = history.combine(u, at);
        at = at.cwiseAbs() + left * norm;
        for (int g = 0; g < G; ++g) if (!in[g] && !zero(g, at)) { open.push_back(g); width += S.groups[g].size(); }
      }
      if (history.known.empty() || width > (size_t)std::max(16, p / 6)) {
        if (!norm.size()) norm = A.colwise().norm().transpose();
        ScoreHistory::Known& k = history.add(u);
        k.g.noalias() = A.transpose() * u;
        for (int g = 0; g < G; ++g) if (!in[g] && !zero(g, k.g)) add.push_back(g);
      } else if (!open.empty()) {
        VectorXd h = VectorXd::Zero(p);
        for (int g : open) {
          for (int j : S.groups[g]) h(j) = A.col(j).dot(u);
          if (!zero(g, h)) add.push_back(g);
        }
      }
      if (add.empty()) return true;
    }
    return false;
  }
  void admit(const std::vector<int>& add) {
    if (add.empty() && R.rcache) return;
    int w = cols.size(), k = w;
    for (int g : add) k += S.groups[g].size();
    W.conservativeResize(A.rows(), k);
    for (int g : add) { in[g] = 1; used.push_back(g); for (int j : S.groups[g]) { W.col(w++) = A.col(j); cols.push_back(j); } }
    VectorXd pf, gw(used.size()); VectorXi gid(k);
    if (S.pf.size()) { pf.resize(k); for (int i = 0; i < k; ++i) pf(i) = S.pf(cols[i]); }
    int i = 0;
    for (size_t g = 0; g < used.size(); ++g) {
      if (S.gw.size()) gw(g) = S.gw(used[g]);
      for (size_t t = 0; t < S.groups[used[g]].size(); ++t) gid(i++) = g;
    }
    R = coef_spec_make(S.kind, k, gid, gw, pf);
    R.alpha = S.alpha; R.gamma = S.gamma; R.tau = S.tau; R.variant = S.variant; R.lambda1 = S.lambda1;
    R.ssl_scale = S.ssl_scale; R.ssl_adaptive = S.ssl_adaptive; R.rcache = &rcache;
  }
};

CoefPenaltySpec make_spec(int kind, int p, const Eigen::VectorXi& gid, const Eigen::VectorXd& gw,
    const Rcpp::Nullable<Rcpp::NumericVector>& pf, double alpha, double gamma, double tau,
    int variant, double lambda1, double ssl_scale, bool ssl_adaptive) {
  VectorXd pfv;
  if (pf.isNotNull()) {
    Rcpp::NumericVector v(pf);
    pfv = Eigen::Map<Eigen::VectorXd>(v.begin(), v.size());
    if (pfv.size() != p) Rcpp::stop("coef_certify: penalty factor length does not match.");
  }
  const bool grouped = kind == COEF_SGL || kind == COEF_GROUPMCP || kind == COEF_GROUPTWIN;
  if (grouped && (gid.size() != p || gid.minCoeff() < 0 || gid.maxCoeff() >= gw.size()))
    Rcpp::stop("coef_certify: invalid groups.");
  CoefPenaltySpec S = coef_spec_make(kind, p, gid, gw, pfv);
  S.alpha = alpha; S.gamma = gamma; S.tau = tau; S.variant = variant; S.lambda1 = lambda1;
  S.ssl_scale = ssl_scale; S.ssl_adaptive = ssl_adaptive;
  return S;
}

VectorXd theta_vector(const Rcpp::Nullable<Rcpp::NumericVector>& theta, int nl) {
  VectorXd th = VectorXd::Constant(nl, std::numeric_limits<double>::quiet_NaN());
  if (theta.isNotNull()) {
    Rcpp::NumericVector v(theta);
    if (v.size() != nl) Rcpp::stop("coef_certify: theta must have one value per lambda.");
    for (int j = 0; j < nl; ++j) th(j) = v[j];
  }
  return th;
}

// The route's own stationarity residual for a Gaussian point (as reported by
// the engines; used for points the refinement replaced).
template <typename Design>
CoefKkt gaussian_kkt(const Design& A, const VectorXd& b, const CoefPenaltySpec& S, double lam,
                     double Atb_scale, const std::vector<GroupBlock>* blocks) {
  switch (S.kind) {
  case COEF_SGL:
    return [&A, &b, &S, lam, Atb_scale](const VectorXd& x, double) {
      const VectorXd r = A * x - b;
      const VectorXd g = A.transpose() * r;
      const VectorXd fp = sgl_prox(x - g, S.gid, S.gw, S.alpha * lam, (1.0 - S.alpha) * lam);
      return (x - fp).cwiseAbs().maxCoeff() / (1.0 + x.cwiseAbs().maxCoeff() + Atb_scale);
    };
  case COEF_MCP:
    return [&A, &b, &S, lam](const VectorXd& x, double) {
      MCPPenalty pen{S.gamma}; pen.pf = S.pf;
      return pen.kkt_residual(x, A, b, lam);
    };
  case COEF_SSL:
    return [&A, &b, &S, lam](const VectorXd& x, double th) {
      SSLPenalty pen{lam, S.lambda1, th, S.ssl_scale}; pen.pf = S.pf;
      return pen.kkt_residual(x, A, b, lam);
    };
  case COEF_TWIN:
    return [&A, &b, &S, lam](const VectorXd& x, double) {
      TwinPenalty pen{S.variant, S.tau}; pen.pf = S.pf;
      return pen.kkt_residual(x, A, b, lam);
    };
  case COEF_GROUPMCP:
  case COEF_GROUPTWIN:
    return [&A, &b, &S, lam, blocks](const VectorXd& x, double) {
      const VectorXd r = A * x - b;
      const VectorXd g = A.transpose() * r;
      if (S.kind == COEF_GROUPMCP) {
        GroupMcpRule rule; rule.gamma = S.gamma;
        return rule.certificate(x, g, S.gid, S.gw, lam, S.groups, r.norm(), 0.0, *blocks);
      }
      GroupTwinRule rule; rule.pen = TwinPenalty{S.variant, S.tau};
      return rule.certificate(x, g, S.gid, S.gw, lam, S.groups, r.norm(), 0.0, *blocks);
    };
  }
  Rcpp::stop("coef_certify: unknown penalty kind.");
}

template <typename Design>
Rcpp::List coef_certify_gaussian_impl(const Design& A, const VectorXd& b, const VectorXd& lambda,
    Eigen::MatrixXd beta, VectorXd kkt, const CoefPenaltySpec& S, VectorXd theta, double tol,
    bool polish, const std::vector<GroupBlock>* blocks, const CoefGramData* gd = nullptr) {
  [[maybe_unused]] KernelProfileSession profile;
  const int nl = lambda.size(), p = A.cols();
  if (beta.cols() != nl || kkt.size() != nl || beta.rows() != p || b.size() != A.rows())
    Rcpp::stop("coef_certify: path dimensions do not match.");
  const double Atb_scale = (gd && gd->Atb) ? gd->Atb->cwiseAbs().maxCoeff()
                                          : VectorXd(A.transpose() * b).cwiseAbs().maxCoeff();
  // Columns of A'A, formed on demand (n p each) for the coordinates that a
  // point leaves unpenalized and kept along the path, serve the projections
  // off those columns when n >= p (n |U|^2 per point otherwise); with the
  // engine's Gram they are read from it.
  coef_basis_factorizations() = 0; coef_projections() = 0;
  CoefGramCache gcache(A);
  if (gd && gd->G) { const MatrixXd* G = gd->G; gcache.colfn = [G](int j) { return VectorXd(G->col(j)); }; }
  CoefGramCache* gp = A.rows() >= p ? &gcache : nullptr;
  VectorXd gap(nl), rss(nl);
  Rcpp::LogicalVector polished(nl);
  double Lip = -1.0;
  // Residuals and gradients of a few points at a time: one matrix product
  // reads a wide design faster than a product for each point.
  constexpr bool dense = !std::is_same<Design, SparseAffineDesign>::value;
  const int batch = dense && !(gd && gd->G) ? 32 : 0;
  MatrixXd Rb, Gb;
  for (int j = 0; j < nl; ++j) {
    if constexpr (dense) if (batch && j % batch == 0) {
      const int m = std::min(batch, nl - j);
      Rb.resize(A.rows(), m);
      for (int c = 0; c < m; ++c) Rb.col(c) = support_times(A, VectorXd(beta.col(j + c))) - b;
      Gb.noalias() = A.transpose() * Rb;
    }
    // Each point's refinement allocates working matrices; the point's end
    // checks the allocator cache (alloc_release.h).
    AllocatorReleaseOnExit release_point;
    if (j % 10 == 0) Rcpp::checkUserInterrupt();
    VectorXd xj = beta.col(j);
    double th = theta(j);
    const double lam = lambda(j);
    const CoefKkt kf = gaussian_kkt(A, b, S, lam, Atb_scale, blocks);
    double L = Lip;   // ||A||^2, estimated on the first refinement and kept
    VectorXd rj, gj;
    if (batch) { rj = Rb.col(j % batch); gj = Gb.col(j % batch); }
    const CoefPointResult c = coef_certify_point(A, b, S, lam, tol, kkt(j), xj, th, kf,
                                                 polish, L, (gd && gd->G) ? &gcache : gp, gd,
                                                 batch ? &rj : nullptr, batch ? &gj : nullptr);
    if (L > 0.0) Lip = L;
    gap(j) = c.relative_gap; polished[j] = c.polished;
    if (c.polished) { beta.col(j) = xj; kkt(j) = c.kkt; theta(j) = th; }
    // n ||A x - b||^2 at the returned point, formed from the coefficients (the
    // engines' running residuals can drift from it on ill-conditioned designs)
    rss(j) = A.rows() * c.rss;
  }
  return Rcpp::List::create(Rcpp::Named("beta") = beta, Rcpp::Named("kkt") = kkt,
      Rcpp::Named("gap") = gap, Rcpp::Named("polished") = polished,
      Rcpp::Named("theta") = theta, Rcpp::Named("rss") = rss,
      // projections that needed the basis fallback (coef_project_off), for tests
      Rcpp::Named("basis_factorizations") = (double)coef_basis_factorizations(),
      Rcpp::Named("projections") = (double)coef_projections(),
      // G_UU factor carried along the path: repaired points, fresh factors,
      // retries with a fresh factor, coordinates dropped and appended
      Rcpp::Named("uu_factor") = (gd && gd->uu) ? Rcpp::NumericVector::create(
          Rcpp::Named("updates") = gd->uu->updates, Rcpp::Named("fresh") = gd->uu->refactors,
          Rcpp::Named("retries") = gd->uu->retries, Rcpp::Named("deletions") = gd->uu->deletions,
          Rcpp::Named("insertions") = gd->uu->insertions) : Rcpp::NumericVector());
}

}  // namespace

// [[Rcpp::export]]
Rcpp::List coef_certify_gaussian_cpp(const Eigen::Map<Eigen::MatrixXd> A, Eigen::VectorXd b,
    Eigen::VectorXd lambda, Eigen::MatrixXd beta, Eigen::VectorXd kkt, int kind,
    Eigen::VectorXi group_id, Eigen::VectorXd group_weights,
    Rcpp::Nullable<Rcpp::NumericVector> pf = R_NilValue, double alpha = 0.0,
    double gamma = 3.0, double tau = 0.15, int variant = 1, double lambda1 = 1.0,
    Rcpp::Nullable<Rcpp::NumericVector> theta = R_NilValue, double ssl_scale = 1.0,
    bool ssl_adaptive = false, double tol = 1e-6, bool polish = true,
    Rcpp::Nullable<Rcpp::NumericMatrix> gram = R_NilValue,
    Rcpp::Nullable<Rcpp::NumericVector> Atb = R_NilValue, double bb = 0.0) {
  const CoefPenaltySpec S = make_spec(kind, A.cols(), group_id, group_weights, pf, alpha,
                                      gamma, tau, variant, lambda1, ssl_scale, ssl_adaptive);
  // The engine's Gram matrix, A'b and ||b||^2 when it formed them.
  MatrixXd Gm; VectorXd Atbv; CoefGramData gd; CoefUUCache uu;
  if (gram.isNotNull() && Atb.isNotNull()) {
    Rcpp::NumericMatrix gmat(gram); Rcpp::NumericVector av(Atb);
    if (gmat.nrow() == A.cols() && gmat.ncol() == A.cols() && av.size() == A.cols()) {
      Gm = Eigen::Map<Eigen::MatrixXd>(gmat.begin(), gmat.nrow(), gmat.ncol());
      Atbv = Eigen::Map<Eigen::VectorXd>(av.begin(), av.size());
      gd.G = &Gm; gd.Atb = &Atbv; gd.bb = bb; gd.uu = &uu;
    }
  }
  const int nl = lambda.size();
  VectorXd th = theta_vector(theta, nl);
  const auto full = [&](const VectorXd& l, const MatrixXd& be, const VectorXd& k, const VectorXd& t) {
    std::vector<GroupBlock> blocks;
    if (kind == COEF_GROUPMCP || kind == COEF_GROUPTWIN) {
      for (int j = 1; j < group_id.size(); ++j)
        if (group_id(j) < group_id(j - 1)) Rcpp::stop("coef_certify: groups must be contiguous.");
      blocks = make_group_blocks(A, group_id, group_weights.size());
    }
    return coef_certify_gaussian_impl(A, b, l, be, k, S, t, tol, polish, &blocks, gd.G ? &gd : nullptr);
  };
  if (gd.G || !ReducedCertificate::applies(A.cols()) || beta.cols() != nl || beta.rows() != A.cols() ||
      kkt.size() != nl || b.size() != A.rows()) return full(lambda, beta, kkt, th);
  // Points that pass here are done; the others get the full certificate and
  // its refinement. TWIN points are refined above 0.01 tol (coef_certify_point).
  ReducedCertificate reduced(A, S);
  const double enough = polish && (kind == COEF_TWIN || kind == COEF_GROUPTWIN) ? 1e-2 * tol : tol;
  VectorXd gap(nl), rss(nl);
  Rcpp::LogicalVector polished(nl);
  std::vector<int> rest;
  bool on = true;
  for (int j = 0; j < nl; ++j) {
    if (j % 10 == 0) Rcpp::checkUserInterrupt();
    CoefGap g; double r2 = 0.0;
    if (on && kkt(j) <= tol) on = reduced.gaussian(b, beta.col(j), lambda(j), th(j), g, r2);
    if (!on || !(kkt(j) <= tol) || !(g.relative <= enough)) { rest.push_back(j); on = on || std::isinf(g.relative); continue; }
    gap(j) = g.relative; rss(j) = A.rows() * r2;
  }
  if ((int)rest.size() == nl) return full(lambda, beta, kkt, th);
  Rcpp::List out = Rcpp::List::create(Rcpp::Named("basis_factorizations") = 0.0, Rcpp::Named("projections") = 0.0,
                                      Rcpp::Named("uu_factor") = Rcpp::NumericVector());
  if (!rest.empty()) {
    const int m = rest.size();
    MatrixXd br(beta.rows(), m); VectorXd l(m), k(m), t(m);
    for (int i = 0; i < m; ++i) { const int j = rest[i]; br.col(i) = beta.col(j); l(i) = lambda(j); k(i) = kkt(j); t(i) = th(j); }
    out = full(l, br, k, t);
    const auto take = [&](const char* name, VectorXd& to) { const Rcpp::NumericVector v = out[name]; for (int i = 0; i < m; ++i) to(rest[i]) = v[i]; };
    take("kkt", kkt); take("gap", gap); take("theta", th); take("rss", rss);
    const Rcpp::NumericMatrix be = out["beta"]; const Rcpp::LogicalVector pol = out["polished"];
    for (int i = 0; i < m; ++i) {
      for (int c = 0; c < beta.rows(); ++c) beta(c, rest[i]) = be(c, i);
      polished[rest[i]] = pol[i];
    }
  }
  return Rcpp::List::create(Rcpp::Named("beta") = beta, Rcpp::Named("kkt") = kkt, Rcpp::Named("gap") = gap,
      Rcpp::Named("polished") = polished, Rcpp::Named("theta") = th, Rcpp::Named("rss") = rss,
      Rcpp::Named("basis_factorizations") = out["basis_factorizations"], Rcpp::Named("projections") = out["projections"],
      Rcpp::Named("uu_factor") = out["uu_factor"]);
}

// [[Rcpp::export]]
Rcpp::List sparse_coef_certify_gaussian_cpp(Eigen::Map<Eigen::SparseMatrix<double>> X,
    Eigen::VectorXd center, Eigen::VectorXd scale, Eigen::VectorXd b,
    Eigen::VectorXd lambda, Eigen::MatrixXd beta, Eigen::VectorXd kkt, int kind,
    Eigen::VectorXi group_id, Eigen::VectorXd group_weights,
    Rcpp::Nullable<Rcpp::NumericVector> pf = R_NilValue, double alpha = 0.0,
    double gamma = 3.0, double tau = 0.15, int variant = 1, double lambda1 = 1.0,
    Rcpp::Nullable<Rcpp::NumericVector> theta = R_NilValue, double ssl_scale = 1.0,
    bool ssl_adaptive = false, double tol = 1e-6, bool polish = true,
    Rcpp::Nullable<Rcpp::NumericVector> row_scale = R_NilValue) {
  if (center.size() != X.cols() || scale.size() != X.cols() || !center.allFinite() ||
      !scale.allFinite() || (scale.array() <= 0).any())
    Rcpp::stop("Invalid sparse design center or scale.");
  if (kind == COEF_GROUPMCP || kind == COEF_GROUPTWIN)
    Rcpp::stop("coef_certify: group MCP and group TWIN need a dense design.");
  const SparseAffineDesign A(X, center, scale, gaussian_row_scale(X.rows(), row_scale));
  const CoefPenaltySpec S = make_spec(kind, X.cols(), group_id, group_weights, pf, alpha,
                                      gamma, tau, variant, lambda1, ssl_scale, ssl_adaptive);
  return coef_certify_gaussian_impl(A, b, lambda, beta, kkt, S, theta_vector(theta, lambda.size()),
                                    tol, polish, nullptr);
}

namespace {

// GLM stationarity residuals as reported by the GLM routes.
template <typename Design>
CoefGlmKkt glm_kkt(const Design& A, const VectorXd& y, const VectorXd& pw, const VectorXd& off,
                   int code, const fglm::FamilyParams& params, const CoefPenaltySpec& S, double lam) {
  const int n = A.rows(), p = A.cols();
  switch (S.kind) {
  case COEF_SGL:
    // glm_sgl_solve.h honest_kkt (without a column map; overlapping groups
    // reach this function with their latent design materialized).
    return [&A, &y, &pw, &off, code, &params, &S, lam, n, p](const VectorXd& x, double a0v, double) {
      const double sqrt_n = std::sqrt((double)n);
      VectorXd e = a0v * VectorXd::Ones(n) + A * x + off;
      Eigen::ArrayXd ea = e.array(), ma(n), mea(n), va(n);
      if (!fglm::valideta(code, params, ea)) return std::numeric_limits<double>::infinity();
      fglm::linkinv(code, params, ea, ma);
      fglm::mu_eta(code, params, ea, mea);
      fglm::variance(code, params, ma, va);
      Eigen::ArrayXd ya = y.array(), pwa = pw.array(), swa(n);
      if (!fglm::stable_weights(code, params, ma, mea, pwa, swa))
        swa = (pwa * mea.square() / va).sqrt();
      const VectorXd sw_l = swa.matrix();
      const VectorXd wl = sw_l.cwiseProduct(sw_l);
      const double sw_sum = wl.sum();
      const VectorXd abarl = design_weighted_mean(A, wl, sw_sum);
      const VectorXd s = sw_l / sqrt_n;
      typename WeightedDesign<Design>::type Atill(n, p);
      design_reweight(Atill, A, s, abarl);
      const VectorXd mu = ma.matrix();
      const VectorXd zl = (e - off) + (y - mu).cwiseQuotient(mea.matrix());
      const double zbarl = wl.dot(zl) / sw_sum;
      const VectorXd btill = s.cwiseProduct((zl.array() - zbarl).matrix().eval());
      const VectorXd score = (pwa * (ma - ya) * mea / va).matrix();
      const VectorXd g = A.transpose() * score / (double)n;
      const VectorXd fp = sgl_prox(x - g, S.gid, S.gw, S.alpha * lam, (1.0 - S.alpha) * lam);
      const double kkt_abs = std::max((x - fp).cwiseAbs().maxCoeff(), std::abs(score.sum()) / n);
      const double scale = 1.0 + x.cwiseAbs().maxCoeff() +
                           VectorXd(Atill.transpose() * btill).cwiseAbs().maxCoeff();
      return kkt_abs / scale;
    };
  case COEF_MCP:
    return [&A, &y, &pw, &off, code, &params, &S, lam](const VectorXd& x, double a0v, double) {
      MCPPenalty pen{S.gamma}; pen.pf = S.pf;
      return glm_original_kkt(A, y, pw, off, code, params, lam, x, a0v, pen);
    };
  case COEF_SSL:
    return [&A, &y, &pw, &off, code, &params, &S, lam](const VectorXd& x, double a0v, double th) {
      SSLPenalty pen{lam, S.lambda1, th, S.ssl_scale}; pen.pf = S.pf;
      return glm_original_kkt(A, y, pw, off, code, params, lam, x, a0v, pen);
    };
  case COEF_TWIN:
    return [&A, &y, &pw, &off, code, &params, &S, lam](const VectorXd& x, double a0v, double) {
      TwinPenalty pen{S.variant, S.tau}; pen.pf = S.pf;
      return glm_original_kkt(A, y, pw, off, code, params, lam, x, a0v, pen);
    };
  case COEF_GROUPMCP:
    // glm_group_mcp.h certificate.
    return [&A, &y, &pw, &off, code, &params, &S, lam, n](const VectorXd& x, double a0v, double) {
      VectorXd e = a0v * VectorXd::Ones(n) + A * x + off;
      Eigen::ArrayXd ea = e.array(), mu(n), me(n), va(n);
      if (!fglm::valideta(code, params, ea)) return std::numeric_limits<double>::infinity();
      fglm::linkinv(code, params, ea, mu);
      if (!fglm::validmu(code, params, mu)) return std::numeric_limits<double>::infinity();
      fglm::mu_eta(code, params, ea, me);
      fglm::variance(code, params, mu, va);
      const VectorXd score = (pw.array() * (mu - y.array()) * me / va).matrix();
      const VectorXd g = A.transpose() * score / (double)n;
      const double eta_step = S.gamma > 1.0 ? 1.0 : 0.5 * S.gamma;
      double m2 = 0.0;
      for (int gi = 0; gi < S.ngroups(); ++gi) {
        const auto& idx = S.groups[gi];
        VectorXd v((int)idx.size()), bg((int)idx.size());
        for (int t = 0; t < (int)idx.size(); ++t) { bg(t) = x(idx[t]); v(t) = bg(t) - eta_step * g(idx[t]); }
        m2 += ((bg - GroupMcpRule::prox(v, lam * S.gw(gi), S.gamma, eta_step)) / eta_step).squaredNorm();
      }
      return std::max(std::sqrt(m2), std::abs(score.mean())) / (1.0 + x.norm() + g.norm());
    };
  }
  Rcpp::stop("coef_certify: penalty kind not available for GLM families.");
}

template <typename Design>
Rcpp::List coef_certify_glm_impl(const Design& A, const VectorXd& y, const VectorXd& weights,
    const VectorXd& offset, int code, double fam_theta, double var_power, const VectorXd& lambda,
    Eigen::MatrixXd beta, VectorXd a0, VectorXd kkt, VectorXd dev, const CoefPenaltySpec& S0,
    VectorXd theta, double tol, bool polish, double sat_dev) {
  [[maybe_unused]] KernelProfileSession profile;
  CoefRefitCache rcache;
  CoefPenaltySpec S = S0; S.rcache = &rcache;
  fglm::FamilyParams params; params.theta = fam_theta; params.var_power = var_power;
  const int nl = lambda.size();
  if (beta.cols() != nl || a0.size() != nl || kkt.size() != nl || dev.size() != nl ||
      beta.rows() != A.cols())
    Rcpp::stop("coef_certify: path dimensions do not match.");
  VectorXd gap(nl);
  // dev_cert: the certifier's deviance at the returned point, always set
  // (dev is replaced only for refined points, since it feeds the reported
  // objective); read by .coef_glm_resolve for its saturation guard.
  VectorXd dev_cert = VectorXd::Constant(nl, NA_REAL);
  Rcpp::LogicalVector polished(nl);
  // Refit diagnostics at the input point: iterations and the reason
  // the refit stopped ("skipped" for the repeated failed refit below).
  Rcpp::IntegerVector refit_iter(nl, NA_INTEGER);
  Rcpp::CharacterVector refit_stop(nl, NA_STRING);
  // The objective at the returned point (NA where no certificate ran), for
  // the re-solve guard of .coef_glm_resolve.
  VectorXd objective = VectorXd::Constant(nl, NA_REAL);
  // A point whose refit problem is the previous point's (the same
  // unpenalized set U and the same coordinates outside U; the refit
  // minimizes the loss over the intercept and the coordinates in U with the
  // others fixed, so this is the same problem), when that refit already
  // failed to make the scores vanish (typically no minimizer, a saturated or
  // separable fit repeated along the path), is reported with an infinite gap
  // without repeating it. The refit is a local method started from this
  // point's intercept and x_U, so its outcome could in principle differ; the
  // skip can only leave a point uncertified, never certify one.
  VectorXd prev_x; std::vector<char> prev_unpen; bool prev_inf = false;
  for (int j = 0; j < nl; ++j) {
    // Each point's refinement allocates working matrices; the point's end
    // checks the allocator cache (alloc_release.h).
    AllocatorReleaseOnExit release_point;
    if (j % 10 == 0) Rcpp::checkUserInterrupt();
    // Closed likelihood domains keep their domain certificate (as the lasso).
    if (glm_has_convex_domain(code)) { gap(j) = NA_REAL; polished[j] = false; continue; }
    VectorXd xj = beta.col(j); double aj = a0(j), th = theta(j), dj = dev(j);
    const double lam = lambda(j);
    const std::vector<char> unpen = coef_local_model(S, xj, lam, th).unpen;
    bool same_refit = prev_inf && prev_x.size() == xj.size() && unpen == prev_unpen;
    for (int i = 0; same_refit && i < xj.size(); ++i)
      if (!unpen[i] && xj(i) != prev_x(i)) same_refit = false;
    if (same_refit) {
      gap(j) = std::numeric_limits<double>::infinity(); polished[j] = false;
      dev_cert(j) = dj;   // the point's own (native) deviance, NA when not given
      refit_stop[j] = "skipped";
      continue;
    }
    prev_x = xj; prev_unpen = unpen;
    const CoefGlmKkt kf = glm_kkt(A, y, weights, offset, code, params, S, lam);
    const CoefPointResult c = coef_glm_certify_point(A, y, weights, offset, code, params, S, lam,
        tol, kkt(j), xj, aj, th, kf, polish, &dj, sat_dev);
    gap(j) = c.relative_gap; polished[j] = c.polished; dev_cert(j) = dj;
    refit_iter[j] = c.refit_iters; refit_stop[j] = c.refit_stop; objective(j) = c.objective;
    prev_inf = !c.polished && std::isinf(c.relative_gap) && c.refit_failed;
    if (c.polished) { beta.col(j) = xj; a0(j) = aj; kkt(j) = c.kkt; dev(j) = dj; theta(j) = th; }
  }
  return Rcpp::List::create(Rcpp::Named("beta") = beta, Rcpp::Named("a0") = a0,
      Rcpp::Named("kkt") = kkt, Rcpp::Named("dev") = dev, Rcpp::Named("gap") = gap,
      Rcpp::Named("polished") = polished, Rcpp::Named("theta") = theta,
      Rcpp::Named("dev_cert") = dev_cert, Rcpp::Named("refit_iter") = refit_iter,
      Rcpp::Named("refit_stop") = refit_stop, Rcpp::Named("objective") = objective);
}

}  // namespace

// [[Rcpp::export]]
Rcpp::List coef_certify_glm_cpp(const Eigen::Map<Eigen::MatrixXd> A, Eigen::VectorXd y,
    Eigen::VectorXd weights, Eigen::VectorXd offset, int code, double fam_theta,
    double var_power, Eigen::VectorXd lambda, Eigen::MatrixXd beta, Eigen::VectorXd a0,
    Eigen::VectorXd kkt, Eigen::VectorXd dev, int kind, Eigen::VectorXi group_id,
    Eigen::VectorXd group_weights, Rcpp::Nullable<Rcpp::NumericVector> pf = R_NilValue,
    double alpha = 0.0, double gamma = 3.0, double tau = 0.15, int variant = 1,
    double lambda1 = 1.0, Rcpp::Nullable<Rcpp::NumericVector> theta = R_NilValue,
    double ssl_scale = 1.0, bool ssl_adaptive = false, double tol = 1e-6, bool polish = true,
    double sat_dev = 0.0) {
  const CoefPenaltySpec S = make_spec(kind, A.cols(), group_id, group_weights, pf, alpha,
                                      gamma, tau, variant, lambda1, ssl_scale, ssl_adaptive);
  const int nl = lambda.size();
  // Logistic models with MCP keep the full certificate: the refit of the
  // unpenalized coefficients is slow for nearly separated classes, and the
  // reduced one repeats it when columns join.
  const bool slow_refit = code == fglm::FAM_BINOMIAL_LOGIT && (S.kind == COEF_MCP || S.kind == COEF_GROUPMCP);
  if (ReducedCertificate::applies(A.cols()) && !slow_refit && !glm_has_convex_domain(code) && beta.cols() == nl &&
      beta.rows() == A.cols() && a0.size() == nl && kkt.size() == nl && dev.size() == nl) {
    // Points that pass here are done; the others get the full certificate and
    // its refinement. TWIN points are refined above 0.01 tol
    // (coef_glm_certify_point).
    fglm::FamilyParams params; params.theta = fam_theta; params.var_power = var_power;
    ReducedCertificate reduced(A, S);
    const double enough = polish && (S.kind == COEF_TWIN || S.kind == COEF_GROUPTWIN) ? 1e-2 * tol : tol;
    VectorXd gap(nl), dev_cert = VectorXd::Constant(nl, NA_REAL), objective = VectorXd::Constant(nl, NA_REAL);
    Rcpp::LogicalVector polished(nl);
    Rcpp::IntegerVector refit_iter(nl, NA_INTEGER); Rcpp::CharacterVector refit_stop(nl, NA_STRING);
    VectorXd th = theta_vector(theta, nl);
    std::vector<int> rest;
    bool on = true;
    for (int j = 0; j < nl; ++j) {
      if (j % 10 == 0) Rcpp::checkUserInterrupt();
      CoefGlmGap g;
      if (on && kkt(j) <= tol) on = reduced.glm(y, weights, offset, code, params, beta.col(j), a0(j), lambda(j), th(j), g);
      if (!on || !(kkt(j) <= tol) || !(g.relative <= enough)) { rest.push_back(j); on = on || std::isinf(g.relative); continue; }
      gap(j) = g.relative; dev_cert(j) = g.deviance; objective(j) = g.objective;
      refit_iter[j] = g.refit_iters; refit_stop[j] = g.refit_stop;
    }
    if (!rest.empty()) {
      const Eigen::MatrixXd Amat = A;
      const int m = rest.size();
      MatrixXd br(beta.rows(), m); VectorXd l(m), a(m), k(m), d(m), t(m);
      for (int i = 0; i < m; ++i) { const int j = rest[i]; br.col(i) = beta.col(j); l(i) = lambda(j); a(i) = a0(j); k(i) = kkt(j); d(i) = dev(j); t(i) = th(j); }
      const Rcpp::List o = coef_certify_glm_impl(Amat, y, weights, offset, code, fam_theta, var_power, l, br, a, k, d, S, t, tol, polish, sat_dev);
      const auto take = [&](const char* name, VectorXd& to) { const Rcpp::NumericVector v = o[name]; for (int i = 0; i < m; ++i) to(rest[i]) = v[i]; };
      take("a0", a0); take("kkt", kkt); take("dev", dev); take("gap", gap); take("theta", th); take("dev_cert", dev_cert); take("objective", objective);
      const Rcpp::NumericMatrix b = o["beta"]; const Rcpp::LogicalVector pol = o["polished"];
      const Rcpp::IntegerVector it = o["refit_iter"]; const Rcpp::CharacterVector st = o["refit_stop"];
      for (int i = 0; i < m; ++i) {
        for (int c = 0; c < beta.rows(); ++c) beta(c, rest[i]) = b(c, i);
        polished[rest[i]] = pol[i]; refit_iter[rest[i]] = it[i]; refit_stop[rest[i]] = st[i];
      }
    }
    return Rcpp::List::create(Rcpp::Named("beta") = beta, Rcpp::Named("a0") = a0,
        Rcpp::Named("kkt") = kkt, Rcpp::Named("dev") = dev, Rcpp::Named("gap") = gap,
        Rcpp::Named("polished") = polished, Rcpp::Named("theta") = th,
        Rcpp::Named("dev_cert") = dev_cert, Rcpp::Named("refit_iter") = refit_iter,
        Rcpp::Named("refit_stop") = refit_stop, Rcpp::Named("objective") = objective);
  }
  const Eigen::MatrixXd Amat = A;
  return coef_certify_glm_impl(Amat, y, weights, offset, code, fam_theta, var_power, lambda,
                               beta, a0, kkt, dev, S, theta_vector(theta, lambda.size()), tol, polish, sat_dev);
}

// [[Rcpp::export]]
Rcpp::List sparse_coef_certify_glm_cpp(Eigen::Map<Eigen::SparseMatrix<double>> X,
    Eigen::VectorXd center, Eigen::VectorXd scale, Eigen::VectorXd y,
    Eigen::VectorXd weights, Eigen::VectorXd offset, int code, double fam_theta,
    double var_power, Eigen::VectorXd lambda, Eigen::MatrixXd beta, Eigen::VectorXd a0,
    Eigen::VectorXd kkt, Eigen::VectorXd dev, int kind, Eigen::VectorXi group_id,
    Eigen::VectorXd group_weights, Rcpp::Nullable<Rcpp::NumericVector> pf = R_NilValue,
    double alpha = 0.0, double gamma = 3.0, double tau = 0.15, int variant = 1,
    double lambda1 = 1.0, Rcpp::Nullable<Rcpp::NumericVector> theta = R_NilValue,
    double ssl_scale = 1.0, bool ssl_adaptive = false, double tol = 1e-6, bool polish = true,
    double sat_dev = 0.0) {
  if (center.size() != X.cols() || scale.size() != X.cols() || !center.allFinite() ||
      !scale.allFinite() || (scale.array() <= 0).any())
    Rcpp::stop("Invalid sparse design center or scale.");
  const SparseAffineDesign A(X, center, scale, 1.0);
  const CoefPenaltySpec S = make_spec(kind, X.cols(), group_id, group_weights, pf, alpha,
                                      gamma, tau, variant, lambda1, ssl_scale, ssl_adaptive);
  return coef_certify_glm_impl(A, y, weights, offset, code, fam_theta, var_power, lambda,
                               beta, a0, kkt, dev, S, theta_vector(theta, lambda.size()), tol, polish, sat_dev);
}

// X B, with the columns of X whose rows of B are zero left out. The other
// columns are read in blocks.
// [[Rcpp::export]]
Eigen::MatrixXd support_product_cpp(const Eigen::Map<Eigen::MatrixXd> X, const Eigen::Map<Eigen::MatrixXd> B) {
  const int n = X.rows(), p = X.cols(), m = B.cols();
  if (B.rows() != p) Rcpp::stop("Invalid dimensions.");
  Eigen::MatrixXd out = Eigen::MatrixXd::Zero(n, m);
  std::vector<int> at;
  for (int j = 0; j < p; ++j) if ((B.row(j).array() != 0.0).any()) at.push_back(j);
  const int k = at.size(), block = 128;
  for (int s = 0; s < k; s += block) {
    const int w = std::min(block, k - s);
    Eigen::MatrixXd Xs(n, w), Bs(w, m);
    for (int i = 0; i < w; ++i) { Xs.col(i) = X.col(at[s + i]); Bs.row(i) = B.row(at[s + i]); }
    out.noalias() += Xs * Bs;
  }
  return out;
}

// Curvature of the TWIN quadratic majorizer at t0 > tau (internal; used by the
// tests to check it against a numerical supremum).
// [[Rcpp::export]]
Eigen::VectorXd twin_kappa_majorant_cpp(Eigen::VectorXd t0, int variant, double tau) {
  const TwinPenalty pen{variant, tau};
  const double kmax = variant == 0 ? 1.0 / (tau * tau) : 2.0 / (tau * tau);
  Eigen::VectorXd out(t0.size());
  for (int i = 0; i < t0.size(); ++i) out(i) = twin_kappa_majorant(pen, tau, kmax, t0(i));
  return out;
}
