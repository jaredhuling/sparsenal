// [[Rcpp::depends(RcppEigen)]]
// Certification and correction of coefficient fits at closed likelihood
// boundaries. The split and graph projection follow Parikh and Boyd (2014),
// Block splitting for distributed optimization, section 3, eqs. (4) and (5).
// The graph here includes an unpenalized intercept and a fixed offset.
// A nonconvex penalty is checked for stationarity only. The convergence
// theorem for convex splitting does not apply to it.
#include "apple_products.h"
#include "glm_domain.h"
#include "penalty_sgl.h"
#include "penalty_mcp.h"
#include "penalty_ssl.h"

namespace {
using Eigen::MatrixXd;
using Eigen::VectorXd;
using Eigen::VectorXi;

// Binomial log link. For a = v + w y / rho, c = w (1-y) / rho
// the positive root d = -eta solves d + a - c/expm1(d) = 0.
// The score is increasing and concave. The bound
// 1/expm1(d) >= 1/d - 1/2 follows from tanh(d/2) <= d/2.
// Thus max(-a, positive root of d^2+(a+c/2)d-c) starts Newton
// below the solution. Retain bisection for exceptional steps and
// use the original scalar solver for the final independent check.
inline double log_binomial_prox(double v, double y, double w, double rho) {
  const double a = v + w * y / rho, c = w * (1.0 - y) / rho;
  if (c == 0.0) return std::min(0.0, a);
  const double h = a + 0.5 * c;
  const double r = std::hypot(h, 2.0 * std::sqrt(c));
  double d = std::max(-a, h > 0.0 ? c / (0.5*r + 0.5*h) : 0.5*r - 0.5*h);
  for (int it = 0; it < 12 && d > 0.0; ++it) {
    const double q = 1.0 / std::expm1(d), z = c * q;
    const double diff = (z - (d + a)) / (1.0 + z * (1.0 + q));
    if (!std::isfinite(diff) || !std::isfinite(q) || !std::isfinite(z)) break;
    d += diff;
    if (std::abs(diff) <= 4.0 * std::numeric_limits<double>::epsilon() * d)
      return -d;
  }
  return sparsenal::glm_domain_prox_scalar(v, y, w, 6, rho);
}

// Euclidean projection of (c, v / sqrt(n)) on the graph
// (b, (a + A b + offset) / sqrt(n)). Profile the intercept. With centered
// columns X the normal matrix is I + X'X/n. Use I + XX'/n when n < p.
// Both the graph and its factorization are common to all path points.
struct Projection {
  MatrixXd X;
  VectorXd mean;
  Eigen::LLT<MatrixXd> chol;
  bool ready = false;
  bool build(const Eigen::Map<MatrixXd>& A) {
    mean = A.colwise().mean();
    X = A.rowwise() - mean.transpose();
    MatrixXd gram;
    if (X.rows() >= X.cols()) gram = X.transpose() * X;
    else gram = X * X.transpose();
    gram /= double(X.rows());
    gram.diagonal().array() += 1.0;
    chol.compute(gram);
    ready = (chol.info() == Eigen::Success);
    return ready;
  }
  void apply(const VectorXd& c, const VectorXd& v, VectorXd& b,
             VectorXd& e, double& a, const VectorXd& off) const {
    VectorXd u = v - off;
    const double m = u.mean();
    u.array() -= m;
    if (X.rows() >= X.cols()) {
      b = chol.solve(c + X.transpose() * u / double(X.rows()));
    } else {
      b = c + X.transpose() * chol.solve(u - X * c) / double(X.rows());
    }
    e = off + X * b;
    e.array() += m;
    a = m - mean.dot(b);
  }
};

// Coefficient prox. SGL combines component and group soft thresholding.
// MCP has radial firm thresholding for 0 < step < gamma. For SSL the
// current posterior mean rates give the slopes of its tangent majorant.
struct Penalty {
  int kind;
  VectorXi gid;
  VectorXd gw;
  double alpha, gamma, lam;
  sparsenal::SSLPenalty ssl;
  VectorXd prox(const VectorXd& v, double step, const VectorXd& base) const {
    if (kind == 0) return sparsenal::sgl_prox(v, gid, gw, step * alpha * lam,
                                              step * (1.0 - alpha) * lam);
    if (kind == 3) {
      VectorXd r(v.size());
      for (int i = 0; i < v.size(); ++i) {
        const double f = ssl.pf.size() ? ssl.pf(i) : 1.0;
        r(i) = (f > 0) ? step * ssl.pen_scale * ssl.scaled(f).lambdastar(base(i)) : 0;
      }
      return sparsenal::soft_threshold(v, r);
    }
    if (kind == 1) {
      sparsenal::MCPPenalty mcp{gamma};
      mcp.pf = ssl.pf;
      return mcp.prox(v, step * lam, step);
    }
    VectorXd s = VectorXd::Zero(gw.size());
    for (int i = 0; i < v.size(); ++i) s(gid(i)) += v(i) * v(i);
    for (int j = 0; j < s.size(); ++j) {
      const double t = std::sqrt(s(j)), r = lam * gw(j);
      s(j) = t <= step * r ? 0.0 : (t >= gamma * r ? 1.0 :
              (1.0 - step * r / t) / (1.0 - step / gamma));
    }
    VectorXd ans = v;
    for (int i = 0; i < v.size(); ++i) ans(i) *= s(gid(i));
    return ans;
  }
  double update(const VectorXd& b) {
    double sum = 1.0, total = 2.0;
    for (int i = 0; i < b.size(); ++i) {
      const double f = ssl.pf.size() ? ssl.pf(i) : 1.0;
      if (f > 0) {
        sum += ssl.scaled(f).pstar(b(i));
        total += 1.0;
      }
    }
    const double old = ssl.theta;
    ssl.theta = sum / total;
    return std::abs(ssl.theta - old);
  }
};
}

// [[Rcpp::export(.domain_coef)]]
Rcpp::List domain_coef(const Eigen::Map<Eigen::MatrixXd> A, Eigen::VectorXd y,
    Eigen::VectorXd w, Eigen::VectorXd off, int code, Eigen::VectorXd lambda,
    Eigen::MatrixXd beta, Eigen::VectorXd a0, Eigen::VectorXd kkt, int kind,
    Eigen::VectorXi gid, Eigen::VectorXd gw, Eigen::VectorXd pf, double alpha,
    double gamma, double lambda1, Eigen::VectorXd theta, bool adaptive, double tol, bool direct) {
  using namespace sparsenal;
  const int n = A.rows(), p = A.cols(), k = lambda.size();
  if (!glm_has_convex_domain(code) || n <= 0 || p <= 0 || beta.cols() != k ||
      beta.rows() != p || y.size() != n || w.size() != n || off.size() != n ||
      a0.size() != k || kkt.size() != k || kind < 0 || kind > 3 ||
      (kind == 3 && theta.size() != k) || (pf.size() && pf.size() != p) ||
      ((kind == 0 || kind == 2) &&
       (gid.size() != p || gid.minCoeff() < 0 || gid.maxCoeff() >= gw.size())))
    Rcpp::stop("Incompatible coefficient or likelihood dimensions.");
  const double inf = std::numeric_limits<double>::infinity();
  const double s = code == 6 ? -1.0 : 1.0;
  const double step = (kind == 1 || kind == 2) ? std::min(1.0, 0.45 * gamma) : 1.0;
  const double rho = 1.0 / step;
  Penalty pen{kind, gid, gw, alpha, gamma, 0, {1.0, lambda1, 0.5, 1.0 / n}};
  pen.ssl.pf = pf;
  Projection graph;
  Rcpp::LogicalVector polished(k);
  Rcpp::IntegerVector work(k);
  VectorXd last_b, last_e;
  for (int j = 0; j < k; ++j) {
    Rcpp::checkUserInterrupt();
    pen.lam = pen.ssl.lambda0 = lambda(j);
    const bool warm = direct && j > 0 && kkt(j-1) <= tol;
    if (warm) {
      beta.col(j) = beta.col(j-1);
      a0(j) = a0(j-1);
      if (adaptive) theta(j) = theta(j-1);
    }
    if (kind == 3) pen.ssl.theta = theta(j);
    const VectorXd start = beta.col(j);
    VectorXd eta = A * start + off;
    eta.array() += a0(j);
    if (!eta.allFinite() || !start.allFinite()) { kkt(j) = inf; continue; }
    // An interior solution has a unique loss score. No working weights
    // enter the normalization here. Large Fisher weights at a boundary
    // could otherwise drive a large first order residual below tolerance.
    auto station = [&](const VectorXd& b, const VectorXd& u) -> double {
      const VectorXd g = A.transpose() * u / double(n);
      const VectorXd r = (b - pen.prox(b - step * g, step, b)) / step;
      if (!r.allFinite() || !g.allFinite() || !u.allFinite()) return inf;
      return std::max(r.norm(), std::abs(u.mean()));
    };
    VectorXd u(n);
    bool inside = true;
    for (int i = 0; i < n; ++i) {
      const double e = eta(i);
      if (!(s * e > 0.0)) { inside = false; break; }
      if (w(i) == 0.0) u(i) = 0.0;
      else if (code == 6) u(i) = w(i) * ((1.0 - y(i)) / std::expm1(-e) - y(i));
      else u(i) = w(i) * (code == 8 ? 1.0 - y(i) / e : 2.0 * (e - y(i) / e));
    }
    const double initial = inside ? station(start, u) : inf;
    const double initial_dt = adaptive ? pen.update(start) : 0.0;
    if (initial <= tol && kkt(j) <= tol && initial_dt <= 1e-9) {
      if (direct) polished[j] = true;
      last_b.resize(0);
      last_e.resize(0);
      kkt(j) = std::max(kkt(j), initial);
      continue;
    }
    kkt(j) = std::isfinite(kkt(j)) && initial_dt <= 1e-9 ?
             std::max(kkt(j), initial) : inf;
    if (!graph.ready && (std::min(n, p) > 2048 || double(n) * p > 5e6 ||
        !graph.build(A))) continue;
    VectorXd b = start, vb = VectorXd::Zero(p), ve = VectorXd::Zero(n);
    if (warm && last_b.size() == p) {
      vb = last_b;
      ve = last_e;
    }
    double a = a0(j);
    const int budget = std::min(10000, std::max(50, int(2e9 / (double(n) * p))));
    for (int it = 1; it <= budget; ++it) {
      if (it % 100 == 0) Rcpp::checkUserInterrupt();
      work[j] = it;
      const VectorXd x = pen.prox(b - vb, step, b);
      VectorXd aux(n);
      if (code == 6) {
        for (int i = 0; i < n; ++i)
          aux(i) = log_binomial_prox(eta(i) - ve(i), y(i), w(i), rho);
      } else aux = glm_domain_prox(eta - ve, y, w, code, rho);
      if (!x.allFinite() || !aux.allFinite()) break;
      const VectorXd dual = rho * (eta - ve - aux);
      graph.apply(x + vb, aux + ve, b, eta, a, off);
      if (!b.allFinite() || !eta.allFinite()) break;
      vb += x - b;
      ve += aux - eta;
      const double dt = adaptive ? pen.update(x) : 0.0;
      if (it % 5 != 0 && it != budget) continue;
      const double err = station(x, dual);
      if (!(err < 0.25 * tol && dt <= 1e-9) && !(direct && it == budget)) continue;
      // Return the sparse proximal point. Check the actual predictor
      // and the loss subgradient after making the intercept feasible.
      VectorXd e = A * x + off;
      e.array() += a;
      const double margin = 32 * std::numeric_limits<double>::epsilon() *
                            (1.0 + std::abs(a) + e.cwiseAbs().maxCoeff());
      const double add = s * std::max(0.0, margin - (s * e).minCoeff());
      const double aa = a + add;
      e.array() += aa - a;
      if (!e.allFinite() || (s * e).minCoeff() <= 0) continue;
      const VectorXd normal = e - glm_domain_prox(e + dual, y, w, code);
      const double cert = std::max(err, normal.cwiseAbs().maxCoeff());
      if (!normal.allFinite() || !std::isfinite(cert)) continue;
      const bool done = cert <= 0.25 * tol && dt <= 1e-9;
      if (!done && !(direct && it == budget)) continue;
      beta.col(j) = x;
      a0(j) = aa;
      kkt(j) = dt <= 1e-9 ? cert : inf;
      if (direct) {
        last_b = vb;
        last_e = ve;
      }
      if (kind == 3) theta(j) = pen.ssl.theta;
      polished[j] = done;
      break;
    }
  }
  return Rcpp::List::create(Rcpp::_["beta"] = beta, Rcpp::_["a0"] = a0,
    Rcpp::_["kkt"] = kkt, Rcpp::_["theta"] = theta,
    Rcpp::_["polished"] = polished, Rcpp::_["iterations"] = work);
}
