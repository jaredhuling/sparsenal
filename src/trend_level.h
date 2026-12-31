#ifndef SPARSENAL_TREND_LEVEL_H
#define SPARSENAL_TREND_LEVEL_H
#include "fused1d_exact.h"
#include <array>

namespace sparsenal {

// Sparse trend filtering follows Ramdas and Tibshirani (arXiv:1406.2082,
// Section 5.1). For the semismooth Newton ALM template see Li, Sun and
// Toh (arXiv:1607.05428, Eq. 23). Here the augmented constraints split
// both blocks of C b, so the banded system below acts on the levels.
// Gaussian trend filtering with both levels and differences penalized.
// C = [I; D], a = lambda (gamma 1, 1). For fixed multipliers z and
// augmentation s, solve the gradient equation
//   W (b - y) + C' clip(z + s C b, -a, a) = 0.
// Update z to the clipped value. A generalized Hessian is W + s C' J C,
// J diagonal with ones on the interior coordinates of the box. Each row
// of D spans at most five adjacent columns. Thus every Newton matrix has
// half bandwidth at most four, irrespective of which levels or differences
// are zero. Positive W makes it positive definite even for dependent rows.
using TrendBand = std::vector<std::array<double, 5>>;

// H[i][k] stores entry (i, i-k). Factor in place and solve L L' d = rhs.
inline bool trend_level_solve(TrendBand& H, VectorXd& d) {
  const int n = (int)d.size();
  for (int i = 0; i < n; ++i) {
    const int first = std::max(0, i - 4);
    for (int j = first; j <= i; ++j) {
      double v = H[i][i-j];
      for (int k = first; k < j; ++k) v -= H[i][i-k] * H[j][j-k];
      if (j < i) {
        H[i][i-j] = v / H[j][0];
        d(i) -= H[i][i-j] * d(j);
      } else {
        if (!(v > 0.0 && std::isfinite(v))) return false;
        H[i][0] = std::sqrt(v);
        d(i) /= H[i][0];
      }
    }
  }
  for (int i = n - 1; i >= 0; --i) {
    d(i) /= H[i][0];
    for (int k = 1; k <= std::min(i, 4); ++k) d(i-k) -= H[i][k] * d(i);
  }
  return d.allFinite();
}

inline std::vector<GenlassoResult> trend_level_path(const Eigen::SparseMatrix<double>& D,
    const VectorXd& y, const VectorXd& lambda, double tol, PathStop& stop,
    const VectorXd* ow, double gamma, std::vector<Fused1dAudit>& audits) {
  using Rows = Eigen::SparseMatrix<double, Eigen::RowMajor>;
  const int p = (int)y.size(), m = (int)D.rows();
  const Rows rows(D);
  for (int i = 0; i < m; ++i) {
    const int lo = rows.outerIndexPtr()[i], hi = rows.outerIndexPtr()[i+1];
    if (hi > lo && rows.innerIndexPtr()[hi-1] - rows.innerIndexPtr()[lo] > 4) return {};
  }
  const VectorXd w = ow ? *ow : VectorXd::Ones(p);
  const VectorXd wy = w.cwiseProduct(y);
  const double scale = wy.cwiseAbs().maxCoeff();
  VectorXd b = VectorXd::Zero(p), z = VectorXd::Zero(p+m), u(p+m), v(p+m);
  VectorXd g(p), d(p), cd(p+m), a(p+m);
  TrendBand H(p);
  std::vector<GenlassoResult> out;
  std::vector<char> seen(p, 0);
  int ever = 0;
  for (int j = 0; j < lambda.size(); ++j) {
    Rcpp::checkUserInterrupt();
    DiagnosticPoint diagnostic_point(j);
    diag_algorithm(Algorithm::active_newton);
    const double l = lambda(j), t = gamma * l;
    if (!(t >= 0 && std::isfinite(t) && std::isfinite(l))) return {};
    a.head(p).setConstant(t); a.tail(m).setConstant(l);
    z = z.cwiseMax(-a).cwiseMin(a);
    if (scale <= t) { b.setZero(); z.head(p) = wy; z.tail(m).setZero(); }
    double s = 0.5;
    int outer = 0;
    for (;;) {
      if (++outer > 55) return {};
      diag_work(Work::ssnal_outer);
      for (int inner = 0; ; ++inner) {
        if (inner >= 60) return {};
        if (inner == 0 && outer % 8 == 0) Rcpp::checkUserInterrupt();
        u.head(p) = z.head(p) + s * b;
        u.tail(m) = z.tail(m) + s * (D*b);
        if (!u.allFinite()) return {};
        v = u.cwiseMax(-a).cwiseMin(a);
        g = w.cwiseProduct(b-y) + v.head(p) + D.transpose()*v.tail(m);
        if (!g.allFinite()) return {};
        if (g.cwiseAbs().maxCoeff() <= (1+scale)*std::max(0.05*tol, 1e-4/s)) break;
        diag_work(Work::newton_inner);
        for (int i = 0; i < p; ++i) {
          H[i].fill(0.0);
          H[i][0] = w(i) + (std::abs(u(i)) < t ? s : 0.0);
        }
        for (int r = 0; r < m; ++r) if (std::abs(u(p+r)) < l) {
          for (Rows::InnerIterator h(rows,r); h; ++h)
            for (Rows::InnerIterator k(rows,r); k && k.col() <= h.col(); ++k)
              H[h.col()][h.col()-k.col()] += s * h.value() * k.value();
        }
        d = -g;
        if (!trend_level_solve(H,d)) return {};
        cd.head(p) = d; cd.tail(m) = D*d;
        // The directional derivative is continuous and increasing. Accept
        // the full step if still descending, otherwise bracket its zero.
        const double initial = g.dot(d), slope = d.dot(w.cwiseProduct(d));
        if (!(initial < 0.0)) return {};
        double step = 1.0, lo = 0.0, hi = 1.0;
        for (int k = 0; k < 32; ++k) {
          const double deriv = initial + step*slope +
              cd.dot((u + (s*step)*cd).cwiseMax(-a).cwiseMin(a) - v);
          if (deriv <= 0.0 && (k == 0 || deriv >= initial*0.25)) break;
          if (deriv > 0.0) hi = step; else lo = step;
          step = (lo + hi)*0.5;
          if (k == 31) return {};
        }
        b += step*d;
      }
      z = v;
      // Test the reported coefficients, including every proposed zero.
      // At a nearly zero path head, use the level dual implied by
      // stationarity, clipped to its box. Only the full certificate can
      // accept this proposal. A failed test leaves the iterate unchanged.
      VectorXd beta = b, z1 = z.head(p);
      const VectorXd z2 = z.tail(m);
      if (t > 0 && b.cwiseAbs().maxCoeff() <= 10*tol*(1+scale) && outer < 45) {
        beta.setZero();
        z1 = (wy - D.transpose()*z2).cwiseMax(-t).cwiseMin(t);
      } else {
        for (int i = 0; i < p; ++i) if (std::abs(z(i)) < t) beta(i) = 0.0;
      }
      const VectorXd grad = w.cwiseProduct(beta-y);
      const double rss = (beta-y).dot(grad);
      const double kkt = genlasso_kkt(beta,grad,D,z1,z2,t,l,scale,0.5*rss);
      if (kkt <= tol*0.1) {
        const VectorXd db = D*beta, r = grad + z1 + D.transpose()*z2;
        double bound = 0.5*r.dot(r.cwiseQuotient(w)), F = 0.5*rss;
        for (int i = 0; i < p+m; ++i) {
          const double x = i < p ? beta(i) : db(i-p);
          F += a(i)*std::abs(x);
          bound += std::max(0.0, a(i)*std::abs(x) - (i < p ? z1(i) : z(i))*x);
        }
        const double gap = F == 0.0 && bound == 0.0 ? 0.0 : bound/F;
        if (std::isfinite(F) && std::isfinite(gap) && gap <= tol*0.1) {
          audits.push_back({kkt,gap,rss});
          b = beta; z.head(p) = z1;
          out.push_back({b,z,kkt,outer});
          break;
        }
      }
      s = std::min(2e6, 3*s);
    }
    int df = 0;
    for (int i = 0; i < p; ++i) if (b(i) != 0.0) {
      ++df;
      if (!seen[i]) { ++ever; seen[i] = 1; }
    }
    const auto face = genlasso_face_signature(z,p,t,l);
    if (stop.should_stop(df,ever,audits.back().rss,true,stop.first_face(face,true))) break;
  }
  return out;
}
}  // namespace sparsenal
#endif
