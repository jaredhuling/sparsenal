// Held-out losses of a cross-validation fold.
//
// cv.sparsenal scores each fold by predicting the held-out rows at every
// lambda of the master grid and averaging a loss over them (R/cv.R,
// predict.sparsenal and cv_measure). For a dense x this file forms the
// held-out linear predictors without copying the held-out rows of x in R:
// the held-out rows of the columns that .xbeta would use are gathered into
// native memory, and the product is formed by R's own BLAS routine with the
// arguments R's %*% passes to it under options(matprod = "default"), so it is
// the same computation. The inverse link and the pointwise loss are then
// applied, and the n_test x nlambda loss matrix is returned; its weighted mean
// is taken by the R code of cv_measure (.cv_wmean).
//
// Pointwise arithmetic. Each operation of R's expressions is rounded on its
// own. A product that is added to or subtracted from another term is stored
// through a volatile variable first, so no compiler can contract the two into
// a fused multiply-add (whatever its floating-point contraction setting).

#define USE_FC_LEN_T
#include "apple_products.h"
#include <Rcpp.h>
#include <R_ext/BLAS.h>
#ifndef FCONE
#define FCONE
#endif
#include <cfloat>
#include <cmath>
#include <vector>

namespace {

// stats::binomial()$linkinv (C_logit_linkinv in R's stats package).
inline double logit_linkinv(double eta) {
  const double thresh = 30.0, mthresh = -30.0, inveps = 1.0 / DBL_EPSILON;
  const double t = (eta < mthresh) ? DBL_EPSILON : ((eta > thresh) ? inveps : std::exp(eta));
  return t / (1.0 + t);
}

// R's log(): log(x) for x > 0, -Inf at 0, NaN below.
inline double r_log(double x) {
  return x > 0 ? std::log(x) : (x == 0 ? R_NegInf : R_NaN);
}

// R's screen before the BLAS (array.c, mayHaveNaNOrInf): imprecise on
// purpose, so a pair of large finite values whose sum overflows also counts.
inline bool may_have_nan_or_inf(const double* x, R_xlen_t n) {
  if ((n & 1) != 0 && !R_FINITE(x[0])) return true;
  for (R_xlen_t i = n & 1; i < n; i += 2)
    if (!R_FINITE(x[i] + x[i + 1])) return true;
  return false;
}

}  // namespace

// The product X[rows, cols] %*% B[cols, ] as R's matprod forms it with the
// BLAS (array.c, MATPROD_DEFAULT with finite inputs): dgemv("N") for one
// column of B, dgemv("T") on B for one row of X, dgemm("N", "N") otherwise.
// x: dense double matrix; rows, cols: 1-based; beta: p x L. Returns n_test x L,
// or NULL when R's screen would send the product to its own loops instead of
// the BLAS (the caller then uses R's code).
// [[Rcpp::export]]
SEXP cv_heldout_xbeta_cpp(Rcpp::NumericMatrix x, Rcpp::IntegerVector rows,
                                         Rcpp::IntegerVector cols, Rcpp::NumericMatrix beta) {
  const int nr = x.nrow(), nt = rows.size(), m = cols.size(), L = beta.ncol(), p = beta.nrow();
  if (p != x.ncol()) Rcpp::stop("cv_heldout_xbeta: beta must have one row per column of x.");
  for (int t = 0; t < nt; ++t)
    if (rows[t] == NA_INTEGER || rows[t] < 1 || rows[t] > nr) Rcpp::stop("cv_heldout_xbeta: row index out of range.");
  for (int u = 0; u < m; ++u)
    if (cols[u] == NA_INTEGER || cols[u] < 1 || cols[u] > p) Rcpp::stop("cv_heldout_xbeta: column index out of range.");
  Rcpp::NumericMatrix out(nt, L);   // zero filled
  if (nt == 0 || m == 0 || L == 0) return out;
  // X[rows, cols] and B[cols, ], column major, as R's subsetting lays them out.
  std::vector<double> Xt((size_t) nt * m), Bt((size_t) m * L);
  const double* X = x.begin();
  for (int u = 0; u < m; ++u) {
    const double* xc = X + (R_xlen_t) (cols[u] - 1) * nr;
    double* o = Xt.data() + (size_t) u * nt;
    for (int t = 0; t < nt; ++t) o[t] = xc[rows[t] - 1];
  }
  const double* B = beta.begin();
  for (int j = 0; j < L; ++j)
    for (int u = 0; u < m; ++u) Bt[(size_t) j * m + u] = B[(R_xlen_t) j * p + cols[u] - 1];
  if (may_have_nan_or_inf(Xt.data(), (R_xlen_t) nt * m) ||
      may_have_nan_or_inf(Bt.data(), (R_xlen_t) m * L)) return R_NilValue;
  const char* transN = "N"; const char* transT = "T";
  const double one = 1.0, zero = 0.0;
  const int ione = 1;
  if (L == 1) {
    F77_CALL(dgemv)(transN, &nt, &m, &one, Xt.data(), &nt, Bt.data(), &ione, &zero,
                    out.begin(), &ione FCONE);
  } else if (nt == 1) {
    F77_CALL(dgemv)(transT, &m, &L, &one, Bt.data(), &m, Xt.data(), &ione, &zero,
                    out.begin(), &ione FCONE);
  } else {
    F77_CALL(dgemm)(transN, transN, &nt, &L, &m, &one, Xt.data(), &nt, Bt.data(), &m,
                    &zero, out.begin(), &nt FCONE FCONE);
  }
  return out;
}

// Pointwise held-out losses from the linear predictors xb (n_test x L, the
// product above or R's sparse product): eta = (xb + a0[j]) + offset, the
// inverse link, then the loss of cv_measure before its weighted mean.
// link: 0 the linear predictor is the response (Gaussian), 1 binomial logit,
// 2 Poisson log. measure: 0 squared error, 1 absolute error, 2 binomial
// deviance, 3 Poisson deviance, 4 misclassification. Returns the n_test x L
// loss matrix. xb is modified in place (the caller passes a fresh matrix).
// [[Rcpp::export]]
SEXP cv_heldout_pointwise_cpp(Rcpp::NumericMatrix xb, Rcpp::NumericVector a0, SEXP offset,
                              Rcpp::NumericVector y, int link, int measure) {
  const int nt = xb.nrow(), L = xb.ncol();
  if (a0.size() != L || y.size() != nt) Rcpp::stop("cv_heldout_pointwise: dimensions do not match.");
  const double* off = nullptr;
  if (!Rf_isNull(offset)) {
    if (!Rf_isReal(offset) || XLENGTH(offset) != nt) Rcpp::stop("cv_heldout_pointwise: offset length.");
    off = REAL(offset);
  }
  double* z = xb.begin();
  for (int j = 0; j < L; ++j) {
    double* zj = z + (R_xlen_t) j * nt;
    for (int t = 0; t < nt; ++t) {
      double e = zj[t] + a0[j];
      if (off) e = e + off[t];
      double mu;
      switch (link) {
        case 0: mu = e; break;
        case 1: mu = logit_linkinv(e); break;
        case 2: { mu = std::exp(e); if (mu < DBL_EPSILON) mu = DBL_EPSILON; break; }
        default: Rcpp::stop("cv_heldout_pointwise: unknown link.");
      }
      const double yt = y[t];
      double v;
      switch (measure) {
        case 0: { const double d = yt - mu; v = d * d; break; }
        case 1: v = std::fabs(yt - mu); break;
        case 2: {
          double mc = mu < DBL_MIN ? DBL_MIN : mu;
          const double hi = 1.0 - DBL_EPSILON;
          if (mc > hi) mc = hi;
          volatile double a = yt * r_log(mc);
          volatile double c = (1.0 - yt) * std::log1p(-mc);
          const double s = a + c;
          v = -2.0 * s;
          break;
        }
        case 3: {
          const double mc = mu < 1e-10 ? 1e-10 : mu;
          volatile double ylogy = yt > 0 ? yt * r_log(yt / mc) : 0.0;
          const double r = yt - mc;
          const double s = ylogy - r;
          v = 2.0 * s;
          break;
        }
        case 4: v = ((mu > 0.5) != (yt == 1.0)) ? 1.0 : 0.0; break;
        default: Rcpp::stop("cv_heldout_pointwise: unknown measure.");
      }
      zj[t] = v;
    }
  }
  return xb;
}
