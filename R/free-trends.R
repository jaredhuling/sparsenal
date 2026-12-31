# In a regression penalized by second or third differences, the
# unpenalized coefficient profiles are affine or quadratic. Work on the
# original predictor scale and keep every row of the supplied operator.
.free_trend_basis <- function(D, n, weights, intercept) {
  p <- ncol(D)
  # Equal spacings, with every row present. Verify both the support
  # and the coefficients. Other operators retain the usual solver.
  if (!nrow(D) || p > 128L || !((p - nrow(D)) %in% 2:3) ||
      length(D@x) != nrow(D) * (p - nrow(D) + 1L)) return(NULL)
  k <- p - nrow(D)
  j <- rep.int(seq_len(p), diff(D@p)) - D@i
  if (any(j <= 0L | j > k + 1L)) return(NULL)
  a <- D@x[match(seq_len(nrow(D)), D@i + 1L)]
  delta <- if (k == 2L) c(1, -2, 1) else c(1, -3, 3, -1)
  if (any(!is.finite(a) | abs(a) != 1) || any(D@x != a[D@i + 1L] * delta[j])) return(NULL)
  # Equally spaced anchors keep the interpolating polynomials
  # bounded on the interval. A power of two makes every entry an
  # exact binary fraction. The caller verifies D N = 0.
  stride <- 2^floor(log2((p - 1L) / (k - 1L)))
  left <- 1L + floor((p - 1L - stride * (k - 1L)) / 2)
  A <- left + (seq_len(k) - 1L) * stride
  t <- (seq_len(p) - A[2L]) / stride
  N <- if (k == 2L) cbind(-t, 1 + t) else
    cbind(t * (t - 1) / 2, 1 - t^2, t * (t + 1) / 2)
  if (n <= k + intercept || (length(weights) && sum(weights > 0) <= k + intercept))
    return(NULL)
  list(N = N, A = A)
}

.free_trend_product <- function(X, N, R, a) {
  p <- ncol(X)
  k <- ncol(N)
  # Form X N R before rounding the small free directions. Summing
  # N R first could discard the very contrast we want to recover.
  # Split each entry at 26 significant bits, so multiplication by
  # a dyadic basis entry (numerator below 2^16) is exact in binary64.
  unit <- 2^(floor(log2(pmax(abs(R), 1e-250))) - 25)
  hi <- round(R / unit) * unit
  pieces <- rbind(hi, R - hi)
  nr <- seq_len(nrow(pieces))
  W <- do.call(rbind, lapply(nr, function(i)
    tcrossprod(N[, (i - 1L) %% k + 1L], pieces[i, ])))
  .compensated_product(X[, rep(seq_len(p), length(nr)), drop = FALSE], W, a)
}

# The returned coefficients can be billions of units apart even when
# their differences vanish. Round a whole column on one binary grid.
# Conditional on the k consecutive anchors, a vector of k-th differences
# determines the other coefficients by integer summation.
.free_trend_round <- function(m, B, original) {
  step <- 2^(floor(log2(apply(abs(B), 2, max))) - 52)
  jj <- which(is.finite(step) & step > 1e-10)
  if (!length(jj)) return(B)
  k <- length(m$A)
  D <- diff(diag(nrow(B)), differences = k)
  A <- floor((nrow(B) - k) / 2) + seq_len(k)
  L <- setdiff(seq_len(nrow(B)), A)
  S <- round(solve(D[, L, drop = FALSE]))
  if (any(D[, L, drop = FALSE] %*% S != diag(length(L)))) return(B)
  grid <- step[jj]
  round_grid <- function(x) t(round(t(x) / grid) * grid)
  rhs <- round_grid(.compensated_product(D, original[, jj, drop = FALSE], numeric()))
  b <- round_grid(B[, jj, drop = FALSE])
  # The columns of S change only the specified differences.
  correction <- S %*% (rhs - .compensated_product(D, b, numeric()))
  b[L, ] <- b[L, , drop = FALSE] + correction

  # An integer-valued polynomial can now shift the slopes without
  # changing any rounded difference. Seek a small prediction error in
  # the k free directions by backward substitution with rounding.
  t <- seq_len(nrow(B)) - A[2L]
  P <- if (k == 2L) cbind(1, t) else cbind(1, t, t * (t - 1) / 2)
  x <- as.matrix(m$original)[m$ok, , drop = FALSE]
  H <- .compensated_product(x, P, numeric())
  if (!all(is.finite(H))) return(B)
  q <- qr(H, LAPACK = TRUE)
  R <- qr.R(q)
  shift <- -as.numeric(crossprod(m$shift, original[m$A, jj, drop = FALSE]))
  target <- .compensated_product(as.matrix(m$x)[m$ok, , drop = FALSE],
                                 original[, jj, drop = FALSE], shift)
  err <- target - .compensated_product(x, b, numeric())
  u <- crossprod(qr.Q(q), err)
  coef <- matrix(0, k, length(jj))
  for (i in k:1L) {
    z <- round(u[i, ] / (R[i, i] * grid))
    # Avoid very large shifts along nearly unobservable directions.
    z[!is.finite(z) | abs(z) > 2^16] <- 0
    coef[q$pivot[i], ] <- z * grid
    u <- u - tcrossprod(R[, i], z * grid)
  }
  B[, jj] <- b + P %*% coef
  B
}
