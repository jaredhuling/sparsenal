# Duality-gap certificates when the unpenalized columns are linearly dependent
# (November 2026). The dual point needs the residual
# projected off those columns; a least-squares solve on rank-deficient columns
# does not give an orthogonal residual. Seeds: 20261102 + 1800 (task 18h) +
# 100 (the review's lasso probe) + the case index.

test_that("the lasso gap is correct with linearly dependent zero-penalty columns", {
  # six unpenalized columns of rank five (x6 = x1 + x2 - x3)
  set.seed(20261102L + 1800L + 100L + 1L)
  n <- 100; p <- 60
  X <- matrix(rnorm(n * p), n, p)
  # Dyadic inputs make this an exact dependence in the stored matrix.
  # The rounded sum of arbitrary doubles need not be a linear combination.
  X[, 1:3] <- round(X[, 1:3] * 2^16) / 2^16
  X[, 6] <- X[, 1] + X[, 2] - X[, 3]
  y <- drop(X[, c(1:3, 10:14)] %*% rnorm(8)) + rnorm(n)
  pf <- c(rep(0, 6), rep(1, p - 6))
  f <- sparsenal(X, y, penalty = "lasso", penalty.factor = pf, standardize = FALSE,
                 nlambda = 8, tol = 1e-6)
  expect_true(all(is.finite(f$gap)))
  expect_true(all(f$gap <= 1e-6))
  expect_true(all(f$certified))
})

test_that("the group MCP gap is correct when more columns than observations are unpenalized", {
  # every group past its knot: U holds all 700 columns (> n = 500), A has rank
  # 300 with singular values from 1 to 1e-7, the projection takes the
  # conjugate gradient route, which does not reach rounding level on these
  # singular normal equations, and falls back to the QR basis of range(A_U)
  set.seed(20261102L + 1800L + 100L + 2L)
  n <- 500; G <- 175; k <- 4; p <- G * k; rk <- 300
  Ql <- qr.Q(qr(matrix(rnorm(n * rk), n, rk))); Qr <- qr.Q(qr(matrix(rnorm(p * rk), p, rk)))
  A <- Ql %*% (10^seq(0, -7, length.out = rk) * t(Qr)); b <- rnorm(n) / sqrt(n)
  gid <- rep(seq_len(G), each = k) - 1L
  lam <- 1e-4
  beta <- matrix(rnorm(p), p, 1)          # group norms about 2, far past the knot 3 lam
  s <- list(center = rep(0, p), scale = rep(1, p))
  cert <- .coef_certify_gaussian(A, s, b, lam, beta, 0,
                                 .coef_args("groupmcp", p, gid, rep(1, G), gamma = 3),
                                 1e-6, polish = FALSE)
  r <- drop(A %*% beta - b)
  xi0 <- r - drop(Ql %*% crossprod(Ql, r))   # r projected off range(A_U) = range(Ql)
  F <- 0.5 * sum(r^2) + G * 1.5 * lam^2
  # theta = 1 (no penalized group), so the gap is 1/2 ||r - xi0||^2
  expect_true(is.finite(cert$gap[1]))
  expect_equal(cert$gap[1], 0.5 * sum((r - xi0)^2) / F, tolerance = 1e-8)
})

test_that("the refinement reuses one projection basis per set of unpenalized columns", {
  # 80 columns past their knots (> n = 60) of a rank-40 design: every gap
  # evaluation needs the basis fallback. The refinement evaluates the gap at
  # many iterates with the same U; the basis is formed once per distinct U
  # (forming it again at every evaluation has no cap
  # on the number of iterations that made no progress).
  set.seed(20261102L + 1800L + 100L + 3L)
  n <- 60; G <- 50; k <- 4; p <- G * k; rk <- 40
  Ql <- qr.Q(qr(matrix(rnorm(n * rk), n, rk))); Qr <- qr.Q(qr(matrix(rnorm(p * rk), p, rk)))
  A <- Ql %*% (10^seq(0, -7, length.out = rk) * t(Qr)); b <- rnorm(n) / sqrt(n)
  gid <- rep(seq_len(G), each = k) - 1L
  beta <- matrix(0, p, 1); beta[1:80, 1] <- rnorm(80)
  s <- list(center = rep(0, p), scale = rep(1, p))
  cert <- .coef_certify_gaussian(A, s, b, 1e-4, beta, 0,
                                 .coef_args("groupmcp", p, gid, rep(1, G), gamma = 3),
                                 1e-6, polish = TRUE)
  expect_true(is.finite(cert$gap[1]))
  expect_gte(cert$projections, 10)
  expect_lte(cert$basis_factorizations, 2)
})
