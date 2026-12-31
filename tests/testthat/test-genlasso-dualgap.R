test_that("genlasso_dual_gap is a valid lower bound (weak duality) on wide trend and tall fused fits", {
  set.seed(20261014)
  n <- 60; p <- 120
  x <- matrix(rnorm(n * p), n, p)
  s <- rep(c(.02, -.03, .025, -.015) * 200 / p, each = p / 4)
  y <- drop(x %*% (cumsum(s) - mean(cumsum(s)))) + rnorm(n)
  D <- trendfilter_matrix(p, 2L)
  fit <- sparsenal(x, y, penalty = "genlasso", D = D, gamma = 0, nlambda = 12, tol = 1e-7)
  g <- genlasso_dual_gap(fit, x, y)
  expect_equal(nrow(g), length(fit$lambda))
  expect_equal(g$primal, fit$objective, tolerance = 1e-10)
  expect_true(all(g$gap >= -1e-9 * (1 + abs(g$primal))))
  expect_true(all(g$scale > 0 & g$scale <= 1))
  expect_true(all(g$residual < 1e-8))
  # The dual value at lambda j is below the primal objective at ANY beta for lambda j.
  B <- cbind(as.matrix(fit$beta), 0)
  for (j in seq_along(fit$lambda)) for (k in seq_len(ncol(B))) {
    Pk <- 0.5 * sum((y - x %*% B[, k])^2) + fit$lambda[j] * sum(abs(D %*% B[, k]))
    expect_lte(g$dual[j], Pk + 1e-9 * (1 + abs(Pk)))
  }

  x2 <- matrix(rnorm(300 * 40), 300, 40)
  y2 <- drop(x2 %*% rep(c(0, 1, -1, .5), each = 10)) + rnorm(300)
  f2 <- sparsenal(x2, y2, penalty = "genlasso", D = fusion_matrix_1d(40), gamma = 0, nlambda = 10, tol = 1e-9)
  g2 <- genlasso_dual_gap(f2, x2, y2)
  expect_true(all(g2$relative_gap >= -1e-12))
  expect_lt(max(g2$relative_gap), 1e-5)   # well-conditioned and tight tol: the gap certifies
})

test_that("genlasso_dual_gap bounds the error against the exact genlasso path", {
  skip_if_not_installed("genlasso")
  set.seed(7)
  n <- 150; p <- 50
  x <- matrix(rnorm(n * p), n, p)
  y <- drop(x %*% rep(c(0, 2, -1, 1, 0), each = 10)) + rnorm(n)
  D <- trendfilter_matrix(p, 2L)
  fit <- sparsenal(x, y, penalty = "genlasso", D = D, gamma = 0, nlambda = 8, tol = 1e-7)
  G <- genlasso::genlasso(y, x, as.matrix(D), minlam = min(fit$lambda))
  Bg <- as.matrix(stats::coef(G, lambda = fit$lambda)$beta)
  Pstar <- vapply(seq_along(fit$lambda), function(j)
    0.5 * sum((y - x %*% Bg[, j])^2) + fit$lambda[j] * sum(abs(D %*% Bg[, j])), 0)
  g <- genlasso_dual_gap(fit, x, y)
  expect_true(all(g$gap >= (fit$objective - Pstar) - 1e-8 * (1 + abs(Pstar))))
  expect_true(all(g$dual <= Pstar + 1e-8 * (1 + abs(Pstar))))
})

test_that("genlasso_dual_gap handles the signal approximator and rejects unsupported fits", {
  set.seed(11)
  p <- 80
  y <- rep(c(0, 1, -1, 0.5), each = 20) + rnorm(p, sd = 0.3)
  D <- fusion_matrix_1d(p)
  fit <- sparsenal(NULL, y, penalty = "genlasso", D = D, gamma = 0, nlambda = 6, tol = 1e-8)
  g <- genlasso_dual_gap(fit, NULL, y)
  expect_true(all(g$gap >= -1e-9 * (1 + abs(g$primal))))
  expect_lt(max(g$relative_gap), 1e-4)

  x <- matrix(rnorm(100 * 20), 100, 20); yy <- drop(x[, 1]) + rnorm(100)
  f_gamma <- sparsenal(x, yy, penalty = "genlasso", D = fusion_matrix_1d(20), gamma = 0.5, nlambda = 3)
  expect_error(genlasso_dual_gap(f_gamma, x, yy), "gamma = 0")
  f_bin <- sparsenal(x, as.numeric(yy > 0), family = "binomial", penalty = "genlasso",
                     D = fusion_matrix_1d(20), nlambda = 3)
  expect_error(genlasso_dual_gap(f_bin, x, as.numeric(yy > 0)), "Gaussian")
  f_lasso <- sparsenal(x, yy, nlambda = 3)
  expect_error(genlasso_dual_gap(f_lasso, x, yy), "genlasso")
})

test_that("the dual projection retains nearly dependent unpenalized directions", {
  set.seed(9)
  X <- matrix(rnorm(120), 30)
  h <- rnorm(30)
  y <- rnorm(30)
  D <- cbind(Matrix::Diagonal(2), -Matrix::Diagonal(2))
  fit <- list(penalty = "genlasso", D = D, beta = matrix(0, 4, 2), lambda = c(100, 1))
  for (eps in c(0, 1e-9, 1e-6)) {
    X[, 4] <- X[, 1] + X[, 3] - X[, 2] + eps * h
    g <- genlasso_dual_gap(fit, X, y)
    # A least squares fit with D beta = 0 gives a primal upper bound.
    Z <- X[, 1:2] + X[, 3:4]
    upper <- 0.5 * sum(qr.resid(qr(Z, tol = 1e-13), y)^2)
    expect_lt(max(g$residual), 1e-10)
    expect_lte(max(g$dual), upper + 1e-5)
  }
  expect_equal(genlasso_dual_gap(fit, X[1:2, ], y[1:2])$dual, c(0, 0))
})

test_that("the thin left singular basis handles redundant contrast rows", {
  D <- rbind(fusion_matrix_1d(8), fusion_matrix_1d(8))
  fit <- list(penalty = "genlasso", D = D, beta = matrix(0, 8, 1), lambda = 100)
  g <- genlasso_dual_gap(fit, NULL, 1:8)
  expect_equal(g$dual, 0.5 * sum((1:8 - 4.5)^2), tolerance = 1e-10)
  expect_lt(g$residual, 1e-10)
})

test_that("the dual projection and primal loss use the same small free directions", {
  set.seed(319317)
  X <- matrix(rnorm(320), 80)
  X[, 2] <- X[, 1] + 1e-12 * X[, 2]
  # The difference is exact here. The two nearly identical columns
  # are unpenalized and the true minimum is attained at the given b.
  b <- c(-1, 1, 0, 0) * 2^40
  y <- (X[, 2] - X[, 1]) * 2^40
  D <- cbind(Matrix::Matrix(0, 2, 2, sparse = TRUE), Matrix::Diagonal(2))
  f <- list(penalty = "genlasso", D = D, beta = cbind(0, b, b / 2), lambda = rep(100, 3))
  for (x in list(X, Matrix::Matrix(X, sparse = TRUE))) {
    g <- genlasso_dual_gap(f, x, y)
    expect_lte(max(g$dual), 1e-10)
    expect_equal(g$primal, sum(y^2) * c(0.5, 0, 0.125), tolerance = 1e-11)
    expect_lt(max(g$residual), 1e-10)
  }
  # A nonzero residual outside the free span yields a useful bound.
  u <- qr.resid(qr(cbind(X[, 1], y, X[, 3:4])), rnorm(nrow(X)))
  g <- genlasso_dual_gap(f, X, y + u)
  expect_equal(g$dual, rep(sum(u^2) / 2, 3), tolerance = 1e-10)
})

test_that("an unresolved free projection falls back to a feasible dual value", {
  set.seed(139091)
  X <- matrix(rnorm(160), 40)
  X[, 3] <- -(X[, 1] + 2 * X[, 2]) + 1e-12 * X[, 3]
  D <- Matrix::Matrix(rbind(c(-2, 1, 0, 0), c(-1, 0, 1, 0), c(0, 0, 0, 1)),
                      sparse = TRUE)
  f <- list(penalty = "genlasso", D = D, beta = matrix(0, 4, 1), lambda = 100)
  g <- genlasso_dual_gap(f, X, rnorm(40))
  expect_equal(g$dual, 0, tolerance = 1e-12)
  expect_equal(g$gap, g$primal, tolerance = 1e-12)
})

test_that("the Gaussian dual applies only to the identity link without an intercept", {
  # Both Gaussian log and inverse fits report family = "gaussian".
  # A fitted object may also record the link in its family or fit specification.
  f <- list(penalty = "genlasso", family = "gaussian", beta = matrix(0, 4, 1),
            D = fusion_matrix_1d(4), lambda = 1)
  x <- diag(4)
  for (link in c("log", "inverse")) {
    expect_error(genlasso_dual_gap(c(f, list(link = link)), x, 1:4), "identity link")
    g <- f
    g$fit_spec <- list(family = gaussian(link))
    expect_error(genlasso_dual_gap(g, x, 1:4), "identity link")
    g$family <- g$fit_spec$family
    expect_error(genlasso_dual_gap(g, x, 1:4), "identity link")
  }
  f$fit_spec <- list(family = gaussian(), intercept = TRUE)
  expect_error(genlasso_dual_gap(f, x, 1:4), "no intercept")
})
