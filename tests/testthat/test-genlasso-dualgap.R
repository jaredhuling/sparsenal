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
