# Gaussian group MCP by Newton steps on the nonzero groups (glm_group_newton.h).

test_that("wide Gaussian group MCP points are certified and stationary", {
  set.seed(20270701)
  n <- 100; p <- 300
  x <- matrix(rnorm(n * p), n)
  g <- sample(rep(seq_len(p / 3), 3))
  on <- g %in% 1:3
  y <- as.numeric(x[, on] %*% rnorm(sum(on))) + rnorm(n)
  fit <- sparsenal(x, y, penalty = "groupmcp", groups = g, nlambda = 30, lambda.min.ratio = 0.05)
  expect_true(all(fit$certified))
  # The conditions of the original problem: the score of a zero group is at
  # most lambda sqrt(3) in norm, that of a nonzero group matches the penalty.
  s <- sqrt(colMeans(sweep(x, 2, colMeans(x))^2))
  z <- sweep(sweep(x, 2, colMeans(x)), 2, s, "/")
  worst <- 0
  for (k in seq_along(fit$lambda)) {
    b <- as.numeric(fit$beta[, k]) * s
    h <- as.numeric(crossprod(z, y - mean(y) - z %*% b)) / n
    for (j in seq_len(p / 3)) {
      i <- g == j; t <- sqrt(sum(b[i]^2)); l <- fit$lambda[k] * sqrt(3)
      v <- if (t == 0) max(0, sqrt(sum(h[i]^2)) - l) else max(abs(h[i] - max(l - t / fit$gamma, 0) * b[i] / t))
      worst <- max(worst, v)
    }
  }
  expect_lt(worst, 1e-5)
})

test_that("block coordinate descent gives the same well separated solution", {
  set.seed(20270711)
  n <- 150; p <- 300
  x <- matrix(rnorm(n * p), n)
  g <- rep(seq_len(p / 3), each = 3)
  y <- as.numeric(x[, 1:6] %*% rep(c(2, -2), 3)) + 0.3 * rnorm(n)
  run <- function() sparsenal(x, y, penalty = "groupmcp", groups = g, nlambda = 15, lambda.min.ratio = 0.2, tol = 1e-9)
  new <- run()
  old <- withr::with_envvar(c(SSNAL_GROUP_MCP_NEWTON = "0"), run())
  expect_equal(new$lambda, old$lambda)
  k <- length(new$lambda)
  expect_equal(as.numeric(new$beta[, k]), as.numeric(old$beta[, k]), tolerance = 1e-6)
})

test_that("path stopping rules are the same as for block coordinate descent", {
  set.seed(20270721)
  x <- matrix(rnorm(80 * 300), 80)
  g <- rep(1:100, each = 3)
  y <- as.numeric(x[, 1:6] %*% rep(c(2, -2), 3)) + 0.1 * rnorm(80)
  run <- function(...) sparsenal(x, y, penalty = "groupmcp", groups = g, nlambda = 40, ...)
  for (a in list(list(), list(dfmax = 5))) {
    new <- do.call(run, a)
    old <- withr::with_envvar(c(SSNAL_GROUP_MCP_NEWTON = "0"), do.call(run, a))
    expect_equal(length(new$lambda), length(old$lambda))
  }
})
