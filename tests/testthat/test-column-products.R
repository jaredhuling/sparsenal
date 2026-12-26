test_that("iterative GLM refits agree with dense solves for sparse weighted predictors", {
  # With 60 unpenalized predictors, n * (60 + 1)^2 exceeds the
  # iterative threshold for this sparse design. The dense design meets the direct-solve threshold.
  set.seed(6851)
  n <- 1600L
  p <- 480L
  x <- Matrix::rsparsematrix(n, p, .025)
  x[, 1] <- runif(n, .4, 1)
  x[, 100] <- 0
  w <- runif(n, .2, 2)
  w[1:10] <- 0
  off <- runif(n, -.1, .1)
  y <- rpois(n, exp(.2 + off + .35 * as.numeric(x[, 2])))
  fit <- function(a) sparsenal(a, y, family = "poisson", penalty = "mcp",
    penalty.factor = c(rep(0, 60), rep(1, p - 60)), gamma = 3, weights = w,
    offset = off, lambda = c(.25, .18), tol = 1e-7)
  f <- fit(x)
  g <- fit(as.matrix(x))
  expect_true(all(f$certified & g$certified))
  expect_equal(f$objective, g$objective, tolerance = 1e-7)
  expect_equal(as.matrix(f$beta), as.matrix(g$beta), tolerance = 1e-6)
  expect_equal(f$a0, g$a0, tolerance = 1e-6)
})

test_that("centered curvature and score calculations handle weights and empty columns", {
  set.seed(380)
  n <- 240L
  x <- Matrix::rsparsematrix(n, 24L, .2)
  x[, 2] <- 0
  x[, 3] <- runif(n, 1, 2)
  w <- rep(c(1, 0, .5, 1.5), length.out = n)
  off <- runif(n, -.15, .15)
  y <- rbinom(n, 1, plogis(off + as.numeric(x[, 1])))
  for (pen in c("sgl", "twin.b", "ssl")) {
    args <- switch(pen,
      sgl = list(groups = rep(1:6, each = 4), alpha = .25, lambda = c(.1, .05)),
      twin.b = list(lambda = c(.02, .008)),
      ssl = list(lambda1 = 1, lambda0 = c(3, 12)))
    fit <- function(a) do.call(sparsenal, c(list(x = a, y = y, penalty = pen,
      family = "binomial", weights = w, offset = off, tol = 1e-9), args))
    f <- fit(x)
    g <- fit(as.matrix(x))
    expect_true(all(f$certified & g$certified), info = pen)
    expect_equal(f$objective, g$objective, tolerance = 1e-7, info = pen)
    expect_equal(as.matrix(f$beta), as.matrix(g$beta), tolerance = 1e-6, info = pen)
    expect_equal(f$a0, g$a0, tolerance = 1e-6, info = pen)
  }
})

test_that("weighted GLM group updates agree with explicit copies of shared columns", {
  set.seed(263)
  n <- 360L
  x <- matrix(rnorm(n * 12), n)
  x[x < .25] <- 0
  offset <- runif(n, -.2, .2)
  w <- runif(n, .25, 2)
  w[1:8] <- 0
  eta <- offset + .6 * x[, 2] - .5 * x[, 5] + .3 * x[, 11]
  y <- rpois(n, exp(eta))
  groups <- list(1:5, 3:7, 5:9, 8:12)
  j <- unlist(groups)
  fit <- function(a, g) sparsenal(a, y, family = "poisson", penalty = "sgl",
    weights = w, offset = offset, groups = g, alpha = .25, control = list(sieve = FALSE),
    lambda = c(.16, .08, .04), tol = 1e-8)
  implicit <- fit(Matrix::Matrix(x, sparse = TRUE), groups)
  explicit <- fit(x[, j], rep(seq_along(groups), lengths(groups)))
  expect_true(all(implicit$certified & explicit$certified))
  expect_equal(as.numeric(implicit$objective), as.numeric(explicit$objective),
               tolerance = 1e-7)
  expect_equal(as.numeric(implicit$a0), as.numeric(explicit$a0), tolerance = 1e-6)
  expect_equal(as.numeric(implicit$beta),
               as.numeric(rowsum(as.matrix(explicit$beta), j)), tolerance = 1e-6)
})
