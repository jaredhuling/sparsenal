
test_that("sparse regressions on graphs match dense ones with and without stored columns", {
  skip_if_not_installed("withr")
  set.seed(20261225)
  k <- 12L
  p <- k^2
  v <- matrix(seq_len(p), k)
  D <- graph_diff_matrix(rbind(cbind(as.vector(v[-k, ]), as.vector(v[-1, ])),
                               cbind(as.vector(v[, -k]), as.vector(v[, -1]))), p)
  beta <- as.vector(outer(1:k, 1:k, function(i, j) (i > 6) - (j > 8)))
  for (n in c(100L, 500L)) {
    X <- Matrix::rsparsematrix(n, p, .06)
    y <- as.numeric(X %*% beta) + rnorm(n)
    for (gamma in c(0, .3)) {
      fit <- function(x) sparsenal(x, y, penalty = "genlasso", D = D, gamma = gamma, nlambda = 12,
                                   lambda.min.ratio = .01, control = list(fdev = 0, devmax = 2))
      a <- fit(X)
      b <- fit(as.matrix(X))
      old <- withr::with_envvar(c(SSNAL_NO_GAUSSIAN_FACE = "1"), fit(X))
      label <- paste(n, gamma)
      expect_true(all(a$certified & b$certified & old$certified), info = label)
      expect_true(all(a$diagnostics$solver_route == "genlasso-predictor"), info = label)
      expect_equal(a$objective, b$objective, tolerance = 1e-9, info = label)
      expect_equal(a$objective, old$objective, tolerance = 1e-6, info = label)
      if (n > p) expect_equal(as.matrix(a$beta), as.matrix(b$beta), tolerance = 1e-6, info = label)
    }
  }
})

test_that("wide Gaussian fused lasso paths on chains use the active-set solver by default", {
  set.seed(20261226)
  n <- 40L
  p <- 100L
  x <- matrix(rnorm(n * p), n)
  y <- as.numeric(x %*% rep(c(0, 1, -.5, .5), each = p / 4)) + rnorm(n)
  D <- fusion_matrix_1d(p)
  a <- sparsenal(x, y, penalty = "genlasso", D = D, nlambda = 30)
  b <- sparsenal(x, y, penalty = "genlasso", D = D, nlambda = 30, control = list(sieve = TRUE))
  expect_true(all(a$certified & b$certified))
  expect_true(all(a$diagnostics$solver_route == "genlasso-predictor"))
  expect_equal(a$objective, b$objective, tolerance = 1e-7)
})
