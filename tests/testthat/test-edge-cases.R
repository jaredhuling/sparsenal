test_that("single predictor (p = 1) works", {
  set.seed(61)
  X <- matrix(rnorm(50), 50, 1); y <- 2 * X[, 1] + rnorm(50)
  fit <- sparsenal(X, y, control = list(engine = "R", fdev = 0, devmax = 2), nlambda = 10,
                   dfmax = -1L, pmax = -1L)
  expect_equal(dim(fit$beta), c(1, 10))
  expect_equal(fit$beta[, 1], 0, tolerance = 1e-6)
})

test_that("n < p (underdetermined) runs and stays at a small KKT residual", {
  set.seed(62)
  n <- 30; p <- 60
  X <- matrix(rnorm(n * p), n, p); y <- rnorm(n)
  fit <- sparsenal(X, y, control = list(engine = "R", fdev = 0, devmax = 2), nlambda = 15, tol = 1e-8,
                   dfmax = -1L, pmax = -1L)
  s <- sparsenal:::standardize_inputs(X, y)
  A <- s$Xs / sqrt(n); b <- s$yc / sqrt(n)
  pen <- sparsenal:::lasso_penalty()
  for (j in seq_along(fit$lambda)) {
    expect_lt(pen$kkt_residual(fit$beta[, j] * s$scale, A, b, fit$lambda[j]), 1e-4)
  }
})

test_that("constant column does not produce NaN", {
  set.seed(63)
  X <- cbind(rnorm(40), rep(1, 40), rnorm(40)); y <- rnorm(40)
  fit <- sparsenal(X, y, control = list(engine = "R", fdev = 0, devmax = 2), nlambda = 8,
                   dfmax = -1L, pmax = -1L)
  expect_false(any(is.na(fit$beta)))
  expect_equal(fit$beta[2, ], rep(0, 8))   # zero-variance column dropped to 0
})

test_that("collinear columns run without error", {
  set.seed(64)
  z <- rnorm(50); X <- cbind(z, z + 1e-6 * rnorm(50), rnorm(50)); y <- z + rnorm(50)
  expect_silent(sparsenal(X, y, control = list(engine = "R"), nlambda = 8))
})
