test_that("lasso penalty: prox is soft-thresholding", {
  pen <- lasso_penalty()
  v <- c(-3, -0.5, 0.2, 2)
  expect_equal(pen$prox(v, t = 1), c(-2, 0, 0, 1))
})

test_that("lasso penalty: active set marks coordinates above threshold", {
  pen <- lasso_penalty()
  v <- c(-3, -0.5, 0.2, 2)
  expect_equal(pen$active(v, t = 1), c(TRUE, FALSE, FALSE, TRUE))
})

test_that("lasso penalty: value is lambda * L1 norm", {
  pen <- lasso_penalty()
  expect_equal(pen$value(c(-2, 0, 1), lambda = 0.5), 0.5 * 3)
})

test_that("lasso penalty: kkt_residual is ~0 at a known optimum", {
  # With A = I, b given, the lasso solution is soft(b, lambda).
  set.seed(11)
  n <- 8; A <- diag(n); b <- rnorm(n); lambda <- 0.3
  pen <- lasso_penalty()
  x <- pen$prox(b, lambda)             # exact optimum when A = I
  R <- pen$kkt_residual(x, A, b, lambda)
  expect_lt(R, 1e-10)
})

test_that("the tall-design Gram attempt hands slow points to the dual path", {
  withr::local_envvar(SSNAL_LASSO_DESIGN = "0")   # the engine under test, not the working-set lasso path
  # A correlated tall design whose late path points the Gram-space solver
  # approaches slowly at tol = 1e-8 (78 outer iterations at one point
  # without the budget). The seed was chosen to reproduce the slow points.
  set.seed(20261112)
  n <- 1500; p <- 400
  x <- sqrt(0.1) * matrix(rnorm(n * p), n, p) + sqrt(0.9) * rnorm(n)
  y <- drop(x[, 1:20] %*% rnorm(20)) + rnorm(n, sd = 2)
  fit <- sparsenal(x, y, nlambda = 50, lambda.min.ratio = 1e-3, tol = 1e-8)
  expect_true(all(fit$certified))
  expect_lte(max(fit$diagnostics$ssnal_outer), 40)
  expect_gt(sum(fit$diagnostics$gram_prefix_rejected), 0)
})
