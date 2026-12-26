test_that("lambda_max is the smallest lambda giving the all-zero solution", {
  set.seed(3)
  X <- matrix(rnorm(60 * 5), 60, 5); y <- rnorm(60)
  s <- standardize_inputs(X, y)
  n <- nrow(X)
  A <- s$Xs / sqrt(n); b <- s$yc / sqrt(n)
  lmax <- lambda_max(A, b)
  expect_equal(lmax, max(abs(crossprod(s$Xs, s$yc))) / n, tolerance = 1e-12)
  # matches glmnet's lambda[1]
  skip_if_not_installed("glmnet")
  g <- glmnet::glmnet(X, y, alpha = 1, standardize = TRUE, intercept = TRUE)
  expect_equal(lmax, g$lambda[1], tolerance = 1e-6)
})

test_that("make_lambda_path is log-spaced, decreasing, starts at lambda_max", {
  path <- make_lambda_path(lambda_max = 2, lambda_min_ratio = 1e-3, nlambda = 100)
  expect_length(path, 100)
  expect_equal(path[1], 2)
  expect_equal(path[100], 2 * 1e-3, tolerance = 1e-12)
  expect_true(all(diff(path) < 0))
  # equal ratios on log scale
  expect_equal(sd(diff(log(path))), 0, tolerance = 1e-12)
})
