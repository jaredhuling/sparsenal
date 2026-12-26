test_that("standardize_inputs centers/scales like glmnet's population sd", {
  set.seed(1)
  X <- matrix(rnorm(50 * 3), 50, 3)
  y <- rnorm(50)
  s <- standardize_inputs(X, y)
  # centered
  expect_equal(colMeans(s$Xs), c(0, 0, 0), tolerance = 1e-12)
  expect_equal(mean(s$yc), 0, tolerance = 1e-12)
  # population sd scaling: each column has mean(x^2) == 1
  expect_equal(colMeans(s$Xs^2), c(1, 1, 1), tolerance = 1e-12)
  # recorded centers/scales recover original
  Xrecon <- sweep(sweep(s$Xs, 2, s$scale, "*"), 2, s$center, "+")
  expect_equal(Xrecon, X, tolerance = 1e-10)
})

test_that("unstandardize_coefs maps standardized beta back to original scale", {
  set.seed(2)
  X <- matrix(rnorm(40 * 2), 40, 2); y <- rnorm(40)
  s <- standardize_inputs(X, y)
  beta_std <- c(1.5, -0.7)
  out <- unstandardize_coefs(beta_std, s)
  # prediction on standardized scale equals prediction on original scale
  pred_std <- s$ybar + s$Xs %*% beta_std
  pred_orig <- out$a0 + X %*% out$beta
  expect_equal(as.numeric(pred_std), as.numeric(pred_orig), tolerance = 1e-10)
})
