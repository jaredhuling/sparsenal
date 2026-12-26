test_that("the Huber audit does not depend on the units of an unpenalized predictor", {
  set.seed(31)
  n <- 40; p <- 4
  x <- matrix(rnorm(n * p), n, p); y <- rnorm(n); w <- rep(c(.5, 1, 2, 4), n / 4)
  D <- Matrix::Matrix(cbind(0, 0, diag(p - 1)), sparse = TRUE)   # intercept and column 1 unpenalized
  beta <- c(.2, .3, -.1, .05, 0)                                  # arbitrary, not optimal
  audit_in <- function(a) {
    X <- Matrix::Matrix(cbind(1, x %*% diag(c(a, rep(1, p - 1)))), sparse = TRUE)
    b <- beta; b[2] <- beta[2] / a                                 # same fitted values
    r <- y - as.numeric(X %*% b)
    sparsenal:::.robust_audit(X, y, D, b, sparsenal:::.robust_soft_threshold(r, 1), w,
      lambda = .4, delta = 1)
  }
  a1 <- audit_in(1); a100 <- audit_in(100)
  expect_equal(a100$stationarity, 100 * a1$stationarity, tolerance = 1e-10)
  expect_equal(a100$stationarity_scaled, a1$stationarity_scaled, tolerance = 1e-10)
  expect_equal(a100$kkt, a1$kkt, tolerance = 1e-10)
  expect_gt(a1$kkt, 1e-3)                                        # the residual is exercised
  expect_equal(sparsenal:::.robust_column_scale(Matrix::Matrix(cbind(1, 0, 3 * x[, 1]), sparse = TRUE), w),
    c(1, 1, 3 * sqrt(sum(w * x[, 1]^2) / sum(w))))
})
