test_that("predict errors on newx with the wrong number of columns", {
  set.seed(1); n <- 60; p <- 8
  x <- matrix(rnorm(n * p), n, p); y <- x[,1] - x[,2] + rnorm(n)
  fit <- sparsenal(x, y, penalty = "lasso")
  expect_error(predict(fit, x[, 1:5], type = "link"), "columns")
  expect_error(predict(fit, x[, 1:5], type = "response"), "columns")
  # coefficients / nonzero do not use newx and must still work with none:
  expect_silent(predict(fit, type = "nonzero"))
})

test_that("unsupported family/link error lists supported pairs", {
  set.seed(2); n <- 60; p <- 6
  x <- matrix(rnorm(n * p), n, p); y <- rpois(n, exp(pmin(0.2*x[,1], 5)))
  expect_error(sparsenal(x, y, family = quasipoisson(), penalty = "lasso"),
               "binomial.logit")
})
