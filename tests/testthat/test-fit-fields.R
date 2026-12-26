gd <- function(seed = 1, n = 120, p = 10) {
  set.seed(seed); x <- matrix(rnorm(n * p), n, p)
  list(x = x, y = as.numeric(x %*% c(2, -1.5, 1, rep(0, p - 3))) + rnorm(n))
}

test_that("gaussian lasso fit carries penalty/deviance/kkt/nulldev", {
  d <- gd(); fit <- sparsenal(d$x, d$y, penalty = "lasso")
  expect_identical(fit$penalty, "lasso")
  expect_length(fit$deviance, length(fit$lambda))
  expect_length(fit$kkt, length(fit$lambda))
  expect_true(is.numeric(fit$nulldev) && fit$nulldev > 0)
  # deviance == original-scale RSS = colSums((y - fitted)^2)
  fitted <- predict(fit, d$x, type = "link")
  rss <- colSums((d$y - fitted)^2)
  expect_equal(fit$deviance, rss, tolerance = 1e-6)
  # kkt is the converged relative residual
  expect_true(max(fit$kkt) < 1e-5)
})

test_that("nulldev == null-model RSS for gaussian", {
  d <- gd(); fit <- sparsenal(d$x, d$y, penalty = "lasso")
  expect_equal(fit$nulldev, sum((d$y - mean(d$y))^2), tolerance = 1e-8)
})

test_that("GLM and non-convex fits carry penalty and nulldev", {
  d <- gd(); yb <- rbinom(nrow(d$x), 1, plogis(d$y - mean(d$y)))
  fb <- sparsenal(d$x, yb, family = "binomial", penalty = "lasso")
  expect_identical(fb$penalty, "lasso")
  expect_true(fb$nulldev > 0)
  fm <- sparsenal(d$x, d$y, penalty = "mcp")
  expect_identical(fm$penalty, "mcp")
  expect_true(fm$nulldev > 0)
})
