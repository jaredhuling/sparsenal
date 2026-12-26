test_that("type='coefficients' equals coef(), with and without s", {
  set.seed(1); n <- 120; p <- 15
  x <- matrix(rnorm(n * p), n, p)
  y <- x[, 1] - 0.7 * x[, 2] + rnorm(n)
  fit <- sparsenal(x, y, penalty = "lasso")
  # full path, newx omitted entirely
  expect_identical(predict(fit, type = "coefficients"), coef(fit))
  # with numeric s
  sv <- stats::median(fit$lambda)
  expect_identical(predict(fit, s = sv, type = "coefficients"), coef(fit, s = sv))
})

test_that("type='nonzero' returns per-lambda predictor index sets, no newx", {
  set.seed(2); n <- 120; p <- 15
  x <- matrix(rnorm(n * p), n, p)
  y <- x[, 1] - 0.7 * x[, 2] + rnorm(n)
  fit <- sparsenal(x, y, penalty = "lasso")
  nz <- predict(fit, type = "nonzero")
  expect_type(nz, "list")
  expect_length(nz, length(fit$lambda))
  # each element equals which(beta[, j] != 0), intercept excluded
  for (j in seq_along(fit$lambda))
    expect_identical(nz[[j]], which(fit$beta[, j] != 0))
  # named by lambda
  expect_identical(names(nz), as.character(fit$lambda))
  # single s -> length-1 list
  sv <- fit$lambda[5]
  nz1 <- predict(fit, s = sv, type = "nonzero")
  expect_length(nz1, 1L)
  expect_identical(nz1[[1]], which(fit$beta[, 5] != 0))
})

test_that("type='class' for binomial equals thresholded response", {
  set.seed(3); n <- 200; p <- 12
  x <- matrix(rnorm(n * p), n, p)
  eta <- 0.5 * x[, 1] - 0.5 * x[, 2]
  y <- rbinom(n, 1, plogis(eta))
  fit <- sparsenal(x, y, family = "binomial", penalty = "lasso")
  cl <- predict(fit, x, type = "class")
  resp <- predict(fit, x, type = "response")
  expect_equal(cl, 1 * (resp > 0.5))
  expect_true(all(cl %in% c(0, 1)))
  expect_identical(dim(cl), c(nrow(x), length(fit$lambda)))
})

test_that("type='class' errors for non-binomial families", {
  set.seed(4); n <- 120; p <- 10
  x <- matrix(rnorm(n * p), n, p)
  yg <- x[, 1] + rnorm(n)
  fitg <- sparsenal(x, yg, penalty = "lasso")
  expect_error(predict(fitg, x, type = "class"), "binomial")
  yp <- rpois(n, exp(pmin(0.3 * x[, 1], 5)))
  fitp <- sparsenal(x, yp, family = "poisson", penalty = "lasso")
  expect_error(predict(fitp, x, type = "class"), "binomial")
  ya <- rgamma(n, shape = 2, rate = 2 / exp(pmin(0.5 + 0.2 * x[, 1], 4)))
  fita <- sparsenal(x, ya, family = Gamma("log"), penalty = "lasso")
  expect_error(predict(fita, x, type = "class"), "binomial")
})

test_that("s selects the same column across types", {
  set.seed(5); n <- 120; p <- 15
  x <- matrix(rnorm(n * p), n, p)
  y <- x[, 1] - 0.7 * x[, 2] + rnorm(n)
  fit <- sparsenal(x, y, penalty = "lasso")
  sv <- fit$lambda[7]
  co <- predict(fit, s = sv, type = "coefficients")   # (Intercept)+p x 1
  nz <- predict(fit, s = sv, type = "nonzero")[[1]]
  # coef's predictor rows (drop intercept) agree with column 7's beta
  expect_equal(as.numeric(co[-1, 1]), fit$beta[, 7])
  expect_identical(nz, which(fit$beta[, 7] != 0))
})

test_that("non-canonical link response is unchanged (regression guard)", {
  set.seed(6); n <- 150; p <- 12
  x <- matrix(rnorm(n * p), n, p)
  eta <- 0.5 * x[, 1] - 0.5 * x[, 2]
  y <- rbinom(n, 1, plogis(eta))
  fit <- sparsenal(x, y, family = binomial("probit"), penalty = "lasso")
  resp <- predict(fit, x, type = "response")
  lp <- predict(fit, x, type = "link")
  expect_equal(resp, binomial("probit")$linkinv(lp))
})
