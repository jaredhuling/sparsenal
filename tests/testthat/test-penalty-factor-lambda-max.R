test_that("Gaussian lambda head profiles zero-factor variables", {
  set.seed(1001)
  n <- 160
  x1 <- as.numeric(scale(rnorm(n), scale = FALSE))
  x2 <- as.numeric(scale(0.85 * x1 + rnorm(n, sd = 0.5), scale = FALSE))
  # Make the marginal penalized score nearly zero while its score conditional
  # on the unpenalized coordinate is substantial.
  y <- x1 - x2 * drop(crossprod(x2, x1) / crossprod(x2)) +
    0.05 * rnorm(n)
  x <- cbind(x1, x2)

  s <- sparsenal:::standardize_inputs(x, y)
  A <- s$Xs / sqrt(n)
  b <- s$yc / sqrt(n)
  pf <- sparsenal:::.resolve_penalty_factor(c(0, 1), 2)
  residual <- qr.resid(qr(A[, 1, drop = FALSE]), b)
  expected <- abs(drop(crossprod(A[, 2], residual))) / pf[2]
  marginal <- abs(drop(crossprod(A[, 2], b))) / pf[2]

  expect_gt(expected, 20 * marginal)
  expect_equal(sparsenal:::lambda_max(A, b, pf), expected,
               tolerance = 1e-12)

  fit <- sparsenal(x, y, penalty = "lasso", penalty.factor = c(0, 1),
                   nlambda = 5, control = list(fdev = 0, devmax = 2))
  expect_equal(fit$lambda[1], expected, tolerance = 1e-12)
  expect_gt(abs(fit$beta[1, 1]), 0)
  expect_equal(unname(fit$beta[2, 1]), 0, tolerance = 1e-8)
})

test_that("Gaussian lambda head handles dependent zero-factor variables", {
  set.seed(1003)
  A <- matrix(rnorm(240), 80, 3)
  A[, 2] <- 2 * A[, 1]
  b <- rnorm(80)
  pf <- c(0, 0, 1)
  residual <- qr.resid(qr(A[, 1:2, drop = FALSE]), b)
  expected <- abs(drop(crossprod(A[, 3], residual)))

  expect_equal(sparsenal:::lambda_max(A, b, pf), expected,
               tolerance = 1e-12)
})

test_that("binomial lambda head profiles zero-factor variables", {
  set.seed(1002)
  n <- 300
  x1 <- rnorm(n)
  x2 <- 0.9 * x1 + rnorm(n, sd = 0.5)
  x <- cbind(x1, x2)
  y <- rbinom(n, 1, plogis(1.2 * x1 - 1.1 * x2))

  xs <- sparsenal:::standardize_inputs(x, y)$Xs
  pf <- sparsenal:::.resolve_penalty_factor(c(0, 1), 2)
  spec <- sparsenal:::glm_family_spec(binomial())
  head_fit <- glm.fit(cbind(1, xs[, 1]), y, family = binomial(),
                      control = glm.control(epsilon = 1e-12, maxit = 100))
  expected <- abs(drop(crossprod(xs[, 2], y - head_fit$fitted.values)) / n) /
    pf[2]

  got <- sparsenal:::glm_lambda_max(
    xs, y, spec, rep(1, n), rep(0, n), pf
  )
  expect_equal(got, expected, tolerance = 1e-10)

  fit <- sparsenal(x, y, family = "binomial", penalty = "lasso",
                   penalty.factor = c(0, 1), nlambda = 5,
                   control = list(fdev = 0, devmax = 2))
  expect_equal(fit$lambda[1], expected, tolerance = 1e-10)
  expect_gt(abs(fit$beta[1, 1]), 0)
  expect_equal(unname(fit$beta[2, 1]), 0, tolerance = 1e-7)
})
