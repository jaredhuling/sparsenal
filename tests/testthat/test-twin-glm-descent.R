test_that("TWIN logit escapes an uphill proposal without exhausting the iteration budget", {
  # Checks of the coordinate-descent route, which solves the points that the
  # active-set Newton solver does not finish.
  withr::local_envvar(SSNAL_GLM_ACTIVE_NEWTON = "0")
  # A proposal can change the support and still point uphill at step zero.
  # Formerly the line search took a negligible step at each of 500 iterations
  # and repeated that calculation after each of 20 coordinate restarts.
  set.seed(456)
  n <- 1200L
  x <- matrix(rnorm(n * 240L), n)
  eta <- drop(x[, 1:24] %*% rep(c(.44, -.44), 12L))
  set.seed(862)
  y <- rbinom(n, 1L, plogis(eta))
  lambda <- .00075
  tau <- .15
  tol <- 1e-7
  fit <- sparsenal(x, y, family = "binomial", penalty = "twin.b",
                   lambda = lambda, tau = tau, tol = tol,
                   control = list(max_irls = 50L, sieve = FALSE))
  expect_true(all(fit$certified))
  expect_lte(fit$diagnostics$relative_local_gap, tol)
  expect_lt(fit$diagnostics$glm_outer, 100)
  expect_lt(fit$diagnostics$cd_sweeps, 5000)

  # Reconstruct both the objective and the score on the fitting scale.
  beta <- as.numeric(fit$beta)
  eta <- fit$a0[1] + drop(x %*% beta)
  b <- beta * fit$fit_spec$scale
  u <- abs(b) / tau
  rho <- ifelse(u < 1.5, 1 - (u - 1)^2, ifelse(u <= 2, (u - 2)^2 + .5, .5))
  obj <- mean(log1p(exp(eta)) - y * eta) + lambda * sum(rho)
  expect_equal(as.numeric(fit$objective), obj, tolerance = 1e-11)
  expect_lt(obj, .396041)
  score <- (plogis(eta) - y) / n
  g <- (drop(crossprod(x, score)) - fit$fit_spec$center * sum(score)) /
    fit$fit_spec$scale
  drho <- 2 / tau * ifelse(u < 1.5, 1 - u, pmin(u - 2, 0))
  err <- ifelse(b == 0, pmax(abs(g) - 2 * lambda / tau, 0),
                abs(g + lambda * sign(b) * drho))
  expect_lte(max(abs(sum(score)), err), tol)
})

test_that("a failed logit coordinate check can repair an already selected predictor", {
  skip_on_cran()
  # Checks of the coordinate-descent route, which solves the points that the
  # active-set Newton solver does not finish.
  withr::local_envvar(SSNAL_GLM_ACTIVE_NEWTON = "0")
  set.seed(263)
  n <- 1800L
  x <- Matrix::rsparsematrix(n, 360, .03)
  off <- runif(n, -.2, .2)
  w <- runif(n, .25, 2)
  w[1:8] <- 0
  eta <- off + .6 * x[, 2] - .5 * x[, 5] + .3 * x[, 11]
  y <- rbinom(n, 1, plogis(eta))
  fit <- sparsenal(x, y, weights = w, offset = off, family = "binomial",
                   penalty = "twin.b", lambda = c(.006, .003, .002),
                   control = list(sieve = FALSE), tol = 1e-7)
  expect_true(all(fit$certified))
  expect_lte(max(fit$diagnostics$relative_local_gap), 1e-7)
  expect_lt(fit$objective[3], .68585)
  # Recompute the state after several accepted moves and rejected trials.
  # The loss and the intercept score must refer to the returned predictor.
  b <- as.numeric(fit$beta[, 3])
  eta <- as.numeric(x %*% b) + fit$a0[3] + off
  u <- abs(b * fit$fit_spec$scale) / .15
  rho <- ifelse(u < 1.5, 1 - (u - 1)^2, ifelse(u <= 2, (u - 2)^2 + .5, .5))
  loss <- sum(w * (log1p(exp(eta)) - y * eta)) / sum(w)
  expect_equal(as.numeric(fit$objective[3]), loss + .002 * sum(rho), tolerance = 1e-11)
  expect_lt(abs(sum(w * (plogis(eta) - y)) / sum(w)), 1e-7)
  expect_equal(fit$diagnostics$cd_path_rejected[3], 0)
  expect_lt(fit$diagnostics$glm_outer[3], 100)
})
