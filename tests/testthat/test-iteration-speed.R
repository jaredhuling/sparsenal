# Solver iteration counts. Each change has an environment off switch;
# the fits with the switch on and off must reach the same certified estimator
# (convex rungs and penalties: the same objective to solver precision;
# nonconvex: no certified point lost and no higher objective where both are
# certified at the same stationary point).

with_env <- function(vars, code) {
  old <- Sys.getenv(names(vars), unset = NA, names = TRUE)
  on.exit({
    for (key in names(old))
      if (is.na(old[[key]])) Sys.unsetenv(key) else do.call(Sys.setenv, as.list(old[key]))
  }, add = TRUE)
  do.call(Sys.setenv, as.list(vars))
  force(code)
}

ar1_design <- function(n, p, rho) {
  x <- matrix(stats::rnorm(n * p), n, p)
  for (j in 2:p) x[, j] <- rho * x[, j - 1] + sqrt(1 - rho^2) * x[, j]
  x
}

rel_gap <- function(a, b) max(abs(a - b) / pmax(abs(b), 1))

factor_design <- function(n, p) {
  z <- matrix(stats::rnorm(n * p), n, p)
  sqrt(0.5) * z + sqrt(0.5) * stats::rnorm(n)
}

test_that("GLM SSL sigma ramp fires and reaches the same certified rungs", {
  skip_on_cran()
  set.seed(26111410)
  n <- 80; p <- 500
  x <- factor_design(n, p)
  b <- numeric(p); b[1:10] <- stats::runif(10, 0.5, 1)
  eta <- drop(x %*% b)
  y <- stats::rbinom(n, 1, stats::plogis(2 * eta / stats::sd(eta)))
  fit <- function() suppressWarnings(sparsenal(x, y, family = "binomial", penalty = "ssl",
    lambda1 = 1, theta = 0.5, nlambda = 4))
  fit_on <- fit()
  fit_off <- with_env(c(SSNAL_SSL_GLM_SIGMA_RAMP = "0"), fit())
  # The ramp fired: fewer inner ALM steps than with the cap of 1.
  expect_lt(sum(fit_on$diagnostics$ssnal_outer), 0.9 * sum(fit_off$diagnostics$ssnal_outer))
  expect_identical(fit_on$certified, fit_off$certified)
  ok <- fit_on$certified & fit_off$certified
  expect_true(any(ok))
  expect_lt(rel_gap(fit_on$objective[ok], fit_off$objective[ok]), 1e-8)
  expect_true(all(fit_on$kkt[fit_on$certified] <= 1e-6))
})

test_that("GLM coordinate-descent stall guard fires and certifies the stalled points", {
  withr::local_envvar(c(SSNAL_GLM_ACTIVE_NEWTON = "0"))   # the coordinate-descent engine
  skip_on_cran()
  # The census tall Poisson design: without the guard the last
  # points of the path stall at max_irls with a flat KKT residual.
  set.seed(1641144709)
  n <- 20000; p <- 200
  x <- factor_design(n, p)
  x <- sweep(x, 2, colMeans(x)); x <- sweep(x, 2, sqrt(colMeans(x^2)), "/")
  b <- numeric(p); i <- sample.int(p, 10)
  b[i] <- sample(c(-1, 1), 10, TRUE) * stats::runif(10, 0.5, 1)
  eta <- drop(x %*% b)
  y <- stats::rpois(n, exp(log(5) + 0.5 * eta / stats::sd(eta)))
  # The early restricted Newton attempts also remove this stall,
  # so they are off here to isolate the guard; the default is checked below.
  fit_on <- with_env(c(SSNAL_GLM_NEWTON_EARLY = "0"),
    suppressWarnings(sparsenal(x, y, family = "poisson")))
  fit_off <- with_env(c(SSNAL_GLM_CD_STALL = "0", SSNAL_GLM_NEWTON_EARLY = "0"),
    suppressWarnings(sparsenal(x, y, family = "poisson", lambda = fit_on$lambda)))
  fit_default <- suppressWarnings(sparsenal(x, y, family = "poisson", lambda = fit_on$lambda))
  expect_true(all(fit_default$certified | !fit_on$certified))
  both <- fit_default$certified & fit_on$certified
  expect_lt(rel_gap(fit_default$objective[both], fit_on$objective[both]), 1e-8)
  # The guard fired: fewer outer steps and more certified points.
  expect_lt(sum(fit_on$npasses), 0.5 * sum(fit_off$npasses))
  expect_gt(sum(fit_on$certified), sum(fit_off$certified))
  expect_true(all(fit_on$certified | !fit_off$certified))
  ok <- fit_on$certified & fit_off$certified
  expect_lt(rel_gap(fit_on$objective[ok], fit_off$objective[ok]), 1e-8)
  # Where only the guard certifies, the convex objective is not higher.
  only <- fit_on$certified & !fit_off$certified
  expect_true(all(fit_on$objective[only] <= fit_off$objective[only] * (1 + 1e-8)))
})

test_that("GLM group MCP stall guard fires and keeps every certified point", {
  skip_on_cran()
  # The guard belongs to the engine used when glm_group_newton.h is off.
  withr::local_envvar(SSNAL_GLM_GROUP_NEWTON = "0")
  # The census group MCP binomial design (AR(1) 0.9, orthonormal groups of 5):
  # without the guard the block CD returns its warm start from point 27 on.
  set.seed(1151494360)
  n <- 500; p <- 200
  x <- ar1_design(n, p, 0.9)
  g <- rep(seq_len(p / 5), each = 5)
  x <- sweep(x, 2, colMeans(x))
  for (k in unique(g)) { j <- which(g == k); x[, j] <- qr.Q(qr(x[, j])) * sqrt(n) }
  b <- numeric(p); idx <- which(g %in% sample(unique(g), 2))
  b[idx] <- sample(c(-1, 1), length(idx), TRUE) * stats::runif(length(idx), 0.5, 1)
  eta <- drop(x %*% b)
  y <- stats::rbinom(n, 1, stats::plogis(2 * eta / stats::sd(eta)))
  lam <- suppressWarnings(sparsenal(x, y, family = "binomial", penalty = "groupmcp",
    groups = g, gamma = 3))$lambda[1:31]
  fit <- function() suppressWarnings(sparsenal(x, y, family = "binomial",
    penalty = "groupmcp", groups = g, gamma = 3, lambda = lam))
  fit_on <- fit()
  fit_off <- with_env(c(SSNAL_GROUPMCP_STALL = "0"), fit())
  # The guard fired: far fewer IRLS steps and a stationary residual below tol
  # at the points where the unguarded fit stalls.
  expect_lt(sum(fit_on$npasses), 0.2 * sum(fit_off$npasses))
  stalled <- which(fit_off$kkt > 1e-6)
  expect_true(length(stalled) > 0)
  expect_true(all(fit_on$kkt[stalled] <= 1e-6))
  expect_true(all(fit_on$certified | !fit_off$certified))
  # Nonconvex: the guarded fit never ends at a higher objective.
  expect_true(all(fit_on$objective <= fit_off$objective * (1 + 1e-8) + 1e-12))
})

test_that("sparse group lasso block CD Newton finish gives the same solutions", {
  withr::local_envvar(SSNAL_GLM_GROUP_NEWTON = "0")
  set.seed(26111404)
  n <- 300; p <- 60
  x <- ar1_design(n, p, 0.9)
  g <- rep(seq_len(p / 5), each = 5)
  y <- stats::rbinom(n, 1, stats::plogis(x[, 1] - x[, 7] + 0.5 * x[, 12] + 0.5 * x[, 30]))
  fit_on <- suppressWarnings(sparsenal(x, y, family = "binomial", penalty = "sgl",
    groups = g, alpha = 0.5, nlambda = 40))
  fit_off <- with_env(c(SSNAL_SGL_CD_NEWTON = "0"),
    suppressWarnings(sparsenal(x, y, family = "binomial", penalty = "sgl",
      groups = g, alpha = 0.5, nlambda = 40)))
  expect_equal(fit_on$lambda, fit_off$lambda)
  expect_identical(fit_on$certified, fit_off$certified)
  expect_lt(rel_gap(fit_on$objective, fit_off$objective), 1e-8)
  expect_true(all(fit_on$kkt[fit_on$certified] <= 1e-6))
})

test_that("Gaussian SSL Gram route gives the same rungs as the dual-space route", {
  set.seed(26111405)
  n <- 400; p <- 120
  x <- ar1_design(n, p, 0.5)
  y <- drop(x[, 1:5] %*% c(2, -1.5, 1, 1, -1)) + stats::rnorm(n)
  fit_on <- suppressWarnings(sparsenal(x, y, penalty = "ssl", lambda1 = 1, theta = 0.5,
    nlambda = 12))
  fit_off <- with_env(c(SSNAL_SSL_GRAM = "0"),
    suppressWarnings(sparsenal(x, y, penalty = "ssl", lambda1 = 1, theta = 0.5,
      nlambda = 12)))
  expect_identical(fit_on$certified, fit_off$certified)
  expect_lt(rel_gap(fit_on$objective, fit_off$objective), 1e-9)
  expect_identical(as.matrix(fit_on$beta) != 0, as.matrix(fit_off$beta) != 0)
})
