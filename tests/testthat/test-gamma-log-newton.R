gamma_log_path_kkt <- function(fit, x, y) {
  fam <- Gamma(link = "log")
  center <- colMeans(x)
  scale <- sqrt(colMeans(sweep(x, 2, center)^2))
  vapply(seq_along(fit$lambda), function(j) {
    beta <- fit$beta[, j]
    eta <- fit$a0[[j]] + as.numeric(x %*% beta)
    mu <- fam$linkinv(eta)
    gradient <- as.numeric(crossprod(
      x, (mu - y) * fam$mu.eta(eta) / fam$variance(mu)
    )) / nrow(x)
    active <- beta != 0
    active_residual <- if (any(active))
      max(abs(gradient[active] +
              fit$lambda[[j]] * scale[active] * sign(beta[active]))) else 0
    inactive_residual <- if (any(!active))
      max(pmax(abs(gradient[!active]) -
                 fit$lambda[[j]] * scale[!active], 0)) else 0
    max(active_residual, inactive_residual)
  }, numeric(1))
}

test_that("wide Gamma/log uses a convergent exact-curvature outer step", {
  set.seed(23)
  n <- 60L
  p <- 180L
  x <- scale(matrix(rnorm(n * p), n, p))
  beta <- numeric(p)
  active <- sample.int(p, 10L)
  beta[active] <- runif(10L, 0.5, 1.5) * sample(c(-1, 1), 10L, TRUE)
  eta <- as.numeric(x %*% beta)
  mu <- exp(pmin(0.5 + 0.2 * eta, 4))
  y <- rgamma(n, shape = 2, rate = 2 / mu)

  fit <- expect_no_warning(sparsenal(
    x, y, family = Gamma(link = "log"), penalty = "lasso",
    nlambda = 30L, tol = 1e-8, control = list(fdev = 0, devmax = 2),
    dfmax = -1L, pmax = -1L
  ))

  expect_true(all(fit$converged))
  expect_lt(max(fit$kkt), 1e-8)
  expect_lt(max(gamma_log_path_kkt(fit, x, y)), 1e-8)
  expect_lte(max(fit$npasses), 10L)
})

test_that("auto-routed Gamma/log CD also uses exact curvature", {
  set.seed(24)
  n <- 240L
  p <- 60L
  x <- scale(matrix(rnorm(n * p), n, p))
  beta <- numeric(p)
  active <- sample.int(p, 10L)
  beta[active] <- runif(10L, 0.5, 1.5) * sample(c(-1, 1), 10L, TRUE)
  eta <- as.numeric(x %*% beta)
  mu <- exp(pmin(0.5 + 0.2 * eta, 4))
  y <- rgamma(n, shape = 2, rate = 2 / mu)

  fit <- expect_no_warning(sparsenal(
    x, y, family = Gamma(link = "log"), penalty = "lasso",
    nlambda = 30L, tol = 1e-8, control = list(fdev = 0, devmax = 2),
    dfmax = -1L, pmax = -1L
  ))

  expect_true(all(fit$converged))
  expect_lt(max(fit$kkt), 1e-8)
  expect_lt(max(gamma_log_path_kkt(fit, x, y)), 1e-8)
  expect_lte(max(fit$npasses), 10L)
})
