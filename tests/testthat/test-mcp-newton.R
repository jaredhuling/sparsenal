# Restricted Newton acceleration inside the MCP coordinate-descent solvers and
# reuse of the native deviance in the reported MCP objective. MCP is
# nonconvex, so fits are compared by objective value and certificate, never by
# coefficients.

ar1_design <- function(n, p, rho, seed) {
  set.seed(seed)
  z <- matrix(rnorm(n * p), n, p)
  x <- z
  for (j in 2:p) x[, j] <- rho * x[, j - 1] + sqrt(1 - rho^2) * z[, j]
  x
}

mcp_value <- function(t, l, g) {
  t <- abs(t)
  ifelse(t <= g * l, l * t - t^2 / (2 * g), g * l^2 / 2)
}

# Objective in standardized coordinates, computed here from the returned
# coefficients: (1/2n) weighted deviance + sum_j MCP(|beta_j sd_j|).
independent_objective <- function(fit, x, y, family, w = rep(1, length(y)), offset = 0) {
  n <- length(y)
  w <- w * n / sum(w)
  cen <- colSums(w * x) / n
  sc <- sqrt(colSums(w * sweep(x, 2, cen)^2) / n)
  B <- as.matrix(fit$beta)
  vapply(seq_along(fit$lambda), function(j) {
    eta <- fit$a0[j] + drop(x %*% B[, j]) + offset
    dev <- switch(family,
      gaussian = sum(w * (y - eta)^2),
      binomial = { mu <- plogis(eta); -2 * sum(w * ifelse(y == 1, log(mu), log1p(-mu))) },
      poisson = { mu <- exp(eta); 2 * sum(w * (ifelse(y > 0, y * log(y / mu), 0) - (y - mu))) })
    dev / (2 * n) + sum(mcp_value(B[, j] * sc, fit$lambda[j], fit$gamma))
  }, numeric(1))
}

with_newton_off <- function(expr) {
  old <- Sys.getenv("SSNAL_MCP_NEWTON", unset = NA)
  Sys.setenv(SSNAL_MCP_NEWTON = "0")
  on.exit(if (is.na(old)) Sys.unsetenv("SSNAL_MCP_NEWTON") else Sys.setenv(SSNAL_MCP_NEWTON = old))
  force(expr)
}

rel_gap <- function(a, b) (a - b) / (1 + abs(b))

test_that("Gaussian MCP Newton finish is certified and no worse than coordinate descent alone", {
  x <- ar1_design(300, 60, 0.9, 1)
  y <- drop(x[, 1:6] %*% rep(c(0.6, -0.6), 3)) + rnorm(300)
  fn <- sparsenal(x, y, penalty = "mcp", gamma_scale = "none")
  fc <- with_newton_off(sparsenal(x, y, penalty = "mcp", gamma_scale = "none", lambda = fn$lambda))
  expect_true(all(fn$certified))
  expect_true(all(fc$certified))
  expect_gt(sum(fn$diagnostics$mcp_newton_attempted), 0)
  expect_equal(sum(fc$diagnostics$mcp_newton_attempted), 0)
  expect_lte(max(rel_gap(fn$diagnostics$objective, fc$diagnostics$objective)), 1e-9)
  expect_true(all(fn$diagnostics$residual <= fn$tol))
})

test_that("Gaussian MCP certifies a square design whose tail is nearly saturated", {
  x <- ar1_design(120, 120, 0, 2)
  y <- drop(x[, 1:5] %*% rep(0.8, 5)) + rnorm(120)
  f <- sparsenal(x, y, penalty = "mcp", gamma_scale = "none", control = list(fdev = 0, devmax = 2))   # the whole sequence (the tail)
  expect_true(all(f$certified))
  expect_gt(sum(f$diagnostics$mcp_newton_accepted) +
            sum(f$diagnostics$mcp_newton_truncated), 0)
  # no lambda ran to the coordinate-descent budget and fell back to SSNAL
  expect_equal(sum(f$diagnostics$cd_path_rejected), 0)
})

# With many nonzero coefficients the problem has several stationary points, and
# the joint updates can end at another one, higher or lower in objective.
test_that("Gaussian MCP with p > n is unchanged where few predictors are selected and certified elsewhere", {
  x <- ar1_design(80, 200, 0.6, 3)
  y <- drop(x[, 1:4] %*% c(1, -1, 1, -1)) + rnorm(80)
  fn <- sparsenal(x, y, penalty = "mcp", gamma_scale = "none", control = list(fdev = 0, devmax = 2))   # the whole sequence
  fc <- with_newton_off(sparsenal(x, y, penalty = "mcp", gamma_scale = "none", lambda = fn$lambda))
  expect_true(all(fn$certified))
  few <- fn$df <= 0.25 * nrow(x)
  expect_gt(sum(few), 20)
  expect_lte(max(abs(rel_gap(fn$diagnostics$objective, fc$diagnostics$objective)[few])), 1e-9)
  expect_true(all(fc$certified))
  expect_lt(abs(mean(fn$diagnostics$objective / fc$diagnostics$objective - 1)), 0.02)
})

test_that("GLM MCP with the inner Newton step is certified and no worse", {
  x <- ar1_design(400, 80, 0.9, 4)
  eta <- drop(x[, 1:4] %*% c(0.4, -0.4, 0.4, -0.4))
  for (fam in c("binomial", "poisson")) {
    set.seed(5)
    y <- if (fam == "binomial") rbinom(400, 1, plogis(eta)) else rpois(400, exp(eta))
    fn <- sparsenal(x, y, family = fam, penalty = "mcp", gamma_scale = "none")
    fc <- with_newton_off(sparsenal(x, y, family = fam, penalty = "mcp", gamma_scale = "none", lambda = fn$lambda))
    expect_true(all(fn$certified))
    expect_lte(max(rel_gap(fn$diagnostics$objective, fc$diagnostics$objective)), 1e-9)
  }
})

test_that("the MCP objective reuses the native deviance and matches a direct computation", {
  x <- ar1_design(250, 30, 0.5, 6)
  set.seed(7)
  w <- runif(250, 0.5, 2)
  off <- rnorm(250, sd = 0.2)
  eta <- drop(x[, 1:3] %*% c(0.5, -0.5, 0.5))
  yg <- eta + off + rnorm(250)
  yb <- rbinom(250, 1, plogis(eta + off))
  yp <- rpois(250, exp(eta + off))
  fg <- sparsenal(x, yg, penalty = "mcp", gamma_scale = "none", weights = w, offset = off)
  fb <- sparsenal(x, yb, family = "binomial", penalty = "mcp", gamma_scale = "none", weights = w, offset = off)
  fp <- sparsenal(x, yp, family = "poisson", penalty = "mcp", gamma_scale = "none", weights = w, offset = off)
  for (case in list(list(fg, yg, "gaussian"), list(fb, yb, "binomial"), list(fp, yp, "poisson"))) {
    f <- case[[1]]
    ref <- independent_objective(f, x, case[[2]], case[[3]], w, off)
    expect_lte(max(abs(rel_gap(f$diagnostics$objective, ref))), 1e-9)
  }
})

test_that("sparse x Gaussian MCP agrees with dense x in objective", {
  set.seed(8)
  xs <- Matrix::rsparsematrix(400, 60, density = 0.1, rand.x = function(k) rnorm(k, 1))
  xd <- as.matrix(xs)
  y <- drop(xd[, 1:5] %*% rep(c(0.7, -0.7), length.out = 5)) + rnorm(400)
  fd <- sparsenal(xd, y, penalty = "mcp", gamma_scale = "none")
  fs <- sparsenal(xs, y, penalty = "mcp", gamma_scale = "none", lambda = fd$lambda)
  expect_true(all(fd$certified))
  expect_true(all(fs$certified))
  expect_lte(max(abs(rel_gap(fs$diagnostics$objective, fd$diagnostics$objective))), 1e-8)
})
