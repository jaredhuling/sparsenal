with_mcp_lla <- function(value, code) {
  old <- Sys.getenv("SSNAL_MCP_LLA", unset = NA_character_)
  old_max <- Sys.getenv("SSNAL_MCP_LLA_MAX", unset = NA_character_)
  on.exit({
    if (is.na(old)) Sys.unsetenv("SSNAL_MCP_LLA")
    else Sys.setenv(SSNAL_MCP_LLA = old)
    if (is.na(old_max)) Sys.unsetenv("SSNAL_MCP_LLA_MAX")
    else Sys.setenv(SSNAL_MCP_LLA_MAX = old_max)
  }, add = TRUE)
  if (value) Sys.setenv(SSNAL_MCP_LLA = "1", SSNAL_MCP_LLA_MAX = "1")
  else Sys.unsetenv("SSNAL_MCP_LLA")
  force(code)
}

raw_mcp_glm_path <- function(X, y, family, nlambda = 8L, lla = FALSE) {
  head <- sparsenal(
    X, y, family = family, nlambda = nlambda,
    control = list(fdev = 0, devmax = 2), dfmax = -1, pmax = -1
  )
  s <- standardize_inputs(X, y)
  spec <- glm_family_spec(family)
  n <- nrow(X)
  weights <- rep(1, n)
  offset <- numeric(n)
  a0 <- .glm_null_intercept(y, spec, weights, offset)
  out <- with_mcp_lla(lla, glm_mcp_path_cpp(
    s$Xs, y, weights, offset, spec$code, spec$theta, spec$var_power,
    head$lambda, 3, 1, 1L, 1e-7, 500L, 200L, 50L, 1.5, 1e6, 1L, a0
  ))
  out$lambda <- head$lambda
  out
}

mcp_path_objective <- function(path, lambda, n, gamma = 3) {
  vapply(seq_along(lambda), function(j) {
    z <- abs(path$beta[, j])
    penalty <- sum(ifelse(
      z <= gamma * lambda[j],
      lambda[j] * z - z^2 / (2 * gamma),
      gamma * lambda[j]^2 / 2
    ))
    path$dev[j] / (2 * n) + penalty
  }, numeric(1))
}

test_that("one-step LLA route certifies an MCP Poisson path", {
  set.seed(6601)
  n <- 120; p <- 25
  X <- matrix(rnorm(n * p), n, p)
  eta <- -0.2 + 0.7 * X[, 1] - 0.5 * X[, 2]
  y <- rpois(n, exp(eta - 0.8))

  baseline <- raw_mcp_glm_path(X, y, "poisson", lla = FALSE)
  lla <- raw_mcp_glm_path(X, y, "poisson", lla = TRUE)
  baseline_objective <- mcp_path_objective(
    baseline, baseline$lambda, n
  )

  expect_lt(max(lla$kkt), 1e-6)
  expect_gt(sum(lla$lla_stages), 0)
  expect_gt(sum(lla$direct_corrections), 0)
  expect_lt(sum(lla$retained_fallback), length(lla$kkt))
  expect_lte(max(lla$objective - baseline_objective), 1e-10)
})

test_that("LLA separation guard returns the retained binomial branch", {
  skip_on_cran()
  set.seed(6602)
  n <- 100; p <- 20
  X <- matrix(rnorm(n * p), n, p)
  y <- as.integer(X[, 1] + 0.3 * X[, 2] > 0)

  baseline <- raw_mcp_glm_path(X, y, "binomial", lla = FALSE)
  lla <- raw_mcp_glm_path(X, y, "binomial", lla = TRUE)

  expect_gt(sum(lla$separation_rejected), 0)
  expect_gt(sum(lla$retained_fallback), 0)
  expect_lt(max(lla$kkt), 1e-6)
  expect_equal(lla$beta, baseline$beta, tolerance = 1e-3)
  expect_equal(lla$a0, baseline$a0, tolerance = 1e-4)
})
