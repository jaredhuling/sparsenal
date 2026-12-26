test_that("the lasso restricted Newton attempt falls within the coordinate descent sweep budget", {
  withr::local_envvar(c(SSNAL_GLM_ACTIVE_NEWTON = "0"))   # the coordinate-descent engine
  # The attempt interval of the restricted Newton step grows with the
  # active set (at least 8 sweeps); once it exceeds the sweep budget of one
  # coordinate descent solve, no attempt can happen and every solve ends at the
  # budget. A budget of 7 sweeps (below the smallest interval) reproduces that
  # at any size; the budget cap restores the attempts.
  set.seed(5605601)
  n <- 200; p <- 60
  z <- matrix(rnorm(n * p), n, p); x <- z
  for (j in 2:p) x[, j] <- 0.9 * x[, j - 1] + sqrt(1 - 0.81) * z[, j]
  y <- as.numeric(x[, 1] + 0.1 * rnorm(n) > 0)
  fit <- function(div) withr::with_envvar(
    c(SSNAL_GLM_CD_MAXSWEEP = "7", SSNAL_GLM_NEWTON_BUDGET_DIV = div,
      # isolate the budget cap from the early Newton attempts
      SSNAL_GLM_NEWTON_EARLY = "0"),
    suppressWarnings(sparsenal(x, y, family = "binomial")))
  uncapped <- fit("0")
  expect_equal(sum(uncapped$diagnostics$mcp_newton_attempted), 0)
  expect_gt(sum(uncapped$diagnostics$cd_sweep_cap), 0)
  capped <- fit("8")
  expect_gt(sum(capped$diagnostics$mcp_newton_attempted), 0)
  expect_lt(sum(capped$diagnostics$cd_sweep_cap), sum(uncapped$diagnostics$cd_sweep_cap))
  expect_true(all(capped$certified))
  expect_true(all(capped$kkt <= capped$tol))
  # the cap is the default
  expect_identical(as.matrix(fit(NA)$beta), as.matrix(capped$beta))
})
