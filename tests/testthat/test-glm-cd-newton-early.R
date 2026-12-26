test_that("the early lasso restricted Newton step keeps the fixed points and saves sweeps", {
  withr::local_envvar(c(SSNAL_GLM_ACTIVE_NEWTON = "0"))   # the coordinate-descent engine
  # Once the support and signs of the coordinate-descent active cycle
  # are stable and the contraction rate predicts more sweeps than a Newton
  # step costs, the step is attempted early. It is kept only on descent of the
  # subproblem objective, so the certified path is the same to precision.
  set.seed(5805803)
  n <- 300; p <- 120
  z <- matrix(rnorm(n * p), n, p); x <- z
  for (j in 2:p) x[, j] <- 0.95 * x[, j - 1] + sqrt(1 - 0.95^2) * z[, j]
  y <- rbinom(n, 1, plogis(2 * x[, 1] - 2 * x[, 30] + x[, 60]))
  fit <- function(early) withr::with_envvar(c(SSNAL_GLM_NEWTON_EARLY = early),
    suppressWarnings(sparsenal(x, y, family = "binomial", lambda.min.ratio = 1e-3)))
  off <- fit("0"); on <- fit(NA)
  expect_true(all(off$certified)); expect_true(all(on$certified))
  expect_true(all(on$kkt <= on$tol))
  expect_identical(on$lambda, off$lambda)
  rel <- abs(on$diagnostics$objective - off$diagnostics$objective) / pmax(1, abs(off$diagnostics$objective))
  expect_lt(max(rel), 1e-9)
  expect_lt(sum(on$diagnostics$cd_sweeps), sum(off$diagnostics$cd_sweeps))
  expect_gt(sum(on$diagnostics$mcp_newton_attempted), 0)
})

test_that("the early lasso restricted Newton step leaves sparse designs unchanged", {
  withr::local_envvar(c(SSNAL_GLM_ACTIVE_NEWTON = "0"))   # the coordinate-descent engine
  # On a sparse design the Gram of the step is a sparse product, so
  # the early attempts are off there and the fit is bit-identical.
  set.seed(5805804)
  n <- 400; p <- 300
  x <- Matrix::rsparsematrix(n, p, density = 0.05)
  y <- rbinom(n, 1, plogis(as.numeric(x[, 1:5] %*% c(2, -2, 1.5, -1, 1))))
  fit <- function(early) withr::with_envvar(c(SSNAL_GLM_NEWTON_EARLY = early),
    suppressWarnings(sparsenal(x, y, family = "binomial", lambda.min.ratio = 1e-3)))
  on <- fit(NA); off <- fit("0")
  expect_identical(as.matrix(on$beta), as.matrix(off$beta))
  expect_identical(on$a0, off$a0)
  expect_identical(on$diagnostics$cd_sweeps, off$diagnostics$cd_sweeps)
  expect_identical(on$diagnostics$mcp_newton_attempted, off$diagnostics$mcp_newton_attempted)
})
