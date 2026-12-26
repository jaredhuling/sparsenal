test_that("early admissions in wide group paths preserve the objective and dual bound", {
  set.seed(1821)
  n <- 160L
  p <- 480L
  x <- matrix(rnorm(n * p), n)
  for (j in 2:p) x[, j] <- .85 * x[, j - 1] + sqrt(1 - .85^2) * x[, j]
  y <- x[, 4] - .5 * x[, 11] + rnorm(n)
  gid <- rep(1:80, each = 6)
  weights <- seq(.8, 1.2, length.out = 80)
  fit <- function(flag) withr::with_envvar(
    c(SSNAL_GROUP_EARLY_ADMIT = flag, SSNAL_SGL_BCD = "1", SSNAL_GLM_GROUP_NEWTON = "0"),
    sparsenal(x, y, penalty = "sgl", groups = gid, group.weights = weights,
              alpha = 0, nlambda = 25, lambda.min.ratio = .12, control = list(fdev = 0, devmax = 2)))
  ref <- fit("0")
  f <- fit("1")
  expect_identical(f$lambda, ref$lambda)
  expect_true(all(f$certified & ref$certified))
  expect_true(all(f$diagnostics$solver_route == "block-cd"))
  expect_false(identical(f$diagnostics$cd_sweeps, ref$diagnostics$cd_sweeps))
  expect_lt(max(abs(f$objective - ref$objective)), 1e-8)
  expect_lte(max(f$gap), f$tol)
  expect_lte(max(f$kkt), f$tol)
})
