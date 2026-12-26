# Restricted Newton step for TWIN inside Gram coordinate descent (Gaussian,
# n >= p). TWIN is nonconvex, so fits are compared by objective value and
# certificate, never by coefficients.

ar1_twin_design <- function(n, p, rho, seed) {
  set.seed(seed)
  z <- matrix(rnorm(n * p), n, p)
  x <- z
  for (j in 2:p) x[, j] <- rho * x[, j - 1] + sqrt(1 - rho^2) * z[, j]
  x
}

with_twin_newton_off <- function(expr) {
  old <- Sys.getenv("SPARSENAL_NO_TWIN_NEWTON", unset = NA)
  Sys.setenv(SPARSENAL_NO_TWIN_NEWTON = "1")
  on.exit(if (is.na(old)) Sys.unsetenv("SPARSENAL_NO_TWIN_NEWTON")
          else Sys.setenv(SPARSENAL_NO_TWIN_NEWTON = old))
  force(expr)
}

test_that("twin.b Gram coordinate descent uses the Newton step and stays certified", {
  skip_on_cran()
  x <- ar1_twin_design(150, 60, 0.995, 31)
  y <- drop(x[, c(5, 20, 40)] %*% c(1, -1, 1)) + rnorm(150)
  fn <- sparsenal(x, y, penalty = "twin.b", lambda.min.ratio = 1e-6)
  fo <- with_twin_newton_off(sparsenal(x, y, penalty = "twin.b", lambda = fn$lambda))
  expect_true(all(fn$certified))
  expect_true(all(fo$certified))
  expect_true(all(fn$kkt <= fn$tol))
  expect_gt(sum(fn$diagnostics$twin_newton_accepted) + sum(fn$diagnostics$twin_newton_truncated), 0)
  expect_equal(sum(fn$diagnostics$mcp_newton_attempted), 0)
  expect_equal(sum(fo$diagnostics$twin_newton_attempted), 0)
  expect_lt(sum(fn$npasses), sum(fo$npasses))
})

test_that("twin.b Newton step keeps the objective on a well-conditioned tall design", {
  set.seed(33)
  x <- matrix(rnorm(600 * 40), 600, 40)
  y <- drop(x[, 1:5] %*% c(1, -1, 0.8, -0.8, 0.6)) + rnorm(600)
  fn <- sparsenal(x, y, penalty = "twin.b")
  fo <- with_twin_newton_off(sparsenal(x, y, penalty = "twin.b", lambda = fn$lambda))
  expect_true(all(fn$certified))
  expect_true(all(fo$certified))
  expect_gt(sum(fn$diagnostics$twin_newton_attempted), 0)   # the step must fire here
  on <- fn$diagnostics$objective; off <- fo$diagnostics$objective
  expect_lte(max(abs(on - off) / (1 + abs(off))), 1e-9)
})

test_that("the TWIN switch leaves MCP and twin.a unchanged", {
  skip_on_cran()
  x <- ar1_twin_design(150, 40, 0.95, 32)
  y <- drop(x[, 1:4] %*% c(1, -1, 0.8, -0.8)) + rnorm(150)
  m1 <- sparsenal(x, y, penalty = "mcp")
  m0 <- with_twin_newton_off(sparsenal(x, y, penalty = "mcp"))
  expect_identical(as.matrix(m1$beta), as.matrix(m0$beta))
  a1 <- sparsenal(x, y, penalty = "twin.a")
  a0 <- with_twin_newton_off(sparsenal(x, y, penalty = "twin.a"))
  expect_identical(as.matrix(a1$beta), as.matrix(a0$beta))
  expect_equal(sum(a1$diagnostics$twin_newton_attempted), 0)
  expect_equal(sum(m1$diagnostics$twin_newton_attempted), 0)
})
