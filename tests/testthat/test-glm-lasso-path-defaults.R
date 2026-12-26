# GLM lasso path defaults : lazy certification
# of the second path pass, the restricted Newton step in the coordinate
# descent cycle, the binomial logit scores of the certificate, and the
# warning for uncertified points. Seeds 21xxxxx: task 21.

# Near-collinear spectra-like binomial design (as in test-path-stop-refined.R):
# the engine's deviance rules stop early on stalled iterates, so a second
# pass runs, and coordinate descent stalls on the collinear columns.
t21_spectra <- function(seed = 1814131) {
  set.seed(seed)
  n <- 80; p <- 30; tt <- seq(0, 1, length.out = p)
  basis <- sapply(1:5, function(k) exp(-((tt - k / 6) / 0.15)^2))
  x <- matrix(rnorm(n * 5), n, 5) %*% t(basis) + 1e-2 * matrix(rnorm(n * p), n, p)
  y <- rbinom(n, 1, plogis(drop(x[, 5] - x[, 20])))
  list(x = x, y = y)
}

test_that("the second path pass certifies only the points the stop rule keeps", {
  withr::local_envvar(c(SSNAL_GLM_ACTIVE_NEWTON = "0"))   # the coordinate-descent engine
  # The engine's acceptance rule (GlmAcceptMatch) removes the
  # refuted stop this test needs, so it is switched off here.
  withr::local_envvar(SSNAL_GLM_ACCEPT_MATCH = "0")
  d <- t21_spectra()
  calls <- list()
  cert <- sparsenal:::glm_lasso_certify_cpp
  local_mocked_bindings(glm_lasso_certify_cpp = function(...) {
    a <- list(...)
    calls[[length(calls) + 1L]] <<- c(n = ncol(a$beta), first = a$first %||% 0L,
                                      last = a$last %||% -1L)
    cert(...)
  }, .package = "sparsenal")
  f <- suppressWarnings(sparsenal(d$x, d$y, family = "binomial", lambda.min.ratio = 1e-8))
  calls_f <- calls
  f0 <- suppressWarnings(sparsenal(d$x, d$y, family = "binomial", lambda.min.ratio = 1e-8,
                                   control = list(fdev = 0, devmax = 2)))
  calls <- calls_f
  k <- length(f$lambda)
  expect_lt(k, length(f0$lambda))   # the deviance rule fires on the returned points
  # first pass: one call over its points; second pass: blocks of 10, 20, ...
  # starting after the points reused from the first pass
  first_pass <- calls[[1L]]
  expect_equal(unname(first_pass[c("first", "last")]), c(0, -1))
  second <- calls[-1L]
  expect_true(length(second) >= 1L)
  n2 <- second[[1L]][["n"]]
  certified <- unlist(lapply(second, function(cl) {
    last <- if (cl[["last"]] < 0) cl[["n"]] - 1 else cl[["last"]]
    seq(cl[["first"]], last)
  }))
  # points after the last block are never certified, and the kept prefix is
  # equal to the path solved and certified in full without the rules
  expect_lt(max(certified) + 1, n2)
  expect_gte(max(certified) + 1, k)
  expect_identical(as.matrix(f$beta), as.matrix(f0$beta)[, seq_len(k), drop = FALSE])
  expect_identical(f$gap, f0$gap[seq_len(k)])
})

test_that("a stalled lasso coordinate descent cycle takes the restricted Newton step", {
  withr::local_envvar(c(SSNAL_GLM_ACTIVE_NEWTON = "0"))   # the coordinate-descent engine
  # near-separated design: y follows the sign of x1 almost exactly
  set.seed(2100201)
  n <- 200; p <- 30
  z <- matrix(rnorm(n * p), n, p); x <- z
  for (j in 2:p) x[, j] <- 0.5 * x[, j - 1] + sqrt(0.75) * z[, j]
  y <- as.numeric(x[, 1] + 0.1 * rnorm(n) > 0)
  f <- suppressWarnings(sparsenal(x, y, family = "binomial"))
  expect_gt(sum(f$diagnostics$mcp_newton_attempted), 0)
  expect_gt(sum(f$diagnostics$mcp_newton_accepted), 0)
  expect_true(all(f$kkt <= 10 * f$tol))
})

test_that("the binomial gap is finite at a refit point with a misfit observation near mu = 1", {
  # One observation with y = 0 sits at eta = 16 (mu = 1 - 1.1e-7), where
  # mu (1 - mu) loses about 9 digits; the others are fit or balance the
  # intercept score. With beta = 0 and lambda above |A'u|, the gap is that
  # of the intercept refit alone and is zero up to rounding.
  n <- 60
  y <- c(0, 1, 1, rep(1, 28), rep(0, 29))
  off <- c(16, 0.3, -0.2, rep(20, 28), rep(-20, 29))
  A <- matrix(seq(-1, 1, length.out = n), n, 1)
  sc <- function(a) sum(ifelse(y == 1, -plogis(-(off + a)), plogis(off + a)))
  a0 <- uniroot(sc, c(-5, 5), tol = 1e-14)$root
  mu <- plogis(off + a0)
  dev <- sum(stats::binomial()$dev.resids(y, mu, rep(1, n)))
  r <- sparsenal:::glm_lasso_certify_cpp(A, y, rep(1, n), off, 3L, 1, 0, lambda = 10,
    beta = matrix(0, 1, 1), a0 = a0, kkt = 0, dev = dev, tol = 1e-6, polish = FALSE)
  expect_true(is.finite(r$gap))
  expect_lte(r$gap, 1e-10)
})

test_that("a GLM lasso fit warns when returned points are not certified", {
  d <- t21_spectra(2100401)
  cert <- sparsenal:::glm_lasso_certify_cpp
  local_mocked_bindings(glm_lasso_certify_cpp = function(...) {
    r <- cert(...)
    r$gap[length(r$gap)] <- Inf   # a passing residual with an unestablished gap
    r
  }, .package = "sparsenal")
  expect_warning(f <- sparsenal(d$x, d$y, family = "binomial", nlambda = 10, control = list(fdev = 0)),
                 "did not reach tol .*duality gap")
  expect_false(f$certified[length(f$lambda)])
})
