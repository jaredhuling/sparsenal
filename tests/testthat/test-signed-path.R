test_that("signed Gaussian steps require a full certificate", {
  set.seed(4372)
  n <- 120L
  x <- matrix(rnorm(n * 480), n)
  y <- x[, 2] - .8 * x[, 7] + rnorm(n)
  fit <- function(signed, ...) withr::with_envvar(
    c(SSNAL_GAUSS_SIGNED = signed, SSNAL_GAUSS_CHECK_REUSE = "1"),
    do.call(sparsenal, exported_args(list(x, y, nlambda = 35, lambda.min.ratio = .07, control = list(sieve = TRUE, fdev = 0, devmax = 2), ...))))
  ref <- fit("0")
  fast <- fit("1")
  expect_gt(sum(fast$diagnostics$signed_newton_accepted), 0)
  expect_gt(sum(fast$diagnostics$signed_factor_reused), 0)
  expect_equal(sum(ref$diagnostics$signed_newton_steps), 0)
  for (f in list(fast)) {
    expect_identical(f$lambda, ref$lambda)
    expect_true(all(f$certified & ref$certified))
    expect_lt(max(abs(f$objective - ref$objective)), 1e-8)
    b <- as.matrix(f$beta)
    r <- sweep(x %*% b, 2, f$a0, "+") - y
    grad <- crossprod(x, r) / n / f$fit_spec$scale
    expect_lt(max(abs(colMeans(r))), 1e-8)
    expect_lt(max(sweep(abs(grad), 2, f$lambda)), 1e-5)
    active <- b != 0
    expect_lt(max(abs((grad + sweep(sign(b), 2, f$lambda, "*"))[active])), 1e-5)
  }
  custom <- fit("1", control = list(max_inner = 49L))
  expect_equal(sum(custom$diagnostics$signed_newton_steps), 0)
})

test_that("duplicate columns give a certified path", {
  withr::local_envvar(SSNAL_LASSO_DESIGN = "0")   # the engine under test, not the working-set lasso path
  set.seed(239)
  x <- matrix(rnorm(100 * 300), 100)
  x[, 2] <- x[, 1]
  y <- 2 * x[, 1] + rnorm(100)
  f <- withr::with_envvar(c(SSNAL_GAUSS_SIGNED = "1", SSNAL_GAUSS_CHECK_REUSE = "1"),
    sparsenal(x, y, control = list(sieve = TRUE), nlambda = 20, lambda.min.ratio = .1))
  expect_true(all(f$certified))
  expect_true(all(is.finite(f$objective)))
})

test_that("Gaussian group sieves reuse the gradient at the returned coefficients", {
  set.seed(2421)
  for (x in list(matrix(rnorm(100 * 320), 100), Matrix::rsparsematrix(100, 320, .12))) {
    y <- as.numeric(x[, 1] - x[, 6]) + rnorm(100)
    for (alpha in c(0, .4)) {
      fit <- function(flag) withr::with_envvar(c(SSNAL_SGL_GRAD_REUSE = flag, SSNAL_SGL_BCD = "0"),
        sparsenal(x, y, penalty = "sgl", groups = rep(1:80, each = 4),
                  alpha = alpha, control = list(sieve = TRUE), nlambda = 12, lambda.min.ratio = .2))
      ref <- fit("0")
      f <- fit("1")
      expect_identical(f$kkt, ref$kkt)
      expect_identical(f$beta, ref$beta)
      expect_equal(sum(f$diagnostics$sgl_gradient_reused), length(f$lambda))
      expect_equal(sum(ref$diagnostics$sgl_gradient_reused), 0)
    }
  }
})

test_that("sparse Gaussian admission uses only a current gradient", {
  withr::local_envvar(SSNAL_LASSO_DESIGN = "0")   # the engine under test, not the working-set lasso path
  set.seed(443)
  x <- Matrix::rsparsematrix(170, 640, .04)
  w <- runif(170)
  w[1:8] <- 0
  y <- as.numeric(x[, 5]) + rnorm(170)
  fit <- function(flag) withr::with_envvar(
    c(SSNAL_SPARSE_SWEEP = flag, SSNAL_GAUSS_SPARSE_CD = "1"),
    sparsenal(x, y, weights = w, nlambda = 18, lambda.min.ratio = .04))
  f <- fit("1")
  ref <- fit("0")
  expect_gt(sum(f$diagnostics$cd_gradient_reused), 0)
  expect_identical(f$beta, ref$beta)
  expect_identical(f$gap, ref$gap)
})

test_that("a tall weighted window can use the full Gram without changing the likelihood", {
  withr::local_envvar(c(SSNAL_GLM_ACTIVE_NEWTON = "0"))   # the coordinate-descent engine
  set.seed(13953)
  n <- 1000L
  x <- matrix(rnorm(n * 250), n)
  for (j in 2:250)
    x[, j] <- .9 * x[, j - 1L] + sqrt(1 - .9^2) * x[, j]
  eta <- as.numeric(scale(x[, round(seq(1, 250, length.out = 12))] %*% rep(c(1, -1), 6)))
  y <- rbinom(n, 1, plogis(eta))
  fit <- function(adapt, support) withr::with_envvar(
    c(SSNAL_GLM_ADAPT_GRAM = adapt, SSNAL_GLM_CERT_SUPPORT = support,
      SSNAL_GLM_SUPPORT_GRAM = "1", SSNAL_GLM_WGRAM_CHECK = "1"),
    sparsenal(x, y, family = "binomial", nlambda = 50, lambda.min.ratio = .06,
              control = list(fdev = 0, devmax = 2)))
  ref <- fit("0", "0")
  f <- fit("1", "1")
  expect_true(all(f$certified & ref$certified))
  expect_gt(sum(ref$diagnostics$glm_restricted_gram), sum(f$diagnostics$glm_restricted_gram))
  expect_equal(sum(f$diagnostics$glm_window_gram_check_failed), 0)
  expect_equal(sum(f$diagnostics$glm_window_gram_stale_read), 0)
  expect_lt(max(abs(f$objective - ref$objective)), 1e-8)
})

test_that("support products preserve GLM checks after an unpenalized refit", {
  set.seed(781)
  n <- 140L
  x <- matrix(rnorm(n * 360), n)
  w <- runif(n, .1, 2)
  off <- runif(n, -.5, .5)
  eta <- off + x[, 1] - .3 * x[, 6]
  for (family in c("poisson", "binomial")) {
    y <- if (family == "poisson") rpois(n, exp(.5 * eta)) else rbinom(n, 1, plogis(eta))
    fit <- function(flag) withr::with_envvar(c(SSNAL_GLM_CERT_SUPPORT = flag),
      sparsenal(x, y, family = family, weights = w, offset = off,
                penalty.factor = c(0, rep(1, ncol(x) - 1)),
                nlambda = 12, lambda.min.ratio = .2))
    ref <- fit("0")
    f <- fit("1")
    expect_true(all(f$certified & ref$certified))
    expect_lt(max(abs(f$gap - ref$gap)), 1e-8)
    expect_lt(max(abs(f$kkt - ref$kkt)), 1e-8)
    expect_lt(max(abs(f$objective - ref$objective)), 1e-8)
  }
})
