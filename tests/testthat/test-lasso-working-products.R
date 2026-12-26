test_that("Gaussian working sets preserve the full weighted certificate", {
  set.seed(1204)
  n <- 150L
  x <- matrix(rnorm(n * 540), n)
  for (j in 2:ncol(x))
    x[, j] <- .9 * x[, j - 1L] + sqrt(1 - .9^2) * x[, j]
  w <- runif(n, .3, 2)
  w[1:4] <- 0
  off <- rnorm(n)
  y <- x[, 10] - x[, 15] + off + rnorm(n)
  fit <- function(checks, gram) withr::with_envvar(
    c(SSNAL_GAUSS_CHECK_REUSE = checks, SSNAL_GAUSS_COV_REUSE = gram,
      SSNAL_GAUSS_COV_CHECK = "1"),
    sparsenal(x, y, weights = w, offset = off, control = list(sieve = TRUE, fdev = 0, devmax = 2),
              nlambda = 32, lambda.min.ratio = .04))
  ref <- fit("0", "0")
  expect_gt(sum(ref$diagnostics$sieve_rounds), 0)
  for (f in list(fit("1", "0"), fit("0", "1"), fit("1", "1"))) {
    expect_identical(f$lambda, ref$lambda)
    expect_true(all(f$certified & ref$certified))
    expect_lt(max(abs(f$objective - ref$objective)), 1e-8)
    # Reconstruct the dual bound directly from the unstandardized data.
    b <- as.matrix(f$beta)
    r <- sweep(x %*% b, 2, f$a0, "+") + off - y
    g <- crossprod(x, w * r) / sum(w) / f$fit_spec$scale
    theta <- pmin(1, f$lambda / apply(abs(g), 2, max))
    u <- b * f$fit_spec$scale
    rss <- colSums(w * r^2) / sum(w)
    pen <- f$lambda * colSums(abs(u))
    gap <- .5 * (1 - theta)^2 * rss + pen + theta * colSums(u * g)
    expect_lt(max(abs(f$gap - gap / (.5 * rss + pen))), 1e-9)
  }
})

test_that("sparse Gaussian checks agree with a fresh pass on both paths", {
  withr::local_envvar(SSNAL_LASSO_DESIGN = "0")   # the engine under test, not the working-set lasso path
  set.seed(291)
  x <- Matrix::rsparsematrix(240, 580, .09)
  y <- as.numeric(x[, 2] - x[, 5]) + rnorm(nrow(x))
  for (cd in c("0", "1")) {
    fit <- function(checks) withr::with_envvar(
      c(SSNAL_GAUSS_CHECK_REUSE = checks, SSNAL_GAUSS_SPARSE_CD = cd),
      sparsenal(x, y, nlambda = 25, lambda.min.ratio = .08))
    ref <- fit("0")
    f <- fit("1")
    expect_true(all(f$certified & ref$certified))
    expect_equal(f$deviance, ref$deviance, tolerance = 1e-8)
    expect_lt(max(abs(f$gap - ref$gap)), 1e-8)
    expect_lt(max(abs(f$kkt - ref$kkt)), 1e-8)
    if (cd == "1") expect_gt(sum(f$diagnostics$cd_gradient_reused), 0)
    else expect_gt(sum(f$diagnostics$sieve_rounds), 0)
  }
})

test_that("weighted Newton systems agree with a complete working Gram", {
  withr::local_envvar(c(SSNAL_GLM_ACTIVE_NEWTON = "0"))   # the coordinate-descent engine
  set.seed(913)
  x <- matrix(rnorm(260 * 1100), 260)
  for (j in 2:ncol(x))
    x[, j] <- .9 * x[, j - 1L] + sqrt(1 - .9^2) * x[, j]
  w <- runif(nrow(x), .2, 2)
  off <- rnorm(nrow(x), sd = .2)
  for (family in c("binomial", "poisson")) {
    y <- if (family == "binomial") rbinom(nrow(x), 1, .5) else rpois(nrow(x), 1.5)
    fit <- function(flag) withr::with_envvar(
      c(SSNAL_GLM_SUPPORT_GRAM = flag, SSNAL_GLM_WGRAM_CHECK = "1"),
      sparsenal(x, y, family = family, weights = w, offset = off,
                nlambda = 22, lambda.min.ratio = .09, control = list(fdev = 0, devmax = 2)))
    ref <- fit("0")
    f <- fit("1")
    expect_true(all(f$certified & ref$certified))
    expect_identical(f$lambda, ref$lambda)
    expect_gt(sum(f$diagnostics$glm_window_gram_built), 0)
    expect_equal(sum(f$diagnostics$glm_window_gram_check_failed), 0)
    expect_equal(sum(f$diagnostics$glm_window_gram_stale_read), 0)
    expect_lt(max(abs(f$objective - ref$objective)), 1e-8)
  }
})
