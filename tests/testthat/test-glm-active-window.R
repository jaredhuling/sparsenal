test_that("a second weighted regression can start from the preceding lasso factor", {
  withr::local_envvar(c(SSNAL_GLM_ACTIVE_NEWTON = "0"))   # the coordinate-descent engine
  set.seed(822)
  n <- 360L
  x <- matrix(rnorm(n * 160), n)
  for (j in 2:160)
    x[, j] <- .95 * x[, j - 1] + sqrt(1 - .95^2) * x[, j]
  w <- runif(n, .3, 2)
  w[1:3] <- 0
  off <- rnorm(n, sd = .15)
  eta <- .75 * drop(scale(x[, 1:8] %*% rep(c(1, -1), 4))) + off
  for (family in list(binomial(), poisson())) {
    y <- if (family$family == "binomial") rbinom(n, 1, plogis(eta)) else
      rpois(n, exp(.6 * eta))
    fit <- function(flag) withr::with_envvar(
      c(SSNAL_GLM_ACTIVE = flag, SSNAL_GLM_WGRAM_CHECK = "1",
        SSNAL_GLM_NEWTON_FACTOR_UPDATE = "1"),
      sparsenal(x, y, family = family, weights = w, offset = off, nlambda = 18,
                lambda.min.ratio = .08, control = list(fdev = 0, devmax = 2)))
    ref <- fit("0")
    f <- fit(NA_character_)
    expect_identical(f$lambda, ref$lambda)
    expect_true(all(f$certified & ref$certified))
    expect_lt(max(abs(f$objective - ref$objective)), 1e-8)
    expect_gt(sum(f$diagnostics$glm_newton_factor_reused), 0)
    expect_equal(sum(f$diagnostics$glm_window_gram_check_failed), 0)
    expect_equal(sum(f$diagnostics$glm_window_gram_stale_read), 0)
    expect_lt(sum(f$diagnostics$cd_sweeps), sum(ref$diagnostics$cd_sweeps))

    mu <- sweep(as.matrix(x %*% f$beta), 2, f$a0, "+") + off
    mu[] <- family$linkinv(mu)
    err <- w * (mu - y) / sum(w)
    grad <- crossprod(x, err) / f$fit_spec$scale
    violation <- pmax(abs(grad) - rep(f$lambda, each = ncol(x)), 0)
    b <- as.matrix(f$beta)
    active <- b != 0
    violation[active] <- abs(grad + sweep(sign(b), 2, f$lambda, "*"))[active]
    expect_lt(max(violation, abs(colSums(err))), 1e-5)
  }
})

test_that("sparse canonical GLMs keep the full checks without a dense Gram", {
  withr::local_envvar(c(SSNAL_GLM_ACTIVE_NEWTON = "0"))   # the coordinate-descent engine
  set.seed(822)
  x <- Matrix::rsparsematrix(360, 160, .08)
  for (fam in c("binomial", "poisson")) {
    y <- if (fam == "binomial") rbinom(360, 1, .4) else rpois(360, 1.5)
    fit <- function(flag) withr::with_envvar(c(SSNAL_GLM_ACTIVE = flag),
      sparsenal(x, y, family = fam, nlambda = 16, lambda.min.ratio = .1))
    ref <- fit("0")
    f <- fit(NA_character_)
    expect_identical(f$lambda, ref$lambda)
    expect_true(all(f$certified & ref$certified))
    expect_lt(max(abs(f$objective - ref$objective)), 1e-8)
    expect_equal(sum(f$diagnostics$glm_window_gram_built), 0)
    expect_equal(sum(f$diagnostics$glm_newton_factor_reused), 0)
  }
})
