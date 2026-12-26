test_that("cv.sparsenal tunes the non-convex penalties (gaussian) and returns a well-formed object", {
  set.seed(3); n <- 80; p <- 15
  X <- matrix(rnorm(n * p), n, p); b <- c(rep(1.5, 4), rep(0, p - 4))
  y <- as.numeric(X %*% b + rnorm(n, sd = 0.5))
  for (pen in c("mcp", "ssl", "twin.a", "twin.b")) {
    cvf <- cv.sparsenal(X, y, penalty = pen, nfolds = 3, nlambda = 6, parallel = FALSE)
    expect_s3_class(cvf, "cv.sparsenal")
    expect_true(any(is.finite(cvf$cvm)))
    expect_identical(is.finite(cvf$cvm),cvf$eligible)
    expect_true(is.finite(cvf$lambda.min))
    expect_true(cvf$lambda.min %in% cvf$lambda)
    expect_length(cvf$cvm, length(cvf$lambda))
  }
})
test_that("cv.sparsenal tunes non-convex penalties for a GLM family (binomial deviance)", {
  set.seed(4); n <- 100; p <- 15
  X <- matrix(rnorm(n * p), n, p); b <- c(rep(1.2, 4), rep(0, p - 4))
  y <- rbinom(n, 1, plogis(as.numeric(X %*% b)))
  cvf <- cv.sparsenal(X, y, penalty = "mcp", family = "binomial",
                      nfolds = 3, nlambda = 6, parallel = FALSE)
  expect_s3_class(cvf, "cv.sparsenal")
  expect_false(anyNA(cvf$cvm)); expect_true(is.finite(cvf$lambda.min))
})
test_that("cv.sparsenal rejects ALO for non-convex penalties", {
  set.seed(5); X <- matrix(rnorm(80 * 10), 80, 10); y <- as.numeric(X %*% c(1, -1, rep(0, 8)) + rnorm(80))
  expect_error(cv.sparsenal(X, y, penalty = "mcp", method = "alo"),
               "non-convex", ignore.case = TRUE)
})
test_that("cv.sparsenal rejects ALO for ssl and twin as well", {
  set.seed(6); X <- matrix(rnorm(80 * 10), 80, 10); y <- as.numeric(X %*% c(1, -1, rep(0, 8)) + rnorm(80))
  for (pen in c("ssl", "twin.a")) {
    expect_error(cv.sparsenal(X, y, penalty = pen, method = "alo"),
                 "non-convex", ignore.case = TRUE)
  }
})
test_that("non-convex GLM combinations fit and representative combinations tune by CV", {
  # Regression coverage for the ssl/twin x poisson/Gamma combinations left
  # untested when mcp+binomial was the only non-convex-penalty GLM case
  # covered (found via an audit prompted by the Gamma CV-measure gap in
  # cv.sparsenal's own measure layer, fixed separately). The underlying
  # code path (cv.sparsenal passes family straight through to sparsenal()
  # for every fold with no penalty-specific restriction) was already
  # confirmed working by direct inspection; this locks that in.
  set.seed(7); n <- 40; p <- 6; s <- 2
  X <- matrix(rnorm(n * p), n, p)
  act <- sort(sample(p, s))
  bt <- numeric(p); bt[act] <- 0.5 * sample(c(-1, 1), s, TRUE)
  eta <- as.numeric(X %*% bt)

  y_pois <- stats::rpois(n, exp(eta - 1.0))
  y_gam <- stats::rgamma(n, shape = 2, scale = exp(eta + 0.5) / 2)

  for (pen in c("ssl", "twin.a", "twin.b")) {
    for (fam_case in list(list(family = "poisson", y = y_pois),
                          list(family = Gamma(link = "log"), y = y_gam))) {
      fit <- sparsenal(
        X, fam_case$y, penalty = pen, family = fam_case$family, nlambda = 2
      )
      expect_s3_class(fit, "sparsenal")
      expect_false(anyNA(fit$beta))
    }
  }

  # CV's fold/grid machinery is penalty-agnostic. Exercise one member of each
  # family/penalty implementation rather than redundantly fitting all eight
  # cross-product combinations in every fold.
  cv_cases <- list(
    list(penalty = "ssl", family = "poisson", y = y_pois),
    list(penalty = "twin.a", family = Gamma(link = "log"), y = y_gam)
  )
  for (cs in cv_cases) {
    cvf <- cv.sparsenal(
      X, cs$y, penalty = cs$penalty, family = cs$family,
      nfolds = 3, nlambda = 3, parallel = FALSE
    )
    expect_s3_class(cvf, "cv.sparsenal")
    expect_true(any(is.finite(cvf$cvm)))
    expect_identical(is.finite(cvf$cvm),cvf$eligible)
    expect_true(is.finite(cvf$lambda.min))
  }
})
test_that("lambda.1se is the more-regularized (sparser-or-equal) model within 1 SE, for both path orderings", {
  set.seed(11); n <- 80; p <- 15
  X <- matrix(rnorm(n * p), n, p); b <- c(rep(1.5, 4), rep(0, p - 4))
  y <- as.numeric(X %*% b + rnorm(n, sd = 0.5))
  for (pen in c("mcp", "ssl")) {          # mcp: decreasing lambda; ssl: increasing lambda0
    cvf <- cv.sparsenal(X, y, penalty = pen, nfolds = 3, nlambda = 8, parallel = FALSE)
    nz_min <- cvf$nzero[match(cvf$lambda.min, cvf$lambda)]
    nz_1se <- cvf$nzero[match(cvf$lambda.1se, cvf$lambda)]
    expect_lte(nz_1se, nz_min)            # 1se model is simpler-or-equal
  }
})
