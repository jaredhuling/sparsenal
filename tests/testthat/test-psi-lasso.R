test_that("lasso_infer: polyhedral constraints hold at the observed data (no warning)", {
  set.seed(1)
  n <- 150; p <- 30
  x <- matrix(rnorm(n * p), n, p)
  beta <- c(2, -2, 1.5, rep(0, p - 3))
  y <- as.numeric(x %*% beta) + rnorm(n)
  cvfit <- cv.sparsenal(x, y, penalty = "lasso")
  expect_silent(fit <- lasso_infer(x, y, lambda = cvfit$lambda.min))
  expect_true(all(fit$table$conf.low <= fit$table$estimate))
  expect_true(all(fit$table$estimate <= fit$table$conf.high))
})

test_that("lasso_infer: empty active set at a very large lambda", {
  set.seed(2)
  n <- 100; p <- 20
  x <- matrix(rnorm(n * p), n, p)
  y <- rnorm(n)
  fit <- lasso_infer(x, y, lambda = 100)
  expect_equal(length(fit$active), 0)
  expect_equal(nrow(fit$table), 0)
})

test_that("lasso_infer: p-values are uniform and CIs achieve nominal coverage under the global null", {
  skip_on_cran()
  # Global null: y = pure noise (mu = 0), FIXED lambda chosen independently
  # of y. Under this design, whichever variables the lasso spuriously
  # selects, the OLS-in-active-set target for every selected coefficient is
  # exactly 0 (since mu = 0 regardless of which columns are selected), so
  # this is a clean, unambiguous ground truth for both the p-value
  # (should be Uniform(0,1)) and the CI (should cover 0 at the nominal rate).
  skip_on_cran()
  set.seed(100)
  n <- 60; p <- 15
  sigma_true <- 1
  nrep <- 250
  lambda_fixed <- 0.3 * sigma_true * sqrt(2 * log(p) / n)  # fixed a priori, not data-dependent

  pvals <- numeric(0)
  covered <- logical(0)
  for (r in seq_len(nrep)) {
    x <- matrix(rnorm(n * p), n, p)
    y <- rnorm(n, sd = sigma_true)
    fit <- tryCatch(
      lasso_infer(x, y, lambda = lambda_fixed, sigma = sigma_true),
      error = function(e) NULL)
    if (is.null(fit) || nrow(fit$table) == 0) next
    pvals <- c(pvals, fit$table$p.value)
    covered <- c(covered, fit$table$conf.low <= 0 & 0 <= fit$table$conf.high)
  }

  expect_gt(length(pvals), 50)  # enough selected-variable tests accumulated

  # p-value uniformity: mean near 0.5, and not concentrated near 0 (which
  # would indicate anti-conservative / invalid p-values).
  expect_equal(mean(pvals), 0.5, tolerance = 0.15)
  expect_lt(mean(pvals < 0.05), 0.15)  # nominal level 0.05; allow MC slack

  # CI coverage near the nominal 95% level (generous MC tolerance to avoid
  # flaky failures while still catching a badly miscalibrated interval).
  cov_rate <- mean(covered)
  expect_gt(cov_rate, 0.80)
})

test_that("lasso_infer: rejects a missing or non-scalar lambda", {
  x <- matrix(rnorm(50 * 5), 50, 5); y <- rnorm(50)
  expect_error(lasso_infer(x, y), "explicit")
  expect_error(lasso_infer(x, y, lambda = c(0.1, 0.2)), "single")
})

test_that("lasso_infer: coverage holds with partial signal, correlated design, high-dimensional p > n, and ESTIMATED sigma", {
  skip_on_cran()
  # Regression guard for a finding from manual investigation: an early,
  # under-powered (60-replicate) check of this exact regime (n=100, p=250,
  # rho=0.5, estimated sigma) suggested undercoverage (~92%), which a
  # larger 200-replicate paired re-check (see the package's post-selection
  # inference implementation notes) showed did not replicate (coverage
  # 95.07% +/- 0.35%, i.e. indistinguishable from nominal). This test keeps
  # a real, moderate-cost check of that regime in the suite so a genuine
  # future regression (e.g. a change to psi_estimate_sigma) would be
  # caught, with a deliberately generous coverage floor given the
  # documented run-to-run variability of this specific regime at feasible
  # test-suite replicate counts.
  skip_on_cran()
  set.seed(777)
  n <- 100; p <- 150; rho <- 0.5; s_true <- 5; nrep <- 40
  lambda_fixed <- 0.4 * sqrt(2 * log(p) / n)
  cover <- logical(0)
  for (r in seq_len(nrep)) {
    Z <- matrix(rnorm(n * p), n, p); u <- rnorm(n)
    X <- sqrt(1 - rho) * Z + sqrt(rho) * matrix(u, n, p)
    beta <- numeric(p); idx <- sort(sample.int(p, s_true))
    beta[idx] <- runif(s_true, 1, 2) * sample(c(-1, 1), s_true, TRUE)
    mu <- as.numeric(X %*% beta)
    y <- mu + rnorm(n)
    fit <- tryCatch(lasso_infer(X, y, lambda = lambda_fixed), error = function(e) NULL)
    if (is.null(fit) || nrow(fit$table) == 0) next
    active <- fit$active
    s <- sparsenal:::standardize_inputs(X, y); Xs <- s$Xs; scale <- s$scale
    Xs_A <- Xs[, active, drop = FALSE]; Ginv <- solve(crossprod(Xs_A))
    mu_c <- mu - mean(mu)
    for (i2 in seq_along(active)) {
      ej <- numeric(length(active)); ej[i2] <- 1
      eta <- as.numeric(Xs_A %*% (Ginv %*% ej))
      true_target <- sum(eta * mu_c) / scale[active[i2]]
      row <- fit$table[i2, ]
      cover <- c(cover, row$conf.low <= true_target & true_target <= row$conf.high)
    }
  }
  expect_gt(length(cover), 30)
  expect_gt(mean(cover), 0.85)
})
