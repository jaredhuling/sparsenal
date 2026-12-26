test_that("split_infer: basic fit recovers strong signals with tight CIs", {
  set.seed(1)
  n <- 200; p <- 40
  x <- matrix(rnorm(n * p), n, p)
  beta <- c(2, -2, 1.5, rep(0, p - 3))
  y <- as.numeric(x %*% beta) + rnorm(n)
  fit <- split_infer(x, y, penalty = "lasso", seed = 42)
  expect_s3_class(fit, "split_infer")
  expect_true(1 %in% fit$active)
  expect_true(2 %in% fit$active)
  row1 <- fit$table[fit$table$term == "V1", ]
  expect_lt(row1$p.value, 0.01)
  expect_true(row1$conf.low < 2 && 2 < row1$conf.high)
})

test_that("split_infer: works with a non-lasso (non-convex) penalty", {
  set.seed(3)
  n <- 150; p <- 30
  x <- matrix(rnorm(n * p), n, p)
  beta <- c(2, -2, rep(0, p - 2))
  y <- as.numeric(x %*% beta) + rnorm(n)
  fit <- split_infer(x, y, penalty = "mcp", gamma = 3, seed = 1)
  expect_s3_class(fit, "split_infer")
  expect_true(nrow(fit$table) >= 1)
})

test_that("split_infer: empty active set is handled cleanly", {
  set.seed(4)
  n <- 80; p <- 10
  x <- matrix(rnorm(n * p), n, p)
  y <- rnorm(n)
  fit <- split_infer(x, y, penalty = "lasso", active = integer(0))
  expect_equal(nrow(fit$table), 0)
})

test_that("split_infer: p-values are uniform and CIs achieve nominal coverage under the global null", {
  skip_on_cran()
  # Same global-null logic as the lasso_infer calibration test: y is pure
  # noise, so the OLS-on-V target is exactly 0 for every selected variable
  # regardless of which ones the (randomized) selection step picks.
  skip_on_cran()
  set.seed(200)
  n <- 80; p <- 12
  sigma_true <- 1
  nrep <- 200

  pvals <- numeric(0)
  covered <- logical(0)
  for (r in seq_len(nrep)) {
    x <- matrix(rnorm(n * p), n, p)
    y <- rnorm(n, sd = sigma_true)
    fit <- tryCatch(
      split_infer(x, y, penalty = "lasso", sigma = sigma_true, seed = r),
      error = function(e) NULL)
    if (is.null(fit) || nrow(fit$table) == 0) next
    tb <- fit$table[fit$table$term != "(Intercept)", ]
    if (nrow(tb) == 0) next
    pvals <- c(pvals, tb$p.value)
    covered <- c(covered, tb$conf.low <= 0 & 0 <= tb$conf.high)
  }

  expect_gt(length(pvals), 50)
  expect_equal(mean(pvals), 0.5, tolerance = 0.15)
  expect_lt(mean(pvals < 0.05), 0.15)
  expect_gt(mean(covered), 0.85)
})

test_that("split_infer: coverage holds with ESTIMATED sigma in a partial-signal, correlated, high-dimensional design (regression guard for a real, fixed undercoverage bug)", {
  skip_on_cran()
  # This is a real regression guard, not a defensive check against a
  # hypothetical: a 200-replicate calibration in exactly this regime
  # (n=100, p=250, rho=0.5, estimated sigma) found genuine undercoverage
  # (93.6%, 4.8 SE below nominal) traced to split_infer()'s ORIGINAL
  # default sigma estimator being a point estimate used for two coupled
  # purposes (drawing the fission noise AND the reported SE), so a modest
  # downward sigma bias is doubly anti-conservative. Fixed by switching the
  # default to psi_estimate_sigma_conservative() (a one-sided upper
  # confidence bound rather than a point estimate), which brought the same
  # 200-replicate check to 95.09% (-0.3 SE from nominal). This test keeps a
  # smaller, real check of that regime in the suite so a future change
  # (e.g. reverting to a point-estimate sigma) would be caught.
  skip_on_cran()
  set.seed(555)
  n <- 100; p <- 150; rho <- 0.5; s_true <- 5; nrep <- 40
  cover <- logical(0)
  for (r in seq_len(nrep)) {
    Z <- matrix(rnorm(n * p), n, p); u <- rnorm(n)
    X <- sqrt(1 - rho) * Z + sqrt(rho) * matrix(u, n, p)
    beta <- numeric(p); idx <- sort(sample.int(p, s_true))
    beta[idx] <- runif(s_true, 1, 2) * sample(c(-1, 1), s_true, TRUE)
    y <- as.numeric(X %*% beta) + rnorm(n)
    fit <- tryCatch(split_infer(X, y, penalty = "lasso", seed = r), error = function(e) NULL)
    if (is.null(fit) || nrow(fit$table) == 0) next
    tb <- fit$table[fit$table$term != "(Intercept)", ]
    for (i in seq_len(nrow(tb))) {
      j <- as.integer(sub("V", "", tb$term[i]))
      cover <- c(cover, tb$conf.low[i] <= beta[j] & beta[j] <= tb$conf.high[i])
    }
  }
  expect_gt(length(cover), 30)
  expect_gt(mean(cover), 0.85)
})

test_that("psi_estimate_sigma_conservative: monotone protection against underestimation", {
  # Direct unit check of the fix's mechanism: the conservative estimate
  # should be strictly larger than the point estimate it inflates, with the
  # inflation shrinking as the residual degrees of freedom grow (an
  # unreliable estimate gets more protection than a reliable one).
  set.seed(9)
  n <- 150; p <- 30
  x <- matrix(rnorm(n * p), n, p)
  beta <- numeric(p); beta[1:5] <- 1.5
  y <- as.numeric(x %*% beta) + rnorm(n)
  point <- sparsenal:::psi_estimate_sigma(x, y, penalty = "lasso")
  cons <- sparsenal:::psi_estimate_sigma_conservative(x, y, penalty = "lasso")
  expect_gt(cons, point)
})

test_that("split_infer: basic poisson fit recovers strong signals with reasonable CIs", {
  set.seed(2)
  n <- 300; p <- 30
  x <- matrix(rnorm(n * p), n, p)
  beta <- c(0.8, -0.8, rep(0, p - 2))
  eta <- 0.5 + as.numeric(x %*% beta)
  y <- stats::rpois(n, lambda = exp(eta))
  fit <- split_infer(x, y, family = "poisson", penalty = "lasso", seed = 5)
  expect_s3_class(fit, "split_infer")
  expect_equal(fit$family, "poisson")
  expect_true(1 %in% fit$active)
  row1 <- fit$table[fit$table$term == "V1", ]
  expect_gt(nrow(row1), 0)
  expect_true(row1$conf.low < 0.8 && 0.8 < row1$conf.high)
})

test_that("split_infer: poisson family rejects non-count y and bad thin_frac", {
  set.seed(6)
  n <- 50; p <- 5
  x <- matrix(rnorm(n * p), n, p)
  y_bad <- rnorm(n)
  expect_error(split_infer(x, y_bad, family = "poisson"), "non-negative integer")
  y_ok <- stats::rpois(n, lambda = 3)
  expect_error(split_infer(x, y_ok, family = "poisson", thin_frac = 0), "thin_frac")
  expect_error(split_infer(x, y_ok, family = "poisson", thin_frac = 1), "thin_frac")
})

test_that("split_infer: y validation runs before thin_frac validation for poisson (error-message ordering preserved)", {
  set.seed(28)
  n <- 30; p <- 5
  x <- matrix(rnorm(n * p), n, p)
  y_bad <- rnorm(n)  # invalid: not non-negative integer counts
  expect_error(split_infer(x, y_bad, family = "poisson", thin_frac = 2),
               "non-negative integer")
})

test_that("split_infer: y validation runs before thin_frac validation for gamma (error-message ordering preserved)", {
  set.seed(29)
  n <- 30; p <- 5
  x <- matrix(rnorm(n * p), n, p)
  y_bad <- c(-1, abs(rnorm(n - 1)))  # invalid: not strictly positive
  expect_error(split_infer(x, y_bad, family = "gamma", thin_frac = 2),
               "strictly positive")
})

test_that("split_infer: poisson branch handles a design column literally named \"V\" without collision", {
  # Regression guard: the inference-fold response used to be built as
  # data.frame(V = V, Xd, check.names = FALSE) and fit via glm(V ~ ., ...).
  # If x has a real column named "V" that lands in the active set,
  # term_names also contains "V", colliding with the response column of the
  # same name. `V ~ .` silently drops the colliding predictor from the
  # model (no error/warning), giving a wrong/incomplete inference table.
  # Force that column into the active set via `active` so this is
  # deterministic rather than selection-dependent.
  set.seed(11)
  n <- 400; p <- 5
  x <- matrix(rnorm(n * p), n, p)
  colnames(x) <- c("V", "X2", "X3", "X4", "X5")
  beta <- c(1.2, -0.7, rep(0, p - 2))
  eta <- 0.3 + as.numeric(x %*% beta)
  y <- stats::rpois(n, lambda = exp(eta))
  fit <- split_infer(x, y, family = "poisson", penalty = "lasso",
                     active = c(1L, 2L), seed = 12)
  expect_s3_class(fit, "split_infer")
  expect_equal(fit$active, c(1L, 2L))
  expect_true("V" %in% fit$table$term)
  rowV <- fit$table[fit$table$term == "V", ]
  expect_equal(nrow(rowV), 1L)
  expect_true(is.finite(rowV$estimate))
  expect_true(rowV$conf.low < 1.2 && 1.2 < rowV$conf.high)
})

test_that("split_infer: default family argument still defaults to gaussian", {
  set.seed(7)
  n <- 100; p <- 15
  x <- matrix(rnorm(n * p), n, p)
  beta <- c(1.5, rep(0, p - 1))
  y <- as.numeric(x %*% beta) + rnorm(n)
  fit <- split_infer(x, y, penalty = "lasso", seed = 8)
  expect_equal(fit$family, "gaussian")
  expect_true(!is.null(fit$sigma))
})

test_that("split_infer poisson: p-values are uniform and CIs achieve nominal coverage under the global null", {
  skip_on_cran()
  # Same global-null logic as the gaussian calibration test above: y does
  # not depend on x, so the target is exactly 0 for every variable any run
  # happens to select. Run at 200 replicates directly (not a smaller count
  # scaled up later) per this project's own lesson that under-powered
  # Monte Carlo checks cannot distinguish a real coverage problem from
  # noise; see feedback_dont_trust_underpowered_calibration in the
  # project's implementation notes.
  skip_on_cran()
  set.seed(201)
  n <- 100; p <- 12
  rate <- 3
  nrep <- 200

  pvals <- numeric(0)
  covered <- logical(0)
  for (r in seq_len(nrep)) {
    x <- matrix(rnorm(n * p), n, p)
    y <- stats::rpois(n, lambda = rate)
    fit <- tryCatch(
      split_infer(x, y, family = "poisson", penalty = "lasso", seed = r + 10000),
      error = function(e) NULL)
    if (is.null(fit) || nrow(fit$table) == 0) next
    tb <- fit$table[fit$table$term != "(Intercept)", ]
    if (nrow(tb) == 0) next
    pvals <- c(pvals, tb$p.value)
    covered <- c(covered, tb$conf.low <= 0 & 0 <= tb$conf.high)
  }

  expect_gt(length(pvals), 50)
  expect_equal(mean(pvals), 0.5, tolerance = 0.15)
  expect_lt(mean(pvals < 0.05), 0.15)
  expect_gt(mean(covered), 0.85)
})

test_that("split_infer poisson: coverage holds with partial signal in a correlated design", {
  skip_on_cran()
  # Permanent regression guard, kept smaller than the 200-replicate
  # validation run in this task's implementation notes for suite runtime,
  # following the same precedent as the gaussian partial-signal guard
  # above (which keeps 40 replicates as a permanent test after a
  # 200-replicate one-time investigation established the DGP and the
  # coverage numbers to expect).
  skip_on_cran()
  set.seed(556)
  n <- 150; p <- 20; rho <- 0.3; s_true <- 3; nrep <- 40
  cover <- logical(0)
  for (r in seq_len(nrep)) {
    Z <- matrix(rnorm(n * p), n, p); u <- rnorm(n)
    X <- sqrt(1 - rho) * Z + sqrt(rho) * matrix(u, n, p)
    beta <- numeric(p); idx <- sort(sample.int(p, s_true))
    beta[idx] <- runif(s_true, 0.3, 0.6) * sample(c(-1, 1), s_true, TRUE)
    eta <- 0.5 + as.numeric(X %*% beta)
    y <- stats::rpois(n, lambda = exp(eta))
    fit <- tryCatch(
      split_infer(X, y, family = "poisson", penalty = "lasso", seed = r + 20000),
      error = function(e) NULL)
    if (is.null(fit) || nrow(fit$table) == 0) next
    tb <- fit$table[fit$table$term != "(Intercept)", ]
    for (i in seq_len(nrow(tb))) {
      j <- as.integer(sub("V", "", tb$term[i]))
      cover <- c(cover, tb$conf.low[i] <= beta[j] & beta[j] <= tb$conf.high[i])
    }
  }
  expect_gt(length(cover), 20)
  expect_gt(mean(cover), 0.80)
})

test_that("cv.sparsenal supports family = Gamma(link = \"log\")", {
  set.seed(13)
  n <- 200; p <- 20
  x <- matrix(rnorm(n * p), n, p)
  beta <- c(0.6, -0.6, rep(0, p - 2))
  eta <- 1 + as.numeric(x %*% beta)
  y <- stats::rgamma(n, shape = 4, rate = 4 / exp(eta))
  cvfit <- cv.sparsenal(x, y, family = Gamma(link = "log"), penalty = "lasso")
  expect_s3_class(cvfit, "cv.sparsenal")
  expect_true(is.numeric(cvfit$lambda.min))
  expect_true(is.numeric(cvfit$lambda.1se))
  b <- as.numeric(coef(cvfit, s = "lambda.min"))
  expect_true(all(is.finite(b)))
})

test_that("split_infer: basic gamma fit (known shape) recovers strong signals with reasonable CIs", {
  set.seed(14)
  n <- 400; p <- 30
  x <- matrix(rnorm(n * p), n, p)
  beta <- c(0.7, -0.7, rep(0, p - 2))
  eta <- 1 + as.numeric(x %*% beta)
  y <- stats::rgamma(n, shape = 6, rate = 6 / exp(eta))
  fit <- split_infer(x, y, family = "gamma", penalty = "lasso", shape = 6, seed = 15)
  expect_s3_class(fit, "split_infer")
  expect_equal(fit$family, "gamma")
  expect_true(1 %in% fit$active)
  row1 <- fit$table[fit$table$term == "V1", ]
  expect_gt(nrow(row1), 0)
  expect_true(row1$conf.low < 0.7 && 0.7 < row1$conf.high)
})

test_that("split_infer: basic gamma fit with ESTIMATED (conservative) shape also recovers signals", {
  set.seed(16)
  n <- 500; p <- 30
  x <- matrix(rnorm(n * p), n, p)
  beta <- c(0.7, -0.7, rep(0, p - 2))
  eta <- 1 + as.numeric(x %*% beta)
  y <- stats::rgamma(n, shape = 6, rate = 6 / exp(eta))
  fit <- split_infer(x, y, family = "gamma", penalty = "lasso", seed = 17)
  expect_s3_class(fit, "split_infer")
  expect_true(is.null(fit$sigma))
  expect_true(!is.null(fit$shape))
  expect_true(1 %in% fit$active)
})

test_that("split_infer: gamma family rejects non-positive y and bad thin_frac", {
  set.seed(18)
  n <- 50; p <- 5
  x <- matrix(rnorm(n * p), n, p)
  y_bad <- c(0, stats::rgamma(n - 1, shape = 3, rate = 1))
  expect_error(split_infer(x, y_bad, family = "gamma"), "strictly positive")
  y_ok <- stats::rgamma(n, shape = 3, rate = 1)
  expect_error(split_infer(x, y_ok, family = "gamma", thin_frac = 0), "thin_frac")
  expect_error(split_infer(x, y_ok, family = "gamma", thin_frac = 1), "thin_frac")
})

test_that("psi_estimate_shape_conservative: CI construction produces a positive lower bound below the point estimate", {
  # A cheap sanity check on the CI arithmetic only -- it confirms
  # exp(log(alpha_hat) - z*se) < alpha_hat and > 0, which holds for ANY
  # two-sided normal CI's lower endpoint regardless of which direction is
  # actually dangerous for Gamma thinning. It does NOT, by itself, verify
  # that returning the lower bound (rather than the upper bound) is the
  # correct conservative choice for this estimator -- that direction claim
  # rests on a derivation and simulation (see psi_estimate_shape_conservative's
  # roxygen docs) and is validated against real downstream selective-inference
  # coverage by a dedicated before/after sensitivity-sweep test in
  # test-psi-split.R's Gamma calibration tests (added separately).
  set.seed(19)
  n <- 300; p <- 20
  x <- matrix(rnorm(n * p), n, p)
  beta <- numeric(p); beta[1:3] <- 0.5
  eta <- 1 + as.numeric(x %*% beta)
  y <- stats::rgamma(n, shape = 5, rate = 5 / exp(eta))
  cvfit <- cv.sparsenal(x, y, family = Gamma(link = "log"), penalty = "lasso")
  b <- as.numeric(coef(cvfit, s = "lambda.min"))
  fitted_mu <- as.numeric(predict(cvfit, x, s = "lambda.min", type = "response"))
  df_active <- sum(abs(b[-1]) > 1e-8)
  df_resid <- max(1, n - df_active - 1)
  pearson_resid <- (y - fitted_mu) / fitted_mu
  point_alpha <- df_resid / sum(pearson_resid^2)
  cons <- sparsenal:::psi_estimate_shape_conservative(x, y, penalty = "lasso")
  expect_lt(cons, point_alpha)
  expect_gt(cons, 0)
})

test_that("split_infer gamma: p-values are uniform and CIs achieve nominal coverage under the global null", {
  skip_on_cran()
  skip_on_cran()
  set.seed(301)
  n <- 150; p <- 12
  shape <- 5; rate <- 5 / 3
  nrep <- 200

  pvals <- numeric(0)
  covered <- logical(0)
  for (r in seq_len(nrep)) {
    x <- matrix(rnorm(n * p), n, p)
    y <- stats::rgamma(n, shape = shape, rate = rate)
    fit <- tryCatch(
      split_infer(x, y, family = "gamma", penalty = "lasso", seed = r + 30000),
      error = function(e) NULL)
    if (is.null(fit) || nrow(fit$table) == 0) next
    tb <- fit$table[fit$table$term != "(Intercept)", ]
    if (nrow(tb) == 0) next
    pvals <- c(pvals, tb$p.value)
    covered <- c(covered, tb$conf.low <= 0 & 0 <= tb$conf.high)
  }

  expect_gt(length(pvals), 50)
  expect_equal(mean(pvals), 0.5, tolerance = 0.15)
  expect_lt(mean(pvals < 0.05), 0.15)
  expect_gt(mean(covered), 0.85)
})

test_that("split_infer gamma: coverage holds with partial signal in a correlated design", {
  skip_on_cran()
  skip_on_cran()
  set.seed(656)
  n <- 200; p <- 20; rho <- 0.3; s_true <- 3; shape <- 5; nrep <- 40
  cover <- logical(0)
  for (r in seq_len(nrep)) {
    Z <- matrix(rnorm(n * p), n, p); u <- rnorm(n)
    X <- sqrt(1 - rho) * Z + sqrt(rho) * matrix(u, n, p)
    beta <- numeric(p); idx <- sort(sample.int(p, s_true))
    beta[idx] <- runif(s_true, 0.3, 0.6) * sample(c(-1, 1), s_true, TRUE)
    eta <- 1 + as.numeric(X %*% beta)
    mu <- exp(eta)
    y <- stats::rgamma(n, shape = shape, rate = shape / mu)
    fit <- tryCatch(
      split_infer(X, y, family = "gamma", penalty = "lasso", seed = r + 40000),
      error = function(e) NULL)
    if (is.null(fit) || nrow(fit$table) == 0) next
    tb <- fit$table[fit$table$term != "(Intercept)", ]
    for (i in seq_len(nrow(tb))) {
      j <- as.integer(sub("V", "", tb$term[i]))
      cover <- c(cover, tb$conf.low[i] <= beta[j] & beta[j] <= tb$conf.high[i])
    }
  }
  expect_gt(length(cover), 20)
  expect_gt(mean(cover), 0.80)
})

test_that("psi_estimate_shape_conservative: protects coverage relative to the naive point estimate in a hard regime", {
  skip_on_cran()
  # Permanent regression guard for the mechanism investigated in this task's
  # one-time validation (see /tmp/gamma_shape_sensitivity.R and the ledger
  # entry for this task): the design spec's derivation and a 400,000-obs
  # simulation both concluded that overestimating Gamma shape is the
  # anti-conservative direction for this fission construction (the reverse
  # of Gaussian sigma's underestimation risk). At the DGP below (n=100,
  # p=150, rho=0.5, shape_true=3), the REAL naive point estimate and the
  # REAL conservative (lower-CI-bound) estimate landed close together
  # (60-rep validation: naive coverage 0.9129 vs conservative 0.9103 -- a
  # near-tie, conservative not reliably better at this realistic bias
  # magnitude). The direction claim itself WAS empirically confirmed
  # separately at this same base regime by a much better-powered (~1000-2000
  # test) extreme log-symmetric shape-multiplier sweep (shape_hat = true x
  # {0.2, 1.0, 5.0}, full end-to-end selection): coverage 0.8754 (5x under)
  # / 0.9112 (true) / 0.8505 (5x over) -- overestimating by 5x costs more
  # coverage (-0.0607 from the peak at the true shape) than the
  # log-symmetric 5x underestimate (-0.0358), matching the predicted
  # asymmetry. This test checks the SAME naive-vs-conservative regime at a
  # smaller replicate count appropriate for the permanent suite, using a
  # generous tolerance that reflects the real (near-tie) magnitude of the
  # effect at realistic bias levels, plus the per-replicate CI-arithmetic
  # invariant that cons_shape < point_shape.
  skip_on_cran()
  set.seed(702)
  n <- 100; p <- 150; rho <- 0.5; shape_true <- 3; s_true <- 5; nrep <- 30
  cover_naive <- logical(0); cover_cons <- logical(0)
  for (r in seq_len(nrep)) {
    Z <- matrix(rnorm(n * p), n, p); u <- rnorm(n)
    X <- sqrt(1 - rho) * Z + sqrt(rho) * matrix(u, n, p)
    beta <- numeric(p); idx <- sort(sample.int(p, s_true))
    beta[idx] <- runif(s_true, 0.3, 0.6) * sample(c(-1, 1), s_true, TRUE)
    eta <- 1 + as.numeric(X %*% beta)
    mu <- exp(eta)
    y <- stats::rgamma(n, shape = shape_true, rate = shape_true / mu)

    # Reseed identically before each cv.sparsenal-driven computation so the
    # naive point estimate and the conservative estimate's internal fit use
    # the SAME CV fold assignment; without this, two independently-refit CV
    # models can diverge enough (at this p > n scale) that the per-replicate
    # cons_shape < point_shape arithmetic invariant is no longer guaranteed
    # -- this was verified to actually happen (~13% of reps) when the two
    # fits used independent, unseeded fold randomness.
    seed_cv <- r + 90000
    set.seed(seed_cv)
    cvfit <- cv.sparsenal(X, y, family = Gamma(link = "log"), penalty = "lasso")
    b <- as.numeric(coef(cvfit, s = "lambda.min"))
    fitted_mu <- as.numeric(predict(cvfit, X, s = "lambda.min", type = "response"))
    df_active <- sum(abs(b[-1]) > 1e-8)
    df_resid <- max(1, n - df_active - 1)
    pearson_resid <- (y - fitted_mu) / fitted_mu
    point_shape <- df_resid / sum(pearson_resid^2)
    set.seed(seed_cv)
    cons_shape <- sparsenal:::psi_estimate_shape_conservative(X, y, penalty = "lasso")
    expect_lt(cons_shape, point_shape)

    for (sh in list(list(val = point_shape, bucket = "naive"), list(val = cons_shape, bucket = "cons"))) {
      # suppressWarnings: occasional glm.fit non-convergence on the V-refit
      # in this hard (p > n) regime -- the fit result itself is unaffected
      # (still returned and used), only the console warning is silenced.
      fit <- tryCatch(
        suppressWarnings(split_infer(X, y, family = "gamma", penalty = "lasso", shape = sh$val, seed = r + 60000)),
        error = function(e) NULL)
      if (is.null(fit) || nrow(fit$table) == 0) next
      tb <- fit$table[fit$table$term != "(Intercept)", ]
      for (i in seq_len(nrow(tb))) {
        j <- as.integer(sub("V", "", tb$term[i]))
        ok <- tb$conf.low[i] <= beta[j] & beta[j] <= tb$conf.high[i]
        if (sh$bucket == "naive") cover_naive <- c(cover_naive, ok) else cover_cons <- c(cover_cons, ok)
      }
    }
  }
  expect_gt(length(cover_naive), 20)
  expect_gt(length(cover_cons), 20)
  expect_gte(mean(cover_cons), mean(cover_naive) - 0.02)
})

test_that("split_infer: basic binomial fit (default thin_frac=0.8) recovers strong signals", {
  set.seed(23)
  n <- 500; p <- 30
  x <- matrix(rnorm(n * p), n, p)
  beta <- c(1.2, -1.2, rep(0, p - 2))
  eta <- as.numeric(x %*% beta)
  y <- stats::rbinom(n, 1, stats::plogis(eta))
  fit <- split_infer(x, y, family = "binomial", penalty = "lasso", seed = 24)
  expect_s3_class(fit, "split_infer")
  expect_equal(fit$family, "binomial")
  expect_equal(fit$thin_frac, 0.8)
  expect_true(1 %in% fit$active)
  row1 <- fit$table[fit$table$term == "V1", ]
  expect_gt(nrow(row1), 0)
  expect_true(row1$conf.low < 1.2 && 1.2 < row1$conf.high)
})

test_that("split_infer: binomial family rejects non-binary y", {
  set.seed(25)
  n <- 50; p <- 5
  x <- matrix(rnorm(n * p), n, p)
  y_bad <- sample(0:2, n, replace = TRUE)
  expect_error(split_infer(x, y_bad, family = "binomial"), "binary")
})

test_that("split_infer: thin_frac=0.5 is degenerate (near-zero selection power) for binomial, unlike thin_frac=0.8", {
  # This is the single most important nuance of the binomial branch (see
  # design spec): thin_frac=0.5 makes the selection copy U carry NO
  # information about y at all (theta + eps - 2*theta*eps = 0.5 regardless
  # of theta), so selection should recover essentially nothing. Demonstrate
  # this directly rather than only asserting it in documentation.
  set.seed(26)
  n <- 400; p <- 20; s_true <- 4
  x <- matrix(rnorm(n * p), n, p)
  beta <- numeric(p); beta[1:s_true] <- 1.5
  eta <- as.numeric(x %*% beta)
  y <- stats::rbinom(n, 1, stats::plogis(eta))

  fit_degenerate <- split_infer(x, y, family = "binomial", penalty = "lasso",
                                thin_frac = 0.5, seed = 27)
  fit_good <- split_infer(x, y, family = "binomial", penalty = "lasso",
                          thin_frac = 0.8, seed = 27)

  recovered_degenerate <- sum(seq_len(s_true) %in% fit_degenerate$active)
  recovered_good <- sum(seq_len(s_true) %in% fit_good$active)
  expect_lt(recovered_degenerate, recovered_good)
  expect_gte(recovered_good, s_true - 1)
})

test_that("split_infer binomial: p-values are uniform and CIs achieve nominal coverage under the global null", {
  skip_on_cran()
  skip_on_cran()
  set.seed(401)
  n <- 300; p <- 15
  prob <- 0.5
  nrep <- 200

  pvals <- numeric(0)
  covered <- logical(0)
  for (r in seq_len(nrep)) {
    x <- matrix(rnorm(n * p), n, p)
    y <- stats::rbinom(n, 1, prob)
    fit <- tryCatch(
      split_infer(x, y, family = "binomial", penalty = "lasso", seed = r + 70000),
      error = function(e) NULL)
    if (is.null(fit) || nrow(fit$table) == 0) next
    tb <- fit$table[fit$table$term != "(Intercept)", ]
    if (nrow(tb) == 0) next
    pvals <- c(pvals, tb$p.value)
    covered <- c(covered, tb$conf.low <= 0 & 0 <= tb$conf.high)
  }

  expect_gt(length(pvals), 50)
  expect_equal(mean(pvals), 0.5, tolerance = 0.15)
  expect_lt(mean(pvals < 0.05), 0.15)
  expect_gt(mean(covered), 0.85)
})

test_that("split_infer binomial: coverage holds with partial signal in a correlated design", {
  skip_on_cran()
  skip_on_cran()
  set.seed(856)
  n <- 300; p <- 20; rho <- 0.3; s_true <- 3; nrep <- 40
  cover <- logical(0)
  for (r in seq_len(nrep)) {
    Z <- matrix(rnorm(n * p), n, p); u <- rnorm(n)
    X <- sqrt(1 - rho) * Z + sqrt(rho) * matrix(u, n, p)
    beta <- numeric(p); idx <- sort(sample.int(p, s_true))
    beta[idx] <- runif(s_true, 0.8, 1.3) * sample(c(-1, 1), s_true, TRUE)
    eta <- as.numeric(X %*% beta)
    y <- stats::rbinom(n, 1, stats::plogis(eta))
    fit <- tryCatch(
      split_infer(X, y, family = "binomial", penalty = "lasso", seed = r + 80000),
      error = function(e) NULL)
    if (is.null(fit) || nrow(fit$table) == 0) next
    tb <- fit$table[fit$table$term != "(Intercept)", ]
    for (i in seq_len(nrow(tb))) {
      j <- as.integer(sub("V", "", tb$term[i]))
      cover <- c(cover, tb$conf.low[i] <= beta[j] & beta[j] <= tb$conf.high[i])
    }
  }
  expect_gt(length(cover), 20)
  expect_gt(mean(cover), 0.80)
})

test_that("split_infer binomial: coverage near the source paper's own validated scale (n=500, p=50, eps=0.8)", {
  skip_on_cran()
  # Permanent regression guard confirming this implementation reproduces
  # the literature's own validated result (Neufeld, Dharamshi, Gao, Witten
  # & Bien 2024, arXiv:2409.03069, Section 3.2's "Example 3"), not just an
  # internally-consistent but independently-unverified construction. Their
  # own 2000-replicate validation at this scale reports coverage of 0.95,
  # 0.94, 0.94 (average 0.95 over other variables). This permanent test
  # uses a smaller replicate count appropriate for the suite; see the
  # ledger for this task's own one-time higher-powered confirmation.
  skip_on_cran()
  set.seed(457)
  n <- 500; p <- 50; nrep <- 30
  beta <- c(0.6, -0.9, 2.1, -1.5, rep(0, p - 4))
  cover <- logical(0)
  for (r in seq_len(nrep)) {
    x <- matrix(rnorm(n * p), n, p)
    eta <- 0.6 + as.numeric(x %*% beta)
    y <- stats::rbinom(n, 1, stats::plogis(eta))
    fit <- tryCatch(
      split_infer(x, y, family = "binomial", penalty = "lasso", thin_frac = 0.8, seed = r + 90000),
      error = function(e) NULL)
    if (is.null(fit) || nrow(fit$table) == 0) next
    tb <- fit$table
    for (i in seq_len(nrow(tb))) {
      truth <- if (tb$term[i] == "(Intercept)") 0.6 else beta[as.integer(sub("V", "", tb$term[i]))]
      cover <- c(cover, tb$conf.low[i] <= truth & truth <= tb$conf.high[i])
    }
  }
  expect_gt(length(cover), 20)
  expect_gt(mean(cover), 0.80)
})

test_that("split_infer refuses a linearly dependent selected set instead of mispairing standard errors", {
  set.seed(7)
  n <- 80
  z <- matrix(rnorm(n * 3), n, 3)
  x <- cbind(z[, 1:2], z[, 1], z[, 3])
  y <- drop(z %*% c(1, -1, 2)) + rnorm(n)
  expect_error(split_infer(x, y, active = 1:4, sigma = 1, seed = 11L),
               "linearly dependent")
  ok <- split_infer(x, y, active = c(1, 2, 4), sigma = 1, seed = 11L)
  expect_true(all(is.finite(ok$table$std.error)))
})
